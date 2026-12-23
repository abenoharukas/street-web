import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

function collectTreeMeshes(root, pattern) {
  const meshes = [];
  root.traverse((object) => {
    if (object.isMesh && pattern.test(object.name)) meshes.push(object);
  });
  return meshes;
}

function rootLocalPositions(mesh, inverseRoot) {
  const matrix = inverseRoot.clone().multiply(mesh.matrixWorld);
  const parts = [];
  const primitives = mesh.geometry.groups.length
    ? mesh.geometry.groups
    : [{ start: 0, count: mesh.geometry.index?.count ?? mesh.geometry.attributes.position.count, materialIndex: 0 }];
  for (const primitive of primitives) {
    const position = mesh.geometry.attributes.position;
    const index = mesh.geometry.index;
    const values = new Float32Array(position.count * 3);
    const point = new THREE.Vector3();
    for (let i = 0; i < position.count; i++) {
      point.fromBufferAttribute(position, i).applyMatrix4(matrix);
      point.toArray(values, i * 3);
    }
    parts.push({ primitive, values, index });
  }
  return parts;
}

function clusterTrunks(trunkMeshes, inverseRoot) {
  const values = [];
  for (const mesh of trunkMeshes) {
    for (const part of rootLocalPositions(mesh, inverseRoot)) values.push(part.values);
  }
  const count = values.reduce((sum, part) => sum + part.length / 3, 0);
  if (!count) return [];

  const positions = new Float32Array(count * 3);
  let offset = 0;
  for (const part of values) {
    positions.set(part, offset);
    offset += part.length;
  }

  // Exported trunk caps are separate index components. Cluster by proximity in
  // model space instead, joining the caps and barrel of each individual trunk.
  const parent = new Int32Array(count);
  const rank = new Uint8Array(count);
  for (let i = 0; i < count; i++) parent[i] = i;
  const find = (i) => {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  const union = (a, b) => {
    a = find(a);
    b = find(b);
    if (a === b) return;
    if (rank[a] < rank[b]) [a, b] = [b, a];
    parent[b] = a;
    if (rank[a] === rank[b]) rank[a]++;
  };

  const cellSize = 1.0;
  const cells = new Map();
  const key = (x, y, z) => `${x},${y},${z}`;
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    const cx = Math.floor(x / cellSize);
    const cy = Math.floor(y / cellSize);
    const cz = Math.floor(z / cellSize);
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -3; dy <= 3; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const bucket = cells.get(key(cx + dx, cy + dy, cz + dz));
          if (!bucket) continue;
          for (const j of bucket) {
            if (Math.abs(y - positions[j * 3 + 1]) >= 3.0) continue;
            if (Math.hypot(x - positions[j * 3], z - positions[j * 3 + 2]) < 0.8) union(i, j);
          }
        }
      }
    }
    const cellKey = key(cx, cy, cz);
    if (!cells.has(cellKey)) cells.set(cellKey, []);
    cells.get(cellKey).push(i);
  }

  const clusters = new Map();
  for (let i = 0; i < count; i++) {
    const rootIndex = find(i);
    let cluster = clusters.get(rootIndex);
    if (!cluster) {
      cluster = {
        count: 0,
        min: new THREE.Vector3(Infinity, Infinity, Infinity),
        max: new THREE.Vector3(-Infinity, -Infinity, -Infinity),
      };
      clusters.set(rootIndex, cluster);
    }
    cluster.count++;
    cluster.min.min(new THREE.Vector3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]));
    cluster.max.max(new THREE.Vector3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]));
  }

  return [...clusters.values()]
    .filter((cluster) => cluster.count >= 20)
    .map((cluster) => ({
      x: (cluster.min.x + cluster.max.x) * 0.5,
      y: (cluster.min.y + cluster.max.y) * 0.5,
      z: (cluster.min.z + cluster.max.z) * 0.5,
      top: cluster.max.y,
    }));
}

function nearestTree(point, trees) {
  let best = -1;
  let bestDistance = Infinity;
  for (let i = 0; i < trees.length; i++) {
    const tree = trees[i];
    const distance = Math.hypot(point.x - tree.x, point.y - tree.top, point.z - tree.z);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = i;
    }
  }
  return { index: best, distance: bestDistance };
}

function triangleBelongsToTree(values, index, triangle, trees) {
  const ids = index
    ? [index.getX(triangle), index.getX(triangle + 1), index.getX(triangle + 2)]
    : [triangle, triangle + 1, triangle + 2];
  const center = new THREE.Vector3();
  for (const id of ids) {
    center.x += values[id * 3] / 3;
    center.y += values[id * 3 + 1] / 3;
    center.z += values[id * 3 + 2] / 3;
  }
  const nearest = nearestTree(center, trees);
  if (nearest.index < 0 || nearest.distance >= 7.0) return -1;
  const tree = trees[nearest.index];
  for (const id of ids) {
    const x = values[id * 3];
    const y = values[id * 3 + 1];
    const z = values[id * 3 + 2];
    if (Math.hypot(x - tree.x, z - tree.z) > 2.5 || y < tree.top - 3.2) return -1;
  }
  return nearest.index;
}

function appendTriangle(geometry, source, matrix, normalMatrix, ids) {
  const names = ['position', 'normal', 'uv'];
  const attributes = geometry.attributes;
  const point = new THREE.Vector3();
  const normal = new THREE.Vector3();
  for (const id of ids) {
    for (const name of names) {
      const sourceAttribute = source.attributes[name];
      if (!sourceAttribute) continue;
      const target = attributes[name];
      const offset = geometry.userData.vertexCount;
      if (name === 'position') {
        point.set(
          sourceAttribute.getX(id),
          sourceAttribute.getY(id),
          sourceAttribute.getZ(id),
        ).applyMatrix4(matrix);
        point.toArray(target.array, offset * 3);
      } else if (name === 'normal') {
        normal.set(
          sourceAttribute.getX(id),
          sourceAttribute.getY(id),
          sourceAttribute.getZ(id),
        ).applyNormalMatrix(normalMatrix);
        normal.toArray(target.array, offset * 3);
      } else if (target.itemSize === sourceAttribute.itemSize) {
        for (let component = 0; component < sourceAttribute.itemSize; component++) {
          target.array[offset * target.itemSize + component] = sourceAttribute.getComponent(id, component);
        }
      }
      target.needsUpdate = true;
    }
    geometry.userData.vertexCount++;
  }
}

function residualGeometry(source, matrix, primitive, selected) {
  const geometry = new THREE.BufferGeometry();
  const normalMatrix = new THREE.Matrix3().getNormalMatrix(matrix);
  const index = source.index;
  const triangleCount = primitive.count / 3;
  let vertexCount = 0;
  for (let triangle = 0; triangle < triangleCount; triangle++) {
    if (selected[triangle]) continue;
    vertexCount += 3;
  }
  if (!vertexCount) return null;

  for (const name of ['position', 'normal', 'uv']) {
    const attribute = source.attributes[name];
    if (!attribute) continue;
    geometry.setAttribute(name, new THREE.BufferAttribute(
      new Float32Array(vertexCount * attribute.itemSize),
      attribute.itemSize,
      false,
    ));
  }
  geometry.userData.vertexCount = 0;
  for (let triangle = 0; triangle < triangleCount; triangle++) {
    if (selected[triangle]) continue;
    const start = primitive.start + triangle * 3;
    const ids = index
      ? [index.getX(start), index.getX(start + 1), index.getX(start + 2)]
      : [start, start + 1, start + 2];
    appendTriangle(geometry, source, matrix, normalMatrix, ids);
  }
  return geometry;
}

function hashUnit(value) {
  const x = Math.sin(value * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function createLeafClusterTexture() {
  const size = 192;
  const pixels = new Uint8Array(size * size * 4);
  const random = (() => {
    let state = 0x6d2b79f5;
    return () => {
      state = Math.imul(state ^ (state >>> 15), 1 | state);
      state ^= state + Math.imul(state ^ (state >>> 7), 61 | state);
      return ((state ^ (state >>> 14)) >>> 0) / 4294967296;
    };
  })();

  for (let leaf = 0; leaf < 150; leaf++) {
    const angle = random() * Math.PI * 2;
    const distance = Math.sqrt(random()) * size * 0.43;
    const centerX = size * 0.5 + Math.cos(angle) * distance;
    const centerY = size * 0.5 + Math.sin(angle) * distance;
    const leafAngle = random() * Math.PI * 2;
    const length = size * (0.058 + random() * 0.055);
    const halfWidth = size * (0.010 + random() * 0.009);
    const cosine = Math.cos(leafAngle);
    const sine = Math.sin(leafAngle);
    const tone = Math.round(205 + random() * 50);
    const minX = Math.max(0, Math.floor(centerX - length));
    const maxX = Math.min(size - 1, Math.ceil(centerX + length));
    const minY = Math.max(0, Math.floor(centerY - length));
    const maxY = Math.min(size - 1, Math.ceil(centerY + length));

    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const dx = x + 0.5 - centerX;
        const dy = y + 0.5 - centerY;
        const along = (dx * cosine + dy * sine) / length;
        const across = (-dx * sine + dy * cosine) / halfWidth;
        if (Math.abs(along) > 1 || Math.abs(across) > 1) continue;
        const profile = Math.pow(1 - Math.abs(along), 0.68);
        if (Math.abs(across) > profile) continue;
        const offset = (y * size + x) * 4;
        pixels[offset] = Math.min(255, Math.round(tone * 0.94));
        pixels[offset + 1] = tone;
        pixels[offset + 2] = Math.round(tone * 0.84);
        pixels[offset + 3] = 255;
      }
    }
  }

  const texture = new THREE.DataTexture(pixels, size, size, THREE.RGBAFormat);
  texture.name = 'Tree_Leaf_Cluster_Procedural';
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

const LEAF_CLUSTER_TEXTURE = createLeafClusterTexture();
const LEAF_CARD_ORIENTATIONS = [
  [0, 0, 0],
  [0, Math.PI / 3, 0],
  [0, (Math.PI * 2) / 3, 0],
  [Math.PI / 2.6, 0, 0],
  [Math.PI / 2.6, Math.PI / 3, 0],
  [Math.PI / 2.6, (Math.PI * 2) / 3, 0],
];

function buildTreeCrown(tree, box, index) {
  const size = box.max.clone().sub(box.min);
  const center = box.min.clone().add(box.max).multiplyScalar(0.5);
  const yaw = hashUnit(index + tree.x * 3.1 + tree.z) * Math.PI * 2;
  const yawMatrix = new THREE.Matrix4().makeRotationY(yaw);
  const golden = 2.39996323;
  const clusters = [{ position: [0.00, 0.18, 0.00], radius: 0.19 }];
  for (let i = 0; i < 12; i++) {
    const yy = 1 - 2 * (i + 0.5) / 12;
    const radial = Math.sqrt(Math.max(0, 1 - yy * yy));
    const theta = i * golden + 0.37;
    const shell = 0.48 * (0.90 + hashUnit(index * 13 + i * 3.7) * 0.18);
    clusters.push({
      position: [Math.cos(theta) * radial * shell, yy * 0.34 + 0.02, Math.sin(theta) * radial * shell],
      radius: 0.135 + hashUnit(index * 29 + i * 4.1) * 0.035,
    });
  }

  const geometries = [];
  const clusterCenters = [];
  const generatedBox = new THREE.Box3();
  for (let i = 0; i < clusters.length; i++) {
    const cluster = clusters[i];
    const clusterCenter = new THREE.Vector3(...cluster.position);
    clusterCenters.push(clusterCenter.clone());
    generatedBox.expandByPoint(clusterCenter.clone().addScalar(cluster.radius));
    generatedBox.expandByPoint(clusterCenter.clone().addScalar(-cluster.radius));

    for (let card = 0; card < LEAF_CARD_ORIENTATIONS.length; card++) {
      const [tilt, cardYaw, roll] = LEAF_CARD_ORIENTATIONS[card];
      const rotation = new THREE.Quaternion().setFromEuler(new THREE.Euler(
        tilt + (hashUnit(index * 41 + i * 7 + card) - 0.5) * 0.16,
        cardYaw + yaw + (hashUnit(index * 43 + i * 11 + card) - 0.5) * 0.22,
        roll + (hashUnit(index * 47 + i * 13 + card) - 0.5) * 0.35,
        'YXZ',
      ));
      const cardSize = cluster.radius * 2.35;
      const matrix = new THREE.Matrix4().compose(
        clusterCenter,
        rotation,
        new THREE.Vector3(cardSize, cardSize, cardSize),
      );
      geometries.push(new THREE.PlaneGeometry(1, 1).applyMatrix4(matrix));
    }
  }

  const geometry = mergeGeometries(geometries, false);
  geometries.forEach((item) => item.dispose());
  geometry.applyMatrix4(yawMatrix);
  clusterCenters.forEach((position) => position.applyMatrix4(yawMatrix));
  const generatedSize = generatedBox.getSize(new THREE.Vector3());
  const generatedCenter = generatedBox.getCenter(new THREE.Vector3());
  const fitScale = new THREE.Vector3(
    size.x / generatedSize.x,
    size.y / generatedSize.y,
    size.z / generatedSize.z,
  );
  const fitMatrix = new THREE.Matrix4().compose(
    center.clone().sub(generatedCenter.multiply(fitScale)),
    new THREE.Quaternion(),
    fitScale,
  );
  geometry.applyMatrix4(fitMatrix);
  geometry.computeBoundingBox();
  const branchTargets = clusterCenters.map((position) => position.applyMatrix4(fitMatrix));
  return { geometry, branchTargets, size };
}

function buildBranchGeometry(start, end, radius) {
  const direction = end.clone().sub(start);
  const length = direction.length();
  if (length <= 0.001) return null;
  const geometry = new THREE.CylinderGeometry(radius * 0.55, radius, length, 6, 1, false);
  const rotation = new THREE.Quaternion().setFromUnitVectors(
    new THREE.Vector3(0, 1, 0),
    direction.normalize(),
  );
  const matrix = new THREE.Matrix4().compose(
    start.clone().add(end).multiplyScalar(0.5),
    rotation,
    new THREE.Vector3(1, 1, 1),
  );
  return geometry.applyMatrix4(matrix);
}

export function replaceHighriseTreeCrowns(root) {
  const canopies = collectTreeMeshes(root, /^Tree_Canopy(?:_Podium)?$/);
  const trunks = collectTreeMeshes(root, /^Tree_Trunks(?:_Podium)?$/);
  if (!canopies.length || !trunks.length) {
    return { crowns: null, treeCount: 0, removedTriangles: 0, preservedTriangles: 0 };
  }

  root.updateWorldMatrix(true, true);
  const inverseRoot = root.matrixWorld.clone().invert();
  const trees = clusterTrunks(trunks, inverseRoot);
  if (!trees.length) {
    return { crowns: null, treeCount: 0, removedTriangles: 0, preservedTriangles: 0 };
  }

  const bounds = trees.map(() => ({
    min: new THREE.Vector3(Infinity, Infinity, Infinity),
    max: new THREE.Vector3(-Infinity, -Infinity, -Infinity),
  }));
  const residuals = [];
  const residualMaterials = [];
  let removedTriangles = 0;
  let preservedTriangles = 0;

  for (const canopy of canopies) {
    const matrix = inverseRoot.clone().multiply(canopy.matrixWorld);
    const parts = rootLocalPositions(canopy, inverseRoot);
    for (const { primitive, values, index } of parts) {
      const triangleCount = primitive.count / 3;
      const selected = new Uint8Array(triangleCount);
      for (let triangle = 0; triangle < triangleCount; triangle++) {
        const start = primitive.start + triangle * 3;
        const treeIndex = triangleBelongsToTree(values, index, start, trees);
        if (treeIndex < 0) {
          preservedTriangles++;
          continue;
        }
        selected[triangle] = 1;
        removedTriangles++;
        const ids = index
          ? [index.getX(start), index.getX(start + 1), index.getX(start + 2)]
          : [start, start + 1, start + 2];
        for (const id of ids) {
          bounds[treeIndex].min.min(new THREE.Vector3(values[id * 3], values[id * 3 + 1], values[id * 3 + 2]));
          bounds[treeIndex].max.max(new THREE.Vector3(values[id * 3], values[id * 3 + 1], values[id * 3 + 2]));
        }
      }
      const geometry = residualGeometry(canopy.geometry, matrix, primitive, selected);
      if (!geometry) continue;
      const material = Array.isArray(canopy.material)
        ? canopy.material[primitive.materialIndex] ?? canopy.material[0]
        : canopy.material;
      geometry.addGroup(0, geometry.userData.vertexCount, residualMaterials.length);
      delete geometry.userData.vertexCount;
      residuals.push(geometry);
      residualMaterials.push(material);
    }
    canopy.removeFromParent();
  }

  const crownGeometries = [];
  const branchGeometries = [];
  let treeCount = 0;
  for (let i = 0; i < trees.length; i++) {
    const box = bounds[i];
    if (!Number.isFinite(box.min.x)) continue;
    const size = box.max.clone().sub(box.min);
    if (size.x <= 0 || size.y <= 0 || size.z <= 0) continue;
    const crown = buildTreeCrown(trees[i], box, i);
    crownGeometries.push(crown.geometry);
    const branchStart = new THREE.Vector3(
      trees[i].x,
      trees[i].top - Math.min(0.35, crown.size.y * 0.08),
      trees[i].z,
    );
    const branchRadius = THREE.MathUtils.clamp(Math.min(crown.size.x, crown.size.z) * 0.022, 0.035, 0.11);
    for (const target of crown.branchTargets) {
      const branch = buildBranchGeometry(branchStart, target, branchRadius);
      if (branch) branchGeometries.push(branch);
    }
    treeCount++;
  }

  if (residuals.length) {
    const geometry = mergeGeometries(residuals, true);
    const shrubs = new THREE.Mesh(geometry, residualMaterials.length === 1 ? residualMaterials[0] : residualMaterials);
    shrubs.name = 'Tree_Canopy_Shrubs';
    shrubs.castShadow = true;
    shrubs.receiveShadow = true;
    root.add(shrubs);
    residuals.forEach((item) => item.dispose());
  }

  const geometry = crownGeometries.length ? mergeGeometries(crownGeometries, false) : null;
  let crowns = null;
  if (geometry) {
    const sourceMaterial = Array.isArray(canopies[0].material) ? canopies[0].material[0] : canopies[0].material;
    const material = new THREE.MeshStandardMaterial({
      name: 'Tree_Foliage_Anime',
      color: sourceMaterial?.color?.clone() ?? new THREE.Color(0x4c7a3e),
      roughness: 0.88,
      metalness: 0,
      map: LEAF_CLUSTER_TEXTURE,
      alphaTest: 0.32,
      side: THREE.DoubleSide,
    });
    crowns = new THREE.Mesh(geometry, material);
    crowns.name = 'Tree_Canopy_Anime';
    crowns.castShadow = true;
    crowns.receiveShadow = true;
    if (branchGeometries.length) {
      const branchGeometry = mergeGeometries(branchGeometries, false);
      const sourceTrunkMaterial = Array.isArray(trunks[0].material) ? trunks[0].material[0] : trunks[0].material;
      const branchMaterial = new THREE.MeshStandardMaterial({
        name: 'Tree_Trunk_Anime',
        color: sourceTrunkMaterial?.color?.clone() ?? new THREE.Color(0x6b4a32),
        roughness: 0.94,
        metalness: 0,
      });
      const branches = new THREE.Mesh(branchGeometry, branchMaterial);
      branches.name = 'Tree_Branches_Anime';
      branches.castShadow = true;
      branches.receiveShadow = true;
      crowns.add(branches);
      branchGeometries.forEach((item) => item.dispose());
    }
    root.add(crowns);
    crownGeometries.forEach((item) => item.dispose());
  }

  return { crowns, treeCount, removedTriangles, preservedTriangles };
}
