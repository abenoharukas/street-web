import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { PROTO_LEAF_CROWN_RICH } from './japanese-buildings.js';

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

  PROTO_LEAF_CROWN_RICH.computeBoundingBox();
  const protoSize = PROTO_LEAF_CROWN_RICH.boundingBox.getSize(new THREE.Vector3());
  const protoCenter = PROTO_LEAF_CROWN_RICH.boundingBox.getCenter(new THREE.Vector3());
  const crownGeometries = [];
  let treeCount = 0;
  for (let i = 0; i < trees.length; i++) {
    const box = bounds[i];
    if (!Number.isFinite(box.min.x)) continue;
    const size = box.max.clone().sub(box.min);
    if (size.x <= 0 || size.y <= 0 || size.z <= 0) continue;
    const scale = new THREE.Vector3(size.x / protoSize.x, size.y / protoSize.y, size.z / protoSize.z);
    const center = box.min.clone().add(box.max).multiplyScalar(0.5);
    const position = center.sub(protoCenter.clone().multiply(scale));
    const matrix = new THREE.Matrix4().compose(
      position,
      new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), hashUnit(i + trees[i].x * 3.1 + trees[i].z) * Math.PI * 2),
      scale,
    );
    const geometry = PROTO_LEAF_CROWN_RICH.clone().applyMatrix4(matrix);
    crownGeometries.push(geometry);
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
    });
    crowns = new THREE.Mesh(geometry, material);
    crowns.name = 'Tree_Canopy_Anime';
    crowns.castShadow = true;
    crowns.receiveShadow = true;
    root.add(crowns);
    crownGeometries.forEach((item) => item.dispose());
  }

  return { crowns, treeCount, removedTriangles, preservedTriangles };
}
