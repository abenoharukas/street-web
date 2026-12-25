import * as THREE from 'three/webgpu';
import { attribute, cameraWorldMatrix, Fn, modelWorldMatrixInverse, normalViewGeometry, positionLocal, texture, vec2, vec4 } from 'three/tsl';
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

function createLeafClusterTexture() {
  const size = 512;
  const colorPixels = new Uint8Array(size * size * 4);
  const alphaPixels = new Uint8Array(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const offset = i * 4;
    colorPixels[offset] = 168;
    colorPixels[offset + 1] = 176;
    colorPixels[offset + 2] = 168;
    colorPixels[offset + 3] = 255;
  }

  let state = (17 * 2654435761) >>> 0;
  const random = () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };

  const insidePolygon = (x, y, points) => {
    let inside = false;
    for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
      const xi = points[i][0];
      const yi = points[i][1];
      const xj = points[j][0];
      const yj = points[j][1];
      if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) inside = !inside;
    }
    return inside;
  };

  const paintDab = (centerX, centerY, radiusX, radiusY, angle, tone) => {
    const points = [];
    const segments = 11;
    for (let i = 0; i < segments; i++) {
      const a = (i / segments) * Math.PI * 2;
      const wobble = 0.80
        + 0.28 * Math.sin(a * 3.0 + angle * 2.1)
        + 0.14 * Math.cos(a * 5.0 - angle * 1.4);
      points.push([
        centerX + Math.cos(a) * radiusX * wobble,
        centerY + Math.sin(a) * radiusY * wobble,
      ]);
    }

    const extent = Math.max(radiusX, radiusY) * 1.25;
    const minX = Math.max(0, Math.floor(centerX - extent));
    const maxX = Math.min(size - 1, Math.ceil(centerX + extent));
    const minY = Math.max(0, Math.floor(centerY - extent));
    const maxY = Math.min(size - 1, Math.ceil(centerY + extent));
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        let samples = 0;
        for (const [sx, sy] of [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]) {
          const dx = x + sx - centerX;
          const dy = y + sy - centerY;
          const u = (dx * cosine + dy * sine) / radiusX;
          const v = (-dx * sine + dy * cosine) / radiusY;
          if (u * u + v * v <= 1.25 && insidePolygon(x + sx, y + sy, points)) samples++;
        }
        if (!samples) continue;
        const coverage = samples / 4;
        const offset = (y * size + x) * 4;
        colorPixels[offset] = Math.round(colorPixels[offset] * (1 - coverage) + tone * 0.94 * coverage);
        colorPixels[offset + 1] = Math.round(colorPixels[offset + 1] * (1 - coverage) + tone * coverage);
        colorPixels[offset + 2] = Math.round(colorPixels[offset + 2] * (1 - coverage) + tone * 0.84 * coverage);
        alphaPixels[offset] = Math.round(alphaPixels[offset] * (1 - coverage) + 255 * coverage);
        alphaPixels[offset + 1] = alphaPixels[offset];
        alphaPixels[offset + 2] = alphaPixels[offset];
        alphaPixels[offset + 3] = 255;
      }
    }
  };

  // Faithful 512px port of forest-scene's four-layer gouache tuft: dark
  // scalloped base, cohesive body, bright crests, and detached edge dabs.
  for (let i = 0; i < 16; i++) {
    const angle = (i / 16) * Math.PI * 2 + (random() - 0.5) * 0.28;
    const radius = 82 + random() * 64;
    paintDab(
      256 + Math.cos(angle) * radius,
      256 + Math.sin(angle) * radius * 0.92,
      56 + random() * 34,
      38 + random() * 26,
      angle + (random() - 0.5) * 0.65,
      Math.round(118 + random() * 34),
    );
  }
  for (let i = 0; i < 20; i++) {
    const angle = random() * Math.PI * 2;
    const radius = random() * 102;
    paintDab(
      256 + Math.cos(angle) * radius,
      256 + Math.sin(angle) * radius * 0.92,
      54 + random() * 34,
      40 + random() * 26,
      angle + (random() - 0.5) * 0.8,
      Math.round(156 + random() * 38),
    );
  }
  for (let i = 0; i < 14; i++) {
    const angle = random() * Math.PI * 2;
    const radius = random() * 96;
    paintDab(
      256 + Math.cos(angle) * radius,
      236 + Math.sin(angle) * radius * 0.86,
      38 + random() * 28,
      28 + random() * 20,
      (random() - 0.5) * Math.PI,
      Math.round(196 + random() * 44),
    );
  }
  for (let i = 0; i < 9; i++) {
    const angle = (i / 9) * Math.PI * 2 + random() * 0.5;
    const radius = 152 + random() * 34;
    paintDab(
      256 + Math.cos(angle) * radius,
      256 + Math.sin(angle) * radius * 0.90,
      24 + random() * 18,
      16 + random() * 12,
      angle + (random() - 0.5) * 0.5,
      Math.round(176 + random() * 48),
    );
  }

  // Dilate visible RGB outward through transparent pixels, matching
  // splitAlpha() in forest-scene. Without this, mipmaps bleed the background
  // gray into the cutout edge and create pale halos around every tuft.
  const sourceColor = colorPixels.slice();
  const sourceAlpha = alphaPixels.slice();
  for (const radius of [18, 11, 5, 2]) {
    for (let k = 0; k < 8; k++) {
      const angle = (k / 8) * Math.PI * 2;
      const dx = Math.round(Math.cos(angle) * radius);
      const dy = Math.round(Math.sin(angle) * radius);
      const y0 = Math.max(0, -dy);
      const y1 = Math.min(size, size - dy);
      const x0 = Math.max(0, -dx);
      const x1 = Math.min(size, size - dx);
      for (let y = y0; y < y1; y++) {
        const rowDest = y * size;
        const rowSrc = (y + dy) * size + dx;
        for (let x = x0; x < x1; x++) {
          const destination = (rowDest + x) * 4;
          if (sourceAlpha[destination] >= 250) continue;
          const source = (rowSrc + x) * 4;
          const sA = sourceAlpha[source];
          if (sA === 0) continue;
          const alpha = sA / 255;
          const inv = 1 - alpha;
          colorPixels[destination] = (sourceColor[source] * alpha + colorPixels[destination] * inv + 0.5) | 0;
          colorPixels[destination + 1] = (sourceColor[source + 1] * alpha + colorPixels[destination + 1] * inv + 0.5) | 0;
          colorPixels[destination + 2] = (sourceColor[source + 2] * alpha + colorPixels[destination + 2] * inv + 0.5) | 0;
        }
      }
    }
  }

  const map = new THREE.DataTexture(colorPixels, size, size, THREE.RGBAFormat);
  map.name = 'Tree_Leaf_Cluster_Gouache';
  map.colorSpace = THREE.SRGBColorSpace;
  const alphaMap = new THREE.DataTexture(alphaPixels, size, size, THREE.RGBAFormat);
  alphaMap.name = 'Tree_Leaf_Cluster_Alpha';
  for (const item of [map, alphaMap]) {
    item.magFilter = THREE.LinearFilter;
    item.minFilter = THREE.LinearMipmapLinearFilter;
    item.generateMipmaps = true;
    item.anisotropy = 4;
    item.needsUpdate = true;
  }
  return { map, alphaMap };
}

let _leafClusterAssets = null;
function getLeafClusterAssets() {
  if (!_leafClusterAssets) {
    const tex = createLeafClusterTexture();
    const posNode = Fn(() => {
      const offset = attribute('aSprayOffset', 'vec3');
      const cosine = offset.z.cos();
      const sine = offset.z.sin();
      const rotated = vec2(
        offset.x.mul(cosine).sub(offset.y.mul(sine)),
        offset.x.mul(sine).add(offset.y.mul(cosine)),
      );
      const worldRight = cameraWorldMatrix[0].xyz.normalize();
      const worldUp = cameraWorldMatrix[1].xyz.normalize();
      const localRight = modelWorldMatrixInverse.mul(vec4(worldRight, 0)).xyz;
      const localUp = modelWorldMatrixInverse.mul(vec4(worldUp, 0)).xyz;
      return positionLocal.add(localRight.mul(rotated.x)).add(localUp.mul(rotated.y));
    })();
    const maskNode = texture(tex.alphaMap).r.greaterThan(0.40);
    _leafClusterAssets = { tex, posNode, maskNode };
  }
  return _leafClusterAssets;
}

function buildTreeCrown(tree, box, index) {
  const size = box.max.clone().sub(box.min);
  const center = box.min.clone().add(box.max).multiplyScalar(0.5);
  let state = (Math.floor((index + 1) * 2654435761 + tree.x * 73856093 + tree.z * 19349663)) >>> 0;
  const random = () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
  const yaw = random() * Math.PI * 2;
  const golden = Math.PI * (3 - Math.sqrt(5));
  const puffs = [];
  const branches = [];
  const fork = new THREE.Vector3((random() - 0.5) * 0.08, -0.24, (random() - 0.5) * 0.08);
  const tint = new THREE.Color([0x65936b, 0x56875f, 0x70a075, 0x5c8d66][index % 4]);
  const crownRadius = 0.50;

  // Match forest-scene's broadleaf habit: four unequal three-segment leaders,
  // two visible forks per leader, and a low offset limb. Each tip owns a
  // separate tuft sub-crown so the silhouette stays asymmetrical from every side.
  for (let leader = 0; leader < 4; leader++) {
    const angle = yaw + leader * Math.PI * 0.5 + (random() - 0.5) * 0.58;
    const heightBias = [1.12, 0.96, 0.80, 0.68][leader] + (random() - 0.5) * 0.10;
    const spread = 0.54 * (0.76 + random() * 0.42);
    const leaderLength = 1.00 * (0.56 + random() * 0.16) * heightBias;
    const points = [fork.clone()];
    const current = fork.clone();
    const direction = new THREE.Vector3(Math.cos(angle) * spread, 0.86, Math.sin(angle) * spread).normalize();

    for (let segment = 1; segment <= 3; segment++) {
      direction.x += Math.cos(angle) * 0.12 + (random() - 0.5) * 0.24;
      direction.z += Math.sin(angle) * 0.12 + (random() - 0.5) * 0.24;
      direction.y = Math.max(0.36, direction.y - 0.08);
      direction.normalize();
      current.addScaledVector(direction, leaderLength / 3);
      points.push(current.clone());

      if (segment === 1 || segment === 2) {
        const sideAngle = angle + (segment === 1 ? 1.05 : -1.02) + (random() - 0.5) * 0.36;
        const sideReach = crownRadius * (0.48 + random() * 0.20) * (1.0 - segment * 0.12);
        const sideDirection = new THREE.Vector3(
          Math.cos(sideAngle),
          0.26 + segment * 0.16,
          Math.sin(sideAngle),
        ).normalize();
        const sideStart = current.clone().lerp(points[segment - 1], 0.32);
        const sideMid = sideStart.clone().addScaledVector(sideDirection, sideReach * 0.55);
        const sideTip = sideMid.clone().addScaledVector(
          new THREE.Vector3(
            Math.cos(sideAngle + (random() - 0.5) * 0.3),
            0.34,
            Math.sin(sideAngle + (random() - 0.5) * 0.3),
          ).normalize(),
          sideReach * 0.45,
        );
        branches.push({ points: [sideStart, sideMid, sideTip], radius: 0.64 - segment * 0.08 });
        const puffRadius = crownRadius * (0.34 + random() * 0.10);
        puffs.push({
          center: sideTip,
          pivot: sideMid.clone(),
          radius: [puffRadius * 1.14, puffRadius * 0.62, puffRadius * 1.06],
          lower: segment === 1,
        });
      }
    }

    branches.push({ points, radius: 0.82 });
    const topRadius = crownRadius * (0.40 + random() * 0.12) * (leader === 0 ? 1.14 : 0.96);
    puffs.push({
      center: points[points.length - 1],
      pivot: points[points.length - 2].clone(),
      radius: [topRadius * 1.18, topRadius * 0.64, topRadius * 1.08],
    });
  }

  const lowAngle = yaw + 2.15 + (random() - 0.5) * 0.5;
  const lowStart = fork.clone().add(new THREE.Vector3(0, -0.10, 0));
  const lowReach = crownRadius * (0.64 + random() * 0.22);
  const lowMid = lowStart.clone().add(new THREE.Vector3(
    Math.cos(lowAngle) * lowReach * 0.52,
    lowReach * 0.14,
    Math.sin(lowAngle) * lowReach * 0.52,
  ));
  const lowTip = lowMid.clone().add(new THREE.Vector3(
    Math.cos(lowAngle) * lowReach * 0.48,
    lowReach * 0.08,
    Math.sin(lowAngle) * lowReach * 0.48,
  ));
  branches.push({ points: [lowStart, lowMid, lowTip], radius: 0.54 });
  const lowRadius = crownRadius * (0.36 + random() * 0.08);
  puffs.push({
    center: lowTip,
    pivot: lowMid.clone(),
    radius: [lowRadius * 1.18, lowRadius * 0.58, lowRadius * 1.04],
    lower: true,
  });
  puffs.push({
    center: new THREE.Vector3(0, -0.02, 0),
    pivot: fork.clone(),
    radius: [0.18, 0.14, 0.18],
    core: true,
  });

  const positions = [];
  const normals = [];
  const colors = [];
  const uvs = [];
  const offsets = [];
  const indices = [];
  const generatedBox = new THREE.Box3();
  let maxCardExtent = 0;
  const corners = [[-0.5, -0.5, 0, 0], [0.5, -0.5, 1, 0], [-0.5, 0.5, 0, 1], [0.5, 0.5, 1, 1]];

  const appendCard = (anchor, normal, width, height, roll, shade) => {
    const base = positions.length / 3;
    for (const [cx, cy, u, v] of corners) {
      positions.push(anchor.x, anchor.y, anchor.z);
      const cornerNormal = normal.clone().add(new THREE.Vector3(cx * 0.16, cy * 0.22, 0)).normalize();
      normals.push(cornerNormal.x, cornerNormal.y, cornerNormal.z);
      colors.push(tint.r * shade, tint.g * shade, tint.b * shade);
      uvs.push(u, v);
      offsets.push(cx * width, cy * height, roll);
    }
    indices.push(base, base + 1, base + 3, base, base + 3, base + 2);
    const extent = Math.hypot(width, height) * 0.5;
    maxCardExtent = Math.max(maxCardExtent, extent);
    generatedBox.expandByPoint(anchor.clone().addScalar(extent));
    generatedBox.expandByPoint(anchor.clone().addScalar(-extent));
  };

  for (let puffIndex = 0; puffIndex < puffs.length; puffIndex++) {
    const puff = puffs[puffIndex];
    const puffCenter = puff.center;
    const [rx, ry, rz] = puff.radius;
    const coreNormal = puffCenter.clone().sub(puff.pivot ?? fork).normalize().multiplyScalar(0.35);
    coreNormal.y -= 0.45;
    appendCard(
      puffCenter.clone().add(new THREE.Vector3(0, -ry * 0.14, 0)),
      coreNormal.normalize(),
      rx * (puff.core ? 1.48 : 1.18),
      ry * (puff.core ? 1.38 : 1.20),
      (random() - 0.5) * Math.PI,
      puff.core ? 0.58 : (puff.lower ? 0.68 : 0.76),
    );

    const shellCount = puff.core ? 5 : 10;
    for (let i = 0; i < shellCount; i++) {
      const fraction = (i + 0.5) / shellCount;
      const yUnit = 1.0 - fraction * 1.92;
      const ring = Math.sqrt(Math.max(0, 1 - yUnit * yUnit));
      const angle = i * golden + yaw + (random() - 0.5) * 0.55;
      const radial = 0.52 + random() * 0.46;
      const offset = new THREE.Vector3(
        Math.cos(angle) * ring * rx * radial,
        yUnit * ry * (0.58 + random() * 0.36),
        Math.sin(angle) * ring * rz * radial,
      );
      const anchor = puffCenter.clone().add(offset);
      const localNormal = new THREE.Vector3(
        offset.x / rx,
        offset.y / ry + 0.35,
        offset.z / rz,
      ).normalize();
      const globalNormal = anchor.clone().sub(fork).normalize();
      const normal = localNormal.lerp(globalNormal, 0.42).add(new THREE.Vector3(0, 0.22, 0)).normalize();
      const width = Math.max(rx, rz) * (1.06 + random() * 0.42);
      const height = width * (0.86 + random() * 0.20);
      appendCard(
        anchor,
        normal,
        width,
        height,
        (random() - 0.5) * Math.PI * 2,
        (0.86 + random() * 0.14) * (0.76 + THREE.MathUtils.clamp((anchor.y + 0.55) / 1.1, 0, 1) * 0.24),
      );
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setAttribute('aSprayOffset', new THREE.Float32BufferAttribute(offsets, 3));
  geometry.setIndex(indices);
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
  const normalMatrix = new THREE.Matrix3().getNormalMatrix(fitMatrix);
  const normalAttribute = geometry.attributes.normal;
  const offsetAttribute = geometry.attributes.aSprayOffset;
  for (let i = 0; i < normalAttribute.count; i++) {
    const normal = new THREE.Vector3().fromBufferAttribute(normalAttribute, i).applyMatrix3(normalMatrix).normalize();
    normalAttribute.setXYZ(i, normal.x, normal.y, normal.z);
    offsetAttribute.setXYZ(
      i,
      offsetAttribute.getX(i) * fitScale.x,
      offsetAttribute.getY(i) * fitScale.y,
      offsetAttribute.getZ(i),
    );
  }
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  // Shader-expanded cards extend beyond their anchor positions.
  geometry.boundingSphere.radius += maxCardExtent * Math.max(fitScale.x, fitScale.y);
  const targets = branches.map(({ points, radius }) => ({
    points: points.map((point) => point.applyMatrix4(fitMatrix)),
    radius,
  }));
  const forkWorld = fork.clone().applyMatrix4(fitMatrix);
  const trunkTop = new THREE.Vector3(tree.x, tree.top - 0.12, tree.z);
  if (forkWorld.distanceTo(trunkTop) > 0.04) {
    targets.push({
      points: [trunkTop, trunkTop.clone().lerp(forkWorld, 0.5), forkWorld],
      radius: 1.0,
    });
  }
  return { geometry, branchTargets: targets, size };
}

function buildBranchGeometry(points, radius) {
  const curve = new THREE.CatmullRomCurve3(points, false, 'centripetal', 0.5);
  const curveLength = curve.getLength();
  const tubularSegments = 4;
  const radialSegments = 5;
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const point = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const previousTangent = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const binormal = new THREE.Vector3();
  const rotationAxis = new THREE.Vector3();
  const transport = new THREE.Quaternion();
  const worldUp = new THREE.Vector3(0, 1, 0);
  const alternateAxis = new THREE.Vector3(1, 0, 0);

  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    const vCoord = t * curveLength * 0.42;
    curve.getPoint(t, point);
    curve.getTangent(t, tangent).normalize();
    if (i === 0) {
      const reference = Math.abs(tangent.y) > 0.92 ? alternateAxis : worldUp;
      normal.crossVectors(reference, tangent).normalize();
      binormal.crossVectors(tangent, normal).normalize();
    } else {
      rotationAxis.crossVectors(previousTangent, tangent);
      const sine = rotationAxis.length();
      if (sine > 1e-5) {
        rotationAxis.divideScalar(sine);
        const angle = Math.atan2(sine, THREE.MathUtils.clamp(previousTangent.dot(tangent), -1, 1));
        transport.setFromAxisAngle(rotationAxis, angle);
        normal.applyQuaternion(transport).normalize();
      }
      binormal.crossVectors(tangent, normal).normalize();
    }
    previousTangent.copy(tangent);
    const ringRadius = radius * THREE.MathUtils.lerp(1, 0.32, t);
    for (let k = 0; k <= radialSegments; k++) {
      const angle = (k / radialSegments) * Math.PI * 2;
      const cosine = Math.cos(angle);
      const sine = Math.sin(angle);
      const nx = normal.x * cosine + binormal.x * sine;
      const ny = normal.y * cosine + binormal.y * sine;
      const nz = normal.z * cosine + binormal.z * sine;
      positions.push(point.x + nx * ringRadius, point.y + ny * ringRadius, point.z + nz * ringRadius);
      normals.push(nx, ny, nz);
      uvs.push(k / radialSegments, vCoord);
    }
  }

  const stride = radialSegments + 1;
  for (let i = 0; i < tubularSegments; i++) {
    const rowA = i * stride;
    const rowB = rowA + stride;
    for (let k = 0; k < radialSegments; k++) {
      const a0 = rowA + k;
      const a1 = a0 + 1;
      const b0 = rowB + k;
      const b1 = b0 + 1;
      indices.push(a0, b0, a1, a1, b0, b1);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  return geometry;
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
    const branchRadius = THREE.MathUtils.clamp(Math.min(crown.size.x, crown.size.z) * 0.018, 0.04, 0.11);
    for (const { points, radius } of crown.branchTargets) {
      const branch = buildBranchGeometry(points, branchRadius * radius);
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
    const { tex, posNode, maskNode } = getLeafClusterAssets();
    const material = new THREE.MeshStandardNodeMaterial({
      name: 'Tree_Foliage_Anime',
      userData: { animeCutoutFoliage: true },
      color: new THREE.Color(0xffffff),
      roughness: 0.88,
      metalness: 0,
      map: tex.map,
      alphaMap: tex.alphaMap,
      alphaTest: 0.40,
      alphaToCoverage: false,
      side: THREE.DoubleSide,
      vertexColors: true,
      positionNode: posNode,
      normalNode: normalViewGeometry,
      maskNode,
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
