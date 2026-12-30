// Japanese hillside streetscape & town generator for Playground:
// Pairs a winding ~50 m hillside Shotengai promenade & neighborhood commercial hubs (坂道商店街・小商圈)
// descending gently toward The Stack on the flat lowland plain with terraced residential blocks of
// authentic Japanese detached houses (山手の一戸建て住宅街: ひな壇擁壁).
// All static geometry is merged per material (~65 draw calls total) for fast rendering.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { applyDepthLayer, resolveStaticCoplanarGeometries } from './depth-layer.js';
import {
  PLOTS,
  HILL,
  getActiveTownSpec,
  setActiveTownSpec,
  promenadeCenterX,
  promenadeYaw,
  promenadeCurvature,
  secondaryAvenueX,
  secondaryAvenueYaw,
  ewAvenueZ,
  ewAvenueAngle,
  terrainHeightAt,
  terrainPitchZAt,
  buildHillsideTerrainMeshData,
  insidePcgExclusionZone,
  nearPromenadeOverpass,
} from './terrain.js';
import {
  createWallCladdingPBR,
  createBlockWallPBR,
  createRoofPBR,
  createUnlitWindowTexture,
  createLitWindowTextureSet,
  createShopFasciaSignSet,
  createKonbiniFasciaSet,
  createKonbiniPylonSet,
  createPolePlaqueTexture,
  createPoleReflectorTexture,
  createStreetFlagTexture,
  createSleeveSignTextureSet,
  createArchSignTextureSet,
  createNorenPanelTexture,
  createAcUnitTexture,
  createDrainGrateTexture,
  createBarkPBR,
  createHedgePBR,
  createFoliageClusterTextureSet,
  createChochinTextureSet,
  createPromenadePaverPBR,
  createCobbleFanPBR,
  createCoveGlowTextureSet,
  createDotonboriFasciaSet,
  createTowerSignTextureSet,
  createRooftopBillboardSet,
  createPodiumPosterSet,
  createOhshoLanternStackSet,
  createFestivalLanternSet,
  createKeiLicensePlateTexture,
  createRoadTomareTexture,
  createTrafficStopSignTexture,
  createParkingLotSignTexture,
  createPostboxFrontTexture,
  createBusStopDiscTexture,
  createBusTimetableTexture,
  createNoticeboardPosterTexture,
  createVendingDisplayTextureSet,
  createStandSignTextureSet,
  createSideDitchSlabPBR,
  createManholeCoverPBR,
  createStationClockTextureSet,
  createElectricMeterTexture,
} from './japanese-textures.js';
import {
  box,
  LotContext,
  buildRandomIkkodate,
  buildKonbini,
  buildMachiyaShop,
  buildShotengaiBuilding,
  buildKissatenCorner,
  buildNeighborhoodSuper,
  buildDotonboriFlagship,
  addDotonboriLanternGarland,
  addHillsideRetainingBase,
  addSleeveSign,
  addChochinRow,
  addGardenTree,
  addBigParkTree,
  addKeiCar,
  buildKeiCarInstances,
  addUtilityPole,
  addShotengaiLamp,
  addShotengaiArch,
  addDetailedVendingCluster,
  addJapanesePostbox,
  addJapaneseBusStop,
  addCommunityNoticeboard,
  addTrafficStopSign,
  addConvexCurveMirror,
  addPedestrianGuardrail,
  buildJapaneseMansion,
  buildMonthlyParkingLot,
  buildHilltopRadioTower,
  classifyPieceTier,
  windowPaneBox,
} from './japanese-buildings.js';
import { buildPcgLayers } from './pcg-layers.js';
import { createWalkSurfaceIndex, registerWorldSurface } from './walk-surfaces.js';

export const STREET = { road: 4.8, walk: 2.3, from: 136, to: 596 };

// ------------------------------------------------------------------ deterministic PRNG
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------------ spatial chunked geometry bucket
const _matrix = new THREE.Matrix4();
const _quaternion = new THREE.Quaternion();
const _euler = new THREE.Euler();
const _position = new THREE.Vector3();
const _scale = new THREE.Vector3(1, 1, 1);

export const DEFAULT_WEB_CHUNK_SIZE = 240;
export const TIER1_MAX_DIST = 220;
export const TIER2_MAX_DIST = 95;
let _activeBucketChunkSize = 0;
let _activeBucketMaxTier = 2;
let _activeGlobalTier0 = false;

function normalizeForMerge(geomList) {
  return geomList.map((geom) => {
    if (!geom.attributes.normal) geom.computeVertexNormals();
    if (!geom.attributes.uv) {
      const count = geom.attributes.position.count;
      geom.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(count * 2), 2));
    }
    if (!geom.index) {
      const count = geom.attributes.position.count;
      const idx = count > 65535 ? new Uint32Array(count) : new Uint16Array(count);
      for (let i = 0; i < count; i++) idx[i] = i;
      geom.setIndex(new THREE.BufferAttribute(idx, 1));
    }
    return geom;
  });
}

function mergeProtoBatchDirect(protos, matsFlat, extraGeoms) {
  const pCount = protos.length;
  let totalVerts = 0;
  let totalIndices = 0;
  for (let i = 0; i < pCount; i++) {
    const g = protos[i];
    totalVerts += g.attributes.position.count;
    totalIndices += g.index ? g.index.count : g.attributes.position.count;
  }
  const normExtra = extraGeoms && extraGeoms.length ? normalizeForMerge(extraGeoms) : [];
  for (let i = 0; i < normExtra.length; i++) {
    const g = normExtra[i];
    if (g.attributes.aWindowSeed) {
      // Custom shader attributes present: fall back cleanly to standard mergeGeometries
      for (let k = 0; k < pCount; k++) {
        const clone = protos[k].clone();
        _matrix.fromArray(matsFlat, k * 16);
        clone.applyMatrix4(_matrix);
        normExtra.push(clone);
      }
      const merged = mergeGeometries(normExtra, false);
      normExtra.forEach((x) => x.dispose());
      return merged;
    }
    totalVerts += g.attributes.position.count;
    totalIndices += g.index.count;
  }
  if (totalVerts === 0) return null;

  const outPos = new Float32Array(totalVerts * 3);
  const outNorm = new Float32Array(totalVerts * 3);
  const outUv = new Float32Array(totalVerts * 2);
  const outIdx = totalVerts > 65535 ? new Uint32Array(totalIndices) : new Uint16Array(totalIndices);

  let vOff = 0;
  let iOff = 0;

  for (let i = 0; i < pCount; i++) {
    const g = protos[i];
    const pArr = g.attributes.position.array;
    const nArr = g.attributes.normal.array;
    const uArr = g.attributes.uv.array;
    const idxAttr = g.index;
    const vc = g.attributes.position.count;

    const mo = i * 16;
    const m0 = matsFlat[mo], m1 = matsFlat[mo + 1], m2 = matsFlat[mo + 2];
    const m4 = matsFlat[mo + 4], m5 = matsFlat[mo + 5], m6 = matsFlat[mo + 6];
    const m8 = matsFlat[mo + 8], m9 = matsFlat[mo + 9], m10 = matsFlat[mo + 10];
    const m12 = matsFlat[mo + 12], m13 = matsFlat[mo + 13], m14 = matsFlat[mo + 14];

    // Cofactor matrix for exact inverse-transpose normal transform
    const c0 = m5 * m10 - m9 * m6;
    const c1 = m6 * m8 - m4 * m10;
    const c2 = m4 * m9 - m5 * m8;
    const c4 = m9 * m2 - m1 * m10;
    const c5 = m0 * m10 - m8 * m2;
    const c6 = m8 * m1 - m0 * m9;
    const c8 = m1 * m6 - m5 * m2;
    const c9 = m2 * m4 - m0 * m6;
    const c10 = m0 * m5 - m4 * m1;
    const det = m0 * c0 + m4 * c4 + m8 * c8;
    const flip = det < 0;

    let vp = vOff * 3;
    for (let v = 0; v < vc; v++) {
      const s3 = v * 3;
      const x = pArr[s3], y = pArr[s3 + 1], z = pArr[s3 + 2];
      outPos[vp] = m0 * x + m4 * y + m8 * z + m12;
      outPos[vp + 1] = m1 * x + m5 * y + m9 * z + m13;
      outPos[vp + 2] = m2 * x + m6 * y + m10 * z + m14;

      const nx0 = nArr[s3], ny0 = nArr[s3 + 1], nz0 = nArr[s3 + 2];
      let nx = c0 * nx0 + c4 * ny0 + c8 * nz0;
      let ny = c1 * nx0 + c5 * ny0 + c9 * nz0;
      let nz = c2 * nx0 + c6 * ny0 + c10 * nz0;
      if (flip) { nx = -nx; ny = -ny; nz = -nz; }
      const invL = 1.0 / (Math.hypot(nx, ny, nz) || 1.0);
      outNorm[vp] = nx * invL;
      outNorm[vp + 1] = ny * invL;
      outNorm[vp + 2] = nz * invL;
      vp += 3;
    }
    outUv.set(uArr.subarray(0, vc * 2), vOff * 2);

    if (idxAttr) {
      const iArr = idxAttr.array;
      const ic = idxAttr.count;
      if (flip) {
        for (let k = 0; k < ic; k += 3) {
          outIdx[iOff + k] = iArr[k] + vOff;
          outIdx[iOff + k + 1] = iArr[k + 2] + vOff;
          outIdx[iOff + k + 2] = iArr[k + 1] + vOff;
        }
      } else {
        for (let k = 0; k < ic; k++) outIdx[iOff + k] = iArr[k] + vOff;
      }
      iOff += ic;
    } else {
      for (let k = 0; k < vc; k++) outIdx[iOff + k] = vOff + k;
      iOff += vc;
    }
    vOff += vc;
  }

  for (let i = 0; i < normExtra.length; i++) {
    const g = normExtra[i];
    const vc = g.attributes.position.count;
    outPos.set(g.attributes.position.array.subarray(0, vc * 3), vOff * 3);
    outNorm.set(g.attributes.normal.array.subarray(0, vc * 3), vOff * 3);
    outUv.set(g.attributes.uv.array.subarray(0, vc * 2), vOff * 2);
    const iArr = g.index.array;
    const ic = g.index.count;
    for (let k = 0; k < ic; k++) outIdx[iOff + k] = iArr[k] + vOff;
    vOff += vc;
    iOff += ic;
    g.dispose();
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(outPos, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(outNorm, 3));
  merged.setAttribute('uv', new THREE.BufferAttribute(outUv, 2));
  merged.setIndex(new THREE.BufferAttribute(outIdx, 1));
  return merged;
}

class Bucket {
  constructor(material) {
    this.material = applyDepthLayer(material);
    this.chunkSize = _activeBucketChunkSize;
    this.maxTier = _activeBucketMaxTier;
    this.globalTier0 = _activeGlobalTier0;
    this.geometries = [];
    this.wideTiers = [[], [], []];
    this.chunks = new Map();
    this.protoChunks = new Map();
  }

  _chunkKeyFor(cx, cz, tIdx) {
    if (this.globalTier0 && tIdx === 0) {
      return cz < 130 ? 'm_north' : 'm_south';
    }
    if (tIdx === 2) {
      const s2 = this.chunkSize * 0.5;
      return `f${Math.floor(cx / s2)},${Math.floor(cz / s2)}`;
    }
    return `${Math.floor(cx / this.chunkSize)},${Math.floor(cz / this.chunkSize)}`;
  }

  pushProto(proto, matElems, wx, wz, tier) {
    const tIdx = Math.max(0, Math.min(2, tier | 0));
    if (tIdx > this.maxTier) return this;
    if (this.chunkSize <= 0) {
      const g = proto.clone();
      _matrix.fromArray(matElems);
      g.applyMatrix4(_matrix);
      this.geometries.push(g);
      return this;
    }
    const key = this._chunkKeyFor(wx, wz, tIdx);
    let tiers = this.protoChunks.get(key);
    if (!tiers) {
      tiers = [null, { protos: [], mats: [] }, { protos: [], mats: [] }];
      this.protoChunks.set(key, tiers);
    }
    const slot = tiers[tIdx];
    slot.protos.push(proto);
    const mOut = slot.mats;
    for (let i = 0; i < 16; i++) mOut.push(matElems[i]);
    return this;
  }

  pushWorld(geometry, wx, wz, tier = null) {
    if (!geometry) return this;
    let resolvedTier = tier;
    let cx = wx;
    let cz = wz;
    let isWide = false;

    if (cx === undefined || cz === undefined || resolvedTier === null || resolvedTier === undefined) {
      const pos = geometry.attributes?.position;
      if (pos && pos.count > 0) {
        let minX = Infinity;
        let maxX = -Infinity;
        let minY = Infinity;
        let maxY = -Infinity;
        let minZ = Infinity;
        let maxZ = -Infinity;
        const step = pos.count > 96 ? Math.max(1, Math.floor(pos.count / 48)) : 1;
        for (let i = 0; i < pos.count; i += step) {
          const px = pos.getX(i);
          const py = pos.getY(i);
          const pz = pos.getZ(i);
          if (px < minX) minX = px;
          if (px > maxX) maxX = px;
          if (py < minY) minY = py;
          if (py > maxY) maxY = py;
          if (pz < minZ) minZ = pz;
          if (pz > maxZ) maxZ = pz;
        }
        const dx = maxX - minX;
        const dy = maxY - minY;
        const dz = maxZ - minZ;
        if (resolvedTier === null || resolvedTier === undefined) {
          resolvedTier = classifyPieceTier(this, Math.max(dx, dy, dz), Math.min(dx, dy, dz), null);
        }
        if (this.chunkSize > 0 && (dx > this.chunkSize * 1.25 || dz > this.chunkSize * 1.25)) {
          isWide = true;
        }
        if (cx === undefined || cz === undefined) {
          cx = (minX + maxX) * 0.5;
          cz = (minZ + maxZ) * 0.5;
        }
      } else {
        resolvedTier = resolvedTier ?? 0;
        cx = cx ?? 0;
        cz = cz ?? 0;
      }
    }

    const tIdx = Math.max(0, Math.min(2, resolvedTier | 0));
    if (tIdx > this.maxTier) {
      geometry.dispose();
      return this;
    }
    if (this.chunkSize <= 0) {
      this.geometries.push(geometry);
      return this;
    }
    if (isWide) {
      this.wideTiers[tIdx].push(geometry);
      return this;
    }
    const key = this._chunkKeyFor(cx, cz, tIdx);
    let tiers = this.chunks.get(key);
    if (!tiers) {
      tiers = [[], [], []];
      this.chunks.set(key, tiers);
    }
    tiers[tIdx].push(geometry);
    return this;
  }

  add(geometry, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0, tier = null) {
    _euler.set(rx, ry, rz, 'YXZ');
    _quaternion.setFromEuler(_euler);
    _position.set(x, y, z);
    _matrix.compose(_position, _quaternion, _scale);
    geometry.applyMatrix4(_matrix);
    this.pushWorld(geometry, undefined, undefined, tier);
    return this;
  }

  _attachOrMergeMesh(merged, targetParent, meshName, castShadow, receiveShadow, expandBox = null) {
    if (!merged) return null;
    const existing = targetParent?.children?.find((c) => c.isMesh && c.material === this.material && c.name === meshName);
    if (existing?.geometry) {
      const pair = normalizeForMerge([existing.geometry, merged]);
      const combined = mergeGeometries(pair, false);
      if (pair[0] !== existing.geometry) pair[0].dispose();
      if (pair[1] !== merged) pair[1].dispose();
      merged.dispose();
      if (combined) {
        existing.geometry.dispose();
        combined.computeBoundingBox();
        combined.computeBoundingSphere();
        if (expandBox && combined.boundingBox) expandBox.union(combined.boundingBox);
        existing.geometry = combined;
        return existing;
      }
    }
    merged.computeBoundingBox();
    merged.computeBoundingSphere();
    if (expandBox && merged.boundingBox) {
      expandBox.union(merged.boundingBox);
    }
    const mesh = new THREE.Mesh(merged, this.material);
    mesh.name = meshName;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = receiveShadow;
    mesh.frustumCulled = true;
    targetParent.add(mesh);
    return mesh;
  }

  _buildMeshFromList(geomList, targetParent, meshName, castShadow, receiveShadow, expandBox = null, resolveCoplanar = true) {
    if (!geomList || !geomList.length) return null;
    if (resolveCoplanar) resolveStaticCoplanarGeometries(geomList);
    const normalized = normalizeForMerge(geomList);
    geomList.length = 0;
    const merged = mergeGeometries(normalized, false);
    normalized.forEach((g) => g.dispose());
    return this._attachOrMergeMesh(merged, targetParent, meshName, castShadow, receiveShadow, expandBox);
  }

  build(parent, { name, castShadow = true, receiveShadow = true, getChunkTierGroup = null, getWideTierGroup = null } = {}) {
    const baseName = name ?? this.material.name;
    if (this.chunkSize <= 0 || typeof getChunkTierGroup !== 'function') {
      for (let t = 0; t <= 2; t++) {
        if (this.wideTiers[t].length) {
          this.geometries.push(...this.wideTiers[t]);
          this.wideTiers[t].length = 0;
        }
      }
      for (const tiers of this.chunks.values()) {
        for (let t = 0; t <= 2; t++) {
          if (tiers[t].length) this.geometries.push(...tiers[t]);
        }
      }
      for (const pTiers of this.protoChunks.values()) {
        for (let t = 1; t <= 2; t++) {
          const slot = pTiers[t];
          if (slot && slot.protos.length) {
            const mg = mergeProtoBatchDirect(slot.protos, slot.mats, null);
            if (mg) this.geometries.push(mg);
            slot.protos.length = 0;
            slot.mats.length = 0;
          }
        }
      }
      this.chunks.clear();
      this.protoChunks.clear();
      return this._buildMeshFromList(this.geometries, parent, baseName, castShadow, receiveShadow);
    }

    // Drain any direct `.geometries.push(...)` stragglers through spatial + tier chunker
    if (this.geometries.length) {
      const stragglers = this.geometries.splice(0, this.geometries.length);
      for (let i = 0; i < stragglers.length; i++) {
        this.pushWorld(stragglers[i]);
      }
    }

    let builtCount = 0;
    for (let t = 0; t <= 2; t++) {
      if (this.wideTiers[t].length) {
        const wideTarget = typeof getWideTierGroup === 'function' ? getWideTierGroup(t) : parent;
        const m = this._buildMeshFromList(
          this.wideTiers[t],
          wideTarget,
          `${baseName}_wide__t${t}`,
          castShadow && t <= 1,
          receiveShadow,
          null,
          t === 0,
        );
        if (m) builtCount += 1;
      }
    }

    const allKeys = new Set([...this.chunks.keys(), ...this.protoChunks.keys()]);
    for (const chunkKey of allKeys) {
      const tiers = this.chunks.get(chunkKey);
      const pTiers = this.protoChunks.get(chunkKey);
      for (let t = 0; t <= 2; t++) {
        const list = tiers ? tiers[t] : null;
        const pSlot = pTiers ? pTiers[t] : null;
        const hasGeoms = Boolean(list && list.length);
        const hasProtos = Boolean(pSlot && pSlot.protos.length);
        if (!hasGeoms && !hasProtos) continue;

        const tGroup = getChunkTierGroup(chunkKey, t);
        const chunkBox = tGroup?.parent?.userData?.boundingBox ?? null;
        let m = null;
        if (hasProtos) {
          const merged = mergeProtoBatchDirect(pSlot.protos, pSlot.mats, hasGeoms ? list : null);
          pSlot.protos.length = 0;
          pSlot.mats.length = 0;
          if (hasGeoms) list.length = 0;
          m = this._attachOrMergeMesh(
            merged,
            tGroup,
            `${baseName}_${chunkKey}__t${t}`,
            castShadow && t <= 1,
            receiveShadow,
            chunkBox,
          );
        } else {
          m = this._buildMeshFromList(
            list,
            tGroup,
            `${baseName}_${chunkKey}__t${t}`,
            castShadow && t <= 1,
            receiveShadow,
            chunkBox,
            t === 0,
          );
        }
        if (m) builtCount += 1;
      }
    }
    this.chunks.clear();
    this.protoChunks.clear();
    return builtCount > 0 ? true : null;
  }
}

/** Catenary overhead power/telecom cable between two 3D points (supports sloped spans). */
function wireGeometry(a, b, sag, radius = 0.024) {
  const SEGMENTS = 10;
  const SIDES = 3;
  const [ax, ay, az] = a;
  const [bx, by, bz] = b;
  const dx = bx - ax;
  const dz = bz - az;
  const flat = Math.hypot(dx, dz) || 1;
  const k = 4 * Math.atanh(Math.min((2 * sag) / flat, 0.9));
  const amp = sag / (Math.cosh(k / 2) - 1);
  const drop = (t) => amp * (Math.cosh(k * (t - 0.5)) - Math.cosh(k / 2));
  const sx = dz / flat;
  const sz = -dx / flat;
  const position = [];
  const normal = [];
  const uv = [];
  const index = [];
  for (let i = 0; i <= SEGMENTS; i++) {
    const t = i / SEGMENTS;
    const cx = ax + dx * t;
    const cy = ay + (by - ay) * t + drop(t);
    const cz = az + dz * t;
    for (let s = 0; s < SIDES; s++) {
      const angle = (s / SIDES) * Math.PI * 2;
      const nx = Math.cos(angle) * sx;
      const ny = Math.sin(angle);
      const nz = Math.cos(angle) * sz;
      position.push(cx + nx * radius, cy + ny * radius, cz + nz * radius);
      normal.push(nx, ny, nz);
      uv.push(t, s / SIDES);
    }
  }
  for (let i = 0; i < SEGMENTS; i++) {
    for (let s = 0; s < SIDES; s++) {
      const a0 = i * SIDES + s;
      const a1 = i * SIDES + ((s + 1) % SIDES);
      const b0 = a0 + SIDES;
      const b1 = a1 + SIDES;
      index.push(a0, a1, b0, a1, b1, b0);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geometry.setIndex(index);
  return geometry;
}

/**
 * Adaptive 3D terrain mesh covering the flat lowland Stack basin (z <= 136) and the sculpted
 * ~50 m hillside across the commercial & residential districts (z > 136) out to ±12,000 m.
 */
function buildHillsideTerrainGeometry() {
  const { positions, uvs, indices } = buildHillsideTerrainMeshData();
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  geom.computeVertexNormals();
  return geom;
}

/** Procedural simulated green lawn turf texture (mottled grass patches + fine blades). */
function createSimulatedGrassTexture(seed = 0x2a9f41, repeat = 1) {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = '#4e7738';
  g.fillRect(0, 0, 256, 256);
  const prng = mulberry32(seed);
  for (let i = 0; i < 90; i++) {
    const x = prng() * 256;
    const y = prng() * 256;
    const r = 10 + prng() * 28;
    g.fillStyle = prng() < 0.5 ? 'rgba(98, 146, 66, 0.24)' : 'rgba(54, 92, 38, 0.22)';
    g.beginPath();
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fill();
  }
  for (let i = 0; i < 2400; i++) {
    const x = prng() * 256;
    const y = prng() * 256;
    g.fillStyle = prng() < 0.45 ? 'rgba(122, 168, 78, 0.35)' : 'rgba(42, 74, 30, 0.32)';
    g.fillRect(x, y, 1.5, 3 + prng() * 3.5);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  if (repeat !== 1) tex.repeat.set(repeat, repeat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/**
 * Extrudes a watertight curved & sloped rectangular ribbon (carriageway, sidewalk, curb, stripe)
 * along `sampleCenter(t) -> { x, y, z, tx, tz }` with seamless arc-length UV tiling.
 */
function ribbonBoxGeometry(sampleCenter, t0, t1, stepLen, {
  offset = 0,
  width = 1.0,
  yBottom = -0.15,
  yTop = 0.10,
  tileW = 0,
  tileL = 0,
  followCrossTerrain = false,
}) {
  const span = Math.abs(t1 - t0);
  if (span < 0.25) return null;
  const steps = Math.max(2, Math.ceil(span / stepLen));
  const uL = offset - width * 0.5;
  const uR = offset + width * 0.5;
  const h = yTop - yBottom;

  const rings = [];
  let arc = 0;
  let prev = null;
  for (let i = 0; i <= steps; i++) {
    const t = t0 + ((t1 - t0) * i) / steps;
    const c = sampleCenter(t);
    if (prev) {
      arc += Math.hypot(c.x - prev.x, c.y - prev.y, c.z - prev.z);
    }
    prev = c;
    // Right-hand horizontal normal to tangent (tx, tz) in Y-up coords: (tz, -tx)
    //Wait: for +Z road (tx=0, tz=1), +X is East -> normal = (tz, -tx) = (1, 0)!
    //For +X road (tx=1, tz=0), +Z is South -> let's use normal = (tz, -tx) which is (0, -1), or consistent right-hand (tz, -tx).
    const nx = c.tz;
    const nz = -c.tx;
    const xL = c.x + nx * uL;
    const zL = c.z + nz * uL;
    const xR = c.x + nx * uR;
    const zR = c.z + nz * uR;
    const baseYL = followCrossTerrain ? terrainHeightAt(xL, zL) : c.y;
    const baseYR = followCrossTerrain ? terrainHeightAt(xR, zR) : c.y;
    rings.push({
      xL, zL, yLt: baseYL + yTop, yLb: baseYL + yBottom,
      xR, zR, yRt: baseYR + yTop, yRb: baseYR + yBottom,
      arc,
    });
  }

  const pos = [];
  const uv = [];
  const idx = [];
  const uScale = tileW > 0 ? width / tileW : 1;
  const vAt = (a) => (tileL > 0 ? a / tileL : a / Math.max(span, 1));
  const hScale = tileW > 0 ? h / tileW : 1;

  const pushQuad = (p0, p1, p2, p3, u0, v0, u1, v1) => {
    const base = pos.length / 3;
    pos.push(...p0, ...p1, ...p2, ...p3);
    uv.push(u0, v0, u1, v0, u1, v1, u0, v1);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };

  for (let i = 0; i < steps; i++) {
    const A = rings[i];
    const B = rings[i + 1];
    const v0 = vAt(A.arc);
    const v1 = vAt(B.arc);

    // Top face (upward normal: A.L -> A.R -> B.R -> B.L? Let's verify winding in right-handed Y-up!)
    // For +Z road: A=(z=0), B=(z=1), L=(x=-1), R=(x=+1).
    // Vector1 = A.R - A.L = (+2, 0, 0). Vector2 = B.R - A.L = (+2, 0, +1).
    // (+2,0,0) x (+2,0,+1) = (0, -2, 0) -> DOWNWARD!
    // Whereas A.L -> B.L -> B.R -> A.R:
    // Vector1 = B.L - A.L = (0, 0, +1). Vector2 = B.R - A.L = (+2, 0, +1).
    // (0,0,1) x (2,0,1) = (0, +2, 0) -> UPWARD (+Y)!!
    pushQuad(
      [A.xL, A.yLt, A.zL],
      [B.xL, B.yLt, B.zL],
      [B.xR, B.yRt, B.zR],
      [A.xR, A.yRt, A.zR],
      0, v0, uScale, v1,
    );

    // Left outer wall (-normal): A.Lb -> B.Lb -> B.Lt -> A.Lt
    // (0,0,1) x (0,1,1) = (-1, 0, 0) (-X outward)!
    pushQuad(
      [A.xL, A.yLb, A.zL],
      [B.xL, B.yLb, B.zL],
      [B.xL, B.yLt, B.zL],
      [A.xL, A.yLt, A.zL],
      0, v0, hScale, v1,
    );

    // Right outer wall (+normal): B.Rb -> A.Rb -> A.Rt -> B.Rt
    // (0,0,-1) x (0,1,-1) = (+1, 0, 0) (+X outward)!
    pushQuad(
      [B.xR, B.yRb, B.zR],
      [A.xR, A.yRb, A.zR],
      [A.xR, A.yRt, A.zR],
      [B.xR, B.yRt, B.zR],
      0, v1, hScale, v0,
    );
  }

  // Start & end end-caps
  const F = rings[0];
  pushQuad(
    [F.xR, F.yRb, F.zR],
    [F.xL, F.yLb, F.zL],
    [F.xL, F.yLt, F.zL],
    [F.xR, F.yRt, F.zR],
    0, 0, uScale, hScale,
  );
  const L = rings[steps];
  pushQuad(
    [L.xL, L.yLb, L.zL],
    [L.xR, L.yRb, L.zR],
    [L.xR, L.yRt, L.zR],
    [L.xL, L.yLt, L.zL],
    0, 0, uScale, hScale,
  );

  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

// 95.2 m = 28 * 3.4 m, an exact multiple of promenade stone paver repeat so 96 m chunk joints stay seamless
function subdivideSpans(intervals, maxSpan = 95.2) {
  if (!maxSpan || maxSpan <= 0) return intervals;
  const out = [];
  for (const [a, b] of intervals) {
    const len = b - a;
    if (len <= maxSpan * 1.12) {
      out.push([a, b]);
    } else {
      const parts = Math.max(2, Math.ceil(len / maxSpan));
      const step = len / parts;
      for (let i = 0; i < parts; i++) {
        out.push([a + i * step, i === parts - 1 ? b : a + (i + 1) * step]);
      }
    }
  }
  return out;
}

function subtractSpans(t0, t1, cuts, maxSpan = 95.2) {
  let intervals = [[t0, t1]];
  for (const [c0, c1] of cuts) {
    const next = [];
    for (const [a, b] of intervals) {
      if (c1 <= a || c0 >= b) {
        next.push([a, b]);
      } else {
        if (c0 > a + 0.5) next.push([a, c0]);
        if (c1 < b - 0.5) next.push([c1, b]);
      }
    }
    intervals = next;
  }
  return subdivideSpans(intervals, maxSpan);
}

// ------------------------------------------------------------------ plot clearances
function insideAnyPlotPlaza(x, z, pad = 6) {
  if (Math.abs(x) < 150 + pad && z > -115 - pad && z < 135 + pad) return true;
  for (let i = 1; i < PLOTS.length; i++) {
    const p = PLOTS[i];
    const isLargePlot = i === 1 || i === 2 || i === 9;
    const halfW = isLargePlot ? 130 : 120;
    const halfD = isLargePlot ? 83 : 77;
    if (Math.abs(x - p.x) < halfW + pad && Math.abs(z - p.z) < halfD + pad) return true;
  }
  if (insidePcgExclusionZone(x, z, pad)) return true;
  return false;
}

function createMaterialLibrary({ webMode = false, applyInteriorMapping = null } = {}) {
  const std = (name, props) => new Bucket(new THREE.MeshStandardMaterial({ name, ...props }));
  const stdPbr = (name, pbr, extra = {}) => std(name, {
    map: pbr.map,
    normalMap: pbr.normalMap,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughnessMap: pbr.roughnessMap,
    roughness: 1.0,
    ...extra,
  });

  // 1. Pure Residential Claddings (512x512 PBR normalMap + roughnessMap, zero 2D painted fake windows!)
  const lightDefs = [
    { hex: 0xede8de, style: 'plaster' },
    { hex: 0xe3dcd0, style: 'siding' },
    { hex: 0xd5ccc0, style: 'siding' },
    { hex: 0xdfd4c3, style: 'plaster' },
  ];
  const houseLightWalls = lightDefs.map((d, i) =>
    stdPbr(`house_light_${i}`, createWallCladdingPBR({ baseHex: d.hex, style: d.style, seed: 11 + i * 37 })),
  );

  const houseSlitWalls = [0xf0ece4, 0xd8d2c7].map((hex, i) =>
    stdPbr(`house_slit_${i}`, createWallCladdingPBR({ baseHex: hex, style: 'plaster', seed: 211 + i * 53 })),
  );

  const darkDefs = [
    { hex: 0x363a40, style: 'siding' },
    { hex: 0x4a6fa5, style: 'siding' },
    { hex: 0x7b756b, style: 'siding' },
  ];
  const houseDarkWalls = darkDefs.map((d, i) =>
    stdPbr(`house_dark_${i}`, createWallCladdingPBR({ baseHex: d.hex, style: 'siding', seed: 401 + i * 71 }), { metalness: 0.08 }),
  );

  const houseTileWalls = [0xc9c4bc, 0xb2ada4].map((hex, i) =>
    stdPbr(`house_tile_${i}`, createWallCladdingPBR({ baseHex: hex, style: 'concrete', seed: 607 + i * 43 })),
  );
  const woodAccentWall = stdPbr(
    'wood_accent_wall',
    createWallCladdingPBR({ baseHex: 0xc88a55, style: 'wood_warm', seed: 733 }),
  );
  const washikiLower = stdPbr(
    'washiki_lower',
    createWallCladdingPBR({ baseHex: 0x8a6142, style: 'yakisugi', seed: 829 }),
  );
  const shikkuiWall = stdPbr(
    'shikkui_wall',
    createWallCladdingPBR({ baseHex: 0xf1ece1, style: 'plaster', seed: 941 }),
  );

  // 2. Commercial Upper-Storey Architectural Concrete & Mortar Plaster Walls (`水泥灰墙・モルタル仕上げ`)
  const commPalette = [
    { baseHex: 0xf7f2e7, accentHex: null },
    { baseHex: 0xe6f1fa, accentHex: null },
    { baseHex: 0xeef5e6, accentHex: null },
    { baseHex: 0xfaebd2, accentHex: null },
    { baseHex: 0xdbe3eb, accentHex: null },
  ];
  const commUppers = commPalette.map((p, i) =>
    stdPbr(
      `comm_upper_${i}`,
      createWallCladdingPBR({ baseHex: p.baseHex, style: 'concrete', seed: 1009 + i * 97 }),
    ),
  );
  // Varied Japanese apartment mansion concrete/mortar palette: warm beige (米色), deep brown (深棕色),
  // matte charcoal-black (深灰黑), and architectural off-white/grey (白色/浅灰) — zero small tiles!
  const mansionPalette = [
    0xf2e4cc, // warm cream beige (米色)
    0x9a6d4f, // warm cinnamon brown (暖棕)
    0x64788e, // clean steel slate-blue (青灰)
    0xf6f3ec, // crisp architectural white (白色)
    0xe5d3b7, // sunny sand-beige (暖米)
    0x855f48, // toasted cedar brown (栗棕)
    0x566c8a, // bright slate indigo (藍灰)
    0xd5d8dc, // airy concrete grey (浅灰)
    0x7692b0, // clear sky-slate (晴空青灰)
    0x4e74a1, // crisp cerulean-slate (紺青)
    0xd48e70, // bright terracotta clay (弁柄土)
  ];
  const mansionWalls = mansionPalette.map((hex, i) => {
    const b = stdPbr(
      `mansion_wall_${i}`,
      createWallCladdingPBR({ baseHex: hex, style: 'concrete', seed: 1409 + i * 83 }),
    );
    b._swatchColor = new THREE.Color(hex);
    return b;
  });

  // 3. True 3D Recessed Window Panes (Single-quad 3D Parallax Interior Mapping)
  const windowUnlit = std('window_unlit', {
    map: createUnlitWindowTexture({ style: 'curtain' }),
    roughness: 0.06,
    metalness: 0.14,
  });
  if (applyInteriorMapping) applyInteriorMapping(windowUnlit.material, 'unlit_curtain');

  const windowUnlitBlinds = std('window_unlit_blinds', {
    map: createUnlitWindowTexture({ style: 'blinds' }),
    roughness: 0.06,
    metalness: 0.14,
  });
  if (applyInteriorMapping) applyInteriorMapping(windowUnlitBlinds.material, 'unlit_blinds');

  const makeLitWin = (name, variant) => {
    const set = createLitWindowTextureSet(variant);
    const b = std(name, {
      map: set.map,
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0,
      roughness: 0.08,
      metalness: 0.08,
    });
    if (applyInteriorMapping) applyInteriorMapping(b.material, variant);
    return b;
  };
  const windowLitWarm = makeLitWin('window_lit_warm', 'living_warm');
  const windowLitAmber = makeLitWin('window_lit_amber', 'amber_shoji');
  const windowLitOffice = makeLitWin('window_lit_office', 'office_cool');
  const windowLitModern = makeLitWin('window_lit_modern', 'modern_led');

  // 4. Shared 3D Ground-Floor Shop Interior Palette + Clear Physical Storefront Glass
  const shopGlass = webMode
    ? std('shop_glass', {
        color: 0xd8e8f2,
        roughness: 0.05,
        metalness: 0.18,
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
      })
    : new Bucket(new THREE.MeshPhysicalMaterial({
        name: 'shop_glass',
        color: 0xeaf2f7,
        roughness: 0.015,
        metalness: 0.0,
        transmission: 0.96,
        ior: 1.50,
      }));
  const shop3dPlasterWarm = std('shop3d_plaster_warm', { color: 0xdab890, emissive: 0xd9a05b, emissiveIntensity: 0, roughness: 0.84 });
  const shop3dPlasterCream = std('shop3d_plaster_cream', { color: 0xede2ce, emissive: 0xe3be86, emissiveIntensity: 0, roughness: 0.82 });
  const shop3dPlasterCool = std('shop3d_plaster_cool', { color: 0xe0ebf5, emissive: 0xd8e8f5, emissiveIntensity: 0, roughness: 0.76 });
  const shop3dWoodDark = std('shop3d_wood_dark', { color: 0x825b3d, emissive: 0x6b4728, emissiveIntensity: 0, roughness: 0.52 });
  const shop3dWoodWarm = std('shop3d_wood_warm', { color: 0xba8754, emissive: 0xb57b42, emissiveIntensity: 0, roughness: 0.56 });
  const shop3dFloorDark = std('shop3d_floor_dark', { color: 0x87725c, roughness: 0.32 });
  const shop3dFloorLight = std('shop3d_floor_light', { color: 0xd8d5ce, emissive: 0xc7d2dc, emissiveIntensity: 0, roughness: 0.20 });
  const shop3dCeilWood = std('shop3d_ceil_wood', { color: 0xa47d54, emissive: 0xa6743c, emissiveIntensity: 0, roughness: 0.78 });
  const shop3dCeilWhite = std('shop3d_ceil_white', { color: 0xf0f2f4, emissive: 0xe8e4da, emissiveIntensity: 0, roughness: 0.75 });
  const shop3dMetalDark = std('shop3d_metal_dark', { color: 0x4f5866, roughness: 0.30, metalness: 0.85 });
  const shop3dGoodsRed = std('shop3d_goods_red', { color: 0xf0584d, roughness: 0.48 });
  const shop3dGoodsBlue = std('shop3d_goods_blue', { color: 0x4a9cf0, roughness: 0.48 });
  const shop3dGoodsOchre = std('shop3d_goods_ochre', { color: 0xf5c442, roughness: 0.48 });
  const shop3dGoodsGreen = std('shop3d_goods_green', { color: 0x48c47a, roughness: 0.48 });
  const shop3dMenuPlaque = std('shop3d_menu_plaque', { color: 0xeadab7, roughness: 0.82 });
  const shop3dLampWarm = std('shop3d_lamp_warm', {
    color: 0xfff3de, emissive: 0xffd792, emissiveIntensity: 0, roughness: 0.15,
  });
  const shop3dLampAmber = std('shop3d_lamp_amber', {
    color: 0xffe7bd, emissive: 0xffbf67, emissiveIntensity: 0, roughness: 0.25,
  });
  const shop3dLampCool = std('shop3d_lamp_cool', {
    color: 0xf7fdff, emissive: 0xedf8ff, emissiveIntensity: 0, roughness: 0.20,
  });
  const shop3dCoolerGlow = std('shop3d_cooler_glow', {
    color: 0xd7eeff, emissive: 0xbfe7ff, emissiveIntensity: 0, roughness: 0.25,
  });

  // Clamped 3D Shop Fascia Signboards
  let fasciaCounter = 0;
  const makeFascia = (cfg) => {
    const set = createShopFasciaSignSet(cfg);
    return std(`shop_fascia_${fasciaCounter++}`, {
      map: set.map,
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: cfg.backlit === false ? 0 : 0.18,
      roughness: cfg.backlit === false ? 0.72 : 0.42,
    });
  };
  const fasciasIzakaya = [
    makeFascia({ bg: '#734d34', fg: '#fff7e6', text: '居酒屋 八重', sub: '炭火焼・地酒・肴', border: '#b38350', backlit: false }),
    makeFascia({ bg: '#d63f35', fg: '#fff9ed', text: '旬菜酒場 まる屋', sub: 'おでん・串焼き', border: '#7d2620' }),
    makeFascia({ bg: '#2e62a3', fg: '#f7f4ec', text: '炭火焼鳥 とり源', sub: '備長炭使用', border: '#1f416e' }),
    makeFascia({ bg: '#f5ecda', fg: '#6b3e22', text: '炉端焼 磯舟', sub: '直送鮮魚・日本酒', border: '#a37245', backlit: false }),
    makeFascia({ bg: '#c94338', fg: '#fff8ea', text: '鉄板お好み 鶴橋亭', sub: 'ねぎ焼・焼きそば', border: '#6b231d' }),
    makeFascia({ bg: '#2e876d', fg: '#f7fff8', text: 'おばんざい 小春', sub: '季節料理・銘酒', border: '#1f5e4b' }),
    makeFascia({ bg: '#5a5085', fg: '#fff6e0', text: '串揚げ・酒処 瓢箪', sub: '揚げたて創作串', border: '#3d345c' }),
  ];
  const fasciasRamen = [
    makeFascia({ bg: '#e33b2e', fg: '#fff8e8', text: '中華そば 一番軒', sub: '自家製麺・支那そば', border: '#8a2219' }),
    makeFascia({ bg: '#8a5d3b', fg: '#fff6e4', text: '手打蕎麦 薮久', sub: '石臼挽き二八蕎麦', border: '#5c3c24', backlit: false }),
    makeFascia({ bg: '#f2b730', fg: '#2b2012', text: '濃厚鶏白湯 麺屋湊', sub: '特製つけ麺・餃子', border: '#b37a12' }),
    makeFascia({ bg: '#3263a8', fg: '#f7f5ee', text: '讃岐うどん 瀬戸内庵', sub: '揚げたて天ぷら', border: '#1f4170' }),
    makeFascia({ bg: '#d43d33', fg: '#fff9f0', text: '担々麺・点心 紅蘭', sub: '本格四川料理', border: '#75201b' }),
    makeFascia({ bg: '#faf4e6', fg: '#33281e', text: '更科蕎麦 満月庵', sub: '鴨南蛮・天ざる', border: '#9c7852', backlit: false }),
  ];
  const fasciasKissaten = [
    makeFascia({ bg: '#2c8266', fg: '#fff4d4', text: '自家焙煎 珈琲琥珀', sub: 'COFFEE & TOAST', border: '#1e5c48' }),
    makeFascia({ bg: '#e87a35', fg: '#fffaf0', text: '焼きたて 麦の穂パン', sub: 'BAKERY & CAFE', border: '#a34d1d' }),
    makeFascia({ bg: '#855844', fg: '#fff4df', text: '純喫茶 すずらん', sub: 'SINCE 1978', border: '#5c3b2c' }),
    makeFascia({ bg: '#3f76b0', fg: '#fff9ee', text: '洋菓子 パティスリー栞', sub: 'CAKE & TARTE', border: '#274d78' }),
    makeFascia({ bg: '#b07b4f', fg: '#fff9ec', text: '紅茶専門店 カムパネルラ', sub: 'TEA SALON & SCONE', border: '#7d5432' }),
    makeFascia({ bg: '#f7f2e4', fg: '#246648', text: '甘味茶房 みどりや', sub: '抹茶パフェ・あんみつ', border: '#4da378' }),
    makeFascia({ bg: '#c94c40', fg: '#fff5e2', text: 'ジャズ喫茶 木馬館', sub: 'VINYL & ESPRESSO', border: '#7a2b23' }),
  ];
  const fasciasPharmacy = [
    makeFascia({ bg: '#1ea875', fg: '#ffffff', text: '処方箋 あおば薬局', sub: 'くすり・日用品・調剤', border: '#e3ebe7' }),
    makeFascia({ bg: '#287fd6', fg: '#ffffff', text: 'くらしの店 毎日屋', sub: '青果・精肉・日配品', border: '#e6eef5' }),
    makeFascia({ bg: '#419c53', fg: '#fffbef', text: '漢方・自然薬 仁生堂', sub: '健康相談・処方調剤', border: '#c5e0ca' }),
    makeFascia({ bg: '#eb6142', fg: '#ffffff', text: 'フラワーショップ 花音', sub: '生花・鉢物・ブーケ', border: '#f5e2dc' }),
    makeFascia({ bg: '#3278bf', fg: '#ffffff', text: '白百合クリーニング', sub: 'しみ抜き・当日仕上', border: '#d8e6f5' }),
    makeFascia({ bg: '#3b8ca8', fg: '#fffaf0', text: '鮮魚・惣菜 魚辰商店', sub: '朝獲れ地魚・刺身', border: '#cde4ec' }),
  ];
  const fasciasBookstore = [
    makeFascia({ bg: '#3a669c', fg: '#fff6e0', text: '古書・文具 松栄堂', sub: 'BOOKS & STATIONERY', border: '#24456e' }),
    makeFascia({ bg: '#5a9155', fg: '#fffcf2', text: '本と雑貨 すずらん堂', sub: '新刊・文庫・万年筆', border: '#386335' }),
    makeFascia({ bg: '#c45143', fg: '#fff6e6', text: '画材・額縁 彩雲堂', sub: 'ART SUPPLY & GALLERY', border: '#7d2f26' }),
    makeFascia({ bg: '#446385', fg: '#fff0bf', text: '時計・眼鏡 精工舎', sub: 'WATCH & OPTICAL', border: '#2a4159' }),
    makeFascia({ bg: '#3a8c82', fg: '#fffaf0', text: 'レコード＆古本 風待舎', sub: 'USED RECORDS & BOOKS', border: '#245e57' }),
    makeFascia({ bg: '#f7f0e2', fg: '#332b24', text: '生活器・陶器 暮らしの器', sub: 'CERAMICS & CRAFT', border: '#a3896e', backlit: false }),
  ];
  const _fasciaPoolSeq = new WeakMap();
  const pickFascia = (pool) => {
    const cur = _fasciaPoolSeq.get(pool) ?? 0;
    _fasciaPoolSeq.set(pool, cur + 1);
    return pool[cur % pool.length];
  };
  const fasciasAll = [
    ...fasciasIzakaya,
    ...fasciasRamen,
    ...fasciasKissaten,
    ...fasciasPharmacy,
    ...fasciasBookstore,
  ];

  const makeKonbiniMat = (name, set, roughness = 0.38) => std(name, {
    map: set.map,
    emissive: 0xffffff,
    emissiveMap: set.emissiveMap,
    emissiveIntensity: 0.25,
    roughness,
  });
  const konbiniFasciaLawson = makeKonbiniMat('konbini_fascia_lawson', createKonbiniFasciaSet('lawson'));
  const konbiniFasciaFamima = makeKonbiniMat('konbini_fascia_famima', createKonbiniFasciaSet('famima'));
  const konbiniPylonLawson = makeKonbiniMat('konbini_pylon_lawson', createKonbiniPylonSet('lawson'));
  const konbiniPylonFamima = makeKonbiniMat('konbini_pylon_famima', createKonbiniPylonSet('famima'));

  const polePlaqueDefs = [
    { ward: 'すずらん坂一丁目', num: '12', sub: '山手地区' },
    { ward: 'すずらん坂一丁目', num: '15', sub: '山手地区' },
    { ward: 'すずらん坂二丁目', num: '4', sub: '丘の上地区' },
    { ward: '本町三丁目', num: '9', sub: '中央地区' },
  ];
  const polePlaques = polePlaqueDefs.map((cfg, i) => std(`pole_plaque_${i}`, {
    map: createPolePlaqueTexture(cfg),
    roughness: 0.34,
    metalness: 0.16,
  }));
  const poleReflector = std('pole_reflector', {
    map: createPoleReflectorTexture(),
    roughness: 0.42,
    metalness: 0.12,
  });

  const flagDefs = [
    { bg: '#f5f0e3', accent: '#1d5c42', fg: '#183b2c', title: 'すずらん坂', subtitle: 'SUZURAN HILL' },
    { bg: '#f7f2e7', accent: '#a82c24', fg: '#821e18', title: '歓迎・商店街', subtitle: 'WELCOME' },
    { bg: '#1e3554', accent: '#c9a14a', fg: '#f7f2e6', title: 'すずらん街', subtitle: 'SHOPPING AVE' },
    { bg: '#f6efe0', accent: '#b87624', fg: '#2b2520', title: '山手大感謝祭', subtitle: '本町振興組合' },
  ];
  const streetFlags = flagDefs.map((cfg, i) => std(`street_flag_${i}`, {
    map: createStreetFlagTexture(cfg),
    roughness: 0.84,
  }));

  const signConfigs = [
    { bg: '#b83227', fg: '#fff8eb', text: '居酒屋', sub: '炭火・地酒' },
    { bg: '#f4ede0', fg: '#1e2b3c', text: '珈琲館', sub: '自家焙煎' },
    { bg: '#1b6e50', fg: '#ffffff', text: '処方箋', sub: '調剤薬局' },
    { bg: '#e0ad2f', fg: '#1d1c1a', text: '中華そば', sub: '手打麺' },
    { bg: '#22385e', fg: '#f5f2e9', text: '古書堂', sub: '新刊・古本' },
    { bg: '#d45c28', fg: '#ffffff', text: '焼きたて', sub: 'ベーカリー' },
    { bg: '#f2efe8', fg: '#9e2620', text: '手打蕎麦', sub: 'うどん' },
    { bg: '#296885', fg: '#ffffff', text: '歯科医院', sub: '小児・矯正' },
    { bg: '#2b1f1a', fg: '#f5d996', text: '炭火焼肉', sub: 'ホルモン' },
    { bg: '#ebe5d8', fg: '#2e4a3e', text: '美容室', sub: 'HAIR SALON' },
    { bg: '#1f5482', fg: '#ffffff', text: '白洋舎', sub: 'クリーニング' },
    { bg: '#2e5e36', fg: '#fff8e8', text: '青果鮮魚', sub: '八百屋' },
    { bg: '#9e2c22', fg: '#fff6e2', text: 'お好み焼', sub: '鉄板焼' },
    { bg: '#f0ece4', fg: '#1d324a', text: '理容室', sub: 'BARBER' },
    { bg: '#3b4a38', fg: '#f5efe2', text: '和菓子司', sub: '茶房・甘味' },
    { bg: '#283340', fg: '#f2e8cf', text: '不動産', sub: '賃貸・売買' },
    { bg: '#5e2338', fg: '#fff5e6', text: '洋菓子店', sub: 'PATISSERIE' },
    { bg: '#1a3b34', fg: '#e8d39a', text: '宇治銘茶', sub: '日本茶専門' },
    { bg: '#f5efe2', fg: '#263829', text: '生花・鉢物', sub: 'FLOWER' },
    { bg: '#30261e', fg: '#f5e4c3', text: '写真館', sub: 'STUDIO' },
    { bg: '#85291e', fg: '#fff6e0', text: '鰻・蒲焼', sub: '炭火活鰻' },
    { bg: '#1f2b3d', fg: '#f2dfad', text: '時計宝石', sub: 'WATCHES' },
    { bg: '#c96a24', fg: '#fffaf0', text: '洋食グリル', sub: 'オムライス' },
    { bg: '#254d6b', fg: '#ffffff', text: '眼科医院', sub: 'コンタクト' },
    { bg: '#3a2d44', fg: '#f6ebd8', text: '呉服・着物', sub: '染織工芸' },
    { bg: '#ece4d4', fg: '#5a281e', text: '落花生・豆', sub: '煎りたて' },
    { bg: '#1c3f2b', fg: '#fff7e6', text: '漢方薬局', sub: '煎じ薬・鍼灸' },
    { bg: '#731e22', fg: '#f7e5be', text: 'ワイン酒場', sub: 'BISTRO' },
    { bg: '#23272e', fg: '#f0c76e', text: 'ジャズ茶房', sub: 'COFFEE&BAR' },
    { bg: '#d99b26', fg: '#1e1915', text: 'とんかつ', sub: '黒豚ロース' },
    { bg: '#2d4059', fg: '#f5f2eb', text: '文具・万年筆', sub: '画材・紙' },
    { bg: '#4d3627', fg: '#fff4de', text: '陶器・漆器', sub: '和の暮らし' },
  ];
  const sleeveSigns = signConfigs.map((cfg, i) => {
    const set = createSleeveSignTextureSet(cfg);
    return std(`sleeve_sign_${i}`, {
      map: set.map,
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0.22,
      roughness: 0.42,
    });
  });

  const norenDefs = [
    { bg: '#2e62a8', fg: '#ffffff', chars: ['酒', '処', '八', '重'] },
    { bg: '#e03e32', fg: '#fffaf0', chars: ['中', '華', 'そ', 'ば'] },
    { bg: '#f7f0e2', fg: '#2e2924', chars: ['手', '打', '蕎', '麦'] },
    { bg: '#2e8f64', fg: '#ffffff', chars: ['茶', '房', '甘', '味'] },
  ];
  const norenAll = [];
  const norenSets = norenDefs.map((cfg, sIdx) =>
    cfg.chars.map((kanji, pIdx) => {
      const b = std(`noren_${sIdx}_${pIdx}`, {
        map: createNorenPanelTexture({ bg: cfg.bg, fg: cfg.fg, kanji, isFirst: pIdx === 0 }),
        roughness: 0.92,
      });
      norenAll.push(b);
      return b;
    }),
  );

  const makeArchBanner = (name, cfg) => {
    const set = createArchSignTextureSet(cfg);
    return std(name, {
      map: set.map,
      normalMap: set.normalMap,
      normalScale: new THREE.Vector2(0.65, 0.65),
      roughnessMap: set.roughnessMap,
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0.2,
      roughness: 1.0,
      metalness: 0.12,
    });
  };
  const shotengaiBanner = makeArchBanner('shotengai_banner', {
    bg: '#8c1d18', fg: '#fff8e8', text: 'すずらん坂本通り', sub: 'SUZURAN HILLSIDE PROMENADE', accent: '#e6c167',
  });
  const sideArchBanners = [
    makeArchBanner('arch_banner_ichibangai', {
      bg: '#1c3b5e', fg: '#fff8e8', text: '一番街通り', sub: 'ICHIBANGAI AVENUE', accent: '#d4af5a',
    }),
    makeArchBanner('arch_banner_yokocho', {
      bg: '#781d18', fg: '#ffeec8', text: 'ほろ酔い横丁', sub: 'LANTERN BAR ALLEY', accent: '#d9b05b',
    }),
    makeArchBanner('arch_banner_yanagi', {
      bg: '#1e4a38', fg: '#f7f3e6', text: '柳小路商店街', sub: 'YANAGI-KOJI STREET', accent: '#d4af5a',
    }),
    makeArchBanner('arch_banner_stack_mae', {
      bg: '#132a4a', fg: '#fff8ec', text: 'スタック前駅', sub: 'STACK-MAE STATION · すずらん坂口', accent: '#60a5fa',
    }),
  ];

  // Warm urban roof palette: ceramic/slate tones read as Japanese townhouses,
  // while restrained metalness keeps large roofs from looking like factory sheds.
  const kawaraDark = stdPbr('roof_kawara_dark', createRoofPBR({ baseHex: 0x4f5d6b, style: 'kawara' }), { metalness: 0.08 });
  const kawaraBrown = stdPbr('roof_kawara_brown', createRoofPBR({ baseHex: 0xa96b50, style: 'kawara' }), { metalness: 0.05 });
  const galvaCharcoal = stdPbr('roof_galva_charcoal', createRoofPBR({ baseHex: 0x59616a, style: 'galvalume' }), { metalness: 0.16 });
  const galvaNavy = stdPbr('roof_galva_navy', createRoofPBR({ baseHex: 0x426985, style: 'galvalume' }), { metalness: 0.14 });
  const galvaWhite = stdPbr('roof_galva_white', createRoofPBR({ baseHex: 0xe7e1d5, style: 'galvalume' }), { metalness: 0.10 });
  const galvaSilver = stdPbr('roof_galva_silver', createRoofPBR({ baseHex: 0xb9b8b1, style: 'galvalume' }), { metalness: 0.14 });
  const slateRoof = stdPbr('roof_slate', createRoofPBR({ baseHex: 0x666d75, style: 'slate' }));
  const slateWarm = stdPbr('roof_slate_warm', createRoofPBR({ baseHex: 0xc9b99f, style: 'slate' }));
  const solarRoof = stdPbr('roof_solar', createRoofPBR({ baseHex: 0x2f506f, style: 'solar' }), { metalness: 0.28 });

  const awningBurgundy = std('awning_burgundy', { color: 0xe03c35, roughness: 0.82 });
  const awningGreen = std('awning_green', { color: 0x2ea36f, roughness: 0.82 });
  const awningNavy = std('awning_navy', { color: 0x3272c9, roughness: 0.82 });
  const awningOchre = std('awning_ochre', { color: 0xf2b02c, roughness: 0.82 });

  const blockWall = stdPbr('block_wall', createBlockWallPBR(0x9c988e));
  const phys = (name, props) => new Bucket(new THREE.MeshPhysicalMaterial({ name, ...props }));
  const acBody = std('ac_body', { map: createAcUnitTexture(), roughness: 0.62, metalness: 0.14 });
  const drainGrate = std('drain_grate', { map: createDrainGrateTexture(), roughness: 0.48, metalness: 0.62 });

  const trunk = stdPbr('tree_trunk', createBarkPBR(), { normalScale: new THREE.Vector2(1.0, 1.0) });
  const hedge = stdPbr('hedge_green', createHedgePBR(), { normalScale: new THREE.Vector2(1.15, 1.15) });
  // Solid volumetric anime clump foliage materials (ZERO flat alphaTest cutout cards!)
  const makeFoliage = (name, hex, roughness = 0.88) => std(name, {
    color: hex,
    roughness,
    metalness: 0.0,
  });
  // Realistic natural Japanese botanical greens inspired by forest-scene/src/toon.js (zero neon green!)
  const foliageFresh = makeFoliage('foliage_fresh', 0x4c7a3e, 0.88);
  const foliageWarm = makeFoliage('foliage_warm', 0xb55a34, 0.88);
  const foliagePine = makeFoliage('foliage_pine', 0x2a5743, 0.90);
  const foliageShrub = makeFoliage('foliage_shrub', 0x467346, 0.86);

  const chochinCore = std('chochin_core', {
    color: 0xfff6de,
    emissive: 0xffe29a,
    emissiveIntensity: 2.2,
    roughness: 0.22,
  });
  const makeChochin = (name, cfg) => {
    const set = createChochinTextureSet(cfg);
    if (webMode) {
      return std(name, {
        map: set.map,
        normalMap: set.normalMap,
        normalScale: new THREE.Vector2(0.85, 0.85),
        emissive: 0xffffff,
        emissiveMap: set.emissiveMap,
        emissiveIntensity: 0.30,
        roughness: 0.52,
      });
    }
    return phys(name, {
      map: set.map,
      normalMap: set.normalMap,
      normalScale: new THREE.Vector2(0.85, 0.85),
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0.22,
      transmission: 0.74,
      roughness: 0.44,
      ior: 1.28,
    });
  };
  const lanternReds = [
    makeChochin('lantern_red_0', { style: 'red', text: '居酒屋', sideText: '炭火焼' }),
    makeChochin('lantern_red_1', { style: 'red', text: '中華そば', sideText: '自家製麺' }),
    makeChochin('lantern_red_2', { style: 'red', text: 'やきとり', sideText: '地酒・肴' }),
  ];
  const lanternWarms = [
    makeChochin('lantern_warm_0', { style: 'warm', text: 'おでん', sideText: '旬菜酒場' }),
    makeChochin('lantern_warm_1', { style: 'warm', text: '手打蕎麦', sideText: '二八蕎麦' }),
  ];

  const carColors = [0xf2f0eb, 0xd8dde2, 0xe8c448, 0x5c8ab5, 0x282c32, 0xc94a3e, 0x86a68a];
  const carPalette = carColors.map((color, i) => phys(`kei_car_${i}`, {
    color,
    roughness: 0.18,
    metalness: 0.34,
    clearcoat: 1.0,
    clearcoatRoughness: 0.035,
  }));
  const carBodyInstanced = phys('kei_car_instanced', {
    color: 0xffffff,
    roughness: 0.18,
    metalness: 0.34,
    clearcoat: 1.0,
    clearcoatRoughness: 0.035,
  });
  const carGlass = webMode
    ? std('car_glass', {
        color: 0x1c2834,
        roughness: 0.06,
        metalness: 0.28,
      })
    : phys('car_glass', {
        color: 0xb8ccd8,
        roughness: 0.015,
        metalness: 0.0,
        transmission: 0.86,
        ior: 1.50,
      });
  const carClearLens = webMode
    ? std('car_clear_lens', {
        color: 0xeef5fc,
        roughness: 0.05,
        metalness: 0.16,
        transparent: true,
        opacity: 0.32,
        depthWrite: false,
      })
    : phys('car_clear_lens', {
        color: 0xeef5fc,
        roughness: 0.012,
        metalness: 0.0,
        transmission: 0.94,
        ior: 1.50,
      });
  const carTrimBlack = std('car_trim_black', {
    color: 0x14171b,
    roughness: 0.38,
    metalness: 0.10,
  });
  const carHeadlampOff = phys('car_headlamp_off', {
    color: 0xe2ebf2,
    roughness: 0.10,
    metalness: 0.85,
    clearcoat: 1.0,
    clearcoatRoughness: 0.03,
  });
  const carHeadlampOn = std('car_headlamp_on', {
    color: 0xfff8e8,
    emissive: 0xffe8ba,
    emissiveIntensity: 1.6,
    roughness: 0.14,
  });
  const carTaillampOff = phys('car_taillamp_off', {
    color: 0x9c1616,
    roughness: 0.14,
    metalness: 0.22,
    clearcoat: 0.95,
    clearcoatRoughness: 0.04,
  });
  const carTaillampOn = std('car_taillamp_on', {
    color: 0xe62922,
    emissive: 0xff2b1f,
    emissiveIntensity: 1.2,
    roughness: 0.18,
  });
  const carAmber = phys('car_amber', {
    color: 0xd95b08,
    roughness: 0.18,
    metalness: 0.15,
    clearcoat: 0.90,
    clearcoatRoughness: 0.04,
  });
  const keiPlateYellow = std('kei_plate_yellow', {
    map: createKeiLicensePlateTexture({ commercial: false }),
    roughness: 0.36,
    metalness: 0.12,
  });
  const keiPlateBlack = std('kei_plate_black', {
    map: createKeiLicensePlateTexture({ commercial: true }),
    roughness: 0.36,
    metalness: 0.12,
  });
  const carPlateWhite = std('car_plate_white', {
    map: createKeiLicensePlateTexture({ passengerWhite: true }),
    roughness: 0.36,
    metalness: 0.12,
  });

  // Shitamachi civic furniture, road markings, gutters, manholes, vending displays & tower materials
  const roadTomare = new Bucket(new THREE.MeshStandardMaterial({
    name: 'road_tomare',
    map: createRoadTomareTexture(),
    alphaTest: 0.35,
    roughness: 0.82,
    metalness: 0.02,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  }));
  const ditchSlab = stdPbr('ditch_slab', createSideDitchSlabPBR(), { roughness: 0.88, metalness: 0.03 });
  const manholeCover = stdPbr('manhole_cover', createManholeCoverPBR(), { roughness: 0.54, metalness: 0.58 });
  const stopSignFace = std('stop_sign_face', {
    map: createTrafficStopSignTexture(),
    roughness: 0.32,
    metalness: 0.12,
  });
  const parkingSignFace = std('parking_sign_face', {
    map: createParkingLotSignTexture(),
    roughness: 0.36,
    metalness: 0.10,
  });
  const postboxFront = std('postbox_front', {
    map: createPostboxFrontTexture(),
    roughness: 0.28,
    metalness: 0.16,
  });
  const busStopDisc = std('bus_stop_disc', {
    map: createBusStopDiscTexture(),
    roughness: 0.32,
    metalness: 0.14,
  });
  const busTimetable = std('bus_timetable', {
    map: createBusTimetableTexture(),
    roughness: 0.38,
    metalness: 0.08,
  });
  const noticePoster = std('notice_poster', {
    map: createNoticeboardPosterTexture(),
    roughness: 0.72,
    metalness: 0.02,
  });
  const electricMeter = std('electric_meter', {
    map: createElectricMeterTexture(),
    roughness: 0.42,
    metalness: 0.18,
  });

  const vendSetRed = createVendingDisplayTextureSet({ theme: 'red', seed: 1 });
  const vendSetBlue = createVendingDisplayTextureSet({ theme: 'blue', seed: 2 });
  const vendSetWhite = createVendingDisplayTextureSet({ theme: 'white', seed: 3 });
  const vendDispRed = std('vend_display_red', {
    map: vendSetRed.map,
    emissive: 0xffffff,
    emissiveMap: vendSetRed.emissiveMap,
    emissiveIntensity: 0.55,
    roughness: 0.24,
  });
  const vendDispBlue = std('vend_display_blue', {
    map: vendSetBlue.map,
    emissive: 0xffffff,
    emissiveMap: vendSetBlue.emissiveMap,
    emissiveIntensity: 0.55,
    roughness: 0.24,
  });
  const vendDispWhite = std('vend_display_white', {
    map: vendSetWhite.map,
    emissive: 0xffffff,
    emissiveMap: vendSetWhite.emissiveMap,
    emissiveIntensity: 0.55,
    roughness: 0.24,
  });
  const vendDisplays = { red: vendDispRed, blue: vendDispBlue, white: vendDispWhite };
  const vendDisplaysList = [vendDispRed, vendDispBlue, vendDispWhite];

  const standSigns = [0, 1, 2, 3].map((i) => {
    const set = createStandSignTextureSet(i);
    return std(`stand_sign_${i}`, {
      map: set.map,
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0.50,
      roughness: 0.30,
    });
  });

  const clockSet = createStationClockTextureSet();
  const stationClock = std('station_clock', {
    map: clockSet.map,
    emissive: 0xffffff,
    emissiveMap: clockSet.emissiveMap,
    emissiveIntensity: 0.45,
    roughness: 0.26,
  });
  const towerBeacon = std('tower_beacon', {
    color: 0xff2b2b,
    emissive: 0xff1e1e,
    emissiveIntensity: 0.85,
    roughness: 0.22,
  });
  const safetyOrange = std('safety_orange', {
    color: 0xea580c,
    roughness: 0.28,
    metalness: 0.14,
  });
  const mirrorChrome = std('mirror_chrome', {
    color: 0xeef2f6,
    roughness: 0.06,
    metalness: 0.94,
  });
  const benchBlue = std('bench_blue', {
    color: 0x1e64b4,
    roughness: 0.44,
    metalness: 0.08,
  });
  const futonFabrics = [
    std('futon_crimson', { color: 0xb83238, roughness: 0.88 }),
    std('futon_indigo', { color: 0x284b7a, roughness: 0.88 }),
    std('futon_ochre', { color: 0xc98a2c, roughness: 0.88 }),
    std('futon_sage', { color: 0x3b7a57, roughness: 0.88 }),
  ];

  const promenadePaver = stdPbr('promenade_paver', createPromenadePaverPBR());
  const ivoryStone = stdPbr(
    'ivory_stone',
    createWallCladdingPBR({ baseHex: 0xf4efe4, style: 'plaster', seed: 1301 }),
    { roughness: 0.58 },
  );
  const warmTravertine = stdPbr(
    'warm_travertine',
    createWallCladdingPBR({ baseHex: 0xd6d1c8, style: 'concrete', seed: 1327 }),
    { roughness: 0.78 },
  );
  const charcoalGranite = stdPbr(
    'charcoal_granite',
    createWallCladdingPBR({ baseHex: 0x565a60, style: 'concrete', seed: 1361 }),
    { metalness: 0.04, roughness: 0.84 },
  );
  const kaniRed = phys('kani_red', {
    color: 0xd11d15,
    roughness: 0.16,
    metalness: 0.05,
    clearcoat: 0.96,
    clearcoatRoughness: 0.05,
  });
  const dragonJade = phys('dragon_jade', {
    color: 0x168a52,
    roughness: 0.18,
    metalness: 0.08,
    clearcoat: 0.92,
    clearcoatRoughness: 0.06,
  });
  const gyozaCrust = std('gyoza_crust', { color: 0xba6a26, roughness: 0.54 });
  const kaniCream = std('kani_cream', { color: 0xf6efe0, roughness: 0.32, metalness: 0.04 });
  const kaniGold = std('kani_gold', { color: 0xe0b34c, roughness: 0.24, metalness: 0.74 });
  const canopyCrimson = std('canopy_crimson', { color: 0xa61c16, roughness: 0.68 });
  const fuguGlow = webMode
    ? std('fugu_glow', {
        color: 0xfff0cc,
        emissive: 0xffc86b,
        emissiveIntensity: 0.42,
        roughness: 0.46,
      })
    : phys('fugu_glow', {
        color: 0xfff0cc,
        emissive: 0xffc86b,
        emissiveIntensity: 0.32,
        transmission: 0.72,
        roughness: 0.38,
        ior: 1.28,
      });
  const marqueeBulb = std('marquee_bulb', {
    color: 0xfff6e0,
    emissive: 0xffd280,
    emissiveIntensity: 1.8,
    roughness: 0.18,
  });
  const coveGlowSet = createCoveGlowTextureSet();
  const coveWarm = std('cove_warm', {
    map: coveGlowSet.map,
    emissive: 0xffffff,
    emissiveMap: coveGlowSet.emissiveMap,
    emissiveIntensity: 0.35,
    roughness: 0.55,
  });

  const ohshoSet = createOhshoLanternStackSet();
  const ohshoLantern = webMode
    ? std('ohsho_lantern', {
        map: ohshoSet.map,
        emissive: 0xffffff,
        emissiveMap: ohshoSet.emissiveMap,
        emissiveIntensity: 0.38,
        roughness: 0.50,
      })
    : phys('ohsho_lantern', {
        map: ohshoSet.map,
        emissive: 0xffffff,
        emissiveMap: ohshoSet.emissiveMap,
        emissiveIntensity: 0.30,
        transmission: 0.70,
        roughness: 0.42,
        ior: 1.28,
      });

  const dotonboriFasciaDefs = [
    { style: 'ivory_sumi', text: 'かに道楽', badge: '本店', sub: 'KANI DORAKU · 活かに会席', seal: '道楽' },
    { style: 'lacquer_gold', text: '鉄板神社 総本店', sub: 'TEPPAN JINJYA · 黒毛和牛串焼', seal: '神社' },
    { style: 'crimson_gold', text: '本家 大たこ', sub: 'HONKE ŌTAKO · 名物たこ焼', seal: '本家' },
    { style: 'chibo_neon', text: 'お好み焼 千房', sub: 'OKONOMIYAKI CHIBO · 鉄板焼', seal: '千房' },
    { style: 'ivory_sumi', text: '名代 ふぐ料理 玄品', badge: '本店', sub: 'TORA-FUGU KAISEKI · てっちり', seal: '玄品' },
    { style: 'crimson_gold', text: '元祖串かつ だるま', sub: 'KUSHIKATSU DARUMA · 二度漬け禁止', seal: '元祖' },
    { style: 'lacquer_gold', text: '鮨・割烹 橘本陣', sub: 'OMAKASE SUSHI & KAPPŌ · 天然本鮪', seal: '本陣' },
    { style: 'crimson_gold', text: '中央 マルチビジョン館', sub: 'SUZURAN GRAND VISION · PLAZA', seal: '中央' },
    { style: 'crimson_gold', text: '金龍ラーメン 本店', sub: 'KINRYU RAMEN · 秘伝豚骨スープ', seal: '金龍' },
    { style: 'ivory_sumi', text: '餃子専門 元祖王将', badge: '本店', sub: 'GYOZA OHSHO · 元祖焼餃子', seal: '王将' },
    { style: 'lacquer_gold', text: '元祖 廻る元禄寿司', sub: 'GENROKU SUSHI · 創業昭和三十三年', seal: '元禄' },
    { style: 'modern_minimal', bgHex: '#13161c', accent: '#e0ba67', text: 'LUMIÈRE MODE', sub: 'LUXURY BOUTIQUE & ATELIER' },
    { style: 'lacquer_gold', text: 'すき焼・和牛 はり重', sub: 'SUKIYAKI HARIJU · 創業大正八年', seal: 'はり' },
    { style: 'modern_minimal', bgHex: '#1b2b21', accent: '#d8be78', text: '宇治茶 辻利兵衛本店', sub: 'UJI MATCHA & WAGASHI SALON' },
    { style: 'modern_minimal', bgHex: '#f5f2eb', accent: '#c92218', text: '中央 免税コスメ館', sub: 'COSMETICS · WATCHES · TAX FREE' },
    { style: 'ivory_sumi', text: '北極星 洋食本店', badge: '老舗', sub: 'HOKKYOKUSEI · 大正オムライス', seal: '洋食' },
    { style: 'kabuki_theatre', text: 'すずらん松竹座', sub: 'SUZURAN SHOCHIKUZA · 歌舞伎・演劇殿堂' },
    { style: 'modern_minimal', bgHex: '#f6f0e2', accent: '#6b4e2e', text: 'うどん 粋家 今井', sub: 'UDON SUKIYA IMAI · 創業昭和二十一年' },
    // Additional unique hillside Shotengai flagship fascias (indices 18..39 — zero duplicates!)
    { style: 'modern_minimal', bgHex: '#182430', accent: '#d8b46a', text: '銀座 時計サロン 天賞堂', sub: 'FINE WATCHES & HOROLOGY' },
    { style: 'ivory_sumi', text: '炭火鰻 菊川総本店', badge: '老舗', sub: 'UNAGI KIKUKAWA · 備長炭活鰻', seal: '菊川' },
    { style: 'modern_minimal', bgHex: '#2b1d24', accent: '#e6c28b', text: 'PÂTISSERIE CÔTE COLLINE', sub: 'SALON DE THÉ & CHOCOLATIER' },
    { style: 'lacquer_gold', text: '黒豚とんかつ かつ源', sub: 'KATSUGEN · 薩摩黒豚ロース膳', seal: 'かつ' },
    { style: 'modern_minimal', bgHex: '#f3efe6', accent: '#234a3c', text: '山手書林 ＆ ギャラリー', sub: 'ART BOOKS · PRINTS · STATIONERY' },
    { style: 'crimson_gold', text: '和牛焼肉 叙々苑 別館', sub: 'SUMIBI YAKINIKU · 特選黒毛和牛', seal: '叙々' },
    { style: 'modern_minimal', bgHex: '#1d2d27', accent: '#c9a968', text: '京呉服・染織 千總庵', sub: 'KIMONO & KYOTO TEXTILE ATELIER' },
    { style: 'ivory_sumi', text: '天ぷら・旬彩 天政', badge: '名代', sub: 'TEMPURA TENMASA · 揚げたて江戸前', seal: '天政' },
    { style: 'modern_minimal', bgHex: '#141923', accent: '#8cb4e8', text: 'HILLSIDE CAMERA & OPTICS', sub: 'CLASSIC LEICA · FILM · LENSES' },
    { style: 'lacquer_gold', text: '京懐石・湯豆腐 南禅茶寮', sub: 'KYOTO KAISEKI · 四季の懐石料理', seal: '南禅' },
    { style: 'modern_minimal', bgHex: '#f6f1e7', accent: '#9e2e24', text: '神戸ベーカリー 風見鶏', sub: 'ARTISAN BOULANGERIE & CAFE' },
    { style: 'chibo_neon', text: '鉄板ビストロ 琥珀亭', sub: 'TEPPAN STEAK & NATURAL WINE', seal: '琥珀' },
    { style: 'ivory_sumi', text: '御菓子司 鶴屋吉信', badge: '菓匠', sub: 'KYOTO WAGASHI · 季節の上生菓子', seal: '鶴屋' },
    { style: 'modern_minimal', bgHex: '#231c18', accent: '#d9a85b', text: 'ROASTERY & JAZZ 坂の上珈琲', sub: 'SINGLE ORIGIN · LISTENING ROOM' },
    { style: 'crimson_gold', text: '海鮮炉端 漁火丸', sub: 'ISARIBI-MARU · 活貝・浜焼き', seal: '漁火' },
    { style: 'modern_minimal', bgHex: '#e9eef2', accent: '#1e3c68', text: 'SUZURAN PHARMACY & HERBS', sub: 'DISPENSING · SKINCARE · KAMPO' },
    { style: 'lacquer_gold', text: '老舗 すき焼 しゃぶ禅', sub: 'SHABU-ZEN · 霜降り和牛鍋', seal: '禅' },
    { style: 'modern_minimal', bgHex: '#1e241e', accent: '#c5d19b', text: 'BOTANICA 花と器の店', sub: 'FLORIST · BONSAI · CERAMICS' },
    { style: 'ivory_sumi', text: '手打十割蕎麦 霧下庵', badge: '石臼', sub: 'JŪWARI SOBA · 鴨せいろ・地酒', seal: '霧下' },
    { style: 'modern_minimal', bgHex: '#282030', accent: '#e0b870', text: 'MAISON DU PARFUM 薫風', sub: 'FRAGRANCE · INCENSE · APOTHECARY' },
    { style: 'crimson_gold', text: '博多水炊き・もつ鍋 華味鳥', sub: 'HAKATA MIZUTAKI · 九州郷土料理', seal: '華味' },
    { style: 'modern_minimal', bgHex: '#f4ece0', accent: '#3d2b1f', text: '老舗鞄・革工芸 土屋工房', sub: 'HANDCRAFTED LEATHER & TRAVEL' },
  ];
  const dotonboriFascias = dotonboriFasciaDefs.map((cfg, i) => {
    const set = createDotonboriFasciaSet(cfg);
    return std(`dotonbori_fascia_${i}`, {
      map: set.map,
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0.28,
      roughness: 0.36,
    });
  });
  const kabukiFascia = dotonboriFascias[16];
  const imaiFascia = dotonboriFascias[17];

  const towerSignDefs = [
    [
      { bg: '#1e362d', fg: '#f5e8c8', accent: '#d8b25c', text: '宇治銘茶', sub: '茶寮' },
      { bg: '#f6f0e2', fg: '#23382c', accent: '#9e2820', text: '抹茶甘味', sub: '和菓子' },
      { bg: '#2c221c', fg: '#f2dfb0', accent: '#d8b25c', text: '2F 茶房席', sub: '静寂' },
    ],
    [
      { bg: '#182436', fg: '#f5e2a8', accent: '#d4ac54', text: '時計・眼鏡', sub: '天賞堂' },
      { bg: '#f4efe4', fg: '#182436', accent: '#b8281e', text: '精密修理工房', sub: '3F' },
      { bg: '#2b3a4a', fg: '#ffffff', accent: '#8cb4e8', text: '光学カメラ', sub: '2F' },
    ],
    [
      { bg: '#6e1e1a', fg: '#fff6e4', accent: '#f0c456', text: '炭火活鰻', sub: '菊川' },
      { bg: '#f7f1e3', fg: '#241c18', accent: '#6e1e1a', text: 'ひつまぶし', sub: '名代' },
      { bg: '#231d1a', fg: '#f5dca0', accent: '#d9a84e', text: 'お座敷個室', sub: '予約可' },
    ],
    [
      { bg: '#26384a', fg: '#f6efe0', accent: '#e0b868', text: '山手書林', sub: 'BOOKS' },
      { bg: '#efe8d8', fg: '#222830', accent: '#2e5c48', text: '万年筆・画材', sub: '2F' },
      { bg: '#382a22', fg: '#f5e6cc', accent: '#c99b4e', text: 'ギャラリー喫茶', sub: '3F' },
    ],
    [
      { bg: '#2e1d26', fg: '#fff4e6', accent: '#e8be7b', text: '洋菓子館', sub: 'CAKE' },
      { bg: '#f5ede2', fg: '#3b232c', accent: '#b83b48', text: '焼きたてタルト', sub: '1F' },
      { bg: '#1e2d29', fg: '#f2e4c6', accent: '#d4af62', text: 'サロン・ド・テ', sub: '2F' },
    ],
    [
      { bg: '#241b17', fg: '#f5d88c', accent: '#d44820', text: '黒豚とんかつ', sub: 'かつ源' },
      { bg: '#b83c1c', fg: '#fff8ec', accent: '#f5d88c', text: '厚切ロース膳', sub: '名物' },
      { bg: '#f3ebd9', fg: '#241b17', accent: '#241b17', text: 'お持ち帰り弁当', sub: '1F' },
    ],
    [
      { bg: '#1c3b30', fg: '#fff8ec', accent: '#d8be74', text: '漢方・調剤', sub: '薬局' },
      { bg: '#f2f5f3', fg: '#184a38', accent: '#267858', text: '処方箋受付', sub: '全科' },
      { bg: '#2a4a68', fg: '#ffffff', accent: '#a8d4f0', text: '自然派コスメ', sub: '2F' },
    ],
    [
      { bg: '#1c1f28', fg: '#f0c874', accent: '#c95238', text: 'JAZZ & BAR', sub: '坂の上' },
      { bg: '#8a2b22', fg: '#fff5e2', accent: '#f0c874', text: '自家焙煎珈琲', sub: '昼営業' },
      { bg: '#eae2d2', fg: '#1c1f28', accent: '#8a2b22', text: 'クラフトジン', sub: '夜営業' },
    ],
    [
      { bg: '#186b42', fg: '#fff8e8', accent: '#f2c955', text: '元祖串かつ', sub: '名代' },
      { bg: '#f0be37', fg: '#181410', accent: '#9e1c14', text: '24時間\n営業', sub: '年中無休', horizontal: true },
      { bg: '#b82018', fg: '#fff8eb', accent: '#f2c955', text: 'だるま本店', sub: '串かつ' },
    ],
    [
      { bg: '#faf4e6', fg: '#171311', accent: '#c42218', text: 'かに道楽', sub: '活かに' },
      { bg: '#c42218', fg: '#fff8eb', accent: '#f2cf70', text: '炭火かにすき', sub: '会席' },
      { bg: '#1e2c44', fg: '#f5dfb0', accent: '#d9b256', text: '個室予約承り', sub: '2F〜4F' },
    ],
    [
      { bg: '#181311', fg: '#f5d27a', accent: '#cf261d', text: '鉄板神社', sub: '総本店' },
      { bg: '#b82218', fg: '#fff8eb', accent: '#f5d27a', text: '黒毛和牛', sub: 'A5等級' },
      { bg: '#f5ecd8', fg: '#181311', accent: '#181311', text: 'お好み焼', sub: '鉄板焼' },
    ],
    [
      { bg: '#cc1f16', fg: '#ffffff', accent: '#ffe078', text: '免税\nTAX FREE', sub: 'DUTY FREE', horizontal: true },
      { bg: '#193561', fg: '#fff6e0', accent: '#ebbf57', text: '時計・宝飾品', sub: 'LUXURY' },
      { bg: '#187050', fg: '#ffffff', accent: '#cbe8d8', text: '医薬品・化粧品', sub: 'COSME' },
    ],
    [
      { bg: '#14241b', fg: '#52f290', accent: '#ff4838', text: '千房本店', sub: 'お好み焼' },
      { bg: '#d94c1e', fg: '#fffaf0', accent: '#ffe078', text: '特製ねぎ焼', sub: '名物' },
      { bg: '#f2c23d', fg: '#171411', accent: '#171411', text: '鉄板ステーキ', sub: '和牛' },
    ],
    [
      { bg: '#1b3054', fg: '#fff8eb', accent: '#e6be58', text: 'とらふぐ亭', sub: '活ふぐ' },
      { bg: '#faf5ea', fg: '#181412', accent: '#1b3054', text: 'てっちり鍋', sub: '名代' },
      { bg: '#9e2219', fg: '#fff6e2', accent: '#e6be58', text: '白子・てっさ', sub: '季節味覚' },
    ],
    [
      { bg: '#c9281d', fg: '#fff8eb', accent: '#ffd86b', text: '金龍ラーメン', sub: '24H営業' },
      { bg: '#f2be38', fg: '#181410', accent: '#b81f17', text: '豚骨・焼豚', sub: '秘伝' },
      { bg: '#212e42', fg: '#fff5df', accent: '#f2be38', text: '生ビール・酒', sub: '酒処' },
    ],
    [
      { bg: '#1c2433', fg: '#f5d482', accent: '#d4ab4e', text: '元禄寿司', sub: '回転寿司' },
      { bg: '#f7f2e6', fg: '#192230', accent: '#b8241a', text: '天然本鮪', sub: '大トロ' },
      { bg: '#1e5c45', fg: '#fff8ec', accent: '#e8c468', text: '活魚にぎり', sub: 'SUSHI' },
    ],
  ];
  const towerSigns = towerSignDefs.map((tiers, i) => {
    const set = createTowerSignTextureSet(tiers);
    return std(`tower_sign_${i}`, {
      map: set.map,
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0.30,
      roughness: 0.38,
    });
  });

  const rooftopSigns = ['taxfree', 'kanidoraku', 'chibo', 'ebisu', 'asahi_gold'].map((v, i) => {
    const set = createRooftopBillboardSet(v);
    return std(`rooftop_sign_${i}`, {
      map: set.map,
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0.34,
      roughness: 0.35,
    });
  });

  const podiumPosters = [
    'wagyu', 'crab_feast', 'gourmet_fest', 'glico_sprinter', 'neon_ring', 'cosme_luxury', 'kabuki_bill',
  ].map((v, i) => {
    const set = createPodiumPosterSet(v);
    return std(`podium_poster_${i}`, {
      map: set.map,
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0.30,
      roughness: 0.34,
    });
  });

  const festivalLanterns = [
    { text: 'すずらん', sub: '山手本通り' },
    { text: '本町筋', sub: '歓迎・商店街' },
  ].map((cfg, i) => {
    const set = createFestivalLanternSet(cfg);
    if (webMode) {
      return std(`festival_lantern_${i}`, {
        map: set.map,
        normalMap: set.normalMap,
        normalScale: new THREE.Vector2(0.80, 0.80),
        emissive: 0xffffff,
        emissiveMap: set.emissiveMap,
        emissiveIntensity: 0.36,
        roughness: 0.50,
      });
    }
    return phys(`festival_lantern_${i}`, {
      map: set.map,
      normalMap: set.normalMap,
      normalScale: new THREE.Vector2(0.80, 0.80),
      emissive: 0xffffff,
      emissiveMap: set.emissiveMap,
      emissiveIntensity: 0.28,
      transmission: 0.72,
      roughness: 0.42,
      ior: 1.28,
    });
  });

  return {
    promenadePaver,
    ivoryStone,
    warmTravertine,
    charcoalGranite,
    kaniRed,
    dragonJade,
    gyozaCrust,
    kaniCream,
    kaniGold,
    canopyCrimson,
    fuguGlow,
    marqueeBulb,
    coveWarm,
    ohshoLantern,
    dotonboriFascias,
    kabukiFascia,
    imaiFascia,
    towerSigns,
    rooftopSigns,
    podiumPosters,
    sprinterPoster: podiumPosters[3],
    neonRingPoster: podiumPosters[4],
    cosmePoster: podiumPosters[5],
    kabukiPoster: podiumPosters[6],
    festivalLanterns,
    houseLightWalls,
    houseLightBlanks: houseLightWalls,
    houseSlitWalls,
    houseDarkWalls,
    houseDarkBlanks: houseDarkWalls,
    houseTileWalls,
    woodAccentWall,
    washikiLower,
    shikkuiWall,
    shikkuiBlank: shikkuiWall,
    commUppers,
    mansionWalls,
    commUpperLight: commUppers[0],
    windowUnlit,
    windowUnlitBlinds,
    windowLitWarm,
    windowLitAmber,
    windowLitOffice,
    windowLitModern,
    windowLitList: [windowLitWarm, windowLitAmber, windowLitOffice, windowLitModern],
    shopGlass,
    shop3dPlasterWarm,
    shop3dPlasterCream,
    shop3dPlasterCool,
    shop3dWoodDark,
    shop3dWoodWarm,
    shop3dFloorDark,
    shop3dFloorLight,
    shop3dCeilWood,
    shop3dCeilWhite,
    shop3dMetalDark,
    shop3dGoodsRed,
    shop3dGoodsBlue,
    shop3dGoodsOchre,
    shop3dGoodsGreen,
    shop3dMenuPlaque,
    shop3dLampWarm,
    shop3dLampAmber,
    shop3dLampCool,
    shop3dCoolerGlow,
    shop3dInteriorWarmList: [shop3dPlasterWarm, shop3dPlasterCream, shop3dWoodWarm, shop3dWoodDark, shop3dCeilWood],
    shop3dInteriorCoolList: [shop3dPlasterCool, shop3dCeilWhite, shop3dFloorLight],
    fasciasIzakaya,
    fasciasRamen,
    fasciasKissaten,
    fasciasPharmacy,
    fasciasBookstore,
    fasciasAll,
    konbiniFasciaLawson,
    konbiniFasciaFamima,
    konbiniPylonLawson,
    konbiniPylonFamima,
    konbiniLitList: [konbiniFasciaLawson, konbiniFasciaFamima, konbiniPylonLawson, konbiniPylonFamima],
    shopRetails: [
      { kind: 'kissaten', fascias: fasciasKissaten },
      { kind: 'pharmacy', fascias: fasciasPharmacy },
      { kind: 'bookstore', fascias: fasciasBookstore },
      { kind: 'izakaya', fascias: fasciasIzakaya },
      { kind: 'ramen', fascias: fasciasRamen },
    ],
    polePlaques,
    poleReflector,
    streetFlags,
    sleeveSigns,
    norenSets,
    norenAll,
    shotengaiBanner,
    sideArchBanners,
    tramStationSign: sideArchBanners[3],
    archGoldTrim: std('arch_gold_trim', { color: 0xc9a354, roughness: 0.30, metalness: 0.74 }),
    kawaraDark,
    kawaraBrown,
    galvaCharcoal,
    galvaNavy,
    galvaWhite,
    galvaSilver,
    slateRoof,
    slateWarm,
    solarRoof,
    awningBurgundy,
    awningGreen,
    awningNavy,
    awningOchre,
    awnings: [awningBurgundy, awningGreen, awningNavy, awningOchre],
    blockWall,
    acBody,
    drainGrate,
    road: std('road_asphalt', { color: 0x525864, roughness: 0.82 }),
    lane: std('lane_asphalt', { color: 0x616875, roughness: 0.85 }),
    asphaltApron: std('asphalt_apron', { color: 0x6e7582, roughness: 0.86 }),
    sidewalk: std('sidewalk', { color: 0xc8c3ba, roughness: 0.86 }),
    plaza: stdPbr('plaza_lawn', createCobbleFanPBR({ repeatX: 1, repeatY: 1 }), { color: 0xf6f1e6, roughness: 1.0, normalScale: new THREE.Vector2(1.15, 1.15) }),
    plazaBorder: std('plaza_border', { color: 0x9c968b, roughness: 0.82 }),
    lotPad: stdPbr('lot_pad', createCobbleFanPBR({ repeatX: 1, repeatY: 1 }), { color: 0xf2ece0, roughness: 1.0, normalScale: new THREE.Vector2(1.15, 1.15) }),
    parkGrass: std('park_grass', { map: createSimulatedGrassTexture(0x4c7a3a, 2), roughness: 0.92 }),
    parkGravel: stdPbr('park_gravel_ground', createCobbleFanPBR({ repeatX: 1, repeatY: 1 }), { color: 0xf0eadb, roughness: 1.0, normalScale: new THREE.Vector2(1.2, 1.2) }),
    parkSand: std('park_sand', { color: 0xdec89c, roughness: 0.94 }),
    roadPaint: std('road_paint', { color: 0xeae4d7, roughness: 0.68 }),
    tactileYellow: std('tactile_yellow', { color: 0xd9a826, roughness: 0.72 }),
    concrete: std('concrete', { color: 0xb2ada3, roughness: 0.88 }),
    roofConcrete: std('roof_concrete', { color: 0x99958b, roughness: 0.92 }),
    roofWhite: std('roof_white', { color: 0xe8e1d3, roughness: 0.86 }),
    balconyWall: std('balcony_wall', { color: 0xdad5ca, roughness: 0.82 }),
    frostedPanel: std('frosted_panel', { color: 0x9ab4c2, roughness: 0.24, metalness: 0.15 }),
    carportRoof: std('carport_roof', { color: 0x526472, roughness: 0.32, metalness: 0.25 }),
    poleConcrete: std('pole_concrete', { color: 0x8d8a82, roughness: 0.88 }),
    woodWarm: std('wood_warm', { color: 0x8c5b36, roughness: 0.78 }),
    woodDark: std('wood_dark', { color: 0x3b2a1e, roughness: 0.84 }),
    darkMetal: std('dark_metal', { color: 0x2a2e33, roughness: 0.42, metalness: 0.62 }),
    gutterMetal: std('gutter_metal', { color: 0x3b3f45, roughness: 0.40, metalness: 0.54 }),
    silverMetal: std('silver_metal', { color: 0xa6acb2, roughness: 0.34, metalness: 0.72 }),
    acUnit: std('ac_unit', { color: 0xdcd9d0, roughness: 0.65, metalness: 0.15 }),
    glassDark: std('glass_dark', { color: 0x202b33, roughness: 0.08, metalness: 0.18 }),
    accentRed: std('accent_red', { color: 0xa82820, roughness: 0.44, metalness: 0.18 }),
    warmLamp: std('warm_lamp', { color: 0xfff0d4, emissive: 0xffc675, emissiveIntensity: 1.5, roughness: 0.32 }),
    chochinCore,
    lanternReds,
    lanternWarms,
    lanternRed: lanternReds[0],
    lanternWarm: lanternWarms[0],
    lanternAll: [...lanternReds, ...lanternWarms],
    vendRed: std('vend_red', { color: 0xa82622, roughness: 0.42, metalness: 0.16 }),
    vendBlue: std('vend_blue', { color: 0x1f5694, roughness: 0.42, metalness: 0.16 }),
    vendWhite: std('vend_white', { color: 0xe6e3dc, roughness: 0.42, metalness: 0.16 }),
    vendFace: std('vend_face', { color: 0xdff2ff, emissive: 0xd4ecff, emissiveIntensity: 1.2, roughness: 0.28 }),
    ceramicPot: std('ceramic_pot', { color: 0x6e402b, roughness: 0.52, metalness: 0.08 }),
    ceramicGlaze: std('ceramic_glaze', { color: 0x28495c, roughness: 0.26, metalness: 0.14 }),
    flowerSakuraPink: std('flower_sakura_pink', { color: 0xe86b7e, roughness: 0.72 }),
    flowerMarigold: std('flower_marigold', { color: 0xf0ad32, roughness: 0.72 }),
    flowerHydrangea: std('flower_hydrangea', { color: 0x7b86de, roughness: 0.72 }),
    flowerWhite: std('flower_white', { color: 0xf6f2e8, roughness: 0.70 }),
    flowers: null,
    terraceLampGlow: std('terrace_lamp_glow', {
      color: 0xfff3dc,
      emissive: 0xffbe66,
      emissiveIntensity: 0.22,
      roughness: 0.28,
    }),
    terraceHalo: new Bucket((() => {
      const c = document.createElement('canvas');
      c.width = 64;
      c.height = 64;
      const g = c.getContext('2d');
      const grad = g.createRadialGradient(32, 32, 2, 32, 32, 31);
      grad.addColorStop(0.0, 'rgba(255, 204, 122, 0.95)');
      grad.addColorStop(0.42, 'rgba(255, 178, 84, 0.42)');
      grad.addColorStop(1.0, 'rgba(255, 156, 60, 0.0)');
      g.fillStyle = grad;
      g.fillRect(0, 0, 64, 64);
      const tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      return new THREE.MeshBasicMaterial({
        name: 'terrace_halo',
        map: tex,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -3,
      });
    })()),
    pickFascia,
    trunk,
    hedge,
    foliageFresh,
    foliagePine,
    foliageWarm,
    foliageShrub,
    wire: std('overhead_wire', { color: 0x1d1e21, roughness: 0.7 }),
    carGlass,
    carClearLens,
    carTrimBlack,
    carTire: std('car_tire', { color: 0x1e2023, roughness: 0.84, metalness: 0.06 }),
    carUndercarriage: std('car_undercarriage', { color: 0x16181b, roughness: 0.88, metalness: 0.18 }),
    carHeadlampOff,
    carHeadlampOn,
    carTaillampOff,
    carTaillampOn,
    carAmber,
    keiPlateYellow,
    keiPlateBlack,
    carPlateWhite,
    carWhite: carPalette[0],
    carBodyInstanced,
    carPalette,
    carPlacements: [],
    walkSurfaces: [],
    roadTomare,
    ditchSlab,
    manholeCover,
    stopSignFace,
    parkingSignFace,
    postboxFront,
    busStopDisc,
    busTimetable,
    noticePoster,
    electricMeter,
    vendDisplays,
    vendDisplaysList,
    standSigns,
    stationClock,
    towerBeacon,
    safetyOrange,
    mirrorChrome,
    benchBlue,
    futonFabrics,
  };
}

// ------------------------------------------------------------------ curved & sloped road helpers

function samplePromenadeCenter(z) {
  const x = promenadeCenterX(z);
  const yaw = promenadeYaw(z);
  return {
    x,
    y: terrainHeightAt(x, z),
    z,
    yaw,
    tx: Math.sin(yaw),
    tz: Math.cos(yaw),
  };
}

function sampleSecondaryAvenueCenter(baseX, z) {
  const x = secondaryAvenueX(baseX, z);
  const yaw = secondaryAvenueYaw(baseX, z);
  return {
    x,
    y: terrainHeightAt(x, z),
    z,
    yaw,
    tx: Math.sin(yaw),
    tz: Math.cos(yaw),
  };
}

function sampleEWAvenueCenter(baseZ, x) {
  const z = ewAvenueZ(baseZ, x);
  const ang = ewAvenueAngle(baseZ, x);
  return {
    x,
    y: terrainHeightAt(x, z),
    z,
    angle: ang,
    yaw: Math.PI * 0.5 - ang,
    tx: Math.cos(ang),
    tz: Math.sin(ang),
  };
}

function sampleCurveEW(zFn, x) {
  const z = zFn(x);
  const eps = 0.5;
  const dzDx = (zFn(x + eps) - zFn(x - eps)) / (2 * eps);
  const ang = Math.atan2(dzDx, 1);
  return {
    x,
    y: terrainHeightAt(x, z),
    z,
    angle: ang,
    yaw: Math.PI * 0.5 - ang,
    tx: Math.cos(ang),
    tz: Math.sin(ang),
  };
}

/** Solve exact intersection Z between a curved N-S avenue and a curved E-W avenue. */
function intersectNSWithEW(sampleNS, baseZ) {
  let z = baseZ;
  for (let i = 0; i < 2; i++) {
    const x = sampleNS(z).x;
    z = ewAvenueZ(baseZ, x);
  }
  return z;
}

/** Solve exact intersection X between a curved E-W avenue and a curved N-S avenue. */
function intersectEWWithNS(baseZ, nsXFn, guessX) {
  let x = guessX;
  for (let i = 0; i < 2; i++) {
    const z = ewAvenueZ(baseZ, x);
    x = nsXFn(z);
  }
  return x;
}

const PROTO_MANHOLE_DISC = (() => {
  const g = new THREE.CylinderGeometry(0.39, 0.39, 0.022, 16);
  const pos = g.attributes.position;
  const uv = g.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    if (pos.getY(i) > 0) {
      uv.setXY(i, pos.getX(i) / 0.78 + 0.5, -pos.getZ(i) / 0.78 + 0.5);
    } else {
      uv.setXY(i, 0.02, 0.02);
    }
  }
  uv.needsUpdate = true;
  return g;
})();

function addManholeOnCurve(mats, sampleFn, t, offset = 0, yRoad = 0.10, followCrossTerrain = true) {
  if (!mats.manholeCover) return;
  const c0 = sampleFn(t - 0.4);
  const c1 = sampleFn(t + 0.4);
  const c = sampleFn(t);
  const nx = c.tz;
  const nz = -c.tx;
  const wx = c.x + nx * offset;
  const wz = c.z + nz * offset;
  const wy = (followCrossTerrain ? terrainHeightAt(wx, wz) : c.y) + yRoad + 0.018;
  const slopePitch = -Math.atan2(c1.y - c0.y, Math.hypot(c1.x - c0.x, c1.z - c0.z));
  const yaw = Math.atan2(c.tx, c.tz);
  mats.manholeCover.add(PROTO_MANHOLE_DISC.clone(), wx, wy, wz, slopePitch, yaw, 0);
}

/**
 * Builds a curved/sloped surface decal ribbon where `v=0` is at `tBack` (approaching driver)
 * and `v=1` is at `tFront` (stop line), with `u=0..1` running left-to-right from the driver's POV.
 */
function roadSurfaceDecalGeometry(sampleCenter, tBack, tFront, {
  offset = 0,
  width = 1.48,
  yTop = 0.114,
  followCrossTerrain = true,
} = {}) {
  const steps = 4;
  const dir = tFront >= tBack ? 1 : -1;
  const rings = [];
  for (let i = 0; i <= steps; i++) {
    const f = i / steps;
    const t = tBack + (tFront - tBack) * f;
    const c = sampleCenter(t);
    const baseNx = c.tz;
    const baseNz = -c.tx;
    const cx = c.x + baseNx * offset;
    const cz = c.z + baseNz * offset;
    const fx = dir * c.tx;
    const fz = dir * c.tz;
    const rx = -fz;
    const rz = fx;
    const hw = width * 0.5;
    const xL = cx - rx * hw;
    const zL = cz - rz * hw;
    const xR = cx + rx * hw;
    const zR = cz + rz * hw;
    const yL = (followCrossTerrain ? terrainHeightAt(xL, zL) : c.y) + yTop;
    const yR = (followCrossTerrain ? terrainHeightAt(xR, zR) : c.y) + yTop;
    rings.push({ xL, yL, zL, xR, yR, zR, v: f });
  }
  const pos = [];
  const uv = [];
  const idx = [];
  for (let i = 0; i < steps; i++) {
    const A = rings[i];
    const B = rings[i + 1];
    const base = pos.length / 3;
    pos.push(A.xL, A.yL, A.zL, A.xR, A.yR, A.zR, B.xR, B.yR, B.zR, B.xL, B.yL, B.zL);
    uv.push(0, A.v, 1, A.v, 1, B.v, 0, B.v);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/**
 * Extrudes every zebra crosswalk stripe (and optional approaching left-lane stop line + `止まれ` stencil)
 * directly on the road's 3D curve & slope function `sampleFn` so stripes stay 100% parallel
 * to the sloped/curved pavement without stair-stepping or floating ends.
 */
function addRibbonCrosswalk(mats, sampleFn, centerT, roadWidth, {
  stripeLen = 3.4,
  yRoad = 0.10,
  followCrossTerrain = true,
  stopSide = 0,
} = {}) {
  const pitch = 0.92;
  const stripeCount = Math.max(3, Math.floor((roadWidth - 1.1) / pitch));
  const start = -((stripeCount - 1) * pitch) * 0.5;
  const t0 = centerT - stripeLen * 0.5;
  const t1 = centerT + stripeLen * 0.5;

  for (let i = 0; i < stripeCount; i++) {
    const u = start + i * pitch;
    const g = ribbonBoxGeometry(sampleFn, t0, t1, 0.80, {
      offset: u,
      width: 0.44,
      yBottom: yRoad - 0.008,
      yTop: yRoad + 0.026,
      followCrossTerrain,
    });
    if (g) mats.roadPaint.add(g);
  }

  if (stopSide !== 0) {
    const stopT = centerT + stopSide * (stripeLen * 0.5 + 1.35);
    const laneW = Math.max(1.8, roadWidth * 0.5 - 0.75);
    const laneOffset = stopSide * (roadWidth * 0.25);
    const stopGeo = ribbonBoxGeometry(sampleFn, stopT - 0.18, stopT + 0.18, 0.18, {
      offset: laneOffset,
      width: laneW,
      yBottom: yRoad - 0.008,
      yTop: yRoad + 0.026,
      followCrossTerrain,
    });
    if (stopGeo) mats.roadPaint.add(stopGeo);
    if (mats.roadTomare && laneW >= 2.2) {
      const tFront = stopT + stopSide * 0.62;
      const tBack = stopT + stopSide * 3.72;
      const tomareGeo = roadSurfaceDecalGeometry(sampleFn, tBack, tFront, {
        offset: laneOffset,
        width: Math.min(1.52, laneW * 0.62),
        yTop: yRoad + 0.030,
        followCrossTerrain,
      });
      mats.roadTomare.add(tomareGeo);
    }
  }
}

function addCurvedNorthSouthAvenue(mats, sampleFn, z0, z1, {
  roadHalf = 4.6,
  walkW = 2.1,
  tactile = false,
  withDrainGrates = false,
  promenade = false,
  crossZs = [],
} = {}) {
  if (z1 - z0 <= 2) return;
  // Finer 2.2-2.4 m curve/slope tessellation prevents asphalt chords from bulging above crosswalks on hillside crests!
  const stepLen = promenade ? 2.2 : 2.4;

  // Chunk-subdivided carriageway ribbons (outer edges tucked 4 cm inside the solid
  // concrete curb so carriageway & curb vertical walls are never coplanar at roadHalf).
  for (const [rz0, rz1] of subdivideSpans([[z0, z1]], 95.2)) {
    const g = ribbonBoxGeometry(sampleFn, rz0, rz1, stepLen, {
      offset: 0, width: roadHalf * 2 + 0.08, yBottom: -0.22, yTop: promenade ? 0.105 : 0.10, followCrossTerrain: !promenade,
    });
    if (g) mats.road.add(g);
  }

  // Split sidewalks, curbs & tactile strips cleanly at curved cross-street intersections!
  const actualCrossZs = crossZs.map((cz) => intersectNSWithEW(sampleFn, cz));
  const crossCuts = actualCrossZs.map((cz) => [cz - 4.6, cz + 4.6]);
  const walkSpans = subtractSpans(z0, z1, crossCuts);
  // Sidewalk inner edge starts at roadHalf + 0.16 (tucked 2 cm inside the back of the
  // 0.18 m curb, strictly behind the curb's front face at roadHalf -> zero Z-fighting).
  const walkInner = 0.16;
  const walkEffW = Math.max(0.5, walkW - walkInner);

  for (const s of [-1, 1]) {
    for (const [sz0, sz1] of walkSpans) {
      const sw = ribbonBoxGeometry(sampleFn, sz0, sz1, stepLen, {
        offset: s * (roadHalf + walkInner + walkEffW * 0.5),
        width: walkEffW,
        yBottom: -0.35,
        yTop: 0.20,
        followCrossTerrain: !promenade,
      });
      if (sw) mats.sidewalk.add(sw);

      const curb = ribbonBoxGeometry(sampleFn, sz0, sz1, stepLen, {
        offset: s * (roadHalf + 0.09), width: 0.18, yBottom: -0.20, yTop: 0.22, followCrossTerrain: !promenade,
      });
      if (curb) mats.concrete.add(curb);

      // Gutter outer edge tucks 2 cm inside the curb (never coplanar at roadHalf)
      // and sits 17 mm proud of the carriageway so it stays crisp at grazing angles.
      const gutter = ribbonBoxGeometry(sampleFn, sz0 + 0.4, sz1 - 0.4, stepLen, {
        offset: s * (roadHalf - 0.15), width: 0.34, yBottom: 0.07, yTop: 0.122, followCrossTerrain: !promenade,
      });
      if (gutter) mats.concrete.add(gutter);

      if (!promenade) {
        const edgeLine = ribbonBoxGeometry(sampleFn, sz0 + 1.0, sz1 - 1.0, stepLen, {
          offset: s * (roadHalf - 0.55), width: 0.14, yBottom: 0.095, yTop: 0.125, followCrossTerrain: true,
        });
        if (edgeLine) mats.roadPaint.add(edgeLine);
      }

      if (tactile) {
        const tac = ribbonBoxGeometry(sampleFn, sz0 + 0.5, sz1 - 0.5, stepLen, {
          offset: s * (roadHalf + 0.82), width: 0.28, yBottom: 0.195, yTop: 0.224, followCrossTerrain: !promenade,
        });
        if (tac) mats.tactileYellow.add(tac);
      }
    }

    if (withDrainGrates) {
      if (!promenade && mats.ditchSlab) {
        for (const [sz0, sz1] of walkSpans) {
          const ditch = ribbonBoxGeometry(sampleFn, sz0 + 0.6, sz1 - 0.6, stepLen, {
            offset: s * (roadHalf - 0.155),
            width: 0.33,
            yBottom: 0.09,
            yTop: 0.130,
            tileW: 0.33,
            tileL: 1.15,
            followCrossTerrain: true,
          });
          if (ditch) mats.ditchSlab.add(ditch);
        }
      }
      for (let gz = z0 + 12; gz < z1 - 12; gz += 15) {
        if (actualCrossZs.some((cz) => Math.abs(gz - cz) < 6.2)) continue;
        const u = s * (roadHalf - 0.16);
        const grateGeo = ribbonBoxGeometry(sampleFn, gz - 0.43, gz + 0.43, 0.43, {
          offset: u,
          width: 0.28,
          yBottom: 0.105,
          yTop: 0.138,
          tileW: 0.28,
          tileL: 0.86,
          followCrossTerrain: !promenade,
        });
        if (grateGeo) mats.drainGrate.add(grateGeo);
      }
    }
  }

  // Cast-iron municipal manhole covers (`マンホール蓋`) spaced along N-S carriageway
  for (let mz = z0 + 22; mz < z1 - 18; mz += 36) {
    if (actualCrossZs.some((cz) => Math.abs(mz - cz) < 7.5)) continue;
    const off = ((Math.round(mz) % 2 === 0) ? 1 : -1) * (roadHalf * 0.34);
    addManholeOnCurve(mats, sampleFn, mz, off, promenade ? 0.105 : 0.10, !promenade);
  }

  if (!promenade) {
    for (let z = z0 + 9; z < z1 - 9; z += 9.5) {
      if (actualCrossZs.some((cz) => Math.abs(z - cz) < 6.8)) continue;
      const dashGeo = ribbonBoxGeometry(sampleFn, z - 1.9, z + 1.9, 0.80, {
        offset: 0,
        width: 0.14,
        yBottom: 0.092,
        yTop: 0.124,
        followCrossTerrain: true,
      });
      if (dashGeo) mats.roadPaint.add(dashGeo);
    }
  }
}

function addEastWestAvenue(mats, baseZ, x0, x1, roadHalf = 4.2, walkW = 1.9, nsAvenueXs = []) {
  if (x1 - x0 <= 2) return;
  const sampleEW = (x) => sampleEWAvenueCenter(baseZ, x);
  const stepLen = 2.5;

  // Cut E-W asphalt cleanly at BOTH the Promenade AND secondary N-S avenues so two 9x9m asphalt sheets never overlap!
  const allRoadCuts = [];
  const cuts = [];
  if (baseZ >= STREET.from - 6 && baseZ <= STREET.to + 8) {
    const px = intersectEWWithNS(baseZ, promenadeCenterX, promenadeCenterX(baseZ));
    allRoadCuts.push([px - (STREET.road - 0.04), px + (STREET.road - 0.04)]);
    cuts.push([px - (STREET.road + 0.5), px + (STREET.road + 0.5)]);
  }
  for (const ax of nsAvenueXs) {
    const sx = intersectEWWithNS(baseZ, (z) => secondaryAvenueX(ax, z), secondaryAvenueX(ax, baseZ));
    allRoadCuts.push([sx - 4.36, sx + 4.36]);
    cuts.push([sx - 4.8, sx + 4.8]);
  }

  for (const [rx0, rx1] of subtractSpans(x0, x1, allRoadCuts)) {
    const roadGeo = ribbonBoxGeometry(sampleEW, rx0, rx1, stepLen, {
      offset: 0, width: roadHalf * 2 + 0.08, yBottom: -0.22, yTop: 0.095, followCrossTerrain: true,
    });
    if (roadGeo) mats.road.add(roadGeo);
  }

  const walkSpans = subtractSpans(x0, x1, cuts);
  const ewWalkInner = 0.13;
  const ewWalkEffW = Math.max(0.5, walkW - ewWalkInner);

  for (const s of [-1, 1]) {
    for (const [sx0, sx1] of walkSpans) {
      const sw = ribbonBoxGeometry(sampleEW, sx0, sx1, stepLen, {
        offset: s * (roadHalf + ewWalkInner + ewWalkEffW * 0.5), width: ewWalkEffW, yBottom: -0.35, yTop: 0.19, followCrossTerrain: true,
      });
      if (sw) mats.sidewalk.add(sw);
      const curb = ribbonBoxGeometry(sampleEW, sx0, sx1, stepLen, {
        offset: s * (roadHalf + 0.075), width: 0.15, yBottom: -0.20, yTop: 0.21, followCrossTerrain: true,
      });
      if (curb) mats.concrete.add(curb);
      const edge = ribbonBoxGeometry(sampleEW, sx0 + 1.0, sx1 - 1.0, stepLen, {
        offset: s * (roadHalf - 0.5), width: 0.14, yBottom: 0.085, yTop: 0.120, followCrossTerrain: true,
      });
      if (edge) mats.roadPaint.add(edge);
    }
  }

  for (let x = x0 + 9; x < x1 - 9; x += 9.5) {
    if (cuts.some(([c0, c1]) => x > c0 - 5.8 && x < c1 + 5.8)) continue;
    const dashGeo = ribbonBoxGeometry(sampleEW, x - 1.9, x + 1.9, 0.80, {
      offset: 0,
      width: 0.14,
      yBottom: 0.088,
      yTop: 0.119,
      followCrossTerrain: true,
    });
    if (dashGeo) mats.roadPaint.add(dashGeo);
  }
}

/** Narrow 4.6 m Japanese local residential street (生活道路) with precast concrete `U字溝` side ditches, manholes & curb weeds. */
function addResidentialLaneEW(mats, laneZFn, x0, x1) {
  if (x1 - x0 <= 4) return;
  const sampleEW = (x) => sampleCurveEW(laneZFn, x);
  const stepLen = 2.6;
  for (const [lx0, lx1] of subdivideSpans([[x0, x1]], 95.2)) {
    const laneGeo = ribbonBoxGeometry(sampleEW, lx0, lx1, stepLen, {
      offset: 0, width: 4.6, yBottom: -0.20, yTop: 0.07, followCrossTerrain: true,
    });
    if (laneGeo) mats.lane.add(laneGeo);
  }

  const edgeSpans = subdivideSpans([[x0 + 0.8, x1 - 0.8]], 95.2);
  for (const s of [-1, 1]) {
    for (const [ex0, ex1] of edgeSpans) {
      const stripe = ribbonBoxGeometry(sampleEW, ex0 + 0.2, ex1 - 0.2, stepLen, {
        offset: s * 1.85, width: 0.11, yBottom: 0.068, yTop: 0.092, followCrossTerrain: true,
      });
      if (stripe) mats.roadPaint.add(stripe);

      if (mats.ditchSlab) {
        const ditch = ribbonBoxGeometry(sampleEW, ex0, ex1, stepLen, {
          offset: s * 2.12,
          width: 0.36,
          yBottom: -0.12,
          yTop: 0.088,
          tileW: 0.36,
          tileL: 1.16,
          followCrossTerrain: true,
        });
        if (ditch) mats.ditchSlab.add(ditch);
      }
    }
  }

  for (let mx = x0 + 16; mx < x1 - 14; mx += 34) {
    addManholeOnCurve(mats, sampleEW, mx, ((Math.round(mx) % 2 === 0) ? 0.55 : -0.55), 0.07, true);
    const c = sampleEW(mx + 6.5);
    if (c.x < x1 - 4) {
      const side = (Math.round(mx) % 3 === 0) ? 1 : -1;
      const wx = c.x + c.tz * side * 2.30;
      const wz = c.z - c.tx * side * 2.30;
      const wy = terrainHeightAt(wx, wz) + 0.08;
      mats.foliageShrub.add(box(0.28, 0.16, 0.22), wx, wy + 0.06, wz, 0, c.yaw + 0.3, 0);
    }
  }
}

// ------------------------------------------------------------------ urban block fillers

let _globalSignSeq = 0;
let _promExtraFasciaCursor = 0;
let _promTowerSignCursor = 0;

function resolvePromenadeSlot(sideKey, blockIdx, lotInBlock, atCorner) {
  const key = `${sideKey}:${blockIdx}:${lotInBlock}`;
  // Every flagship building on the entire Shotengai receives its own unique fasciaIdx,
  // at most ONE occurrence of each wall posterIdx, and non-repeating vertical towerSigns!
  const UNIQUE_SLOTS = {
    // Block 4 (z = 534..590): Hilltop Promenade Approach & `street` camera foreground
    'west:4:0': { kind: 'kissaten', w: 9.6 },
    'west:4:1': { kind: 'flagship', archStyle: 1, storeys: 4, w: 10.6, fasciaIdx: 12 },
    'west:4:2': { kind: 'shotengai', storeys: 3, w: 8.4 },
    'west:4:3': { kind: 'flagship', archStyle: 5, storeys: 4, w: 10.2, fasciaIdx: 19 },
    'east:4:0': { kind: 'flagship', archStyle: 0, storeys: 4, w: 10.8, fasciaIdx: 18 },
    'east:4:1': { kind: 'machiya', w: 7.8 },
    'east:4:2': { kind: 'shotengai', storeys: 3, w: 8.6 },
    'east:4:3': { kind: 'flagship', archStyle: 2, storeys: 4, w: 10.2, fasciaIdx: 13 },

    // Block 3 (z = 444..518): Upper Hillside Curve framed inside z = 514 Grand Arch!
    'west:3:0': { kind: 'flagship', archStyle: 3, storeys: 4, w: 10.4, fasciaIdx: 14, posterIdx: 5 },
    'west:3:1': { kind: 'machiya', w: 7.6 },
    'west:3:2': { kind: 'flagship', landmark: 'teppan_shrine', storeys: 4, w: 10.2 },
    'west:3:3': { kind: 'shotengai', storeys: 3, w: 8.4 },
    'west:3:4': { kind: 'flagship', archStyle: 2, storeys: 4, w: 9.6, fasciaIdx: 20 },
    'west:3:5': { kind: 'flagship', landmark: 'ebisu_media', storeys: 5, w: 12.2, crown: 3 },
    'east:3:0': { kind: 'kissaten', w: 9.4 },
    'east:3:1': { kind: 'flagship', archStyle: 4, storeys: 4, w: 10.2, fasciaIdx: 5 },
    'east:3:2': { kind: 'shotengai', storeys: 4, w: 8.6 },
    'east:3:3': { kind: 'machiya', w: 7.6 },
    'east:3:4': { kind: 'flagship', archStyle: 1, storeys: 4, w: 9.8, fasciaIdx: 15 },
    'east:3:5': { kind: 'flagship', landmark: 'shochikuza', storeys: 5, w: 13.2 },

    // Block 2 (z = 332..428): Mid-Hillside S-Bend Culinary & Lantern Colonnade Heart
    'west:2:0': { kind: 'kissaten', w: 9.4 },
    'west:2:1': { kind: 'flagship', archStyle: 2, storeys: 4, w: 9.8, fasciaIdx: 27 },
    'west:2:2': { kind: 'flagship', landmark: 'genroku_sushi', storeys: 3, w: 9.8 },
    'west:2:3': { kind: 'shotengai', storeys: 3, w: 8.2 },
    'west:2:4': { kind: 'flagship', landmark: 'osaka_ohsho', storeys: 4, w: 10.6 },
    'west:2:5': { kind: 'flagship', archStyle: 1, storeys: 4, w: 10.0, fasciaIdx: 30 },
    'west:2:6': { kind: 'machiya', w: 7.6 },
    'west:2:7': { kind: 'flagship', archStyle: 5, storeys: 5, w: 10.4, fasciaIdx: 6, crown: 0 },
    'east:2:0': { kind: 'flagship', archStyle: 4, storeys: 5, w: 10.6, fasciaIdx: 3, crown: 2 },
    'east:2:1': { kind: 'machiya', w: 7.8 },
    'east:2:2': { kind: 'flagship', landmark: 'kinryu_dragon', storeys: 3, w: 10.6 },
    'east:2:3': { kind: 'flagship', archStyle: 0, storeys: 4, w: 10.2, fasciaIdx: 11, posterIdx: 4 },
    'east:2:4': { kind: 'flagship', landmark: 'imai', storeys: 3, w: 9.8 },
    'east:2:5': { kind: 'flagship', landmark: 'kani_doraku', storeys: 4, w: 10.8 },
    'east:2:6': { kind: 'flagship', archStyle: 3, storeys: 4, w: 10.4, fasciaIdx: 33 },
    'east:2:7': { kind: 'shotengai', storeys: 3, w: 8.6 },

    // Block 1 (z = 240..316): Lower-Hill Curve Sweeping Toward The Stack
    'west:1:5': { kind: 'flagship', landmark: 'otako_octopus', storeys: 4, w: 10.4 },
    'east:1:3': { kind: 'flagship', landmark: 'zuboraya_fugu', storeys: 4, w: 10.2 },
  };
  if (UNIQUE_SLOTS[key]) return UNIQUE_SLOTS[key];

  const mixHash = (blockIdx * 7 + lotInBlock * 3 + (sideKey === 'east' ? 5 : 0)) % 9;
  if (atCorner && mixHash % 3 === 0) return { kind: 'kissaten', w: 9.4 };
  if (mixHash === 1) return { kind: 'machiya', w: 7.6 };
  if (mixHash === 3 || mixHash === 7) return { kind: 'shotengai', storeys: mixHash === 3 ? 3 : 4, w: 8.6 };

  // Pool of 18 unused flagship fascia indices for lower/outer blocks — walked sequentially without repeats!
  const extraPool = [21, 22, 23, 24, 25, 26, 28, 29, 31, 32, 34, 35, 36, 37, 38, 39];
  const pickedFascia = extraPool[_promExtraFasciaCursor % extraPool.length];
  _promExtraFasciaCursor += 1;
  const archStyle = (blockIdx * 2 + lotInBlock + (sideKey === 'east' ? 3 : 0)) % 6;
  const storeys = [4, 3, 4, 4, 4, 4][archStyle];
  return {
    kind: 'flagship',
    archStyle,
    storeys,
    w: 9.8 + (lotInBlock % 3) * 0.6,
    fasciaIdx: pickedFascia,
    crown: null,
  };
}

/**
 * Detects which of a building lot's 4 faces (`front`, `back`, `left`, `right`) face an adjacent
 * street/avenue (Shotengai promenade, N-S secondary avenue, or E-W cross avenue) so corner and
 * double-frontage buildings automatically wrap real 1F storefronts onto EVERY street-facing side.
 */
function detectStreetFacingSides(cx, cz, yaw, lotW, lotD, { pad = 5.6 } = {}) {
  const roads = getActiveTownSpec().roads;
  const nsXs = roads?.nsAvenueXs ?? [-600, -460, -182, 182, 460, 600];
  const ewZs = [...(roads?.northEwZs ?? []), ...(roads?.ewCrossZs ?? [])];
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);

  const probeFacesRoad = (nx, nz, halfSpan) => {
    const px = cx + nx * (halfSpan + 4.8);
    const pz = cz + nz * (halfSpan + 4.8);

    // 1. Main Shotengai Promenade (N-S curved)
    if (pz >= STREET.from - 6 && pz <= STREET.to + 12) {
      const pyaw = promenadeYaw(pz);
      const cp = Math.cos(pyaw);
      const sp = Math.sin(pyaw);
      if (Math.abs(nx * cp - nz * sp) > 0.62) {
        const dist = Math.abs(px - promenadeCenterX(pz)) * cp;
        if (dist < STREET.road + pad) return true;
      }
    }
    // 2. Secondary N-S avenues
    for (let i = 0; i < nsXs.length; i++) {
      const ax = nsXs[i];
      const ayaw = secondaryAvenueYaw(ax, pz);
      const ca = Math.cos(ayaw);
      const sa = Math.sin(ayaw);
      if (Math.abs(nx * ca - nz * sa) > 0.62) {
        const dist = Math.abs(px - secondaryAvenueX(ax, pz)) * ca;
        if (dist < 4.4 + pad) return true;
      }
    }
    // 3. E-W cross avenues
    for (let i = 0; i < ewZs.length; i++) {
      const az = ewZs[i];
      const ang = ewAvenueAngle(az, px);
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      if (Math.abs(-nx * sa + nz * ca) > 0.62) {
        const dist = Math.abs(pz - ewAvenueZ(az, px)) * ca;
        if (dist < 4.2 + pad) return true;
      }
    }
    return false;
  };

  return {
    front: probeFacesRoad(sinY, cosY, lotD * 0.5),
    back: probeFacesRoad(-sinY, -cosY, lotD * 0.5),
    right: probeFacesRoad(cosY, -sinY, lotW * 0.5),
    left: probeFacesRoad(-cosY, sinY, lotW * 0.5),
  };
}

/**
 * Populates a commercial frontage strip along curved hillside or lowland avenues.
 */
function populateCommercialStrip(mats, rnd, {
  axis = 'z',
  fixedCoord,
  from,
  to,
  yaw,
  crossCoords = [],
  detail = true,
  allowSuper = false,
  mode = 'retail',
  sideKey = 'west',
  baseAvenueX = null,
  baseAvenueZ = null,
  storeyOffset = 0,
}) {
  let cursor = from;
  const depth = mode === 'dotonbori' ? 12.2 : 11.4;
  let stripSeq = sideKey === 'east' ? 17 : 0;
  let currentBlock = -1;
  let lotInBlock = 0;
  const resolvedCross = axis === 'z'
    ? crossCoords.map((c) => {
      const sampleNS = mode === 'dotonbori'
        ? samplePromenadeCenter
        : (baseAvenueX !== null ? (z) => sampleSecondaryAvenueCenter(baseAvenueX, z) : (z) => ({ x: fixedCoord, z }));
      return intersectNSWithEW(sampleNS, c);
    })
    : crossCoords;

  while (cursor < to - 5.5) {
    const nearCross = resolvedCross.find((c) => cursor + 8 > c - 8.2 && cursor < c + 8.2);
    if (nearCross !== undefined) {
      cursor = nearCross + 8.6;
      continue;
    }

    const distToNextCross = resolvedCross
      .filter((c) => c > cursor)
      .reduce((min, c) => Math.min(min, c - 8.2 - cursor), to - cursor);

    if (distToNextCross < 6.0) {
      cursor += distToNextCross + 16.8;
      continue;
    }

    const blockIdx = resolvedCross.filter((c) => c < cursor).length - 1;
    if (blockIdx !== currentBlock) {
      currentBlock = blockIdx;
      lotInBlock = 0;
    }

    const atCorner = resolvedCross.some((c) => Math.abs(cursor - (c + 8.6)) < 2.2 || Math.abs((cursor + 12) - (c - 8.2)) < 3.5);
    let lotW;
    let builderType;
    let slotSpec = null;

    if (mode === 'dotonbori') {
      slotSpec = resolvePromenadeSlot(sideKey, Math.max(0, blockIdx), lotInBlock, atCorner);
      lotW = Math.min(slotSpec.w ?? 10.0, distToNextCross);
      builderType = slotSpec.kind;
      lotInBlock += 1;
    } else if (mode === 'yokocho') {
      if (atCorner && distToNextCross >= 9.2 && rnd() < 0.55) {
        lotW = Math.min(9.4, distToNextCross);
        builderType = 'kissaten';
      } else if (rnd() < 0.54) {
        lotW = Math.min(6.4 + rnd() * 2.0, distToNextCross);
        builderType = 'machiya';
      } else {
        lotW = Math.min(6.8 + rnd() * 2.4, distToNextCross);
        builderType = 'shotengai';
      }
    } else if (allowSuper && distToNextCross >= 17.5 && rnd() < 0.16) {
      lotW = 16.8;
      builderType = 'super';
    } else if (distToNextCross >= 14.5 && rnd() < 0.017) {
      // Sparse 4–6F Japanese balcony apartment mansion with 1F street-facing shops (`1F 店舗付きマンション`)
      lotW = Math.min(13.8 + rnd() * 2.4, distToNextCross);
      builderType = 'mansion';
    } else if (atCorner && distToNextCross >= 13.0 && rnd() < 0.55) {
      lotW = Math.min(13.6, distToNextCross);
      builderType = rnd() < 0.45 ? 'konbini' : 'kissaten';
    } else if (atCorner && distToNextCross >= 9.2 && rnd() < 0.6) {
      lotW = Math.min(9.6, distToNextCross);
      builderType = 'kissaten';
    } else {
      const roll = rnd();
      if (roll < 0.52) {
        lotW = Math.min(6.8 + rnd() * 2.2, distToNextCross);
        builderType = 'machiya';
      } else {
        lotW = Math.min(7.2 + rnd() * 2.8, distToNextCross);
        builderType = 'shotengai';
      }
    }

    const mid = cursor + lotW * 0.5;
    let cx;
    let cz;
    let lotYaw = yaw;
    let lotBaseY = 0;
    let curveStepAdvance = 0;
    let walkYL;
    let walkYR;
    let rampDepth = 0;
    let plinthStyle = 'commercial';
    const hw = (lotW - 0.22) * 0.5;

    if (mode === 'dotonbori') {
      const sideSign = sideKey === 'east' ? 1 : -1;
      const roadX = promenadeCenterX(mid);
      const roadYaw = promenadeYaw(mid);
      const curv = promenadeCurvature(mid);
      const cosR = Math.cos(roadYaw);
      const sinR = Math.sin(roadYaw);
      const offsetAbs = Math.abs(fixedCoord);
      cx = roadX + sideSign * offsetAbs * cosR;
      cz = mid - sideSign * offsetAbs * sinR;
      lotYaw = (sideSign < 0 ? Math.PI * 0.5 : -Math.PI * 0.5) + roadYaw;
      walkYL = samplePromenadeCenter(mid - sideSign * hw).y + 0.20;
      walkYR = samplePromenadeCenter(mid + sideSign * hw).y + 0.20;
      lotBaseY = Math.max(walkYL, walkYR) + 0.26;
      rampDepth = 1.18;
      plinthStyle = 'promenade';
      if (sideSign * curv > 0) {
        curveStepAdvance = lotW * Math.min(0.10, Math.abs(curv) * (offsetAbs + 3.0));
      }
    } else if (axis === 'z' && baseAvenueX !== null) {
      const sideSign = fixedCoord > baseAvenueX ? 1 : -1;
      const roadX = secondaryAvenueX(baseAvenueX, mid);
      const roadYaw = secondaryAvenueYaw(baseAvenueX, mid);
      const offsetAbs = Math.abs(fixedCoord - baseAvenueX);
      cx = roadX + sideSign * offsetAbs * Math.cos(roadYaw);
      cz = mid - sideSign * offsetAbs * Math.sin(roadYaw);
      lotYaw = (sideSign < 0 ? Math.PI * 0.5 : -Math.PI * 0.5) + roadYaw;
      if (cz > HILL.toeZ) {
        const cosL = Math.cos(lotYaw);
        const sinL = Math.sin(lotYaw);
        const zToe = depth * 0.5 + 0.20 + 1.12;
        walkYL = terrainHeightAt(cx - hw * cosL + zToe * sinL, cz + hw * sinL + zToe * cosL) + 0.20;
        walkYR = terrainHeightAt(cx + hw * cosL + zToe * sinL, cz - hw * sinL + zToe * cosL) + 0.20;
        lotBaseY = Math.max(walkYL, walkYR) + 0.24;
        rampDepth = 1.12;
      }
    } else if (axis === 'x' && baseAvenueZ !== null) {
      const sideSign = fixedCoord > baseAvenueZ ? 1 : -1;
      const roadZ = ewAvenueZ(baseAvenueZ, mid);
      const roadAng = ewAvenueAngle(baseAvenueZ, mid);
      const offsetAbs = Math.abs(fixedCoord - baseAvenueZ);
      cx = mid - sideSign * offsetAbs * Math.sin(roadAng);
      cz = roadZ + sideSign * offsetAbs * Math.cos(roadAng);
      lotYaw = (sideSign < 0 ? 0 : Math.PI) - roadAng;
      if (cz > HILL.toeZ && Math.abs(cx - promenadeCenterX(cz)) < 23.6) {
        cursor += lotW + 0.4;
        continue;
      }
      if ([-600, -460, -182, 182, 460, 600].some((ax) => Math.abs(cx - secondaryAvenueX(ax, cz)) < 21.2)) {
        cursor += lotW + 0.4;
        continue;
      }
      if (cz > HILL.toeZ) {
        const cosL = Math.cos(lotYaw);
        const sinL = Math.sin(lotYaw);
        const zToe = depth * 0.5 + 0.20 + 1.12;
        walkYL = terrainHeightAt(cx - hw * cosL + zToe * sinL, cz + hw * sinL + zToe * cosL) + 0.19;
        walkYR = terrainHeightAt(cx + hw * cosL + zToe * sinL, cz - hw * sinL + zToe * cosL) + 0.19;
        const backX = cx - sinL * (depth * 0.5);
        const backZ = cz - cosL * (depth * 0.5);
        const backY = Math.max(terrainHeightAt(backX - hw * cosL, backZ + hw * sinL), terrainHeightAt(backX + hw * cosL, backZ - hw * sinL));
        lotBaseY = Math.max(walkYL, walkYR, backY - 0.55) + 0.24;
        rampDepth = 1.12;
      }
    } else {
      cx = axis === 'z' ? fixedCoord : mid;
      cz = axis === 'z' ? mid : fixedCoord;
      if (cz > HILL.toeZ) {
        if (Math.abs(cx - promenadeCenterX(cz)) < 23.2) {
          cursor += lotW + 0.4;
          continue;
        }
        if ([182, -182, 460, -460].some((ax) => Math.abs(cx - secondaryAvenueX(ax, cz)) < 20.8)) {
          cursor += lotW + 0.4;
          continue;
        }
        const cosL = Math.cos(lotYaw);
        const sinL = Math.sin(lotYaw);
        const zToe = depth * 0.5 + 0.20 + 1.12;
        walkYL = terrainHeightAt(cx - hw * cosL + zToe * sinL, cz + hw * sinL + zToe * cosL) + 0.19;
        walkYR = terrainHeightAt(cx + hw * cosL + zToe * sinL, cz - hw * sinL + zToe * cosL) + 0.19;
        const backZ = cz - cosL * (depth * 0.5);
        const backY = Math.max(terrainHeightAt(cx - hw, backZ), terrainHeightAt(cx + hw, backZ));
        lotBaseY = Math.max(walkYL, walkYR, backY - 0.55) + 0.24;
        rampDepth = 1.12;
      }
    }

    if (!insideAnyPlotPlaza(cx, cz, 5)) {
      const lot = new LotContext(cx, cz, lotYaw, lotBaseY);
      if (cz > HILL.toeZ - 4) {
        addHillsideRetainingBase(lot, mats, {
          w: lotW - 0.22,
          d: depth,
          depthDown: 4.2,
          style: plinthStyle,
          bz: -0.10,
          walkYL,
          walkYR,
          rampDepth,
        });
      }
      _globalSignSeq = (_globalSignSeq + 1) % mats.sleeveSigns.length;
      const signSeed = _globalSignSeq;
      const shopSides = detectStreetFacingSides(cx, cz, lotYaw, lotW, depth, { pad: 6.2 });
      shopSides.front = true;

      if (builderType === 'flagship') {
        const crownIdx = slotSpec?.crown ?? null;
        const baseStoreys = slotSpec?.storeys ?? 4;
        const stCount = storeyOffset !== 0 ? Math.max(2, Math.min(6, baseStoreys + storeyOffset)) : baseStoreys;
        const aStyle = slotSpec?.archStyle ?? 0;
        const hasTower = (slotSpec?.landmark && slotSpec.landmark !== 'osaka_ohsho' && stCount >= 4)
          || ((aStyle === 3 || aStyle === 4) && (stripSeq % 3 === 0));
        const assignedTowerIdx = hasTower ? (_promTowerSignCursor++) : null;
        const assignedSleeveIdx = (!hasTower && (slotSpec?.landmark || aStyle >= 3) && (stripSeq % 2 === 1))
          ? ((_globalSignSeq = (_globalSignSeq + 1) % mats.sleeveSigns.length)) : null;
        buildDotonboriFlagship(lot, mats, rnd, {
          w: lotW - 0.18,
          d: depth,
          storeys: stCount,
          seq: crownIdx !== null ? crownIdx : stripSeq,
          landmark: slotSpec?.landmark ?? null,
          archStyle: aStyle,
          fasciaIdx: slotSpec?.fasciaIdx ?? null,
          withRooftopCrown: crownIdx !== null,
          posterIdx: slotSpec?.posterIdx ?? null,
          towerIdx: assignedTowerIdx,
          sleeveIdx: assignedSleeveIdx,
          shopSides,
        });
        stripSeq += 1;
      } else if (builderType === 'mansion') {
        const rawMStoreys = 4 + Math.floor(rnd() * 3);
        const mStoreys = storeyOffset !== 0 ? Math.max(4, Math.min(7, rawMStoreys + storeyOffset)) : rawMStoreys;
        buildJapaneseMansion(lot, mats, rnd, { w: lotW - 0.25, d: depth, storeys: mStoreys, signSeed, shopSides });
      } else if (builderType === 'konbini') {
        buildKonbini(lot, mats, rnd, { w: lotW - 0.3, d: depth, twoStorey: rnd() < 0.42, detail, shopSides });
      } else if (builderType === 'super') {
        buildNeighborhoodSuper(lot, mats, rnd, { w: lotW - 0.4, d: depth + 1.5, detail, shopSides });
      } else if (builderType === 'kissaten') {
        buildKissatenCorner(lot, mats, rnd, { w: lotW - 0.3, d: depth - 0.6, detail, shopSides });
      } else if (builderType === 'machiya') {
        buildMachiyaShop(lot, mats, rnd, { w: lotW - 0.25, d: depth - 0.5, detail, signSeed, shopSides });
      } else {
        const sRoll = rnd();
        const rawStoreys = sRoll < 0.48 ? 2 : (sRoll < 0.88 ? 3 : 4);
        const storeys = storeyOffset !== 0 ? Math.max(2, Math.min(5, rawStoreys + storeyOffset)) : rawStoreys;
        buildShotengaiBuilding(lot, mats, rnd, { w: lotW - 0.25, d: depth, storeys, detail, signSeed, shopSides });
      }
      if (mode === 'yokocho') {
        const frontZ = depth * 0.5 + 0.32;
        addChochinRow(lot, mats, {
          x0: -lotW * 0.34,
          x1: lotW * 0.34,
          y: 2.96,
          z: frontZ,
          count: Math.max(2, Math.round(lotW / 2.6)),
          red: rnd() < 0.58,
          rich: detail,
          seed: signSeed + 1,
          tall: true,
        });
        if (rnd() < 0.68) {
          _globalSignSeq = (_globalSignSeq + 1) % mats.sleeveSigns.length;
          addSleeveSign(lot, mats, _globalSignSeq, { x: lotW * 0.38, y: 4.45, z: frontZ - 0.1 });
        }
      }
    }

    cursor += lotW + curveStepAdvance + (mode === 'dotonbori' ? 0.18 : 0.3 + rnd() * 0.35);
  }
}

/**
 * Dynamically clamps an E-W residential strip `[x0, x1]` at `z` so terraced house lots
 * stay cleanly outside the winding Shotengai & curving secondary N-S avenues!
 */
function clampResidentialSpanAtZ(x0, x1, z, nsAvenueXs = [-600, -460, -182, 182, 460, 600]) {
  let a = x0;
  let b = x1;
  const mid = (x0 + x1) * 0.5;
  if (z > HILL.toeZ) {
    const promX = promenadeCenterX(z);
    const promClear = Math.max(23.2, STREET.road + STREET.walk + 16.1);
    if (mid < promX) {
      b = Math.min(b, promX - promClear);
    } else {
      a = Math.max(a, promX + promClear);
    }
  }

  for (const baseAx of nsAvenueXs) {
    const sx = secondaryAvenueX(baseAx, z);
    const hasComm = (Math.abs(baseAx) === 182 && z > -355 && z < 590)
      || (Math.abs(baseAx) === 460 && z > -355 && z < 590)
      || (Math.abs(baseAx) === 600 && z > 140 && z < 590);
    const clear = hasComm ? 21.0 : 8.2;
    if (mid < sx) {
      b = Math.min(b, sx - clear);
    } else {
      a = Math.max(a, sx + clear);
    }
  }
  return [a, b];
}

function placeTerracedIkkodate(mats, rnd, cx, cz, yaw, lotW, lotD, laneZ, targetH = null, forceTier = null) {
  let baseY = 0;
  let retainDepth = 0;
  let walkYL;
  let walkYR;
  if (cz > HILL.toeZ) {
    const hw = (lotW - 0.18) * 0.5;
    const hd = lotD * 0.5;
    const cosL = Math.cos(yaw);
    const sinL = Math.sin(yaw);
    const zToe = hd - 0.06 + 0.80;
    walkYL = terrainHeightAt(cx - hw * cosL + zToe * sinL, cz + hw * sinL + zToe * cosL) + 0.07;
    walkYR = terrainHeightAt(cx + hw * cosL + zToe * sinL, cz - hw * sinL + zToe * cosL) + 0.07;
    const yCorners = [
      terrainHeightAt(cx - hw, cz - hd),
      terrainHeightAt(cx + hw, cz - hd),
      terrainHeightAt(cx - hw, cz + hd),
      terrainHeightAt(cx + hw, cz + hd),
    ];
    const minY = Math.min(...yCorners);
    const maxY = Math.max(...yCorners);
    baseY = Math.max(walkYL + 0.28, walkYR + 0.28, maxY - 0.22);
    retainDepth = Math.max(1.45, baseY - minY + 1.05);
  }

  const dist = Math.hypot(cx, cz - 310);
  const tier = forceTier !== null ? forceTier : (dist < 260 ? 2 : (dist < 460 ? 1 : 0));
  const lot = new LotContext(cx, cz, yaw, baseY);
  if (retainDepth > 0) {
    addHillsideRetainingBase(lot, mats, {
      w: lotW,
      d: lotD,
      depthDown: retainDepth,
      style: 'residential',
      walkYL,
      walkYR,
      rampDepth: Math.abs(cz - laneZ) > 1.0 ? 0.80 : 0,
    });
  }
  buildRandomIkkodate(lot, mats, rnd, { lotW, lotD, tier, targetH });
}

/**
 * Builds a Japanese neighborhood mini pocket park (`微型迷你口袋公园 / 児童遊園 / ポケットパーク`)
 * anchored by an iconic tall centerpiece tree (`大树`, 7.5–10.5 m), decomposed-granite courtyard,
 * tree-planter seat ring, wooden benches, low steel park fence + U-bollards, warm globe lamp,
 * and varied neighborhood touches (mini sandbox/slide, drinking fountain, or noticeboard).
 */
function placePocketGreenSpace(mats, rnd, cx, cz, yaw, lotW, lotD, laneZ, lampSpots = null) {
  if (lotW < 3.2 || lotD < 3.5) return;
  let baseY = terrainHeightAt(cx, cz) + 0.04;
  let retainDepth = 0;
  let walkYL;
  let walkYR;
  if (cz > HILL.toeZ || baseY > 0.25) {
    const hw = (lotW - 0.18) * 0.5;
    const hd = lotD * 0.5;
    const cosL = Math.cos(yaw);
    const sinL = Math.sin(yaw);
    const zToe = hd - 0.06 + 0.80;
    walkYL = terrainHeightAt(cx - hw * cosL + zToe * sinL, cz + hw * sinL + zToe * cosL) + 0.07;
    walkYR = terrainHeightAt(cx + hw * cosL + zToe * sinL, cz - hw * sinL + zToe * cosL) + 0.07;
    const yCorners = [
      terrainHeightAt(cx - hw, cz - hd),
      terrainHeightAt(cx + hw, cz - hd),
      terrainHeightAt(cx - hw, cz + hd),
      terrainHeightAt(cx + hw, cz + hd),
    ];
    const minY = Math.min(...yCorners);
    const maxY = Math.max(...yCorners);
    baseY = Math.max(walkYL + 0.24, walkYR + 0.24, maxY - 0.25);
    retainDepth = Math.max(1.45, baseY - minY + 1.15);
  }

  const lot = new LotContext(cx, cz, yaw, baseY);
  if (retainDepth > 0) {
    addHillsideRetainingBase(lot, mats, {
      w: lotW,
      d: lotD,
      depthDown: retainDepth,
      style: 'residential',
      walkYL,
      walkYR,
      rampDepth: Math.abs(cz - laneZ) > 1.0 ? 0.80 : 0,
    });
  }

  const w = lotW - 0.28;
  const d = lotD - 0.28;
  const gravelMat = mats.parkGravel ?? mats.sidewalk;

  // Compact curved-road wedge / micro-pocket green corner
  if (w < 5.6 || d < 5.6) {
    lot.addBox(mats.concrete, w, 0.16, d, 0, 0.08, 0);
    lot.addBox(gravelMat, w - 0.36, 0.07, d - 0.36, 0, 0.195, 0);
    const pitW = Math.min(2.6, w - 0.9);
    const pitD = Math.min(2.6, d - 0.9);
    { const gr = Math.min(pitW, pitD) * 0.46; lot.add(mats.parkGrass, new THREE.CylinderGeometry(gr, gr, 0.06, 20), 0, 0.225, -d * 0.08); }
    const flowerMat = mats.flowers[Math.floor(rnd() * mats.flowers.length)];
    lot.addBox(flowerMat, w - 0.85, 0.18, 0.46, 0, 0.28, d * 0.5 - 0.52);
    const style = rnd() < 0.72 ? 'leafy' : (rnd() < 0.55 ? 'autumn' : 'pine');
    addGardenTree(lot, mats, 0, -d * 0.08, 1.25 + rnd() * 0.35, style, true);
    return;
  }

  // Helper: low tubular steel perimeter park fence (`公園柵`) + wooden slatted bench
  const addParkFence = (x0, z0, x1, z1) => {
    const dx = x1 - x0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dz);
    if (len < 0.8) return;
    const ang = Math.atan2(dx, dz);
    const mx = (x0 + x1) * 0.5;
    const mz = (z0 + z1) * 0.5;
    lot.addBox(mats.darkMetal, 0.04, 0.04, len, mx, 0.96, mz, 0, ang, 0);
    lot.addBox(mats.darkMetal, 0.03, 0.03, len, mx, 0.56, mz, 0, ang, 0);
    const posts = Math.max(2, Math.round(len / 2.2));
    for (let i = 0; i <= posts; i++) {
      const t = i / posts;
      lot.addBox(mats.darkMetal, 0.055, 0.86, 0.055, x0 + dx * t, 0.56, z0 + dz * t);
    }
  };
  const addParkBench = (bx, bz, byaw) => {
    const bSub = lot.subContext(bx, bz, byaw, 0.22);
    bSub.addBox(mats.woodWarm, 1.85, 0.065, 0.46, 0, 0.42, 0);
    bSub.addBox(mats.woodWarm, 1.85, 0.36, 0.055, 0, 0.67, -0.22, -0.14, 0, 0);
    bSub.addBox(mats.darkMetal, 0.07, 0.42, 0.44, -0.74, 0.21, 0);
    bSub.addBox(mats.darkMetal, 0.07, 0.42, 0.44, 0.74, 0.21, 0);
  };
  const addEntryBollards = (edgeZ, count = 3) => {
    const span = count === 3 ? 2.4 : 1.44;
    for (let i = 0; i < count; i++) {
      const bx = count === 1 ? 0 : (-span * 0.5 + (span * i) / (count - 1));
      lot.addBox(mats.silverMetal, 0.05, 0.68, 0.05, bx - 0.24, 0.52, edgeZ);
      lot.addBox(mats.silverMetal, 0.05, 0.68, 0.05, bx + 0.24, 0.52, edgeZ);
      lot.addBox(mats.silverMetal, 0.54, 0.05, 0.05, bx, 0.86, edgeZ);
    }
  };
  const addParkLamp = (lampX, lampZ, h = 3.35) => {
    lot.addBox(mats.darkMetal, 0.11, h, 0.11, lampX, 0.18 + h * 0.5, lampZ);
    lot.addBox(mats.darkMetal, 0.28, 0.08, 0.28, lampX, 0.18 + h, lampZ);
    lot.addBox(mats.warmLamp, 0.34, 0.34, 0.34, lampX, 0.36 + h, lampZ);
    if (lampSpots) {
      const cosL = Math.cos(yaw);
      const sinL = Math.sin(yaw);
      const wx = cx + lampX * cosL + lampZ * sinL;
      const wz = cz - lampX * sinL + lampZ * cosL;
      lampSpots.push({ x: wx, y: baseY + h + 0.40, z: wz, groundY: baseY + 0.22, radius: 17 });
    }
  };

  // Spacious 4× Neighborhood Pocket Park (`街区公園 / 児童公園`, ~22–28 m × ~19–25 m = ~450–680 m²,
  // or extra-wide single-strip park `w >= 18 m`):
  const isLargePark = (w >= 17.5 && d >= 16.0) || (w >= 20.0 && d >= 10.5);
  if (isLargePark) {
    const dualEntrance = d >= 16.0;
    const fx = w * 0.5 - 0.24;
    const fzBack = -d * 0.5 + 0.24;
    const fzFront = d * 0.5 - 0.24;
    const entryW = Math.min(4.8, w * 0.24);
    const wingStart = entryW * 0.5 + 0.45;

    // 1. Concrete curb + generous sunlit decomposed-granite open central plaza + wrapping lush green lawn zones
    lot.addBox(mats.concrete, w, 0.18, d, 0, 0.09, 0);
    lot.addBox(gravelMat, w - 0.44, 0.07, d - 0.44, 0, 0.205, 0);
    // Sunlit stone-chip / tiled open plaza; small green grass beds appear directly under each tree

    // Paved pedestrian walkway connecting south (and north when back-to-back) lane entrances
    lot.addBox(mats.sidewalk, entryW * 0.72, 0.06, dualEntrance ? (d - 0.6) : (d * 0.55), 0, 0.225, dualEntrance ? 0 : d * 0.20);
    // Small circular/square paved center gathering pad under the hero tree & benches
    lot.addBox(mats.sidewalk, Math.min(8.5, w * 0.36), 0.055, Math.min(7.0, d * 0.34), -w * 0.12, 0.222, -d * 0.02);

    // 2. Perimeter low park fence with open south (+Z) and north (-Z when dual) entrances + U-bollards
    addParkFence(-fx, fzBack, -fx, fzFront);
    addParkFence(fx, fzBack, fx, fzFront);
    addParkFence(-fx, fzFront, -wingStart, fzFront);
    addParkFence(wingStart, fzFront, fx, fzFront);
    addEntryBollards(fzFront - 0.10, 3);
    if (dualEntrance) {
      addParkFence(-fx, fzBack, -wingStart, fzBack);
      addParkFence(wingStart, fzBack, fx, fzBack);
      addEntryBollards(fzBack + 0.10, 3);
    } else {
      addParkFence(-fx, fzBack, fx, fzBack);
    }

    // Perimeter low clipped hedges & vibrant seasonal flowerbeds framing the entrances
    const flowerA = mats.flowers[Math.floor(rnd() * mats.flowers.length)];
    const flowerB = mats.flowers[Math.floor(rnd() * mats.flowers.length)];
    lot.addBox(mats.hedge, Math.min(5.2, fx - wingStart - 0.4), 0.58, 0.48, -fx + 0.4 + Math.min(2.6, (fx - wingStart - 0.4) * 0.5), 0.48, fzFront - 0.48);
    lot.addBox(mats.hedge, Math.min(5.2, fx - wingStart - 0.4), 0.58, 0.48, fx - 0.4 - Math.min(2.6, (fx - wingStart - 0.4) * 0.5), 0.48, fzFront - 0.48);
    lot.addBox(flowerA, 2.8, 0.18, 0.48, -wingStart - 1.6, 0.32, fzFront - 0.95);
    lot.addBox(flowerB, 2.8, 0.18, 0.48, wingStart + 1.6, 0.32, fzFront - 0.95);
    if (dualEntrance) {
      lot.addBox(flowerB, 2.6, 0.18, 0.48, -wingStart - 1.6, 0.32, fzBack + 0.95);
      lot.addBox(flowerA, 2.6, 0.18, 0.48, wingStart + 1.6, 0.32, fzBack + 0.95);
    }

    // 3. Hero BIG LANDMARK TREE (`シンボルツリー / 大树`, 10.5–13.0 m tall!) + spacious timber seat-ring planter
    const heroSide = rnd() < 0.5 ? -1 : 1;
    const heroX = heroSide * Math.min(w * 0.24, 5.6);
    const heroZ = dualEntrance ? (-d * 0.12) : (-d * 0.16);
    const heroStyleRoll = rnd();
    const heroStyle = heroStyleRoll < 0.68 ? 'leafy' : (heroStyleRoll < 0.86 ? 'autumn' : 'pine');
    const heroScale = 1.24 + rnd() * 0.26;
    const ringR = 1.85;
    lot.addBox(mats.concrete, ringR * 2, 0.40, ringR * 2, heroX, 0.40, heroZ);
    { const gr = ringR * 0.82; lot.add(mats.parkGrass, new THREE.CylinderGeometry(gr, gr, 0.09, 20), heroX, 0.62, heroZ); }
    for (const s of [-1, 1]) {
      lot.addBox(mats.woodWarm, ringR * 2.08, 0.08, 0.40, heroX, 0.62, heroZ + s * (ringR - 0.12));
      lot.addBox(mats.woodWarm, 0.40, 0.08, ringR * 1.56, heroX + s * (ringR - 0.12), 0.62, heroZ);
    }
    addBigParkTree(lot, mats, heroX, heroZ, heroScale, heroStyle);

    // 2–3 Companion shade trees tucked into opposite lawn corners so the park reads as a lush green oasis
    const compStyleA = heroStyle === 'leafy' ? (rnd() < 0.45 ? 'autumn' : 'leafy') : 'leafy';
    const compStyleB = rnd() < 0.72 ? 'leafy' : 'pine';
    const cAx = -heroSide * Math.min(w * 0.34, 7.8);
    const cAz = fzBack + 3.2;
    lot.addBox(mats.concrete, 3.0, 0.12, 3.0, cAx, 0.24, cAz);
    lot.add(mats.parkGrass, new THREE.CylinderGeometry(1.18, 1.18, 0.07, 20), cAx, 0.29, cAz);
    addBigParkTree(lot, mats, cAx, cAz, 0.86 + rnd() * 0.22, compStyleA);
    if (dualEntrance) {
      const cBx = heroSide * Math.min(w * 0.34, 7.6);
      const cBz = fzFront - 3.6;
      lot.addBox(mats.concrete, 2.8, 0.12, 2.8, cBx, 0.24, cBz);
      lot.add(mats.parkGrass, new THREE.CylinderGeometry(1.08, 1.08, 0.07, 20), cBx, 0.29, cBz);
      addBigParkTree(lot, mats, cBx, cBz, 0.80 + rnd() * 0.20, compStyleB);
      const cCx = -heroSide * Math.min(w * 0.36, 8.2);
      const cCz = fzFront - 3.2;
      lot.add(mats.parkGrass, new THREE.CylinderGeometry(0.95, 0.95, 0.06, 20), cCx, 0.24, cCz);
      addGardenTree(lot, mats, cCx, cCz, 1.25 + rnd() * 0.30, 'leafy', true);
    } else {
      const cCx = -heroSide * Math.min(w * 0.36, 8.2);
      const cCz = -d * 0.18;
      lot.add(mats.parkGrass, new THREE.CylinderGeometry(1.0, 1.0, 0.06, 20), cCx, 0.24, cCz);
      addGardenTree(lot, mats, cCx, cCz, 1.35 + rnd() * 0.30, compStyleB, true);
    }

    // 4. Wooden shade pergola (`パーゴラ`) + 3–4 park benches around the sunlit courtyard
    const pergX = heroSide * Math.min(w * 0.25, 5.4);
    const pergZ = dualEntrance ? (d * 0.22) : (d * 0.18);
    // 4 timber posts + overhead shade slats
    for (const sx of [-1.85, 1.85]) {
      for (const sz of [-1.25, 1.25]) {
        lot.addBox(mats.woodDark, 0.14, 2.55, 0.14, pergX + sx, 1.48, pergZ + sz);
      }
      lot.addBox(mats.woodWarm, 0.14, 0.16, 2.95, pergX + sx, 2.74, pergZ);
    }
    for (let sl = -3; sl <= 3; sl++) {
      lot.addBox(mats.woodWarm, 4.15, 0.08, 0.10, pergX, 2.86, pergZ + sl * 0.38);
    }
    const playX = -heroSide * Math.min(w * 0.24, 5.2);
    const playZ = dualEntrance ? (d * 0.04) : (d * 0.06);
    const sbW = 3.8;
    const sbD = 2.8;
    const sbZ = playZ + (dualEntrance ? 2.4 : 0.4);
    const benchClearX = Math.max(1.85, Math.min(2.25, Math.abs(playX) - sbW * 0.5 - 0.85));
    addParkBench(pergX - 0.95, pergZ, 0);
    addParkBench(pergX + 0.95, pergZ, 0);
    addParkBench(-heroSide * benchClearX, dualEntrance ? (d * 0.14) : (d * 0.20), heroSide > 0 ? Math.PI * 0.45 : -Math.PI * 0.45);
    if (dualEntrance) {
      addParkBench(heroSide * 2.8, -d * 0.30, Math.PI);
    }

    // 5. Two classic warm globe park lamps (`公園灯`, 3.55 m tall) lighting both halves of the park at night
    addParkLamp(-entryW * 0.5 - 0.85, fzFront - 2.2, 3.55);
    addParkLamp(entryW * 0.5 + 0.85, dualEntrance ? (fzBack + 2.4) : (-d * 0.15), 3.55);

    // 6. Children's Play Corner on the opposite sunlit half (sandbox + mini slide + 2-seat swing set!)
    // Spacious hollow timber-curbed children's sandbox (`砂場`, 4.0 × 3.0 m) — 4 perimeter rails + recessed sand bed (zero coplanar faces)
    const sbRailT = 0.14;
    const sbRailH = 0.22;
    const sbRailY = 0.24 + sbRailH * 0.5;
    lot.addBox(mats.woodWarm, sbW + sbRailT * 2, sbRailH, sbRailT, playX, sbRailY, sbZ - (sbD + sbRailT) * 0.5);
    lot.addBox(mats.woodWarm, sbW + sbRailT * 2, sbRailH, sbRailT, playX, sbRailY, sbZ + (sbD + sbRailT) * 0.5);
    lot.addBox(mats.woodWarm, sbRailT, sbRailH, sbD, playX - (sbW + sbRailT) * 0.5, sbRailY, sbZ);
    lot.addBox(mats.woodWarm, sbRailT, sbRailH, sbD, playX + (sbW + sbRailT) * 0.5, sbRailY, sbZ);
    lot.addBox(mats.parkSand ?? gravelMat, sbW, 0.14, sbD, playX, 0.24 + 0.07, sbZ);
    // Classic Japanese playground slide (`すべり台`)
    const slX = playX + (heroSide > 0 ? -0.4 : 0.4);
    const slZ = playZ - (dualEntrance ? 1.8 : 2.2);
    const accent = rnd() < 0.5 ? mats.accentRed : (mats.benchBlue ?? mats.vendBlue);
    lot.addBox(accent, 0.85, 1.48, 0.82, slX - 0.85, 0.94, slZ);
    lot.addBox(mats.silverMetal, 2.25, 0.08, 0.58, slX + 0.48, 0.88, slZ, 0, 0, -0.54);
    lot.addBox(accent, 2.25, 0.16, 0.055, slX + 0.48, 0.96, slZ + 0.29, 0, 0, -0.54);
    lot.addBox(accent, 2.25, 0.16, 0.055, slX + 0.48, 0.96, slZ - 0.29, 0, 0, -0.54);

    // Classic 2-seat Japanese park swing frame (`ブランコ`) when park is deep enough
    if (dualEntrance) {
      const swX = playX;
      const swZ = -d * 0.28;
      const swAccent = mats.vendBlue ?? mats.darkMetal;
      // Top beam + angled A-frame end legs
      lot.addBox(swAccent, 3.25, 0.10, 0.10, swX, 2.55, swZ);
      for (const sx of [-1.52, 1.52]) {
        lot.addBox(swAccent, 0.08, 2.45, 0.08, swX + sx, 1.38, swZ - 0.55, 0.24, 0, 0);
        lot.addBox(swAccent, 0.08, 2.45, 0.08, swX + sx, 1.38, swZ + 0.55, -0.24, 0, 0);
      }
      // Twin swing chains & wooden seats
      for (const seatX of [-0.62, 0.62]) {
        lot.addBox(mats.silverMetal, 0.025, 1.82, 0.025, swX + seatX - 0.22, 1.62, swZ);
        lot.addBox(mats.silverMetal, 0.025, 1.82, 0.025, swX + seatX + 0.22, 1.62, swZ);
        lot.addBox(mats.woodWarm, 0.52, 0.05, 0.24, swX + seatX, 0.72, swZ);
      }
    }

    // 7. Drinking fountain (`水飲み場`) + Neighborhood noticeboard (`町内会掲示板`) by the south entrance
    const dfX = heroSide * (entryW * 0.5 + 1.35);
    const dfZ = fzFront - 1.55;
    lot.addBox(mats.concrete, 0.44, 0.90, 0.44, dfX, 0.65, dfZ);
    lot.addBox(mats.silverMetal, 0.36, 0.08, 0.36, dfX, 1.12, dfZ);
    lot.addBox(mats.concrete, 0.48, 0.18, 0.34, dfX, 0.29, dfZ + 0.42);
    if (mats.noticePoster) {
      const nbSub = lot.subContext(-heroSide * (entryW * 0.5 + 1.45), fzFront - 0.65, 0, 0.20);
      addCommunityNoticeboard(mats, nbSub.cx, nbSub.cz, nbSub.baseY, nbSub.yaw);
    }
    return;
  }

  // Standard compact mini pocket park fallback (`5.6 m .. 17.4 m`):
  lot.addBox(mats.concrete, w, 0.16, d, 0, 0.08, 0);
  lot.addBox(gravelMat, w - 0.40, 0.07, d - 0.40, 0, 0.195, 0);
  const entryW = Math.min(3.4, w * 0.36);
  lot.addBox(mats.sidewalk, entryW, 0.06, 1.55, 0, 0.215, d * 0.5 - 0.92);

  const fx = w * 0.5 - 0.22;
  const fzBack = -d * 0.5 + 0.22;
  const fzFront = d * 0.5 - 0.24;
  addParkFence(-fx, fzBack, fx, fzBack);
  addParkFence(-fx, fzBack, -fx, fzFront);
  addParkFence(fx, fzBack, fx, fzFront);
  if (w >= 7.6) {
    const wingEnd = entryW * 0.5 + 0.45;
    if (fx - wingEnd > 0.8) {
      addParkFence(-fx, fzFront, -wingEnd, fzFront);
      addParkFence(wingEnd, fzFront, fx, fzFront);
    }
  }
  addEntryBollards(fzFront - 0.08, 2);

  const flowerMat = mats.flowers[Math.floor(rnd() * mats.flowers.length)];
  const hedgeW = Math.min(w * 0.30, 3.0);
  lot.addBox(mats.hedge, hedgeW, 0.56, 0.44, -fx + 0.28 + hedgeW * 0.5, 0.48, fzBack + 0.32);
  lot.addBox(mats.hedge, hedgeW, 0.56, 0.44, fx - 0.28 - hedgeW * 0.5, 0.48, fzBack + 0.32);
  lot.addBox(flowerMat, Math.min(2.2, w * 0.22), 0.16, 0.42, -fx + 0.52 + Math.min(1.1, w * 0.11), 0.30, fzFront - 0.56);
  lot.addBox(flowerMat, Math.min(2.2, w * 0.22), 0.16, 0.42, fx - 0.52 - Math.min(1.1, w * 0.11), 0.30, fzFront - 0.56);

  const treeSide = w >= 10.5 ? (rnd() < 0.5 ? -1 : 1) : 0;
  const treeX = treeSide * Math.min(w * 0.17, 2.3);
  const treeZ = -d * 0.14;
  const treeStyleRoll = rnd();
  const treeStyle = treeStyleRoll < 0.66 ? 'leafy' : (treeStyleRoll < 0.86 ? 'autumn' : 'pine');
  const bigScale = (w >= 12.5 ? 1.04 : 0.90) + rnd() * 0.22;
  const ringR = 1.25;
  lot.addBox(mats.concrete, ringR * 2, 0.38, ringR * 2, treeX, 0.38, treeZ);
  { const gr = ringR * 0.78; lot.add(mats.parkGrass, new THREE.CylinderGeometry(gr, gr, 0.08, 20), treeX, 0.58, treeZ); }
  for (const s of [-1, 1]) {
    lot.addBox(mats.woodWarm, ringR * 2.08, 0.07, 0.34, treeX, 0.58, treeZ + s * (ringR - 0.10));
    lot.addBox(mats.woodWarm, 0.34, 0.07, ringR * 1.56, treeX + s * (ringR - 0.10), 0.58, treeZ);
  }
  addBigParkTree(lot, mats, treeX, treeZ, bigScale, treeStyle);

  const benchSide = treeSide === 0 ? 1 : -treeSide;
  addParkBench(benchSide * Math.min(w * 0.28, 3.2), d * 0.16, benchSide > 0 ? -Math.PI * 0.42 : Math.PI * 0.42);
  addParkLamp(-benchSide * Math.min(w * 0.24, 2.2), d * 0.26, 3.15);
}

/**
 * Authentic Japanese residential vacant/open clearing (`空地 / 小空地`):
 * Sunlit pale gravel & patchy grass clearing bounded by low wooden/steel stakes and rails,
 * with occasional nostalgic stacked concrete pipes (`土管`) or a lone corner sapling.
 */
function placeVacantOpenLot(mats, rnd, cx, cz, yaw, lotW, lotD, laneZ) {
  if (lotW < 5.5 || lotD < 5.5) return;
  if (insidePcgExclusionZone(cx, cz, Math.max(lotW, lotD) * 0.5 + 1.5)) return;
  const lot = buildTerracedResidentialLot(mats, cx, cz, yaw, lotW, lotD, laneZ);
  const w = lotW - 0.34;
  const d = lotD - 0.34;
  const gravelMat = mats.parkGravel ?? mats.sidewalk;

  // Clean stone-chip / small paver clearing surface (grass only under planted corner tree)
  lot.addBox(gravelMat, w, 0.09, d, 0, 0.145, 0);

  // Low pipe-and-rail boundary markers along sides & front edge (with wide open center gap)
  const fx = w * 0.5 - 0.18;
  const fzFront = d * 0.5 - 0.20;
  const fzBack = -d * 0.5 + 0.18;
  lot.addBox(mats.concrete, w, 0.24, 0.16, 0, 0.24, fzBack);
  for (const sx of [-1, 1]) {
    lot.addBox(mats.concrete, 0.16, 0.22, d - 0.5, sx * fx, 0.23, 0);
    // Corner stakes & front boundary rails
    lot.addBox(mats.silverMetal, 0.06, 0.85, 0.06, sx * fx, 0.56, fzFront);
    lot.addBox(mats.silverMetal, 0.06, 0.85, 0.06, sx * (fx * 0.42), 0.56, fzFront);
    lot.addBox(mats.tactileYellow, fx * 0.58, 0.06, 0.04, sx * (fx * 0.71), 0.74, fzFront);
  }

  // Occasional nostalgic stacked concrete pipes (`土管`, classic Japanese vacant lot) or lone corner sapling
  const detailRoll = rnd();
  if (detailRoll < 0.34 && w >= 8.0) {
    const px = (rnd() < 0.5 ? -1 : 1) * (w * 0.14);
    const pz = -d * 0.10;
    // 2 bottom pipes + 1 stacked top pipe
    lot.addBox(mats.concrete, 0.76, 0.72, 1.95, px - 0.42, 0.54, pz);
    lot.addBox(mats.concrete, 0.76, 0.72, 1.95, px + 0.42, 0.54, pz);
    lot.addBox(mats.concrete, 0.76, 0.72, 1.95, px, 1.18, pz);
    lot.addBox(mats.darkMetal, 0.52, 0.50, 1.99, px - 0.42, 0.54, pz);
    lot.addBox(mats.darkMetal, 0.52, 0.50, 1.99, px + 0.42, 0.54, pz);
    lot.addBox(mats.darkMetal, 0.52, 0.50, 1.99, px, 1.18, pz);
  } else if (detailRoll < 0.74) {
    const sx = rnd() < 0.5 ? -1 : 1;
    const tx = sx * (w * 0.28);
    const tz = -d * 0.24;
    lot.add(mats.parkGrass, new THREE.CylinderGeometry(1.0, 1.0, 0.05, 20), tx, 0.195, tz);
    addGardenTree(lot, mats, tx, tz, 1.15 + rnd() * 0.35, rnd() < 0.75 ? 'leafy' : 'autumn', true);
  }
}

function buildTerracedResidentialLot(mats, cx, cz, yaw, lotW, lotD, laneZ) {
  let baseY = terrainHeightAt(cx, cz) + 0.04;
  let retainDepth = 0;
  let walkYL = null;
  let walkYR = null;
  if (cz > HILL.toeZ) {
    const hw = (lotW - 0.18) * 0.5;
    const hd = lotD * 0.5;
    const cosL = Math.cos(yaw);
    const sinL = Math.sin(yaw);
    const zToe = hd - 0.06 + 0.80;
    walkYL = terrainHeightAt(cx - hw * cosL + zToe * sinL, cz + hw * sinL + zToe * cosL) + 0.07;
    walkYR = terrainHeightAt(cx + hw * cosL + zToe * sinL, cz - hw * sinL + zToe * cosL) + 0.07;
    const yCorners = [
      terrainHeightAt(cx - hw, cz - hd),
      terrainHeightAt(cx + hw, cz - hd),
      terrainHeightAt(cx - hw, cz + hd),
      terrainHeightAt(cx + hw, cz + hd),
    ];
    const minY = Math.min(...yCorners);
    const maxY = Math.max(...yCorners);
    baseY = Math.max(walkYL + 0.24, walkYR + 0.24, maxY - 0.22);
    retainDepth = Math.max(1.35, baseY - minY + 0.95);
  }
  const lot = new LotContext(cx, cz, yaw, baseY);
  if (retainDepth > 0) {
    addHillsideRetainingBase(lot, mats, {
      w: lotW,
      d: lotD,
      depthDown: retainDepth,
      style: 'residential',
      walkYL,
      walkYR,
      rampDepth: Math.abs(cz - laneZ) > 1.0 ? 0.80 : 0,
    });
  }
  lot.addBox(mats.lotPad, lotW - 0.22, 0.12, lotD - 0.22, 0, 0.06, 0);
  return lot;
}

function placeTerracedMansion(mats, rnd, cx, cz, yaw, lotW, lotD, laneZ, storeys = 6, signSeed = 0, shopSidesOverride = null) {
  if (insidePcgExclusionZone(cx, cz, Math.max(lotW, lotD) * 0.5 + 1.5)) return;
  const lot = buildTerracedResidentialLot(mats, cx, cz, yaw, lotW, lotD, laneZ);
  const shopSides = shopSidesOverride ?? detectStreetFacingSides(cx, cz, yaw, lotW, lotD, { pad: 7.5 });
  // Every mansion fronts its local street/lane (`+Z`) — host a cozy 1F neighborhood shopfront
  // whenever any elevation faces a major street/avenue (or on the street-facing front of corner/avenue lots).
  buildJapaneseMansion(lot, mats, rnd, { w: lotW - 0.3, d: lotD - 0.3, storeys, signSeed, shopSides });
}

function placeTerracedParkingLot(mats, rnd, cx, cz, yaw, lotW, lotD, laneZ, signSeed = 0) {
  if (insidePcgExclusionZone(cx, cz, Math.max(lotW, lotD) * 0.5 + 1.5)) return;
  const lot = buildTerracedResidentialLot(mats, cx, cz, yaw, lotW, lotD, laneZ);
  // Lift asphalt apron 3cm cleanly above lotPad (top y=0.12) so the two planes never share a coplanar surface.
  buildMonthlyParkingLot(lot, mats, rnd, { w: lotW - 0.3, d: lotD - 0.3, signSeed, surfaceY: 0.15 });
}

function placeLazyCommercialBuilding(mats, rnd, h) {
  if (insidePcgExclusionZone(h.cx, h.cz, Math.max(h.lotW, h.lotD) * 0.5 + 1.5)) return;
  const lotW = h.lotW;
  const depth = h.lotD;
  const hw = (lotW - 0.22) * 0.5;
  const hd = depth * 0.5;
  const cosL = Math.cos(h.yaw);
  const sinL = Math.sin(h.yaw);
  let lotBaseY = terrainHeightAt(h.cx, h.cz) + 0.08;
  let retainDepth = 0;
  let walkYL = null;
  let walkYR = null;
  if (lotBaseY > 0.25 || h.cz > HILL.toeZ - 4) {
    const zToe = hd + 0.20 + 0.90;
    walkYL = terrainHeightAt(h.cx - hw * cosL + zToe * sinL, h.cz + hw * sinL + zToe * cosL) + 0.16;
    walkYR = terrainHeightAt(h.cx + hw * cosL + zToe * sinL, h.cz - hw * sinL + zToe * cosL) + 0.16;
    const yCorners = [
      terrainHeightAt(h.cx - hw, h.cz - hd),
      terrainHeightAt(h.cx + hw, h.cz - hd),
      terrainHeightAt(h.cx - hw, h.cz + hd),
      terrainHeightAt(h.cx + hw, h.cz + hd),
    ];
    const minY = Math.min(...yCorners);
    const maxY = Math.max(...yCorners);
    lotBaseY = Math.max(walkYL + 0.22, walkYR + 0.22, maxY - 0.25);
    retainDepth = Math.max(1.5, lotBaseY - minY + 1.1);
  }
  const lot = new LotContext(h.cx, h.cz, h.yaw, lotBaseY);
  if (retainDepth > 0) {
    addHillsideRetainingBase(lot, mats, {
      w: lotW - 0.20,
      d: depth,
      depthDown: retainDepth,
      style: 'commercial',
      bz: -0.10,
      walkYL,
      walkYR,
      rampDepth: 0.90,
    });
  } else {
    // Paved concrete sidewalk apron bridging the shopfront directly to the road curb
    lot.addBox(mats.sidewalk, lotW + 0.45, 0.14, 1.85, 0, 0.05, depth * 0.5 + 0.85);
  }
  const signSeed = h.seed ?? 0;
  const shopSides = h.shopSides ?? { front: true };
  if (h.kind === 'konbini') {
    buildKonbini(lot, mats, rnd, { w: lotW - 0.3, d: depth, twoStorey: Boolean(h.twoStorey), detail: true, shopSides });
  } else if (h.kind === 'super') {
    buildNeighborhoodSuper(lot, mats, rnd, { w: lotW - 0.4, d: depth, detail: true, shopSides });
  } else if (h.kind === 'kissaten') {
    buildKissatenCorner(lot, mats, rnd, { w: lotW - 0.3, d: Math.max(5.8, depth - 0.4), detail: true, shopSides });
  } else if (h.kind === 'machiya') {
    buildMachiyaShop(lot, mats, rnd, { w: lotW - 0.25, d: Math.max(5.8, depth - 0.4), detail: true, signSeed, shopSides });
  } else {
    buildShotengaiBuilding(lot, mats, rnd, {
      w: lotW - 0.25,
      d: depth,
      storeys: h.storeys ?? 3,
      detail: true,
      signSeed,
      shopSides,
    });
  }
  if (h.yokocho) {
    const frontZ = depth * 0.5 + 0.32;
    addChochinRow(lot, mats, {
      x0: -lotW * 0.34,
      x1: lotW * 0.34,
      y: 2.96,
      z: frontZ,
      count: Math.max(2, Math.round(lotW / 2.6)),
      red: rnd() < 0.58,
      rich: true,
      seed: signSeed + 1,
      tall: true,
    });
    if (rnd() < 0.60) {
      addSleeveSign(lot, mats, signSeed % mats.sleeveSigns.length, { x: lotW * 0.38, y: 4.45, z: frontZ - 0.1 });
    }
  }
}

function placeLazyAvenueLamp(mats, h) {
  const gy = h.y ?? terrainHeightAt(h.x, h.z);
  const lLot = new LotContext(h.x, h.z, h.yaw || 0, gy);
  lLot.addBox(mats.darkMetal, 0.20, 0.42, 0.20, 0, 0.21, 0);
  lLot.addBox(mats.darkMetal, 0.11, 5.55, 0.11, 0, 2.78, 0);
  const armX = h.armX ?? 0;
  const armZ = h.armZ ?? 0.92;
  const armLenX = Math.abs(armX) > 0.01 ? 1.05 : 0.08;
  const armLenZ = Math.abs(armZ) > 0.01 ? 1.05 : 0.08;
  lLot.addBox(mats.darkMetal, armLenX, 0.08, armLenZ, armX * 0.50, 5.42, armZ * 0.50);
  const hoodX = Math.abs(armX) > 0.01 ? 0.52 : 0.34;
  const hoodZ = Math.abs(armZ) > 0.01 ? 0.52 : 0.34;
  lLot.addBox(mats.darkMetal, hoodX, 0.06, hoodZ, armX * 0.92, 5.43, armZ * 0.92);
  lLot.addBox(mats.warmLamp, hoodX - 0.08, 0.14, hoodZ - 0.08, armX * 0.92, 5.34, armZ * 0.92);
}

let _resSpecialSeed = 1;

/**
 * Subdivides a superblock `[x0..x1] x [z0..z1]` into bold S-curving East-West
 * residential lanes, stepped Japanese *hinadan* detached-house terraces,
 * 5–7F Japanese mid-rise mansions (`中層マンション`), monthly asphalt parking lots (`月極駐車場`),
 * and neighborhood pocket green spaces (小绿地) filling gaps and green corners.
 */
function populateIkkodateBlock(mats, rnd, {
  x0,
  x1,
  z0,
  z1,
  baseZ0 = null,
  baseZ1 = null,
  lampSpots = null,
  resCfg = null,
  nsAvenueXs = [-600, -460, -182, 182, 460, 600],
  lazyCollector = null,
}) {
  if (x1 - x0 < 10 || z1 - z0 < 12) return;

  const lanePitch = resCfg?.lanePitch ?? 28.5;
  const parkProbDouble = resCfg?.pocketParkProb ?? 0.165;
  const parkProbSingle = Math.min(0.85, Math.max(0.20, parkProbDouble * 1.25));
  const lotWMin = resCfg?.lotWidthMin ?? 9.6;
  const lotWSpan = resCfg?.lotWidthSpan ?? 3.0;
  const lotWMinSingle = lotWMin === 9.6 ? 9.8 : lotWMin + 0.2;
  const lotWSpanSingle = lotWSpan === 3.0 ? 2.8 : Math.max(0.5, lotWSpan - 0.2);
  const isInnerShotengaiFrame = Math.abs(x0) < 180 && Math.abs(x1) < 180;

  const strips = Math.max(1, Math.round((z1 - z0) / lanePitch));
  const stripDepth = (z1 - z0) / strips;

  // Expand raw search bounds so curved N-S avenues (+/-26 m swing) clamp cleanly
  // to the actual curved road edge instead of leaving bare grey gaps.
  const searchX0 = x0 - 30;
  const searchX1 = x1 + 30;

  // Precompute all E-W strip curves so we can carve spacious 4× back-to-back neighborhood pocket parks
  // (`~22–28 m × 20–24 m` = ~500–650 m²) spanning between adjacent residential lanes with ZERO road cuts!
  const stripInfos = [];
  for (let s = 0; s < strips; s++) {
    const sz0 = z0 + s * stripDepth;
    const sz1 = sz0 + stripDepth;
    const laneBaseZ = (sz0 + sz1) * 0.5;
    const frac = (s + 0.5) / strips;
    const [sx0, sx1] = clampResidentialSpanAtZ(searchX0, searchX1, laneBaseZ, nsAvenueXs);
    const spanX = Math.max(1, sx1 - sx0);
    const sSign = ((s + Math.round((x0 + x1) * 0.01)) % 2 === 0) ? 1 : -1;
    const localAmp = Math.min(4.6, Math.max(1.8, (stripDepth - 18) * 0.42));
    const laneZFn = (x) => {
      let off = 0;
      if (baseZ0 !== null && baseZ1 !== null) {
        const d0 = ewAvenueZ(baseZ0, x) - baseZ0;
        const d1 = ewAvenueZ(baseZ1, x) - baseZ1;
        off = d0 * (1 - frac) + d1 * frac;
      }
      const u = Math.max(0, Math.min(1, (x - sx0) / spanX));
      const env = Math.sin(u * Math.PI);
      return laneBaseZ + off + sSign * env * localAmp * Math.sin(u * Math.PI * 2.0);
    };
    stripInfos.push({ sz0, sz1, laneBaseZ, sx0, sx1, laneZFn, reservedNorth: [], reservedSouth: [] });
  }

  // Reserve 4× back-to-back neighborhood pocket parks on interior seams between strip `s` south & strip `s+1` north
  if (stripDepth >= 22 && strips >= 2 && parkProbDouble > 0.005) {
    for (let s = 0; s < strips - 1; s++) {
      const A = stripInfos[s];
      const B = stripInfos[s + 1];
      if (A.sx1 - A.sx0 < 36 || B.sx1 - B.sx0 < 36) continue;
      const seamX0 = Math.max(A.sx0, B.sx0) + 12;
      const seamX1 = Math.min(A.sx1, B.sx1) - 12;
      if (seamX1 - seamX0 < 28) continue;

      let cursorX = seamX0 + 10 + rnd() * 34;
      while (cursorX + 24 < seamX1) {
        const parkW = Math.min(22.0 + rnd() * 6.0, seamX1 - cursorX);
        const halfW = parkW * 0.5;
        const midX = cursorX + halfW;
        const zNMax = Math.max(A.laneZFn(midX - halfW), A.laneZFn(midX), A.laneZFn(midX + halfW)) + 2.75;
        const zSMin = Math.min(B.laneZFn(midX - halfW), B.laneZFn(midX), B.laneZFn(midX + halfW)) - 2.75;
        const availD = zSMin - zNMax;
        if (availD >= 17.5) {
          const parkD = Math.min(24.5, availD);
          const parkCz = (zNMax + zSMin) * 0.5;
          const [rx0N, rx1N] = clampResidentialSpanAtZ(searchX0, searchX1, zNMax + 1.0, nsAvenueXs);
          const [rx0S, rx1S] = clampResidentialSpanAtZ(searchX0, searchX1, zSMin - 1.0, nsAvenueXs);
          const rx0 = Math.max(rx0N, rx0S);
          const rx1 = Math.min(rx1N, rx1S);
          if (
            midX - halfW >= rx0 + 0.8 &&
            midX + halfW <= rx1 - 0.8 &&
            !insideAnyPlotPlaza(midX, parkCz, Math.max(parkW, parkD) * 0.5 + 3.0) &&
            !insidePcgExclusionZone(midX, parkCz, Math.max(parkW, parkD) * 0.5 + 2.0)
          ) {
            const cA = sampleCurveEW(A.laneZFn, midX);
            const cB = sampleCurveEW(B.laneZFn, midX);
            const parkYaw = -((cA.angle + cB.angle) * 0.5);
            placePocketGreenSpace(mats, rnd, midX, parkCz, parkYaw, parkW, parkD, zSMin, lampSpots);
            const pad = 0.7;
            A.reservedSouth.push({ x0: midX - halfW - pad, x1: midX + halfW + pad });
            B.reservedNorth.push({ x0: midX - halfW - pad, x1: midX + halfW + pad });
            cursorX += parkW + 58 + rnd() * 48;
            continue;
          }
        }
        cursorX += 24 + rnd() * 20;
      }
      A.reservedSouth.sort((u, v) => u.x0 - v.x0);
      B.reservedNorth.sort((u, v) => u.x0 - v.x0);
    }
  }

  for (let s = 0; s < strips; s++) {
    const info = stripInfos[s];
    const { sx0, sx1, laneZFn } = info;
    if (sx1 - sx0 < 10) continue;

    if (stripDepth >= 22) {
      if (!insideAnyPlotPlaza((sx0 + sx1) * 0.5, laneZFn((sx0 + sx1) * 0.5), 2)) {
        addResidentialLaneEW(mats, laneZFn, sx0 + 0.5, sx1 - 0.5);
        // Orange convex traffic mirrors (`カーブミラー`) where local residential lanes meet avenues
        for (const [endX, dirSign] of [[sx0 + 1.8, 1], [sx1 - 1.8, -1]]) {
          const mc = sampleCurveEW(laneZFn, endX);
          const mx = mc.x - mc.tz * 2.35;
          const mz = mc.z + mc.tx * 2.35;
          if (!insideAnyPlotPlaza(mx, mz, 5)) {
            addConvexCurveMirror(mats, mx, mz, terrainHeightAt(mx, mz) + 0.06, (dirSign > 0 ? Math.PI * 0.5 : -Math.PI * 0.5) - mc.angle, 0.38 * dirSign);
          }
        }

        // Residential lane width is 4.6 m (half-width 2.30 m incl. U-ditch);
        // house lots start at 2.75 m. Place lamp posts & utility poles on the
        // outer verge (2.54 m) strictly off the asphalt and side ditch.
        let lampIdx = 0;
        for (let lx = sx0 + 11; lx < sx1 - 10; lx += 22) {
          const c = sampleCurveEW(laneZFn, lx);
          if (insideAnyPlotPlaza(c.x, c.z, 4)) continue;
          const side = (lampIdx++ % 2 === 0) ? 1 : -1;
          const nx = -c.tz;
          const nz = c.tx;
          const px = c.x + side * 2.54 * nx;
          const pz = c.z + side * 2.54 * nz;
          if (insideAnyPlotPlaza(px, pz, 4)) continue;
          if (nsAvenueXs.some((ax) => Math.abs(px - secondaryAvenueX(ax, pz)) * Math.cos(secondaryAvenueYaw(ax, pz)) < 6.4)) continue;
          if (pz >= STREET.from - 2 && pz <= STREET.to + 8 && Math.abs(px - promenadeCenterX(pz)) * Math.cos(promenadeYaw(pz)) < STREET.road + 2.4) continue;
          const gy = terrainHeightAt(px, pz);
          const lampLot = new LotContext(px, pz, -c.angle, gy);
          lampLot.addBox(mats.darkMetal, 0.09, 4.4, 0.09, 0, 1.90, 0);
          lampLot.addBox(mats.darkMetal, 0.08, 0.08, 0.80, 0, 4.05, -side * 0.40);
          lampLot.addBox(mats.warmLamp, 0.24, 0.14, 0.36, 0, 3.98, -side * 0.72);
          const poolX = px - side * 0.72 * nx;
          const poolZ = pz - side * 0.72 * nz;
          const poolGround = terrainHeightAt(poolX, poolZ);
          if (lampSpots) {
            lampSpots.push({ x: poolX, y: gy + 4.0, z: poolZ, groundY: poolGround, radius: 17 });
          }
        }
      }

      const lotD = Math.min(12.0, (stripDepth - 6.2) * 0.5);
      const rowDefs = [
        { sideSign: -1, baseYaw: 0 },
        { sideSign: 1, baseYaw: Math.PI },
      ];

      let innerPoleIdx = 0;
      const lanePoles = [];
      for (let px = sx0 + 12; px < sx1 - 10; px += 48) {
        const c = sampleCurveEW(laneZFn, px);
        const pz = c.z + 2.54 * c.tx;
        const ppx = c.x - 2.54 * c.tz;
        if (!insideAnyPlotPlaza(ppx, pz, 4)
          && !nsAvenueXs.some((ax) => Math.abs(ppx - secondaryAvenueX(ax, pz)) * Math.cos(secondaryAvenueYaw(ax, pz)) < 6.4)) {
          const py = terrainHeightAt(ppx, pz);
          const pYaw = Math.PI * 0.5 - c.angle;
          addUtilityPole(mats, ppx, pz, rnd() < 0.32, 0, 1, innerPoleIdx, py, pYaw, innerPoleIdx % 2 === 0);
          lanePoles.push({ x: ppx, y: py, z: pz, yaw: pYaw });
          innerPoleIdx++;
        }
      }
      for (let i = 0; i < lanePoles.length - 1; i++) {
        const A = lanePoles[i];
        const B = lanePoles[i + 1];
        const span = Math.hypot(B.x - A.x, B.z - A.z);
        if (span < 62) {
          mats.wire.add(wireGeometry([A.x, A.y + 8.95, A.z], [B.x, B.y + 8.95, B.z], span * 0.018, 0.018));
          mats.wire.add(wireGeometry([A.x, A.y + 6.88, A.z], [B.x, B.y + 6.88, B.z], span * 0.022, 0.016));
        }
      }

      for (const row of rowDefs) {
        const offAbs = 2.75 + lotD * 0.5;
        const rowReserved = row.sideSign > 0 ? info.reservedSouth : info.reservedNorth;
        let lx = sx0 + 0.8;
        let lastWasSpecial = false;
        while (lx < sx1 - 3.6) {
          // Skip intervals occupied by a 4× back-to-back neighborhood pocket park
          let nextRes = null;
          let jumpedPark = false;
          for (let ri = 0; ri < rowReserved.length; ri++) {
            const rv = rowReserved[ri];
            if (lx >= rv.x0 - 0.5 && lx < rv.x1) {
              lx = rv.x1 + 0.35;
              lastWasSpecial = true;
              jumpedPark = true;
              break;
            }
            if (rv.x0 > lx) {
              nextRes = rv;
              break;
            }
          }
          if (jumpedPark) continue;

          const limitX = nextRes ? Math.min(sx1 - 0.8, nextRes.x0 - 0.35) : (sx1 - 0.8);
          const rem = limitX - lx;
          if (rem < 8.0) {
            if (nextRes) {
              lx = nextRes.x1 + 0.35;
              lastWasSpecial = true;
              continue;
            }
            // Turn leftover curved-road end wedge into a pocket green corner
            if (rem >= 3.6) {
              const midX = lx + rem * 0.5;
              const c = sampleCurveEW(laneZFn, midX);
              const cx = c.x - row.sideSign * offAbs * c.tz;
              const cz = c.z + row.sideSign * offAbs * c.tx;
              const [rx0, rx1] = clampResidentialSpanAtZ(searchX0, searchX1, cz, nsAvenueXs);
              const availW = Math.min(rem, (rx1 - 0.4) - (rx0 + 0.4));
              if (availW >= 3.4 && cx - availW * 0.5 >= rx0 + 0.3 && cx + availW * 0.5 <= rx1 - 0.3 && !insideAnyPlotPlaza(cx, cz, 5)) {
                placePocketGreenSpace(mats, rnd, cx, cz, row.baseYaw - c.angle, availW, lotD, c.z, lampSpots);
              }
            }
            break;
          }

          // Mix restrained 4–7F mid-rise Mansions (`中層マンション`, halved count),
          // neighborhood parking lots (`コインパーキング / 月極駐車場`), wide pocket parks on 1-strip blocks,
          // scattered open vacant clearings (`空地`), and terraced Ikkodate
          const mansionProb = isInnerShotengaiFrame ? 0.020 : 0.013;
          const wantMansion = !lastWasSpecial && rem >= 13.8 && lotD >= 8.4 && rnd() < mansionProb;
          const wantParking = !wantMansion && !lastWasSpecial && rem >= 9.0 && lotD >= 7.6 && rnd() < 0.115;
          const wantWidePark = strips === 1 && !wantMansion && !wantParking && !lastWasSpecial && rem >= 22.0 && rnd() < 0.075;
          const wantVacant = !wantMansion && !wantParking && !wantWidePark && !lastWasSpecial && rem >= 8.6 && rnd() < 0.055;
          const lotW = wantMansion
            ? Math.min(14.0 + rnd() * 3.4, rem)
            : wantParking
              ? Math.min((rem >= 14.5 && rnd() < 0.38 ? (14.2 + rnd() * 3.8) : (9.2 + rnd() * 4.0)), rem)
              : wantWidePark
                ? Math.min(22.0 + rnd() * 5.5, rem)
                : wantVacant
                  ? Math.min(8.8 + rnd() * 3.6, rem)
                  : Math.min(lotWMin + rnd() * lotWSpan, rem);

          const midX = lx + lotW * 0.5;
          const c = sampleCurveEW(laneZFn, midX);
          const cx = c.x - row.sideSign * offAbs * c.tz;
          const cz = c.z + row.sideSign * offAbs * c.tx;
          const [rx0, rx1] = clampResidentialSpanAtZ(searchX0, searchX1, cz, nsAvenueXs);
          if (cx - lotW * 0.5 >= rx0 + 0.4 && cx + lotW * 0.5 <= rx1 - 0.4 && !insideAnyPlotPlaza(cx, cz, wantMansion ? 12 : 5)) {
            if (wantMansion) {
              const storeys = rnd() < 0.38 ? 4 : (5 + Math.floor(rnd() * 3));
              if (lazyCollector) {
                const ix = Math.floor(cx / 96);
                const iz = Math.floor(cz / 96);
                const key = `${ix},${iz}`;
                let rec = lazyCollector.get(key);
                if (!rec) {
                  rec = { chunkKey: key, ix, iz, seed: ((ix * 73856093) ^ (iz * 19349663)) >>> 0, items: [], proxies: [] };
                  lazyCollector.set(key, rec);
                }
                const yaw = row.baseYaw - c.angle;
                rec.items.push({ kind: 'mansion', cx, cz, yaw, lotW, lotD, baseZ: c.z, storeys, seed: _resSpecialSeed++ });
                rec.proxies.push({
                  cx,
                  cz,
                  lotW,
                  lotD,
                  w: Math.max(8.0, lotW - 0.8),
                  d: Math.max(7.0, lotD - 0.9),
                  h: 3.55 + Math.max(3, storeys - 1) * 2.88 - 0.55,
                  yaw,
                  isMidRise: true,
                });
              } else {
                placeTerracedMansion(mats, rnd, cx, cz, row.baseYaw - c.angle, lotW, lotD, c.z, storeys, _resSpecialSeed++);
              }
              lastWasSpecial = true;
            } else if (wantParking) {
              placeTerracedParkingLot(mats, rnd, cx, cz, row.baseYaw - c.angle, lotW, lotD, c.z, _resSpecialSeed++);
              lastWasSpecial = true;
            } else if (wantWidePark) {
              placePocketGreenSpace(mats, rnd, cx, cz, row.baseYaw - c.angle, lotW, lotD, c.z, lampSpots);
              lastWasSpecial = true;
            } else if (wantVacant) {
              placeVacantOpenLot(mats, rnd, cx, cz, row.baseYaw - c.angle, lotW, lotD, c.z);
              lastWasSpecial = true;
            } else {
              if (lazyCollector) {
                const ix = Math.floor(cx / 96);
                const iz = Math.floor(cz / 96);
                const key = `${ix},${iz}`;
                let rec = lazyCollector.get(key);
                if (!rec) {
                  rec = { chunkKey: key, ix, iz, seed: ((ix * 73856093) ^ (iz * 19349663)) >>> 0, items: [], proxies: [] };
                  lazyCollector.set(key, rec);
                }
                const yaw = row.baseYaw - c.angle;
                const is3F = rnd() < 0.14;
                const proxyEaveH = is3F ? (7.9 + rnd() * 0.5) : (5.5 + rnd() * 0.5);
                const targetH = is3F ? 9.5 : 7.3;
                rec.items.push({ kind: 'ikkodate', cx, cz, yaw, lotW, lotD, baseZ: c.z, targetH });
                rec.proxies.push({
                  cx,
                  cz,
                  lotW,
                  lotD,
                  w: Math.max(6.0, lotW - 1.35),
                  d: Math.max(5.8, lotD - 1.65),
                  h: proxyEaveH,
                  yaw,
                  isMidRise: false,
                });
              } else {
                placeTerracedIkkodate(mats, rnd, cx, cz, row.baseYaw - c.angle, lotW, lotD, c.z);
              }
              lastWasSpecial = false;
            }
          } else {
            // Leftover triangle next to curving N-S avenue -> pocket green wedge!
            const clipL = Math.max(lx, rx0 + 0.4);
            const clipR = Math.min(lx + lotW, rx1 - 0.4);
            const wedgeW = clipR - clipL;
            if (wedgeW >= 3.4) {
              const wx = (clipL + clipR) * 0.5;
              const wc = sampleCurveEW(laneZFn, wx);
              const wcx = wc.x - row.sideSign * offAbs * wc.tz;
              const wcz = wc.z + row.sideSign * offAbs * wc.tx;
              if (!insideAnyPlotPlaza(wcx, wcz, 5)) {
                placePocketGreenSpace(mats, rnd, wcx, wcz, row.baseYaw - wc.angle, wedgeW, lotD, wc.z, lampSpots);
              }
            }
          }
          lx += lotW + 0.35;
        }
      }
    } else {
      const lotD = Math.min(12.6, stripDepth - 1.4);
      let lx = sx0 + 0.8;
      let lastWasPark = false;
      while (lx < sx1 - 3.6) {
        const rem = sx1 - 0.8 - lx;
        if (rem < 8.0) {
          if (rem >= 3.6) {
            const midX = lx + rem * 0.5;
            const c = sampleCurveEW(laneZFn, midX);
            const [rx0, rx1] = clampResidentialSpanAtZ(searchX0, searchX1, c.z, nsAvenueXs);
            if (midX - rem * 0.5 >= rx0 + 0.3 && midX + rem * 0.5 <= rx1 - 0.3 && !insideAnyPlotPlaza(midX, c.z, 5)) {
              placePocketGreenSpace(mats, rnd, midX, c.z, -c.angle, rem, lotD, c.z, lampSpots);
            }
          }
          break;
        }
        const wantParkingSingle = !lastWasPark && rem >= 9.2 && lotD >= 7.6 && rnd() < 0.11;
        const wantParkSingle = !wantParkingSingle && !lastWasPark && rem >= 21.5 && rnd() < 0.08;
        const wantVacantSingle = !wantParkingSingle && !wantParkSingle && !lastWasPark && rem >= 8.6 && rnd() < 0.05;
        const lotW = wantParkingSingle
          ? Math.min((rem >= 14.2 && rnd() < 0.35 ? (13.8 + rnd() * 3.6) : (9.2 + rnd() * 3.8)), rem)
          : wantParkSingle
            ? Math.min(21.5 + rnd() * 5.5, rem)
            : Math.min(lotWMinSingle + rnd() * lotWSpanSingle, rem);
        const midX = lx + lotW * 0.5;
        const c = sampleCurveEW(laneZFn, midX);
        const [rx0, rx1] = clampResidentialSpanAtZ(searchX0, searchX1, c.z, nsAvenueXs);
        if (midX - lotW * 0.5 >= rx0 + 0.4 && midX + lotW * 0.5 <= rx1 - 0.4 && !insideAnyPlotPlaza(midX, c.z, 5)) {
          if (wantParkingSingle) {
            placeTerracedParkingLot(mats, rnd, midX, c.z, -c.angle, lotW, lotD, c.z, _resSpecialSeed++);
            lastWasPark = true;
          } else if (wantParkSingle) {
            placePocketGreenSpace(mats, rnd, midX, c.z, -c.angle, lotW, lotD, c.z, lampSpots);
            lastWasPark = true;
          } else if (wantVacantSingle) {
            placeVacantOpenLot(mats, rnd, midX, c.z, -c.angle, lotW, lotD, c.z);
            lastWasPark = true;
          } else {
            if (lazyCollector) {
              const ix = Math.floor(midX / 96);
              const iz = Math.floor(c.z / 96);
              const key = `${ix},${iz}`;
              let rec = lazyCollector.get(key);
              if (!rec) {
                rec = { chunkKey: key, ix, iz, seed: ((ix * 73856093) ^ (iz * 19349663)) >>> 0, items: [], proxies: [] };
                lazyCollector.set(key, rec);
              }
              const yaw = -c.angle;
              const is3F = rnd() < 0.14;
              const proxyEaveH = is3F ? (7.9 + rnd() * 0.5) : (5.5 + rnd() * 0.5);
              const targetH = is3F ? 9.5 : 7.3;
              rec.items.push({ kind: 'ikkodate', cx: midX, cz: c.z, yaw, lotW, lotD, baseZ: c.z, targetH });
              rec.proxies.push({
                cx: midX,
                cz: c.z,
                lotW,
                lotD,
                w: Math.max(6.0, lotW - 1.35),
                d: Math.max(5.8, lotD - 1.65),
                h: proxyEaveH,
                yaw,
                isMidRise: false,
              });
            } else {
              placeTerracedIkkodate(mats, rnd, midX, c.z, -c.angle, lotW, lotD, c.z);
            }
            lastWasPark = false;
          }
        }
        lx += lotW + 0.35;
      }
    }
  }
}

// ------------------------------------------------------------------ cleanup helper

const _DISPOSE_TEX_KEYS = ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'alphaMap'];

function disposeMaterial(mat, disposedMats, disposedTexs) {
  if (!mat || disposedMats.has(mat)) return;
  disposedMats.add(mat);
  for (const key of _DISPOSE_TEX_KEYS) {
    const tex = mat[key];
    if (tex && !disposedTexs.has(tex)) {
      disposedTexs.add(tex);
      tex.dispose();
    }
  }
  mat.dispose();
}

export function disposeStreet(scene, streetGroup) {
  if (!streetGroup) return;
  const disposedMats = new Set();
  const disposedTexs = new Set();

  const ground = streetGroup.userData?.ground;
  if (ground) {
    scene.remove(ground);
    ground.geometry?.dispose();
    disposeMaterial(ground.material, disposedMats, disposedTexs);
  }

  const mats = streetGroup.userData?.mats;
  if (mats) {
    for (const val of Object.values(mats)) {
      if (Array.isArray(val)) {
        val.forEach((b) => disposeMaterial(b?.material, disposedMats, disposedTexs));
      } else if (val?.material) {
        disposeMaterial(val.material, disposedMats, disposedTexs);
      }
    }
  }

  streetGroup.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      const list = Array.isArray(obj.material) ? obj.material : [obj.material];
      list.forEach((m) => disposeMaterial(m, disposedMats, disposedTexs));
    }
  });
  scene.remove(streetGroup);
}

// ------------------------------------------------------------------ spatial frustum, occlusion & 3-tier LOD culling

const _cullProjMat = new THREE.Matrix4();
const _cullFrustum = new THREE.Frustum();
const _RIDGE_FRACS = [0.22, 0.36, 0.50, 0.64, 0.78];

function pointToBoxDistSq(px, py, pz, box3) {
  const dx = px < box3.min.x ? box3.min.x - px : (px > box3.max.x ? px - box3.max.x : 0);
  const dy = py < box3.min.y ? box3.min.y - py : (py > box3.max.y ? py - box3.max.y : 0);
  const dz = pz < box3.min.z ? box3.min.z - pz : (pz > box3.max.z ? pz - box3.max.z : 0);
  return dx * dx + dy * dy + dz * dz;
}

function segmentHitsAABB(ax, ay, az, bx, by, bz, occ) {
  let tMin = 0.0;
  let tMax = 0.985; // strictly before target point
  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;

  if (Math.abs(dx) < 1e-6) {
    if (ax < occ.min.x || ax > occ.max.x) return false;
  } else {
    const inv = 1.0 / dx;
    let t1 = (occ.min.x - ax) * inv;
    let t2 = (occ.max.x - ax) * inv;
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }
  if (Math.abs(dy) < 1e-6) {
    if (ay < occ.min.y || ay > occ.max.y) return false;
  } else {
    const inv = 1.0 / dy;
    let t1 = (occ.min.y - ay) * inv;
    let t2 = (occ.max.y - ay) * inv;
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }
  if (Math.abs(dz) < 1e-6) {
    if (az < occ.min.z || az > occ.max.z) return false;
  } else {
    const inv = 1.0 / dz;
    let t1 = (occ.min.z - az) * inv;
    let t2 = (occ.max.z - az) * inv;
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }
  return tMax > 0.015 && tMin <= tMax;
}

/**
 * Conservative hillside terrain ridge occlusion:
 * Returns true ONLY if all 5 upper envelope points of `box3` lie strictly below an intervening hillside ridge.
 */
function isOccludedByTerrainRidge(ex, ey, ez, box3) {
  if (ey > HILL.peakY + 22) return false;
  const topY = box3.max.y + 1.0;
  const mx = (box3.min.x + box3.max.x) * 0.5;
  const mz = (box3.min.z + box3.max.z) * 0.5;
  const targets = [
    [box3.min.x, box3.min.z],
    [box3.max.x, box3.min.z],
    [box3.min.x, box3.max.z],
    [box3.max.x, box3.max.z],
    [mx, mz],
  ];
  for (let i = 0; i < 5; i++) {
    const tx = targets[i][0];
    const tz = targets[i][1];
    let rayBlocked = false;
    for (let k = 0; k < _RIDGE_FRACS.length; k++) {
      const u = _RIDGE_FRACS[k];
      const sx = ex + (tx - ex) * u;
      const sz = ez + (tz - ez) * u;
      // Only sample strictly outside the target chunk's XZ footprint
      if (sx >= box3.min.x - 2 && sx <= box3.max.x + 2 && sz >= box3.min.z - 2 && sz <= box3.max.z + 2) continue;
      if (sz <= HILL.toeZ + 4) continue;
      const rayY = ey + (topY - ey) * u;
      if (terrainHeightAt(sx, sz) - 0.95 > rayY) {
        rayBlocked = true;
        break;
      }
    }
    if (!rayBlocked) return false;
  }
  return true;
}

/**
 * Conservative convex AABB occlusion against solid opaque Hero-Tower cores:
 * By convexity, if all 8 corners of `box3` are intercepted by the SAME solid convex occluder box `occ`,
 * then 100% of `box3` lies inside `occ`'s occlusion shadow cone.
 */
function isOccludedByHeroBoxes(ex, ey, ez, box3, chunkDistSq, occluderBoxes) {
  if (!occluderBoxes || !occluderBoxes.length) return false;
  for (let o = 0; o < occluderBoxes.length; o++) {
    const occ = occluderBoxes[o];
    // Camera inside or too close to occluder, or chunk not strictly behind occluder
    const occDistSq = pointToBoxDistSq(ex, ey, ez, occ);
    if (occDistSq < 4.0 || occDistSq >= chunkDistSq) continue;

    let allHit = true;
    for (let ix = 0; ix < 2 && allHit; ix++) {
      const cx = ix === 0 ? box3.min.x : box3.max.x;
      for (let iy = 0; iy < 2 && allHit; iy++) {
        const cy = iy === 0 ? box3.min.y : box3.max.y;
        for (let iz = 0; iz < 2; iz++) {
          const cz = iz === 0 ? box3.min.z : box3.max.z;
          if (!segmentHitsAABB(ex, ey, ez, cx, cy, cz, occ)) {
            allHit = false;
            break;
          }
        }
      }
    }
    if (allHit) return true;
  }
  return false;
}

function cloneMatsForLazyChunk(baseMats, chunkSeed = 1337) {
  const bucketMap = new Map();
  const buckets = [];
  const cloneBucket = (b) => {
    if (!(b instanceof Bucket)) return b;
    let nb = bucketMap.get(b);
    if (!nb) {
      nb = new Bucket(b.material);
      bucketMap.set(b, nb);
      buckets.push(nb);
    }
    return nb;
  };
  const tempMats = {};
  for (const [key, val] of Object.entries(baseMats)) {
    if (key === 'carPlacements' || key === 'walkSurfaces') {
      tempMats[key] = [];
    } else if (key === 'shopRetails' && Array.isArray(val)) {
      tempMats[key] = val.map((entry) => ({
        ...entry,
        fascias: Array.isArray(entry.fascias) ? entry.fascias.map(cloneBucket) : entry.fascias,
      }));
    } else if (key === 'norenSets' && Array.isArray(val)) {
      tempMats[key] = val.map((set) => (Array.isArray(set) ? set.map(cloneBucket) : cloneBucket(set)));
    } else if (val instanceof Bucket) {
      tempMats[key] = cloneBucket(val);
    } else if (Array.isArray(val) && val.length > 0 && val[0] instanceof Bucket) {
      tempMats[key] = val.map(cloneBucket);
    } else {
      tempMats[key] = val;
    }
  }
  const poolSeq = new WeakMap();
  const seedOff = Math.abs(chunkSeed | 0);
  tempMats.pickFascia = (pool) => {
    if (!Array.isArray(pool) || pool.length === 0) return null;
    const cur = poolSeq.get(pool) ?? seedOff;
    poolSeq.set(pool, cur + 1);
    return pool[cur % pool.length];
  };
  return { tempMats, buckets };
}

// Exact 1:1 high-poly upgrade for stepped skyline towers & tall urban blocks:
// Preserves the exact low-poly proxy position, footprint (w, d), stepped tiers, and height (targetH)
// while adding real 3D parallax lit/unlit horizontal ribbon-window rooms (`windowLitList`),
// illuminated 1F storefronts/lobbies & Japanese signage, setback parapets, and rooftop beacons.
function placeDetailedSkylineTower(mats, rnd, h) {
  if (insidePcgExclusionZone(h.cx, h.cz, Math.max(h.lotW || 20, h.lotD || 20) * 0.55)) return;
  const baseY = terrainHeightAt(h.cx, h.cz);
  const tiers = h.tiers || [];
  if (!tiers.length) return;
  const seedInt = Math.abs((h.seed || 1) | 0);
  const tRnd = mulberry32(((seedInt * 2654435761) ^ 0x9e3779b9) >>> 0);
  const totalH = h.targetH || tiers[tiers.length - 1]?.y1 || 24;
  const preferOffice = totalH >= 28.0;
  const fallbackWall = (seedInt % 3 === 0)
    ? (mats.balconyWall ?? mats.concrete)
    : (seedInt % 3 === 1 ? (mats.roofWhite ?? mats.concrete) : mats.concrete);
  const trimBucket = (seedInt % 2 === 0) ? mats.darkMetal : mats.silverMetal;
  const roofBucket = mats.roofConcrete ?? mats.concrete;

  const resolveTierWallBucket = (col) => {
    if (!col || !Array.isArray(mats.mansionWalls) || !mats.mansionWalls.length) return fallbackWall;
    let best = fallbackWall;
    let bestDist = Infinity;
    const candidates = [
      ...mats.mansionWalls,
      ...(mats.concrete ? [mats.concrete] : []),
      ...(mats.balconyWall ? [mats.balconyWall] : []),
      ...(mats.roofWhite ? [mats.roofWhite] : []),
    ];
    for (let ci = 0; ci < candidates.length; ci++) {
      const b = candidates[ci];
      const sc = b._swatchColor ?? b.material?.color;
      if (!sc) continue;
      const dr = col.r - sc.r;
      const dg = col.g - sc.g;
      const db = col.b - sc.b;
      const d2 = dr * dr + dg * dg + db * db;
      if (d2 < bestDist) {
        bestDist = d2;
        best = b;
      }
    }
    return best;
  };

  const pickTowerRoomMat = (litProb, forceWarm = false) => {
    if (tRnd() < litProb) {
      if (forceWarm) {
        return tRnd() < 0.72 ? (mats.windowLitWarm ?? mats.warmLamp) : (mats.windowLitModern ?? mats.warmLamp);
      }
      const r = tRnd();
      if (preferOffice) {
        return r < 0.40
          ? (mats.windowLitOffice ?? mats.windowLitModern)
          : (r < 0.74 ? (mats.windowLitModern ?? mats.windowLitWarm) : (mats.windowLitWarm ?? mats.warmLamp));
      }
      return r < 0.54
        ? (mats.windowLitWarm ?? mats.warmLamp)
        : (r < 0.84 ? (mats.windowLitModern ?? mats.windowLitWarm) : (mats.windowLitOffice ?? mats.windowLitWarm));
    }
    return preferOffice ? (mats.windowUnlitBlinds ?? mats.glassDark) : (mats.windowUnlit ?? mats.glassDark);
  };

  for (let ti = 0; ti < tiers.length; ti++) {
    const t = tiers[ti];
    const wallBucket = resolveTierWallBucket(t.color ?? h.color);
    const spanH = t.y1 - t.y0;
    if (spanH <= 1.0 || t.w <= 2.0 || t.d <= 2.0) continue;
    const lot = new LotContext(t.x, t.z, h.yaw, baseY);
    const w = t.w;
    const d = t.d;
    const y0 = t.y0;
    const y1 = t.y1;
    const isGroundTier = y0 <= 0.5;
    const pierS = Math.min(1.10, Math.max(0.52, Math.min(w, d) * 0.06));
    const innerW = Math.max(1.6, w - pierS * 1.85);
    const innerD = Math.max(1.6, d - pierS * 1.85);
    const nColsX = Math.max(1, Math.min(8, Math.round(innerW / 4.8)));
    const nColsZ = Math.max(1, Math.min(6, Math.round(innerD / 4.8)));
    const bayW = innerW / nColsX;
    const bayD = innerD / nColsZ;

    // 1. Light-blocking interior structural core recessed behind the 3D window panes
    lot.addBox(mats.darkMetal, Math.max(1.2, w - 0.52), spanH - 0.14, Math.max(1.2, d - 0.52), 0, y0 + spanH * 0.5, 0);

    const emitRibbonBand = (bandMidY, bandH, litProb, floorIdx, forceWarm = false) => {
      if (bandH < 0.55) return;
      const cellYX = Math.round(Math.min(Math.max((bayW - 0.14) / bandH, 0.5), 3.6) * 10);
      const cellYZ = Math.round(Math.min(Math.max((bayD - 0.14) / bandH, 0.5), 3.6) * 10);
      const zFace = d * 0.5 - 0.15;
      const xFace = w * 0.5 - 0.15;
      for (let bx = 0; bx < nColsX; bx++) {
        const lx = -innerW * 0.5 + (bx + 0.5) * bayW;
        const paneW = Math.max(0.45, bayW - 0.14);
        const cFront = (seedInt * 17 + floorIdx * 29 + bx * 13) & 127;
        const cBack = (seedInt * 17 + floorIdx * 31 + bx * 19 + 41) & 127;
        lot.add(pickTowerRoomMat(litProb, forceWarm), windowPaneBox(paneW, bandH, 0.036, cFront, cellYX), lx, bandMidY, zFace, 0, 0, 0);
        lot.add(pickTowerRoomMat(litProb, forceWarm), windowPaneBox(paneW, bandH, 0.036, cBack, cellYX), lx, bandMidY, -zFace, 0, Math.PI, 0);
      }
      for (let bz = 0; bz < nColsZ; bz++) {
        const lz = -innerD * 0.5 + (bz + 0.5) * bayD;
        const paneD = Math.max(0.45, bayD - 0.14);
        const cRight = (seedInt * 23 + floorIdx * 37 + bz * 17 + 11) & 127;
        const cLeft = (seedInt * 23 + floorIdx * 43 + bz * 23 + 67) & 127;
        lot.add(pickTowerRoomMat(litProb, forceWarm), windowPaneBox(paneD, bandH, 0.036, cRight, cellYZ), xFace, bandMidY, lz, 0, Math.PI * 0.5, 0);
        lot.add(pickTowerRoomMat(litProb, forceWarm), windowPaneBox(paneD, bandH, 0.036, cLeft, cellYZ), -xFace, bandMidY, lz, 0, -Math.PI * 0.5, 0);
      }
    };

    // 2. Ground-floor illuminated storefronts, lobby glazing, glowing canopy soffit & commercial signage
    const floorH = 3.32;
    const spandrelH = 1.18;
    let curBandBot = y0 + 0.72;
    if (isGroundTier && spanH >= 4.8) {
      const lobbyH = Math.min(4.1, spanH * 0.38);
      lot.addBox(mats.concrete, w + 0.16, 0.42, d + 0.16, 0, y0 + 0.21, 0);
      const gfPaneH = Math.max(1.4, lobbyH - 1.05);
      const gfMidY = y0 + 0.42 + gfPaneH * 0.5;
      emitRibbonBand(gfMidY, gfPaneH, 0.88, 0, true);
      // Transfer spandrel above 1F lobby/retail
      lot.addBox(wallBucket, w + 0.08, 0.88, d + 0.08, 0, y0 + lobbyH, 0);
      // Entrance canopy with warm glowing recessed soffit light
      const canopyW = Math.min(w * 0.48, 12.0);
      lot.addBox(mats.darkMetal, canopyW, 0.20, 1.75, 0, y0 + lobbyH - 0.12, d * 0.5 + 0.70);
      lot.addBox(mats.silverMetal, canopyW + 0.18, 0.07, 1.85, 0, y0 + lobbyH, d * 0.5 + 0.70);
      lot.addBox(mats.coveWarm ?? mats.warmLamp, Math.max(1.2, canopyW - 0.5), 0.08, 1.15, 0, y0 + lobbyH - 0.23, d * 0.5 + 0.68);
      // Flanking entrance columns & ground-floor awning trim
      for (const sx of [-1, 1]) {
        lot.addBox(trimBucket, 0.24, lobbyH - 0.18, 0.24, sx * (canopyW * 0.5 - 0.35), y0 + (lobbyH - 0.18) * 0.5, d * 0.5 + 1.38);
      }
      if (Array.isArray(mats.awnings) && mats.awnings.length > 0 && w >= 12.0 && tRnd() < 0.58) {
        const awMat = mats.awnings[seedInt % mats.awnings.length];
        lot.addBox(awMat, Math.min(w * 0.36, 6.2), 0.48, 0.92, -w * 0.24, y0 + lobbyH - 0.36, d * 0.5 + 0.42, 0.28, 0, 0);
      }
      // Illuminated 1F Japanese storefront fascia signboards & vertical sleeve sign
      if (Array.isArray(mats.fasciasAll) && mats.fasciasAll.length > 0 && tRnd() < 0.76) {
        const fasciaBucket = mats.fasciasAll[(seedInt + ti) % mats.fasciasAll.length];
        const signW = Math.min(innerW * 0.72, 9.6);
        lot.addBox(fasciaBucket, signW, 0.74, 0.14, 0, y0 + lobbyH + 0.02, d * 0.5 + 0.08);
        if (tRnd() < 0.55) {
          lot.addBox(mats.fasciasAll[(seedInt + 5) % mats.fasciasAll.length], signW * 0.85, 0.72, 0.14, 0, y0 + lobbyH + 0.02, -d * 0.5 - 0.08);
        }
      }
      if (Array.isArray(mats.sleeveSigns) && mats.sleeveSigns.length > 0 && totalH <= 46.0 && tRnd() < 0.52) {
        addSleeveSign(lot, mats, seedInt % mats.sleeveSigns.length, {
          x: w * 0.5 - 0.25,
          y: Math.min(spanH - 2.2, y0 + lobbyH + 3.4),
          z: d * 0.5 + 0.42,
        });
      }
      curBandBot = y0 + lobbyH + 0.44;
    } else {
      lot.addBox(wallBucket, w, 0.72, d, 0, y0 + 0.36, 0);
    }

    // 3. Upper-storey horizontal ribbon window bands + spandrel slabs (coherent night occupancy ~60%!)
    let fIdx = 1;
    while (curBandBot + 1.45 < y1 - 0.45) {
      const nextSpandrelMid = curBandBot + (floorH - spandrelH) + spandrelH * 0.5;
      const hasNextSpandrel = nextSpandrelMid + spandrelH * 0.5 < y1 - 0.55;
      const bandTop = hasNextSpandrel ? (nextSpandrelMid - spandrelH * 0.5) : (y1 - 0.38);
      const bandH = bandTop - curBandBot;
      const bandRoll = tRnd();
      const floorLitProb = bandRoll < 0.28 ? 0.86 : (bandRoll < 0.78 ? 0.62 : 0.26);
      emitRibbonBand(curBandBot + bandH * 0.5, bandH, floorLitProb, fIdx, false);
      if (!hasNextSpandrel) break;
      lot.addBox(wallBucket, w, spandrelH, d, 0, nextSpandrelMid, 0);
      lot.addBox(mats.concrete, w + 0.26, 0.16, d + 0.26, 0, nextSpandrelMid - spandrelH * 0.5 - 0.04, 0);
      // 3D facade relief so high-poly towers read unmistakably richer than flat low-poly proxies:
      // - Mid-rise (<36 m): projecting balcony slabs + railings + AC condensers on front/back
      // - Tall office (>=36 m): projecting horizontal louver fins for crisp cel-anime shadows
      if (totalH < 36.0 && w >= 9.0 && d >= 7.5 && fIdx >= 1) {
        const balW = Math.min(innerW * 0.88, w - 1.6);
        const balD = 0.78;
        const slabY = nextSpandrelMid - spandrelH * 0.5 + 0.08;
        const railH = 0.92;
        for (const sz of [-1, 1]) {
          const zBal = sz * (d * 0.5 + balD * 0.5 - 0.04);
          lot.addBox(mats.concrete, balW, 0.18, balD, 0, slabY, zBal);
          lot.addBox(mats.balconyWall ?? wallBucket, balW, railH, 0.12, 0, slabY + 0.09 + railH * 0.5, sz * (d * 0.5 + balD - 0.08));
          lot.addBox(trimBucket, balW + 0.06, 0.07, 0.16, 0, slabY + 0.09 + railH + 0.02, sz * (d * 0.5 + balD - 0.08));
          // Vertical divider fins between apartment units on the balcony
          for (let dx = 1; dx < Math.min(nColsX, 5); dx++) {
            const divX = -balW * 0.5 + (balW * dx) / Math.min(nColsX, 5);
            lot.addBox(mats.concrete, 0.10, railH + 0.25, balD - 0.08, divX, slabY + 0.20 + railH * 0.5, zBal);
          }
          // Subtle wall-mounted AC outdoor units tucked inside balconies
          if (mats.acUnit && (fIdx + seedInt) % 2 === 0 && nColsX >= 2) {
            const acX = -balW * 0.32 + ((fIdx * 1.7 + seedInt) % 3) * (balW * 0.28);
            lot.addBox(mats.acUnit, 0.78, 0.56, 0.32, acX, slabY + 0.37, sz * (d * 0.5 + 0.20));
          }
        }
      } else if (totalH >= 36.0 && fIdx % 2 === 0) {
        lot.addBox(trimBucket, w + 0.44, 0.14, d + 0.44, 0, nextSpandrelMid + spandrelH * 0.5 - 0.06, 0);
      }
      curBandBot = nextSpandrelMid + spandrelH * 0.5;
      fIdx += 1;
    }

    // 4. Corner structural piers & vertical window mullions around all 4 facades
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        lot.addBox(wallBucket, pierS, spanH, pierS, sx * (w * 0.5 - pierS * 0.46), y0 + spanH * 0.5, sz * (d * 0.5 - pierS * 0.46));
      }
    }
    for (let cxIdx = 1; cxIdx < nColsX; cxIdx++) {
      const mx = -innerW * 0.5 + cxIdx * bayW;
      lot.addBox(trimBucket, 0.14, spanH, 0.16, mx, y0 + spanH * 0.5, d * 0.5 - 0.09);
      lot.addBox(trimBucket, 0.14, spanH, 0.16, mx, y0 + spanH * 0.5, -d * 0.5 + 0.09);
    }
    for (let czIdx = 1; czIdx < nColsZ; czIdx++) {
      const mz = -innerD * 0.5 + czIdx * bayD;
      lot.addBox(trimBucket, 0.16, spanH, 0.14, w * 0.5 - 0.09, y0 + spanH * 0.5, mz);
      lot.addBox(trimBucket, 0.16, spanH, 0.14, -w * 0.5 + 0.09, y0 + spanH * 0.5, mz);
    }

    // 5. Roof / setback slab + perimeter parapet + coping
    lot.addBox(roofBucket, w - 0.08, 0.36, d - 0.08, 0, y1 - 0.18, 0);
    const paraH = h.hasPenthouse === false ? 0.56 : 0.78;
    lot.addBox(wallBucket, w, paraH, 0.30, 0, y1 + paraH * 0.5, d * 0.5 - 0.15);
    lot.addBox(wallBucket, w, paraH, 0.30, 0, y1 + paraH * 0.5, -d * 0.5 + 0.15);
    lot.addBox(wallBucket, 0.30, paraH, d, w * 0.5 - 0.15, y1 + paraH * 0.5, 0);
    lot.addBox(wallBucket, 0.30, paraH, d, -w * 0.5 + 0.15, y1 + paraH * 0.5, 0);
    lot.addBox(mats.darkMetal, w + 0.08, 0.08, 0.36, 0, y1 + paraH + 0.04, d * 0.5 - 0.15);
    lot.addBox(mats.darkMetal, w + 0.08, 0.08, 0.36, 0, y1 + paraH + 0.04, -d * 0.5 + 0.15);

    // 6. Rooftop mechanical penthouse + warm service light + aviation beacon on top tier (1:1 matched to proxy crown)
    if (ti === tiers.length - 1 && w >= 7.5 && d >= 7.0) {
      if (h.hasPenthouse !== false) {
        const phW = Math.min(w * 0.40, 10.5);
        const phD = Math.min(d * 0.36, 8.5);
        const phH = Math.min(2.6, Math.max(1.8, spanH * 0.11));
        lot.addBox(wallBucket, phW, phH, phD, -w * 0.10, y1 + phH * 0.5, -d * 0.08);
        lot.addBox(mats.darkMetal, phW + 0.12, 0.12, phD + 0.12, -w * 0.10, y1 + phH + 0.06, -d * 0.08);
        if (mats.windowLitWarm && tRnd() < 0.65) {
          lot.addBox(mats.windowLitWarm, Math.min(2.2, phW * 0.45), 0.72, 0.08, -w * 0.10, y1 + phH * 0.55, -d * 0.08 + phD * 0.5 + 0.03);
        }
        lot.addBox(mats.acUnit, Math.min(3.0, w * 0.18), 1.15, Math.min(2.2, d * 0.16), w * 0.22, y1 + 0.58, d * 0.16);
        lot.addBox(mats.silverMetal, Math.min(3.2, w * 0.19), 0.14, Math.min(2.4, d * 0.17), w * 0.22, y1 + 1.22, d * 0.16);
        // Perimeter rooftop safety handrail
        lot.addBox(trimBucket, w - 0.4, 0.07, 0.07, 0, y1 + paraH + 0.34, d * 0.5 - 0.15);
        lot.addBox(trimBucket, w - 0.4, 0.07, 0.07, 0, y1 + paraH + 0.34, -d * 0.5 + 0.15);
        // Elevated rooftop water tank on steel legs for mid-rise Japanese blocks
        if (y1 < 44.0 && w >= 11.0 && d >= 9.0) {
          const wtX = -w * 0.26;
          const wtZ = d * 0.20;
          lot.addBox(mats.darkMetal, 0.14, 0.95, 0.14, wtX - 0.55, y1 + 0.48, wtZ - 0.55);
          lot.addBox(mats.darkMetal, 0.14, 0.95, 0.14, wtX + 0.55, y1 + 0.48, wtZ - 0.55);
          lot.addBox(mats.darkMetal, 0.14, 0.95, 0.14, wtX - 0.55, y1 + 0.48, wtZ + 0.55);
          lot.addBox(mats.darkMetal, 0.14, 0.95, 0.14, wtX + 0.55, y1 + 0.48, wtZ + 0.55);
          lot.addBox(mats.roofWhite ?? mats.concrete, 1.55, 1.45, 1.55, wtX, y1 + 1.65, wtZ);
          lot.addBox(mats.silverMetal, 1.62, 0.12, 1.62, wtX, y1 + 2.40, wtZ);
        }
        // Rooftop antenna mast for skyline crispness
        lot.addBox(mats.silverMetal, 0.10, 3.2, 0.10, -w * 0.10 + phW * 0.30, y1 + phH + 1.6, -d * 0.08 - phD * 0.25);
        if (y1 >= 36.0 && mats.towerBeacon) {
          lot.addBox(mats.darkMetal, 0.15, 1.05, 0.15, -w * 0.10, y1 + phH + 0.58, -d * 0.08);
          lot.addBox(mats.towerBeacon, 0.56, 0.56, 0.56, -w * 0.10, y1 + phH + 1.10, -d * 0.08);
        }
      } else {
        lot.addBox(mats.acUnit, Math.min(2.6, w * 0.16), 0.78, Math.min(2.0, d * 0.15), w * 0.18, y1 + 0.39, d * 0.14);
        if (y1 >= 36.0 && mats.towerBeacon) {
          lot.addBox(mats.darkMetal, 0.15, 0.82, 0.15, 0, y1 + 0.41, 0);
          lot.addBox(mats.towerBeacon, 0.54, 0.54, 0.54, 0, y1 + 0.95, 0);
        }
      }
    }
  }
}

function buildLazyDetailChunk(baseMats, entry) {
  const seed = entry.seed || 1337;
  const { tempMats, buckets } = cloneMatsForLazyChunk(baseMats, seed);
  const chunkRnd = mulberry32(seed);
  const items = entry.items || entry.houses || [];
  for (let i = 0; i < items.length; i++) {
    const h = items[i];
    if (h.kind === 'skyline_tower') {
      placeDetailedSkylineTower(tempMats, chunkRnd, h);
    } else if (h.kind === 'mansion') {
      placeTerracedMansion(
        tempMats,
        chunkRnd,
        h.cx,
        h.cz,
        h.yaw,
        h.lotW,
        h.lotD,
        h.baseZ,
        h.storeys,
        h.seed,
        h.shopSides ?? null,
      );
    } else if (
      h.kind === 'shotengai' ||
      h.kind === 'machiya' ||
      h.kind === 'konbini' ||
      h.kind === 'kissaten' ||
      h.kind === 'super'
    ) {
      placeLazyCommercialBuilding(tempMats, chunkRnd, h);
    } else if (h.kind === 'parking') {
      placeTerracedParkingLot(tempMats, chunkRnd, h.cx, h.cz, h.yaw, h.lotW, h.lotD, h.baseZ, h.seed ?? i);
    } else if (h.kind === 'park') {
      placePocketGreenSpace(tempMats, chunkRnd, h.cx, h.cz, h.yaw, h.lotW, h.lotD, h.baseZ, null);
    } else if (h.kind === 'vacant') {
      placeVacantOpenLot(tempMats, chunkRnd, h.cx, h.cz, h.yaw, h.lotW, h.lotD, h.baseZ);
    } else if (h.kind === 'lamp') {
      placeLazyAvenueLamp(tempMats, h);
    } else {
      placeTerracedIkkodate(tempMats, chunkRnd, h.cx, h.cz, h.yaw, h.lotW, h.lotD, h.baseZ, h.targetH ?? null, 2);
    }
  }
  const detailGroup = new THREE.Group();
  detailGroup.name = `lazy_detail_${entry.chunkKey}`;
  for (let i = 0; i < buckets.length; i++) {
    const b = buckets[i];
    const isTransparent = Boolean(b.material?.transparent);
    b.build(detailGroup, { castShadow: false, receiveShadow: !isTransparent });
  }
  // Materialize parked cars recorded by lazy parking lots (`buildMonthlyParkingLot`)
  if (tempMats.carPlacements && tempMats.carPlacements.length > 0) {
    const isBrowser = typeof window !== 'undefined';
    buildKeiCarInstances(detailGroup, tempMats, {
      mode: isBrowser ? 'instanced' : 'gltfNodes',
      maxTier: 2,
      onCarsReady: isBrowser ? (ctrl) => ctrl.updateCulling(null, null, { keepAll: true }) : null,
    });
  }
  return detailGroup;
}

function disposeLazyDetailGroup(detailGroup) {
  if (!detailGroup) return;
  const disposedGeos = new Set();
  detailGroup.traverse((obj) => {
    if (obj.isMesh && !obj.isInstancedMesh && obj.geometry && !disposedGeos.has(obj.geometry)) {
      disposedGeos.add(obj.geometry);
      obj.geometry.dispose();
    }
  });
  if (detailGroup.parent) {
    detailGroup.parent.remove(detailGroup);
  }
}

/**
 * Hierarchical O(chunks) frustum + hillside/hero-building occlusion + 3-tier additive LOD culler:
 * - Tier 0 (`__t0`, Core Hulls + Roofs + Lit Windows + Fascias + Radio Towers): always visible in frustum.
 * - Tier 1 (`__t1`, Mid Architecture + Balconies + Cars + Tree Crowns): visible within `tier1Dist` (220 m).
 * - Tier 2 (`__t2`, Micro Props + Window Jambs + Gutters + AC + Wires + Car Wheels): visible within `tier2Dist` (95 m).
 */
export function updateStreetCulling(streetGroup, camera, opts = false) {
  const chunks = streetGroup?.userData?.chunks;
  if (!chunks || !chunks.length || !camera) return null;

  const isObj = typeof opts === 'object' && opts !== null;
  const keepAllVisible = isObj ? Boolean(opts.keepAllVisible) : Boolean(opts);
  const shadowBakeTier0 = isObj ? Boolean(opts.shadowBakeTier0) : false;
  const occluderBoxes = isObj ? (opts.occluderBoxes ?? null) : null;
  const tier1Dist = isObj && opts.tier1Dist !== undefined ? opts.tier1Dist : TIER1_MAX_DIST;
  const tier2Dist = isObj && opts.tier2Dist !== undefined ? opts.tier2Dist : TIER2_MAX_DIST;
  const wideTiers = streetGroup.userData?.wideTierGroups;

  streetGroup.userData._lastCullCam = camera;
  if (keepAllVisible) {
    streetGroup.userData.parkedCarsController?.updateCulling(camera, null, { keepAll: true });
    for (let i = 0; i < chunks.length; i++) {
      const cg = chunks[i];
      cg.visible = true;
      const tg = cg.userData.tierGroups;
      if (tg) {
        if (tg[0]) tg[0].visible = true;
        if (tg[1]) tg[1].visible = true;
        if (tg[2]) tg[2].visible = true;
      }
    }
    if (wideTiers) {
      for (let t = 0; t <= 2; t++) if (wideTiers[t]) wideTiers[t].visible = true;
    }
    const stats = {
      totalChunks: chunks.length,
      visibleChunks: chunks.length,
      occludedChunks: 0,
      tier1Active: chunks.length,
      tier2Active: chunks.length,
    };
    streetGroup.userData.cullStats = stats;
    return stats;
  }

  if (wideTiers && wideTiers[0]) wideTiers[0].visible = true;

  camera.updateMatrixWorld();
  _cullProjMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  _cullFrustum.setFromProjectionMatrix(_cullProjMat);
  const ex = camera.position.x;
  const ey = camera.position.y;
  const ez = camera.position.z;
  const t1Sq = tier1Dist * tier1Dist;
  const t2Sq = tier2Dist * tier2Dist;

  let visibleChunks = 0;
  let occludedChunks = 0;
  let tier1Active = 0;
  let tier2Active = 0;

  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i];
    const box3 = chunk.userData.boundingBox;
    const tg = chunk.userData.tierGroups;
    if (!box3 || box3.isEmpty()) {
      chunk.visible = true;
      visibleChunks += 1;
      continue;
    }
    const keepChunkT0 = shadowBakeTier0 && Boolean(tg && tg[0] && tg[0].children.length > 0);
    if (!_cullFrustum.intersectsBox(box3)) {
      if (keepChunkT0) {
        chunk.visible = true;
        tg[0].visible = true;
        if (tg[1]) tg[1].visible = false;
        if (tg[2]) tg[2].visible = false;
      } else {
        chunk.visible = false;
      }
      continue;
    }

    const distSq = pointToBoxDistSq(ex, ey, ez, box3);
    // Conservative terrain ridge + solid hero-tower occlusion test for chunks beyond 75 m
    if (distSq > 75.0 * 75.0) {
      if (isOccludedByTerrainRidge(ex, ey, ez, box3) || isOccludedByHeroBoxes(ex, ey, ez, box3, distSq, occluderBoxes)) {
        if (keepChunkT0) {
          chunk.visible = true;
          tg[0].visible = true;
          if (tg[1]) tg[1].visible = false;
          if (tg[2]) tg[2].visible = false;
        } else {
          chunk.visible = false;
        }
        occludedChunks += 1;
        continue;
      }
    }

    chunk.visible = true;
    visibleChunks += 1;
    if (tg) {
      if (tg[0]) {
        tg[0].visible = true;
        tg[0].userData.skipAnimeGBuf = distSq > 365.0 * 365.0;
      }
      const showT1 = distSq <= t1Sq;
      const showT2 = distSq <= t2Sq;
      if (tg[1]) {
        tg[1].visible = showT1;
        tg[1].userData.skipAnimeGBuf = distSq > 160.0 * 160.0;
      }
      if (tg[2]) {
        tg[2].visible = showT2;
        tg[2].userData.skipAnimeGBuf = distSq > 48.0 * 48.0;
      }
      if (showT1) tier1Active += 1;
      if (showT2) tier2Active += 1;
    }
  }

  let builtLazyCount = 0;
  let pendingLazyBuilds = 0;
  let activeDetailChunks = 0;
  const dynamicLodSectors = streetGroup.userData?.dynamicLodSectors;
  if (dynamicLodSectors && dynamicLodSectors.length) {
    const DETAIL_ENTER_SQ = 195.0 * 195.0;
    const DETAIL_EXIT_SQ = 225.0 * 225.0;
    const SECTOR_EXPAND_SQ = 255.0 * 255.0;
    const SECTOR_COLLAPSE_SQ = 295.0 * 295.0;
    const GBUF_PROXY_SQ = 240.0 * 240.0;
    const MAX_LIVE_DETAIL_CHUNKS = 52;
    const MAX_BUILDS_PER_FRAME = 4;
    const BUILD_BUDGET_MS = 12.0;

    const lodFrame = (streetGroup.userData._lodFrame = (streetGroup.userData._lodFrame || 0) + 1);
    let liveDetailSet = streetGroup.userData._liveDetailChunks;
    if (!liveDetailSet) {
      liveDetailSet = new Set();
      streetGroup.userData._liveDetailChunks = liveDetailSet;
    }
    const baseMats = streetGroup.userData?.mats;
    const buildQueue = [];

    const hideSectorSubChunks = (sector) => {
      const subs = sector.subChunks;
      for (let j = 0; j < subs.length; j++) {
        const sub = subs[j];
        if (sub.detailGroup) sub.detailGroup.visible = false;
        if (sub.proxyGroup) sub.proxyGroup.visible = false;
        sub.showingDetail = false;
      }
    };

    const collapseSector = (sector) => {
      hideSectorSubChunks(sector);
      sector.expanded = false;
      if (sector.subProxiesBuilt && typeof sector.collapseSubProxies === 'function') {
        const subs = sector.subChunks;
        for (let j = 0; j < subs.length; j++) {
          const sub = subs[j];
          if (sub.detailGroup) {
            disposeLazyDetailGroup(sub.detailGroup);
            sub.detailGroup = null;
            sub.showingDetail = false;
            liveDetailSet.delete(sub);
          }
        }
        sector.collapseSubProxies();
        sector.subProxiesBuilt = false;
      }
    };

    for (let i = 0; i < dynamicLodSectors.length; i++) {
      const sector = dynamicLodSectors[i];
      if (sector.parentGroup && !sector.parentGroup.visible) {
        if (sector.coarseProxyGroup) sector.coarseProxyGroup.visible = false;
        if (sector.expanded) collapseSector(sector);
        continue;
      }

      if (!_cullFrustum.intersectsBox(sector.box3)) {
        if (sector.coarseProxyGroup) sector.coarseProxyGroup.visible = false;
        if (sector.expanded) {
          const outDistSq = pointToBoxDistSq(ex, ey, ez, sector.box3);
          if (outDistSq > SECTOR_COLLAPSE_SQ) {
            collapseSector(sector);
          } else {
            hideSectorSubChunks(sector);
          }
        }
        continue;
      }

      const secDistSq = pointToBoxDistSq(ex, ey, ez, sector.box3);
      if (
        secDistSq > 75.0 * 75.0 &&
        (isOccludedByTerrainRidge(ex, ey, ez, sector.box3) ||
          isOccludedByHeroBoxes(ex, ey, ez, sector.box3, secDistSq, occluderBoxes))
      ) {
        if (sector.coarseProxyGroup) sector.coarseProxyGroup.visible = false;
        if (sector.expanded) {
          if (secDistSq > SECTOR_COLLAPSE_SQ) {
            collapseSector(sector);
          } else {
            hideSectorSubChunks(sector);
          }
        }
        continue;
      }

      const wantExpanded = sector.expanded
        ? (secDistSq <= SECTOR_COLLAPSE_SQ)
        : (secDistSq <= SECTOR_EXPAND_SQ);

      if (!wantExpanded) {
        if (sector.expanded) {
          collapseSector(sector);
        }
        if (sector.coarseProxyGroup) {
          sector.coarseProxyGroup.visible = true;
          sector.coarseProxyGroup.userData.skipAnimeGBuf = secDistSq > GBUF_PROXY_SQ;
        }
        continue;
      }

      sector.expanded = true;
      if (sector.coarseProxyGroup) sector.coarseProxyGroup.visible = false;
      if (!sector.subProxiesBuilt && typeof sector.materializeSubProxies === 'function') {
        sector.materializeSubProxies();
        sector.subProxiesBuilt = true;
      }

      const subs = sector.subChunks;
      for (let j = 0; j < subs.length; j++) {
        const sub = subs[j];
        if (!_cullFrustum.intersectsBox(sub.box3)) {
          if (sub.detailGroup) sub.detailGroup.visible = false;
          if (sub.proxyGroup) sub.proxyGroup.visible = false;
          continue;
        }
        const subDistSq = pointToBoxDistSq(ex, ey, ez, sub.box3);
        if (
          subDistSq > 75.0 * 75.0 &&
          (isOccludedByTerrainRidge(ex, ey, ez, sub.box3) ||
            isOccludedByHeroBoxes(ex, ey, ez, sub.box3, subDistSq, occluderBoxes))
        ) {
          if (sub.detailGroup) sub.detailGroup.visible = false;
          if (sub.proxyGroup) sub.proxyGroup.visible = false;
          continue;
        }

        const wantDetail = sub.showingDetail
          ? (subDistSq <= DETAIL_EXIT_SQ)
          : (subDistSq <= DETAIL_ENTER_SQ);

        if (wantDetail) {
          sub.lastUsedFrame = lodFrame;
          if (sub.detailGroup) {
            sub.detailGroup.visible = true;
            sub.showingDetail = true;
            if (sub.proxyGroup) sub.proxyGroup.visible = false;
            activeDetailChunks += 1;
          } else {
            buildQueue.push({ sub, sector, distSq: subDistSq });
            if (sub.proxyGroup) {
              sub.proxyGroup.visible = true;
              sub.proxyGroup.userData.skipAnimeGBuf = false;
            }
          }
        } else {
          sub.showingDetail = false;
          if (sub.detailGroup) sub.detailGroup.visible = false;
          if (sub.proxyGroup) {
            sub.proxyGroup.visible = true;
            sub.proxyGroup.userData.skipAnimeGBuf = subDistSq > GBUF_PROXY_SQ;
          }
        }
      }
    }

    if (buildQueue.length > 0 && baseMats) {
      buildQueue.sort((a, b) => a.distSq - b.distSq);
      const tStart = typeof performance !== 'undefined' ? performance.now() : Date.now();
      for (let k = 0; k < buildQueue.length; k++) {
        if (builtLazyCount >= MAX_BUILDS_PER_FRAME) break;
        const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
        if (builtLazyCount > 0 && now - tStart >= BUILD_BUDGET_MS) break;
        const { sub, sector } = buildQueue[k];
        if (sub.detailGroup) continue;
        sub.detailGroup = buildLazyDetailChunk(baseMats, sub);
        (sector.parentGroup || streetGroup).add(sub.detailGroup);
        sub.detailGroup.visible = true;
        sub.showingDetail = true;
        sub.lastUsedFrame = lodFrame;
        if (sub.proxyGroup) sub.proxyGroup.visible = false;
        liveDetailSet.add(sub);
        builtLazyCount += 1;
        activeDetailChunks += 1;
      }
      pendingLazyBuilds = Math.max(0, buildQueue.length - builtLazyCount);
    }

    if (liveDetailSet.size > MAX_LIVE_DETAIL_CHUNKS) {
      const evictCandidates = [];
      for (const sub of liveDetailSet) {
        if (!sub.detailGroup || !sub.detailGroup.visible) {
          evictCandidates.push(sub);
        }
      }
      evictCandidates.sort((a, b) => (a.lastUsedFrame || 0) - (b.lastUsedFrame || 0));
      let excess = liveDetailSet.size - MAX_LIVE_DETAIL_CHUNKS;
      for (let k = 0; k < evictCandidates.length && excess > 0; k++) {
        const sub = evictCandidates[k];
        disposeLazyDetailGroup(sub.detailGroup);
        sub.detailGroup = null;
        sub.showingDetail = false;
        liveDetailSet.delete(sub);
        excess -= 1;
      }
    }
  }

  streetGroup.userData.parkedCarsController?.updateCulling(camera, _cullFrustum, {
    hullDist: Math.max(tier1Dist, 175),
    detailDist: Math.max(tier2Dist, 90),
    keepAll: false,
  });

  const stats = {
    totalChunks: chunks.length,
    visibleChunks,
    occludedChunks,
    tier1Active,
    tier2Active,
    builtLazyCount,
    pendingLazyBuilds,
    activeDetailChunks,
  };
  streetGroup.userData.cullStats = stats;
  return stats;
}

// ------------------------------------------------------------------ main town builder

export function buildStreet(scene, {
  carMode = 'instanced',
  dynamicResidentialLod: dynamicResidentialLodOpt = true,
  spec = null,
  chunkSize = DEFAULT_WEB_CHUNK_SIZE,
  maxTier = 2,
  onStep = null,
  deferSecondary = false,
  applyInteriorMapping = null,
  applyFarFacadeShader = null,
  applyFarVertexColorShader = null,
  applyFarUnlitFacadeShader = null,
  applyFarUnlitSurfaceShader = null,
  farCityUniforms = null,
} = {}) {
  const _stepStart = typeof performance !== 'undefined' ? performance.now() : Date.now();
  let _lastStep = _stepStart;
  const markStep = (label) => {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const dt = now - _lastStep;
    _lastStep = now;
    if (typeof onStep === 'function') onStep(label, dt);
  };
  const activeSpec = spec ? setActiveTownSpec(spec) : getActiveTownSpec();
  STREET.road = activeSpec.roads.promenadeWidth;
  STREET.walk = activeSpec.roads.sidewalkWidth;
  STREET.from = activeSpec.roads.promenadeFrom;
  STREET.to = activeSpec.roads.promenadeTo;
  const front = STREET.road + STREET.walk;

  const rnd = mulberry32(activeSpec.seed);
  _globalSignSeq = 0;
  _promExtraFasciaCursor = 0;
  _promTowerSignCursor = 0;
  _resSpecialSeed = 1;
  const isWebMode = carMode !== 'gltfNodes';
  const dynamicResidentialLod = dynamicResidentialLodOpt !== false && isWebMode;
  _activeBucketChunkSize = chunkSize > 0 ? chunkSize : 0;
  _activeBucketMaxTier = Math.max(0, Math.min(2, maxTier | 0));
  _activeGlobalTier0 = isWebMode && chunkSize > 0;
  const mats = createMaterialLibrary({ webMode: isWebMode, applyInteriorMapping });
  markStep('生成街道材质与 Canvas 纹理');
  _activeBucketChunkSize = 0;
  _activeBucketMaxTier = 2;
  _activeGlobalTier0 = false;
  const lazyResCollector = dynamicResidentialLod ? new Map() : null;
  mats.flowers = [mats.flowerSakuraPink, mats.flowerMarigold, mats.flowerHydrangea, mats.flowerWhite];
  const lampSpots = [
    { x: 0, y: 6.5, z: 134, groundY: 0.12, radius: 28 },
    { x: -42, y: 6.0, z: 72, groundY: 0.12, radius: 28 },
    { x: 42, y: 6.0, z: 72, groundY: 0.12, radius: 28 },
  ];

  // 1. Sculpted 3D hillside & flat lowland basin terrain mesh (clean muted urban stone base — grass only under trees!)
  const ground = new THREE.Mesh(
    buildHillsideTerrainGeometry(),
    applyDepthLayer(new THREE.MeshStandardMaterial({ name: 'ground', color: 0x8e8b84, roughness: 0.94 })),
  );
  ground.name = 'ground';
  ground.receiveShadow = true;
  scene.add(ground);

  // 2. Flat Lowland Civic Plazas for all 9 Large Architectural Plots (non-overlapping heights & borders)
  mats.plaza.add(box(300, 0.12, 244), 0, 0.025, 8);
  mats.plazaBorder.add(box(304, 0.10, 4.0), 0, 0.015, 132);
  mats.plazaBorder.add(box(304, 0.10, 4.0), 0, 0.015, -116);

  for (let i = 1; i < PLOTS.length; i++) {
    const p = PLOTS[i];
    const isLargePlot = i === 1 || i === 2 || i === 9;
    const pw = isLargePlot ? 256 : 236;
    const pd = isLargePlot ? 162 : 150;
    const halfW = pw * 0.5;
    const halfD = pd * 0.5;
    const plotBaseY = terrainHeightAt(p.x, p.z);
    if (plotBaseY > 0.15) {
      mats.concrete.add(box(pw + 4, plotBaseY + 0.5, pd + 4), p.x, plotBaseY * 0.5 - 0.27, p.z);
    }
    mats.plaza.add(box(pw, 0.12, pd), p.x, plotBaseY + 0.04, p.z);
    // Four non-overlapping perimeter border strips (never a coplanar slab underneath!)
    mats.plazaBorder.add(box(pw + 6, 0.10, 3.0), p.x, plotBaseY + 0.01, p.z + halfD + 1.5);
    mats.plazaBorder.add(box(pw + 6, 0.10, 3.0), p.x, plotBaseY + 0.01, p.z - halfD - 1.5);
    mats.plazaBorder.add(box(3.0, 0.10, pd), p.x + halfW + 1.5, plotBaseY + 0.01, p.z);
    mats.plazaBorder.add(box(3.0, 0.10, pd), p.x - halfW - 1.5, plotBaseY + 0.01, p.z);
    const treeSpanX = halfW - 10;
    const treeZOff = halfD - 2;
    for (let tx = p.x - treeSpanX; tx <= p.x + treeSpanX + 0.1; tx += 27) {
      for (const tz of [p.z - treeZOff, p.z + treeZOff]) {
        if (insidePcgExclusionZone(tx, tz, 4)) continue;
        const treeLot = new LotContext(tx, tz, 0, plotBaseY);
        addGardenTree(treeLot, mats, 0, 0, 1.25, 'leafy');
      }
    }
  }
  for (const tx of [-144, 144]) {
    for (let tz = -105; tz <= 125; tz += 26) {
      if (insidePcgExclusionZone(tx, tz, 4)) continue;
      const treeLot = new LotContext(tx, tz, 0, 0.12);
      addGardenTree(treeLot, mats, 0, 0, 1.35, 'leafy');
    }
  }
  for (const tx of [-126, -98, -70, -42, 42, 70, 98, 126]) {
    if (insidePcgExclusionZone(tx, 131, 4)) continue;
    const treeLot = new LotContext(tx, 131, 0, 0.12);
    addGardenTree(treeLot, mats, 0, 0, 1.3, rnd() < 0.25 ? 'autumn' : 'leafy');
  }

  // Wooded Japanese hilltop ridge & shoulder groves framing the town crest (裏山緑地)
  if (activeSpec.terrain.ridgeGroves) {
    for (let gx = -560; gx <= 560; gx += 34) {
      if (activeSpec.baseMode !== 'terrain_only' && Math.abs(gx - promenadeCenterX(602)) < 26) continue;
      for (const gz of [608, 636, 668]) {
        const jx = gx + (rnd() - 0.5) * 14;
        const jz = gz + (rnd() - 0.5) * 12;
        if (insidePcgExclusionZone(jx, jz, 4)) continue;
        const gy = terrainHeightAt(jx, jz);
        const tLot = new LotContext(jx, jz, 0, gy - 0.08);
        const style = rnd() < 0.28 ? 'pine' : (rnd() < 0.35 ? 'autumn' : 'leafy');
        addGardenTree(tLot, mats, 0, 0, 1.35 + rnd() * 0.45, style, false);
      }
    }
  }

  const useDeferred = Boolean(deferSecondary && isWebMode && activeSpec.baseMode !== 'terrain_only');
  const deferredWork = [];

  if (activeSpec.baseMode !== 'terrain_only') {
  // 3. Japanese Hillside & Lowland Road Network
  const ewCrossZs = activeSpec.roads.ewCrossZs;
  const northEwZs = activeSpec.roads.northEwZs;
  const nsAvenueXs = activeSpec.roads.nsAvenueXs;
  const allCrossZs = [...northEwZs, ...ewCrossZs].sort((a, b) => a - b);

  // Main Winding Hillside Shotengai Promenade (curved herringbone granite stone pavers & undergrounded utilities!)
  addCurvedNorthSouthAvenue(mats, samplePromenadeCenter, STREET.from, STREET.to + 6, {
    roadHalf: STREET.road,
    walkW: activeSpec.roads.promenadeWalkRenderWidth,
    tactile: true,
    withDrainGrates: true,
    promenade: true,
    crossZs: ewCrossZs,
  });

  // Secondary N-S Avenues (flat in Stack basin, climbing & gently curving up the 50 m hillside),
  // trimmed to meet the exact curved North/South perimeter E-W avenues with zero corner gaps or stubs.
  const perimZMin = allCrossZs[0] ?? -714;
  const perimZMax = allCrossZs[allCrossZs.length - 1] ?? 594;
  const sortedNsXs = [...nsAvenueXs].sort((a, b) => a - b);
  const perimXMin = sortedNsXs[0] ?? -600;
  const perimXMax = sortedNsXs[sortedNsXs.length - 1] ?? 600;
  for (const ax of nsAvenueXs) {
    const zStart = ewAvenueZ(perimZMin, secondaryAvenueX(ax, perimZMin));
    const zEnd = ewAvenueZ(perimZMax, secondaryAvenueX(ax, perimZMax));
    addCurvedNorthSouthAvenue(
      mats,
      (z) => sampleSecondaryAvenueCenter(ax, z),
      zStart,
      zEnd,
      {
        roadHalf: 4.4,
        walkW: 2.05,
        tactile: Math.abs(ax) === 182,
        withDrainGrates: false,
        promenade: false,
        crossZs: allCrossZs,
      },
    );
  }

  for (const az of [...ewCrossZs, ...northEwZs]) {
    const xStart = secondaryAvenueX(perimXMin, ewAvenueZ(az, perimXMin));
    const xEnd = secondaryAvenueX(perimXMax, ewAvenueZ(az, perimXMax));
    addEastWestAvenue(mats, az, xStart, xEnd, 4.2, 2.05, nsAvenueXs);
  }

  for (let cIdx = 0; cIdx < ewCrossZs.length; cIdx++) {
    const cz = ewCrossZs[cIdx];
    const sampleCrossEW = (x) => sampleEWAvenueCenter(cz, x);
    const zPromInt = intersectNSWithEW(samplePromenadeCenter, cz);
    for (const dz of [-7.2, 7.2]) {
      addRibbonCrosswalk(mats, samplePromenadeCenter, zPromInt + dz, STREET.road * 2, {
        yRoad: 0.105,
        followCrossTerrain: false,
        stopSide: dz < 0 ? -1 : 1,
      });
    }
    const cProm = promenadeCenterX(zPromInt);
    addRibbonCrosswalk(mats, sampleCrossEW, cProm - 9.0, 8.4, {
      yRoad: 0.095,
      followCrossTerrain: true,
      stopSide: -1,
    });
    addRibbonCrosswalk(mats, sampleCrossEW, cProm + 9.0, 8.4, {
      yRoad: 0.095,
      followCrossTerrain: true,
      stopSide: 1,
    });

    // Intersection civic furniture around Shotengai corners: `止まれ` signs, curve mirrors, postboxes, guardrails & vending alcoves!
    const ewAngP = ewAvenueAngle(cz, cProm);
    for (const dirX of [-1, 1]) {
      const sxStop = cProm + dirX * 11.2;
      const szStop = ewAvenueZ(cz, sxStop) + dirX * 4.55;
      addTrafficStopSign(mats, sxStop, szStop, terrainHeightAt(sxStop, szStop) + 0.14, (dirX > 0 ? Math.PI * 0.5 : -Math.PI * 0.5) - ewAngP);

      const gx0 = cProm + dirX * 12.6;
      const gx1 = cProm + dirX * 19.8;
      for (const sideZ of [-1, 1]) {
        const gz0 = ewAvenueZ(cz, gx0) + sideZ * 4.45;
        const gz1 = ewAvenueZ(cz, gx1) + sideZ * 4.45;
        addPedestrianGuardrail(mats, gx0, gz0, gx1, gz1, terrainHeightAt(gx0, gz0) + 0.16, terrainHeightAt(gx1, gz1) + 0.16);
      }
    }

    const postSide = cIdx % 2 === 0 ? -1 : 1;
    const pxPost = cProm + postSide * (STREET.road + 1.85);
    const pzPost = zPromInt + 10.6;
    if (pzPost < STREET.to - 4 && !nearPromenadeOverpass(pzPost, 5.0)) {
      addJapanesePostbox(mats, pxPost, pzPost, terrainHeightAt(cProm, pzPost) + 0.20, promenadeYaw(pzPost) - postSide * Math.PI * 0.5);
    }
    const bxBoard = cProm - postSide * 13.8;
    const bzBoard = ewAvenueZ(cz, bxBoard) - 5.65;
    addCommunityNoticeboard(mats, bxBoard, bzBoard, terrainHeightAt(bxBoard, bzBoard) + 0.16, -ewAvenueAngle(cz, bxBoard));
    if (cIdx % 2 === 1) {
      const vx = cProm + postSide * 14.6;
      const vz = ewAvenueZ(cz, vx) + 5.75;
      const vLot = new LotContext(vx, vz, Math.PI - ewAvenueAngle(cz, vx), terrainHeightAt(vx, vz) + 0.16);
      addDetailedVendingCluster(vLot, mats, { x: 0, y: 0, z: 0, yaw: 0, count: 2, withBin: true, seed: cIdx * 5 + 3 });
    }

    for (const cxBase of [-182, 182].filter((ax) => nsAvenueXs.includes(ax))) {
      const sampleSec = (z) => sampleSecondaryAvenueCenter(cxBase, z);
      const zSecInt = intersectNSWithEW(sampleSec, cz);
      for (const dz of [-6.8, 6.8]) {
        addRibbonCrosswalk(mats, sampleSec, zSecInt + dz, 8.8, {
          yRoad: 0.10,
          followCrossTerrain: true,
          stopSide: dz < 0 ? -1 : 1,
        });
      }
      const secX = secondaryAvenueX(cxBase, zSecInt);
      addRibbonCrosswalk(mats, sampleCrossEW, secX - 8.6, 8.4, {
        yRoad: 0.095,
        followCrossTerrain: true,
        stopSide: -1,
      });
      addRibbonCrosswalk(mats, sampleCrossEW, secX + 8.6, 8.4, {
        yRoad: 0.095,
        followCrossTerrain: true,
        stopSide: 1,
      });
      const ewAngS = ewAvenueAngle(cz, secX);
      const mx = secX + 5.6;
      const mz = ewAvenueZ(cz, mx) - 5.4;
      addConvexCurveMirror(mats, mx, mz, terrainHeightAt(mx, mz) + 0.16, Math.PI * 0.75 - ewAngS, 0.25);
      const sxS = secX - 10.6;
      const szS = ewAvenueZ(cz, sxS) - 4.45;
      addTrafficStopSign(mats, sxS, szS, terrainHeightAt(sxS, szS) + 0.15, -Math.PI * 0.5 - ewAngS);
    }
  }

  // Municipal neighborhood bus stops (`すずらん市営バス停` with blue slat bench & round sign) along Shotengai
  for (const [bz, side] of [[196, -1], [386, 1]]) {
    if (bz > STREET.from + 14 && bz < STREET.to - 14 && !nearPromenadeOverpass(bz, 8.0)) {
      const cB = samplePromenadeCenter(bz);
      const bx = cB.x + side * (STREET.road + 1.55) * cB.tz;
      const bzz = cB.z - side * (STREET.road + 1.55) * cB.tx;
      addJapaneseBusStop(mats, bx, bzz, cB.y + 0.20, cB.yaw - side * Math.PI * 0.5, lampSpots);
    }
  }

  // Main Hillside Shotengai Grand Entrance Archways + Side-Street Arches (aligned to curve & slope!)
  for (const archZ of activeSpec.roads.archZs) {
    if (archZ < STREET.from + 12 || archZ > STREET.to - 6) continue;
    if (nearPromenadeOverpass(archZ, 11.0)) continue;
    const ax = promenadeCenterX(archZ);
    const ayaw = promenadeYaw(archZ);
    const ay = terrainHeightAt(ax, archZ) + 0.18;
    addShotengaiArch(mats, archZ, STREET.road + 1.15, mats.shotengaiBanner, ax, ayaw, ay);
  }
  if (ewCrossZs.includes(324)) {
    for (const side of [-1, 1]) {
      const z324Int = intersectNSWithEW(samplePromenadeCenter, 324);
      const sx = promenadeCenterX(z324Int) + side * (STREET.road + 8.7);
      const sz = ewAvenueZ(324, sx);
      const sAng = ewAvenueAngle(324, sx);
      addShotengaiArch(mats, sz, 4.85, mats.sideArchBanners[0], sx, Math.PI * 0.5 - sAng, terrainHeightAt(sx, sz) + 0.16);
    }
  }

  // 4. HILLSIDE SHOTENGAI FLAGSHIP PROMENADE & COMMERCIAL DISTRICTS
  markStep('生成地形、广场与道路网格');
  const commCfg = activeSpec.commercial;
  const storeyOffset = commCfg.storeyOffset ?? 0;
  const mainFrontX = front + 7.38;
  const promShopFrom = Math.max(STREET.from + 16, 152);
  const promShopTo = Math.max(promShopFrom + 20, STREET.to - 8);

  if (commCfg.enabled && commCfg.promenadeMode !== 'none') {
    populateCommercialStrip(mats, rnd, {
      axis: 'z', fixedCoord: -mainFrontX, from: promShopFrom, to: promShopTo, yaw: Math.PI * 0.5,
      crossCoords: ewCrossZs, detail: true, allowSuper: false, mode: commCfg.promenadeMode, sideKey: 'west', storeyOffset,
    });
    populateCommercialStrip(mats, rnd, {
      axis: 'z', fixedCoord: mainFrontX, from: promShopFrom, to: promShopTo, yaw: -Math.PI * 0.5,
      crossCoords: ewCrossZs, detail: true, allowSuper: false, mode: commCfg.promenadeMode, sideKey: 'east', storeyOffset,
    });
  }

  const rndSideCommA = mulberry32((activeSpec.seed ^ 0x9e3779b9) >>> 0);
  const rndSideCommB = mulberry32((activeSpec.seed ^ 0x517cc1b7) >>> 0);
  const rndResHill = mulberry32((activeSpec.seed ^ 0x85ebca6b) >>> 0);
  const rndResNorth = mulberry32((activeSpec.seed ^ 0xc2b2ae35) >>> 0);

  if (commCfg.enabled && commCfg.sideCommercial) {
    const buildSideCommCross = (rGen) => {
      // Every hillside E-W major avenue (`144` viaduct avenue, `232`, `324`, `436`, `526`, `594`)
      // gets continuous street-facing 1F shopfronts across ALL avenue spans (never bare residential fences!).
      const ewCommercialDefs = [
        { cz: 144, mode: 'retail', northSide: false, southSide: true, allowSuper: true },
        { cz: 232, mode: 'retail', northSide: true, southSide: true, allowSuper: true },
        { cz: 324, mode: 'retail', northSide: true, southSide: true, allowSuper: true },
        { cz: 436, mode: 'yokocho', northSide: true, southSide: true, allowSuper: false },
        { cz: 526, mode: 'yokocho', northSide: true, southSide: true, allowSuper: false },
        { cz: 594, mode: 'retail', northSide: true, southSide: false, allowSuper: false },
      ];
      for (const cfg of ewCommercialDefs) {
        const { cz, mode, northSide, southSide, allowSuper } = cfg;
        if (!ewCrossZs.includes(cz)) continue;
        const pc = intersectEWWithNS(cz, promenadeCenterX, promenadeCenterX(cz));
        const sW1 = intersectEWWithNS(cz, (z) => secondaryAvenueX(-182, z), -182);
        const sE1 = intersectEWWithNS(cz, (z) => secondaryAvenueX(182, z), 182);
        const sW2 = intersectEWWithNS(cz, (z) => secondaryAvenueX(-460, z), -460);
        const sE2 = intersectEWWithNS(cz, (z) => secondaryAvenueX(460, z), 460);
        const sW3 = intersectEWWithNS(cz, (z) => secondaryAvenueX(-600, z), -600);
        const sE3 = intersectEWWithNS(cz, (z) => secondaryAvenueX(600, z), 600);
        const spans = [
          { from: sW3 + 20.5, to: sW2 - 20.5, det: true },
          { from: sW2 + 20.5, to: sW1 - 20.5, det: true },
          { from: sW1 + 20.5, to: pc - 23.5, det: true },
          { from: pc + 23.5, to: sE1 - 20.5, det: true },
          { from: sE1 + 20.5, to: sE2 - 20.5, det: true },
          { from: sE2 + 20.5, to: sE3 - 20.5, det: true },
        ];
        for (const sp of spans) {
          if (sp.to - sp.from < 10) continue;
          if (northSide) {
            populateCommercialStrip(mats, rGen, {
              axis: 'x', fixedCoord: cz - 12.85, from: sp.from, to: sp.to, yaw: 0,
              crossCoords: [], detail: sp.det, allowSuper, mode, baseAvenueZ: cz, storeyOffset,
            });
          }
          if (southSide) {
            populateCommercialStrip(mats, rGen, {
              axis: 'x', fixedCoord: cz + 12.85, from: sp.from, to: sp.to, yaw: Math.PI,
              crossCoords: [], detail: sp.det, allowSuper, mode, baseAvenueZ: cz, storeyOffset,
            });
          }
        }
      }

      for (const [baseAx, az, rot, bIdx, isPromSide] of [
        [-182, 420, 0, 1, false],
        [-182, 248, 0, 2, false],
        [-(STREET.road + 8.7), 436, Math.PI * 0.5, 1, true],
        [STREET.road + 8.7, 436, Math.PI * 0.5, 1, true],
      ]) {
        if (isPromSide) {
          if (!ewCrossZs.includes(az)) continue;
          const zInt = intersectNSWithEW(samplePromenadeCenter, az);
          const ax = promenadeCenterX(zInt) + baseAx;
          const azActual = ewAvenueZ(az, ax);
          const archRot = rot - ewAvenueAngle(az, ax);
          const ay = terrainHeightAt(ax, azActual) + 0.16;
          addShotengaiArch(mats, azActual, 4.85, mats.sideArchBanners[bIdx], ax, archRot, ay);
        } else if (nsAvenueXs.includes(baseAx)) {
          const ax = secondaryAvenueX(baseAx, az);
          const archRot = secondaryAvenueYaw(baseAx, az);
          const ay = terrainHeightAt(ax, az) + 0.16;
          addShotengaiArch(mats, az, 4.85, mats.sideArchBanners[bIdx], ax, archRot, ay);
        }
      }
    };

    const buildSideCommAvenues = (rGen) => {
      for (const [ax, mode] of [[-182, 'yokocho'], [182, 'retail']]) {
        if (!nsAvenueXs.includes(ax)) continue;
        populateCommercialStrip(mats, rGen, {
          axis: 'z', fixedCoord: ax - 13.05, from: -350, to: 586, yaw: Math.PI * 0.5,
          crossCoords: allCrossZs, detail: true, allowSuper: mode === 'retail', mode, baseAvenueX: ax, storeyOffset,
        });
        populateCommercialStrip(mats, rGen, {
          axis: 'z', fixedCoord: ax + 13.05, from: -350, to: 586, yaw: -Math.PI * 0.5,
          crossCoords: allCrossZs, detail: true, allowSuper: mode === 'retail', mode, baseAvenueX: ax, storeyOffset,
        });
      }

      for (const ax of [-460, 460]) {
        if (!nsAvenueXs.includes(ax)) continue;
        populateCommercialStrip(mats, rGen, {
          axis: 'z', fixedCoord: ax - 13.05, from: -350, to: 586, yaw: Math.PI * 0.5,
          crossCoords: allCrossZs, detail: true, allowSuper: true, mode: ax < 0 ? 'yokocho' : 'retail', baseAvenueX: ax, storeyOffset,
        });
        populateCommercialStrip(mats, rGen, {
          axis: 'z', fixedCoord: ax + 13.05, from: -350, to: 586, yaw: -Math.PI * 0.5,
          crossCoords: allCrossZs, detail: true, allowSuper: true, mode: ax < 0 ? 'yokocho' : 'retail', baseAvenueX: ax, storeyOffset,
        });
      }

      for (const ax of [-600, 600]) {
        if (!nsAvenueXs.includes(ax)) continue;
        const innerSide = ax < 0 ? 1 : -1;
        populateCommercialStrip(mats, rGen, {
          axis: 'z', fixedCoord: ax + innerSide * 13.05, from: 150, to: 586, yaw: innerSide > 0 ? -Math.PI * 0.5 : Math.PI * 0.5,
          crossCoords: ewCrossZs, detail: true, allowSuper: false, mode: 'retail', baseAvenueX: ax, storeyOffset,
        });
      }

      for (const [nz, mode, bothSides] of [[-122, 'retail', false], [-198, 'yokocho', true], [-362, 'retail', true]]) {
        if (!northEwZs.includes(nz)) continue;
        for (const [xStart, xEnd] of [[-448, -196], [-168, 168], [196, 448]]) {
          populateCommercialStrip(mats, rGen, {
            axis: 'x', fixedCoord: nz - 11.8, from: xStart, to: xEnd, yaw: 0,
            crossCoords: [], detail: true, allowSuper: mode === 'retail', mode, baseAvenueZ: nz, storeyOffset,
          });
          if (bothSides) {
            populateCommercialStrip(mats, rGen, {
              axis: 'x', fixedCoord: nz + 11.8, from: xStart, to: xEnd, yaw: Math.PI,
              crossCoords: [], detail: true, allowSuper: mode === 'retail', mode, baseAvenueZ: nz, storeyOffset,
            });
          }
        }
      }
    };

    if (useDeferred) {
      deferredWork.push({ label: '补全横街商圈与横丁拱门', fn: () => buildSideCommCross(rndSideCommA) });
      deferredWork.push({ label: '补全南北大道沿街商铺', fn: () => buildSideCommAvenues(rndSideCommB) });
    } else {
      buildSideCommCross(rnd);
      buildSideCommAvenues(rnd);
    }
  }

  // Unified roadway-clearance check so NO streetlamp, planter, or utility pole ever
  // lands on any curved carriageway or intersection apron.
  const hitsAnyMajorRoadway = (x, z, { ignoreProm = false, ignoreNsAx = null, ignoreEwAz = null, pad = 2.2 } = {}) => {
    if (!ignoreProm && z >= STREET.from - pad && z <= STREET.to + 6 + pad) {
      const dx = Math.abs(x - promenadeCenterX(z)) * Math.cos(promenadeYaw(z));
      if (dx < STREET.road + pad) return true;
    }
    for (const ax of nsAvenueXs) {
      if (ignoreNsAx !== null && ax === ignoreNsAx) continue;
      const dx = Math.abs(x - secondaryAvenueX(ax, z)) * Math.cos(secondaryAvenueYaw(ax, z));
      if (dx < 4.4 + pad) return true;
    }
    for (const az of allCrossZs) {
      if (ignoreEwAz !== null && az === ignoreEwAz) continue;
      const dz = Math.abs(z - ewAvenueZ(az, x)) * Math.cos(ewAvenueAngle(az, x));
      if (dz < 4.2 + pad) return true;
    }
    return false;
  };

  // Uniformly distributed streetlamps & 3D light spots along BOTH sidewalks of EVERY major
  // N-S and E-W avenue (staggered 22 m per side = 11 m alternating boulevard cadence).
  // Poles stand firmly on the outer half of the sidewalk (N-S: 4.4 + 1.50 = 5.90 m,
  // E-W: 4.2 + 1.35 = 5.55 m), strictly off carriageways, crosswalks, plazas & viaduct piers.
  const addAvenueLampPost = (lx, lz, yaw, armLocalX, armLocalZ, gy) => {
    const lLot = new LotContext(lx, lz, yaw, gy);
    lLot.addBox(mats.darkMetal, 0.20, 0.42, 0.20, 0, 0.21, 0);
    lLot.addBox(mats.darkMetal, 0.11, 5.55, 0.11, 0, 2.78, 0);
    const armLenX = Math.abs(armLocalX) > 0.01 ? 1.05 : 0.08;
    const armLenZ = Math.abs(armLocalZ) > 0.01 ? 1.05 : 0.08;
    lLot.addBox(mats.darkMetal, armLenX, 0.08, armLenZ, armLocalX * 0.50, 5.42, armLocalZ * 0.50);
    // Top luminaire hood + glowing warm diffuser lens
    const hoodX = Math.abs(armLocalX) > 0.01 ? 0.52 : 0.34;
    const hoodZ = Math.abs(armLocalZ) > 0.01 ? 0.52 : 0.34;
    lLot.addBox(mats.darkMetal, hoodX, 0.06, hoodZ, armLocalX * 0.92, 5.43, armLocalZ * 0.92);
    lLot.addBox(mats.warmLamp, hoodX - 0.08, 0.14, hoodZ - 0.08, armLocalX * 0.92, 5.34, armLocalZ * 0.92);
  };

  for (const ax of nsAvenueXs) {
    const sampleSec = (z) => sampleSecondaryAvenueCenter(ax, z);
    const secCrossZs = allCrossZs.map((cz) => intersectNSWithEW(sampleSec, cz));
    const sideOff = 4.4 + 1.50;
    for (const side of [-1, 1]) {
      const zStart = side < 0 ? -696 : -685;
      for (let z = zStart; z <= 584; z += 22) {
        if (secCrossZs.some((cz) => Math.abs(z - cz) < 10.0)) continue;
        const c = sampleSec(z);
        const lx = c.x + side * sideOff * c.tz;
        const lz = c.z - side * sideOff * c.tx;
        if (insideAnyPlotPlaza(lx, lz, 1.5) || hitsAnyMajorRoadway(lx, lz, { ignoreNsAx: ax, pad: 2.4 })) continue;
        const gy = terrainHeightAt(lx, lz);
        addAvenueLampPost(lx, lz, c.yaw, -side * 0.92, 0, gy);
        const poolX = lx - side * 0.92 * c.tz;
        const poolZ = lz + side * 0.92 * c.tx;
        lampSpots.push({ x: poolX, y: gy + 5.25, z: poolZ, groundY: terrainHeightAt(poolX, poolZ) + 0.12, radius: 24 });
      }
    }
  }
  for (const az of [...ewCrossZs, ...northEwZs]) {
    const sideOff = 4.2 + 1.35;
    for (const side of [-1, 1]) {
      const xStart = side < 0 ? -588 : -577;
      for (let x = xStart; x <= 588; x += 22) {
        const c = sampleEWAvenueCenter(az, x);
        const promX = c.z > HILL.toeZ ? promenadeCenterX(c.z) : 0;
        if (nsAvenueXs.some((ax) => Math.abs(x - secondaryAvenueX(ax, c.z)) < 10.5)) continue;
        if (c.z >= STREET.from - 6 && c.z <= STREET.to + 10 && Math.abs(x - promX) < 12.0) continue;
        const nx = -c.tz;
        const nz = c.tx;
        const lx = c.x + side * sideOff * nx;
        const lz = c.z + side * sideOff * nz;
        if (insideAnyPlotPlaza(lx, lz, 1.5) || hitsAnyMajorRoadway(lx, lz, { ignoreEwAz: az, pad: 2.4 })) continue;
        const gy = terrainHeightAt(lx, lz);
        addAvenueLampPost(lx, lz, -c.angle, 0, -side * 0.92, gy);
        const poolX = lx - side * 0.92 * nx;
        const poolZ = lz - side * 0.92 * nz;
        lampSpots.push({ x: poolX, y: gy + 5.25, z: poolZ, groundY: terrainHeightAt(poolX, poolZ) + 0.10, radius: 24 });
      }
    }
  }

  // 5. JAPANESE HILLSIDE & LOWLAND DETACHED HOUSE NEIGHBORHOODS (一戸建て住宅街)
  markStep('生成商店街与沿街商铺');
  const resCfg = activeSpec.residential;
  const xBands = [
    [-595, -468],
    [-452, -190],
    [-174, -20],
    [20, 174],
    [190, 452],
    [468, 595],
  ];

  if (resCfg.enabled) {
    const buildHillResidential = (rGen) => {
      for (let zi = 0; zi < ewCrossZs.length - 1; zi++) {
        const bz0 = ewCrossZs[zi] + 6.5;
        const bz1 = ewCrossZs[zi + 1] - 6.5;

        for (const [bx0, bx1] of xBands) {
          let rz0 = bz0;
          let rz1 = bz1;
          if (commCfg.enabled && commCfg.sideCommercial) {
            // Reserve 13.8 m commercial frontage strip along EVERY major hillside E-W avenue
            // (`144` viaduct avenue, `232`, `324`, `436`, `526`, `594`) so residential houses stay on inner lanes.
            if ([144, 232, 324, 436, 526].includes(ewCrossZs[zi])) {
              rz0 += 13.8;
            }
            if ([232, 324, 436, 526, 594].includes(ewCrossZs[zi + 1])) {
              rz1 -= 13.8;
            }
          }

          populateIkkodateBlock(mats, rGen, {
            x0: bx0, x1: bx1, z0: rz0, z1: rz1,
            baseZ0: ewCrossZs[zi], baseZ1: ewCrossZs[zi + 1], lampSpots, resCfg, nsAvenueXs,
            lazyCollector: lazyResCollector,
          });
        }
      }
    };

    if (useDeferred) {
      deferredWork.push({ label: '补全坡地一户建住宅街区', fn: () => buildHillResidential(rndResHill) });
    } else {
      buildHillResidential(rnd);
    }
  }

  const northZBands = [
    [-715, -546, -714, -538],
    [-530, -459, -538, -452],
    [-445, -380, -452, -362],
    [-343, -216, -362, -198],
    [-180, -140, -198, -122],
    [-114, Math.min(92, HILL.toeZ - 42), -122, ewCrossZs[0] ?? 144],
  ];
  const northXBands = [
    [-595, -468],
    [-452, -190],
    [-174, 174],
    [190, 452],
    [468, 595],
  ];
  if (resCfg.enabled && resCfg.lowlandEnabled) {
    const buildNorthResidential = (rGen) => {
      for (const [bz0, bz1, refZ0, refZ1] of northZBands) {
        for (const [bx0, bx1] of northXBands) {
          let rx0 = bx0;
          let rx1 = bx1;
          if (commCfg.enabled && commCfg.sideCommercial) {
            if (Math.abs(bx1 - (-468)) < 2) rx1 -= 12.5;
            if (Math.abs(bx0 - (-452)) < 2) rx0 += 12.5;
            if (Math.abs(bx1 - (-190)) < 2) rx1 -= 12.5;
            if (Math.abs(bx0 - (-174)) < 2) rx0 += 12.5;
            if (Math.abs(bx1 - 174) < 2) rx1 -= 12.5;
            if (Math.abs(bx0 - 190) < 2) rx0 += 12.5;
            if (Math.abs(bx1 - 452) < 2) rx1 -= 12.5;
            if (Math.abs(bx0 - 468) < 2) rx0 += 12.5;
          }
          populateIkkodateBlock(mats, rGen, {
            x0: rx0, x1: rx1, z0: bz0, z1: rz1ForNorth(bz0, bz1),
            baseZ0: refZ0, baseZ1: refZ1, lampSpots, resCfg, nsAvenueXs,
            lazyCollector: lazyResCollector,
          });
        }
      }
    };

    if (useDeferred) {
      deferredWork.push({ label: '补全低地住宅与街巷泊车', fn: () => buildNorthResidential(rndResNorth), isFinalRes: true });
    } else {
      buildNorthResidential(rnd);
    }
  }

  function rz1ForNorth(bz0, bz1) {
    return (commCfg.enabled && commCfg.sideCommercial && bz0 < -370 && bz1 > -385) ? bz1 - 6 : bz1;
  }

  // 6. CURVED HILLSIDE PROMENADE RHYTHM: GOLDEN LANTERN COLONNADE + STREET TREES + SUZURAN LAMPS!
  if (!useDeferred) {
    markStep('收集/生成近景一户建住宅');
  }
  const garlandSegments = commCfg.lanternGarland && commCfg.garlandTo > commCfg.garlandFrom + 12
    ? [[Math.max(STREET.from + 12, commCfg.garlandFrom), Math.min(STREET.to - 8, commCfg.garlandTo)]]
    : [];
  const treePlanterZs = [168, 198, 258, 294, 458, 488, 574].filter(
    (z) => z >= STREET.from + 8 && z <= STREET.to - 8 && !nearPromenadeOverpass(z, 6.5),
  );
  const lampZs = [];
  for (let lz = STREET.from + 12; lz <= STREET.to - 4; lz += 22) {
    if (!nearPromenadeOverpass(lz, 6.5)) lampZs.push(lz);
  }
  for (const side of [-1, 1]) {
    const curbOff = side * (STREET.road + 0.48);
    for (const [gz0, gz1] of garlandSegments) {
      addDotonboriLanternGarland(mats, {
        z0: gz0,
        z1: gz1,
        side,
        samplePoint: (z) => {
          const c = samplePromenadeCenter(z);
          const x = c.x + c.tz * curbOff;
          const pz = c.z - c.tx * curbOff;
          return { x, y: c.y, z: pz, yaw: c.yaw };
        },
      });
    }

    for (let ti = 0; ti < treePlanterZs.length; ti++) {
      const tz = treePlanterZs[ti];
      const c = samplePromenadeCenter(tz);
      const u = side * (STREET.road + 0.62);
      const tx = c.x + c.tz * u;
      const pz = c.z - c.tx * u;
      if (hitsAnyMajorRoadway(tx, pz, { ignoreProm: true, pad: 2.2 })) continue;
      const gy = c.y;
      const planterLot = new LotContext(tx, pz, c.yaw, gy);
      planterLot.addBox(mats.concrete, 0.96, 0.78, 1.32, 0, -0.02, 0);
      planterLot.addBox(mats.archGoldTrim, 1.02, 0.04, 1.38, 0, 0.38, 0);
      const tLot = new LotContext(tx, pz, c.yaw, gy + 0.20);
      addGardenTree(tLot, mats, 0, 0, 0.92, (ti + (side > 0 ? 1 : 0)) % 4 === 0 ? 'autumn' : 'leafy', true);
    }

    let lampSeq = 0;
    for (const lz of lampZs) {
      const c = samplePromenadeCenter(lz);
      const u = side * (STREET.road + 0.56);
      const lx = c.x + c.tz * u;
      const pz = c.z - c.tx * u;
      if (hitsAnyMajorRoadway(lx, pz, { ignoreProm: true, pad: 2.2 })) continue;
      const gy = c.y + 0.20;
      const flagBucket = mats.streetFlags[(lampSeq + (side > 0 ? 0 : 2)) % mats.streetFlags.length];
      const breeze = Math.sin(lampSeq * 1.9 + side) * 0.04;
      addShotengaiLamp(mats, lx, pz, side, flagBucket, breeze, gy, c.yaw);
      lampSpots.push({ x: lx, y: gy + 4.35, z: pz, groundY: c.y + 0.11, radius: 25 });
      lampSeq += 1;
    }
  }
  for (const [gz0, gz1] of garlandSegments) {
    for (const side of [-1, 1]) {
      for (let z = gz0 + 12; z <= gz1 - 8; z += 28) {
        const c = samplePromenadeCenter(z);
        const u = side * (STREET.road + 0.5);
        const lx = c.x + c.tz * u;
        const pz = c.z - c.tx * u;
        const gy = c.y + 0.20;
        lampSpots.push({ x: lx, y: gy + 2.9, z: pz, groundY: c.y + 0.11, radius: 22 });
      }
    }
  }

  // Secondary hillside commercial avenues (baseX = ±182): concrete utility poles, pole streetlamps, catenary + service drop wires (`引込線`), bus stops & 3D vending corners
  const polePin = (pole, localX, localY, localZ = 0.18) => {
    const cos = Math.cos(pole.yaw);
    const sin = Math.sin(pole.yaw);
    return [
      pole.x + localX * cos + localZ * sin,
      pole.y + localY,
      pole.z - localX * sin + localZ * cos,
    ];
  };

  for (const secAvenueX of [-182, 182]) {
    if (commCfg.utilityPoles && nsAvenueXs.includes(secAvenueX)) {
      const poleSideOff = 4.4 + 1.50;
      const rightPoles = [];
      const leftPoles = [];
      const placeSecPole = (baseZ, side, shiftDir) => {
        for (const dz of [0, shiftDir * 10, -shiftDir * 10]) {
          const zTry = baseZ + dz;
          if (zTry <= STREET.from + 4 || zTry >= STREET.to - 4) continue;
          const c = sampleSecondaryAvenueCenter(secAvenueX, zTry);
          const px = c.x + side * poleSideOff * c.tz;
          const pz = c.z - side * poleSideOff * c.tx;
          if (!insideAnyPlotPlaza(px, pz, 4) && !hitsAnyMajorRoadway(px, pz, { ignoreNsAx: secAvenueX, pad: 2.4 })) {
            return { x: px, z: pz, yaw: c.yaw };
          }
        }
        return null;
      };

      for (let z = STREET.from + 18; z < STREET.to - 12; z += 44) {
        const placedPole = placeSecPole(z, 1, 1);
        if (!placedPole) continue;
        const { x: px, z: pz, yaw } = placedPole;
        const py = terrainHeightAt(px, pz) + 0.16;
        const idxP = rightPoles.length;
        rightPoles.push({ x: px, y: py, z: pz, yaw });
        addUtilityPole(mats, px, pz, idxP % 2 === 1, idxP === 5 ? 1 : 0, 1, idxP + (secAvenueX < 0 ? 4 : 0), py, yaw, idxP % 2 === 0);
        if (idxP % 2 === 0) {
          const eaveX = px + 4.8 * Math.cos(yaw);
          const eaveZ = pz - 4.8 * Math.sin(yaw) + 2.6;
          const eaveY = terrainHeightAt(eaveX, eaveZ) + 5.65;
          mats.wire.add(wireGeometry(polePin(rightPoles[idxP], 0.35, 6.92), [eaveX, eaveY, eaveZ], 0.18, 0.014));
        }
      }
      for (let z = STREET.from + 36; z < STREET.to - 12; z += 66) {
        const placedPole = placeSecPole(z, -1, -1);
        if (!placedPole) continue;
        const { x: px, z: pz, yaw } = placedPole;
        const py = terrainHeightAt(px, pz) + 0.16;
        const idxL = leftPoles.length;
        leftPoles.push({ x: px, y: py, z: pz, yaw });
        addUtilityPole(mats, px, pz, idxL % 2 === 0, 0, -1, idxL + 2 + (secAvenueX < 0 ? 3 : 0), py, yaw, idxL % 2 === 1);
        if (idxL % 2 === 0) {
          const eaveX = px - 4.8 * Math.cos(yaw);
          const eaveZ = pz + 4.8 * Math.sin(yaw) - 2.4;
          const eaveY = terrainHeightAt(eaveX, eaveZ) + 5.55;
          mats.wire.add(wireGeometry(polePin(leftPoles[idxL], -0.35, 6.92), [eaveX, eaveY, eaveZ], 0.18, 0.014));
        }
      }

      for (let i = 0; i < rightPoles.length - 1; i++) {
        const A = rightPoles[i];
        const B = rightPoles[i + 1];
        const span = Math.hypot(B.x - A.x, B.z - A.z);
        for (const [dx, y, sagScale] of [[-0.75, 9.04, 0.016], [0, 9.04, 0.016], [0.75, 9.04, 0.016], [-0.52, 8.24, 0.02], [0.35, 6.94, 0.024]]) {
          mats.wire.add(wireGeometry(polePin(A, dx, y), polePin(B, dx, y), span * sagScale, 0.022));
        }
      }
      for (let i = 0; i < leftPoles.length - 1; i++) {
        const A = leftPoles[i];
        const B = leftPoles[i + 1];
        const span = Math.hypot(B.x - A.x, B.z - A.z);
        for (const [dx, y] of [[-0.75, 9.04], [0.75, 9.04], [0.35, 6.94]]) {
          mats.wire.add(wireGeometry(polePin(A, dx, y), polePin(B, dx, y), span * 0.019, 0.02));
        }
      }
    }

    if (commCfg.vendingCorners && nsAvenueXs.includes(secAvenueX)) {
      for (const [side, z] of [[-1, 376], [1, 344], [-1, 276], [1, 194]]) {
        if (z < STREET.from + 12 || z > STREET.to - 12) continue;
        const c = sampleSecondaryAvenueCenter(secAvenueX, z);
        const vx = c.x + side * (4.4 + 1.58);
        const vy = terrainHeightAt(vx, z) + 0.18;
        const vLot = new LotContext(vx, z, c.yaw - side * Math.PI * 0.5, vy);
        vLot.addBox(mats.concrete, 2.75, 0.46, 0.88, 0.25, -0.22, 0);
        addDetailedVendingCluster(vLot, mats, {
          x: 0,
          y: 0,
          z: 0,
          yaw: 0,
          count: 2,
          withBin: true,
          seed: Math.round(Math.abs(secAvenueX) + z),
        });
      }
      const busZ = secAvenueX < 0 ? 286 : 264;
      if (busZ > STREET.from + 14 && busZ < STREET.to - 14) {
        const cBus = sampleSecondaryAvenueCenter(secAvenueX, busZ);
        const bSide = secAvenueX < 0 ? -1 : 1;
        const bx = cBus.x + bSide * (4.4 + 1.45);
        addJapaneseBusStop(mats, bx, busZ, terrainHeightAt(bx, busZ) + 0.16, cBus.yaw - bSide * Math.PI * 0.5, lampSpots);
      }
    }
  }

  // Iconic Japanese red-and-white steel lattice communication/observation towers (`電波塔・鉄塔`) framing both uphill & downhill skylines!
  if (commCfg.enabled) {
    if (!insidePcgExclusionZone(-114, 614, 14) && !insideAnyPlotPlaza(-114, 614, 14)) {
      buildHilltopRadioTower(mats, -114, 614, terrainHeightAt(-114, 614), 48.0, 0.28);
    }
    if (!insidePcgExclusionZone(-152, 166, 12) && !insideAnyPlotPlaza(-152, 166, 12)) {
      buildHilltopRadioTower(mats, -152, 166, terrainHeightAt(-152, 166), 42.0, -0.18);
    }
  }

  // Japanese Kei-cars & delivery vans cruising up and down the winding hillside roads!
  if (activeSpec.roads.roadCars && !isWebMode) {
    const promCarDownZ = Math.min(STREET.to - 24, 486);
    const promCarUpZ = Math.max(STREET.from + 24, 212);
    const cDown = samplePromenadeCenter(promCarDownZ);
    const cUp = samplePromenadeCenter(promCarUpZ);
    const promSlopeAt = (z) => {
      const p0 = samplePromenadeCenter(z - 1.2);
      const p1 = samplePromenadeCenter(z + 1.2);
      return Math.atan2(p1.y - p0.y, Math.hypot(p1.x - p0.x, p1.z - p0.z));
    };
    const ewCarAngles = (x, z, yaw) => {
      const fx = Math.sin(yaw);
      const fz = Math.cos(yaw);
      const rx = Math.cos(yaw);
      const rz = -Math.sin(yaw);
      const d = 1.1;
      const dhF = terrainHeightAt(x + fx * d, z + fz * d) - terrainHeightAt(x - fx * d, z - fz * d);
      const dhR = terrainHeightAt(x + rx * d, z + rz * d) - terrainHeightAt(x - rx * d, z - rz * d);
      return { pitch: -Math.atan2(dhF, 2 * d), roll: Math.atan2(dhR, 2 * d) };
    };
    const ewRef1 = ewCrossZs.find((z) => Math.abs(z - 324) < 30) ?? ewCrossZs[Math.floor(ewCrossZs.length / 2)] ?? 324;
    const ewRef2 = ewCrossZs.find((z) => Math.abs(z - 232) < 30) ?? ewCrossZs[0] ?? 232;
    const cEw1 = sampleEWAvenueCenter(ewRef1, -52);
    const ew1X = cEw1.x + 1.9 * cEw1.tz;
    const ew1Z = cEw1.z - 1.9 * cEw1.tx;
    const ew1Yaw = Math.PI * 0.5 - cEw1.angle;
    const ewCar1 = ewCarAngles(ew1X, ew1Z, ew1Yaw);
    const cEw2 = sampleEWAvenueCenter(ewRef2, 64);
    const ew2X = cEw2.x - 1.9 * cEw2.tz;
    const ew2Z = cEw2.z + 1.9 * cEw2.tx;
    const ew2Yaw = -Math.PI * 0.5 - cEw2.angle;
    const ewCar2 = ewCarAngles(ew2X, ew2Z, ew2Yaw);
    const roadCars = [
      {
        x: cDown.x - 2.15 * cDown.tz,
        y: cDown.y + 0.105,
        z: cDown.z + 2.15 * cDown.tx,
        yaw: cDown.yaw + Math.PI,
        pitch: promSlopeAt(promCarDownZ),
        roll: 0,
        color: 0,
        van: false,
      },
      {
        x: cUp.x + 2.15 * cUp.tz,
        y: cUp.y + 0.105,
        z: cUp.z - 2.15 * cUp.tx,
        yaw: cUp.yaw,
        pitch: -promSlopeAt(promCarUpZ),
        roll: 0,
        color: 2,
        van: false,
      },
      {
        x: ew1X,
        y: terrainHeightAt(ew1X, ew1Z) + 0.096,
        z: ew1Z,
        yaw: ew1Yaw,
        pitch: ewCar1.pitch,
        roll: ewCar1.roll,
        color: 1,
        van: true,
      },
      {
        x: ew2X,
        y: terrainHeightAt(ew2X, ew2Z) + 0.096,
        z: ew2Z,
        yaw: ew2Yaw,
        pitch: ewCar2.pitch,
        roll: ewCar2.roll,
        color: 6,
        van: false,
      },
    ];
    for (const c of roadCars) {
      const carLot = new LotContext(c.x, c.z, 0, c.y);
      addKeiCar(carLot, mats, 0, 0, c.yaw, mats.carPalette[c.color], c.van, true, true, c.pitch, c.roll);
    }
  }
  } // end if (activeSpec.baseMode !== 'terrain_only')

  // 6b. Modular Unreal-PCG-style Spatial Layers (`shrine`, `overpass`, etc.)
  buildPcgLayers(mats, rnd, activeSpec, lampSpots);

  // 7. Build spatial neighborhood chunks (`chunk_${ix}_${iz}`) -> 3 additive detail tier nodes (`__t0`, `__t1`, `__t2`)
  markStep('生成灯笼、行道树与路灯');
  const group = new THREE.Group();
  group.name = 'street';
  scene.add(group);

  const tierMetaFor = (t) => (
    t === 0
      ? { lodTier: 0 }
      : t === 1
        ? { lodTier: 1, maxDist: TIER1_MAX_DIST }
        : { lodTier: 2, maxDist: TIER2_MAX_DIST }
  );

  const wideTierGroups = [null, null, null];
  const getWideTierGroup = chunkSize > 0
    ? (tier) => {
      const t = Math.max(0, Math.min(2, tier | 0));
      if (!wideTierGroups[t]) {
        const wg = new THREE.Group();
        wg.name = `street_wide__t${t}`;
        wg.userData = tierMetaFor(t);
        wideTierGroups[t] = wg;
        group.add(wg);
      } else if (!wideTierGroups[t].parent) {
        group.add(wideTierGroups[t]);
      }
      return wideTierGroups[t];
    }
    : null;

  const chunkGroupMap = new Map();
  const getChunkTierGroup = chunkSize > 0
    ? (chunkKey, tier = 0) => {
      let cg = chunkGroupMap.get(chunkKey);
      if (!cg) {
        cg = new THREE.Group();
        cg.name = `chunk_${chunkKey}`;
        cg.userData.chunkKey = chunkKey;
        cg.userData.boundingBox = new THREE.Box3();
        cg.userData.tierGroups = [null, null, null];
        chunkGroupMap.set(chunkKey, cg);
        group.add(cg);
      } else if (!cg.parent) {
        group.add(cg);
      }
      const t = Math.max(0, Math.min(2, tier | 0));
      let tg = cg.userData.tierGroups[t];
      if (!tg) {
        tg = new THREE.Group();
        tg.name = `chunk_${chunkKey}__t${t}`;
        tg.userData = tierMetaFor(t);
        cg.userData.tierGroups[t] = tg;
        cg.add(tg);
      } else if (!tg.parent) {
        cg.add(tg);
      }
      return tg;
    }
    : null;

  const buildAll = (bucketOrArray, shadowOpts = {}) => {
    const opts = getChunkTierGroup
      ? { ...shadowOpts, getChunkTierGroup, getWideTierGroup }
      : shadowOpts;
    if (Array.isArray(bucketOrArray)) {
      bucketOrArray.forEach((b) => {
        if (b instanceof Bucket) b.build(group, opts);
      });
    } else if (bucketOrArray instanceof Bucket) {
      bucketOrArray.build(group, opts);
    }
  };

  const skipKeys = new Set([
    'road', 'lane', 'asphaltApron', 'sidewalk', 'promenadePaver', 'plaza', 'plazaBorder', 'lotPad', 'parkGrass', 'parkGravel', 'parkSand',
    'roadPaint', 'roadTomare', 'tactileYellow', 'drainGrate', 'ditchSlab', 'manholeCover',
    'shopGlass', 'carGlass', 'carClearLens', 'terraceHalo',
    'houseLightBlanks', 'houseDarkBlanks', 'shikkuiBlank',
    'commUpperLight', 'windowLitList', 'konbiniLitList', 'shop3dInteriorWarmList', 'shop3dInteriorCoolList',
    'fasciasIzakaya', 'fasciasRamen', 'fasciasKissaten', 'fasciasPharmacy', 'fasciasBookstore',
    'shopRetails', 'norenSets', 'awnings', 'carWhite', 'carBodyInstanced', 'carPlacements', 'walkSurfaces', 'flowers', 'pickFascia',
    'lanternRed', 'lanternWarm', 'lanternAll', 'tramStationSign',
    'kabukiFascia', 'imaiFascia', 'sprinterPoster', 'neonRingPoster', 'cosmePoster', 'kabukiPoster',
    'vendDisplays', 'distantWinLitList', 'distantLampList', 'distantProxyMatsList',
  ]);

  const flushAllBuckets = () => {
    for (const key of [
      'road', 'lane', 'asphaltApron', 'sidewalk', 'promenadePaver', 'plaza', 'plazaBorder',
      'lotPad', 'parkGrass', 'parkGravel', 'parkSand', 'roadPaint', 'roadTomare', 'tactileYellow', 'drainGrate', 'ditchSlab', 'manholeCover',
    ]) {
      buildAll(mats[key], { castShadow: false, receiveShadow: true });
    }
    buildAll(mats.shopGlass, { castShadow: false, receiveShadow: false });
    buildAll(mats.carGlass, { castShadow: false, receiveShadow: false });
    buildAll(mats.carClearLens, { castShadow: false, receiveShadow: false });
    buildAll(mats.terraceHalo, { castShadow: false, receiveShadow: false });

    for (const [key, val] of Object.entries(mats)) {
      if (skipKeys.has(key)) continue;
      buildAll(val, { castShadow: true, receiveShadow: true });
    }
  };

  const chunks = [];
  const registeredChunks = new Set();
  const syncChunkGroups = ({ pruneEmpty = false } = {}) => {
    if (pruneEmpty) {
      for (let t = 0; t <= 2; t++) {
        if (wideTierGroups[t] && wideTierGroups[t].children.length === 0) {
          group.remove(wideTierGroups[t]);
          wideTierGroups[t] = null;
        }
      }
    }
    for (const cg of chunkGroupMap.values()) {
      const tg = cg.userData.tierGroups;
      if (pruneEmpty) {
        for (let t = 0; t <= 2; t++) {
          if (tg[t] && tg[t].children.length === 0) {
            cg.remove(tg[t]);
            tg[t] = null;
          }
        }
      }
      const hasContent = tg.some((tGroup) => tGroup && tGroup.children.length > 0);
      if (hasContent) {
        if (cg.userData.boundingBox.isEmpty()) {
          cg.userData.boundingBox.setFromObject(cg);
        }
        if (!registeredChunks.has(cg)) {
          registeredChunks.add(cg);
          chunks.push(cg);
        }
      } else if (pruneEmpty && cg.parent) {
        group.remove(cg);
      }
    }
  };

  const notifyCarsReady = () => {
    if (group.userData._lastCullCam) {
      updateStreetCulling(group, group.userData._lastCullCam);
    }
    if (typeof group.userData.onAsyncDirty === 'function') {
      group.userData.onAsyncDirty();
    }
  };

  flushAllBuckets();
  if (!useDeferred) {
    buildKeiCarInstances(group, mats, {
      mode: carMode,
      chunkSize,
      maxTier,
      getChunkTierGroup,
      onCarsReady: notifyCarsReady,
    });
  }
  syncChunkGroups({ pruneEmpty: !useDeferred });

  // 8. Camera-driven hierarchical LOD expansion: dynamic fillers for empty plots (PLOTS[1..8]) + full-map urban sprawl
  markStep('合并 96m 空间分块几何体');
  let plotFillers = null;
  let dynamicLodSectors = null;
  let materializeLazyProxies = null;
  let metropolitanStats = null;
  const rndSprawl = mulberry32((activeSpec.seed ^ 0x27d4eb2f) >>> 0);
  const farShaderOpts = {
    applyFarFacadeShader,
    applyFarVertexColorShader,
    applyFarUnlitFacadeShader,
    applyFarUnlitSurfaceShader,
    farCityUniforms,
  };
  if (isWebMode && activeSpec.baseMode !== 'terrain_only' && !useDeferred) {
    const res = buildLowPolyTownExpansion(
      group,
      mats,
      rnd,
      activeSpec.roads,
      activeSpec.pcgLayers,
      lazyResCollector,
      dynamicResidentialLod,
      farShaderOpts,
      lampSpots,
    );
    plotFillers = res.plotFillers;
    dynamicLodSectors = res.dynamicLodSectors;
    materializeLazyProxies = res.materializeLazyProxies;
    metropolitanStats = res.metropolitanStats;
  }

  const deferredBatches = [];
  if (useDeferred) {
    deferredBatches.push({
      label: '生成 48km² 远景都市圈与副都心天际线',
      run: () => {
        const res = buildLowPolyTownExpansion(
          group,
          mats,
          rndSprawl,
          activeSpec.roads,
          activeSpec.pcgLayers,
          null,
          dynamicResidentialLod,
          farShaderOpts,
          lampSpots,
        );
        plotFillers = res.plotFillers;
        dynamicLodSectors = res.dynamicLodSectors;
        materializeLazyProxies = res.materializeLazyProxies;
        metropolitanStats = res.metropolitanStats;
        group.userData.plotFillers = plotFillers;
        group.userData.dynamicLodSectors = dynamicLodSectors;
        group.userData.metropolitanStats = metropolitanStats;
        group.userData.surfaceIndex = createWalkSurfaceIndex(mats.walkSurfaces);
        return { extendedMaterials: true };
      },
    });
    for (let i = 0; i < deferredWork.length; i++) {
      const item = deferredWork[i];
      const isLast = i === deferredWork.length - 1;
      deferredBatches.push({
        label: item.label,
        run: () => {
          item.fn();
          if (isLast) {
            // Flush all deferred district buckets in a single pass so each (material, chunk, tier)
            // produces at most one merged mesh instead of 4 separate meshes across sub-batches.
            flushAllBuckets();
            if (materializeLazyProxies && lazyResCollector) {
              materializeLazyProxies(lazyResCollector);
            }
            buildKeiCarInstances(group, mats, {
              mode: carMode,
              chunkSize,
              maxTier,
              getChunkTierGroup,
              onCarsReady: notifyCarsReady,
            });
            mats.carPlacements = [];
            syncChunkGroups({ pruneEmpty: true });
            group.userData.surfaceIndex = createWalkSurfaceIndex(mats.walkSurfaces);
          }
          return { extendedMaterials: false };
        },
      });
    }
  }

  group.userData.ground = ground;
  group.userData.mats = mats;
  group.userData.lampSpots = lampSpots;
  group.userData.spec = activeSpec;
  group.userData.chunkSize = chunkSize;
  group.userData.maxTier = maxTier;
  group.userData.chunks = chunks;
  group.userData.wideTierGroups = wideTierGroups;
  group.userData.plotFillers = plotFillers;
  group.userData.dynamicLodSectors = dynamicLodSectors;
  group.userData.metropolitanStats = metropolitanStats;
  group.userData.deferredBatches = deferredBatches;
  group.userData.surfaceIndex = createWalkSurfaceIndex(mats.walkSurfaces);
  if (!useDeferred) {
    markStep('生成外围低模城市与高架铁道');
  }
  return group;
}

// ------------------------------------------------------------------ ultra-low-poly town expansion & empty-plot fillers

function buildLowPolyTownExpansion(
  parentGroup,
  mats,
  rnd,
  roadsCfg = null,
  pcgLayers = null,
  lazyResCollector = null,
  enableDynamicLod = true,
  farShaderArg = null,
  lampSpots = null,
) {
  const _expT0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const applyFarFacadeShader = typeof farShaderArg === 'function'
    ? farShaderArg
    : (farShaderArg?.applyFarFacadeShader ?? null);
  const applyFarVertexColorShader = typeof farShaderArg === 'object' && farShaderArg
    ? (farShaderArg.applyFarVertexColorShader ?? null)
    : null;
  const applyFarUnlitFacadeShader = typeof farShaderArg === 'object' && farShaderArg
    ? (farShaderArg.applyFarUnlitFacadeShader ?? null)
    : null;
  const applyFarUnlitSurfaceShader = typeof farShaderArg === 'object' && farShaderArg
    ? (farShaderArg.applyFarUnlitSurfaceShader ?? null)
    : null;
  const farCityUniforms = typeof farShaderArg === 'object' && farShaderArg
    ? (farShaderArg.farCityUniforms ?? null)
    : null;
  const useShaderFacade = typeof applyFarFacadeShader === 'function';
  const useUnlitFar = Boolean(
    farCityUniforms &&
    typeof applyFarUnlitFacadeShader === 'function' &&
    typeof applyFarUnlitSurfaceShader === 'function',
  );
  // Strip underground -Y bottom cap from building/pad boxes (20 verts / 10 tris instead of 24 verts / 12 tris)
  const unitBox = (() => {
    const raw = new THREE.BoxGeometry(1, 1, 1);
    const p = raw.attributes.position.array;
    const n = raw.attributes.normal.array;
    const u = raw.attributes.uv.array;
    const idx = raw.index.array;
    const keepVerts = [];
    const remap = new Int16Array(24).fill(-1);
    for (let v = 0; v < 24; v++) {
      if (n[v * 3 + 1] < -0.5) continue;
      remap[v] = keepVerts.length;
      keepVerts.push(v);
    }
    const outP = new Float32Array(keepVerts.length * 3);
    const outN = new Float32Array(keepVerts.length * 3);
    const outU = new Float32Array(keepVerts.length * 2);
    for (let k = 0; k < keepVerts.length; k++) {
      const sv = keepVerts[k];
      outP.set(p.subarray(sv * 3, sv * 3 + 3), k * 3);
      outN.set(n.subarray(sv * 3, sv * 3 + 3), k * 3);
      outU.set(u.subarray(sv * 2, sv * 2 + 2), k * 2);
    }
    const outI = [];
    for (let t = 0; t < idx.length; t += 3) {
      const a = remap[idx[t]];
      const b = remap[idx[t + 1]];
      const c = remap[idx[t + 2]];
      if (a >= 0 && b >= 0 && c >= 0) outI.push(a, b, c);
    }
    raw.dispose();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(outP, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(outN, 3));
    g.setAttribute('uv', new THREE.BufferAttribute(outU, 2));
    g.setIndex(outI);
    return g;
  })();
  const unitWindowQuad = new THREE.PlaneGeometry(1, 1);
  const makeSlopedRoofGeo = (verts, tris) => {
    const pos = new Float32Array(tris.length * 9);
    for (let i = 0; i < tris.length; i++) {
      const [a, b, c] = tris[i];
      pos.set(verts[a], i * 9);
      pos.set(verts[b], i * 9 + 3);
      pos.set(verts[c], i * 9 + 6);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.computeVertexNormals();
    return geo;
  };
  // Bottomless roof shells (omits hidden interior floor triangles `[0,1,2],[0,2,3]` -> 25-33% fewer roof verts!)
  const unitGableRoof = makeSlopedRoofGeo(
    [[-0.5, 0, -0.5], [0.5, 0, -0.5], [0.5, 0, 0.5], [-0.5, 0, 0.5], [-0.5, 1, 0], [0.5, 1, 0]],
    [[0, 4, 5], [0, 5, 1], [3, 2, 5], [3, 5, 4], [0, 3, 4], [1, 5, 2]],
  );
  const unitHipRoof = makeSlopedRoofGeo(
    [[-0.5, 0, -0.5], [0.5, 0, -0.5], [0.5, 0, 0.5], [-0.5, 0, 0.5], [-0.25, 1, 0], [0.25, 1, 0]],
    [[0, 4, 5], [0, 5, 1], [3, 2, 5], [3, 5, 4], [0, 3, 4], [1, 5, 2]],
  );
  const unitShedRoof = makeSlopedRoofGeo(
    [[-0.5, 0, -0.5], [0.5, 0, -0.5], [0.5, 0, 0.5], [-0.5, 0, 0.5], [-0.5, 1, -0.5], [0.5, 1, -0.5]],
    [[3, 2, 5], [3, 5, 4], [0, 4, 5], [0, 5, 1], [0, 3, 4], [1, 5, 2]],
  );
  const unitPyramidRoof = makeSlopedRoofGeo(
    [[-0.5, 0, -0.5], [0.5, 0, -0.5], [0.5, 0, 0.5], [-0.5, 0, 0.5], [0, 1, 0]],
    [[0, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 0]],
  );
  const sharedMats = {
    body: new THREE.MeshStandardMaterial({
      name: 'distant_proxy_body',
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.88,
      metalness: 0.04,
    }),
    roof: new THREE.MeshStandardMaterial({
      name: 'distant_proxy_roof',
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.84,
      metalness: 0.12,
    }),
    ground: applyDepthLayer(new THREE.MeshStandardMaterial({
      name: 'distant_urban_ground',
      color: 0x929aa4,
      roughness: 0.92,
      metalness: 0.02,
    })),
    road: applyDepthLayer(new THREE.MeshStandardMaterial({
      name: 'distant_road_asphalt',
      color: 0x646c78,
      roughness: 0.86,
      metalness: 0.02,
      side: THREE.DoubleSide,
    })),
    winDark: applyDepthLayer(new THREE.MeshStandardMaterial({
      name: 'distant_win_dark',
      color: 0x1d2530,
      roughness: 0.18,
      metalness: 0.28,
    })),
    winWarm: applyDepthLayer(new THREE.MeshStandardMaterial({
      name: 'distant_win_warm',
      color: 0x262e3a,
      emissive: 0xe68a38,
      emissiveIntensity: 0,
      roughness: 0.24,
    })),
    winCool: applyDepthLayer(new THREE.MeshStandardMaterial({
      name: 'distant_win_cool',
      color: 0x262e3a,
      emissive: 0x9ec2e6,
      emissiveIntensity: 0,
      roughness: 0.24,
    })),
    lamp: applyDepthLayer(new THREE.MeshStandardMaterial({
      name: 'distant_street_lamp',
      color: 0x2a2d33,
      emissive: 0xffc675,
      emissiveIntensity: 0,
      roughness: 0.30,
    })),
  };
  applyDepthLayer(sharedMats.body);
  applyDepthLayer(sharedMats.roof);
  if (useShaderFacade) {
    applyFarFacadeShader(sharedMats.body);
  }
  if (typeof applyFarVertexColorShader === 'function') {
    applyFarVertexColorShader(sharedMats.roof);
  }

  // Outer-sprawl (`> 600 m`, `!receiveShadow`) unlit analytical `MeshBasicMaterial` tier:
  // eliminates GGX PointLight loops, 4096² PCFSoftShadowMap lookups & PMREM CubeUV lookups across 48 km²!
  const outerMats = useUnlitFar ? {
    body: applyDepthLayer(applyFarUnlitFacadeShader(new THREE.MeshBasicMaterial({
      name: 'far_unlit_proxy_body',
      color: 0xffffff,
      fog: false,
    }), farCityUniforms)),
    roof: applyDepthLayer(applyFarUnlitSurfaceShader(new THREE.MeshBasicMaterial({
      name: 'far_unlit_proxy_roof',
      color: 0xffffff,
      fog: false,
    }), farCityUniforms, { useVertexColor: true })),
    ground: applyDepthLayer(applyFarUnlitSurfaceShader(new THREE.MeshBasicMaterial({
      name: 'distant_urban_ground',
      color: 0x6b6f74,
      fog: false,
    }), farCityUniforms, { isWetGround: true })),
    road: applyDepthLayer(applyFarUnlitSurfaceShader(new THREE.MeshBasicMaterial({
      name: 'distant_road_asphalt',
      color: 0x4b4f56,
      side: THREE.DoubleSide,
      fog: false,
    }), farCityUniforms, { isWetGround: true })),
    winDark: sharedMats.winDark,
    winWarm: sharedMats.winWarm,
    winCool: sharedMats.winCool,
    lamp: applyDepthLayer(applyFarUnlitSurfaceShader(new THREE.MeshBasicMaterial({
      name: 'far_unlit_street_lamp',
      color: 0x2a2d33,
      fog: false,
    }), farCityUniforms, { emissiveColor: 0xffc675, emissivePeak: 3.2 })),
  } : sharedMats;

  // Expose to atmosphere.js & anime-style.js so inner-core shadow-receiving proxies & windows stay synced
  mats.distantWinLitList = useShaderFacade
    ? [{ material: sharedMats.body }, { material: sharedMats.winWarm }, { material: sharedMats.winCool }]
    : [{ material: sharedMats.winWarm }, { material: sharedMats.winCool }];
  mats.distantLampList = [{ material: sharedMats.lamp }];
  mats.distantProxyMatsList = Object.values(sharedMats).map((material) => ({ material }));

  // Ultra-light 4-vertex primitives for ground aprons/flat roads & distant lamp/beacon dots (5x fewer verts than 20-vert boxes!)
  const unitFlatQuad = (() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -0.5,
    ]), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array([
      0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0,
    ]), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([
      0, 0, 0, 1, 1, 1, 1, 0,
    ]), 2));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    return g;
  })();
  const unitLampDiamond = (() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      0, 0.5, 0, -0.5, -0.35, 0.45, 0.5, -0.35, 0.45, 0, -0.35, -0.55,
    ]), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array([
      0, 1, 0, -0.6, -0.5, 0.6, 0.6, -0.5, 0.6, 0, -0.5, -0.8,
    ]), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0.5, 1, 0, 0, 1, 0, 0.5, 0]), 2));
    g.setIndex([0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2]);
    return g;
  })();

  // 8-sector frustum-culled road ribbon builder with flat-plain single-quad fast path (~15x fewer road triangles!)
  const roadSectors = Array.from({ length: 8 }, () => ({ pos: [], idx: [] }));
  const pickRoadSector = (mx, mz) => {
    const a = Math.atan2(mz + 380, mx);
    const q = Math.max(0, Math.min(7, Math.floor(((a + Math.PI) / (Math.PI * 2)) * 8)));
    return roadSectors[q];
  };
  const isFlatBasinSpan = (x0, z0, x1, z1) => (
    (z0 <= 132 && z1 <= 132) ||
    (z0 >= 2160 && z1 >= 2160) ||
    (x0 <= -1390 && x1 <= -1390) ||
    (x0 >= 1390 && x1 >= 1390)
  );
  const pushRoadStrip = (x0, z0, x1, z1, width, yOff = 0.24) => {
    const dx = x1 - x0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dz);
    if (len < 1.0) return;
    const flat = isFlatBasinSpan(x0, z0, x1, z1);
    const steps = flat ? 1 : Math.max(2, Math.ceil(len / 24));
    const nx = (-dz / len) * (width * 0.5);
    const nz = (dx / len) * (width * 0.5);
    const sec = pickRoadSector((x0 + x1) * 0.5, (z0 + z1) * 0.5);
    const baseVert = sec.pos.length / 3;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const cx = x0 + dx * t;
      const cz = z0 + dz * t;
      const lx = cx - nx;
      const lz = cz - nz;
      const rx = cx + nx;
      const rz = cz + nz;
      const hL = flat ? 0 : terrainHeightAt(lx, lz);
      const hR = flat ? 0 : terrainHeightAt(rx, rz);
      const slopeBoost = (hL > 0.4 || hR > 0.4) ? 0.16 : 0.0;
      sec.pos.push(lx, hL + yOff + slopeBoost, lz, rx, hR + yOff + slopeBoost, rz);
      if (i < steps) {
        const a = baseVert + i * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        sec.idx.push(a, b, c, b, d, c);
      }
    }
  };
  const pushRoadPolyline = (pts, width, yOff = 0.24) => {
    if (!pts || pts.length < 2) return;
    const mid = pts[pts.length >> 1];
    const sec = pickRoadSector(mid[0], mid[1]);
    const baseVert = sec.pos.length / 3;
    for (let i = 0; i < pts.length; i++) {
      const prev = pts[Math.max(0, i - 1)];
      const next = pts[Math.min(pts.length - 1, i + 1)];
      const dx = next[0] - prev[0];
      const dz = next[1] - prev[1];
      const len = Math.hypot(dx, dz) || 1.0;
      const nx = (-dz / len) * (width * 0.5);
      const nz = (dx / len) * (width * 0.5);
      const lx = pts[i][0] - nx;
      const lz = pts[i][1] - nz;
      const rx = pts[i][0] + nx;
      const rz = pts[i][1] + nz;
      const hL = terrainHeightAt(lx, lz);
      const hR = terrainHeightAt(rx, rz);
      const slopeBoost = (hL > 0.4 || hR > 0.4) ? 0.16 : 0.0;
      sec.pos.push(lx, hL + yOff + slopeBoost, lz, rx, hR + yOff + slopeBoost, rz);
      if (i < pts.length - 1) {
        const a = baseVert + i * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        sec.idx.push(a, b, c, b, d, c);
      }
    }
  };

  // Curated contemporary Japanese architectural color palette:
  // washi paper, pale bamboo, pure white, charred cedar black, raw concrete, warm hinoki wood, muted indigo & clay
  const bodyPalette = [
    new THREE.Color(0xfaf8f2), // crisp sunlit white (`漆喰白`)
    new THREE.Color(0xf7eed8), // warm washi cream (`和紙`)
    new THREE.Color(0xe6f0db), // bright bamboo mint (`若竹`)
    new THREE.Color(0xd6e6f5), // airy sky-blue pastel (`空色`)
    new THREE.Color(0xf0e4cf), // sunlit linen (`生成り`)
    new THREE.Color(0xcfd6de), // light concrete (`浅灰`)
    new THREE.Color(0x68829e), // clear slate blue (`青灰`)
    new THREE.Color(0x5675a6), // crisp cerulean slate (`紺青`)
    new THREE.Color(0xe3c296), // warm hinoki cedar (`檜木`)
    new THREE.Color(0xd98f73), // bright terracotta clay (`弁柄土`)
    new THREE.Color(0x5c8ab8), // anime sky-indigo (`晴藍`)
    new THREE.Color(0x99a6b5), // clean cool grey (`銀鼠`)
  ];
  const roofPalette = [
    new THREE.Color(0xf2efe6), // crisp architectural white roof (`白屋根`)
    new THREE.Color(0xd4dee8), // bright silver-zinc galvalume (`銀白ガルバ`)
    new THREE.Color(0xe8decb), // warm limestone-white (`生成り屋根`)
    new THREE.Color(0xbab1a2), // warm stone greige slate (`砂灰スレート`)
    new THREE.Color(0x5a6a7d), // slate kawara (`燻瓦`)
    new THREE.Color(0xb86f4c), // bright terracotta tile (`茶瓦`)
    new THREE.Color(0x456e9e), // clear indigo metal (`藍鉄`)
    new THREE.Color(0x64947a), // fresh sage-slate (`苔緑`)
  ];

  const dummy = new THREE.Object3D();
  const makeRecords = () => ({
    bodies: [],
    roofs: [],
    gableRoofs: [],
    hipRoofs: [],
    shedRoofs: [],
    pyramidRoofs: [],
    darkWins: [],
    warmWins: [],
    coolWins: [],
    lamps: [],
    pads: [],
    roads: [],
  });

  const pushBuilding = (
    rec,
    cx,
    cz,
    w,
    d,
    h,
    rotY,
    isMidRise,
    farRing = false,
    plotIdx = -1,
    windowLod = 2,
    rng = rnd,
    skipCollision = false,
    styleHint = -1,
    bakeRoofOnly = false,
  ) => {
    const r = rng;
    const baseY = terrainHeightAt(cx, cz);
    const skirt = baseY > 0.25 ? 2.8 : 0.4;
    const totalH = h + skirt;
    const bodyCol = bodyPalette[Math.floor(r() * bodyPalette.length)];
    const roofCol = roofPalette[Math.floor(r() * roofPalette.length)];
    const resolvedStyle = styleHint >= 0
      ? styleHint
      : (h >= 25.0 ? 3 : (isMidRise ? (r() < 0.62 ? 2 : 1) : (h >= 8.8 && r() < 0.35 ? 1 : 0)));
    const seedFrac = 0.002 + r() * 0.995;
    rec.bodies.push({
      x: cx, y: baseY + (h - skirt) * 0.5, z: cz,
      sx: w, sy: totalH, sz: d, ry: rotY, color: bodyCol,
      roofColor: bakeRoofOnly ? roofCol : null,
      v0: -skirt, v1: h, bldgH: h, facadeStyle: resolvedStyle + seedFrac,
    });
    if (bakeRoofOnly) return;

    // 1. Zero flat roofs in near ring: sculptural monoslope sheds, gables, hips & pyramids!
    if (isMidRise) {
      const mPick = r();
      if (mPick < 0.82) {
        // Contemporary architectural monoslope crown (`片流れ屋根`)
        rec.shedRoofs.push({
          x: cx, y: baseY + h - 0.04, z: cz,
          sx: w + 0.38, sy: 2.1 + r() * 1.4, sz: d + 0.38,
          ry: rotY + (r() < 0.5 ? 0 : Math.PI), color: roofCol,
        });
      } else {
        // Sculptural pyramidal crown
        rec.pyramidRoofs.push({
          x: cx, y: baseY + h - 0.04, z: cz,
          sx: w + 0.42, sy: 2.4 + r() * 1.4, sz: d + 0.42, ry: rotY, color: roofCol,
        });
      }
    } else {
      const rPick = r();
      const swapRidge = d > w * 1.08 || (Math.abs(w - d) <= w * 0.12 && r() < 0.5);
      const roofRy = swapRidge ? (rotY + Math.PI * 0.5) : rotY;
      const rw = swapRidge ? d : w;
      const rd = swapRidge ? w : d;
      if (rPick < 0.36) {
        // Triangular gable roof (`切妻`)
        const steep = r() < 0.28;
        const rh = steep
          ? Math.min(4.0, Math.max(2.3, rd * (0.34 + r() * 0.12)))
          : Math.min(2.7, Math.max(1.4, rd * (0.20 + r() * 0.08)));
        rec.gableRoofs.push({
          x: cx, y: baseY + h - 0.04, z: cz,
          sx: rw + 0.60, sy: rh, sz: rd + 0.75, ry: roofRy, color: roofCol,
        });
      } else if (rPick < 0.74) {
        // Contemporary single-slope architectural shed roof (`片流れ屋根`)
        const rh = Math.min(2.8, Math.max(1.35, rd * (0.20 + r() * 0.10)));
        const shedRy = roofRy + (r() < 0.5 ? 0 : Math.PI);
        rec.shedRoofs.push({
          x: cx, y: baseY + h - 0.04, z: cz,
          sx: rw + 0.48, sy: rh, sz: rd + 0.52, ry: shedRy, color: roofCol,
        });
      } else if (rPick < 0.94) {
        // Classic Japanese hipped roof (`寄棟屋根`)
        const rh = Math.min(2.6, Math.max(1.4, Math.min(rw, rd) * (0.20 + r() * 0.07)));
        rec.hipRoofs.push({
          x: cx, y: baseY + h - 0.04, z: cz,
          sx: rw + 0.72, sy: rh, sz: rd + 0.72, ry: roofRy, color: roofCol,
        });
      } else {
        // Pointed 4-sided pyramid roof (`宝形屋根`)
        const rh = Math.min(3.5, Math.max(1.6, Math.min(w, d) * (0.24 + r() * 0.12)));
        rec.pyramidRoofs.push({
          x: cx, y: baseY + h - 0.04, z: cz,
          sx: w + 0.65, sy: rh, sz: d + 0.65, ry: rotY, color: roofCol,
        });
      }
    }

    // 2. Artistic, asymmetrical Japanese window composition:
    //    deliberate blank storeys for architectural negative space, mixing sleek narrow horizontal
    //    ribbons, large picture windows, and small off-center square/vertical accent windows.
    const floors = isMidRise
      ? Math.min(farRing ? 5 : 8, Math.max(3, Math.floor((h - 1.2) / 3.4)))
      : (h >= 8.2 ? 3 : (h >= 5.0 ? 2 : 1));
    const floorH = (h - 0.65) / floors;

    const pushWin = (faceDepth, faceYaw, lx, wy, winW, winH, litChance) => {
      if (wy + winH * 0.5 > baseY + h - 0.30 || wy - winH * 0.5 < baseY + 0.35) return;
      const fCos = Math.cos(faceYaw);
      const fSin = Math.sin(faceYaw);
      const lz = faceDepth * 0.5 + 0.06;
      const wx = cx + lx * fCos + lz * fSin;
      const wz = cz - lx * fSin + lz * fCos;
      const target = r() < litChance
        ? (r() < 0.72 ? rec.warmWins : rec.coolWins)
        : rec.darkWins;
      target.push({ x: wx, y: wy, z: wz, sx: winW, sy: winH, sz: 1, ry: faceYaw });
    };

    const addArtisticFace = (faceSpan, faceDepth, faceYaw, isSide) => {
      if (faceSpan < 4.2) return;
      // Pick an architectural window motif per facade so each building has personality
      const motif = r();
      let placedAny = false;
      for (let f = 0; f < floors; f++) {
        // Intentional blank storeys (especially on side walls & modern houses) for crisp negative space
        const skipProb = isSide ? 0.52 : (isMidRise ? 0.22 : (floors > 1 ? 0.32 : 0.12));
        if (placedAny && r() < skipProb) continue;
        const wy = baseY + 0.35 + (f + 0.48) * floorH;
        const litChance = isMidRise ? 0.46 : 0.40;
        const winH = Math.max(1.30, Math.min(floorH * 0.56, floorH * 0.50));
        const styleRoll = (motif * 0.5 + r() * 0.5);

        if (styleRoll < 0.50) {
          // Generous horizontal ribbon window (height = 50% of storey height!)
          const winW = Math.max(1.8, Math.min(faceSpan - 1.2, faceSpan * (0.42 + r() * 0.34)));
          const maxShift = Math.max(0, (faceSpan - winW - 1.2) * 0.5);
          const lx = (r() - 0.5) * 2 * maxShift;
          pushWin(faceDepth, faceYaw, lx, wy, winW, winH, litChance);
          placedAny = true;
        } else if (styleRoll < 0.78) {
          // Wide living/tenant window (height = 50% of storey height!)
          const winW = Math.max(1.8, Math.min(faceSpan - 1.4, faceSpan * (0.30 + r() * 0.24)));
          const maxShift = Math.max(0, (faceSpan - winW - 1.4) * 0.5);
          const lx = (r() < 0.5 ? -1 : 1) * (0.35 + r() * 0.65) * maxShift;
          pushWin(faceDepth, faceYaw, lx, wy, winW, winH, litChance + 0.08);
          if (faceSpan > 7.5 && r() < 0.45) {
            const smallW = 1.05 + r() * 0.45;
            const oppX = -Math.sign(lx || 1) * (faceSpan * 0.5 - smallW * 0.5 - 1.0);
            if (Math.abs(oppX - lx) > (winW + smallW) * 0.5 + 0.8) {
              pushWin(faceDepth, faceYaw, oppX, wy, smallW, winH, litChance);
            }
          }
          placedAny = true;
        } else {
          // Paired half-storey-height windows
          const count = (faceSpan > 6.5) ? 2 : 1;
          for (let k = 0; k < count; k++) {
            const winW = Math.max(1.4, Math.min(2.6, (faceSpan - 1.8) / count));
            const anchor = count === 2
              ? ((k === 0 ? -0.25 : 0.25)) * faceSpan
              : 0;
            pushWin(faceDepth, faceYaw, anchor, wy, winW, winH, litChance);
          }
          placedAny = true;
        }
      }
    };

    // When WebGPU/TSL `applyFarFacadeShader` is active, windows/balconies/storeys are rendered
    // analytically per-pixel with zero extra window-quad geometry and zero Z-fighting.
    if (!useShaderFacade) {
      if (windowLod >= 2) {
        addArtisticFace(w, d, rotY, false);
        addArtisticFace(w, d, rotY + Math.PI, false);
        addArtisticFace(d, w, rotY + Math.PI * 0.5, true);
        addArtisticFace(d, w, rotY - Math.PI * 0.5, true);
      } else if (windowLod === 1) {
        addArtisticFace(w, d, rotY, false);
        addArtisticFace(w, d, rotY + Math.PI, false);
      } else if (isMidRise) {
        addArtisticFace(w, d, rotY, false);
        addArtisticFace(w, d, rotY + Math.PI, false);
      }
    }

    const registerCollision = !skipCollision && (plotIdx >= 0 || (Math.abs(cx) <= 720 && cz >= -820 && cz <= 700));
    if (registerCollision) {
      if (!farRing) {
        for (let f = 0; f < floors; f++) {
          registerWorldSurface(mats, {
            cx, cz, yaw: rotY, halfW: w * 0.5, halfD: d * 0.5,
            topY: baseY + 0.14 + f * floorH, plotIdx,
          });
        }
      }
      registerWorldSurface(mats, {
        cx, cz, yaw: rotY, halfW: w * 0.5, halfD: d * 0.5,
        topY: baseY + h + (isMidRise ? 0.56 : 0.45), plotIdx,
      });
    }
  };

  // Bake static boxes/roofs/windows into regular THREE.Mesh buffers instead of THREE.InstancedMesh:
  // Three.js r180 RenderObject.getMaterialCacheKey() appends `object.uuid` to every InstancedMesh,
  // which otherwise forces ~1,400 redundant main-thread `nodeBuilder.build()` WGSL compilations!
  const buildInstancedLayer = (name, list, mat, {
    useColor = false,
    encodeFacade = false,
    receiveShadow = false,
    geo = unitBox,
    frustumCulled = true,
  } = {}) => {
    const count = list.length;
    if (!count) return null;

    const srcPos = geo.attributes.position.array;
    const srcNorm = geo.attributes.normal.array;
    const srcUv = geo.attributes.uv ? geo.attributes.uv.array : null;
    const vPer = geo.attributes.position.count;
    const srcIdx = geo.index ? geo.index.array : null;
    const iPer = srcIdx ? srcIdx.length : vPer;

    const totalVerts = count * vPer;
    const totalIdx = count * iPer;
    const outPos = new Float32Array(totalVerts * 3);
    const outNorm = new Float32Array(totalVerts * 3);
    const outUv = new Float32Array(totalVerts * 2);
    const outCol = useColor ? new Float32Array(totalVerts * 3) : null;
    const outFac = encodeFacade ? new Float32Array(totalVerts * 4) : null;
    const outIdx = totalVerts > 65535 ? new Uint32Array(totalIdx) : new Uint16Array(totalIdx);

    for (let i = 0; i < count; i++) {
      const it = list[i];
      const tx = it.x;
      const ty = it.y;
      const tz = it.z;
      const sx = it.sx || 1;
      const sy = it.sy || 1;
      const sz = it.sz || 1;
      const invSx = 1 / sx;
      const invSy = 1 / sy;
      const invSz = 1 / sz;
      const ry = it.ry || 0;
      const cos = ry === 0 ? 1 : Math.cos(ry);
      const sin = ry === 0 ? 0 : Math.sin(ry);
      const rz = it.rz || 0;
      const cosP = rz === 0 ? 1 : Math.cos(rz);
      const sinP = rz === 0 ? 0 : Math.sin(rz);

      const vBase = i * vPer;
      const pBase = vBase * 3;
      const uvBase = vBase * 2;
      const fBase = vBase * 4;
      const col = useColor && it.color ? it.color : null;
      const cr = col ? col.r : 1;
      const cg = col ? col.g : 1;
      const cb = col ? col.b : 1;
      const rCol = useColor && it.roofColor ? it.roofColor : null;

      const hasFac = encodeFacade && !it.noFacade && (it.bldgH === undefined || it.bldgH > 0);
      const facV0 = hasFac ? (it.v0 ?? 0) : 0;
      const facSpanV = hasFac ? ((it.v1 ?? sy) - facV0) : 0;
      const facStyle = hasFac ? (it.facadeStyle ?? 0.25) : 0;
      const facBldgH = hasFac ? (it.bldgH ?? sy) : -1;

      for (let v = 0; v < vPer; v++) {
        const v3 = v * 3;
        const rawPx = srcPos[v3];
        const rawPy = srcPos[v3 + 1];
        const rawPz = srcPos[v3 + 2];
        const sxLx = rawPx * sx;
        const syLy = rawPy * sy;
        const lx = rz === 0 ? sxLx : (sxLx * cosP - syLy * sinP);
        const ly = rz === 0 ? syLy : (sxLx * sinP + syLy * cosP);
        const lz = rawPz * sz;
        const o3 = pBase + v3;
        outPos[o3] = tx + lx * cos + lz * sin;
        outPos[o3 + 1] = ty + ly;
        outPos[o3 + 2] = tz - lx * sin + lz * cos;

        const rawNx = srcNorm[v3];
        const rawNy = srcNorm[v3 + 1];
        const rawNz = srcNorm[v3 + 2];
        const snx = rawNx * invSx;
        const sny = rawNy * invSy;
        const snz = rawNz * invSz;
        const invLen = 1 / Math.sqrt(snx * snx + sny * sny + snz * snz || 1);
        const nx0 = snx * invLen;
        const ny0 = sny * invLen;
        const nx = rz === 0 ? nx0 : (nx0 * cosP - ny0 * sinP);
        const ny = rz === 0 ? ny0 : (nx0 * sinP + ny0 * cosP);
        const nz = snz * invLen;
        outNorm[o3] = nx * cos + nz * sin;
        outNorm[o3 + 1] = ny;
        outNorm[o3 + 2] = -nx * sin + nz * cos;

        if (srcUv) {
          const v2 = v * 2;
          outUv[uvBase + v2] = srcUv[v2];
          outUv[uvBase + v2 + 1] = srcUv[v2 + 1];
        }
        if (outCol) {
          if (rCol && rawNy > 0.5) {
            outCol[o3] = rCol.r;
            outCol[o3 + 1] = rCol.g;
            outCol[o3 + 2] = rCol.b;
          } else {
            outCol[o3] = cr;
            outCol[o3 + 1] = cg;
            outCol[o3 + 2] = cb;
          }
        }
        if (outFac) {
          const o4 = fBase + v * 4;
          if (!hasFac || Math.abs(rawNy) > 0.5) {
            outFac[o4] = 0;
            outFac[o4 + 1] = 0;
            outFac[o4 + 2] = 0;
            outFac[o4 + 3] = -1;
          } else {
            let u01;
            let faceSpan;
            if (rawNx > 0.5) {
              u01 = 0.5 - rawPz;
              faceSpan = sz;
            } else if (rawNx < -0.5) {
              u01 = rawPz + 0.5;
              faceSpan = sz;
            } else if (rawNz > 0.5) {
              u01 = rawPx + 0.5;
              faceSpan = sx;
            } else {
              u01 = 0.5 - rawPx;
              faceSpan = sx;
            }
            const subUnits = Math.max(1, Math.round(faceSpan / 11.6));
            outFac[o4] = faceSpan >= 4.2 ? u01 * subUnits * 11.6 : 0;
            outFac[o4 + 1] = facV0 + (rawPy + 0.5) * facSpanV;
            outFac[o4 + 2] = facStyle;
            outFac[o4 + 3] = faceSpan >= 4.2 ? facBldgH : -1;
          }
        }
      }

      const iBase = i * iPer;
      if (srcIdx) {
        for (let k = 0; k < iPer; k++) {
          outIdx[iBase + k] = vBase + srcIdx[k];
        }
      } else {
        for (let k = 0; k < iPer; k++) {
          outIdx[iBase + k] = vBase + k;
        }
      }
    }

    const merged = new THREE.BufferGeometry();
    merged.setAttribute('position', new THREE.BufferAttribute(outPos, 3));
    merged.setAttribute('normal', new THREE.BufferAttribute(outNorm, 3));
    merged.setAttribute('uv', new THREE.BufferAttribute(outUv, 2));
    if (outCol) {
      merged.setAttribute('color', new THREE.BufferAttribute(outCol, 3));
    }
    if (outFac) {
      merged.setAttribute('aFacade', new THREE.BufferAttribute(outFac, 4));
    }
    merged.setIndex(new THREE.BufferAttribute(outIdx, 1));
    if (frustumCulled) {
      merged.computeBoundingBox();
      merged.computeBoundingSphere();
    }

    const mesh = new THREE.Mesh(merged, mat);
    mesh.name = name;
    mesh.castShadow = false;
    mesh.receiveShadow = receiveShadow;
    mesh.frustumCulled = frustumCulled;
    return mesh;
  };

  // Merges all 5 roof archetypes (flat, gable, hip, shed, pyramid) into ONE single BufferGeometry/draw call!
  const buildMergedRoofLayer = (name, rec, mat, { receiveShadow = false, frustumCulled = true } = {}) => {
    const batches = [
      { list: rec.roofs, geo: unitBox },
      { list: rec.gableRoofs, geo: unitGableRoof },
      { list: rec.hipRoofs, geo: unitHipRoof },
      { list: rec.shedRoofs, geo: unitShedRoof },
      { list: rec.pyramidRoofs, geo: unitPyramidRoof },
    ];
    let totalVerts = 0;
    let totalIdx = 0;
    for (let b = 0; b < batches.length; b++) {
      const { list, geo } = batches[b];
      if (!list || !list.length) continue;
      const vPer = geo.attributes.position.count;
      const iPer = geo.index ? geo.index.array.length : vPer;
      totalVerts += list.length * vPer;
      totalIdx += list.length * iPer;
    }
    if (!totalVerts) return null;

    const outPos = new Float32Array(totalVerts * 3);
    const outNorm = new Float32Array(totalVerts * 3);
    const outUv = new Float32Array(totalVerts * 2);
    const outCol = new Float32Array(totalVerts * 3);
    const outIdx = totalVerts > 65535 ? new Uint32Array(totalIdx) : new Uint16Array(totalIdx);

    let vCursor = 0;
    let iCursor = 0;
    for (let b = 0; b < batches.length; b++) {
      const { list, geo } = batches[b];
      if (!list || !list.length) continue;
      const srcPos = geo.attributes.position.array;
      const srcNorm = geo.attributes.normal.array;
      const srcUv = geo.attributes.uv ? geo.attributes.uv.array : null;
      const vPer = geo.attributes.position.count;
      const srcIdx = geo.index ? geo.index.array : null;
      const iPer = srcIdx ? srcIdx.length : vPer;

      for (let i = 0; i < list.length; i++) {
        const it = list[i];
        const tx = it.x;
        const ty = it.y;
        const tz = it.z;
        const sx = it.sx || 1;
        const sy = it.sy || 1;
        const sz = it.sz || 1;
        const invSx = 1 / sx;
        const invSy = 1 / sy;
        const invSz = 1 / sz;
        const ry = it.ry || 0;
        const cos = ry === 0 ? 1 : Math.cos(ry);
        const sin = ry === 0 ? 0 : Math.sin(ry);
        const col = it.color;
        const cr = col ? col.r : 1;
        const cg = col ? col.g : 1;
        const cb = col ? col.b : 1;

        const pBase = vCursor * 3;
        const uvBase = vCursor * 2;
        for (let v = 0; v < vPer; v++) {
          const v3 = v * 3;
          const lx = srcPos[v3] * sx;
          const ly = srcPos[v3 + 1] * sy;
          const lz = srcPos[v3 + 2] * sz;
          const o3 = pBase + v3;
          outPos[o3] = tx + lx * cos + lz * sin;
          outPos[o3 + 1] = ty + ly;
          outPos[o3 + 2] = tz - lx * sin + lz * cos;

          const snx = srcNorm[v3] * invSx;
          const sny = srcNorm[v3 + 1] * invSy;
          const snz = srcNorm[v3 + 2] * invSz;
          const invLen = 1 / Math.sqrt(snx * snx + sny * sny + snz * snz || 1);
          const nx = snx * invLen;
          const ny = sny * invLen;
          const nz = snz * invLen;
          outNorm[o3] = nx * cos + nz * sin;
          outNorm[o3 + 1] = ny;
          outNorm[o3 + 2] = -nx * sin + nz * cos;

          if (srcUv) {
            const v2 = v * 2;
            outUv[uvBase + v2] = srcUv[v2];
            outUv[uvBase + v2 + 1] = srcUv[v2 + 1];
          }
          outCol[o3] = cr;
          outCol[o3 + 1] = cg;
          outCol[o3 + 2] = cb;
        }
        if (srcIdx) {
          for (let k = 0; k < iPer; k++) outIdx[iCursor + k] = vCursor + srcIdx[k];
        } else {
          for (let k = 0; k < iPer; k++) outIdx[iCursor + k] = vCursor + k;
        }
        vCursor += vPer;
        iCursor += iPer;
      }
    }

    const merged = new THREE.BufferGeometry();
    merged.setAttribute('position', new THREE.BufferAttribute(outPos, 3));
    merged.setAttribute('normal', new THREE.BufferAttribute(outNorm, 3));
    merged.setAttribute('uv', new THREE.BufferAttribute(outUv, 2));
    merged.setAttribute('color', new THREE.BufferAttribute(outCol, 3));
    merged.setIndex(new THREE.BufferAttribute(outIdx, 1));
    if (frustumCulled) {
      merged.computeBoundingBox();
      merged.computeBoundingSphere();
    }
    const mesh = new THREE.Mesh(merged, mat);
    mesh.name = name;
    mesh.castShadow = false;
    mesh.receiveShadow = receiveShadow;
    mesh.frustumCulled = frustumCulled;
    return mesh;
  };

  const assembleGroup = (name, rec, { receiveShadow = false } = {}) => {
    const mSet = receiveShadow ? sharedMats : outerMats;
    const g = new THREE.Group();
    g.name = name;
    const layers = [
      buildInstancedLayer(`${name}_pads`, rec.pads, mSet.ground, { receiveShadow, geo: unitFlatQuad }),
      buildInstancedLayer(`${name}_roads`, rec.roads, mSet.road, { receiveShadow, geo: unitFlatQuad }),
      buildInstancedLayer(`${name}_bodies`, rec.bodies, mSet.body, {
        useColor: true,
        encodeFacade: useShaderFacade,
        receiveShadow,
      }),
      buildMergedRoofLayer(`${name}_roofs`, rec, mSet.roof, { receiveShadow }),
      ...(!useShaderFacade ? [
        buildInstancedLayer(`${name}_win_dark`, rec.darkWins, mSet.winDark, { geo: unitWindowQuad }),
        buildInstancedLayer(`${name}_win_warm`, rec.warmWins, mSet.winWarm, { geo: unitWindowQuad }),
        buildInstancedLayer(`${name}_win_cool`, rec.coolWins, mSet.winCool, { geo: unitWindowQuad }),
      ] : []),
      buildInstancedLayer(`${name}_lamps`, rec.lamps, mSet.lamp, { geo: unitLampDiamond }),
    ];
    for (const m of layers) if (m) g.add(m);
    return g;
  };

  const dynamicLodSectors = [];
  const spawnedLazyKeys = new Set();

  const PROXY_PARK_GRASS = new THREE.Color(0x4b8734);
  const PROXY_PARK_GRAVEL = new THREE.Color(0xb9ad94);
  const PROXY_TRUNK_COL = new THREE.Color(0x523b2a);
  const PROXY_TREE_LEAFY = new THREE.Color(0x3a732d);
  const PROXY_TREE_AUTUMN = new THREE.Color(0xb85e2a);
  const PROXY_TREE_PINE = new THREE.Color(0x285432);
  const PROXY_PARKING_ASPHALT = new THREE.Color(0x4a4d53);
  const PROXY_CAR_COLS = [
    new THREE.Color(0xe4e2dc),
    new THREE.Color(0xb8bcc2),
    new THREE.Color(0x3f4e63),
    new THREE.Color(0x2a2d32),
    new THREE.Color(0xd9c27a),
  ];

  const appendSubProxiesToRec = (rec, sub, { skipCollision = false } = {}) => {
    const subRnd = mulberry32((sub.seed ^ 0x5f3759df) >>> 0);
    for (let i = 0; i < sub.proxies.length; i++) {
      const b = sub.proxies[i];
      if (b.kind === 'raw_body') {
        rec.bodies.push(b.body);
        continue;
      }
      if (b.kind === 'lamp') {
        rec.lamps.push({ x: b.x, y: b.y, z: b.z, sx: b.sx, sy: b.sy, sz: b.sz, ry: 0 });
        continue;
      }
      if (b.kind === 'park') {
        const baseY = terrainHeightAt(b.cx, b.cz);
        const pw = Math.max(5.5, b.lotW - 0.5);
        const pd = Math.max(5.5, b.lotD - 0.5);
        const cos = Math.cos(b.yaw);
        const sin = Math.sin(b.yaw);
        const isLarge = pw >= 17.0 || pd >= 16.0;
        // Sand-gravel courtyard + green lawn zones + iconic big landmark tree(s)
        rec.bodies.push({ x: b.cx, y: baseY + 0.15, z: b.cz, sx: pw, sy: 0.26, sz: pd, ry: b.yaw, color: PROXY_PARK_GRAVEL, noFacade: true });
        const pushProxyTree = (lx, lz, crownR, hScale, col) => {
          const tx = b.cx + lx * cos + lz * sin;
          const tz = b.cz - lx * sin + lz * cos;
          rec.bodies.push({ x: tx, y: baseY + 2.2 * hScale, z: tz, sx: 0.68 * hScale, sy: 4.2 * hScale, sz: 0.68 * hScale, ry: b.yaw, color: PROXY_TRUNK_COL, noFacade: true });
          rec.bodies.push({ x: tx, y: baseY + 5.6 * hScale, z: tz, sx: crownR, sy: 3.8 * hScale, sz: crownR, ry: b.yaw + 0.35, color: col, noFacade: true });
          rec.bodies.push({ x: tx, y: baseY + 7.8 * hScale, z: tz, sx: crownR * 0.68, sy: 2.2 * hScale, sz: crownR * 0.68, ry: b.yaw + 0.8, color: col, noFacade: true });
        };
        const treeRoll = subRnd();
        const heroCol = treeRoll < 0.68 ? PROXY_TREE_LEAFY : (treeRoll < 0.86 ? PROXY_TREE_AUTUMN : PROXY_TREE_PINE);
        if (isLarge) {
          const sideLawnW = Math.min(6.0, pw * 0.28);
          const lxLawn = -pw * 0.5 + sideLawnW * 0.5 + 0.3;
          rec.bodies.push({
            x: b.cx + lxLawn * cos,
            y: baseY + 0.23,
            z: b.cz - lxLawn * sin,
            sx: sideLawnW,
            sy: 0.18,
            sz: pd * 0.90,
            ry: b.yaw,
            color: PROXY_PARK_GRASS,
            noFacade: true,
          });
          rec.bodies.push({
            x: b.cx + (-pd * 0.30) * sin,
            y: baseY + 0.23,
            z: b.cz + (-pd * 0.30) * cos,
            sx: pw * 0.88,
            sy: 0.16,
            sz: pd * 0.32,
            ry: b.yaw,
            color: PROXY_PARK_GRASS,
            noFacade: true,
          });
          const sgn = subRnd() < 0.5 ? -1 : 1;
          pushProxyTree(sgn * pw * 0.22, -pd * 0.10, 7.6, 1.32, heroCol);
          pushProxyTree(-sgn * pw * 0.32, -pd * 0.30, 5.2, 0.96, heroCol === PROXY_TREE_LEAFY ? PROXY_TREE_AUTUMN : PROXY_TREE_LEAFY);
          pushProxyTree(sgn * pw * 0.30, pd * 0.28, 4.8, 0.90, PROXY_TREE_LEAFY);
          for (const lz of [-pd * 0.34, pd * 0.34]) {
            rec.lamps.push({
              x: b.cx + lz * sin,
              y: baseY + 3.65,
              z: b.cz + lz * cos,
              sx: 0.38,
              sy: 0.26,
              sz: 0.38,
              ry: 0,
            });
          }
        } else {
          const rearOff = -pd * 0.26;
          rec.bodies.push({
            x: b.cx + rearOff * sin,
            y: baseY + 0.22,
            z: b.cz + rearOff * cos,
            sx: pw * 0.90,
            sy: 0.16,
            sz: pd * 0.40,
            ry: b.yaw,
            color: PROXY_PARK_GRASS,
            noFacade: true,
          });
          const crownR = Math.min(6.4, Math.max(4.4, Math.min(pw, pd) * 0.52));
          pushProxyTree(0, -pd * 0.12, crownR, 1.0, heroCol);
          rec.lamps.push({
            x: b.cx + (pd * 0.24) * sin,
            y: baseY + 3.35,
            z: b.cz + (pd * 0.24) * cos,
            sx: 0.34,
            sy: 0.24,
            sz: 0.34,
            ry: 0,
          });
        }
        continue;
      }
      if (b.kind === 'parking') {
        const baseY = terrainHeightAt(b.cx, b.cz);
        const pw = Math.max(7.0, b.lotW - 0.5);
        const pd = Math.max(6.8, b.lotD - 0.6);
        rec.bodies.push({ x: b.cx, y: baseY + 0.12, z: b.cz, sx: pw, sy: 0.18, sz: pd, ry: b.yaw, color: PROXY_PARKING_ASPHALT, noFacade: true });
        const cos = Math.cos(b.yaw);
        const sin = Math.sin(b.yaw);
        const stalls = Math.max(2, Math.min(6, Math.floor((pw - 1.2) / 2.6)));
        for (let s = 0; s < stalls; s++) {
          if (subRnd() > 0.60) continue;
          const lx = (s - (stalls - 1) * 0.5) * 2.6;
          const lz = -pd * 0.14;
          const col = PROXY_CAR_COLS[Math.floor(subRnd() * PROXY_CAR_COLS.length)];
          rec.bodies.push({
            x: b.cx + lx * cos + lz * sin,
            y: baseY + 0.90,
            z: b.cz - lx * sin + lz * cos,
            sx: 1.50,
            sy: 1.48,
            sz: 3.35,
            ry: b.yaw,
            color: col,
            noFacade: true,
          });
        }
        continue;
      }
      if (b.kind === 'vacant') {
        const baseY = terrainHeightAt(b.cx, b.cz);
        const pw = Math.max(5.5, b.lotW - 0.4);
        const pd = Math.max(5.5, b.lotD - 0.4);
        rec.bodies.push({ x: b.cx, y: baseY + 0.13, z: b.cz, sx: pw, sy: 0.18, sz: pd, ry: b.yaw, color: PROXY_PARK_GRAVEL, noFacade: true });
        rec.bodies.push({ x: b.cx, y: baseY + 0.19, z: b.cz, sx: pw * 0.52, sy: 0.12, sz: pd * 0.42, ry: b.yaw + 0.2, color: PROXY_PARK_GRASS, noFacade: true });
        continue;
      }
      if (b.emitPad !== false) {
        const padW = (b.lotW ?? (b.w + 1.35)) - 0.28;
        const padD = (b.lotD ?? (b.d + 1.65)) - 0.28;
        rec.pads.push({
          x: b.cx,
          y: terrainHeightAt(b.cx, b.cz) + 0.08,
          z: b.cz,
          sx: padW,
          sy: 0.12,
          sz: padD,
          ry: b.yaw,
        });
      }
      pushBuilding(
        rec,
        b.cx,
        b.cz,
        b.w,
        b.d,
        b.h,
        b.yaw,
        Boolean(b.isMidRise),
        Boolean(b.farRing),
        b.plotIdx ?? -1,
        b.winLod ?? 2,
        subRnd,
        skipCollision,
        b.styleHint ?? -1,
      );
    }
  };

  const computeSubBox3 = (sub) => {
    const box = new THREE.Box3();
    for (let i = 0; i < sub.proxies.length; i++) {
      const b = sub.proxies[i];
      if (b.kind === 'raw_body') {
        const rb = b.body;
        const r = Math.max(rb.sx, rb.sz) * 0.65;
        box.expandByPoint(new THREE.Vector3(rb.x - r, rb.y - rb.sy * 0.5 - 1.0, rb.z - r));
        box.expandByPoint(new THREE.Vector3(rb.x + r, rb.y + rb.sy * 0.5 + 4.5, rb.z + r));
        continue;
      }
      if (b.kind === 'lamp') {
        box.expandByPoint(new THREE.Vector3(b.x - 1, b.y - 6, b.z - 1));
        box.expandByPoint(new THREE.Vector3(b.x + 1, b.y + 1, b.z + 1));
        continue;
      }
      const r = Math.max(b.lotW ?? b.w, b.lotD ?? b.d) * 0.65;
      const by = terrainHeightAt(b.cx, b.cz);
      box.expandByPoint(new THREE.Vector3(b.cx - r, by - 2.0, b.cz - r));
      box.expandByPoint(new THREE.Vector3(b.cx + r, by + (b.h || 10) + 4.5, b.cz + r));
    }
    if (box.isEmpty()) {
      const x0 = sub.ix * 96;
      const z0 = sub.iz * 96;
      box.set(new THREE.Vector3(x0, -10, z0), new THREE.Vector3(x0 + 96, 65, z0 + 96));
    }
    return box;
  };

  const registerDynamicSector = (sectorKey, targetParent, subList, { receiveShadow = false, plotIdx = -1 } = {}) => {
    if (!subList || !subList.length) return null;
    const coarseRec = makeRecords();
    const sectorBox = new THREE.Box3();
    const preparedSubs = [];
    for (let i = 0; i < subList.length; i++) {
      const raw = subList[i];
      appendSubProxiesToRec(coarseRec, raw, { skipCollision: false });
      const subBox = computeSubBox3(raw);
      sectorBox.union(subBox);
      if (enableDynamicLod) {
        preparedSubs.push({
          chunkKey: raw.chunkKey,
          ix: raw.ix,
          iz: raw.iz,
          seed: raw.seed,
          items: raw.items,
          proxies: raw.proxies,
          box3: subBox,
          proxyGroup: null,
          detailGroup: null,
          showingDetail: false,
          lastUsedFrame: 0,
        });
      }
    }
    const coarseProxyGroup = assembleGroup(sectorKey, coarseRec, { receiveShadow });
    coarseProxyGroup.userData.skipAnimeGBuf = true;
    targetParent.add(coarseProxyGroup);
    if (!enableDynamicLod) return coarseProxyGroup;

    const sector = {
      key: sectorKey,
      parentGroup: targetParent,
      box3: sectorBox,
      coarseProxyGroup,
      subChunks: preparedSubs,
      expanded: false,
      subProxiesBuilt: false,
      plotIdx,
      materializeSubProxies: () => {
        for (let j = 0; j < preparedSubs.length; j++) {
          const sub = preparedSubs[j];
          if (sub.proxyGroup) continue;
          const subRec = makeRecords();
          appendSubProxiesToRec(subRec, sub, { skipCollision: true });
          const pg = assembleGroup(`sub_proxy_${sub.chunkKey}`, subRec, { receiveShadow });
          pg.visible = false;
          targetParent.add(pg);
          sub.proxyGroup = pg;
        }
      },
    };
    dynamicLodSectors.push(sector);
    return coarseProxyGroup;
  };

  // Group 96m residential chunks into 384m (4x4) super-sectors for low horizon draw calls + instant local detail split
  const materializeLazyProxies = (collector) => {
    if (!collector || collector.size === 0) return dynamicLodSectors;
    const resSectorMap = new Map();
    for (const entry of collector.values()) {
      if (spawnedLazyKeys.has(entry.chunkKey)) continue;
      spawnedLazyKeys.add(entry.chunkKey);
      const sx = Math.floor(entry.ix / 4);
      const sz = Math.floor(entry.iz / 4);
      const sKey = `res_sector_${sx}_${sz}`;
      let list = resSectorMap.get(sKey);
      if (!list) {
        list = [];
        resSectorMap.set(sKey, list);
      }
      list.push(entry);
    }
    for (const [sKey, list] of resSectorMap.entries()) {
      registerDynamicSector(sKey, parentGroup, list, { receiveShadow: true });
    }
    return dynamicLodSectors;
  };
  materializeLazyProxies(lazyResCollector);

  let _outerSignSeq = 100;
  const pickOuterCommercialSpec = (rGen, lotW, lotD, isCorner) => {
    const roll = rGen();
    if (isCorner && lotW >= 11.2 && roll < 0.24) {
      const twoStorey = rGen() < 0.42;
      return { kind: 'konbini', twoStorey, h: twoStorey ? 7.4 : 4.3, isMidRise: false };
    }
    if (isCorner && roll < 0.58) {
      return { kind: 'kissaten', h: 7.0, isMidRise: false };
    }
    if (lotW >= 13.4 && lotD >= 8.4 && roll < 0.032) {
      const storeys = 4 + Math.floor(rGen() * 3);
      return { kind: 'mansion', storeys, h: storeys * 3.15, isMidRise: true };
    }
    if (roll < 0.54) {
      return { kind: 'machiya', h: 6.9, isMidRise: false, yokocho: rGen() < 0.28 };
    }
    const sRoll = rGen();
    const storeys = sRoll < 0.48 ? 2 : (sRoll < 0.88 ? 3 : 4);
    return { kind: 'shotengai', storeys, h: 3.4 + (storeys - 1) * 3.15, isMidRise: storeys >= 4, yokocho: rGen() < 0.22 };
  };

  // A. Dynamic fillers for empty hero plots (PLOTS[1..8]) — auto-hidden when a model is placed on that plot,
  // and dynamically upgraded to full zakkyo/residential detail whenever the camera approaches an empty plot!
  const PLOT_BOUNDS = {
    1: { westAx: -460, eastAx: -182, northZ: -122, southZ: null, nsOff: 38 },
    2: { westAx: 182, eastAx: 460, northZ: -122, southZ: null, nsOff: 38 },
    3: { westAx: -460, eastAx: -182, northZ: -362, southZ: -198, nsOff: 38 },
    4: { westAx: -182, eastAx: 182, northZ: -362, southZ: -198, nsOff: 52 },
    5: { westAx: 182, eastAx: 460, northZ: -362, southZ: -198, nsOff: 38 },
    6: { westAx: -460, eastAx: -182, northZ: -714, southZ: -538, nsOff: 38 },
    7: { westAx: -182, eastAx: 182, northZ: -714, southZ: -538, nsOff: 52 },
    8: { westAx: 182, eastAx: 460, northZ: -714, southZ: -538, nsOff: 38 },
    9: { westAx: 182, eastAx: 460, northZ: 144, southZ: 324, nsOff: 38 },
  };
  const plotFillers = new Map();
  for (let pIdx = 1; pIdx < PLOTS.length; pIdx++) {
    const plot = PLOTS[pIdx];
    const pb = PLOT_BOUNDS[pIdx];
    if (!pb) continue;
    const plotGroup = new THREE.Group();
    plotGroup.name = `plot_filler_${pIdx}`;
    const baseRec = makeRecords();
    const isLargePlot = pIdx === 1 || pIdx === 2 || pIdx === 9;
    const padW = isLargePlot ? 234 : 212;
    const padD = isLargePlot ? 148 : 138;
    const basePadY = terrainHeightAt(plot.x, plot.z);
    baseRec.pads.push({ x: plot.x, y: basePadY + 0.095, z: plot.z, sx: padW, sy: 0.05, sz: padD, ry: 0 });

    // Primary E-W street through plot center trimmed cleanly to the outer sidewalk edge of West/East core N-S avenues!
    const xW = secondaryAvenueX(pb.westAx, plot.z) + 6.45;
    const xE = secondaryAvenueX(pb.eastAx, plot.z) - 6.45;
    baseRec.roads.push({ x: (xW + xE) * 0.5, y: basePadY + 0.162, z: plot.z, sx: Math.max(10, xE - xW), sy: 0.04, sz: 8.4, ry: 0 });

    // For A2/A3 (south side bordered by z = 112 railway viaduct), add a southern collector road at z = plot.z + 68 (z = 90)
    // trimmed cleanly between West & East core avenue sidewalks so it never punches into core roads or crosswalks!
    const southEdgeZ = pb.southZ === null ? (plot.z + 68) : null;
    if (southEdgeZ !== null) {
      const sxW = secondaryAvenueX(pb.westAx, southEdgeZ) + 6.45;
      const sxE = secondaryAvenueX(pb.eastAx, southEdgeZ) - 6.45;
      baseRec.roads.push({ x: (sxW + sxE) * 0.5, y: basePadY + 0.162, z: southEdgeZ, sx: Math.max(10, sxE - sxW), sy: 0.04, sz: 7.4, ry: 0 });
    }

    // Two N-S streets trimmed cleanly between North & South core E-W avenue sidewalks (or southern collector)
    const nsOff = pb.nsOff;
    for (const s of [-1, 1]) {
      const rx = plot.x + s * nsOff;
      const zN = ewAvenueZ(pb.northZ, rx) + 6.25;
      const zS = pb.southZ !== null ? (ewAvenueZ(pb.southZ, rx) - 6.25) : (southEdgeZ - 3.6);
      baseRec.roads.push({ x: rx, y: basePadY + 0.144, z: (zN + zS) * 0.5, sx: 7.4, sy: 0.04, sz: Math.max(10, zS - zN), ry: 0 });
    }

    const plotSubMap = new Map();
    const getPlotSub = (wx, wz) => {
      const ix = Math.floor(wx / 96);
      const iz = Math.floor(wz / 96);
      const key = `p${pIdx}_${ix},${iz}`;
      let sub = plotSubMap.get(key);
      if (!sub) {
        sub = { chunkKey: key, ix, iz, seed: ((ix * 73856093) ^ (iz * 19349663) ^ (pIdx * 2654435761)) >>> 0, items: [], proxies: [] };
        plotSubMap.set(key, sub);
      }
      return sub;
    };

    // 3x2 neighborhood sub-blocks framed strictly inside the internal asphalt cross-roads
    const subBandsX = [
      [plot.x - padW * 0.5 + 4, plot.x - nsOff - 5.5],
      [plot.x - nsOff + 5.5, plot.x + nsOff - 5.5],
      [plot.x + nsOff + 5.5, plot.x + padW * 0.5 - 4],
    ];
    const subBandsZ = [
      [plot.z - padD * 0.5 + 4, plot.z - 6.0],
      [plot.z + 6.0, (southEdgeZ !== null ? southEdgeZ - 5.5 : plot.z + padD * 0.5 - 4)],
    ];
    for (let bxIdx = 0; bxIdx < subBandsX.length; bxIdx++) {
      const [subX0, subX1] = subBandsX[bxIdx];
      const subSpanX = subX1 - subX0;
      if (subSpanX < 10) continue;
      for (let bzIdx = 0; bzIdx < subBandsZ.length; bzIdx++) {
        const [subZ0, subZ1] = subBandsZ[bzIdx];
        const subSpanZ = subZ1 - subZ0;
        if (subSpanZ < 12) continue;
        // Exact same 28.5 m E-W residential lane + double-row terraced lot layout as populateIkkodateBlock
        const strips = Math.max(1, Math.round(subSpanZ / 28.5));
        const stripDepth = subSpanZ / strips;
        const hasDoubleRowAll = stripDepth >= 20.0;
        const plotReserved = Array.from({ length: strips }, () => ({ north: [], south: [] }));
        // Carve 4× back-to-back neighborhood pocket parks (`~22–26 m × ~22–24 m`) on interior seams
        if (hasDoubleRowAll && strips >= 2 && subSpanX >= 48) {
          const seamX0 = subX0 + (bxIdx > 0 ? 15.0 : 4.0);
          const seamX1 = subX1 - (bxIdx < subBandsX.length - 1 ? 15.0 : 4.0);
          if (seamX1 - seamX0 >= 23.0) {
            for (let s = 0; s < strips - 1; s++) {
              const laneA = subZ0 + (s + 0.5) * stripDepth;
              const laneB = subZ0 + (s + 1.5) * stripDepth;
              const parkD = Math.min(24.5, (laneB - laneA) - 5.4);
              if (parkD < 17.5 || rnd() > 0.68) continue;
              const parkW = Math.min(22.0 + rnd() * 5.0, seamX1 - seamX0);
              const px0 = seamX0 + rnd() * Math.max(0, (seamX1 - seamX0) - parkW);
              const pcx = px0 + parkW * 0.5;
              const pcz = (laneA + laneB) * 0.5;
              const psub = getPlotSub(pcx, pcz);
              if (enableDynamicLod) {
                psub.items.push({
                  kind: 'park',
                  cx: pcx,
                  cz: pcz,
                  yaw: 0,
                  lotW: parkW,
                  lotD: parkD,
                  baseZ: laneB,
                  seed: _outerSignSeq++,
                });
              }
              psub.proxies.push({
                kind: 'park',
                cx: pcx,
                cz: pcz,
                lotW: parkW,
                lotD: parkD,
                w: parkW,
                d: parkD,
                h: 12.5,
                yaw: 0,
              });
              plotReserved[s].south.push({ x0: px0 - 0.6, x1: px0 + parkW + 0.6 });
              plotReserved[s + 1].north.push({ x0: px0 - 0.6, x1: px0 + parkW + 0.6 });
            }
          }
        }
        for (let s = 0; s < strips; s++) {
          const laneZ = subZ0 + (s + 0.5) * stripDepth;
          const hasDoubleRow = stripDepth >= 20.0;
          if (hasDoubleRow) {
            baseRec.roads.push({
              x: (subX0 + subX1) * 0.5,
              y: 0.142,
              z: laneZ,
              sx: subSpanX + 3.2,
              sy: 0.05,
              sz: 4.8,
              ry: 0,
            });
          }
          const lotD = hasDoubleRow ? Math.min(12.0, (stripDepth - 5.6) * 0.5) : Math.min(12.4, stripDepth - 1.4);
          const rowSigns = hasDoubleRow ? [-1, 1] : [0];
          for (const sideSign of rowSigns) {
            const cz = sideSign === 0 ? laneZ : laneZ + sideSign * (2.65 + lotD * 0.5);
            const facesCenterEw = (bzIdx === 0 && s === strips - 1 && sideSign >= 0) || (bzIdx === 1 && s === 0 && sideSign <= 0);
            const baseYaw = facesCenterEw
              ? (bzIdx === 0 ? 0 : Math.PI)
              : (sideSign > 0 ? Math.PI : 0);
            const rowRes = sideSign > 0 ? plotReserved[s].south : (sideSign < 0 ? plotReserved[s].north : []);
            let lx = subX0 + 0.6;
            let lastWasSpecial = false;
            let lotIdx = 0;
            while (lx < subX1 - 6.4) {
              let nextRes = null;
              let jumped = false;
              for (let ri = 0; ri < rowRes.length; ri++) {
                const rv = rowRes[ri];
                if (lx >= rv.x0 - 0.4 && lx < rv.x1) {
                  lx = rv.x1 + 0.35;
                  lastWasSpecial = true;
                  jumped = true;
                  break;
                }
                if (rv.x0 > lx) {
                  nextRes = rv;
                  break;
                }
              }
              if (jumped) continue;
              const limitX = nextRes ? Math.min(subX1 - 0.6, nextRes.x0 - 0.35) : (subX1 - 0.6);
              const rem = limitX - lx;
              if (rem < 6.4) {
                if (nextRes) {
                  lx = nextRes.x1 + 0.35;
                  lastWasSpecial = true;
                  continue;
                }
                break;
              }
              const isFirst = lotIdx === 0;
              const isEstLast = lx + 12.6 >= subX1 - 6.4;
              const isEdgeNs = (isFirst && bxIdx > 0) || (isEstLast && bxIdx < subBandsX.length - 1);
              const wantMansion = !facesCenterEw && !isEdgeNs && !lastWasSpecial && rem >= 15.0 && lotD >= 8.6 && rnd() < 0.016;
              const wantOpen = !facesCenterEw && !isEdgeNs && !wantMansion && !lastWasSpecial && rem >= 9.2 && rnd() < 0.16;
              const openKind = rnd() < 0.72 ? 'parking' : 'vacant';
              const lotW = wantMansion
                ? Math.min(15.2 + rnd() * 2.6, rem)
                : wantOpen
                  ? Math.min((openKind === 'parking' && rem >= 14.0 && rnd() < 0.36 ? (13.4 + rnd() * 3.8) : (9.4 + rnd() * 3.8)), rem)
                  : (rem < 13.0 ? rem : Math.min(9.6 + rnd() * 3.0, rem));
              const isLast = lx + lotW + 0.35 >= subX1 - 6.4;
              const cx = lx + lotW * 0.5;
              const sub = getPlotSub(cx, cz);

              if (wantOpen && !(isLast && bxIdx < subBandsX.length - 1)) {
                if (enableDynamicLod) {
                  sub.items.push({
                    kind: openKind,
                    cx,
                    cz,
                    yaw: baseYaw,
                    lotW,
                    lotD,
                    baseZ: laneZ,
                    seed: _outerSignSeq++,
                  });
                }
                sub.proxies.push({
                  kind: openKind,
                  cx,
                  cz,
                  lotW,
                  lotD,
                  w: lotW,
                  d: lotD,
                  h: 2.0,
                  yaw: baseYaw,
                });
                lastWasSpecial = true;
                lx += lotW + 0.35;
                lotIdx += 1;
                continue;
              }

              const facesNsStreet = (isFirst && bxIdx > 0) || (isLast && bxIdx < subBandsX.length - 1);
              if (facesCenterEw || facesNsStreet) {
                let yaw = baseYaw;
                let bw = lotW;
                let bd = lotD;
                const shopSides = { front: true };
                if (facesCenterEw) {
                  if (facesNsStreet) {
                    const isWestFace = isFirst && bxIdx > 0;
                    if (bzIdx === 0) shopSides[isWestFace ? 'left' : 'right'] = true;
                    else shopSides[isWestFace ? 'right' : 'left'] = true;
                  }
                } else {
                  yaw = (isFirst && bxIdx > 0) ? -Math.PI * 0.5 : Math.PI * 0.5;
                  bw = lotD;
                  bd = lotW;
                }
                const spec = pickOuterCommercialSpec(rnd, bw, bd, facesCenterEw && facesNsStreet);
                const signSeed = _outerSignSeq++;
                if (enableDynamicLod) {
                  sub.items.push({
                    kind: spec.kind,
                    cx,
                    cz,
                    yaw,
                    lotW: bw,
                    lotD: bd,
                    baseZ: laneZ,
                    storeys: spec.storeys,
                    twoStorey: spec.twoStorey,
                    yokocho: spec.yokocho,
                    seed: signSeed,
                    shopSides,
                  });
                }
                sub.proxies.push({
                  cx,
                  cz,
                  lotW: bw,
                  lotD: bd,
                  w: Math.max(5.8, bw - 0.55),
                  d: Math.max(5.8, bd - 0.65),
                  h: spec.h,
                  yaw,
                  isMidRise: spec.isMidRise,
                  plotIdx: pIdx,
                  winLod: 2,
                  emitPad: false,
                });
                lastWasSpecial = spec.kind === 'mansion';
              } else if (wantMansion) {
                const storeys = 4 + Math.floor(rnd() * 4);
                const yaw = baseYaw + (rnd() - 0.5) * 0.03;
                if (enableDynamicLod) {
                  sub.items.push({
                    kind: 'mansion',
                    cx,
                    cz,
                    yaw,
                    lotW,
                    lotD,
                    baseZ: laneZ,
                    storeys,
                    seed: _outerSignSeq++,
                  });
                }
                sub.proxies.push({
                  cx,
                  cz,
                  lotW,
                  lotD,
                  w: Math.max(8.0, lotW - 0.8),
                  d: Math.max(7.0, lotD - 0.9),
                  h: 3.55 + Math.max(3, storeys - 1) * 2.88 - 0.55,
                  yaw,
                  isMidRise: true,
                  plotIdx: pIdx,
                  winLod: 2,
                  emitPad: false,
                });
                lastWasSpecial = true;
              } else {
                const is3F = rnd() < 0.18;
                const h = is3F ? (7.9 + rnd() * 0.5) : (5.5 + rnd() * 0.5);
                const targetH = is3F ? 9.5 : 7.3;
                const yaw = baseYaw + (rnd() - 0.5) * 0.04;
                if (enableDynamicLod) {
                  sub.items.push({ kind: 'ikkodate', cx, cz, yaw, lotW, lotD, baseZ: laneZ, targetH });
                }
                sub.proxies.push({
                  cx,
                  cz,
                  lotW,
                  lotD,
                  w: Math.max(5.5, lotW - 1.35),
                  d: Math.max(5.5, lotD - 1.65),
                  h,
                  yaw,
                  isMidRise: false,
                  plotIdx: pIdx,
                  winLod: 2,
                  emitPad: false,
                });
                lastWasSpecial = false;
              }
              lx += lotW + 0.35;
              lotIdx += 1;
            }
          }
        }
      }
    }

    // Streetlamps along internal cross-roads (glow dots in proxy, real 3D poles in detailed chunk)
    let plotEwLampIdx = 0;
    for (let lx = xW + 24; lx <= xE - 24; lx += 24) {
      if (Math.abs(lx - (plot.x - nsOff)) < 6.5 || Math.abs(lx - (plot.x + nsOff)) < 6.5) continue;
      const sideZ = (plotEwLampIdx++ % 2 === 0) ? 1 : -1;
      const lz = plot.z + sideZ * 4.85;
      const sub = getPlotSub(lx, lz);
      sub.proxies.push({ kind: 'lamp', x: lx, y: 5.34, z: lz, sx: 0.50, sy: 0.22, sz: 0.50 });
      if (enableDynamicLod) {
        sub.items.push({ kind: 'lamp', x: lx, y: 0.14, z: lz, yaw: 0, armX: 0, armZ: -sideZ * 0.92 });
      }
    }
    for (const s of [-1, 1]) {
      const rx = plot.x + s * nsOff;
      let plotNsLampIdx = 0;
      for (let lz = plot.z - 54; lz <= plot.z + 54; lz += 24) {
        if (Math.abs(lz - plot.z) < 6.5) continue;
        const sideX = (plotNsLampIdx++ % 2 === 0) ? 1 : -1;
        const lx = rx + sideX * 4.35;
        const sub = getPlotSub(lx, lz);
        sub.proxies.push({ kind: 'lamp', x: lx, y: 5.34, z: lz, sx: 0.50, sy: 0.22, sz: 0.50 });
        if (enableDynamicLod) {
          sub.items.push({ kind: 'lamp', x: lx, y: 0.14, z: lz, yaw: 0, armX: -sideX * 0.92, armZ: 0 });
        }
      }
    }

    const baseGroup = assembleGroup(`plot_base_${pIdx}`, baseRec, { receiveShadow: true });
    plotGroup.add(baseGroup);
    registerDynamicSector(`plot_proxy_${pIdx}`, plotGroup, [...plotSubMap.values()], { receiveShadow: true, plotIdx: pIdx });
    parentGroup.add(plotGroup);
    plotFillers.set(pIdx, plotGroup);
  }

  // B. 48+ km² Metropolitan Urban Basin (`bikenyc`-style Ultra-Lean Spatial Tile + Branchless Shader Architecture):
  // - Full 8.36 km x 7.40 km (~48.34 km²) connected arterial road grid partitioned into 8 frustum-culled sectors
  //   with single-quad flat-basin road spans (~15x fewer road triangles).
  // - Ring 1 (`d <= 920 m`): Dynamic 384m/96m LOD sectors (`dynamicLodSectors`) for walk/fly lazy 3D detail upgrade,
  //   using 1 flat 4-vertex ground apron quad per block instead of per-house 20-vertex pad boxes.
  // - Ring 2 (`920 m .. 4300 m`): 6x6 localized spatial tiles (`far_tile_gx_gz`, `frustumCulled = true`,
  //   `skipAnimeGBuf = true`), unifying amalgamated street-row blocks (subdivided every 11.6 m in `far-city-shader.js`)
  //   and 11 TOD/arterial stepped skyline hubs (`駅前副都心`, up to 108 m) with roof colors baked onto `+Y` top faces
  //   (zero separate Far-Shell roof meshes, ~8x fewer total sprawl vertices/triangles!).
  const STEP_NEAR = 120;
  const STEP_FAR = 160;
  const METRO_RX = 4180;
  const METRO_RZ = 3700;
  const METRO_CENTER_Z = -380;
  const DYNAMIC_RING_RADIUS = 920;

  const coreNsXs = [...(roadsCfg?.nsAvenueXs ?? [-600, -460, -182, 182, 460, 600])].sort((a, b) => a - b);
  const coreEwZs = [...(roadsCfg?.northEwZs ?? [-714, -538, -452, -362, -198, -122]), ...(roadsCfg?.ewCrossZs ?? [144, 232, 324, 436, 526, 594])].sort((a, b) => a - b);
  const coreNsSet = new Set(coreNsXs);
  const coreEwSet = new Set(coreEwZs);
  const coreXMin = coreNsXs[0] ?? -600;
  const coreXMax = coreNsXs[coreNsXs.length - 1] ?? 600;
  const coreZMin = coreEwZs[0] ?? -714;
  const coreZMax = coreEwZs[coreEwZs.length - 1] ?? 594;

  const dedupeSorted = (arr, minGap = 28) => {
    const s = [...arr].sort((a, b) => a - b);
    const out = [];
    for (const v of s) {
      if (!out.length || v - out[out.length - 1] >= minGap) out.push(v);
    }
    return out;
  };

  const rawXs = [...coreNsXs, -321, 0, 321];
  for (let x = coreXMin - STEP_NEAR; x >= -4360; ) {
    rawXs.push(x);
    x -= Math.abs(x) < 2160 ? STEP_NEAR : STEP_FAR;
  }
  for (let x = coreXMax + STEP_NEAR; x <= 4360; ) {
    rawXs.push(x);
    x += Math.abs(x) < 2160 ? STEP_NEAR : STEP_FAR;
  }
  const allXs = dedupeSorted(rawXs, 36);

  const rawZs = [...coreEwZs, -626, -280, 22];
  for (let z = coreZMin - STEP_NEAR; z >= -4380; ) {
    rawZs.push(z);
    z -= Math.abs(z - METRO_CENTER_Z) < 2040 ? STEP_NEAR : STEP_FAR;
  }
  for (let z = coreZMax + STEP_NEAR; z <= 3540; ) {
    rawZs.push(z);
    z += Math.abs(z - METRO_CENTER_Z) < 2040 ? STEP_NEAR : STEP_FAR;
  }
  const allZs = dedupeSorted(rawZs, 36);

  const coreIxMin = allXs.indexOf(coreXMin);
  const coreIxMax = allXs.indexOf(coreXMax);
  const coreIzMin = allZs.indexOf(coreZMin);
  const coreIzMax = allZs.indexOf(coreZMax);

  const EASE_SPAN = 180;
  const smoothDecay = (d) => {
    if (d <= 0) return 1.0;
    if (d >= EASE_SPAN) return 0.0;
    const t = d / EASE_SPAN;
    return 1.0 - t * t * (3 - 2 * t);
  };

  // Organic rural/suburban meandering domain warp for outer roads:
  // Zero displacement & zero slope at the core perimeter (distOut === 0), smoothly ramping over 340 m
  // into gentle multi-frequency curves (max lateral sway ~40 m over 420..1,100 m wavelengths; strictly bijective).
  const ruralRoadWarp = (x, z) => {
    const distOutX = x < coreXMin ? (coreXMin - x) : (x > coreXMax ? (x - coreXMax) : 0);
    const distOutZ = z < coreZMin ? (coreZMin - z) : (z > coreZMax ? (z - coreZMax) : 0);
    const distOut = Math.hypot(distOutX, distOutZ);
    if (distOut <= 1e-4) return [0, 0];
    const s = Math.min(1.0, distOut / 340.0);
    const fade = s * s * (3 - 2 * s);
    const dx = fade * (
      24.0 * Math.sin(z * 0.0041 + x * 0.0011 + 0.6) +
      13.5 * Math.cos(z * 0.0079 - x * 0.0023 + 1.9) +
       6.5 * Math.sin(z * 0.0125 + 0.4)
    );
    const dz = fade * (
      24.0 * Math.sin(x * 0.0038 - z * 0.0012 + 1.4) +
      13.5 * Math.cos(x * 0.0074 + z * 0.0021 - 0.8) +
       6.5 * Math.sin(x * 0.0118 + 2.1)
    );
    return [dx, dz];
  };

  const nodeCoords = Array.from({ length: allXs.length }, () => new Array(allZs.length));
  for (let ix = 0; ix < allXs.length; ix++) {
    const xb = allXs[ix];
    for (let iz = 0; iz < allZs.length; iz++) {
      const zb = allZs[iz];
      let px = xb;
      let pz = zb;

      if (ix >= coreIxMin && ix <= coreIxMax) {
        if (ix === coreIxMin || ix === coreIxMax) {
          const zClamped = Math.max(coreZMin, Math.min(coreZMax, zb));
          const xEdge = secondaryAvenueX(xb, zClamped);
          const distOutsideZ = zb < coreZMin ? (coreZMin - zb) : (zb > coreZMax ? (zb - coreZMax) : 0);
          px = xb + (xEdge - xb) * smoothDecay(distOutsideZ);
        } else if (coreNsSet.has(xb)) {
          if (zb <= coreZMin) {
            const xEdge = secondaryAvenueX(xb, coreZMin);
            px = xb + (xEdge - xb) * smoothDecay(coreZMin - zb);
          } else if (zb >= coreZMax) {
            const xEdge = secondaryAvenueX(xb, coreZMax);
            px = xb + (xEdge - xb) * smoothDecay(zb - coreZMax);
          }
        } else if (xb === 0 && zb >= coreZMax) {
          const xEdge = promenadeCenterX(Math.min(596, coreZMax));
          px = xb + (xEdge - xb) * smoothDecay(zb - coreZMax);
        }
      } else {
        const distOutsideX = xb < coreXMin ? (coreXMin - xb) : (xb - coreXMax);
        if (distOutsideX < EASE_SPAN && zb >= coreZMin && zb <= coreZMax) {
          const perimX = xb < coreXMin ? coreXMin : coreXMax;
          const xShift = secondaryAvenueX(perimX, zb) - perimX;
          px = xb + xShift * smoothDecay(distOutsideX) * 0.55;
        }
      }

      if (iz >= coreIzMin && iz <= coreIzMax) {
        if (iz === coreIzMin || iz === coreIzMax) {
          const xClamped = Math.max(coreXMin, Math.min(coreXMax, px));
          const zEdge = ewAvenueZ(zb, xClamped);
          const distOutsideX = xb < coreXMin ? (coreXMin - xb) : (xb > coreXMax ? (xb - coreXMax) : 0);
          pz = zb + (zEdge - zb) * smoothDecay(distOutsideX);
        } else if (coreEwSet.has(zb)) {
          if (xb <= coreXMin) {
            const xEdge = secondaryAvenueX(coreXMin, zb);
            const zEdge = ewAvenueZ(zb, xEdge);
            pz = zb + (zEdge - zb) * smoothDecay(coreXMin - xb);
          } else if (xb >= coreXMax) {
            const xEdge = secondaryAvenueX(coreXMax, zb);
            const zEdge = ewAvenueZ(zb, xEdge);
            pz = zb + (zEdge - zb) * smoothDecay(xb - coreXMax);
          }
        }
      } else {
        const distOutsideZ = zb < coreZMin ? (coreZMin - zb) : (zb - coreZMax);
        if (distOutsideZ < EASE_SPAN && xb >= coreXMin && xb <= coreXMax) {
          const perimZ = zb < coreZMin ? coreZMin : coreZMax;
          const zShift = ewAvenueZ(perimZ, Math.max(coreXMin, Math.min(coreXMax, px))) - perimZ;
          pz = zb + zShift * smoothDecay(distOutsideZ) * 0.55;
        }
      }

      const [wdx, wdz] = ruralRoadWarp(xb, zb);
      nodeCoords[ix][iz] = [px + wdx, pz + wdz];
    }
  }

  const nCellsX = allXs.length - 1;
  const nCellsZ = allZs.length - 1;
  const cellActive = Array.from({ length: nCellsX }, () => new Uint8Array(nCellsZ));
  const cellDist = Array.from({ length: nCellsX }, () => new Float32Array(nCellsZ));
  const isCoreCell = (ix, iz) => (
    ix >= coreIxMin && ix < coreIxMax && iz >= coreIzMin && iz < coreIzMax
  );

  let activeOuterAreaM2 = 0;
  const coreAreaM2 = Math.max(0, (coreXMax - coreXMin) * (coreZMax - coreZMin));

  for (let ix = 0; ix < nCellsX; ix++) {
    for (let iz = 0; iz < nCellsZ; iz++) {
      if (isCoreCell(ix, iz)) continue;
      const p00 = nodeCoords[ix][iz];
      const p10 = nodeCoords[ix + 1][iz];
      const p11 = nodeCoords[ix + 1][iz + 1];
      const p01 = nodeCoords[ix][iz + 1];
      const cx = (p00[0] + p10[0] + p11[0] + p01[0]) * 0.25;
      const cz = (p00[1] + p10[1] + p11[1] + p01[1]) * 0.25;
      const ang = Math.atan2(cz - METRO_CENTER_Z, cx);
      const wave = 1.0 + 0.052 * Math.sin(ang * 3.0 + 0.7) + 0.032 * Math.cos(ang * 5.0 - 0.4);
      const dNorm = Math.hypot(cx / (METRO_RX * wave), (cz - METRO_CENTER_Z) / (METRO_RZ * wave));
      cellDist[ix][iz] = dNorm;
      if (dNorm <= 1.0) {
        cellActive[ix][iz] = 1;
        const quadArea = 0.5 * Math.abs(
          (p00[0] * p10[1] - p10[0] * p00[1]) +
          (p10[0] * p11[1] - p11[0] * p10[1]) +
          (p11[0] * p01[1] - p01[0] * p11[1]) +
          (p01[0] * p00[1] - p00[0] * p01[1]),
        );
        activeOuterAreaM2 += quadArea;
      }
    }
  }

  // 1. Connected curved rural/suburban road network across the 48.34 km² basin
  const isCoreInteriorH = (ix, iz) => (
    ix >= coreIxMin && ix < coreIxMax && iz >= coreIzMin && iz <= coreIzMax
  );
  const isCoreInteriorV = (ix, iz) => (
    ix >= coreIxMin && ix <= coreIxMax && iz >= coreIzMin && iz < coreIzMax
  );
  const isMajorEwLine = (zVal, iz) => (
    coreEwSet.has(zVal) || Math.abs(zVal - 22) < 1 || Math.abs(zVal + 280) < 1 || (iz % 4 === 0)
  );
  const isMajorNsLine = (xVal, ix) => (
    coreNsSet.has(xVal) || xVal === 0 || (ix % 4 === 0)
  );

  // Smooth Catmull-Rom point evaluator & polyline sampler through consecutive warped road nodes
  const evalCatmullRomPt = (pPrev, p0, p1, pNext, t) => {
    const t2 = t * t;
    const t3 = t2 * t;
    return [
      0.5 * (
        (2 * p0[0]) +
        (-pPrev[0] + p1[0]) * t +
        (2 * pPrev[0] - 5 * p0[0] + 4 * p1[0] - pNext[0]) * t2 +
        (-pPrev[0] + 3 * p0[0] - 3 * p1[0] + pNext[0]) * t3
      ),
      0.5 * (
        (2 * p0[1]) +
        (-pPrev[1] + p1[1]) * t +
        (2 * pPrev[1] - 5 * p0[1] + 4 * p1[1] - pNext[1]) * t2 +
        (-pPrev[1] + 3 * p0[1] - 3 * p1[1] + pNext[1]) * t3
      ),
    ];
  };

  // Exact curved edge evaluators matching 100% of emitted E-W and N-S arterial road polylines
  const evalHEdge = (ix, iz, t) => {
    const a = nodeCoords[ix][iz];
    const b = nodeCoords[ix + 1][iz];
    if ((ix === coreIxMin - 1 || ix === coreIxMax) && iz >= coreIzMin && iz <= coreIzMax) {
      const s = t * t * (3 - 2 * t);
      return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * s];
    }
    const pPrev = ix > 0 ? nodeCoords[ix - 1][iz] : [2 * a[0] - b[0], 2 * a[1] - b[1]];
    const pNext = ix + 2 < allXs.length ? nodeCoords[ix + 2][iz] : [2 * b[0] - a[0], 2 * b[1] - a[1]];
    return evalCatmullRomPt(pPrev, a, b, pNext, t);
  };

  const evalVEdge = (ix, iz, t) => {
    const a = nodeCoords[ix][iz];
    const b = nodeCoords[ix][iz + 1];
    if ((iz === coreIzMin - 1 || iz === coreIzMax) && ix >= coreIxMin && ix <= coreIxMax) {
      const s = t * t * (3 - 2 * t);
      return [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * t];
    }
    const pPrev = iz > 0 ? nodeCoords[ix][iz - 1] : [2 * a[0] - b[0], 2 * a[1] - b[1]];
    const pNext = iz + 2 < allZs.length ? nodeCoords[ix][iz + 2] : [2 * b[0] - a[0], 2 * b[1] - a[1]];
    return evalCatmullRomPt(pPrev, a, b, pNext, t);
  };

  // Spatial index of all outer curved arterial road segments so buildings & viaduct piers maintain 100% road clearance
  const arterialSegGrid = new Map();
  const registerArterialPolyline = (pts, roadW) => {
    const halfW = roadW * 0.5;
    const reach = halfW + 22.0;
    for (let k = 0; k + 1 < pts.length; k++) {
      const x0 = pts[k][0];
      const z0 = pts[k][1];
      const x1 = pts[k + 1][0];
      const z1 = pts[k + 1][1];
      const seg = { x0, z0, x1, z1, halfW };
      const gx0 = Math.floor((Math.min(x0, x1) - reach) / 80);
      const gx1 = Math.floor((Math.max(x0, x1) + reach) / 80);
      const gz0 = Math.floor((Math.min(z0, z1) - reach) / 80);
      const gz1 = Math.floor((Math.max(z0, z1) + reach) / 80);
      for (let gx = gx0; gx <= gx1; gx++) {
        for (let gz = gz0; gz <= gz1; gz++) {
          const key = `${gx},${gz}`;
          let arr = arterialSegGrid.get(key);
          if (!arr) {
            arr = [];
            arterialSegGrid.set(key, arr);
          }
          arr.push(seg);
        }
      }
    }
  };
  const distToRoadSeg = (px, pz, seg) => {
    const dx = seg.x1 - seg.x0;
    const dz = seg.z1 - seg.z0;
    const l2 = dx * dx + dz * dz;
    const t = l2 > 1e-4 ? Math.max(0, Math.min(1, ((px - seg.x0) * dx + (pz - seg.z0) * dz) / l2)) : 0;
    return Math.hypot(px - (seg.x0 + t * dx), pz - (seg.z0 + t * dz));
  };
  const hitsArterialRoad = (cx, cz, bw, bd, yaw, extraPad = 0.6) => {
    const near = arterialSegGrid.get(`${Math.floor(cx / 80)},${Math.floor(cz / 80)}`);
    if (!near) return false;
    const cos = Math.cos(yaw);
    const sin = Math.sin(yaw);
    const hw = bw * 0.5;
    const hd = bd * 0.5;
    const pts = [
      [cx, cz],
      [cx - hw * cos - hd * sin, cz + hw * sin - hd * cos],
      [cx + hw * cos - hd * sin, cz - hw * sin - hd * cos],
      [cx + hw * cos + hd * sin, cz - hw * sin + hd * cos],
      [cx - hw * cos + hd * sin, cz + hw * sin + hd * cos],
      [cx - hw * cos, cz + hw * sin],
      [cx + hw * cos, cz - hw * sin],
    ];
    for (let pi = 0; pi < pts.length; pi++) {
      const px = pts[pi][0];
      const pz = pts[pi][1];
      for (let si = 0; si < near.length; si++) {
        const seg = near[si];
        if (distToRoadSeg(px, pz, seg) < seg.halfW + extraPad) return true;
      }
    }
    return false;
  };

  for (let iz = 0; iz < allZs.length; iz++) {
    const roadW = isMajorEwLine(allZs[iz], iz) ? 12.6 : 10.4;
    for (let ix = 0; ix < nCellsX; ix++) {
      if (isCoreInteriorH(ix, iz)) continue;
      const hasS = iz < nCellsZ && cellActive[ix][iz] === 1;
      const hasN = iz > 0 && cellActive[ix][iz - 1] === 1;
      if (!hasS && !hasN) continue;
      const segs = ((ix === coreIxMin - 1 || ix === coreIxMax) && iz >= coreIzMin && iz <= coreIzMax) ? 6 : 4;
      const pts = [];
      for (let k = 0; k <= segs; k++) pts.push(evalHEdge(ix, iz, k / segs));
      pushRoadPolyline(pts, roadW, 0.24);
      registerArterialPolyline(pts, roadW);
    }
  }

  for (let ix = 0; ix < allXs.length; ix++) {
    const roadW = isMajorNsLine(allXs[ix], ix) ? 12.6 : 10.4;
    for (let iz = 0; iz < nCellsZ; iz++) {
      if (isCoreInteriorV(ix, iz)) continue;
      const hasE = ix < nCellsX && cellActive[ix][iz] === 1;
      const hasW = ix > 0 && cellActive[ix - 1][iz] === 1;
      if (!hasE && !hasW) continue;
      const segs = ((iz === coreIzMin - 1 || iz === coreIzMax) && ix >= coreIxMin && ix <= coreIxMax) ? 6 : 4;
      const pts = [];
      for (let k = 0; k <= segs; k++) pts.push(evalVEdge(ix, iz, k / segs));
      pushRoadPolyline(pts, roadW, 0.215);
      registerArterialPolyline(pts, roadW);
    }
  }

  const activeTrams = (Array.isArray(pcgLayers) ? pcgLayers : []).filter(
    (layer) => layer && layer.kind === 'tram' && layer.enabled !== false && layer.anchor !== 'spline',
  );
  const railCorridors = activeTrams.map((layer) => {
    const isElevated = layer.mode !== 'ground_tram' && (layer.deckHeight ?? 8.2) >= 4.2;
    const isFull4 = layer.trackLayout === 'full_4track';
    const outerAbs = isFull4 ? 6.10 : 2.05;
    return {
      layer,
      z: layer.alongZ ?? 124,
      fromX: Math.min(layer.fromX ?? -604, layer.toX ?? 604),
      toX: Math.max(layer.fromX ?? -604, layer.toX ?? 604),
      deckH: isElevated ? (layer.deckHeight ?? 8.2) : 0.14,
      isElevated,
      isFull4,
      outerAbs,
      halfClear: outerAbs + 5.8,
    };
  });

  // C2-continuous large-radius S-curve railway centerline outside the core station box:
  // Gentle northward basin bias (-85 m) keeps the S-curve clear of the steep southern mountain ridge
  // while sweeping ~560 m peak-to-peak (S_AMP = 280 m, λ = 4,600 m, R_min ~ 1,910 m) with 0 offset/slope at fromX/toX!
  const RAIL_S_AMP = 280.0;
  const RAIL_S_NORTH_BIAS = -85.0;
  const RAIL_S_WAVELEN = 4600.0;
  const RAIL_S_K = (2 * Math.PI) / RAIL_S_WAVELEN;
  const RAIL_S_RAMP = 560.0;
  const evalRailCurve = (rc, x) => {
    if (x >= rc.fromX && x <= rc.toX) {
      return { z: rc.z, dzdx: 0, yaw: 0 };
    }
    const isEast = x > rc.toX;
    const u = isEast ? (x - rc.toX) : (rc.fromX - x);
    const s = Math.min(1.0, u / RAIL_S_RAMP);
    const ramp = s * s * s * (s * (s * 6 - 15) + 10);
    const dramp = s < 1.0 ? (30 * s * s * (s - 1) * (s - 1)) / RAIL_S_RAMP : 0.0;
    const wave = Math.sin(RAIL_S_K * u);
    const dwave = RAIL_S_K * Math.cos(RAIL_S_K * u);
    const sign = isEast ? 1.0 : -1.0;
    const z = rc.z + RAIL_S_NORTH_BIAS * ramp + sign * RAIL_S_AMP * ramp * wave;
    const dzdx = (isEast ? 1.0 : -1.0) * RAIL_S_NORTH_BIAS * dramp + RAIL_S_AMP * (dramp * wave + ramp * dwave);
    return { z, dzdx, yaw: -Math.atan(dzdx) };
  };

  // Smooth continuous 5-tap vertical railway grade (eliminates staircase steps across foothill terrain undulations)
  const evalRailDeckY = (rc, x) => {
    if (x >= rc.fromX && x <= rc.toX) {
      return terrainHeightAt(x, rc.z) + rc.deckH;
    }
    const isEast = x > rc.toX;
    const joinX = isEast ? rc.toX : rc.fromX;
    const joinY = terrainHeightAt(joinX, rc.z) + rc.deckH;
    const u = Math.abs(x - joinX);
    const blend = Math.min(1.0, u / 260.0);
    const smoothT = blend * blend * (3 - 2 * blend);
    let sumG = 0;
    const taps = [-160, -80, 0, 80, 160];
    const wts = [0.12, 0.24, 0.28, 0.24, 0.12];
    for (let k = 0; k < 5; k++) {
      const sx = isEast ? Math.max(joinX, x + taps[k]) : Math.min(joinX, x + taps[k]);
      const sz = evalRailCurve(rc, sx).z;
      sumG += terrainHeightAt(sx, sz) * wts[k];
    }
    const localMinClear = terrainHeightAt(x, evalRailCurve(rc, x).z) + (rc.isElevated ? Math.max(5.8, rc.deckH - 1.6) : rc.deckH);
    const targetY = Math.max(localMinClear, sumG + rc.deckH);
    return joinY + (targetY - joinY) * smoothT;
  };

  const hitsRailCorridor = (x, z, halfDepth = 0) => {
    for (let i = 0; i < railCorridors.length; i++) {
      const rc = railCorridors[i];
      const curve = evalRailCurve(rc, x);
      const secantPad = Math.hypot(1, curve.dzdx);
      if (Math.abs(z - curve.z) < (halfDepth + rc.halfClear + 2.6) * secantPad) return true;
    }
    return false;
  };

  // 11 Transit-Oriented & Arterial Sub-Center Skyline Hubs (`駅前副都心`) aligned with the S-curve railway
  const railZAt = (x) => (railCorridors[0] ? evalRailCurve(railCorridors[0], x).z : 124);
  const SUB_CENTERS = [
    { x: -190, z: -2060, r: 540, peakH: 108 }, // North Central Basin CBD (behind The Stack!)
    { x: 360, z: -2480, r: 460, peakH: 90 },   // North-East CBD Twin Cluster
    { x: -1740, z: railZAt(-1740), r: 480, peakH: 96 }, // West Rail Terminal (`西副都心駅`)
    { x: 1740, z: railZAt(1740), r: 480, peakH: 92 },   // East Rail Terminal (`東副都心駅`)
    { x: -1640, z: -1620, r: 420, peakH: 80 }, // NW Arterial Hub
    { x: 1640, z: -1560, r: 420, peakH: 84 },  // NE Arterial Hub
    { x: -3120, z: railZAt(-3120), r: 420, peakH: 76 }, // Outer West Rail Terminal (`外苑西駅`)
    { x: 3120, z: railZAt(3120), r: 420, peakH: 74 },   // Outer East Rail Terminal (`外苑東駅`)
    { x: -150, z: -3420, r: 430, peakH: 74 },  // Far North Horizon Hub
    { x: -1340, z: 1380, r: 380, peakH: 60 },  // SW Foothill Hub
    { x: 1360, z: 1340, r: 380, peakH: 64 },   // SE Foothill Hub
  ];

  const evalSubCenter = (wx, wz) => {
    let bestW = 0;
    let bestPeak = 24;
    for (let i = 0; i < SUB_CENTERS.length; i++) {
      const sc = SUB_CENTERS[i];
      const d = Math.hypot(wx - sc.x, wz - sc.z);
      if (d < sc.r) {
        const u = 1.0 - d / sc.r;
        const w = u * u * (3.0 - 2.0 * u);
        if (w * sc.peakH > bestW * bestPeak) {
          bestW = w;
          bestPeak = sc.peakH;
        }
      }
    }
    return { weight: bestW, peakH: bestPeak };
  };

  const towerPalette = [
    new THREE.Color(0xd8dfe6),
    new THREE.Color(0xc3ccd6),
    new THREE.Color(0xe8e4dc),
    new THREE.Color(0x9aa4b0),
    new THREE.Color(0x525c68),
    new THREE.Color(0xd4c8b8),
    new THREE.Color(0x394452),
  ];

  // 10x10 localized spatial Far-Shell tiles (~890 m x 810 m each) with on-demand universal 3D detail LOD!
  const TILE_GRID = 10;
  const farTiles = Array.from({ length: TILE_GRID * TILE_GRID }, () => makeRecords());
  const farTileParcels = Array.from({ length: TILE_GRID * TILE_GRID }, () => []);
  const farTileBoxes = Array.from({ length: TILE_GRID * TILE_GRID }, () => new THREE.Box3());
  // Conformal terrain-snapped block ground apron mesh buffers (zero overlap onto curved roads!)
  const conformalPadPos = [];
  const conformalPadIdx = [];
  let nearDynamicBuildingCount = 0;
  let farShellParcelCount = 0;
  let virtualBuildingEquivalent = 0;
  let landmarkTowerCount = 0;
  let outerLampSpotSeq = 0;

  const maybePushOuterLampSpot = (lx, gy, lz) => {
    if (!lampSpots) return;
    outerLampSpotSeq += 1;
    // Register every 2nd outer streetlamp into dynamic PointLight pool (~2,400 total spots across 48 km², <0.05 ms scan!)
    if ((outerLampSpotSeq & 1) === 0) {
      lampSpots.push({ x: lx, y: gy + 5.2, z: lz, groundY: gy + 0.22, radius: 19 });
    }
  };

  const farTileIdxFor = (wx, wz) => {
    const gx = Math.max(0, Math.min(TILE_GRID - 1, Math.floor(((wx + 4450) / 8900) * TILE_GRID)));
    const gz = Math.max(0, Math.min(TILE_GRID - 1, Math.floor(((wz + 4450) / 8100) * TILE_GRID)));
    return gz * TILE_GRID + gx;
  };

  // Lean 2-to-3-box multi-part stepped skyscraper with exact 1:1 SSOT descriptor (including per-tier wall color & per-tile beacon)!
  const pushSteppedSkylineTower = (tileRec, tileParcels, cx, cz, lotW, lotD, targetH, rotY, rGen) => {
    const baseY = terrainHeightAt(cx, cz);
    const skirt = baseY > 0.25 ? 2.8 : 0.4;
    const seedFrac = 0.002 + rGen() * 0.995;
    const mainStyle = (rGen() < 0.30 ? 2 : 3) + seedFrac;
    const podCol = bodyPalette[Math.floor(rGen() * 6)];
    const shaftCol = towerPalette[Math.floor(rGen() * towerPalette.length)];
    const roofCol = roofPalette[1];
    const cos = Math.cos(rotY);
    const sin = Math.sin(rotY);
    const proxyBodies = [];
    const tiers = [];

    const podW = Math.max(14.0, lotW - 1.2);
    const podD = Math.max(12.0, lotD - 1.2);
    const podH = Math.min(targetH * 0.32, 11.0 + rGen() * 4.5);
    const podBody = {
      x: cx, y: baseY + (podH - skirt) * 0.5, z: cz,
      sx: podW, sy: podH + skirt, sz: podD, ry: rotY,
      color: podCol, roofColor: roofPalette[3],
      v0: -skirt, v1: podH, bldgH: podH, facadeStyle: 4 + seedFrac,
    };
    tileRec.bodies.push(podBody);
    proxyBodies.push(podBody);
    tiers.push({ x: cx, z: cz, w: podW, d: podD, y0: 0, y1: podH, color: podCol });

    const shaftW = Math.max(11.0, podW * (0.70 + rGen() * 0.14));
    const shaftD = Math.max(10.0, podD * (0.70 + rGen() * 0.14));
    const offL = (rGen() - 0.5) * (podW - shaftW) * 0.42;
    const sx1 = cx + offL * cos;
    const sz1 = cz - offL * sin;
    const hasUpperStep = targetH >= 54.0 && rGen() < 0.68;
    const midTop = hasUpperStep ? targetH * 0.68 : targetH;
    const midSpan = midTop - podH;
    if (midSpan > 3.5) {
      const shaftBody = {
        x: sx1, y: baseY + podH + midSpan * 0.5, z: sz1,
        sx: shaftW, sy: midSpan, sz: shaftD, ry: rotY,
        color: shaftCol, roofColor: roofCol,
        v0: podH, v1: midTop, bldgH: targetH, facadeStyle: mainStyle,
      };
      tileRec.bodies.push(shaftBody);
      proxyBodies.push(shaftBody);
      tiers.push({ x: sx1, z: sz1, w: shaftW, d: shaftD, y0: podH, y1: midTop, color: shaftCol });
    }

    let topW = shaftW;
    let topD = shaftD;
    let topX = sx1;
    let topZ = sz1;
    if (hasUpperStep && targetH - midTop > 4.0) {
      topW = Math.max(8.5, shaftW * 0.74);
      topD = Math.max(8.0, shaftD * 0.74);
      const stepOff = (rGen() < 0.5 ? -1 : 1) * (shaftW - topW) * 0.26;
      topX = sx1 + stepOff * cos;
      topZ = sz1 - stepOff * sin;
      const upSpan = targetH - midTop;
      const upBody = {
        x: topX, y: baseY + midTop + upSpan * 0.5, z: topZ,
        sx: topW, sy: upSpan, sz: topD, ry: rotY,
        color: shaftCol, roofColor: roofCol,
        v0: midTop, v1: targetH, bldgH: targetH, facadeStyle: mainStyle,
      };
      tileRec.bodies.push(upBody);
      proxyBodies.push(upBody);
      tiers.push({ x: topX, z: topZ, w: topW, d: topD, y0: midTop, y1: targetH, color: shaftCol });
    }

    let phH = 0;
    let beaconX = topX;
    let beaconZ = topZ;
    if (topW >= 7.5 && topD >= 7.0) {
      const topTier = tiers[tiers.length - 1];
      const topSpan = Math.max(4.0, (topTier ? (topTier.y1 - topTier.y0) : targetH));
      const phW = Math.min(topW * 0.40, 10.5);
      const phD = Math.min(topD * 0.36, 8.5);
      phH = Math.min(2.6, Math.max(1.8, topSpan * 0.11));
      const phLocX = -topW * 0.10;
      const phLocZ = -topD * 0.08;
      beaconX = topX + phLocX * cos + phLocZ * sin;
      beaconZ = topZ - phLocX * sin + phLocZ * cos;
      const phBody = {
        x: beaconX, y: baseY + targetH + phH * 0.5, z: beaconZ,
        sx: phW, sy: phH, sz: phD, ry: rotY,
        color: shaftCol, roofColor: roofCol,
        noFacade: true,
      };
      tileRec.bodies.push(phBody);
      proxyBodies.push(phBody);
    }

    let proxyBeacon = null;
    if (targetH >= 36.0) {
      proxyBeacon = {
        kind: 'lamp',
        x: beaconX,
        y: baseY + targetH + phH + 0.95,
        z: beaconZ,
        sx: 0.78,
        sy: 0.78,
        sz: 0.78,
        ry: 0,
      };
      tileRec.lamps.push(proxyBeacon);
    }

    if (tileParcels) {
      tileParcels.push({
        kind: 'skyline_tower',
        cx, cz, yaw: rotY, lotW: podW, lotD: podD, h: targetH,
        tiers, proxyBodies, proxyBeacon,
        color: shaftCol,
        seed: landmarkTowerCount + 1,
      });
    }
    landmarkTowerCount += 1;
    farShellParcelCount += 1;
    virtualBuildingEquivalent += 1;
  };

  const bilerp = (p00, p10, p11, p01, u, v) => [
    (1 - u) * (1 - v) * p00[0] + u * (1 - v) * p10[0] + u * v * p11[0] + (1 - u) * v * p01[0],
    (1 - u) * (1 - v) * p00[1] + u * (1 - v) * p10[1] + u * v * p11[1] + (1 - u) * v * p01[1],
  ];

  // Exact Coons transfinite curved block mapping: maps (u, v) in [0, 1]^2 smoothly onto the curved cell bounded by
  // evalHEdge(ix, iz, u), evalHEdge(ix, iz+1, u), evalVEdge(ix, iz, v), and evalVEdge(ix+1, iz, v)!
  const makeCellPointFn = (ix, iz, p00, p10, p11, p01) => (u, v) => {
    const nPt = evalHEdge(ix, iz, u);
    const sPt = evalHEdge(ix, iz + 1, u);
    const wPt = evalVEdge(ix, iz, v);
    const ePt = evalVEdge(ix + 1, iz, v);
    const bl = bilerp(p00, p10, p11, p01, u, v);
    return [
      (1 - v) * nPt[0] + v * sPt[0] + (1 - u) * wPt[0] + u * ePt[0] - bl[0],
      (1 - v) * nPt[1] + v * sPt[1] + (1 - u) * wPt[1] + u * ePt[1] - bl[1],
    ];
  };

  // Terrain-conforming curved block ground apron (3x3 subdivided Coons patch inset strictly clear of road curbs)
  const emitConformalBlockPad = (cellPt, spanX, spanZ) => {
    const c00 = cellPt(0, 0);
    const c10 = cellPt(1, 0);
    const c01 = cellPt(0, 1);
    const c11 = cellPt(1, 1);
    const minEdgeX = Math.max(12.0, Math.min(spanX, Math.hypot(c10[0] - c00[0], c10[1] - c00[1]), Math.hypot(c11[0] - c01[0], c11[1] - c01[1])));
    const minEdgeZ = Math.max(12.0, Math.min(spanZ, Math.hypot(c01[0] - c00[0], c01[1] - c00[1]), Math.hypot(c11[0] - c10[0], c11[1] - c10[1])));
    const u0 = Math.min(0.36, 9.6 / minEdgeX);
    const v0 = Math.min(0.36, 9.6 / minEdgeZ);
    if (1 - 2 * u0 <= 0.08 || 1 - 2 * v0 <= 0.08) return;
    const SUB = 3;
    const gridIdx = new Int32Array((SUB + 1) * (SUB + 1));
    const gridXZ = new Array((SUB + 1) * (SUB + 1));
    const gridOnRoad = new Uint8Array((SUB + 1) * (SUB + 1));
    for (let j = 0; j <= SUB; j++) {
      const v = v0 + (j / SUB) * (1 - 2 * v0);
      for (let i = 0; i <= SUB; i++) {
        const u = u0 + (i / SUB) * (1 - 2 * u0);
        const pt = cellPt(u, v);
        const k = j * (SUB + 1) + i;
        gridXZ[k] = pt;
        gridIdx[k] = -1;
        gridOnRoad[k] = hitsArterialRoad(pt[0], pt[1], 0, 0, 0, 0.25) ? 1 : 0;
      }
    }
    const ensureVert = (k) => {
      if (gridIdx[k] >= 0) return gridIdx[k];
      const pt = gridXZ[k];
      const vi = conformalPadPos.length / 3;
      conformalPadPos.push(pt[0], terrainHeightAt(pt[0], pt[1]) + 0.05, pt[1]);
      gridIdx[k] = vi;
      return vi;
    };
    for (let j = 0; j < SUB; j++) {
      for (let i = 0; i < SUB; i++) {
        const k00 = j * (SUB + 1) + i;
        const k10 = k00 + 1;
        const k01 = k00 + (SUB + 1);
        const k11 = k01 + 1;
        if (gridOnRoad[k00] || gridOnRoad[k10] || gridOnRoad[k01] || gridOnRoad[k11]) continue;
        const mx = (gridXZ[k00][0] + gridXZ[k11][0]) * 0.5;
        const mz = (gridXZ[k00][1] + gridXZ[k11][1]) * 0.5;
        if (hitsRailCorridor(mx, mz, 6.0) || hitsArterialRoad(mx, mz, 0, 0, 0, 0.25)) continue;
        const i00 = ensureVert(k00);
        const i10 = ensureVert(k10);
        const i11 = ensureVert(k11);
        const i01 = ensureVert(k01);
        conformalPadIdx.push(i00, i01, i10, i10, i01, i11);
      }
    }
  };

  // Sample local point & exact tangent angle along a curved row `v = vRow` in Coons space
  const sampleRowAt = (cellPt, u, vRow) => {
    const pt = cellPt(u, vRow);
    const du = 0.03;
    const pA = cellPt(Math.max(0, u - du), vRow);
    const pB = cellPt(Math.min(1, u + du), vRow);
    return { x: pt[0], z: pt[1], angle: Math.atan2(pB[1] - pA[1], pB[0] - pA[0]) };
  };

  // Shared detailed Japanese neighborhood generator for Ring 1 (`<= 920 m`)
  const populateDetailedCell = (cell, getSub, { emitLanes = false, countNearStats = false } = {}) => {
    const { cellPt, spanX, spanZ, padU, padV, availZ, hubInfo, cellSeed } = cell;
    const cellRnd = mulberry32(cellSeed);
    let localSeq = ((cellSeed * 2654435761) >>> 0) % 1000000;

    // Streetlamps along curved block shoulders
    const shoulderV = Math.min(0.20, 6.6 / spanZ);
    const shoulderU = Math.min(0.20, 6.6 / spanX);
    const cornerU = Math.min(0.24, 10.5 / spanX);
    const cornerV = Math.min(0.24, 10.5 / spanZ);
    for (const [edgeV, armZ] of [[shoulderV, -0.92], [1 - shoulderV, 0.92]]) {
      for (let li = 0; li < 2; li++) {
        const t = cornerU + ((li + 0.5) / 2) * (1 - 2 * cornerU);
        const sPt = sampleRowAt(cellPt, t, edgeV);
        if (hitsRailCorridor(sPt.x, sPt.z, 1.5)) continue;
        const gy = terrainHeightAt(sPt.x, sPt.z);
        const sub = getSub(sPt.x, sPt.z);
        sub.proxies.push({ kind: 'lamp', x: sPt.x, y: gy + 5.34, z: sPt.z, sx: 0.50, sy: 0.28, sz: 0.50 });
        maybePushOuterLampSpot(sPt.x, gy, sPt.z);
        if (enableDynamicLod) {
          sub.items.push({ kind: 'lamp', x: sPt.x, y: gy, z: sPt.z, yaw: -sPt.angle, armX: 0, armZ });
        }
      }
    }
    for (const [edgeU, armX] of [[shoulderU, -0.92], [1 - shoulderU, 0.92]]) {
      for (let li = 0; li < 2; li++) {
        const t = cornerV + ((li + 0.5) / 2) * (1 - 2 * cornerV);
        const lp = cellPt(edgeU, t);
        if (hitsRailCorridor(lp[0], lp[1], 1.5)) continue;
        const pA = cellPt(edgeU, Math.max(0, t - 0.04));
        const pB = cellPt(edgeU, Math.min(1, t + 0.04));
        const vYaw = Math.atan2(pB[0] - pA[0], pB[1] - pA[1]);
        const gy = terrainHeightAt(lp[0], lp[1]);
        const sub = getSub(lp[0], lp[1]);
        sub.proxies.push({ kind: 'lamp', x: lp[0], y: gy + 5.34, z: lp[1], sx: 0.50, sy: 0.28, sz: 0.50 });
        maybePushOuterLampSpot(lp[0], gy, lp[1]);
        if (enableDynamicLod) {
          sub.items.push({ kind: 'lamp', x: lp[0], y: gy, z: lp[1], yaw: vYaw, armX, armZ: 0 });
        }
      }
    }

    const strips = Math.max(1, Math.round(availZ / 28.5));
    const stripDepth = availZ / strips;
    const winLod = 2;
    const sprawlReserved = Array.from({ length: strips }, () => ({ north: [], south: [] }));
    const hubW = hubInfo ? hubInfo.weight : 0;

    if (stripDepth >= 19.5 && strips >= 2) {
      const parkD = Math.min(24.5, stripDepth - 5.4);
      if (parkD >= 17.0) {
        for (let s = 0; s < strips - 1; s++) {
          const vSeam = padV + ((s + 1) / strips) * (1 - 2 * padV);
          const sW = cellPt(padU, vSeam);
          const sE = cellPt(1.0 - padU, vSeam);
          const seamLen = Math.hypot(sE[0] - sW[0], sE[1] - sW[1]);
          if (seamLen < 58) continue;
          let cur = 18 + cellRnd() * 34;
          while (cur + 24 < seamLen - 18) {
            if (cellRnd() > 0.62) {
              cur += 42 + cellRnd() * 28;
              continue;
            }
            const parkW = Math.min(22.0 + cellRnd() * 6.0, seamLen - 18 - cur);
            const tMid = (cur + parkW * 0.5) / seamLen;
            const uMid = padU + (1 - 2 * padU) * tMid;
            const sMid = sampleRowAt(cellPt, uMid, vSeam);
            if (!hitsRailCorridor(sMid.x, sMid.z, Math.max(parkW, parkD) * 0.55) && !hitsArterialRoad(sMid.x, sMid.z, parkW, parkD, -sMid.angle)) {
              const psub = getSub(sMid.x, sMid.z);
              if (enableDynamicLod) {
                psub.items.push({
                  kind: 'park', cx: sMid.x, cz: sMid.z, yaw: -sMid.angle,
                  lotW: parkW, lotD: parkD, baseZ: sMid.z, seed: localSeq++,
                });
              }
              psub.proxies.push({
                kind: 'park', cx: sMid.x, cz: sMid.z,
                lotW: parkW, lotD: parkD, w: parkW, d: parkD, h: 12.5, yaw: -sMid.angle,
              });
              const t0 = Math.max(0, (cur - 0.7) / seamLen);
              const t1 = Math.min(1, (cur + parkW + 0.7) / seamLen);
              sprawlReserved[s].south.push({ t0, t1 });
              sprawlReserved[s + 1].north.push({ t0, t1 });
              cur += parkW + 62 + cellRnd() * 48;
              continue;
            }
            cur += 28;
          }
        }
      }
    }

    for (let s = 0; s < strips; s++) {
      const vLane = padV + ((s + 0.5) / strips) * (1 - 2 * padV);
      const hasDoubleRow = stripDepth >= 19.5;
      if (hasDoubleRow && emitLanes) {
        const lMid = cellPt(0.5, vLane);
        if (!hitsRailCorridor(lMid[0], lMid[1], 4.0)) {
          const lanePts = [];
          for (let k = 0; k <= 4; k++) lanePts.push(cellPt(k / 4, vLane));
          pushRoadPolyline(lanePts, 4.8, 0.20);
        }
      }

      const lotD = hasDoubleRow ? Math.min(12.0, (stripDepth - 5.6) * 0.5) : Math.min(12.4, stripDepth - 1.4);
      const rowSigns = hasDoubleRow ? [-1, 1] : [0];

      for (const sideSign of rowSigns) {
        const vRow = sideSign === 0 ? vLane : vLane + sideSign * ((2.65 + lotD * 0.5) / spanZ);
        if (vRow <= 0.04 || vRow >= 0.96) continue;
        const uRowPad = Math.min(0.30, Math.max(padU, (8.2 + lotD * 0.45) / spanX));
        if (1 - 2 * uRowPad <= 0.06) continue;
        const rW = cellPt(uRowPad, vRow);
        const rE = cellPt(1.0 - uRowPad, vRow);
        const rowLen = Math.hypot(rE[0] - rW[0], rE[1] - rW[1]);
        if (rowLen < 7.2) continue;

        const isNorthArterialRow = s === 0 && sideSign <= 0;
        const isSouthArterialRow = s === strips - 1 && sideSign >= 0 && !isNorthArterialRow;
        const isEwArterialRow = isNorthArterialRow || isSouthArterialRow;

        const rowRes = sideSign > 0 ? sprawlReserved[s].south : (sideSign < 0 ? sprawlReserved[s].north : []);
        let lx = 0;
        let lastWasSpecial = false;
        let lotIdx = 0;
        while (lx < rowLen - 6.4) {
          let nextResX = rowLen;
          let nextResEnd = -1;
          let jumped = false;
          for (let ri = 0; ri < rowRes.length; ri++) {
            const rx0 = rowRes[ri].t0 * rowLen;
            const rx1 = rowRes[ri].t1 * rowLen;
            if (lx >= rx0 - 0.4 && lx < rx1) {
              lx = rx1 + 0.35;
              lastWasSpecial = true;
              jumped = true;
              break;
            }
            if (rx0 > lx) {
              nextResX = rx0 - 0.35;
              nextResEnd = rx1;
              break;
            }
          }
          if (jumped) continue;
          const rem = nextResX - lx;
          if (rem < 6.4) {
            if (nextResEnd > 0) {
              lx = nextResEnd + 0.35;
              lastWasSpecial = true;
              continue;
            }
            break;
          }
          const isFirst = lotIdx === 0;
          const isEstLast = lx + 12.6 >= rowLen - 6.4;
          const mansionProb = hubW > 0.25 ? (0.14 + hubW * 0.28) : 0.022;
          const wantMansion = !isEwArterialRow && !isFirst && !isEstLast && !lastWasSpecial && rem >= 14.5 && lotD >= 8.6 && cellRnd() < mansionProb;
          const wantOpen = !isEwArterialRow && !isFirst && !isEstLast && !wantMansion && !lastWasSpecial && rem >= 9.2 && cellRnd() < 0.16;
          const openKind = cellRnd() < 0.72 ? 'parking' : 'vacant';
          const lotW = wantMansion
            ? Math.min(15.2 + cellRnd() * 2.8, rem)
            : wantOpen
              ? Math.min((openKind === 'parking' && rem >= 14.0 && cellRnd() < 0.36 ? (13.4 + cellRnd() * 3.8) : (9.4 + cellRnd() * 3.8)), rem)
              : (rem < 13.0 ? rem : Math.min(9.6 + cellRnd() * 3.0, rem));
          const isLast = lx + lotW + 0.35 >= rowLen - 6.4;
          const t = (lx + lotW * 0.5) / rowLen;
          const uCur = uRowPad + (1 - 2 * uRowPad) * t;
          const sCur = sampleRowAt(cellPt, uCur, vRow);
          const cx = sCur.x;
          const cz = sCur.z;
          const rowAngle = sCur.angle;
          const baseYaw = isNorthArterialRow
            ? (Math.PI - rowAngle)
            : isSouthArterialRow
              ? (-rowAngle)
              : ((sideSign > 0 ? Math.PI : 0) - rowAngle);

          if (!hitsRailCorridor(cx, cz, Math.max(lotW, lotD) * 0.5) && !hitsArterialRoad(cx, cz, lotW, lotD, baseYaw, 0.45)) {
            const sub = getSub(cx, cz);
            if (wantOpen && !isLast) {
              if (enableDynamicLod) {
                sub.items.push({
                  kind: openKind, cx, cz, yaw: baseYaw,
                  lotW, lotD, baseZ: cz, seed: localSeq++,
                });
              }
              sub.proxies.push({
                kind: openKind, cx, cz, lotW, lotD, w: lotW, d: lotD, h: 2.0, yaw: baseYaw,
              });
              lastWasSpecial = true;
              lx += lotW + 0.35;
              lotIdx += 1;
              continue;
            }

            const isNsArterialLot = isFirst || isLast;
            if (isEwArterialRow || isNsArterialLot) {
              let yaw = baseYaw;
              let bw = lotW;
              let bd = lotD;
              const shopSides = { front: true };
              if (isEwArterialRow) {
                if (isFirst) shopSides[isNorthArterialRow ? 'right' : 'left'] = true;
                if (isLast) shopSides[isNorthArterialRow ? 'left' : 'right'] = true;
              } else {
                yaw = (isFirst ? -Math.PI * 0.5 : Math.PI * 0.5) - rowAngle;
                bw = lotD;
                bd = lotW;
              }
              const spec = pickOuterCommercialSpec(cellRnd, bw, bd, isEwArterialRow && isNsArterialLot);
              const hubBoostStoreys = hubW > 0.30 && (spec.kind === 'mansion' || spec.kind === 'shotengai')
                ? (spec.kind === 'mansion'
                  ? Math.min(11, Math.max(spec.storeys || 4, Math.round(4 + hubW * 6)))
                  : Math.min(4, Math.max(spec.storeys || 3, 3 + Math.round(hubW))))
                : spec.storeys;
              const isMidComm = spec.kind === 'mansion' || (hubBoostStoreys || 0) >= 4;
              const finalH = spec.kind === 'mansion'
                ? (3.55 + Math.max(3, (hubBoostStoreys || 4) - 1) * 2.88 - 0.55)
                : spec.kind === 'shotengai'
                  ? Math.max(4.8, 3.85 + Math.max(1, (hubBoostStoreys || 2) - 1) * 3.15 - (isMidComm ? 1.8 : 1.3))
                  : Math.max(3.6, spec.h - 1.2);
              const signSeed = localSeq++;
              if (enableDynamicLod) {
                sub.items.push({
                  kind: spec.kind, cx, cz, yaw, lotW: bw, lotD: bd, baseZ: cz,
                  storeys: hubBoostStoreys, twoStorey: spec.twoStorey, yokocho: spec.yokocho,
                  seed: signSeed, shopSides,
                });
              }
              sub.proxies.push({
                cx, cz, lotW: bw, lotD: bd,
                w: Math.max(5.8, bw - 0.55), d: Math.max(5.8, bd - 0.65), h: finalH, yaw,
                isMidRise: isMidComm, farRing: false, winLod,
                emitPad: false,
                styleHint: spec.kind === 'mansion' ? 2 : 1,
              });
              if (countNearStats) nearDynamicBuildingCount += 1;
              lastWasSpecial = spec.kind === 'mansion';
            } else if (wantMansion) {
              const baseStoreys = cellRnd() < 0.35 ? 4 : (5 + Math.floor(cellRnd() * 4));
              const storeys = hubW > 0.30 ? Math.min(11, baseStoreys + Math.round(hubW * 4)) : baseStoreys;
              const yaw = baseYaw + (cellRnd() - 0.5) * 0.035;
              if (enableDynamicLod) {
                sub.items.push({
                  kind: 'mansion', cx, cz, yaw, lotW, lotD, baseZ: cz, storeys, seed: localSeq++,
                });
              }
              sub.proxies.push({
                cx, cz, lotW, lotD,
                w: Math.max(8.0, lotW - 0.8), d: Math.max(7.0, lotD - 0.9),
                h: 3.55 + Math.max(3, storeys - 1) * 2.88 - 0.55, yaw,
                isMidRise: true, farRing: false, winLod,
                emitPad: false,
                styleHint: 2,
              });
              if (countNearStats) nearDynamicBuildingCount += 1;
              lastWasSpecial = true;
            } else {
              const is3F = cellRnd() < 0.18;
              const h = is3F ? (7.9 + cellRnd() * 0.5) : (5.5 + cellRnd() * 0.5);
              const targetH = is3F ? 9.5 : 7.3;
              const yaw = baseYaw + (cellRnd() - 0.5) * 0.035;
              if (enableDynamicLod) {
                sub.items.push({ kind: 'ikkodate', cx, cz, yaw, lotW, lotD, baseZ: cz, targetH });
              }
              sub.proxies.push({
                cx, cz, lotW, lotD,
                w: Math.max(5.4, lotW - 1.35), d: Math.max(5.4, lotD - 1.65), h, yaw,
                isMidRise: false, farRing: false, winLod,
                emitPad: false,
                styleHint: 0,
              });
              if (countNearStats) nearDynamicBuildingCount += 1;
              lastWasSpecial = false;
            }
          }
          lx += lotW + 0.35;
          lotIdx += 1;
        }
      }
    }
  };

  const SECTOR_SUB_SPAN = 4;
  const sprawlSectorSubs = new Map();
  const getSprawlSub = (wx, wz) => {
    const ix = Math.floor(wx / 96);
    const iz = Math.floor(wz / 96);
    const sx = Math.floor(ix / SECTOR_SUB_SPAN);
    const sz = Math.floor(iz / SECTOR_SUB_SPAN);
    const sKey = `distant_sector_${sx}_${sz}`;
    let subMap = sprawlSectorSubs.get(sKey);
    if (!subMap) {
      subMap = new Map();
      sprawlSectorSubs.set(sKey, subMap);
    }
    const cKey = `sp_${ix},${iz}`;
    let sub = subMap.get(cKey);
    if (!sub) {
      sub = { chunkKey: cKey, ix, iz, seed: ((ix * 73856093) ^ (iz * 19349663) ^ 0x4b1d2c3f) >>> 0, items: [], proxies: [] };
      subMap.set(cKey, sub);
    }
    return sub;
  };

  for (let ix = 0; ix < nCellsX; ix++) {
    const westMajor = isMajorNsLine(allXs[ix], ix);
    const eastMajor = isMajorNsLine(allXs[ix + 1], ix + 1);
    for (let iz = 0; iz < nCellsZ; iz++) {
      if (!cellActive[ix][iz]) continue;
      const p00 = nodeCoords[ix][iz];
      const p10 = nodeCoords[ix + 1][iz];
      const p11 = nodeCoords[ix + 1][iz + 1];
      const p01 = nodeCoords[ix][iz + 1];
      const cellPt = makeCellPointFn(ix, iz, p00, p10, p11, p01);
      const midPt = cellPt(0.5, 0.5);
      const cellCx = midPt[0];
      const cellCz = midPt[1];
      const spanX = Math.hypot((p10[0] - p00[0] + p11[0] - p01[0]) * 0.5, (p10[1] - p00[1] + p11[1] - p01[1]) * 0.5);
      const spanZ = Math.hypot((p01[0] - p00[0] + p11[0] - p10[0]) * 0.5, (p01[1] - p00[1] + p11[1] - p10[1]) * 0.5);
      if (spanX < 28 || spanZ < 28) continue;

      const radFromCore = Math.hypot(cellCx, cellCz + 120);
      const isNearDynamic = radFromCore <= DYNAMIC_RING_RADIUS;
      const tileIdx = isNearDynamic ? -1 : farTileIdxFor(cellCx, cellCz);
      const tileRec = isNearDynamic ? null : farTiles[tileIdx];
      const northMajor = isMajorEwLine(allZs[iz], iz);
      const southMajor = isMajorEwLine(allZs[iz + 1], iz + 1);
      const hubInfo = evalSubCenter(cellCx, cellCz);

      // Conformal terrain-snapped curved block ground apron (strictly inside curved roads, 0 overlap!)
      emitConformalBlockPad(cellPt, spanX, spanZ);

      const padU = Math.min(0.26, 8.8 / spanX);
      const padV = Math.min(0.26, 8.8 / spanZ);
      const availZ = (1 - 2 * padV) * spanZ;
      if (availZ < 11.0 || (1 - 2 * padU) * spanX < 11.0) continue;

      const cellSeed = (((ix + 1024) * 73856093) ^ ((iz + 1024) * 19349663) ^ 0x6b2f9a1d) >>> 0;
      const cellRecipe = {
        cellPt, p00, p10, p11, p01, spanX, spanZ, padU, padV, availZ, hubInfo, cellSeed,
      };

      // -------------------- RING 2: ULTRA-LEAN 10x10 FAR-SHELL + 1:1 SSOT ON-DEMAND 3D DETAIL (`> 920 m`) --------------------
      if (!isNearDynamic) {
        const tileParcels = farTileParcels[tileIdx];
        const byTile = terrainHeightAt(cellCx, cellCz);
        const tBox = farTileBoxes[tileIdx];
        tBox.expandByPoint(new THREE.Vector3(Math.min(p00[0], p10[0], p11[0], p01[0]) - 15, byTile - 4.0, Math.min(p00[1], p10[1], p11[1], p01[1]) - 15));
        tBox.expandByPoint(new THREE.Vector3(Math.max(p00[0], p10[0], p11[0], p01[0]) + 15, byTile + Math.max(36.0, hubInfo.peakH + 8.0), Math.max(p00[1], p10[1], p11[1], p01[1]) + 15));

        // Perimeter streetlamps around Ring 2 curved roads (distant warm lamp diamonds + 3D glowing streetlamps + PointLight spots!)
        {
          const shoulderV = Math.min(0.20, 6.6 / spanZ);
          const shoulderU = Math.min(0.20, 6.6 / spanX);
          const emitFarLamp = (lxPos, lzPos, lYaw, armX, armZ, addCoarse = false) => {
            if (hitsRailCorridor(lxPos, lzPos, 1.5)) return;
            const gy = terrainHeightAt(lxPos, lzPos);
            const lampProxy = { kind: 'lamp', x: lxPos, y: gy + 5.34, z: lzPos, sx: 0.52, sy: 0.30, sz: 0.52, ry: 0 };
            if (addCoarse) tileRec.lamps.push(lampProxy);
            maybePushOuterLampSpot(lxPos, gy, lzPos);
            tileParcels.push({
              kind: 'lamp',
              cx: lxPos,
              cz: lzPos,
              lampProxy,
              lampItem: { kind: 'lamp', x: lxPos, y: gy, z: lzPos, yaw: lYaw, armX, armZ },
            });
          };
          for (const [edgeV, armZ, addCoarse] of [[shoulderV, -0.92, true], [1 - shoulderV, 0.92, false]]) {
            const sPt = sampleRowAt(cellPt, 0.5, edgeV);
            emitFarLamp(sPt.x, sPt.z, -sPt.angle, 0, armZ, addCoarse);
          }
          for (const [edgeU, armX, addCoarse] of [[shoulderU, -0.92, true], [1 - shoulderU, 0.92, false]]) {
            const lp = cellPt(edgeU, 0.5);
            const pA = cellPt(edgeU, 0.46);
            const pB = cellPt(edgeU, 0.54);
            emitFarLamp(lp[0], lp[1], Math.atan2(pB[0] - pA[0], pB[1] - pA[1]), armX, 0, addCoarse);
          }
        }

        const pushFarRowParcel = (cx, cz, bw, bd, h, yaw, isMidRise, styleHint) => {
          const prevLen = tileRec.bodies.length;
          pushBuilding(tileRec, cx, cz, bw, bd, h, yaw, isMidRise, true, -1, 0, rnd, true, styleHint, true);
          const proxyBodies = tileRec.bodies.slice(prevLen);
          tileParcels.push({
            kind: 'far_row',
            cx, cz, yaw, bw, bd, h, isMidRise, styleHint,
            proxyBodies,
            color: proxyBodies[0]?.color ?? null,
            seed: farShellParcelCount + 1,
          });
          farShellParcelCount += 1;
          virtualBuildingEquivalent += Math.max(1, Math.round(bw / 11.6));
        };

        const isHighHubCore = hubInfo.weight > 0.54;

        if (isHighHubCore && availZ >= 42 && (1 - 2 * padU) * spanX >= 44) {
          const cols = Math.max(2, Math.min(3, Math.round(((1 - 2 * padU) * spanX) / 48)));
          const rows = Math.max(2, Math.min(3, Math.round(availZ / 46)));
          for (let rIdx = 0; rIdx < rows; rIdx++) {
            const vm = padV + ((rIdx + 0.5) / rows) * (1 - 2 * padV);
            for (let cIdx = 0; cIdx < cols; cIdx++) {
              const um = padU + ((cIdx + 0.5) / cols) * (1 - 2 * padU);
              const sPt = sampleRowAt(cellPt, um, vm);
              const blockRot = -sPt.angle;
              const pW = ((1 - 2 * padU) * spanX) / cols - 4.4;
              const pD = availZ / rows - 4.4;
              if (
                pW < 12 ||
                pD < 12 ||
                hitsRailCorridor(sPt.x, sPt.z, Math.max(pW, pD) * 0.55) ||
                hitsArterialRoad(sPt.x, sPt.z, pW, pD, blockRot, 0.8)
              ) continue;
              const localHub = evalSubCenter(sPt.x, sPt.z);
              if (rnd() < 0.16) {
                const by = terrainHeightAt(sPt.x, sPt.z);
                const parkBody = {
                  x: sPt.x, y: by + 0.20, z: sPt.z,
                  sx: pW * 0.86, sy: 0.24, sz: pD * 0.86, ry: blockRot,
                  color: PROXY_PARK_GRASS, roofColor: PROXY_PARK_GRASS, noFacade: true,
                };
                tileRec.bodies.push(parkBody);
                tileParcels.push({ kind: 'park', cx: sPt.x, cz: sPt.z, yaw: blockRot, lotW: pW * 0.86, lotD: pD * 0.86, proxyBodies: [parkBody], seed: farShellParcelCount + 1 });
              } else {
                const towerH = Math.max(26.0, localHub.peakH * (0.45 + 0.55 * localHub.weight) * (0.58 + 0.44 * rnd()));
                pushSteppedSkylineTower(tileRec, tileParcels, sPt.x, sPt.z, pW, pD, towerH, blockRot, rnd);
              }
            }
          }
          continue;
        }

        // Amalgamated street-row parcels along exact Coons curved block contours (zero road encroachment!)
        const targetPitchZ = radFromCore > 2250 ? 58.0 : (radFromCore > 1580 ? 46.0 : 38.0);
        const strips = Math.max(1, Math.round(availZ / targetPitchZ));
        const stripDepth = availZ / strips;
        const baseLotW = radFromCore > 2250 ? 44.0 : (radFromCore > 1580 ? 33.0 : 25.5);
        const lotSpanW = radFromCore > 2250 ? 18.0 : (radFromCore > 1580 ? 13.0 : 10.5);

        for (let s = 0; s < strips; s++) {
          const vLane = padV + ((s + 0.5) / strips) * (1 - 2 * padV);
          const hasDoubleRow = stripDepth >= 23.0 && radFromCore < 1580;
          if (hasDoubleRow) {
            const lMid = cellPt(0.5, vLane);
            if (!hitsRailCorridor(lMid[0], lMid[1], 4.0)) {
              const lanePts = [];
              for (let k = 0; k <= 4; k++) lanePts.push(cellPt(k / 4, vLane));
              pushRoadPolyline(lanePts, 4.8, 0.20);
            }
          }

          const lotD = hasDoubleRow ? Math.min(18.0, (stripDepth - 5.2) * 0.5) : Math.min(22.0, stripDepth - 3.0);
          const rowSigns = hasDoubleRow ? [-1, 1] : [0];

          for (const sideSign of rowSigns) {
            const vRow = sideSign === 0 ? vLane : vLane + sideSign * ((2.6 + lotD * 0.5) / spanZ);
            const minVEdge = (8.4 + lotD * 0.5) / spanZ;
            if (vRow <= minVEdge || vRow >= 1.0 - minVEdge) continue;
            const uRowPad = Math.min(0.32, Math.max(padU, (8.6 + lotD * 0.48) / spanX));
            if (1 - 2 * uRowPad <= 0.08) continue;
            const rW = cellPt(uRowPad, vRow);
            const rE = cellPt(1.0 - uRowPad, vRow);
            const rowLen = Math.hypot(rE[0] - rW[0], rE[1] - rW[1]);
            if (rowLen < 11.0) continue;

            const isNorthRow = s === 0 && sideSign <= 0;
            const isSouthRow = s === strips - 1 && sideSign >= 0 && !isNorthRow;
            const isEwArterial = isNorthRow || isSouthRow;
            const onMajorEw = (isNorthRow && northMajor) || (isSouthRow && southMajor);

            let lx = 0;
            let lotIdx = 0;
            while (lx < rowLen - 9.0) {
              const rem = rowLen - lx;
              const isFirst = lotIdx === 0;
              const rawW = baseLotW + rnd() * lotSpanW;
              const lotW = rem < rawW + 12.0 ? rem : rawW;
              const isLast = lx + lotW + 0.8 >= rowLen - 8.0;
              const t = (lx + lotW * 0.5) / rowLen;
              const uCur = uRowPad + (1 - 2 * uRowPad) * t;
              const sCur = sampleRowAt(cellPt, uCur, vRow);
              const cx = sCur.x;
              const cz = sCur.z;
              const rowAngle = sCur.angle;
              const baseYaw = isNorthRow
                ? (Math.PI - rowAngle)
                : isSouthRow
                  ? (-rowAngle)
                  : ((sideSign > 0 ? Math.PI : 0) - rowAngle);

              if (!hitsRailCorridor(cx, cz, Math.max(lotW, lotD) * 0.52) && !hitsArterialRoad(cx, cz, lotW, lotD, baseYaw, 0.55)) {
                const isNsArterial = isFirst || isLast;
                const onMajorArterial = onMajorEw || (isFirst && westMajor) || (isLast && eastMajor);
                const localHub = hubInfo.weight > 0.01 ? evalSubCenter(cx, cz) : hubInfo;

                if (!isEwArterial && !isNsArterial && rnd() < 0.08) {
                  const by = terrainHeightAt(cx, cz);
                  const parkBody = {
                    x: cx, y: by + 0.18, z: cz,
                    sx: lotW - 1.2, sy: 0.22, sz: lotD - 1.2, ry: baseYaw,
                    color: PROXY_PARK_GRASS, roofColor: PROXY_PARK_GRASS, noFacade: true,
                  };
                  tileRec.bodies.push(parkBody);
                  tileParcels.push({ kind: 'park', cx, cz, yaw: baseYaw, lotW: lotW - 1.2, lotD: lotD - 1.2, proxyBodies: [parkBody], seed: farShellParcelCount + 1 });
                } else if (localHub.weight > 0.28 && rnd() < (0.20 + localHub.weight * 0.45)) {
                  const tW = Math.min(lotW, 34.0);
                  if (!hitsArterialRoad(cx, cz, tW, lotD, baseYaw, 0.7)) {
                    const towerH = Math.max(24.0, localHub.peakH * (0.30 + 0.60 * localHub.weight) * (0.62 + 0.40 * rnd()));
                    pushSteppedSkylineTower(tileRec, tileParcels, cx, cz, tW, lotD, towerH, baseYaw, rnd);
                  }
                } else if (isEwArterial || isNsArterial) {
                  const bw = Math.max(8.0, lotW - 1.2);
                  const bd = Math.max(8.0, lotD - 1.2);
                  const artBoost = onMajorArterial ? 1.26 : 1.0;
                  let h;
                  let styleHint = 1;
                  if (rnd() < (onMajorArterial ? 0.24 : 0.10) + localHub.weight * 0.30) {
                    const storeys = 5 + Math.floor(rnd() * (onMajorArterial ? 5 : 3));
                    h = storeys * 3.22 * (1.0 + localHub.weight * 0.22);
                    styleHint = rnd() < 0.58 ? 2 : 3;
                  } else {
                    h = (7.2 + rnd() * 6.5) * artBoost;
                  }
                  pushFarRowParcel(cx, cz, bw, bd, h, baseYaw, h >= 12.5, styleHint);
                } else {
                  const bw = Math.max(7.5, lotW - 1.4);
                  const bd = Math.max(7.0, lotD - 1.6);
                  if (rnd() < 0.08 + localHub.weight * 0.16) {
                    const storeys = 4 + Math.floor(rnd() * 4);
                    pushFarRowParcel(cx, cz, Math.min(bw, 26.0), bd, storeys * 3.15, baseYaw, true, 2);
                  } else {
                    const h = rnd() < 0.22 ? (9.1 + rnd() * 0.9) : (6.8 + rnd() * 0.9);
                    pushFarRowParcel(cx, cz, bw, bd, h, baseYaw, false, 0);
                  }
                }
              }
              lx += lotW + 0.85;
              lotIdx += 1;
            }
          }
        }
        continue;
      }

      // -------------------- RING 1: NEAR DYNAMIC LOD RING (`<= 920 m`) --------------------
      populateDetailedCell(cellRecipe, getSprawlSub, { emitLanes: true, countNearStats: true });
    }
  }

  // Static sprawl subtree (roads, conformal ground aprons, S-curve railway) stays skipped in G-Buffer in O(1)
  const sprawlStaticGroup = new THREE.Group();
  sprawlStaticGroup.name = 'distant_town_sprawl_static';
  sprawlStaticGroup.userData.skipAnimeGBuf = true;

  // Dynamic sprawl subtree holds Ring 1 & Ring 2 LOD sectors: coarse proxies skip G-Buffer, upgraded 3D details get crisp outlines!
  const sprawlGroup = new THREE.Group();
  sprawlGroup.name = 'distant_town_sprawl';

  if (conformalPadPos.length > 0 && conformalPadIdx.length > 0) {
    const padGeo = new THREE.BufferGeometry();
    padGeo.setAttribute('position', new THREE.Float32BufferAttribute(conformalPadPos, 3));
    padGeo.setIndex(conformalPadIdx);
    padGeo.computeVertexNormals();
    padGeo.computeBoundingBox();
    padGeo.computeBoundingSphere();
    const conformalPadMesh = new THREE.Mesh(padGeo, outerMats.ground);
    conformalPadMesh.name = 'sprawl_conformal_block_pads';
    conformalPadMesh.castShadow = false;
    conformalPadMesh.receiveShadow = false;
    conformalPadMesh.frustumCulled = true;
    conformalPadMesh.userData.skipAnimeGBuf = true;
    sprawlStaticGroup.add(conformalPadMesh);
  }

  for (const [secKey, subMap] of sprawlSectorSubs.entries()) {
    registerDynamicSector(secKey, sprawlGroup, [...subMap.values()], { receiveShadow: false });
  }

  // Assemble 10x10 localized spatial Far-Shell tiles and register EVERY tile for 1:1 SSOT on-demand 3D detail LOD!
  let farDrawCalls = 0;
  for (let t = 0; t < farTiles.length; t++) {
    const tRec = farTiles[t];
    const parcels = farTileParcels[t];
    if (!tRec.bodies.length && !parcels.length) continue;
    const tGroup = assembleGroup(`far_tile_${t}`, tRec, { receiveShadow: false });
    tGroup.userData.skipAnimeGBuf = true;
    farDrawCalls += tGroup.children.length;
    sprawlGroup.add(tGroup);

    if (enableDynamicLod && parcels.length > 0 && !farTileBoxes[t].isEmpty()) {
      const tileBox = farTileBoxes[t].clone();
      const farSector = {
        key: `far_tile_sector_${t}`,
        parentGroup: sprawlGroup,
        box3: tileBox,
        coarseProxyGroup: tGroup,
        subChunks: [],
        expanded: false,
        subProxiesBuilt: false,
        plotIdx: -1,
        isLazyFarTile: true,
        materializeSubProxies: () => {
          const tileSubMap = new Map();
          const getTileSub = (wx, wz) => {
            const sIx = Math.floor(wx / 96);
            const sIz = Math.floor(wz / 96);
            const cKey = `ft${t}_${sIx},${sIz}`;
            let sub = tileSubMap.get(cKey);
            if (!sub) {
              sub = {
                chunkKey: cKey,
                ix: sIx,
                iz: sIz,
                seed: ((sIx * 73856093) ^ (sIz * 19349663) ^ (t * 2654435761)) >>> 0,
                items: [],
                proxies: [],
              };
              tileSubMap.set(cKey, sub);
            }
            return sub;
          };
          // 1:1 SSOT expansion: every parcel keeps its EXACT low-poly proxy boxes & colors (for 195..255 m mid-range)
          // AND spawns high-poly 3D detail matching its exact position, footprint, stepped silhouette, wall color, and height!
          const commKinds2F = ['shotengai', 'machiya', 'konbini', 'kissaten', 'shotengai'];
          const wallPool = mats?.mansionWalls ?? null;
          const matchMansionWallSeed = (col, baseSeed) => {
            if (!col || !wallPool || wallPool.length === 0) return baseSeed;
            const n = wallPool.length;
            let bestIdx = Math.abs(baseSeed) % n;
            let bestDist = Infinity;
            for (let wi = 0; wi < n; wi++) {
              const sw = wallPool[wi]._swatchColor;
              if (!sw) continue;
              const dr = col.r - sw.r;
              const dg = col.g - sw.g;
              const db = col.b - sw.b;
              const d = dr * dr + dg * dg + db * db;
              if (d < bestDist) {
                bestDist = d;
                bestIdx = wi;
              }
            }
            return Math.floor(Math.abs(baseSeed) / n) * n + bestIdx;
          };
          for (let pi = 0; pi < parcels.length; pi++) {
            const p = parcels[pi];
            const sub = getTileSub(p.cx, p.cz);
            if (p.kind === 'lamp') {
              sub.proxies.push(p.lampProxy);
              sub.items.push(p.lampItem);
              continue;
            }
            if (p.proxyBodies) {
              for (let bi = 0; bi < p.proxyBodies.length; bi++) {
                sub.proxies.push({ kind: 'raw_body', body: p.proxyBodies[bi] });
              }
            }
            if (p.proxyBeacon) {
              sub.proxies.push(p.proxyBeacon);
            }
            if (p.kind === 'skyline_tower') {
              sub.items.push({
                kind: 'skyline_tower',
                cx: p.cx, cz: p.cz, yaw: p.yaw,
                lotW: p.lotW, lotD: p.lotD, targetH: p.h,
                tiers: p.tiers,
                color: p.color,
                seed: p.seed,
                hasPenthouse: true,
              });
            } else if (p.kind === 'park') {
              sub.items.push({
                kind: 'park',
                cx: p.cx, cz: p.cz, yaw: p.yaw,
                lotW: p.lotW, lotD: p.lotD, baseZ: p.cz, seed: p.seed,
              });
            } else if (p.kind === 'far_row') {
              if (p.h >= 15.5) {
                sub.items.push({
                  kind: 'skyline_tower',
                  cx: p.cx, cz: p.cz, yaw: p.yaw,
                  lotW: p.bw, lotD: p.bd, targetH: p.h,
                  tiers: [{ x: p.cx, z: p.cz, w: p.bw, d: p.bd, y0: 0, y1: p.h, color: p.color }],
                  color: p.color,
                  seed: p.seed,
                  hasPenthouse: false,
                });
              } else if (p.h >= 11.8) {
                const nUnits = Math.max(1, Math.round(p.bw / 16.5));
                const uW = p.bw / nUnits;
                const storeys = p.h >= 14.9 ? 5 : 4;
                const cosY = Math.cos(p.yaw);
                const sinY = Math.sin(p.yaw);
                for (let ui = 0; ui < nUnits; ui++) {
                  const offX = -p.bw * 0.5 + (ui + 0.5) * uW;
                  const ux = p.cx + offX * cosY;
                  const uz = p.cz - offX * sinY;
                  sub.items.push({
                    kind: 'mansion',
                    cx: ux, cz: uz, yaw: p.yaw,
                    lotW: uW, lotD: p.bd, baseZ: uz, storeys,
                    seed: matchMansionWallSeed(p.color, p.seed * 31 + ui),
                    shopSides: p.styleHint >= 1 ? { front: true } : null,
                  });
                }
              } else {
                const nUnits = Math.max(1, Math.round(p.bw / 11.6));
                const uW = p.bw / nUnits;
                const cosY = Math.cos(p.yaw);
                const sinY = Math.sin(p.yaw);
                const isComm = p.styleHint >= 1;
                for (let ui = 0; ui < nUnits; ui++) {
                  const offX = -p.bw * 0.5 + (ui + 0.5) * uW;
                  const ux = p.cx + offX * cosY;
                  const uz = p.cz - offX * sinY;
                  const uSeed = p.seed * 31 + ui;
                  if (isComm) {
                    const storeys = p.h >= 8.8 ? 3 : 2;
                    const cKind = storeys >= 3 ? 'shotengai' : commKinds2F[uSeed % commKinds2F.length];
                    sub.items.push({
                      kind: cKind,
                      cx: ux, cz: uz, yaw: p.yaw,
                      lotW: uW, lotD: p.bd, baseZ: uz,
                      storeys, twoStorey: true,
                      yokocho: (uSeed % 4) === 0,
                      seed: uSeed,
                      shopSides: { front: true },
                    });
                  } else {
                    sub.items.push({
                      kind: 'ikkodate',
                      cx: ux, cz: uz, yaw: p.yaw,
                      lotW: uW, lotD: p.bd, baseZ: uz,
                      targetH: p.h,
                    });
                  }
                }
              }
            }
          }
          const builtSubs = [];
          for (const raw of tileSubMap.values()) {
            const subBox = computeSubBox3(raw);
            const subRec = makeRecords();
            appendSubProxiesToRec(subRec, raw, { skipCollision: true });
            const pg = assembleGroup(`sub_proxy_${raw.chunkKey}`, subRec, { receiveShadow: false });
            pg.visible = false;
            pg.userData.skipAnimeGBuf = true;
            sprawlGroup.add(pg);
            builtSubs.push({
              chunkKey: raw.chunkKey,
              ix: raw.ix,
              iz: raw.iz,
              seed: raw.seed,
              items: raw.items,
              proxies: raw.proxies,
              box3: subBox,
              proxyGroup: pg,
              detailGroup: null,
              showingDetail: false,
              lastUsedFrame: 0,
            });
          }
          farSector.subChunks = builtSubs;
        },
        collapseSubProxies: () => {
          const subs = farSector.subChunks;
          for (let j = 0; j < subs.length; j++) {
            const sub = subs[j];
            if (sub.proxyGroup) {
              disposeLazyDetailGroup(sub.proxyGroup);
              sub.proxyGroup = null;
            }
          }
          farSector.subChunks = [];
        },
      };
      dynamicLodSectors.push(farSector);
    }
  }

  // Assemble 8 frustum-culled spatial curved road meshes
  const roadGroup = new THREE.Group();
  roadGroup.name = 'distant_road_network';
  roadGroup.userData.skipAnimeGBuf = true;
  for (let q = 0; q < roadSectors.length; q++) {
    const rs = roadSectors[q];
    if (!rs.pos.length) continue;
    const roadGeo = new THREE.BufferGeometry();
    roadGeo.setAttribute('position', new THREE.Float32BufferAttribute(rs.pos, 3));
    roadGeo.setIndex(rs.idx);
    roadGeo.computeVertexNormals();
    roadGeo.computeBoundingBox();
    roadGeo.computeBoundingSphere();
    const roadMesh = new THREE.Mesh(roadGeo, outerMats.road);
    roadMesh.name = `distant_road_sec_${q}`;
    roadMesh.castShadow = false;
    roadMesh.receiveShadow = false;
    roadMesh.frustumCulled = true;
    roadMesh.userData.skipAnimeGBuf = true;
    farDrawCalls += 1;
    roadGroup.add(roadMesh);
  }
  sprawlStaticGroup.add(roadGroup);

  // 3. Smoothly-pitched 3D large-radius S-curve railway viaduct + 4 curve-aligned commuter rail stations
  if (railCorridors.length > 0) {
    const MAP_RAIL_LIMIT_X = 11800;
    const SUBURBAN_STATION_XS = [-3120, -1740, 1740, 3120];
    const railConcrete = [];
    const railRoofConcrete = [];
    const railParapet = [];
    const railDarkMetal = [];
    const railSilver = [];
    const railBallast = [];
    const railGold = [];
    const railGrass = [];
    const railLamps = [];
    const addBoxItem = (list, x, y, z, sx, sy, sz, ry = 0, rz = 0) => {
      list.push({ x, y, z, sx, sy, sz, ry, rz });
    };
    const addCurvedOffsetBox = (list, cx, y, cz, offZ, sx, sy, sz, ry, rz = 0) => {
      list.push({
        x: cx + offZ * Math.sin(ry),
        y,
        z: cz + offZ * Math.cos(ry),
        sx,
        sy,
        sz,
        ry,
        rz,
      });
    };

    // Exact N-S + E-W curved road clearance solver for viaduct piers (nudges or skips piers so 0 columns ever stand on asphalt!)
    const pierHitsAnyRoad = (px, pz, ry, colSpanZ) => {
      const checkPt = (qx, qz) => {
        const near = arterialSegGrid.get(`${Math.floor(qx / 80)},${Math.floor(qz / 80)}`);
        if (!near) return false;
        for (let i = 0; i < near.length; i++) {
          if (distToRoadSeg(qx, qz, near[i]) < near[i].halfW + 1.85) return true;
        }
        return false;
      };
      if (checkPt(px, pz)) return true;
      if (colSpanZ > 0.1) {
        const sRy = Math.sin(ry);
        const cRy = Math.cos(ry);
        if (checkPt(px + colSpanZ * sRy, pz + colSpanZ * cRy)) return true;
        if (checkPt(px - colSpanZ * sRy, pz - colSpanZ * cRy)) return true;
      }
      return false;
    };
    const resolveRoadClearPierX = (rc, targetX, minBound, maxBound, colSpanZ) => {
      const nudges = [0, -8, 8, -15, 15];
      for (let ni = 0; ni < nudges.length; ni++) {
        const candX = targetX + nudges[ni];
        if (candX < minBound || candX > maxBound) continue;
        const c = evalRailCurve(rc, candX);
        if (!pierHitsAnyRoad(candX, c.z, c.yaw, colSpanZ)) return candX;
      }
      return null;
    };

    for (const rc of railCorridors) {
      const { fromX, toX, deckH, isElevated, isFull4, outerAbs } = rc;
      const trackCenters = isFull4 ? [-6.10, -2.05, 2.05, 6.10] : [-2.05, 2.05];
      const halfGauge = 1.435 * 0.5;
      const wings = [];
      if (fromX > -MAP_RAIL_LIMIT_X + 20) wings.push([-MAP_RAIL_LIMIT_X, fromX]);
      if (toX < MAP_RAIL_LIMIT_X - 20) wings.push([toX, MAP_RAIL_LIMIT_X]);

      for (const [x0, x1] of wings) {
        const isWest = x1 <= fromX + 1.0;
        const stepDir = isWest ? -1 : 1;

        // 3D-pitched piecewise tangent-aligned curved viaduct chords (0.00 m vertical staircase steps!)
        let curX = isWest ? fromX : toX;
        const limitX = isWest ? x0 : x1;
        while (isWest ? (curX > limitX + 1.0) : (curX < limitX - 1.0)) {
          const stepX = Math.abs(curX) < 4600 ? 48.0 : 120.0;
          const nextX = isWest ? Math.max(limitX, curX - stepX) : Math.min(limitX, curX + stepX);
          const xA = Math.min(curX, nextX);
          const xB = Math.max(curX, nextX);
          const zA = evalRailCurve(rc, xA).z;
          const zB = evalRailCurve(rc, xB).z;
          const yDeckA = evalRailDeckY(rc, xA);
          const yDeckB = evalRailDeckY(rc, xB);
          const dx = xB - xA;
          const dz = zB - zA;
          const dy = yDeckB - yDeckA;
          const horizLen = Math.hypot(dx, dz);
          const chordLen = Math.hypot(horizLen, dy) + 0.45;
          const ry = -Math.atan2(dz, dx);
          const rz = Math.atan2(dy, Math.max(1e-3, horizLen));
          const mx = (xA + xB) * 0.5;
          const mz = (zA + zB) * 0.5;
          const yDeck = (yDeckA + yDeckB) * 0.5;
          const groundY = yDeck - deckH;

          if (isElevated) {
            if (Math.abs(mx) < 4600) {
              registerWorldSurface(mats, {
                cx: mx, cz: mz, yaw: ry,
                halfW: horizLen * 0.5,
                halfD: outerAbs + 2.42,
                topY: yDeck + 0.12,
              });
            }
            addBoxItem(railRoofConcrete, mx, yDeck - 1.52, mz, chordLen, 0.48, (outerAbs + 0.20) * 2, ry, rz);
            addBoxItem(railConcrete, mx, yDeck - 0.83, mz, chordLen, 0.94, (outerAbs + 1.60) * 2, ry, rz);
            addBoxItem(railConcrete, mx, yDeck - 0.19, mz, chordLen, 0.38, (outerAbs + 2.36) * 2, ry, rz);
            for (const side of [-1, 1]) {
              addCurvedOffsetBox(railParapet, mx, yDeck + 0.35, mz, side * (outerAbs + 2.29), chordLen, 1.46, 0.26, ry, rz);
              addCurvedOffsetBox(railDarkMetal, mx, yDeck + 1.12, mz, side * (outerAbs + 2.29), chordLen, 0.075, 0.34, ry, rz);
              addCurvedOffsetBox(railGold, mx, yDeck - 0.11, mz, side * (outerAbs + 2.455), chordLen, 0.10, 0.05, ry, rz);
            }
          } else {
            addBoxItem(railGrass, mx, groundY - 0.055, mz, chordLen, 0.33, (outerAbs + 1.90) * 2, ry, rz);
            for (const side of [-1, 1]) {
              addCurvedOffsetBox(railBallast, mx, groundY - 0.01, mz, side * (outerAbs + 2.03), chordLen, 0.38, 0.26, ry, rz);
            }
          }

          for (const tc of trackCenters) {
            addCurvedOffsetBox(railBallast, mx, yDeck + 0.05, mz, tc, chordLen, 0.14, 2.48, ry, rz);
            for (const rs of [-1, 1]) {
              addCurvedOffsetBox(railSilver, mx, yDeck + 0.18, mz, tc + rs * halfGauge, chordLen, 0.14, 0.09, ry, rz);
            }
            if (Math.abs(mx) < 4600) {
              addCurvedOffsetBox(railDarkMetal, mx, yDeck + 4.88, mz, tc, chordLen, 0.05, 0.05, ry, rz);
              addCurvedOffsetBox(railDarkMetal, mx, yDeck + 5.42, mz, tc, chordLen, 0.05, 0.05, ry, rz);
            }
          }
          curX = nextX;
        }

        // 4 curved-tangent elevated commuter rail sub-center stations
        for (const stX of SUBURBAN_STATION_XS) {
          if (stX > x0 + 120 && stX < x1 - 120) {
            const stCurve = evalRailCurve(rc, stX);
            const stZ = stCurve.z;
            const stRy = stCurve.yaw;
            const stGround = terrainHeightAt(stX, stZ);
            const stDeck = evalRailDeckY(rc, stX);
            const stDeckA = evalRailDeckY(rc, stX - 59);
            const stDeckB = evalRailDeckY(rc, stX + 59);
            const stRz = Math.atan2(stDeckB - stDeckA, 118.0 * Math.hypot(1, stCurve.dzdx));
            const stLen = 118.0;
            const platW = 4.6;
            const platOffZ = outerAbs + 2.45 + platW * 0.5;
            for (const side of [-1, 1]) {
              const pOff = side * platOffZ;
              if (isElevated) {
                addCurvedOffsetBox(railConcrete, stX, (stGround + stDeck - 0.3) * 0.5, stZ, pOff, stLen * 0.82, Math.max(2.0, stDeck - stGround), platW * 0.72, stRy, 0);
              }
              addCurvedOffsetBox(railParapet, stX, stDeck + 0.52, stZ, pOff, stLen, 0.96, platW, stRy, stRz);
              addCurvedOffsetBox(railSilver, stX, stDeck + 4.35, stZ, pOff - side * 0.35, stLen + 4.0, 0.34, platW + 1.4, stRy, stRz);
              addCurvedOffsetBox(railDarkMetal, stX, stDeck + 2.65, stZ, pOff + side * (platW * 0.36), stLen * 0.92, 3.1, 0.26, stRy, stRz);
              addCurvedOffsetBox(railLamps, stX, stDeck + 4.10, stZ, pOff - side * 0.2, stLen * 0.88, 0.18, 0.42, stRy, stRz);
            }
            addBoxItem(railParapet, stX, stDeck + 6.2, stZ, 28.0, 3.6, (platOffZ + platW * 0.5) * 2, stRy, stRz);
            addBoxItem(railSilver, stX, stDeck + 8.15, stZ, 30.0, 0.42, (platOffZ + platW * 0.5 + 0.8) * 2, stRy, stRz);
          }
        }

        const startX = isWest ? (fromX - 28) : (toX + 28);
        const endX = isWest ? -MAP_RAIL_LIMIT_X : MAP_RAIL_LIMIT_X;
        const minPierX = isWest ? (endX + 24) : (toX + 14);
        const maxPierX = isWest ? (fromX - 14) : (endX - 24);
        const colSpanZ = isFull4 ? (outerAbs - 1.65) : 0;

        if (isElevated) {
          let rawPx = startX;
          while (isWest ? (rawPx >= endX + 24) : (rawPx <= endX - 24)) {
            const px = resolveRoadClearPierX(rc, rawPx, minPierX, maxPierX, colSpanZ);
            if (px !== null) {
              const pCurve = evalRailCurve(rc, px);
              const pz = pCurve.z;
              const pRy = pCurve.yaw;
              const py = terrainHeightAt(px, pz);
              const pierDeckY = evalRailDeckY(rc, px);
              const colTop = pierDeckY - 1.72;
              const colBot = py - 2.0;
              const colH = Math.max(1.5, colTop - colBot);
              if (isFull4) {
                for (const sz of [-1, 1]) {
                  addCurvedOffsetBox(railConcrete, px, (colBot + colTop) * 0.5, pz, sz * colSpanZ, 1.24, colH, 1.18, pRy);
                }
                addBoxItem(railConcrete, px, pierDeckY - 1.88, pz, 1.48, 0.62, (outerAbs + 1.15) * 2, pRy);
                addBoxItem(railConcrete, px, pierDeckY - 1.48, pz, 1.42, 0.44, (outerAbs + 1.85) * 2, pRy);
              } else {
                addBoxItem(railConcrete, px, (colBot + colTop) * 0.5, pz, 1.24, colH, 1.85, pRy);
                addBoxItem(railConcrete, px, pierDeckY - 1.96, pz, 1.48, 0.52, 4.45, pRy);
                addBoxItem(railConcrete, px, pierDeckY - 1.52, pz, 1.42, 0.46, 6.95, pRy);
              }
            }
            const pierPitch = Math.abs(rawPx) < 2600 ? 40 : (Math.abs(rawPx) < 5600 ? 80 : 160);
            rawPx += stepDir * pierPitch;
          }
        }

        let mx = isWest ? (fromX - 30) : (toX + 30);
        const mastLimit = 4600;
        const mastHalfZ = outerAbs + 2.15;
        while (isWest ? (mx >= -mastLimit) : (mx <= mastLimit)) {
          const mCurve = evalRailCurve(rc, mx);
          const mz = mCurve.z;
          const mRy = mCurve.yaw;
          const py = evalRailDeckY(rc, mx);
          for (const sz of [-1, 1]) {
            addCurvedOffsetBox(railDarkMetal, mx, py + 2.86, mz, sz * mastHalfZ, 0.24, 5.72, 0.24, mRy);
          }
          addBoxItem(railDarkMetal, mx, py + 5.44, mz, 0.22, 0.24, mastHalfZ * 2 + 0.36, mRy);
          const mastPitch = Math.abs(mx) < 2400 ? 48 : 96;
          mx += stepDir * mastPitch;
        }
      }
    }

    const makeRailOuterMat = (bucket) => {
      const src = bucket.material;
      if (!useUnlitFar) return src;
      return applyDepthLayer(applyFarUnlitSurfaceShader(new THREE.MeshBasicMaterial({
        name: `far_unlit_${src.name || 'rail'}`,
        color: src.color.clone(),
        fog: false,
      }), farCityUniforms));
    };
    const railGroup = new THREE.Group();
    railGroup.name = 'distant_railway_viaduct';
    railGroup.userData.skipAnimeGBuf = true;
    const railLayers = [
      buildInstancedLayer('distant_rail_concrete', railConcrete, makeRailOuterMat(mats.concrete)),
      buildInstancedLayer('distant_rail_spine', railRoofConcrete, makeRailOuterMat(mats.roofConcrete)),
      buildInstancedLayer('distant_rail_parapet', railParapet, makeRailOuterMat(mats.ivoryStone ?? mats.concrete)),
      buildInstancedLayer('distant_rail_metal', railDarkMetal, makeRailOuterMat(mats.darkMetal)),
      buildInstancedLayer('distant_rail_silver', railSilver, makeRailOuterMat(mats.silverMetal)),
      buildInstancedLayer('distant_rail_ballast', railBallast, makeRailOuterMat(mats.plazaBorder)),
      buildInstancedLayer('distant_rail_gold', railGold, makeRailOuterMat(mats.archGoldTrim ?? mats.darkMetal)),
      buildInstancedLayer('distant_rail_grass', railGrass, makeRailOuterMat(mats.parkGrass)),
      buildInstancedLayer('distant_rail_station_lamps', railLamps, outerMats.lamp),
    ];
    for (const m of railLayers) if (m) railGroup.add(m);
    sprawlStaticGroup.add(railGroup);
  }
  parentGroup.add(sprawlStaticGroup);
  parentGroup.add(sprawlGroup);

  const _expDt = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - _expT0;
  const metropolitanStats = {
    urbanAreaKm2: Number(((activeOuterAreaM2 + coreAreaM2) / 1e6).toFixed(2)),
    outerAreaKm2: Number((activeOuterAreaM2 / 1e6).toFixed(2)),
    spanKmX: Number(((METRO_RX * 2) / 1000).toFixed(2)),
    spanKmZ: Number(((METRO_RZ * 2) / 1000).toFixed(2)),
    nearDynamicBuildings: nearDynamicBuildingCount,
    farShellParcels: farShellParcelCount,
    virtualFrontages: nearDynamicBuildingCount + virtualBuildingEquivalent,
    landmarkTowers: landmarkTowerCount,
    farShellDrawCalls: farDrawCalls,
    dynamicSectorCount: dynamicLodSectors.length,
    buildMs: Math.round(_expDt),
  };

  return { plotFillers, dynamicLodSectors, materializeLazyProxies, metropolitanStats };
}
