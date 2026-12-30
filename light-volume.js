// Runtime loader & WebGPU TSL shader evaluator for offline path-traced `.lightvol`
// sparse 6-directional (Valve Ambient Cube) + dynamic circuit-decoupled GI volumes.
//
// Keeps 100% of dynamic circuit switching, 24-hour occupancy curves, and weather dimming
// in JS (`atmosphere.js`) without modifying any `.glb` or tying assets to Blender.

import * as THREE from 'three/webgpu';
import {
  Fn,
  If,
  cameraPosition,
  clamp,
  dot,
  float,
  floor,
  int,
  ivec2,
  ivec3,
  ivec4,
  materialColor,
  materialEmissive,
  max,
  mix,
  normalWorld,
  normalize,
  positionWorld,
  smoothstep,
  textureLoad,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';

const IND_TEX_W = 512;
const ATLAS_BRICKS_PER_ROW = 20;
const ATLAS_TEXELS_PER_BRICK = 64 * 3; // 192 RGBA8 texels per 4x4x4 brick
const ATLAS_TEX_W = ATLAS_BRICKS_PER_ROW * ATLAS_TEXELS_PER_BRICK; // 3840 (<= 4096 WebGPU limit)

const _assetPromiseCache = new Map();
const _warmWhite = new THREE.Color(0xfff5e6);
const _tmpCircuitCol = new THREE.Color();

// Live-tunable global indoor GI uniforms (driven in real time by the Indoor GI Debug UI panel
// at 60 FPS with zero shader recompilation!).
export const INDOOR_GI_DEFAULTS = Object.freeze({
  strength: 2.35,     // Overall room brightness multiplier
  omniFill: 0.7,      // Multi-bounce room-filling omnidirectional radiosity tail
  dirContrast: 0.72,  // 6-face Valve Ambient Cube directional shading & under-desk shadow contrast
  exposure: 7,        // Shadow/midtone room exposure gain
  shoulder: 4.6,      // Soft-knee highlight compression (higher = more even room fill, lower = hotter lamp wash)
  ceilingLift: 0.4,   // Upward diffuser spill onto ceilings (-Y normal) around ceiling fixtures
  celThresh: 0.07,    // Cel-Anime window glow onset threshold (`uRoomGlowLo`)
});

export const indoorGiUniforms = {
  uStrength: uniform(INDOOR_GI_DEFAULTS.strength),
  uOmniFill: uniform(INDOOR_GI_DEFAULTS.omniFill),
  uDirContrast: uniform(INDOOR_GI_DEFAULTS.dirContrast),
  uExposure: uniform(INDOOR_GI_DEFAULTS.exposure),
  uShoulder: uniform(INDOOR_GI_DEFAULTS.shoulder),
  uCeilingLift: uniform(INDOOR_GI_DEFAULTS.ceilingLift),
};

export function getIndoorGiParams(animeUniforms = null) {
  return {
    strength: +indoorGiUniforms.uStrength.value.toFixed(3),
    omniFill: +indoorGiUniforms.uOmniFill.value.toFixed(3),
    dirContrast: +indoorGiUniforms.uDirContrast.value.toFixed(3),
    exposure: +indoorGiUniforms.uExposure.value.toFixed(2),
    shoulder: +indoorGiUniforms.uShoulder.value.toFixed(2),
    ceilingLift: +indoorGiUniforms.uCeilingLift.value.toFixed(3),
    celThresh: animeUniforms?.uRoomGlowLo
      ? +animeUniforms.uRoomGlowLo.value.toFixed(3)
      : INDOOR_GI_DEFAULTS.celThresh,
  };
}

export function setIndoorGiParams(partial = {}, animeUniforms = null) {
  if (typeof partial.strength === 'number') indoorGiUniforms.uStrength.value = partial.strength;
  if (typeof partial.omniFill === 'number') indoorGiUniforms.uOmniFill.value = partial.omniFill;
  if (typeof partial.dirContrast === 'number') indoorGiUniforms.uDirContrast.value = partial.dirContrast;
  if (typeof partial.exposure === 'number') indoorGiUniforms.uExposure.value = partial.exposure;
  if (typeof partial.shoulder === 'number') indoorGiUniforms.uShoulder.value = partial.shoulder;
  if (typeof partial.ceilingLift === 'number') indoorGiUniforms.uCeilingLift.value = partial.ceilingLift;
  if (typeof partial.celThresh === 'number' && animeUniforms?.uRoomGlowLo) {
    animeUniforms.uRoomGlowLo.value = partial.celThresh;
    if (animeUniforms.uRoomGlowHi) {
      animeUniforms.uRoomGlowHi.value = Math.max(partial.celThresh + 0.18, 0.52);
    }
  }
  return getIndoorGiParams(animeUniforms);
}

export function resetIndoorGiParams(animeUniforms = null) {
  return setIndoorGiParams(INDOOR_GI_DEFAULTS, animeUniforms);
}

function normalizeCircuitKey(name) {
  return String(name || '').replace(/_Web$/i, '').trim();
}

async function gunzipIfNeeded(arrayBuffer) {
  const u8 = new Uint8Array(arrayBuffer);
  if (u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b) {
    if (typeof DecompressionStream !== 'undefined') {
      const ds = new DecompressionStream('gzip');
      const stream = new Blob([u8]).stream().pipeThrough(ds);
      return await new Response(stream).arrayBuffer();
    }
    const zlibSpec = `node:${'zlib'}`;
    const zlib = await import(/* @vite-ignore */ zlibSpec);
    const out = zlib.gunzipSync(u8);
    return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
  }
  return arrayBuffer;
}

/**
 * Decode a `.lightvol` container into shared GPU `indTex` and `atlasTex` 2D DataTextures.
 * Uses standard 2D `RGBA8` `DataTexture`s + `textureLoad` (0 sampler bindings, 0 WebGPU
 * `Data3DTexture` cross-binding conflicts across multiple buildings).
 */
export function parseLightVolumeBuffer(rawBuffer) {
  const u8 = new Uint8Array(rawBuffer);
  const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
  if (magic !== 'LVOL') {
    throw new Error(`Invalid .lightvol header magic: ${magic}`);
  }
  const view = new DataView(rawBuffer);
  const jsonLen = view.getUint32(4, true);
  const metaJson = new TextDecoder().decode(u8.subarray(8, 8 + jsonLen));
  const meta = JSON.parse(metaJson);

  const [gridW, gridH, gridD] = meta.grid;
  const numBricks = meta.numBricks >>> 0;
  const gridCells = gridW * gridH * gridD;
  const totalProbes = numBricks * 64;

  const indByteOffset = 8 + jsonLen;
  const planarByteOffset = indByteOffset + gridCells * 4;

  const indTexH = Math.max(1, Math.ceil(gridCells / IND_TEX_W));
  const indRgba = new Uint8Array(IND_TEX_W * indTexH * 4);
  for (let i = 0; i < gridCells; i++) {
    const bId = view.getUint32(indByteOffset + i * 4, true);
    if (bId === 0) continue;
    const dst = i * 4;
    indRgba[dst] = bId & 0xff;
    indRgba[dst + 1] = (bId >>> 8) & 0xff;
    indRgba[dst + 2] = (bId >>> 16) & 0xff;
    indRgba[dst + 3] = 255;
  }
  const indTex = new THREE.DataTexture(indRgba, IND_TEX_W, indTexH, THREE.RGBAFormat, THREE.UnsignedByteType);
  indTex.minFilter = THREE.NearestFilter;
  indTex.magFilter = THREE.NearestFilter;
  indTex.wrapS = THREE.ClampToEdgeWrapping;
  indTex.wrapT = THREE.ClampToEdgeWrapping;
  indTex.colorSpace = THREE.NoColorSpace;
  indTex.flipY = false;
  indTex.generateMipmaps = false;
  indTex.needsUpdate = true;

  const atlasTexH = Math.max(1, Math.ceil(numBricks / ATLAS_BRICKS_PER_ROW));
  const atlasRgba = new Uint8Array(ATLAS_TEX_W * atlasTexH * 4);

  const ch0 = planarByteOffset + 0 * totalProbes;
  const ch1 = planarByteOffset + 1 * totalProbes;
  const ch2 = planarByteOffset + 2 * totalProbes;
  const ch3 = planarByteOffset + 3 * totalProbes;
  const ch4 = planarByteOffset + 4 * totalProbes;
  const ch5 = planarByteOffset + 5 * totalProbes;
  const ch6 = planarByteOffset + 6 * totalProbes;
  const ch7 = planarByteOffset + 7 * totalProbes;
  const ch8 = planarByteOffset + 8 * totalProbes;
  const ch9 = planarByteOffset + 9 * totalProbes;
  const ch10 = planarByteOffset + 10 * totalProbes;
  const ch11 = planarByteOffset + 11 * totalProbes;

  for (let bi = 0; bi < numBricks; bi++) {
    const row = (bi / ATLAS_BRICKS_PER_ROW) | 0;
    const brickColBase = (bi - row * ATLAS_BRICKS_PER_ROW) * ATLAS_TEXELS_PER_BRICK;
    const rowBase = row * ATLAS_TEX_W + brickColBase;
    const probeBase = bi * 64;

    for (let local = 0; local < 64; local++) {
      const pi = probeBase + local;
      const dst = (rowBase + local * 3) * 4;

      atlasRgba[dst] = u8[ch0 + pi];
      atlasRgba[dst + 1] = u8[ch1 + pi];
      atlasRgba[dst + 2] = u8[ch2 + pi];
      atlasRgba[dst + 3] = u8[ch3 + pi];

      atlasRgba[dst + 4] = u8[ch4 + pi];
      atlasRgba[dst + 5] = u8[ch5 + pi];
      atlasRgba[dst + 6] = u8[ch6 + pi];
      atlasRgba[dst + 7] = u8[ch7 + pi];

      atlasRgba[dst + 8] = u8[ch8 + pi];
      atlasRgba[dst + 9] = u8[ch9 + pi];
      atlasRgba[dst + 10] = u8[ch10 + pi];
      atlasRgba[dst + 11] = u8[ch11 + pi];
    }
  }

  const atlasTex = new THREE.DataTexture(atlasRgba, ATLAS_TEX_W, atlasTexH, THREE.RGBAFormat, THREE.UnsignedByteType);
  atlasTex.minFilter = THREE.NearestFilter;
  atlasTex.magFilter = THREE.NearestFilter;
  atlasTex.wrapS = THREE.ClampToEdgeWrapping;
  atlasTex.wrapT = THREE.ClampToEdgeWrapping;
  atlasTex.colorSpace = THREE.NoColorSpace;
  atlasTex.flipY = false;
  atlasTex.generateMipmaps = false;
  atlasTex.needsUpdate = true;

  const circuitMap = new Map();
  (meta.circuits || []).forEach((cName, idx) => {
    circuitMap.set(cName, idx);
    circuitMap.set(normalizeCircuitKey(cName), idx);
  });

  const receiverSet = new Set(meta.receivers || []);
  const receiverNormSet = new Set((meta.receivers || []).map(normalizeCircuitKey));

  return {
    meta,
    indTex,
    atlasTex,
    circuitMap,
    receiverSet,
    receiverNormSet,
  };
}

export function prefetchLightVolume(url) {
  if (!url) return null;
  if (!_assetPromiseCache.has(url)) {
    const p = fetch(url)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
        return res.arrayBuffer();
      })
      .then(gunzipIfNeeded)
      .then(parseLightVolumeBuffer);
    _assetPromiseCache.set(url, p);
  }
  return _assetPromiseCache.get(url);
}

function buildLightVolumeIrradianceNode(volAsset, uInvMat, circuitLUT) {
  const { meta, indTex, atlasTex } = volAsset;
  const [gridW, gridH, gridD] = meta.grid;
  const probeW = gridW * 4;
  const probeH = gridH * 4;
  const probeD = gridD * 4;
  const gridHW = gridH * gridW;

  const vBoxMin = vec3(meta.boxMin[0], meta.boxMin[1], meta.boxMin[2]);
  const vPitch = vec3(meta.pitch[0], meta.pitch[1], meta.pitch[2]);
  const fMaxIrr = float(meta.maxIrradiance);

  // Returns ivec4(col0, row, packedWZ, c0)
  const resolveProbeHeader = Fn(([px, py, pz]) => {
    const inB = px.greaterThanEqual(int(0))
      .and(px.lessThan(int(probeW)))
      .and(py.greaterThanEqual(int(0)))
      .and(py.lessThan(int(probeH)))
      .and(pz.greaterThanEqual(int(0)))
      .and(pz.lessThan(int(probeD)));

    const outCol0 = int(-1).toVar();
    const outRow = int(0).toVar();
    const outPackedWZ = int(0).toVar();
    const outC0 = int(255).toVar();

    If(inB, () => {
      const bx = px.shiftRight(int(2));
      const by = py.shiftRight(int(2));
      const bz = pz.shiftRight(int(2));
      const flatBrick = bz.mul(int(gridHW)).add(by.mul(int(gridW))).add(bx).toConst();
      const indY = flatBrick.shiftRight(int(9));
      const indX = flatBrick.bitAnd(int(511));
      const indS = textureLoad(indTex, ivec2(indX, indY)).toConst();
      const bId = int(
        floor(indS.r.mul(255.0).add(0.5))
          .add(floor(indS.g.mul(255.0).add(0.5)).mul(256.0))
          .add(floor(indS.b.mul(255.0).add(0.5)).mul(65536.0)),
      ).toConst();

      If(bId.greaterThan(int(0)), () => {
        const lx = px.bitAnd(int(3));
        const ly = py.bitAnd(int(3));
        const lz = pz.bitAnd(int(3));
        const localIdx = lz.shiftLeft(int(4)).add(ly.shiftLeft(int(2))).add(lx);
        const bZero = bId.sub(int(1)).toConst();
        const row = bZero.div(int(ATLAS_BRICKS_PER_ROW)).toConst();
        const col0 = bZero.sub(row.mul(int(ATLAS_BRICKS_PER_ROW)))
          .mul(int(ATLAS_TEXELS_PER_BRICK))
          .add(localIdx.mul(int(3)))
          .toConst();

        const t2 = textureLoad(atlasTex, ivec2(col0.add(int(2)), row)).toConst();
        const wz = int(floor(t2.a.mul(255.0).add(0.5))).toConst();
        If(wz.bitAnd(int(15)).greaterThan(int(0)), () => {
          const t1 = textureLoad(atlasTex, ivec2(col0.add(int(1)), row)).toConst();
          outCol0.assign(col0);
          outRow.assign(row);
          outPackedWZ.assign(wz);
          outC0.assign(int(floor(t1.b.mul(255.0).add(0.5))));
        });
      });
    });

    return ivec4(outCol0, outRow, outPackedWZ, outC0);
  });

  const evalProbeRadiance = Fn(([col0, row, packedWZ, c0, nLocal, nSq]) => {
    const rad = vec3(0.0).toVar();

    If(c0.lessThan(int(255)), () => {
      const t0 = textureLoad(atlasTex, ivec2(col0, row)).toConst();
      const t1 = textureLoad(atlasTex, ivec2(col0.add(int(1)), row)).toConst();
      const t2 = textureLoad(atlasTex, ivec2(col0.add(int(2)), row)).toConst();
      const c1 = int(floor(t1.a.mul(255.0).add(0.5))).toConst();
      const w1 = float(packedWZ.shiftRight(int(4))).div(15.0);

      const ex = nLocal.x.greaterThanEqual(0.0).select(t0.r, t0.g);
      const ey = nLocal.y.greaterThanEqual(0.0).select(t0.b, t0.a);
      const ez = nLocal.z.greaterThanEqual(0.0).select(t1.r, t1.g);
      const dirIrr = nSq.x.mul(ex.mul(ex))
        .add(nSq.y.mul(ey.mul(ey)))
        .add(nSq.z.mul(ez.mul(ez)))
        .mul(fMaxIrr);

      // Omnidirectional infinite-bounce room radiosity fill + ceiling diffuser spill
      const omniIrr = t0.r.mul(t0.r)
        .add(t0.g.mul(t0.g))
        .add(t0.b.mul(t0.b))
        .add(t0.a.mul(t0.a))
        .add(t1.r.mul(t1.r))
        .add(t1.g.mul(t1.g))
        .mul(fMaxIrr.div(6.0));
      const ceilFactor = clamp(nLocal.y.negate(), 0.0, 1.0);
      const effIrr = dirIrr.mul(indoorGiUniforms.uDirContrast)
        .add(omniIrr.mul(indoorGiUniforms.uOmniFill.add(ceilFactor.mul(indoorGiUniforms.uCeilingLift))));

      // Live soft-shoulder indoor exposure curve
      const mappedIrr = effIrr.mul(indoorGiUniforms.uExposure)
        .div(float(1.0).add(effIrr.mul(indoorGiUniforms.uShoulder)));

      const live0 = textureLoad(circuitLUT, ivec2(c0, int(0))).rgb;
      const live1 = textureLoad(circuitLUT, ivec2(c1, int(0))).rgb;
      const srcCol = mix(live0, live1, w1);

      rad.assign(srcCol.mul(t2.rgb).mul(mappedIrr));
    });

    return rad;
  });

  return Fn(() => {
    const toCam = normalize(cameraPosition.sub(positionWorld));
    const nW = normalize(normalWorld);
    const facingSign = dot(nW, toCam).greaterThanEqual(0.0).select(float(1.0), float(-1.0));
    const airNormalWorld = nW.mul(facingSign);

    const surfLocal = uInvMat.mul(vec4(positionWorld, 1.0)).xyz.toConst();
    const nLocal = normalize(uInvMat.mul(vec4(airNormalWorld, 0.0)).xyz).toConst();
    const nSq = nLocal.mul(nLocal).toConst();

    const sampleLocal = surfLocal.add(nLocal.mul(0.24)).toConst();
    const gridCoord = sampleLocal.sub(vBoxMin).div(vPitch).sub(0.5).toConst();
    const baseP = floor(gridCoord).toConst();
    const frac = clamp(gridCoord.sub(baseP), 0.0, 1.0).toConst();
    const oneMinus = vec3(1.0).sub(frac).toConst();
    const baseI = ivec3(baseP).toConst();

    const headers = [];
    const triWeights = [];
    const planeWeights = [];
    const anchorZone = int(0).toVar();
    const anchorC0 = int(255).toVar();
    const bestScore = float(-1.0).toVar();

    for (let k = 0; k < 8; k++) {
      const dx = k & 1;
      const dy = (k >> 1) & 1;
      const dz = (k >> 2) & 1;
      const hdr = resolveProbeHeader(
        baseI.x.add(int(dx)),
        baseI.y.add(int(dy)),
        baseI.z.add(int(dz)),
      ).toConst();

      const wx = dx ? frac.x : oneMinus.x;
      const wy = dy ? frac.y : oneMinus.y;
      const wz = dz ? frac.z : oneMinus.z;
      const tw = wx.mul(wy).mul(wz).toConst();

      const pCenter = vBoxMin.add(baseP.add(vec3(dx + 0.5, dy + 0.5, dz + 0.5)).mul(vPitch));
      const pDist = dot(pCenter.sub(surfLocal), nLocal);
      const pw = smoothstep(-0.08, 0.04, pDist).toConst();

      const zone = hdr.z.bitAnd(int(15)).toConst();
      const score = tw.mul(pw.add(0.04));
      If(zone.greaterThan(int(0)).and(score.greaterThan(bestScore)), () => {
        bestScore.assign(score);
        anchorZone.assign(zone);
        anchorC0.assign(hdr.w);
      });

      headers.push(hdr);
      triWeights.push(tw);
      planeWeights.push(pw);
    }

    const accumLight = vec3(0.0).toVar();
    const accumWeight = float(0.0).toVar();

    If(anchorZone.greaterThan(int(0)), () => {
      for (let k = 0; k < 8; k++) {
        const hdr = headers[k];
        const zone = hdr.z.bitAnd(int(15));
        const sameRoomOrCircuit = zone.equal(anchorZone).or(
          anchorC0.lessThan(int(255)).and(hdr.w.equal(anchorC0)).and(planeWeights[k].greaterThan(0.10)),
        );
        If(sameRoomOrCircuit, () => {
          const w = triWeights[k].mul(max(planeWeights[k], float(0.02))).toConst();
          const rad = evalProbeRadiance(hdr.x, hdr.y, hdr.z, hdr.w, nLocal, nSq);
          accumLight.addAssign(rad.mul(w));
          accumWeight.addAssign(w);
        });
      }
    });

    return accumWeight.greaterThan(1e-5).select(accumLight.div(accumWeight), vec3(0.0));
  })();
}

export function attachBakedLightVolumeToEntry(entry, volAsset) {
  if (!entry?.group || !volAsset) return null;
  if (entry.bakedLightVol) return entry.bakedLightVol;

  entry.group.updateMatrixWorld(true);
  const invMat = new THREE.Matrix4().copy(entry.group.matrixWorld).invert();
  const uInvMat = uniform(invMat);

  const lutData = new Float32Array(256 * 4);
  const circuitLUT = new THREE.DataTexture(lutData, 256, 1, THREE.RGBAFormat, THREE.FloatType);
  circuitLUT.minFilter = THREE.NearestFilter;
  circuitLUT.magFilter = THREE.NearestFilter;
  circuitLUT.wrapS = THREE.ClampToEdgeWrapping;
  circuitLUT.wrapT = THREE.ClampToEdgeWrapping;
  circuitLUT.colorSpace = THREE.NoColorSpace;
  circuitLUT.flipY = false;
  circuitLUT.generateMipmaps = false;
  circuitLUT.needsUpdate = true;

  const irradianceNode = buildLightVolumeIrradianceNode(volAsset, uInvMat, circuitLUT);
  const boosts = volAsset.meta.materialBoosts || {};
  const nodeByBoostKey = new Map();

  const getEmissiveNodeForBoost = (boostVal) => {
    const key = boostVal.toFixed(3);
    if (!nodeByBoostKey.has(key)) {
      const uMatBoost = uniform(boostVal);
      const totalGain = indoorGiUniforms.uStrength.mul(uMatBoost);
      const node = materialColor.rgb.mul(irradianceNode.mul(totalGain)).add(materialEmissive);
      nodeByBoostKey.set(key, node);
    }
    return nodeByBoostKey.get(key);
  };

  const isReceiver = (matName) => {
    if (!matName) return false;
    return volAsset.receiverSet.has(matName) || volAsset.receiverNormSet.has(normalizeCircuitKey(matName));
  };

  const clonedMatCache = new Map();
  const cloneAndBindReceiver = (mat) => {
    if (!mat || !isReceiver(mat.name)) return mat;
    if (clonedMatCache.has(mat)) return clonedMatCache.get(mat);
    const cloned = mat.clone();
    const normName = normalizeCircuitKey(cloned.name);
    const boost = boosts[cloned.name] ?? boosts[normName] ?? 1.0;
    cloned.emissiveNode = getEmissiveNodeForBoost(boost);
    const cacheTag = `pt-lvol-${entry.ticket ?? 0}-${boost.toFixed(2)}`;
    const prevKeyFn = Object.prototype.hasOwnProperty.call(cloned, 'customProgramCacheKey')
      ? cloned.customProgramCacheKey
      : null;
    cloned.customProgramCacheKey = function customProgramCacheKey() {
      const base = prevKeyFn
        ? prevKeyFn.call(this)
        : (Object.getPrototypeOf(this)?.customProgramCacheKey?.call(this) ?? '');
      return `${base}|${cacheTag}`;
    };
    cloned.needsUpdate = true;
    clonedMatCache.set(mat, cloned);
    return cloned;
  };

  entry.group.traverse((obj) => {
    if (!obj.isMesh || !obj.material) return;
    if (Array.isArray(obj.material)) {
      let changed = false;
      const nextMats = obj.material.map((m) => {
        const nm = cloneAndBindReceiver(m);
        if (nm !== m) changed = true;
        return nm;
      });
      if (changed) obj.material = nextMats;
    } else {
      const nm = cloneAndBindReceiver(obj.material);
      if (nm !== obj.material) obj.material = nm;
    }
  });

  entry.bakedLightVol = {
    volAsset,
    uInvMat,
    lutData,
    circuitLUT,
    clonedMaterials: [...clonedMatCache.values()],
    lastSig: undefined,
    lastMatWorldElems: new Float32Array(16),
  };
  return entry.bakedLightVol;
}

export function disposeEntryLightVolume(entry) {
  const bv = entry?.bakedLightVol;
  if (!bv) return;
  bv.circuitLUT?.dispose();
  if (Array.isArray(bv.clonedMaterials)) {
    for (const m of bv.clonedMaterials) m?.dispose();
  }
  entry.bakedLightVol = null;
}

export function syncBakedLightVolumeCircuits(entry) {
  const bv = entry?.bakedLightVol;
  if (!bv) return;

  entry.group.updateMatrixWorld(true);
  const mw = entry.group.matrixWorld.elements;
  let moved = false;
  for (let i = 0; i < 16; i++) {
    if (Math.abs(mw[i] - bv.lastMatWorldElems[i]) > 1e-5) {
      moved = true;
      break;
    }
  }
  if (moved) {
    bv.lastMatWorldElems.set(mw);
    bv.uInvMat.value.copy(entry.group.matrixWorld).invert();
  }

  const lamps = entry.lampMaterials;
  if (!lamps || !lamps.length) return;

  let sig = '';
  for (let i = 0; i < lamps.length; i++) {
    sig += `${Math.round((lamps[i].emissiveIntensity ?? 0) * 20)},`;
  }
  if (sig === bv.lastSig) return;
  bv.lastSig = sig;

  const { lutData, circuitLUT, volAsset } = bv;
  lutData.fill(0);

  for (let i = 0; i < lamps.length; i++) {
    const mat = lamps[i];
    if (!mat) continue;
    const cid = volAsset.circuitMap.get(mat.name) ?? volAsset.circuitMap.get(normalizeCircuitKey(mat.name));
    if (cid === undefined || cid < 0 || cid >= 255) continue;

    const inten = mat.emissiveIntensity ?? 0;
    if (inten <= 0.02) continue;

    const scale = inten / 2.15;
    if (mat.emissive) {
      _tmpCircuitCol.copy(mat.emissive).lerp(_warmWhite, 0.25);
    } else {
      _tmpCircuitCol.setHex(0xfff1dc);
    }

    const base = cid * 4;
    lutData[base] = Math.max(lutData[base], _tmpCircuitCol.r * scale);
    lutData[base + 1] = Math.max(lutData[base + 1], _tmpCircuitCol.g * scale);
    lutData[base + 2] = Math.max(lutData[base + 2], _tmpCircuitCol.b * scale);
    lutData[base + 3] = 1.0;
  }

  circuitLUT.needsUpdate = true;
}
