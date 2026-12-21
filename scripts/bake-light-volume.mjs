#!/usr/bin/env node
// DCC-agnostic Offline Path-Tracing Light Volume Baker CLI.
// Reads ANY standard .glb (Blender, Rhino, Houdini, SketchUp, CAD, etc.) — without modifying
// the .glb or requiring Blender — extracts triangle geometry, linear PBR albedos, glass
// boundaries, and emissive circuit fixtures, runs the multi-threaded C++17 SAH-BVH Monte Carlo
// Path Tracer (`path_tracer_core.cpp`), and writes a compact gzipped `.lightvol.gz` asset
// containing 6-directional Ambient Cube GI + Top-2 dynamic circuit IDs + anti-bleed room zones.
//
// Usage:
//   node scripts/bake-light-volume.mjs --all
//   node scripts/bake-light-volume.mjs --input assets/the_stack.optimized.glb --output assets/the_stack.lightvol.gz

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

// Minimal browser globals required by Three.js GLTFLoader in Node
globalThis.window = globalThis;
globalThis.self = globalThis;

const MAT_OPAQUE = 0;
const MAT_EMITTER = 1;
const MAT_GLASS = 2;

const FLAG_RECEIVER = 1 << 0;
const FLAG_BARRIER = 1 << 1;

/**
 * Matches `classifyEmissiveMaterial` in `atmosphere.js` (+ generic PBR emissive fallback for
 * 3rd-party GLBs from other 3D tools). Dynamic on/off schedules remain 100% in `atmosphere.js`.
 */
function isEmissiveCircuitMaterial(mat) {
  if (!mat) return false;
  const name = mat.name || '';
  if (/^Emissive_(Baked|Realtime)_(Warm|Daylight|Cool)/i.test(name)) return true;
  if (/^Stack_Light_(Daylight|Warm)/i.test(name) || /^Stack_Mall_Glow/i.test(name)) return true;
  if (/^CeilingLight_(Daylight|Warm)_G\d+/i.test(name)) return true;
  if (/^PodiumCeilingLight_(Cool|Warm)/i.test(name)) return true;
  if (name === 'Stack_Ceiling_Slab') return false;
  // Generic DCC fallback: any material exported with strong emission (> 1.0) and non-black emissive color
  const em = mat.emissive;
  const emLum = em ? (0.2126 * em.r + 0.7152 * em.g + 0.0722 * em.b) : 0;
  return (mat.emissiveIntensity ?? 0) > 1.05 && emLum > 0.05;
}

function isGlassMaterial(mat) {
  if (!mat) return false;
  const name = mat.name || '';
  if ((mat.transmission ?? 0) > 0.2) return true;
  if (mat.transparent && (mat.opacity ?? 1.0) < 0.88) return true;
  if (/glass/i.test(name)) return true;
  return false;
}

function isIgnoredLandscapeMaterial(mat) {
  if (!mat) return false;
  const name = mat.name || '';
  return /(Foliage|Lawn|Ground|Track|Trunk)/i.test(name);
}

function isFurniturePropMaterial(mat) {
  if (!mat) return false;
  const name = mat.name || '';
  // Furniture occludes & bounces light rays (casting real under-desk soft shadows and warm wood bounce!)
  // but does NOT split a room into separate connectivity zones.
  return /(Desk|Chair|Table|Sofa|Furniture)/i.test(name);
}

function ensureCompiledCore() {
  const cppPath = path.join(__dirname, 'path_tracer_core.cpp');
  const binDir = path.join(os.tmpdir(), 'street-web-lightbaker');
  fs.mkdirSync(binDir, { recursive: true });
  const binPath = path.join(binDir, 'path_tracer_core');

  const cppStat = fs.statSync(cppPath);
  let needsBuild = !fs.existsSync(binPath);
  if (!needsBuild) {
    const binStat = fs.statSync(binPath);
    if (cppStat.mtimeMs > binStat.mtimeMs) needsBuild = true;
  }
  if (needsBuild) {
    console.log('[bake-lightvol] Compiling C++17 SAH-BVH Monte Carlo path tracer...');
    execFileSync(
      'clang++',
      ['-std=c++17', '-O3', '-ffast-math', '-pthread', cppPath, '-o', binPath],
      { stdio: 'inherit' },
    );
  }
  return binPath;
}

// Subdivide oversized emitter triangles (e.g. 114m luminous mall ceilings) to <= maxEdge metres
// so spatial local light NEE & 4m-bay flux density measurement work uniformly on any mesh topology.
function subdivideEmitterTri(p0, p1, p2, maxEdge, outList) {
  const d01 = p0.distanceTo(p1);
  const d12 = p1.distanceTo(p2);
  const d20 = p2.distanceTo(p0);
  const maxD = Math.max(d01, d12, d20);
  if (maxD <= maxEdge) {
    outList.push([p0.clone(), p1.clone(), p2.clone()]);
    return;
  }
  if (d01 >= d12 && d01 >= d20) {
    const m = p0.clone().add(p1).multiplyScalar(0.5);
    subdivideEmitterTri(p0, m, p2, maxEdge, outList);
    subdivideEmitterTri(m, p1, p2, maxEdge, outList);
  } else if (d12 >= d01 && d12 >= d20) {
    const m = p1.clone().add(p2).multiplyScalar(0.5);
    subdivideEmitterTri(p0, p1, m, maxEdge, outList);
    subdivideEmitterTri(p0, m, p2, maxEdge, outList);
  } else {
    const m = p2.clone().add(p0).multiplyScalar(0.5);
    subdivideEmitterTri(p0, p1, m, maxEdge, outList);
    subdivideEmitterTri(m, p1, p2, maxEdge, outList);
  }
}

export function denoiseLightVolumePayload(payload, gridW, gridH, gridD, numBricks) {
  const indBytes = gridW * gridH * gridD * 4;
  const totalProbes = numBricks * 64;
  const indView = new DataView(payload.buffer, payload.byteOffset, indBytes);
  const planar = new Uint8Array(payload.buffer, payload.byteOffset + indBytes, totalProbes * 12);

  const probeW = gridW * 4;
  const probeH = gridH * 4;
  const probeD = gridD * 4;

  // Map brickId (1..numBricks) -> brick coords (bx, by, bz)
  const brickCoords = new Int32Array(numBricks * 3);
  for (let bz = 0; bz < gridD; bz++) {
    for (let by = 0; by < gridH; by++) {
      for (let bx = 0; bx < gridW; bx++) {
        const cell = (bz * gridH + by) * gridW + bx;
        const bId = indView.getUint32(cell * 4, true);
        if (bId > 0 && bId <= numBricks) {
          const o = (bId - 1) * 3;
          brickCoords[o] = bx;
          brickCoords[o + 1] = by;
          brickCoords[o + 2] = bz;
        }
      }
    }
  }

  const lookupProbe = (px, py, pz) => {
    if (px < 0 || px >= probeW || py < 0 || py >= probeH || pz < 0 || pz >= probeD) return -1;
    const bx = px >> 2;
    const by = py >> 2;
    const bz = pz >> 2;
    const bId = indView.getUint32(((bz * gridH + by) * gridW + bx) * 4, true);
    if (bId === 0) return -1;
    const local = ((pz & 3) << 4) | ((py & 3) << 2) | (px & 3);
    return (bId - 1) * 64 + local;
  };

  // Pass 1: Zero out unlit/invalid probes cleanly so gzip compresses dark shafts/exteriors to ~0 bytes
  for (let pi = 0; pi < totalProbes; pi++) {
    const wz = planar[11 * totalProbes + pi];
    const zone = wz & 0x0f;
    const c0 = planar[6 * totalProbes + pi];
    const maxF = Math.max(
      planar[0 * totalProbes + pi],
      planar[1 * totalProbes + pi],
      planar[2 * totalProbes + pi],
      planar[3 * totalProbes + pi],
      planar[4 * totalProbes + pi],
      planar[5 * totalProbes + pi],
    );
    if (zone === 0 || c0 === 255 || maxF === 0) {
      for (let ch = 0; ch < 6; ch++) planar[ch * totalProbes + pi] = 0;
      planar[6 * totalProbes + pi] = 255;
      planar[7 * totalProbes + pi] = 255;
      planar[8 * totalProbes + pi] = 0;
      planar[9 * totalProbes + pi] = 0;
      planar[10 * totalProbes + pi] = 0;
      planar[11 * totalProbes + pi] = zone;
    }
  }

  // Pass 2: 2-iteration room-zone- & circuit-preserving 3D bilateral filter in linear irradiance space
  const srcIrr = new Uint8Array(totalProbes * 6);
  const srcBleed = new Uint8Array(totalProbes * 3);
  const dirs = [
    [1, 0, 0], [-1, 0, 0],
    [0, 1, 0], [0, -1, 0],
    [0, 0, 1], [0, 0, -1],
  ];

  // Pass 1.5: Inpaint skipped mid-room air pockets (`zone === 0` sandwiched between >=2 same-circuit lit probes)
  // so 4m-6m tall rooms have 100% continuous vertical & horizontal probe coverage from floor to ceiling.
  for (let fillIter = 0; fillIter < 3; fillIter++) {
    const fills = [];
    for (let bi = 0; bi < numBricks; bi++) {
      const bx0 = brickCoords[bi * 3] << 2;
      const by0 = brickCoords[bi * 3 + 1] << 2;
      const bz0 = brickCoords[bi * 3 + 2] << 2;
      for (let local = 0; local < 64; local++) {
        const pi = bi * 64 + local;
        if ((planar[11 * totalProbes + pi] & 0x0f) !== 0) continue;
        const px = bx0 | (local & 3);
        const py = by0 | ((local >> 2) & 3);
        const pz = bz0 | ((local >> 4) & 3);

        const nbs = [];
        for (let d = 0; d < 6; d++) {
          const nj = lookupProbe(px + dirs[d][0], py + dirs[d][1], pz + dirs[d][2]);
          if (nj < 0) continue;
          const nz = planar[11 * totalProbes + nj] & 0x0f;
          const nc0 = planar[6 * totalProbes + nj];
          if (nz > 0 && nc0 < 255) nbs.push(nj);
        }
        if (nbs.length < 2) continue;

        // Check if majority/at least 2 neighbors share the exact same primary circuit c0
        let matchC0 = 255;
        let matchZone = 0;
        let matchCount = 0;
        for (let a = 0; a < nbs.length; a++) {
          const candC = planar[6 * totalProbes + nbs[a]];
          let cnt = 0;
          for (let b = 0; b < nbs.length; b++) {
            if (planar[6 * totalProbes + nbs[b]] === candC) cnt++;
          }
          if (cnt >= 2 && cnt > matchCount) {
            matchCount = cnt;
            matchC0 = candC;
            matchZone = planar[11 * totalProbes + nbs[a]] & 0x0f;
          }
        }
        if (matchCount < 2 || matchC0 === 255) continue;

        const fSum = [0, 0, 0, 0, 0, 0];
        const bSum = [0, 0, 0];
        let c1Pick = matchC0;
        let w1Sum = 0;
        for (const nj of nbs) {
          if (planar[6 * totalProbes + nj] !== matchC0) continue;
          for (let f = 0; f < 6; f++) {
            const v = planar[f * totalProbes + nj] / 255.0;
            fSum[f] += v * v;
          }
          for (let c = 0; c < 3; c++) bSum[c] += planar[(8 + c) * totalProbes + nj];
          c1Pick = planar[7 * totalProbes + nj];
          w1Sum += planar[11 * totalProbes + nj] >> 4;
        }
        fills.push({ pi, matchC0, c1Pick, matchZone, matchCount, fSum, bSum, w1Sum });
      }
    }
    if (!fills.length) break;
    for (const item of fills) {
      const { pi, matchC0, c1Pick, matchZone, matchCount, fSum, bSum, w1Sum } = item;
      for (let f = 0; f < 6; f++) {
        planar[f * totalProbes + pi] = Math.min(255, Math.round(Math.sqrt(fSum[f] / matchCount) * 255));
      }
      planar[6 * totalProbes + pi] = matchC0;
      planar[7 * totalProbes + pi] = c1Pick;
      for (let c = 0; c < 3; c++) {
        planar[(8 + c) * totalProbes + pi] = Math.min(255, Math.round(bSum[c] / matchCount));
      }
      const w1Q = Math.min(15, Math.round(w1Sum / matchCount));
      planar[11 * totalProbes + pi] = (w1Q << 4) | (matchZone & 0x0f);
    }
  }

  for (let iter = 0; iter < 2; iter++) {
    srcIrr.set(planar.subarray(0, totalProbes * 6));
    srcBleed.set(planar.subarray(8 * totalProbes, 11 * totalProbes));

    for (let bi = 0; bi < numBricks; bi++) {
      const bx0 = brickCoords[bi * 3] << 2;
      const by0 = brickCoords[bi * 3 + 1] << 2;
      const bz0 = brickCoords[bi * 3 + 2] << 2;

      for (let local = 0; local < 64; local++) {
        const pi = bi * 64 + local;
        const zone = planar[11 * totalProbes + pi] & 0x0f;
        const c0 = planar[6 * totalProbes + pi];
        if (zone === 0 || c0 === 255) continue;

        const px = bx0 | (local & 3);
        const py = by0 | ((local >> 2) & 3);
        const pz = bz0 | ((local >> 4) & 3);

        let wSum = 2.0;
        const fAcc = [0, 0, 0, 0, 0, 0];
        const bAcc = [0, 0, 0];
        for (let f = 0; f < 6; f++) {
          const v = srcIrr[f * totalProbes + pi] / 255.0;
          fAcc[f] = (v * v) * 2.0;
        }
        for (let c = 0; c < 3; c++) bAcc[c] = srcBleed[c * totalProbes + pi] * 2.0;

        for (let d = 0; d < 6; d++) {
          const nj = lookupProbe(px + dirs[d][0], py + dirs[d][1], pz + dirs[d][2]);
          if (nj < 0) continue;
          if ((planar[11 * totalProbes + nj] & 0x0f) !== zone) continue;
          if (planar[6 * totalProbes + nj] !== c0) continue;
          wSum += 1.0;
          for (let f = 0; f < 6; f++) {
            const v = srcIrr[f * totalProbes + nj] / 255.0;
            fAcc[f] += v * v;
          }
          for (let c = 0; c < 3; c++) bAcc[c] += srcBleed[c * totalProbes + nj];
        }

        if (wSum > 2.0) {
          for (let f = 0; f < 6; f++) {
            const sq = Math.sqrt(Math.max(0, Math.min(1, fAcc[f] / wSum)));
            // Quantize to 2-unit steps on 8-bit sqrt scale (<0.8% visual delta, huge LZ77 compression win)
            const q = Math.min(255, Math.round((sq * 255.0) / 2) * 2);
            planar[f * totalProbes + pi] = q;
          }
          for (let c = 0; c < 3; c++) {
            const q = Math.min(255, Math.round((bAcc[c] / wSum) / 4) * 4);
            planar[(8 + c) * totalProbes + pi] = q;
          }
        } else {
          for (let f = 0; f < 6; f++) {
            planar[f * totalProbes + pi] = Math.min(255, Math.round(planar[f * totalProbes + pi] / 2) * 2);
          }
          for (let c = 0; c < 3; c++) {
            planar[(8 + c) * totalProbes + pi] = Math.min(255, Math.round(planar[(8 + c) * totalProbes + pi] / 4) * 4);
          }
        }
      }
    }
  }
}

export async function bakeGlbLightVolume({
  inputPath,
  outputPath,
  receiverRegex = null,
  pitchXZ = 0.65,
  pitchY = 0.80,
  raysPerFace = 64,
  maxBounces = 2,
  maxBricks = 62000,
  materialBoosts = {},
}) {
  const t0 = performance.now();
  const coreBin = ensureCompiledCore();

  await MeshoptDecoder.ready;
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);

  const absIn = path.resolve(ROOT, inputPath);
  const absOut = path.resolve(ROOT, outputPath);
  console.log(`\n[bake-lightvol] Loading GLB: ${path.relative(ROOT, absIn)}`);
  const raw = fs.readFileSync(absIn);
  const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  const gltf = await new Promise((resolve, reject) => loader.parse(ab, '', resolve, reject));
  gltf.scene.updateMatrixWorld(true);

  const circuitNameToId = new Map();
  const circuits = [];
  const receiverMatNames = new Set();

  // First pass: discover emitter circuits & emissive bounding box (for automatic receiver fallback)
  const emissiveBox = new THREE.Box3();
  const _v0 = new THREE.Vector3();
  const _v1 = new THREE.Vector3();
  const _v2 = new THREE.Vector3();
  const _e1 = new THREE.Vector3();
  const _e2 = new THREE.Vector3();

  gltf.scene.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry?.attributes?.position) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    const pos = obj.geometry.attributes.position;
    const idx = obj.geometry.index;
    const registerEmMat = (mat, start, count) => {
      if (!isEmissiveCircuitMaterial(mat)) return;
      const name = mat.name || `Circuit_${circuits.length}`;
      if (!circuitNameToId.has(name)) {
        circuitNameToId.set(name, circuits.length);
        circuits.push(name);
      }
      const step = Math.max(3, Math.floor(count / 600) * 3);
      for (let k = start; k < start + count; k += step) {
        const vi = idx ? idx.getX(k) : k;
        _v0.fromBufferAttribute(pos, vi).applyMatrix4(obj.matrixWorld);
        emissiveBox.expandByPoint(_v0);
      }
    };
    if (Array.isArray(obj.material) && obj.geometry.groups?.length) {
      for (const g of obj.geometry.groups) registerEmMat(mats[g.materialIndex], g.start, g.count);
    } else {
      registerEmMat(mats[0], 0, idx ? idx.count : pos.count);
    }
  });

  if (circuits.length === 0) {
    throw new Error(`No emissive circuit materials found in ${inputPath}`);
  }
  if (circuits.length > 254) {
    throw new Error(`Too many emissive circuits (${circuits.length} > 254) in ${inputPath}`);
  }

  // Second pass: extract all triangles & measure local emitter area density per 4m architectural bay
  // so small downlight globes (0.14 m^2/bay) and full luminous ceilings (16 m^2/bay) both deliver
  // physically balanced room illuminance!
  const rawTris = [];
  const circuitAreaSum = new Float64Array(circuits.length);
  const circuitBaySets = Array.from({ length: circuits.length }, () => new Set());
  const subTrisScratch = [];

  const isReceiverMat = (mat) => {
    if (!mat || isEmissiveCircuitMaterial(mat) || isGlassMaterial(mat) || isIgnoredLandscapeMaterial(mat)) {
      return false;
    }
    const name = mat.name || '';
    if (receiverRegex) return receiverRegex.test(name);
    // Generic DCC-agnostic rule: any opaque interior/structural material (excluding dark window shadowboxes / exterior frames if named)
    return !/Shadowbox|Louvre/i.test(name);
  };

  gltf.scene.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry?.attributes?.position) return;
    const pos = obj.geometry.attributes.position;
    const idx = obj.geometry.index;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];

    const processRange = (mat, start, count) => {
      if (!mat || isIgnoredLandscapeMaterial(mat)) return;
      const name = mat.name || '';
      const isEm = isEmissiveCircuitMaterial(mat);
      const isGl = !isEm && isGlassMaterial(mat);
      const isRec = !isEm && !isGl && isReceiverMat(mat);
      if (isRec) receiverMatNames.add(name);

      const matType = isEm ? MAT_EMITTER : (isGl ? MAT_GLASS : MAT_OPAQUE);
      const circuitId = isEm ? circuitNameToId.get(name) : 0xffff;
      let flags = 0;
      if (isRec) flags |= FLAG_RECEIVER;
      if (!isEm && !isFurniturePropMaterial(mat)) flags |= FLAG_BARRIER;

      // Clamp diffuse bounce albedo to physical architectural range [0.04, 0.85]
      const col = mat.color ?? new THREE.Color(0.75, 0.75, 0.75);
      const albR = Math.min(0.85, Math.max(0.03, col.r));
      const albG = Math.min(0.85, Math.max(0.03, col.g));
      const albB = Math.min(0.85, Math.max(0.03, col.b));

      for (let k = start; k + 2 < start + count; k += 3) {
        const i0 = idx ? idx.getX(k) : k;
        const i1 = idx ? idx.getX(k + 1) : k + 1;
        const i2 = idx ? idx.getX(k + 2) : k + 2;
        _v0.fromBufferAttribute(pos, i0).applyMatrix4(obj.matrixWorld);
        _v1.fromBufferAttribute(pos, i1).applyMatrix4(obj.matrixWorld);
        _v2.fromBufferAttribute(pos, i2).applyMatrix4(obj.matrixWorld);

        if (isEm) {
          subTrisScratch.length = 0;
          subdivideEmitterTri(_v0, _v1, _v2, 3.8, subTrisScratch);
          for (const [p0, p1, p2] of subTrisScratch) {
            const area = _e1.subVectors(p1, p0).cross(_e2.subVectors(p2, p0)).length() * 0.5;
            if (area < 1e-6) continue;
            circuitAreaSum[circuitId] += area;
            const cx = (p0.x + p1.x + p2.x) / 3;
            const cy = (p0.y + p1.y + p2.y) / 3;
            const cz = (p0.z + p1.z + p2.z) / 3;
            circuitBaySets[circuitId].add(`${Math.floor(cx / 4)},${Math.floor(cy / 4)},${Math.floor(cz / 4)}`);
            rawTris.push({
              v0: [p0.x, p0.y, p0.z],
              v1: [p1.x, p1.y, p1.z],
              v2: [p2.x, p2.y, p2.z],
              albedo: [albR, albG, albB],
              circuitId,
              matType,
              flags,
            });
          }
        } else {
          const area = _e1.subVectors(_v1, _v0).cross(_e2.subVectors(_v2, _v0)).length() * 0.5;
          if (area < 1e-6) continue;
          rawTris.push({
            v0: [_v0.x, _v0.y, _v0.z],
            v1: [_v1.x, _v1.y, _v1.z],
            v2: [_v2.x, _v2.y, _v2.z],
            albedo: [albR, albG, albB],
            circuitId,
            matType,
            flags,
          });
        }
      }
    };

    if (Array.isArray(obj.material) && obj.geometry.groups?.length) {
      for (const g of obj.geometry.groups) processRange(mats[g.materialIndex], g.start, g.count);
    } else {
      processRange(mats[0], 0, idx ? idx.count : pos.count);
    }
  });

  // Radiometric luminous-flux calibration per circuit:
  // Target standard bay emitter coverage refRho = 0.22 (e.g. 3.5 m^2 lamp panel in a 16 m^2 4m bay -> Le = 1.0).
  // Smaller architectural downlights/globes scale up in surface luminance (nits) by (refRho / rho)^0.82
  // so small globe arrays and wide ceiling panels deliver consistent, physically balanced room lux!
  const circuitEmissionScale = new Float32Array(circuits.length);
  const REF_RHO = 0.22;
  for (let c = 0; c < circuits.length; c++) {
    const bays = Math.max(1, circuitBaySets[c].size);
    const areaPerBay = circuitAreaSum[c] / bays;
    // Two-sided thin box emitters have top+bottom faces (~2x footprint); clamp rho to [0.006, 1.2]
    const rho = Math.min(1.2, Math.max(0.006, areaPerBay / 16.0));
    circuitEmissionScale[c] = Math.min(28.0, Math.max(0.30, Math.pow(REF_RHO / rho, 0.80)));
  }

  console.log(
    `[bake-lightvol] Extracted ${rawTris.length} triangles, ${circuits.length} circuits, ` +
    `${receiverMatNames.size} receiver materials: [${[...receiverMatNames].join(', ')}]`,
  );

  // Pack binary scene file for `path_tracer_core`
  // InputHeader: 6 * uint32 + 3 * float32 = 36 bytes
  // InputTri: 13 * float32 + uint16 + 2 * uint8 = 56 bytes
  const headerSize = 36;
  const triStride = 56;
  const sceneBuf = Buffer.allocUnsafe(headerSize + rawTris.length * triStride);
  sceneBuf.writeUInt32LE(0x4353544c, 0); // 'LTSC'
  sceneBuf.writeUInt32LE(rawTris.length, 4);
  sceneBuf.writeUInt32LE(circuits.length, 8);
  sceneBuf.writeUInt32LE(raysPerFace, 12);
  sceneBuf.writeUInt32LE(maxBounces, 16);
  sceneBuf.writeUInt32LE(maxBricks, 20);
  sceneBuf.writeFloatLE(pitchXZ, 24);
  sceneBuf.writeFloatLE(pitchY, 28);
  sceneBuf.writeFloatLE(0.0, 32); // auto-calibrate maxIrradiance

  let off = headerSize;
  for (let i = 0; i < rawTris.length; i++) {
    const t = rawTris[i];
    sceneBuf.writeFloatLE(t.v0[0], off);
    sceneBuf.writeFloatLE(t.v0[1], off + 4);
    sceneBuf.writeFloatLE(t.v0[2], off + 8);
    sceneBuf.writeFloatLE(t.v1[0], off + 12);
    sceneBuf.writeFloatLE(t.v1[1], off + 16);
    sceneBuf.writeFloatLE(t.v1[2], off + 20);
    sceneBuf.writeFloatLE(t.v2[0], off + 24);
    sceneBuf.writeFloatLE(t.v2[1], off + 28);
    sceneBuf.writeFloatLE(t.v2[2], off + 32);
    sceneBuf.writeFloatLE(t.albedo[0], off + 36);
    sceneBuf.writeFloatLE(t.albedo[1], off + 40);
    sceneBuf.writeFloatLE(t.albedo[2], off + 44);
    const emScale = t.matType === MAT_EMITTER ? circuitEmissionScale[t.circuitId] : 0.0;
    sceneBuf.writeFloatLE(emScale, off + 48);
    sceneBuf.writeUInt16LE(t.circuitId, off + 52);
    sceneBuf.writeUInt8(t.matType, off + 54);
    sceneBuf.writeUInt8(t.flags, off + 55);
    off += triStride;
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lightvol-'));
  const tmpIn = path.join(tmpDir, 'scene.bin');
  const tmpOut = path.join(tmpDir, 'baked.bin');
  try {
    fs.writeFileSync(tmpIn, sceneBuf);
    execFileSync(coreBin, [tmpIn, tmpOut], { stdio: 'inherit' });

    const coreOut = fs.readFileSync(tmpOut);
    const magic = coreOut.readUInt32LE(0);
    if (magic !== 0x314f564c) throw new Error('Unexpected core output magic');
    const gridW = coreOut.readInt32LE(4);
    const gridH = coreOut.readInt32LE(8);
    const gridD = coreOut.readInt32LE(12);
    const numBricks = coreOut.readUInt32LE(16);
    const boxMin = [coreOut.readFloatLE(20), coreOut.readFloatLE(24), coreOut.readFloatLE(28)];
    const finalPitchXZ = coreOut.readFloatLE(32);
    const finalPitchY = coreOut.readFloatLE(36);
    const maxIrradiance = coreOut.readFloatLE(40);

    const indBytes = gridW * gridH * gridD * 4;
    const planarBytes = numBricks * 64 * 12;
    const payload = Buffer.from(coreOut.subarray(44, 44 + indBytes + planarBytes));
    denoiseLightVolumePayload(payload, gridW, gridH, gridD, numBricks);

    // Self-describing `.lightvol` container:
    // [4B magic 'LVOL'] [4B jsonByteLen] [UTF-8 JSON metadata padded to 4B] [indirection uint32[]] [planar SoA uint8[]]
    const meta = {
      version: 1,
      sourceAsset: path.basename(absIn),
      grid: [gridW, gridH, gridD],
      brickSize: 4,
      numBricks,
      boxMin: boxMin.map((v) => +v.toFixed(4)),
      pitch: [+finalPitchXZ.toFixed(5), +finalPitchY.toFixed(5), +finalPitchXZ.toFixed(5)],
      maxIrradiance: +maxIrradiance.toFixed(5),
      raysPerFace,
      maxBounces,
      circuits,
      receivers: [...receiverMatNames].sort(),
      materialBoosts,
    };
    let metaJson = JSON.stringify(meta);
    while (Buffer.byteLength(metaJson, 'utf8') % 4 !== 0) metaJson += ' ';
    const metaBuf = Buffer.from(metaJson, 'utf8');

    const container = Buffer.allocUnsafe(8 + metaBuf.length + payload.length);
    container.write('LVOL', 0, 4, 'ascii');
    container.writeUInt32LE(metaBuf.length, 4);
    metaBuf.copy(container, 8);
    payload.copy(container, 8 + metaBuf.length);

    // Always gzip-compress `.lightvol` / `.lightvol.gz` container (runtime auto-detects 0x1f 0x8b magic)
    const outBuf = zlib.gzipSync(container, { level: 9 });
    fs.mkdirSync(path.dirname(absOut), { recursive: true });
    fs.writeFileSync(absOut, outBuf);

    const secs = ((performance.now() - t0) / 1000).toFixed(2);
    console.log(
      `[bake-lightvol] Wrote ${path.relative(ROOT, absOut)}: ` +
      `${(outBuf.length / (1024 * 1024)).toFixed(2)} MB ` +
      `(raw ${(container.length / (1024 * 1024)).toFixed(2)} MB, ${numBricks} bricks, ${secs}s)`,
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

const PRESETS = [
  {
    id: 'stack',
    inputPath: 'assets/the_stack.optimized.glb',
    outputPath: 'lightvols/the_stack.lightvol',
    receiverRegex: /^Stack_(Interior_Wall|Ceiling_Slab|Slabs|Core|Core_Steel|Desk_Wood|Desk_Metal|Desk_Partition)$/,
    pitchXZ: 0.625,
    pitchY: 0.80,
    raysPerFace: 80,
    maxBounces: 2,
    maxBricks: 60000,
    materialBoosts: {},
  },
  {
    id: 'house',
    inputPath: 'assets/highrise_house.optimized.glb',
    outputPath: 'lightvols/highrise_house.lightvol',
    receiverRegex: /^(House_Interior_Wall|Concrete|Spandrel)$/,
    pitchXZ: 0.75,
    pitchY: 0.80,
    raysPerFace: 80,
    maxBounces: 2,
    maxBricks: 64000,
    // Concrete slabs have darker albedo (~0.43) than cream walls (~0.88); subtle boost keeps soffits crisp
    materialBoosts: {
      Concrete: 1.55,
      House_Interior_Wall: 1.0,
      Spandrel: 0.90,
    },
  },
];

async function cli() {
  const args = process.argv.slice(2);
  if (args.includes('--all') || args.length === 0) {
    for (const preset of PRESETS) {
      await bakeGlbLightVolume(preset);
    }
    return;
  }

  const getArg = (flag, fallback = null) => {
    const idx = args.indexOf(flag);
    return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : fallback;
  };
  const presetId = getArg('--preset');
  if (presetId) {
    const p = PRESETS.find((x) => x.id === presetId);
    if (!p) throw new Error(`Unknown preset: ${presetId}`);
    await bakeGlbLightVolume(p);
    return;
  }

  const inputPath = getArg('--input');
  if (!inputPath) {
    console.error('Usage: node scripts/bake-light-volume.mjs [--all | --preset stack|house | --input model.glb --output model.lightvol.gz]');
    process.exit(1);
  }
  const outputPath = getArg('--output', inputPath.replace(/\.glb$/i, '.lightvol'));
  const recStr = getArg('--receivers');
  await bakeGlbLightVolume({
    inputPath,
    outputPath,
    receiverRegex: recStr ? new RegExp(recStr) : null,
    pitchXZ: Number(getArg('--pitch-xz', '0.70')),
    pitchY: Number(getArg('--pitch-y', '0.80')),
    raysPerFace: Number(getArg('--rays', '64')),
    maxBounces: Number(getArg('--bounces', '2')),
    maxBricks: Number(getArg('--max-bricks', '62000')),
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  cli().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
