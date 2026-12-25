// 5500 series metro sets for the street's elevated line.
//
// The cars are the model file extracted from the Tokyo Subway Simulator
// (`streets/vehicles_raw/train13r/out/train5500_asakusa.glb`, copied to
// `vehicles/metro_5500_asakusa.glb`). Nothing here generates geometry: the glb is
// loaded once and its three car nodes are cloned into each consist.
//
// Nothing here hard-codes where the line is either. `pcg-layers.js` publishes
// the geometry it actually built (`tramLines`), and a consist is placed by arc
// length along that centerline at one of that line's real track offsets, so the
// cars follow the rails for any `alongZ` / `deckHeight` / track layout.
//
// One set per track, by construction: `metroTracks()` returns one entry per
// physical track (2 on a `double_2track` line, 4 on the quad layouts) and every
// entry gets exactly one consist. Two sets may never share an offset — that is
// what "two trains on one line" looks like — so `planMetroConsists()` throws if
// a track list ever repeats one.

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { terrainHeightAt } from './share/terrain.js';
import metroUrl from './vehicles/metro_5500_asakusa.glb?url';

export const METRO_TRACK = Object.freeze({
  pitch: 18.6, // 18.5 m car body + couplers and the gangway gap
  groupName: 'Metro_1000_Series',
});

/** Where the two through-running sets stand, measured from the station centre. */
export const THROUGH_STANDOFF = 96;

/**
 * Used only when the caller has no resolved line (e.g. a bare smoke test of the
 * loader): the default street spec's straight viaduct at z = 124, deck 8.2 m.
 */
export const FALLBACK_LINE = Object.freeze({
  id: 'fallback',
  samples: Object.freeze([
    Object.freeze({ x: -604, z: 124, tx: 1, tz: 0, arc: 0 }),
    Object.freeze({ x: 604, z: 124, tx: 1, tz: 0, arc: 1208 }),
  ]),
  totalLength: 1208,
  isQuad: true,
  deckY: 8.2,
  railTopY: 0.252,
  expressAbs: 2.05,
  sidingAbs: 6.10,
  stationArc: 604,
});

/** Linear interpolation along the resolved centerline (`samplePathAtArc`). */
function sampleLine(line, arc) {
  const samples = line.samples;
  const s = Math.max(0, Math.min(line.totalLength, arc));
  let lo = 0;
  let hi = samples.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].arc <= s) lo = mid;
    else hi = mid;
  }
  const a = samples[lo];
  const b = samples[hi];
  const span = Math.max(1e-4, b.arc - a.arc);
  const t = (s - a.arc) / span;
  let tx = a.tx + (b.tx - a.tx) * t;
  let tz = a.tz + (b.tz - a.tz) * t;
  const len = Math.hypot(tx, tz) || 1;
  tx /= len;
  tz /= len;
  return {
    x: a.x + (b.x - a.x) * t,
    z: a.z + (b.z - a.z) * t,
    tx,
    tz,
  };
}

/**
 * One entry per physical track of `line`. `off` is the lateral offset from the
 * centerline (positive = the -Z side, same convention as the rail ribbons),
 * `dir` the direction of travel, `at` the arc the set is centred on.
 */
export function metroTracks(line, standoff = THROUGH_STANDOFF) {
  const express = line.expressAbs;
  // A `double_2track` line has no sidings, so only the centre tracks exist.
  const siding = line.isQuad ? line.sidingAbs : line.expressAbs;
  const tracks = [
    { id: 'platform-south', off: siding, dir: -1, at: line.stationArc, kind: 'platform' },
    { id: 'platform-north', off: -siding, dir: 1, at: line.stationArc, kind: 'platform' },
    { id: 'through-south', off: express, dir: 1, at: line.stationArc + standoff, kind: 'through' },
    { id: 'through-north', off: -express, dir: -1, at: line.stationArc - standoff, kind: 'through' },
  ];
  if (!line.isQuad) return tracks.filter((t) => t.kind === 'through');
  return tracks;
}

/**
 * World transforms for every car of every set, one set per track.
 *
 * @param {object} line    a `tramLines` entry (or `FALLBACK_LINE`)
 * @param {object} [o]
 * @param {number} [o.count]     cars per set
 * @param {number} [o.standoff]  see `THROUGH_STANDOFF`
 * @returns {Array<{track: object, cars: Array<object>}>}
 */
export function planMetroConsists(line, { count = 3, standoff = THROUGH_STANDOFF } = {}) {
  const tracks = metroTracks(line, standoff);

  // One set per track: distinct track offsets are the invariant. A repeated
  // offset would stack two consists on the same rails, so refuse to build it.
  for (let i = 0; i < tracks.length; i++) {
    for (let j = i + 1; j < tracks.length; j++) {
      if (Math.abs(tracks[i].off - tracks[j].off) < 1.0) {
        throw new Error(
          `metro: tracks "${tracks[i].id}" and "${tracks[j].id}" share an offset (${tracks[i].off} m) — one set per track only`,
        );
      }
    }
  }

  return tracks.map((track) => {
    const cars = [];
    for (let i = 0; i < count; i++) {
      // The head car sits furthest along the direction of travel.
      const step = (count - 1) * 0.5 - i;
      const arc = track.at + track.dir * step * METRO_TRACK.pitch;
      const c = sampleLine(line, arc);
      // Lateral normal of the ribbon builder: (tx, tz) -> (tz, -tx).
      const nx = c.tz;
      const nz = -c.tx;
      const x = c.x + nx * track.off;
      const z = c.z + nz * track.off;
      cars.push({
        x,
        y: terrainHeightAt(x, z) + line.deckY + line.railTopY,
        z,
        // Car local +Z runs along the body, and the lead car carries its cab at
        // local -Z, so +Z points backwards down the line.
        yaw: Math.atan2(c.tx, c.tz) + (track.dir > 0 ? Math.PI : 0),
        isHead: i === 0,
        isTail: i === count - 1,
      });
    }
    return { track, cars };
  });
}

let metroGltf = null;

function loadMetroGltf() {
  if (!metroGltf) metroGltf = new GLTFLoader().loadAsync(metroUrl);
  return metroGltf;
}

/**
 * Builds the rolling stock group. The caller owns it: add it to the scene, and
 * remove the previous group before adding a new one (a rebuilt street gets a new
 * line, and a second group left behind would stand a second train on each track).
 *
 * @param {object} [o]
 * @param {object} [o.line]     a `tramLines` entry; see `pcg-layers.js`
 * @param {number} [o.count]    cars per set
 * @returns {Promise<THREE.Group>}
 */
export async function loadMetroConsists({ line = FALLBACK_LINE, count = 3, standoff = THROUGH_STANDOFF } = {}) {
  const plans = planMetroConsists(line, { count, standoff });
  const source = (await loadMetroGltf()).scene;

  const series = source.userData?.series ?? '5500';
  const protos = {
    head: source.getObjectByName(`lead_${series}`) ?? source.getObjectByName('lead_1000'),
    coach: source.getObjectByName(`coach_${series}`) ?? source.getObjectByName('coach_1000'),
    tail: source.getObjectByName(`rear_${series}`) ?? source.getObjectByName('rear_1000'),
  };
  if (!protos.head || !protos.coach || !protos.tail) {
    throw new Error('metro glb: could not find the lead / coach / rear car nodes');
  }

  const buildMergedCarProto = (protoRoot) => {
    protoRoot.updateWorldMatrix(true, true);
    const invRoot = protoRoot.matrixWorld.clone().invert();
    const byMat = new Map();
    const relMat = new THREE.Matrix4();
    protoRoot.traverse((o) => {
      if (!o.isMesh || !o.geometry) return;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      relMat.multiplyMatrices(invRoot, o.matrixWorld);
      const groups = o.geometry.groups?.length
        ? o.geometry.groups
        : [{ start: 0, count: o.geometry.index ? o.geometry.index.count : o.geometry.attributes.position.count, materialIndex: 0 }];
      for (const grp of groups) {
        const mat = mats[grp.materialIndex] ?? mats[0];
        if (!mat) continue;
        const src = o.geometry;
        const pos = src.attributes.position;
        if (!pos) continue;
        const sub = new THREE.BufferGeometry();
        sub.setAttribute('position', pos.clone());
        if (src.attributes.normal) sub.setAttribute('normal', src.attributes.normal.clone());
        else sub.computeVertexNormals();
        if (src.attributes.uv) sub.setAttribute('uv', src.attributes.uv.clone());
        else sub.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(pos.count * 2), 2));
        if (src.index) {
          const subIdx = new Uint32Array(grp.count);
          for (let k = 0; k < grp.count; k++) subIdx[k] = src.index.getX(grp.start + k);
          sub.setIndex(new THREE.BufferAttribute(subIdx, 1));
        } else {
          const subIdx = new Uint32Array(grp.count);
          for (let k = 0; k < grp.count; k++) subIdx[k] = grp.start + k;
          sub.setIndex(new THREE.BufferAttribute(subIdx, 1));
        }
        sub.applyMatrix4(relMat);
        let list = byMat.get(mat);
        if (!list) {
          list = [];
          byMat.set(mat, list);
        }
        list.push(sub);
      }
    });
    const mergedGroup = new THREE.Group();
    for (const [mat, list] of byMat.entries()) {
      const merged = list.length === 1 ? list[0] : mergeGeometries(list, false);
      if (list.length > 1) list.forEach((g) => g.dispose());
      if (!merged) continue;
      merged.computeBoundingBox();
      merged.computeBoundingSphere();
      const mesh = new THREE.Mesh(merged, mat);
      const isGlassOrGlow = Boolean(mat.transparent || (mat.transmission ?? 0) > 0 || (mat.emissiveIntensity ?? 0) > 1.0);
      mesh.castShadow = !isGlassOrGlow;
      mesh.receiveShadow = !mat.transparent;
      mergedGroup.add(mesh);
    }
    return mergedGroup;
  };

  if (!source.userData._mergedCarProtos) {
    source.userData._mergedCarProtos = {
      head: buildMergedCarProto(protos.head),
      coach: buildMergedCarProto(protos.coach),
      tail: buildMergedCarProto(protos.tail),
    };
  }
  const mergedProtos = source.userData._mergedCarProtos;

  const group = new THREE.Group();
  group.name = METRO_TRACK.groupName;

  for (const { track, cars } of plans) {
    cars.forEach((car, i) => {
      const proto = car.isHead ? mergedProtos.head : car.isTail ? mergedProtos.tail : mergedProtos.coach;
      const node = proto.clone(true);
      node.name = `${track.id}_${i}`;
      node.position.set(car.x, car.y, car.z);
      node.rotation.y = car.yaw + (car.isTail ? Math.PI : 0);
      group.add(node);
    });
  }

  group.userData.tracks = plans.map(({ track }) => track.id);
  return group;
}
