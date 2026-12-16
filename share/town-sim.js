// Pure-JS town simulation shared by both Web (Three.js) and native street-nsgo (moejs).
// Contains:
// 1. Closed-loop road traffic circuits (continuous driving with smooth cornering & headway)
// 2. Cinematic observation-deck tour keyframe timeline (STACK_SUNSET_KEYFRAMES)
import {
  promenadeCenterX,
  secondaryAvenueX,
  ewAvenueZ,
  terrainHeightAt,
} from './terrain.js';

function simClamp01(t) {
  return t < 0 ? 0 : (t > 1 ? 1 : t);
}

function simSmootherstep(t) {
  const x = simClamp01(t);
  return x * x * x * (x * (x * 6 - 15) + 10);
}

function simLerp(a, b, t) {
  return a + (b - a) * t;
}

/** Solve exact curved intersection `[x, z]` between an N-S road `nsFn(z)` and an E-W road `ewAvenueZ(ewBaseZ, x)`. */
function solveIntersection(nsFn, ewBaseZ) {
  let z = ewBaseZ;
  for (let i = 0; i < 6; i++) {
    const x = nsFn(z);
    z = ewAvenueZ(ewBaseZ, x);
  }
  return [nsFn(z), z];
}

function buildClosedLoop(segments, laneOffset = 2.0, leftTurnRadius = 2.4, rightTurnRadius = 5.4) {
  // 1. Sample each road centerline segment and offset perpendicularly to the left lane
  //    (Japanese left-hand traffic) BEFORE corner trimming, so both tight left turns and
  //    wide right turns stay cleanly inside the asphalt carriageway with zero curb cutting.
  const laneSegs = segments.map((seg) => {
    const center = [];
    const n = seg.steps || 64;
    for (let i = 0; i <= n; i++) {
      center.push(seg.sample(i / n));
    }
    const offset = new Array(center.length);
    for (let i = 0; i < center.length; i++) {
      const prev = center[Math.max(0, i - 1)];
      const next = center[Math.min(center.length - 1, i + 1)];
      let tx = next[0] - prev[0];
      let tz = next[1] - prev[1];
      const len = Math.hypot(tx, tz) || 1;
      tx /= len;
      tz /= len;
      offset[i] = [center[i][0] + laneOffset * tz, center[i][1] - laneOffset * tx];
    }
    return offset;
  });

  const trimStart = (pts, r) => {
    if (r <= 1e-4) return pts;
    let acc = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      const dx = pts[i + 1][0] - pts[i][0];
      const dz = pts[i + 1][1] - pts[i][1];
      const d = Math.hypot(dx, dz);
      if (acc + d >= r) {
        const u = (r - acc) / Math.max(1e-5, d);
        return [[pts[i][0] + dx * u, pts[i][1] + dz * u], ...pts.slice(i + 1)];
      }
      acc += d;
    }
    return pts;
  };

  const trimEnd = (pts, r) => {
    if (r <= 1e-4) return pts;
    let acc = 0;
    for (let i = pts.length - 1; i > 0; i--) {
      const dx = pts[i][0] - pts[i - 1][0];
      const dz = pts[i][1] - pts[i - 1][1];
      const d = Math.hypot(dx, dz);
      if (acc + d >= r) {
        const u = (r - acc) / Math.max(1e-5, d);
        return [...pts.slice(0, i), [pts[i][0] - dx * u, pts[i][1] - dz * u]];
      }
      acc += d;
    }
    return pts;
  };

  const segCount = laneSegs.length;
  const trimFront = new Array(segCount).fill(0);
  const trimBack = new Array(segCount).fill(0);
  const corners = new Array(segCount);

  for (let s = 0; s < segCount; s++) {
    const cur = laneSegs[s];
    const next = laneSegs[(s + 1) % segCount];
    const p1 = cur[cur.length - 1];
    const p1Prev = cur[Math.max(0, cur.length - 2)];
    const p2 = next[0];
    const p2Next = next[Math.min(next.length - 1, 1)];

    let d1x = p1[0] - p1Prev[0];
    let d1z = p1[1] - p1Prev[1];
    const l1 = Math.hypot(d1x, d1z) || 1;
    d1x /= l1;
    d1z /= l1;

    let d2x = p2Next[0] - p2[0];
    let d2z = p2Next[1] - p2[1];
    const l2 = Math.hypot(d2x, d2z) || 1;
    d2x /= l2;
    d2z /= l2;

    const det = d1x * d2z - d1z * d2x;
    if (Math.abs(det) > 0.15) {
      const dx = p2[0] - p1[0];
      const dz = p2[1] - p1[1];
      const t1 = (dx * d2z - dz * d2x) / det;
      const t2 = (dx * d1z - dz * d1x) / det;
      corners[s] = [p1[0] + t1 * d1x, p1[1] + t1 * d1z];
      const isLeftTurn = det < 0;
      const radius = isLeftTurn ? leftTurnRadius : rightTurnRadius;
      trimBack[s] = Math.max(0.5, radius - t1);
      trimFront[(s + 1) % segCount] = Math.max(0.5, radius + t2);
    } else {
      corners[s] = [(p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5];
      trimBack[s] = 1.5;
      trimFront[(s + 1) % segCount] = 1.5;
    }
  }

  const trimmed = laneSegs.map((pts, s) => trimEnd(trimStart(pts, trimFront[s]), trimBack[s]));

  const ring = [];
  for (let s = 0; s < segCount; s++) {
    const cur = trimmed[s];
    const next = trimmed[(s + 1) % segCount];
    const corner = corners[s];
    for (let i = 0; i < cur.length; i++) ring.push(cur[i]);
    const p0 = cur[cur.length - 1];
    const p2 = next[0];
    const arcSteps = 8;
    for (let k = 1; k < arcSteps; k++) {
      const u = k / arcSteps;
      const omt = 1 - u;
      ring.push([
        omt * omt * p0[0] + 2 * omt * u * corner[0] + u * u * p2[0],
        omt * omt * p0[1] + 2 * omt * u * corner[1] + u * u * p2[1],
      ]);
    }
  }

  const n = ring.length;
  const arc = new Array(n + 1);
  arc[0] = 0;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    arc[i + 1] = arc[i] + Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  const totalLen = arc[n];

  const evalRaw = (ss) => {
    let w = ss % totalLen;
    if (w < 0) w += totalLen;
    let l = 0;
    let h = n - 1;
    while (l + 1 < h) {
      const m = (l + h) >> 1;
      if (arc[m] <= w) l = m;
      else h = m;
    }
    const pa = ring[l];
    const pb = ring[(l + 1) % n];
    const sl = Math.max(1e-5, arc[l + 1] - arc[l]);
    const uu = (w - arc[l]) / sl;
    return [pa[0] + (pb[0] - pa[0]) * uu, pa[1] + (pb[1] - pa[1]) * uu];
  };

  return {
    pts: ring,
    arc,
    totalLen,
    sample(s, _unusedLaneOffset, yOffset) {
      const pt = evalRaw(s);
      const cx = pt[0];
      const cz = pt[1];

      // Smoothed tangent across +-1.4 m for natural steering through tight left turns
      const q0 = evalRaw(s - 1.4);
      const q1 = evalRaw(s + 1.4);
      let tx = q1[0] - q0[0];
      let tz = q1[1] - q0[1];
      const tLen = Math.hypot(tx, tz) || 1;
      tx /= tLen;
      tz /= tLen;

      const cy = terrainHeightAt(cx, cz) + yOffset;
      const yaw = Math.atan2(tx, tz);

      const d = 1.1;
      const dhF = terrainHeightAt(cx + tx * d, cz + tz * d) - terrainHeightAt(cx - tx * d, cz - tz * d);
      const rx = tz;
      const rz = -tx;
      const dhR = terrainHeightAt(cx + rx * d, cz + rz * d) - terrainHeightAt(cx - rx * d, cz - rz * d);

      return {
        x: cx,
        y: cy,
        z: cz,
        yaw,
        pitch: -Math.atan2(dhF, 2 * d),
        roll: Math.atan2(dhR, 2 * d),
      };
    },
  };
}

function createSimRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function createClosedLoopTrafficSim({
  seed = 1337,
  availableModels = ['nbox', 'r32', 'fc3s', 'century'],
} = {}) {
  const nsE = (z) => secondaryAvenueX(182, z);
  const nsW = (z) => secondaryAvenueX(-182, z);

  // Exact curved road intersection points (zero corner teleport jumps)
  const prom144 = solveIntersection(promenadeCenterX, 144);
  const prom526 = solveIntersection(promenadeCenterX, 526);
  const east144 = solveIntersection(nsE, 144);
  const east526 = solveIntersection(nsE, 526);
  const west144 = solveIntersection(nsW, 144);
  const west526 = solveIntersection(nsW, 526);
  const east232 = solveIntersection(nsE, 232);
  const east436 = solveIntersection(nsE, 436);
  const west232 = solveIntersection(nsW, 232);
  const west436 = solveIntersection(nsW, 436);
  const eastM122 = solveIntersection(nsE, -122);
  const westM122 = solveIntersection(nsW, -122);

  const loops = [
    // 1. East Hillside Loop (Promenade S -> EW 526 E -> NS +182 N -> EW 144 W)
    {
      laneOffset: 2.0,
      yOffset: 0.102,
      count: 8,
      baseSpeed: 7.4,
      loop: buildClosedLoop([
        { steps: 96, sample: (t) => { const z = simLerp(prom144[1], prom526[1], t); return [promenadeCenterX(z), z]; } },
        { steps: 56, sample: (t) => { const x = simLerp(prom526[0], east526[0], t); return [x, ewAvenueZ(526, x)]; } },
        { steps: 96, sample: (t) => { const z = simLerp(east526[1], east144[1], t); return [nsE(z), z]; } },
        { steps: 56, sample: (t) => { const x = simLerp(east144[0], prom144[0], t); return [x, ewAvenueZ(144, x)]; } },
      ], 2.0),
    },
    // 2. West Hillside Loop (Promenade N -> EW 144 W -> NS -182 S -> EW 526 E)
    {
      laneOffset: 2.0,
      yOffset: 0.102,
      count: 8,
      baseSpeed: 7.2,
      loop: buildClosedLoop([
        { steps: 96, sample: (t) => { const z = simLerp(prom526[1], prom144[1], t); return [promenadeCenterX(z), z]; } },
        { steps: 56, sample: (t) => { const x = simLerp(prom144[0], west144[0], t); return [x, ewAvenueZ(144, x)]; } },
        { steps: 96, sample: (t) => { const z = simLerp(west144[1], west526[1], t); return [nsW(z), z]; } },
        { steps: 56, sample: (t) => { const x = simLerp(west526[0], prom526[0], t); return [x, ewAvenueZ(526, x)]; } },
      ], 2.0),
    },
    // 3. Mid-Hill Cross Loop (EW 232 E -> NS +182 S -> EW 436 W -> NS -182 N)
    {
      laneOffset: 2.0,
      yOffset: 0.098,
      count: 6,
      baseSpeed: 8.8,
      loop: buildClosedLoop([
        { steps: 96, sample: (t) => { const x = simLerp(west232[0], east232[0], t); return [x, ewAvenueZ(232, x)]; } },
        { steps: 64, sample: (t) => { const z = simLerp(east232[1], east436[1], t); return [nsE(z), z]; } },
        { steps: 96, sample: (t) => { const x = simLerp(east436[0], west436[0], t); return [x, ewAvenueZ(436, x)]; } },
        { steps: 64, sample: (t) => { const z = simLerp(west436[1], west232[1], t); return [nsW(z), z]; } },
      ], 2.0),
    },
    // 4. Lowland Civic Loop (EW -122 E -> NS +182 S -> EW 144 W -> NS -182 N)
    {
      laneOffset: 2.0,
      yOffset: 0.098,
      count: 6,
      baseSpeed: 9.2,
      loop: buildClosedLoop([
        { steps: 96, sample: (t) => { const x = simLerp(westM122[0], eastM122[0], t); return [x, ewAvenueZ(-122, x)]; } },
        { steps: 72, sample: (t) => { const z = simLerp(eastM122[1], east144[1], t); return [nsE(z), z]; } },
        { steps: 96, sample: (t) => { const x = simLerp(east144[0], west144[0], t); return [x, ewAvenueZ(144, x)]; } },
        { steps: 72, sample: (t) => { const z = simLerp(west144[1], westM122[1], t); return [nsW(z), z]; } },
      ], 2.0),
    },
  ];

  const pool = [];
  if (availableModels.includes('nbox')) pool.push('nbox', 'nbox', 'nbox');
  if (availableModels.includes('r32')) pool.push('r32', 'r32');
  if (availableModels.includes('fc3s')) pool.push('fc3s', 'fc3s');
  if (availableModels.includes('century')) pool.push('century');

  const rnd = createSimRng((seed >>> 0) + 911);
  const cars = [];
  for (let li = 0; li < loops.length; li++) {
    const spec = loops[li];
    const loopCars = [];
    const totalLen = spec.loop.totalLen;
    for (let i = 0; i < spec.count; i++) {
      const modelKey = pool[Math.floor(rnd() * pool.length)];
      const colorSeed = rnd();
      const s = ((i + 0.15 + rnd() * 0.55) / spec.count) * totalLen;
      const speedMul = (modelKey === 'r32' || modelKey === 'fc3s') ? (1.06 + rnd() * 0.14) : (0.92 + rnd() * 0.14);
      const pose = spec.loop.sample(s, spec.laneOffset, spec.yOffset);
      const car = {
        loopSpec: spec,
        loopCars,
        modelKey,
        colorSeed,
        s,
        speed: spec.baseSpeed * speedMul,
        x: pose.x,
        y: pose.y,
        z: pose.z,
        yaw: pose.yaw,
        pitch: pose.pitch,
        roll: pose.roll,
      };
      loopCars.push(car);
      cars.push(car);
    }
  }

  const MIN_HEADWAY = 14.0;

  return {
    cars,
    step(dt) {
      const clampedDt = Math.min(Math.max(dt || 0, 0), 0.1);
      if (clampedDt <= 0) return cars;
      for (let i = 0; i < cars.length; i++) {
        const car = cars[i];
        const { loopSpec, loopCars } = car;
        const totalLen = loopSpec.loop.totalLen;
        let move = car.speed * clampedDt;
        // Yield to cars ahead on the same loop AND across intersecting / shared-lane loops
        let speedFactor = 1.0;
        if (loopCars.length > 1) {
          let minAhead = Infinity;
          for (let j = 0; j < loopCars.length; j++) {
            const other = loopCars[j];
            if (other === car) continue;
            let dist = (other.s - car.s) % totalLen;
            if (dist < 0) dist += totalLen;
            if (dist > 0 && dist < minAhead) minAhead = dist;
          }
          if (minAhead < MIN_HEADWAY) {
            speedFactor = Math.min(speedFactor, Math.max(0.15, (minAhead - 7.5) / (MIN_HEADWAY - 7.5)));
          }
        }
        const fx = Math.sin(car.yaw);
        const fz = Math.cos(car.yaw);
        for (let j = 0; j < cars.length; j++) {
          const other = cars[j];
          if (other === car || other.loopCars === loopCars) continue;
          const dx = other.x - car.x;
          const dz = other.z - car.z;
          const dSq = dx * dx + dz * dz;
          if (dSq > 169.0) continue; // > 13 m
          const fwd = dx * fx + dz * fz;
          if (fwd <= 0.5) continue;
          const lat = Math.abs(dx * fz - dz * fx);
          if (lat < 2.6) {
            const dist = Math.sqrt(dSq);
            const f = dist < 7.2 ? 0.08 : Math.max(0.15, (dist - 6.8) / (13.0 - 6.8));
            if (f < speedFactor) speedFactor = f;
          }
        }
        move *= speedFactor;
        car.s = (car.s + move) % totalLen;
        const pose = loopSpec.loop.sample(car.s, loopSpec.laneOffset, loopSpec.yOffset);
        car.x = pose.x;
        car.y = pose.y;
        car.z = pose.z;
        car.yaw = pose.yaw;
        car.pitch = pose.pitch;
        car.roll = pose.roll;
      }
      return cars;
    },
  };
}

export const STACK_SUNSET_KEYFRAMES = [
  { t: 0.0,  pos: [51.50, 41.84, 48.0], yawDeg: 188.0, pitchDeg: 2.00, hour: 9.5 },
  { t: 2.8,  pos: [51.60, 41.84, 53.5], yawDeg: 194.0, pitchDeg: 1.50, hour: 10.6 },
  { t: 7.8,  pos: [51.75, 41.84, 76.8], yawDeg: 212.0, pitchDeg: 1.00, hour: 14.2 },
  { t: 11.8, pos: [51.75, 41.84, 77.2], yawDeg: 234.0, pitchDeg: 3.00, hour: 17.56 },
  { t: 13.8, pos: [51.75, 41.84, 77.2], yawDeg: 232.0, pitchDeg: 2.20, hour: 19.25 },
  { t: 15.8, pos: [51.75, 41.84, 77.2], yawDeg: 212.0, pitchDeg: 1.40, hour: 22.85 },
  { t: 18.0, pos: [51.75, 41.84, 77.2], yawDeg: 182.0, pitchDeg: 1.15, hour: 23.15 },
];

export function sampleTourTimeline(timeSec, keyframes = STACK_SUNSET_KEYFRAMES) {
  if (timeSec <= keyframes[0].t) {
    const k = keyframes[0];
    return { pos: k.pos.slice(), yawDeg: k.yawDeg, pitchDeg: k.pitchDeg, hour: k.hour, walking: false, moveWeight: 0 };
  }
  const last = keyframes[keyframes.length - 1];
  if (timeSec >= last.t) {
    return { pos: last.pos.slice(), yawDeg: last.yawDeg, pitchDeg: last.pitchDeg, hour: last.hour, walking: false, moveWeight: 0 };
  }
  let i = 0;
  while (i < keyframes.length - 2 && timeSec > keyframes[i + 1].t) i++;
  const a = keyframes[i];
  const b = keyframes[i + 1];
  const rawU = simClamp01((timeSec - a.t) / Math.max(1e-4, b.t - a.t));
  const u = simSmootherstep(rawU);
  const pos = [
    simLerp(a.pos[0], b.pos[0], u),
    simLerp(a.pos[1], b.pos[1], u),
    simLerp(a.pos[2], b.pos[2], u),
  ];
  const dYaw = ((b.yawDeg - a.yawDeg + 540) % 360) - 180;
  const yawDeg = a.yawDeg + dYaw * u;
  const pitchDeg = simLerp(a.pitchDeg, b.pitchDeg, u);
  const hour = simLerp(a.hour, b.hour, u);
  const moveDist = Math.hypot(b.pos[0] - a.pos[0], b.pos[2] - a.pos[2]);
  const walking = moveDist > 1.0 && rawU > 0.02 && rawU < 0.98;
  return { pos, yawDeg, pitchDeg, hour, walking, moveWeight: walking ? Math.sin(rawU * Math.PI) : 0 };
}
