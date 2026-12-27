#!/usr/bin/env node
/**
 * Procedural Coplanar Face / Z-Fighting Audit for `share/japanese-buildings.js`.
 *
 * Instantiates every exported procedural building builder across multiple deterministic
 * seeds and variants, extracts all world-space triangles per emitted geometry piece,
 * and checks every pair of triangles from distinct pieces for same-facing coplanar
 * 2D area overlap (the exact geometric cause of Z-fighting).
 *
 * Usage:
 *   node scripts/check-coplanar.mjs [--strict] [--max-report 40]
 */
import * as THREE from 'three';
import * as JB from '../share/japanese-buildings.js';

const STRICT = process.argv.includes('--strict');
const maxReportIdx = process.argv.indexOf('--max-report');
const MAX_REPORT = maxReportIdx >= 0 ? Number(process.argv[maxReportIdx + 1]) || 40 : 40;

const NORMAL_DOT_MIN = 0.999;   // ~2.5 deg: same-facing parallel planes
const PLANE_DIST_MAX = 0.0025;  // 2.5 mm: Z-fighting plane distance threshold
const OVERLAP_AREA_MIN = 0.0005; // 5 cm^2: ignore edge/vertex touching

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function captureCaller() {
  const stack = new Error().stack || '';
  const lines = stack.split('\n');
  for (const line of lines) {
    if (line.includes('japanese-buildings.js') && !line.includes('pushToBucket') && !line.includes('LotContext.')) {
      const m = line.match(/japanese-buildings\.js:(\d+)/);
      if (m) return `japanese-buildings.js:${m[1]}`;
    }
  }
  return 'unknown';
}

function createAuditMats() {
  const pieces = [];
  let nextPieceId = 1;

  const makeBucket = (name) => {
    const pushGeom = (geom) => {
      if (!geom || !geom.attributes?.position) return;
      // Skip botanical alpha-cutout foliage cards (not solid architectural surfaces)
      if (/foliage/i.test(name)) {
        geom.dispose();
        return;
      }
      pieces.push({
        id: nextPieceId++,
        matName: name,
        caller: captureCaller(),
        geom,
      });
    };
    const obj = {
      __matName: name,
      isAuditBucket: true,
      geometries: { push: pushGeom },
      push: pushGeom,
      length: 4,
    };
    const elemCache = new Map();
    return new Proxy(obj, {
      get(target, prop) {
        if (prop in target) return target[prop];
        if (typeof prop === 'string' && /^\d+$/.test(prop)) {
          if (!elemCache.has(prop)) elemCache.set(prop, makeBucket(`${name}[${prop}]`));
          return elemCache.get(prop);
        }
        return undefined;
      },
    });
  };

  const makeArray = (prefix, count) => Array.from({ length: count }, (_, i) => makeBucket(`${prefix}[${i}]`));

  const base = {
    houseLightWalls: makeArray('houseLightWalls', 4),
    houseLightBlanks: makeArray('houseLightBlanks', 4),
    houseDarkWalls: makeArray('houseDarkWalls', 4),
    houseDarkBlanks: makeArray('houseDarkBlanks', 4),
    houseTileWalls: makeArray('houseTileWalls', 3),
    houseSlitWalls: makeArray('houseSlitWalls', 4),
    commUppers: makeArray('commUppers', 4),
    mansionWalls: makeArray('mansionWalls', 4),
    awnings: makeArray('awnings', 4),
    carPalette: makeArray('carPalette', 4),
    norenSets: Array.from({ length: 4 }, (_, i) => makeArray(`norenSets[${i}]`, 4)),
    fasciasRamen: makeArray('fasciasRamen', 3),
    fasciasIzakaya: makeArray('fasciasIzakaya', 3),
    fasciasKissaten: makeArray('fasciasKissaten', 3),
    fasciasBookstore: makeArray('fasciasBookstore', 3),
    fasciasPharmacy: makeArray('fasciasPharmacy', 3),
    fasciasAll: makeArray('fasciasAll', 6),
    standSigns: makeArray('standSigns', 4),
    sleeveSigns: makeArray('sleeveSigns', 6),
    stackedTowers: makeArray('stackedTowers', 4),
    rooftopBillboards: makeArray('rooftopBillboards', 4),
    vendingFaces: makeArray('vendingFaces', 4),
    vendDisplays: { red: makeBucket('vendDisplays.red'), blue: makeBucket('vendDisplays.blue'), white: makeBucket('vendDisplays.white') },
    festivalLanterns: makeArray('festivalLanterns', 4),
    lanternReds: makeArray('lanternReds', 4),
    lanternWarms: makeArray('lanternWarms', 4),
    podiumPosters: makeArray('podiumPosters', 4),
    polePlaques: makeArray('polePlaques', 4),
    streetFlags: makeArray('streetFlags', 4),
    shopRetails: [
      { kind: 'kissaten', fascias: makeArray('shopRetails.kissaten', 2) },
      { kind: 'bookstore', fascias: makeArray('shopRetails.bookstore', 2) },
      { kind: 'pharmacy', fascias: makeArray('shopRetails.pharmacy', 2) },
    ],
    pickFascia: (pool) => pool[0],
    walkableSurfaces: [],
    walkableRamps: [],
  };

  const cache = new Map();
  const mats = new Proxy(base, {
    get(target, prop) {
      if (prop in target) return target[prop];
      if (typeof prop === 'symbol') return undefined;
      if (!cache.has(prop)) cache.set(prop, makeBucket(String(prop)));
      return cache.get(prop);
    },
  });

  return { mats, pieces };
}

// 2D Sutherland-Hodgman polygon clipping to compute exact triangle-triangle overlap area
function clipPolyHalfPlane(poly, ax, ay, bx, by) {
  if (poly.length < 3) return [];
  const out = [];
  const ex = bx - ax;
  const ey = by - ay;
  const side = (p) => ex * (p[1] - ay) - ey * (p[0] - ax);
  let prev = poly[poly.length - 1];
  let prevS = side(prev);
  for (let i = 0; i < poly.length; i++) {
    const curr = poly[i];
    const currS = side(curr);
    if (currS >= -1e-9) {
      if (prevS < -1e-9) {
        const t = prevS / (prevS - currS);
        out.push([prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])]);
      }
      out.push(curr);
    } else if (prevS >= -1e-9) {
      const t = prevS / (prevS - currS);
      out.push([prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])]);
    }
    prev = curr;
    prevS = currS;
  }
  return out;
}

function polyArea2D(poly) {
  if (poly.length < 3) return 0;
  let a = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    a += poly[j][0] * poly[i][1] - poly[i][0] * poly[j][1];
  }
  return Math.abs(a) * 0.5;
}

function triOverlapArea2D(t1, t2) {
  // Ensure CCW winding for clippers
  const orient = (p) => (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
  const c1 = orient(t1) >= 0 ? t1 : [t1[0], t1[2], t1[1]];
  const c2 = orient(t2) >= 0 ? t2 : [t2[0], t2[2], t2[1]];
  let poly = c1;
  for (let i = 0; i < 3; i++) {
    const a = c2[i];
    const b = c2[(i + 1) % 3];
    poly = clipPolyHalfPlane(poly, a[0], a[1], b[0], b[1]);
    if (poly.length < 3) return 0;
  }
  return polyArea2D(poly);
}

function buildPlaneBasis(nx, ny, nz) {
  let ux, uy, uz;
  if (Math.abs(nx) < 0.8) {
    ux = 0; uy = nz; uz = -ny;
  } else {
    ux = -nz; uy = 0; uz = nx;
  }
  const uLen = Math.hypot(ux, uy, uz);
  ux /= uLen; uy /= uLen; uz /= uLen;
  const vx = ny * uz - nz * uy;
  const vy = nz * ux - nx * uz;
  const vz = nx * uy - ny * ux;
  return { ux, uy, uz, vx, vy, vz };
}

function extractTriangles(pieces) {
  const tris = [];
  for (const piece of pieces) {
    const pos = piece.geom.attributes.position;
    const idx = piece.geom.index;
    const triCount = idx ? idx.count / 3 : pos.count / 3;
    for (let t = 0; t < triCount; t++) {
      const i0 = idx ? idx.getX(t * 3) : t * 3;
      const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
      const ax = pos.getX(i0), ay = pos.getY(i0), az = pos.getZ(i0);
      const bx = pos.getX(i1), by = pos.getY(i1), bz = pos.getZ(i1);
      const cx = pos.getX(i2), cy = pos.getY(i2), cz = pos.getZ(i2);
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen < 1e-6) continue;
      const unx = nx / nLen, uny = ny / nLen, unz = nz / nLen;
      const d = unx * ax + uny * ay + unz * az;
      tris.push({
        pieceId: piece.id,
        matName: piece.matName,
        caller: piece.caller,
        ax, ay, az, bx, by, bz, cx, cy, cz,
        nx: unx, ny: uny, nz: unz,
        d,
        minX: Math.min(ax, bx, cx), maxX: Math.max(ax, bx, cx),
        minY: Math.min(ay, by, cy), maxY: Math.max(ay, by, cy),
        minZ: Math.min(az, bz, cz), maxZ: Math.max(az, bz, cz),
      });
    }
    piece.geom.dispose();
  }
  return tris;
}

function findCoplanarOverlaps(pieces) {
  const tris = extractTriangles(pieces);
  // Bucket triangles by quantized normal + plane distance so lookup is near O(N)
  const buckets = new Map();
  const qN = (v) => Math.round(v * 40);
  const qD = (v) => Math.round(v / 0.005);

  for (let i = 0; i < tris.length; i++) {
    const t = tris[i];
    const key = `${qN(t.nx)},${qN(t.ny)},${qN(t.nz)},${qD(t.d)}`;
    let arr = buckets.get(key);
    if (!arr) {
      arr = [];
      buckets.set(key, arr);
    }
    arr.push(i);
  }

  const pairMap = new Map();
  const checkedPairs = new Set();

  for (let i = 0; i < tris.length; i++) {
    const a = tris[i];
    const qnx = qN(a.nx), qny = qN(a.ny), qnz = qN(a.nz), qd = qD(a.d);
    for (let dd = -1; dd <= 1; dd++) {
      const arr = buckets.get(`${qnx},${qny},${qnz},${qd + dd}`);
      if (!arr) continue;
      for (let k = 0; k < arr.length; k++) {
        const j = arr[k];
        if (j <= i) continue;
        const b = tris[j];
        if (a.pieceId === b.pieceId) continue;
        if (a.maxX < b.minX - 1e-4 || b.maxX < a.minX - 1e-4) continue;
        if (a.maxY < b.minY - 1e-4 || b.maxY < a.minY - 1e-4) continue;
        if (a.maxZ < b.minZ - 1e-4 || b.maxZ < a.minZ - 1e-4) continue;

        const dot = a.nx * b.nx + a.ny * b.ny + a.nz * b.nz;
        if (dot < NORMAL_DOT_MIN) continue;
        // Skip subterranean ground-bottom faces (facing straight down -Y at y ≈ 0, never visible)
        if (a.ny < -0.999 && Math.abs(a.d) < 0.01) continue;
        const dist = Math.abs(a.d - (a.nx * b.ax + a.ny * b.ay + a.nz * b.az));
        if (dist > PLANE_DIST_MAX) continue;

        const pairKey = a.pieceId < b.pieceId ? `${a.pieceId}:${b.pieceId}` : `${b.pieceId}:${a.pieceId}`;
        if (checkedPairs.has(`${i}:${j}`)) continue;
        checkedPairs.add(`${i}:${j}`);

        const { ux, uy, uz, vx, vy, vz } = buildPlaneBasis(a.nx, a.ny, a.nz);
        const proj = (x, y, z) => [x * ux + y * uy + z * uz, x * vx + y * vy + z * vz];
        const t1 = [proj(a.ax, a.ay, a.az), proj(a.bx, a.by, a.bz), proj(a.cx, a.cy, a.cz)];
        const t2 = [proj(b.ax, b.ay, b.az), proj(b.bx, b.by, b.bz), proj(b.cx, b.cy, b.cz)];
        const area = triOverlapArea2D(t1, t2);
        if (area < OVERLAP_AREA_MIN) continue;

        const rec = pairMap.get(pairKey);
        if (rec) {
          rec.area += area;
        } else {
          pairMap.set(pairKey, {
            area,
            dist,
            normal: [a.nx, a.ny, a.nz],
            d: a.d,
            a: { mat: a.matName, caller: a.caller },
            b: { mat: b.matName, caller: b.caller },
          });
        }
      }
    }
  }

  return Array.from(pairMap.values()).sort((x, y) => y.area - x.area);
}

const TEST_CASES = [
  { name: 'buildKirizumaHouse', fn: (lot, mats, rnd) => JB.buildKirizumaHouse(lot, mats, rnd, { lotW: 11, lotD: 12, tier: 2 }), seeds: [1, 2, 3, 4] },
  { name: 'buildKatanagareHouse', fn: (lot, mats, rnd) => JB.buildKatanagareHouse(lot, mats, rnd, { lotW: 11, lotD: 12, tier: 2 }), seeds: [1, 2, 3, 4] },
  { name: 'buildYosemuneHouse', fn: (lot, mats, rnd) => JB.buildYosemuneHouse(lot, mats, rnd, { lotW: 11, lotD: 12, tier: 2 }), seeds: [1, 2] },
  { name: 'buildKyoshoHouse', fn: (lot, mats, rnd) => JB.buildKyoshoHouse(lot, mats, rnd, { lotW: 7.5, lotD: 11, tier: 2 }), seeds: [1, 2, 3] },
  { name: 'buildMachiyaHouse', fn: (lot, mats, rnd) => JB.buildMachiyaHouse(lot, mats, rnd, { lotW: 11, lotD: 12, tier: 2 }), seeds: [1, 2, 3] },
  { name: 'buildCourtyardHouse', fn: (lot, mats, rnd) => JB.buildCourtyardHouse(lot, mats, rnd, { lotW: 12, lotD: 13, tier: 2 }), seeds: [1, 2] },
  { name: 'buildAtriumShedHouse', fn: (lot, mats, rnd) => JB.buildAtriumShedHouse(lot, mats, rnd, { lotW: 11, lotD: 12, tier: 2 }), seeds: [1, 2, 3, 4] },
  { name: 'buildKonbini (1F)', fn: (lot, mats, rnd) => JB.buildKonbini(lot, mats, rnd, { w: 13.5, d: 11.5, twoStorey: false, detail: true, shopSides: { left: true, right: true, back: false } }), seeds: [1, 2] },
  { name: 'buildKonbini (2F)', fn: (lot, mats, rnd) => JB.buildKonbini(lot, mats, rnd, { w: 13.5, d: 11.5, twoStorey: true, detail: true, shopSides: { left: false, right: true, back: true } }), seeds: [1, 2] },
  { name: 'buildMachiyaShop', fn: (lot, mats, rnd) => JB.buildMachiyaShop(lot, mats, rnd, { w: 7.4, d: 10.5, detail: true, signSeed: 1, shopSides: { left: false, right: false, back: false } }), seeds: [1, 2] },
  { name: 'buildMachiyaShop (corner)', fn: (lot, mats, rnd) => JB.buildMachiyaShop(lot, mats, rnd, { w: 8.2, d: 10.5, detail: true, signSeed: 2, shopSides: { left: true, right: false, back: true } }), seeds: [1, 2] },
  { name: 'buildShotengaiBuilding', fn: (lot, mats, rnd) => JB.buildShotengaiBuilding(lot, mats, rnd, { w: 8.2, d: 11.5, storeys: 3, detail: true, signSeed: 3, shopSides: { left: false, right: true, back: false } }), seeds: [1, 2, 3, 4] },
  { name: 'buildKissatenCorner', fn: (lot, mats, rnd) => JB.buildKissatenCorner(lot, mats, rnd, { w: 9.2, d: 10.2, detail: true, shopSides: { left: false, right: true, back: false } }), seeds: [1, 2] },
  { name: 'buildNeighborhoodSuper', fn: (lot, mats, rnd) => JB.buildNeighborhoodSuper(lot, mats, rnd, { w: 16.5, d: 13.5, detail: true, shopSides: { left: true, right: true, back: false } }), seeds: [1, 2] },
  { name: 'buildShochikuzaTheatre', fn: (lot, mats, rnd) => JB.buildShochikuzaTheatre(lot, mats, rnd, { w: 13.6, d: 12.4 }), seeds: [1] },
  { name: 'buildDotonboriImaiSukiya', fn: (lot, mats, rnd) => JB.buildDotonboriImaiSukiya(lot, mats, rnd, { w: 9.8, d: 11.8, shopSides: { left: false, right: false, back: false } }), seeds: [1] },
  { name: 'buildJapaneseMansion (solid 1F)', fn: (lot, mats, rnd) => JB.buildJapaneseMansion(lot, mats, rnd, { w: 16.5, d: 11.6, storeys: 5, signSeed: 1, shopSides: null }), seeds: [1, 2] },
  { name: 'buildJapaneseMansion (1F shops)', fn: (lot, mats, rnd) => JB.buildJapaneseMansion(lot, mats, rnd, { w: 16.5, d: 11.6, storeys: 5, signSeed: 2, shopSides: { front: true, back: true, left: true, right: true } }), seeds: [1, 2] },
];

let totalFindings = 0;
const groupedByCallers = new Map();

for (const tc of TEST_CASES) {
  let caseMax = 0;
  for (const seed of tc.seeds) {
    const { mats, pieces } = createAuditMats();
    const lot = new JB.LotContext(0, 0, 0, 0, null);
    const rnd = mulberry32(seed * 9973 + 13);
    tc.fn(lot, mats, rnd);
    const overlaps = findCoplanarOverlaps(pieces);
    if (overlaps.length > caseMax) caseMax = overlaps.length;
    for (const ov of overlaps) {
      totalFindings++;
      const m1 = ov.a.mat.replace(/\[\d+\]/g, '[]');
      const m2 = ov.b.mat.replace(/\[\d+\]/g, '[]');
      const c1 = `${ov.a.caller}(${m1})`;
      const c2 = `${ov.b.caller}(${m2})`;
      const gKey = c1 < c2 ? `${c1} <-> ${c2}` : `${c2} <-> ${c1}`;
      const existing = groupedByCallers.get(gKey);
      if (!existing || ov.area > existing.maxArea) {
        groupedByCallers.set(gKey, {
          key: gKey,
          builder: tc.name,
          count: (existing?.count || 0) + 1,
          maxArea: Math.max(existing?.maxArea || 0, ov.area),
          normal: ov.normal.map((v) => Number(v.toFixed(2))),
          d: Number(ov.d.toFixed(3)),
        });
      } else {
        existing.count++;
      }
    }
  }
  const status = caseMax === 0 ? 'PASS (0 coplanar)' : `FAIL (${caseMax} overlapping pairs)`;
  console.log(`[coplanar] ${tc.name.padEnd(34)} ${status}`);
}

const sortedGroups = Array.from(groupedByCallers.values()).sort((a, b) => b.maxArea - a.maxArea);
console.log(`\nTotal unique coplanar caller-pairs: ${sortedGroups.length} (total hits across seeds: ${totalFindings})`);
for (const g of sortedGroups.slice(0, MAX_REPORT)) {
  console.log(
    `  area=${g.maxArea.toFixed(4)}m²  hits=${String(g.count).padStart(2)}  n=[${g.normal.join(',')}] d=${g.d}  [${g.builder}]  ${g.key}`,
  );
}

if (STRICT && sortedGroups.length > 0) {
  process.exit(1);
}
