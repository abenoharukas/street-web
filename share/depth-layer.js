/**
 * Global Coplanar Depth Layering & Static Coplanar Conflict Resolution
 *
 * Mirrors the engine-level depth layering architecture from `nsgo-game` / `street-nsgo`:
 * 1. Semantic DepthLayer hierarchy (`polygonOffset` depthBias) for all ground, paving,
 *    parking, park, road marking, and architectural facade/window/lattice materials.
 * 2. Automatic static coplanar overlap resolution for same-material merged geometries
 *    inside `Bucket._buildMeshFromList` across horizontal (+Y) and vertical (±X, ±Z) planes.
 */

const EXACT_DEPTH_LAYERS = new Map([
  // Base terrain & distant sprawl pads (lowest)
  ['ground', -6],
  ['distant_urban_ground', -5],
  ['distant_road_asphalt', -5],
  ['lot_pad', -5],

  // Roads & parking aprons
  ['road_asphalt', -4],
  ['lane_asphalt', -4],
  ['asphalt_apron', -3],
  ['plaza_border', -3],

  // Decomposed granite / gravel & base concrete slabs
  ['park_gravel_ground', -2],
  ['concrete', -1],
  ['stack_concrete', -1],

  // Walkways & architectural glazing (sit cleanly above walls, door backings & concrete)
  ['sidewalk', 1],
  ['win_dark', 1],
  ['glass_dark', 1],
  ['frosted_panel', 1],
  ['shop_glass', 1],

  // Protruding wood/metal lattices & trims (sit cleanly in front of glazing)
  ['wood_warm', 2],
  ['silver_metal', 2],
  ['arch_gold_trim', 2],

  // Lawns (sit cleanly above terrain, concrete, gravel, asphalt aprons & sidewalks)
  ['plaza_lawn', 3],
  ['park_grass', 3],
  ['lawn', 3],
  ['stack_lawn', 3],
  ['stack3_lawn', 3],

  // Road markings, tactile paving, drainage & covers
  ['ditch_slab', 4],
  ['manhole_cover', 4],
  ['road_paint', 4],
  ['tactile_yellow', 4],

  // Stencils & surface decals
  ['road_tomare', 5],
]);

const PREFIX_DEPTH_LAYERS = [
  ['window_', 1],
  ['distant_win_', 1],
  ['sleeve_sign_', 4],
  ['podium_poster_', 5],
];

/**
 * Resolves a semantic integer DepthLayer for a material name.
 * Higher layer values render in front of lower layer values when coplanar.
 */
export function resolveMaterialDepthLayer(materialName) {
  if (!materialName) return 0;
  const nl = String(materialName).toLowerCase();
  const exact = EXACT_DEPTH_LAYERS.get(nl);
  if (exact !== undefined) return exact;

  for (let i = 0; i < PREFIX_DEPTH_LAYERS.length; i++) {
    const [prefix, layer] = PREFIX_DEPTH_LAYERS[i];
    if (nl.startsWith(prefix)) return layer;
  }

  if (nl.includes('road_paint') || nl.includes('marking')) return 4;
  if (nl.includes('lawn') || nl.includes('park_grass')) return 3;
  if (nl.includes('asphalt_apron')) return -3;
  if (nl.includes('asphalt')) return -4;
  return 0;
}

/**
 * Applies screen-invariant depth bias (`polygonOffset`) to a material based on its DepthLayer.
 * Skips transparent, transmissive, or additive materials.
 */
export function applyDepthLayer(material, explicitLayer = undefined) {
  if (!material || material.userData?.depthLayerApplied) return material;
  if (
    material.transparent ||
    (material.transmission ?? 0) > 0 ||
    material.blending === 2 // THREE.AdditiveBlending
  ) {
    return material;
  }

  const layer = explicitLayer !== undefined
    ? explicitLayer
    : (material.userData?.depthLayer ?? resolveMaterialDepthLayer(material.name));

  material.userData = material.userData || {};
  material.userData.depthLayer = layer;
  material.userData.depthLayerApplied = true;

  if (layer !== 0) {
    // Under Reversed-Z, Three.js r187 automatically negates polygonOffsetFactor/Units.
    // 3 ULPs per layer keeps adjacent layers separated without visible bleed-through.
    const nextFactor = -layer;
    const nextUnits = -layer * 3;
    if (!material.polygonOffset) {
      material.polygonOffset = true;
      material.polygonOffsetFactor = nextFactor;
      material.polygonOffsetUnits = nextUnits;
    } else if (Math.abs(nextUnits) > Math.abs(material.polygonOffsetUnits || 0)) {
      material.polygonOffsetFactor = nextFactor;
      material.polygonOffsetUnits = nextUnits;
    }
  }
  return material;
}

/**
 * Traverses a Three.js Object3D subtree (e.g. loaded GLB models or procedural groups)
 * and applies semantic DepthLayer settings to all materials.
 */
export function applyDepthLayersToObject(root) {
  if (!root || typeof root.traverse !== 'function') return root;
  root.traverse((obj) => {
    if (!obj.isMesh || !obj.material) return;
    if (Array.isArray(obj.material)) {
      for (let i = 0; i < obj.material.length; i++) {
        applyDepthLayer(obj.material[i]);
      }
    } else {
      applyDepthLayer(obj.material);
    }
  });
  return root;
}

function resolveAxisPlaneOverlaps(bounds, axisKey, minKey, maxKey, uMinKey, uMaxKey, vMinKey, vMaxKey, deltaSign, geomList, setCoord) {
  const bins = new Map();
  for (let i = 0; i < bounds.length; i++) {
    const b = bounds[i];
    if (!b) continue;
    const uSpan = b[uMaxKey] - b[uMinKey];
    const vSpan = b[vMaxKey] - b[vMinKey];
    if (uSpan < 0.02 || vSpan < 0.02) continue;
    const bin = Math.round(b[axisKey] * 2000);
    let list = bins.get(bin);
    if (!list) {
      list = [];
      bins.set(bin, list);
    }
    list.push(i);
  }

  const nudges = new Int32Array(bounds.length);
  for (const [bin, indices] of bins.entries()) {
    const candidates = [...indices];
    const upper = bins.get(bin + 1);
    if (upper) candidates.push(...upper);
    if (candidates.length < 2) continue;

    for (let aPos = 0; aPos < indices.length; aPos++) {
      const ia = indices[aPos];
      const ba = bounds[ia];
      for (let bPos = 0; bPos < candidates.length; bPos++) {
        const ib = candidates[bPos];
        if (ib <= ia) continue;
        const bb = bounds[ib];
        if (Math.abs(ba[axisKey] - bb[axisKey]) > 5e-4) continue;
        if (
          ba[uMinKey] < bb[uMaxKey] - 1e-3 &&
          ba[uMaxKey] > bb[uMinKey] + 1e-3 &&
          ba[vMinKey] < bb[vMaxKey] - 1e-3 &&
          ba[vMaxKey] > bb[vMinKey] + 1e-3
        ) {
          nudges[ib] = Math.max(nudges[ib], nudges[ia] + 1);
        }
      }
    }
  }

  for (let i = 0; i < bounds.length; i++) {
    if (nudges[i] === 0) continue;
    const pos = geomList[i].attributes.position;
    const d = Math.min(nudges[i], 4) * 0.0008 * deltaSign;
    for (let v = 0; v < pos.count; v++) {
      setCoord(pos, v, d);
    }
    pos.needsUpdate = true;
    bounds[i][minKey] += d;
    bounds[i][maxKey] += d;
  }
}

/**
 * Resolves same-material coplanar overlaps inside a geometry batch before merging.
 * Detects geometries sharing the same outward plane (+Y, +X, -X, +Z, -Z within 0.5mm)
 * with overlapping 2D projections and applies a 0.8mm outward separation.
 */
export function resolveStaticCoplanarGeometries(geomList) {
  if (!geomList || geomList.length < 2 || geomList.length > 512) return;

  const n = geomList.length;
  const bounds = new Array(n);

  for (let i = 0; i < n; i++) {
    const g = geomList[i];
    const pos = g?.attributes?.position;
    if (!pos || pos.count === 0) continue;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let v = 0; v < pos.count; v++) {
      const x = pos.getX(v);
      const y = pos.getY(v);
      const z = pos.getZ(v);
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    bounds[i] = { minX, maxX, minY, maxY, minZ, maxZ };
  }

  resolveAxisPlaneOverlaps(bounds, 'maxY', 'minY', 'maxY', 'minX', 'maxX', 'minZ', 'maxZ', 1, geomList, (pos, v, d) => pos.setY(v, pos.getY(v) + d));
  resolveAxisPlaneOverlaps(bounds, 'maxZ', 'minZ', 'maxZ', 'minX', 'maxX', 'minY', 'maxY', 1, geomList, (pos, v, d) => pos.setZ(v, pos.getZ(v) + d));
  resolveAxisPlaneOverlaps(bounds, 'minZ', 'minZ', 'maxZ', 'minX', 'maxX', 'minY', 'maxY', -1, geomList, (pos, v, d) => pos.setZ(v, pos.getZ(v) + d));
  resolveAxisPlaneOverlaps(bounds, 'maxX', 'minX', 'maxX', 'minZ', 'maxZ', 'minY', 'maxY', 1, geomList, (pos, v, d) => pos.setX(v, pos.getX(v) + d));
  resolveAxisPlaneOverlaps(bounds, 'minX', 'minX', 'maxX', 'minZ', 'maxZ', 'minY', 'maxY', -1, geomList, (pos, v, d) => pos.setX(v, pos.getX(v) + d));
}
