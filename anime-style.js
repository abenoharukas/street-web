// Japanese Animation Rendering Pipeline (TSL / WebGPURenderer)
// Combines:
//   1. Unmistakable Cel-Anime Visual Identity (Street Close-Up to 2600 m Overview):
//      - Clean flat-planed 3-band Cel shading with only restrained material micro-relief,
//        zero procedural diagonal wall streaks and zero sawtooth shadow-map quantization.
//      - Muted grey-blue shadows vs warm ivory sunlit cels, automatically weather-damped
//        in rain/dusk so overcast streets stay cozy and never overexpose.
//      - Dark one-pixel retro-anime ink contours (foreground-owned silhouettes + forward-difference
//        `[E, S]` structural creases) active from close-up streets all the way to 2600 m Overview towers.
//      - Layered cerulean-blue / sunset-rose anime aerial perspective unifying distant city horizons.
//   2. `after-rain` Optical & Wet-Street Craft:
//      - Physical dielectric dark wet asphalt + ~30% static mirror puddles (Reversed-Z 3D linear-HDR SSR).
//      - 4-octave progressive 13-tap hexagonal downsample + 9-tap tent upsample linear-HDR optical bloom.
//      - Color-preserving Anime Poster-Color Shoulder Curve (never ACES gray-mud desaturation!).
//
// NOTE: Loaded glTF hero building materials (The Stack, Highrise House, etc.) are NEVER mutated.
import * as THREE from 'three/webgpu';
import {
  DepthTexture,
  FloatType,
  HalfFloatType,
  LinearFilter,
  Matrix4,
  NearestFilter,
  NodeMaterial,
  NodeUpdateType,
  PerspectiveCamera,
  QuadMesh,
  RenderTarget,
  RendererUtils,
  TempNode,
  UnsignedByteType,
  Vector2,
} from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  bool,
  cameraPosition,
  clamp,
  dFdx,
  dFdy,
  diffuseColor,
  dot,
  emissive,
  exp,
  float,
  floor,
  fract,
  frontFacing,
  fwidth,
  int,
  length,
  max,
  metalness,
  min,
  mix,
  nodeObject,
  normalViewGeometry,
  normalWorld,
  normalWorldGeometry,
  normalize,
  output,
  passTexture,
  perspectiveDepthToViewZ,
  positionWorld,
  pow,
  property,
  reflect,
  roughness,
  sRGBTransferOETF,
  smoothstep,
  specularColor,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { classifyEmissiveMaterial } from './atmosphere.js';

export const ANIME_KIND_GOUACHE_ARCH = 0;    // Architectural facades, concrete, wood, roofs, towers
export const ANIME_KIND_GOUACHE_GROUND = 1;  // Roads, sidewalks, promenade pavers, plazas
export const ANIME_KIND_GOUACHE_FOLIAGE = 2; // Garden pines, broadleaf clusters, lawns, hedges, planters
export const ANIME_KIND_CEL_SUBJECT = 3;     // Foreground vehicles, bicycles, vending machines, signs, street props
export const ANIME_KIND_LUMINOUS = 4;        // Glowing lanterns, lamps, neon & vehicle lights (true linear HDR bloom)

// 1400 m keeps Overview heroes and nearby town blocks crisp while dropping fine
// outlines and G-Buffer work from the distant city shell.
const ANIME_GBUF_FAR = 1400.0;

const LUMINOUS_KEYWORDS = [
  'lantern', 'chochin', 'warm_lamp', 'terrace_lamp', 'street_lamp',
  'shop3d_lamp', 'marquee_bulb', 'cove_warm',
  'fugu_glow', 'tower_beacon', 'headlamp_on', 'taillamp_on', 'amber_on',
  'headlamp', 'taillamp', 'red glass', 'backlight', 'orange glass',
  'neon', 'bulb', 'halo', 'light_strip', 'headlight', 'taillight',
];

const FOLIAGE_KEYWORDS = [
  'foliage', 'hedge', 'flower', 'leaf', 'leaves', 'grass', 'lawn', 'shrub', 'bush', 'planter_plant',
];

const GROUND_KEYWORDS = [
  'paver', 'asphalt', 'sidewalk', 'road', 'lane', 'curb', 'tactile',
  'plaza', 'ground', 'terrain', 'ditch_slab', 'drain_grate', 'manhole_cover',
];

const CEL_SUBJECT_KEYWORDS = [
  'kei_car', 'car_', 'car paint', 'lowercladding', 'trimblack', 'wheeltire', 'wheelrim', 'caliperred', 'numberplate',
  'vehicle', 'truck', 'van', 'bus', 'train', 'tram',
  'bicycle', 'bike', 'scooter',
  'vending', 'vend_', 'postbox', 'mailbox', 'bench', 'bollard', 'cone', 'safety_orange',
  'sign', 'fascia', 'poster', 'banner', 'noren', 'awning', 'canopy', 'umbrella',
  'ac_unit', 'ac_body', 'trash', 'bin', 'crate', 'hydrant', 'meter', 'clock',
  'futon', 'kani_', 'dragon_', 'gyoza_', 'kei_plate', 'mirror_chrome', 'street_flag', 'pole_plaque', 'pole_reflector',
];

const FLAT_OVERLAY_NAMES = new Set([
  'road_paint',
  'road_tomare',
  'distant_road_asphalt',
  'distant_urban_ground',
  'lot_pad',
  'asphalt_apron',
]);

export function isWetGroundMaterialName(nameLower) {
  if (!nameLower || nameLower.includes('grass') || nameLower.includes('lawn')) return false;
  for (let i = 0; i < GROUND_KEYWORDS.length; i++) {
    if (nameLower.includes(GROUND_KEYWORDS[i])) return true;
  }
  return false;
}

export function isFlatOverlayMaterialName(nameLower) {
  return FLAT_OVERLAY_NAMES.has(nameLower);
}

export function classifyAnimeMaterialKind(matName, { isTower = false, isWetGround = false } = {}) {
  const nl = (matName || '').toLowerCase();

  if (classifyEmissiveMaterial(matName)) {
    return ANIME_KIND_LUMINOUS;
  }
  for (let i = 0; i < LUMINOUS_KEYWORDS.length; i++) {
    if (nl.includes(LUMINOUS_KEYWORDS[i])) return ANIME_KIND_LUMINOUS;
  }
  for (let i = 0; i < FOLIAGE_KEYWORDS.length; i++) {
    if (nl.includes(FOLIAGE_KEYWORDS[i])) return ANIME_KIND_GOUACHE_FOLIAGE;
  }
  if (isWetGround) {
    return ANIME_KIND_GOUACHE_GROUND;
  }
  for (let i = 0; i < GROUND_KEYWORDS.length; i++) {
    if (nl.includes(GROUND_KEYWORDS[i])) return ANIME_KIND_GOUACHE_GROUND;
  }
  if (!isTower) {
    for (let i = 0; i < CEL_SUBJECT_KEYWORDS.length; i++) {
      if (nl.includes(CEL_SUBJECT_KEYWORDS[i])) return ANIME_KIND_CEL_SUBJECT;
    }
  }
  return ANIME_KIND_GOUACHE_ARCH;
}

// ------------------------------------------------------------------ Shared TSL Noise & Anime Color Helpers

const LUMA_VEC = vec3(0.2126, 0.7152, 0.0722);

const animeHash21 = Fn(([p]) => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031)).toVar();
  p3.addAssign(dot(p3, vec3(p3.y, p3.z, p3.x).add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
}, { p: 'vec2', return: 'float' });

const animeVNoise = Fn(([p]) => {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  const a = animeHash21(i);
  const b = animeHash21(i.add(vec2(1.0, 0.0)));
  const c = animeHash21(i.add(vec2(0.0, 1.0)));
  const d = animeHash21(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}, { p: 'vec2', return: 'float' });

const animeFbm3 = Fn(([pIn]) => {
  const v = float(0.0).toVar();
  const p = vec2(pIn).toVar();
  let amp = 0.52;
  for (let i = 0; i < 3; i++) {
    v.addAssign(animeVNoise(p).mul(amp));
    p.assign(p.mul(2.07).add(vec2(13.7, 7.9)));
    amp *= 0.5;
  }
  return v;
}, { pIn: 'vec2', return: 'float' });

const animeWorldUV = Fn(([worldPos, geomN]) => {
  const an = abs(geomN);
  const isY = an.y.greaterThanEqual(an.x).and(an.y.greaterThanEqual(an.z));
  const isX = an.x.greaterThanEqual(an.z);
  return isY.select(
    worldPos.xz,
    isX.select(vec2(worldPos.z, worldPos.y), worldPos.xy),
  );
});

// Poster-color anime pigment: restrained chroma + a faint warm base so colors read like opaque cel paint.
const animePosterPigment = Fn(([cIn, satBoost]) => {
  const luma = dot(cIn, LUMA_VEC);
  const sat = mix(vec3(luma), cIn, satBoost);
  return clamp(sat.add(vec3(0.010, 0.009, 0.006)), vec3(0.0), vec3(1.45));
});

// Quantizes 3D streetlamp/shop PointLight pools into 3 crisp anime cel-airbrush bands.
const animePosterizeLightPool = Fn(([localLit]) => {
  const lum = max(localLit.r, max(localLit.g, localLit.b));
  const safeLum = max(lum, 1e-4);
  const hue = localLit.div(safeLum);
  const b1 = smoothstep(0.03, 0.08, lum).mul(0.18);
  const b2 = smoothstep(0.16, 0.26, lum).mul(0.34);
  const b3 = smoothstep(0.45, 0.65, lum).mul(0.52);
  const softCarry = lum.mul(0.26);
  return lum.greaterThan(0.0008).select(hue.mul(b1.add(b2).add(b3).add(softCarry)), vec3(0.0));
});

// Soft Anime Color-Preserving Tonemap: keeps cel color separation without pushing chroma into neon.
const animeColorTonemapSRGB = Fn(([hdrLinear]) => {
  const x = max(hdrLinear, vec3(0.0));
  // Barely-cool shadows -> warm-neutral highlights.
  const splitTone = mix(vec3(0.98, 1.00, 1.025), vec3(1.012, 1.004, 0.988), smoothstep(0.02, 0.24, dot(x, LUMA_VEC)));
  const xc = x.mul(splitTone);

  // Airy shoulder curve with gentle chroma retention.
  const mapped = xc.mul(xc.mul(0.26).add(1.0)).div(xc.mul(0.88).add(1.0));
  const lumaMapped = dot(mapped, LUMA_VEC);
  const graded = clamp(mix(vec3(lumaMapped), mapped, 1.05), vec3(0.0), vec3(1.0));
  return sRGBTransferOETF(graded);
});

const evalPuddleField = Fn(([wp, normalY]) => {
  const slopeFlat = smoothstep(0.92, 0.992, normalY);
  const puddleMacro = animeFbm3(wp.mul(0.095).add(vec2(5.2, 1.9)));
  const puddleDetail = animeVNoise(wp.mul(0.28).add(vec2(11.4, 8.6))).mul(0.22);
  return puddleMacro.mul(0.84).add(puddleDetail).mul(mix(0.82, 1.04, slopeFlat));
});

// ------------------------------------------------------------------ Shared Uniform Bundle

export function createAnimeSharedUniforms() {
  return {
    uAnimeMode: uniform(0.0),
    uKeyDir: uniform(new THREE.Vector3(0.5, 0.6, -0.5)),
    uKeyColor: uniform(new THREE.Color(1.0, 0.95, 0.88)),
    uKeyIntensity: uniform(1.2),
    uSkySunDir: uniform(new THREE.Vector3(0.5, 0.4, -0.6)),
    uAfterglow: uniform(0.0),
    uNightT: uniform(0.0),
    uGlowFactor: uniform(0.0),
    uHemiSky: uniform(new THREE.Color('#7fb5ec')),
    uHemiGround: uniform(new THREE.Color('#2f2d2a')),
    uHemiIntensity: uniform(0.36),
    uFogColor: uniform(new THREE.Color('#bdd7ea')),
    uFogFar: uniform(8600.0),
    uFogEnabled: uniform(1.0),
    uGlowColor: uniform(new THREE.Color('#fff4de')),
    uGlowStrength: uniform(0.44),
    uRoseColor: uniform(new THREE.Color('#e38578')),
    uWetness: uniform(0.0),
    uExposure: uniform(0.75),
    uHalationEnabled: uniform(1.0),
    uTime: uniform(0.0),
    uRoomGlowLo: uniform(0.07),
    uRoomGlowHi: uniform(0.55),
  };
}

// ------------------------------------------------------------------ Shinkai / Ghibli Layered Cerulean Aerial Perspective

function buildAnimeAerialHazeFn(u) {
  return Fn(([lit, dist, viewDir]) => {
    const outCol = vec3(lit).toVar();
    If(u.uFogEnabled.greaterThan(0.5), () => {
      const nightT = clamp(u.uNightT, 0.0, 1.0);
      const afterglow = clamp(u.uAfterglow, 0.0, 1.0);
      const wet = clamp(u.uWetness, 0.0, 1.0);

      // Crisp foreground & mid-ground (<260 m stays 100% punchy), clear Shinkai cerulean aerial layering across 260 m..5000 m!
      const span = max(u.uFogFar.mul(0.58).sub(260.0), 320.0);
      const rawT = clamp(dist.sub(260.0).div(span), 0.0, 0.60);
      // Subtle painted anime depth planes in far city sprawl
      const layeredT = mix(rawT, floor(rawT.mul(7.0).add(0.35)).div(7.0), 0.16);

      const ray = viewDir.negate();
      const sunD = normalize(u.uSkySunDir);
      const scatter = pow(max(dot(ray, sunD), 0.0), 3.6).mul(0.48).mul(u.uGlowStrength);

      const dayBlue = mix(vec3(0.36, 0.72, 1.00), vec3(0.28, 0.42, 0.64), wet.mul(0.65));
      const dayHaze = mix(u.uFogColor, dayBlue, float(0.62).mul(float(1.0).sub(nightT)));
      const duskHaze = mix(
        dayHaze,
        u.uRoseColor.mul(0.76).add(vec3(0.10, 0.08, 0.26)),
        clamp(afterglow.mul(0.64), 0.0, 0.68),
      );
      const nightHaze = mix(
        duskHaze,
        vec3(0.022, 0.045, 0.140).add(u.uFogColor.mul(0.32)),
        nightT.mul(0.80),
      );
      const hazeCol = nightHaze.add(u.uGlowColor.mul(scatter));

      const litPeak = max(lit.r, max(lit.g, lit.b));
      const keepEm = smoothstep(0.55, 1.35, litPeak).mul(nightT).mul(0.60);
      outCol.assign(mix(lit, hazeCol, layeredT.mul(float(1.0).sub(keepEm))));
    });
    return outCol;
  });
}

// ------------------------------------------------------------------ Clean Dual-Track Cel-Anime Surface Node

function attachAnimeStreetMaterial(material, u, applyAerialHaze) {
  if (!material || material.userData?.animeHooked) return;
  if (!material.isMeshStandardMaterial && !material.isMeshPhysicalMaterial) return;
  if (material.blending === THREE.AdditiveBlending) return;

  const matName = material.name || '';
  const nl = matName.toLowerCase();
  const isWetGround = !material.transparent && isWetGroundMaterialName(nl);
  const kind = classifyAnimeMaterialKind(matName, { isTower: false, isWetGround });
  const isCel = kind === ANIME_KIND_CEL_SUBJECT;
  const isFoliage = kind === ANIME_KIND_GOUACHE_FOLIAGE;
  const isCutoutFoliage = isFoliage && material.userData?.animeCutoutFoliage === true;
  const isGround = kind === ANIME_KIND_GOUACHE_GROUND;
  const isLuminous = kind === ANIME_KIND_LUMINOUS;
  const isLantern =
    (nl.includes('lantern') || nl.includes('chochin') || nl.includes('fugu_glow')) &&
    !nl.includes('chochin_core');

  // Sample European fan-arc cobblestones in TRUE world meters (0.38 tile/m => ~1.3 m fan arcs, ~9-10 cm bricks)
  // so 6 m pocket parks, 12 m vacant lots, and 300 m plazas ALL share crisp real-world brick proportions!
  const isCobbleFan =
    (nl === 'plaza_lawn' || nl === 'lot_pad' || nl === 'park_gravel_ground') &&
    Boolean(material.map);
  if (isCobbleFan) {
    const cobbleTex = material.map;
    const cobbleTint = material.color ? material.color.clone() : new THREE.Color(0xffffff);
    material.colorNode = texture(cobbleTex, positionWorld.xz.mul(0.38)).rgb.mul(uniform(cobbleTint));
    material.map = null;
    material.normalMap = null;
    material.roughnessMap = null;
    material.roughness = 0.88;
  }

  material.userData.animeHooked = true;
  material.userData.animeKind = kind;
  material.userData.animeWetGround = isWetGround;
  material.userData.animeFlatOverlay = isFlatOverlayMaterialName(nl);

  const variantKey = `${kind}|${isWetGround ? 1 : 0}|${isLantern ? 1 : 0}|${isCutoutFoliage ? 1 : 0}`;
  const shared = getSharedAnimeVariantNodes(u, applyAerialHaze, variantKey, {
    isCel,
    isFoliage,
    isCutoutFoliage,
    isGround,
    isLuminous,
    isWetGround,
    isLantern,
  });

  if (material.receivedShadowNode) {
    const prevReceivedShadow = material.receivedShadowNode;
    material.receivedShadowNode = Fn(([shadowVal]) => {
      const resolved = prevReceivedShadow(shadowVal);
      shared.shadowOccProp.assign(clamp(float(1.0).sub(resolved.r), 0.0, 1.0));
      return resolved;
    });
  } else {
    material.receivedShadowNode = shared.receivedShadowNode;
  }
  material.outputNode = shared.outputNode;
  const prevCacheKey = material.customProgramCacheKey;
  material.customProgramCacheKey = () =>
    `${typeof prevCacheKey === 'function' ? prevCacheKey.call(material) : ''}|anime:${variantKey}`;
  material.needsUpdate = true;
}

const _animeVariantCache = new WeakMap();

function getSharedAnimeVariantNodes(u, applyAerialHaze, variantKey, {
  isCel,
  isFoliage,
  isCutoutFoliage,
  isGround,
  isLuminous,
  isWetGround,
  isLantern,
}) {
  let byUniforms = _animeVariantCache.get(u);
  if (!byUniforms) {
    byUniforms = new Map();
    _animeVariantCache.set(u, byUniforms);
  }
  let entry = byUniforms.get(variantKey);
  if (entry) return entry;

  const shadowOccProp = property('float', 'animeShadowOcc');
  const receivedShadowNode = Fn(([shadowVal]) => {
    shadowOccProp.assign(clamp(float(1.0).sub(shadowVal.r), 0.0, 1.0));
    return shadowVal;
  });

  const animeOutFn = Fn(() => {
    const rawGeomN = normalize(normalWorldGeometry);
    const geomN = isCutoutFoliage ? rawGeomN : frontFacing.select(rawGeomN, rawGeomN.negate());
    const wuv = animeWorldUV(positionWorld, geomN);
    const wuvFw = max(
      abs(dFdx(wuv.x)).add(abs(dFdy(wuv.x))),
      abs(dFdx(wuv.y)).add(abs(dFdy(wuv.y))),
    );
    const toKeyTop = normalize(u.uKeyDir);
    const ndlProbe = dot(geomN, toKeyTop);
    const fwHint = fwidth(ndlProbe);
    const uvCoord = isLantern ? uv() : vec2(0.0);

    const finalOut = vec4(output).toVar();

    If(u.uAnimeMode.greaterThan(0.5), () => {
      // Pure pre-metalness base color; normal maps are reintroduced only as subtle relief below.
      const rawBase = clamp(
        diffuseColor.rgb.add(specularColor).sub(float(0.04).mul(float(1.0).sub(metalness))),
        vec3(0.0),
        vec3(1.5),
      );

      const toEye = cameraPosition.sub(positionWorld);
      const dist = length(toEye);
      const viewDir = dist.greaterThan(1e-4).select(toEye.div(dist), vec3(0.0, 0.0, 1.0));

      const nightT = clamp(u.uNightT, 0.0, 1.0);
      const afterglow = clamp(u.uAfterglow, 0.0, 1.0);
      const damp = isWetGround ? clamp(u.uWetness, 0.0, 1.0) : float(0.0);
      const rainOvercast = clamp(u.uWetness, 0.0, 1.0);

      // Smooth out faint 2% procedural stucco pixel noise on clean architectural walls so anime walls are spotless!
      const baseLuma = dot(rawBase, LUMA_VEC);
      const smoothArchBase = (!isCel && !isFoliage && !isGround && !isLuminous)
        ? mix(rawBase, vec3(baseLuma).mul(mix(vec3(1.0), rawBase.div(max(baseLuma, 0.05)), 1.06)), 0.78)
        : rawBase;
      // Keep architecture readable and warm, foliage earthy, and foreground props only gently punched up.
      const albedo = animePosterPigment(smoothArchBase, float(isCel ? 1.20 : (isCutoutFoliage ? 1.04 : (isFoliage ? 0.82 : 1.12)))).toVar();

      // Volumetric Anime Clump Foliage Shading (`一团一团`, inspired by forest-scene/src/toon.js):
      // Smoothly shaded rounded puffs with deep teal-emerald shadow pockets, rich midtone body,
      // warm sunlit chartreuse/amber crown cap, and soft backlit silhouette rim.
      if (isFoliage) {
        const clumpN = normalize(geomN.add(vec3(0.0, 0.28, 0.0)));
        const crownLit = clamp(dot(clumpN, toKeyTop).mul(0.58).add(0.42).add(clumpN.y.mul(0.14)), 0.0, 1.0);
        const leafUV = animeWorldUV(positionWorld, clumpN);
        const leafMacro = animeFbm3(leafUV.mul(1.65).add(vec2(positionWorld.y.mul(0.72), 2.3)));
        const leafFine = animeFbm3(leafUV.mul(8.5).add(vec2(4.1, 9.7)));
        const leafCell = floor(leafUV.mul(18.0));
        const leafJitter = vec2(
          animeHash21(leafCell),
          animeHash21(leafCell.add(vec2(37.1, 17.7))),
        ).sub(0.5).mul(0.52);
        const leafLocal = fract(leafUV.mul(18.0)).sub(0.5).sub(leafJitter);
        const leafDot = float(1.0).sub(smoothstep(0.10, 0.23, length(vec2(leafLocal.x.mul(1.25), leafLocal.y))));
        const leafTone = animeHash21(leafCell.add(vec2(11.3, 29.7)));
        const clumpVal = clamp(
          crownLit
            .add(leafMacro.sub(0.48).mul(0.20))
            .add(leafFine.sub(0.5).mul(0.12))
            .add(leafDot.mul(leafTone).mul(0.16)),
          0.0,
          1.0,
        );
        const cBand1 = smoothstep(0.22, 0.34, clumpVal);
        const cBand2 = smoothstep(0.52, 0.66, clumpVal);
        // Deep green shade -> leafy midtone -> warm chartreuse sunlit tips. Small
        // leaf dots and backlighting keep dense crowns luminous instead of flat.
        const colDeep = albedo.mul(vec3(0.34, 0.48, 0.46));
        const colMid = albedo.mul(vec3(0.80, 0.98, 0.72));
        const colTop = isCutoutFoliage
          ? albedo.mul(vec3(1.10, 1.13, 0.90))
          : albedo.mul(vec3(1.35, 1.22, 0.62));
        // Tree cutouts already carry painted dabs and a torn alpha silhouette.
        // Preserve that texture instead of covering it with procedural leaf dots
        // or the warm chartreuse wash used by the solid shrub crowns.
        const clumpCol = (isCutoutFoliage
          ? mix(
            mix(albedo.mul(vec3(0.40, 0.55, 0.52)), albedo.mul(vec3(0.83, 0.95, 0.78)), cBand1),
            colTop,
            cBand2.mul(0.72),
          )
          : mix(mix(colDeep, colMid, cBand1), colTop, cBand2)).toVar();
        if (!isCutoutFoliage) {
          const backlit = pow(clamp(dot(viewDir, toKeyTop).mul(-1.0), 0.0, 1.0), 1.6);
          const transmit = backlit.mul(leafDot.mul(0.65).add(leafTone.mul(0.35))).mul(0.24);
          clumpCol.assign(clumpCol.add(colTop.mul(transmit)));
        }
        const fres = float(1.0).sub(clamp(abs(dot(clumpN, viewDir)), 0.0, 1.0));
        const rimGlow = pow(fres, 2.6).mul(max(clumpN.y, 0.0)).mul(0.26);
        albedo.assign(mix(clumpCol, colTop.mul(1.04), rimGlow));
      }

      const hemi = clamp(geomN.y.mul(0.5).add(0.5), 0.0, 1.0);
      const keyCol = u.uKeyColor;

      // Weather-aware sun factor: full punchy anime cel contrast on sunny/clear days (~1.0),
      // naturally damped in rain/overcast (~0.25) so rainy streets NEVER look like an overexposed studio!
      const sunPresence = clamp(u.uKeyIntensity.div(3.4), 0.0, 1.08);
      const weatherCalm = float(1.0).sub(rainOvercast.mul(0.24));

      // Cozy anime palette: grey-blue ambient shadows and warm ivory/apricot direct light.
      const dayShadowTint = mix(
        mix(vec3(0.58, 0.66, 0.80), vec3(0.62, 0.55, 0.58), afterglow),
        vec3(0.42, 0.48, 0.56),
        rainOvercast.mul(0.52),
      );
      const nightShadowTint = vec3(0.13, 0.20, 0.40);
      const shadowTint = mix(dayShadowTint, nightShadowTint, nightT);

      const dayLitTint = mix(vec3(1.10, 1.06, 0.96), vec3(1.22, 0.98, 0.76), afterglow.mul(0.82));
      const nightLitTint = vec3(0.22, 0.36, 0.76);
      const litTint = mix(dayLitTint, nightLitTint, nightT);

      const skyBounce = u.uHemiSky.mul(float(0.26).add(hemi.mul(0.42))).mul(weatherCalm)
        .add(vec3(0.024, 0.056, 0.145).mul(float(1.0).sub(nightT.mul(0.38))));

      const shadowRgb = albedo.mul(
        shadowTint.mul(float(0.78).add(hemi.mul(0.22))).mul(weatherCalm).add(skyBounce.mul(0.36)),
      );
      const fullBrightRgb = albedo.mul(
        litTint.mul(float(0.90).add(sunPresence.mul(0.24)))
          .add(keyCol.mul(0.12).mul(sunPresence).mul(float(1.0).sub(nightT.mul(0.65)))),
      );
      // In heavy rain (`sunPresence ~ 0.28`), `brightRgb` calms down toward overcast gouache midtone (zero studio glare!)
      const brightRgb = mix(
        mix(shadowRgb, fullBrightRgb, 0.46),
        fullBrightRgb,
        clamp(sunPresence.mul(float(1.0).sub(rainOvercast.mul(0.55))).add(nightT.mul(0.35)), 0.18, 1.0),
      );
      const midRgb = mix(shadowRgb, brightRgb, 0.62);

      // Graphic cel-anime bands: narrow transitions keep the 80s three-tone read without aliasing.
      const fw = clamp(fwHint.mul(isCel ? 0.38 : 0.46), 0.0025, 0.014);
      const band1 = smoothstep(float(0.04).sub(fw), float(0.04).add(fw), ndlProbe);
      const band2 = smoothstep(float(0.24).sub(fw), float(0.24).add(fw), ndlProbe);

      const geomCelRgb = mix(shadowRgb, midRgb, band1).toVar();
      geomCelRgb.assign(mix(geomCelRgb, brightRgb, band2));

      // Crisp anime cast-shadow terminator (still grazing-guarded to prevent PCF moiré on near-parallel walls)
      const grazingGuard = smoothstep(0.05, 0.28, ndlProbe);
      const cleanShadowVis = float(1.0).sub(shadowOccProp.mul(grazingGuard));
      const effCastVis = mix(smoothstep(0.42, 0.56, cleanShadowVis), float(1.0), nightT.mul(0.85));

      const surfaceRgb = mix(shadowRgb, geomCelRgb, effCastVis).toVar();

      if (!isCel && !isFoliage && !isGround && !isLuminous) {
        // Retain just enough PBR normal detail to reveal cladding, jambs and ledges while
        // the broad light/shadow shapes remain clean cel bands.
        const detailN = normalize(mix(geomN, normalWorld, 0.18));
        const detailLight = clamp(dot(detailN, toKeyTop), 0.0, 1.0).sub(clamp(ndlProbe, 0.0, 1.0));
        const relief = detailLight.mul(0.12).mul(sunPresence).mul(float(0.35).add(effCastVis.mul(0.65)));
        surfaceRgb.assign(surfaceRgb.mul(float(1.0).add(relief)));
      }

      if (isCel) {
        // Crisp Cel Specular Band & Anime Backlight Rim on Vehicles, Bikes, Vending Machines & Signs
        const halfV = normalize(toKeyTop.add(viewDir));
        const ndh = max(dot(geomN, halfV), 0.0);
        const specPow = mix(42.0, 14.0, roughness);
        const specVal = pow(ndh, specPow).mul(effCastVis).mul(float(1.0).sub(roughness.mul(0.52)));
        const specBand = smoothstep(float(0.46).sub(fw), float(0.46).add(fw), specVal);
        const specCol = mix(vec3(1.0, 0.98, 0.92), keyCol.mul(0.6).add(vec3(0.55)), 0.35);
        surfaceRgb.addAssign(specCol.mul(specBand.mul(float(0.28).add(metalness.mul(0.26))).mul(clamp(sunPresence.add(0.25), 0.0, 1.0))));

        const fres = float(1.0).sub(clamp(dot(geomN, viewDir), 0.0, 1.0));
        const backlit = clamp(ndlProbe.negate().mul(0.5).add(0.55), 0.0, 1.0);
        const rimVal = fres.mul(fres).mul(float(0.55).add(backlit.mul(0.45))).mul(float(0.35).add(effCastVis.mul(0.65)));
        const rimBand = smoothstep(float(0.55).sub(fw), float(0.55).add(fw), rimVal);
        const rimTint = mix(vec3(0.76, 0.90, 1.12), vec3(1.20, 0.78, 0.50), afterglow);
        surfaceRgb.addAssign(rimTint.mul(rimBand.mul(0.24)));
      } else if (!isGround) {
        // Clean geometric cel glint strip on architectural glass, metal mullions & glazed roof tiles
        If(metalness.greaterThan(0.32).or(roughness.lessThan(0.28)), () => {
          const halfV = normalize(toKeyTop.add(viewDir));
          const ndh = max(dot(geomN, halfV), 0.0);
          const glossBand = smoothstep(0.78, 0.84, ndh).mul(effCastVis).mul(clamp(sunPresence.add(0.2), 0.0, 1.0));
          surfaceRgb.addAssign(mix(vec3(0.86, 0.94, 1.06), keyCol, 0.40).mul(glossBand.mul(0.26)));
        });
      }

      // Extract 3D local PointLight pools (STRICTLY gated to dusk/night/rain `uGlowFactor > 0.03` -> 0% daytime bump noise!)
      const pbrNoEm = max(output.rgb.sub(emissive), vec3(0.0));
      const localGate = smoothstep(0.03, 0.16, u.uGlowFactor).mul(float(1.0).sub(smoothstep(48.0, 80.0, dist)));
      const paintedLocal = vec3(0.0).toVar();
      If(localGate.greaterThan(0.001), () => {
        const hemiEst = mix(u.uHemiGround, u.uHemiSky, hemi).mul(u.uHemiIntensity);
        const sunEst = u.uKeyColor.mul(max(ndlProbe, 0.0).mul(cleanShadowVis).mul(u.uKeyIntensity));
        const baseAmbientEst = rawBase.mul(hemiEst.add(sunEst).mul(0.46).add(vec3(0.05)));
        const local3dLights = max(pbrNoEm.sub(baseAmbientEst), vec3(0.0)).mul(localGate);
        const warmLocal = local3dLights.mul(mix(vec3(1.02, 0.98, 0.94), vec3(1.16, 0.93, 0.72), nightT.mul(0.72)));
        paintedLocal.assign(
          isGround
            ? warmLocal.div(float(1.0).add(warmLocal.mul(1.8))).mul(0.55)
            : animePosterizeLightPool(warmLocal),
        );
      });

      // Rain-Soaked Dark Dielectric Asphalt, Puddle Pockets & Preserved GGX Lamp Ribbons (`after-rain` `road.ts`)
      if (isWetGround) {
        If(damp.greaterThan(0.02).and(geomN.y.greaterThan(0.85)), () => {
          const wp = positionWorld.xz;
          const puddleField = evalPuddleField(wp, geomN.y);
          const puddle = smoothstep(0.475, 0.545, puddleField);
          const wetRim = smoothstep(0.38, 0.48, puddleField).mul(float(1.0).sub(puddle));

          // Deep porous darkening on wet asphalt so mirror puddles & golden lamp ribbons pop with high contrast!
          const tarDarken = float(1.0).sub(
            damp.mul(0.42).add(puddle.mul(0.26)).add(wetRim.mul(0.12)).mul(damp),
          );
          surfaceRgb.assign(surfaceRgb.mul(tarDarken).mul(mix(vec3(1.0), vec3(0.86, 0.93, 1.08), damp.mul(0.65))));

          // Carry real Three.js GGX specular streetlamp ribbons from `pbrNoEm` onto damp rough asphalt
          const estDiffCap = rawBase.mul(float(0.24).add(u.uHemiIntensity.mul(0.80)));
          const ggxRibbons = max(pbrNoEm.sub(estDiffCap), vec3(0.0)).mul(damp).mul(float(1.0).sub(puddle.mul(0.55)));
          surfaceRgb.addAssign(ggxRibbons.mul(0.95));

          // Subtle raindrop splash rings inside close puddles (<15 m)
          const sampleSplashLayer = (uvScaled, seedVec) => {
            const cell = floor(uvScaled);
            const gate = animeHash21(cell.add(seedVec));
            const jx = animeHash21(cell.add(seedVec.add(vec2(7.3, 2.9)))).sub(0.5).mul(0.68);
            const jy = animeHash21(cell.add(seedVec.add(vec2(13.1, 19.7)))).sub(0.5).mul(0.68);
            const rate = float(0.72).add(animeHash21(cell.add(seedVec.add(vec2(29.3, 5.1)))).mul(0.80));
            const maxR = float(0.08).add(animeHash21(cell.add(seedVec.add(vec2(41.7, 11.3)))).mul(0.10));
            const phase = fract(gate.mul(17.3).add(u.uTime.mul(rate)));
            const local = fract(uvScaled).sub(vec2(0.5)).sub(vec2(jx, jy));
            const r = length(local);
            return smoothstep(0.014, 0.0, abs(r.sub(phase.mul(maxR))))
              .mul(float(1.0).sub(phase))
              .mul(step(0.90, gate));
          };
          const rotWp = vec2(
            wp.x.mul(0.798).sub(wp.y.mul(0.602)),
            wp.x.mul(0.602).add(wp.y.mul(0.798)),
          );
          const splash = sampleSplashLayer(wp.mul(2.5), vec2(3.7, 9.1))
            .add(sampleSplashLayer(rotWp.mul(3.6), vec2(21.4, 15.8)))
            .mul(puddle)
            .mul(smoothstep(0.55, 0.92, damp))
            .mul(float(1.0).sub(smoothstep(4.5, 14.5, dist)));
          surfaceRgb.addAssign(vec3(0.36, 0.50, 0.78).mul(splash.mul(0.12)));
        });
      }

      // Emissives: full linear-HDR energy on lamps/lanterns/car lights for 4-octave bloom;
      // soft-knee compression on flat backlit shop signboards so kanji stays razor-sharp.
      const emLuma = dot(emissive, LUMA_VEC);
      const emOut = vec3(emissive).toVar();
      if (isLuminous) {
        emOut.assign(emissive.mul(mix(vec3(1.0), vec3(1.10, 0.95, 0.80), nightT.mul(0.38))));
      } else {
        const signCompress = float(1.0).add(emLuma.mul(mix(0.42, 0.88, nightT)));
        emOut.assign(emissive.div(signCompress).mul(mix(vec3(1.0), vec3(1.10, 0.94, 0.78), nightT.mul(0.45))));
      }
      const localSignDamp = isLuminous
        ? float(1.0)
        : float(1.0).sub(smoothstep(0.26, 0.98, emLuma).mul(0.55));

      const lit = surfaceRgb.add(paintedLocal.mul(localSignDamp)).add(emOut).toVar();

      if (isLantern) {
        const facing = clamp(abs(dot(geomN, viewDir)), 0.0, 1.0);
        const uvDy = abs(fract(uvCoord.y).mul(2.0).sub(1.0));
        const vertOff = max(abs(geomN.y), uvDy.mul(0.65));
        const r2 = float(1.0).sub(facing).mul(2.2).add(vertOff.mul(vertOff).mul(2.0));
        const bulb = exp(r2.mul(-9.5));
        const scatter = float(1.0).div(float(1.0).add(r2.mul(3.0)));
        const celBulb = smoothstep(0.26, 0.44, bulb);
        const celBody = smoothstep(0.18, 0.34, scatter);
        const lanternGlow = rawBase.mul(vec3(1.06, 0.65, 0.34)).mul(float(0.24).add(celBody.mul(0.74)))
          .add(rawBase.mul(vec3(1.12, 0.96, 0.78)).mul(celBulb.mul(2.40)))
          .mul(u.uGlowFactor);
        lit.assign(surfaceRgb.mul(0.70).add(paintedLocal.mul(0.5)).add(lanternGlow).add(emOut.mul(0.38)));
      }

      lit.assign(applyAerialHaze(lit, dist, viewDir));
      finalOut.assign(vec4(lit, diffuseColor.a));
    });

    return finalOut;
  });

  entry = {
    shadowOccProp,
    receivedShadowNode,
    outputNode: animeOutFn(),
  };
  byUniforms.set(variantKey, entry);
  return entry;
}

// ------------------------------------------------------------------ Linear-HDR Multi-Octave Screen-Space AnimePostNode

const _quadMesh = new QuadMesh();
const _drawSize = new Vector2();
let _savedRendererState;

const HEX_TAPS = (() => {
  const taps = [];
  for (let i = 0; i < 6; i++) {
    const aNear = i * (Math.PI / 3);
    const aFar = aNear + Math.PI / 6;
    taps.push({
      nx: Math.cos(aNear) * 0.97,
      ny: Math.sin(aNear) * 0.97,
      fx: Math.cos(aFar) * 2.16,
      fy: Math.sin(aFar) * 2.16,
    });
  }
  return taps;
})();

export class AnimePostNode extends TempNode {
  static get type() {
    return 'AnimePostNode';
  }

  constructor(scene, camera, inputNode, sharedUniforms, placedList = [], bloomNode = null) {
    super('vec4');

    this.scene = scene;
    this.camera = camera;
    this.inputNode = inputNode;
    this.bloomNode = bloomNode;
    this.u = sharedUniforms;
    this.placed = placedList;
    this.enabled = false;
    this.updateBeforeType = NodeUpdateType.FRAME;

    const makeHdrRT = (name) => {
      const rt = new RenderTarget(1, 1, {
        type: HalfFloatType,
        depthBuffer: false,
        minFilter: LinearFilter,
        magFilter: LinearFilter,
        generateMipmaps: false,
        samples: 0,
      });
      rt.texture.name = name;
      return rt;
    };

    // 0. 1x Non-MSAA G-Buffer (<=2600 m with Reversed-Z Float32 depth so Overview towers & city blocks are covered!)
    this._gbufRT = new RenderTarget(1, 1, {
      type: UnsignedByteType,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      generateMipmaps: false,
      samples: 0,
    });
    this._gbufRT.texture.name = 'AnimePost.gbuf';
    this._gbufRT.depthTexture = new DepthTexture();
    this._gbufRT.depthTexture.type = FloatType;
    this._gbufRT.depthTexture.minFilter = NearestFilter;
    this._gbufRT.depthTexture.magFilter = NearestFilter;

    // 1. Full-res Linear-HDR scene + Hero Cel Grade + SSR + 1px Fine Anime Pen Outlines
    this._hdrSceneRT = makeHdrRT('AnimePost.hdrScene');

    // 2. 4-Octave Progressive Linear-HDR Bloom Pyramid (`after-rain` `soften` + `spread`)
    this._downRTs = [
      makeHdrRT('AnimePost.bloomDown0'),
      makeHdrRT('AnimePost.bloomDown1'),
      makeHdrRT('AnimePost.bloomDown2'),
      makeHdrRT('AnimePost.bloomDown3'),
    ];
    this._upRTs = [
      makeHdrRT('AnimePost.bloomUp0'),
      makeHdrRT('AnimePost.bloomUp1'),
      makeHdrRT('AnimePost.bloomUp2'),
    ];

    // 3. Final display-referred sRGB output buffer
    this._finalRT = makeHdrRT('AnimePost.final');

    this._gbufCamera = new PerspectiveCamera(52, 1, 1.5, ANIME_GBUF_FAR);
    this._heroRootSet = new Set();

    this._uTexel = uniform(new Vector2(1 / 1280, 1 / 800));
    this._uDownTexels = [
      uniform(new Vector2(1 / 1280, 1 / 800)),
      uniform(new Vector2(1 / 640, 1 / 400)),
      uniform(new Vector2(1 / 320, 1 / 200)),
      uniform(new Vector2(1 / 160, 1 / 100)),
    ];
    this._uUpCoarseTexels = [
      uniform(new Vector2(1 / 80, 1 / 50)),
      uniform(new Vector2(1 / 160, 1 / 100)),
      uniform(new Vector2(1 / 320, 1 / 200)),
    ];
    this._uNear = uniform(1.5);
    this._uFar = uniform(ANIME_GBUF_FAR);
    this._uProjMatrix = uniform(new Matrix4());
    this._uProjMatrixInverse = uniform(new Matrix4());
    this._uCamWorldMatrix = uniform(new Matrix4());
    this._uViewMatrix = uniform(new Matrix4());

    this._gbufTexNode = texture(this._gbufRT.texture).setUpdateMatrix(false);
    this._depthTexNode = texture(this._gbufRT.depthTexture).setUpdateMatrix(false);
    this._hdrSceneTexNode = texture(this._hdrSceneRT.texture).setUpdateMatrix(false);
    this._downTexNodes = this._downRTs.map((rt) => texture(rt.texture).setUpdateMatrix(false));
    this._upTexNodes = this._upRTs.map((rt) => texture(rt.texture).setUpdateMatrix(false));
    this._outputTexNode = passTexture(this, this._finalRT.texture);

    this._opaqueGBufMats = new Map();
    this._cutoutGBufMats = new WeakMap();
    this._matKindCache = new WeakMap();
    this._gbufCacheEpoch = 1;
    this._lastHeroSig = '';

    this._hdrSceneMaterial = new NodeMaterial();
    this._hdrSceneMaterial.name = 'AnimePost.hdrSceneMat';
    this._hdrSceneWetMaterial = new NodeMaterial();
    this._hdrSceneWetMaterial.name = 'AnimePost.hdrSceneWetMat';
    this._downMaterials = this._downRTs.map((_, idx) => {
      const m = new NodeMaterial();
      m.name = `AnimePost.downMat${idx}`;
      return m;
    });
    this._upMaterials = this._upRTs.map((_, idx) => {
      const m = new NodeMaterial();
      m.name = `AnimePost.upMat${idx}`;
      return m;
    });
    this._standMaterial = new NodeMaterial();
    this._standMaterial.name = 'AnimePost.standMat';
  }

  _getOpaqueGBufMaterial(clsKey, clsValue, side, srcMat = null) {
    const po = srcMat?.polygonOffset ? `${srcMat.polygonOffsetFactor || 0}:${srcMat.polygonOffsetUnits || 0}` : '0';
    const key = `${clsKey}|${side}|${po}`;
    let gMat = this._opaqueGBufMats.get(key);
    if (!gMat) {
      gMat = new NodeMaterial();
      gMat.name = `AnimeGBuf_${key}`;
      gMat.lights = false;
      gMat.fog = false;
      gMat.side = side;
      if (srcMat?.polygonOffset) {
        gMat.polygonOffset = true;
        gMat.polygonOffsetFactor = srcMat.polygonOffsetFactor;
        gMat.polygonOffsetUnits = srcMat.polygonOffsetUnits;
      }
      gMat.fragmentNode = Fn(() => {
        const rawN = normalize(normalWorldGeometry);
        const n = frontFacing.select(rawN, rawN.negate());
        return vec4(n.mul(0.5).add(0.5), float(clsValue));
      })();
      gMat.needsUpdate = true;
      this._opaqueGBufMats.set(key, gMat);
    }
    return gMat;
  }

  _getCutoutGBufMaterial(srcMat, clsKey, clsValue) {
    let byClass = this._cutoutGBufMats.get(srcMat);
    if (!byClass) {
      byClass = new Map();
      this._cutoutGBufMats.set(srcMat, byClass);
    }
    let gMat = byClass.get(clsKey);
    if (!gMat) {
      gMat = new NodeMaterial();
      gMat.name = `AnimeGBufCutout_${srcMat.name || 'mat'}_${clsKey}`;
      gMat.lights = false;
      gMat.fog = false;
      gMat.side = srcMat.side;
      if (srcMat.positionNode) gMat.positionNode = srcMat.positionNode;
      if (srcMat.userData?.animeCutoutFoliage) gMat.normalNode = normalViewGeometry;
      if (srcMat.polygonOffset) {
        gMat.polygonOffset = true;
        gMat.polygonOffsetFactor = srcMat.polygonOffsetFactor;
        gMat.polygonOffsetUnits = srcMat.polygonOffsetUnits;
      }
      const alphaTexture = srcMat.alphaMap ?? srcMat.map;
      const cutoff = srcMat.alphaTest > 0 ? srcMat.alphaTest : 0.45;
      gMat.fragmentNode = Fn(() => {
        const a = srcMat.alphaMap ? texture(alphaTexture, uv()).r : texture(alphaTexture, uv()).a;
        a.lessThan(cutoff).discard();
        const rawN = normalize(normalWorldGeometry);
        const n = srcMat.userData?.animeCutoutFoliage ? rawN : frontFacing.select(rawN, rawN.negate());
        return vec4(n.mul(0.5).add(0.5), float(clsValue));
      })();
      gMat.needsUpdate = true;
      byClass.set(clsKey, gMat);
    }
    return gMat;
  }

  _isInsideHeroBuilding(object) {
    let cur = object;
    while (cur) {
      if (this._heroRootSet.has(cur)) return true;
      cur = cur.parent;
    }
    return false;
  }

  _buildGBufMatForState(material, meta, activeGlow) {
    const emInt = material.emissiveIntensity ?? 0;
    const isLitNow =
      (meta.kind === ANIME_KIND_LUMINOUS && activeGlow && emInt > 0.15) ||
      (activeGlow && emInt > 1.05);

    let clsKey;
    let clsVal;
    if (isLitNow) {
      clsKey = 'lum';
      clsVal = 0.94;
    } else if (meta.kind === ANIME_KIND_LUMINOUS || meta.kind === ANIME_KIND_CEL_SUBJECT) {
      clsKey = 'cel';
      clsVal = 0.76;
    } else if (meta.kind === ANIME_KIND_GOUACHE_FOLIAGE) {
      clsKey = 'fol';
      clsVal = 0.32;
    } else if (meta.kind === ANIME_KIND_GOUACHE_GROUND) {
      clsKey = 'gnd';
      clsVal = 0.22;
    } else if (meta.isHero) {
      clsKey = 'hero';
      clsVal = 0.44;
    } else {
      clsKey = 'arch';
      clsVal = 0.46;
    }

    if (material.alphaTest > 0 && material.map) {
      return this._getCutoutGBufMaterial(material, clsKey, clsVal);
    }
    return this._getOpaqueGBufMaterial(clsKey, clsVal, material.side ?? THREE.FrontSide, material);
  }

  _resolveGBufMaterial(object, material) {
    if (!object.isMesh || !material || !material.visible) return null;
    const activeGlow = this.u.uGlowFactor.value > 0.14;
    const ud = object.userData;
    const emBucket = activeGlow ? ((material.emissiveIntensity ?? 0) > 1.05 ? 2 : ((material.emissiveIntensity ?? 0) > 0.15 ? 1 : 0)) : 0;
    if (ud._gbufEpoch === this._gbufCacheEpoch && ud._gbufSrcMat === material && ud._gbufEmBucket === emBucket) {
      return ud._gbufResolved;
    }

    if (object.name === 'sky' || material.transparent || (material.transmission ?? 0) > 0 || material.blending === THREE.AdditiveBlending) {
      ud._gbufEpoch = this._gbufCacheEpoch;
      ud._gbufSrcMat = material;
      ud._gbufEmBucket = emBucket;
      ud._gbufResolved = null;
      return null;
    }
    for (let p = object; p; p = p.parent) {
      if (p.userData?.skipAnimeGBuf) return null;
    }

    const isHero = this._isInsideHeroBuilding(object);
    let byHero = this._matKindCache.get(material);
    if (!byHero) {
      byHero = [null, null];
      this._matKindCache.set(material, byHero);
    }
    let meta = byHero[isHero ? 1 : 0];
    if (!meta) {
      const matName = material.name || '';
      const nl = matName.toLowerCase();
      const isFlat = !isHero && (material.userData?.animeFlatOverlay ?? isFlatOverlayMaterialName(nl));
      const isWet = !isHero && (material.userData?.animeWetGround ?? isWetGroundMaterialName(nl));
      const kind = material.userData?.animeKind ?? classifyAnimeMaterialKind(matName, {
        isTower: isHero,
        isWetGround: isWet,
      });
      meta = { kind, isHero, isFlat };
      byHero[isHero ? 1 : 0] = meta;
    }

    const resolved = meta.isFlat ? null : this._buildGBufMatForState(material, meta, activeGlow);
    ud._gbufEpoch = this._gbufCacheEpoch;
    ud._gbufSrcMat = material;
    ud._gbufEmBucket = emBucket;
    ud._gbufResolved = resolved;
    return resolved;
  }

  setSize(width, height) {
    const w = Math.max(2, Math.floor(width));
    const h = Math.max(2, Math.floor(height));
    const gw = w;
    const gh = h;

    if (this._gbufRT.width !== gw || this._gbufRT.height !== gh) {
      this._gbufRT.setSize(gw, gh);
    }
    if (this._hdrSceneRT.width !== w || this._hdrSceneRT.height !== h) {
      this._hdrSceneRT.setSize(w, h);
      this._finalRT.setSize(w, h);

      let mw = w;
      let mh = h;
      for (let i = 0; i < this._downRTs.length; i++) {
        this._uDownTexels[i].value.set(1 / mw, 1 / mh);
        mw = Math.max(1, Math.ceil(mw / 2));
        mh = Math.max(1, Math.ceil(mh / 2));
        this._downRTs[i].setSize(mw, mh);
      }
      for (let i = 0; i < this._upRTs.length; i++) {
        const fineRT = this._downRTs[2 - i];
        const coarseRT = i === 0 ? this._downRTs[3] : this._upRTs[i - 1];
        this._upRTs[i].setSize(fineRT.width, fineRT.height);
        this._uUpCoarseTexels[i].value.set(1 / coarseRT.width, 1 / coarseRT.height);
      }
    }
    this._uTexel.value.set(1 / w, 1 / h);
  }

  updateBefore(frame) {
    if (!this.enabled) return;

    const { renderer } = frame;
    const { scene, camera } = this;

    const size = renderer.getDrawingBufferSize(_drawSize);
    if (size.width <= 0 || size.height <= 0) return;
    this.setSize(size.width, size.height);

    const gCam = this._gbufCamera;
    gCam.matrixWorld.copy(camera.matrixWorld);
    gCam.matrixWorldInverse.copy(camera.matrixWorldInverse);
    gCam.position.copy(camera.position);
    gCam.quaternion.copy(camera.quaternion);
    gCam.scale.copy(camera.scale);
    gCam.fov = camera.fov;
    gCam.aspect = camera.aspect;
    gCam.near = camera.near;
    gCam.far = ANIME_GBUF_FAR;
    gCam.layers.mask = camera.layers.mask;
    gCam.updateProjectionMatrix();

    this._uNear.value = gCam.near;
    this._uFar.value = ANIME_GBUF_FAR;

    this._heroRootSet.clear();
    let heroSig = '';
    if (Array.isArray(this.placed)) {
      for (let i = 0; i < this.placed.length; i++) {
        const entry = this.placed[i];
        if (entry?.group && !entry.hidden) {
          this._heroRootSet.add(entry.group);
          heroSig += `${entry.ticket},`;
        }
      }
    }
    if (heroSig !== this._lastHeroSig) {
      this._lastHeroSig = heroSig;
      this._gbufCacheEpoch += 1;
    }

    const prevTransparent = renderer.transparent;
    const prevAutoClear = renderer.autoClear;
    _savedRendererState = RendererUtils.resetRendererAndSceneState(renderer, scene, _savedRendererState);

    // 0. 1x Non-MSAA G-Buffer Pass (<=2600 m)
    // Temporarily hide top-level `skipAnimeGBuf` subtrees (`distant_town_sprawl`) so Three.js
    // skips 100% of CPU scene-graph traversal, matrix updates & frustum checks on the 48 km² sprawl!
    const hiddenSprawlRoots = [];
    for (let i = 0; i < scene.children.length; i++) {
      const top = scene.children[i];
      if (!top || !top.visible) continue;
      if (top.userData?.skipAnimeGBuf) {
        top.visible = false;
        hiddenSprawlRoots.push(top);
        continue;
      }
      const subs = top.children;
      for (let j = 0; j < subs.length; j++) {
        const sub = subs[j];
        if (!sub || !sub.visible) continue;
        if (sub.userData?.skipAnimeGBuf) {
          sub.visible = false;
          hiddenSprawlRoots.push(sub);
        } else if (sub.name === 'distant_town_sprawl' || sub.userData?.tierGroups) {
          const grand = sub.children;
          for (let k = 0; k < grand.length; k++) {
            const gc = grand[k];
            if (gc && gc.visible && gc.userData?.skipAnimeGBuf) {
              gc.visible = false;
              hiddenSprawlRoots.push(gc);
            }
          }
        }
      }
    }

    scene.overrideMaterial = null;
    renderer.transparent = false;
    renderer.autoClear = true;
    renderer.setClearColor(0x8080ff, 0.0);
    renderer.setRenderTarget(this._gbufRT);
    renderer.setRenderObjectFunction((object, scn, cam, geometry, material, group, ...rest) => {
      const gMat = this._resolveGBufMaterial(object, material);
      if (gMat !== null) {
        renderer.renderObject(object, scn, cam, geometry, gMat, group, ...rest);
      }
    });
    try {
      renderer.render(scene, gCam);
    } finally {
      for (let i = 0; i < hiddenSprawlRoots.length; i++) {
        hiddenSprawlRoots[i].visible = true;
      }
    }

    this._uProjMatrix.value.copy(gCam.projectionMatrix);
    this._uProjMatrixInverse.value.copy(gCam.projectionMatrixInverse);
    this._uCamWorldMatrix.value.copy(gCam.matrixWorld);
    this._uViewMatrix.value.copy(gCam.matrixWorldInverse);

    renderer.setRenderObjectFunction(_savedRendererState.renderObjectFunction);
    renderer.transparent = prevTransparent;

    // 1. Linear-HDR Hero Cel Unification + Wet SSR + Contact AO + 1px Fine Anime Hairlines (full-res)
    const wet = this.u.uWetness.value > 0.03;
    _quadMesh.material = wet ? this._hdrSceneWetMaterial : this._hdrSceneMaterial;
    renderer.setRenderTarget(this._hdrSceneRT);
    _quadMesh.render(renderer);

    // 2. 4-Octave Progressive Linear-HDR Bloom Pyramid (skipped entirely when Bloom is disabled!)
    if (this.u.uHalationEnabled.value > 0.001) {
      for (let i = 0; i < this._downRTs.length; i++) {
        _quadMesh.material = this._downMaterials[i];
        renderer.setRenderTarget(this._downRTs[i]);
        _quadMesh.render(renderer);
      }
      for (let i = 0; i < this._upRTs.length; i++) {
        _quadMesh.material = this._upMaterials[i];
        renderer.setRenderTarget(this._upRTs[i]);
        _quadMesh.render(renderer);
      }
    }

    // 3. Final Linear-HDR Bloom Composite + Anime Color-Preserving Shoulder Curve Pass (full-res)
    _quadMesh.material = this._standMaterial;
    renderer.setRenderTarget(this._finalRT);
    _quadMesh.render(renderer);

    renderer.autoClear = prevAutoClear;
    RendererUtils.restoreRendererAndSceneState(renderer, scene, _savedRendererState);
  }

  setup(builder) {
    const u = this.u;
    const uTexel = this._uTexel;
    const uNear = this._uNear;
    const uFar = this._uFar;

    const invViewZ = (depthSample) => {
      const vz = perspectiveDepthToViewZ(depthSample, uNear, uFar);
      return max(float(-1.0).div(min(vz, -1e-4)), 1e-6);
    };

    const isRevZ = Boolean(builder.renderer?.reversedDepthBuffer);
    const isWebGPUCoord = builder.renderer?.coordinateSystem === THREE.WebGPUCoordinateSystem || isRevZ;
    const isBgDepth = (d) => (isRevZ ? d.lessThanEqual(0.0) : d.greaterThanEqual(1.0));
    const viewPosFromDepth = (scrUv, d) => {
      const ndcXY = vec2(scrUv.x, float(1.0).sub(scrUv.y)).mul(2.0).sub(1.0);
      const clip = isWebGPUCoord
        ? vec4(ndcXY.x, ndcXY.y, d, 1.0)
        : vec4(ndcXY.x, ndcXY.y, d.mul(2.0).sub(1.0), 1.0);
      const vp = this._uProjMatrixInverse.mul(clip);
      return vp.xyz.div(vp.w);
    };
    const screenUvFromView = (vp) => {
      const cp = this._uProjMatrix.mul(vec4(vp, 1.0));
      const sUv = cp.xy.div(cp.w).mul(0.5).add(0.5);
      return vec2(sUv.x, float(1.0).sub(sUv.y));
    };

    // Pass 1: Linear-HDR Hero Tower Cel Unification + Wet Puddle SSR + 1px Fine Anime Hairline Outlines
    const buildHdrScenePassFn = (includeSsr) => Fn(() => {
      const texel = uTexel;
      const uvMin = texel.mul(0.5);
      const uvMax = vec2(1.0).sub(uvMin);
      const uvC = clamp(uv(), uvMin, uvMax);

      // Exact 1-texel cross neighborhood with ONE-SIDED edge ownership -> razor-sharp 1px fine anime pen lines!
      const uvN = clamp(uvC.add(vec2(0.0, texel.y.negate())), uvMin, uvMax);
      const uvS = clamp(uvC.add(vec2(0.0, texel.y)), uvMin, uvMax);
      const uvW = clamp(uvC.add(vec2(texel.x.negate(), 0.0)), uvMin, uvMax);
      const uvE = clamp(uvC.add(vec2(texel.x, 0.0)), uvMin, uvMax);

      const aoStep = texel.mul(3.5);
      const uvAoN = clamp(uvC.add(vec2(0.0, aoStep.y.negate())), uvMin, uvMax);
      const uvAoS = clamp(uvC.add(vec2(0.0, aoStep.y)), uvMin, uvMax);
      const uvAoW = clamp(uvC.add(vec2(aoStep.x.negate(), 0.0)), uvMin, uvMax);
      const uvAoE = clamp(uvC.add(vec2(aoStep.x, 0.0)), uvMin, uvMax);

      const gc = this._gbufTexNode.sample(uvC);
      const dc = this._depthTexNode.sample(uvC).r;

      const rawLin = max(this.inputNode.sample(uvC).rgb, vec3(0.0)).toVar();
      const cls0 = gc.a;
      const nightT = clamp(u.uNightT, 0.0, 1.0);
      const afterglow = clamp(u.uAfterglow, 0.0, 1.0);
      const zc = invViewZ(dc);
      const distM = float(1.0).div(max(zc, 1e-5));

      // 1. Unify untouched glTF hero buildings (Highrise House & The Stack, cls ~ 0.44) into crisp Cel-Anime
      //    cerulean-cobalt shadows, warm sunlit cel planes, and Shinkai sky-blue aerial perspective (even in Overview at 850 m!)
      const isHeroPixel = abs(cls0.sub(0.44)).lessThan(0.012);
      If(isHeroPixel, () => {
        const ncHero = normalize(gc.rgb.mul(2.0).sub(1.0));
        const ndlHero = dot(ncHero, normalize(u.uKeyDir));
        const linLuma = dot(rawLin, LUMA_VEC);
        const linPeak = max(rawLin.r, max(rawLin.g, rawLin.b));
        const roomGlowKeep = smoothstep(u.uRoomGlowLo, u.uRoomGlowHi, linPeak).mul(mix(0.62, 0.98, nightT));

        const gouacheLin = animePosterPigment(rawLin, float(1.44));
        const celStep = smoothstep(0.02, 0.055, ndlHero);
        const heroShdTint = mix(
          mix(vec3(0.68, 0.84, 1.28), vec3(0.72, 0.64, 1.24), afterglow),
          vec3(0.56, 0.74, 1.30),
          nightT,
        );
        const heroLitTint = mix(vec3(1.24, 1.16, 1.01), vec3(1.32, 0.96, 0.76), afterglow);
        const shdCol = gouacheLin.mul(heroShdTint).add(vec3(0.014, 0.026, 0.064).mul(float(1.0).sub(linLuma)));
        const litCol = gouacheLin.mul(heroLitTint);
        const celHero = mix(shdCol, litCol, celStep).toVar();

        // Apply matching airy cerulean aerial perspective to distant hero towers (`240 m..2600 m`)
        If(u.uFogEnabled.greaterThan(0.5), () => {
          const span = max(u.uFogFar.mul(0.58).sub(240.0), 320.0);
          const hazeT = clamp(distM.sub(240.0).div(span), 0.0, 0.44);
          const dayBlue = mix(vec3(0.36, 0.72, 1.00), vec3(0.28, 0.42, 0.64), clamp(u.uWetness, 0.0, 1.0).mul(0.65));
          const heroHaze = mix(
            mix(mix(u.uFogColor, dayBlue, 0.62), u.uRoseColor.mul(0.76).add(vec3(0.10, 0.08, 0.26)), clamp(afterglow.mul(0.64), 0.0, 0.68)),
            vec3(0.022, 0.045, 0.140).add(u.uFogColor.mul(0.32)),
            nightT.mul(0.80),
          );
          celHero.assign(mix(celHero, heroHaze, hazeT));
        });

        rawLin.assign(mix(celHero, rawLin.mul(mix(vec3(1.0), vec3(1.10, 0.94, 0.78), nightT.mul(0.42))), roomGlowKeep));
      });

      // 2. Linear-HDR Screen-Space Puddle Mirror Reflections (SSR, `after-rain` `road.ts`)
      // Compile the ray-marching loop only into the wet material. Keeping it in the dry
      // shader consumes registers even when the uniform branch skips the reflection.
      const puddleReflMask = float(0.0).toVar();
      if (includeSsr) {
      const isGroundPixel = abs(cls0.sub(0.22)).lessThan(0.03);
      If(u.uWetness.greaterThan(0.03).and(isGroundPixel).and(isBgDepth(dc).not()).and(distM.lessThan(185.0)), () => {
        const worldN = normalize(gc.rgb.mul(2.0).sub(1.0));
        If(worldN.y.greaterThan(0.88), () => {
          const viewPos = viewPosFromDepth(uvC, dc).toVar();
          const worldPos = this._uCamWorldMatrix.mul(vec4(viewPos, 1.0)).xyz.toVar();
          const wp = worldPos.xz;

          const puddleField = evalPuddleField(wp, worldN.y);
          const puddle = smoothstep(0.475, 0.545, puddleField);

          const microNx = animeVNoise(wp.mul(2.3).add(vec2(3.1, 7.4))).sub(0.5);
          const microNz = animeVNoise(wp.mul(2.3).add(vec2(14.9, 2.3))).sub(0.5);
          const roughJitter = mix(0.048, 0.0035, puddle);
          const reflWorldN = normalize(
            mix(worldN, vec3(0.0, 1.0, 0.0), puddle.mul(0.32))
              .add(vec3(microNx.mul(roughJitter), 0.0, microNz.mul(roughJitter))),
          );

          const viewN = normalize(this._uViewMatrix.mul(vec4(reflWorldN, 0.0)).xyz);
          const viewInc = normalize(viewPos);
          const viewRefl = normalize(reflect(viewInc, viewN));
          const ndotv = clamp(dot(viewN, viewInc.negate()), 0.001, 1.0);

          const d1View = viewPos.add(viewRefl.mul(165.0)).toVar();
          If(d1View.z.greaterThan(uNear.negate()), () => {
            const tNear = uNear.negate().sub(viewPos.z).div(max(viewRefl.z, 1e-4));
            d1View.assign(viewPos.add(viewRefl.mul(max(tNear, 0.05))));
          });

          const uvEndRaw = screenUvFromView(d1View).toVar();
          const extent = uvEndRaw.sub(uvC).toVar();
          const exitX = extent.x.greaterThanEqual(0.0)
            .select(float(0.997).sub(uvC.x), uvC.x.sub(0.003))
            .div(max(abs(extent.x), 1e-5));
          const exitY = extent.y.greaterThanEqual(0.0)
            .select(float(0.997).sub(uvC.y), uvC.y.sub(0.003))
            .div(max(abs(extent.y), 1e-5));
          const clipT = clamp(min(min(exitX, exitY), 1.0), 0.0, 1.0);
          const uvClipEnd = uvC.add(extent.mul(clipT)).toVar();

          const recipZ0 = float(1.0).div(viewPos.z);
          const recipZ1Raw = float(1.0).div(d1View.z);
          const recipZClip = mix(recipZ0, recipZ1Raw, clipT);

          const foundHit = bool(false).toVar();
          const hitSLo = float(0.0).toVar();
          const hitSHi = float(0.0).toVar();
          const hitUv = vec2(uvClipEnd).toVar();
          const prevS = float(0.0).toVar();

          If(length(uvClipEnd.sub(uvC)).greaterThan(0.004), () => {
            Loop({ start: int(1), end: int(45), type: 'int', condition: '<' }, ({ i }) => {
              const tStep = float(i).div(44.0);
              const s = mix(tStep, tStep.mul(tStep), 0.30).toVar();
              const uvStep = mix(uvC, uvClipEnd, s).toVar();
              const dS = this._depthTexNode.sample(uvStep).r;
              const rayZ = float(1.0).div(mix(recipZ0, recipZClip, s));

              If(isBgDepth(dS).not(), () => {
                const sceneZ = perspectiveDepthToViewZ(dS, uNear, uFar);
                const pen = sceneZ.sub(rayZ);
                const thick = mix(1.4, 16.0, s);
                const hitCls = this._gbufTexNode.sample(uvStep).level(0).a;
                const isSelfGround = abs(hitCls.sub(0.22)).lessThan(0.03).and(s.lessThan(0.14));

                If(pen.greaterThan(0.03).and(pen.lessThan(thick)).and(isSelfGround.not()), () => {
                  foundHit.assign(true);
                  hitSLo.assign(prevS);
                  hitSHi.assign(s);
                  hitUv.assign(uvStep);
                  Break();
                });
              });
              prevS.assign(s);
            });

            If(foundHit, () => {
              Loop({ start: int(0), end: int(5), type: 'int', condition: '<' }, () => {
                const sMid = hitSLo.add(hitSHi).mul(0.5);
                const uvMid = mix(uvC, uvClipEnd, sMid);
                const dMid = this._depthTexNode.sample(uvMid).r;
                const rayZMid = float(1.0).div(mix(recipZ0, recipZClip, sMid));
                const sceneZMid = perspectiveDepthToViewZ(dMid, uNear, uFar);
                If(isBgDepth(dMid).not().and(rayZMid.lessThanEqual(sceneZMid)), () => {
                  hitSHi.assign(sMid);
                  hitUv.assign(uvMid);
                }).Else(() => {
                  hitSLo.assign(sMid);
                });
              });
            });

            const endDepth = this._depthTexNode.sample(uvClipEnd).r;
            const hitSky = foundHit.not().and(isBgDepth(endDepth));
            const validSsr = foundHit.or(hitSky);
            const sampleUv = foundHit.select(hitUv, uvClipEnd);

            const roughBlur = float(1.0).sub(puddle);
            const blurOff = vec2(texel.x.mul(2.4), texel.y.mul(7.5)).mul(roughBlur);
            const cCenter = min(max(this.inputNode.sample(sampleUv).level(0).rgb, vec3(0.0)), vec3(7.5));
            const cUp = min(max(this.inputNode.sample(clamp(sampleUv.add(blurOff), uvMin, uvMax)).level(0).rgb, vec3(0.0)), vec3(7.5));
            const cDn = min(max(this.inputNode.sample(clamp(sampleUv.sub(blurOff), uvMin, uvMax)).level(0).rgb, vec3(0.0)), vec3(7.5));
            const reflLin = mix(cCenter, cCenter.mul(0.45).add(cUp.add(cDn).mul(0.275)), roughBlur);

            const edgeDist = min(
              min(sampleUv.x, float(1.0).sub(sampleUv.x)),
              min(sampleUv.y.mul(0.85), float(1.0).sub(sampleUv.y)),
            );
            const screenFade = validSsr.select(smoothstep(0.004, 0.080, edgeDist), float(0.0));

            const fallbackSkyLin = mix(
              mix(u.uHemiSky.mul(0.32), u.uGlowColor.mul(0.42).add(vec3(0.04, 0.03, 0.10)), afterglow.mul(0.80)),
              vec3(0.015, 0.030, 0.085).add(vec3(0.18, 0.10, 0.04).mul(u.uGlowFactor)),
              nightT,
            );
            const waterReflLin = mix(fallbackSkyLin, reflLin, screenFade);

            const omv = float(1.0).sub(ndotv);
            const puddleFres = mix(0.46, 0.88, pow(omv, 2.2));
            const dampFres = mix(0.008, 0.085, pow(omv, 4.2)).mul(screenFade);
            const reflStrength = mix(dampFres, puddleFres, puddle)
              .mul(clamp(u.uWetness, 0.0, 1.0))
              .mul(float(1.0).sub(smoothstep(125.0, 182.0, distM)));

            puddleReflMask.assign(puddle.mul(clamp(u.uWetness, 0.0, 1.0)));
            rawLin.assign(mix(rawLin, waterReflLin, clamp(reflStrength, 0.0, 0.88)));
          });
        });
      });
      }

      const outLin = vec3(rawLin).toVar();
      const isLum = cls0.greaterThanEqual(0.88);

      // 3. Concave Contact AO + True 1-Pixel Ultra-Fine Anime Pen Outlines (Active up to the G-Buffer range)
      // Sample the neighbourhood only for pixels that can actually receive these effects.
      If(distM.lessThan(ANIME_GBUF_FAR), () => {
        const gn = this._gbufTexNode.sample(uvN);
        const gs = this._gbufTexNode.sample(uvS);
        const gw = this._gbufTexNode.sample(uvW);
        const ge = this._gbufTexNode.sample(uvE);
        const dn = this._depthTexNode.sample(uvN).r;
        const ds = this._depthTexNode.sample(uvS).r;
        const dw = this._depthTexNode.sample(uvW).r;
        const de = this._depthTexNode.sample(uvE).r;
        const maxCls = max(cls0, max(max(gn.a, gs.a), max(gw.a, ge.a)));

        If(maxCls.greaterThanEqual(0.05), () => {
        // 3a. Short-range concave Contact AO (`<44 m`)
        const contactFade = float(1.0).sub(smoothstep(18.0, 44.0, distM));
        If(contactFade.greaterThan(0.001).and(cls0.greaterThan(0.05)).and(isLum.not()).and(isBgDepth(dc).not()), () => {
          const dAoN = this._depthTexNode.sample(uvAoN).r;
          const dAoS = this._depthTexNode.sample(uvAoS).r;
          const dAoW = this._depthTexNode.sample(uvAoW).r;
          const dAoE = this._depthTexNode.sample(uvAoE).r;
          const vpC = viewPosFromDepth(uvC, dc);
          const worldNc = normalize(gc.rgb.mul(2.0).sub(1.0));
          const viewNc = normalize(this._uViewMatrix.mul(vec4(worldNc, 0.0)).xyz);

          const evalConcaveTap = (tapUv, tapD) => {
            const vpT = viewPosFromDepth(tapUv, tapD);
            const diff = vpT.sub(vpC);
            const dLen = max(length(diff), 1e-4);
            const rangeGate = float(1.0).sub(smoothstep(0.08, 0.65, dLen));
            const validTap = isBgDepth(tapD).not();
            return validTap.select(
              max(dot(viewNc, diff.div(dLen)).sub(0.14), 0.0).mul(rangeGate),
              float(0.0),
            );
          };

          const occSum = evalConcaveTap(uvAoN, dAoN)
            .add(evalConcaveTap(uvAoS, dAoS))
            .add(evalConcaveTap(uvAoW, dAoW))
            .add(evalConcaveTap(uvAoE, dAoE));
          const aoFactor = clamp(occSum.mul(0.24), 0.0, 0.34).mul(contactFade).mul(float(1.0).sub(puddleReflMask));
          outLin.mulAssign(mix(vec3(1.0), vec3(0.66, 0.72, 0.86), aoFactor));
        });

        // 3b. Bold Retro-Anime Ink: one-pixel ownership with darker, wider-feeling silhouettes and creases.
        //     Foreground-owned depth silhouettes stay crisp; normal/class borders explain facade structure.
        const zn = invViewZ(dn);
        const zs = invViewZ(ds);
        const zw = invViewZ(dw);
        const ze = invViewZ(de);

        const fgLapH = max(zc.mul(2.0).sub(zw.add(ze)), 0.0);
        const fgLapV = max(zc.mul(2.0).sub(zn.add(zs)), 0.0);
        const zMin = min(zc, min(min(zn, zs), min(zw, ze)));
        const relLap = max(fgLapH, fgLapV).div(max(zc, 1e-5));
        const relSpan = max(zc.sub(zMin), 0.0).div(max(zc, 1e-5));

        const silhouette = smoothstep(0.035, 0.120, relLap).mul(smoothstep(0.045, 0.160, relSpan));
        const bigSil = smoothstep(0.12, 0.36, relSpan);

        const crease = float(0.0).toVar();
        const clsBorder = float(0.0).toVar();
        const creaseDistFade = float(1.0).sub(smoothstep(160.0, 680.0, distM));
        If(creaseDistFade.greaterThan(0.001).and(cls0.greaterThan(0.05)), () => {
          const nc = normalize(gc.rgb.mul(2.0).sub(1.0));
          const nDiff = float(0.0).toVar();
          const cDiff = float(0.0).toVar();
          If(ge.a.greaterThan(0.05), () => {
            nDiff.assign(max(nDiff, float(1.0).sub(dot(nc, normalize(ge.rgb.mul(2.0).sub(1.0))))));
            cDiff.assign(max(cDiff, abs(ge.a.sub(cls0))));
          });
          If(gs.a.greaterThan(0.05), () => {
            nDiff.assign(max(nDiff, float(1.0).sub(dot(nc, normalize(gs.rgb.mul(2.0).sub(1.0))))));
            cDiff.assign(max(cDiff, abs(gs.a.sub(cls0))));
          });

          crease.assign(smoothstep(0.20, 0.48, nDiff).mul(0.58).mul(creaseDistFade));
          clsBorder.assign(smoothstep(0.07, 0.14, cDiff).mul(0.46).mul(creaseDistFade));
        });

        const edgeCel = cls0.greaterThanEqual(0.62).and(cls0.lessThan(0.88));
        const isFoliageOrGround = cls0.greaterThan(0.05).and(cls0.lessThan(0.36));

        const edge = max(silhouette.mul(float(0.92).add(bigSil.mul(0.28))), max(crease, clsBorder)).toVar();
        If(isFoliageOrGround, () => {
          edge.assign(max(silhouette.mul(0.56), edge.mul(0.40)));
        });
        edge.assign(
          edgeCel.select(
            clamp(edge.mul(0.88), 0.0, 1.0),
            clamp(edge.mul(mix(0.62, 0.82, bigSil)), 0.0, 1.0),
          ),
        );

        // Keep the darker ink crisp across Street & Overview, softly dissolving in far air.
        const farFade = float(1.0)
          .sub(smoothstep(240.0, 1300.0, distM).mul(0.70))
          .mul(float(1.0).sub(smoothstep(1500.0, 2350.0, distM)));
        const linPeak = max(outLin.r, max(outLin.g, outLin.b));
        const lumSuppress = float(1.0)
          .sub(smoothstep(0.92, 1.70, linPeak))
          .mul(isLum.select(float(0.04), float(1.0)));
        const puddleSuppress = float(1.0).sub(puddleReflMask.mul(0.88));
        const maxEdge = edgeCel.select(float(0.72), float(0.68));
        edge.assign(clamp(edge.mul(farFade).mul(lumSuppress).mul(puddleSuppress), 0.0, maxEdge));

        const baseInkLin = mix(vec3(0.028, 0.030, 0.058), vec3(0.010, 0.014, 0.032), nightT);
        const localTintedInk = min(outLin, vec3(0.95)).mul(vec3(0.18, 0.20, 0.32));
        const inkLin = mix(baseInkLin, localTintedInk, edgeCel.select(float(0.26), float(0.42))).toVar();
        const hazeBlend = smoothstep(200.0, 1400.0, distM).mul(0.72);
        inkLin.assign(mix(inkLin, vec3(0.10, 0.22, 0.46).add(u.uFogColor.mul(0.26)), hazeBlend));

        outLin.assign(mix(outLin, inkLin, edge));
        });
      });

      const lumTag = isLum.select(float(1.0), float(0.0));
      return vec4(outLin, lumTag);
    });

    const makeDownsampleFn = (srcTexNode, srcTexelUniform, isFirst) => Fn(() => {
      const t = srcTexelUniform;
      const uvMin = t.mul(0.5);
      const uvMax = vec2(1.0).sub(uvMin);
      const st = clamp(uv(), uvMin, uvMax);

      const sCenter = srcTexNode.sample(st);
      const acc = sCenter.rgb.mul(4.0).toVar();
      const lumAcc = sCenter.a.mul(4.0).toVar();

      for (let i = 0; i < HEX_TAPS.length; i++) {
        const tap = HEX_TAPS[i];
        const sNear = srcTexNode.sample(clamp(st.add(t.mul(vec2(tap.nx, tap.ny))), uvMin, uvMax));
        const sFar = srcTexNode.sample(clamp(st.add(t.mul(vec2(tap.fx, tap.fy))), uvMin, uvMax));
        acc.addAssign(sNear.rgb.mul(2.0).add(sFar.rgb));
        lumAcc.addAssign(sNear.a.mul(2.0).add(sFar.a));
      }

      const avg = acc.div(22.0).toVar();
      const avgLumTag = lumAcc.div(22.0);

      if (isFirst) {
        const bright = max(avg.r, max(avg.g, avg.b));
        const thresholdKnee = mix(float(0.96), float(0.70), avgLumTag);
        const softExtract = smoothstep(thresholdKnee, thresholdKnee.add(1.35), bright).div(float(1.0).add(bright.mul(0.035)));
        avg.assign(min(avg, vec3(12.0)).mul(softExtract));
      }

      return vec4(avg, avgLumTag);
    });

    const makeUpsampleFn = (fineTexNode, coarseTexNode, coarseTexelUniform, fineWeight, coarseWeight, warmShift) => Fn(() => {
      const t = coarseTexelUniform.mul(0.69);
      const uvMin = coarseTexelUniform.mul(0.5);
      const uvMax = vec2(1.0).sub(uvMin);
      const st = clamp(uv(), uvMin, uvMax);

      const wide = coarseTexNode.sample(st).rgb.mul(4.0).toVar();
      wide.addAssign(coarseTexNode.sample(clamp(st.add(t), uvMin, uvMax)).rgb);
      wide.addAssign(coarseTexNode.sample(clamp(st.sub(t), uvMin, uvMax)).rgb);
      wide.addAssign(coarseTexNode.sample(clamp(st.add(vec2(t.x.negate(), t.y)), uvMin, uvMax)).rgb);
      wide.addAssign(coarseTexNode.sample(clamp(st.add(vec2(t.x, t.y.negate())), uvMin, uvMax)).rgb);
      wide.addAssign(coarseTexNode.sample(clamp(st.add(vec2(t.x, 0.0)), uvMin, uvMax)).rgb.mul(2.0));
      wide.addAssign(coarseTexNode.sample(clamp(st.sub(vec2(t.x, 0.0)), uvMin, uvMax)).rgb.mul(2.0));
      wide.addAssign(coarseTexNode.sample(clamp(st.add(vec2(0.0, t.y)), uvMin, uvMax)).rgb.mul(2.0));
      wide.addAssign(coarseTexNode.sample(clamp(st.sub(vec2(0.0, t.y)), uvMin, uvMax)).rgb.mul(2.0));

      const fine = fineTexNode.sample(st);
      const wideTinted = wide.div(16.0).mul(warmShift);
      return vec4(fine.rgb.mul(fineWeight).add(wideTinted.mul(coarseWeight)), fine.a);
    });

    // Final Pass: Linear-HDR 4-Octave Bloom Composite + Vibrant Anime Color-Preserving Tonemap
    const standPassFn = Fn(() => {
      const texel = uTexel;
      const uvMin = texel.mul(0.5);
      const uvMax = vec2(1.0).sub(uvMin);
      const uvC = clamp(uv(), uvMin, uvMax);

      const p = uvC.mul(2.0).sub(1.0);
      const r2 = dot(p, p);

      const c0 = this._hdrSceneTexNode.sample(uvC);
      const fringe = p.mul(texel).mul(r2.mul(0.42));
      const cr = this._hdrSceneTexNode.sample(clamp(uvC.add(fringe), uvMin, uvMax)).r;
      const cb = this._hdrSceneTexNode.sample(clamp(uvC.sub(fringe), uvMin, uvMax)).b;
      const hdrCol = vec3(
        mix(c0.r, cr, 0.36),
        c0.g,
        mix(c0.b, cb, 0.36),
      ).toVar();

      // Add 4-octave linear-HDR lens bloom + subtle warm amber film halation
      If(u.uHalationEnabled.greaterThan(0.001), () => {
        const glowTight = this._downTexNodes[0].sample(uvC).rgb;
        const glowMulti = this._upTexNodes[2].sample(uvC).rgb;
        const bloomLin = glowTight.mul(0.040).add(glowMulti.mul(0.44)).mul(u.uHalationEnabled);
        hdrCol.addAssign(bloomLin);
      });

      const vignette = float(1.0).sub(r2.mul(0.035));
      const exposedLin = hdrCol.mul(u.uExposure.mul(1.12)).mul(vignette);

      // Vibrant Anime Color-Preserving Tonemap (luminous cerulean blues, clean whites, lush greens, zero ACES mud!)
      const printSrgb = animeColorTonemapSRGB(exposedLin).toVar();

      // Delicate Fujicolor cobalt shadow cushion
      const lift = mix(vec3(0.005, 0.009, 0.022), vec3(0.008, 0.012, 0.030), clamp(u.uNightT, 0.0, 1.0));
      printSrgb.addAssign(lift.mul(float(1.0).sub(printSrgb)));
      printSrgb.assign(clamp(printSrgb, vec3(0.0), vec3(1.0)));

      return vec4(printSrgb, 1.0);
    });

    const sharedCtx = builder.getSharedContext();
    this._hdrSceneMaterial.fragmentNode = buildHdrScenePassFn(false)().context(sharedCtx);
    this._hdrSceneMaterial.needsUpdate = true;

    this._hdrSceneWetMaterial.fragmentNode = buildHdrScenePassFn(true)().context(sharedCtx);
    this._hdrSceneWetMaterial.needsUpdate = true;

    for (let i = 0; i < this._downMaterials.length; i++) {
      const srcNode = i === 0 ? this._hdrSceneTexNode : this._downTexNodes[i - 1];
      this._downMaterials[i].fragmentNode = makeDownsampleFn(srcNode, this._uDownTexels[i], i === 0)().context(sharedCtx);
      this._downMaterials[i].needsUpdate = true;
    }

    const upConfigs = [
      { fineIdx: 2, coarseNode: this._downTexNodes[3], fineW: 0.24, coarseW: 0.34, tint: vec3(1.06, 0.94, 0.88) },
      { fineIdx: 1, coarseNode: this._upTexNodes[0], fineW: 0.22, coarseW: 0.88, tint: vec3(1.04, 0.97, 0.92) },
      { fineIdx: 0, coarseNode: this._upTexNodes[1], fineW: 0.16, coarseW: 0.90, tint: vec3(1.02, 0.99, 0.96) },
    ];
    for (let i = 0; i < this._upMaterials.length; i++) {
      const cfg = upConfigs[i];
      this._upMaterials[i].fragmentNode = makeUpsampleFn(
        this._downTexNodes[cfg.fineIdx],
        cfg.coarseNode,
        this._uUpCoarseTexels[i],
        cfg.fineW,
        cfg.coarseW,
        cfg.tint,
      )().context(sharedCtx);
      this._upMaterials[i].needsUpdate = true;
    }

    this._standMaterial.fragmentNode = standPassFn().context(sharedCtx);
    this._standMaterial.needsUpdate = true;

    return this._outputTexNode;
  }

  dispose() {
    this._gbufRT.dispose();
    this._hdrSceneRT.dispose();
    for (const rt of this._downRTs) rt.dispose();
    for (const rt of this._upRTs) rt.dispose();
    this._finalRT.dispose();
    this._hdrSceneMaterial.dispose();
    this._hdrSceneWetMaterial.dispose();
    for (const m of this._downMaterials) m.dispose();
    for (const m of this._upMaterials) m.dispose();
    this._standMaterial.dispose();
    for (const m of this._opaqueGBufMats.values()) m.dispose();
    this._opaqueGBufMats.clear();
  }
}

// ------------------------------------------------------------------ High-Level System Factory

export function createAnimeStyleSystem({ scene, camera, scenePassColor, bloomNode = null, placed, sharedUniforms }) {
  const u = sharedUniforms ?? createAnimeSharedUniforms();
  const applyAerialHaze = buildAnimeAerialHazeFn(u);
  const rawPostNode = new AnimePostNode(scene, camera, nodeObject(scenePassColor), u, placed, bloomNode ? nodeObject(bloomNode) : null);
  const postNode = nodeObject(rawPostNode);
  let enabled = false;

  function registerObject(object, seen = new Set()) {
    if (!object) return;
    const hookMat = (mat) => {
      if (!mat || seen.has(mat)) return;
      seen.add(mat);
      attachAnimeStreetMaterial(mat, u, applyAerialHaze);
    };
    object.traverse((obj) => {
      if (!obj.isMesh || !obj.material) return;
      if (Array.isArray(obj.material)) {
        obj.material.forEach(hookMat);
      } else {
        hookMat(obj.material);
      }
    });
  }

  function registerStreetGroup(streetGroup) {
    if (!streetGroup) return;
    const seen = new Set();
    const hookMat = (mat) => {
      if (!mat || seen.has(mat)) return;
      seen.add(mat);
      attachAnimeStreetMaterial(mat, u, applyAerialHaze);
    };

    const ground = streetGroup.userData?.ground;
    if (ground?.material) hookMat(ground.material);

    const mats = streetGroup.userData?.mats;
    if (mats) {
      for (const val of Object.values(mats)) {
        if (Array.isArray(val)) {
          for (const item of val) hookMat(item?.material ?? item);
        } else if (val?.material) {
          hookMat(val.material);
        }
      }
    }

    registerObject(streetGroup, seen);
  }

  function setEnabled(next) {
    enabled = Boolean(next);
    u.uAnimeMode.value = enabled ? 1.0 : 0.0;
    rawPostNode.enabled = enabled;
    postNode.enabled = enabled;
    return enabled;
  }

  function setHalationEnabled(next) {
    u.uHalationEnabled.value = next ? 1.0 : 0.0;
  }

  function setFogEnabled(next) {
    u.uFogEnabled.value = next ? 1.0 : 0.0;
  }

  return {
    uniforms: u,
    postNode,
    registerObject,
    registerStreetGroup,
    setEnabled,
    isEnabled: () => enabled,
    setHalationEnabled,
    setFogEnabled,
  };
}
