// Ultra-Fast Branchless Procedural Architectural Facade & Dual-Mode Unlit Analytical Shader
// for 48+ km² Metropolitan Far-City (TSL / WebGPURenderer).
//
// Two execution tiers:
//   1. `applyFarFacadeShader(material)`:
//      Hooks inner-core shadow-receiving `MeshStandardMaterial` (`plot_filler_1..8`, core `res_sector_*`
//      within `±600 m` where 4096² directional cast shadows from The Stack land).
//   2. `applyFarUnlitFacadeShader(material, animeUniforms)` & `applyFarUnlitSurfaceShader(material, animeUniforms, opts)`:
//      Hooks outer-sprawl (`> 600 m`) `THREE.MeshBasicMaterial` (`lights = false`, `fog = false`) across
//      all 48 km² building bodies, roofs, block aprons, roads, and streetlamps:
//      - ZERO GGX PointLight loops (`nightLights` never evaluated on distant city pixels)
//      - ZERO 4096×4096 `PCFSoftShadowMap` multi-tap lookups outside the `±330 m` shadow frustum
//      - ZERO PMREM CubeUV environment map lookups
//      - Live dual-mode switching via `animeUniforms`:
//        * Cel-Anime (`uAnimeMode > 0.5`): 3-band Makoto Shinkai cerulean-cobalt cel shading + layered aerial haze
//        * Realistic PBR (`uAnimeMode <= 0.5`): analytical Sun/Moon Lambert + Hemisphere/IBL sky-ground fill + linear fog
import * as THREE from 'three';
import {
  Fn,
  If,
  abs,
  attribute,
  cameraPosition,
  clamp,
  dot,
  float,
  floor,
  fract,
  frontFacing,
  fwidth,
  length,
  materialColor,
  materialEmissive,
  max,
  mix,
  normalWorld,
  normalize,
  positionWorld,
  pow,
  smoothstep,
  vec2,
  vec3,
} from 'three/tsl';

const LUMA_VEC = vec3(0.2126, 0.7152, 0.0722);

const ffHash12 = Fn(([p]) => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031)).toVar();
  p3.addAssign(dot(p3, vec3(p3.y, p3.z, p3.x).add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

const ffHash13 = Fn(([p]) => {
  const p3 = fract(p.mul(0.1031)).toVar();
  p3.addAssign(dot(p3, vec3(p3.z, p3.y, p3.x).add(31.32)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

/**
 * Box-filtered periodic pulse centered at 0.5 in each cell, using `fw` from continuous
 * unwrapped metric coordinates (`u` or `v`) so `fract()` wrap boundaries never shimmer.
 */
const ffAaPulse = Fn(([coord, period, fill, fw]) => {
  const invP = float(1.0).div(max(period, 0.25));
  const d = abs(fract(coord.mul(invP)).sub(0.5));
  const hw = fill.mul(0.5);
  const aa = clamp(fw.mul(invP), 0.008, 0.48);
  const crisp = float(1.0).sub(smoothstep(hw.sub(aa.mul(0.65)), hw.add(aa.mul(0.65)), d));
  return mix(crisp, fill, smoothstep(0.24, 0.46, aa));
});

const ffSignAccent = Fn(([sIn]) => {
  const s = fract(sIn.mul(7.13));
  const c0 = mix(vec3(0.14, 0.26, 0.44), vec3(0.60, 0.17, 0.14), smoothstep(0.18, 0.36, s));
  const c1 = mix(c0, vec3(0.13, 0.35, 0.27), smoothstep(0.42, 0.58, s));
  return mix(c1, vec3(0.70, 0.52, 0.20), smoothstep(0.68, 0.86, s));
});

const ffPosterPigment = Fn(([cIn, satBoost]) => {
  const luma = dot(cIn, LUMA_VEC);
  const sat = mix(vec3(luma), cIn, satBoost);
  return clamp(sat.mul(0.96).add(vec3(0.008, 0.011, 0.022)), vec3(0.0), vec3(1.35));
});

const evalFarFacadeAlbedo = Fn(() => {
  const baseAttrCol = attribute('color', 'vec3');
  const fac = attribute('aFacade', 'vec4');
  const outCol = vec3(baseAttrCol).toVar();

  const u = fac.x;
  const v = fac.y;
  const packed = fac.z;
  const bldgH = fac.w;

  const fwU = clamp(fwidth(u), 0.015, 24.0);
  const fwV = clamp(fwidth(v), 0.015, 24.0);
  const N = normalize(normalWorld);

  // Top `+Y` roof faces (`bldgH < 0` or `N.y >= 0.55`) immediately keep their baked roof vertex color!
  If(bldgH.greaterThan(2.2).and(abs(N.y).lessThan(0.55)), () => {
    const styleIdx = floor(packed.add(0.0001));
    const seed = fract(packed);

    // Branchless archetype weights (0: house, 1: zakkyo comm, 2: mansion, 3: office tower, 4: podium/crown)
    const isHouse = float(1.0).sub(clamp(styleIdx, 0.0, 1.0));
    const isComm = float(1.0).sub(clamp(abs(styleIdx.sub(1.0)), 0.0, 1.0));
    const isMansion = float(1.0).sub(clamp(abs(styleIdx.sub(2.0)), 0.0, 1.0));
    const isTower = float(1.0).sub(clamp(abs(styleIdx.sub(3.0)), 0.0, 1.0));
    const isCrown = clamp(styleIdx.sub(3.5), 0.0, 1.0).mul(smoothstep(19.0, 23.0, bldgH));

    // Virtual ~11.6 m sub-building subdivision on amalgamated street rows (`styleIdx < 2.5`):
    // splits a wide merged parcel into distinct adjacent Japanese townhouses/zakkyo fronts at zero vertex cost!
    const useSubDiv = float(1.0).sub(smoothstep(2.1, 2.8, styleIdx));
    const subPitch = float(11.6);
    const subIdx = floor(u.div(subPitch));
    const subHash = ffHash12(vec2(subIdx, seed.mul(97.0)));
    const subTone = mix(float(1.0), mix(0.84, 1.14, subHash), useSubDiv);
    const partySeam = float(1.0).sub(ffAaPulse(u, subPitch, float(0.965), fwU)).mul(useSubDiv);

    // Street-canyon vertical AO
    const aoSpan = clamp(bldgH.mul(0.62), 7.5, 34.0);
    const canyonAo = mix(0.70, 1.03, smoothstep(0.0, aoSpan, max(v, 0.0)));
    const wallCol = baseAttrCol.mul(canyonAo).mul(subTone).mul(float(1.0).sub(partySeam.mul(0.28)));

    // Unified branchless window grid parameters
    const floorH = mix(mix(float(3.05), float(3.32), isComm.add(isMansion)), float(3.75), isTower);
    const bayW = mix(float(2.95), float(2.65), isTower.add(isComm.mul(0.5)));
    const fillU = mix(mix(float(0.46), float(0.68), isComm.add(isMansion)), float(0.78), isTower);
    const fillV = mix(mix(float(0.44), float(0.54), isComm.add(isMansion)), float(0.68), isTower);

    const winU = ffAaPulse(u.add(seed.mul(1.3)), bayW, fillU, fwU);
    const winV = ffAaPulse(v.sub(0.36), floorH, fillV, fwV);

    // House negative-space blanking + Mansion horizontal balcony rail & dark soffit shadow overhang
    const flrIdx = floor(max(v.sub(0.36), 0.0).div(floorH));
    const bayIdx = floor(u.add(seed.mul(1.3)).div(bayW));
    const cellRoll = ffHash12(vec2(bayIdx.add(flrIdx.mul(7.0)), seed.mul(53.0)));
    const houseKeep = mix(float(1.0), mix(smoothstep(0.28, 0.34, cellRoll), float(0.70), smoothstep(0.8, 2.2, fwU)), isHouse);

    const flrPhase = fract(max(v.sub(0.32), 0.0).div(floorH));
    const bandVis = float(1.0).sub(smoothstep(0.22, 0.45, fwV.div(floorH)));
    const soffitDark = smoothstep(0.82, 0.88, flrPhase).mul(bandVis).mul(isMansion.mul(0.36).add(isComm.mul(0.16)).add(isTower.mul(0.12)));
    const balconyRail = float(1.0).sub(smoothstep(0.34, 0.40, flrPhase)).mul(bandVis).mul(isMansion);

    // Daytime architectural glazing with vertical sky-reflection gradient & view Fresnel
    const toEye = normalize(cameraPosition.sub(positionWorld));
    const omv = float(1.0).sub(clamp(dot(N, toEye), 0.0, 1.0));
    const skyGrad = clamp(v.div(68.0).mul(0.60).add(omv.mul(omv).mul(0.45)), 0.0, 1.0);
    const glassCol = mix(vec3(0.09, 0.14, 0.20), vec3(0.26, 0.40, 0.56), skyGrad);

    const effWinMask = winU.mul(winV).mul(houseKeep).mul(float(1.0).sub(balconyRail)).mul(float(1.0).sub(isCrown.mul(0.85)));
    const shadedWall = mix(
      wallCol.mul(float(1.0).sub(soffitDark)),
      mix(wallCol, vec3(0.84, 0.82, 0.78).mul(canyonAo), 0.35),
      balconyRail.mul(0.85),
    );
    const bodyRgb = mix(shadedWall, glassCol, effWinMask).toVar();

    // 1F Commercial Storefront & Signboard Fascia Band (`v < 3.5 m` on commercial/podium buildings)
    const shopWeight = clamp(isComm.add(clamp(styleIdx.sub(3.5), 0.0, 1.0).mul(float(1.0).sub(isCrown))), 0.0, 1.0);
    const inGround = smoothstep(0.28, 0.40, v).mul(float(1.0).sub(smoothstep(3.38, 3.55, v))).mul(shopWeight);
    const fasciaBand = smoothstep(2.82, 2.96, v).mul(float(1.0).sub(smoothstep(3.36, 3.50, v)));
    const shopRgb = mix(wallCol.mul(0.55), glassCol.mul(0.88), winU.mul(0.85));
    const withFascia = mix(shopRgb, ffSignAccent(seed.add(subHash)).mul(canyonAo), fasciaBand.mul(0.85));
    bodyRgb.assign(mix(bodyRgb, withFascia, inGround));

    // Foundation plinth (`v < 0.28`) & roof parapet coping (`v > bldgH - 0.38`)
    const activeZone = smoothstep(0.22, 0.32, v).mul(float(1.0).sub(smoothstep(bldgH.sub(0.42), bldgH.sub(0.28), v)));
    outCol.assign(mix(wallCol.mul(0.66), bodyRgb, activeZone));
  });

  return outCol;
});

const evalFarFacadeWindowGlow = Fn(([emitStrength]) => {
  const outEmit = vec3(0.0).toVar();
  const fac = attribute('aFacade', 'vec4');
  const u = fac.x;
  const v = fac.y;
  const packed = fac.z;
  const bldgH = fac.w;

  const fwU = clamp(fwidth(u), 0.015, 24.0);
  const fwV = clamp(fwidth(v), 0.015, 24.0);

  If(emitStrength.greaterThan(0.002).and(bldgH.greaterThan(2.2)), () => {
    const N = normalize(normalWorld);
    If(abs(N.y).lessThan(0.55).and(v.greaterThan(0.30)).and(v.lessThan(bldgH.sub(0.40))), () => {
      const styleIdx = floor(packed.add(0.0001));
      const seed = fract(packed);
      const isComm = float(1.0).sub(clamp(abs(styleIdx.sub(1.0)), 0.0, 1.0));
      const isMansion = float(1.0).sub(clamp(abs(styleIdx.sub(2.0)), 0.0, 1.0));
      const isTower = float(1.0).sub(clamp(abs(styleIdx.sub(3.0)), 0.0, 1.0));
      const isCrown = clamp(styleIdx.sub(3.5), 0.0, 1.0).mul(smoothstep(19.0, 23.0, bldgH));

      const floorH = mix(mix(float(3.05), float(3.32), isComm.add(isMansion)), float(3.75), isTower);
      const bayW = mix(float(2.95), float(2.65), isTower.add(isComm.mul(0.5)));
      const fillU = mix(mix(float(0.44), float(0.66), isComm.add(isMansion)), float(0.76), isTower);
      const fillV = mix(mix(float(0.42), float(0.50), isComm.add(isMansion)), float(0.64), isTower);

      const winMask = ffAaPulse(u.add(seed.mul(1.3)), bayW, fillU, fwU)
        .mul(ffAaPulse(v.sub(0.36), floorH, fillV, fwV));

      // Group 3 adjacent bays on office towers into contiguous illuminated tenant suites
      const groupSpan = mix(float(1.0), float(3.0), isTower);
      const roomIdx = floor(u.add(seed.mul(1.3)).div(bayW.mul(groupSpan)));
      const flrIdx = floor(max(v.sub(0.36), 0.0).div(floorH));
      const faceSalt = N.x.mul(7.0).add(N.z.mul(13.0));
      const occ = ffHash13(vec3(roomIdx.add(faceSalt), flrIdx, seed.mul(113.0)));

      // Boost occupancy on 1F commercial storefronts (`v < 3.5 m`)
      const is1FShop = float(1.0).sub(smoothstep(3.35, 3.55, v)).mul(isComm);
      const thresh = mix(float(0.53), float(0.24), is1FShop);
      const isLit = smoothstep(thresh.sub(0.03), thresh.add(0.03), occ).mul(float(1.0).sub(isCrown));

      const warmTint = mix(vec3(1.00, 0.66, 0.28), vec3(1.00, 0.84, 0.56), fract(occ.mul(7.9)));
      const coolTint = mix(vec3(0.78, 0.90, 1.00), vec3(1.00, 0.88, 0.68), fract(occ.mul(5.3)));
      const lightCol = mix(warmTint, coolTint, isTower.mul(0.75).add(isComm.mul(0.25)));

      outEmit.assign(lightCol.mul(winMask).mul(isLit).mul(emitStrength));
    });
  });

  return outEmit;
});

/**
 * Dual-mode analytical lighting + aerial haze for outer-sprawl (`> 600 m`) unlit `MeshBasicMaterial`s.
 * Eliminates 100% of GGX PointLight loops, 4096² PCFSoftShadowMap lookups, and PMREM CubeUV env lookups
 * while matching both Cel-Anime (`anime-style.js`) and Realistic PBR (`atmosphere.js`) Linear-HDR outputs.
 */
function buildDualModeAnalyticalShadeFn(u, { isWetGround = false, isLuminous = false } = {}) {
  return Fn(([rawAlbedo, emitRgb]) => {
    const rawN = normalize(normalWorld);
    const geomN = frontFacing.select(rawN, rawN.negate());
    const toEye = cameraPosition.sub(positionWorld);
    const dist = length(toEye);
    const viewDir = dist.greaterThan(1e-4).select(toEye.div(dist), vec3(0.0, 0.0, 1.0));

    const toKey = normalize(u.uKeyDir);
    const ndl = dot(geomN, toKey);
    const hemi = clamp(geomN.y.mul(0.5).add(0.5), 0.0, 1.0);
    const nightT = clamp(u.uNightT, 0.0, 1.0);
    const afterglow = clamp(u.uAfterglow, 0.0, 1.0);
    const wetness = clamp(u.uWetness, 0.0, 1.0);

    const wetBase = isWetGround
      ? rawAlbedo.mul(float(1.0).sub(wetness.mul(0.42)))
      : rawAlbedo;

    const outHdr = vec3(0.0).toVar();

    If(u.uAnimeMode.greaterThan(0.5), () => {
      // 1. Cel-Anime 3-band Makoto Shinkai cerulean-cobalt cel shading + layered aerial perspective
      const albedo = ffPosterPigment(wetBase, float(1.26));
      const sunPresence = clamp(u.uKeyIntensity.div(3.4), 0.0, 1.08);
      const weatherCalm = float(1.0).sub(wetness.mul(0.26));

      const dayShadowTint = mix(
        mix(vec3(0.34, 0.53, 0.94), vec3(0.36, 0.32, 0.84), afterglow),
        vec3(0.24, 0.34, 0.58),
        wetness.mul(0.55),
      );
      const shadowTint = mix(dayShadowTint, vec3(0.09, 0.16, 0.42), nightT);
      const dayLitTint = mix(vec3(1.08, 1.04, 0.95), vec3(1.28, 0.88, 0.62), afterglow.mul(0.86));
      const litTint = mix(dayLitTint, vec3(0.20, 0.33, 0.72), nightT);

      const skyBounce = u.uHemiSky.mul(float(0.26).add(hemi.mul(0.48))).mul(weatherCalm)
        .add(vec3(0.016, 0.038, 0.105).mul(float(1.0).sub(nightT.mul(0.40))));

      const shadowRgb = albedo.mul(
        shadowTint.mul(float(0.62).add(hemi.mul(0.32))).mul(weatherCalm).add(skyBounce.mul(0.34)),
      );
      const fullBrightRgb = albedo.mul(
        litTint.mul(float(0.88).add(sunPresence.mul(0.22)))
          .add(u.uKeyColor.mul(0.11).mul(sunPresence).mul(float(1.0).sub(nightT.mul(0.65)))),
      );
      const brightRgb = mix(
        mix(shadowRgb, fullBrightRgb, 0.46),
        fullBrightRgb,
        clamp(sunPresence.mul(float(1.0).sub(wetness.mul(0.55))).add(nightT.mul(0.35)), 0.18, 1.0),
      );
      const midRgb = mix(shadowRgb, brightRgb, 0.48);

      const band1 = smoothstep(0.015, 0.065, ndl);
      const band2 = smoothstep(0.315, 0.365, ndl);
      const celRgb = mix(mix(shadowRgb, midRgb, band1), brightRgb, band2);

      const emLuma = dot(emitRgb, LUMA_VEC);
      const emOut = isLuminous
        ? emitRgb.mul(mix(vec3(1.0), vec3(1.10, 0.95, 0.80), nightT.mul(0.38)))
        : emitRgb.div(float(1.0).add(emLuma.mul(mix(0.42, 0.88, nightT))))
          .mul(mix(vec3(1.0), vec3(1.10, 0.94, 0.78), nightT.mul(0.45)));

      const lit = celRgb.add(emOut).toVar();

      If(u.uFogEnabled.greaterThan(0.5), () => {
        const span = max(u.uFogFar.mul(0.58).sub(260.0), 320.0);
        const rawT = clamp(dist.sub(260.0).div(span), 0.0, 0.60);
        const layeredT = mix(rawT, floor(rawT.mul(7.0).add(0.35)).div(7.0), 0.16);

        const ray = viewDir.negate();
        const sunD = normalize(u.uSkySunDir);
        const scatter = pow(max(dot(ray, sunD), 0.0), 3.6).mul(0.48).mul(u.uGlowStrength);

        const dayBlue = mix(vec3(0.24, 0.54, 0.96), vec3(0.22, 0.34, 0.56), wetness.mul(0.65));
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
        lit.assign(mix(lit, hazeCol, layeredT.mul(float(1.0).sub(keepEm))));
      });

      outHdr.assign(lit);
    }).Else(() => {
      // 2. Realistic PBR Analytical Directional + Hemisphere/IBL Irradiance + Linear Fog
      const sunDiffuse = u.uKeyColor.mul(max(ndl, 0.0).mul(u.uKeyIntensity).mul(0.31831));
      const hemiIrr = mix(u.uHemiGround, u.uHemiSky, hemi)
        .mul(u.uHemiIntensity.mul(0.34).add(float(0.22).mul(float(1.0).sub(nightT.mul(0.78)))));
      const halfV = normalize(toKey.add(viewDir));
      const spec = u.uKeyColor.mul(pow(max(dot(geomN, halfV), 0.0), 20.0).mul(u.uKeyIntensity).mul(isWetGround ? 0.055 : 0.032));

      const pbrLit = wetBase.mul(sunDiffuse.add(hemiIrr)).add(spec).add(emitRgb).toVar();

      If(u.uFogEnabled.greaterThan(0.5), () => {
        const fogNear = u.uFogFar.mul(0.1686);
        const fogT = clamp(dist.sub(fogNear).div(max(u.uFogFar.sub(fogNear), 1.0)), 0.0, 1.0);
        pbrLit.assign(mix(pbrLit, u.uFogColor, fogT));
      });

      outHdr.assign(pbrLit);
    });

    return outHdr;
  });
}

/**
 * Standard PBR + Anime-compatible hook for shadow-receiving inner-core filler meshes (`<= 600 m`).
 */
export function applyFarFacadeShader(material) {
  if (!material || material.userData?.farFacadeHooked) return material;
  material.userData.farFacadeHooked = true;
  material.vertexColors = false;
  material.color.setHex(0xffffff);
  material.roughness = 0.64;
  material.metalness = 0.06;
  material.emissive = new THREE.Color(0xffffff);
  material.emissiveIntensity = 0;

  material.colorNode = Fn(() => evalFarFacadeAlbedo())();
  material.emissiveNode = Fn(() => {
    const gate = max(materialEmissive.r, max(materialEmissive.g, materialEmissive.b));
    return evalFarFacadeWindowGlow(gate);
  })();

  const prevCacheKey = material.customProgramCacheKey;
  material.customProgramCacheKey = () =>
    `${typeof prevCacheKey === 'function' ? prevCacheKey.call(material) : ''}|far-facade:v3-core`;
  material.needsUpdate = true;
  return material;
}

/**
 * Ultra-fast unlit analytical hook for outer-sprawl (`> 600 m`) `THREE.MeshBasicMaterial` building bodies.
 */
export function applyFarUnlitFacadeShader(material, animeUniforms) {
  if (!material || !animeUniforms || material.userData?.farUnlitFacadeHooked) return material;
  material.userData.farUnlitFacadeHooked = true;
  material.vertexColors = false;
  material.fog = false;
  material.color.setHex(0xffffff);

  const shadeDualMode = buildDualModeAnalyticalShadeFn(animeUniforms, { isWetGround: false, isLuminous: false });
  material.colorNode = Fn(() => {
    const albedo = evalFarFacadeAlbedo();
    const emitRgb = evalFarFacadeWindowGlow(animeUniforms.uGlowFactor.mul(0.48));
    return shadeDualMode(albedo, emitRgb);
  })();

  const prevCacheKey = material.customProgramCacheKey;
  material.customProgramCacheKey = () =>
    `${typeof prevCacheKey === 'function' ? prevCacheKey.call(material) : ''}|far-unlit-facade:v3`;
  material.needsUpdate = true;
  return material;
}

/**
 * Ultra-fast unlit analytical hook for outer-sprawl (`> 600 m`) `THREE.MeshBasicMaterial` roofs,
 * block ground pads, roads, and streetlamps.
 */
export function applyFarUnlitSurfaceShader(material, animeUniforms, {
  useVertexColor = false,
  isWetGround = false,
  emissiveColor = null,
  emissivePeak = 0,
} = {}) {
  if (!material || !animeUniforms || material.userData?.farUnlitSurfaceHooked) return material;
  material.userData.farUnlitSurfaceHooked = true;
  material.vertexColors = false;
  material.fog = false;

  const isLuminous = emissivePeak > 0.5;
  const emColVec = emissiveColor ? new THREE.Color(emissiveColor) : null;
  const shadeDualMode = buildDualModeAnalyticalShadeFn(animeUniforms, { isWetGround, isLuminous });

  material.colorNode = Fn(() => {
    const albedo = useVertexColor
      ? attribute('color', 'vec3').mul(materialColor)
      : materialColor;
    const emitRgb = emColVec
      ? vec3(emColVec.r, emColVec.g, emColVec.b).mul(animeUniforms.uGlowFactor.mul(float(emissivePeak)))
      : vec3(0.0);
    return shadeDualMode(albedo, emitRgb);
  })();

  const keyTag = `${useVertexColor ? 1 : 0}|${isWetGround ? 1 : 0}|${emissivePeak}`;
  const prevCacheKey = material.customProgramCacheKey;
  material.customProgramCacheKey = () =>
    `${typeof prevCacheKey === 'function' ? prevCacheKey.call(material) : ''}|far-unlit-surf:v3:${keyTag}`;
  material.needsUpdate = true;
  return material;
}
