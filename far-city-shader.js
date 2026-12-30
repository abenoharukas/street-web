// Ultra-Fast Branchless Procedural Architectural Facade & Dual-Mode Unlit Analytical Shader
// for 48+ km² Metropolitan Far-City (TSL / WebGPURenderer).
//
// Features sleek modernist Japanese horizontal ribbon windows (`横長連窓 / リボンウィンドウ`)
// with clean, streak-free daytime architectural glass depth (recessed top-lintel drop shadow,
// deep cool interior cavity with room-partition modulation, pure Fresnel + vertical sky reflection
// gradient with ZERO diagonal stripes, and sunlit lower window-sill highlight).
//
// Two execution tiers:
//   1. `applyFarFacadeShader(material)`:
//      Hooks inner-core shadow-receiving `MeshStandardMaterial` (`plot_filler_1..8`, core `res_sector_*`
//      within `±600 m` where 4096² directional cast shadows from The Stack land).
//   2. `applyFarUnlitFacadeShader(material, animeUniforms)` & `applyFarUnlitSurfaceShader(material, animeUniforms, opts)`:
//      Hooks outer-sprawl (`> 600 m`) `THREE.MeshBasicMaterial` (`lights = false`, `fog = false`) across
//      all 48 km² building bodies, roofs, block aprons, roads, and streetlamps (zero PointLight loops,
//      zero 4096² PCFSoftShadowMap lookups, zero PMREM CubeUV lookups).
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
  vec4,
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
 * Preserves crisp contrast up to `aa = 0.42` before smoothly band-limiting near Nyquist (`0.68`).
 */
const ffAaPulse = Fn(([coord, period, fill, fw]) => {
  const invP = float(1.0).div(max(period, 0.25));
  const d = abs(fract(coord.mul(invP)).sub(0.5));
  const hw = fill.mul(0.5);
  const aa = clamp(fw.mul(invP), 0.006, 0.52);
  const crisp = float(1.0).sub(smoothstep(hw.sub(aa.mul(0.62)), hw.add(aa.mul(0.62)), d));
  return mix(crisp, fill, smoothstep(0.40, 0.68, aa));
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
  return clamp(sat.mul(1.02).add(vec3(0.010, 0.009, 0.006)), vec3(0.0), vec3(1.45));
});

/**
 * Evaluates branchless Japanese horizontal ribbon-window architecture (`长条形窗户`) and returns:
 *   - `wallRgb`: exterior wall/spandrel/sill/fascia albedo (pre-lighting),
 *   - `glassData`: `vec4(winMask, topRevealShadow, skySheen, interiorDepth)` so daytime glass keeps
 *     deep recessed interior contrast + crisp sky reflection independent of bright white sunlit walls!
 */
function evalFarRibbonFacadeLayers() {
  const baseAttrCol = attribute('color', 'vec3');
  const fac = attribute('aFacade', 'vec4');
  const wallOut = vec3(baseAttrCol).toVar();
  // x: winMask, y: topRevealShadow (0..1 darkening), z: skySheen (0..1 highlight), w: interiorDepth (0.5..1.3)
  const glassOut = vec4(0.0, 0.0, 0.0, 1.0).toVar();

  const u = fac.x;
  const v = fac.y;
  const packed = fac.z;
  const bldgH = fac.w;

  const fwU = clamp(fwidth(u), 0.015, 28.0);
  const fwV = clamp(fwidth(v), 0.015, 28.0);
  const N = normalize(normalWorld);

  // Top `+Y` roof faces (`bldgH < 0` or `|N.y| >= 0.55`) immediately keep their baked roof vertex color.
  If(bldgH.greaterThan(2.2).and(abs(N.y).lessThan(0.55)), () => {
    const styleIdx = floor(packed.add(0.0001));
    const seed = fract(packed);

    // Branchless archetype weights (0: house, 1: zakkyo comm, 2: mansion, 3: office tower, 4: podium/crown)
    const isHouse = float(1.0).sub(clamp(styleIdx, 0.0, 1.0));
    const isComm = float(1.0).sub(clamp(abs(styleIdx.sub(1.0)), 0.0, 1.0));
    const isMansion = float(1.0).sub(clamp(abs(styleIdx.sub(2.0)), 0.0, 1.0));
    const isTower = float(1.0).sub(clamp(abs(styleIdx.sub(3.0)), 0.0, 1.0));
    const isCrown = clamp(styleIdx.sub(3.5), 0.0, 1.0).mul(smoothstep(19.0, 23.0, bldgH));

    // Virtual ~11.6 m sub-building subdivision on amalgamated street rows (`styleIdx < 2.5`)
    const useSubDiv = float(1.0).sub(smoothstep(2.1, 2.8, styleIdx));
    const subPitch = float(11.6);
    const subIdx = floor(u.div(subPitch));
    const subHash = ffHash12(vec2(subIdx, seed.mul(97.0)));
    const subHashB = fract(subHash.mul(13.37).add(seed));

    // Subtle warm/cool architectural tint + luminance variation per 11.6 m virtual frontage
    const subTint = mix(
      vec3(1.0),
      mix(vec3(0.86, 0.88, 0.92), vec3(1.08, 1.05, 1.00), subHash),
      useSubDiv,
    );
    const partySeam = float(1.0).sub(ffAaPulse(u, subPitch, float(0.962), fwU)).mul(useSubDiv);

    // Street-canyon vertical AO + subtle spandrel panel relief
    const aoSpan = clamp(bldgH.mul(0.62), 7.5, 36.0);
    const canyonAo = mix(0.72, 1.03, smoothstep(0.0, aoSpan, max(v, 0.0)));
    const baseWall = baseAttrCol.mul(canyonAo).mul(subTint).mul(float(1.0).sub(partySeam.mul(0.34)));

    // ---------------- Horizontal Ribbon Window Geometry (`长条形窗户`) ----------------
    // Storey height: 3.15 m houses, 3.40 m zakkyo/mansion, 3.85 m office towers
    const floorH = mix(mix(float(3.15), float(3.40), isComm.add(isMansion)), float(3.85), isTower);
    // Ribbon vertical opening ratio: sleek 38-42% horizontal slit/ribbon on houses, 48-54% on comm/mansion, 62% on towers
    const fillV = mix(
      mix(mix(float(0.37), float(0.45), subHashB), float(0.50), isComm.add(isMansion)),
      float(0.62),
      isTower,
    );

    const vShifted = v.sub(0.38);
    const flrIdx = floor(max(vShifted, 0.0).div(floorH));
    const flrPhase = fract(max(vShifted, 0.0).div(floorH));

    // Near-to-mid single-storey ribbon (`< 1.5 km`) smoothly paired with 2-storey macro horizontal
    // ribbon (`1.4..3.5 km`) so distant buildings keep crisp horizontal glass bands instead of turning white!
    const nearWinV = ffAaPulse(vShifted, floorH, fillV, fwV);
    const macroWinV = ffAaPulse(vShifted.add(seed.mul(floorH)), floorH.mul(2.0), clamp(fillV.mul(0.96), 0.36, 0.56), fwV);
    const farOctaveT = smoothstep(0.36, 0.62, fwV.div(floorH));
    const winV = mix(nearWinV, macroWinV, farOctaveT);

    // Long horizontal ribbon span (`u` axis, corner-aligned to exact `11.6 m` sub-building bays):
    // - Every ribbon stays strictly inside `[0.06, 0.94]` of its bay so corners & party walls ALWAYS have solid piers
    //   (ZERO sliced half-windows at building edges!).
    // - Houses (`isHouse ~ 1`) shift their 64%..84% horizontal ribbon asymmetrically left/center/right per floor.
    // - Zakkyo, Mansions & Towers run bold 86%..91% full-bay horizontal strip glazing.
    const faceSaltU = N.x.mul(0.19).add(N.z.mul(0.31));
    const ribbonFillU = mix(
      mix(mix(float(0.64), float(0.84), fract(subHash.add(faceSaltU))), float(0.86), isComm.add(isMansion)),
      float(0.91),
      isTower,
    );
    const maxShiftNorm = max(float(0.88).sub(ribbonFillU), 0.0).mul(0.5);
    const asymNorm = fract(subHashB.add(flrIdx.mul(0.37)).add(faceSaltU))
      .mul(2.0)
      .sub(1.0)
      .mul(maxShiftNorm)
      .mul(isHouse);
    const ribbonU = ffAaPulse(u.add(asymNorm.mul(subPitch)), subPitch, ribbonFillU, fwU);

    // Thin dark vertical mullion / casement dividers inside the long ribbon (visible < 750 m, cleanly
    // dissolves to 1.0 at distance so the horizontal glass strip stays 100% solid and anti-aliased!)
    const mullionPeriod = mix(float(2.90), float(2.45), isTower.add(isComm.mul(0.4)));
    const mullionNearVis = float(1.0).sub(smoothstep(0.14, 0.30, fwU.div(mullionPeriod)));
    const mullionLine = float(1.0).sub(ffAaPulse(u.add(seed.mul(1.1)), mullionPeriod, float(0.91), fwU))
      .mul(mullionNearVis);

    // Intentional architectural negative space on 3F houses (e.g. one solid plaster band or high clerestory)
    // WITHOUT fading out the remaining bold ribbon windows at distance!
    const flrRoll = ffHash12(vec2(subIdx.add(flrIdx.mul(11.0)), seed.mul(61.0)));
    const skipHouseBand = isHouse
      .mul(stepEdge(flrIdx, 0.5)) // keep upper 2F ribbon almost always present; occasionally blank 1F street wall for privacy!
      .mul(float(1.0).sub(smoothstep(0.22, 0.28, flrRoll)));
    const houseRibbonKeep = float(1.0).sub(skipHouseBand.mul(0.82));

    // Spandrel shadow groove & bright sunlit lower window-sill ledge (`窓台・水切り`)
    const detailVisV = float(1.0).sub(smoothstep(0.26, 0.52, fwV.div(floorH)));
    const winHalf = fillV.mul(0.5);
    const sillBand = smoothstep(float(0.5).sub(winHalf).sub(0.085), float(0.5).sub(winHalf).sub(0.015), flrPhase)
      .mul(float(1.0).sub(smoothstep(float(0.5).sub(winHalf).sub(0.015), float(0.5).sub(winHalf).add(0.02), flrPhase)))
      .mul(ribbonU)
      .mul(detailVisV);
    const soffitDark = smoothstep(0.83, 0.90, flrPhase)
      .mul(detailVisV)
      .mul(isMansion.mul(0.34).add(isComm.mul(0.18)).add(isTower.mul(0.14)).add(isHouse.mul(0.10)));
    const balconyRail = float(1.0).sub(smoothstep(0.26, 0.32, flrPhase)).mul(detailVisV).mul(isMansion.mul(0.72));

    // Foundation plinth (`v < 0.28`) & roof parapet coping (`v > bldgH - 0.38`)
    const activeZone = smoothstep(0.22, 0.34, v)
      .mul(float(1.0).sub(smoothstep(bldgH.sub(0.46), bldgH.sub(0.30), v)));

    const effWinMask = clamp(
      ribbonU
        .mul(winV)
        .mul(houseRibbonKeep)
        .mul(float(1.0).sub(balconyRail))
        .mul(float(1.0).sub(isCrown.mul(0.85)))
        .mul(activeZone),
      0.0,
      1.0,
    );

    // Wall color with soffit overhang shadow, sunlit lower window-sill highlight, and 1F commercial fascia
    const wallWithRelief = baseWall
      .mul(float(1.0).sub(soffitDark))
      .mul(float(1.0).add(sillBand.mul(0.22)))
      .toVar();
    wallWithRelief.assign(
      mix(
        wallWithRelief,
        mix(baseWall, vec3(0.85, 0.83, 0.79).mul(canyonAo), 0.38),
        balconyRail.mul(0.85),
      ),
    );

    // 1F Commercial Storefront & Signboard Fascia Band (`v < 3.45 m` on commercial/podium buildings)
    const shopWeight = clamp(isComm.add(clamp(styleIdx.sub(3.5), 0.0, 1.0).mul(float(1.0).sub(isCrown))), 0.0, 1.0);
    const fasciaBand = smoothstep(2.78, 2.94, v)
      .mul(float(1.0).sub(smoothstep(3.34, 3.50, v)))
      .mul(shopWeight);
    wallWithRelief.assign(mix(wallWithRelief, ffSignAccent(seed.add(subHash)).mul(canyonAo), fasciaBand.mul(0.88)));

    wallOut.assign(mix(baseWall.mul(0.66), wallWithRelief, activeZone));

    // ---------------- Layered Daytime Glass Parameters ----------------
    // 1. Recessed upper lintel cast shadow (`窓上枠の落ち影`) + thin dark mullion/frame depth:
    //    Darkens the top ~26% of the horizontal ribbon window so the glass sits recessed inside the wall!
    const winLocalV = clamp(
      flrPhase.sub(float(0.5).sub(winHalf)).div(max(fillV, 0.15)),
      0.0,
      1.0,
    );
    const lintelDrop = smoothstep(0.66, 0.94, winLocalV).mul(mix(0.72, 0.35, farOctaveT));
    const topRevealShadow = clamp(max(lintelDrop, mullionLine.mul(0.85)), 0.0, 0.92);

    // 2. Pure view-Fresnel + vertical sky-elevation glass reflection (ZERO diagonal stripes!):
    const toEye = normalize(cameraPosition.sub(positionWorld));
    const omv = float(1.0).sub(clamp(dot(N, toEye), 0.0, 1.0));
    const fresnel = pow(omv, 2.0);
    const skyElev = clamp(v.div(64.0), 0.0, 1.0);
    const paneVertGrad = float(1.0).sub(winLocalV).mul(0.18);
    const skySheen = clamp(
      float(0.16)
        .add(fresnel.mul(0.46))
        .add(skyElev.mul(0.24))
        .add(paneVertGrad)
        .mul(float(1.0).sub(lintelDrop.mul(0.65))),
      0.0,
      1.0,
    );

    // 3. Subtle interior room/blind luminance variation along the ribbon (`3.4 m` bays behind the glass):
    const roomBay = floor(u.add(seed.mul(5.1)).div(3.4));
    const roomRoll = ffHash13(vec3(roomBay, flrIdx, seed.mul(83.0)));
    const interiorDepth = mix(0.62, 1.38, smoothstep(0.18, 0.88, roomRoll));

    glassOut.assign(vec4(effWinMask, topRevealShadow, skySheen, interiorDepth));
  });

  return { wallOut, glassOut };
}

function stepEdge(val, edge) {
  return float(1.0).sub(smoothstep(float(edge).sub(0.1), float(edge).add(0.1), val));
}

const evalFarFacadeWindowGlow = Fn(([emitStrength]) => {
  const outEmit = vec3(0.0).toVar();
  const fac = attribute('aFacade', 'vec4');
  const u = fac.x;
  const v = fac.y;
  const packed = fac.z;
  const bldgH = fac.w;

  const fwU = clamp(fwidth(u), 0.015, 28.0);
  const fwV = clamp(fwidth(v), 0.015, 28.0);

  If(emitStrength.greaterThan(0.002).and(bldgH.greaterThan(2.2)), () => {
    const N = normalize(normalWorld);
    If(abs(N.y).lessThan(0.55).and(v.greaterThan(0.30)).and(v.lessThan(bldgH.sub(0.40))), () => {
      const styleIdx = floor(packed.add(0.0001));
      const seed = fract(packed);
      const isHouse = float(1.0).sub(clamp(styleIdx, 0.0, 1.0));
      const isComm = float(1.0).sub(clamp(abs(styleIdx.sub(1.0)), 0.0, 1.0));
      const isMansion = float(1.0).sub(clamp(abs(styleIdx.sub(2.0)), 0.0, 1.0));
      const isTower = float(1.0).sub(clamp(abs(styleIdx.sub(3.0)), 0.0, 1.0));
      const isCrown = clamp(styleIdx.sub(3.5), 0.0, 1.0).mul(smoothstep(19.0, 23.0, bldgH));

      const useSubDiv = float(1.0).sub(smoothstep(2.1, 2.8, styleIdx));
      const subPitch = float(11.6);
      const subIdx = floor(u.div(subPitch));
      const subHash = ffHash12(vec2(subIdx, seed.mul(97.0)));
      const subHashB = fract(subHash.mul(13.37).add(seed));

      const floorH = mix(mix(float(3.15), float(3.40), isComm.add(isMansion)), float(3.85), isTower);
      const fillV = mix(
        mix(mix(float(0.35), float(0.43), subHashB), float(0.48), isComm.add(isMansion)),
        float(0.58),
        isTower,
      );
      const vShifted = v.sub(0.38);
      const flrIdx = floor(max(vShifted, 0.0).div(floorH));
      const nearWinV = ffAaPulse(vShifted, floorH, fillV, fwV);
      const macroWinV = ffAaPulse(vShifted.add(seed.mul(floorH)), floorH.mul(2.0), clamp(fillV.mul(0.92), 0.34, 0.52), fwV);
      const winV = mix(nearWinV, macroWinV, smoothstep(0.36, 0.62, fwV.div(floorH)));

      const faceSaltU = N.x.mul(0.19).add(N.z.mul(0.31));
      const ribbonFillU = mix(
        mix(mix(float(0.64), float(0.84), fract(subHash.add(faceSaltU))), float(0.86), isComm.add(isMansion)),
        float(0.91),
        isTower,
      );
      const maxShiftNorm = max(float(0.88).sub(ribbonFillU), 0.0).mul(0.5);
      const asymNorm = fract(subHashB.add(flrIdx.mul(0.37)).add(faceSaltU))
        .mul(2.0)
        .sub(1.0)
        .mul(maxShiftNorm)
        .mul(isHouse);
      const ribbonU = ffAaPulse(u.add(asymNorm.mul(subPitch)), subPitch, ribbonFillU, fwU);

      // Lit horizontal ribbon suites (`6.5..11.6 m` wide spans so lit night windows read as long glowing strips!)
      const suiteWidth = mix(mix(float(7.8), float(6.4), isMansion), float(9.6), isTower);
      const roomIdx = floor(u.add(seed.mul(1.7)).div(suiteWidth));
      const faceSalt = N.x.mul(7.0).add(N.z.mul(13.0));
      const occ = ffHash13(vec3(roomIdx.add(faceSalt), flrIdx, seed.mul(113.0)));

      const is1FShop = float(1.0).sub(smoothstep(3.35, 3.55, v)).mul(isComm);
      const thresh = mix(float(0.60), float(0.28), is1FShop);
      const isLit = smoothstep(thresh.sub(0.03), thresh.add(0.03), occ).mul(float(1.0).sub(isCrown));

      // Match high-poly interior-mapping.js (backCol * lightCol) color temperatures & discrete per-room ratios
      const roomVar = fract(occ.mul(7.91));
      const typeRoll = fract(occ.mul(13.73));
      const roomBright = mix(float(0.82), float(1.16), fract(occ.mul(19.37)));
      const warmRoomCol = mix(vec3(0.640, 0.285, 0.067), vec3(0.740, 0.414, 0.137), roomVar);
      const modernRoomCol = mix(vec3(0.560, 0.454, 0.310), vec3(0.658, 0.598, 0.499), roomVar);
      const officeRoomCol = mix(vec3(0.364, 0.499, 0.660), vec3(0.561, 0.658, 0.740), roomVar);
      const warmCut = mix(mix(float(0.54), float(0.26), isTower), float(0.72), is1FShop);
      const modernCut = mix(mix(float(0.84), float(0.60), isTower), float(1.00), is1FShop);
      const isModernOrOffice = smoothstep(warmCut.sub(0.01), warmCut.add(0.01), typeRoll);
      const isOffice = smoothstep(modernCut.sub(0.01), modernCut.add(0.01), typeRoll);
      const lightCol = mix(mix(warmRoomCol, modernRoomCol, isModernOrOffice), officeRoomCol, isOffice).mul(roomBright);

      outEmit.assign(lightCol.mul(ribbonU.mul(winV)).mul(isLit).mul(emitStrength));
    });
  });

  return outEmit;
});

/**
 * Dual-mode analytical lighting + layered daytime glass reflection + aerial haze for outer-sprawl
 * (`> 600 m`) unlit `MeshBasicMaterial`s.
 */
function buildDualModeAnalyticalShadeFn(u, { isWetGround = false, isLuminous = false, hasRibbonGlass = false } = {}) {
  return Fn(([rawAlbedo, emitRgb, glassData]) => {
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
    const dayVis = float(1.0).sub(nightT.mul(0.82));

    const wetBase = isWetGround
      ? rawAlbedo.mul(float(1.0).sub(wetness.mul(0.42)))
      : rawAlbedo;

    const winMask = hasRibbonGlass ? glassData.x : float(0.0);
    const topRevealShadow = hasRibbonGlass ? glassData.y : float(0.0);
    const skySheen = hasRibbonGlass ? glassData.z : float(0.0);
    const interiorDepth = hasRibbonGlass ? glassData.w : float(1.0);

    const outHdr = vec3(0.0).toVar();

    If(u.uAnimeMode.greaterThan(0.5), () => {
      // 1. Cel-anime shading aligned 1:1 with anime-style.js + layered architectural ribbon glass
      const albedo = ffPosterPigment(wetBase, float(1.12));
      const sunPresence = clamp(u.uKeyIntensity.div(3.4), 0.0, 1.08);
      const weatherCalm = float(1.0).sub(wetness.mul(0.24));

      const dayShadowTint = mix(
        mix(vec3(0.36, 0.64, 0.84), vec3(0.56, 0.50, 0.68), afterglow),
        vec3(0.32, 0.48, 0.62),
        wetness.mul(0.52),
      );
      const shadowTint = mix(dayShadowTint, vec3(0.11, 0.20, 0.38), nightT);
      const dayLitTint = mix(vec3(1.22, 1.15, 0.96), vec3(1.26, 0.96, 0.74), afterglow.mul(0.82));
      const litTint = mix(dayLitTint, vec3(0.22, 0.36, 0.76), nightT);

      const skyBounce = u.uHemiSky.mul(float(0.24).add(hemi.mul(0.38))).mul(weatherCalm)
        .add(vec3(0.032, 0.095, 0.165).mul(float(1.0).sub(nightT.mul(0.42))));

      const shadowRgb = albedo.mul(
        shadowTint.mul(float(0.80).add(hemi.mul(0.20))).mul(weatherCalm).add(skyBounce.mul(0.38)),
      );
      const fullBrightRgb = albedo.mul(
        litTint.mul(float(0.92).add(sunPresence.mul(0.22)))
          .add(u.uKeyColor.mul(0.12).mul(sunPresence).mul(float(1.0).sub(nightT.mul(0.65)))),
      );
      const brightRgb = mix(
        mix(shadowRgb, fullBrightRgb, 0.46),
        fullBrightRgb,
        clamp(sunPresence.mul(float(1.0).sub(wetness.mul(0.55))).add(nightT.mul(0.35)), 0.18, 1.0),
      );
      const midRgb = mix(shadowRgb, brightRgb, 0.56);

      const band1 = smoothstep(0.05, 0.07, ndl);
      const band2 = smoothstep(0.27, 0.29, ndl);
      const celSurface = mix(mix(shadowRgb, midRgb, band1), brightRgb, band2).toVar();

      if (hasRibbonGlass) {
        // Clean Omorphia Anime Architectural Glass (ZERO diagonal streaks!):
        // Luminous cobalt-cerulean recessed room interior + upper lintel drop-shadow + smooth vertical/Fresnel sky tint.
        const roomCavity = vec3(0.048, 0.105, 0.220)
          .mul(interiorDepth)
          .mul(mix(0.28, 1.0, dayVis));
        const animeSkyRefl = mix(
          mix(vec3(0.32, 0.68, 1.00), vec3(0.88, 0.56, 0.62), afterglow.mul(0.76)),
          vec3(0.06, 0.12, 0.28),
          nightT,
        );
        const glassCel = roomCavity
          .add(animeSkyRefl.mul(skySheen.mul(mix(0.20, 0.48, dayVis))))
          .mul(float(1.0).sub(topRevealShadow.mul(0.56)));
        celSurface.assign(mix(celSurface, glassCel, winMask));
      }

      const emLuma = dot(emitRgb, LUMA_VEC);
      const emOut = isLuminous
        ? emitRgb.mul(mix(vec3(1.0), vec3(1.10, 0.95, 0.80), nightT.mul(0.38)))
        : emitRgb.div(float(1.0).add(emLuma.mul(mix(0.42, 0.88, nightT))))
          .mul(mix(vec3(1.0), vec3(1.10, 0.94, 0.78), nightT.mul(0.45)));

      const lit = celSurface.add(emOut).toVar();

      If(u.uFogEnabled.greaterThan(0.5), () => {
        const span = max(u.uFogFar.mul(0.54).sub(210.0), 300.0);
        const rawT = clamp(dist.sub(210.0).div(span), 0.0, 0.64);
        const layeredT = mix(rawT, floor(rawT.mul(7.0).add(0.35)).div(7.0), 0.16);

        const ray = viewDir.negate();
        const sunD = normalize(u.uSkySunDir);
        const scatter = pow(max(dot(ray, sunD), 0.0), 3.6).mul(0.42).mul(u.uGlowStrength);

        const dayBlue = mix(vec3(0.38, 0.82, 0.98), vec3(0.26, 0.46, 0.62), wetness.mul(0.65));
        const dayHaze = mix(u.uFogColor, dayBlue, float(0.72).mul(float(1.0).sub(nightT)));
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
      // 2. Realistic PBR Analytical Directional + Hemisphere + Static PMREM IBL Irradiance (1:1 with MeshStandardMaterial)
      const sunDiffuse = u.uKeyColor.mul(max(ndl, 0.0).mul(u.uKeyIntensity).mul(0.31831));
      const hemiIrr = mix(u.uHemiGround, u.uHemiSky, hemi).mul(u.uHemiIntensity.mul(0.31831));
      const envCol = mix(
        vec3(0.56, 0.60, 0.66),
        mix(vec3(0.38, 0.52, 0.70), vec3(0.18, 0.30, 0.50), smoothstep(0.25, 0.92, hemi)),
        smoothstep(0.0, 0.38, hemi),
      );
      const envInt = mix(float(0.45).add(afterglow.mul(0.07)), float(0.18), nightT)
        .mul(float(1.0).add(wetness.mul(0.15)));
      const iblDiffuse = envCol.mul(envInt);
      const halfV = normalize(toKey.add(viewDir));
      const wallSpec = u.uKeyColor.mul(
        pow(max(dot(geomN, halfV), 0.0), 20.0).mul(u.uKeyIntensity).mul(isWetGround ? 0.055 : 0.028),
      );

      const pbrSurface = wetBase.mul(sunDiffuse.add(hemiIrr).add(iblDiffuse)).add(wallSpec).toVar();

      if (hasRibbonGlass) {
        const pbrCavity = vec3(0.025, 0.042, 0.072).mul(interiorDepth).mul(mix(0.25, 1.0, dayVis));
        const skyRefl = envCol.mul(skySheen.mul(envInt.mul(0.85)));
        const glassSpec = u.uKeyColor.mul(
          pow(max(dot(geomN, halfV), 0.0), 42.0).mul(u.uKeyIntensity).mul(0.18),
        );
        const glassPbr = pbrCavity
          .add(skyRefl)
          .add(glassSpec)
          .mul(float(1.0).sub(topRevealShadow.mul(0.58)));
        pbrSurface.assign(mix(pbrSurface, glassPbr, winMask));
      }

      const pbrEmit = isLuminous ? emitRgb : emitRgb.mul(0.80);
      const pbrLit = pbrSurface.add(pbrEmit).toVar();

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

function appendMaterialCacheKey(material, tag) {
  const prevCacheKey = Object.prototype.hasOwnProperty.call(material, 'customProgramCacheKey')
    ? material.customProgramCacheKey
    : null;
  material.customProgramCacheKey = function customProgramCacheKey() {
    const base = prevCacheKey
      ? prevCacheKey.call(this)
      : (Object.getPrototypeOf(this)?.customProgramCacheKey?.call(this) ?? '');
    return `${base}|${tag}`;
  };
}

/**
 * Standard PBR + Anime-compatible hook for shadow-receiving inner-core filler meshes (`<= 600 m`).
 */
export function applyFarFacadeShader(material) {
  if (!material || material.userData?.farFacadeHooked) return material;
  material.userData.farFacadeHooked = true;
  material.vertexColors = false;
  material.color.setHex(0xffffff);
  material.roughness = 0.60;
  material.metalness = 0.06;
  material.emissive = new THREE.Color(0xffffff);
  material.emissiveIntensity = 0;

  material.colorNode = Fn(() => {
    const { wallOut, glassOut } = evalFarRibbonFacadeLayers();
    const winMask = glassOut.x;
    const topShadow = glassOut.y;
    const skySheen = glassOut.z;
    const intDepth = glassOut.w;
    const glassAlbedo = mix(
      vec3(0.038, 0.070, 0.130).mul(intDepth),
      vec3(0.24, 0.44, 0.72),
      skySheen.mul(0.62),
    ).mul(float(1.0).sub(topShadow.mul(0.55)));
    return mix(wallOut, glassAlbedo, winMask);
  })();

  material.emissiveNode = Fn(() => {
    const gate = max(materialEmissive.r, max(materialEmissive.g, materialEmissive.b));
    return evalFarFacadeWindowGlow(gate);
  })();

  appendMaterialCacheKey(material, 'far-facade:v4-ribbon');
  material.needsUpdate = true;
  return material;
}

/**
 * Meshlet-compatible vertex color hook for shadow-receiving inner-core proxy roofs (`<= 600 m`):
 * replaces `material.vertexColors = true` with a pulled-vertex TSL `attribute('color', 'vec3')`
 * node so Three.js r188 `MeshletDrawingPipeline` can clusterize and LOD-simplify roof meshes.
 */
export function applyFarVertexColorShader(material) {
  if (!material || material.userData?.farVertexColorHooked) return material;
  material.userData.farVertexColorHooked = true;
  material.vertexColors = false;
  material.colorNode = vec4(attribute('color', 'vec3').mul(materialColor.rgb), materialColor.a);

  appendMaterialCacheKey(material, 'far-vcol:v1');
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

  const shadeDualMode = buildDualModeAnalyticalShadeFn(animeUniforms, {
    isWetGround: false,
    isLuminous: false,
    hasRibbonGlass: true,
  });
  material.colorNode = Fn(() => {
    const { wallOut, glassOut } = evalFarRibbonFacadeLayers();
    const emitRgb = evalFarFacadeWindowGlow(animeUniforms.uGlowFactor.mul(0.68));
    return shadeDualMode(wallOut, emitRgb, glassOut);
  })();

  appendMaterialCacheKey(material, 'far-unlit-facade:v4-ribbon');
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
  const shadeDualMode = buildDualModeAnalyticalShadeFn(animeUniforms, {
    isWetGround,
    isLuminous,
    hasRibbonGlass: false,
  });
  const dummyGlass = vec4(0.0, 0.0, 0.0, 1.0);

  material.colorNode = Fn(() => {
    const albedo = useVertexColor
      ? attribute('color', 'vec3').mul(materialColor)
      : materialColor;
    const emitRgb = emColVec
      ? vec3(emColVec.r, emColVec.g, emColVec.b).mul(animeUniforms.uGlowFactor.mul(float(emissivePeak)))
      : vec3(0.0);
    return shadeDualMode(albedo, emitRgb, dummyGlass);
  })();

  const keyTag = `${useVertexColor ? 1 : 0}|${isWetGround ? 1 : 0}|${emissivePeak}`;
  appendMaterialCacheKey(material, `far-unlit-surf:v4:${keyTag}`);
  material.needsUpdate = true;
  return material;
}
