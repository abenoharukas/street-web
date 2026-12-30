import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { loadCleanVehicles } from './share/japanese-buildings.js';
import { createClosedLoopTrafficSim } from './share/town-sim.js';

let _radialGlowTex = null;
let _beamGradTex = null;

function getRadialGlowTexture() {
  if (_radialGlowTex) return _radialGlowTex;
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const cx = size * 0.5;
  const grad = ctx.createRadialGradient(cx, cx, 0, cx, cx, cx);
  grad.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)');
  grad.addColorStop(0.16, 'rgba(255, 248, 232, 0.82)');
  grad.addColorStop(0.42, 'rgba(255, 230, 195, 0.30)');
  grad.addColorStop(0.74, 'rgba(255, 210, 170, 0.07)');
  grad.addColorStop(1.0, 'rgba(255, 200, 160, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  _radialGlowTex = tex;
  return tex;
}

function getBeamGradientTexture() {
  if (_beamGradTex) return _beamGradTex;
  const w = 64;
  const h = 128;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    // v = 0 at lamp origin, v = 1 at far beam tip
    const v = y / (h - 1);
    const lenFade = Math.pow(1.0 - v, 1.85) * Math.min(1.0, v * 9.0 + 0.25);
    const halfSpread = 0.16 + v * 0.34;
    for (let x = 0; x < w; x++) {
      const u = (x / (w - 1)) - 0.5;
      const lat = Math.max(0, 1.0 - Math.abs(u) / halfSpread);
      const a = Math.pow(lat, 1.55) * lenFade;
      const idx = (y * w + x) * 4;
      img.data[idx] = 255;
      img.data[idx + 1] = 246;
      img.data[idx + 2] = 224;
      img.data[idx + 3] = Math.round(Math.min(1, a) * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  _beamGradTex = tex;
  return tex;
}

function classifyVehicleLampRole(matName, partName) {
  const m = (matName || '').toLowerCase().trim();
  const p = (partName || '').toLowerCase();
  if (m === 'headlamp' || m === 'headlamp_lens' || (p.includes('headlamp') && !p.includes('body') && !p.includes('trim'))) {
    return 'headlamp';
  }
  if (m === 'taillamp' || m === 'red glass' || m === 'dark red glass' || m === 'backlight') {
    return 'taillamp';
  }
  if (m === 'amber' || m === 'orange glass') {
    return 'amber';
  }
  if (m === 'body' || m === 'car paint' || m === 'lowercladding') {
    return 'body';
  }
  return null;
}

function sampleSplitLampCenters(parts, roleMatcher, fallbackY, fallbackZ, fallbackHalfX = 0.62) {
  let lSumX = 0; let lSumY = 0; let lSumZ = 0; let lCount = 0;
  let rSumX = 0; let rSumY = 0; let rSumZ = 0; let rCount = 0;

  for (const part of parts) {
    if (!roleMatcher(part)) continue;
    const pos = part.geo?.attributes?.position;
    if (!pos) continue;
    const step = Math.max(1, Math.floor(pos.count / 240));
    for (let i = 0; i < pos.count; i += step) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      if (x < -0.05) {
        lSumX += x; lSumY += y; lSumZ += z; lCount++;
      } else if (x > 0.05) {
        rSumX += x; rSumY += y; rSumZ += z; rCount++;
      }
    }
  }

  const left = lCount > 0
    ? new THREE.Vector3(lSumX / lCount, lSumY / lCount, lSumZ / lCount)
    : new THREE.Vector3(-fallbackHalfX, fallbackY, fallbackZ);
  const right = rCount > 0
    ? new THREE.Vector3(rSumX / rCount, rSumY / rCount, rSumZ / rCount)
    : new THREE.Vector3(fallbackHalfX, fallbackY, fallbackZ);
  return { left, right };
}

function prepareVehicleTemplate(proto, modelKey, sharedLampMats) {
  const fullBox = new THREE.Box3();
  const preparedParts = [];
  const bodyMatMap = new Map();

  for (const part of proto.parts ?? []) {
    if (!part.geo || !part.mat) continue;
    if (!part.geo.boundingBox) part.geo.computeBoundingBox();
    if (part.geo.boundingBox) fullBox.union(part.geo.boundingBox);

    const role = classifyVehicleLampRole(part.mat.name, part.name);
    let mat = part.mat;
    if (role === 'headlamp') {
      mat = sharedLampMats.headlamp;
    } else if (role === 'taillamp') {
      mat = sharedLampMats.taillamp;
    } else if (role === 'amber') {
      mat = sharedLampMats.amber;
    } else if (role === 'body') {
      let bodyClone = bodyMatMap.get(part.mat);
      if (!bodyClone) {
        bodyClone = part.mat.clone();
        bodyClone.name = `car_body_${modelKey}_${part.mat.name || 'paint'}`;
        bodyMatMap.set(part.mat, bodyClone);
      }
      mat = bodyClone;
    }
    preparedParts.push({
      name: part.name,
      geo: part.geo,
      mat,
      role,
    });
  }

  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  fullBox.getSize(size);
  fullBox.getCenter(center);
  const halfX = Math.max(0.48, size.x * 0.34);

  const head = sampleSplitLampCenters(
    preparedParts,
    (p) => p.role === 'headlamp',
    0.66,
    fullBox.max.z - 0.12,
    halfX,
  );
  const tail = sampleSplitLampCenters(
    preparedParts,
    (p) => p.role === 'taillamp',
    0.72,
    fullBox.min.z + 0.12,
    halfX,
  );

  const headMidZ = (head.left.z + head.right.z) * 0.5;
  const tailMidZ = (tail.left.z + tail.right.z) * 0.5;
  const frontSign = Math.sign(headMidZ - tailMidZ) || 1;
  const frontBumperZ = frontSign > 0 ? fullBox.max.z : fullBox.min.z;
  const rearBumperZ = frontSign > 0 ? fullBox.min.z : fullBox.max.z;

  const partBuckets = new Map();
  for (const part of preparedParts) {
    const isBody = part.role === 'body' || /body/i.test(part.name);
    const isGlass = /glass|lens/i.test(part.name) || part.role === 'headlamp' || part.role === 'taillamp';
    const cast = isBody;
    const recv = !isGlass;
    const key = `${part.mat.uuid}|${cast ? 1 : 0}|${recv ? 1 : 0}`;
    let b = partBuckets.get(key);
    if (!b) {
      b = { mat: part.mat, castShadow: cast, receiveShadow: recv, isBody, geos: [] };
      partBuckets.set(key, b);
    } else if (isBody) {
      b.isBody = true;
    }
    b.geos.push(part.geo);
  }

  const mergedParts = [];
  const mergedGeosToDispose = [];
  const normalizeCarGeo = (src, includeColor = false) => {
    const g = new THREE.BufferGeometry();
    const pos = src.attributes.position;
    g.setAttribute('position', pos.clone());
    if (src.attributes.normal) g.setAttribute('normal', src.attributes.normal.clone());
    else g.computeVertexNormals();
    if (src.attributes.uv) g.setAttribute('uv', src.attributes.uv.clone());
    else g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(pos.count * 2), 2));
    if (includeColor) {
      const srcCol = src.attributes.color;
      if (srcCol && srcCol.itemSize === 3) {
        g.setAttribute('color', srcCol.clone());
      } else if (srcCol && srcCol.itemSize === 4) {
        const rgb = new Float32Array(pos.count * 3);
        for (let i = 0; i < pos.count; i++) {
          rgb[i * 3] = srcCol.getX(i);
          rgb[i * 3 + 1] = srcCol.getY(i);
          rgb[i * 3 + 2] = srcCol.getZ(i);
        }
        g.setAttribute('color', new THREE.BufferAttribute(rgb, 3));
      } else {
        g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(pos.count * 3).fill(1.0), 3));
      }
    }
    if (src.index) {
      g.setIndex(new THREE.BufferAttribute(new Uint32Array(src.index.array), 1));
    } else {
      const idxArr = new Uint32Array(pos.count);
      for (let i = 0; i < pos.count; i++) idxArr[i] = i;
      g.setIndex(new THREE.BufferAttribute(idxArr, 1));
    }
    return g;
  };

  for (const b of partBuckets.values()) {
    if (b.geos.length === 1) {
      mergedParts.push({
        geo: b.geos[0],
        mat: b.mat,
        castShadow: b.castShadow,
        receiveShadow: b.receiveShadow,
        isBody: b.isBody,
      });
      continue;
    }
    const wantColor = Boolean(b.mat?.vertexColors || b.mat?.userData?.meshletVertexColorConverted || b.geos.some((g) => Boolean(g.attributes?.color)));
    const normList = b.geos.map((g) => normalizeCarGeo(g, wantColor));
    const merged = mergeGeometries(normList, false);
    normList.forEach((g) => g.dispose());
    if (merged) {
      merged.computeBoundingSphere();
      mergedGeosToDispose.push(merged);
      mergedParts.push({
        geo: merged,
        mat: b.mat,
        castShadow: b.castShadow,
        receiveShadow: b.receiveShadow,
        isBody: b.isBody,
      });
    } else {
      for (const g of b.geos) {
        mergedParts.push({
          geo: g,
          mat: b.mat,
          castShadow: b.castShadow,
          receiveShadow: b.receiveShadow,
          isBody: b.isBody,
        });
      }
    }
  }

  return {
    parts: mergedParts,
    head,
    tail,
    frontSign,
    frontBumperZ,
    rearBumperZ,
    width: Math.max(1.5, size.x),
    dispose() {
      for (const m of bodyMatMap.values()) m.dispose();
      for (const g of mergedGeosToDispose) g.dispose();
    },
  };
}

function buildCleanCarMesh(template, modelKey, fxGeos, fxMats) {
  const group = new THREE.Group();
  group.name = `road_car_${modelKey}`;

  let bodyMesh = null;
  for (const part of template.parts) {
    const mesh = new THREE.Mesh(part.geo, part.mat);
    mesh.castShadow = Boolean(part.castShadow);
    mesh.receiveShadow = Boolean(part.receiveShadow);
    if (part.isBody && !bodyMesh) bodyMesh = mesh;
    group.add(mesh);
  }

  // Dedicated anime optical bloom & wet-road light projection rig
  const lightsGroup = new THREE.Group();
  lightsGroup.name = `car_lights_fx_${modelKey}`;
  lightsGroup.userData.skipAnimeGBuf = true;
  const fs = template.frontSign;

  // 1. Subtle pinpoint lens glints directly on the 3D headlamp housings (no floating ground planes)
  for (const hp of [template.head.left, template.head.right]) {
    const core = new THREE.Mesh(fxGeos.headCore, fxMats.headFlare);
    core.position.set(hp.x, hp.y, hp.z + fs * 0.035);
    if (fs < 0) core.rotation.y = Math.PI;
    core.renderOrder = 14;
    lightsGroup.add(core);
  }

  // 2. Subtle pinpoint ruby lens glints directly on the 3D taillamp housings
  for (const tp of [template.tail.left, template.tail.right]) {
    const core = new THREE.Mesh(fxGeos.tailCore, fxMats.tailFlare);
    core.position.set(tp.x, tp.y, tp.z - fs * 0.035);
    if (fs > 0) core.rotation.y = Math.PI;
    core.renderOrder = 14;
    lightsGroup.add(core);
  }

  group.add(lightsGroup);
  group.userData.bodyMesh = bodyMesh;
  group.userData.lightsGroup = lightsGroup;
  return group;
}

export async function createRoadTraffic({ mats, spec }) {
  const group = new THREE.Group();
  group.name = 'road_traffic';

  const empty = {
    group,
    update() {},
    dispose() {},
    get hasCars() { return false; },
    get hasVisibleCars() { return false; },
  };

  if (!mats || !spec?.roads?.roadCars || spec.baseMode === 'terrain_only') {
    return empty;
  }

  const vehiclesProto = await loadCleanVehicles();
  if (!vehiclesProto || (!vehiclesProto.r32 && !vehiclesProto.fc3s && !vehiclesProto.century)) {
    return empty;
  }

  const palette = mats.carPalette ?? [];
  if (!palette.length) return empty;

  const sharedLampMats = {
    headlamp: new THREE.MeshStandardMaterial({
      name: 'car_headlamp_on',
      color: new THREE.Color('#fff9ed'),
      emissive: new THREE.Color('#ffe7b3'),
      emissiveIntensity: 8.5,
      roughness: 0.12,
      metalness: 0.05,
    }),
    taillamp: new THREE.MeshStandardMaterial({
      name: 'car_taillamp_on',
      color: new THREE.Color('#ff2230'),
      emissive: new THREE.Color('#ff1424'),
      emissiveIntensity: 7.8,
      roughness: 0.16,
      metalness: 0.05,
    }),
    amber: new THREE.MeshStandardMaterial({
      name: 'car_amber_on',
      color: new THREE.Color('#ff9d2e'),
      emissive: new THREE.Color('#ff7e12'),
      emissiveIntensity: 3.8,
      roughness: 0.20,
      metalness: 0.05,
    }),
  };

  const glowTex = getRadialGlowTexture();
  const beamTex = getBeamGradientTexture();

  const fxMats = {
    headFlare: new THREE.MeshBasicMaterial({
      name: 'car_headlight_halo',
      map: glowTex,
      color: new THREE.Color(1.05, 0.92, 0.68),
      transparent: true,
      opacity: 0.22,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    }),
    tailFlare: new THREE.MeshBasicMaterial({
      name: 'car_taillight_halo',
      map: glowTex,
      color: new THREE.Color(1.10, 0.10, 0.14),
      transparent: true,
      opacity: 0.24,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    }),
  };

  const fxGeos = {
    headCore: new THREE.PlaneGeometry(0.16, 0.10),
    tailCore: new THREE.PlaneGeometry(0.15, 0.09),
  };

  const templates = {};
  const availableModels = [];
  for (const key of ['r32', 'fc3s', 'century']) {
    if (vehiclesProto[key]?.parts?.length) {
      templates[key] = prepareVehicleTemplate(vehiclesProto[key], key, sharedLampMats);
      availableModels.push(key);
    }
  }
  if (!availableModels.length) return empty;

  const sim = createClosedLoopTrafficSim({
    seed: spec.seed ?? 1337,
    availableModels,
  });

  const cars = [];
  for (const simCar of sim.cars) {
    const template = templates[simCar.modelKey];
    if (!template) continue;

    const meshGroup = buildCleanCarMesh(template, simCar.modelKey, fxGeos, fxMats);
    group.add(meshGroup);
    meshGroup.position.set(simCar.x, simCar.y, simCar.z);
    meshGroup.rotation.set(simCar.pitch, simCar.yaw, simCar.roll, 'YXZ');
    cars.push({ simCar, meshGroup });
  }

  let visibleCarCount = cars.length;
  const _projMat = new THREE.Matrix4();
  const _frustum = new THREE.Frustum();
  const _sphere = new THREE.Sphere(new THREE.Vector3(), 4.8);
  const MAX_VIS_SQ = 195 * 195;
  const SHADOW_SQ = 85 * 85;
  const LIGHT_FX_SQ = 165 * 165;

  return {
    group,
    get hasCars() {
      return cars.length > 0;
    },
    get hasVisibleCars() {
      return visibleCarCount > 0;
    },
    update(dt, camera = null, glowFactor = 0.0, wetness = 0.0) {
      if (!cars.length) return;
      sim.step(dt);

      // Drive crisp, non-overexposing vehicle lamp intensity + tiny pinpoint glints
      const lampGate = Math.max(glowFactor, wetness * 0.45);
      const showFx = lampGate > 0.05;
      sharedLampMats.headlamp.emissiveIntensity = THREE.MathUtils.lerp(0.35, 4.2, lampGate);
      sharedLampMats.taillamp.emissiveIntensity = THREE.MathUtils.lerp(0.35, 3.8, lampGate);
      sharedLampMats.amber.emissiveIntensity = THREE.MathUtils.lerp(0.20, 2.0, lampGate);

      if (showFx) {
        fxMats.headFlare.opacity = THREE.MathUtils.clamp(lampGate * 0.22, 0, 0.24);
        fxMats.tailFlare.opacity = THREE.MathUtils.clamp(lampGate * 0.24, 0, 0.26);
      }

      const headStretch = 1.0 + wetness * 0.75;
      const tailStretch = 1.0 + wetness * 1.25;

      let hasFrustum = false;
      let cx = 0;
      let cy = 0;
      let cz = 0;
      if (camera) {
        cx = camera.position.x;
        cy = camera.position.y;
        cz = camera.position.z;
        _projMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        _frustum.setFromProjectionMatrix(_projMat);
        hasFrustum = true;
      }
      let vis = 0;
      for (const car of cars) {
        const { simCar, meshGroup } = car;
        let dSq = 0;
        if (hasFrustum) {
          const dx = simCar.x - cx;
          const dy = simCar.y - cy;
          const dz = simCar.z - cz;
          dSq = dx * dx + dy * dy + dz * dz;
          if (dSq > MAX_VIS_SQ) {
            meshGroup.visible = false;
            continue;
          }
          _sphere.center.set(simCar.x, simCar.y + 0.85, simCar.z);
          if (!_frustum.intersectsSphere(_sphere)) {
            meshGroup.visible = false;
            continue;
          }
          if (meshGroup.userData.bodyMesh) {
            meshGroup.userData.bodyMesh.castShadow = dSq <= SHADOW_SQ;
          }
          meshGroup.userData.skipAnimeGBuf = dSq > 105 * 105;
        }
        meshGroup.visible = true;
        meshGroup.position.set(simCar.x, simCar.y, simCar.z);
        meshGroup.rotation.set(simCar.pitch, simCar.yaw, simCar.roll, 'YXZ');

        const lightsGroup = meshGroup.userData.lightsGroup;
        if (lightsGroup) {
          lightsGroup.visible = showFx && (!hasFrustum || dSq <= LIGHT_FX_SQ);
        }
        vis++;
      }
      visibleCarCount = vis;
    },
    dispose() {
      for (const car of cars) {
        group.remove(car.meshGroup);
      }
      cars.length = 0;
      for (const t of Object.values(templates)) t.dispose();
      for (const m of Object.values(sharedLampMats)) m.dispose();
      for (const m of Object.values(fxMats)) m.dispose();
      for (const g of Object.values(fxGeos)) g.dispose();
    },
  };
}
