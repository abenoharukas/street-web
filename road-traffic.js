import * as THREE from 'three/webgpu';
import { loadCleanVehicles } from './share/japanese-buildings.js';
import { createClosedLoopTrafficSim } from './share/town-sim.js';

function buildCleanCarMesh(proto, modelKey, bodyMat, mats) {
  const group = new THREE.Group();
  group.name = `road_car_${modelKey}`;

  const matOf = (bucket, fallback) => (bucket?.material ?? fallback?.material ?? null);
  const glassMat = matOf(mats.carGlass, mats.shopGlass);
  const clearLensMat = matOf(mats.carClearLens, mats.shopGlass);
  const trimBlackMat = matOf(mats.carTrimBlack, mats.darkMetal);
  const underMat = matOf(mats.carUndercarriage, mats.darkMetal);
  const tireMat = matOf(mats.carTire, mats.darkMetal);
  const wheelWhiteMat = matOf(mats.vendWhite, mats.carWhite);
  const silverMat = matOf(mats.silverMetal, mats.darkMetal);
  const amberMat = matOf(mats.carAmber, mats.tactileYellow);
  const headOnMat = matOf(mats.carHeadlampOn, mats.warmLamp);
  const tailOnMat = matOf(mats.carTaillampOn, mats.accentRed);
  const plateMat = (modelKey === 'r32' || modelKey === 'fc3s' || modelKey === 'century')
    ? matOf(mats.carPlateWhite, mats.vendWhite)
    : matOf(mats.keiPlateYellow, mats.vendWhite);

  const goldMat = matOf(mats.brassGold, mats.silverMetal);

  const addPart = (geo, mat, castShadow = false, receiveShadow = true) => {
    if (!geo || !mat) return null;
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = castShadow;
    mesh.receiveShadow = receiveShadow;
    group.add(mesh);
    return mesh;
  };

  const bodyMesh = addPart(proto.body, bodyMat, true, true);
  if (proto.lowerCladding) addPart(proto.lowerCladding, silverMat, false, true);
  addPart(proto.glass, glassMat, false, false);
  addPart(proto.trimBlack, trimBlackMat, false, true);
  addPart(proto.undercarriage, underMat, false, true);
  addPart(proto.headlamp, headOnMat, false, true);
  addPart(proto.taillamp, tailOnMat, false, true);
  addPart(proto.wheelTire, tireMat, false, true);
  addPart(proto.wheelWhite, wheelWhiteMat, false, true);
  addPart(proto.clearLens, clearLensMat, false, false);
  addPart(proto.silver, silverMat, false, true);
  if (proto.gold) addPart(proto.gold, goldMat, false, true);
  addPart(proto.amber, amberMat, false, true);
  addPart(proto.wheelRim, silverMat, false, true);
  addPart(proto.plateBacking, trimBlackMat, false, true);
  addPart(proto.plateFace, plateMat, false, true);

  group.userData.bodyMesh = bodyMesh;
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
  if (!vehiclesProto || (!vehiclesProto.nbox && !vehiclesProto.r32 && !vehiclesProto.fc3s && !vehiclesProto.century)) {
    return empty;
  }

  const palette = mats.carPalette ?? [];
  if (!palette.length) return empty;

  const availableModels = [];
  if (vehiclesProto.nbox) availableModels.push('nbox');
  if (vehiclesProto.r32) availableModels.push('r32');
  if (vehiclesProto.fc3s) availableModels.push('fc3s');
  if (vehiclesProto.century) availableModels.push('century');
  if (!availableModels.length) return empty;

  const sim = createClosedLoopTrafficSim({
    seed: spec.seed ?? 1337,
    availableModels,
  });

  const cars = [];
  for (const simCar of sim.cars) {
    const proto = vehiclesProto[simCar.modelKey];
    if (!proto) continue;

    const colorIdx = Math.floor(simCar.colorSeed * palette.length);
    const bodyMat = simCar.modelKey === 'century'
      ? (mats.darkMetal?.material ?? palette[colorIdx]?.material ?? palette[0].material)
      : (palette[colorIdx]?.material ?? palette[0].material);
    const meshGroup = buildCleanCarMesh(proto, simCar.modelKey, bodyMat, mats);
    group.add(meshGroup);
    meshGroup.position.set(simCar.x, simCar.y, simCar.z);
    meshGroup.rotation.set(simCar.pitch, simCar.yaw, simCar.roll, 'YXZ');
    cars.push({ simCar, meshGroup });
  }

  let visibleCarCount = cars.length;
  const _projMat = new THREE.Matrix4();
  const _frustum = new THREE.Frustum();
  const _sphere = new THREE.Sphere(new THREE.Vector3(), 3.2);
  const MAX_VIS_SQ = 195 * 195;
  const SHADOW_SQ = 85 * 85;

  return {
    group,
    get hasCars() {
      return cars.length > 0;
    },
    get hasVisibleCars() {
      return visibleCarCount > 0;
    },
    update(dt, camera = null) {
      if (!cars.length) return;
      sim.step(dt);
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
        if (hasFrustum) {
          const dx = simCar.x - cx;
          const dy = simCar.y - cy;
          const dz = simCar.z - cz;
          const dSq = dx * dx + dy * dy + dz * dz;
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
        }
        meshGroup.visible = true;
        meshGroup.position.set(simCar.x, simCar.y, simCar.z);
        meshGroup.rotation.set(simCar.pitch, simCar.yaw, simCar.roll, 'YXZ');
        vis++;
      }
      visibleCarCount = vis;
    },
    dispose() {
      for (const car of cars) {
        group.remove(car.meshGroup);
      }
      cars.length = 0;
    },
  };
}
