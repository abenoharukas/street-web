// Three.js r188 GPU-Driven Meshlet Rendering Pipeline Integration for street-web
//
// Combines:
//   1. `MeshletDrawingPipeline` with `dag: true` (64-triangle cluster hierarchy DAG via
//      `MeshletGeometryUtils.createMeshlets(..., { hierarchy: true })` for solid architectural
//      blocks, hero skyscrapers, trains & vehicles, plus automatic whole-mesh LOD chains for
//      open botanical foliage), 2-phase Reversed-Z HZB GPU occlusion culling, normal-cone
//      backface culling, and screen-door dithered `lodTransition` crossfades.
//   2. WebGPU adapter `requiredLimits` negotiation (`maxStorageBufferBindingSize`, `maxBufferSize`)
//      so town-scale cluster pools & culling work queues never hit WebGPU's 128 MB default limit.
//   3. `ImpostorAtlas` multi-angle (12-azimuth x 3-elevation) albedo+normal MRT atlases for
//      instanced town vehicles, using a dual-mode (`Cel-Anime` + `PBR`) material so distant
//      impostors respond dynamically to 24-hour sun/night lighting, shadows, and aerial haze.
import * as THREE from 'three/webgpu';
import {
  attribute,
  materialColor,
  normalize,
  transformNormalToView,
  vec4,
} from 'three/tsl';
import { MeshletDrawingPipeline } from 'three/addons/pipelines/MeshletDrawingPipeline.js';
import {
  MESHLET_SIZE,
  createMeshlets,
  ready as meshletReady,
} from 'three/addons/utils/MeshletGeometryUtils.js';
import { ImpostorAtlas } from 'three/addons/utils/ImpostorAtlas.js';

const DEFAULT_WEBGPU_MAX_STORAGE_BINDING = 134217728; // 128 MiB
const DEFAULT_WEBGPU_MAX_BUFFER_SIZE = 268435456;     // 256 MiB

export { MESHLET_SIZE, createMeshlets, meshletReady };

/**
 * Probes the active WebGPU adapter before `new THREE.WebGPURenderer(...)` so the device is
 * requested with the adapter's full `maxStorageBufferBindingSize` and `maxBufferSize`.
 */
export async function probeWebGPUMeshletLimits({ powerPreference = 'high-performance' } = {}) {
  const requiredLimits = {};
  let adapterLimits = null;

  if (typeof navigator === 'undefined' || !navigator.gpu?.requestAdapter) {
    return { requiredLimits, adapterLimits };
  }

  try {
    let adapter = await navigator.gpu.requestAdapter({
      powerPreference,
      featureLevel: 'compatibility',
    });
    if (!adapter) {
      adapter = await navigator.gpu.requestAdapter({ powerPreference });
    }
    if (adapter?.limits) {
      const maxStorage = adapter.limits.maxStorageBufferBindingSize ?? 0;
      const maxBuffer = adapter.limits.maxBufferSize ?? 0;
      adapterLimits = {
        maxStorageBufferBindingSize: maxStorage,
        maxBufferSize: maxBuffer,
      };
      if (maxStorage > DEFAULT_WEBGPU_MAX_STORAGE_BINDING) {
        requiredLimits.maxStorageBufferBindingSize = maxStorage;
      }
      if (maxBuffer > DEFAULT_WEBGPU_MAX_BUFFER_SIZE) {
        requiredLimits.maxBufferSize = maxBuffer;
      }
    }
  } catch {
    // Gracefully fall back to default limits / WebGL 2 fallback
  }

  return { requiredLimits, adapterLimits };
}

export function isMeshletParamEnabled(params, defaultEnabled = true) {
  if (!params || !params.has('meshlets')) return defaultEnabled;
  const raw = (params.get('meshlets') ?? '').trim().toLowerCase();
  if (raw === '0' || raw === 'false' || raw === 'off' || raw === 'no') return false;
  return raw === '' || raw === '1' || raw === 'true' || raw === 'on' || raw === 'yes' || raw === 'debug';
}

export function syncMeshletUrlParam(enabled, defaultEnabled = true) {
  try {
    const url = new URL(window.location.href);
    if (enabled === defaultEnabled) {
      if (url.searchParams.get('meshlets') !== 'debug') {
        url.searchParams.delete('meshlets');
      }
    } else {
      url.searchParams.set('meshlets', enabled ? '1' : '0');
    }
    const nextUrl = `${url.pathname}${url.search}${url.hash}`;
    const currUrl = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    if (nextUrl !== currUrl) {
      window.history.replaceState(window.history.state, '', nextUrl);
    }
  } catch {
    // Ignore restricted history contexts
  }
}

/**
 * Converts classic `vertexColors: true` opaque materials (rejected by `MeshletDrawingPipeline`)
 * to pulled-vertex TSL `attribute('color', ...)` nodes when all referencing meshes carry `color`.
 */
export function ensureMeshletCompatibleMaterials(root) {
  if (!root || typeof root.traverse !== 'function') return 0;

  const candidates = new Map();
  const blocked = new Set();

  const inspectPair = (geom, mat) => {
    if (!mat || !geom || mat.isNodeMaterial === true) return;
    if (mat.vertexColors !== true) return;
    if (mat.transparent === true || (mat.transmission ?? 0) > 0) return;
    const colorAttr = geom.attributes?.color;
    if (!colorAttr || (colorAttr.itemSize !== 3 && colorAttr.itemSize !== 4)) {
      blocked.add(mat);
      return;
    }
    const prevSize = candidates.get(mat);
    if (prevSize !== undefined && prevSize !== colorAttr.itemSize) {
      blocked.add(mat);
      return;
    }
    candidates.set(mat, colorAttr.itemSize);
  };

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry || !obj.material) return;
    if (Array.isArray(obj.material)) {
      for (let i = 0; i < obj.material.length; i++) {
        inspectPair(obj.geometry, obj.material[i]);
      }
    } else {
      inspectPair(obj.geometry, obj.material);
    }
  });

  let converted = 0;
  for (const [mat, itemSize] of candidates.entries()) {
    if (blocked.has(mat) || mat.userData?.meshletVertexColorConverted) continue;
    mat.userData = mat.userData || {};
    mat.userData.meshletVertexColorConverted = true;
    mat.vertexColors = false;
    const vColRgb = itemSize === 4
      ? attribute('color', 'vec4').rgb
      : attribute('color', 'vec3');
    const baseCol = mat.colorNode ? vec4(mat.colorNode) : materialColor;
    mat.colorNode = vec4(vColRgb.mul(baseCol.rgb), baseCol.a);
    const prevKey = Object.prototype.hasOwnProperty.call(mat, 'customProgramCacheKey')
      ? mat.customProgramCacheKey
      : null;
    mat.customProgramCacheKey = function customProgramCacheKey() {
      const base = prevKey
        ? prevKey.call(this)
        : (Object.getPrototypeOf(this)?.customProgramCacheKey?.call(this) ?? '');
      return `${base}|meshlet-vcol:${itemSize}`;
    };
    mat.needsUpdate = true;
    converted += 1;
  }

  return converted;
}

function buildDualModeImpostorMaterial(atlas, label, animeStyle = null) {
  const mat = new THREE.MeshStandardMaterial({
    name: `kei_car_impostor_${label}`,
    color: 0xffffff,
    roughness: 0.68,
    metalness: 0.08,
    alphaTest: atlas.alphaTest,
    alphaToCoverage: false,
    side: THREE.DoubleSide,
  });
  mat.userData = {
    animeImpostor: true,
  };
  mat.colorNode = atlas.sample('albedo');
  mat.normalNode = transformNormalToView(
    normalize(atlas.sample('normal').xyz.mul(2.0).sub(1.0)),
  );
  if (animeStyle?.registerMaterial) {
    animeStyle.registerMaterial(mat);
  } else if (animeStyle?.registerObject) {
    animeStyle.registerObject(new THREE.Mesh(new THREE.BufferGeometry(), mat));
  }
  return mat;
}

export function createStreetMeshletSystem({
  renderer,
  scene,
  camera,
  animeStyle = null,
  urlParams = new URLSearchParams(),
  onChange = null,
} = {}) {
  const supported = Boolean(renderer?.backend?.isWebGPUBackend);
  const standardPipeline = renderer.drawingPipeline;

  const initialDebug =
    urlParams.get('meshletDebug') === '1' ||
    (urlParams.get('meshlets') ?? '').trim().toLowerCase() === 'debug';
  const useDag = urlParams.get('dag') === '1';
  const lodThreshold = Math.max(0.25, Number(urlParams.get('lodThreshold')) || 1.0);
  const lodTransition = urlParams.has('lodTransition')
    ? Math.max(0, Math.min(1, Number(urlParams.get('lodTransition')) || 0))
    : 0.25;

  const meshletPipeline = supported
    ? new MeshletDrawingPipeline({
        dag: useDag,
        lodThreshold,
        lodTransition,
        transitionScreenRadius: 28,
        shadowLodThreshold: 1.5,
        minScreenRadius: 1.25,
        coarseScreenRadius: 10,
        impostorTransition: 0.25,
        occlusionCulling: true,
        depthPrepass: false,
        debug: initialDebug,
      })
    : null;

  if (meshletPipeline) {
    meshletPipeline.renderer = renderer;
  }

  const defaultEnabled = supported;
  let enabled = false;
  const impostorAtlases = new Map();
  const trackedControllers = new Set();

  function syncControllers() {
    for (const ctrl of trackedControllers) {
      ctrl?.setGpuDrivenMode?.(enabled);
    }
  }

  function setEnabled(next, { syncUrl = false } = {}) {
    const target = supported && Boolean(next);
    const changed = target !== enabled;
    enabled = target;
    renderer.drawingPipeline = enabled && meshletPipeline ? meshletPipeline : standardPipeline;
    syncControllers();
    if (syncUrl && supported) {
      syncMeshletUrlParam(enabled, defaultEnabled);
    }
    if (changed && typeof onChange === 'function') {
      onChange(enabled);
    }
    return enabled;
  }

  function setDebug(next) {
    if (!meshletPipeline) return false;
    meshletPipeline.debug = Boolean(next);
    return meshletPipeline.debug;
  }

  function setOptions(opts = {}) {
    if (!meshletPipeline || !opts || typeof opts !== 'object') return getStats();
    if (typeof opts.lodThreshold === 'number' && Number.isFinite(opts.lodThreshold)) {
      meshletPipeline.lodThreshold = Math.max(0.1, opts.lodThreshold);
    }
    if (typeof opts.lodTransition === 'number' && Number.isFinite(opts.lodTransition)) {
      meshletPipeline.lodTransition = Math.max(0, Math.min(1, opts.lodTransition));
    }
    if (typeof opts.shadowLodThreshold === 'number' && Number.isFinite(opts.shadowLodThreshold)) {
      meshletPipeline.shadowLodThreshold = Math.max(0.25, opts.shadowLodThreshold);
    }
    if (typeof opts.minScreenRadius === 'number' && Number.isFinite(opts.minScreenRadius)) {
      meshletPipeline.minScreenRadius = Math.max(0, opts.minScreenRadius);
    }
    if (typeof opts.coarseScreenRadius === 'number' && Number.isFinite(opts.coarseScreenRadius)) {
      meshletPipeline.coarseScreenRadius = Math.max(0, opts.coarseScreenRadius);
    }
    if (typeof opts.impostorTransition === 'number' && Number.isFinite(opts.impostorTransition)) {
      meshletPipeline.impostorTransition = Math.max(0, Math.min(1, opts.impostorTransition));
    }
    if (typeof opts.occlusionCulling === 'boolean') {
      meshletPipeline.occlusionCulling = opts.occlusionCulling;
    }
    if (typeof opts.depthPrepass === 'boolean') {
      meshletPipeline.depthPrepass = opts.depthPrepass;
    }
    if (typeof opts.debug === 'boolean') {
      meshletPipeline.debug = opts.debug;
    }
    return getStats();
  }

  function registerVehicleImpostors(parkedCarsController) {
    if (!parkedCarsController) return;
    trackedControllers.add(parkedCarsController);
    parkedCarsController.setGpuDrivenMode?.(enabled);

    if (!meshletPipeline) return;

    const attachTargets = (ctrl) => {
      const targets = ctrl?.impostorTargets;
      if (!Array.isArray(targets) || !targets.length) return;
      for (const item of targets) {
        const { modelKey, inst, protoMesh } = item;
        if (!inst || !protoMesh) continue;
        ensureMeshletCompatibleMaterials(protoMesh);
        let atlas = impostorAtlases.get(modelKey);
        if (!atlas) {
          atlas = new ImpostorAtlas(protoMesh);
          atlas.azimuths = 12;
          atlas.elevations = 3;
          atlas.maxElevation = 0.85;
          atlas.tileWidth = 128;
          atlas.samples = 4;
          atlas.screenRadius = 16;
          atlas.shadowScreenRadius = 10;
          atlas.alphaTest = 0.5;
          atlas.material = buildDualModeImpostorMaterial(atlas, modelKey, animeStyle);
          impostorAtlases.set(modelKey, atlas);
        }
        meshletPipeline.setImpostor(inst, atlas);
      }
      ctrl.setGpuDrivenMode?.(enabled);
    };

    if (parkedCarsController.ready) {
      attachTargets(parkedCarsController);
    } else if (typeof parkedCarsController.onReady === 'function') {
      parkedCarsController.onReady(attachTargets);
    }
  }

  function clearTrackedControllers() {
    trackedControllers.clear();
  }

  function hasPendingWork() {
    if (!enabled || !meshletPipeline) return false;
    if (!meshletPipeline._ready) return true;
    if (meshletPipeline._pendingImpostors?.size > 0) return true;
    if (meshletPipeline._waitingGeometry === meshletPipeline._gpuProjectionId) return true;
    if (meshletPipeline._records) {
      for (const ref of meshletPipeline._records) {
        const rec = ref.deref?.();
        if (rec && (rec.needsResize || rec.readback !== null)) return true;
      }
    }
    return false;
  }

  function stepWarmup(budgetMs = 6.0, targetScene = scene, targetCamera = camera) {
    if (!enabled || !meshletPipeline || !meshletPipeline._ready || !targetScene) return 0;
    const t0 = performance.now();
    let prepared = 0;
    const visit = (obj) => {
      if (!obj || obj.visible === false) return false;
      if (obj.isMesh && obj.geometry && obj.material && (!targetCamera || obj.layers.test(targetCamera.layers))) {
        if (Array.isArray(obj.material)) {
          for (const grp of obj.geometry.groups) {
            const m = obj.material[grp.materialIndex];
            if (m && meshletPipeline._isSupportedMaterial(m) && !meshletPipeline._hasClusters(obj.geometry, grp)) {
              meshletPipeline._getClusters(obj.geometry, grp, true);
              prepared += 1;
              if (performance.now() - t0 >= budgetMs) return true;
            }
          }
        } else if (meshletPipeline._isSupportedMaterial(obj.material) && !meshletPipeline._hasClusters(obj.geometry, null)) {
          meshletPipeline._getClusters(obj.geometry, null, true);
          prepared += 1;
          if (performance.now() - t0 >= budgetMs) return true;
        }
      }
      const children = obj.children;
      for (let i = 0; i < children.length; i++) {
        if (visit(children[i])) return true;
      }
      return false;
    };
    visit(targetScene);
    return prepared;
  }

  async function prepareSceneAsync(targetScene = scene, targetCamera = camera) {
    if (!meshletPipeline) return getStats();
    await meshletReady;
    meshletPipeline._ready = true;
    targetScene.updateMatrixWorld(true);
    while (stepWarmup(24.0, targetScene, targetCamera) > 0) {
      await new Promise((r) => setTimeout(r, 0));
    }
    return getStats();
  }

  function getStats() {
    const info = meshletPipeline?.info;
    const maxBindingBytes = meshletPipeline?._getMaxBindingSize?.() ?? 0;
    return {
      supported,
      enabled,
      ready: Boolean(meshletPipeline?._ready),
      dag: Boolean(meshletPipeline?.dag),
      debug: Boolean(meshletPipeline?.debug),
      occlusionCulling: Boolean(meshletPipeline?.occlusionCulling),
      lodThreshold: meshletPipeline?.lodThreshold ?? 0,
      lodTransition: meshletPipeline?.lodTransition ?? 0,
      clusters: enabled ? (info?.clusters ?? 0) : 0,
      triangles: enabled ? (info?.triangles ?? 0) : 0,
      transitionClusters: enabled ? (info?.transitionClusters ?? 0) : 0,
      impostors: enabled ? (info?.impostors ?? 0) : 0,
      lodBias: enabled ? (info?.lodBias ?? 1) : 1,
      maxInstances: meshletPipeline?.maxInstances ?? 0,
      maxBindingSizeMB: Math.round(maxBindingBytes / (1024 * 1024)),
      pooledGeometries: meshletPipeline?._geometryPool?.geometries?.size ?? 0,
      impostorAtlases: impostorAtlases.size,
      activePipeline: enabled ? 'MeshletDrawingPipeline' : 'StandardDrawingPipeline',
      renderCalls: renderer?.info?.render?.calls ?? 0,
    };
  }

  function formatCompactHud() {
    if (!supported) return 'WebGL2';
    if (!enabled) return 'OFF';
    const s = getStats();
    if (!s.ready) return 'WARMING';
    const kClusters = s.clusters >= 1000
      ? `${(s.clusters / 1000).toFixed(1)}k`
      : `${s.clusters}`;
    return s.impostors > 0
      ? `${kClusters} cl · ${s.impostors} imp`
      : `${kClusters} cl`;
  }

  function dispose() {
    setEnabled(false);
    for (const atlas of impostorAtlases.values()) {
      atlas.dispose();
    }
    impostorAtlases.clear();
    trackedControllers.clear();
    meshletPipeline?.dispose();
  }

  // Apply initial state from URL params (enabled by default on WebGPU)
  setEnabled(isMeshletParamEnabled(urlParams, defaultEnabled), { syncUrl: false });

  return {
    supported,
    pipeline: meshletPipeline,
    standardPipeline,
    isEnabled: () => enabled,
    setEnabled,
    isDebug: () => Boolean(meshletPipeline?.debug),
    setDebug,
    setOptions,
    ensureCompatibleMaterials: ensureMeshletCompatibleMaterials,
    registerVehicleImpostors,
    clearTrackedControllers,
    hasPendingWork,
    stepWarmup,
    prepareSceneAsync,
    getStats,
    formatCompactHud,
    dispose,
  };
}
