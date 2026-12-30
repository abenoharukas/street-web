// Playground: the street from the ThreeRT `the-stack2-day` study, with the
// fixed blender-works hero models standing in it at real scale.
// Also serves as the live interactive 3D viewport inside ComfyUI (`?embed=comfy`),
// receiving declarative `TownSpec` updates via `postMessage` (`bw:applyTownSpec`).
import * as THREE from 'three/webgpu';
import { pass, renderOutput } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { fxaa } from 'three/addons/tsl/display/FXAANode.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { buildStreet, disposeStreet, updateStreetCulling } from './share/street.js';
import { applyDepthLayersToObject } from './share/depth-layer.js';
import { replaceHighriseTreeCrowns } from './share/tree-crowns.js';
import { loadCleanVehicles } from './share/japanese-buildings.js';
import { loadMetroConsists } from './metro-train.js';
import { createRoadTraffic } from './road-traffic.js';
import { tramLines } from './share/pcg-layers.js';
import {
  MODELS,
  PLOTS,
  getActiveTownSpec,
  groundHeightAt,
  promenadeCenterX,
  resolvePlotPosition,
  terrainHeightAt,
} from './models.js';
import {
  DEFAULT_TOWN_SPEC,
  normalizeTownSpec,
  geometrySignature,
  focalMmToVerticalFovDeg,
} from './share/town-spec.js';
import { createWalkController } from './walk.js';
import { createMeshFloorIndex } from './share/walk-surfaces.js';
import { applyInteriorMapping } from './interior-mapping.js';
import {
  applyFarFacadeShader,
  applyFarVertexColorShader,
  applyFarUnlitFacadeShader,
  applyFarUnlitSurfaceShader,
} from './far-city-shader.js';
import {
  createStreetMeshletSystem,
  isMeshletParamEnabled,
  probeWebGPUMeshletLimits,
} from './meshlet-pipeline.js';
import { createCinematicTour } from './cinematic-tour.js';
import {
  createAtmosphereSystem,
  classifyEmissiveMaterial,
  TIME_PRESETS,
  WEATHER_MODES,
  formatHour,
  phaseLabel,
} from './atmosphere.js';
import { createAnimeSharedUniforms, createAnimeStyleSystem } from './anime-style.js';
import {
  prefetchLightVolume,
  disposeEntryLightVolume,
  INDOOR_GI_DEFAULTS,
  getIndoorGiParams,
  setIndoorGiParams,
  resetIndoorGiParams,
} from './light-volume.js';

const urlParams = new URLSearchParams(window.location.search);
function isPhotoParamEnabled(params) {
  if (!params.has('photo')) return false;
  const raw = (params.get('photo') ?? '').trim().toLowerCase();
  return raw === '' || raw === '1' || raw === 'true' || raw === 'on';
}
const initialPhotoMode = isPhotoParamEnabled(urlParams);
const isComfyEmbed = urlParams.get('embed') === 'comfy';
const isComfySource =
  isComfyEmbed ||
  urlParams.get('source') === 'comfy' ||
  window.location.pathname.startsWith('/bw-town/web/');
if (isComfyEmbed) {
  document.body.classList.add('is-comfy-embed');
}
if (initialPhotoMode) {
  document.body.classList.add('is-photo-mode');
}

// Fetch the latest ComfyUI-authored TownSpec once BEFORE building meshes so opening
// the standalone preview tab builds the exact target town in a single pass.
let initialComfySpec = null;
if (isComfySource) {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 300);
    const resp = await fetch('/bw-town/spec/latest', {
      cache: 'no-store',
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (resp.ok) {
      const data = await resp.json();
      if (data && data.spec && typeof data.spec === 'object') {
        initialComfySpec = normalizeTownSpec(data.spec);
      }
    }
  } catch {
    // Fall back to DEFAULT_TOWN_SPEC when served outside ComfyUI
  }
}

const viewer = document.querySelector('#viewer');
const status = document.querySelector('#status');
const devFpsEl = document.querySelector('#dev-fps');
const isDevEnv = Boolean(import.meta.env?.DEV);
if (devFpsEl && isDevEnv) {
  devFpsEl.hidden = false;
}
let fpsFrameCount = 0;
let fpsWindowStart = 0;
let lastActiveFps = 0;
const placedList = document.querySelector('#placed');
const toast = document.querySelector('#toast');
const loadingCard = document.querySelector('#loading');
const loadingTitleEl = document.querySelector('#loading-title');
const loadingMetaEl = document.querySelector('#loading-meta');
const loadingBarFillEl = document.querySelector('#loading-bar-fill');
const loadingLogEl = document.querySelector('#loading-log');
const streamHudEl = document.querySelector('#stream-hud');
const streamTitleEl = document.querySelector('#stream-title');
const streamMetaEl = document.querySelector('#stream-meta');
const streamBarFillEl = document.querySelector('#stream-bar-fill');
const streamListEl = document.querySelector('#stream-list');

const bootStartMs = performance.now();
let bootCompleted = false;
let activeBootRow = null;

function nextPaint() {
  if (document.hidden) return Promise.resolve();
  return new Promise((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    const timer = setTimeout(done, 10);
    requestAnimationFrame(() => {
      clearTimeout(timer);
      setTimeout(done, 0);
    });
  });
}

function updateBootHeader(label, pct) {
  const clamped = Math.max(2, Math.min(100, Math.round(pct)));
  const sec = ((performance.now() - bootStartMs) / 1000).toFixed(1);
  if (loadingTitleEl && label) loadingTitleEl.textContent = label;
  if (loadingMetaEl) loadingMetaEl.textContent = `${clamped}% · ${sec}s`;
  if (loadingBarFillEl) loadingBarFillEl.style.width = `${clamped}%`;
}

function beginBootStep(label, pct) {
  updateBootHeader(label, pct);
  if (!loadingLogEl) return;
  const row = document.createElement('div');
  row.className = 'loading-step is-active';
  row.innerHTML = `<span><span class="loading-step-icon">⟳</span> ${label}</span><span class="loading-step-time">进行中…</span>`;
  loadingLogEl.appendChild(row);
  activeBootRow = { row, label, startedAt: performance.now() };
}

function finishBootStep(pct, overrideDtMs = null) {
  if (!activeBootRow) return;
  const dt = overrideDtMs !== null ? overrideDtMs : (performance.now() - activeBootRow.startedAt);
  const { row, label } = activeBootRow;
  row.classList.remove('is-active');
  row.classList.add('is-done');
  const iconEl = row.querySelector('.loading-step-icon');
  const timeEl = row.querySelector('.loading-step-time');
  if (iconEl) iconEl.textContent = '✓';
  if (timeEl) timeEl.textContent = `${Math.round(dt)} ms`;
  updateBootHeader(label, pct);
  console.log(`[boot] ✓ ${label}: ${Math.round(dt)} ms (total ${Math.round(performance.now() - bootStartMs)} ms)`);
  activeBootRow = null;
}

function logBootStep(label, dtMs = null, pct = null) {
  const totalMs = Math.round(performance.now() - bootStartMs);
  if (pct !== null) updateBootHeader(label, pct);
  else if (loadingTitleEl) loadingTitleEl.textContent = label;
  if (loadingLogEl) {
    const row = document.createElement('div');
    row.className = 'loading-step is-done';
    const timeStr = dtMs === null ? `${totalMs} ms` : `${Math.round(dtMs)} ms`;
    row.innerHTML = `<span><span class="loading-step-icon">✓</span> ${label}</span><span class="loading-step-time">${timeStr}</span>`;
    loadingLogEl.appendChild(row);
  }
  console.log(`[boot] ${label}${dtMs !== null ? `: ${Math.round(dtMs)} ms` : ` (${totalMs} ms)`}`);
}

// Non-blocking background streaming tracker (shown in top-left corner AFTER first 3D frame renders)
const streamTasks = new Map();
let streamHideTimer = null;

function updateStreamTask(key, { label, stateText, progress = 0, done = false, error = false } = {}) {
  const prev = streamTasks.get(key) || { key, label: key, stateText: '', progress: 0, done: false, error: false };
  const next = {
    key,
    label: label ?? prev.label,
    stateText: stateText ?? prev.stateText,
    progress: done ? 1 : Math.max(0, Math.min(1, progress)),
    done,
    error,
  };
  streamTasks.set(key, next);
  renderStreamHud();
}

function removeStreamTask(key) {
  if (streamTasks.delete(key)) renderStreamHud();
}

function renderStreamHud() {
  if (!streamHudEl || !bootCompleted) return;
  const items = [...streamTasks.values()];
  if (!items.length) {
    streamHudEl.classList.add('is-hidden');
    return;
  }
  const totalProg = items.reduce((acc, it) => acc + it.progress, 0) / items.length;
  const pct = Math.round(totalProg * 100);
  const activeItem = items.find((it) => !it.done && !it.error);
  const doneCount = items.filter((it) => it.done || it.error).length;

  clearTimeout(streamHideTimer);
  streamHudEl.classList.remove('is-hidden');

  const spinnerEl = streamHudEl.querySelector('.spinner');
  if (activeItem) {
    if (spinnerEl) spinnerEl.style.display = '';
    if (streamTitleEl) streamTitleEl.textContent = `${activeItem.label}`;
    if (streamMetaEl) streamMetaEl.textContent = `${doneCount}/${items.length} · ${pct}%`;
  } else {
    if (spinnerEl) spinnerEl.style.display = 'none';
    if (streamTitleEl) streamTitleEl.textContent = '✓ 全部街区与建筑加载完成';
    if (streamMetaEl) streamMetaEl.textContent = '100%';
    streamHideTimer = setTimeout(() => {
      streamHudEl.classList.add('is-hidden');
      // Clear finished tasks once hidden so future scene updates start fresh
      for (const [k, v] of streamTasks.entries()) {
        if (v.done || v.error) streamTasks.delete(k);
      }
    }, 1500);
  }
  if (streamBarFillEl) streamBarFillEl.style.width = `${pct}%`;
  if (streamListEl) {
    streamListEl.innerHTML = items.map((it) => {
      const cls = it.done ? 'stream-item is-done' : (it.error ? 'stream-item' : 'stream-item is-active');
      const icon = it.done ? '✓' : (it.error ? '!' : '·');
      return `<div class="${cls}"><span class="stream-item-label">${icon} ${it.label}</span><span class="stream-item-state">${it.stateText}</span></div>`;
    }).join('');
  }
}
const viewButtons = [...document.querySelectorAll('[data-view]')];
const timeDialWrap = document.querySelector('#time-dial-wrap');
const timeDialSvg = document.querySelector('#time-dial-svg');
const timePhase = document.querySelector('#time-phase');
const timePlayBtn = document.querySelector('#time-play');
const timeSpeedBtn = document.querySelector('#time-speed');
const weatherIntensityEl = document.querySelector('#weather-intensity');
const weatherIntensityVal = document.querySelector('#weather-intensity-val');
const intensityRow = document.querySelector('.intensity-row');
const toggleAnimeEl = document.querySelector('#toggle-anime');
const toggleMeshletsEl = document.querySelector('#toggle-meshlets');
const meshletHudEl = document.querySelector('#meshlet-hud');
const toggleBloomEl = document.querySelector('#toggle-bloom');
const toggleFogEl = document.querySelector('#toggle-fog');
const toggleRainEl = document.querySelector('#toggle-rain');
const camPosEl = document.querySelector('#cam-pos');
const camDirEl = document.querySelector('#cam-dir');
const camAnglesEl = document.querySelector('#cam-angles');
const camFovEl = document.querySelector('#cam-fov');
const camModeEl = document.querySelector('#cam-mode');
const copyPyCmdBtn = document.querySelector('#copy-py-cmd');
const mainPanelEl = document.querySelector('#main-panel');
const panelToggleBtn = document.querySelector('#panel-toggle');
const envPanelEl = document.querySelector('#env-panel');
const envToggleBtn = document.querySelector('#env-toggle');

// ------------------------------------------------------------------ renderer (WebGPU + WebGL 2 fallback)
beginBootStep('1/4 · 初始化 WebGPU 渲染器', 10);
const wantMsaa4 = urlParams.get('msaa') === '4';
const { requiredLimits: webgpuRequiredLimits } = await probeWebGPUMeshletLimits({
  powerPreference: 'high-performance',
});
const renderer = new THREE.WebGPURenderer({
  antialias: wantMsaa4,
  powerPreference: 'high-performance',
  reversedDepthBuffer: true,
  requiredLimits: webgpuRequiredLimits,
});
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.55;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
await renderer.init();
finishBootStep(20);
await nextPaint();

const BASE_PIXEL_RATIO = urlParams.get('lq') === '1'
  ? 1.0
  : Math.min(window.devicePixelRatio || 1, 2);
let activePixelRatio = BASE_PIXEL_RATIO;
renderer.setPixelRatio(activePixelRatio);

viewer.appendChild(renderer.domElement);

const scene = new THREE.Scene();

// Tighter near/far keeps ~5 cm facade-frame steps well above 24-bit depth
// quantization across street (350 m) and overview (900 m) viewing distances.
const DEFAULT_FOV_DEG = 52;
const camera = new THREE.PerspectiveCamera(DEFAULT_FOV_DEG, 1, 1.5, 24000);

// Subtle HDR light-only bloom (high threshold so only emissive lamps/fixtures glow softly).
// Manual outputColorTransform lets RenderPipeline switch cleanly between Realistic ACES+Bloom
// and the 4-stage 80s Gouache + Cel-Anime Rostrum Stand & Film Halation pipeline.
const postProcessing = new THREE.RenderPipeline(renderer);
postProcessing.outputColorTransform = false;
const scenePass = pass(scene, camera, { samples: wantMsaa4 ? 4 : 0 });
const scenePassColor = scenePass.getTextureNode('output');
let bloomPass = null;
let realisticOutputNode = null;
let animeOutputNode = null;
function getRealisticOutputNode() {
  if (!realisticOutputNode) {
    bloomPass = bloom(scenePassColor, 0.12, 0.32, 1.18);
    bloomPass.smoothWidth.value = 0.24;
    const tonemapped = renderOutput(
      scenePassColor.add(bloomPass),
      THREE.ACESFilmicToneMapping,
      THREE.SRGBColorSpace,
    );
    realisticOutputNode = wantMsaa4 ? tonemapped : fxaa(tonemapped);
  }
  return realisticOutputNode;
}
function getAnimeOutputNode() {
  if (!animeOutputNode) {
    // Post-tonemap FXAA smooths both geometry silhouettes and 1px screen-space ink outlines
    // without the bandwidth cost of 4x HDR MSAA.
    animeOutputNode = fxaa(animeStyle.postNode);
  }
  return animeOutputNode;
}

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 4;
controls.maxDistance = 4800;

// ------------------------------------------------------------------ walk mode
const walkToggleBtn = document.querySelector('#walk-toggle');
const walkHud = document.querySelector('#walk-hud');
const photoToggleBtn = document.querySelector('#photo-toggle');
const photoExitBtn = document.querySelector('#photo-exit');
const photoHintEl = document.querySelector('#photo-hint');

let photoMode = initialPhotoMode;
let photoHintTimer = null;
let wasPointerLocked = Boolean(document.pointerLockElement);
let lastPointerLockExitAt = 0;

document.addEventListener('pointerlockchange', () => {
  const locked = Boolean(document.pointerLockElement);
  if (wasPointerLocked && !locked) {
    lastPointerLockExitAt = performance.now();
  }
  wasPointerLocked = locked;
});

function syncPhotoUrlParam(enabled) {
  try {
    const url = new URL(window.location.href);
    if (enabled) {
      url.searchParams.set('photo', '1');
    } else {
      url.searchParams.delete('photo');
    }
    const nextUrl = `${url.pathname}${url.search}${url.hash}`;
    const currUrl = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    if (nextUrl !== currUrl) {
      window.history.replaceState(window.history.state, '', nextUrl);
    }
  } catch {
    // Ignore restricted history contexts (e.g. opaque origins)
  }
}

function showPhotoHint() {
  if (!photoHintEl) return;
  clearTimeout(photoHintTimer);
  photoHintEl.classList.add('is-visible');
  photoHintTimer = setTimeout(() => {
    photoHintEl.classList.remove('is-visible');
  }, 2200);
}

function setPhotoMode(enabled, { syncUrl = true, showHint = true } = {}) {
  const next = Boolean(enabled);
  const changed = next !== photoMode;
  photoMode = next;
  document.body.classList.toggle('is-photo-mode', photoMode);
  if (photoToggleBtn) {
    photoToggleBtn.classList.toggle('is-active', photoMode);
    photoToggleBtn.setAttribute('aria-pressed', String(photoMode));
  }
  if (photoMode) {
    if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
      document.activeElement.blur();
    }
    if (showHint && changed) {
      showPhotoHint();
    }
  } else {
    clearTimeout(photoHintTimer);
    photoHintEl?.classList.remove('is-visible');
  }
  if (syncUrl) {
    syncPhotoUrlParam(photoMode);
  }
}

photoToggleBtn?.addEventListener('click', () => setPhotoMode(!photoMode));
photoExitBtn?.addEventListener('click', () => setPhotoMode(false));
window.addEventListener('popstate', () => {
  const nextParams = new URLSearchParams(window.location.search);
  setPhotoMode(isPhotoParamEnabled(nextParams), {
    syncUrl: false,
    showHint: false,
  });
  if (typeof meshlets !== 'undefined' && meshlets.supported) {
    setMeshletMode(isMeshletParamEnabled(nextParams, true), {
      syncUrl: false,
      announce: false,
    });
  }
});
if (photoMode) {
  setPhotoMode(true, { syncUrl: false, showHint: false });
}

let _surfCacheX = NaN;
let _surfCacheZ = NaN;
let _surfCacheFeet = NaN;
let _surfCacheStep = NaN;
let _surfCacheGen = -1;
let _surfCacheY = 0;
let _surfIndexEpoch = 0;

function surfaceHeightAt(x, z, currentFeetY = null, stepUp = 0.60) {
  const feetKey = currentFeetY === null ? -99999 : currentFeetY;
  const gen = _surfIndexEpoch + placed.length * 131;
  if (
    gen === _surfCacheGen &&
    Math.abs(x - _surfCacheX) < 1e-3 &&
    Math.abs(z - _surfCacheZ) < 1e-3 &&
    Math.abs(feetKey - _surfCacheFeet) < 1e-2 &&
    Math.abs(stepUp - _surfCacheStep) < 1e-3
  ) {
    return _surfCacheY;
  }
  let y = groundHeightAt(x, z, currentFeetY, stepUp);
  const idx = streetGroup?.userData?.surfaceIndex;
  if (idx) {
    const sy = idx.sampleHeight(x, z, currentFeetY, reservedPlots, stepUp);
    if (sy > y) y = sy;
  }
  for (let i = 0; i < placed.length; i++) {
    const entry = placed[i];
    if (!entry || entry.hidden) continue;
    const plot = PLOTS[entry.plot];
    if (plot && (Math.abs(x - plot.x) > 168 || Math.abs(z - plot.z) > 168)) continue;
    if (!entry._floorIndex) {
      entry._floorIndex = createMeshFloorIndex(entry.group, { minWorldY: entry.group.position.y - 1.0 });
    }
    const hy = entry._floorIndex.sampleHeight(x, z, currentFeetY, stepUp);
    if (hy > y) y = hy;
  }
  _surfCacheGen = gen;
  _surfCacheX = x;
  _surfCacheZ = z;
  _surfCacheFeet = feetKey;
  _surfCacheStep = stepUp;
  _surfCacheY = y;
  return y;
}

const walk = createWalkController({
  camera,
  controls,
  domElement: renderer.domElement,
  groundHeightAt: surfaceHeightAt,
  onChange: (active) => {
    walkToggleBtn.classList.toggle('is-active', active);
    walkHud.classList.toggle('is-visible', active);
    if (active) {
      // Enter mid-flight and the half-finished camera tween would drag the eye
      // back out of the walk as soon as it ends.
      tween = null;
    }
  },
});

walkToggleBtn.addEventListener('click', () => walk.toggle());

// ------------------------------------------------------------------ the street (Stage 1 core foreground)
const animeUniforms = createAnimeSharedUniforms();
updateBootHeader('2/4 · 生成材质纹理与主商店街…', 26);
let streetStepPct = 30;
const streetOpts = {
  ...(initialComfySpec ? { spec: initialComfySpec } : {}),
  deferSecondary: true,
  applyInteriorMapping,
  applyFarFacadeShader,
  applyFarVertexColorShader,
  applyFarUnlitFacadeShader,
  applyFarUnlitSurfaceShader,
  farCityUniforms: animeUniforms,
  onStep: (label, dt) => {
    streetStepPct = Math.min(72, streetStepPct + 9);
    logBootStep(label, dt, streetStepPct);
  },
};
let _bootStreamingActive = false;
let _deferredBootShadow = false;
function requestCoalescedShadowUpdate() {
  if (_bootStreamingActive) {
    _deferredBootShadow = true;
    markDirty(2);
    return;
  }
  atmosphere.requestShadowUpdate();
  markDirty(2);
}

let streetGroup = buildStreet(scene, streetOpts);
streetGroup.userData.onAsyncDirty = () => {
  _surfIndexEpoch += 1;
  requestCoalescedShadowUpdate();
};
let streetStreamToken = 1;
let currentGeomSig = geometrySignature(getActiveTownSpec());
let currentCamSig = '';
await nextPaint();

// ------------------------------------------------------------------ views
function resolvePresetView(name) {
  if (name === 'street') {
    const z = Math.min(556, getActiveTownSpec().roads.promenadeTo - 24);
    const x = promenadeCenterX(z) + 3.2;
    const y = terrainHeightAt(x, z) + 2.45;
    // Preserve exact default street look when parameters match baseline
    if (Math.abs(z - 556) < 0.01 && Math.abs(terrainHeightAt(14.2, 556) - 48.7) < 0.5) {
      return {
        position: new THREE.Vector3(14.2, 51.15, 556),
        target: new THREE.Vector3(0, 112, 60),
      };
    }
    return {
      position: new THREE.Vector3(x, y, z),
      target: new THREE.Vector3(0, 112, 60),
    };
  }
  if (name === 'shotengai') {
    const z = Math.min(448, getActiveTownSpec().roads.promenadeTo - 48);
    if (Math.abs(z - 448) < 0.01 && Math.abs(terrainHeightAt(15.4, 448) - 34.4) < 1.5) {
      return {
        position: new THREE.Vector3(15.4, 38.6, 448),
        target: new THREE.Vector3(-3.2, 26.5, 340),
      };
    }
    const x = promenadeCenterX(z) + 2.2;
    const tz = Math.max(180, z - 108);
    const tx = promenadeCenterX(tz);
    return {
      position: new THREE.Vector3(x, terrainHeightAt(x, z) + 4.2, z),
      target: new THREE.Vector3(tx, terrainHeightAt(tx, tz) + 3.2, tz),
    };
  }
  if (name === 'mall') {
    return {
      position: new THREE.Vector3(2.0, 26.8, 76.5),
      target: new THREE.Vector3(-4.0, Math.max(12.0, terrainHeightAt(-4.0, 420.0) + 5.5), 420.0),
    };
  }
  return {
    position: new THREE.Vector3(580, 425, 820),
    target: new THREE.Vector3(0, 92, -140),
  };
}

let tween = null;
function flyTo(position, target, duration = 950) {
  // A library view or a framed model overrides the walk: hand control back.
  walk.exit();
  if (duration <= 0) {
    tween = null;
    camera.position.copy(position);
    controls.target.copy(target);
    controls.update();
    walk.enter({ lock: false, preserveHeight: true });
    return;
  }
  tween = {
    fromPosition: camera.position.clone(),
    fromTarget: controls.target.clone(),
    toPosition: position.clone(),
    toTarget: target.clone(),
    started: performance.now(),
    duration,
  };
}
function applyView(name, { duration = 950 } = {}) {
  if (!['street', 'shotengai', 'mall', 'overview'].includes(name)) return;
  const view = resolvePresetView(name);
  viewButtons.forEach((button) => button.classList.toggle('is-active', button.dataset.view === name));
  flyTo(view.position, view.target, duration);
  animateFrame._lastMeshletHudAt = 0;
}

// ------------------------------------------------------------------ models & atmosphere
const loader = new GLTFLoader();
loader.setMeshoptDecoder(MeshoptDecoder);

const assetCache = new Map();
const placed = [];
const reservedPlots = new Set();
function syncPlotFillers() {
  const fillers = streetGroup?.userData?.plotFillers;
  if (!fillers) return;
  for (const [plotIdx, fillerGroup] of fillers.entries()) {
    fillerGroup.visible = !reservedPlots.has(plotIdx);
  }
}
beginBootStep('3/4 · 初始化天空大气与赛璐璐管线', 78);
const atmosphere = createAtmosphereSystem({
  scene,
  renderer,
  camera,
  controls,
  placed,
  animeUniforms,
});
const animeStyle = createAnimeStyleSystem({
  scene,
  camera,
  scenePassColor,
  placed,
  sharedUniforms: animeUniforms,
});
const meshlets = createStreetMeshletSystem({
  renderer,
  scene,
  camera,
  animeStyle,
  urlParams,
});

function updateMeshletHud() {
  if (!meshletHudEl) return;
  const text = meshlets.formatCompactHud();
  if (meshletHudEl.textContent !== text) {
    meshletHudEl.textContent = text;
  }
}

function updateBloomStrength() {
  if (!bloomPass) return;
  if (!bloomEnabled) {
    bloomPass.strength.value = 0.0;
    return;
  }
  bloomPass.strength.value = 0.12 * atmosphere.getGlowFactor();
}
meshlets.ensureCompatibleMaterials(streetGroup);
atmosphere.registerStreetMaterials(streetGroup.userData.mats);
atmosphere.registerLampSpots(streetGroup.userData.lampSpots);
animeStyle.registerStreetGroup(streetGroup);
meshlets.registerVehicleImpostors(streetGroup.userData?.parkedCarsController);
syncPlotFillers();
finishBootStep(88);
window.__playground = { THREE, scene, camera, controls, renderer, placed, atmosphere, animeStyle, meshlets, metroTrain: null, roadTraffic: null };

// 5500 series metro sets for the elevated line, from the model file extracted in
// `streets/vehicles_raw/train13r/` (18.5 m cars, 3 cars = 55.9 m, fits the 56 m
// platform; they carry the pantograph the overhead wire needs). Placement comes
// from the line `pcg-layers.js` actually built (`tramLines`), one set per track,
// and is redone whenever the street is rebuilt — a spec that moves the viaduct
// takes the trains with it. Hide with `__playground.metroTrain.visible = false`.
let metroTrain = null;
let metroToken = 0;

async function syncMetroTrain() {
  const token = ++metroToken;
  const line = [...tramLines.values()][0];
  const previous = metroTrain;
  metroTrain = null;
  previous?.removeFromParent();
  window.__playground.metroTrain = null;
  if (!line) return; // this spec has no elevated line

  try {
    updateStreamTask('metro', { label: '高架 5500 系电车', stateText: '加载模型…', progress: 0.35 });
    const group = await loadMetroConsists({ line, count: 3 });
    if (token !== metroToken) return; // a newer rebuild superseded this one
    scene.add(group);
    meshlets.ensureCompatibleMaterials(group);
    animeStyle.registerStreetGroup(group);
    metroTrain = group;
    window.__playground.metroTrain = group;
    markDirty(2);
    updateStreamTask('metro', { label: '高架 5500 系电车', stateText: '✓ 就绪', progress: 1, done: true });
  } catch (err) {
    console.warn('[metro] could not place the 5500 series sets', err);
    updateStreamTask('metro', { label: '高架 5500 系电车', stateText: '跳过', progress: 1, done: true });
  }
}

let roadTraffic = null;
let roadTrafficToken = 0;

async function syncRoadTraffic() {
  const token = ++roadTrafficToken;
  const previous = roadTraffic;
  roadTraffic = null;
  if (previous) {
    previous.group.removeFromParent();
    previous.dispose();
  }
  window.__playground.roadTraffic = null;

  try {
    updateStreamTask('traffic', { label: '动态道路车流', stateText: '加载车辆…', progress: 0.35 });
    const traffic = await createRoadTraffic({
      mats: streetGroup?.userData?.mats,
      spec: getActiveTownSpec(),
    });
    if (token !== roadTrafficToken) {
      traffic.dispose();
      return;
    }
    scene.add(traffic.group);
    meshlets.ensureCompatibleMaterials(traffic.group);
    animeStyle.registerStreetGroup(traffic.group);
    traffic.update(0, camera, atmosphere.getGlowFactor(), atmosphere.getWetness());
    roadTraffic = traffic;
    window.__playground.roadTraffic = traffic;
    markDirty(2);
    updateStreamTask('traffic', { label: '动态道路车流', stateText: '✓ 就绪', progress: 1, done: true });
  } catch (err) {
    console.warn('[road-traffic] could not initialize moving vehicles', err);
    updateStreamTask('traffic', { label: '动态道路车流', stateText: '跳过', progress: 1, done: true });
  }
}

let nextTicket = 1;
let loadDepth = 0;

function setStatus(text) {
  status.textContent = text;
}

function showToast(text) {
  toast.textContent = text;
  toast.classList.add('is-visible');
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.remove('is-visible'), 2600);
}

function formatBytesMB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function loadAsset(config, onProgress = null) {
  if (config.lightVolume) {
    prefetchLightVolume(config.lightVolume).catch(() => null);
  }
  if (!assetCache.has(config.id)) {
    const callbacks = new Set();
    if (typeof onProgress === 'function') callbacks.add(onProgress);
    const promise = new Promise((resolve, reject) => {
      loader.load(
        config.asset,
        (gltf) => resolve(gltf.scene),
        (event) => {
          const loaded = event.loaded || 0;
          const total = event.total || 0;
          const ratio = total > 0 ? Math.min(0.95, loaded / total) : 0.45;
          const pctText = total > 0
            ? `${Math.round((loaded / total) * 100)}% (${formatBytesMB(loaded)}/${formatBytesMB(total)})`
            : `${formatBytesMB(loaded)}`;
          setStatus(`Loading ${config.label} · ${total > 0 ? `${Math.round((loaded / total) * 100)}%` : formatBytesMB(loaded)}`);
          for (const cb of callbacks) cb(ratio, pctText);
        },
        reject,
      );
    });
    promise._progressCallbacks = callbacks;
    assetCache.set(config.id, promise);
  } else if (typeof onProgress === 'function') {
    const cached = assetCache.get(config.id);
    if (cached?._progressCallbacks) cached._progressCallbacks.add(onProgress);
  }
  return assetCache.get(config.id);
}

function firstFreePlot() {
  return PLOTS.findIndex((_, index) => !reservedPlots.has(index));
}

function plotName(index) {
  const row = 'ABC'[Math.floor(index / 3)] ?? 'A';
  return `${row}${(index % 3) + 1}`;
}

function frameEntry(entry) {
  // Precise bounds: the models' merged meshes carry rotated transforms, and a
  // non-precise Box3 inflates their axis-aligned box badly.
  const box = new THREE.Box3().setFromObject(entry.group, true);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  const maxSize = Math.max(size.x, size.y, size.z);
  const distance = (maxSize / 2 / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) * 1.42;
  // Frame from street/podium eye level rather than 220+ m up: ceiling light
  // fixtures sit underneath opaque floor slabs, so a low architectural angle
  // reads every lit storey from the retail podium to the crown (matching
  // model_viewer's facade elevation).
  const offset = new THREE.Vector3(0.32, 0, 1).normalize().multiplyScalar(distance);
  const position = new THREE.Vector3(
    center.x + offset.x,
    Math.max(box.min.y + Math.min(size.y * 0.03, 9), 6),
    center.z + offset.z,
  );
  flyTo(position, center);
}

function applyHeroRoofPalette(root, modelId) {
  // Hero GLBs are cached and cloned, so clone only the roof-related materials
  // before tinting; changing the source would leak into every later placement.
  const overrides = modelId === 'stack'
    ? {
        Stack_Core_Steel: { color: 0xc8c1b4, roughness: 0.68, metalness: 0.22 },
        Stack_Core: { color: 0x9d9991, roughness: 0.90, metalness: 0.04 },
      }
    : {};
  const clones = new Map();
  root.traverse((object) => {
    if (!object.isMesh) return;
    const tint = (material) => {
      const override = overrides[material?.name];
      if (!override) return material;
      if (!clones.has(material.uuid)) {
        const copy = material.clone();
        copy.color.setHex(override.color);
        copy.roughness = override.roughness;
        copy.metalness = override.metalness;
        clones.set(material.uuid, copy);
      }
      return clones.get(material.uuid);
    };
    object.material = Array.isArray(object.material)
      ? object.material.map(tint)
      : tint(object.material);
  });
}

async function addModel(id, { focus = true, plotIndex = null, yawRad = null } = {}) {
  const config = MODELS.find((model) => model.id === id);
  if (!config) return null;
  let targetPlot = plotIndex;
  if (targetPlot === null || targetPlot === undefined) {
    targetPlot = firstFreePlot();
  }
  if (targetPlot < 0 || targetPlot >= PLOTS.length) {
    showToast('All nine plots are taken — remove a model first.');
    return null;
  }
  if (reservedPlots.has(targetPlot)) {
    const existing = placed.find((e) => e.plot === targetPlot);
    if (existing) removeEntry(existing, { silent: true });
    else reservedPlots.delete(targetPlot);
  }
  reservedPlots.add(targetPlot);
  syncPlotFillers();

  const streamKey = `model_${config.id}_${targetPlot}`;
  loadDepth += 1;
  updateStreamTask(streamKey, {
    label: `主楼 ${config.label}`,
    stateText: '连接资源…',
    progress: 0.06,
  });
  setStatus(`Loading ${config.label}…`);

  try {
    const lightVolPromise = config.lightVolume
      ? prefetchLightVolume(config.lightVolume).catch((err) => {
          console.warn(`[light-volume] Could not load ${config.lightVolume}:`, err);
          return null;
        })
      : Promise.resolve(null);
    const [source, lightVolAsset] = await Promise.all([
      loadAsset(config, (ratio, pctText) => {
        updateStreamTask(streamKey, {
          label: `主楼 ${config.label}`,
          stateText: pctText,
          progress: 0.08 + ratio * 0.72,
        });
      }),
      lightVolPromise,
    ]);
    updateStreamTask(streamKey, {
      label: `主楼 ${config.label}`,
      stateText: '构建网格与材质…',
      progress: 0.85,
    });
    await nextPaint();
    const root = source.clone(true);
    applyHeroRoofPalette(root, config.id);

    // Every study is authored with the ground at its own origin (the house
    // convention). Do not lift by the bounding box: two of the web exports
    // carry a merged mesh with stray geometry far below the origin, and
    // grounding on the lowest vertex sends the whole building into the air.
    root.position.set(0, 0, 0);
    const treeCrowns = replaceHighriseTreeCrowns(root);
    if (treeCrowns.crowns) animeStyle.registerObject(treeCrowns.crowns);

    const group = new THREE.Group();
    group.name = `${config.id}_${nextTicket}`;
    group.rotation.y = yawRad ?? config.yaw ?? 0;
    group.add(root);

    const plot = PLOTS[targetPlot];
    const pos = resolvePlotPosition(plot, config, group.rotation.y);
    group.position.set(pos.x, groundHeightAt(plot.x, plot.z), pos.z);
    group.updateMatrixWorld(true);
    applyDepthLayersToObject(root);
    meshlets.ensureCompatibleMaterials(root);

    const cullMeshes = [];
    const tmpBox = new THREE.Box3();
    const tmpCenter = new THREE.Vector3();
    const tmpSize = new THREE.Vector3();
    root.traverse((object) => {
      if (!object.isMesh) return;
      const mats = Array.isArray(object.material) ? object.material : [object.material];
      const isGlassOrLamp = mats.some(
        (m) =>
          m &&
          ((m.transmission ?? 0) > 0 ||
            m.transparent ||
            (m.emissiveIntensity ?? 0) > 1 ||
            Boolean(classifyEmissiveMaterial(m.name || ''))),
      );
      const isInteriorSlab =
        /slab/i.test(object.name) ||
        mats.some((m) => m && /slab/i.test(m.name));
      const skipShadow = isGlassOrLamp || isInteriorSlab;
      let tinyDetail = false;
      if (object.geometry) {
        if (!object.geometry.boundingBox) object.geometry.computeBoundingBox();
        const bb = object.geometry.boundingBox;
        if (bb) {
          tmpBox.copy(bb).applyMatrix4(object.matrixWorld);
          tmpBox.getCenter(tmpCenter);
          tmpBox.getSize(tmpSize);
          const radius = tmpSize.length() * 0.5;
          // Only distance/screen-cull smaller architectural details (< 14 m radius);
          // large tower hulls & podiums stay visible at any distance.
          if (radius > 0 && radius < 14.0) {
            cullMeshes.push({
              mesh: object,
              cx: tmpCenter.x,
              cy: tmpCenter.y,
              cz: tmpCenter.z,
              radius,
            });
          }
          tinyDetail = tmpSize.x < 0.6 && tmpSize.y < 0.6 && tmpSize.z < 0.6;
        }
      }
      // Keep `castShadow` enabled on opaque interior floor slabs so glass-curtain-wall towers
      // (like The Stack) cast a solid building mass shadow instead of a hollow diagonal X-brace cage!
      object.castShadow = !isGlassOrLamp && !tinyDetail;
      object.receiveShadow = !skipShadow;
    });

    const entry = {
      ticket: nextTicket++,
      id: config.id,
      label: config.label,
      group,
      plot: targetPlot,
      hidden: false,
      lightVolAsset,
      _cullMeshes: cullMeshes,
      _floorIndex: null,
    };
    scene.add(group);
    placed.push(entry);
    updateStreamTask(streamKey, {
      label: `主楼 ${config.label}`,
      stateText: '同步室内光照…',
      progress: 0.94,
    });
    await nextPaint();
    _surfIndexEpoch += 1;
    atmosphere.applyAtmosphere({ deferShadow: _bootStreamingActive });
    renderPlaced();
    requestCoalescedShadowUpdate();
    updateStreamTask(streamKey, {
      label: `主楼 ${config.label}`,
      stateText: `✓ ${plotName(targetPlot)}`,
      progress: 1,
      done: true,
    });
    setStatus(`${config.label} placed at ${plotName(targetPlot)}`);
    if (focus) frameEntry(entry);
    return entry;
  } catch (error) {
    console.error(`${config.label} failed to load`, error);
    reservedPlots.delete(targetPlot);
    syncPlotFillers();
    updateStreamTask(streamKey, {
      label: `主楼 ${config.label}`,
      stateText: '加载失败',
      progress: 1,
      error: true,
    });
    setStatus(`${config.label} could not be loaded`);
    showToast(`Could not load ${config.label}. Check the asset path.`);
    return null;
  } finally {
    loadDepth -= 1;
  }
}

function removeEntry(entry, { silent = false } = {}) {
  disposeEntryLightVolume(entry);
  scene.remove(entry.group);
  const index = placed.indexOf(entry);
  if (index >= 0) placed.splice(index, 1);
  reservedPlots.delete(entry.plot);
  syncPlotFillers();
  renderPlaced();
  atmosphere.requestShadowUpdate();
  if (!silent) setStatus(`${entry.label} removed`);
}

// ------------------------------------------------------------------ ComfyUI / Declarative TownSpec Hot-Swap
let _specBusy = false;
let _pendingSpecTask = null;

function updateCameraProjectionFromSpec(spec) {
  const aspect = Math.max(0.1, viewer.clientWidth / Math.max(1, viewer.clientHeight));
  const nextFov = spec.camera.usePhysicalLens
    ? focalMmToVerticalFovDeg(spec.camera.focalMm, aspect)
    : DEFAULT_FOV_DEG;
  if (Math.abs(camera.fov - nextFov) > 0.02 || Math.abs(camera.aspect - aspect) > 1e-4) {
    camera.aspect = aspect;
    camera.fov = nextFov;
    camera.updateProjectionMatrix();
  }
}

async function _runApplyTownSpec(rawSpec, { animateCamera = false, forceRebuild = false } = {}) {
  const spec = normalizeTownSpec(rawSpec);
  const nextGeomSig = geometrySignature(spec);
  let rebuiltGeometry = false;

  // 1. Rebuild procedural town meshes ONLY if terrain/roads/commercial/residential changed
  if (forceRebuild || nextGeomSig !== currentGeomSig) {
    const t0 = performance.now();
    streetStreamToken += 1;
    disposeStreet(scene, streetGroup);
    meshlets.clearTrackedControllers();
    streetGroup = buildStreet(scene, {
      spec,
      applyInteriorMapping,
      applyFarFacadeShader,
      applyFarVertexColorShader,
      applyFarUnlitFacadeShader,
      applyFarUnlitSurfaceShader,
      farCityUniforms: animeUniforms,
    });
    streetGroup.userData.onAsyncDirty = () => {
      atmosphere.requestShadowUpdate();
      markDirty(2);
    };
    currentGeomSig = nextGeomSig;
    meshlets.ensureCompatibleMaterials(streetGroup);
    atmosphere.registerStreetMaterials(streetGroup.userData.mats);
    atmosphere.registerLampSpots(streetGroup.userData.lampSpots);
    animeStyle.registerStreetGroup(streetGroup);
    meshlets.registerVehicleImpostors(streetGroup.userData?.parkedCarsController);
    syncPlotFillers();
    syncMetroTrain();
    syncRoadTraffic();
    rebuiltGeometry = true;

    // Re-ground existing placed buildings cleanly
    for (const entry of placed) {
      const plot = PLOTS[entry.plot];
      const cfg = MODELS.find((m) => m.id === entry.id);
      if (plot) {
        const pos = resolvePlotPosition(plot, cfg, entry.group.rotation.y);
        entry.group.position.set(pos.x, groundHeightAt(plot.x, plot.z), pos.z);
        entry.group.updateMatrixWorld(true);
        entry._occluderBoxes = null;
        entry._floorIndex = null;
      }
    }
    setStatus(`${spec.name} rebuilt in ${Math.round(performance.now() - t0)} ms`);
  }

  // 2. Reconcile hero plot placements (diff without reloading unchanged models!)
  const desiredByPlot = new Map();
  for (const p of spec.plots.placements) {
    desiredByPlot.set(p.plot, p);
  }
  for (const entry of [...placed]) {
    const want = desiredByPlot.get(entry.plot);
    if (!want || want.model !== entry.id) {
      removeEntry(entry, { silent: true });
    } else {
      const yawRad = THREE.MathUtils.degToRad(want.yawDeg);
      if (Math.abs(entry.group.rotation.y - yawRad) > 1e-4) {
        entry.group.rotation.y = yawRad;
        const plot = PLOTS[entry.plot];
        const cfg = MODELS.find((m) => m.id === entry.id);
        if (plot) {
          const pos = resolvePlotPosition(plot, cfg, yawRad);
          entry.group.position.set(pos.x, groundHeightAt(plot.x, plot.z), pos.z);
        }
        entry.group.updateMatrixWorld(true);
        entry._floorIndex = null;
        atmosphere.requestShadowUpdate();
      }
    }
  }
  for (const [plotIdx, want] of desiredByPlot.entries()) {
    if (!placed.some((e) => e.plot === plotIdx && e.id === want.model)) {
      await addModel(want.model, {
        focus: false,
        plotIndex: plotIdx,
        yawRad: THREE.MathUtils.degToRad(want.yawDeg),
      });
    }
  }

  // 3. Synchronize Atmosphere & Weather
  atmosphere.state.hour = spec.atmosphere.hour;
  atmosphere.state.weather = spec.atmosphere.weather;
  atmosphere.state.intensity = spec.atmosphere.intensity;
  atmosphere.state.playing = spec.atmosphere.playing;
  atmosphere.state.speed = spec.atmosphere.speed;
  atmosphere.applyAtmosphere({ forceEnv: true });
  syncEnvUI();
  atmosphere.requestShadowUpdate();

  // 4. Synchronize Lens & Camera View (only snap camera when camera node params actually changed)
  updateCameraProjectionFromSpec(spec);
  const nextCamSig = JSON.stringify(spec.camera);
  if (nextCamSig !== currentCamSig) {
    currentCamSig = nextCamSig;
    if (spec.camera.preset === 'custom' && spec.camera.position && spec.camera.target) {
      viewButtons.forEach((btn) => btn.classList.remove('is-active'));
      flyTo(
        new THREE.Vector3(...spec.camera.position),
        new THREE.Vector3(...spec.camera.target),
        animateCamera ? 550 : 0,
      );
    } else if (spec.camera.preset !== 'custom') {
      applyView(spec.camera.preset, { duration: animateCamera ? 550 : 0 });
    }
  }

  if (!rebuiltGeometry) {
    setStatus(`Synced · ${spec.name}`);
  }
  return { rebuiltGeometry, spec };
}

export function applyTownSpec(rawSpec, options = {}) {
  return new Promise((resolve) => {
    // Coalesce rapid updates: supersede any waiting spec so rebuilds never pile up.
    if (_pendingSpecTask) {
      _pendingSpecTask.resolve({ skipped: true, rebuiltGeometry: false, spec: null });
    }
    _pendingSpecTask = { rawSpec, options, resolve };
    if (_specBusy) return;
    _specBusy = true;
    (async () => {
      while (_pendingSpecTask) {
        const task = _pendingSpecTask;
        _pendingSpecTask = null;
        try {
          const result = await _runApplyTownSpec(task.rawSpec, task.options);
          task.resolve(result);
        } catch (err) {
          console.error('[TownSpec] Failed to apply spec:', err);
          task.resolve({ error: String(err), rebuiltGeometry: false, spec: null });
        }
      }
      _specBusy = false;
    })();
  });
}

// ------------------------------------------------------------------ panel
function renderPlaced() {
  if (!placed.length) {
    placedList.innerHTML = '<p class="empty">Loading the fixed scene…</p>';
    return;
  }
  placedList.innerHTML = placed.map((entry) => `
    <div class="placed-row" data-ticket="${entry.ticket}">
      <button class="placed-focus" data-act="focus">
        <span class="placed-ticket">${String(entry.ticket).padStart(2, '0')}</span>
        <span class="placed-name">${entry.label}<small>plot ${plotName(entry.plot)} · fixed</small></span>
      </button>
    </div>
  `).join('');
}

placedList.addEventListener('click', (event) => {
  const row = event.target.closest('[data-ticket]');
  if (!row) return;
  const entry = placed.find((item) => String(item.ticket) === row.dataset.ticket);
  if (entry) frameEntry(entry);
});

viewButtons.forEach((button) => button.addEventListener('click', () => applyView(button.dataset.view)));

window.addEventListener('keydown', (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.key === 'Escape') {
    if (photoMode) {
      // If pointer lock was active (or just released by this Esc press),
      // let the first Esc unlock the cursor; the next Esc exits photo mode.
      if (document.pointerLockElement || performance.now() - lastPointerLockExitAt < 180) {
        return;
      }
      event.preventDefault();
      setPhotoMode(false);
    }
    return;
  }
  if (event.target instanceof HTMLInputElement) return;
  const key = event.key.toLowerCase();
  if (key === 'v') {
    event.preventDefault();
    setPhotoMode(!photoMode);
    return;
  }
  if (key === 'f') {
    walk.toggle();
    return;
  }
  if (key === 'm') applyView('shotengai');
  if (key === 'h') applyView('mall');
  if (key === 'o') applyView('overview');
  if (key === 'p') togglePlay();
  if (key === 'c') setAnimeMode(!animeStyle.isEnabled(), { announce: true });
  if (key === 'l') setMeshletMode(!meshlets.isEnabled(), { announce: true });
  if (event.key === '[') {
    atmosphere.setTime(atmosphere.state.hour - 1);
    syncEnvUI();
  }
  if (event.key === ']') {
    atmosphere.setTime(atmosphere.state.hour + 1);
    syncEnvUI();
  }
});

// ------------------------------------------------------------------ environment UI (24h Clock Dial)
const SPEEDS = [1, 4, 12];
let speedIdx = 0;
let bloomEnabled = true;
let fogEnabled = true;

const DIAL_CX = 120;
const DIAL_CY = 120;
const DIAL_RING_R = 104;
const DIAL_SEGMENTS = [
  { from: 20.0, to: 24.0, color: '#243c6e' }, // Night
  { from: 0.0, to: 5.0, color: '#243c6e' },   // Night
  { from: 5.0, to: 7.25, color: '#f08c4b' },  // Dawn / 朝霞
  { from: 7.25, to: 16.75, color: '#58aaf7' },// Day / 白天
  { from: 16.75, to: 18.25, color: '#f59638' },// Sunset / 傍晚
  { from: 18.25, to: 20.0, color: '#396bd8' },// Blue Hour / 蓝调
];

let dialHandGroup = null;
let dialKnobEl = null;
let dialCenterTimeEl = null;
let dialCenterPhaseEl = null;
let dialPresetDots = [];

function hourToDialRad(hour) {
  return (((hour % 24) + 24) % 24 / 24) * Math.PI * 2 - Math.PI / 2;
}

function dialArcPath(fromHour, toHour, radius) {
  const a0 = hourToDialRad(fromHour);
  const a1 = hourToDialRad(toHour);
  const x0 = DIAL_CX + Math.cos(a0) * radius;
  const y0 = DIAL_CY + Math.sin(a0) * radius;
  const x1 = DIAL_CX + Math.cos(a1) * radius;
  const y1 = DIAL_CY + Math.sin(a1) * radius;
  const span = ((toHour - fromHour) + 24) % 24;
  const largeArc = span > 12 ? 1 : 0;
  return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${radius} ${radius} 0 ${largeArc} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
}

function shortPhaseZh(hour) {
  const full = phaseLabel(hour);
  const parts = full.split('·');
  return (parts[1] || full).trim();
}

function initTimeDial() {
  const ns = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs = {}) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    return node;
  };
  timeDialSvg.innerHTML = '';

  // Outer dark glass bezel & dial face
  timeDialSvg.appendChild(el('circle', {
    cx: DIAL_CX, cy: DIAL_CY, r: 114,
    fill: 'rgba(10, 13, 14, 0.92)',
    stroke: 'rgba(233, 237, 226, 0.12)',
    'stroke-width': 1,
  }));
  timeDialSvg.appendChild(el('circle', {
    cx: DIAL_CX, cy: DIAL_CY, r: DIAL_RING_R,
    fill: 'none',
    stroke: 'rgba(255, 255, 255, 0.08)',
    'stroke-width': 8,
  }));

  // Colored 24-hour phase segments
  for (const seg of DIAL_SEGMENTS) {
    timeDialSvg.appendChild(el('path', {
      d: dialArcPath(seg.from, seg.to, DIAL_RING_R),
      fill: 'none',
      stroke: seg.color,
      'stroke-width': 8,
      'stroke-linecap': 'butt',
    }));
  }

  // Hourly ticks & minor dots
  for (let h = 0; h < 24; h++) {
    const a = hourToDialRad(h);
    const cos = Math.cos(a);
    const sin = Math.sin(a);
    if (h % 6 === 0) {
      timeDialSvg.appendChild(el('line', {
        x1: (DIAL_CX + cos * 88).toFixed(2),
        y1: (DIAL_CY + sin * 88).toFixed(2),
        x2: (DIAL_CX + cos * 96).toFixed(2),
        y2: (DIAL_CY + sin * 96).toFixed(2),
        stroke: 'rgba(240, 244, 238, 0.92)',
        'stroke-width': 2.2,
      }));
    } else if (h % 3 === 0) {
      timeDialSvg.appendChild(el('line', {
        x1: (DIAL_CX + cos * 90).toFixed(2),
        y1: (DIAL_CY + sin * 90).toFixed(2),
        x2: (DIAL_CX + cos * 96).toFixed(2),
        y2: (DIAL_CY + sin * 96).toFixed(2),
        stroke: 'rgba(233, 237, 226, 0.72)',
        'stroke-width': 1.8,
      }));
    } else {
      timeDialSvg.appendChild(el('circle', {
        cx: (DIAL_CX + cos * 93).toFixed(2),
        cy: (DIAL_CY + sin * 93).toFixed(2),
        r: 1.1,
        fill: 'rgba(233, 237, 226, 0.32)',
      }));
    }
  }

  // Cardinal 24h labels
  const cardinals = [
    { text: '00:00', x: DIAL_CX, y: 46 },
    { text: '06:00', x: 185, y: DIAL_CY },
    { text: '12:00', x: DIAL_CX, y: 194 },
    { text: '18:00', x: 55, y: DIAL_CY },
  ];
  for (const c of cardinals) {
    const t = el('text', { x: c.x, y: c.y, class: 'dial-label' });
    t.textContent = c.text;
    timeDialSvg.appendChild(t);
  }

  // Clickable preset dots on the outer ring
  dialPresetDots = TIME_PRESETS.map((p) => {
    const a = hourToDialRad(p.hour);
    const cx = DIAL_CX + Math.cos(a) * DIAL_RING_R;
    const cy = DIAL_CY + Math.sin(a) * DIAL_RING_R;
    const dot = el('circle', {
      cx: cx.toFixed(2),
      cy: cy.toFixed(2),
      r: 4.6,
      fill: '#89949c',
      class: 'dial-preset-dot',
      'data-hour': p.hour,
    });
    const title = el('title');
    title.textContent = `${p.zh} · ${formatHour(p.hour)}`;
    dot.appendChild(title);
    timeDialSvg.appendChild(dot);
    return { el: dot, hour: p.hour };
  });

  // Center digital readout
  dialCenterTimeEl = el('text', { x: DIAL_CX, y: DIAL_CY - 8, class: 'dial-center-time' });
  dialCenterTimeEl.textContent = '22:30';
  timeDialSvg.appendChild(dialCenterTimeEl);

  dialCenterPhaseEl = el('text', { x: DIAL_CX, y: DIAL_CY + 16, class: 'dial-center-phase' });
  dialCenterPhaseEl.textContent = '夜晚';
  timeDialSvg.appendChild(dialCenterPhaseEl);

  // Tapered acid-lime hand rotating around center (pointing up at 00:00)
  dialHandGroup = el('g', { transform: `rotate(0 ${DIAL_CX} ${DIAL_CY})` });
  dialHandGroup.appendChild(el('polygon', {
    points: `${DIAL_CX - 3},${DIAL_CY} ${DIAL_CX + 3},${DIAL_CY} ${DIAL_CX},${DIAL_CY - 88}`,
    fill: '#c8f36b',
    opacity: '0.94',
  }));
  dialHandGroup.appendChild(el('circle', {
    cx: DIAL_CX, cy: DIAL_CY, r: 5.5,
    fill: '#c8f36b',
  }));
  timeDialSvg.appendChild(dialHandGroup);

  // Active handle dot riding on the colored ring
  dialKnobEl = el('circle', {
    cx: DIAL_CX, cy: DIAL_CY - DIAL_RING_R, r: 5.2,
    fill: '#c8f36b',
    stroke: '#10140f',
    'stroke-width': 1.5,
    style: 'pointer-events:none',
  });
  timeDialSvg.appendChild(dialKnobEl);
}

function updateTimeDial(hour) {
  const h = ((hour % 24) + 24) % 24;
  const deg = (h / 24) * 360;
  const rad = hourToDialRad(h);
  const timeStr = formatHour(h);
  const zh = shortPhaseZh(h);

  timePhase.textContent = `${timeStr} · ${zh}`;
  timeDialWrap.setAttribute('aria-valuenow', h.toFixed(2));
  if (dialCenterTimeEl) dialCenterTimeEl.textContent = timeStr;
  if (dialCenterPhaseEl) dialCenterPhaseEl.textContent = zh;
  if (dialHandGroup) {
    dialHandGroup.setAttribute('transform', `rotate(${deg.toFixed(2)} ${DIAL_CX} ${DIAL_CY})`);
  }
  if (dialKnobEl) {
    dialKnobEl.setAttribute('cx', (DIAL_CX + Math.cos(rad) * DIAL_RING_R).toFixed(2));
    dialKnobEl.setAttribute('cy', (DIAL_CY + Math.sin(rad) * DIAL_RING_R).toFixed(2));
  }
  for (const item of dialPresetDots) {
    const diff = Math.min(Math.abs(h - item.hour), 24 - Math.abs(h - item.hour));
    const active = diff < 0.35;
    item.el.setAttribute('fill', active ? '#c8f36b' : '#89949c');
  }
}

function pointerToDialHour(event) {
  const rect = timeDialWrap.getBoundingClientRect();
  const dx = event.clientX - (rect.left + rect.width * 0.5);
  const dy = event.clientY - (rect.top + rect.height * 0.5);
  let angle = Math.atan2(dy, dx) + Math.PI / 2;
  if (angle < 0) angle += Math.PI * 2;
  const rawHour = (angle / (Math.PI * 2)) * 24;
  return Math.round(rawHour * 12) / 12; // 5-minute smooth increments
}

function renderEnvControls() {
  initTimeDial();
}

function syncEnvUI() {
  const { hour, weather, intensity, playing } = atmosphere.state;
  updateTimeDial(hour);
  timePlayBtn.textContent = playing ? '⏸' : '▶';
  timePlayBtn.classList.toggle('is-active', playing);

  weatherIntensityEl.value = String(intensity);
  const pct = ((intensity - 0.15) / (1 - 0.15)) * 100;
  weatherIntensityEl.style.setProperty('--pct', `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`);
  weatherIntensityVal.textContent = `${Math.round(intensity * 100)}%`;
  intensityRow.classList.toggle('is-disabled', weather === 'clear');

  if (toggleAnimeEl) toggleAnimeEl.checked = animeStyle.isEnabled();
  if (toggleMeshletsEl) {
    toggleMeshletsEl.checked = meshlets.isEnabled();
    toggleMeshletsEl.disabled = !meshlets.supported;
    toggleMeshletsEl.closest('.toggle-row')?.classList.toggle('is-disabled', !meshlets.supported);
  }
  updateMeshletHud();
  if (toggleBloomEl) toggleBloomEl.checked = bloomEnabled;
  if (toggleFogEl) toggleFogEl.checked = fogEnabled;
  if (toggleRainEl) toggleRainEl.checked = weather === 'rain';
}

function setAnimeMode(next, { announce = false } = {}) {
  const active = animeStyle.setEnabled(next);
  postProcessing.outputNode = active ? getAnimeOutputNode() : getRealisticOutputNode();
  postProcessing.needsUpdate = true;
  if (toggleAnimeEl) toggleAnimeEl.checked = active;
  markDirty(3);
  if (announce) {
    showToast(active ? 'Cel-Anime style · 赛璐璐风格已开启' : 'Realistic PBR · 写实渲染已恢复');
  }
  return active;
}

function setMeshletMode(next, { announce = false, syncUrl = true } = {}) {
  if (!meshlets.supported) {
    if (announce) showToast('Meshlet LOD requires WebGPU backend');
    return false;
  }
  const active = meshlets.setEnabled(next, { syncUrl });
  if (toggleMeshletsEl) toggleMeshletsEl.checked = active;
  updateMeshletHud();
  atmosphere.requestShadowUpdate();
  markDirty(4);
  if (announce) {
    showToast(
      active
        ? 'Meshlet GPU LOD · 64三角簇层级与替身图集已开启'
        : 'Standard Pipeline · 传统逐网格渲染已恢复',
    );
  }
  return active;
}

function togglePlay() {
  atmosphere.setPlaying(!atmosphere.state.playing);
  syncEnvUI();
}

// Coalesce rapid pointer/slider UI events to at most one 3D atmosphere apply per
// animation frame so the SVG clock dial and sliders always respond at full refresh rate.
let pendingAtmosInteractive = false;
let pendingAtmosFinal = false;
function scheduleAtmosUpdate({ final = false } = {}) {
  if (final) pendingAtmosFinal = true;
  else pendingAtmosInteractive = true;
  markDirty(2);
}

let dialDragging = false;
timeDialWrap.addEventListener('pointerdown', (event) => {
  const presetDot = event.target.closest?.('.dial-preset-dot');
  if (presetDot) {
    atmosphere.setPlaying(false);
    atmosphere.state.hour = Number(presetDot.getAttribute('data-hour'));
    syncEnvUI();
    scheduleAtmosUpdate({ final: true });
    return;
  }
  dialDragging = true;
  timeDialWrap.classList.add('is-dragging');
  timeDialWrap.setPointerCapture(event.pointerId);
  atmosphere.setPlaying(false);
  atmosphere.state.hour = pointerToDialHour(event);
  updateTimeDial(atmosphere.state.hour);
  scheduleAtmosUpdate({ final: false });
});
timeDialWrap.addEventListener('pointermove', (event) => {
  if (!dialDragging) return;
  const nextHour = pointerToDialHour(event);
  if (Math.abs(nextHour - atmosphere.state.hour) < 1e-4) return;
  atmosphere.state.hour = nextHour;
  updateTimeDial(nextHour);
  scheduleAtmosUpdate({ final: false });
});
const endDialDrag = (event) => {
  if (!dialDragging) return;
  dialDragging = false;
  timeDialWrap.classList.remove('is-dragging');
  if (timeDialWrap.hasPointerCapture?.(event.pointerId)) {
    timeDialWrap.releasePointerCapture(event.pointerId);
  }
  scheduleAtmosUpdate({ final: true });
};
timeDialWrap.addEventListener('pointerup', endDialDrag);
timeDialWrap.addEventListener('pointercancel', endDialDrag);
timeDialWrap.addEventListener('keydown', (event) => {
  if (event.key === 'ArrowRight' || event.key === 'ArrowUp') {
    event.preventDefault();
    atmosphere.setPlaying(false);
    atmosphere.state.hour = (atmosphere.state.hour + 0.25) % 24;
    syncEnvUI();
    scheduleAtmosUpdate({ final: true });
  } else if (event.key === 'ArrowLeft' || event.key === 'ArrowDown') {
    event.preventDefault();
    atmosphere.setPlaying(false);
    atmosphere.state.hour = (atmosphere.state.hour - 0.25 + 24) % 24;
    syncEnvUI();
    scheduleAtmosUpdate({ final: true });
  }
});

weatherIntensityEl.addEventListener('input', () => {
  atmosphere.state.intensity = Number(weatherIntensityEl.value);
  syncEnvUI();
  scheduleAtmosUpdate({ final: false });
});
weatherIntensityEl.addEventListener('change', () => {
  atmosphere.state.intensity = Number(weatherIntensityEl.value);
  syncEnvUI();
  scheduleAtmosUpdate({ final: true });
});
if (toggleAnimeEl) {
  toggleAnimeEl.addEventListener('change', () => {
    setAnimeMode(toggleAnimeEl.checked);
  });
}
if (toggleMeshletsEl) {
  toggleMeshletsEl.addEventListener('change', () => {
    setMeshletMode(toggleMeshletsEl.checked, { announce: true });
  });
}
if (toggleBloomEl) {
  toggleBloomEl.addEventListener('change', () => {
    bloomEnabled = toggleBloomEl.checked;
    animeStyle.setHalationEnabled(bloomEnabled);
    markDirty(2);
  });
}
if (toggleFogEl) {
  toggleFogEl.addEventListener('change', () => {
    fogEnabled = toggleFogEl.checked;
    animeStyle.setFogEnabled(fogEnabled);
    scheduleAtmosUpdate({ final: false });
  });
}
if (toggleRainEl) {
  toggleRainEl.addEventListener('change', () => {
    atmosphere.state.weather = toggleRainEl.checked ? 'rain' : 'clear';
    syncEnvUI();
    scheduleAtmosUpdate({ final: true });
  });
}

// ------------------------------------------------------------------ Live Indoor GI Debug Panel
const giSliderDefs = [
  { id: 'gi-strength', valId: 'gi-strength-val', key: 'strength', digits: 2 },
  { id: 'gi-omni', valId: 'gi-omni-val', key: 'omniFill', digits: 2 },
  { id: 'gi-dir', valId: 'gi-dir-val', key: 'dirContrast', digits: 2 },
  { id: 'gi-exposure', valId: 'gi-exposure-val', key: 'exposure', digits: 1 },
  { id: 'gi-shoulder', valId: 'gi-shoulder-val', key: 'shoulder', digits: 2 },
  { id: 'gi-ceiling', valId: 'gi-ceiling-val', key: 'ceilingLift', digits: 2 },
  { id: 'gi-cel-thresh', valId: 'gi-cel-thresh-val', key: 'celThresh', digits: 2 },
];

function syncGiDebugUI() {
  const cur = getIndoorGiParams(animeUniforms);
  for (const def of giSliderDefs) {
    const input = document.getElementById(def.id);
    const label = document.getElementById(def.valId);
    const v = cur[def.key] ?? INDOOR_GI_DEFAULTS[def.key];
    if (input) input.value = String(v);
    if (label) label.textContent = Number(v).toFixed(def.digits);
  }
}

for (const def of giSliderDefs) {
  const input = document.getElementById(def.id);
  const label = document.getElementById(def.valId);
  if (!input) continue;
  input.addEventListener('input', () => {
    const num = Number(input.value);
    if (label) label.textContent = num.toFixed(def.digits);
    setIndoorGiParams({ [def.key]: num }, animeUniforms);
    markDirty(3);
  });
}

const giDebugToggleBtn = document.getElementById('gi-debug-toggle');
const giDebugBody = document.getElementById('gi-debug-body');
if (giDebugToggleBtn && giDebugBody) {
  giDebugToggleBtn.addEventListener('click', () => {
    const expanded = giDebugToggleBtn.getAttribute('aria-expanded') === 'true';
    giDebugToggleBtn.setAttribute('aria-expanded', String(!expanded));
    giDebugToggleBtn.textContent = expanded ? '展开' : '收起';
    giDebugBody.hidden = expanded;
  });
}

const giResetBtn = document.getElementById('gi-reset-btn');
if (giResetBtn) {
  giResetBtn.addEventListener('click', () => {
    resetIndoorGiParams(animeUniforms);
    syncGiDebugUI();
    markDirty(3);
    showToast('Indoor GI params reset to defaults');
  });
}

const giCopyBtn = document.getElementById('gi-copy-btn');
if (giCopyBtn) {
  giCopyBtn.addEventListener('click', async () => {
    const json = JSON.stringify(getIndoorGiParams(animeUniforms), null, 2);
    try {
      await navigator.clipboard.writeText(json);
      showToast('Copied Indoor GI JSON to clipboard');
    } catch {
      console.log('[GI Params]', json);
      showToast('Logged Indoor GI JSON to console');
    }
  });
}
syncGiDebugUI();
window.__playground.giDebug = {
  get: () => getIndoorGiParams(animeUniforms),
  set: (p) => {
    const next = setIndoorGiParams(p, animeUniforms);
    syncGiDebugUI();
    markDirty(3);
    return next;
  },
  reset: () => {
    const next = resetIndoorGiParams(animeUniforms);
    syncGiDebugUI();
    markDirty(3);
    return next;
  },
};
timePlayBtn.addEventListener('click', togglePlay);
timeSpeedBtn.addEventListener('click', () => {
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  atmosphere.setSpeed(SPEEDS[speedIdx]);
  timeSpeedBtn.textContent = `${SPEEDS[speedIdx]}×`;
});

// ------------------------------------------------------------------ camera HUD & Telemetry
const _camDir = new THREE.Vector3();
const _camEuler = new THREE.Euler(0, 0, 0, 'YXZ');
const _camCache = { pos: '', dir: '', angles: '', fov: '', mode: '' };

function compassCardinal(deg) {
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  return dirs[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
}

function updateCameraHud() {
  const { x, y, z } = camera.position;
  const posText = `${x.toFixed(1)}, ${y.toFixed(1)}, ${z.toFixed(1)}`;
  if (posText !== _camCache.pos) {
    _camCache.pos = posText;
    camPosEl.textContent = posText;
  }

  camera.getWorldDirection(_camDir);
  const dirText = `${_camDir.x.toFixed(2)}, ${_camDir.y.toFixed(2)}, ${_camDir.z.toFixed(2)}`;
  if (dirText !== _camCache.dir) {
    _camCache.dir = dirText;
    camDirEl.textContent = dirText;
  }

  _camEuler.setFromQuaternion(camera.quaternion, 'YXZ');
  const pitch = THREE.MathUtils.radToDeg(_camEuler.x);
  const heading = (THREE.MathUtils.radToDeg(Math.atan2(_camDir.x, -_camDir.z)) + 360) % 360;
  const anglesText = `${heading.toFixed(0)}° ${compassCardinal(heading)} · ${pitch >= 0 ? '+' : ''}${pitch.toFixed(1)}°`;
  if (anglesText !== _camCache.angles) {
    _camCache.angles = anglesText;
    camAnglesEl.textContent = anglesText;
  }

  const agl = Math.max(0, y - surfaceHeightAt(x, z, y - 1.7));
  const fovText = `${camera.fov.toFixed(0)}° · ${agl.toFixed(1)}m`;
  if (fovText !== _camCache.fov) {
    _camCache.fov = fovText;
    camFovEl.textContent = fovText;
  }

  const modeText = walk.active ? (walk.flying ? 'Fly' : 'Walk') : 'Orbit';
  if (modeText !== _camCache.mode) {
    _camCache.mode = modeText;
    camModeEl.textContent = modeText;
  }
}

function buildPythonRenderCmd() {
  const { x, y, z } = camera.position;
  camera.getWorldDirection(_camDir);
  const { hour, weather } = atmosphere.state;
  const sky = (hour >= 7.0 && hour < 17.5)
    ? 'day'
    : ((hour >= 5.5 && hour < 7.0) || (hour >= 17.5 && hour < 19.8) ? 'blue' : 'night');
  const pos = `${x.toFixed(1)},${y.toFixed(1)},${z.toFixed(1)}`;
  const dir = `${_camDir.x.toFixed(3)},${_camDir.y.toFixed(3)},${_camDir.z.toFixed(3)}`;
  const fov = camera.fov.toFixed(0);
  const tag = `${weather}-${sky}`;
  const args = `--sky ${sky} --pos ${pos} --dir ${dir} --fov ${fov} --tag ${tag}`;
  const cyclesArgs = animeStyle.isEnabled()
    ? `--anime --sky ${sky} --hour ${hour.toFixed(2)} --weather ${weather} --pos ${pos} --dir ${dir} --fov ${fov} --tag anime-${tag}`
    : args;
  return [
    `python3 streets/native/render_threert.py ${args}`,
    `python3 streets/native/render_cycles.py ${cyclesArgs}`,
  ].join('\n');
}

function getCameraTelemetry() {
  camera.getWorldDirection(_camDir);
  const target = walk.active
    ? camera.position.clone().addScaledVector(_camDir, 45)
    : controls.target.clone();
  return {
    position: [
      Number(camera.position.x.toFixed(2)),
      Number(camera.position.y.toFixed(2)),
      Number(camera.position.z.toFixed(2)),
    ],
    target: [
      Number(target.x.toFixed(2)),
      Number(target.y.toFixed(2)),
      Number(target.z.toFixed(2)),
    ],
    dir: [
      Number(_camDir.x.toFixed(4)),
      Number(_camDir.y.toFixed(4)),
      Number(_camDir.z.toFixed(4)),
    ],
    fov: Number(camera.fov.toFixed(2)),
    aspect: Number(camera.aspect.toFixed(4)),
    hour: Number(atmosphere.state.hour.toFixed(2)),
    weather: atmosphere.state.weather,
    intensity: Number(atmosphere.state.intensity.toFixed(2)),
    renderCmd: buildPythonRenderCmd(),
  };
}

async function copyTextToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  document.execCommand('copy');
  ta.remove();
}

if (copyPyCmdBtn) {
  let resetTimer = null;
  copyPyCmdBtn.addEventListener('click', async () => {
    const cmd = buildPythonRenderCmd();
    try {
      await copyTextToClipboard(cmd);
      copyPyCmdBtn.textContent = 'Copied ✓';
      copyPyCmdBtn.classList.add('is-copied');
      showToast('Copied ThreeRT & Cycles render commands');
      clearTimeout(resetTimer);
      resetTimer = setTimeout(() => {
        copyPyCmdBtn.textContent = 'Copy Python Render Cmd';
        copyPyCmdBtn.classList.remove('is-copied');
      }, 1800);
    } catch (err) {
      console.error('Failed to copy Python command', err);
      showToast('Clipboard copy failed');
    }
  });
}

function setPanelCollapsed(panelEl, toggleBtn, collapsed) {
  if (!panelEl || !toggleBtn) return;
  panelEl.classList.toggle('is-collapsed', collapsed);
  toggleBtn.textContent = collapsed ? '+' : '−';
  toggleBtn.setAttribute('aria-expanded', String(!collapsed));
  toggleBtn.title = collapsed ? 'Expand panel' : 'Collapse panel';
}

function bindPanelCollapse(panelEl, toggleBtn) {
  if (!panelEl || !toggleBtn) return;
  toggleBtn.addEventListener('click', () => {
    const next = !panelEl.classList.contains('is-collapsed');
    setPanelCollapsed(panelEl, toggleBtn, next);
  });
}
const isDevBuild = Boolean(import.meta.env?.DEV);
if (mainPanelEl && !isDevBuild) {
  mainPanelEl.hidden = true;
  mainPanelEl.style.display = 'none';
} else {
  bindPanelCollapse(mainPanelEl, panelToggleBtn);
}
bindPanelCollapse(envPanelEl, envToggleBtn);

// Start collapsed when embedded inside a ComfyUI node so the 3D canvas gets full breathing room
if (isComfyEmbed) {
  setPanelCollapsed(mainPanelEl, panelToggleBtn, true);
  setPanelCollapsed(envPanelEl, envToggleBtn, true);
}

// ------------------------------------------------------------------ ComfyUI postMessage & BroadcastChannel bridge
const townSyncChannel =
  typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel('bw-town-sync') : null;

async function handleTownBridgeMessage(msg, reply) {
  if (!msg || typeof msg !== 'object' || typeof msg.type !== 'string') return;

  if (msg.type === 'bw:ping') {
    reply({ type: 'bw:pong', requestId: msg.requestId ?? null, name: getActiveTownSpec().name });
  } else if (msg.type === 'bw:applyTownSpec') {
    const res = await applyTownSpec(msg.spec, msg.options ?? {});
    if (res && !res.skipped) {
      reply({
        type: 'bw:specApplied',
        requestId: msg.requestId ?? null,
        rebuiltGeometry: Boolean(res?.rebuiltGeometry),
        name: res?.spec?.name ?? '',
      });
    }
  } else if (msg.type === 'bw:toggleWalk') {
    walk.toggle();
  } else if (msg.type === 'bw:setPhotoMode') {
    setPhotoMode(Boolean(msg.enabled), { showHint: false });
  } else if (msg.type === 'bw:setMeshlets') {
    setMeshletMode(Boolean(msg.enabled), { announce: false });
  } else if (msg.type === 'bw:applyView' && typeof msg.view === 'string') {
    applyView(msg.view);
  } else if (msg.type === 'bw:getCameraTelemetry') {
    const telemetry = getCameraTelemetry();
    reply({
      type: 'bw:cameraTelemetry',
      requestId: msg.requestId ?? null,
      telemetry,
    });
  } else if (msg.type === 'bw:copyRenderCmd') {
    const cmd = buildPythonRenderCmd();
    try {
      await copyTextToClipboard(cmd);
      showToast('Copied ThreeRT & Cycles render commands');
    } catch {
      // Caller also receives renderCmd directly
    }
    reply({
      type: 'bw:renderCmd',
      requestId: msg.requestId ?? null,
      renderCmd: cmd,
    });
  }
}

window.addEventListener('message', (event) => {
  handleTownBridgeMessage(event.data, (payload) => {
    if (window.parent && window.parent !== window) {
      window.parent.postMessage(payload, '*');
    }
  });
});

if (townSyncChannel) {
  townSyncChannel.addEventListener('message', (event) => {
    handleTownBridgeMessage(event.data, (payload) => {
      townSyncChannel.postMessage(payload);
    });
  });
  window.addEventListener('beforeunload', () => {
    townSyncChannel.postMessage({ type: 'bw:viewportClosed' });
  });
}

// ------------------------------------------------------------------ loop
let lastFrame = 0;
let dirtyFrames = 3;
let lastRenderedAt = 0;
const _lastCamPos = new THREE.Vector3(NaN, NaN, NaN);
const _lastCamQuat = new THREE.Quaternion(NaN, NaN, NaN, NaN);
let _lastCamFov = NaN;
let _lastCamAspect = NaN;
let _lastAtmosSig = '';
let _lastSceneVersion = '';
let _lastHudWalkActive = null;
let _lastHudFlying = null;

function markDirty(frames = 2) {
  dirtyFrames = Math.max(dirtyFrames, frames);
}

controls.addEventListener('change', () => markDirty(2));
window.addEventListener('focus', () => markDirty(1));
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) markDirty(2);
});

function updateTween(now) {
  if (!tween) return;
  const progress = Math.min((now - tween.started) / tween.duration, 1);
  const eased = 1 - Math.pow(1 - progress, 3);
  camera.position.lerpVectors(tween.fromPosition, tween.toPosition, eased);
  controls.target.lerpVectors(tween.fromTarget, tween.toTarget, eased);
  controls.update();
  markDirty(2);
  if (progress >= 1) {
    tween = null;
    walk.enter({ lock: false, preserveHeight: true });
  }
}

function resize() {
  const width = Math.max(1, viewer.clientWidth);
  const height = Math.max(1, viewer.clientHeight);
  camera.aspect = width / height;
  const activeSpec = getActiveTownSpec();
  if (activeSpec.camera?.usePhysicalLens) {
    camera.fov = focalMmToVerticalFovDeg(activeSpec.camera.focalMm, camera.aspect);
  }
  camera.updateProjectionMatrix();
  renderer.setSize(width, height, false);
  markDirty(2);
}

function animateFrame(now) {
  if (document.hidden || tour.stepping) {
    lastFrame = now;
    return;
  }

  const dt = lastFrame ? Math.min((now - lastFrame) / 1000, 0.1) : 0;
  lastFrame = now;
  if (tour.active) {
    tour.update(now);
  } else if (walk.active) {
    // OrbitControls.update() re-aims the camera at its stale target, so it
    // stays parked until the walk ends.
    walk.update(dt);
  } else {
    updateTween(now);
    controls.update();
  }
  if (!walk.active && !tour.active) {
    const minOrbitY = surfaceHeightAt(camera.position.x, camera.position.z, camera.position.y - 0.8, 0.25) + 0.8;
    if (camera.position.y < minOrbitY) camera.position.y = minOrbitY;
  }

  const camMoved =
    _lastCamPos.distanceToSquared(camera.position) > 1e-8 ||
    Math.abs(_lastCamQuat.dot(camera.quaternion)) < 0.9999999 ||
    Math.abs(_lastCamFov - camera.fov) > 1e-4 ||
    Math.abs(_lastCamAspect - camera.aspect) > 1e-4;

  const atmosSig = `${atmosphere.state.hour.toFixed(3)}|${atmosphere.state.weather}|${atmosphere.state.intensity.toFixed(3)}`;
  const sceneVersion = `${currentGeomSig}|${placed.length}`;
  const hasAmbientSkyMotion =
    atmosphere.state.weather === 'clear' || atmosphere.state.weather === 'cloudy';
  const hasContinuousAnim =
    hasAmbientSkyMotion ||
    atmosphere.state.playing ||
    atmosphere.state.weather === 'rain' ||
    atmosphere.state.weather === 'snow' ||
    Boolean((roadTraffic?.hasVisibleCars ?? roadTraffic?.hasCars) && roadTraffic.group.visible);

  const shadowPending = atmosphere.needsShadowUpdate();
  const hasPendingLazy = (streetGroup?.userData?.cullStats?.pendingLazyBuilds ?? 0) > 0;
  const meshletPending = meshlets.hasPendingWork();
  let needsRender =
    tour.active ||
    dirtyFrames > 0 ||
    camMoved ||
    Boolean(tween) ||
    shadowPending ||
    hasPendingLazy ||
    meshletPending ||
    atmosSig !== _lastAtmosSig ||
    sceneVersion !== _lastSceneVersion;

  if (!needsRender && hasContinuousAnim) {
    // Keep rain/snow/time-lapse smooth, but render idle clear skies at a gentle
    // 20 fps so cloud drift stays alive without burning the GPU on static frames.
    const ambientSkyOnly = hasAmbientSkyMotion &&
      atmosphere.state.weather !== 'rain' &&
      atmosphere.state.weather !== 'snow' &&
      !atmosphere.state.playing;
    const minIntervalMs = document.hasFocus() ? (ambientSkyOnly ? 50 : 0) : 150;
    if (now - lastRenderedAt >= minIntervalMs) {
      needsRender = true;
    }
  }

  if (!needsRender && !pendingAtmosInteractive && !pendingAtmosFinal) {
    if (isDevEnv && devFpsEl && fpsWindowStart && now - fpsWindowStart >= 450) {
      devFpsEl.textContent = lastActiveFps > 0 ? `IDLE (${lastActiveFps} FPS)` : 'IDLE';
      fpsFrameCount = 0;
      fpsWindowStart = now;
    }
    return;
  }

  if (pendingAtmosFinal) {
    pendingAtmosFinal = false;
    pendingAtmosInteractive = false;
    atmosphere.applyAtmosphere({ forceEnv: true, interactive: false });
  } else if (pendingAtmosInteractive) {
    pendingAtmosInteractive = false;
    atmosphere.applyAtmosphere({ forceEnv: false, interactive: true });
  }

  roadTraffic?.update(dt, camera, atmosphere.getGlowFactor(), atmosphere.getWetness());
  atmosphere.update(now);
  if (atmosphere.state.playing) {
    updateTimeDial(atmosphere.state.hour);
  }
  if (!fogEnabled && scene.fog) {
    scene.fog.near = 1e8;
    scene.fog.far = 1e9;
  }
  if (camMoved || walk.active !== _lastHudWalkActive || walk.flying !== _lastHudFlying) {
    updateCameraHud();
    _lastHudWalkActive = walk.active;
    _lastHudFlying = walk.flying;
  }
  if (Math.abs(BASE_PIXEL_RATIO - activePixelRatio) > 0.01) {
    activePixelRatio = BASE_PIXEL_RATIO;
    renderer.setPixelRatio(activePixelRatio);
    const width = Math.max(1, viewer.clientWidth);
    const height = Math.max(1, viewer.clientHeight);
    renderer.setSize(width, height, false);
  }
  const bakingShadows = shadowPending;
  if (camMoved || bakingShadows || sceneVersion !== _lastSceneVersion || hasPendingLazy) {
    const cullStats = updateStreetCulling(streetGroup, camera, {
      shadowBakeTier0: bakingShadows,
      occluderBoxes: getHeroOccluderBoxes(),
      tier1Dist: 220,
      tier2Dist: 95,
    });
    if (cullStats?.pendingLazyBuilds > 0 || cullStats?.builtLazyCount > 0) {
      if (cullStats.builtLazyCount > 0 && !cullStats.pendingLazyBuilds) {
        atmosphere.requestShadowUpdate();
      }
      markDirty(2);
    }
    updatePlacedMeshCulling(camera, bakingShadows);
  }
  meshlets.stepWarmup(6.0);
  updateBloomStrength();
  postProcessing.render();
  if (!animateFrame._lastMeshletHudAt || now - animateFrame._lastMeshletHudAt >= 350) {
    animateFrame._lastMeshletHudAt = now;
    updateMeshletHud();
  }
  if (isDevEnv && devFpsEl) {
    if (!fpsWindowStart) fpsWindowStart = now;
    fpsFrameCount += 1;
    const elapsed = now - fpsWindowStart;
    if (elapsed >= 400) {
      lastActiveFps = Math.round((fpsFrameCount * 1000) / elapsed);
      devFpsEl.textContent = `${lastActiveFps} FPS`;
      fpsFrameCount = 0;
      fpsWindowStart = now;
    }
  }
  if (bakingShadows) {
    dirtyFrames = Math.max(dirtyFrames, 1);
  }

  _lastCamPos.copy(camera.position);
  _lastCamQuat.copy(camera.quaternion);
  _lastCamFov = camera.fov;
  _lastCamAspect = camera.aspect;
  _lastAtmosSig = `${atmosphere.state.hour.toFixed(3)}|${atmosphere.state.weather}|${atmosphere.state.intensity.toFixed(3)}`;
  _lastSceneVersion = sceneVersion;
  lastRenderedAt = now;
  if (dirtyFrames > 0) dirtyFrames -= 1;
}

function updatePlacedMeshCulling(cam, forceVisible = false) {
  const ex = cam.position.x;
  const ey = cam.position.y;
  const ez = cam.position.z;
  const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(cam.fov * 0.5));
  // Skip meshes smaller than ~0.75% of screen height when > 28 m away.
  const minRatioSq = 0.0075 * 0.0075 * tanHalfFov * tanHalfFov;
  for (let i = 0; i < placed.length; i += 1) {
    const entry = placed[i];
    if (!entry || entry.hidden || !entry._cullMeshes) continue;
    const list = entry._cullMeshes;
    for (let j = 0; j < list.length; j += 1) {
      const item = list[j];
      if (forceVisible) {
        item.mesh.visible = true;
        continue;
      }
      const dx = item.cx - ex;
      const dy = item.cy - ey;
      const dz = item.cz - ez;
      const distSq = dx * dx + dy * dy + dz * dz;
      if (distSq <= 28.0 * 28.0) {
        item.mesh.visible = true;
        continue;
      }
      item.mesh.visible = item.radius * item.radius >= distSq * minRatioSq;
    }
  }
}

function getHeroOccluderBoxes() {
  const out = [];
  for (const entry of placed) {
    if (!entry || entry.hidden || !entry.group || !entry.group.visible) continue;
    if (!entry._occluderBoxes) {
      entry.group.updateMatrixWorld(true);
      const baseY = entry.group.position.y;
      const candidates = [];
      entry.group.traverse((obj) => {
        if (!obj.isMesh || !obj.visible || !obj.castShadow || !obj.geometry) return;
        if (!obj.geometry.boundingBox) obj.geometry.computeBoundingBox();
        if (!obj.geometry.boundingBox) return;
        const box = obj.geometry.boundingBox.clone().applyMatrix4(obj.matrixWorld);
        const sx = box.max.x - box.min.x;
        const sy = box.max.y - box.min.y;
        const sz = box.max.z - box.min.z;
        // Keep tall opaque tower cores; ignore flat podium slabs (>165 m) or low canopies (<16 m).
        if (sy < 16 || sx < 10 || sz < 10 || sx > 165 || sz > 165) return;
        box.min.x += sx * 0.18;
        box.max.x -= sx * 0.18;
        box.min.z += sz * 0.18;
        box.max.z -= sz * 0.18;
        box.min.y = Math.max(box.min.y, baseY + 8.0);
        box.max.y -= sy * 0.08;
        const nx = box.max.x - box.min.x;
        const ny = box.max.y - box.min.y;
        const nz = box.max.z - box.min.z;
        if (nx > 4 && ny > 8 && nz > 4) {
          candidates.push({ box, vol: nx * ny * nz });
        }
      });
      candidates.sort((a, b) => b.vol - a.vol);
      entry._occluderBoxes = candidates.slice(0, 6).map((c) => c.box);
    }
    for (let i = 0; i < entry._occluderBoxes.length; i += 1) {
      out.push(entry._occluderBoxes[i]);
    }
  }
  return out;
}

window.addEventListener('resize', resize);

// ------------------------------------------------------------------ start
function renderTourFrame(simMs) {
  atmosphere.update(simMs);
  if (!fogEnabled && scene.fog) {
    scene.fog.near = 1e8;
    scene.fog.far = 1e9;
  }
  updateStreetCulling(streetGroup, camera, {
    shadowBakeTier0: false,
    occluderBoxes: getHeroOccluderBoxes(),
    tier1Dist: 220,
    tier2Dist: 95,
  });
  updatePlacedMeshCulling(camera, false);
  updateBloomStrength();
  postProcessing.render();
}

const tour = createCinematicTour({
  camera,
  controls,
  walk,
  atmosphere,
  placed,
  renderer,
  canvas: renderer.domElement,
  renderNow: renderTourFrame,
  syncEnvUI,
  markDirty,
});
Object.assign(window.__playground, {
  addModel,
  removeEntry,
  applyView,
  applyTownSpec,
  getCameraTelemetry,
  setAnimeMode,
  setMeshletMode,
  isMeshletMode: () => meshlets.isEnabled(),
  setPhotoMode,
  isPhotoMode: () => photoMode,
  walk,
  tour,
  playStackSunsetTour: (opts) => tour.playStackSunsetTour(opts),
});
beginBootStep('4/4 · 编译着色器并渲染首帧画面', 92);
await nextPaint();
renderEnvControls();
const wantRealistic =
  urlParams.get('anime') === '0' ||
  urlParams.get('style') === 'pbr' ||
  urlParams.get('style') === 'realistic';
setAnimeMode(!wantRealistic);
atmosphere.applyAtmosphere({ forceEnv: true, deferShadow: true });
syncEnvUI();
renderPlaced();
const startView = resolvePresetView('street');
camera.position.copy(startView.position);
controls.target.copy(startView.target);
controls.update();
currentCamSig = JSON.stringify(DEFAULT_TOWN_SPEC.camera);
viewButtons.forEach((button) => button.classList.toggle('is-active', button.dataset.view === 'street'));
walk.enter({ lock: false, preserveHeight: false });
resize();
updateCameraHud();
updateStreetCulling(streetGroup, camera, {
  shadowBakeTier0: false,
  occluderBoxes: getHeroOccluderBoxes(),
  tier1Dist: 220,
  tier2Dist: 95,
});

// Render the very first visible 3D frame NOW (< 2s!) and bake directional shadows on Frame 2
updateBloomStrength();
postProcessing.render();
atmosphere.requestShadowUpdate();
markDirty(2);
finishBootStep(100);
const firstFrameMs = Math.round(performance.now() - bootStartMs);
console.log(`[boot] ★ First 3D frame rendered in ${firstFrameMs} ms`);
window.__firstFrameMs = firstFrameMs;

bootCompleted = true;
loadingCard.classList.add('is-hidden');
renderer.setAnimationLoop(animateFrame);
setStatus(`Ready (${(firstFrameMs / 1000).toFixed(2)}s) · streaming details…`);

// Stream remaining town districts + flagship buildings + rail/road vehicles in the background
// with live non-blocking step progress in #stream-hud (never freezing or covering the viewport).
async function runPostBootStreaming() {
  const myStreamToken = streetStreamToken;
  const batches = streetGroup?.userData?.deferredBatches ?? [];
  if (batches.length > 0) {
    updateStreamTask('districts', {
      label: '周边街区几何',
      stateText: `0/${batches.length}`,
      progress: 0.05,
    });
  }

  // Register upcoming hero building tasks upfront so total progress % is accurate from the start.
  // Use the exact plot keys addModel() will update; a mismatched placeholder can never finish.
  const requestedModelId = !initialComfySpec ? urlParams.get('model') : null;
  const stackPlot = DEFAULT_TOWN_SPEC.plots.placements.find((pl) => pl.model === 'stack')?.plot ?? 0;
  const housePlot = DEFAULT_TOWN_SPEC.plots.placements.find((pl) => pl.model === 'house')?.plot ?? 9;
  if (!initialComfySpec) {
    if (requestedModelId) {
      const requested = MODELS.find((m) => m.id === requestedModelId) ?? MODELS[0];
      updateStreamTask(`model_${requested.id}_0`, { label: `主楼 ${requested.label}`, stateText: '排队中', progress: 0 });
    } else {
      updateStreamTask(`model_stack_${stackPlot}`, { label: '主楼 The Stack', stateText: '排队中', progress: 0 });
      updateStreamTask(`model_house_${housePlot}`, { label: '主楼 Highrise House', stateText: '排队中', progress: 0 });
    }
  }
  updateStreamTask('vehicles_glb', { label: '街巷车辆 GLB 模型', stateText: '加载 4 款车型…', progress: 0.15 });
  updateStreamTask('metro', { label: '高架 5500 系电车', stateText: '排队中', progress: 0 });
  updateStreamTask('traffic', { label: '动态道路车流', stateText: '排队中', progress: 0 });

  const vehiclesWarmPromise = loadCleanVehicles().then((protos) => {
    updateStreamTask('vehicles_glb', {
      label: '街巷车辆 GLB 模型',
      stateText: protos ? '✓ 4 款车型就绪' : '跳过',
      progress: 1,
      done: true,
    });
    return protos;
  });

  // Allow Frame 2's initial street shadow to bake first, then coalesce all intermediate streaming shadow bakes
  await nextPaint();
  _bootStreamingActive = true;

  // Kick off hero GLB network downloads in parallel right away while Stage 2 procedural batches stream 1/frame
  let heroPromise;
  if (initialComfySpec) {
    heroPromise = applyTownSpec(initialComfySpec);
  } else if (requestedModelId) {
    const requested = MODELS.find((model) => model.id === requestedModelId) ?? MODELS[0];
    heroPromise = addModel(requested.id, { focus: false, plotIndex: 0 });
  } else {
    // Kick off both network fetches concurrently, then instantiate sequentially across frames
    const stackCfg = MODELS.find((m) => m.id === 'stack');
    const houseCfg = MODELS.find((m) => m.id === 'house');
    if (stackCfg) loadAsset(stackCfg);
    if (houseCfg) loadAsset(houseCfg);
    heroPromise = (async () => {
      await addModel('stack', { focus: false, plotIndex: stackPlot });
      await nextPaint();
      await addModel('house', { focus: false, plotIndex: housePlot });
    })();
  }

  // Run deferred neighborhood geometry 1 slice per animation frame
  for (let i = 0; i < batches.length; i++) {
    await nextPaint();
    if (myStreamToken !== streetStreamToken) break;
    const batch = batches[i];
    updateStreamTask('districts', {
      label: batch.label,
      stateText: `${i + 1}/${batches.length}`,
      progress: (i + 0.35) / batches.length,
    });
    if (i === batches.length - 1) {
      await vehiclesWarmPromise;
    }
    await nextPaint();
    if (myStreamToken !== streetStreamToken) break;
    const batchRes = batch.run();
    if (batchRes?.extendedMaterials) {
      meshlets.ensureCompatibleMaterials(streetGroup);
      atmosphere.registerStreetMaterials(streetGroup.userData.mats);
      animeStyle.registerStreetGroup(streetGroup);
      atmosphere.applyAtmosphere();
      syncPlotFillers();
    }
    meshlets.registerVehicleImpostors(streetGroup.userData?.parkedCarsController);
    const postBatchStats = updateStreetCulling(streetGroup, camera, {
      shadowBakeTier0: i === batches.length - 1,
      occluderBoxes: getHeroOccluderBoxes(),
      tier1Dist: 220,
      tier2Dist: 95,
    });
    if (postBatchStats?.pendingLazyBuilds > 0) {
      markDirty(2);
    }
    if (i === batches.length - 1) {
      _surfIndexEpoch += 1;
      atmosphere.registerLampSpots(streetGroup.userData.lampSpots);
      atmosphere.applyAtmosphere({ deferShadow: _bootStreamingActive });
      requestCoalescedShadowUpdate();
      updateStreamTask('districts', {
        label: '周边商业与住宅街区',
        stateText: `✓ ${batches.length}/${batches.length}`,
        progress: 1,
        done: true,
      });
    }
    markDirty(2);
  }

  await Promise.all([heroPromise, vehiclesWarmPromise]);
  await nextPaint();
  await Promise.all([syncMetroTrain(), syncRoadTraffic()]);
  _bootStreamingActive = false;
  if (_deferredBootShadow) {
    _deferredBootShadow = false;
    atmosphere.requestShadowUpdate();
    markDirty(2);
  }
  setStatus(`Ready · 首帧 ${(firstFrameMs / 1000).toFixed(2)}s`);
}

runPostBootStreaming();

if (urlParams.get('tour') === 'stack_sunset') {
  tour.playStackSunsetTour({
    record: urlParams.get('record') === '1',
    frames: urlParams.get('frames') === '1',
    fps: Number(urlParams.get('fps') || 60),
    upload: urlParams.get('upload') || null,
    download: urlParams.get('download') === '1',
  });
}

if (window.parent && window.parent !== window) {
  window.parent.postMessage({ type: 'bw:viewportReady' }, '*');
}
if (townSyncChannel) {
  townSyncChannel.postMessage({ type: 'bw:viewportReady', name: getActiveTownSpec().name });
}
