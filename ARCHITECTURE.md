# street-web Architecture & Visual Roadmap

## 1. Current Architecture Overview

`street-web` is a dual-pipeline procedural Japanese townscape and 1:1 architectural playground:

- **Real-time WebGPU Frontend (`main.js`, `far-city-shader.js`, `road-traffic.js`, Three.js r187 WebGPU / TSL)**
  - Deterministic procedural district generation (flagship *Shotengai* promenade + 6 *ikkodate* residential archetypes + 9 civic plots for 1:1 landmark GLBs).
  - **48.49 km² Universal-LOD Metropolitan Far-City Pipeline (`share/street.js`, `far-city-shader.js`, `atmosphere.js`, `~230 ms` build)**:
    - **1:1 SSOT Universal On-Demand Close-Up 3D Detail (`133` dynamic LOD sectors covering the entire `48.49 km²` footprint)**:
      - **Ring 1 (`<= 920 m`)**: Dynamic `384 m / 96 m` sectors (`3,531` near buildings) positioned via exact Coons transfinite curved block mapping (`makeCellPointFn` + `hitsArterialRoad`, `0 / 4,753` road overlaps) that upgrade 1:1 in height (`targetH`-matched 2F/3F *ikkodate*, *shotengai*, and *mansion* eaves) to full 3D Japanese architecture, pocket parks, and parked cars within `195 m`.
      - **Ring 2 (`920 m .. 4,250 m`, `8.36 km × 7.40 km`, `16,530` amalgamated parcels visually subdivided into `54,546` streetfront frontages + `483` stepped skyline towers across 11 `駅前副都心` + 4 suburban elevated rail stations)**: `10×10` frustum-culled spatial Far-Shell tiles (`83` active lazy tiles, `farShellDrawCalls = 174`, `0 / 17,620` road overlaps). Low-poly proxies and high-poly 3D details share a strict Single-Source-of-Truth (`farTileParcels` + `placeDetailedSkylineTower` + color-matched `mansionPalette` `0..10` + matched rooftop mechanical penthouses, median top-Y delta `0.78 m`) with full nighttime illumination (`8,560` outer/core `lampSpots`, `4,478` distant lamp/beacon diamonds across `83 / 83` tiles, 3D parallax lit horizontal ribbon windows, lit 1F shopfronts, Japanese fascia/sleeve signage, rooftop aviation beacons, and viewer-following `64 m`-snapped directional shadow frustum in `atmosphere.js`). Approaching **any** tile (`<= 255 m`) lazily expands its `96 m` sub-chunks and upgrades nearby blocks (`<= 195 m`) to full 3D buildings with anime ink outlines (`skipAnimeGBuf = false`), then collapses & disposes cleanly (`> 295 m`, including occluded sectors) when leaving.
    - **Conformal Terrain-Snapped Curved Block Pads, Meandering Rural Roads & 3D-Pitched S-Curve Railway (`share/street.js`)**: Outer roads apply a bijective multi-frequency meandering warp (`ruralRoadWarp`, fading smoothly to `0` at the core perimeter) rendered via Catmull-Rom polylines (`54,828` road tris), paired with `3×3` Coons transfinite terrain-snapped block ground aprons (`sprawl_conformal_block_pads`, `43,857` verts, `0` road encroachments, `0` floating verts). The elevated railway (`distant_railway_viaduct`) extends out of `fromX`/`toX` with a $C^2$-continuous quintic ramp into a sweeping large-radius S-curve (`RAIL_S_AMP = 280 m`, `RAIL_S_NORTH_BIAS = -85 m`, `λ = 4,600 m`, $R_{\min} \approx 1,910\text{ m}$), 5-tap smoothed vertical grade (`evalRailDeckY`) with 3D longitudinal pitch (`rz`), and road-avoiding pier placement (`resolveRoadClearPierX`, `0` piers on roads).
    - **Branchless Dual-Mode Unlit Analytical TSL Shader (`far-city-shader.js` v4) & Selective G-Buffer Isolation (`anime-style.js`)**: All distant Far-Shell proxies run unlit `THREE.MeshBasicMaterial` (`lights = false`, `fog = false`) with streak-free corner-aligned `11.6 m` horizontal ribbon windows (`applyFarUnlitFacadeShader`, zero diagonal reflection stripes), while `AnimePostNode.updateBefore` skips `distant_town_sprawl_static` and coarse `skipAnimeGBuf` proxies in O(1) while rendering crisp anime ink outlines on all upgraded close-up 3D `detailGroup` meshes.
  - Distance-based dynamic streaming to control draw calls, meshopt-compressed GLB loading, and alpha-blended glass + emissive night lamp panels.
  - Interactive camera presets (`Street`, `Shotengai`, `Mall View`, `Overview`), first-person `Walk` / `Fly` mode, 24-hour sun/sky cycle, and atmosphere toggles (`Cel-Anime`, `Light Bloom`, `Distance Fog`, `Rain`).
- **Shared Procedural & Asset Layer (`share/`)**
  - Shared street layout, Japanese building generators (`share/japanese-buildings.js`), procedural textures (`share/japanese-textures.js`), kei-vehicles (`share/kei-vehicles.js`), and depth/stream helpers (`share/depth-layer.js`, `share/export_street_stream.mjs`).
- **Offline Path-Traced / Ray-Traced Pipeline (`streets/native/`)**
  - `render_cycles.py` (Blender Cycles) and `render_threert.py` (ThreeRT) accept camera `POS`, `DIR`, `FOV`, and `--sky` parameters exported directly from the browser HUD to render high-sample offline stills/frames.

---

## 2. Target Visual & Atmosphere Goals

To bridge the gap between the current stylized real-time preview and cinematic 3D/Web benchmarks (both **real-time atmospheric WebGPU scenes** and **offline 4K path-traced loops**), the project targets the following milestones:

### A. Real-Time WebGPU Rendering Goals (Interactive Browser)

> **Layout Constraint**: Preserve all existing street widths, road curves, and 9-plot urban dimensions unchanged. Focus visual upgrades strictly on anime shading/color grading, multi-scale optical bloom/halation, vehicle lighting, wet-ground reflections, and architectural/house micro-details.

1. **Anime Visual Identity, Color Grading & Multi-Scale Bloom (`Cel-Anime` Core)**
   - Upgrade architectural surfaces from soft washed-out gouache gradients to crisp anime cel-shaded light/shadow steps with clean sky/sunset rim highlights and rich hand-drawn crease/silhouette ink lines.
   - Shift color grading toward high-contrast anime palettes: vibrant cerulean/indigo/cobalt shadows (never muddy gray-purple) paired with vivid golden-amber interior windows, lanterns, and shop signage.
   - Integrate multi-octave HDR mipmap bloom directly into the `Cel-Anime` post-processing composite alongside warm film halation so lamps, signage, and vehicle lights emit soft, dreamy anime glow (`泛光`).
2. **Vehicle Headlight & Taillight Bloom (`road-traffic.js` & Parked Kei-Cars)**
   - Register moving GLB vehicles (`r32`, `fc3s`, `century`) and elevated trains into the `Cel-Anime` pipeline with dedicated HDR emissive headlamp (`warm-white`) and taillamp (`ruby-crimson`) materials.
   - Add soft additive headlamp volumetric beams, optical lamp halo flares, and forward/rear asphalt light pools that stretch across wet roads at dusk, night, and rain.
3. **House & Building Architectural Micro-Details (`share/japanese-buildings.js`)**
   - Enrich existing residential houses (*ikkodate*) and street frontages *without altering street or lot dimensions*: protruding window drip sills (`水切り`), roll-up storm shutter boxes (`シャッターボックス`), 1F security lattices (`面格子`), masonry gate piers with warm pier-cap lanterns (`門灯`), stepping stones (`飛び石`), clustered terracotta potted plants (`鉢植え`), parked *mamachari* bicycles, electric meter boxes, and recessed Genkan soffit downlights.
4. **Rain & Post-Rain Wet Street Light Reflections**
   - Keep full-street wet sheen during active rainfall while adding puddle roughness/reflection contrast so streetlights, shop neon, car taillights, and twilight sky colors reflect and shimmer across wet asphalt and granite pavers.
5. **First-Person Camera Feel (`Walk` Mode) & Ambient Audio**
   - Enhance the eye-level walk experience with subtle camera motion/post-processing polish and optional Web Audio API ambient soundscapes (rain, train pass-by, night breeze).

### B. Offline Path-Traced Goals (`streets/native/`)

1. **4K Loop & Hero Shot Pipeline**
   - Extend `render_cycles.py` / `render_threert.py` to support deterministic frame-range camera/traffic/train/rain animation exports for seamless 4K loops.
2. **Anti-Flicker & Denoising Tuning**
   - Stabilize multi-light sampling (light tree / clamping balance + OpenImageDenoise temporal/frame stability) to avoid specular/emissive fireflies and light-clamping flicker in night rain shots.

---

## 3. Tree Rendering & Visual References

### A. Procedural Street Trees (`share/japanese-buildings.js`)
- `buildBotanicalCrownGeometry` builds foliage from overlapping sculpted lobes instead of intersecting cutout cards: broadleaf crowns place 7–12 golden-angle shell tufts around a central mass, with 16 / 36 two-triangle folded leaf diamonds breaking up the silhouette.
- Macro-crown normals are lifted upward and blended with perturbed lobe normals so adjacent tufts catch separate cel highlights. Exported prototypes (`PROTO_LEAF_CROWN_RICH/LITE`, `PROTO_PINE_*`, `PROTO_SHRUB_ROSETTE`, `PROTO_HEDGE_FRINGE`) are reused for avenue trees, shrubs, and hedges.

### B. Camera-Facing Volumetric Tuft Billboards (`share/tree-crowns.js`)
Runtime replacement of the highrise GLB crowns (`replaceHighriseTreeCrowns`, called from `main.js`), using our own **Normal-Transferred Volumetric Tuft-Billboard** implementation. This was derived locally in `forest-scene` (`src/trees.js`, commit `d7e655d`) from Galad's visual demo — the X post itself does **not** publish the implementation:
- Trunk clustering identifies each tree and removes its triangles from the original `Tree_Canopy` mesh (non-tree foliage is preserved as `Tree_Canopy_Shrubs`); branch-connected sub-crowns are fitted to the original bounds and reattached to the source trunk via `Tree_Branches_Anime` (`CatmullRomCurve3` + parallel-transport tubes).
- Each leaf-cluster card stores a 3D anchor plus `aSprayOffset = (x, y, roll)`. The TSL `positionNode` (`getLeafClusterAssets`) expands each card along camera right/up from `cameraWorldMatrix`, so every tuft stays full from **every viewing angle** with no edge-on thinning.
- A 512×512 procedural gouache leaf-cluster texture (`Tree_Leaf_Cluster_Gouache` / `_Alpha`, four paint-dab layers, RGB dilation to prevent mipmap halos) supplies alpha-cutout detail; `Tree_Foliage_Anime` uses `alphaTest 0.40`, `maskNode`, `normalViewGeometry`, vertex colors, and `animeCutoutFoliage: true` so `anime-style.js` shades the crown through its gouache foliage cel and G-Buffer path rather than as flat 2D stickers.

### C. External References
| Reference | Link | Used for |
|---|---|---|
| Galad (`@im_galad`) — Procedural NPR Stylized Trees | <https://x.com/im_galad/status/2134783538012578254> | **Visual/effect reference only** (Godot demo video; no implementation write-up). Follow-up "works at most viewing angles": <https://x.com/im_galad/status/2134788249294192920>. Our camera-facing billboards + transferred macro-normals were implemented locally in `forest-scene` (`src/trees.js`, `ARCH.md:49`, `README.md:5`, commit `d7e655d`) and ported to `share/tree-crowns.js`. Saved thumbnails: `forest-scene/references/im_galad/`. |
| Protopop Games — *Cozy Country* | <https://x.com/protopop/status/2065613107729145977> | Forest valley / stream mood reference for `forest-scene`. |
| Omorphia (`@Omorphia1`) | <https://x.com/Omorphia1> | Anime/cel visual language and `refs/11-tree-reference.jpg` tree target (see `refs/refs.md`). |
| euforico — Tokyo Subway Simulator | <https://x.com/Nameiseuforico/status/2131607966805823801> | 5500 series metro car geometry (see [Rolling Stock](#rolling-stock-elevated-line)). |
