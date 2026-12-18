# street-web Architecture & Visual Roadmap

## 1. Current Architecture Overview

`street-web` is a dual-pipeline procedural Japanese townscape and 1:1 architectural playground:

- **Real-time WebGPU Frontend (`main.js`, `road-traffic.js`, Three.js r187 WebGPU / TSL)**
  - Deterministic procedural district generation (flagship *Shotengai* promenade + 6 *ikkodate* residential archetypes + 9 civic plots for 1:1 landmark GLBs).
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
