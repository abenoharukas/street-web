# street-web

![street-web — Night Streetscape](images/street-night.png)

A procedural Japanese townscape and architectural playground built with Three.js (WebGPU / TSL), hosting 1:1 scale landmark and residential models across nine civic plots (three rows of three).

The district pairs an Osaka Dotonbori & Shinsaibashi-inspired flagship *Shotengai* promenade (herringbone granite pavers, undergrounded utilities, culinary & theatre landmarks, glass boutiques, Taisho heritage brick dining, timber *machiya* izakayas with *noren* curtains and *chochin* lanterns, corner *kissaten* cafes, and neighborhood commercial sub-centers) with subdivided residential blocks of six *ikkodate* detached-house archetypes (*kirizuma* clay-tile roofs, *katanagare* galvalume monoslopes with rooftop PV, two-tone *yosemune* hipped roofs, 3-storey urban *kyosho-jutaku*, traditional timber-and-plaster houses, and L-shaped courtyard homes with carports, hedges, gateposts, and kei-cars).

## Gallery

| Blue Hour Rain (`18:45`) | Shotengai Slope (`22:30`) |
|---|---|
| ![Blue Hour Rain](images/street-rain.png) | ![Shotengai Night](images/shotengai-night.png) |

| Townscape Overview (`15:00`) |
|---|
| ![Overview Day](images/overview-day.png) |

## Run

```bash
npm install
npm run dev       # Vite dev server on http://localhost:8123/
```

Other scripts:

```bash
npm run build     # Production build
npm run preview   # Preview production build
```

`assets` is a symlink to `blender-works/model_viewer/assets`, where the optimized browser GLBs live.

## Controls

| Action | Control |
|---|---|
| Place models | Click a model in the **Models** palette or press `1`–`5` to place on the next free plot |
| Manage placed | Click a row in **In scene** to frame that model; `●`/`○` toggles visibility, `×` removes it |
| Camera presets | `Street` (`S`), `Shotengai` (`M`), `Mall View` (`H`), `Overview` (`O`) |
| First-person Walk / Fly | `Walk` (`F`) at 1.7 m — `WASD` move, `Shift` run, mouse look, `Esc` back to orbit. `Space` jumps; double-tap `Space` to fly (in flight `WASD` follows look direction, `Space` climbs, `Shift` descends, touching down lands) |
| Time of Day | Drag the 24-hour clock dial or press `P` to play/pause the day-night cycle |
| Atmosphere toggles | **Cel-Anime**, **Light Bloom**, **Distance Fog**, **Rain** (with adjustable **Rain Intensity**) |

## Startup Model (`?model=`)

Use the `model` query parameter to choose the building loaded on startup:

- `/?model=house` — Highrise House
- `/?model=abeno` — Abeno Harukas
- `/?model=office` — Office Tower
- `/?model=pompidou` — Centre Pompidou
- `/?model=stack` — The Stack (default)

The street network, commercial hubs, residential lots, and overhead utility lines are generated deterministically from a fixed seed and streamed dynamically by camera distance to keep draw calls low.

## Rolling Stock (Elevated Line)

The trains on the elevated line are **not** procedural. They are the 5500 series metro cars (modeled on the Asakusa-line stock) taken from the browser simulator **Tokyo Subway Simulator** (非公式・個人制作) by euforico:

- Site: <https://tokyo-subway-sim-13r.virtualreality602693.chatgpt.site/>
- Original post: <https://x.com/Nameiseuforico/status/2131607966805823801>

The site ships **no model file** — every car is generated in JS at load time — so the geometry was lifted out of its running WebGL scene (vertex buffers, normals, vertex colours, UVs, indices, and the runtime-generated signage atlas) and repacked as glTF.

`vehicles/metro_5500_asakusa.glb` is the model file; `metro-train.js` clones its three car nodes into 3-car sets and parks one set per track along the centerline published by `tramLines` in `share/pcg-layers.js`. `main.js` re-runs `syncMetroTrain()` after every street rebuild and removes the previous group first, preventing duplicate consists on the same track.

Credit for the car geometry and the signage atlas belongs to the original author. It is used here for a private, non-commercial scene — do not redistribute the `.glb`.

## Offline Rendering (Custom Camera)

Copy `POS`, `DIR`, and `FOV` from the bottom-left **Camera** HUD (or click **Copy Python Render Cmd**) to render any walk/orbit view offline with either ThreeRT or Blender Cycles (outputs go to `streets/native/out/`):

```bash
# ThreeRT
python3 streets/native/render_threert.py \
  --sky blue --pos 14.3,45.6,519.5 --dir 0.07,0.12,-0.99 --fov 52 --tag clear-blue-walk

# Blender Cycles (add --model stack|abeno|pompidou|house|office)
blender --background --factory-startup --python-exit-code 1 \
  --python streets/native/render_cycles.py -- \
  --sky blue --pos 14.3,45.6,519.5 --dir 0.07,0.12,-0.99 --fov 52 --tag clear-blue-walk
```

Both scripts also accept `--target X,Y,Z` instead of `--dir` and `--samples N` for quick preview renders.

## Notes

- Loading uses `GLTFLoader` + the meshopt decoder for the optimized web GLBs.
- Glass is alpha-blended rather than transmissive: exported `KHR_materials_transmission` is swapped for `transparent` panes that keep the model's own colour (`opacity` 0.32, low metalness, `envMapIntensity` 0.6) so facades stay see-through without an extra full-scene render pass, while exported lamp panels brighten at night.
- Models are grounded on their authored origin (`+0.02 m` above the plaza surface) rather than `Box3.setFromObject`, avoiding rotated merged-mesh AABB offsets.
- Tree rendering (procedural multi-lobe crowns and our own camera-facing volumetric tuft billboards with transferred macro-normals, visually inspired by [Galad's Procedural NPR Stylized Trees](https://x.com/im_galad/status/2134783538012578254)) and all external reference links are documented in [ARCHITECTURE.md §3](ARCHITECTURE.md#3-tree-rendering--visual-references).
