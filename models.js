// The models the Web street viewer can load.
// Shared topography, road centerlines, terrain mesh generator, and PCG spatial anchors
// live in `./share/terrain.js` and are re-exported here for convenience.
export * from './share/terrain.js';

export const MODELS = [
  {
    id: 'stack',
    label: 'The Stack',
    meta: '301.8 m',
    asset: new URL('./assets/the_stack.optimized.glb', import.meta.url).href,
    lightVolume: new URL('./lightvols/the_stack.lightvol', import.meta.url).href,
    yaw: Math.PI,
  },
  {
    id: 'abeno',
    label: 'Abeno Harukas',
    meta: '300 m',
    asset: new URL('./assets/abeno_harukas.optimized.glb', import.meta.url).href,
    yaw: Math.PI,
  },
  {
    id: 'pompidou',
    label: 'Centre Pompidou',
    meta: 'facade study',
    asset: new URL('./assets/centre_pompidou.optimized.glb', import.meta.url).href,
    yaw: Math.PI,
  },
  {
    id: 'house',
    label: 'Highrise House',
    meta: 'residential',
    asset: new URL('./assets/highrise_house.optimized.glb', import.meta.url).href,
    lightVolume: new URL('./lightvols/highrise_house.lightvol', import.meta.url).href,
    yaw: Math.PI,
    // Footprint centroid in glTF Y-up metres (Tower 1 is at origin, Tower 2 extends +X/-Z).
    centerOffset: { x: 56.7, z: -23.5 },
  },
  {
    id: 'office',
    label: 'Office Tower',
    meta: 'office study',
    asset: new URL('./assets/office_tower.optimized.glb', import.meta.url).href,
    yaw: Math.PI,
  },
];
