#!/usr/bin/env node
// Decode an EXT_meshopt_compression GLB into an uncompressed GLB for Blender's glTF importer.
import fs from 'node:fs';
import path from 'node:path';
import { createCanvas, Image, ImageData } from '@napi-rs/canvas';

const [srcPath, dstPath] = process.argv.slice(2);
if (!srcPath || !dstPath) {
  console.error('Usage: node decode_glb.mjs <src.glb> <dst.glb>');
  process.exit(1);
}

const CanvasProto = Object.getPrototypeOf(createCanvas(1, 1));
const CanvasCtor = CanvasProto.constructor;
if ('data' in CanvasProto) delete CanvasProto.data;
if (!CanvasProto.toBlob) {
  CanvasProto.toBlob = function toBlob(callback, type = 'image/png', quality) {
    const mime = type === 'image/jpeg' ? 'image/jpeg' : 'image/png';
    const buf = mime === 'image/jpeg'
      ? this.toBuffer('image/jpeg', typeof quality === 'number' ? Math.round(quality * 100) : 92)
      : this.toBuffer('image/png');
    queueMicrotask(() => callback(new Blob([buf], { type: mime })));
  };
}
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.HTMLCanvasElement = CanvasCtor;
globalThis.HTMLImageElement = Image;
globalThis.Image = Image;
globalThis.ImageData = ImageData;
globalThis.document = {
  createElement(tag) {
    if (String(tag).toLowerCase() === 'canvas') {
      const c = createCanvas(1, 1);
      if (c.data !== undefined) Object.defineProperty(c, 'data', { value: undefined, configurable: true, writable: true });
      return c;
    }
    return {};
  },
  createElementNS(_ns, tag) { return this.createElement(tag); },
};
if (typeof globalThis.FileReader === 'undefined') {
  globalThis.FileReader = class FileReader {
    readAsArrayBuffer(blob) {
      blob.arrayBuffer().then((buf) => { this.result = buf; this.onload?.({ target: this }); this.onloadend?.({ target: this }); });
    }
    readAsDataURL(blob) {
      blob.arrayBuffer().then((buf) => {
        const mime = blob.type || 'application/octet-stream';
        this.result = `data:${mime};base64,${Buffer.from(buf).toString('base64')}`;
        this.onload?.({ target: this });
        this.onloadend?.({ target: this });
      });
    }
  };
}

const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js');
const { MeshoptDecoder } = await import('three/addons/libs/meshopt_decoder.module.js');

await MeshoptDecoder.ready;
const loader = new GLTFLoader();
loader.setMeshoptDecoder(MeshoptDecoder);

const raw = fs.readFileSync(path.resolve(srcPath));
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const gltf = await new Promise((resolve, reject) => loader.parse(ab, '', resolve, reject));
const out = await new GLTFExporter().parseAsync(gltf.scene, { binary: true });
fs.writeFileSync(path.resolve(dstPath), Buffer.from(out));
