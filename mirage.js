// Mirage Web Renderer 0.5 — host side. Raw WebGPU: owns the device, buffers and the three passes (trace, resolve, blit).
import { TRACE_WGSL } from './trace.wgsl.js';
import { RESOLVE_WGSL, BLIT_WGSL } from './resolve.wgsl.js';
import { DENOISE_WGSL } from './denoise.wgsl.js';
import { BLOOM_WGSL } from './bloom.wgsl.js';
import { buildBVH, refitBVH } from './bvh.js';

export const MIRAGE_NAME = 'Mirage Web Renderer', MIRAGE_VERSION = '0.5';
const NONE = 0xffffffff;

export async function webgpuAvailable() {
  if (!navigator.gpu) return 'This browser has no WebGPU.';
  const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  return a ? null : 'WebGPU is present but no GPU adapter was found.';
}

// Reorder per-triangle arrays into BVH leaf order and pack for the GPU.
function pack(geo, order, triOffset) {
  const n = order.length;
  const pos4 = new Float32Array(n * 12), nrm4 = new Float32Array(n * 12), mat = new Uint32Array(n);
  const pu = new Uint32Array(pos4.buffer), nu = new Uint32Array(nrm4.buffer);
  for (let s = 0; s < n; s++) {
    const t = order[s];
    for (let v = 0; v < 3; v++) {
      const i9 = t * 9 + v * 3, i6 = t * 6 + v * 2, o = (s * 3 + v) * 4;
      pos4[o] = geo.pos[i9]; pos4[o + 1] = geo.pos[i9 + 1]; pos4[o + 2] = geo.pos[i9 + 2]; pu[o + 3] = geo.mat[t];
      nrm4[o] = geo.nrm[i9]; nrm4[o + 1] = geo.nrm[i9 + 1]; nrm4[o + 2] = geo.nrm[i9 + 2];
      nu[o + 3] = geo.uv ? (toHalf(geo.uv[i6]) | (toHalf(geo.uv[i6 + 1]) << 16)) >>> 0 : 0;
    }
    mat[s] = geo.mat[t];
  }
  return { pos4, nrm4, mat };
}

const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function toHalf(v) {
  f32[0] = v; const x = u32[0];
  const sign = (x >> 16) & 0x8000; let e = ((x >> 23) & 0xff) - 127 + 15; let m = x & 0x7fffff;
  if (e <= 0) { if (e < -10) return sign; m |= 0x800000; const sh = 14 - e; return sign | ((m >> sh) + ((m >> (sh - 1)) & 1)); }
  if (e >= 31) return sign | 0x7c00;
  let h = sign | (e << 10) | (m >> 13); if (m & 0x1000) h++; return h;
}

function offsetNodes(nodes, nodeOffset, triOffset, reuse) {
  const out = reuse && reuse.length === nodes.length ? (reuse.set(nodes), reuse) : nodes.slice(), u = new Uint32Array(out.buffer, out.byteOffset, out.length);
  for (let i = 0; i < out.length; i += 8) {
    if (u[i + 7] > 0) u[i + 3] += triOffset; else u[i + 3] += nodeOffset;
  }
  return out;
}

// Texture arrays by size class: WebGPU has no bindless textures and every layer of an array has one size, so each
// power-of-two size from 512 to 8192 has its own array. A material's layer id = class * TEX_CLASS + layer
// (must match trace.wgsl.js).
export const TEX_SIZES = [512, 1024, 2048, 4096, 8192], TEX_CLASS = 65536;
const TEX_BINDINGS = [8, 12, 13, 14, 15];
// mip chain: each level is the 2x2 box average of the one above (one bilinear tap at the shared corner).
// Plain average of the stored values: alpha (card coverage) stays exact on average; sRGB albedo is averaged encoded
const MIP_WGSL = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) q: vec4f) -> @location(0) vec4f {
  return textureSampleLevel(src, smp, q.xy * 2.0 / vec2f(textureDimensions(src)), 0.0);
}`;

export class Mirage {
  static async create(canvas) {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');
    const lim = adapter.limits;
    const device = await adapter.requestDevice({
      // optional features Open Image Denoise uses when present (a device cannot enable them later)
      requiredFeatures: ['shader-f16', 'subgroups'].filter(f => adapter.features.has(f)),
      requiredLimits: {
        maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
        maxBufferSize: lim.maxBufferSize,
        maxTextureArrayLayers: lim.maxTextureArrayLayers,
        maxTextureDimension2D: lim.maxTextureDimension2D,
      },
    });
    const m = new Mirage(); await m.init(device, canvas); m.adapterInfo = adapter.info || {}; return m;
  }

  async init(device, canvas) {
    this.device = device; this.canvas = canvas;
    this.texSizes = TEX_SIZES.filter(S => S <= device.limits.maxTextureDimension2D);
    this.ctx = canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format: this.format, alphaMode: 'opaque' });
    device.lost.then(i => { this.lost = i.message; console.error('WebGPU device lost', i); });

    this.traceMod = device.createShaderModule({ code: TRACE_WGSL });
    this.resolveMod = device.createShaderModule({ code: RESOLVE_WGSL });
    this.blitMod = device.createShaderModule({ code: BLIT_WGSL });
    this.denoiseMod = device.createShaderModule({ code: DENOISE_WGSL });
    this.bloomMod = device.createShaderModule({ code: BLOOM_WGSL });
    for (const [n, mod] of [['trace', this.traceMod], ['resolve', this.resolveMod], ['denoise', this.denoiseMod], ['bloom', this.bloomMod]]) {
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter(x => x.type === 'error');
      if (errs.length) throw new Error(n + ' shader: ' + errs.map(e => `${e.lineNum}:${e.linePos} ${e.message}`).join('\n'));
    }
    this.tracePipe = device.createComputePipeline({ layout: 'auto', compute: { module: this.traceMod, entryPoint: 'main' } });
    this.resolvePipe = device.createComputePipeline({ layout: 'auto', compute: { module: this.resolveMod, entryPoint: 'main' } });
    this.finishPipe = device.createComputePipeline({ layout: 'auto', compute: { module: this.resolveMod, entryPoint: 'finish' } });
    this.downPipe = device.createComputePipeline({ layout: 'auto', compute: { module: this.bloomMod, entryPoint: 'down' } });
    this.blurPipe = device.createComputePipeline({ layout: 'auto', compute: { module: this.bloomMod, entryPoint: 'blur' } });
    // bloom: 6 downsamples + 6 x (horizontal + vertical blur), one small uniform each
    this.bloomUBs = Array.from({ length: 18 }, () => device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    this.bloomNone = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });   // 'no coarser result yet'
    this.prepPipe = device.createComputePipeline({ layout: 'auto', compute: { module: this.denoiseMod, entryPoint: 'prep' } });
    this.atrousPipe = device.createComputePipeline({ layout: 'auto', compute: { module: this.denoiseMod, entryPoint: 'atrous' } });
    this.capturePipe = device.createComputePipeline({ layout: 'auto', compute: { module: this.denoiseMod, entryPoint: 'capture' } });
    this.packPipe = device.createComputePipeline({ layout: 'auto', compute: { module: this.denoiseMod, entryPoint: 'pack' } });
    this.camsBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // stand in for the SVGF buffers when unused (two: writable bindings must not alias)
    this.dummyBufs = [0, 1].map(() => device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE }));
    // Open Image Denoise (post.denoiser = 'oidn'): loaded on first use
    this.oidnModuleUrl = 'https://esm.sh/oidn-webgpu@0.7.1';
    this.oidnWeightsUrl = 'https://cdn.jsdelivr.net/gh/pissang/oidn-webgpu@v0.7.1/weights/rt_hdr_alb_nrm.tza';
    this.oidnAt = -1; this.oidnBusy = null; this.oidnError = null;
    // one small uniform per denoiser pass: prep, then the a-trous steps 1, 2, 4, 8, 16
    this.denoisePasses = 5;
    this.passBufs = Array.from({ length: this.denoisePasses + 1 }, () =>
      device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    this.blitPipe = device.createRenderPipeline({
      layout: 'auto', vertex: { module: this.blitMod, entryPoint: 'vs' },
      fragment: { module: this.blitMod, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
    const mipMod = device.createShaderModule({ code: MIP_WGSL });
    this.mipPipe = device.createRenderPipeline({
      layout: 'auto', vertex: { module: mipMod, entryPoint: 'vs' },
      fragment: { module: mipMod, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    this.mipSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.frameBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.postBuf = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    this.static = null; this.dynamic = null;
    this.matData = new Float32Array(16); this.lightData = new Float32Array(24); this.lightCount = 0;
    this.texClasses = this.texSizes.map(S => ({ S, layers: [], fresh: new Set(), array: null }));
    this.env = { enabled: false, color: [0, 0, 0], rotation: 0, scale: 1, w: 1, h: 1 };
    this.envTex = device.createTexture({ size: [1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.envCdf = this.buffer(new Float32Array([1, 1, 1, 1]), GPUBufferUsage.STORAGE);
    this.cam = null; this.frame = 0; this.samples = 0; this.maxSamples = 1024; this.spp = 1; this.maxBounces = 3;
    // denoiser: 'atrous' (spatial), 'svgf' (spatial + temporal reprojection), 'oidn' (Open Image Denoise on the
    // converged image, a-trous before that); denoise: false switches all of them off
    this.post = { denoise: true, denoiser: 'atrous', skin: true, sssMm: [1.4, 0.6, 0.4], sssMix: [0.55, 0.35, 0.2], falseColour: false, zebra: 0, wb: [1, 1, 1], exposure: 1,
      // Unreal Engine 5's default Gaussian bloom (bloom.wgsl.js); intensity 0 switches it off
      bloom: { intensity: 0.675, sizeScale: 4, quality: 5,
        sizes: [0.3, 1, 2, 10, 30, 64],                      // Bloom1..6 size, % of the view width
        tints: [0.3465, 0.138, 0.1176, 0.066, 0.066, 0.061].map(t => [t, t, t]) } };
    this.renderScale = 1; this.clampIndirect = 0;
    this.mipmaps = true; this.lodBias = 0;   // texture filtering: mip levels from ray cones; bias in levels (+ = blurrier)
    this.ensureTextures();
    this.dirtyBind = true;
  }

  buffer(data, usage, size) {
    const b = this.device.createBuffer({ size: Math.max(16, size || data.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
    if (data) this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  // ---------------- geometry ----------------
  // geo: { pos: Float32Array(9/tri), nrm: Float32Array(9/tri), uv: Float32Array(6/tri)?, mat: Uint32Array(1/tri) }
  setStatic(geo) {
    if (!geo || !geo.mat.length) { this.static = null; this.rebuildGeometry(); return; }
    const n = geo.mat.length;
    const b = buildBVH(geo.pos, n);
    this.static = { n, bvh: b, ...pack(geo, b.order) };
    this.rebuildGeometry();
  }

  setDynamic(geo) {
    if (!geo || !geo.mat.length) { this.dynamic = null; this.rebuildGeometry(); return; }   // an empty BVH would hang traversal
    const n = geo.mat.length;
    const b = buildBVH(geo.pos, n);
    this.dynamic = { n, bvh: b, ...pack(geo, b.order) };
    this.rebuildGeometry();
  }

  // new positions/normals for the dynamic set, same triangle list as setDynamic (source order)
  updateDynamic(pos, nrm) {
    const d = this.dynamic; if (!d || pos.length !== d.n * 9) return;
    const order = d.bvh.order, P = d.pos4, Nn = d.nrm4;
    // copy in BVH order and find the range of triangles that moved: live face tracking only moves the head,
    // whose triangles sit together in BVH order, so only that range is uploaded
    let lo = d.n, hi = -1;
    for (let s = 0; s < d.n; s++) {
      const t = order[s]; let ch = false;
      for (let v = 0; v < 3; v++) {
        const i9 = t * 9 + v * 3, o = (s * 3 + v) * 4;
        if (P[o] !== pos[i9] || P[o + 1] !== pos[i9 + 1] || P[o + 2] !== pos[i9 + 2] || Nn[o] !== nrm[i9] || Nn[o + 1] !== nrm[i9 + 1] || Nn[o + 2] !== nrm[i9 + 2]) {
          P[o] = pos[i9]; P[o + 1] = pos[i9 + 1]; P[o + 2] = pos[i9 + 2]; Nn[o] = nrm[i9]; Nn[o + 1] = nrm[i9 + 1]; Nn[o + 2] = nrm[i9 + 2]; ch = true;
        }
      }
      if (ch) { if (s < lo) lo = s; hi = s; }
    }
    if (hi < 0) return;
    refitBVH(d.bvh.nodes, d.bvh.nodeCount, P);
    const S = this.static ? this.static.n : 0, SN = this.static ? this.static.bvh.nodeCount : 0;
    const q = this.device.queue;
    q.writeBuffer(this.posBuf, (S + lo) * 48, P, lo * 12, (hi - lo + 1) * 12);
    q.writeBuffer(this.nrmBuf, (S + lo) * 48, Nn, lo * 12, (hi - lo + 1) * 12);
    d.nodesOut = offsetNodes(d.bvh.nodes, SN, S, d.nodesOut);
    q.writeBuffer(this.nodeBuf, SN * 32, d.nodesOut);
    this.fade();
  }

  rebuildGeometry() {
    const S = this.static, D = this.dynamic;
    const nS = S ? S.n : 0, nD = D ? D.n : 0, nT = Math.max(1, nS + nD);
    const SN = S ? S.bvh.nodeCount : 0, DN = D ? D.bvh.nodeCount : 0;
    const pos = new Float32Array(nT * 12), nrm = new Float32Array(nT * 12), mat = new Uint32Array(nT);
    const nodes = new Float32Array(Math.max(1, SN + DN) * 8);
    if (S) { pos.set(S.pos4); nrm.set(S.nrm4); mat.set(S.mat); nodes.set(S.bvh.nodes); }
    if (D) { pos.set(D.pos4, nS * 12); nrm.set(D.nrm4, nS * 12); mat.set(D.mat, nS); nodes.set(offsetNodes(D.bvh.nodes, SN, nS), SN * 8); }
    for (const k of ['posBuf', 'nrmBuf', 'nodeBuf']) this[k]?.destroy();
    const U = GPUBufferUsage.STORAGE;
    this.posBuf = this.buffer(pos, U); this.nrmBuf = this.buffer(nrm, U); this.nodeBuf = this.buffer(nodes, U);
    this.roots = [S ? 0 : NONE, D ? SN : NONE];
    this.triCount = nS + nD;
    this.dirtyBind = true; this.reset();
  }

  // ---------------- materials and textures ----------------
  // mats: [{ albedo:[r,g,b], map: layer|-1, rough, metal, type, normalMap, emission:[r,g,b], roughMap, f0, sss }]
  setMaterials(mats) {
    const a = new Float32Array(Math.max(1, mats.length) * 16);
    mats.forEach((m, i) => {
      const o = i * 16, al = m.albedo || [0.8, 0.8, 0.8], em = m.emission || [0, 0, 0];
      a.set([al[0], al[1], al[2], m.map ?? -1, m.rough ?? 0.5, m.metal ?? 0, m.type ?? 0, m.normalMap ?? -1,
        em[0], em[1], em[2], m.roughMap ?? -1, m.f0 ?? 0.04, m.sss ?? 0, 0, 0], o);
    });
    this.matData = a;
    this.matsBuf?.destroy(); this.matsBuf = this.buffer(a, GPUBufferUsage.STORAGE);
    this.dirtyBind = true; this.reset();
  }

  // add an image (ImageBitmap, canvas, ImageData, <img>) as a texture layer; returns the layer id for a material.
  // The image goes to the smallest size class that holds it (larger than 8192: resampled to the largest class).
  // Resampling (to a power of two) keeps alpha unpremultiplied: baked MetaHuman textures keep masks in alpha,
  // and a 2D canvas would zero the colour under alpha 0
  addTexture(img) {
    const w = Math.max(img.width || img.naturalWidth || 1, img.height || img.naturalHeight || 1);
    let k = this.texSizes.findIndex(S => S >= w); if (k < 0) k = this.texSizes.length - 1;
    const c = this.texClasses[k], i = c.layers.length, gen = this.texGen || 0;
    c.layers.push(null);
    this.pending = (this.pending || 0) + 1;
    const done = createImageBitmap(img, { resizeWidth: c.S, resizeHeight: c.S, resizeQuality: 'high', premultiplyAlpha: 'none', colorSpaceConversion: 'none' })
      .then(b => { if ((this.texGen || 0) !== gen) { b.close(); return; } c.layers[i] = b; c.fresh.add(i); this.reset(); })
      .catch(e => console.warn('texture', e))
      .finally(() => { this.pending--; });
    (this.loads || (this.loads = [])).push(done);
    return k * TEX_CLASS + i;
  }
  async texturesReady() { await Promise.all(this.loads || []); }
  // drop all texture layers (loads still in flight are discarded)
  clearTextures() {
    this.texGen = (this.texGen || 0) + 1; this.loads = [];
    for (const c of this.texClasses) { for (const b of c.layers) b?.close?.(); c.layers = []; c.fresh.clear(); }
  }
  // GPU memory of the texture arrays in bytes (RGBA8 with the full mip chain, 4/3 of mip 0)
  textureBytes() { return this.texClasses.reduce((s, c) => s + Math.round(4 * c.S * c.S * c.layers.length * 4 / 3), 0); }
  textureStats() { return this.texClasses.map(c => ({ size: c.S, layers: c.layers.length })); }

  ensureTextures() {
    for (const c of this.texClasses) {
      const n = Math.max(1, c.layers.length), S = c.layers.length ? c.S : 1;   // an empty class is a 1 px placeholder
      if (!c.array || c.array.depthOrArrayLayers !== n || c.array.width !== S) {
        c.array?.destroy();
        c.array = this.device.createTexture({ size: [S, S, n], mipLevelCount: Math.log2(S) + 1, format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
        c.layers.forEach((b, i) => { if (b) c.fresh.add(i); });
        this.dirtyBind = true;
      }
      // upload only the layers that arrived since the last frame, then build their mip chains
      const up = [];
      for (const i of c.fresh) { const b = c.layers[i]; if (b) { this.device.queue.copyExternalImageToTexture({ source: b }, { texture: c.array, origin: [0, 0, i] }, [S, S]); up.push(i); } }
      c.fresh.clear();
      if (up.length) this.buildMips(c.array, up);
    }
  }

  buildMips(tex, layers) {
    const enc = this.device.createCommandEncoder(), lay = this.mipPipe.getBindGroupLayout(0);
    for (const l of layers) {
      for (let m = 1; m < tex.mipLevelCount; m++) {
        const view = (lv) => tex.createView({ dimension: '2d', baseMipLevel: lv, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 });
        const bg = this.device.createBindGroup({ layout: lay, entries: [{ binding: 0, resource: view(m - 1) }, { binding: 1, resource: this.mipSampler }] });
        const pass = enc.beginRenderPass({ colorAttachments: [{ view: view(m), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
        pass.setPipeline(this.mipPipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
      }
    }
    this.device.queue.submit([enc.finish()]);
  }

  // ---------------- lights ----------------
  // lights: [{ shape, pos, normal, tangent, a, b, edges, radiance:[r,g,b], barnCos, coneOuter, coneInner, enabled, area, visible }]
  setLights(lights) {
    const a = new Float32Array(Math.max(1, lights.length) * 24);
    lights.forEach((l, i) => {
      const o = i * 24;
      a.set([...l.pos, l.shape, ...l.normal, l.a, ...l.tangent, l.b, ...l.radiance, l.edges || 0,
        l.barnCos ?? -1, l.coneOuter ?? -2, l.coneInner ?? -2, l.enabled === false ? 0 : 1,
        l.area, l.visible === false ? 0 : 1, 0, 0], o);
    });
    this.lightCount = lights.length;
    const changed = !this.lightData || this.lightData.length !== a.length || a.some((v, i) => v !== this.lightData[i]);
    if (!changed) return;
    if (!this.lightBuf || this.lightBuf.size < a.byteLength) { this.lightBuf?.destroy(); this.lightBuf = this.buffer(a, GPUBufferUsage.STORAGE, a.byteLength * 2); this.dirtyBind = true; }
    else this.device.queue.writeBuffer(this.lightBuf, 0, a);
    this.lightData = a; this.reset();
  }

  // ---------------- environment ----------------
  setEnvColor(rgb) { this.env.color = rgb; this.reset(); }
  // data: Float32Array RGBA, w x h, equirect
  setEnvMap(data, w, h) {
    if (!data) { this.env.enabled = false; this.reset(); return; }
    this.envTex.destroy();
    this.envTex = this.device.createTexture({ size: [w, h], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const h16 = new Uint16Array(w * h * 4);
    for (let i = 0; i < h16.length; i++) h16[i] = toHalf(Math.min(data[i], 65000));
    this.device.queue.writeTexture({ texture: this.envTex }, h16, { bytesPerRow: w * 8 }, [w, h]);
    // CDFs: marginal over rows (weighted by sin theta), conditional per row
    const cdf = new Float32Array(h + w * h);
    let total = 0;
    const rowSum = new Float32Array(h);
    for (let y = 0; y < h; y++) {
      const st = Math.sin((y + 0.5) / h * Math.PI);
      let acc = 0;
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        acc += (0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]) * st + 1e-8;
        cdf[h + y * w + x] = acc;
      }
      for (let x = 0; x < w; x++) cdf[h + y * w + x] /= acc;
      rowSum[y] = acc; total += acc;
    }
    let acc = 0;
    for (let y = 0; y < h; y++) { acc += rowSum[y]; cdf[y] = acc / total; }
    this.envCdf.destroy(); this.envCdf = this.buffer(cdf, GPUBufferUsage.STORAGE);
    // sampling uses a filterable lookup; rgba32float is not filterable everywhere, so the sampler stays linear only if allowed
    this.env.enabled = true; this.env.w = w; this.env.h = h; this.dirtyBind = true; this.reset();
  }
  setEnvParams({ rotation, scale }) { if (rotation != null) this.env.rotation = rotation; if (scale != null) this.env.scale = scale; this.reset(); }

  // ---------------- camera ----------------
  // { pos:[x,y,z], fwd, up, focalMm, sensorW, sensorH, fNumber, focusDist }
  setCamera(c) {
    const key = JSON.stringify(c);
    if (key === this.camKey) return;
    this.camKey = key; this.cam = c; this.camMoved = true; this.reset();
  }

  reset() { this.samples = 0; this.fadeNext = 0; this.denoisedAt = -1; this.oidnAt = -1; }
  // moving geometry: keep `keep` of the accumulated history (exponential moving average) instead of a full restart
  fade(keep = this.temporalKeep ?? 0.75) {
    if (!keep || this.samples === 0) { this.reset(); return; }
    this.fadeNext = keep; this.samples = Math.max(1, Math.floor(this.samples * keep));
  }

  resize(w, h) {
    w = Math.max(8, Math.round(w)); h = Math.max(8, Math.round(h));
    if (this.W === w && this.H === h) return;
    this.W = w; this.H = h;
    this.canvas.width = w; this.canvas.height = h;
    for (const k of ['accumBuf', 'auxBuf', 'hdrBuf', 'denA', 'denB', 'prevAux', 'stateBuf', 'priorBuf']) { this[k]?.destroy(); this[k] = null; }
    this.bloomBufs?.forEach(b => b.destroy());
    // bloom chain: stage 0 half res, each next stage half of that, rounded up (UE: DivideAndRoundUp)
    this.bloomDims = [];
    for (let k = 0, bw = w, bh = h; k < 6; k++) { bw = Math.max(1, Math.ceil(bw / 2)); bh = Math.max(1, Math.ceil(bh / 2)); this.bloomDims.push([bw, bh]); }
    const [b0w, b0h] = this.bloomDims[0], S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
    this.bloomChain = this.bloomDims.map(([bw, bh]) => this.device.createBuffer({ size: bw * bh * 16, usage: S }));
    this.bloomTmp = this.device.createBuffer({ size: b0w * b0h * 16, usage: S });
    this.bloomOut = [0, 1].map(() => this.device.createBuffer({ size: b0w * b0h * 16, usage: S }));
    this.bloomBufs = [...this.bloomChain, this.bloomTmp, ...this.bloomOut];
    this.oidnAt = -1;
    this.outTex?.destroy();
    this.accumBuf = this.device.createBuffer({ size: w * h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.auxBuf = this.device.createBuffer({ size: w * h * 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });   // 3 vec4 per pixel
    this.denA = this.device.createBuffer({ size: w * h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.denB = this.device.createBuffer({ size: w * h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });   // COPY_DST: OIDN result
    this.passBufs.forEach((b, i) => this.device.queue.writeBuffer(b, 0, new Uint32Array([w, h, i === 0 ? 0 : 1 << (i - 1), 0])));
    this.hdrBuf = this.device.createBuffer({ size: w * h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.outTex = this.device.createTexture({ size: [w, h], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    this.dirtyBind = true; this.reset();
    this.blank = true;   // the new output image holds nothing until the next render()
  }

  bind() {
    this.ensureTextures();
    if (!this.dirtyBind) return;
    if (!this.matsBuf) this.setMaterials([{}]);
    if (!this.lightBuf) { this.lightBuf = this.buffer(new Float32Array(24), GPUBufferUsage.STORAGE); }
    if (!this.posBuf) this.rebuildGeometry();
    const d = this.device;
    this.traceBind = d.createBindGroup({
      layout: this.tracePipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.frameBuf } }, { binding: 1, resource: { buffer: this.nodeBuf } },
        { binding: 2, resource: { buffer: this.posBuf } }, { binding: 3, resource: { buffer: this.nrmBuf } },
        { binding: 4, resource: { buffer: this.matsBuf } }, { binding: 5, resource: { buffer: this.lightBuf } },
        { binding: 6, resource: { buffer: this.accumBuf } }, { binding: 7, resource: { buffer: this.auxBuf } },
        { binding: 9, resource: this.sampler }, { binding: 10, resource: this.envTex.createView() },
        { binding: 11, resource: { buffer: this.envCdf } },
        ...TEX_SIZES.map((_, k) => ({ binding: TEX_BINDINGS[k], resource: (this.texClasses[k] || this.texClasses.at(-1)).array.createView({ dimension: '2d-array' }) })),
      ],
    });
    this.resolveBind = d.createBindGroup({
      layout: this.resolvePipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.postBuf } }, { binding: 1, resource: { buffer: this.accumBuf } },
        { binding: 2, resource: { buffer: this.auxBuf } }, { binding: 3, resource: this.outTex.createView() },
        { binding: 4, resource: { buffer: this.hdrBuf } }, { binding: 5, resource: { buffer: this.denoisedBuf() } },
      ],
    });
    // denoiser: prep writes A, then the a-trous passes ping-pong A -> B -> A ...
    this.prepBind = d.createBindGroup({
      layout: this.prepPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.passBufs[0] } }, { binding: 1, resource: { buffer: this.accumBuf } },
        { binding: 2, resource: { buffer: this.auxBuf } }, { binding: 4, resource: { buffer: this.denA } },
        { binding: 6, resource: { buffer: this.stateBuf || this.dummyBufs[0] } },
        { binding: 7, resource: { buffer: this.priorBuf || this.dummyBufs[1] } },
      ],
    });
    this.captureBind = this.stateBuf && d.createBindGroup({
      layout: this.capturePipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.passBufs[0] } }, { binding: 2, resource: { buffer: this.auxBuf } },
        { binding: 5, resource: { buffer: this.prevAux } }, { binding: 6, resource: { buffer: this.stateBuf } },
        { binding: 7, resource: { buffer: this.priorBuf } }, { binding: 8, resource: { buffer: this.camsBuf } },
      ],
    });
    this.atrousBinds = Array.from({ length: this.denoisePasses }, (_, i) => d.createBindGroup({
      layout: this.atrousPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.passBufs[i + 1] } }, { binding: 2, resource: { buffer: this.auxBuf } },
        { binding: 3, resource: { buffer: i % 2 ? this.denB : this.denA } },
        { binding: 4, resource: { buffer: i % 2 ? this.denA : this.denB } },
      ],
    }));
    this.denoisedAt = -1;
    this.bindBloom();
    this.blitBind = d.createBindGroup({
      layout: this.blitPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.outTex.createView() },
        { binding: 1, resource: d.createSampler({ magFilter: 'linear', minFilter: 'linear' }) },
      ],
    });
    this.dirtyBind = false;
  }

  writeFrame() {
    const c = this.cam; if (!c) return false;
    const f = new ArrayBuffer(256), fv = new Float32Array(f), fu = new Uint32Array(f);
    const fwd = norm(c.fwd), right = norm(cross(fwd, c.up)), up = cross(right, fwd);
    const fd = Math.max(0.05, c.focusDist);
    const halfW = (c.sensorW / 2) / c.focalMm * fd, halfH = halfW * this.H / this.W;
    const lensR = c.dof === false ? 0 : (c.focalMm / 1000) / c.fNumber / 2;
    fv.set([...c.pos, lensR, ...right, halfW, ...up, halfH, ...fwd, fd], 0);
    this.curCam = { pos: [...c.pos], right, up, fwd, halfW, halfH, fd };
    fu.set([this.W, this.H, this.frame, this.samples], 16);
    fu.set([this.lightCount, this.maxBounces, this.roots[0], this.roots[1]], 20);
    const e = this.env;
    fv.set([...e.color, e.enabled ? 1 : 0, e.rotation, e.scale, e.w, e.h, this.spp, this.clampIndirect, this.fadeNext || 0, 0], 24);
    fv.set([this.mipmaps === false ? 0 : 1, this.lodBias || 0, 0, 0], 36);
    this.fadeNext = 0;
    this.device.queue.writeBuffer(this.frameBuf, 0, f);
    return true;
  }

  // bloom passes: down0 (image -> stage 0), down 1..5, then per stage (coarsest first) blur H into tmp, blur V into
  // out[i % 2] adding out[(i - 1) % 2]. Bind groups depend only on buffers; sizes and weights go in writeBloom().
  bindBloom() {
    const d = this.device, ch = this.bloomChain, B = b => ({ buffer: b });
    const downBG = (i, src, dst) => d.createBindGroup({ layout: this.downPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: B(this.bloomUBs[i]) }, { binding: 1, resource: B(src) }, { binding: 2, resource: B(dst) }] });
    const blurBG = (i, src, dst, add) => d.createBindGroup({ layout: this.blurPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: B(this.bloomUBs[i]) }, { binding: 1, resource: B(src) }, { binding: 2, resource: B(dst) },
      { binding: 3, resource: B(add) }] });
    this.bloomBGs = [downBG(0, this.hdrBuf, ch[0])];
    for (let k = 1; k < 6; k++) this.bloomBGs.push(downBG(k, ch[k - 1], ch[k]));
    for (let st = 0; st < 6; st++) {
      const out = this.bloomOut[st % 2], prev = st ? this.bloomOut[(st - 1) % 2] : this.bloomNone;
      this.bloomBGs.push(blurBG(6 + 2 * st, ch[5 - st], this.bloomTmp, this.bloomNone));
      this.bloomBGs.push(blurBG(7 + 2 * st, this.bloomTmp, out, prev));
    }
    this.finishBinds = [0, 1].map(i => d.createBindGroup({ layout: this.finishPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: B(this.postBuf) }, { binding: 3, resource: this.outTex.createView() },
      { binding: 4, resource: B(this.hdrBuf) }, { binding: 6, resource: B(this.bloomOut[i]) }] }));
  }

  // stages used (UE r.BloomQuality 1..5 -> 3, 3, 4, 5, 6) and the per-pass uniforms; returns the passes to dispatch
  writeBloom() {
    const b = this.post.bloom, dims = this.bloomDims, q = Math.min(5, Math.max(1, b.quality ?? 5));
    const count = [0, 3, 3, 4, 5, 6][q], passes = [], dev = this.device;
    const ub = (i, src, dst, mode, hasAdd, k = [0, 0], tint = [0, 0, 0], add = [0, 0]) => {
      const a = new ArrayBuffer(64), u = new Uint32Array(a), f = new Float32Array(a);
      u.set([src[0], src[1], mode, hasAdd, dst[0], dst[1], add[0], add[1]], 0); f.set([k[0], k[1], 0, 0, ...tint, 0], 8);
      dev.queue.writeBuffer(this.bloomUBs[i], 0, a);
    };
    ub(0, [this.W, this.H], dims[0], 0, 0); passes.push({ i: 0, pipe: this.downPipe, size: dims[0] });
    for (let k = 1; k < 6; k++) { ub(k, dims[k - 1], dims[k], 1, 0); passes.push({ i: k, pipe: this.downPipe, size: dims[k] }); }
    const scale = (b.intensity ?? 0.675) / 6;
    for (let st = 0; st < count; st++) {
      const s = 5 - st, dim = dims[s], size = b.sizes[5 - st];      // Bloom6 on the coarsest stage
      const R = dim[0] * size * (b.sizeScale ?? 4) * 0.01 * 0.5;
      const Rc = Math.min(31, Math.max(1e-5, R)), N = Math.min(31, Math.ceil(Rc));
      const tint = b.tints[5 - st].map(t => t * scale), add = st ? dims[s + 1] : [0, 0];
      ub(6 + 2 * st, dim, dim, 2, 0, [Rc, N]);
      ub(7 + 2 * st, dim, dim, 3, st ? 1 : 0, [Rc, N], tint, add);
      passes.push({ i: 6 + 2 * st, pipe: this.blurPipe, size: dim }, { i: 7 + 2 * st, pipe: this.blurPipe, size: dim });
    }
    this.bloomResult = { buf: (count - 1) % 2, dim: dims[6 - count] };
    return passes;
  }

  writePost() {
    const p = this.post, b = new ArrayBuffer(112), u = new Uint32Array(b), v = new Float32Array(b);
    const dn = !p.denoise ? 0 : (p.denoiser === 'oidn' && this.oidnAt === this.samples ? 2 : 1);
    u.set([this.W, this.H, dn, p.skin ? 1 : 0], 0);
    v.set([...p.wb, p.exposure, p.falseColour ? 1 : 0, p.zebra || 0, 0, performance.now() / 1000], 4);
    // skin scatter widths (mm) and the camera's pixels per mm at 1 m (focal length in px / 1000)
    const c = this.cam, pxPerMm1m = c ? c.focalMm / c.sensorW * this.W / 1000 : 0;
    v.set([...(p.sssMm || [1.4, 0.6, 0.4]), pxPerMm1m, ...(p.sssMix || [0.55, 0.35, 0.2]), 0], 12);
    const br = this.bloomOn ? this.bloomResult.dim : [1, 1];
    v.set([br[0], br[1], this.bloomOn ? 1 : 0, 0], 20);   // Post.bloom: the 6th vec4
    this.device.queue.writeBuffer(this.postBuf, 0, b);
  }

  get converged() { return this.samples >= this.maxSamples; }

  // SVGF buffers, allocated on first use: the aux of the frame before a move, the integrated result, the prior
  ensureTemporal() {
    if (this.stateBuf) return;
    const n = this.W * this.H, S = GPUBufferUsage.STORAGE;
    this.prevAux = this.device.createBuffer({ size: n * 48, usage: S | GPUBufferUsage.COPY_DST });
    this.stateBuf = this.device.createBuffer({ size: n * 32, usage: S });
    this.priorBuf = this.device.createBuffer({ size: n * 32, usage: S });
    this.dirtyBind = true;
  }

  writeCams(prev) {
    const c = this.curCam, p = prev || c, v = new Float32Array(32);
    v.set([...c.pos, c.halfW, ...c.right, c.halfH, ...c.up, c.fd, ...c.fwd, prev ? 1 : 0], 0);
    v.set([...p.pos, p.halfW, ...p.right, p.halfH, ...p.up, p.fd, ...p.fwd, 0], 16);
    this.device.queue.writeBuffer(this.camsBuf, 0, v);
  }

  // Open Image Denoise on the current image (post.denoiser = 'oidn' runs it by itself once converged).
  // Loads oidn-webgpu and its weights on first use (this.oidnModuleUrl, this.oidnWeightsUrl).
  denoiseOIDN() {
    if (this.oidnBusy) return this.oidnBusy;
    const run = async () => {
      const W = this.W, H = this.H, at = this.samples, d = this.device;
      if (!this.oidn) {
        const mod = await import(this.oidnModuleUrl);
        this.oidn = await mod.loadDenoiser(this.oidnWeightsUrl, { device: d, hdr: true });
      }
      if (!this.oidnIn || this.oidnIn.W !== W || this.oidnIn.H !== H) {
        this.oidnIn?.bufs.forEach(b => b.destroy());
        const bufs = [0, 1, 2].map(() => d.createBuffer({ size: W * H * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
        this.oidnIn = { W, H, bufs };
      }
      const [col, alb, nrm] = this.oidnIn.bufs;
      const bg = d.createBindGroup({
        layout: this.packPipe.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: this.passBufs[0] } }, { binding: 1, resource: { buffer: this.accumBuf } },
          { binding: 2, resource: { buffer: this.auxBuf } }, { binding: 9, resource: { buffer: col } },
          { binding: 10, resource: { buffer: alb } }, { binding: 11, resource: { buffer: nrm } },
        ],
      });
      const enc = d.createCommandEncoder(), p = enc.beginComputePass();
      p.setPipeline(this.packPipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8)); p.end();
      d.queue.submit([enc.finish()]);
      const img = b => ({ data: b, width: W, height: H });
      const res = await this.oidn.denoise({ color: img(col), albedo: img(alb), normal: img(nrm) }, { inputScale: this.post.exposure || 1, priority: 'throughput' });   // 'responsive' slices it into 16 ms parts: 100x slower
      if (this.W !== W || this.H !== H || this.samples !== at) return false;   // the image moved on meanwhile
      const e2 = d.createCommandEncoder();
      e2.copyBufferToBuffer(res.output.data, 0, this.denoisedBuf(), 0, W * H * 16);
      d.queue.submit([e2.finish()]);
      this.denoisedAt = at; this.oidnAt = at;
      return true;
    };
    this.oidnBusy = run()
      .catch(e => { this.oidnError = String(e?.message || e); console.warn('Mirage WR: OIDN failed', e); return false; })
      .finally(() => { this.oidnBusy = null; });
    return this.oidnBusy;
  }

  // the buffer the last a-trous pass writes (passes alternate A -> B, B -> A)
  denoisedBuf() { return this.denoisePasses % 2 ? this.denB : this.denA; }

  // trace (if not converged), resolve and present
  render() {
    if (!this.W || this.lost) return;
    const mode = this.post.denoise ? (this.post.denoiser || 'atrous') : 'off';
    const temporal = mode === 'svgf';
    if (temporal) this.ensureTemporal();
    this.bind();
    const d = this.device, enc = d.createCommandEncoder();
    const gx = Math.ceil(this.W / 8), gy = Math.ceil(this.H / 8);
    d.queue.writeBuffer(this.passBufs[0], 12, new Uint32Array([temporal ? 1 : 0]));
    const restart = this.samples === 0;
    if (!this.converged && this.writeFrame()) {
      // SVGF: on a restart keep the old geometry, then reproject the old result into the new view
      const reproject = temporal && restart && this.captureBind;
      if (reproject) {
        this.writeCams(this.camMoved && this.lastCam ? this.lastCam : null);
        enc.copyBufferToBuffer(this.auxBuf, 0, this.prevAux, 0, this.W * this.H * 48);
      }
      const p = enc.beginComputePass(); p.setPipeline(this.tracePipe); p.setBindGroup(0, this.traceBind); p.dispatchWorkgroups(gx, gy);
      if (reproject) { p.setPipeline(this.capturePipe); p.setBindGroup(0, this.captureBind); p.dispatchWorkgroups(gx, gy); }
      p.end();
      this.samples += this.spp; this.frame++;
      this.lastCam = this.curCam; this.camMoved = false;
    }
    if (mode === 'oidn' && this.converged && this.oidnAt !== this.samples && !this.oidnBusy && !this.oidnError) this.denoiseOIDN();
    if (mode === 'off') this.denoisedAt = -1;
    else if (this.denoisedAt !== this.samples) {
      // only when there are new samples: a converged image is not filtered again every frame
      const q = enc.beginComputePass();
      q.setPipeline(this.prepPipe); q.setBindGroup(0, this.prepBind); q.dispatchWorkgroups(gx, gy);
      q.setPipeline(this.atrousPipe);
      for (const b of this.atrousBinds) { q.setBindGroup(0, b); q.dispatchWorkgroups(gx, gy); }
      q.end();
      this.denoisedAt = this.samples;
    }
    this.bloomOn = (this.post.bloom?.intensity ?? 0) > 0;
    const bloomPasses = this.bloomOn ? this.writeBloom() : null;
    this.writePost();
    const r = enc.beginComputePass(); r.setPipeline(this.resolvePipe); r.setBindGroup(0, this.resolveBind); r.dispatchWorkgroups(gx, gy);
    if (bloomPasses) {
      for (const bp of bloomPasses) {
        r.setPipeline(bp.pipe); r.setBindGroup(0, this.bloomBGs[bp.i]);
        r.dispatchWorkgroups(Math.ceil(bp.size[0] / 8), Math.ceil(bp.size[1] / 8));
      }
      r.setPipeline(this.finishPipe); r.setBindGroup(0, this.finishBinds[this.bloomResult.buf]); r.dispatchWorkgroups(gx, gy);
    }
    r.end();
    const view = this.ctx.getCurrentTexture().createView();
    const bp = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    bp.setPipeline(this.blitPipe); bp.setBindGroup(0, this.blitBind); bp.draw(3); bp.end();
    this.blank = false;
    d.queue.submit([enc.finish()]);
  }

  // RGBA8 sRGB pixels of the current displayed (tone-mapped) image
  async readPixels() {
    if (this.blank) this.render();   // read right after a resize: draw a frame first, not an empty image
    const W = this.W, H = this.H, bpr = Math.ceil(W * 8 / 256) * 256;
    const buf = this.device.createBuffer({ size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.outTex }, { buffer: buf, bytesPerRow: bpr }, [W, H]);
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const src = new Uint16Array(buf.getMappedRange()), out = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const s = y * bpr / 2 + x * 4, o = (y * W + x) * 4;
      for (let k = 0; k < 3; k++) out[o + k] = Math.round(Math.min(1, Math.max(0, half(src[s + k]))) * 255);
      out[o + 3] = 255;
    }
    buf.unmap(); buf.destroy();
    return new ImageData(out, W, H);
  }

  // linear exposed HDR (Float32Array rgba) for metering, histogram and false colour
  async readHDR() {
    if (this.blank) this.render();
    const n = this.W * this.H * 16;
    const buf = this.device.createBuffer({ size: n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.hdrBuf, 0, buf, 0, n);
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(buf.getMappedRange().slice(0));
    buf.unmap(); buf.destroy();
    return out;
  }
}

function half(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}
export const norm = v => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
