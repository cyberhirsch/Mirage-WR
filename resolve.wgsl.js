// Resolve: average (or the denoiser's result, denoise.wgsl.js) -> skin subsurface blur -> white balance,
// exposure -> ACES -> display.
export const RESOLVE_WGSL = /* wgsl */`
struct Post {
  size: vec4u,        // width, height, denoise (0/1), skin sss (0/1)
  wb: vec4f,          // rgb white-balance gains, w = exposure scale
  view: vec4f,        // x = false colour (0/1), y = zebra threshold (0 off), z = unused, w = time
  sss: vec4f,         // rgb = width of the wide scattering lobe per channel in mm (Gaussian sigma), w = pixels per mm at 1 m
  sssMix: vec4f,      // rgb = share of light in that wide lobe (the rest stays sharp)
  bloom: vec4f,       // x, y = size of the bloom result (half res), z = bloom on (1: main writes hdr only, final tone maps)
};
@group(0) @binding(0) var<uniform> P: Post;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> aux: array<vec4f>;
@group(0) @binding(3) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read_write> hdr: array<vec4f>;   // linear, exposed, before tonemap (for meter/histogram/export)
@group(0) @binding(6) var<storage, read> bloomTex: array<vec4f>;   // bloom.wgsl.js result, half res
@group(0) @binding(5) var<storage, read> den: array<vec4f>;         // denoised irradiance (size.z = 1) or radiance (2)

fn rad(x: i32, y: i32) -> vec3f {
  let W = i32(P.size.x); let H = i32(P.size.y);
  let p = u32(clamp(y, 0, H - 1) * W + clamp(x, 0, W - 1));
  let a = accum[p];
  if (P.size.z == 1u) { return den[p].rgb * max(aux[3u * p + 2u].yzw / max(a.w, 1.0), vec3f(0.02)); }
  if (P.size.z == 2u) { return den[p].rgb; }   // Open Image Denoise: full radiance
  return a.rgb / max(a.w, 1.0);
}

// mean first-hit albedo over all samples (one sample's would undo depth of field and antialiasing)
fn albMean(p: u32) -> vec3f { return max(aux[3u * p + 2u].yzw / max(accum[p].w, 1.0), vec3f(0.02)); }

fn aces(x: vec3f) -> vec3f {
  // ACES fitted (Narkowicz), close to UE's default filmic curve
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn falseColour(l: f32) -> vec3f {
  // stops relative to middle grey (0.18)
  let s = log2(max(l, 1e-6) / 0.18);
  if (s < -6.0) { return vec3f(0.3, 0.0, 0.5); }
  if (s < -4.0) { return vec3f(0.0, 0.2, 0.9); }
  if (s < -2.0) { return vec3f(0.0, 0.6, 0.9); }
  if (s < -0.5) { return vec3f(0.4, 0.4, 0.4); }
  if (s < 0.5) { return vec3f(0.2, 0.8, 0.2); }
  if (s < 1.5) { return vec3f(0.85, 0.85, 0.85); }
  if (s < 2.5) { return vec3f(1.0, 0.9, 0.0); }
  if (s < 3.5) { return vec3f(1.0, 0.5, 0.0); }
  return vec3f(1.0, 0.0, 0.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = P.size.x; let H = P.size.y;
  if (gid.x >= W || gid.y >= H) { return; }
  let x = i32(gid.x); let y = i32(gid.y);
  let pix = gid.y * W + gid.x;
  var c = rad(x, y);
  let a0 = aux[3u * pix]; let n0 = aux[3u * pix + 1u];

  // skin: edge-aware subsurface blur on demodulated irradiance, sized in millimetres on the skin. Skin's diffusion
  // profile (d'Eon & Luebke's six-Gaussian fit) keeps most light in narrow lobes and sends part of the red into a
  // wide tail: modelled as sharp + one wide Gaussian per channel (width P.sss.rgb, share P.sssMix.rgb), converted to
  // pixels by the hit distance (a0.w, m) and the camera's pixels per mm at 1 m. Taps span the red width, at most 15 x 15
  let skin = n0.w;
  if (P.size.w == 1u && skin > 0.0) {
    let alb0 = albMean(pix);
    let pxPerMm = P.sss.w / max(a0.w, 0.05);
    let sig = max(P.sss.rgb * pxPerMm, vec3f(0.35));            // sigma in px per channel
    let R = i32(min(ceil(2.5 * sig.r), 48.0));                 // reach: 2.5 sigma of red, at most 48 px
    let step = max(1, (R + 6) / 7);
    var acc = vec3f(0.0); var wsum = vec3f(0.0);
    let inv2s2 = 1.0 / (2.0 * sig * sig);
    for (var j = -R; j <= R; j += step) {
      for (var i = -R; i <= R; i += step) {
        let xx = clamp(x + i, 0, i32(W) - 1); let yy = clamp(y + j, 0, i32(H) - 1);
        let q = u32(yy * i32(W) + xx);
        let a1 = aux[3u * q]; let n1 = aux[3u * q + 1u];
        if (n1.w <= 0.0) { continue; }                           // only skin feeds skin
        let wn = pow(max(dot(n0.xyz, n1.xyz), 0.0), 2.0);       // soft: pores and fine normal detail still scatter
        let wd = exp(-abs(a1.w - a0.w) / max(0.01 * a0.w + 0.004, 1e-3));   // ~4 mm + 1 % of distance: stops at silhouettes
        let r2 = f32(i * i + j * j);
        let w = exp(-r2 * inv2s2) * (wn * wd);
        acc += rad(xx, yy) / albMean(q) * w; wsum += w;
      }
    }
    let blurred = acc / max(wsum, vec3f(1e-6)) * alb0;
    c = mix(c, blurred, select(vec3f(0.0), P.sssMix.rgb * skin, wsum.r > 0.0));
  }

  let e = c * P.wb.rgb * P.wb.w;
  hdr[pix] = vec4f(e, 1.0);
  if (P.bloom.z > 0.5) { return; }   // bloom on: the final pass tone maps
  display(x, y, e);
}

fn bloomAt(u: f32, v: f32) -> vec3f {   // bilinear, edges clamped (UE: bloom UV clamped to its bilinear bounds)
  let W = i32(P.bloom.x); let H = i32(P.bloom.y);
  let uc = clamp(u, 0.0, f32(W - 1)); let vc = clamp(v, 0.0, f32(H - 1));
  let x0 = i32(floor(uc)); let y0 = i32(floor(vc)); let fx = uc - floor(uc); let fy = vc - floor(vc);
  let x1 = min(x0 + 1, W - 1); let y1 = min(y0 + 1, H - 1);
  let a = mix(bloomTex[u32(y0 * W + x0)].rgb, bloomTex[u32(y0 * W + x1)].rgb, fx);
  let b = mix(bloomTex[u32(y1 * W + x0)].rgb, bloomTex[u32(y1 * W + x1)].rgb, fx);
  return mix(a, b, fy);
}

// bloom on: image + bloom (both linear, exposed), then the tone curve, as UE's tonemapper does
@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) gid: vec3u) {
  let W = P.size.x; let H = P.size.y;
  if (gid.x >= W || gid.y >= H) { return; }
  let u = (f32(gid.x) + 0.5) * P.bloom.x / f32(W) - 0.5;
  let v = (f32(gid.y) + 0.5) * P.bloom.y / f32(H) - 0.5;
  display(i32(gid.x), i32(gid.y), hdr[gid.y * W + gid.x].rgb + bloomAt(u, v));
}

fn display(x: i32, y: i32, e: vec3f) {
  var outc = pow(aces(e), vec3f(1.0 / 2.2));
  let lum = dot(e, vec3f(0.2126, 0.7152, 0.0722));
  if (P.view.x > 0.5) { outc = falseColour(lum); }
  if (P.view.y > 0.0 && dot(outc, vec3f(0.2126, 0.7152, 0.0722)) >= P.view.y) {
    if (((x + y + i32(P.view.w * 20.0)) / 4) % 2 == 0) { outc = vec3f(1.0, 0.0, 1.0); }
  }
  textureStore(outTex, vec2i(x, y), vec4f(outc, 1.0));
}
`;

export const BLIT_WGSL = /* wgsl */`
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct VO { @builtin(position) p: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  var o: VO; let x = f32((i << 1u) & 2u); let y = f32(i & 2u);
  o.p = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2f(x, y); return o;
}
@fragment fn fs(v: VO) -> @location(0) vec4f { return textureSampleLevel(tex, smp, v.uv, 0.0); }
`;
