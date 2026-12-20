// Resolve: average (or the denoiser's result, denoise.wgsl.js) -> skin subsurface blur -> white balance,
// exposure -> ACES -> display.
export const RESOLVE_WGSL = /* wgsl */`
struct Post {
  size: vec4u,        // width, height, denoise (0/1), skin sss (0/1)
  wb: vec4f,          // rgb white-balance gains, w = exposure scale
  view: vec4f,        // x = false colour (0/1), y = zebra threshold (0 off), z = sss radius px, w = time
};
@group(0) @binding(0) var<uniform> P: Post;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> aux: array<vec4f>;
@group(0) @binding(3) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read_write> hdr: array<vec4f>;   // linear, exposed, before tonemap (for meter/histogram/export)
@group(0) @binding(5) var<storage, read> den: array<vec4f>;         // denoised irradiance (size.z = 1) or radiance (2)

fn rad(x: i32, y: i32) -> vec3f {
  let W = i32(P.size.x); let H = i32(P.size.y);
  let p = u32(clamp(y, 0, H - 1) * W + clamp(x, 0, W - 1));
  let a = accum[p];
  if (P.size.z == 1u) { return den[p].rgb * max(aux[3u * p + 2u].yzw / max(a.w, 1.0), vec3f(0.02)); }
  if (P.size.z == 2u) { return den[p].rgb; }   // Open Image Denoise: full radiance
  return a.rgb / max(a.w, 1.0);
}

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

  // skin: edge-aware subsurface blur on demodulated radiance
  let skin = n0.w;
  let doSkin = P.size.w == 1u && skin > 0.0;
  if (doSkin) {
    let alb0 = max(a0.rgb, vec3f(0.02));
    var acc = vec3f(0.0); var wsum = 0.0;
    let R = select(2, i32(max(P.view.z, 1.0)), doSkin);
    let step = select(1, max(1, R / 3), doSkin);
    for (var j = -R; j <= R; j += step) {
      for (var i = -R; i <= R; i += step) {
        let xx = clamp(x + i, 0, i32(W) - 1); let yy = clamp(y + j, 0, i32(H) - 1);
        let q = u32(yy * i32(W) + xx);
        let a1 = aux[3u * q]; let n1 = aux[3u * q + 1u];
        let wn = pow(max(dot(n0.xyz, n1.xyz), 0.0), select(64.0, 4.0, doSkin));
        let wd = exp(-abs(a1.w - a0.w) / max(0.02 * a0.w, 1e-3));
        let r2 = f32(i * i + j * j);
        let ws = exp(-r2 / max(f32(R * R) * 0.5, 1.0));
        var w = wn * wd * ws;
        if (doSkin) { w *= select(0.0, 1.0, n1.w > 0.0); }
        let irr = rad(xx, yy) / max(a1.rgb, vec3f(0.02));
        acc += irr * w; wsum += w;
      }
    }
    if (wsum > 0.0) {
      let blurred = acc / wsum * alb0;
      // skin: red scatters farther than green and blue
      let k = select(vec3f(1.0), vec3f(0.85, 0.55, 0.45) * skin, doSkin);
      c = mix(c, blurred, select(vec3f(1.0), k, doSkin));
    }
  }

  let e = c * P.wb.rgb * P.wb.w;
  hdr[pix] = vec4f(e, 1.0);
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
