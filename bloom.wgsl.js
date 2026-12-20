// Bloom: Unreal Engine 5's default "Standard" (Gaussian, BM_SOG) bloom, reimplemented from the 5.8 source.
//
// UE: PostProcessBloomSetup.cpp (AddGaussianBloomPasses), PostProcessDownsample.usf, PostProcessWeightedSampleSum.cpp,
// FilterPixelShader.usf, PostProcessTonemap.usf. Defaults (Scene.cpp): intensity 0.675, threshold -1 (none), size scale 4,
// sizes 0.3 / 1 / 2 / 10 / 30 / 64 % of the view width, tints 0.3465 / 0.138 / 0.1176 / 0.066 / 0.066 / 0.061.
//
// chain:  stage 0 = half-res 2x2 box of the exposed linear image (UE: half-res scene colour, no threshold);
//         stages 1..5 = 4x4 box downsamples (four bilinear taps on texel corners), each half the size, max(0).
// blur:   for k = 0..5 (coarsest stage first, Bloom6 .. Bloom1): radius R = stage width * size% * scale * 0.005,
//         clamped to 31 texels; separable discrete Gaussian exp(-16.7 (i/R)^2), i = -N..N, N = ceil(R),
//         normalised over all taps; taps outside the image read 0 (UE samples with a black border).
//         Horizontal pass plain, vertical pass * tint * intensity / 6, plus the coarser result upsampled bilinearly.
// The resolve adds the half-res result, upsampled bilinearly, to the image before the tone curve.
export const BLOOM_WGSL = /* wgsl */`
struct Pass {
  src: vec4u,      // width, height of the input; mode (0 down0, 1 down, 2 blurH, 3 blurV); hasAdd
  dst: vec4u,      // width, height of the output; add width, height
  k: vec4f,        // R (Gaussian radius in texels), N (taps each side), 0, 0
  tint: vec4f,     // rgb = tint * intensity / 6 (blurV)
};
@group(0) @binding(0) var<uniform> U: Pass;
@group(0) @binding(1) var<storage, read> src: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(3) var<storage, read> addIn: array<vec4f>;

fn texClamp(x: i32, y: i32) -> vec3f {
  let W = i32(U.src.x); let H = i32(U.src.y);
  return src[u32(clamp(y, 0, H - 1) * W + clamp(x, 0, W - 1))].rgb;
}
// bilinear sample of src at texel-space position (centre of texel i at i), edges replicated
fn bilinearClamp(u: f32, v: f32) -> vec3f {
  let x0 = floor(u); let y0 = floor(v); let fx = u - x0; let fy = v - y0;
  let ix = i32(x0); let iy = i32(y0);
  return mix(mix(texClamp(ix, iy), texClamp(ix + 1, iy), fx), mix(texClamp(ix, iy + 1), texClamp(ix + 1, iy + 1), fx), fy);
}
fn addTex(x: i32, y: i32) -> vec3f {   // the coarser result, black outside (UE: AM_Border)
  let W = i32(U.dst.z); let H = i32(U.dst.w);
  if (x < 0 || y < 0 || x >= W || y >= H) { return vec3f(0.0); }
  return addIn[u32(y * W + x)].rgb;
}

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= U.dst.x || gid.y >= U.dst.y) { return; }
  // output pixel centre in input texel space (UE: UV = SvPosition * Output_ExtentInverse)
  let u = (f32(gid.x) + 0.5) * f32(U.src.x) / f32(U.dst.x) - 0.5;
  let v = (f32(gid.y) + 0.5) * f32(U.src.y) / f32(U.dst.y) - 0.5;
  var c: vec3f;
  if (U.src.z == 0u) {
    c = bilinearClamp(u, v);                                       // 2x2 box: full -> half
  } else {
    c = 0.25 * (bilinearClamp(u - 1.0, v - 1.0) + bilinearClamp(u + 1.0, v - 1.0)
              + bilinearClamp(u - 1.0, v + 1.0) + bilinearClamp(u + 1.0, v + 1.0));   // 4x4 box
  }
  dst[gid.y * U.dst.x + gid.x] = vec4f(max(c, vec3f(0.0)), 1.0);
}

@compute @workgroup_size(8, 8)
fn blur(@builtin(global_invocation_id) gid: vec3u) {
  let W = i32(U.src.x); let H = i32(U.src.y);
  let x = i32(gid.x); let y = i32(gid.y);
  if (x >= W || y >= H) { return; }
  let R = U.k.x; let N = i32(U.k.y);
  let vertical = U.src.z == 3u;
  var sum = vec3f(0.0); var wsum = 0.0;
  for (var i = -N; i <= N; i++) {
    let t = f32(i) / R;
    let w = exp(-16.7 * t * t);
    wsum += w;
    let xx = select(x + i, x, vertical); let yy = select(y, y + i, vertical);
    if (xx < 0 || yy < 0 || xx >= W || yy >= H) { continue; }      // black border
    sum += src[u32(yy * W + xx)].rgb * w;
  }
  var c = sum / wsum;
  if (vertical) {
    c *= U.tint.rgb;
    if (U.src.w == 1u) {
      let u = (f32(x) + 0.5) * f32(U.dst.z) / f32(W) - 0.5;
      let v = (f32(y) + 0.5) * f32(U.dst.w) / f32(H) - 0.5;
      let x0 = floor(u); let y0 = floor(v); let fx = u - x0; let fy = v - y0;
      let ix = i32(x0); let iy = i32(y0);
      c += mix(mix(addTex(ix, iy), addTex(ix + 1, iy), fx), mix(addTex(ix, iy + 1), addTex(ix + 1, iy + 1), fx), fy);
    }
  }
  dst[u32(y * W + x)] = vec4f(c, 1.0);
}
`;
