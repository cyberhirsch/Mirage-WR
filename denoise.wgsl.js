// Denoiser: edge-avoiding à-trous wavelet filter, guided by variance (after Dammertz et al. 2010,
// "Edge-Avoiding À-Trous Wavelet Transform for fast Global Illumination Filtering", and Schied et al. 2017,
// "Spatiotemporal Variance-Guided Filtering").
//
// capture: (SVGF only) when the camera moves, reproject the last frame's integrated irradiance and moments
//          into the new view and freeze them as a prior; disoccluded pixels get none.
// prep:    accumulated radiance / mean first-hit albedo -> irradiance, combined with the prior, plus the
//          variance of its luminance mean.
// atrous:  one 5x5 B3-spline pass with holes (step 1, 2, 4, 8, 16), stopped at normal, depth and luminance
//          edges; the luminance tolerance follows the local noise, so converged pixels are left alone.
// pack:    color, albedo and normal buffers for Open Image Denoise.
// The resolve multiplies the albedo back in (textures stay sharp: they never pass through the filter).
export const DENOISE_WGSL = /* wgsl */`
struct Pass { size: vec4u };   // width, height, step (pixels), temporal (prep: 1 = use the prior)
struct Cams {                  // camera of this frame and of the frame before the move (mirage.js camVec)
  pos: vec4f, right: vec4f, up: vec4f, fwd: vec4f,          // w: halfW, halfH, fd, valid (1 = reproject)
  ppos: vec4f, pright: vec4f, pup: vec4f, pfwd: vec4f,      // w: halfW, halfH, fd, 0
};
@group(0) @binding(0) var<uniform> D: Pass;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> aux: array<vec4f>;      // 3 per pixel: albedo+depth, normal+skin, (moment, albedo sum)
@group(0) @binding(3) var<storage, read> src: array<vec4f>;      // rgb irradiance, w = variance of its luminance
@group(0) @binding(4) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(5) var<storage, read> prevAux: array<vec4f>;  // aux of the frame before the move
@group(0) @binding(6) var<storage, read_write> state: array<vec4f>;   // 2 per pixel: (irradiance, samples), (m1, m2)
@group(0) @binding(7) var<storage, read_write> prior: array<vec4f>;   // 2 per pixel, same layout, frozen at the move
@group(0) @binding(8) var<uniform> C: Cams;
@group(0) @binding(9) var<storage, read_write> oColor: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> oAlbedo: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> oNormal: array<vec4f>;

const LUM = vec3f(0.2126, 0.7152, 0.0722);
const SIGMA_L = 4.0;     // luminance edge-stopping, in standard deviations of the local noise
const SIGMA_N = 128.0;   // normal edge-stopping exponent
const SIGMA_Z = 0.02;    // depth tolerance, relative to depth, per pixel of step
const PRIOR_CAP = 8.0;   // the reprojected history counts as at most this many samples (limits ghosting)

// mean first-hit albedo over all samples (one sample's albedo would undo depth-of-field and antialiasing blur)
fn albedoMean(p: u32) -> vec3f { return aux[3u * p + 2u].yzw / max(accum[p].w, 1.0); }
fn albedo(p: u32) -> vec3f { return max(albedoMean(p), vec3f(0.02)); }

@compute @workgroup_size(8, 8)
fn capture(@builtin(global_invocation_id) gid: vec3u) {
  let W = D.size.x; let H = D.size.y;
  if (gid.x >= W || gid.y >= H) { return; }
  let p = gid.y * W + gid.x;
  prior[2u * p] = vec4f(0.0); prior[2u * p + 1u] = vec4f(0.0);
  let z = aux[3u * p].w;
  if (C.fwd.w < 0.5 || z <= 0.0) { return; }
  // world position of this pixel's first hit (pinhole through the pixel centre)
  let jx = (f32(gid.x) + 0.5) / f32(W) * 2.0 - 1.0;
  let jy = 1.0 - (f32(gid.y) + 0.5) / f32(H) * 2.0;
  let dir = normalize(C.fwd.xyz * C.up.w + C.right.xyz * (jx * C.pos.w) + C.up.xyz * (jy * C.right.w));
  let P = C.pos.xyz + dir * z;
  // ... seen from the previous camera
  let v = P - C.ppos.xyz;
  let zz = dot(v, C.pfwd.xyz);
  if (zz <= 1e-4) { return; }
  let px = dot(v, C.pright.xyz) / zz * C.pup.w / C.ppos.w;
  let py = dot(v, C.pup.xyz) / zz * C.pup.w / C.pright.w;
  let sx = (px + 1.0) * 0.5 * f32(W); let sy = (1.0 - py) * 0.5 * f32(H);
  if (sx < 0.0 || sy < 0.0 || sx >= f32(W) || sy >= f32(H)) { return; }
  let q = u32(sy) * W + u32(sx);
  // the same surface? depth and normal must agree, else it was hidden before (disocclusion)
  let dist = length(v);
  let zq = prevAux[3u * q].w;
  if (zq <= 0.0 || abs(zq - dist) > 0.03 * dist + 0.01) { return; }
  if (dot(prevAux[3u * q + 1u].xyz, aux[3u * p + 1u].xyz) < 0.9) { return; }
  let s0 = state[2u * q];
  prior[2u * p] = vec4f(s0.rgb, min(s0.w, PRIOR_CAP));
  prior[2u * p + 1u] = state[2u * q + 1u];
}

@compute @workgroup_size(8, 8)
fn prep(@builtin(global_invocation_id) gid: vec3u) {
  let W = D.size.x; let H = D.size.y;
  if (gid.x >= W || gid.y >= H) { return; }
  let p = gid.y * W + gid.x;
  let a = accum[p];
  let n = max(a.w, 1.0);
  let alb = albedo(p);
  let la = max(dot(alb, LUM), 0.02);
  var irr = a.rgb / n / alb;
  var m1 = dot(irr, LUM);
  var m2 = aux[3u * p + 2u].x / n / (la * la);   // mean squared sample luminance, demodulated
  var N = n;
  if (D.size.w == 1u) {
    let p0 = prior[2u * p];
    if (p0.w > 0.0) {
      let p1 = prior[2u * p + 1u];
      N = n + p0.w;
      irr = (irr * n + p0.rgb * p0.w) / N;
      m1 = (m1 * n + p1.x * p0.w) / N;
      m2 = (m2 * n + p1.y * p0.w) / N;
    }
    state[2u * p] = vec4f(irr, N);
    state[2u * p + 1u] = vec4f(m1, m2, 0.0, 0.0);
  }
  var v = max(m2 - m1 * m1, 0.0) / N;                 // variance of the pixel's mean
  if (N < 4.0) {
    // too few samples for a per-pixel variance (one sample has none): estimate it spatially, over 7x7
    // neighbours on the same surface, as SVGF does while history is short
    let iW = i32(W); let iH = i32(H);
    let z0 = aux[3u * p].w; let n0 = aux[3u * p + 1u].xyz;
    var s1 = 0.0; var s2 = 0.0; var ws = 0.0;
    for (var j = -3; j <= 3; j++) {
      for (var i = -3; i <= 3; i++) {
        let q = u32(clamp(i32(gid.y) + j, 0, iH - 1) * iW + clamp(i32(gid.x) + i, 0, iW - 1));
        let aq = accum[q];
        let w = pow(max(dot(n0, aux[3u * q + 1u].xyz), 0.0), 32.0)
              * exp(-abs(aux[3u * q].w - z0) / (0.05 * z0 + 1e-4));
        let l = dot(aq.rgb / max(aq.w, 1.0) / albedo(q), LUM);
        s1 += l * w; s2 += l * l * w; ws += w;
      }
    }
    if (ws > 0.0) { let mu = s1 / ws; v = max(s2 / ws - mu * mu, v); }
  }
  dst[p] = vec4f(irr, v);
}

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) gid: vec3u) {
  let W = i32(D.size.x); let H = i32(D.size.y);
  let x = i32(gid.x); let y = i32(gid.y);
  if (x >= W || y >= H) { return; }
  let p = u32(y * W + x);
  let c0 = src[p];
  let z0 = aux[3u * p].w;
  if (z0 <= 0.0) { dst[p] = c0; return; }            // background or a light seen directly: not filtered
  let n0 = aux[3u * p + 1u].xyz;
  let l0 = dot(c0.rgb, LUM);
  let step = i32(D.size.z);

  // local noise: the variance blurred over 3x3, as SVGF does
  var gv = 0.0; var gw = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let q = u32(clamp(y + j, 0, H - 1) * W + clamp(x + i, 0, W - 1));
      let k = select(0.25, 0.5, i == 0) * select(0.25, 0.5, j == 0);
      gv += src[q].w * k; gw += k;
    }
  }
  let sigL = SIGMA_L * sqrt(max(gv / gw, 0.0)) + 1e-5;

  let h = array<f32, 5>(1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0);
  var sum = vec3f(0.0); var wsum = 0.0; var vsum = 0.0;
  for (var j = -2; j <= 2; j++) {
    for (var i = -2; i <= 2; i++) {
      let xx = x + i * step; let yy = y + j * step;
      if (xx < 0 || yy < 0 || xx >= W || yy >= H) { continue; }
      let q = u32(yy * W + xx);
      let zq = aux[3u * q].w;
      if (zq <= 0.0) { continue; }
      let cq = src[q];
      let wn = pow(max(dot(n0, aux[3u * q + 1u].xyz), 0.0), SIGMA_N);
      let wz = exp(-abs(zq - z0) / (SIGMA_Z * z0 * f32(step * max(abs(i), abs(j))) + 1e-4));
      let wl = exp(-abs(dot(cq.rgb, LUM) - l0) / sigL);
      let w = h[i + 2] * h[j + 2] * wn * wz * wl;
      sum += cq.rgb * w; wsum += w; vsum += w * w * cq.w;
    }
  }
  if (wsum <= 1e-8) { dst[p] = c0; return; }
  dst[p] = vec4f(sum / wsum, vsum / (wsum * wsum));
}

@compute @workgroup_size(8, 8)
fn pack(@builtin(global_invocation_id) gid: vec3u) {
  let W = D.size.x; let H = D.size.y;
  if (gid.x >= W || gid.y >= H) { return; }
  let p = gid.y * W + gid.x;
  let a = accum[p];
  oColor[p] = vec4f(max(a.rgb / max(a.w, 1.0), vec3f(0.0)), 1.0);
  oAlbedo[p] = vec4f(clamp(albedoMean(p), vec3f(0.0), vec3f(1.0)), 1.0);
  let z = aux[3u * p].w;
  let n = select(vec3f(0.0), aux[3u * p + 1u].xyz, z > 0.0);
  oNormal[p] = vec4f(n * 0.5 + 0.5, 1.0);
}
`;
