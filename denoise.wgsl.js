// Denoiser: edge-avoiding à-trous wavelet filter, guided by variance (after Dammertz et al. 2010,
// "Edge-Avoiding À-Trous Wavelet Transform for fast Global Illumination Filtering", and the spatial part of
// Schied et al. 2017, "Spatiotemporal Variance-Guided Filtering").
//
// prep:   accumulated radiance / first-hit albedo -> irradiance, plus the variance of its luminance mean.
// atrous: one 5x5 B3-spline pass with holes (step 1, 2, 4, 8, 16), stopped at normal, depth and luminance
//         edges; the luminance tolerance follows the local noise, so converged pixels are left alone.
// The resolve multiplies the albedo back in (textures stay sharp: they never pass through the filter).
export const DENOISE_WGSL = /* wgsl */`
struct Pass { size: vec4u };   // width, height, step (pixels), 0
@group(0) @binding(0) var<uniform> D: Pass;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> aux: array<vec4f>;      // 3 per pixel: albedo+depth, normal+skin, moment
@group(0) @binding(3) var<storage, read> src: array<vec4f>;      // rgb irradiance, w = variance of its luminance
@group(0) @binding(4) var<storage, read_write> dst: array<vec4f>;

const LUM = vec3f(0.2126, 0.7152, 0.0722);
const SIGMA_L = 4.0;     // luminance edge-stopping, in standard deviations of the local noise
const SIGMA_N = 128.0;   // normal edge-stopping exponent
const SIGMA_Z = 0.02;    // depth tolerance, relative to depth, per pixel of step

// mean first-hit albedo over all samples (one sample's albedo would undo depth-of-field and antialiasing blur)
fn albedo(p: u32) -> vec3f { return max(aux[3u * p + 2u].yzw / max(accum[p].w, 1.0), vec3f(0.02)); }

@compute @workgroup_size(8, 8)
fn prep(@builtin(global_invocation_id) gid: vec3u) {
  let W = D.size.x; let H = D.size.y;
  if (gid.x >= W || gid.y >= H) { return; }
  let p = gid.y * W + gid.x;
  let a = accum[p];
  let n = max(a.w, 1.0);
  let mean = a.rgb / n;
  let m = dot(mean, LUM);
  let m2 = aux[3u * p + 2u].x / n;
  let alb = albedo(p);
  let irr = mean / alb;
  var v = max(m2 - m * m, 0.0) / n;                   // variance of the pixel's mean
  let la = max(dot(alb, LUM), 0.02);
  v = v / (la * la);
  if (n < 4.0) {
    // too few samples for a per-pixel variance (one sample has none): estimate it spatially, over 7x7
    // neighbours on the same surface, as SVGF does while history is short
    let W = i32(D.size.x); let H = i32(D.size.y);
    let z0 = aux[3u * p].w; let n0 = aux[3u * p + 1u].xyz;
    var s1 = 0.0; var s2 = 0.0; var ws = 0.0;
    for (var j = -3; j <= 3; j++) {
      for (var i = -3; i <= 3; i++) {
        let q = u32(clamp(i32(gid.y) + j, 0, H - 1) * W + clamp(i32(gid.x) + i, 0, W - 1));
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
`;
