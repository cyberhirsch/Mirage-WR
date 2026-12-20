// Mirage Web Renderer — WGSL path tracer.
// Derived from Mirage WR 0.4 (G:\Code\Experiments\32_Cybercity\mirage_wb.js): same binned-SAH BVH idea and sampling style,
// extended to a full path tracer: traced primary rays (thin lens), N photometric area lights with next-event estimation
// and multiple importance sampling, multi-bounce GI, alpha-tested cards, emitters visible to the camera and in reflections.
// Units: metres, radiance in cd/m^2 (nits). Exposure, white balance and tone mapping happen in the resolve pass.

export const TRACE_WGSL = /* wgsl */`
struct Frame {
  camPos: vec4f,      // xyz, w = lens radius (m)
  camRight: vec4f,    // xyz, w = sensor half-width at focus distance (m)
  camUp: vec4f,       // xyz, w = sensor half-height at focus distance (m)
  camFwd: vec4f,      // xyz, w = focus distance (m)
  size: vec4u,        // width, height, frame index, sample index
  counts: vec4u,      // lightCount, maxBounces, staticRoot, dynamicRoot (0xffffffff = none)
  env: vec4f,         // rgb = uniform env radiance (nits), w = env map enabled (1) and rotation in x of envParams
  envParams: vec4f,   // x = rotation (radians), y = emission scale, z = env map width, w = env map height
  misc: vec4f,        // x = spp this frame, y = clamp indirect (nits, 0 = off), z = render mode (0 full), w = dynamic tri base
  tex: vec4f,         // x = mip maps on (1) / mip 0 only (0), y = lod bias (levels)
};

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> nodes: array<vec4f>;
@group(0) @binding(2) var<storage, read> triPos: array<vec4f>;   // 3 per tri: xyz, w = material id (u32 bits, first vertex)
@group(0) @binding(3) var<storage, read> triNrm: array<vec4f>;   // 3 per tri: normal xyz, w = uv (pack2x16float bits)
@group(0) @binding(4) var<storage, read> mats: array<vec4f>;     // 4 per material
@group(0) @binding(5) var<storage, read> lights: array<vec4f>;   // 6 per light
@group(0) @binding(6) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> aux: array<vec4f>; // 3 per pixel: albedo+depth, normal+skin, (luminance moment, albedo sum)
@group(0) @binding(8) var tex512: texture_2d_array<f32>;          // texture arrays by size class (mirage.js TEX_SIZES)
@group(0) @binding(9) var samp: sampler;
@group(0) @binding(10) var envTex: texture_2d<f32>;
@group(0) @binding(11) var<storage, read> envCdf: array<f32>;    // marginal (h) + conditional (w*h) CDFs
@group(0) @binding(12) var tex1k: texture_2d_array<f32>;
@group(0) @binding(13) var tex2k: texture_2d_array<f32>;
@group(0) @binding(14) var tex4k: texture_2d_array<f32>;
@group(0) @binding(15) var tex8k: texture_2d_array<f32>;

const PI = 3.14159265358979;
const INF = 1e30;
const NONE = 0xffffffffu;

// ---------- random ----------
var<private> rng: u32;
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rnd() -> f32 { rng = pcg(rng); return f32(rng) * (1.0 / 4294967296.0); }

// ---------- geometry ----------
struct Hit { t: f32, tri: u32, u: f32, v: f32, light: i32 };

fn slab(o: vec3f, inv: vec3f, mn: vec3f, mx: vec3f, tmax: f32) -> f32 {
  let t0 = (mn - o) * inv; let t1 = (mx - o) * inv;
  let a = min(t0, t1); let b = max(t0, t1);
  let tn = max(max(a.x, a.y), max(a.z, 0.0)); let tf = min(min(b.x, b.y), min(b.z, tmax));
  return select(INF, tn, tn <= tf);
}

fn matOf(tri: u32) -> u32 { return bitcast<u32>(triPos[3u * tri].w); }
fn uvOf(k: u32) -> vec2f { return unpack2x16float(bitcast<u32>(triNrm[k].w)); }
fn triUV(b: u32, u: f32, v: f32) -> vec2f { return uvOf(b) * (1.0 - u - v) + uvOf(b + 1u) * u + uvOf(b + 2u) * v; }

// ray cone (Akenine-Moeller et al., Ray Tracing Gems ch. 20): footprint width at the ray origin and spread angle.
// Camera rays start at 0 width with one pixel's angle; every bounce widens the spread by the surface roughness
var<private> coneW: f32;
var<private> coneS: f32;

// mip level for a 1 texel/uv-unit texture at a hit on triangle b (3 * tri) at distance t along d:
// log2 of the footprint in texels; texSample adds log2 of the texture size.
// Isotropic mips: the footprint's area (width^2 / cos) is matched, so grazing angles blur less than the long axis would ask
fn texLod(b: u32, d: vec3f, t: f32) -> f32 {
  let p0 = triPos[b].xyz;
  let c = cross(triPos[b + 1u].xyz - p0, triPos[b + 2u].xyz - p0);
  let pA = max(length(c), 1e-20);
  let t0 = uvOf(b); let e1 = uvOf(b + 1u) - t0; let e2 = uvOf(b + 2u) - t0;
  let tA = max(abs(e1.x * e2.y - e1.y * e2.x), 1e-20);
  let w = max(coneW + coneS * t, 1e-12);
  let cosT = max(abs(dot(c, d)) / pA, 1e-3);
  return 0.5 * log2(tA / pA * w * w / cosT);
}

// layer id = size class * 65536 + layer (mirage.js TEX_CLASS); lod from texLod (mip 0 is 512 << class texels)
fn texSample(layer: f32, uv: vec2f, lod: f32) -> vec4f {
  let id = u32(layer); let k = id >> 16u; let l = i32(id & 0xffffu); let t = fract(uv);
  let lv = select(0.0, max(lod + 9.0 + f32(k) + F.tex.y, 0.0), F.tex.x > 0.5);
  switch k {
    case 0u: { return textureSampleLevel(tex512, samp, t, l, lv); }
    case 1u: { return textureSampleLevel(tex1k, samp, t, l, lv); }
    case 2u: { return textureSampleLevel(tex2k, samp, t, l, lv); }
    case 3u: { return textureSampleLevel(tex4k, samp, t, l, lv); }
    default: { return textureSampleLevel(tex8k, samp, t, l, lv); }
  }
}

// alpha-tested materials (type 2 = cards): true when the hit is transparent.
// Stochastic: a hit survives with probability = coverage, so thin, partly covered strands average out over samples
fn alphaCut(tri: u32, u: f32, v: f32, d: vec3f, t: f32) -> bool {
  let m = matOf(tri) * 4u;
  if (u32(mats[m + 1u].z) != 2u) { return false; }
  let layer = mats[m].w;
  if (layer < 0.0) { return false; }
  return texSample(layer, triUV(3u * tri, u, v), texLod(3u * tri, d, t)).a <= rnd();
}

fn traceBVH(root: u32, o: vec3f, d: vec3f, tmax: f32, anyHit: bool, hit: ptr<function, Hit>) -> bool {
  if (root == NONE) { return false; }
  let inv = 1.0 / select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
  var stack: array<u32, 40>;
  var sp = 0u;
  var n = root;
  var found = false;
  loop {
    let a = nodes[2u * n]; let b = nodes[2u * n + 1u];
    let cnt = bitcast<u32>(b.w);
    if (cnt > 0u) {
      let first = bitcast<u32>(a.w);
      for (var i = first; i < first + cnt; i++) {
        let p0 = triPos[3u * i].xyz; let p1 = triPos[3u * i + 1u].xyz; let p2 = triPos[3u * i + 2u].xyz;
        let e1 = p1 - p0; let e2 = p2 - p0;
        let pv = cross(d, e2); let det = dot(e1, pv);
        if (abs(det) < 1e-12) { continue; }
        let id = 1.0 / det; let tv = o - p0;
        let u = dot(tv, pv) * id; if (u < 0.0 || u > 1.0) { continue; }
        let qv = cross(tv, e1); let v = dot(d, qv) * id; if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, qv) * id;
        if (t > 1e-4 && t < (*hit).t) {
          if (alphaCut(i, u, v, d, t)) { continue; }
          (*hit).t = t; (*hit).tri = i; (*hit).u = u; (*hit).v = v; (*hit).light = -1; found = true;
          if (anyHit) { return true; }
        }
      }
    } else {
      let l = bitcast<u32>(a.w);
      let la = nodes[2u * l]; let lb = nodes[2u * l + 1u];
      let ra = nodes[2u * l + 2u]; let rb = nodes[2u * l + 3u];
      let tl = slab(o, inv, la.xyz, lb.xyz, (*hit).t);
      let tr = slab(o, inv, ra.xyz, rb.xyz, (*hit).t);
      if (tl < INF && tr < INF) {
        if (tl <= tr) { stack[sp] = l + 1u; n = l; } else { stack[sp] = l; n = l + 1u; }
        sp = min(sp + 1u, 39u);
        continue;
      } else if (tl < INF) { n = l; continue; } else if (tr < INF) { n = l + 1u; continue; }
    }
    if (sp == 0u) { break; }
    sp -= 1u; n = stack[sp];
    // cull popped nodes that now lie behind the closest hit
    let pa = nodes[2u * n]; let pb = nodes[2u * n + 1u];
    if (slab(o, inv, pa.xyz, pb.xyz, (*hit).t) >= INF) {
      loop {
        if (sp == 0u) { return found; }
        sp -= 1u; n = stack[sp];
        let qa = nodes[2u * n]; let qb = nodes[2u * n + 1u];
        if (slab(o, inv, qa.xyz, qb.xyz, (*hit).t) < INF) { break; }
      }
    }
  }
  return found;
}

// ---------- lights ----------
// light record (6 x vec4f):
//  0: pos.xyz, shape (0 sphere, 1 rect, 2 polygon, 3 ring, 4 dish)
//  1: normal.xyz (emission direction), a (radius | half width)
//  2: tangent.xyz, b (half length | stroke half-width | inner radius)
//  3: radiance.rgb (nits), edges
//  4: x = cos barn-door cutoff, y = cos outer cone (spot), z = cos inner cone, w = enabled (0/1)
//  5: x = area (m^2), y = visible to camera (0/1), z, w
fn L(i: u32, k: u32) -> vec4f { return lights[6u * i + k]; }

fn polyRadiusAt(phi: f32, r: f32, edges: f32) -> f32 {
  // radius of a regular polygon (circumradius r, flat edges) in direction phi
  let seg = 2.0 * PI / edges;
  let a = phi - seg * floor(phi / seg) - seg * 0.5;
  return r * cos(seg * 0.5) / cos(a);
}

// is local point (x, y) on the light's surface
fn onShape(i: u32, x: f32, y: f32) -> bool {
  let s = u32(L(i, 0u).w); let a = L(i, 1u).w; let b = L(i, 2u).w;
  let r = length(vec2f(x, y));
  switch s {
    case 1u: { return abs(x) <= a && abs(y) <= b; }
    case 2u: { let phi = atan2(y, x) + PI; return r <= polyRadiusAt(phi, a, max(3.0, L(i, 3u).w)); }
    case 3u: { return abs(r - a) <= b; }
    case 4u: { return r <= a && r >= b; }
    default: { return r <= a; }
  }
}

// angular emission factor: spot cone, barn doors
fn emitFactor(i: u32, dirOut: vec3f) -> f32 {
  let n = L(i, 1u).xyz;
  let c = dot(n, dirOut);
  if (c <= 0.0) { return 0.0; }
  let p = L(i, 4u);
  if (c < p.x) { return 0.0; }
  if (u32(L(i, 0u).w) == 0u && p.y > -1.5) {
    // spot: smooth falloff between outer and inner cone
    return smoothstep(p.y, p.z, c);
  }
  return 1.0;
}

// ray vs light surfaces: closest light hit before tmax
fn traceLights(o: vec3f, d: vec3f, tmax: f32, hit: ptr<function, Hit>) -> bool {
  var found = false;
  for (var i = 0u; i < F.counts.x; i++) {
    if (L(i, 4u).w < 0.5 || L(i, 5u).y < 0.5) { continue; }
    let p = L(i, 0u).xyz; let n = L(i, 1u).xyz; let shape = u32(L(i, 0u).w);
    if (shape == 0u) {
      let oc = o - p; let r = L(i, 1u).w;
      let bq = dot(oc, d); let cq = dot(oc, oc) - r * r; let h = bq * bq - cq;
      if (h < 0.0) { continue; }
      let t = -bq - sqrt(h);
      if (t > 1e-4 && t < (*hit).t) { (*hit).t = t; (*hit).light = i32(i); found = true; }
      continue;
    }
    let den = dot(d, n);
    if (abs(den) < 1e-8) { continue; }
    let t = dot(p - o, n) / den;
    if (t <= 1e-4 || t >= (*hit).t) { continue; }
    let q = o + d * t - p; let tg = L(i, 2u).xyz; let bt = cross(n, tg);
    if (onShape(i, dot(q, tg), dot(q, bt))) { (*hit).t = t; (*hit).light = i32(i); found = true; }
  }
  return found;
}

// radiance leaving light i towards direction -d (d = ray direction arriving at the light)
fn lightRadiance(i: u32, d: vec3f) -> vec3f {
  if (u32(L(i, 0u).w) == 0u) { return L(i, 3u).rgb * emitFactor(i, -d); }
  if (dot(d, L(i, 1u).xyz) >= 0.0) { return vec3f(0.0); }   // back side: housing, black
  return L(i, 3u).rgb * emitFactor(i, -d);
}

struct LSample { p: vec3f, n: vec3f, pdfA: f32 };

fn sampleLight(i: u32) -> LSample {
  var s: LSample;
  let p = L(i, 0u).xyz; let n = L(i, 1u).xyz; let tg = L(i, 2u).xyz; let bt = cross(n, tg);
  let a = L(i, 1u).w; let b = L(i, 2u).w; let shape = u32(L(i, 0u).w);
  let u1 = rnd(); let u2 = rnd();
  var x = 0.0; var y = 0.0;
  switch shape {
    case 0u: {
      let z = 1.0 - 2.0 * u1; let rr = sqrt(max(0.0, 1.0 - z * z)); let ph = 2.0 * PI * u2;
      let dir = vec3f(rr * cos(ph), rr * sin(ph), z);
      s.p = p + dir * a; s.n = dir; s.pdfA = 1.0 / (4.0 * PI * a * a); return s;
    }
    case 1u: { x = (2.0 * u1 - 1.0) * a; y = (2.0 * u2 - 1.0) * b; }
    case 2u: {
      // pick a triangle of the fan uniformly (all equal), then a point in it
      let e = max(3.0, L(i, 3u).w);
      let k = floor(u1 * e); let seg = 2.0 * PI / e;
      let a0 = k * seg; let a1 = a0 + seg;
      var s1 = rnd(); var s2 = u2;
      if (s1 + s2 > 1.0) { s1 = 1.0 - s1; s2 = 1.0 - s2; }
      x = a * (s1 * cos(a0) + s2 * cos(a1)); y = a * (s1 * sin(a0) + s2 * sin(a1));
      // polygon is rotated by pi relative to onShape's atan2+pi convention: match it
      x = -x; y = -y;
    }
    case 3u: {
      let r0 = max(0.0, a - b); let r1 = a + b;
      let r = sqrt(mix(r0 * r0, r1 * r1, u1)); let ph = 2.0 * PI * u2;
      x = r * cos(ph); y = r * sin(ph);
    }
    case 4u: {
      let r = sqrt(mix(b * b, a * a, u1)); let ph = 2.0 * PI * u2;
      x = r * cos(ph); y = r * sin(ph);
    }
    default: {}
  }
  s.p = p + tg * x + bt * y; s.n = n; s.pdfA = 1.0 / max(L(i, 5u).x, 1e-8);
  return s;
}

// ---------- materials ----------
// material record (4 x vec4f):
//  0: albedo.rgb, albedo texture layer (-1 none)
//  1: roughness, metallic, type (0 standard, 1 skin, 2 card/alpha, 3 cornea, 4 housing), normal-map layer (-1 none)
//  2: emission.rgb (nits), roughness texture layer (-1 none; G channel)
//  3: specular (F0 for dielectrics, default 0.04), subsurface (0..1), clearcoat roughness, 0
struct Surf { p: vec3f, n: vec3f, ng: vec3f, albedo: vec3f, rough: f32, metal: f32, f0: f32, kind: u32, emit: vec3f, sss: f32 };

fn surface(h: Hit, o: vec3f, d: vec3f) -> Surf {
  var s: Surf;
  let i = h.tri; let b = 3u * i;
  let w = 1.0 - h.u - h.v;
  let p0 = triPos[b].xyz; let p1 = triPos[b + 1u].xyz; let p2 = triPos[b + 2u].xyz;
  s.p = o + d * h.t;
  var ng = normalize(cross(p1 - p0, p2 - p0));
  var n = normalize(triNrm[b].xyz * w + triNrm[b + 1u].xyz * h.u + triNrm[b + 2u].xyz * h.v);
  if (dot(ng, d) > 0.0) { ng = -ng; }
  if (dot(n, ng) < 0.0) { n = -n; }
  let uv = triUV(b, h.u, h.v);
  let lod = texLod(b, d, h.t);
  let m = matOf(i) * 4u;
  let m0 = mats[m]; let m1 = mats[m + 1u]; let m2 = mats[m + 2u]; let m3 = mats[m + 3u];
  var alb = m0.rgb;
  if (m0.w >= 0.0) { alb = alb * pow(texSample(m0.w, uv, lod).rgb, vec3f(2.2)); }   // albedo layers are sRGB-encoded
  var rough = m1.x;
  if (m2.w >= 0.0) { rough = rough * texSample(m2.w, uv, lod).g; }
  if (m1.w >= 0.0) {
    // tangent-space normal map; tangent from the triangle's uv gradient
    let t2 = texSample(m1.w, uv, lod).rgb * 2.0 - 1.0;
    let t0 = uvOf(b); let t1 = uvOf(b + 1u) - t0; let tq = uvOf(b + 2u) - t0;
    let du1 = t1.x; let du2 = tq.x; let dv1 = t1.y; let dv2 = tq.y;
    let r = du1 * dv2 - du2 * dv1;
    if (abs(r) > 1e-12) {
      var T = normalize(((p1 - p0) * dv2 - (p2 - p0) * dv1) / r);
      T = normalize(T - n * dot(n, T));
      let B = cross(n, T);
      let nm = normalize(T * t2.x + B * t2.y + n * max(t2.z, 0.05));
      if (dot(nm, ng) > 0.0) { n = nm; }
    }
  }
  s.n = n; s.ng = ng; s.albedo = alb; s.rough = clamp(rough, 0.02, 1.0); s.metal = m1.y; s.kind = u32(m1.z);
  s.emit = m2.rgb; s.f0 = m3.x; s.sss = m3.y;
  return s;
}

// GGX
fn D_ggx(nh: f32, a: f32) -> f32 { let a2 = a * a; let k = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * k * k); }
fn G1(nv: f32, a: f32) -> f32 { let a2 = a * a; return 2.0 * nv / (nv + sqrt(a2 + (1.0 - a2) * nv * nv)); }
fn fresnel(f0: vec3f, c: f32) -> vec3f { return f0 + (1.0 - f0) * pow(1.0 - c, 5.0); }

fn basis(n: vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z); let b = n.x * n.y * a;
  return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}

fn specProb(s: Surf, nv: f32) -> f32 {
  let f0 = mix(vec3f(s.f0), s.albedo, s.metal);
  let fs = dot(fresnel(f0, nv), vec3f(0.333));
  let fd = (1.0 - s.metal) * dot(s.albedo, vec3f(0.333));
  return clamp(fs / max(fs + fd, 1e-4), 0.1, 0.9);
}

// BRDF * cos for wo (to viewer), wi (to light)
fn brdf(s: Surf, wo: vec3f, wi: vec3f) -> vec3f {
  let n = s.n; let nl = dot(n, wi); let nv = dot(n, wo);
  if (nl <= 0.0 || nv <= 0.0) { return vec3f(0.0); }
  let h = normalize(wo + wi); let nh = max(dot(n, h), 0.0); let vh = max(dot(wo, h), 0.0);
  let a = s.rough * s.rough;
  let f0 = mix(vec3f(s.f0), s.albedo, s.metal);
  let F = fresnel(f0, vh);
  let spec = F * D_ggx(nh, a) * G1(nv, a) * G1(nl, a) / max(4.0 * nv * nl, 1e-6);
  let diff = (1.0 - F) * (1.0 - s.metal) * s.albedo / PI;
  return (diff + spec) * nl;
}

fn brdfPdf(s: Surf, wo: vec3f, wi: vec3f) -> f32 {
  let n = s.n; let nl = dot(n, wi); let nv = dot(n, wo);
  if (nl <= 0.0 || nv <= 0.0) { return 0.0; }
  let h = normalize(wo + wi); let nh = max(dot(n, h), 0.0);
  let a = s.rough * s.rough;
  // VNDF pdf: D * G1(v) * max(0,v.h) / (n.v) / (4 v.h) = D * G1(v) / (4 n.v)
  let ps = D_ggx(nh, a) * G1(nv, a) / (4.0 * nv);
  let pd = nl / PI;
  let k = specProb(s, nv);
  return k * ps + (1.0 - k) * pd;
}

// sample GGX visible normals (Heitz 2018)
fn sampleVNDF(wo: vec3f, a: f32, u1: f32, u2: f32) -> vec3f {
  let vh = normalize(vec3f(a * wo.x, a * wo.y, wo.z));
  let l2 = vh.x * vh.x + vh.y * vh.y;
  let T1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-vh.y, vh.x, 0.0) / sqrt(l2), l2 > 0.0);
  let T2 = cross(vh, T1);
  let r = sqrt(u1); let phi = 2.0 * PI * u2;
  let t1 = r * cos(phi); var t2 = r * sin(phi);
  let s = 0.5 * (1.0 + vh.z);
  t2 = (1.0 - s) * sqrt(1.0 - t1 * t1) + s * t2;
  let nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * vh;
  return normalize(vec3f(a * nh.x, a * nh.y, max(0.0, nh.z)));
}

fn sampleBrdf(s: Surf, wo: vec3f, wi: ptr<function, vec3f>) -> bool {
  let tb = basis(s.n);
  let lo = transpose(tb) * wo;
  let nv = dot(s.n, wo);
  if (rnd() < specProb(s, nv)) {
    let a = s.rough * s.rough;
    let m = sampleVNDF(lo, a, rnd(), rnd());
    let li = reflect(-lo, m);
    if (li.z <= 0.0) { return false; }
    *wi = tb * li;
  } else {
    let r = sqrt(rnd()); let ph = 2.0 * PI * rnd();
    *wi = tb * vec3f(r * cos(ph), r * sin(ph), sqrt(max(0.0, 1.0 - r * r)));
  }
  return true;
}

// ---------- environment ----------
fn envDir(d: vec3f) -> vec2f {
  // equirect, Z up, rotation about Z
  let phi = atan2(d.y, d.x) - F.envParams.x;
  let u = fract(phi / (2.0 * PI) + 0.5);
  let v = acos(clamp(d.z, -1.0, 1.0)) / PI;
  return vec2f(u, v);
}
fn envRadiance(d: vec3f) -> vec3f {
  if (F.env.w < 0.5) { return F.env.rgb; }
  return textureSampleLevel(envTex, samp, envDir(d), 0.0).rgb * F.envParams.y;
}
fn bsearch(base: u32, n: u32, x: f32) -> u32 {
  var lo = 0u; var hi = n - 1u;
  loop { if (lo >= hi) { break; } let m = (lo + hi) / 2u; if (envCdf[base + m] < x) { lo = m + 1u; } else { hi = m; } }
  return lo;
}
// importance-sample the env map: returns direction, pdf (solid angle) in w
fn sampleEnv() -> vec4f {
  let w = u32(F.envParams.z); let h = u32(F.envParams.w);
  let row = bsearch(0u, h, rnd());
  let col = bsearch(h + row * w, w, rnd());
  let u = (f32(col) + rnd()) / f32(w); let v = (f32(row) + rnd()) / f32(h);
  let th = v * PI; let ph = (u - 0.5) * 2.0 * PI + F.envParams.x;
  let d = vec3f(sin(th) * cos(ph), sin(th) * sin(ph), cos(th));
  return vec4f(d, envPdf(d));
}
fn envPdf(d: vec3f) -> f32 {
  let w = F.envParams.z; let h = F.envParams.w;
  let uv = envDir(d);
  let row = min(u32(uv.y * h), u32(h) - 1u); let col = min(u32(uv.x * w), u32(w) - 1u);
  let pr = envCdf[row] - select(0.0, envCdf[row - 1u], row > 0u);
  let base = u32(h) + row * u32(w);
  let pc = envCdf[base + col] - select(0.0, envCdf[base + col - 1u], col > 0u);
  let st = max(sin(uv.y * PI), 1e-4);
  return pr * pc * w * h / (2.0 * PI * PI * st);
}

// ---------- integrator ----------
fn occluded(o: vec3f, d: vec3f, dist: f32) -> bool {
  var h: Hit; h.t = dist; h.light = -1;
  if (traceBVH(F.counts.z, o, d, dist, true, &h)) { return true; }
  if (traceBVH(F.counts.w, o, d, h.t, true, &h)) { return true; }
  return false;
}

fn closest(o: vec3f, d: vec3f) -> Hit {
  var h: Hit; h.t = INF; h.light = -1;
  _ = traceBVH(F.counts.z, o, d, INF, false, &h);
  _ = traceBVH(F.counts.w, o, d, h.t, false, &h);
  _ = traceLights(o, d, h.t, &h);
  return h;
}

// direct light from light i at surface s, sampled on the light, MIS with the BRDF
fn directFrom(i: u32, s: Surf, wo: vec3f, weight: f32) -> vec3f {
  if (L(i, 4u).w < 0.5) { return vec3f(0.0); }
  let ls = sampleLight(i);
  let dv = ls.p - s.p; let d2 = dot(dv, dv); let dist = sqrt(d2); let wi = dv / dist;
  let cosL = dot(ls.n, -wi);                         // sphere: the far half faces away and contributes nothing
  if (cosL <= 0.0) { return vec3f(0.0); }
  let Le = select(L(i, 3u).rgb * emitFactor(i, -wi), L(i, 3u).rgb * emitFactor(i, -wi), true);
  if (max(Le.r, max(Le.g, Le.b)) <= 0.0) { return vec3f(0.0); }
  let f = brdf(s, wo, wi);
  if (max(f.r, max(f.g, f.b)) <= 0.0) { return vec3f(0.0); }
  if (occluded(s.p + s.ng * 1e-4, wi, dist * (1.0 - 1e-4))) { return vec3f(0.0); }
  let pdfL = ls.pdfA * d2 / cosL / weight;          // solid angle pdf incl. light selection
  let pdfB = brdfPdf(s, wo, wi);
  let mis = pdfL * pdfL / (pdfL * pdfL + pdfB * pdfB);
  return f * Le * mis / pdfL;
}

fn lightPdfSA(i: u32, p: vec3f, q: vec3f, n: vec3f, weight: f32) -> f32 {
  let dv = q - p; let d2 = dot(dv, dv); let wi = dv / sqrt(d2);
  let cosL = abs(dot(n, wi));
  return d2 / max(cosL, 1e-6) / max(L(i, 5u).x, 1e-8) / weight;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = F.size.x; let H = F.size.y;
  if (gid.x >= W || gid.y >= H) { return; }
  let pix = gid.y * W + gid.x;
  rng = pcg(pix * 9781u + F.size.z * 6271u + 1u);
  let nL = F.counts.x;
  let spp = max(1u, u32(F.misc.x));
  var sum = vec3f(0.0);
  var sumL2 = 0.0;   // sum of squared sample luminance, for the denoiser's variance
  var albSum = vec3f(0.0);   // first-hit albedo of every sample: the denoiser remodulates with its mean
  var firstAlb = vec3f(0.0); var firstN = vec3f(0.0); var firstD = 0.0; var firstSkin = 0.0;

  for (var sIdx = 0u; sIdx < spp; sIdx++) {
    // thin-lens camera ray
    let jx = (f32(gid.x) + rnd()) / f32(W) * 2.0 - 1.0;
    let jy = 1.0 - (f32(gid.y) + rnd()) / f32(H) * 2.0;
    let focus = F.camPos.xyz + F.camFwd.xyz * F.camFwd.w + F.camRight.xyz * (jx * F.camRight.w) + F.camUp.xyz * (jy * F.camUp.w);
    let lr = F.camPos.w * sqrt(rnd()); let lp = 2.0 * PI * rnd();
    var o = F.camPos.xyz + F.camRight.xyz * (lr * cos(lp)) + F.camUp.xyz * (lr * sin(lp));
    var d = normalize(focus - o);
    coneW = 0.0; coneS = 2.0 * F.camUp.w / (F.camFwd.w * f32(H));   // one pixel's angle

    var thr = vec3f(1.0);
    var Lo = vec3f(0.0);
    var prevPdf = 0.0;      // brdf pdf of the last bounce (0 for camera rays)
    var prevP = o;

    for (var bounce = 0u; bounce <= F.counts.y; bounce++) {
      let h = closest(o, d);
      if (h.light >= 0) {
        let li = u32(h.light);
        var Le = lightRadiance(li, d);
        if (bounce > 0u) {
          let q = o + d * h.t;
          let nq = select(L(li, 1u).xyz, normalize(q - L(li, 0u).xyz), u32(L(li, 0u).w) == 0u);
          let weight = select(1.0 / f32(max(nL, 1u)), 1.0, bounce == 1u);
          let pl = lightPdfSA(li, prevP, q, nq, weight);
          Le = Le * (prevPdf * prevPdf / (prevPdf * prevPdf + pl * pl));
        }
        Lo += thr * Le;
        break;
      }
      if (h.t >= INF) {
        var Le = envRadiance(d);
        if (F.env.w > 0.5 && bounce > 0u) {
          let pe = envPdf(d);
          Le = Le * (prevPdf * prevPdf / (prevPdf * prevPdf + pe * pe));
        }
        Lo += thr * Le;
        break;
      }
      let s = surface(h, o, d);
      coneW += coneS * h.t;   // footprint at this hit: shadow and bounce rays start with it
      let wo = -d;
      if (bounce == 0u) { albSum += s.albedo; }
      if (bounce == 0u && sIdx == 0u) {
        firstAlb = s.albedo; firstN = s.n; firstD = h.t; firstSkin = select(0.0, s.sss, s.kind == 1u);
      }
      Lo += thr * s.emit;
      // next-event estimation: all lights at the first hit, one random light after that
      if (bounce == 0u) {
        for (var i = 0u; i < nL; i++) { Lo += thr * directFrom(i, s, wo, 1.0); }
      } else if (nL > 0u) {
        let i = min(u32(rnd() * f32(nL)), nL - 1u);
        Lo += thr * directFrom(i, s, wo, 1.0 / f32(nL));
      }
      if (F.env.w > 0.5) {
        let es = sampleEnv();
        let wi = es.xyz;
        let f = brdf(s, wo, wi);
        if (es.w > 0.0 && max(f.r, max(f.g, f.b)) > 0.0 && !occluded(s.p + s.ng * 1e-4, wi, INF)) {
          let pb = brdfPdf(s, wo, wi);
          Lo += thr * f * envRadiance(wi) * (es.w / (es.w * es.w + pb * pb));
        }
      }
      if (bounce == F.counts.y) { break; }
      var wi: vec3f;
      if (!sampleBrdf(s, wo, &wi)) { break; }
      let pdf = brdfPdf(s, wo, wi);
      if (pdf <= 1e-8) { break; }
      thr *= brdf(s, wo, wi) / pdf;
      if (dot(wi, s.ng) <= 0.0) { break; }
      if (bounce >= 2u) {
        let q = clamp(max(thr.r, max(thr.g, thr.b)), 0.05, 0.95);
        if (rnd() > q) { break; }
        thr /= q;
      }
      prevPdf = pdf; prevP = s.p;
      coneS += 2.0 * s.rough * s.rough;
      o = s.p + s.ng * 1e-4; d = wi;
    }
    if (F.misc.y > 0.0) { let m = max(Lo.r, max(Lo.g, Lo.b)); if (m > F.misc.y) { Lo *= F.misc.y / m; } }
    sum += Lo;
    let lumS = dot(Lo, vec3f(0.2126, 0.7152, 0.0722));
    sumL2 += lumS * lumS;
  }
  // NaN / Inf guard: one bad sample must not poison the accumulation (and the denoiser around it)
  let bits = bitcast<vec3u>(sum) & vec3u(0x7f800000u);
  if (any(bits == vec3u(0x7f800000u))) { sum = vec3f(0.0); sumL2 = 0.0; }
  if ((bitcast<u32>(sumL2) & 0x7f800000u) == 0x7f800000u) { sumL2 = 0.0; }
  let reset = F.size.w == 0u;
  var prev = select(accum[pix], vec4f(0.0), reset);
  // temporal fade (moving subject): keep a fraction of the history instead of restarting from zero
  if (F.misc.z > 0.0) { prev *= F.misc.z; }
  accum[pix] = prev + vec4f(sum, f32(spp));
  var prevM = select(aux[3u * pix + 2u], vec4f(0.0), reset);
  if (F.misc.z > 0.0) { prevM *= F.misc.z; }
  aux[3u * pix + 2u] = prevM + vec4f(sumL2, albSum);
  if (reset || F.size.w < 1u || F.misc.z > 0.0) {
    aux[3u * pix] = vec4f(firstAlb, firstD);
    aux[3u * pix + 1u] = vec4f(firstN, firstSkin);
  }
}
`;
