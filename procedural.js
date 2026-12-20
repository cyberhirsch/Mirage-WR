// Procedural geometry in the Mirage per-triangle format: { pos(9/tri), nrm(9/tri), uv(6/tri), mat(1/tri) }.
export function geoBuilder() {
  const pos = [], nrm = [], uv = [], mat = [];
  return {
    tri(a, b, c, na, nb, nc, ua, ub, uc, m) {
      pos.push(...a, ...b, ...c); nrm.push(...na, ...nb, ...nc); uv.push(...ua, ...ub, ...uc); mat.push(m);
    },
    merge(g) { for (let i = 0; i < g.mat.length; i++) { pos.push(...g.pos.slice(i * 9, i * 9 + 9)); nrm.push(...g.nrm.slice(i * 9, i * 9 + 9)); uv.push(...g.uv.slice(i * 6, i * 6 + 6)); mat.push(g.mat[i]); } },
    build() { return { pos: new Float32Array(pos), nrm: new Float32Array(nrm), uv: new Float32Array(uv), mat: new Uint32Array(mat) }; },
    get count() { return mat.length; },
  };
}

// UV sphere
export function sphere(gb, c, r, m, seg = 48, ring = 32) {
  const P = (i, j) => { const th = j / ring * Math.PI, ph = i / seg * 2 * Math.PI; return [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)]; };
  for (let j = 0; j < ring; j++) for (let i = 0; i < seg; i++) {
    const a = P(i, j), b = P(i + 1, j), cc = P(i + 1, j + 1), d = P(i, j + 1);
    const w = v => [c[0] + v[0] * r, c[1] + v[1] * r, c[2] + v[2] * r];
    const t = (ii, jj) => [ii / seg, jj / ring];
    gb.tri(w(a), w(cc), w(b), a, cc, b, t(i, j), t(i + 1, j + 1), t(i + 1, j), m);
    gb.tri(w(a), w(d), w(cc), a, d, cc, t(i, j), t(i, j + 1), t(i + 1, j + 1), m);
  }
}

// Cyclorama: floor + curved back wall + side walls (inward normals), units m, Y up, centre at origin
export function cyclorama(gb, m, { w = 8, d = 8, h = 5, r = 1.5, seg = 12 } = {}) {
  const x0 = -w / 2, x1 = w / 2, zf = d / 2, zb = -d / 2;
  const quad = (a, b, c, d2, n) => { gb.tri(a, b, c, n, n, n, [0, 0], [1, 0], [1, 1], m); gb.tri(a, c, d2, n, n, n, [0, 0], [1, 1], [0, 1], m); };
  // floor up to the cove
  quad([x0, 0, zf], [x1, 0, zf], [x1, 0, zb + r], [x0, 0, zb + r], [0, 1, 0]);
  // cove (quarter cylinder) from floor to back wall
  for (let i = 0; i < seg; i++) {
    const a0 = i / seg * Math.PI / 2, a1 = (i + 1) / seg * Math.PI / 2;
    const p = a => [zb + r - Math.sin(a) * r, r - Math.cos(a) * r];
    const n = a => [0, Math.cos(a), Math.sin(a)];
    const [z0, y0] = p(a0), [z1, y1] = p(a1);
    gb.tri([x0, y0, z0], [x1, y0, z0], [x1, y1, z1], n(a0), n(a0), n(a1), [0, 0], [1, 0], [1, 1], m);
    gb.tri([x0, y0, z0], [x1, y1, z1], [x0, y1, z1], n(a0), n(a1), n(a1), [0, 0], [1, 1], [0, 1], m);
  }
  quad([x0, r, zb], [x1, r, zb], [x1, h, zb], [x0, h, zb], [0, 0, 1]);
  quad([x0, 0, zf], [x0, 0, zb], [x0, h, zb], [x0, h, zf], [1, 0, 0]);
  quad([x1, 0, zb], [x1, 0, zf], [x1, h, zf], [x1, h, zb], [-1, 0, 0]);
  quad([x0, h, zb], [x1, h, zb], [x1, h, zf], [x0, h, zf], [0, -1, 0]);
}
