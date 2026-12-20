// Bounding-volume hierarchy for Mirage Web Renderer.
// Binned surface-area heuristic (12 bins per axis), as in Mirage WR 0.4, plus refit for moving geometry.
//
// Node layout, 8 floats (two vec4f on the GPU):
//   [minX, minY, minZ, a, maxX, maxY, maxZ, b]
//   leaf:     a = first triangle (u32 bits), b = triangle count (> 0)
//   interior: a = index of the left child (right child is a + 1), b = 0
// Triangles are returned in leaf order (`order[i]` = source triangle of slot i), so a leaf covers a contiguous range.

const BINS = 12, LEAF = 4;

export function buildBVH(pos, triCount) {
  // pos: Float32Array of 9 floats per triangle (v0, v1, v2)
  const cx = new Float32Array(triCount), cy = new Float32Array(triCount), cz = new Float32Array(triCount);
  const bmin = new Float32Array(triCount * 3), bmax = new Float32Array(triCount * 3);
  for (let t = 0; t < triCount; t++) {
    const o = t * 9;
    let x0 = Math.min(pos[o], pos[o + 3], pos[o + 6]), x1 = Math.max(pos[o], pos[o + 3], pos[o + 6]);
    let y0 = Math.min(pos[o + 1], pos[o + 4], pos[o + 7]), y1 = Math.max(pos[o + 1], pos[o + 4], pos[o + 7]);
    let z0 = Math.min(pos[o + 2], pos[o + 5], pos[o + 8]), z1 = Math.max(pos[o + 2], pos[o + 5], pos[o + 8]);
    bmin[t * 3] = x0; bmin[t * 3 + 1] = y0; bmin[t * 3 + 2] = z0;
    bmax[t * 3] = x1; bmax[t * 3 + 1] = y1; bmax[t * 3 + 2] = z1;
    cx[t] = (x0 + x1) * 0.5; cy[t] = (y0 + y1) * 0.5; cz[t] = (z0 + z1) * 0.5;
  }
  const cen = [cx, cy, cz];
  const idx = new Uint32Array(triCount);
  for (let i = 0; i < triCount; i++) idx[i] = i;

  const maxNodes = Math.max(1, 2 * triCount);
  const nodes = new Float32Array(maxNodes * 8);
  const nu = new Uint32Array(nodes.buffer);
  let nodeCount = 1;

  const binMin = new Float32Array(BINS * 3), binMax = new Float32Array(BINS * 3), binCnt = new Uint32Array(BINS);
  const area = (x0, y0, z0, x1, y1, z1) => { const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0; return dx * dy + dy * dz + dz * dx; };

  const stack = [[0, 0, triCount]];
  while (stack.length) {
    const [ni, start, count] = stack.pop();
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    let c0 = [Infinity, Infinity, Infinity], c1 = [-Infinity, -Infinity, -Infinity];
    for (let i = start; i < start + count; i++) {
      const t = idx[i], q = t * 3;
      if (bmin[q] < x0) x0 = bmin[q]; if (bmin[q + 1] < y0) y0 = bmin[q + 1]; if (bmin[q + 2] < z0) z0 = bmin[q + 2];
      if (bmax[q] > x1) x1 = bmax[q]; if (bmax[q + 1] > y1) y1 = bmax[q + 1]; if (bmax[q + 2] > z1) z1 = bmax[q + 2];
      for (let a = 0; a < 3; a++) { const c = cen[a][t]; if (c < c0[a]) c0[a] = c; if (c > c1[a]) c1[a] = c; }
    }
    const o = ni * 8;
    nodes[o] = x0; nodes[o + 1] = y0; nodes[o + 2] = z0; nodes[o + 4] = x1; nodes[o + 5] = y1; nodes[o + 6] = z1;

    let bestAxis = -1, bestSplit = 0, bestCost = Infinity;
    if (count > LEAF) {
      for (let a = 0; a < 3; a++) {
        const lo = c0[a], ext = c1[a] - lo;
        if (ext < 1e-9) continue;
        binCnt.fill(0); binMin.fill(Infinity); binMax.fill(-Infinity);
        const k = BINS / ext;
        for (let i = start; i < start + count; i++) {
          const t = idx[i];
          let b = Math.min(BINS - 1, ((cen[a][t] - lo) * k) | 0);
          binCnt[b]++;
          for (let j = 0; j < 3; j++) {
            if (bmin[t * 3 + j] < binMin[b * 3 + j]) binMin[b * 3 + j] = bmin[t * 3 + j];
            if (bmax[t * 3 + j] > binMax[b * 3 + j]) binMax[b * 3 + j] = bmax[t * 3 + j];
          }
        }
        // sweep
        const leftArea = new Float32Array(BINS), leftCnt = new Uint32Array(BINS);
        let lx0 = Infinity, ly0 = Infinity, lz0 = Infinity, lx1 = -Infinity, ly1 = -Infinity, lz1 = -Infinity, lc = 0;
        for (let b = 0; b < BINS - 1; b++) {
          if (binCnt[b]) {
            lx0 = Math.min(lx0, binMin[b * 3]); ly0 = Math.min(ly0, binMin[b * 3 + 1]); lz0 = Math.min(lz0, binMin[b * 3 + 2]);
            lx1 = Math.max(lx1, binMax[b * 3]); ly1 = Math.max(ly1, binMax[b * 3 + 1]); lz1 = Math.max(lz1, binMax[b * 3 + 2]);
          }
          lc += binCnt[b]; leftCnt[b] = lc; leftArea[b] = lc ? area(lx0, ly0, lz0, lx1, ly1, lz1) : 0;
        }
        let rx0 = Infinity, ry0 = Infinity, rz0 = Infinity, rx1 = -Infinity, ry1 = -Infinity, rz1 = -Infinity, rc = 0;
        for (let b = BINS - 1; b > 0; b--) {
          if (binCnt[b]) {
            rx0 = Math.min(rx0, binMin[b * 3]); ry0 = Math.min(ry0, binMin[b * 3 + 1]); rz0 = Math.min(rz0, binMin[b * 3 + 2]);
            rx1 = Math.max(rx1, binMax[b * 3]); ry1 = Math.max(ry1, binMax[b * 3 + 1]); rz1 = Math.max(rz1, binMax[b * 3 + 2]);
          }
          rc += binCnt[b];
          const l = leftCnt[b - 1];
          if (!l || !rc) continue;
          const cost = leftArea[b - 1] * l + area(rx0, ry0, rz0, rx1, ry1, rz1) * rc;
          if (cost < bestCost) { bestCost = cost; bestAxis = a; bestSplit = lo + b / k; }
        }
      }
      const leafCost = area(x0, y0, z0, x1, y1, z1) * count;
      if (bestCost >= leafCost && count <= 16) bestAxis = -1;
    }
    if (bestAxis < 0) {
      if (count > 16) { // degenerate centroids: split in the middle
        bestAxis = 0; bestSplit = NaN;
      } else {
        nu[o + 3] = start; nu[o + 7] = count; continue;
      }
    }
    let mid;
    if (Number.isNaN(bestSplit)) mid = start + (count >> 1);
    else {
      let i = start, j = start + count - 1;
      const c = cen[bestAxis];
      while (i <= j) {
        if (c[idx[i]] < bestSplit) i++;
        else { const tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp; j--; }
      }
      mid = i;
      if (mid === start || mid === start + count) mid = start + (count >> 1);
    }
    const left = nodeCount; nodeCount += 2;
    nu[o + 3] = left; nu[o + 7] = 0;
    stack.push([left + 1, mid, start + count - mid]);
    stack.push([left, start, mid - start]);
  }
  return { nodes: nodes.slice(0, nodeCount * 8), nodeCount, order: idx };
}

// Refit node bounds in place after triangle positions changed (positions already in leaf order, 12 floats/tri: vec4 x3).
// Children always have higher indices than their parent, so a reverse sweep sees children first.
export function refitBVH(nodes, nodeCount, pos4, triBase = 0) {
  const nu = new Uint32Array(nodes.buffer, nodes.byteOffset, nodes.length);
  for (let n = nodeCount - 1; n >= 0; n--) {
    const o = n * 8, cnt = nu[o + 7];
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    if (cnt > 0) {
      const first = nu[o + 3] - triBase;
      for (let t = first; t < first + cnt; t++) {
        for (let v = 0; v < 3; v++) {
          const p = (t * 3 + v) * 4, x = pos4[p], y = pos4[p + 1], z = pos4[p + 2];
          if (x < x0) x0 = x; if (y < y0) y0 = y; if (z < z0) z0 = z;
          if (x > x1) x1 = x; if (y > y1) y1 = y; if (z > z1) z1 = z;
        }
      }
    } else {
      const l = nu[o + 3] * 8 - 0, r = l + 8;
      const base = 0;
      x0 = Math.min(nodes[l], nodes[r]); y0 = Math.min(nodes[l + 1], nodes[r + 1]); z0 = Math.min(nodes[l + 2], nodes[r + 2]);
      x1 = Math.max(nodes[l + 4], nodes[r + 4]); y1 = Math.max(nodes[l + 5], nodes[r + 5]); z1 = Math.max(nodes[l + 6], nodes[r + 6]);
    }
    nodes[o] = x0; nodes[o + 1] = y0; nodes[o + 2] = z0; nodes[o + 4] = x1; nodes[o + 5] = y1; nodes[o + 6] = z1;
  }
}
