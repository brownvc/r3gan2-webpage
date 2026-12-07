// The class globe's geometry and maths, DOM-free (tests/globe_test.mjs):
//  - The tiling. geodesic(levels, anchorLevel): an icosahedron subdivided `levels` times; one tile per vertex, its cell
//    the polygon of the circumcentres of the triangles around it (its Voronoi cell: hexagons, and 12 pentagons at the
//    icosahedron's corners). neighbours(g): each cell's neighbours. cellAt(g, p): the cell nearest a point.
//  - Class mixes. anchorWeights and cellMix: a cell's anchors and its blend of their mixes. classMix(points, p, soft,
//    blocked, spacing): the class mix at a point, from the class layout (made by class_layout.py in the R3GAN2 code
//    repo); nearestSpacing: each class's distance to its nearest neighbour, for classMix.
//  - Noise. noiseField and noisePoint: a smooth field of unit 3-vectors over the globe. directions(mix, axes, R0): the
//    mix's three strongest noise directions (from the noise axes made by noise_axes.py in the R3GAN2 code repo), in a
//    fixed orientation. tileZ(V, p, psi, z0, own): a tile's z: z0 with its part along those directions replaced by
//    the noise point p at length sqrt(3) (with own: at z0's own length along them), times psi.
//  - The view. cellBuckets and cellsNear: the cells that can be on screen. tierFor: the image size a cell draws at.
//    gridTargets: close in, each cell's place in a rectangular grid.

// anchorLevel (optional): also, for each vertex, the triangle of that coarser level it lies in (anchorOf, an index into
// anchorTri, the coarse triangles' vertices; a coarse level's vertices are the first ones of every finer level).
export function geodesic(levels, anchorLevel) {
  const t = (1 + Math.sqrt(5)) / 2;
  const P = [
    [-1, t, 0],
    [1, t, 0],
    [-1, -t, 0],
    [1, -t, 0],
    [0, -1, t],
    [0, 1, t],
    [0, -1, -t],
    [0, 1, -t],
    [t, 0, -1],
    [t, 0, 1],
    [-t, 0, -1],
    [-t, 0, 1],
  ];
  let F = [
    [0, 11, 5],
    [0, 5, 1],
    [0, 1, 7],
    [0, 7, 10],
    [0, 10, 11],
    [1, 5, 9],
    [5, 11, 4],
    [11, 10, 2],
    [10, 7, 6],
    [7, 1, 8],
    [3, 9, 4],
    [3, 4, 2],
    [3, 2, 6],
    [3, 6, 8],
    [3, 8, 9],
    [4, 9, 5],
    [2, 4, 11],
    [6, 2, 10],
    [8, 6, 7],
    [9, 8, 1],
  ];
  const n = 10 * 4 ** levels + 2,
    V = new Float64Array(3 * n);
  let nv = 0;
  const add = (x, y, z) => {
    const r = Math.hypot(x, y, z);
    V[3 * nv] = x / r;
    V[3 * nv + 1] = y / r;
    V[3 * nv + 2] = z / r;
    return nv++;
  };
  for (const p of P) add(...p);
  let anc = null,
    coarse = null; // anc: each current triangle's coarse triangle
  for (let l = 0; l <= levels; l++) {
    if (l === anchorLevel) {
      coarse = F;
      anc = F.map((_, f) => f);
    }
    if (l === levels) break;
    const mid = new Map(),
      nf = [];
    const m = (a, b) => {
      const k = a < b ? a * n + b : b * n + a;
      let i = mid.get(k);
      if (i === undefined) {
        i = add(V[3 * a] + V[3 * b], V[3 * a + 1] + V[3 * b + 1], V[3 * a + 2] + V[3 * b + 2]);
        mid.set(k, i);
      }
      return i;
    };
    for (const [a, b, c] of F) {
      const ab = m(a, b),
        bc = m(b, c),
        ca = m(c, a);
      nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    if (anc) anc = anc.flatMap((x) => [x, x, x, x]);
    F = nf;
  }
  let anchorOf = null,
    anchorTri = null;
  if (anc) {
    anchorOf = new Int32Array(n);
    F.forEach((f, k) => {
      for (const v of f) anchorOf[v] = anc[k];
    });
    anchorTri = Uint32Array.from(coarse.flat());
  }
  // Triangles around each vertex, then ordered counter-clockwise seen from outside.
  const deg = new Uint32Array(n);
  for (const f of F) for (const v of f) deg[v]++;
  const cellStart = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) cellStart[i + 1] = cellStart[i] + deg[i];
  const fill = new Uint32Array(n),
    around = new Uint32Array(cellStart[n]),
    cen = new Float64Array(3 * F.length);
  F.forEach(([a, b, c], f) => {
    // the triangle's circumcentre on the sphere, (b - a) x (c - a) normalised outwards
    const e = [0, 1, 2].map((k) => V[3 * b + k] - V[3 * a + k]),
      h = [0, 1, 2].map((k) => V[3 * c + k] - V[3 * a + k]);
    let x = e[1] * h[2] - e[2] * h[1],
      y = e[2] * h[0] - e[0] * h[2],
      z = e[0] * h[1] - e[1] * h[0];
    const r = Math.hypot(x, y, z) * Math.sign(x * V[3 * a] + y * V[3 * a + 1] + z * V[3 * a + 2]);
    cen[3 * f] = x / r;
    cen[3 * f + 1] = y / r;
    cen[3 * f + 2] = z / r;
    for (const v of [a, b, c]) around[cellStart[v] + fill[v]++] = f;
  });
  const corners = new Float32Array(3 * cellStart[n]);
  for (let i = 0; i < n; i++) {
    const cx = V[3 * i],
      cy = V[3 * i + 1],
      cz = V[3 * i + 2];
    // a tangent frame at the vertex: u any perpendicular, w = c x u
    let ux = -cy,
      uy = cx,
      uz = 0;
    if (Math.abs(cz) > 0.9) {
      ux = 0;
      uy = -cz;
      uz = cy;
    }
    const ur = Math.hypot(ux, uy, uz);
    ux /= ur;
    uy /= ur;
    uz /= ur;
    const wx = cy * uz - cz * uy,
      wy = cz * ux - cx * uz,
      wz = cx * uy - cy * ux;
    const fs = Array.from(around.subarray(cellStart[i], cellStart[i + 1]));
    const ang = (f) =>
      Math.atan2(
        cen[3 * f] * wx + cen[3 * f + 1] * wy + cen[3 * f + 2] * wz,
        cen[3 * f] * ux + cen[3 * f + 1] * uy + cen[3 * f + 2] * uz,
      );
    fs.sort((a, b) => ang(a) - ang(b));
    fs.forEach((f, j) => corners.set(cen.subarray(3 * f, 3 * f + 3), 3 * (cellStart[i] + j)));
  }
  return {
    n,
    centres: Float32Array.from(V),
    cellStart,
    corners,
    faces: Uint32Array.from(F.flat()),
    around,
    anchorOf,
    anchorTri,
  };
}

// A cell's anchors (as the map's, an anchor image every few tiles): the 3 corners of the coarse triangle it lies in,
// weighted by its barycentric coordinates there (1 on itself for a cell that is an anchor). -> [[anchor, weight] x3]
// p (optional): a point near cell i, to blend at instead of the cell's centre (a path's frames between cells).
export function anchorWeights(g, i, p0, nb = null) {
  const v = (j) => [g.centres[3 * j], g.centres[3 * j + 1], g.centres[3 * j + 2]],
    p = p0 || v(i);
  const cr = (x, y) => [
      x[1] * y[2] - x[2] * y[1],
      x[2] * y[0] - x[0] * y[2],
      x[0] * y[1] - x[1] * y[0],
    ],
    dt = (x, y) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  const evalTri = (a, b, c) => {
    const A = v(a),
      B = v(b),
      C = v(c),
      det = dt(A, cr(B, C));
    if (!det) return null;
    return [dt(p, cr(B, C)) / det, dt(p, cr(C, A)) / det, dt(p, cr(A, B)) / det];
  };
  const k0 = g.anchorOf[i];
  let bestTri = [g.anchorTri[3 * k0], g.anchorTri[3 * k0 + 1], g.anchorTri[3 * k0 + 2]],
    bestW = evalTri(bestTri[0], bestTri[1], bestTri[2]) || [1, 0, 0],
    bestMin = Math.min(bestW[0], bestW[1], bestW[2]);
  if (p0 && bestMin < -1e-9) {
    const seen = new Set([k0]);
    const tryTri = (a, b, c) => {
      const w = evalTri(a, b, c);
      if (!w) return false;
      const mn = Math.min(w[0], w[1], w[2]);
      if (mn > bestMin) {
        bestMin = mn;
        bestTri = [a, b, c];
        bestW = w;
      }
      return bestMin >= -1e-9;
    };
    const tryIdx = (k) => {
      if (k < 0 || seen.has(k)) return false;
      seen.add(k);
      return tryTri(g.anchorTri[3 * k], g.anchorTri[3 * k + 1], g.anchorTri[3 * k + 2]);
    };
    const ringOf = (u) => {
      const out = [];
      if (nb) {
        for (let t = 0; t < 6; t++) {
          const j = nb[6 * u + t];
          if (j >= 0) out.push(j);
        }
      } else if (g.around && g.cellStart && g.faces) {
        const s = new Set();
        for (let t = g.cellStart[u]; t < g.cellStart[u + 1]; t++) {
          const f = g.around[t];
          for (let q = 0; q < 3; q++) {
            const j = g.faces[3 * f + q];
            if (j !== u) s.add(j);
          }
        }
        out.push(...s);
      }
      return out;
    };
    const adj = (u, w) => ringOf(u).includes(w);
    const r1 = ringOf(i);
    let hit = false;
    for (const j of r1) if ((hit = tryIdx(g.anchorOf[j]))) break;
    if (!hit) {
      outer: for (const j of r1)
        for (const j2 of ringOf(j)) if ((hit = tryIdx(g.anchorOf[j2]))) break outer;
    }
    if (!hit && r1.length) {
      const na = Math.round((g.anchorTri.length / 3 + 4) / 2);
      if (na === g.n) {
        outer1: for (let a = 0; a < r1.length; a++)
          for (let b = a + 1; b < r1.length; b++)
            if (adj(r1[a], r1[b]) && tryTri(i, r1[a], r1[b])) break outer1;
      } else if (Math.round(g.n / na) === 4) {
        if (i < na) {
          const ends = r1.map((m) => ringOf(m).find((u) => u < na && u !== i));
          outer2: for (let a = 0; a < r1.length; a++)
            for (let b = a + 1; b < r1.length; b++)
              if (
                ends[a] !== undefined &&
                ends[b] !== undefined &&
                adj(r1[a], r1[b]) &&
                tryTri(i, ends[a], ends[b])
              )
                break outer2;
        } else {
          const cs = r1.filter((u) => u < na);
          if (cs.length === 2) {
            const [a, b] = cs,
              tried = new Set();
            for (const m of r1) {
              if (m < na) continue;
              for (const u of ringOf(m))
                if (u < na && u !== a && u !== b && !tried.has(u)) {
                  tried.add(u);
                  if (tryTri(a, b, u)) break;
                }
              if (bestMin >= -1e-9) break;
            }
          }
        }
      }
    }
  }
  const w = bestW.map((x) => Math.max(0, x)),
    s = w[0] + w[1] + w[2] || 1;
  return [
    [bestTri[0], w[0] / s],
    [bestTri[1], w[1] / s],
    [bestTri[2], w[2] / s],
  ];
}

// A cell's class mix: its anchors' mixes (anchorMix(a) -> { class: weight }) blended by its anchor weights; classes
// under 0.5% are dropped. p (optional): as anchorWeights.
export function cellMix(g, i, anchorMix, p) {
  const mix = {};
  let t = 0;
  for (const [a, w] of anchorWeights(g, i, p)) {
    if (!w) continue;
    const m = anchorMix(a);
    for (const c in m) {
      mix[c] = (mix[c] || 0) + w * m[c];
      t += w * m[c];
    }
  }
  for (const c in mix) {
    mix[c] /= t;
    if (mix[c] < 0.005) delete mix[c];
  }
  return mix;
}

// The noise field over the globe: where the map blends random anchors in 64 dimensions (nearly orthogonal there, so
// a blend never comes near zero), here the noise point is 3-D, where two random points can be nearly opposite and a
// blend between them would flip. So each tile's noise point is e3 turned by a rotation that varies smoothly over the
// surface: rotation vector w(p) = sum of M random waves b_m sin(k_m . p + phi_m), |k_m| = K (wavelength 2 pi / K on
// the unit sphere: K = 26 turns the point ~45 degrees over 4 tiles at the median, steps of at most ~60 degrees per
// tile). Always unit length, continuous everywhere. Seeded, so a link reproduces it.
export function noiseField(seed, K = 26, M = 12) {
  let s = seed >>> 0;
  const rand = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const waves = [],
    amp = 2 / Math.sqrt(M / 2); // the rotation angle's spread ~2 radians
  for (let m = 0; m < M; m++) {
    const k = [gauss(), gauss(), gauss()],
      r = Math.hypot(...k);
    waves.push({
      k: k.map((x) => (K * x) / r),
      phi: 2 * Math.PI * rand(),
      b: [gauss(), gauss(), gauss()].map((x) => amp * x),
    });
  }
  return { waves };
}

export function noisePoint(F, p) {
  const w = [0, 0, 0];
  for (const { k, phi, b } of F.waves) {
    const s = Math.sin(k[0] * p[0] + k[1] * p[1] + k[2] * p[2] + phi);
    w[0] += b[0] * s;
    w[1] += b[1] * s;
    w[2] += b[2] * s;
  }
  const th = Math.hypot(...w);
  if (th < 1e-12) return [0, 0, 1];
  const a = w.map((x) => x / th),
    c = Math.cos(th),
    sn = Math.sin(th); // Rodrigues: rotate e3 about a by th
  return [
    a[0] * a[2] * (1 - c) + a[1] * sn,
    a[1] * a[2] * (1 - c) - a[0] * sn,
    c + a[2] * a[2] * (1 - c),
  ];
}

// The cell nearest unit vector p, by brute force over all centres (a spatial index would be needed only if it were
// called every frame).
export function cellAt(g, p) {
  let best = -1,
    bd = -2;
  for (let i = 0; i < g.n; i++) {
    const d = g.centres[3 * i] * p[0] + g.centres[3 * i + 1] * p[1] + g.centres[3 * i + 2] * p[2];
    if (d > bd) {
      bd = d;
      best = i;
    }
  }
  return best;
}

// The typical spacing of 1000 points on the sphere: classMix's region size when it is given no spacing.
const SPACING = Math.sqrt((4 * Math.PI) / 1000);
// Each class's angle to its nearest neighbour (pi for a blocked class, or one with no neighbour), for classMix.
export function nearestSpacing(points, blocked) {
  const C = points.length / 3,
    out = new Float32Array(C).fill(Math.PI),
    mask = new Uint8Array(C),
    best = new Float64Array(C).fill(Infinity);
  for (let c = 0; c < C; c++) mask[c] = blocked.has(c) ? 1 : 0;
  // the squared chord in the loop, trig once per class after it; the angle from the chord, not from the dot product:
  // the points are single precision, so not quite unit length, and the dot product of two classes under about 1e-3
  // apart can reach 1 (an angle of 0)
  for (let a = 0; a < C; a++) {
    if (mask[a]) continue;
    const x = points[3 * a],
      y = points[3 * a + 1],
      z = points[3 * a + 2];
    for (let b = a + 1; b < C; b++) {
      if (mask[b]) continue;
      const dx = x - points[3 * b],
        dy = y - points[3 * b + 1],
        dz = z - points[3 * b + 2],
        m = dx * dx + dy * dy + dz * dz;
      if (m < best[a]) best[a] = m;
      if (m < best[b]) best[b] = m;
    }
  }
  for (let a = 0; a < C; a++)
    if (best[a] < Infinity) out[a] = 2 * Math.asin(Math.min(1, Math.sqrt(best[a]) / 2));
  return out;
}
// The class mix at unit vector p ({ class: weight }, summing to 1), as the map's softClassAt. Each class owns the part
// of the globe nearest its point; near a border its neighbours blend in. Each class weighs exp(-(d^2 - dmin^2) / T),
// d its angle from p, T = 2 soft s^2, which fades a neighbour in over about soft * s on each side of a border; every
// class counts, and weights under 0.01 are dropped (soft 0: hard borders). s is the map's region size: here the
// nearest class's distance to its own nearest neighbour (spacing, from nearestSpacing), since the classes cluster (a
// typical one's nearest is 0.18 SPACING away); without spacing, SPACING. Blocked classes own nothing: their neighbours
// take their place.
export function classMix(points, p, soft, blocked, spacing) {
  const d2 = [];
  let dmin = Infinity,
    cmin = -1;
  for (let c = 0; c < points.length / 3; c++) {
    if (blocked.has(c)) continue;
    const a = Math.acos(
      Math.max(
        -1,
        Math.min(1, points[3 * c] * p[0] + points[3 * c + 1] * p[1] + points[3 * c + 2] * p[2]),
      ),
    );
    d2.push([a * a, c]);
    if (a * a < dmin) {
      dmin = a * a;
      cmin = c;
    }
  }
  if (!(soft > 0)) return { [cmin]: 1 };
  const sp = spacing ? spacing[cmin] : SPACING,
    T = 2 * soft * sp * sp,
    mix = {};
  let s = 0;
  if (!(T > 0)) return { [cmin]: 1 }; // the nearest class shares its point with another: no width to blend over (and 0 / 0 below)
  for (const [a2, c] of d2) {
    const w = Math.exp(-(a2 - dmin) / T);
    if (w >= 0.01) {
      mix[c] = w;
      s += w;
    }
  }
  for (const c in mix) mix[c] /= s;
  return mix;
}

// Symmetric eigendecomposition (Householder tridiagonalization + implicit QL, EISPACK tred2/tql2) of an n x n
// symmetric matrix A (row-major, overwritten in place with orthonormal eigenvectors as columns; eigenvalues written
// to d[0..n-1]). Reusable scratch buffers avoid per-call heap allocations in directions().
const _DIR_Z = 64,
  _DIR_MAX_N = 64,
  _DIR_MAX_M = 20,
  _eigD = new Float64Array(_DIR_MAX_M),
  _eigE = new Float64Array(_DIR_MAX_M);
function eigSym(A, d, n) {
  if (n <= 0) return;
  if (n === 1) {
    d[0] = A[0];
    A[0] = 1;
    return;
  }
  const e = _eigE;
  for (let i = 0; i < n; i++) d[i] = A[(n - 1) * n + i];
  for (let i = n - 1; i > 0; i--) {
    let scale = 0,
      h = 0;
    for (let k = 0; k < i; k++) scale += Math.abs(d[k]);
    if (scale === 0) {
      e[i] = d[i - 1];
      for (let j = 0; j < i; j++) {
        d[j] = A[(i - 1) * n + j];
        A[i * n + j] = 0;
        A[j * n + i] = 0;
      }
    } else {
      for (let k = 0; k < i; k++) {
        d[k] /= scale;
        h += d[k] * d[k];
      }
      let f = d[i - 1],
        g = Math.sqrt(h);
      if (f > 0) g = -g;
      e[i] = scale * g;
      h -= f * g;
      d[i - 1] = f - g;
      for (let j = 0; j < i; j++) e[j] = 0;
      for (let j = 0; j < i; j++) {
        f = d[j];
        A[j * n + i] = f;
        g = e[j] + A[j * n + j] * f;
        for (let k = j + 1; k < i; k++) {
          const akj = A[k * n + j];
          g += akj * d[k];
          e[k] += akj * f;
        }
        e[j] = g;
      }
      f = 0;
      for (let j = 0; j < i; j++) {
        e[j] /= h;
        f += e[j] * d[j];
      }
      const hh = f / (h + h);
      for (let j = 0; j < i; j++) e[j] -= hh * d[j];
      for (let j = 0; j < i; j++) {
        f = d[j];
        g = e[j];
        for (let k = j; k < i; k++) A[k * n + j] -= f * e[k] + g * d[k];
        d[j] = A[(i - 1) * n + j];
        A[i * n + j] = 0;
      }
    }
    d[i] = h;
  }
  for (let i = 0; i < n - 1; i++) {
    A[(n - 1) * n + i] = A[i * n + i];
    A[i * n + i] = 1;
    const h = d[i + 1];
    if (h !== 0) {
      for (let k = 0; k <= i; k++) d[k] = A[k * n + (i + 1)] / h;
      for (let j = 0; j <= i; j++) {
        let g = 0;
        for (let k = 0; k <= i; k++) g += A[k * n + (i + 1)] * A[k * n + j];
        for (let k = 0; k <= i; k++) A[k * n + j] -= g * d[k];
      }
    }
    for (let k = 0; k <= i; k++) A[k * n + (i + 1)] = 0;
  }
  for (let j = 0; j < n; j++) {
    d[j] = A[(n - 1) * n + j];
    A[(n - 1) * n + j] = 0;
  }
  A[(n - 1) * n + (n - 1)] = 1;
  e[0] = 0;
  for (let i = 1; i < n; i++) e[i - 1] = e[i];
  e[n - 1] = 0;
  let f = 0,
    tst1 = 0;
  const eps = 2.220446049250313e-16;
  for (let l = 0; l < n; l++) {
    tst1 = Math.max(tst1, Math.abs(d[l]) + Math.abs(e[l]));
    let m = l;
    while (m < n - 1 && Math.abs(e[m]) > eps * tst1) m++;
    if (m > l) {
      let iter = 0;
      do {
        iter++;
        let g = d[l],
          p = (d[l + 1] - g) / (2 * e[l]);
        let r = Math.sqrt(p * p + 1);
        if (p < 0) r = -r;
        d[l] = e[l] / (p + r);
        d[l + 1] = e[l] * (p + r);
        const dl1 = d[l + 1];
        let h = g - d[l];
        for (let i = l + 2; i < n; i++) d[i] -= h;
        f += h;
        p = d[m];
        let c = 1,
          c2 = 1,
          c3 = 1,
          el1 = e[l + 1],
          s = 0,
          s2 = 0;
        for (let i = m - 1; i >= l; i--) {
          c3 = c2;
          c2 = c;
          s2 = s;
          g = c * e[i];
          h = c * p;
          const ei = e[i],
            ap = Math.abs(p),
            ae = Math.abs(ei);
          r =
            ap > ae
              ? ap * Math.sqrt(1 + (ei / p) * (ei / p))
              : ae === 0
                ? 0
                : ae * Math.sqrt(1 + (p / ei) * (p / ei));
          if (r === 0) {
            e[i + 1] = 0;
            s = 0;
            c = 1;
            p = d[i];
            d[i + 1] = h;
          } else {
            e[i + 1] = s * r;
            s = ei / r;
            c = p / r;
            p = c * d[i] - s * g;
            d[i + 1] = h + s * (c * g + s * d[i]);
            for (let k = 0; k < n; k++) {
              const kn = k * n;
              h = A[kn + i + 1];
              A[kn + i + 1] = s * A[kn + i] + c * h;
              A[kn + i] = c * A[kn + i] - s * h;
            }
          }
        }
        p = (-s * s2 * c3 * el1 * e[l]) / dl1;
        e[l] = s * p;
        d[l] = c * p;
      } while (Math.abs(e[l]) > eps * tst1 && iter < 40);
    }
    d[l] += f;
    e[l] = 0;
  }
}

// Reusable scratch buffers and per-axes Gram-block cache for directions() (single-threaded JS).
const _dirG = new Float64Array(_DIR_MAX_N * _DIR_MAX_N),
  _dirQ = new Float64Array(_DIR_MAX_M * _DIR_MAX_N),
  _dirGQ = new Float64Array(_DIR_MAX_M * _DIR_MAX_N),
  _dirH = new Float64Array(_DIR_MAX_M * _DIR_MAX_M),
  _dirHw = new Float64Array(_DIR_MAX_M * _DIR_MAX_M),
  _dirV = new Float64Array(3 * _DIR_Z),
  _dirC = new Float64Array(9),
  _dirCtC = new Float64Array(9),
  _dirX = new Float64Array(9),
  _dirQ3 = new Float64Array(9),
  _dirD3 = new Float64Array(3),
  _dirSeeds = new Int32Array(4),
  _dirRCls = new Int32Array(_DIR_MAX_N),
  _dirRRow = new Int32Array(_DIR_MAX_N),
  _dirRS = new Float64Array(_DIR_MAX_N),
  _dirRDiag = new Float64Array(_DIR_MAX_N),
  _dirCStart = new Int32Array(64),
  _dirCEnd = new Int32Array(64),
  _dirAxesCache = new WeakMap();
let _dirCls = new Int32Array(64),
  _dirWts = new Float64Array(64);

function _axesCache(axes) {
  let c = _dirAxesCache.get(axes);
  if (!c || c.U !== axes.U || c.lam !== axes.lambda) {
    c = {
      U: axes.U,
      lam: axes.lambda,
      ortho: new Int8Array(axes.trace.length),
      pairs: new Map(),
      mats: null,
    };
    _dirAxesCache.set(axes, c);
  }
  return c;
}
function _classOrtho(axes, cache, k) {
  const st = cache.ortho[k];
  if (st !== 0) return st > 0;
  const U = axes.U,
    base = k * 512;
  for (let i = 0; i < 8; i++) {
    const io = base + i * 64;
    let d0 = 0;
    for (let t = 0; t < 64; t++) d0 += U[io + t] * U[io + t];
    if (Math.abs(d0 - 1) > 1e-4) {
      cache.ortho[k] = -1;
      return false;
    }
    for (let j = i + 1; j < 8; j++) {
      const jo = base + j * 64;
      let d = 0;
      for (let t = 0; t < 64; t++) d += U[io + t] * U[jo + t];
      if (Math.abs(d) > 1e-4) {
        cache.ortho[k] = -1;
        return false;
      }
    }
  }
  cache.ortho[k] = 1;
  return true;
}
function _pairGram(axes, cache, a, b) {
  // Always a <= b: P[i * 8 + j] = dot(U_a[i], U_b[j]), independent of tile blend weights.
  const key = a * 1048576 + b;
  let P = cache.pairs.get(key);
  if (P) return P;
  if (cache.pairs.size >= 16384) cache.pairs.clear();
  P = new Float32Array(64);
  const U = axes.U,
    ba = a * 512,
    bb = b * 512;
  for (let i = 0; i < 8; i++) {
    const ao = ba + i * 64,
      pi = i * 8;
    for (let j = 0; j < 8; j++) {
      const bo = bb + j * 64;
      let d = 0;
      for (let t = 0; t < 64; t++) d += U[ao + t] * U[bo + t];
      P[pi + j] = d;
    }
  }
  cache.pairs.set(key, P);
  return P;
}
function _classMat(axes, cache, k) {
  cache.mats ??= new Array(axes.trace.length);
  let M = cache.mats[k];
  if (M) return M;
  // Packed upper triangle of 64x64 symmetric M_k = U_k diag(lambda_k) U_k^T (2080 floats, lazily built only for nc >= 7).
  M = new Float32Array(2080);
  const U = axes.U,
    lam = axes.lambda,
    lk = k * 8,
    base = k * 512;
  for (let j = 0; j < 8; j++) {
    const lj = lam[lk + j];
    if (!(lj > 0)) continue;
    const uo = base + j * 64;
    let idx = 0;
    for (let a = 0; a < 64; a++) {
      const lja = lj * U[uo + a];
      for (let b = a; b < 64; b++) M[idx++] += lja * U[uo + b];
    }
  }
  cache.mats[k] = M;
  return M;
}
// Adaptive Block-4 Lanczos on an n x n symmetric matrix in _dirG (n <= 64); stops once top-3 Ritz residuals <= tol.
function _blockLanczosSym(n, seedFromCols, seedBuf, seedOffs) {
  const maxM = 16,
    tol2 = 1e-4; // tol = 0.01 -> V med ~0.0009, p95 ~0.0066, share error <= 3e-5
  let m = 0;
  const addVec = (src, vOff) => {
    const mo = m * n;
    for (let t = 0; t < n; t++) _dirQ[mo + t] = src[vOff + t];
    for (let pass = 0; pass < 2; pass++) {
      for (let prev = 0; prev < m; prev++) {
        const po = prev * n;
        let d = 0;
        for (let t = 0; t < n; t++) d += _dirQ[po + t] * _dirQ[mo + t];
        for (let t = 0; t < n; t++) _dirQ[mo + t] -= d * _dirQ[po + t];
      }
    }
    let n2 = 0;
    for (let t = 0; t < n; t++) n2 += _dirQ[mo + t] * _dirQ[mo + t];
    if (n2 > 1e-20) {
      const inv = 1 / Math.sqrt(n2);
      for (let t = 0; t < n; t++) _dirQ[mo + t] *= inv;
      m++;
      return true;
    }
    return false;
  };
  const matvecBlock = (from, to) => {
    if (to - from === 4) {
      const q0 = from * n,
        q1 = (from + 1) * n,
        q2 = (from + 2) * n,
        q3 = (from + 3) * n;
      for (let i = 0; i < n; i++) {
        const ino = i * n;
        let a0 = 0,
          a1 = 0,
          a2 = 0,
          a3 = 0;
        for (let t = 0; t < n; t++) {
          const g = _dirG[ino + t];
          a0 += g * _dirQ[q0 + t];
          a1 += g * _dirQ[q1 + t];
          a2 += g * _dirQ[q2 + t];
          a3 += g * _dirQ[q3 + t];
        }
        _dirGQ[q0 + i] = a0;
        _dirGQ[q1 + i] = a1;
        _dirGQ[q2 + i] = a2;
        _dirGQ[q3 + i] = a3;
      }
    } else {
      for (let j = from; j < to; j++) {
        const qo = j * n;
        for (let i = 0; i < n; i++) {
          const ino = i * n;
          let a0 = 0;
          for (let t = 0; t < n; t++) a0 += _dirG[ino + t] * _dirQ[qo + t];
          _dirGQ[qo + i] = a0;
        }
      }
    }
  };
  if (seedFromCols) {
    for (let k = 0; k < 4; k++) {
      const sk = seedOffs[k];
      if (sk < 0 || !(_dirG[sk * n + sk] > 0)) break;
      addVec(_dirG, sk * n);
    }
  } else {
    for (let k = 0; k < 4; k++) {
      if (seedOffs[k] < 0) break;
      addVec(seedBuf, seedOffs[k]);
    }
  }
  if (!m) return { m: 0, i0: -1, i1: -1, i2: -1, ev0: 0, ev1: 0, ev2: 0 };
  matvecBlock(0, m);
  const updateH = (oldM, newM) => {
    for (let i = 0; i < newM; i++) {
      const io = i * n;
      for (let j = i < oldM ? oldM : i; j < newM; j++) {
        const jo = j * n;
        let d = 0;
        for (let t = 0; t < n; t++) d += _dirQ[io + t] * _dirGQ[jo + t];
        _dirH[i * _DIR_MAX_M + j] = _dirH[j * _DIR_MAX_M + i] = d;
      }
    }
  };
  updateH(0, m);
  let i0 = -1,
    i1 = -1,
    i2 = -1,
    ev0 = -1,
    ev1 = -1,
    ev2 = -1;
  const solveH = () => {
    for (let i = 0; i < m; i++) {
      const so = i * _DIR_MAX_M,
        doff = i * m;
      for (let j = 0; j < m; j++) _dirHw[doff + j] = _dirH[so + j];
    }
    eigSym(_dirHw, _eigD, m);
    i0 = i1 = i2 = -1;
    ev0 = ev1 = ev2 = -1;
    for (let i = 0; i < m; i++) {
      const l = _eigD[i];
      if (l > ev0) {
        ev2 = ev1;
        i2 = i1;
        ev1 = ev0;
        i1 = i0;
        ev0 = l;
        i0 = i;
      } else if (l > ev1) {
        ev2 = ev1;
        i2 = i1;
        ev1 = l;
        i1 = i;
      } else if (l > ev2) {
        ev2 = l;
        i2 = i;
      }
    }
  };
  const converged = () => {
    // Exact Parseval residual: ||G v - ev v||^2 = ||G v||^2 - ev^2 for unit Ritz vector v.
    for (let a = 0; a < 3; a++) {
      const idx = a === 0 ? i0 : a === 1 ? i1 : i2,
        ev = a === 0 ? ev0 : a === 1 ? ev1 : ev2;
      if (idx < 0 || !(ev > 1e-12)) continue;
      let gv2 = 0;
      for (let t = 0; t < n; t++) {
        let s = 0;
        for (let j = 0; j < m; j++) s += _dirHw[j * m + idx] * _dirGQ[j * n + t];
        gv2 += s * s;
      }
      if (gv2 - ev * ev > tol2 * ev * ev) return false;
    }
    return true;
  };
  let cursor = 0;
  const limM = Math.min(maxM, n);
  while (cursor < m && m < limM) {
    if (m >= 8) {
      solveH();
      if (converged()) return { m, i0, i1, i2, ev0, ev1, ev2 };
    }
    const end = m;
    for (let j = cursor; j < end && m < limM; j++) addVec(_dirGQ, j * n);
    cursor = end;
    if (m === end) break;
    matvecBlock(end, m);
    updateH(end, m);
  }
  solveH();
  return { m, i0, i1, i2, ev0, ev1, ev2 };
}

// The three strongest noise directions of a class mix, as 3 rows of 64 (Float32Array(192)), and the share of the
// output's variation they carry. The mix's metric is M = sum_k w_k U_k diag(lambda_k) U_k^T = B^T B over the stored
// top-8 factors:
//  - Single orthonormal class: direct top-3 rows of U_k (zero eigensolve).
//  - 2..6 classes (r <= 48): assemble the r x r Gram matrix B B^T from lazily cached class-pair inner products
//    P_{a,b} = U_a U_b^T (independent of tile weights), then solve via Householder QL (r <= 12) or adaptive Block-4
//    Lanczos on G (seeded with G's top-4 columns, one Krylov power ahead of basis seeds).
//  - 7+ classes: assemble the 64x64 metric M from lazily cached per-class upper-triangle M_k, then adaptive Block-4
//    Lanczos on M.
// They are then turned by the orthogonal map that brings them closest to the reference basis R0 (orthogonal Procrustes).
export function directions(mix, axes, R0) {
  const Z = _DIR_Z,
    U = axes.U,
    lam = axes.lambda,
    trace = axes.trace;
  let nc = 0,
    tr = 0,
    domI = 0,
    domW = -1;
  for (const key in mix) {
    const w = mix[key];
    if (!(w > 0)) continue;
    if (nc >= _dirCls.length) {
      const nextC = new Int32Array(_dirCls.length * 2),
        nextW = new Float64Array(_dirWts.length * 2);
      nextC.set(_dirCls);
      nextW.set(_dirWts);
      _dirCls = nextC;
      _dirWts = nextW;
    }
    const k = +key;
    tr += w * trace[k];
    _dirCls[nc] = k;
    _dirWts[nc] = w;
    if (w > domW) {
      domW = w;
      domI = nc;
    }
    nc++;
  }
  if (!nc) return { V: Float32Array.from(R0), share: 0 };
  const cache = _axesCache(axes),
    V = _dirV;
  let ev0 = -1,
    ev1 = -1,
    ev2 = -1;

  if (nc === 1 && _classOrtho(axes, cache, _dirCls[0])) {
    const k = _dirCls[0],
      w = _dirWts[0],
      lk = k * 8,
      base = k * 512;
    let i0 = 0,
      i1 = 1,
      i2 = 2,
      l0 = lam[lk],
      l1 = lam[lk + 1],
      l2 = lam[lk + 2];
    if (l1 > l0) {
      let t = l0;
      l0 = l1;
      l1 = t;
      t = i0;
      i0 = i1;
      i1 = t;
    }
    if (l2 > l1) {
      let t = l1;
      l1 = l2;
      l2 = t;
      t = i1;
      i1 = i2;
      i2 = t;
    }
    if (l1 > l0) {
      let t = l0;
      l0 = l1;
      l1 = t;
      t = i0;
      i0 = i1;
      i1 = t;
    }
    for (let j = 3; j < 8; j++) {
      const lj = lam[lk + j];
      if (lj > l2) {
        if (lj > l0) {
          l2 = l1;
          i2 = i1;
          l1 = l0;
          i1 = i0;
          l0 = lj;
          i0 = j;
        } else if (lj > l1) {
          l2 = l1;
          i2 = i1;
          l1 = lj;
          i1 = j;
        } else {
          l2 = lj;
          i2 = j;
        }
      }
    }
    ev0 = w * l0;
    ev1 = w * l1;
    ev2 = w * l2;
    const o0 = base + i0 * Z,
      o1 = base + i1 * Z,
      o2 = base + i2 * Z;
    for (let t = 0; t < Z; t++) {
      V[t] = U[o0 + t];
      V[Z + t] = U[o1 + t];
      V[2 * Z + t] = U[o2 + t];
    }
  } else if (nc <= 6) {
    let r = 0;
    for (let ci = 0; ci < nc; ci++) {
      _dirCStart[ci] = r;
      const k = _dirCls[ci],
        w = _dirWts[ci],
        lk = k * 8;
      for (let j = 0; j < 8; j++) {
        const wl = w * lam[lk + j];
        if (wl > 0) {
          _dirRCls[r] = k;
          _dirRRow[r] = j;
          _dirRDiag[r] = wl;
          _dirRS[r] = Math.sqrt(wl);
          r++;
        }
      }
      _dirCEnd[ci] = r;
    }
    if (!r) return { V: Float32Array.from(R0), share: 0 };
    for (let a = 0; a < nc; a++) {
      const ka = _dirCls[a],
        sa = _dirCStart[a],
        ea = _dirCEnd[a];
      if (sa === ea) continue;
      if (_classOrtho(axes, cache, ka)) {
        for (let i = sa; i < ea; i++) {
          const ir = i * r;
          for (let j = sa; j < ea; j++) _dirG[ir + j] = 0;
          _dirG[ir + i] = _dirRDiag[i];
        }
      } else {
        const P = _pairGram(axes, cache, ka, ka);
        for (let i = sa; i < ea; i++) {
          const ir = i * r,
            ri = _dirRRow[i] * 8,
            si = _dirRS[i];
          for (let j = i; j < ea; j++) {
            const v = si * _dirRS[j] * P[ri + _dirRRow[j]];
            _dirG[ir + j] = _dirG[j * r + i] = v;
          }
        }
      }
      for (let b = a + 1; b < nc; b++) {
        const kb = _dirCls[b],
          sb = _dirCStart[b],
          eb = _dirCEnd[b];
        if (sb === eb) continue;
        if (ka <= kb) {
          const P = _pairGram(axes, cache, ka, kb);
          for (let i = sa; i < ea; i++) {
            const ir = i * r,
              ri = _dirRRow[i] * 8,
              si = _dirRS[i];
            for (let j = sb; j < eb; j++) {
              const v = si * _dirRS[j] * P[ri + _dirRRow[j]];
              _dirG[ir + j] = _dirG[j * r + i] = v;
            }
          }
        } else {
          const P = _pairGram(axes, cache, kb, ka);
          for (let i = sa; i < ea; i++) {
            const ir = i * r,
              ri = _dirRRow[i],
              si = _dirRS[i];
            for (let j = sb; j < eb; j++) {
              const v = si * _dirRS[j] * P[_dirRRow[j] * 8 + ri];
              _dirG[ir + j] = _dirG[j * r + i] = v;
            }
          }
        }
      }
    }
    if (r <= 12) {
      eigSym(_dirG, _eigD, r);
      let i0 = -1,
        i1 = -1,
        i2 = -1;
      for (let i = 0; i < r; i++) {
        const l = _eigD[i];
        if (l > ev0) {
          ev2 = ev1;
          i2 = i1;
          ev1 = ev0;
          i1 = i0;
          ev0 = l;
          i0 = i;
        } else if (l > ev1) {
          ev2 = ev1;
          i2 = i1;
          ev1 = l;
          i1 = i;
        } else if (l > ev2) {
          ev2 = l;
          i2 = i;
        }
      }
      V.fill(0);
      const f0 = i0 >= 0 ? 1 / Math.sqrt(Math.max(ev0, 1e-30)) : 0,
        f1 = i1 >= 0 ? 1 / Math.sqrt(Math.max(ev1, 1e-30)) : 0,
        f2 = i2 >= 0 ? 1 / Math.sqrt(Math.max(ev2, 1e-30)) : 0;
      for (let j = 0; j < r; j++) {
        const sj = _dirRS[j],
          jr = j * r,
          c0 = i0 >= 0 ? _dirG[jr + i0] * f0 * sj : 0,
          c1 = i1 >= 0 ? _dirG[jr + i1] * f1 * sj : 0,
          c2 = i2 >= 0 ? _dirG[jr + i2] * f2 * sj : 0,
          uo = (_dirRCls[j] * 8 + _dirRRow[j]) * Z;
        for (let t = 0; t < Z; t++) {
          const u = U[uo + t];
          V[t] += c0 * u;
          V[Z + t] += c1 * u;
          V[2 * Z + t] += c2 * u;
        }
      }
    } else {
      let s0 = -1,
        s1 = -1,
        s2 = -1,
        s3 = -1,
        d0 = -1,
        d1 = -1,
        d2 = -1,
        d3 = -1;
      for (let i = 0; i < r; i++) {
        const d = _dirG[i * r + i];
        if (d > d0) {
          d3 = d2;
          s3 = s2;
          d2 = d1;
          s2 = s1;
          d1 = d0;
          s1 = s0;
          d0 = d;
          s0 = i;
        } else if (d > d1) {
          d3 = d2;
          s3 = s2;
          d2 = d1;
          s2 = s1;
          d1 = d;
          s1 = i;
        } else if (d > d2) {
          d3 = d2;
          s3 = s2;
          d2 = d;
          s2 = i;
        } else if (d > d3) {
          d3 = d;
          s3 = i;
        }
      }
      _dirSeeds[0] = s0;
      _dirSeeds[1] = s1;
      _dirSeeds[2] = s2;
      _dirSeeds[3] = s3;
      const res = _blockLanczosSym(r, true, null, _dirSeeds);
      const { m, i0, i1, i2 } = res;
      ev0 = res.ev0;
      ev1 = res.ev1;
      ev2 = res.ev2;
      if (!m) return { V: Float32Array.from(R0), share: 0 };
      V.fill(0);
      const f0 = i0 >= 0 ? 1 / Math.sqrt(Math.max(ev0, 1e-30)) : 0,
        f1 = i1 >= 0 ? 1 / Math.sqrt(Math.max(ev1, 1e-30)) : 0,
        f2 = i2 >= 0 ? 1 / Math.sqrt(Math.max(ev2, 1e-30)) : 0;
      for (let t = 0; t < r; t++) {
        let y0 = 0,
          y1 = 0,
          y2 = 0;
        for (let j = 0; j < m; j++) {
          const qvt = _dirQ[j * r + t],
            jm = j * m;
          if (i0 >= 0) y0 += _dirHw[jm + i0] * qvt;
          if (i1 >= 0) y1 += _dirHw[jm + i1] * qvt;
          if (i2 >= 0) y2 += _dirHw[jm + i2] * qvt;
        }
        const st = _dirRS[t],
          c0 = y0 * f0 * st,
          c1 = y1 * f1 * st,
          c2 = y2 * f2 * st,
          uo = (_dirRCls[t] * 8 + _dirRRow[t]) * Z;
        for (let k = 0; k < Z; k++) {
          const u = U[uo + k];
          V[k] += c0 * u;
          V[Z + k] += c1 * u;
          V[2 * Z + k] += c2 * u;
        }
      }
    }
  } else {
    // nc >= 7: assemble exact 64x64 M = sum_ci w_ci M_{k_ci} from lazily cached upper-triangle M_k
    _dirG.fill(0, 0, Z * Z);
    for (let ci = 0; ci < nc; ci++) {
      const w = _dirWts[ci],
        Mk = _classMat(axes, cache, _dirCls[ci]);
      let idx = 0;
      for (let a = 0; a < Z; a++) {
        const a64 = a * Z;
        for (let b = a; b < Z; b++) _dirG[a64 + b] += w * Mk[idx++];
      }
    }
    for (let a = 0; a < Z; a++) {
      const a64 = a * Z;
      for (let b = a + 1; b < Z; b++) _dirG[b * Z + a] = _dirG[a64 + b];
    }
    // Seed with up to 4 top nonzero rows (dominant class first, then any remaining classes)
    let sn = 0;
    const dk = _dirCls[domI],
      dlk = dk * 8,
      dBase = dk * 512;
    for (let j = 0; j < 8 && sn < 4; j++) if (lam[dlk + j] > 0) _dirSeeds[sn++] = dBase + j * Z;
    for (let ci = 0; ci < nc && sn < 4; ci++) {
      if (ci === domI) continue;
      const k = _dirCls[ci],
        lk = k * 8,
        base = k * 512;
      for (let j = 0; j < 8 && sn < 4; j++) if (lam[lk + j] > 0) _dirSeeds[sn++] = base + j * Z;
    }
    while (sn < 4) _dirSeeds[sn++] = -1;
    const res = _blockLanczosSym(Z, false, U, _dirSeeds);
    const { m, i0, i1, i2 } = res;
    ev0 = res.ev0;
    ev1 = res.ev1;
    ev2 = res.ev2;
    if (!m) return { V: Float32Array.from(R0), share: 0 };
    V.fill(0);
    for (let a = 0; a < 3; a++) {
      const idx = a === 0 ? i0 : a === 1 ? i1 : i2;
      if (idx < 0) continue;
      const vo = a * Z;
      for (let j = 0; j < m; j++) {
        const q = _dirHw[j * m + idx],
          qo = j * Z;
        for (let t = 0; t < Z; t++) V[vo + t] += q * _dirQ[qo + t];
      }
    }
  }
  // Orthogonal Procrustes: Q3 = argmin |Q3 V - R0| over orthogonal maps; with C = R0 V^T = X S Y^T, Q3 = X Y^T.
  for (let a = 0; a < 3; a++) {
    const ao = a * Z;
    for (let b = 0; b < 3; b++) {
      const bo = b * Z;
      let d = 0;
      for (let t = 0; t < Z; t++) d += R0[ao + t] * V[bo + t];
      _dirC[a * 3 + b] = d;
    }
  }
  for (let a = 0; a < 3; a++)
    for (let b = 0; b < 3; b++)
      _dirCtC[a * 3 + b] =
        _dirC[a] * _dirC[b] + _dirC[3 + a] * _dirC[3 + b] + _dirC[6 + a] * _dirC[6 + b];
  eigSym(_dirCtC, _dirD3, 3);
  let gCount = 0,
    g0 = -1,
    g1 = -1;
  for (let j = 0; j < 3; j++) {
    // X's column j = C y_j / s_j (an orthonormal completion if s_j is ~0)
    const s = Math.sqrt(Math.max(_dirD3[j], 0)),
      inv = s > 1e-9 ? 1 / s : 0,
      y0 = _dirCtC[j],
      y1 = _dirCtC[3 + j],
      y2 = _dirCtC[6 + j],
      x0 = (_dirC[0] * y0 + _dirC[1] * y1 + _dirC[2] * y2) * inv,
      x1 = (_dirC[3] * y0 + _dirC[4] * y1 + _dirC[5] * y2) * inv,
      x2 = (_dirC[6] * y0 + _dirC[7] * y1 + _dirC[8] * y2) * inv;
    _dirX[j] = x0;
    _dirX[3 + j] = x1;
    _dirX[6 + j] = x2;
    if (x0 * x0 + x1 * x1 + x2 * x2 >= 0.25) {
      if (gCount === 0) g0 = j;
      else if (gCount === 1) g1 = j;
      gCount++;
    }
  }
  if (gCount === 0) {
    _dirX.fill(0);
    _dirX[0] = _dirX[4] = _dirX[8] = 1;
  } else {
    if (gCount === 1) {
      g1 = (g0 + 1) % 3;
      const u0 = _dirX[g0],
        u1 = _dirX[3 + g0],
        u2 = _dirX[6 + g0],
        au0 = Math.abs(u0),
        au1 = Math.abs(u1),
        au2 = Math.abs(u2);
      let ax0 = 0,
        ax1 = 0,
        ax2 = 0;
      if (au0 <= au1 && au0 <= au2) ax0 = 1;
      else if (au1 <= au2) ax1 = 1;
      else ax2 = 1;
      const d = ax0 * u0 + ax1 * u1 + ax2 * u2,
        v0 = ax0 - d * u0,
        v1 = ax1 - d * u1,
        v2 = ax2 - d * u2,
        vn = Math.sqrt(v0 * v0 + v1 * v1 + v2 * v2) || 1;
      _dirX[g1] = v0 / vn;
      _dirX[3 + g1] = v1 / vn;
      _dirX[6 + g1] = v2 / vn;
      gCount = 2;
    }
    if (gCount === 2) {
      const j = 3 - g0 - g1,
        o1 = (j + 1) % 3,
        o2 = (j + 2) % 3;
      _dirX[j] = _dirX[3 + o1] * _dirX[6 + o2] - _dirX[6 + o1] * _dirX[3 + o2];
      _dirX[3 + j] = _dirX[6 + o1] * _dirX[o2] - _dirX[o1] * _dirX[6 + o2];
      _dirX[6 + j] = _dirX[o1] * _dirX[3 + o2] - _dirX[3 + o1] * _dirX[o2];
    }
  }
  for (let a = 0; a < 3; a++) {
    const a3 = a * 3,
      x0 = _dirX[a3],
      x1 = _dirX[a3 + 1],
      x2 = _dirX[a3 + 2];
    for (let b = 0; b < 3; b++) {
      const b3 = b * 3;
      _dirQ3[a3 + b] = x0 * _dirCtC[b3] + x1 * _dirCtC[b3 + 1] + x2 * _dirCtC[b3 + 2];
    }
  }
  const out = new Float32Array(3 * Z);
  for (let a = 0; a < 3; a++) {
    const q0 = _dirQ3[a * 3],
      q1 = _dirQ3[a * 3 + 1],
      q2 = _dirQ3[a * 3 + 2],
      ao = a * Z;
    for (let t = 0; t < Z; t++) out[ao + t] = q0 * V[t] + q1 * V[Z + t] + q2 * V[2 * Z + t];
  }
  return { V: out, share: tr > 0 && ev2 >= 0 ? (ev0 + ev1 + ev2) / tr : 0 };
}

// The cells by place, so that a frame visits only those that can be on screen (cellsNear), not all 163,842 (level 7).
// Buckets: a cube map of the sphere, G x G squares a face (about 48 cells each); each bucket's cells in index order,
// and the cap (centre, angular radius) that holds their centres.
export function cellBuckets(centres) {
  const N = centres.length / 3,
    G = Math.max(1, Math.round(Math.sqrt(N / 288))),
    n = 6 * G * G;
  const of = new Int32Array(N),
    start = new Int32Array(n + 1),
    cells = new Int32Array(N),
    sq = (t) => Math.min(G - 1, Math.floor(((t + 1) / 2) * G));
  for (let i = 0; i < N; i++) {
    const x = centres[3 * i],
      y = centres[3 * i + 1],
      z = centres[3 * i + 2],
      ax = Math.abs(x),
      ay = Math.abs(y),
      az = Math.abs(z);
    const [f, u, v] =
      ax >= ay && ax >= az
        ? [x > 0 ? 0 : 1, y / ax, z / ax]
        : ay >= az
          ? [y > 0 ? 2 : 3, x / ay, z / ay]
          : [z > 0 ? 4 : 5, x / az, y / az];
    of[i] = (f * G + sq(v)) * G + sq(u);
    start[of[i] + 1]++;
  }
  for (let b = 0; b < n; b++) start[b + 1] += start[b];
  const at = start.slice(0, n);
  for (let i = 0; i < N; i++) cells[at[of[i]]++] = i;
  const centre = new Float64Array(3 * n),
    radius = new Float64Array(n);
  for (let b = 0; b < n; b++) {
    let x = 0,
      y = 0,
      z = 0,
      m = 1;
    for (let k = start[b]; k < start[b + 1]; k++) {
      const i = cells[k];
      x += centres[3 * i];
      y += centres[3 * i + 1];
      z += centres[3 * i + 2];
    }
    const r = Math.hypot(x, y, z) || 1;
    x /= r;
    y /= r;
    z /= r;
    for (let k = start[b]; k < start[b + 1]; k++) {
      const i = cells[k];
      m = Math.min(m, x * centres[3 * i] + y * centres[3 * i + 1] + z * centres[3 * i + 2]);
    }
    centre[3 * b] = x;
    centre[3 * b + 1] = y;
    centre[3 * b + 2] = z;
    radius[b] = Math.acos(Math.max(-1, m)) + 1e-4; // a little over, for rounding
  }
  return { n, N, start, cells, centre, radius };
}
// The cells (B: cellBuckets) whose centres lie within asin(r) of the view's direction (Rm's last row: the point facing
// the viewer), r being how far from the screen's centre a cell may be and still show, over the globe's radius on
// screen: written to list (in index order when sorted = true, or bucket order when sorted = false). -> how many; or -1
// when a loop over every cell is cheaper (r >= 1, the whole near side; or a quarter of the cells or more).
export function cellsNear(B, Rm, r, list, sorted = true) {
  if (!(r < 1)) return -1;
  const th = Math.asin(r),
    vx = Rm[6],
    vy = Rm[7],
    vz = Rm[8],
    { centre: c, radius, start, cells } = B;
  let k = 0;
  for (let b = 0; b < B.n; b++) {
    const a = th + radius[b];
    if (a < Math.PI && c[3 * b] * vx + c[3 * b + 1] * vy + c[3 * b + 2] * vz < Math.cos(a))
      continue;
    if (k + start[b + 1] - start[b] > B.N / 4) return -1;
    for (let q = start[b]; q < start[b + 1]; q++) list[k++] = cells[q];
  }
  if (sorted) list.subarray(0, k).sort();
  return k;
}

// The image size a cell draws at, an index into px (the sizes' px, smallest first: 16 or level 8's 8, 64, 128, 256; the
// switch points): the smallest at least the cell's size on screen (cellPx, device px: the width of the square its image
// spans, corner to corner of its hexagon, at the centre of the disc, where it is widest), so that no image is drawn
// magnified; but only a tier whose store holds the cells in view (with room to spare): a smaller one would evict tiles
// in view and remake them forever (the cap fallback: then a smaller size, magnified).
export function tierFor(cellPx, inView, caps, px) {
  let t = 0;
  while (t < px.length - 1 && cellPx > px[t]) t++;
  while (t > 0 && inView > 0.8 * caps[t]) t--;
  return t;
}

const _SQRT3 = Math.sqrt(3);
export function tileZ(V, p, psi, z0, own = false) {
  // A typical sample: the seed's z0 (N(0, I)) with its part along the 3 directions replaced by the noise point at
  // length sqrt 3, a typical length for 3 of z's dimensions. (All of z's length 8 in 3 directions is 8 sigma out.)
  // own: at the length z0 itself has along the 3 directions, so the tile stays an exact N(0, I) sample.
  let s0 = 0,
    s1 = 0,
    s2 = 0;
  for (let t = 0; t < 64; t++) {
    const zt = z0[t];
    s0 += V[t] * zt;
    s1 += V[64 + t] * zt;
    s2 += V[128 + t] * zt;
  }
  const L = own ? Math.sqrt(s0 * s0 + s1 * s1 + s2 * s2) : _SQRT3,
    d0 = L * p[0] - s0,
    d1 = L * p[1] - s1,
    d2 = L * p[2] - s2;
  const z = new Float32Array(64);
  for (let t = 0; t < 64; t++)
    z[t] = psi * (z0[t] + d0 * V[t] + d1 * V[64 + t] + d2 * V[128 + t]);
  return z;
}

// Each cell's neighbours (the other ends of its edges), 6 per cell, -1 padding at the 12 pentagons.
export function neighbours(g) {
  const nb = new Int32Array(6 * g.n).fill(-1),
    add = (a, b) => {
      for (let k = 0; k < 6; k++) {
        const v = nb[6 * a + k];
        if (v === b) return;
        if (v < 0) {
          nb[6 * a + k] = b;
          return;
        }
      }
    };
  for (let f = 0; f < g.faces.length; f += 3) {
    const [a, b, c] = [g.faces[f], g.faces[f + 1], g.faces[f + 2]];
    add(a, b);
    add(b, a);
    add(b, c);
    add(c, b);
    add(c, a);
    add(a, c);
  }
  return nb;
}

// Close in, the cells in view reshape into a rectangular grid (gridTargets gives each its place; the shader moves it).
// Locally the cells form a hex lattice: each gets lattice coordinates (a, b) by walking out from cells already labelled
// (st.lab keeps them from frame to frame, so the grid holds still while the view pans), along steps e1 (the lattice
// direction nearest the screen's x, picked once) and e2 (e1 turned 60 degrees). A hex lattice's rows are offset by
// half a cell from row to row; shifting even rows a quarter cell one way and odd rows the other lines the columns up.
// view: cell ids; pos: Map id -> [x, y] on screen (y up); anchor: the cell at the view's centre (used to seed labels);
// bounds (optional [rx, ry]): half-extents inside the culling margin for a C1-smooth quartic biweight window (1 - t^2)^2
// so neither boundary-cell culling nor discrete centre-cell switches can jolt the lattice spacing or origin while panning.
// Returns Map id -> { B, slide, T, w }: B [x, y], the cell's place in the lattice; slide, its row's shift along the rows
// (+1 or -1, 0 for a cell not labelled); T, B after that shift (the shader applies the slide itself; T is for the tests);
// w 0: it stays a hexagon, as two cells claiming one place near a pentagon do, else 1.
// st.e1 is the lattice step on screen, for the shader.
const SQ3 = Math.sqrt(3) / 2;
export function gridTargets(view, pos, nb, st, anchor, bounds = null) {
  const inView = new Set(view);
  st.lab ??= new Map();
  for (const c of [...st.lab.keys()]) if (!inView.has(c)) st.lab.delete(c);
  const P = pos.get(anchor);
  if (!st.lab.size || !st.e1) {
    st.lab.clear();
    st.lab.set(anchor, [0, 0]);
    let best = -2;
    for (let k = 0; k < 6; k++) {
      const v = nb[6 * anchor + k];
      if (v < 0 || !pos.has(v)) continue;
      const d = [pos.get(v)[0] - P[0], pos.get(v)[1] - P[1]],
        c = d[0] / Math.hypot(...d);
      if (c > best) {
        best = c;
        st.e1 = d;
      }
    }
  }
  const e1 = st.e1,
    e2 = [0.5 * e1[0] - SQ3 * e1[1], SQ3 * e1[0] + 0.5 * e1[1]];
  const steps = [
    [1, 0, e1],
    [0, 1, e2],
    [-1, 1, [e2[0] - e1[0], e2[1] - e1[1]]],
    [-1, 0, [-e1[0], -e1[1]]],
    [0, -1, [-e2[0], -e2[1]]],
    [1, -1, [e1[0] - e2[0], e1[1] - e2[1]]],
  ];
  const queue = view.filter((c) => st.lab.has(c));
  for (let qi = 0; qi < queue.length; qi++) {
    const u = queue[qi],
      lu = st.lab.get(u),
      pu = pos.get(u);
    for (let k = 0; k < 6; k++) {
      const v = nb[6 * u + k];
      if (v < 0 || !inView.has(v) || st.lab.has(v)) continue;
      const d = [pos.get(v)[0] - pu[0], pos.get(v)[1] - pu[1]];
      let bs = -Infinity,
        s = steps[0];
      for (const t of steps) {
        const q = d[0] * t[2][0] + d[1] * t[2][1];
        if (q > bs) {
          bs = q;
          s = t;
        }
      }
      st.lab.set(v, [lu[0] + s[0], lu[1] + s[1]]);
      queue.push(v);
    }
  }
  // Detect lattice collisions (near the 12 pentagons) first so colliding cells never pull e1 or the grid origin.
  const claim = new Map();
  for (const c of view) {
    const l = st.lab.get(c);
    if (!l) continue;
    const key = `${l[0]},${l[1]}`;
    claim.set(key, (claim.get(key) || 0) + 1);
  }
  const rx = bounds ? bounds[0] : 0,
    ry = bounds ? bounds[1] : 0;
  const wtOf = (p) => {
    if (!bounds) return 1;
    const tx = p[0] / rx,
      ty = p[1] / ry;
    if (tx * tx >= 1 || ty * ty >= 1) return 0;
    const fx = 1 - tx * tx,
      fy = 1 - ty * ty;
    return fx * fx * fy * fy;
  };
  // The lattice step as it is on screen now, smoothly weighted over interior labelled neighbour pairs so cells entering
  // or leaving the culling margin enter with weight 0 and never jolt L or roll angle.
  let sx = 0,
    sy = 0,
    sw = 0,
    usx = 0,
    usy = 0,
    un = 0;
  for (const c of view) {
    const l = st.lab.get(c);
    if (!l || claim.get(`${l[0]},${l[1]}`) > 1) continue;
    const pc = pos.get(c),
      wc = wtOf(pc);
    for (let k = 0; k < 6; k++) {
      const v = nb[6 * c + k],
        lv = v >= 0 && st.lab.get(v);
      if (lv && lv[0] === l[0] + 1 && lv[1] === l[1] && claim.get(`${lv[0]},${lv[1]}`) === 1) {
        const pv = pos.get(v),
          dx = pv[0] - pc[0],
          dy = pv[1] - pc[1];
        usx += dx;
        usy += dy;
        un++;
        if (wc > 0) {
          const we = Math.min(wc, wtOf(pv));
          if (we > 0) {
            sx += we * dx;
            sy += we * dy;
            sw += we;
          }
        }
      }
    }
  }
  if (sw > 1e-6) st.e1 = [sx / sw, sy / sw];
  else if (un) st.e1 = [usx / un, usy / un];
  const L = Math.hypot(...st.e1),
    u = [st.e1[0] / L, st.e1[1] / L],
    w = [-u[1], u[0]];
  // Smooth weighted least-squares origin O for lattice (0, 0): eliminates the discrete 10-30 px screen jump that
  // anchoring to a single Voronoi centre cell produces on the curved geodesic tiling whenever centreCell switches.
  let ox = 0,
    oy = 0,
    ow = 0,
    uox = 0,
    uoy = 0,
    uon = 0;
  for (const c of view) {
    const l = st.lab.get(c);
    if (!l || claim.get(`${l[0]},${l[1]}`) > 1) continue;
    const pc = pos.get(c),
      gx = L * (l[0] + 0.5 * l[1]),
      gy = L * SQ3 * l[1],
      rx0 = pc[0] - (gx * u[0] + gy * w[0]),
      ry0 = pc[1] - (gx * u[1] + gy * w[1]);
    uox += rx0;
    uoy += ry0;
    uon++;
    const wc = wtOf(pc);
    if (wc > 0) {
      ox += wc * rx0;
      oy += wc * ry0;
      ow += wc;
    }
  }
  if (ow > 1e-6) {
    ox /= ow;
    oy /= ow;
  } else if (uon) {
    ox = uox / uon;
    oy = uoy / uon;
  } else {
    const la = st.lab.get(anchor) || [0, 0],
      gx = L * (la[0] + 0.5 * la[1]),
      gy = L * SQ3 * la[1];
    ox = P[0] - (gx * u[0] + gy * w[0]);
    oy = P[1] - (gx * u[1] + gy * w[1]);
  }
  const sh = (b) => (((b % 2) + 2) % 2 ? -0.25 : 0.25),
    out = new Map();
  for (const c of view) {
    const l = st.lab.get(c);
    if (!l) {
      out.set(c, { T: pos.get(c), B: pos.get(c), slide: 0, w: 0 });
      continue;
    }
    const s = sh(l[1]),
      x = L * (l[0] + 0.5 * l[1]),
      y = L * SQ3 * l[1];
    // B: the cell's place in the lattice (a brick wall once reshaped); T: after its row slides s cells along the rows
    const B = [ox + x * u[0] + y * w[0], oy + x * u[1] + y * w[1]];
    // every cell reshapes fully, however far its place has drifted from it (towards the screen's edges the real tiling
    // drifts up to about a cell from the ideal lattice): a partly reshaped cell would break its seams
    const T = [B[0] + s * L * u[0], B[1] + s * L * u[1]];
    out.set(c, { T, B, slide: s / 0.25, w: claim.get(`${l[0]},${l[1]}`) > 1 ? 0 : 1 });
  }
  return out;
}
