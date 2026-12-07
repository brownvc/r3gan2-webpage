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

// Symmetric eigendecomposition (cyclic Jacobi with threshold skipping) of an n x n matrix A (row-major, overwritten):
// eigenvalues on its diagonal, eigenvectors in the columns of the returned matrix.
function jacobi(A, n) {
  const Q = new Float64Array(n * n);
  for (let i = 0; i < n; i++) Q[i * n + i] = 1;
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) {
      const in_ = i * n;
      for (let j = i + 1; j < n; j++) {
        const v = A[in_ + j];
        off += v * v;
      }
    }
    if (off < 1e-20) break;
    const thresh = sweep < 3 ? (0.2 * Math.sqrt(off)) / (n * n) : 0;
    for (let p = 0; p < n - 1; p++) {
      const pn = p * n;
      for (let q = p + 1; q < n; q++) {
        const apq = A[pn + q];
        if (Math.abs(apq) <= thresh || Math.abs(apq) < 1e-15) continue;
        const app = A[pn + p],
          aqq = A[q * n + q];
        const th = (aqq - app) / (2 * apq),
          t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1),
          s = t * c,
          tau = s / (1 + c);
        A[pn + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[pn + q] = A[q * n + p] = 0;
        for (let k = 0; k < p; k++) {
          const kn = k * n,
            akp = A[kn + p],
            akq = A[kn + q];
          const np = akp - s * (akq + tau * akp),
            nq = akq + s * (akp - tau * akq);
          A[kn + p] = A[pn + k] = np;
          A[kn + q] = A[q * n + k] = nq;
        }
        for (let k = p + 1; k < q; k++) {
          const kn = k * n,
            apk = A[pn + k],
            akq = A[kn + q];
          const np = apk - s * (akq + tau * apk),
            nq = akq + s * (apk - tau * akq);
          A[pn + k] = A[kn + p] = np;
          A[kn + q] = A[q * n + k] = nq;
        }
        for (let k = q + 1; k < n; k++) {
          const apk = A[pn + k],
            aqk = A[q * n + k];
          const np = apk - s * (aqk + tau * apk),
            nq = aqk + s * (apk - tau * aqk);
          A[pn + k] = A[k * n + p] = np;
          A[q * n + k] = A[k * n + q] = nq;
        }
        for (let k = 0; k < n; k++) {
          const kn = k * n,
            qkp = Q[kn + p],
            qkq = Q[kn + q];
          Q[kn + p] = qkp - s * (qkq + tau * qkp);
          Q[kn + q] = qkq + s * (qkp - tau * qkq);
        }
      }
    }
  }
  return Q;
}

// Reusable scratch buffers for Block Lanczos inside directions() (single-threaded JS).
const _DIR_Z = 64,
  _DIR_MAX_M = 20,
  _dirQ = new Float64Array(_DIR_MAX_M * _DIR_Z),
  _dirMQ = new Float64Array(_DIR_MAX_M * _DIR_Z);

// The three strongest noise directions of a class mix, as 3 rows of 64 (Float32Array(192)), and the share of the
// output's variation they carry. The mix's metric is M = sum_k w_k U_k diag(lambda_k) U_k^T = B^T B over the stored
// top-8 factors: for 1-2 classes (r <= 16) we diagonalise the tiny r x r Gram matrix B B^T directly; for larger blends
// (high border blend) we run Block Lanczos (block size 4, up to 20 Krylov vectors, 20-30x faster than 64x64 Jacobi).
// They are then turned by the orthogonal map that brings them closest to the reference basis R0 (orthogonal Procrustes).
export function directions(mix, axes, R0) {
  const Z = _DIR_Z,
    keys = Object.keys(mix),
    nc = keys.length;
  if (!nc) return { V: Float32Array.from(R0), share: 0 };
  const r = nc * 8,
    B = new Float64Array(r * Z),
    U = axes.U,
    lam = axes.lambda;
  let tr = 0,
    row = 0;
  for (let ci = 0; ci < nc; ci++) {
    const k = +keys[ci],
      w = mix[keys[ci]];
    tr += w * axes.trace[k];
    for (let j = 0; j < 8; j++) {
      const s = Math.sqrt(Math.max(0, w * lam[k * 8 + j])),
        o = (k * 8 + j) * Z,
        bo = row++ * Z;
      for (let t = 0; t < Z; t++) B[bo + t] = U[o + t] * s;
    }
  }
  const V = new Float64Array(3 * Z);
  let ev;
  if (r <= 16) {
    // Tiny Gram matrix B B^T (8x8 or 16x16)
    const G = new Float64Array(r * r);
    for (let i = 0; i < r; i++) {
      const io = i * Z;
      for (let j = i; j < r; j++) {
        const jo = j * Z;
        let d = 0;
        for (let t = 0; t < Z; t++) d += B[io + t] * B[jo + t];
        G[i * r + j] = G[j * r + i] = d;
      }
    }
    const Q = jacobi(G, r);
    ev = Array.from({ length: r }, (_, i) => [G[i * r + i], i])
      .sort((a, b) => b[0] - a[0])
      .slice(0, 3);
    for (let a = 0; a < Math.min(3, ev.length); a++) {
      const [l, idx] = ev[a],
        f = 1 / Math.sqrt(Math.max(l, 1e-30)),
        vo = a * Z;
      for (let j = 0; j < r; j++) {
        const q = Q[j * r + idx] * f,
          bo = j * Z;
        for (let t = 0; t < Z; t++) V[vo + t] += q * B[bo + t];
      }
    }
  } else {
    // Block Lanczos on M = B^T B (64x64) with block size 4, up to 20 orthonormal Krylov vectors
    const tmp = new Float64Array(r);
    const matvec = (src, sOff, dst, dOff) => {
      for (let j = 0; j < r; j++) {
        const bo = j * Z;
        let d = 0;
        for (let t = 0; t < Z; t++) d += B[bo + t] * src[sOff + t];
        tmp[j] = d;
      }
      dst.fill(0, dOff, dOff + Z);
      for (let j = 0; j < r; j++) {
        const tj = tmp[j];
        if (!tj) continue;
        const bo = j * Z;
        for (let t = 0; t < Z; t++) dst[dOff + t] += tj * B[bo + t];
      }
    };
    let m = 0;
    const addVec = (vec, vOff) => {
      const mo = m * Z;
      for (let t = 0; t < Z; t++) _dirQ[mo + t] = vec[vOff + t];
      for (let pass = 0; pass < 2; pass++)
        for (let prev = 0; prev < m; prev++) {
          const po = prev * Z;
          let d = 0;
          for (let t = 0; t < Z; t++) d += _dirQ[po + t] * _dirQ[mo + t];
          for (let t = 0; t < Z; t++) _dirQ[mo + t] -= d * _dirQ[po + t];
        }
      let n2 = 0;
      for (let t = 0; t < Z; t++) n2 += _dirQ[mo + t] * _dirQ[mo + t];
      if (n2 > 1e-20) {
        const inv = 1 / Math.sqrt(n2);
        for (let t = 0; t < Z; t++) _dirQ[mo + t] *= inv;
        m++;
        return true;
      }
      return false;
    };
    // Seed up to 4 linearly independent starting vectors from the largest-norm rows of B
    const norms = new Float64Array(r),
      order = new Int32Array(r);
    for (let j = 0; j < r; j++) {
      const bo = j * Z;
      let s = 0;
      for (let t = 0; t < Z; t++) s += B[bo + t] * B[bo + t];
      norms[j] = s;
      order[j] = j;
    }
    order.sort((a, b) => norms[b] - norms[a]);
    for (let idx = 0; idx < r && m < 4; idx++) {
      const j = order[idx];
      if (!(norms[j] > 0)) break;
      addVec(B, j * Z);
    }
    let cursor = 0;
    while (cursor < m && m < _DIR_MAX_M) {
      const end = m;
      for (let j = cursor; j < end; j++) matvec(_dirQ, j * Z, _dirMQ, j * Z);
      for (let j = cursor; j < end && m < _DIR_MAX_M; j++) addVec(_dirMQ, j * Z);
      cursor = end;
    }
    for (let j = cursor; j < m; j++) matvec(_dirQ, j * Z, _dirMQ, j * Z);
    if (!m) return { V: Float32Array.from(R0), share: 0 };
    const H = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      const io = i * Z;
      for (let j = i; j < m; j++) {
        const jo = j * Z;
        let d = 0;
        for (let t = 0; t < Z; t++) d += _dirQ[io + t] * _dirMQ[jo + t];
        H[i * m + j] = H[j * m + i] = d;
      }
    }
    const Qh = jacobi(H, m);
    ev = Array.from({ length: m }, (_, i) => [H[i * m + i], i])
      .sort((a, b) => b[0] - a[0])
      .slice(0, 3);
    for (let a = 0; a < Math.min(3, ev.length); a++) {
      const idx = ev[a][1],
        vo = a * Z;
      for (let j = 0; j < m; j++) {
        const q = Qh[j * m + idx],
          qo = j * Z;
        for (let t = 0; t < Z; t++) V[vo + t] += q * _dirQ[qo + t];
      }
    }
  }
  // Orthogonal Procrustes: Q3 = argmin |Q3 V - R0| over orthogonal maps; with C = R0 V^T = X S Y^T, Q3 = X Y^T.
  const C = new Float64Array(9);
  for (let a = 0; a < 3; a++)
    for (let b = 0; b < 3; b++) {
      let d = 0;
      for (let t = 0; t < Z; t++) d += R0[a * Z + t] * V[b * Z + t];
      C[a * 3 + b] = d;
    }
  const CtC = new Float64Array(9);
  for (let a = 0; a < 3; a++)
    for (let b = 0; b < 3; b++)
      for (let k = 0; k < 3; k++) CtC[a * 3 + b] += C[k * 3 + a] * C[k * 3 + b];
  const Y = jacobi(CtC, 3),
    X = new Float64Array(9);
  for (let j = 0; j < 3; j++) {
    // X's column j = C y_j / s_j (an orthonormal completion if s_j is ~0)
    const s = Math.sqrt(Math.max(CtC[j * 3 + j], 0));
    for (let a = 0; a < 3; a++) {
      let d = 0;
      for (let k = 0; k < 3; k++) d += C[a * 3 + k] * Y[k * 3 + j];
      X[a * 3 + j] = s > 1e-9 ? d / s : 0;
    }
  }
  const good = [];
  for (let j = 0; j < 3; j++) if (Math.hypot(X[j], X[3 + j], X[6 + j]) >= 0.5) good.push(j);
  if (good.length === 0) {
    X.fill(0);
    X[0] = X[4] = X[8] = 1;
  } else {
    if (good.length === 1) {
      const g0 = good[0],
        g1 = (g0 + 1) % 3,
        u = [X[g0], X[3 + g0], X[6 + g0]];
      const ax =
        Math.abs(u[0]) <= Math.abs(u[1]) && Math.abs(u[0]) <= Math.abs(u[2])
          ? [1, 0, 0]
          : Math.abs(u[1]) <= Math.abs(u[2])
            ? [0, 1, 0]
            : [0, 0, 1];
      const d = ax[0] * u[0] + ax[1] * u[1] + ax[2] * u[2],
        v = [ax[0] - d * u[0], ax[1] - d * u[1], ax[2] - d * u[2]],
        vn = Math.hypot(...v) || 1;
      X[g1] = v[0] / vn;
      X[3 + g1] = v[1] / vn;
      X[6 + g1] = v[2] / vn;
      good.push(g1);
    }
    if (good.length === 2) {
      const j = [0, 1, 2].find((x) => !good.includes(x)),
        o1 = (j + 1) % 3,
        o2 = (j + 2) % 3;
      X[j] = X[3 + o1] * X[6 + o2] - X[6 + o1] * X[3 + o2];
      X[3 + j] = X[6 + o1] * X[o2] - X[o1] * X[6 + o2];
      X[6 + j] = X[o1] * X[3 + o2] - X[3 + o1] * X[o2];
    }
  }
  const Q3 = new Float64Array(9);
  for (let a = 0; a < 3; a++)
    for (let b = 0; b < 3; b++)
      Q3[a * 3 + b] =
        X[a * 3] * Y[b * 3] + X[a * 3 + 1] * Y[b * 3 + 1] + X[a * 3 + 2] * Y[b * 3 + 2];
  const out = new Float32Array(3 * Z);
  for (let a = 0; a < 3; a++)
    for (let t = 0; t < Z; t++)
      out[a * Z + t] = Q3[a * 3] * V[t] + Q3[a * 3 + 1] * V[Z + t] + Q3[a * 3 + 2] * V[2 * Z + t];
  return { V: out, share: ev.length >= 3 && tr > 0 ? (ev[0][0] + ev[1][0] + ev[2][0]) / tr : 0 };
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

export function tileZ(V, p, psi, z0, own = false) {
  // A typical sample: the seed's z0 (N(0, I)) with its part along the 3 directions replaced by the noise point at
  // length sqrt 3, a typical length for 3 of z's dimensions. (All of z's length 8 in 3 directions is 8 sigma out.)
  // own: at the length z0 itself has along the 3 directions, so the tile stays an exact N(0, I) sample.
  const s = [0, 1, 2].map((a) => {
    let x = 0;
    for (let t = 0; t < 64; t++) x += V[a * 64 + t] * z0[t];
    return x;
  });
  const L = own ? Math.hypot(...s) : Math.sqrt(3),
    d = s.map((x, a) => L * p[a] - x);
  const z = new Float32Array(64);
  for (let t = 0; t < 64; t++)
    z[t] = psi * (z0[t] + d[0] * V[t] + d[1] * V[64 + t] + d[2] * V[128 + t]);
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
