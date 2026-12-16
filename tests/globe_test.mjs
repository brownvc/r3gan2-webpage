// Tests for globe.js (the class globe: tiling, class field, noise directions). Run: node tests/globe_test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  geodesic,
  cellAt,
  classMix,
  cellMix,
  blendMix,
  blendZ,
  directions,
  tileZ,
  noiseField,
  noisePoint,
  tierFor,
  neighbours,
  gridTargets,
  anchorWeights,
  nearestSpacing,
  cellBuckets,
  cellsNear,
} from '../src/globe.js';

const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const norm = (a) => Math.sqrt(dot(a, a));
const unit = (a) => {
  const n = norm(a);
  return a.map((x) => x / n);
};
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const triArea = (a, b, c) =>
  2 * Math.atan2(Math.abs(dot(a, cross(b, c))), 1 + dot(a, b) + dot(b, c) + dot(c, a));
const vec = (arr, i) => [arr[3 * i], arr[3 * i + 1], arr[3 * i + 2]];
const row = (V, a) => Array.from(V.subarray(a * 64, a * 64 + 64));

// Synthetic noise directions for C classes: class c's 8 directions are e_{c..c+7} (mod 64), strengths 8..1.
function synthAxes(C) {
  const trace = new Float32Array(C).fill(40),
    lambda = new Float32Array(C * 8),
    U = new Float32Array(C * 8 * 64);
  for (let c = 0; c < C; c++)
    for (let j = 0; j < 8; j++) {
      lambda[c * 8 + j] = 8 - j;
      U[(c * 8 + j) * 64 + ((c + j) % 64)] = 1;
    }
  return { trace, lambda, U };
}
const E3 = new Float32Array(192);
E3[0] = 1;
E3[65] = 1;
E3[130] = 1; // reference basis e1, e2, e3

const g = geodesic(7);
// A perfect hex lattice in the plane, cells (i, j) for |i|, |j| <= 8, rows tilted by 10 degrees, spacing 50 px.
function hexLattice() {
  const L = 50,
    th = (10 * Math.PI) / 180,
    e1 = [L * Math.cos(th), L * Math.sin(th)],
    e2 = [L * Math.cos(th + Math.PI / 3), L * Math.sin(th + Math.PI / 3)];
  const id = (i, j) => (Math.abs(i) <= 8 && Math.abs(j) <= 8 ? (i + 8) * 17 + (j + 8) : -1),
    pos = new Map(),
    nb = new Int32Array(17 * 17 * 6).fill(-1);
  for (let i = -8; i <= 8; i++)
    for (let j = -8; j <= 8; j++) {
      pos.set(id(i, j), [i * e1[0] + j * e2[0], i * e1[1] + j * e2[1]]);
      [
        [1, 0],
        [0, 1],
        [-1, 1],
        [-1, 0],
        [0, -1],
        [1, -1],
      ].forEach(([a, b], k) => {
        nb[id(i, j) * 6 + k] = id(i + a, j + b);
      });
    }
  return { L, th, id, pos, nb, view: [...pos.keys()] };
}
const tests = {
  tiling() {
    assert.equal(g.n, 163842);
    let five = 0,
      six = 0,
      amin = Infinity,
      amax = 0;
    for (let i = 0; i < g.n; i++) {
      const k = g.cellStart[i + 1] - g.cellStart[i];
      if (k === 5) five++;
      else if (k === 6) six++;
      const c = vec(g.centres, i);
      let A = 0;
      for (let j = 0; j < k; j++)
        A += triArea(
          c,
          vec(g.corners, g.cellStart[i] + j),
          vec(g.corners, g.cellStart[i] + ((j + 1) % k)),
        );
      amin = Math.min(amin, A);
      amax = Math.max(amax, A);
    }
    assert.equal(five, 12);
    assert.equal(six, g.n - 12);
    assert.ok(amax / amin <= 1.4, `area ratio ${amax / amin}`);
  },
  cornersCounterClockwise() {
    // seen from outside: (corner j - centre) x (corner j+1 - centre) points outwards
    for (let i = 0; i < g.n; i += 997) {
      const c = vec(g.centres, i),
        k = g.cellStart[i + 1] - g.cellStart[i];
      for (let j = 0; j < k; j++) {
        const a = vec(g.corners, g.cellStart[i] + j).map((x, t) => x - c[t]),
          b = vec(g.corners, g.cellStart[i] + ((j + 1) % k)).map((x, t) => x - c[t]);
        assert.ok(dot(cross(a, b), c) > 0, `cell ${i} corner ${j}`);
      }
    }
  },
  cellAt() {
    for (let i = 0; i < g.n; i += 163) assert.equal(cellAt(g, vec(g.centres, i)), i);
  },
  classMix() {
    const pts = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0]); // four classes
    const deep = classMix(pts, unit([1, 0.01, 0.02]), 0.1, new Set());
    assert.deepEqual(Object.keys(deep), ['0']);
    assert.equal(deep[0], 1);
    const mid = classMix(pts, unit([1, 1, 0]), 0.1, new Set());
    assert.deepEqual(Object.keys(mid).sort(), ['0', '1']);
    assert.ok(Math.abs(mid[0] - 0.5) < 0.05 && Math.abs(mid[1] - 0.5) < 0.05, JSON.stringify(mid));
    const blocked = classMix(pts, unit([1, 0.01, 0.02]), 0.1, new Set([0]));
    assert.ok(!('0' in blocked), JSON.stringify(blocked));
    const hard = classMix(pts, unit([1, 1, 0.001]), 0, new Set());
    assert.equal(Object.keys(hard).length, 1);
  },
  classMixLikeTheMap() {
    // the map's border: weight exp(-(d^2 - dmin^2) / T), T = 2 soft spacing^2, over every class
    const SP = Math.sqrt((4 * Math.PI) / 1000),
      soft = 0.1,
      T = 2 * soft * SP * SP;
    // class 0 at the point; class 1 at the angle where d^2 - dmin^2 = T, so its weight is e^-1 of class 0's
    const p = [0, 0, 1],
      a1 = Math.sqrt(T),
      pts = [0, 0, 1, Math.sin(a1), 0, Math.cos(a1)];
    const m = classMix(Float32Array.from(pts), p, soft, new Set());
    assert.ok(Math.abs(m[1] / m[0] - Math.exp(-1)) < 1e-4, JSON.stringify(m));
    // eight classes all at the same distance: all count (not only the nearest 6)
    const ring = [];
    for (let k = 0; k < 8; k++)
      ring.push(0.05 * Math.cos(k), 0.05 * Math.sin(k), Math.sqrt(1 - 0.0025));
    assert.equal(Object.keys(classMix(Float32Array.from(ring), p, soft, new Set())).length, 8);
  },
  classMixLocalSpacing() {
    // with each class's distance to its nearest neighbour, the border scales to it (the map's region size)
    const soft = 0.1,
      near = 0.02,
      T = 2 * soft * near * near,
      a1 = Math.sqrt(T);
    const pts = Float32Array.from([0, 0, 1, Math.sin(a1), 0, Math.cos(a1)]),
      spacing = Float32Array.from([near, near]);
    const m = classMix(pts, [0, 0, 1], soft, new Set(), spacing);
    assert.ok(Math.abs(m[1] / m[0] - Math.exp(-1)) < 1e-4, JSON.stringify(m));
    assert.deepEqual(
      Array.from(
        nearestSpacing(
          Float32Array.from([
            0,
            0,
            1,
            Math.sin(0.1),
            0,
            Math.cos(0.1),
            0,
            Math.sin(0.3),
            Math.cos(0.3),
          ]),
          new Set(),
        ),
        (x) => +x.toFixed(4),
      ),
      [0.1, 0.1, 0.3],
    );
  },
  classMixCloseClasses() {
    // two classes closer than single precision tells apart by a dot product still have a spacing, and a mix
    const a = 5e-4,
      pts = Float32Array.from([0, 0, 1, Math.sin(a), 0, Math.cos(a), 1, 0, 0]),
      sp = nearestSpacing(pts, new Set());
    assert.ok(
      Math.abs(sp[0] - a) < 1e-6 && Math.abs(sp[1] - a) < 1e-6,
      `spacing ${sp[0]}, ${sp[1]} for classes ${a} apart`,
    );
    const same = Float32Array.from([0, 0, 1, 0, 0, 1, 1, 0, 0]),
      m = classMix(same, [0, 0, 1], 0.1, new Set(), nearestSpacing(same, new Set()));
    assert.ok(
      Object.keys(m).length > 0 && Object.values(m).every((w) => Number.isFinite(w) && w > 0),
      `two classes at one point: ${JSON.stringify(m)}`,
    );
  },
  nearestSpacingFast() {
    // the trig-free loop gives the old function's numbers on the real layout with the page's hidden classes
    const ref = (points, blocked) => {
      // today's function, as it was
      const C = points.length / 3,
        out = new Float32Array(C).fill(Math.PI);
      for (let a = 0; a < C; a++)
        for (let b = a + 1; b < C; b++) {
          if (blocked.has(a) || blocked.has(b)) continue;
          const d =
            2 *
            Math.asin(
              Math.min(
                1,
                Math.hypot(
                  points[3 * a] - points[3 * b],
                  points[3 * a + 1] - points[3 * b + 1],
                  points[3 * a + 2] - points[3 * b + 2],
                ) / 2,
              ),
            );
          if (d < out[a]) out[a] = d;
          if (d < out[b]) out[b] = d;
        }
      return out;
    };
    const names = JSON.parse(readFileSync(new URL('../data/classes.json', import.meta.url))),
      points = Float32Array.from(
        JSON.parse(
          readFileSync(new URL('../data/imagenet_s_classlayout.json', import.meta.url)),
        ).points.flat(),
      );
    const blocked = new Set(
      [
        'bikini',
        'brassiere',
        'maillot',
        'maillot tank suit',
        'miniskirt',
        'swimming trunks',
        'diaper',
      ]
        .map((n) => names.indexOf(n))
        .filter((k) => k >= 0),
    );
    assert.ok(blocked.size > 0);
    const got = nearestSpacing(points, blocked),
      want = ref(points, blocked);
    let worst = 0;
    for (let c = 0; c < want.length; c++) worst = Math.max(worst, Math.abs(got[c] - want[c]));
    assert.ok(worst < 1e-6, `largest per-class difference ${worst}`);
    assert.equal(nearestSpacing(new Float32Array(0), new Set()).length, 0);
    assert.deepEqual(Array.from(nearestSpacing(Float32Array.from([0, 0, 1]), new Set())), [
      Math.fround(Math.PI),
    ]);
    assert.deepEqual(
      Array.from(nearestSpacing(Float32Array.from([0, 0, 1, 1, 0, 0]), new Set([1]))),
      [Math.fround(Math.PI), Math.fround(Math.PI)],
    );
    console.log('largest per-class difference', worst);
  },
  everyCellHasAClass() {
    // on the real layouts, at every level and Morphing stop: a mix is never empty, and its noise directions exist
    const check = (code, level, span, anc) => {
      const gl = geodesic(level, level - Math.log2(span)),
        mixOf = (a) =>
          (anc[a] ??= classMix(code.points, vec(gl.centres, a), 0.1, code.blocked, code.spacing));
      let empty = 0,
        bad = 0,
        first = -1;
      for (let i = 0; i < gl.n; i++) {
        const mix = cellMix(gl, i, mixOf),
          ks = Object.keys(mix);
        if (!ks.length) {
          empty++;
          if (first < 0) first = i;
          continue;
        }
        if (!ks.every((c) => Number.isFinite(mix[c]) && mix[c] > 0)) bad++;
        const key = ks.join();
        if (!code.seen.has(key)) {
          code.seen.add(key);
          assert.ok(
            directions(mix, code.axes, code.R0).V.every(Number.isFinite),
            `directions at cell ${i}`,
          );
        } // once per set of classes
      }
      assert.ok(
        !empty && !bad,
        `model ${code.name}, level ${level}, Morphing ${span}: ${empty} of ${gl.n} cells have no class (the first: cell ${first}), ${bad} a weight that is not a positive number`,
      );
    };
    for (const name of ['s', 'l']) {
      const lay = JSON.parse(
          readFileSync(new URL(`../data/imagenet_${name}_classlayout.json`, import.meta.url)),
        ),
        points = Float32Array.from(lay.points.flat());
      const rec = new Float32Array(
          readFileSync(new URL(`../data/imagenet_${name}_noiseaxes.bin`, import.meta.url)).buffer,
        ),
        axes = {
          trace: new Float32Array(1000),
          lambda: new Float32Array(8000),
          U: new Float32Array(512000),
        };
      for (let c = 0; c < 1000; c++) {
        axes.trace[c] = rec[c * 521];
        axes.lambda.set(rec.subarray(c * 521 + 1, c * 521 + 9), c * 8);
        axes.U.set(rec.subarray(c * 521 + 9, c * 521 + 521), c * 512);
      }
      const R0 = Float32Array.from(
        JSON.parse(
          readFileSync(new URL(`../data/imagenet_${name}_noiseaxes.json`, import.meta.url)),
        ).R0.flat(),
      );
      const code = {
        name,
        points,
        blocked: new Set(),
        spacing: nearestSpacing(points, new Set()),
        axes,
        R0,
        seen: new Set(),
      };
      // a coarser level's vertices are the first of every finer one, so one table of anchor mixes serves every level and stop
      const anc = [];
      if (name === 's') {
        for (const level of [5, 6, 7])
          for (const span of [1, 2, 4, 8])
            if (span <= 2 ** Math.min(3, level - 4)) check(code, level, span, anc);
        check(code, 8, 8, anc);
      } else check(code, 7, 1, anc); // Morphing 1 at level 7 has every anchor the other stops and levels use
    }
  },
  anchors() {
    // every cell blends the 3 corners (cells every 4th along the tiling) of the coarse triangle it lies in
    const ga = geodesic(7, 5),
      na = 10 * 4 ** 5 + 2;
    for (let i = 0; i < ga.n; i += 37) {
      const w = anchorWeights(ga, i),
        c = vec(ga.centres, i);
      assert.ok(
        w.length === 3 && w.every(([a, x]) => a < na && x >= -1e-9),
        `cell ${i}: ${JSON.stringify(w)}`,
      );
      assert.ok(Math.abs(w.reduce((s, [, x]) => s + x, 0) - 1) < 1e-6, `cell ${i}: weights sum`);
      const r = [0, 1, 2].map((t) => w.reduce((s, [a, x]) => s + x * ga.centres[3 * a + t], 0));
      assert.ok(
        Math.acos(Math.min(1, dot(unit(r), c))) < 1e-3,
        `cell ${i}: the anchors do not surround it`,
      );
      if (i < na)
        assert.ok(
          w.some(([a, x]) => a === i && Math.abs(x - 1) < 1e-6),
          `anchor ${i} is not its own`,
        );
    }
  },
  anchorsAtAPoint() {
    // a point between cells blends the same anchors, smoothly: at an anchor it is that anchor alone
    const ga = geodesic(7, 5),
      i = 90000,
      w0 = anchorWeights(ga, i),
      [a] = w0[0];
    const at = anchorWeights(ga, i, vec(ga.centres, a));
    assert.ok(
      at.some(([k, x]) => k === a && Math.abs(x - 1) < 1e-6),
      `at an anchor: ${JSON.stringify(at)}`,
    );
    const c = vec(ga.centres, i),
      A = vec(ga.centres, a),
      mid = unit([0, 1, 2].map((t) => c[t] + 0.5 * (A[t] - c[t]))),
      wm = anchorWeights(ga, i, mid);
    assert.ok(
      Math.abs(wm.reduce((s, [, x]) => s + x, 0) - 1) < 1e-6 && wm[0][1] > w0[0][1] && wm[0][1] < 1,
      `halfway to an anchor its weight lies between: ${w0[0][1]} < ${wm[0][1]} < 1`,
    );
    // smooth across coarse triangle boundaries in every direction (including span = 1 and span = 2)
    for (const [lvl, alvl] of [
      [5, 5],
      [5, 4],
      [5, 3],
    ]) {
      const gm = geodesic(lvl, alvl),
        nb = neighbours(gm);
      for (let u = 0; u < gm.n; u += 41) {
        const cu = vec(gm.centres, u);
        for (let t = 0; t < 6; t++) {
          const j = nb[6 * u + t];
          if (j < 0) continue;
          const cj = vec(gm.centres, j),
            pt = unit([0, 1, 2].map((k) => 0.7 * cu[k] + 0.3 * cj[k])),
            ww = anchorWeights(gm, u, pt, nb),
            r = unit([0, 1, 2].map((k) => ww.reduce((s, [aa, x]) => s + x * gm.centres[3 * aa + k], 0)));
          assert.ok(
            Math.acos(Math.min(1, dot(r, pt))) < 1e-4,
            `lvl ${lvl}/${alvl} cell ${u} -> ${j}: anchorWeights jumped`,
          );
        }
      }
    }
  },
  anchorLevels() {
    // Morphing's stops (map.html): anchors every 1, 2 or 8 cells are the tiling 0, 1 or 3 levels coarser
    for (const [L, every] of [
      [7, 1],
      [6, 2],
      [4, 8],
    ]) {
      const ga = geodesic(7, L),
        na = 10 * 4 ** L + 2;
      for (let i = 0; i < ga.n; i += 4099) {
        const w = anchorWeights(ga, i);
        assert.ok(
          w.every(([a]) => a < na) && Math.abs(w.reduce((s, [, x]) => s + x, 0) - 1) < 1e-6,
          `level ${L}, cell ${i}: ${JSON.stringify(w)}`,
        );
        if (every === 1)
          assert.ok(
            w.some(([a, x]) => a === i && Math.abs(x - 1) < 1e-6),
            `level 7: cell ${i} is not its own anchor`,
          );
      }
    }
  },
  directionsPure() {
    const { V, share } = directions({ 0: 1 }, synthAxes(4), E3);
    for (let a = 0; a < 3; a++) {
      const r = row(V, a);
      assert.ok(Math.hypot(r[0], r[1], r[2]) > 0.999, `row ${a} leaves e1..e3`);
      for (let b = 0; b < 3; b++)
        assert.ok(Math.abs(dot(r, row(V, b)) - (a === b)) < 1e-5, 'orthonormal');
    }
    assert.ok(Math.abs(share - 21 / 40) < 1e-6, `share ${share}`);
  },
  directionsAligned() {
    // rotated to the reference: here the reference spans the same space, so V = R0
    const R0 = new Float32Array(192);
    const s = Math.SQRT1_2;
    R0[0] = s;
    R0[1] = s;
    R0[64] = -s;
    R0[65] = s;
    R0[130] = 1; // a rotation of e1, e2, e3 (det +1)
    const { V } = directions({ 0: 1 }, synthAxes(4), R0);
    for (let a = 0; a < 3; a++)
      assert.ok(dot(row(V, a), row(R0, a)) > 0.999, `row ${a} not aligned`);
  },
  directionsIgnoreSigns() {
    // an eigenvector's sign is arbitrary: flipping a stored one must not change V
    let s = 7;
    const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647 - 0.5;
    for (let trial = 0; trial < 50; trial++) {
      const ax = {
        trace: new Float32Array(2).fill(40),
        lambda: Float32Array.from({ length: 16 }, (_, j) => 8 - (j % 8)),
        U: new Float32Array(2 * 512),
      };
      for (let r = 0; r < 16; r++) {
        const v = unit(Array.from({ length: 64 }, rnd));
        ax.U.set(v, r * 64);
      }
      const R0 = new Float32Array(192);
      for (let a = 0; a < 3; a++) R0.set(unit(Array.from({ length: 64 }, rnd)), a * 64);
      const mix = { 0: 0.6, 1: 0.4 },
        A = directions(mix, ax, R0).V;
      const flipped = { ...ax, U: Float32Array.from(ax.U) };
      for (let t = 0; t < 64; t++) flipped.U[(trial % 16) * 64 + t] *= -1;
      const B = directions(mix, flipped, R0).V;
      const d = Math.max(...A.map((x, i) => Math.abs(x - B[i])));
      assert.ok(
        d < 1e-4,
        `trial ${trial}: V changed by ${d} when one stored eigenvector's sign flipped`,
      );
    }
  },
  neighbours() {
    // each cell's neighbours: 6 (5 at the 12 pentagons), distinct, and each lists it back
    const nb = neighbours(g);
    for (let i = 0; i < g.n; i += 101) {
      const k = g.cellStart[i + 1] - g.cellStart[i],
        ns = [...nb.subarray(6 * i, 6 * i + 6)].filter((v) => v >= 0);
      assert.equal(ns.length, k, `cell ${i}`);
      assert.equal(new Set(ns).size, k);
      for (const v of ns)
        assert.ok(nb.subarray(6 * v, 6 * v + 6).includes(i), `${v} does not list ${i}`);
    }
  },
  gridTargets() {
    // a hex lattice goes to an aligned rectangular grid, rows along the lattice, one cell per place
    const H = hexLattice(),
      st = {},
      T = gridTargets(H.view, H.pos, H.nb, st, H.id(0, 0));
    const u = [Math.cos(H.th), Math.sin(H.th)],
      w = [-u[1], u[0]],
      seen = new Set();
    let x0 = null;
    for (const c of H.view) {
      const t = T.get(c);
      assert.ok(t && t.w === 1, `cell ${c}: ${JSON.stringify(t)}`);
      const x = (t.T[0] * u[0] + t.T[1] * u[1]) / H.L,
        y = (t.T[0] * w[0] + t.T[1] * w[1]) / ((H.L * Math.sqrt(3)) / 2);
      const fx = ((x % 1) + 1) % 1;
      x0 ??= fx;
      assert.ok(
        Math.abs(fx - x0) < 1e-6 || Math.abs(Math.abs(fx - x0) - 1) < 1e-6,
        `cell ${c}: column offset ${fx} vs ${x0}`,
      );
      assert.ok(Math.abs(y - Math.round(y)) < 1e-6, `cell ${c}: row ${y}`);
      const key = `${Math.round(x - x0)},${Math.round(y)}`;
      assert.ok(!seen.has(key), `two cells at ${key}`);
      seen.add(key);
    }
  },
  gridTargetsBricks() {
    // before its row slides, a cell sits where the lattice puts it (a brick wall); the slide is a quarter cell
    const H = hexLattice(),
      T = gridTargets(H.view, H.pos, H.nb, {}, H.id(0, 0)),
      u = [Math.cos(H.th), Math.sin(H.th)];
    for (const c of H.view) {
      const t = T.get(c),
        p = H.pos.get(c);
      assert.ok(Math.hypot(t.B[0] - p[0], t.B[1] - p[1]) < 1e-6, `cell ${c}: brick ${t.B} vs ${p}`);
      const d = [t.T[0] - t.B[0], t.T[1] - t.B[1]];
      assert.ok(
        Math.abs(Math.abs(d[0] * u[0] + d[1] * u[1]) - 0.25 * H.L) < 1e-6 &&
          Math.abs(-d[0] * u[1] + d[1] * u[0]) < 1e-6,
        `cell ${c}: slide ${d}`,
      );
      assert.ok(
        Math.abs(t.slide) === 1 &&
          Math.abs(d[0] * u[0] + d[1] * u[1] - t.slide * 0.25 * H.L) < 1e-6,
        `cell ${c}: slide sign ${t.slide}`,
      );
    }
  },
  gridTargetsDistorted() {
    // the real tiling drifts from the ideal lattice towards the screen's edges: every cell still reshapes fully
    const H = hexLattice(),
      pos = new Map();
    for (const [c, p] of H.pos)
      pos.set(c, [p[0] + (0.02 * p[0] * p[0]) / H.L, p[1] + (0.02 * p[0] * p[1]) / H.L]); // up to ~1.3 cells off
    const T = gridTargets(H.view, pos, H.nb, {}, H.id(0, 0)),
      seen = new Set();
    for (const c of H.view) {
      const t = T.get(c);
      assert.equal(t.w, 1, `cell ${c} reshapes only partly`);
      const k = `${Math.round(t.B[0])},${Math.round(t.B[1])}`;
      assert.ok(!seen.has(k), `two cells at ${k}`);
      seen.add(k);
    }
  },
  gridTargetsSteady() {
    // panning moves the anchor: the grid must not jump (no row-parity flip), and labels persist
    const H = hexLattice(),
      st = {},
      A = gridTargets(H.view, H.pos, H.nb, st, H.id(0, 0));
    for (const a of [H.id(1, 1), H.id(0, 1), H.id(-2, 3)]) {
      const B = gridTargets(H.view, H.pos, H.nb, st, a);
      for (const c of H.view)
        assert.ok(
          Math.hypot(A.get(c).T[0] - B.get(c).T[0], A.get(c).T[1] - B.get(c).T[1]) < 1e-6,
          `anchor ${a}: cell ${c} moved`,
        );
    }
    const half = H.view.filter((c) => H.pos.get(c)[0] > 0),
      C = gridTargets(half, H.pos, H.nb, st, H.id(4, 0));
    for (const c of half)
      assert.ok(
        Math.hypot(A.get(c).T[0] - C.get(c).T[0], A.get(c).T[1] - C.get(c).T[1]) < 1e-6,
        `after a pan, cell ${c} moved`,
      );
  },
  gridTargetsGeodesicSmooth() {
    // on the real curved geodesic tiling at close zoom, panning across Voronoi centre-cell boundaries must stay
    // sub-pixel smooth (no 10-30 px teleport when centreCell switches or boundary cells enter/leave)
    const gs = geodesic(6),
      nb = neighbours(gs),
      bk = cellBuckets(gs.centres),
      N = gs.n,
      rad = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const s = gs.cellStart[i],
        k = gs.cellStart[i + 1] - s;
      let r = 0;
      for (let j = 0; j < k; j++) {
        const q = 3 * (s + j);
        r = Math.max(
          r,
          Math.hypot(
            gs.corners[q] - gs.centres[3 * i],
            gs.corners[q + 1] - gs.centres[3 * i + 1],
            gs.corners[q + 2] - gs.centres[3 * i + 2],
          ),
        );
      }
      rad[i] = r;
    }
    const meanRad = rad.reduce((s, x) => s + x, 0) / N,
      maxRad = rad.reduce((m, r) => Math.max(m, r), 0);
    const W = 1600,
      H = 900,
      hw = W / 2,
      hh = H / 2,
      S = 260 / (2 * meanRad);
    const mul = (A, B) =>
      [0, 1, 2].flatMap((i) =>
        [0, 1, 2].map((j) => A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]),
      );
    let Rm = [1, 0, 0, 0, 1, 0, 0, 0, 1],
      gst = {},
      prevT = null,
      prevCentre = -1,
      switches = 0,
      maxErr = 0;
    const near = new Int32Array(N);
    for (let f = 0; f < 220; f++) {
      const ax = 4 / S,
        ay = 1.4 / S,
        cy = Math.cos(ax),
        sy = Math.sin(ax),
        cx = Math.cos(ay),
        sx = Math.sin(ay);
      Rm = mul(mul([1, 0, 0, 0, cx, -sx, 0, sx, cx], [cy, 0, sy, 0, 1, 0, -sy, 0, cy]), Rm);
      const mgnMax = maxRad * S * 4,
        nv = cellsNear(bk, Rm, Math.hypot(hw + mgnMax, hh + mgnMax) / S, near, false),
        vis = [],
        vpos = new Map();
      let best = -2,
        centreCell = -1;
      for (let t = 0, e = nv < 0 ? N : nv; t < e; t++) {
        const i = nv < 0 ? t : near[t],
          x = gs.centres[3 * i],
          y = gs.centres[3 * i + 1],
          z = gs.centres[3 * i + 2],
          vz = Rm[6] * x + Rm[7] * y + Rm[8] * z;
        if (vz <= 0) continue;
        const vx = (Rm[0] * x + Rm[1] * y + Rm[2] * z) * S,
          vy = (Rm[3] * x + Rm[4] * y + Rm[5] * z) * S,
          mgn = rad[i] * S * 4;
        if (Math.abs(vx) > hw + mgn || Math.abs(vy) > hh + mgn) continue;
        vis.push(i);
        vpos.set(i, [vx, vy]);
        if (vz > best) {
          best = vz;
          centreCell = i;
        }
      }
      const tg = gridTargets(vis, vpos, nb, gst, centreCell, [
        hw + 0.5 * mgnMax,
        hh + 0.5 * mgnMax,
      ]);
      const th = Math.atan2(gst.e1[1], gst.e1[0]);
      let rc = 1,
        rs = 0;
      if (Math.abs(th) > 1e-4) {
        const a = -th * 0.2;
        rc = Math.cos(a);
        rs = Math.sin(a);
        Rm = mul([rc, -rs, 0, rs, rc, 0, 0, 0, 1], Rm);
      }
      const curT = new Map();
      for (const [id, v] of tg) {
        const vp = vpos.get(id);
        curT.set(id, [
          rc * v.T[0] - rs * v.T[1],
          rs * v.T[0] + rc * v.T[1],
          rc * vp[0] - rs * vp[1],
          rs * vp[0] + rc * vp[1],
          v.w,
        ]);
      }
      if (prevT && f > 25) {
        if (centreCell !== prevCentre) switches++;
        for (const [id, cur] of curT) {
          const pre = prevT.get(id);
          if (!pre || !cur[4] || !pre[4]) continue;
          if (Math.abs(cur[0]) > hw || Math.abs(cur[1]) > hh) continue;
          const err = Math.hypot(cur[0] - pre[0] - (cur[2] - pre[2]), cur[1] - pre[1] - (cur[3] - pre[3]));
          if (err > maxErr) maxErr = err;
        }
      }
      prevT = curT;
      prevCentre = centreCell;
    }
    assert.ok(switches >= 4, `expected centre-cell switches during pan, got ${switches}`);
    assert.ok(maxErr < 1.0, `geodesic grid jitter too large across cell switches: ${maxErr.toFixed(2)} px`);
    // Also exercise panning across a pentagon (5-neighbour defect triggers claim > 1 exclusion with w=0)
    const pent = Array.from({ length: gs.n }, (_, i) => i).find((i) => nb[6 * i + 5] < 0);
    assert.ok(pent !== undefined, 'geodesic(6) has pentagons');
    const pc = vec(gs.centres, pent),
      px0 = unit(cross(Math.abs(pc[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], pc)),
      mgnMax = maxRad * S * 4,
      pst = {};
    let pRm = [...px0, ...cross(pc, px0), ...pc],
      sawExcluded = false;
    // Start a few cells left of the pentagon and pan straight across it
    const a0 = -200 / S;
    pRm = mul([Math.cos(a0), 0, Math.sin(a0), 0, 1, 0, -Math.sin(a0), 0, Math.cos(a0)], pRm);
    for (let f = 0; f < 40; f++) {
      const a = 10 / S;
      pRm = mul([Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)], pRm);
      const pvis = [],
        pvpos = new Map();
      let best = -2,
        c0 = -1;
      for (let i = 0; i < gs.n; i++) {
        const cx = gs.centres[3 * i],
          cy = gs.centres[3 * i + 1],
          cz = gs.centres[3 * i + 2],
          vz = pRm[6] * cx + pRm[7] * cy + pRm[8] * cz;
        if (vz <= 0) continue;
        const vx = (pRm[0] * cx + pRm[1] * cy + pRm[2] * cz) * S,
          vy = (pRm[3] * cx + pRm[4] * cy + pRm[5] * cz) * S;
        if (Math.abs(vx) > hw + mgnMax || Math.abs(vy) > hh + mgnMax) continue;
        pvis.push(i);
        pvpos.set(i, [vx, vy]);
        if (vz > best) {
          best = vz;
          c0 = i;
        }
      }
      const ptg = gridTargets(pvis, pvpos, nb, pst, c0, [hw + 0.5 * mgnMax, hh + 0.5 * mgnMax]);
      assert.ok(
        ptg.size === pvis.length &&
          [...ptg.values()].every((v) => Number.isFinite(v.T[0]) && Number.isFinite(v.T[1])),
        'pentagon pan gridTargets stays finite',
      );
      if ([...ptg.values()].some((v) => v.w === 0)) sawExcluded = true;
    }
    assert.ok(sawExcluded, 'panning across pentagon exercises claim > 1 exclusion (w=0)');
  },
  tierFor() {
    // a resolution tier is used only while the cells in view fit in it, or tiles would be remade forever
    const C = [Infinity, 8192, 512],
      P = [16, 64, 256];
    assert.equal(tierFor(150, 300, C, P), 2);
    assert.equal(tierFor(150, 1100, C, P), 1);
    assert.equal(tierFor(150, 9000, C, P), 0);
    assert.equal(tierFor(50, 300, C, P), 1);
    assert.equal(tierFor(10, 300, C, P), 0);
    // a size is drawn up to its own px a cell on screen, never magnified: past it, the next size
    assert.deepEqual(
      [16, 16.5, 64, 64.5].map((px) => tierFor(px, 300, C, P)),
      [0, 1, 1, 2],
    );
    assert.deepEqual(
      [8, 9].map((px) => tierFor(px, 300, C, [8, 64, 256])),
      [0, 1],
    ); // level 8's smallest is 8 px
    // with the 128 px size: 64 px up to 64, 128 up to 128, 256 past it; the fallback steps down one size at a time
    const C4 = [Infinity, 7688, 900, 256],
      P4 = [16, 64, 128, 256];
    assert.deepEqual(
      [16, 16.5, 64, 64.5, 80, 110, 128, 128.5, 140].map((px) => tierFor(px, 100, C4, P4)),
      [0, 1, 1, 2, 2, 2, 2, 3, 3],
    );
    assert.equal(tierFor(140, 300, C4, P4), 2, 'the 256 px store holds too few: 128 px');
    assert.equal(tierFor(140, 800, C4, P4), 1, 'nor the 128 px store: 64 px');
    assert.equal(tierFor(100, 800, C4, P4), 1);
  },
  directionsThreeClasses() {
    const { V, share } = directions({ 0: 0.5, 1: 0.3, 2: 0.2 }, synthAxes(4), E3);
    assert.ok(V.every(Number.isFinite) && share > 0 && share <= 1, `share ${share}`);
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++)
        assert.ok(Math.abs(dot(row(V, a), row(V, b)) - (a === b)) < 1e-4, 'orthonormal');
  },
  directionsManyClasses() {
    // Exercise all three solver paths (1-class ortho, 2..6-class pair-cached Gram Lanczos, 7+-class dense M_k Lanczos)
    // on random orthonormal class frames, verifying orthonormality, exact Rayleigh share, and sign invariance.
    let s = 31;
    const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647 - 0.5;
    const C = 12,
      ax = {
        trace: new Float32Array(C).fill(45),
        lambda: new Float32Array(C * 8),
        U: new Float32Array(C * 512),
      };
    for (let c = 0; c < C; c++) {
      const basis = [];
      for (let j = 0; j < 8; j++) {
        ax.lambda[c * 8 + j] = (9 - j) * (1 + 0.1 * (c % 3));
        const v = Array.from({ length: 64 }, rnd);
        for (const u of basis) {
          const d = dot(v, u);
          for (let t = 0; t < 64; t++) v[t] -= d * u[t];
        }
        const uv = unit(v);
        basis.push(uv);
        ax.U.set(uv, (c * 8 + j) * 64);
      }
    }
    const R0 = new Float32Array(192);
    for (let a = 0; a < 3; a++) R0.set(unit(Array.from({ length: 64 }, rnd)), a * 64);
    const mixes = [
      { 0: 1 },
      { 0: 0.65, 1: 0.35 },
      { 0: 0.45, 1: 0.3, 2: 0.15, 3: 0.1 },
      { 0: 0.35, 1: 0.25, 2: 0.15, 3: 0.1, 4: 0.08, 5: 0.07 },
      { 0: 0.22, 1: 0.18, 2: 0.14, 3: 0.12, 4: 0.1, 5: 0.09, 6: 0.08, 7: 0.07 },
      Object.fromEntries(Array.from({ length: 12 }, (_, k) => [k, (12 - k) / 78])),
    ];
    for (const mix of mixes) {
      const { V, share } = directions(mix, ax, R0);
      assert.ok(V.every(Number.isFinite) && share > 0 && share <= 1, `bad share ${share}`);
      for (let a = 0; a < 3; a++)
        for (let b = 0; b < 3; b++)
          assert.ok(Math.abs(dot(row(V, a), row(V, b)) - (a === b)) < 1e-4, 'orthonormal');
      // Exact Rayleigh trace tr(V M V^T) / tr must match returned share
      let ray = 0,
        tr = 0;
      for (const k in mix) {
        const c = +k,
          w = mix[k];
        tr += w * ax.trace[c];
        for (let j = 0; j < 8; j++) {
          const wl = w * ax.lambda[c * 8 + j],
            u = ax.U.subarray((c * 8 + j) * 64, (c * 8 + j + 1) * 64);
          for (let a = 0; a < 3; a++) {
            let d = 0;
            for (let t = 0; t < 64; t++) d += V[a * 64 + t] * u[t];
            ray += wl * d * d;
          }
        }
      }
      assert.ok(Math.abs(ray / tr - share) < 1e-3, `share mismatch: ${share} vs ${ray / tr}`);
      // Sign flip on a stored eigenvector must not change V
      const flipped = { ...ax, U: Float32Array.from(ax.U) };
      for (let t = 0; t < 64; t++) flipped.U[t] *= -1;
      const B = directions(mix, flipped, R0).V;
      const diff = Math.max(...V.map((x, i) => Math.abs(x - B[i])));
      assert.ok(diff < 1e-3, `sign flip changed V by ${diff} (nc=${Object.keys(mix).length})`);
    }
  },
  directionsSmoothBorder() {
    // Interpolating across real ImageNet noise axes matches exact reference directions closely with no sign flips.
    const aj = JSON.parse(readFileSync(new URL('../data/imagenet_s_noiseaxes.json', import.meta.url), 'utf8'));
    const ab = readFileSync(new URL('../data/imagenet_s_noiseaxes.bin', import.meta.url));
    const rec = new Float32Array(ab.buffer, ab.byteOffset, ab.byteLength / 4),
      C = rec.length / 521;
    const ax = {
      trace: new Float32Array(C),
      lambda: new Float32Array(C * 8),
      U: new Float32Array(C * 512),
    };
    for (let c = 0; c < C; c++) {
      ax.trace[c] = rec[c * 521];
      ax.lambda.set(rec.subarray(c * 521 + 1, c * 521 + 9), c * 8);
      ax.U.set(rec.subarray(c * 521 + 9, c * 521 + 521), c * 512);
    }
    const R0 = Float32Array.from(aj.R0.flat());
    let prev = null;
    for (let step = 0; step <= 20; step++) {
      const t = step / 20,
        mix = { 0: 1 - t, 1: t },
        { V, share } = directions(mix, ax, R0);
      assert.ok(V.every(Number.isFinite) && share > 0 && share <= 1);
      for (let a = 0; a < 3; a++)
        for (let b = 0; b < 3; b++)
          assert.ok(Math.abs(dot(row(V, a), row(V, b)) - (a === b)) < 1e-4, 'orthonormal');
      // Exact Rayleigh share check against M = (1 - t) M_0 + t M_1
      let ray = 0,
        tr = 0;
      for (const k in mix) {
        const c = +k,
          w = mix[k];
        tr += w * ax.trace[c];
        for (let j = 0; j < 8; j++) {
          const wl = w * ax.lambda[c * 8 + j],
            u = ax.U.subarray((c * 8 + j) * 64, (c * 8 + j + 1) * 64);
          for (let a = 0; a < 3; a++) {
            let d = 0;
            for (let q = 0; q < 64; q++) d += V[a * 64 + q] * u[q];
            ray += wl * d * d;
          }
        }
      }
      assert.ok(Math.abs(ray / tr - share) < 1e-4, `step ${step}: share ${share} vs ${ray / tr}`);
      if (prev) {
        let d2 = 0;
        for (let k = 0; k < 192; k++) d2 += (V[k] - prev[k]) ** 2;
        assert.ok(Math.sqrt(d2) < 0.75, `sign flip or jump at step ${step}: ${Math.sqrt(d2)}`);
      }
      prev = V;
    }
  },
  noiseField() {
    // the noise point varies smoothly over the globe, every few tiles, and covers the noise sphere
    const F = noiseField(123),
      p0 = vec(g.centres, 5);
    assert.deepEqual(noisePoint(noiseField(123), p0), noisePoint(F, p0), 'same seed, same field');
    assert.notDeepEqual(
      noisePoint(noiseField(124), p0),
      noisePoint(F, p0),
      'another seed, another field',
    );
    const sp = Math.sqrt((4 * Math.PI) / g.n),
      a1 = [],
      a4 = [],
      mean = [0, 0, 0]; // sp: the tile spacing
    for (let i = 0; i < g.n; i += 37) {
      const c = vec(g.centres, i),
        d = unit(vec(g.corners, g.cellStart[i]).map((x, t) => x - c[t]));
      const at = (s) => unit(c.map((x, t) => x + s * sp * d[t])),
        q = noisePoint(F, c);
      assert.ok(Math.abs(norm(q) - 1) < 1e-6, 'unit');
      a1.push(Math.acos(Math.min(1, dot(q, noisePoint(F, at(1))))));
      a4.push(Math.acos(Math.min(1, dot(q, noisePoint(F, at(4))))));
      for (let t = 0; t < 3; t++) mean[t] += q[t] / Math.ceil(g.n / 37);
    }
    a1.sort((x, y) => x - y);
    a4.sort((x, y) => x - y);
    const deg = (x) => (x * 180) / Math.PI;
    assert.ok(
      deg(a1[a1.length - 1]) < 65,
      `a one-tile step turns the noise point by up to ${deg(a1[a1.length - 1])} degrees`,
    );
    assert.ok(
      deg(a4[a4.length >> 1]) > 35,
      `over 4 tiles the median turn is only ${deg(a4[a4.length >> 1])} degrees`,
    );
    assert.ok(norm(mean) < 0.3, `noise points bunched: mean resultant ${norm(mean)}`);
  },
  directionsReference() {
    // directions() against the plain version it replaced, kept here as the reference (ref: every row of B built, the
    // whole Gram or 64 x 64 matrix solved by a cyclic Jacobi, Float64 out): made-up classes, the real model's classes
    // mixed as the globe mixes them, and mixes whose three largest eigenvalues are equal. Every component within 1e-8,
    // past the Float32 rounding of the output.
    const jacobi = (A, n) => {
      const Q = new Float64Array(n * n);
      for (let i = 0; i < n; i++) Q[i * n + i] = 1;
      for (let sweep = 0; sweep < 60; sweep++) {
        let off = 0;
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i * n + j] ** 2;
        if (off < 1e-22) break;
        for (let p = 0; p < n; p++)
          for (let q = p + 1; q < n; q++) {
            const apq = A[p * n + q];
            if (Math.abs(apq) < 1e-300) continue;
            const th = (A[q * n + q] - A[p * n + p]) / (2 * apq),
              t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
            const c = 1 / Math.sqrt(t * t + 1),
              s = t * c;
            for (let k = 0; k < n; k++) {
              const akp = A[k * n + p],
                akq = A[k * n + q];
              A[k * n + p] = c * akp - s * akq;
              A[k * n + q] = s * akp + c * akq;
            }
            for (let k = 0; k < n; k++) {
              const apk = A[p * n + k],
                aqk = A[q * n + k];
              A[p * n + k] = c * apk - s * aqk;
              A[q * n + k] = s * apk + c * aqk;
            }
            for (let k = 0; k < n; k++) {
              const qkp = Q[k * n + p],
                qkq = Q[k * n + q];
              Q[k * n + p] = c * qkp - s * qkq;
              Q[k * n + q] = s * qkp + c * qkq;
            }
          }
      }
      return Q;
    };
    let s = 77;
    const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
    const C = 40,
      ax = {
        trace: new Float32Array(C).fill(45),
        lambda: new Float32Array(C * 8),
        U: new Float32Array(C * 512),
      };
    for (let c = 0; c < C; c++) {
      const basis = [];
      for (let j = 0; j < 8; j++) {
        ax.lambda[c * 8 + j] = (9 - j) * (0.6 + rnd());
        const v = Array.from({ length: 64 }, () => rnd() - 0.5);
        for (const u of basis) {
          const d = dot(v, u);
          for (let t = 0; t < 64; t++) v[t] -= d * u[t];
        }
        const uv = unit(v);
        basis.push(uv);
        ax.U.set(uv, (c * 8 + j) * 64);
      }
    }
    const R0 = new Float32Array(192);
    for (let a = 0; a < 3; a++) R0.set(unit(Array.from({ length: 64 }, () => rnd() - 0.5)), a * 64);
    // The reference. Also returns sv, the smallest singular value of the Procrustes matrix R0 V^T: where it is near 0
    // the nearest orthogonal map is ill-defined (it flips between a rotation and a mirror image across 0), and any two
    // solvers differ there by their rounding over sv squared.
    const ref = (mix, axes, R0) => {
      const Z = 64,
        rows = [];
      let tr = 0;
      for (const key in mix) {
        const w = mix[key],
          k = +key;
        tr += w * axes.trace[k];
        for (let j = 0; j < 8; j++) {
          const sc = Math.sqrt(Math.max(0, w * axes.lambda[k * 8 + j]));
          rows.push(Float64Array.from({ length: Z }, (_, t) => axes.U[(k * 8 + j) * Z + t] * sc));
        }
      }
      const r = rows.length,
        V = new Float64Array(3 * Z),
        n = r > Z ? Z : r,
        A = new Float64Array(n * n);
      if (r > Z) {
        for (const b of rows)
          for (let i = 0; i < Z; i++) for (let j = 0; j < Z; j++) A[i * Z + j] += b[i] * b[j];
      } else
        for (let i = 0; i < r; i++)
          for (let j = 0; j < r; j++) A[i * r + j] = dot(rows[i], rows[j]);
      const Q = jacobi(A, n),
        ev = Array.from({ length: n }, (_, i) => [A[i * n + i], i])
          .sort((a, b) => b[0] - a[0])
          .slice(0, 3);
      ev.forEach(([l, i], a) => {
        if (r > Z) for (let t = 0; t < Z; t++) V[a * Z + t] = Q[t * Z + i];
        else
          for (let j = 0; j < r; j++)
            for (let t = 0; t < Z; t++) V[a * Z + t] += (Q[j * r + i] / Math.sqrt(l)) * rows[j][t];
      });
      const Cm = new Float64Array(9),
        CtC = new Float64Array(9);
      for (let a = 0; a < 3; a++)
        for (let b = 0; b < 3; b++)
          for (let t = 0; t < Z; t++) Cm[a * 3 + b] += R0[a * Z + t] * V[b * Z + t];
      for (let a = 0; a < 3; a++)
        for (let b = 0; b < 3; b++)
          for (let k = 0; k < 3; k++) CtC[a * 3 + b] += Cm[k * 3 + a] * Cm[k * 3 + b];
      const Y = jacobi(CtC, 3),
        Q3 = new Float64Array(9);
      let sv = Infinity;
      for (let j = 0; j < 3; j++) {
        const sj = Math.sqrt(Math.max(CtC[j * 3 + j], 0));
        sv = Math.min(sv, sj);
        for (let a = 0; a < 3; a++) {
          let x = 0; // X's column j = C y_j / s_j, and Q3 = X Y^T
          for (let k = 0; k < 3; k++) x += Cm[a * 3 + k] * Y[k * 3 + j];
          for (let b = 0; b < 3; b++) Q3[a * 3 + b] += (x / sj) * Y[b * 3 + j];
        }
      }
      const out = new Float64Array(3 * Z);
      for (let a = 0; a < 3; a++)
        for (let t = 0; t < Z; t++)
          for (let b = 0; b < 3; b++) out[a * Z + t] += Q3[a * 3 + b] * V[b * Z + t];
      return { V: out, share: (ev[0][0] + ev[1][0] + ev[2][0]) / tr, sv };
    };
    let skipped = 0,
      done = 0;
    const same = (mix, axes, R, what) => {
      const b = ref(mix, axes, R);
      if (b.sv < 1e-3) return void skipped++;
      const a = directions(mix, axes, R);
      done++;
      assert.ok(Math.abs(a.share - b.share) < 1e-9, `${what}: share differs`);
      for (let k = 0; k < 192; k++) {
        const d = Math.abs(a.V[k] - b.V[k]);
        // 1e-8, and half a Float32 step at this size: directions() returns Float32
        assert.ok(d <= 1e-8 + 6e-8 * Math.abs(b.V[k]), `${what}: directions differ by ${d}`);
      }
    };
    for (let it = 0; it < 300; it++) {
      const n = it < 20 ? 1 : it < 80 ? 2 : 3 + (it % 10), // 20 of one class, 60 of two, the rest of 3 to 12
        mix = {};
      let t = 0;
      while (Object.keys(mix).length < n) mix[Math.floor(rnd() * C)] = 0.05 + rnd();
      for (const c in mix) t += mix[c];
      for (const c in mix) mix[c] /= t;
      same(mix, ax, R0, `made-up classes, mix ${it} (${n} classes)`);
    }
    // the three largest eigenvalues equal: one class alone, and with a second class orthogonal to it and weaker
    const ax3 = {
        trace: Float32Array.of(45, 45),
        lambda: Float32Array.of(2, 2, 2, 1, 1, 0.5, 0.5, 0.1, 1, 1, 1, 1, 0.5, 0.5, 0.1, 0.1),
        U: new Float32Array(16 * 64),
      },
      v16 = [];
    for (let i = 0; i < 16; i++) {
      const v = Array.from({ length: 64 }, () => rnd() - 0.5);
      for (let pass = 0; pass < 2; pass++)
        for (const u of v16) {
          const d = dot(v, u);
          for (let t = 0; t < 64; t++) v[t] -= d * u[t];
        }
      v16.push(unit(v));
      ax3.U.set(v16[i], i * 64);
    }
    same({ 0: 1 }, ax3, R0, 'triple root, one class');
    same({ 0: 0.6, 1: 0.4 }, ax3, R0, 'triple root, two classes');
    // two of the three nearly equal (1 and 1 + 2e-10) in a Gram matrix that is full, so that its tridiagonal form does
    // not split: inverse iteration alone gives two vectors that are not orthogonal there (eigTop3 keeps them so).
    // B = W D Q, with Q the 16 orthonormal vectors above, D the eigenvalues wanted (their square roots in B) and W a random
    // 16 x 16 rotation: B^T B has those eigenvalues, and B's rows (in doubles; they need not be unit) are two
    // classes' axes of strength 1.
    const W = [];
    for (let i = 0; i < 16; i++) {
      const v = Array.from({ length: 16 }, () => rnd() - 0.5);
      for (let pass = 0; pass < 2; pass++)
        for (const u of W) {
          const d = dot(v, u);
          for (let t = 0; t < 16; t++) v[t] -= d * u[t];
        }
      W.push(unit(v));
    }
    const D = [
        1,
        1 + 2e-10,
        0.75,
        0.6,
        0.5,
        0.4,
        0.3,
        0.25,
        0.2,
        0.15,
        0.1,
        0.08,
        0.06,
        0.04,
        0.02,
        0.01,
      ],
      ax4 = {
        trace: Float32Array.of(3, 3),
        lambda: new Float32Array(16).fill(1),
        U: new Float64Array(16 * 64),
      };
    for (let i = 0; i < 16; i++)
      for (let j = 0; j < 16; j++)
        for (let t = 0; t < 64; t++) ax4.U[i * 64 + t] += W[i][j] * Math.sqrt(D[j]) * v16[j][t];
    same({ 0: 1, 1: 1 }, ax4, R0, 'two eigenvalues 2e-10 apart');
    // the real model's classes, mixed as the globe mixes them (three anchors' classMix around a point, blended, shares
    // under 0.005 dropped): Class border blend 0.1 (as a fill: 2 to 6 classes, a few more) and 0.4 (up to 30: 64 x 64)
    const ab = readFileSync(new URL('../data/imagenet_s_noiseaxes.bin', import.meta.url));
    const rec = new Float32Array(ab.buffer, ab.byteOffset, ab.byteLength / 4),
      CS = rec.length / 521,
      axS = {
        trace: new Float32Array(CS),
        lambda: new Float32Array(CS * 8),
        U: new Float32Array(CS * 512),
      };
    for (let c = 0; c < CS; c++) {
      axS.trace[c] = rec[c * 521];
      axS.lambda.set(rec.subarray(c * 521 + 1, c * 521 + 9), c * 8);
      axS.U.set(rec.subarray(c * 521 + 9, c * 521 + 521), c * 512);
    }
    const json = (f) => JSON.parse(readFileSync(new URL(`../data/${f}`, import.meta.url), 'utf8'));
    const RS = Float32Array.from(json('imagenet_s_noiseaxes.json').R0.flat()),
      pts = Float32Array.from(json('imagenet_s_classlayout.json').points.flat()),
      none = new Set(),
      spacing = nearestSpacing(pts, none);
    for (const soft of [0.1, 0.4])
      for (let it = 0; it < 150; it++) {
        const p = unit([rnd() - 0.5, rnd() - 0.5, rnd() - 0.5]),
          mix = {};
        let t = 0;
        for (let a = 0; a < 3; a++) {
          const w = rnd(),
            m = classMix(pts, unit(p.map((x) => x + 0.04 * (rnd() - 0.5))), soft, none, spacing);
          for (const c in m) {
            mix[c] = (mix[c] || 0) + w * m[c];
            t += w * m[c];
          }
        }
        for (const c in mix) {
          mix[c] /= t;
          if (mix[c] < 0.005) delete mix[c];
        }
        same(mix, axS, RS, `blend ${soft}, mix ${it} (${Object.keys(mix).length} classes)`);
      }
    assert.ok(done > 590 && skipped < 12, `${done} mixes compared, ${skipped} skipped`);
  },
  tileZ() {
    // a typical sample: the seed's z, except along the 3 directions, where it is the noise point at length sqrt 3
    const { V } = directions({ 0: 1 }, synthAxes(4), E3),
      p = unit([0.3, -0.5, 0.8]);
    const z0 = Float32Array.from({ length: 64 }, (_, t) => Math.sin(7 * t + 1) * 1.4);
    assert.ok(tileZ(V, p, 0, z0).every((x) => x === 0));
    const z = Array.from(tileZ(V, p, 1, z0));
    for (let a = 0; a < 3; a++)
      assert.ok(
        Math.abs(dot(z, row(V, a)) - Math.sqrt(3) * p[a]) < 1e-5,
        `along direction ${a}: ${dot(z, row(V, a))}`,
      );
    const rest = (v) => {
      const o = v.slice();
      for (let a = 0; a < 3; a++) {
        const d = dot(v, row(V, a));
        for (let t = 0; t < 64; t++) o[t] -= d * V[a * 64 + t];
      }
      return o;
    };
    assert.ok(
      Math.max(...rest(z).map((x, t) => Math.abs(x - rest(Array.from(z0))[t]))) < 1e-5,
      'elsewhere z is the seed’s',
    );
    // own = true preserves z0's own length along the 3 directions
    const zOwn = Array.from(tileZ(V, p, 1, z0, true)),
      ownLen = Math.hypot(dot(Array.from(z0), row(V, 0)), dot(Array.from(z0), row(V, 1)), dot(Array.from(z0), row(V, 2)));
    for (let a = 0; a < 3; a++)
      assert.ok(
        Math.abs(dot(zOwn, row(V, a)) - ownLen * p[a]) < 1e-5,
        `own=true along direction ${a}: ${dot(zOwn, row(V, a))}`,
      );
  },
  cellsNear() {
    // the cull keeps every cell the frame's own test keeps, in index order, and visits few close in
    const g = geodesic(5, 4),
      N = g.n,
      C = g.centres,
      B = cellBuckets(C),
      list = new Int32Array(N),
      rad = 0.6 * Math.sqrt((4 * Math.PI) / N);
    let seed = 7;
    const rnd = () => ((seed = Math.imul(seed, 48271) % 2147483647) & 0x7fffffff) / 2147483647;
    let visited = 0,
      close = 0;
    for (let k = 0; k < 200; k++) {
      const v = unit([rnd() - 0.5, rnd() - 0.5, rnd() - 0.5]),
        X = unit(cross(Math.abs(v[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], v)),
        Rm = [...X, ...cross(v, X), ...v];
      const W = 1600,
        H = 1000,
        S = 200 * Math.exp(4 * rnd()),
        m = rad * S * (k % 2 ? 1 + 3 * rnd() : 1); // m: the margin, morphing or not
      const shows = (i) => {
        const p = vec(C, i);
        return (
          dot(Rm.slice(6), p) > 0 &&
          Math.abs(dot(Rm.slice(0, 3), p) * S) <= W / 2 + m &&
          Math.abs(dot(Rm.slice(3, 6), p) * S) <= H / 2 + m
        );
      };
      const rLim = Math.hypot(W / 2 + m, H / 2 + m) / S;
      const n = cellsNear(B, Rm, rLim, list);
      const got = (
        n < 0 ? Array.from({ length: N }, (_, i) => i) : Array.from(list.subarray(0, n))
      ).filter(shows);
      assert.deepEqual(
        got,
        Array.from({ length: N }, (_, i) => i).filter(shows),
        `view ${k}: the cull lost or reordered cells`,
      );
      if (n >= 0 && k < 20) {
        const listU = new Int32Array(N);
        const nu = cellsNear(B, Rm, rLim, listU, false);
        assert.equal(nu, n, `view ${k}: unsorted cellsNear count mismatch`);
        assert.deepEqual(
          Array.from(listU.subarray(0, nu)).sort((a, b) => a - b),
          Array.from(list.subarray(0, n)),
          `view ${k}: unsorted cellsNear set mismatch`,
        );
      }
      if (n >= 0 && got.length < 100) {
        visited += n;
        close += got.length;
      }
    }
    assert.ok(
      close > 0 && visited < 6 * close,
      `close in, ${visited} cells visited for ${close} on screen`,
    );
  },
  blendMix() {
    const mixes = { a: { 3: 1 }, b: { 7: 0.5, 3: 0.5 } },
      of = (a) => {
        assert.ok(a in mixes, 'an anchor of weight 0 is not asked for');
        return mixes[a];
      },
      pairs = [
        ['b', 0.75],
        ['none', 0],
        ['a', 0.25],
      ];
    // each class's weights summed over the anchors, and the whole brought to a sum of 1
    assert.deepEqual(blendMix(pairs, of), { 3: 0.625, 7: 0.375 });
    assert.deepEqual(
      Object.keys(blendMix(pairs, of)),
      ['3', '7'],
      'classes ascending, as an object lists them',
    );
    // under drop: left out, and the rest not brought back to 1
    assert.deepEqual(blendMix(pairs, of, 0.4), { 3: 0.625 });
    assert.deepEqual(blendMix(pairs, of, 0.375), { 3: 0.625, 7: 0.375 }, 'a weight equal to drop stays');
  },
  blendZ() {
    const zs = { a: Float32Array.of(1, 0, 0, 2), b: Float32Array.of(0, 3, 0, 1) },
      of = (a) => {
        assert.ok(a in zs, 'an anchor of weight 0 is not asked for');
        return zs[a];
      },
      z = blendZ(
        [
          ['a', 0.25],
          ['none', 0],
          ['b', 0.75],
        ],
        of,
        4,
      );
    assert.ok(z instanceof Float32Array && z.length === 4);
    assert.ok(Math.abs(z.reduce((s, x) => s + x * x, 0) - 4) < 1e-5, 'squared length 4');
    // the direction is the weighted sum's: (0.25, 2.25, 0, 1.25)
    assert.ok(Math.abs(z[1] / z[0] - 9) < 1e-5 && Math.abs(z[3] / z[0] - 5) < 1e-5 && z[2] === 0);
  },
  blendAsBefore() {
    // The globe's three copies as they were before blendMix and blendZ (cellMix of globe.js; z0At and inputsAt of
    // globeview.js), word for word but for where their pairs come from: the new functions must give the same bits.
    const Z = 64;
    const oldCellMix = (pairs, anchorMix) => {
      const mix = {};
      let t = 0;
      for (const [a, w] of pairs) {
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
    };
    const oldZ0At = (pairs, anchorZ) => {
      const z = new Float32Array(Z);
      let s = 0;
      for (const [a, w] of pairs) {
        if (!w) continue;
        const n = anchorZ(a);
        for (let k = 0; k < Z; k++) z[k] += w * n[k];
      }
      for (let k = 0; k < Z; k++) s += z[k] * z[k];
      s = Math.sqrt(Z / s);
      for (let k = 0; k < Z; k++) z[k] *= s;
      return z;
    };
    const oldInputsAt = (pairs, anchorMix, anchorZ) => {
      const mix = {},
        z0 = new Float32Array(Z);
      let t = 0,
        s = 0;
      for (const [a, w] of pairs) {
        if (!w) continue;
        const m = anchorMix(a),
          n = anchorZ(a);
        for (const c in m) {
          mix[c] = (mix[c] || 0) + w * m[c];
          t += w * m[c];
        }
        for (let k = 0; k < Z; k++) z0[k] += w * n[k];
      }
      for (const c in mix) {
        mix[c] /= t;
        if (mix[c] < 0.005) delete mix[c];
      }
      for (let k = 0; k < Z; k++) s += z0[k] * z0[k];
      s = Math.sqrt(Z / s);
      for (let k = 0; k < Z; k++) z0[k] *= s;
      return { z: z0, mix };
    };
    let seed = 20261213;
    const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
    const sameMix = (got, want, what) => {
      assert.deepEqual(Object.keys(got), Object.keys(want), `${what}: classes and their order`);
      for (const c in want)
        assert.ok(Object.is(got[c], want[c]), `${what}: class ${c}, ${got[c]} for ${want[c]}`);
    };
    const sameZ = (got, want, what) => {
      assert.ok(got instanceof Float32Array && got.length === want.length, `${what}: Z numbers`);
      for (let k = 0; k < want.length; k++)
        assert.ok(Object.is(got[k], want[k]), `${what}: z[${k}], ${got[k]} for ${want[k]}`);
    };
    let dropped = 0,
      zero = 0;
    for (let trial = 0; trial < 2000; trial++) {
      const mixes = [],
        zs = [];
      for (let a = 0; a < 3; a++) {
        // an anchor's mix: 1 to 4 of 8 classes (so anchors share some), some weights small enough to be dropped
        const m = {},
          n = 1 + Math.floor(rnd() * 4);
        for (let k = 0; k < n; k++)
          m[Math.floor(rnd() * 8) * 37] = rnd() < 0.2 ? rnd() * 0.02 : rnd();
        let t = 0;
        for (const c in m) t += m[c];
        for (const c in m) m[c] /= t;
        mixes.push(m);
        zs.push(Float32Array.from({ length: Z }, () => rnd() * 4 - 2));
      }
      // weights as anchorWeights gives them: three, summing to 1, sometimes one of them 0 (any of the three)
      const w = [rnd(), rnd(), rnd()];
      if (rnd() < 0.2) {
        w[Math.floor(rnd() * 3)] = 0;
        zero++;
      }
      const s = w[0] + w[1] + w[2],
        pairs = w.map((x, a) => [a, x / s]);
      const anchorMix = (a) => mixes[a],
        anchorZ = (a) => zs[a];
      const want = oldCellMix(pairs, anchorMix),
        met = new Set(pairs.flatMap(([a, x]) => (x ? Object.keys(mixes[a]) : [])));
      if (Object.keys(want).length < met.size) dropped++;
      sameMix(blendMix(pairs, anchorMix, 0.005), want, `trial ${trial}, cellMix`);
      sameZ(blendZ(pairs, anchorZ, Z), oldZ0At(pairs, anchorZ), `trial ${trial}, z0At`);
      const both = oldInputsAt(pairs, anchorMix, anchorZ);
      sameMix(blendMix(pairs, anchorMix, 0.005), both.mix, `trial ${trial}, inputsAt's mix`);
      sameZ(blendZ(pairs, anchorZ, Z), both.z, `trial ${trial}, inputsAt's z`);
    }
    assert.ok(
      dropped > 50 && zero > 50,
      `the cases meant: ${dropped} with a class dropped, ${zero} with a weight of 0`,
    );
    // cellMix itself, on a real tiling
    const gl = geodesic(3, 2),
      anc = {},
      mixOf = (a) => (anc[a] ??= { [a % 5]: 0.7, [(a % 3) + 5]: 0.3 });
    for (let i = 0; i < gl.n; i++)
      sameMix(cellMix(gl, i, mixOf), oldCellMix(anchorWeights(gl, i), mixOf), `cell ${i}`);
  },
};
let failed = 0;
// QUICK=1 (tests/quick.py): the checks that sweep every cell of the real layouts are left out; classMixCloseClasses
// keeps the empty-class case covered at the function level.
const SLOW = new Set(['everyCellHasAClass', 'anchorLevels']);
for (const [name, t] of Object.entries(tests)) {
  if (process.env.QUICK && SLOW.has(name)) continue;
  try {
    t();
    console.log('ok  ', name);
  } catch (e) {
    failed++;
    console.log('FAIL', name, '-', e.message);
  }
}
console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
