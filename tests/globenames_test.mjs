// Tests for globenames.js: the globe's names (createNamer: the groups kept and each name's zoom range; createPlacer:
// a frame's names, with hysteresis, ghosts and fades) and its grid and edge lines (gridLines), on a made-up layout, with
// stand-ins for the GPU's lines and sprites that record what is set. Run: node tests/globenames_test.mjs
//
// The fixture (FIX) is what globeview.js gave at 58ed2e2, the commit before these moved out of it: sha256 of each
// part's JSON, and a few counts to read a failure by. It was captured with
//   node tests/globenames_test.mjs --at 58ed2e2 --print
// which runs the same scenario on that commit's source (git show; the functions' text as written there, with the
// view's variables they closed over given to them) and prints it. Without --print, --at checks that source against
// FIX: the test passes on the code before the move and on the module after it.
// ponytail: hashes of floats, so another JS engine's Math.cos could differ in a last bit; compare values within a
// tolerance if that ever happens.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execSync } from 'node:child_process';
import { p90, nameTree } from '../src/labels.js';
import { nearestSpacing } from '../src/globe.js';

const FIX = {
  groups: '5b8442ea87440980',
  key: 'c5135816f3086964',
  names: 'f2822ee4f51ff8af',
  names2: '42becfb4bd700cdb',
  grid: '24ea0667612046d9',
  frames: '031487e437b2ec39',
  build: [true, true, 16, 253, 253],
  gridN: [1918, 2097, 12, 3],
  shownN: [
    0, 1, 1, 2, 2, 2, 2, 3, 4, 7, 8, 9, 11, 13, 14, 17, 21, 21, 22, 23, 36, 45, 45, 45, 38, 34,
    31, 27, 28, 21, 19, 16, 13, 9, 8, 6, 7, 6, 6, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 7, 9, 13,
    19, 24, 32, 32, 26, 16, 17, 17, 17, 17,
  ],
};

const arg = (k) => {
  const i = process.argv.indexOf(k);
  return i < 0 ? null : process.argv[i + 1] || true;
};
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// ---- the code under test: make(Ln) -> { grid(S, v), place(v, S, ov, R, hyst, Sp, Sg), state() }; v: the view's
// { W, H, dpr, zoom, Rm, meanRad } ----
async function current() {
  const M = await import('../src/globenames.js');
  return {
    createNamer: M.createNamer,
    make(Ln, GF) {
      const P = M.createPlacer();
      return {
        grid: (S, v) => M.gridLines(Ln, S, v.Rm, v.W, v.H, v.dpr, v.meanRad),
        place: (v, S, ov, R, hyst, Sp, Sg) =>
          P.place(GF.points, v.Rm, v.W, v.H, v.dpr, v.zoom, S, ov, R, hyst, Sp, Sg),
        state: () => ({
          placed: P.placed,
          shown: P.shown,
          fades: P.fades,
          fading: P.fading,
          hystOn: P.hystOn,
          nLabels: P.nLabels,
        }),
      };
    },
  };
}
function at(rev) {
  const src = execSync(`git show ${rev}:src/globeview.js`, {
    encoding: 'utf8',
    maxBuffer: 1 << 26,
  }).replace(/\r\n/g, '\n');
  const cut = (from, to) => {
    const a = src.indexOf(from),
      b = to ? src.indexOf(to, a) : src.length;
    assert.ok(a >= 0 && b > a, `${rev}: no "${from}" ... "${to}"`);
    return src.slice(a, b);
  };
  const createNamer = new Function(
    'p90',
    'nameTree',
    'nearestSpacing',
    cut('const B_MAX = 4;', null).replace('export function', 'function') + '\nreturn createNamer;',
  )(p90, nameTree, nearestSpacing);
  const view = new Function(
    'env',
    'clamp',
    'createNamer',
    'GF',
    'blocked',
    'let W, H, dpr, zoom, Rm, meanRad;\n' +
      cut('  const CIRC = new Float32Array', '  // The names: each (a class') +
      cut('  const NAME_GAP = 6;', '  // ---- the noise globe') +
      `return {
        grid(S, v) { ({ W, H, dpr, zoom, Rm, meanRad } = v); gridLines(S); },
        place(v, S, ov, R, hyst, sp, sg) { ({ W, H, dpr, zoom, Rm, meanRad } = v); Sp = sp; Sg = sg; placeNames(S, ov, R, hyst); },
        state: () => ({ placed, shown, fades, fading, hystOn, nLabels }),
      };`,
  );
  return {
    createNamer,
    make: (Ln, GF) => view({ labels: { lines: () => Ln } }, clamp, createNamer, GF, new Set()),
  };
}

// ---- the scenario ----
const sha = (x) => createHash('sha256').update(JSON.stringify(x)).digest('hex').slice(0, 16);
const rec = () => ({
  sets: [],
  count: 0,
  set(...a) {
    this.sets[a[0]] = a;
  },
  take() {
    const r = this.sets.slice(0, this.count);
    return r;
  },
});
const rotY = (t) => [Math.cos(t), 0, Math.sin(t), 0, 1, 0, -Math.sin(t), 0, Math.cos(t)];
const rotX = (t) => [1, 0, 0, 0, Math.cos(t), -Math.sin(t), 0, Math.sin(t), Math.cos(t)];
const mul = (A, B) => {
  const o = [];
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      o.push(A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]);
  return o;
};

function run(api) {
  // the clock: the names' build asks it to share its work between frames, a placement to step its fades
  let t = 1000,
    tick = 0;
  const now0 = performance.now;
  let calls = 0;
  performance.now = () => (t += tick && [1, 2, 6, 1, 3][calls++ % 5]); // uneven: some steps yield, some give way
  const out = {};
  try {
    // 240 classes on a Fibonacci sphere; a tree of 6 sectors of longitude, each of 3 bands of latitude (contiguous on
    // the layout, so kept), 12 classes at the root, 3 left out
    const C = 240,
      pts = new Float32Array(3 * C),
      paths = [],
      nodes = ['root'];
    for (let s = 0; s < 6; s++) nodes[1 + s] = `sector ${s}`;
    for (let s = 0; s < 6; s++) for (let b = 0; b < 3; b++) nodes[7 + 3 * s + b] = `band ${s}.${b}`;
    for (let c = 0; c < C; c++) {
      const i = (c * 77) % C, // the classes' order is not the points'
        y = 1 - (2 * (i + 0.5)) / C,
        r = Math.sqrt(1 - y * y),
        lo = i * Math.PI * (3 - Math.sqrt(5));
      pts.set([r * Math.cos(lo), y, r * Math.sin(lo)], 3 * c);
      const s = Math.floor(((Math.atan2(pts[3 * c + 2], pts[3 * c]) + Math.PI) / (2 * Math.PI)) * 6) % 6,
        b = y > 0.33 ? 0 : y > -0.33 ? 1 : 2;
      nodes[25 + c] = `class ${c}`;
      paths[c] = c % 20 === 7 ? [0, 25 + c] : [0, 1 + s, 7 + 3 * s + b, 25 + c];
    }
    const GF = { points: pts },
      tree = { nodes, paths },
      blocked = new Set([3, 50, 101]);
    const atlas = (m, o) => ({ width: (c) => o + ((c * m) % 70) });

    // the build: the groups, then the ranges; the groups' atlas late; the same widths again; other widths
    tick = 1;
    const N = api.createNamer(GF, tree, blocked),
      A = atlas(37, 30),
      AG = atlas(53, 50);
    let asked = 0,
      steps = 0;
    const ga = (key, texts) => (asked++ < 2 ? null : ((AG.key = key), (AG.n = texts.length), AG));
    while (!(N.step(A, ga) && !N.NJ)) assert.ok(++steps < 10000, 'the build never ends');
    const R = N.NR;
    out.groups = N.GR.groups;
    out.key = [N.GR.key, AG.n, N.busy()];
    out.names = R.names;
    const A2 = atlas(37, 30);
    assert.equal(N.step(A2, ga), R, 'the same widths keep the ranges');
    const A3 = atlas(41, 44);
    let meanwhile = 0;
    while (N.step(A3, ga) === R) meanwhile++;
    while (N.NJ) N.step(A3, ga);
    const R2 = N.NR;
    out.names2 = R2.names;
    out.build = [steps > 3, meanwhile > 0, out.groups.length, R.names.length, R2.names.length];
    tick = 0;

    // the grid and the edge: far out, close in (segments off the window skipped), turned
    const Ln = rec(),
      V = api.make(Ln, GF);
    out.grid = [];
    out.gridN = [];
    for (const [zoom, W, H, dpr, a, b] of [
      [200, 900, 600, 1, 0, 0],
      [200, 1350, 900, 1.5, 0.4, -0.3],
      [1500, 900, 600, 2, 1.1, 0.7],
      [6000, 800, 800, 1, 2.3, -1.2],
    ]) {
      V.grid(zoom * dpr, { W, H, dpr, zoom, Rm: mul(rotX(b), rotY(a)), meanRad: 0.07 });
      out.grid.push(Ln.take());
      out.gridN.push(Ln.count);
    }

    // the placements: no ranges yet; zooming in while turning (hysteresis, ghosts under the overlays); still (placed
    // again without them once settled); the ranges for other widths; fades at frame gaps short and long
    const Sp = rec(),
      Sg = rec(),
      W = 1350,
      H = 900,
      dpr = 1.5;
    out.frames = [];
    out.shownN = [];
    const frame = (k, Rn, zoom, hyst, ov) => {
      t += [16, 50, 120, 250][k % 4];
      V.place({ W, H, dpr, zoom, Rm: mul(rotX(0.2 + 0.01 * k), rotY(0.05 * k)), meanRad: 0.07 }, zoom * dpr, ov, Rn, hyst, Sp, Sg);
      const s = V.state();
      out.frames.push([s, Sp.take(), Sg.take(), Rn ? [...Rn.kept] : null]);
      out.shownN.push(s.shown.length);
    };
    const panel = [[0, 0, 260, 600]],
      both = [
        [0, 0, 260, 600],
        [600, 0, 900, 80],
      ];
    frame(0, null, 100, true, panel);
    let k = 1;
    for (; k < 40; k++) frame(k, R, 60 * 1.08 ** k, true, k % 7 < 4 ? panel : both);
    const zs = 60 * 1.08 ** 39;
    for (; k < 44; k++) frame(39, R, zs, true, panel); // still, not yet settled
    for (; k < 50; k++) frame(39, R, zs, false, panel); // settled
    for (; k < 60; k++) frame(k, R2, zs / 1.2 ** (k - 50), true, both); // other widths, zooming out
    for (; k < 64; k++) frame(59, R2, zs / 1.2 ** 9, false, []);
  } finally {
    performance.now = now0;
  }
  const fix = {};
  for (const k of ['groups', 'key', 'names', 'names2', 'grid', 'frames']) fix[k] = sha(out[k]);
  for (const k of ['build', 'gridN', 'shownN']) fix[k] = out[k];
  return fix;
}

const rev = arg('--at'),
  got = run(rev ? at(rev) : await current());
if (arg('--print')) console.log(JSON.stringify(got));
else {
  // the scenario reaches what it is for
  assert.ok(got.build[0] && got.build[1] && got.build[2] > 3, `the build: ${got.build}`);
  assert.ok(Math.max(...got.shownN) > 10 && got.shownN[0] === 0, `names shown: ${got.shownN}`);
  assert.deepEqual(got, FIX);
  console.log(`globenames.js${rev ? ` (globeview.js at ${rev})` : ''}: all checks passed`);
}
