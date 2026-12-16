// Tests for tiles.js's pure part (tier shapes, slots, the views' sizes, the far-zoom pyramid's index). Run: node tests/tiles_test.mjs
import assert from 'node:assert/strict';
import {
  windowGrew,
  LAYER,
  tierShape,
  slotRect,
  createSlots,
  cellsAt,
  globeSizes,
  flatSizes,
  createPyrIndex,
  createTiles,
  bandWeight,
  BAND,
  decodeDepth,
  tkey,
  tij,
  ti,
  tj,
  capTier,
  FLAT_ROOM,
  GLOBE_ROOM,
  tileTable,
  tableRec,
  flatAddr,
  cellAddr,
  PREVIEW,
  PREV_ONLY,
  REFINED,
  RAW,
} from '../src/tiles.js';

const near = (a, b, tol, what) =>
  assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} is not within ${tol} of ${b}`);
const pick = (o, ...ks) => Object.fromEntries(ks.map((k) => [k, o[k]]));

// a tier's shape: slots of px + 2 (the border), as many to a layer as fit in LAYER, no wider than the slots need
assert.equal(LAYER, 2064);
assert.deepEqual(tierShape(256, 900), {
  px: 256,
  step: 258,
  per: 8,
  side: 2064,
  layers: 15,
  cap: 960,
  bytes: 255605760,
});
assert.deepEqual(pick(tierShape(16, 51984), 'per', 'side', 'layers'), {
  per: 114,
  side: 2052,
  layers: 4,
});
assert.deepEqual(pick(tierShape(32, 14400), 'per', 'side', 'layers'), {
  per: 60,
  side: 2040,
  layers: 4,
});
assert.deepEqual(pick(tierShape(64, 7688), 'per', 'side', 'layers'), {
  per: 31,
  side: 2046,
  layers: 8,
});
assert.deepEqual(pick(tierShape(16, 163906), 'layers', 'cap'), { layers: 13, cap: 168948 });
assert.deepEqual(pick(tierShape(16, 10306), 'per', 'side', 'layers'), {
  per: 102,
  side: 1836,
  layers: 1,
});
assert.deepEqual(pick(tierShape(8, 655426), 'per', 'side', 'layers', 'cap'), {
  per: 206,
  side: 2060,
  layers: 16,
  cap: 678976,
});
assert.deepEqual(pick(tierShape(64, 170), 'per', 'side', 'layers', 'cap'), {
  per: 14,
  side: 924,
  layers: 1,
  cap: 196,
});

// a switch of stored size fades across a band below its switch point (the size it switches from, where that size would
// start to be magnified): the larger copy's weight goes from 0 at at / band to 1 at the switch point, a half at
// at / sqrt(band), smoothly and steadily (in log scale: zooming in and out alike)
{
  assert.equal(BAND, 1.5625);
  near(bandWeight(64 / 1.25, 64), 0.5, 1e-12, 'halfway, in log scale');
  for (const s of [10, 40.9, 40.95])
    assert.equal(bandWeight(s, 64), 0, `below the band (from 64 / BAND = 40.96): ${s}`);
  for (const s of [64, 64.1, 1e4])
    assert.equal(bandWeight(s, 64), 1, `at and above the switch point: ${s}`);
  near(bandWeight(51.2 / 1.1, 64) + bandWeight(51.2 * 1.1, 64), 1, 1e-12, 'symmetric in log scale');
  let last = 0;
  for (let s = 41.5; s < 64; s += 0.5) {
    const w = bandWeight(s, 64);
    assert.ok(w > last && w < 1);
    assert.ok(w - last < 0.08, `no jump at ${s}`);
    last = w;
  }
  near(bandWeight(32 / Math.SQRT2, 32, 2), 0.5, 1e-12, 'another band');
  assert.equal(bandWeight(16, 32, 2), 0);
}

// how deep a tile is decoded: the shallowest stage at least the size it is drawn from; without heads, the full decode
{
  const D = [32, 64, 256];
  assert.deepEqual(
    [8, 16, 32, 64, 256].map((px) => decodeDepth(px, D)),
    [32, 32, 32, 64, 256],
  );
  assert.deepEqual(
    [16, 64, 256].map((px) => decodeDepth(px, [256])),
    [256, 256, 256],
  );
  assert.equal(decodeDepth(256, [32, 64, 128, 256]), 256);
  assert.equal(decodeDepth(100, [32, 64, 128, 256]), 128);
  assert.equal(decodeDepth(512, D), 256, 'never past the full decode');
}

// a slot's corner, border included, row-major within a layer
const S256 = tierShape(256, 900);
assert.deepEqual(slotRect(S256, 0), { x: 0, y: 0, layer: 0 });
assert.deepEqual(slotRect(S256, 9), { x: 258, y: 258, layer: 0 });
assert.deepEqual(slotRect(S256, 63), { x: 1806, y: 1806, layer: 0 });
assert.deepEqual(slotRect(S256, 64), { x: 0, y: 0, layer: 1 });

// ring: a full store reuses its oldest slot, and the tile that held it is evicted
{
  const gone = [],
    s = createSlots(4, (k) => gone.push(k));
  for (const [i, k] of ['a', 'b', 'c', 'd'].entries()) {
    assert.equal(s.take(k), i);
    assert.equal(s.commit(k, i), true);
  }
  assert.equal(s.size, 4);
  assert.equal(s.cap, 4);
  assert.deepEqual([...s.keys()], ['a', 'b', 'c', 'd']);
  assert.equal(s.take('e'), 0);
  assert.deepEqual(gone, ['a']);
  assert.equal(s.has('a'), false);
  assert.equal(s.commit('e', 0), true);
  assert.equal(s.slotOf('e'), 0);
  assert.equal(s.size, 4);
}
// pending reuse: a slot taken again before its first tile's fence never shows the first tile
{
  const gone = [],
    s = createSlots(2, (k) => gone.push(k));
  assert.equal(s.take('a'), 0);
  assert.equal(s.take('b'), 1);
  assert.equal(s.take('c'), 0);
  assert.equal(s.commit('a', 0), false);
  assert.equal(s.commit('c', 0), true);
  assert.equal(s.has('a'), false);
  assert.deepEqual(gone, []); // a was never shown, so nothing was evicted
}
// the change count (a store's S.changed; the views draw again when it moves): every commit, drop, eviction and clear,
// not a take, a cancel or a failed commit; and the pyramid index's on every mark and clear
{
  let n = 0;
  const s = createSlots(
      1,
      () => {},
      () => 0,
      { changed: () => n++ },
    ),
    at = [];
  s.take('a');
  at.push(n);
  s.commit('a', 0);
  at.push(n);
  s.take('b');
  at.push(n);
  s.commit('a', 0);
  at.push(n); // b's take evicts a
  s.cancel('b', 0);
  at.push(n);
  s.take('c');
  s.commit('c', 0);
  at.push(n);
  s.drop('c');
  at.push(n);
  s.drop('c');
  at.push(n);
  s.clear();
  at.push(n);
  assert.deepEqual(at, [0, 1, 2, 2, 2, 3, 4, 4, 5]);
  const I = createPyrIndex({ pages: 4 }),
    c0 = I.changed;
  I.cells(0, 0, 2, 1);
  assert.equal(I.changed, c0);
  I.mark(0, 0, 2);
  assert.equal(I.changed, c0 + 1);
  I.clear();
  assert.equal(I.changed, c0 + 2);
}
// the store pass, on a device that only counts: a sink encodes nothing to a slot that is no longer its own take's, and
// nothing to a pyramid square read from such a slot
{
  const passes = [],
    pass = {
      setPipeline() {},
      setBindGroup() {},
      setViewport() {},
      setScissorRect() {},
      setVertexBuffer() {},
      draw() {},
      end() {},
    };
  const enc = {
      beginRenderPass: (d) => {
        passes.push(d);
        return pass;
      },
      finish: () => ({}),
    },
    tex = () => ({
      createView: (d) => ({ ...d }),
      destroy() {
        this.gone = true;
      },
    });
  const dev = {
    createShaderModule: () => ({}),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBuffer: () => ({}),
    createBindGroup: () => ({}),
    createTexture: tex,
    createCommandEncoder: () => enc,
    queue: { writeBuffer() {}, submit() {} },
  };
  const T = createTiles(dev),
    S = T.store([
      { name: '256', px: 256, slots: 1 },
      { name: '16', px: 16, slots: 4 },
    ]),
    [t, t16] = S.tiers,
    srcs = [{ buffer: {}, w: 256 }];
  const a = t.take('a'),
    ta = t.target(a),
    sinkA = T.sink([ta]); // a refine takes its slot, and is held
  const b = t.take('b'),
    tb = t.target(b),
    sinkB = T.sink([tb]);
  assert.equal(b, a); // the ring comes round to it
  assert.equal(sinkB.encode(enc, srcs), true);
  assert.equal(passes.length, 1);
  assert.equal(t.commit('b', b, tb.gen), true);
  assert.equal(sinkA.encode(enc, srcs), false, 'a sink wrote a slot that another tile had taken');
  assert.equal(passes.length, 1);
  assert.equal(t.commit('a', a, ta.gen), false);
  assert.equal(t.slotOf('b'), b);
  // two targets, one lost: the other is still written
  const c = t.take('c'),
    tc = t.target(c),
    c16 = t16.take('c'),
    tc16 = t16.target(c16),
    sinkC = T.sink([tc16, tc]);
  t.take('d');
  assert.equal(sinkC.encode(enc, srcs), true);
  assert.equal(passes.length, 2);
  assert.equal(t16.commit('c', c16, tc16.gen), true);
  assert.equal(t.commit('c', c, tc.gen), false);
  // a pyramid square is read from the tile's own copy: not encoded when that copy was not
  const P = T.pyramid({ pages: 16 }),
    cells = P.index.cells(0, 0, 2, 1);
  const e = t16.take('e'),
    te = t16.target(e),
    sinkE = T.sink([te, ...P.targets(cells, te)]);
  t16.clear();
  passes.length = 0;
  assert.equal(sinkE.encode(enc, srcs), false);
  assert.equal(passes.length, 0);
  // targets given as a function are taken when the store pass is encoded, and not at all for a result no longer wanted
  let asked = 0;
  const late = () => {
    asked++;
    return [t16.target(t16.take('f'))];
  };
  assert.equal(T.sink(late, () => false).encode(enc, srcs), false);
  assert.equal(asked, 0);
  assert.equal(T.sink(late).encode(enc, srcs), true);
  assert.equal(asked, 1);
  assert.equal(passes.length, 1);
  // a store whose larger build did not fit: shed() leaves no failed texture in use, and the tiers that fitted stay
  const old = S.tier('256'),
    kept = S.tier('16'),
    fresh = S.resize([
      { name: '256', px: 256, slots: 100 },
      { name: '16', px: 16, slots: 4 },
    ]);
  assert.deepEqual(
    fresh.map((x) => x.name),
    ['256'],
  );
  assert.equal(old.dead, true);
  for (const x of fresh) x.bad = true;
  const v = S.version;
  assert.equal(S.shed(), true);
  assert.equal(fresh[0].dead, true);
  assert.equal(fresh[0].tex.gone, true);
  assert.equal(S.tier('256').cap, 1);
  assert.equal(S.tier('256').bad, false);
  assert.equal(S.tier('16'), kept);
  assert.ok(S.version > v);
  assert.equal(S.shed(), false);
}
// eviction passes over what is on screen: a slot drawn in the last frames (seen, by the store's frame count) is not
// taken while any other slot exists, nor is one still awaiting its fence
{
  let frame = 0;
  const N = 8,
    gone = [],
    s = createSlots(
      N,
      (k) => gone.push(k),
      () => frame,
    );
  for (let i = 0; i < N; i++) assert.equal(s.commit(i, s.take(i)), true);
  frame = 10;
  const drawn = [0, 1, 5];
  for (const i of drawn) s.seen(s.slotOf(i));
  const got = [];
  for (let i = 0; i < N - drawn.length; i++) {
    const k = 'n' + i,
      q = s.take(k);
    got.push(q);
    assert.equal(s.commit(k, q), true);
  }
  assert.deepEqual(got, [2, 3, 4, 6, 7], 'a new tile took a slot that was on screen');
  assert.deepEqual(gone, [2, 3, 4, 6, 7]);
  for (const i of drawn) assert.equal(s.has(i), true);
  // every slot drawn lately: the plain ring, from where it was; a tile just made counts as drawn, and a take in flight is kept
  frame = 11;
  for (let q = 0; q < N; q++) s.seen(q);
  assert.equal(s.take('x'), 0);
  assert.equal(s.take('y'), 1);
  assert.equal(s.commit('x', 0), true);
  assert.equal(s.commit('y', 1), true);
  // a slot not drawn for a few frames is taken again; one drawn since is not
  frame = 20;
  s.seen(3);
  assert.equal(s.take('z'), 2);
  assert.equal(s.take('z2'), 4);
  assert.equal(s.has('n1'), true);
  frame = 30;
  assert.deepEqual(
    ['o0', 'o1', 'o2', 'o3', 'o4'].map((k) => s.take(k)),
    [5, 6, 7, 0, 1],
  );
  assert.equal(s.take('o5'), 3); // 2 is z's, not drawn but awaiting its fence: passed over while another slot exists
  s.clear();
  assert.equal(s.take('w'), 4); // a clear forgets what was drawn and who waits: the ring carries on
}
// ownership: each take has its own number for the slot (gen), and only the latest take of a slot owns it, the same
// tile's takes included: an earlier one neither writes there (owns) nor commits nor cancels
{
  const s = createSlots(1);
  const a = s.take('a'),
    ga = s.gen(a);
  assert.equal(s.owns(a, ga), true);
  const b = s.take('b'),
    gb = s.gen(b);
  assert.equal(b, a);
  assert.equal(s.owns(a, ga), false);
  assert.equal(s.owns(b, gb), true);
  assert.equal(s.commit('a', a, ga), false);
  s.cancel('a', a, ga);
  assert.equal(s.owns(b, gb), true);
  assert.equal(s.commit('b', b, gb), true);
  assert.equal(s.owns(b, gb), false); // shown: no longer to be written
  const a1 = s.take('a'),
    g1 = s.gen(a1),
    a2 = s.take('a'),
    g2 = s.gen(a2);
  assert.equal(a1, a2); // one tile, taken twice
  assert.equal(s.owns(a1, g1), false);
  assert.equal(s.commit('a', a1, g1), false);
  s.cancel('a', a1, g1);
  assert.equal(s.owns(a2, g2), true);
  assert.equal(s.commit('a', a2, g2), true);
  assert.equal(s.slotOf('a'), a2);
  const c = s.take('c'),
    gc = s.gen(c);
  s.clear();
  assert.equal(s.owns(c, gc), false); // nor after a clear
}
// remake: a tile made again takes a fresh slot, keeps showing its old one until the commit, then frees it
{
  const gone = [],
    s = createSlots(4, (k) => gone.push(k));
  assert.equal(s.take('a'), 0);
  assert.equal(s.commit('a', 0), true);
  assert.equal(s.take('a'), 1);
  assert.equal(s.slotOf('a'), 0);
  assert.equal(s.commit('a', 1), true);
  assert.equal(s.slotOf('a'), 1);
  assert.equal(s.size, 1);
  assert.equal(s.take('x'), 0);
  assert.deepEqual(gone, []);
  assert.equal(s.has('a'), true);
}
// cancel frees a pending slot; drop frees a shown one; clear forgets everything, takes in flight included
{
  const s = createSlots(4);
  const p = s.take('a');
  s.cancel('a', p);
  assert.equal(s.take('b'), p);
  assert.equal(s.commit('b', p), true);
  s.drop('b');
  assert.equal(s.has('b'), false);
  assert.equal(s.take('c'), p);
  const q = s.take('d');
  assert.equal(s.commit('d', q), true);
  s.clear();
  assert.equal(s.commit('c', p), false);
  assert.equal(s.size, 0);
  assert.equal(s.has('d'), false);
  s.cancel('c', p); // a cancel after a clear frees nothing twice
  const t0 = s.take('e'),
    t1 = s.take('f');
  assert.notEqual(t0, t1);
}

// the globe
assert.deepEqual([5, 6, 7, 8].map(cellsAt), [10242, 40962, 163842, 655362]);
const slots = (z) => z.tiers.map((t) => t.slots),
  names = (z) => z.tiers.map((t) => t.name);
for (const [W, H] of [
  [1600, 1000],
  [3840, 2160],
]) {
  for (const [level, small, n] of [
    [5, '16', 10306],
    [6, '16', 41026],
    [7, '16', 163906],
    [8, '8', 655426],
  ]) {
    const z = globeSizes({ level, W, H });
    assert.equal(z.cells, cellsAt(level));
    assert.deepEqual(names(z), [small, '32', '64', '128', '256', 'r' + small, 'r32']);
    const s32 = Math.min(14400, cellsAt(level));
    assert.deepEqual(
      slots(z),
      [
        n,
        s32,
        W > 2000 ? 7688 : 5065,
        W > 2000 ? 6528 : 1331,
        W > 2000 ? 512 : 367,
        Math.min(25992, n),
        s32,
      ],
      `level ${level} at ${W}`,
    ); // the last two: the previews' raw colouring (smallest and 32 px)
    assert.deepEqual(
      z.tiers.map((t) => t.px),
      [+small, 32, 64, 128, 256, +small, 32],
    );
  }
}
// with the tile table: 36 bytes a cell (tableRec(7) * 4)
for (const [level, mib] of [
  [5, 403.1],
  [6, 510.8],
  [7, 676.5],
  [8, 788.9],
])
  near(globeSizes({ level, W: 1600, H: 1000 }).mib, mib, 0.1, `globe level ${level} MiB`);
// 32 px holds the cells in view at the smallest size's px a cell, 64 px those at 32, 128 at 64, 256 at 128
assert.deepEqual(
  slots(globeSizes({ level: 7, W: 800, H: 600 })).slice(1, 5),
  [6047, 1582, 432, 127],
);
assert.deepEqual(
  slots(globeSizes({ level: 7, W: 800, H: 600, screens: 1 })).slice(1, 5),
  [3024, 791, 216, 64],
);
assert.deepEqual(
  slots(globeSizes({ level: 8, W: 800, H: 600, screens: 1 })).slice(1, 5),
  [7200, 791, 216, 64],
); // level 8: 32 px from 8 px a cell
// the fixed ceilings scale with the screenfuls, so that where they bind (a 1600 x 1000 window already) one screenful still
// asks for less than two: the memory fit's fallback (map.html: tries 2, then 1) is a real one
{
  const one = globeSizes({ level: 7, W: 1600, H: 1000, screens: 1 }),
    two = globeSizes({ level: 7, W: 1600, H: 1000 });
  assert.deepEqual(slots(one).slice(1, 5), [7200, 2533, 666, 184]);
  assert.deepEqual(slots(two).slice(1, 5), [14400, 5065, 1331, 367]);
  assert.ok(one.mib < two.mib - 100, `one screenful ${one.mib} MiB, two ${two.mib}`);
  near(one.mib, 472.8, 0.1, 'globe level 7, one screenful');
}
assert.deepEqual(
  slots(globeSizes({ level: 7, W: 1600, H: 1000, small: true })).slice(1, 5),
  [7200, 1922, 1331, 128],
);
assert.ok(
  globeSizes({ level: 7, W: 1170, H: 2532, small: true, screens: 1 }).tiers.every((t) =>
    Number.isInteger(t.slots),
  ),
  'whole slots',
);

// the flat map
const f = (o) => {
  const z = flatSizes(o);
  return { slots: slots(z), pages: z.pages, mib: z.mib };
};
assert.deepEqual(names(flatSizes({ W: 1600, H: 1000 })), [
  '16',
  '32',
  '64',
  '128',
  '256',
  'r16',
  'r32',
]); // the raw tiers: the previews' raw colouring, with the slots of 16 and 32
// each size holds the tiles on screen at the fewest device px a tile it is drawn at: the size below's px (16 for 16 and 32)
let z = f({ W: 1600, H: 1000 });
assert.deepEqual(z.slots, [13158, 13158, 3458, 952, 285, 13158, 13158]);
assert.equal(z.pages, 144);
near(z.mib, 552.9, 0.1, 'flat MiB');
// (the ceilings scale with the screenfuls, as the globe's)
z = f({ W: 1600, H: 1000, screens: 1 });
assert.deepEqual(z.slots, [6579, 6579, 1729, 476, 143, 6579, 6579]);
assert.equal(z.pages, 80);
near(z.mib, 284.3, 0.1, 'flat MiB, one screenful');
z = f({ W: 3840, H: 2160 });
assert.deepEqual(z.slots, [51984, 14400, 7688, 4433, 900, 51984, 14400]);
assert.equal(z.pages, 384);
near(z.mib, 1301.1, 0.1, 'flat MiB at the caps');
z = f({ W: 3840, H: 2160, screens: 1 });
assert.deepEqual(z.slots, [25992, 7200, 3844, 2217, 450, 25992, 7200]);
assert.equal(z.pages, 256);
near(z.mib, 722.7, 0.1, 'flat MiB at 4K, one screenful');
z = f({ W: 3840, H: 2160, small: true });
assert.deepEqual(z.slots, [25992, 7200, 3844, 1800, 300, 25992, 7200]);
assert.equal(z.pages, 96);
// The 128 px size never takes slots from the 256 px store. In large windows and on a phone the
// 256 px store holds at least what it held at ac5a01b (flat 900, small 300; globe 900 at level 7: 512, small 128), so no
// zoom that drew 256 px then draws less now.
for (const [W, H, small, was] of [
  [3200, 2000, false, [900, 512]],
  [3840, 2160, false, [900, 512]],
  [1170, 2532, true, [300, 128]],
]) {
  const s256 = (z) => z.tiers.find((t) => t.name === '256').slots;
  assert.ok(
    s256(flatSizes({ W, H, small })) >= was[0],
    `flat at ${W} x ${H}: the 256 px store holds ${s256(flatSizes({ W, H, small }))}, ${was[0]} at ac5a01b`,
  );
  assert.ok(
    s256(globeSizes({ level: 7, W, H, small })) >= was[1],
    `globe at ${W} x ${H}: the 256 px store holds ${s256(globeSizes({ level: 7, W, H, small }))}, ${was[1]} at ac5a01b`,
  );
}
// In a 1600 x 1000 CSS window (a canvas of 1600 x 947 at pixel ratio 1, 3200 x 1894 at 2) the
// stores, the flat map's with its table (map.html: flatAt; 512 x 512 records of tableRec words), at two screenfuls and at
// one (ac5a01b: flat 617.65 and 1,019.02 MiB, the globe 526.23 at level 7 in both), and one screenful less than two.
for (const [r, two, one, gtwo, gone] of [
  [1, 528.67, 292.53, 660.48, 472.77],
  [2, 1237.6, 638.68, 972.97, 621.03],
]) {
  const W = 1600 * r,
    H = 947 * r,
    fl = (screens) => flatSizes({ W, H, screens }).mib + (512 * 512 * 4 * tableRec(7)) / 2 ** 20;
  near(fl(2), two, 0.01, `flat at ratio ${r}, two screenfuls`);
  near(fl(1), one, 0.01, `flat at ratio ${r}, one screenful`);
  const gl = (screens) => globeSizes({ level: 7, W, H, screens }).mib;
  near(gl(2), gtwo, 0.01, `globe at ratio ${r}, two screenfuls`);
  near(gl(1), gone, 0.01, `globe at ratio ${r}, one screenful`);
  assert.ok(fl(1) < fl(2) && gl(1) < gl(2), `ratio ${r}: one screenful less than two`);
}

// the far-zoom pyramid's index: blocks of 512 x 512 tiles, each level's 512 px pages handed out from a fixed number
const cell = (c) => pick(c, 'page', 'x', 'y', 'p', 'fresh');
{
  const I = createPyrIndex({ pages: 384 });
  const a = I.cells(0, 0, 2, 1);
  assert.deepEqual(
    a.map((c) => c.p),
    [8, 4, 2, 1],
  );
  assert.ok(a.every((c) => c.x === 0 && c.y === 0 && c.fresh));
  assert.equal(new Set(a.map((c) => c.page)).size, 4);
  assert.ok(a.every((c) => c.held()));
  const b = I.cells(1, 0, 2, 1); // the next tile: the same pages, one tile along at each level
  assert.deepEqual(
    b.map((c) => c.page),
    a.map((c) => c.page),
  );
  assert.deepEqual(
    b.map((c) => c.x),
    [8, 4, 2, 1],
  );
  assert.ok(b.every((c) => c.y === 0 && !c.fresh));
  const c = I.cells(64, 0, 2, 1); // 64 tiles along: another page at 8 px a tile only
  assert.deepEqual(
    c.map((q) => q.fresh),
    [true, false, false, false],
  );
  assert.ok(!a.some((q) => q.page === c[0].page));
  assert.deepEqual(cell(c[1]), { page: a[1].page, x: 256, y: 0, p: 4, fresh: false });
  // made is said at the fence: until then the tile counts as not made
  assert.equal(I.madeAt(0, 0), 0);
  I.mark(0, 0, 2);
  assert.equal(I.madeAt(0, 0), 2);
  assert.equal(I.madeAt(1, 0), 0);
  assert.equal(I.cells(0, 0, 1, 2), null); // a decoded tile is never replaced by a latent preview
  assert.equal(I.blockAt(0, 0), I.blocks.values().next().value);
  assert.equal(I.blockAt(-1, 0), undefined);
  I.mark(-1, 0, 2);
  assert.equal(I.blocks.size, 1); // a block that is not held is not made by a mark
  // drawing: one quad a page, from the level with the smallest tiles at least s px
  let q = I.quads(8, 0, 63, 0, 63, 3);
  assert.equal(q.length, 1);
  assert.deepEqual(pick(q[0], 'page', 'sx', 'sy', 'sw', 'ci', 'cj', 'n'), {
    page: a[0].page,
    sx: 0,
    sy: 0,
    sw: 512,
    ci: 0,
    cj: 0,
    n: 64,
  });
  assert.equal(I.blockAt(0, 0).drawn, 3);
  q = I.quads(1, 0, 511, 0, 511, 3);
  assert.equal(q.length, 1);
  assert.deepEqual(pick(q[0], 'page', 'sw', 'n'), { page: a[3].page, sw: 512, n: 512 });
  assert.equal(I.quads(1, 0, 511, 0, 511).length, 1);
  assert.equal(I.blockAt(0, 0).drawn, 3); // without a frame (the minimap) nothing is touched
  assert.equal(I.quads(8, 1024, 1087, 0, 63, 3).length, 0); // no block there
  I.clear();
  assert.equal(I.blocks.size, 0);
  assert.equal(I.madeAt(0, 0), 0);
  assert.ok(I.cells(0, 0, 2, 4).every((c) => c.fresh));
  assert.ok(!a[0].held()); // a cell from before the clear no longer holds its page
}
// full: the coarsest levels come first, the finest go without and are drawn from a coarser one
{
  const I = createPyrIndex({ pages: 2 });
  const a = I.cells(0, 0, 2, 1);
  assert.deepEqual(
    a.map((c) => c.p),
    [2, 1],
  );
  const q = I.quads(8, 0, 63, 0, 63, 2);
  assert.equal(q.length, 1);
  assert.deepEqual(pick(q[0], 'page', 'sx', 'sy', 'sw'), {
    page: a[0].page,
    sx: 0,
    sy: 0,
    sw: 128,
  });
  assert.deepEqual(pick(I.quads(8, 64, 127, 64, 127, 2)[0], 'sx', 'sy', 'sw'), {
    sx: 128,
    sy: 128,
    sw: 128,
  }); // the next 64 tiles: the next part of that page
}
// eviction: the least recently drawn block gives up its pages, but never one drawn in the last 4 frames
for (const [drawnAt, stays] of [
  [1, false],
  [9, true],
]) {
  const I = createPyrIndex({ pages: 10 });
  const a = I.cells(0, 0, 2, 1);
  assert.equal(a.length, 4);
  I.mark(0, 0, 2);
  I.quads(1, 0, 511, 0, 511, drawnAt);
  const got = [];
  for (const i of [512, 576, 640, 704, 768]) {
    const c = I.cells(i, 0, 2, 10);
    got.push(c.map((q) => q.p).join());
    I.mark(i, 0, 2);
  }
  assert.equal(I.blocks.has(I.blockAt(512, 0).k), true);
  assert.equal(I.madeAt(0, 0), stays ? 2 : 0, `block (0, 0) drawn at frame ${drawnAt}`);
  assert.equal(a[3].held(), stays); // its coarsest page is its own while it stays
  // while it stays, block (1, 0)'s finest levels go without, and its coarse ones take the other block's finest page
  if (stays) {
    assert.deepEqual(got, ['8,4,2,1', '8,4,2,1', '4,2,1', '4,2,1', '2,1']);
    assert.equal(a[0].held(), false);
    assert.equal(I.quads(8, 0, 63, 0, 63, 10)[0].page, a[1].page);
  } else assert.deepEqual(got, ['8,4,2,1', '8,4,2,1', '8,4,2,1', '8,4,2,1', '4,2,1']); // the last: no page is free, and its own block is the only one left
}

// one numeric key for a flat-map tile, and its inverse
for (const [i, j] of [
  [0, 0],
  [-1, -1],
  [5, -7],
  [2 ** 25 - 1, -(2 ** 25 - 1)],
  [123456, -654321],
])
  assert.deepEqual(tij(tkey(i, j)), [i, j], `tkey round trip ${i},${j}`);
// ti, tj: tij's two numbers, each alone (no array)
for (let n = 0; n < 2000; n++) {
  const i = ((n * 7919) % 4001) - 2000 + (n % 3 ? 0 : 2 ** 25 - 2001),
    j = ((n * 104729) % 4001) - 2000 - (n % 5 ? 0 : 2 ** 25 - 2001),
    k = tkey(i, j);
  assert.deepEqual([ti(k), tj(k)], tij(k), `ti, tj of ${i},${j}`);
  assert.deepEqual([ti(k), tj(k)], [i, j]);
}

// ---- the cap fallback ----
assert.deepEqual([FLAT_ROOM, GLOBE_ROOM], [0.9, 0.8]);
{
  const caps = [Infinity, 4000, 1000, 250];
  for (const room of [FLAT_ROOM, GLOBE_ROOM]) {
    assert.equal(capTier(3, room * 250, caps, room), 3, 'exactly room * cap still fits');
    assert.equal(capTier(3, Math.floor(room * 250) + 1, caps, room), 2, 'one more does not');
    assert.equal(capTier(3, room * 1000 + 1, caps, room), 1);
    assert.equal(capTier(3, 1e9, caps, room), 0, 'tier 0 holds everything');
    assert.equal(capTier(3, 1e9, [10, 10, 10, 10], room), 0, 'stops at 0 whatever its cap');
    assert.equal(capTier(0, 1e9, [10], room), 0);
    assert.equal(capTier(1, room * 1000 + 1, caps, room), 1, 'never steps up');
    // as the loop it replaces, for every tier and count
    for (let t = 0; t < caps.length; t++)
      for (let n = 0; n <= 4200; n += 7) {
        let w = t;
        while (w > 0 && n > room * caps[w]) w--;
        assert.equal(capTier(t, n, caps, room), w, `capTier(${t}, ${n}) at ${room}`);
      }
  }
  // 225 fits a cap of 250 on the flat map (0.9) and not on the globe (0.8)
  assert.deepEqual([capTier(3, 225, caps, FLAT_ROOM), capTier(3, 225, caps, GLOBE_ROOM)], [3, 2]);
  // The globe's shader has the rule in whole numbers (globeview.js: n * 100 > cap * ROOM100): the same answer
  const R = Math.round(GLOBE_ROOM * 100);
  assert.equal(R / 100, GLOBE_ROOM, 'GLOBE_ROOM is a whole number of hundredths');
  for (let cap = 1; cap <= 20000; cap++)
    for (let n = Math.floor(0.8 * cap) - 1; n <= Math.floor(0.8 * cap) + 2; n++)
      if ((n > GLOBE_ROOM * cap) !== (n * 100 > cap * R)) assert.fail(`shader's rule differs at n ${n}, cap ${cap}`);
  for (const cap of [65536, 262144, 1048576, 1048575, 999999, 40000000])
    for (let n = Math.floor(0.8 * cap) - 2; n <= Math.floor(0.8 * cap) + 2; n++)
      assert.equal(n > GLOBE_ROOM * cap, n * 100 > cap * R, `shader's rule at n ${n}, cap ${cap}`);
}

// ---- the table: one record per tile, its slot in every tier and its state bits ----
assert.deepEqual([PREVIEW, PREV_ONLY, REFINED, RAW], [1, 2, 4, 8]);
assert.deepEqual(cellAddr(77), [77, 1]);
const FLAT = 512 * 512;
// (a) a flat tile's record: entry (j & 511) * 512 + (i & 511), its tag, slot + 1 per tier; another tile of that entry reads nothing
{
  const T = tileTable(FLAT, 6, flatAddr),
    k = tkey(5, -7),
    [e, tag] = flatAddr(k);
  assert.equal(e, 505 * 512 + 5);
  assert.equal(tag, 1 + 65535);
  assert.equal(T.show(k, 2, 40), undefined);
  assert.equal(T.words.length, FLAT * 8);
  assert.equal(T.words[e * 8], tag);
  assert.equal(T.words[e * 8 + 2 + 2], 41);
  assert.equal(T.slotOf(k, 2), 40);
  assert.equal(T.slotOf(k, 0), undefined);
  assert.equal(T.slotOf(tkey(5 + 512, -7), 2), undefined);
  // every tile's tag is a nonzero u32, those of the block just below and left of the origin included
  for (const [i, j] of [
    [-1, -1],
    [-512, -512],
    [0, 0],
    [511, 511],
    [-(2 ** 24), 2 ** 24 - 1],
  ]) {
    const U = tileTable(FLAT, 6, flatAddr),
      kk = tkey(i, j),
      [, t] = flatAddr(kk);
    assert.ok(t >= 1 && t < 2 ** 32, `tag of ${i},${j}: ${t}`);
    U.show(kk, 0, 9);
    assert.equal(U.slotOf(kk, 0), 9, `record of ${i},${j}`);
  }
}
// (b) hide: of one tier of two leaves the other and the flags; of the last clears the tag and the flags
{
  const T = tileTable(FLAT, 6, flatAddr),
    k = tkey(3, 4),
    o = flatAddr(k)[0] * 8;
  T.show(k, 0, 1);
  T.show(k, 3, 2);
  T.flag(k, PREVIEW, true);
  T.hide(k, 0);
  assert.equal(T.slotOf(k, 0), undefined);
  assert.equal(T.slotOf(k, 3), 2);
  assert.equal(T.flagOf(k, PREVIEW), true);
  assert.ok(T.words[o] > 0);
  T.hide(k, 3);
  assert.equal(T.words[o], 0);
  assert.equal(T.words[o + 1], 0);
  assert.equal(T.flagOf(k, PREVIEW), false);
  T.hide(k, 3); // nothing left to hide: nothing happens
}
// (c) a stranger: another tile shown where a record sits takes the entry, and the first is returned, with none of its slots left
{
  const T = tileTable(FLAT, 6, flatAddr),
    k = tkey(5, -7),
    x = tkey(5 + 512, -7);
  T.show(k, 2, 40);
  T.flag(k, RAW, true);
  assert.equal(T.show(x, 0, 3), k);
  assert.equal(T.slotOf(k, 2), undefined);
  assert.equal(T.slotOf(x, 0), 3);
  assert.equal(T.slotOf(x, 2), undefined);
  assert.equal(T.flagOf(x, RAW), false);
  assert.equal(T.show(x, 1, 4), undefined); // its own record: no stranger
}
// (d) flags round-trip; a flag set on a tile with no record reads false and writes nothing
{
  const T = tileTable(FLAT, 6, flatAddr),
    k = tkey(-3, 9);
  T.show(k, 1, 0);
  T.flag(k, REFINED, true);
  T.flag(k, PREV_ONLY, true);
  assert.equal(T.flagOf(k, REFINED), true);
  assert.equal(T.flagOf(k, PREV_ONLY), true);
  assert.equal(T.flagOf(k, PREVIEW), false);
  T.flag(k, REFINED, false);
  assert.equal(T.flagOf(k, REFINED), false);
  assert.equal(T.flagOf(k, PREV_ONLY), true);
  const n = tkey(100, 100);
  T.flag(n, PREVIEW, true);
  assert.equal(T.flagOf(n, PREVIEW), false);
  assert.equal(T.words[flatAddr(n)[0] * 8 + 1], 0);
  assert.equal(T.flagOf(tkey(-3 + 512, 9), PREV_ONLY), false); // another tile of the entry
}
// (e) createSlots with an index: set only at a commit; delete when a shown tile loses its slot (an eviction by take, a drop)
{
  const log = [],
    m = new Map(),
    index = {
      get: (k) => m.get(k),
      set: (k, s) => {
        log.push(['set', k]);
        m.set(k, s);
      },
      delete: (k) => {
        log.push(['delete', k]);
        m.delete(k);
      },
      clear: () => {
        log.push(['clear']);
        m.clear();
      },
    };
  const s = createSlots(
    2,
    () => {},
    () => 0,
    { index },
  );
  const a = s.take('a');
  assert.deepEqual(log, [], 'set at take');
  assert.equal(s.commit('a', a, s.gen(a)), true);
  assert.deepEqual(log, [['set', 'a']]);
  const b = s.take('b');
  s.commit('b', b);
  log.length = 0;
  const c = s.take('c');
  assert.deepEqual(log, [['delete', 'a']], 'an eviction by take');
  log.length = 0;
  s.cancel('c', c);
  assert.deepEqual(log, [], 'a cancelled take');
  s.drop('b');
  assert.deepEqual(log, [['delete', 'b']], 'a drop');
  log.length = 0;
  const d1 = s.take('d');
  s.commit('d', d1);
  const d2 = s.take('d');
  s.commit('d', d2);
  assert.deepEqual(
    log,
    [
      ['set', 'd'],
      ['set', 'd'],
    ],
    'a second commit',
  );
  assert.equal(s.slotOf('d'), d2);
  assert.equal(s.size, 1);
}
// (f) keys() and size, with and without an index, are what a Map of the shown tiles says after 1,000 random calls
for (const withIndex of [false, true]) {
  let seed = 12345;
  const rnd = (n) => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return Math.floor((seed / 2147483648) * n);
  };
  const ref = new Map(),
    m = new Map(),
    index = withIndex
      ? {
          get: (k) => m.get(k),
          set: (k, s) => m.set(k, s),
          delete: (k) => m.delete(k),
          clear: () => m.clear(),
        }
      : undefined;
  let frame = 0;
  const s = createSlots(
      8,
      (k) => ref.delete(k),
      () => frame,
      withIndex ? { index } : {},
    ),
    pending = [];
  for (let n = 0; n < 1000; n++) {
    frame += rnd(3);
    const op = rnd(4),
      k = rnd(20);
    if (op === 0) {
      const q = s.take(k);
      pending.push([k, q, s.gen(q)]);
    } else if (op === 1 && pending.length) {
      const [pk, q, g] = pending.splice(rnd(pending.length), 1)[0];
      if (s.commit(pk, q, g)) ref.set(pk, q);
    } else if (op === 2 && pending.length) {
      const [pk, q, g] = pending.splice(rnd(pending.length), 1)[0];
      s.cancel(pk, q, g);
    } else if (op === 3) {
      s.drop(k);
      ref.delete(k);
    }
    if (rnd(5) === 0) for (const q of [...ref.values()]) if (rnd(2)) s.seen(q);
  }
  const sorted = (it) => [...it].sort((x, y) => x - y);
  assert.deepEqual(sorted(s.keys()), sorted(ref.keys()), `keys, index: ${withIndex}`);
  assert.equal(s.size, ref.size, `size, index: ${withIndex}`);
  for (const [k, q] of ref) assert.equal(s.slotOf(k), q);
  assert.ok(ref.size > 0);
}
// (g) kept: the ring never evicts a tile it keeps while another slot can go; a slot taken this frame still counts as kept
{
  let f = 0;
  const gone = [],
    s = createSlots(
      4,
      (k) => gone.push(k),
      () => f,
      { kept: (k) => k === 7 },
    );
  for (const k of [5, 6, 7, 8]) {
    f++;
    const q = s.take(k);
    s.commit(k, q);
  }
  for (let n = 0; n < 20; n++) {
    f += 10;
    const q = s.take(100 + n);
    s.commit(100 + n, q);
  }
  assert.equal(s.has(7), true);
  assert.equal(gone.includes(7), false);
  assert.equal(gone.length, 20);
  let g = 1;
  const t = createSlots(
    2,
    () => {},
    () => g,
    { kept: () => false },
  );
  const a = t.take('a');
  t.commit('a', a);
  const b = t.take('b');
  t.commit('b', b);
  g = 9;
  t.drop('a');
  const x = t.take('x');
  t.commit('x', x);
  assert.equal(x, a);
  assert.equal(t.take('y'), b, 'the ring took a slot taken this frame');
  assert.equal(t.has('x'), true);
}
// (h) dirtyRows: exactly the rows of 512 entries written since clean
{
  const rows = (T) => [...T.dirtyRows()].sort((x, y) => x - y),
    T = tileTable(512 * 4, 2, cellAddr);
  T.show(5, 0, 1);
  T.show(512 * 3 + 1, 1, 2);
  assert.deepEqual(rows(T), [0, 3]);
  T.clean();
  assert.deepEqual(rows(T), []);
  T.flag(5, RAW, true);
  assert.deepEqual(rows(T), [0]);
  T.hide(512 * 3 + 1, 1);
  assert.deepEqual(rows(T), [0, 3]);
  T.clean();
  T.flag(9, RAW, true);
  T.hide(700, 0);
  T.slotOf(5, 0);
  T.flagOf(5, RAW);
  assert.deepEqual(rows(T), [], 'no record: nothing written');
  T.clear();
  assert.deepEqual(rows(T), [0, 1, 2, 3]);
  assert.equal(T.slotOf(5, 0), undefined);
}
// (i) a store with a table: a stranger shown in one tier makes the first tile give up its slots in every tier, with each
// tier's onEvict; a tier made anew loses its slots, the other keeps them and the flags; the dirty rows are uploaded
{
  const writes = [],
    dev = {
      createShaderModule: () => ({}),
      createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
      createBuffer: (d) => ({
        ...d,
        destroy() {
          this.gone = true;
        },
      }),
      createBindGroup: () => ({}),
      createTexture: () => ({ createView: (d) => ({ ...d }), destroy() {} }),
      createCommandEncoder: () => ({}),
      queue: {
        writeBuffer: (buf, at, data, from, n) => writes.push([buf, at, from, n]),
        submit() {},
      },
    };
  const gone = [[], []],
    S = createTiles(dev).store(
      [
        { name: 'a', px: 16, slots: 4, onEvict: (k) => gone[0].push(k) },
        { name: 'b', px: 32, slots: 4, onEvict: (k) => gone[1].push(k) },
      ],
      0,
      { table: { entries: FLAT, addr: flatAddr } },
    );
  const [t0, t1] = S.tiers,
    k = tkey(5, -7),
    x = tkey(5 + 512, -7),
    put = (t, kk) => {
      const q = t.take(kk);
      assert.equal(t.commit(kk, q, t.gen(q)), true);
      return q;
    };
  assert.equal(S.tableBuffer.size, FLAT * 32);
  const k1 = put(t0, k),
    k2 = put(t1, k);
  assert.equal(S.table.slotOf(k, 0), k1);
  assert.equal(S.table.slotOf(k, 1), k2);
  assert.equal(t1.slotOf(k), k2);
  const q = put(t0, x);
  assert.equal(t0.has(k), false);
  assert.equal(t1.has(k), false);
  assert.deepEqual(gone, [[k], [k]]);
  assert.equal(t0.size, 1);
  assert.equal(t1.size, 0);
  assert.equal(t0.slotOf(x), q);
  assert.equal(t1.take(tkey(1, 1)), k2, "the stranger's slot in tier 1 is free again");
  // no table: a store as before
  assert.equal(createTiles(dev).store([{ name: 'a', px: 16, slots: 4 }]).table, undefined);
  // made anew: tier 'b' grows, 'a' keeps its slots and the tile its flags
  const y = tkey(9, 9);
  put(t0, y);
  put(t1, y);
  S.table.flag(y, PREVIEW, true);
  S.resize([
    { name: 'a', px: 16, slots: 4 },
    { name: 'b', px: 32, slots: 100 },
  ]);
  assert.equal(S.tiers[0], t0);
  assert.notEqual(S.tiers[1], t1);
  assert.equal(S.table.slotOf(y, 0), t0.slotOf(y));
  assert.ok(t0.has(y));
  assert.equal(S.table.slotOf(y, 1), undefined);
  assert.equal(S.tiers[1].has(y), false);
  assert.equal(S.table.flagOf(y, PREVIEW), true);
  assert.equal(S.table.slotOf(x, 0), q);
  // the dirty 64-entry chunks go up in coalesced writes, then none
  S.table.clean();
  S.tiers[1].commit(y, S.tiers[1].take(y));
  writes.length = 0;
  S.syncTable();
  assert.deepEqual(
    writes.map((w) => w.slice(1)),
    [[(flatAddr(y)[0] >> 6) * 64 * 32, (flatAddr(y)[0] >> 6) * 64 * 8, 64 * 8]],
  );
  assert.equal(writes[0][0], S.tableBuffer);
  writes.length = 0;
  S.syncTable();
  assert.equal(writes.length, 0);
  // contiguous dirty chunks merge into 1 writeBuffer; full clear uploads in 1 single writeBuffer
  const y2 = tkey(9 + 64, 9), // adjacent 64-entry chunk in same row
    yFar = tkey(9, 15); // non-contiguous chunk in a different row
  put(t0, y);
  put(t0, y2);
  put(t0, yFar);
  writes.length = 0;
  S.syncTable();
  assert.equal(writes.length, 2, 'two adjacent chunks coalesced into 1 write + 1 separate far chunk');
  assert.equal(writes[0][3], 128 * 8, 'adjacent chunks merged to 128 entries');
  assert.equal(writes[1][3], 64 * 8, 'far chunk kept at 64 entries');
  S.clear();
  writes.length = 0;
  S.syncTable();
  assert.equal(writes.length, 1, 'full clear uploads entire table in 1 coalesced writeBuffer');
  assert.deepEqual(writes[0].slice(1), [0, 0, FLAT * 8]);
  // restore y for the onScreen check below
  put(t0, y);
  // onScreen: what the tiers keep
  S.onScreen = (kk) => kk === y;
  S.frame = 50;
  for (let n = 0; n < 8; n++) {
    S.frame += 10;
    put(t0, tkey(20 + n, 0));
  }
  assert.ok(t0.has(y), 'onScreen kept');
  S.clear();
  assert.equal(t0.has(y), false);
  assert.equal(S.table.slotOf(y, 0), undefined);
  assert.ok(S.table.words.every((w) => w === 0));
  S.destroy();
  assert.equal(S.tableBuffer.gone, true);
}
// (j) two tiles 2^24 apart in i share an entry and a tag: the record is still one tile's, so the other reads nothing and,
// shown, is a stranger to it (it neither frees the first's slots as its own nor inherits them)
{
  const k = tkey(5, -7),
    a = tkey(5 + 2 ** 24, -7);
  assert.deepEqual(flatAddr(a), flatAddr(k), 'the same entry and tag');
  const T = tileTable(FLAT, 2, flatAddr);
  T.show(k, 0, 3);
  T.flag(k, PREVIEW, true);
  assert.equal(T.slotOf(a, 0), undefined);
  assert.equal(T.flagOf(a, PREVIEW), false);
  T.flag(a, RAW, true);
  T.hide(a, 0);
  assert.equal(T.slotOf(k, 0), 3);
  assert.equal(T.flagOf(k, RAW), false);
  const dev = {
    createShaderModule: () => ({}),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBuffer: (d) => ({ ...d, destroy() {} }),
    createBindGroup: () => ({}),
    createTexture: () => ({ createView: (d) => ({ ...d }), destroy() {} }),
    createCommandEncoder: () => ({}),
    queue: { writeBuffer() {}, submit() {} },
  };
  const gone = [[], []],
    S = createTiles(dev).store(
      [
        { name: 'a', px: 16, slots: 4, onEvict: (x) => gone[0].push(x) },
        { name: 'b', px: 32, slots: 4, onEvict: (x) => gone[1].push(x) },
      ],
      0,
      { table: { entries: FLAT, addr: flatAddr } },
    );
  const [t0, t1] = S.tiers,
    put = (t, kk) => {
      const q = t.take(kk);
      assert.equal(t.commit(kk, q, t.gen(q)), true);
      return q;
    };
  const k0 = put(t0, k);
  put(t1, k);
  assert.equal(t0.has(a), false);
  assert.equal(t1.slotOf(a), undefined);
  const q = put(t0, a);
  assert.equal(t0.slotOf(k), undefined);
  assert.equal(t1.slotOf(k), undefined);
  assert.deepEqual(gone, [[k], [k]]);
  assert.equal(t0.slotOf(a), q);
  assert.notEqual(q, k0);
  assert.equal(t1.slotOf(a), undefined);
  assert.equal(t0.size, 1);
  assert.equal(t1.size, 0);
}
// (k) the globe's store: four tiers (cell, 64, 256, other) over its cells (cellAddr). A window made larger (grow:
// resize) makes the 256 px tier anew: its slots go from every record, the cell tier's stay, and so do the bits; a
// build that did not fit (shed) does the same again
{
  const dev = {
    createShaderModule: () => ({}),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBuffer: (d) => ({ ...d, destroy() {} }),
    createBindGroup: () => ({}),
    createTexture: () => ({ createView: (d) => ({ ...d }), destroy() {} }),
    createCommandEncoder: () => ({}),
    queue: { writeBuffer() {}, submit() {} },
  };
  const spec = (n256) => [
    { name: '16', px: 16, slots: 164 },
    { name: '64', px: 64, slots: 8 },
    { name: '256', px: 256, slots: n256 },
    { name: 'r16', px: 16, slots: 8 },
  ];
  const S = createTiles(dev).store(spec(4), 0, { table: { entries: 100, addr: cellAddr } }),
    W = S.table.words;
  const put = (t, kk) => {
    const T = S.tiers[t],
      q = T.take(kk);
    assert.equal(T.commit(kk, q, T.gen(q)), true);
    return q;
  };
  assert.equal(
    S.gpuMB * 2 ** 20 - S.tiers.reduce((n, t) => n + t.shape.bytes, 0),
    100 * 32,
    'the table counted in gpuMB',
  );
  put(0, 7);
  put(2, 7);
  put(0, 8);
  put(2, 8);
  S.table.flag(7, PREVIEW | RAW, true);
  S.table.flag(8, REFINED, true);
  assert.ok(W[7 * 8 + 2] > 0 && W[7 * 8 + 4] > 0 && W[8 * 8 + 4] > 0);
  S.resize(spec(100));
  for (const c of [7, 8]) {
    assert.equal(W[c * 8 + 4], 0, 'the 256 px slots gone');
    assert.ok(W[c * 8 + 2] > 0, 'the cell tier kept');
    assert.equal(S.tiers[0].slotOf(c), W[c * 8 + 2] - 1);
  }
  assert.equal(S.table.flagOf(7, PREVIEW | RAW), true);
  assert.equal(S.table.flagOf(7, RAW), true);
  assert.equal(S.table.flagOf(8, REFINED), true);
  put(2, 7);
  S.tiers[2].bad = true;
  assert.equal(S.shed(), true);
  assert.equal(W[7 * 8 + 4], 0, "shed: the failed tier's slots gone");
  assert.ok(W[7 * 8 + 2] > 0);
  assert.equal(S.table.flagOf(7, RAW), true);
  // a cell that loses its last slot loses its record and its bits
  S.tiers[0].drop(8);
  assert.equal(S.table.flagOf(8, REFINED), false);
  assert.ok(W.subarray(64, 72).every((w) => w === 0));
}
// (l) a record holds a slot for every tier: 8 words up to 6 tiers, more past that (the flat map's 7: 16, 32, 64, 128 and
// 256 px, r16, r32), and every part of the table follows (show, hide, flag, the dirty rows and their upload)
{
  assert.deepEqual([2, 6, 7].map(tableRec), [8, 8, 9]);
  const T = tileTable(FLAT, 7, flatAddr),
    k = tkey(3, 600),
    [e, tag] = flatAddr(k),
    o = e * 9;
  assert.equal(T.rec, 9);
  assert.equal(T.words.length, FLAT * 9);
  T.show(k, 6, 11);
  T.show(k, 3, 4);
  T.flag(k, PREVIEW, true);
  assert.equal(T.words[o], tag);
  assert.equal(T.words[o + 2 + 6], 12);
  assert.equal(T.words[o + 2 + 3], 5);
  assert.equal(T.slotOf(k, 6), 11);
  assert.deepEqual(T.dirtyRows(), [e >> 9]);
  T.clean();
  T.flag(k, REFINED, true);
  assert.deepEqual(T.dirtyRows(), [e >> 9]);
  T.clean();
  T.hide(k, 3);
  assert.deepEqual(T.dirtyRows(), [e >> 9]);
  assert.equal(T.flagOf(k, PREVIEW), true);
  T.hide(k, 6);
  assert.equal(T.words[o], 0);
  assert.equal(T.words[o + 1], 0);
  const writes = [],
    dev = {
      createShaderModule: () => ({}),
      createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
      createBuffer: (d) => ({ ...d, destroy() {} }),
      createBindGroup: () => ({}),
      createTexture: () => ({ createView: (d) => ({ ...d }), destroy() {} }),
      createCommandEncoder: () => ({}),
      queue: { writeBuffer: (buf, at, data, from, n) => writes.push([at, from, n]), submit() {} },
    };
  const S = createTiles(dev).store(
    Array.from({ length: 7 }, (_, t) => ({ name: 't' + t, px: 16, slots: 4 })),
    0,
    { table: { entries: FLAT, addr: flatAddr } },
  );
  assert.equal(S.tableBuffer.size, FLAT * 36);
  const T6 = S.tiers[6],
    q = T6.take(k);
  T6.commit(k, q, T6.gen(q));
  assert.equal(S.table.slotOf(k, 6), q);
  S.syncTable();
  assert.deepEqual(writes, [[(e >> 6) * 64 * 36, (e >> 6) * 64 * 9, 64 * 9]]);
  // tail chunk clamps to entries when entries is not a multiple of 64 (e.g. globe cell counts)
  const TTail = tileTable(100, 2, cellAddr);
  TTail.show(99, 0, 1);
  assert.deepEqual(TTail.dirtySpans(), [[64, 36]], 'tail chunk clamps to remaining 36 entries');
  TTail.clean();
  TTail.show(0, 0, 1);
  TTail.show(70, 0, 2);
  assert.deepEqual(TTail.dirtySpans(), [[0, 100]], 'contiguous chunks including tail coalesce cleanly');
  // (k) a killed tier after resize() cannot commit dead slots into the live table
  const deadTier = S.tiers[6];
  S.resize(
    Array.from({ length: 7 }, (_, t) => ({ name: 't' + t, px: 16, slots: t === 6 ? 100 : 4 })),
  );
  assert.equal(deadTier.dead, true);
  const ds = deadTier.take(k);
  assert.equal(deadTier.owns(ds, deadTier.gen(ds)), false);
  assert.equal(deadTier.commit(k, ds, deadTier.gen(ds)), false);
  assert.equal(S.table.slotOf(k, 6), undefined);
}
// (l) take() updates slot state before invoking onEvict, and createPyrIndex skips on-screen blocks to evict stale ones
{
  let seenKeys = null;
  const slots = createSlots(
    1,
    (evicted) => {
      seenKeys = [...slots.keys()];
      assert.equal(slots.drop(evicted, 0), false, 're-entrant drop does not free newly taken slot');
    },
    () => 10,
  );
  const s0 = slots.take('a');
  slots.commit('a', s0, slots.gen(s0));
  const s1 = slots.take('b');
  assert.deepEqual(seenKeys, []);
  assert.equal(slots.commit('b', s1, slots.gen(s1)), true);
  assert.equal(slots.size, 1);

  // pyramid eviction scans past an on-screen block at the head of blocks to evict a stale block behind it
  const P = createPyrIndex({ pages: 8, blk: 64, levels: [8, 4, 2, 1] });
  P.cells(0, 0, 1, 1);
  P.mark(0, 0, 1);
  P.quads(1, 0, 63, 0, 63, 100); // block A drawn at frame 100
  P.cells(64, 0, 1, 1);
  P.mark(64, 0, 1); // block X never drawn (stale), sitting behind block A in Map order
  const cB = P.cells(128, 0, 1, 101); // frame 101: block A is on-screen (101 - 100 < 4), block X is stale
  assert.ok(cB && cB.length === 4, 'evicted stale block X behind on-screen block A');
  assert.ok(P.blocks.has(P.blockAt(0, 0).k), 'on-screen block A kept');
  assert.equal(P.blockAt(64, 0), undefined, 'stale block X evicted');
}
// (m) tiles.batch coalesces many sinks into one pass per layer in strictly descending px order (tiers before pyramid)
{
  const passes = [],
    writes = [];
  let pipeId = 0;
  const dev = {
    createShaderModule: (d) => ({ code: d.code }),
    createRenderPipeline: (d) => ({
      id: ++pipeId,
      entry: d.vertex?.entryPoint,
      isDown: d.fragment?.module?.code?.includes('textureLoad') || false,
      getBindGroupLayout: () => ({}),
    }),
    createBuffer: (d) => ({ ...d, destroy() {} }),
    createBindGroup: (d) => ({ entries: d.entries }),
    createTexture: (d) => ({
      ...d,
      createView: (vd) => ({ tex: d, ...vd }),
      destroy() {},
    }),
    createCommandEncoder: () => ({
      beginRenderPass(desc) {
        const p = {
          view: desc.colorAttachments[0].view,
          ts: desc.timestampWrites,
          draws: [],
          pipe: null,
          bg: null,
        };
        passes.push(p);
        return {
          setPipeline(pl) {
            p.pipe = pl;
          },
          setBindGroup(_i, bg) {
            p.bg = bg;
          },
          setViewport() {},
          setScissorRect() {},
          draw(v, inst = 1, _fv = 0, firstInst = 0) {
            p.draws.push({ v, inst, firstInst, pipe: p.pipe, bg: p.bg });
          },
          end() {},
        };
      },
      finish: () => ({}),
    }),
    queue: {
      writeBuffer(buf, off, data, dOff = 0, len) {
        const slice = ArrayBuffer.isView(data) ? data.slice(dOff, len != null ? dOff + len : undefined) : data;
        writes.push({ buf, off, data: slice });
      },
      submit() {},
    },
  };
  const T = createTiles(dev);
  const S = T.store([
    { name: 't16', px: 16, slots: 64 },
    { name: 't32', px: 32, slots: 64 },
  ]);
  const P = T.pyramid({ pages: 8 }); // 8, 4, 2, 1 px pyramid levels on shared pyramid layer
  const enc = dev.createCommandEncoder(),
    srcBuf = { id: 'img' },
    stamp = { querySet: 'qs', begin: 4, end: 5 };
  let stampCalls = 0;
  const sinks = Array.from({ length: 16 }, (_, i) => {
    const s16 = S.tiers[0].take(i),
      s32 = S.tiers[1].take(i),
      t16 = S.tiers[0].target(s16, 0),
      t32 = S.tiers[1].target(s32, 0),
      pTargets = P.targets(P.index.cells(i, 0, 1, 1), t16);
    return T.sink([t16, t32, ...pTargets]);
  });
  passes.length = 0; // exclude one-time fresh-page clear passes before batch
  writes.length = 0;
  let committed = 0;
  const any = T.batch(
    enc,
    () => {
      for (let i = 0; i < sinks.length; i++) {
        assert.equal(sinks[i].encode(enc, [{ buffer: srcBuf, w: 32, off: i * 3072 }]), true);
        T.defer(() => committed++);
      }
    },
    () => {
      stampCalls++;
      return stamp;
    },
  );
  assert.equal(any, true);
  assert.equal(stampCalls, 1, 'lazy stamp callback invoked once');
  assert.equal(committed, 16, 'deferred commits run once batch passes encode');
  // 16 tiles x (t32 + t16 + 4 pyramid levels) -> 3 passes in strictly descending order (t32 -> t16 -> pyramid)
  assert.equal(passes.length, 3, `16 tiles x (2 tiers + 4 pyramid levels) coalesced into 3 passes (got ${passes.length})`);
  assert.equal(passes[0].view, S.tiers[1].layer(0), 'pass 0 writes largest tier (t32)');
  assert.equal(passes[0].draws.length, 1);
  assert.equal(passes[0].draws[0].inst, 16);
  assert.equal(passes[0].draws[0].firstInst, 0);
  assert.equal(passes[0].draws[0].pipe.isDown, false, 'pass 0 uses buffer-to-texture store pipeline');
  assert.equal(passes[1].view, S.tiers[0].layer(0), 'pass 1 writes t16 cascaded from t32');
  assert.equal(passes[1].draws.length, 1);
  assert.equal(passes[1].draws[0].inst, 16);
  assert.equal(passes[1].draws[0].firstInst, 16);
  assert.equal(passes[1].draws[0].pipe.isDown, true, 'pass 1 uses texture-to-texture mip-cascade pipeline');
  assert.equal(passes[2].draws.length, 1);
  assert.equal(passes[2].draws[0].inst, 64, 'pass 2 coalesces all 16 x 4 pyramid cells into 1 instanced draw');
  assert.equal(passes[2].draws[0].firstInst, 32);
  assert.equal(passes[2].draws[0].pipe.isDown, true, 'pass 2 writes pyramid cascaded from t16');
  assert.equal(passes[0].ts.beginningOfPassWriteIndex, 4);
  assert.equal(passes[0].ts.endOfPassWriteIndex, undefined);
  assert.equal(passes[1].ts, undefined, 'middle pass has no timestamp writes');
  assert.equal(passes[2].ts.beginningOfPassWriteIndex, undefined);
  assert.equal(passes[2].ts.endOfPassWriteIndex, 5);
  assert.equal(writes.length, 1, 'single uniform write for the whole batch');
  assert.equal(writes[0].data.length, 96 * 8, '96 uniform structs (16 t32 + 16 t16 + 64 pyramid) uploaded');
  assert.equal(writes[0].data[4], 0, 'tile 0 src offset = 0');
  assert.equal(writes[0].data[8 + 4], 3072, 'tile 1 src offset = 3072');
  // Atomicity: throwing mid-batch must NOT run earlier deferred commits
  let badCommits = 0;
  assert.throws(() => {
    T.batch(dev.createCommandEncoder(), () => {
      T.defer(() => badCommits++);
      throw new Error('boom');
    });
  }, /boom/);
  assert.equal(badCommits, 0, 'failed batch skips deferred commits');
  // High-batch storage param buffer: 128 tiles x (2 tiers + 4 pyramid levels) = 768 targets (> old 512 uniform cap)
  const SBig = T.store([
    { name: 't16', px: 16, slots: 256 },
    { name: 't32', px: 32, slots: 256 },
  ]);
  const encBig = dev.createCommandEncoder();
  const bigSinks = Array.from({ length: 128 }, (_, i) => {
    const s16 = SBig.tiers[0].take(i),
      s32 = SBig.tiers[1].take(i),
      t16 = SBig.tiers[0].target(s16, 0),
      t32 = SBig.tiers[1].target(s32, 0);
    return T.sink([t16, t32, ...P.targets(P.index.cells(i, 0, 1, 1), t16)]);
  });
  passes.length = 0;
  writes.length = 0;
  assert.equal(
    T.batch(encBig, () => {
      for (let i = 0; i < bigSinks.length; i++)
        assert.equal(bigSinks[i].encode(encBig, [{ buffer: srcBuf, w: 32, off: i * 3072 }]), true);
    }),
    true,
  );
  assert.equal(passes.length, 3, '128 tiles x 6 targets still coalesce into 3 passes');
  assert.equal(writes[0].data.length, 768 * 8, '768 storage param structs uploaded in one write');
}

// Continuous memory-budget adaptive sizing (budgetMB / memGB) in flatSizes & globeSizes: monotonic, integer slots,
// zero cliff at memGB=8 (matches desktop), and compact footprint on constrained viewports (?capmb=256/512)
{
  const deskFlat = flatSizes({ W: 1600, H: 1000 });
  assert.deepEqual(flatSizes({ W: 1600, H: 1000, memGB: 8 }), deskFlat, 'memGB=8 matches desktop flatSizes');
  const f256 = flatSizes({ W: 780, H: 1688, budgetMB: 256 }),
    f512 = flatSizes({ W: 780, H: 1688, budgetMB: 512 }),
    f1024 = flatSizes({ W: 780, H: 1688, budgetMB: 1024 }),
    f256_1 = flatSizes({ W: 780, H: 1688, budgetMB: 256, screens: 1 }),
    fMob = flatSizes({ W: 390, H: 844, budgetMB: 256 }),
    fMobDesk = flatSizes({ W: 390, H: 844 }),
    fMob1 = flatSizes({ W: 390, H: 844, budgetMB: 256, screens: 1 });
  assert.ok(f256.mib < f512.mib && f512.mib < f1024.mib, `flatSizes scales monotonically: ${f256.mib} < ${f512.mib} < ${f1024.mib}`);
  assert.ok(f256_1.mib < f256.mib, `screens=1 < screens=2 under budgetMB=256: ${f256_1.mib} < ${f256.mib}`);
  assert.ok(f256.mib < 240 && f256_1.mib < 170, `390x844@2x under budgetMB=256 fits cleanly: 2x=${f256.mib}, 1x=${f256_1.mib} MiB`);
  assert.ok(fMob.mib < fMobDesk.mib && fMob1.mib < 130, `390x844@1x adapts down cleanly: ${fMob.mib} < ${fMobDesk.mib}, 1x=${fMob1.mib} MiB`);
  assert.ok(f256.tiers.every((t) => Number.isInteger(t.slots) && t.slots > 0));
  const m2 = flatSizes({ W: 1600, H: 1000, memGB: 2 }),
    m4 = flatSizes({ W: 1600, H: 1000, memGB: 4 });
  assert.ok(m2.mib < m4.mib && m4.mib < deskFlat.mib, `memGB scales smoothly: ${m2.mib} < ${m4.mib} < ${deskFlat.mib}`);
  const deskGlobe = globeSizes({ level: 7, W: 1600, H: 1000 });
  assert.deepEqual(globeSizes({ level: 7, W: 1600, H: 1000, memGB: 8 }), deskGlobe, 'memGB=8 matches desktop globeSizes');
  const g256 = globeSizes({ level: 7, W: 1600, H: 1000, budgetMB: 256 }),
    g512 = globeSizes({ level: 7, W: 1600, H: 1000, budgetMB: 512 }),
    g1024 = globeSizes({ level: 7, W: 1600, H: 1000, budgetMB: 1024 });
  assert.ok(g256.mib < g512.mib && g512.mib < g1024.mib, `globeSizes scales monotonically: ${g256.mib} < ${g512.mib} < ${g1024.mib}`);
  assert.ok(g256.tiers.every((t) => Number.isInteger(t.slots) && t.slots > 0));
}

// windowGrew: a view's stores follow a larger window once it has kept one size for half a second, the view still
{
  const ok = { W: 900, H: 600, sizedW: 800, sizedH: 600, growing: false, sizedAt: 1000, grewAt: -1 };
  assert.equal(windowGrew(ok, 'still', 1501), true);
  assert.equal(windowGrew({ ...ok, W: 800, H: 700 }, 'still', 1501), true); // taller alone
  assert.equal(windowGrew({ ...ok, W: 800 }, 'still', 1501), false); // no larger
  assert.equal(windowGrew({ ...ok, W: 700, H: 500 }, 'still', 1501), false); // smaller
  assert.equal(windowGrew({ ...ok, growing: true }, 'still', 1501), false);
  assert.equal(windowGrew({ ...ok, grewAt: 1000 }, 'still', 1501), false); // this size was tried, and did not fit
  assert.equal(windowGrew(ok, 'still', 1500), false); // not yet more than 500 ms at this size
  assert.equal(windowGrew(ok, 'moving', 1501), false);
  assert.equal(windowGrew({ ...ok, sizedAt: performance.now() - 2000 }, 'still'), true); // now: this clock
  assert.equal(windowGrew({ ...ok, sizedAt: performance.now() }, 'still'), false);
}

console.log('tiles.js: all checks passed');
