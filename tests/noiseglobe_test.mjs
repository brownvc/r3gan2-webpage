// Tests for noiseglobe.js's look-ahead (warm, warmer): the directions of the tiles to come go into the cache that the
// tiles' own lookups (z) read. No GPU and no page: the elements and the lab are stubs. Run: node tests/noiseglobe_test.mjs
import assert from 'node:assert/strict';
import { createNoiseGlobe } from '../src/noiseglobe.js';

// 1,000 classes' noise directions, random: noiseaxes.bin's layout (per class: trace, 8 strengths, 8 x 64 directions)
let s = 5;
const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647 - 0.5;
const rec = new Float32Array(1000 * 521);
for (let c = 0; c < 1000; c++) {
  rec[c * 521] = 45;
  for (let j = 0; j < 8; j++) rec[c * 521 + 1 + j] = (9 - j) * (1.1 + rnd());
  for (let t = 0; t < 512; t++) rec[c * 521 + 9 + t] = rnd() / 2.3; // rows of length about 1
}
const R0 = [0, 1, 2].map(() => Array.from({ length: 64 }, rnd));
const el = () => ({
  addEventListener() {},
  setAttribute() {},
  classList: { toggle: () => false },
  hidden: true,
  clientWidth: 100,
});
const G = {
  model: 's',
  names: new Array(1000).fill('x'),
  options: { maxBatch: 4 },
  latentPool() {},
  sched: { poke() {}, moved() {}, source() {} },
};
globalThis.document = { addEventListener() {}, hidden: false };
async function globe() {
  const NG = createNoiseGlobe({
    G,
    Q: new URLSearchParams(''),
    $: el,
    GD: '',
    sh: { psi: 1, noiseSeed: 3, wake() {} },
    held: () => 0,
    axes: { code: 's', files: Promise.resolve([{ R0 }, rec.buffer]) },
  });
  return NG;
}
const z0 = Float32Array.from({ length: 64 }, rnd),
  q = [0.6, 0, 0.8];
let failed = 0;
const test = async (name, f) => {
  try {
    await f();
    console.log('ok  ', name);
  } catch (e) {
    failed++;
    console.log('FAIL', name, '-', e.message);
  }
};

await test('warmFillsTheCacheZReads', async () => {
  // a mix of two classes, one of five, and a single class (kept apart, per class)
  for (const mix of [
    { 3: 0.6, 7: 0.4 },
    { 1: 0.3, 2: 0.25, 5: 0.2, 8: 0.15, 9: 0.1 },
    { 11: 1 },
  ]) {
    const A = await globe(),
      B = await globe();
    assert.equal(A.warm(mix), false, 'off: nothing to warm');
    await A.setOn(true);
    await B.setOn(true);
    assert.equal(A.warm(mix), true, 'the first warm computes the directions');
    assert.equal(A.warm(mix), false, 'the second finds them');
    const zA = A.z(z0, mix, q), // warmed first
      zB = B.z(z0, mix, q); // never warmed: computed by the lookup itself
    assert.deepEqual(Array.from(zA), Array.from(zB), 'a warmed tile is the same tile');
    assert.equal(B.warm(mix), false, "z's own lookup filled the entry warm looks for: one cache, one key");
    assert.ok(zA.some((x, k) => Math.abs(x - z0[k]) > 1e-3), 'the noise globe did move z');
  }
});

await test('warmerOneATask', async () => {
  const NG = await globe();
  await NG.setOn(true);
  // five tiles to come: ids a to e; b needs no inputs (null), d has a's mix
  const A = { 3: 0.6, 7: 0.4 };
  const tiles = [['a', A], [null], ['c', { 4: 0.5, 6: 0.5 }], ['d', { ...A }], ['e', { 20: 0.7, 21: 0.3 }]],
    ids = [],
    mixed = [];
  const kick = NG.warmer(
    (m) => (ids.push(m), tiles[m] && tiles[m][0]),
    (m) => (mixed.push(tiles[m][0]), tiles[m][1]),
  );
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  kick(1);
  kick(1); // a second kick before the task has run posts nothing more
  assert.equal(ids.length, 0, 'nothing is computed in the caller’s task');
  await wait(100);
  // each task walks from the head and stops at the first mix it had to compute (a, c, e: d's was there); a tile
  // already looked at is passed over without its mix being asked for again; the last task finds nothing left to do
  assert.deepEqual(ids, [0, 0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5]);
  assert.deepEqual(mixed, ['a', 'c', 'd', 'e'], 'each tile’s mix is asked for once');
  for (const [, mix] of tiles) if (mix) assert.equal(NG.warm(mix), false, 'all warmed');
  // later kicks of the same epoch (every work start) ask for no mix again
  kick(1);
  await wait(30);
  assert.deepEqual(mixed, ['a', 'c', 'd', 'e']);
  // a new epoch (new settings: the tiles' mixes may have changed): each is looked at again, once
  kick(2);
  await wait(30);
  kick(2);
  await wait(30);
  assert.deepEqual(mixed, ['a', 'c', 'd', 'e', 'a', 'c', 'd', 'e']);
  // the list emptied meanwhile (a pan): the next task finds nothing and stops
  ids.length = 0;
  tiles.length = 0;
  kick(2);
  await wait(30);
  assert.deepEqual(ids, [0]);
  // off: a kick posts nothing
  await NG.setOn(false);
  tiles.push(['f', { 30: 0.5, 31: 0.5 }]);
  ids.length = 0;
  kick(2);
  await wait(30);
  assert.equal(ids.length, 0);
});

console.log(failed ? `${failed} failed` : 'noiseglobe.js: all checks passed');
process.exit(failed ? 1 : 0);
