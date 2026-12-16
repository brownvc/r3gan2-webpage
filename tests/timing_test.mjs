// Tests for timing.js (GPU timestamps to milliseconds; the readout's stage rates). Run: node tests/timing_test.mjs
import assert from 'node:assert/strict';
import { stampsToMs, createRates } from '../src/timing.js';

// A fake clock.
let t = 0;
const rates = (opts = {}) => {
  t = 0;
  return createRates({ now: () => t, ...opts });
};

// stamps: only the pairs handed out count (pair 0 holds an old value and was not used)
assert.deepEqual(
  stampsToMs(BigUint64Array.of(5n, 9n, 1000000n, 3500000n, 3500000n, 3600000n), [
    false,
    true,
    true,
  ]),
  [undefined, 2.5, 0.1],
);
// a pass shorter than the timer's tick is 0; an end before its begin, or a stamp never written, is not a time
assert.deepEqual(stampsToMs(BigUint64Array.of(10n, 10n, 7n, 3n, 0n, 5n), [true, true, true]), [
  0,
  undefined,
  undefined,
]);

// a window closes once it is a second old and holds 8 passes; its rate stays when the work stops; reset() blanks it
{
  const r = rates();
  for (t = 0; t <= 700; t += 100) r.add('gen', 6);
  t = 900;
  assert.equal(r.rate('gen'), null);
  assert.equal(r.msPer('gen'), null);
  t = 1000;
  assert.ok(Math.abs(r.rate('gen') - 8 / 0.048) < 1e-9);
  assert.equal(r.msPer('gen'), 6);
  assert.equal(r.rate('taef2'), null, 'each stage has its own window');
  t += 60000;
  assert.ok(Math.abs(r.rate('gen') - 8 / 0.048) < 1e-9);
  assert.equal(r.msPer('gen'), 6);
  r.reset();
  assert.equal(r.rate('gen'), null);
  assert.equal(r.msPer('gen'), null);
}

// too few passes: the window grows until it has enough
{
  const r = rates();
  for (let i = 0; i < 7; i++) r.add('gen', 6);
  t = 5000;
  assert.equal(r.rate('gen'), null);
  r.add('gen', 6);
  assert.equal(typeof r.rate('gen'), 'number');
  assert.equal(r.msPer('gen'), 6);
}

// passes near the timer's tick (each reads 0 or 0.1 ms): 40 are too few to mean anything, 400 are enough
{
  const r = rates();
  for (let i = 0; i < 40; i++) r.add('conv', i % 2 ? 0.1 : 0);
  t = 1000;
  assert.equal(r.rate('conv'), null, '2.0 ms over 40 passes is under 4 ticks x sqrt(40) = 2.53 ms');
}
{
  const r = rates();
  for (let i = 0; i < 400; i++) r.add('conv', i % 2 ? 0.1 : 0);
  t = 1000;
  assert.ok(Math.abs(r.rate('conv') / 20000 - 1) < 0.01, `rate ${r.rate('conv')}`);
}

// a window that never fills starts again empty after 10 s
{
  const r = rates();
  for (let i = 0; i < 3; i++) r.add('gen', 6);
  t = 10001;
  for (let i = 0; i < 5; i++) r.add('gen', 6);
  assert.equal(r.rate('gen'), null);
}

// a time that was not measured adds nothing
{
  const r = rates();
  for (let i = 0; i < 8; i++) r.add('gen', undefined);
  for (let i = 0; i < 7; i++) r.add('gen', 6);
  r.add('gen', undefined);
  t = 1000;
  assert.equal(r.rate('gen'), null);
  r.add('gen', 6);
  assert.equal(r.msPer('gen'), 6);
}

// one item made of many passes (a FLUX.2 decode in slices)
{
  const r = rates();
  r.add('flux2', 500, 1, 70);
  t = 999;
  assert.equal(r.rate('flux2'), null);
  t = 1000;
  assert.equal(r.rate('flux2'), 2);
  assert.equal(r.msPer('flux2'), 500);
}
// onRate: called with every add's arguments (the defaults filled in), a result with no time included, before it counts
{
  const seen = [];
  const r = rates({ onRate: (...a) => seen.push([...a, r.rate('gen')]) });
  r.add('gen', 5, 4, 2);
  r.add('conv', undefined);
  assert.deepEqual(seen, [
    ['gen', 5, 4, 2, null],
    ['conv', undefined, 1, 1, null],
  ]);
}

console.log('timing.js: all checks passed');
