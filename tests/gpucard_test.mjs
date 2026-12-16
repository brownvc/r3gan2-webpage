// Tests for gpucard.js (the map's hardware card: its rates and its text). Run: node tests/gpucard_test.mjs
// Stand-ins for the page: elements that only keep what is written to them, and no canvas (the chart is not drawn).
import assert from 'node:assert/strict';
import { createGpuCard } from '../src/gpucard.js';

const page = () => {
  const els = {};
  const $ = (id) =>
    (els[id] ||= {
      getContext: () => null,
      querySelector: () => ({}),
      classList: { toggle() {} },
    });
  return { els, $ };
};
const lab = (stamps) => ({
  stamps,
  gpuMsTotal: 0,
  gpuName: 'Test GPU',
  caps: {},
  options: {},
  sched: { stats: { queued: 0 }, ahead: 0, budget: 8, fixedBudget: 'auto' },
});
const kM = (n) => String(n);
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} vs ${b}`);

// With GPU timestamps: the share is the GPU time over the time passed, smoothed (0.58 of the new, 0.42 of the old).
{
  const G = lab(true),
    { els, $ } = page(),
    C = { made: 0, gen: 0, inflight: 0, inflightP: 0 },
    card = createGpuCard({ G, $, counters: () => C, convOnly: () => false });
  card.update(1000, C, kM); // the first call only shows the card
  assert.equal(els.gpucard.hidden, false);
  assert.equal(els.gpudev.textContent, 'Test GPU');
  G.gpuMsTotal = 125; // half of 250 ms
  C.made = 5; // 20 images a second
  card.update(1250, C, kM);
  near(card.util, 0.29);
  near(card.speed, 20);
  assert.equal(els.gpuutil.textContent, '29%');
  assert.equal(els.gpuspd.textContent, '20 img/s');
  assert.equal(els.gpuprec.textContent, 'FP32');
  card.tick(); // timestamps: the estimate is not kept
  card.update(1500, C, kM); // nothing made, nothing in flight: the share decays, then both are 0
  near(card.util, 0.29 * 0.45);
  near(card.speed, 8);
  card.update(1750, C, kM);
  assert.equal(card.util, 0);
  assert.equal(card.speed, 0);
  assert.equal(els.gpuspd.textContent, 'Idle');
  // another view's counters: measured from them on, so its totals are not a burst
  const D = { made: 1000, gen: 0, inflight: 0, inflightP: 0 };
  card.reset(D);
  card.update(2000, D, kM);
  assert.equal(card.speed, 0);
}

// Without them: an estimate from the frames since the last update, and it says so.
{
  const G = lab(false),
    { els, $ } = page(),
    C = { made: 0, gen: 0, inflight: 1, inflightP: 0 },
    card = createGpuCard({ G, $, counters: () => C, convOnly: () => true });
  card.update(0, C, kM);
  card.tick(); // in flight, nothing queued: a quarter
  G.sched.stats.queued = 3;
  G.sched.ahead = 8;
  card.tick(); // queued, the queue full: 1
  G.sched.ahead = 1;
  card.tick(); // queued, little submitted: a quarter at least
  card.update(250, C, kM);
  near(card.util, 0.58 * (1.5 / 3));
  assert.equal(els.gpuutil.textContent, 'Estimated 29%');
  C.gen = 10; // latents alone
  card.update(500, C, kM);
  assert.equal(els.gpuspd.textContent, '40 latents/s');
}
console.log('gpucard: ok');
