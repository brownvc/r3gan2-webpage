// The auto budget of sched.js (fixedBudget = 'auto', the B key). Run: node tests/auto_budget_test.mjs
import assert from 'node:assert/strict';
import { createSched } from '../src/sched.js';

// A fake clock and a serial GPU: a submit takes its ms x slow, and its acknowledgement comes when it is done. The page
// wakes every `wake` ms: timers and acknowledgements are seen only then.
function world({ slow = 1, wake = 1 } = {}) {
  let t = 0,
    free = 0;
  const timers = [],
    acks = [];
  const s = createSched({ now: () => t, timer: (fn, ms) => timers.push({ at: t + ms, fn }) });
  s.fixedBudget = 'auto';
  const work = (n, ms = 5) => {
    let k = 0;
    s.work({
      peek: () => (k < n ? ms : null),
      step() {
        k++;
        free = Math.max(t, free) + ms * slow;
        return new Promise((r) => acks.push({ at: free, r }));
      },
    });
  };
  const run = async (dur, each) => {
    for (const end = t + dur; t < end; ) {
      t += wake;
      for (const x of timers.splice(0)) x.at <= t ? x.fn() : timers.push(x);
      for (const x of acks.splice(0)) x.at <= t ? x.r() : acks.push(x);
      if (each) each(t);
      await new Promise((r) => setImmediate(r));
    }
  };
  return { s, work, run };
}

{
  // endless work, a page that wakes every 33 ms: the floor (a 60 Hz frame plus a slice) leaves the GPU idle between
  // wakes, so the budget grows (at 17 ms wakes the floor alone keeps it fed)
  const w = world({ wake: 33 });
  const start = w.s.budget; // 16 ms, or one frame plus a slice if more (60 Hz here: 16.7 + 5)
  assert.ok(start >= 16 && start < 23, `auto starts at max(16, frame + slice): ${start}`);
  w.work(1e6);
  await w.run(5000);
  assert.ok(w.s.budget > start && w.s.budget <= 64, `GPU under-used with work waiting: grows, then stops: ${w.s.budget}`);
}
{
  // a GPU three times slower than its estimates: acknowledgements run late; the budget falls, but never below one frame
  // plus a slice (the page tops the queue up about once a frame)
  const w = world({ slow: 3 });
  w.work(1e6);
  await w.run(3000);
  assert.ok(w.s.budget < 23 && w.s.budget >= 16.6 + 5, `acknowledgements late: down to the floor: ${w.s.budget}`);
}
{
  // little work (two slices every 200 ms, never held back by the budget), then none: the budget stays
  const w = world();
  await w.run(5000, (t) => t % 200 === 0 && w.work(2));
  await w.run(5000);
  assert.ok(w.s.budget < 23, `no work held back: no growth: ${w.s.budget}`);
}
{
  // a page waking only every 100 ms: more budget would always help, but auto stops at 64 ms (it is also pan lag)
  const w = world({ wake: 100 });
  w.work(1e6);
  await w.run(20000);
  assert.equal(w.s.budget, 64, `capped at 64 ms: ${w.s.budget}`);
}
// A noise globe spin after a spell of late acknowledgements (12 Dec: auto fell to 4 ms and no tile finished).
// A serial GPU that takes ms x slow(t) a submit, a page that wakes every 8 ms (timers and acknowledgements are seen
// then) and draws a clean frame every 16 ms, and a drag of the noise globe: the view "moves" all the time, and every
// 120 ms (map.html: flatSpun) every tile in flight goes stale and is asked for again. A tile is 16 submits of 2.5 ms.
{
  let t = 0,
    free = 0,
    made = 0,
    tile = null;
  const timers = [],
    acks = [],
    slow = () => (t >= 1000 && t < 2500 ? 4 : 1); // the GPU is 4x behind its estimates for 1.5 s, then as before
  const s = createSched({ now: () => t, timer: (fn, ms) => timers.push({ at: t + ms, fn }) });
  s.fixedBudget = 'auto';
  s.source({
    name: 'map',
    priority: 1,
    next(can) {
      if (!can.image) return null;
      const me = (tile = { stale: false });
      return {
        kind: 'image',
        run: () =>
          new Promise((done) => {
            let k = 0;
            s.work(
              {
                peek: () => (me.stale ? (done(), null) : k < 16 ? 2.5 : null),
                step() {
                  const last = ++k === 16;
                  free = Math.max(t, free) + 2.5 * slow();
                  return new Promise((r) => acks.push({ at: free, r })).then(() => {
                    if (last) {
                      if (!me.stale) made++;
                      done();
                    }
                  });
                },
              },
              s.context,
            );
          }),
      };
    },
  });
  const run = async (until) => {
    while (t < until) {
      t += 8;
      s.moved();
      if (t % 16 === 0) s.frame(t);
      if (t % 120 === 0 && tile) tile.stale = true; // a spin step
      for (const x of timers.splice(0)) x.at <= t ? x.fn() : timers.push(x);
      for (const x of acks.splice(0)) x.at <= t ? x.r() : acks.push(x);
      s.poke();
      await new Promise((r) => setImmediate(r));
    }
  };
  await run(1000);
  const before = made;
  assert.ok(before > 10, `the spin makes tiles to begin with: ${before}`);
  await run(2500);
  const b = s.budget;
  made = 0;
  await run(5500);
  assert.ok(made > 10, `after a spell of late acknowledgements the spin still makes tiles: ${made} in 3 s, budget ${b} -> ${s.budget} ms`);
}
console.log('auto budget: ok');
