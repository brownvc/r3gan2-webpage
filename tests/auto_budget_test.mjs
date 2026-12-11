// The auto budget of sched.js (deep = 'auto', the B key). Run: node tests/auto_budget_test.mjs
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
  s.deep = 'auto';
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
  // endless work, a page that wakes every 17 ms: 16 ms leaves the GPU idle between wakes, so the budget grows
  const w = world({ wake: 17 });
  assert.equal(w.s.budget, 16, 'auto starts at 16 ms');
  w.work(1e6);
  await w.run(5000);
  assert.ok(w.s.budget > 16 && w.s.budget <= 64, `GPU under-used with work waiting: grows, then stops: ${w.s.budget}`);
}
{
  // a GPU three times slower than its estimates: acknowledgements run late, the budget is halved and does not grow
  const w = world({ slow: 3 });
  w.work(1e6);
  await w.run(3000);
  assert.ok(w.s.budget < 16, `acknowledgements late: halved: ${w.s.budget}`);
}
{
  // little work (two slices every 200 ms, never held back by the budget), then none: the budget stays
  const w = world();
  await w.run(5000, (t) => t % 200 === 0 && w.work(2));
  await w.run(5000);
  assert.equal(w.s.budget, 16, 'no work held back: no growth');
}
{
  // a page waking only every 100 ms: more budget would always help, but auto stops at 64 ms (it is also pan lag)
  const w = world({ wake: 100 });
  w.work(1e6);
  await w.run(20000);
  assert.equal(w.s.budget, 64, `capped at 64 ms: ${w.s.budget}`);
}
console.log('auto budget: ok');
