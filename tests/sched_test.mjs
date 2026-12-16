// Tests for sched.js (the one scheduler of the map's GPU work). Run: node tests/sched_test.mjs
import assert from 'node:assert/strict';
import { createSched, planSlices, GPUQ, CEIL } from '../src/sched.js';
Object.assign(CEIL, { image: 3, preview: 8, mini: 3, slice: 1 }); // the ceilings these checks count on
Object.assign(GPUQ, { slice: 4, still: 12 }); // the queue's sizes these checks count on

// A fake clock and timers; jobs that finish when told to; GPU work (sched.work) whose submits finish when told to.
function world(opts = {}) {
  let t = 1000;
  const timers = [];
  const s = createSched({
    now: () => t,
    timer: (fn, ms) => {
      timers.push({ at: t + ms, fn });
    },
    ...opts,
  });
  // these checks are for a fixed budget; the auto budget has its own test (auto_budget_test.mjs)
  s.fixedBudget = 0;
  const advance = (ms) => {
    t += ms;
    for (const x of timers.splice(0).sort((a, b) => a.at - b.at))
      if (x.at <= t) x.fn();
      else timers.push(x);
  };
  const running = []; // { name, kind, done(), fail() }
  // a source with a list of kinds to hand out, in order; it starts whatever the scheduler lets it
  const source = (name, priority, list, extra = {}) => {
    const src = {
      name,
      priority,
      list,
      asked: 0,
      next(can) {
        src.asked++;
        const i = list.findIndex((k) => can[k]);
        if (i < 0) return null;
        const kind = list.splice(i, 1)[0];
        let done, fail;
        const p = new Promise((a, b) => {
          done = a;
          fail = b;
        });
        const job = { kind, run: () => p, ...(extra.job ? extra.job(kind) : {}) };
        running.push({ name, kind, done, fail, job });
        return job;
      },
    };
    s.source(src);
    return src;
  };
  const finish = async (pred = () => true) => {
    const i = running.findIndex(pred);
    assert.ok(i >= 0, 'nothing running to finish');
    running.splice(i, 1)[0].done();
    await null;
    await null;
    await null;
  };
  const frames = (n, gap) => {
    for (let i = 0; i < n; i++) {
      advance(gap);
      s.frame(t);
    }
  };
  // gpuWork(name, slices, ctx): a work of these slices (ms each); gpu: its submits so far, in order, each { name, ms, done() }
  const gpu = [];
  const gpuWork = (name, slices, ctx, extra = {}) => {
    let k = 0;
    const work = {
      peek: () => (k < slices.length ? slices[k] : null),
      step() {
        const ms = slices[k++];
        let done, fail;
        const p = new Promise((a, b) => {
          done = a;
          fail = b;
        });
        gpu.push({ name, ms, done, fail });
        return p;
      },
      ...extra,
    };
    s.work(work, ctx);
    return work;
  };
  const slice = async (name) => {
    const i = gpu.findIndex((g) => !g.over && (!name || g.name === name));
    assert.ok(i >= 0, 'no submit to finish');
    gpu[i].over = true;
    gpu[i].done();
    await new Promise((r) => setImmediate(r));
  };
  const sent = (name) => gpu.filter((g) => !name || g.name === name).length;
  return {
    s,
    advance,
    source,
    running,
    finish,
    frames,
    gpu,
    gpuWork,
    slice,
    sent,
    get t() {
      return t;
    },
  };
}
const kinds = (w) =>
  w.running
    .map((r) => r.kind)
    .sort()
    .join(',');
const many = (kind, n) => Array.from({ length: n }, () => kind);

// check(name, fn): each block runs on its own; the failures are listed at the end, and the exit code is 1
const failed = [];
let ran = 0;
async function check(name, fn) {
  ran++;
  try {
    await fn();
  } catch (e) {
    failed.push(name);
    console.error(`FAIL ${name}\n${e.stack}\n`);
  }
}

// still: everything up to the ceilings (3 images, 8 previews), the full pipeline
await check('still: jobs start up to the ceilings', async () => {
  const w = world();
  w.source('map', 1, [...many('image', 5), ...many('preview', 10)]);
  w.s.poke();
  assert.equal(w.s.state, 'still');
  assert.equal(kinds(w), [...many('image', 3), ...many('preview', 8)].join(','));
  await w.finish((r) => r.kind === 'image');
  assert.equal(
    w.running.filter((r) => r.kind === 'image').length,
    3,
    'a finished job lets the next one start',
  );
  assert.deepEqual(w.s.inflight, { image: 3, preview: 8, mini: 0, slice: 0 });
});

// planSlices: consecutive op ranges covering [from, upTo), each within the target unless one op alone is over it
await check('planSlices: consecutive op ranges, each within the target', async () => {
  const ms = [1, 2, 3, 1, 1, 5, 0.5];
  assert.deepEqual(planSlices(ms, 0, 7, 4), [
    [0, 2],
    [2, 4],
    [4, 5],
    [5, 6],
    [6, 7],
  ]);
  assert.deepEqual(planSlices(ms, 3, 7, 4), [
    [3, 5],
    [5, 6],
    [6, 7],
  ]);
  assert.deepEqual(
    planSlices(ms, 7, 7, 4),
    [[7, 7]],
    'no ops: one empty slice (a copy, a store pass)',
  );
  assert.deepEqual(planSlices(ms, 0, 7, 1e9), [[0, 7]]);
  let r = 7;
  const rand = () => (r = (r * 1103515245 + 12345) >>> 0) / 4294967296;
  for (let n = 0; n < 200; n++) {
    const a = Array.from({ length: 1 + Math.floor(rand() * 60) }, () => rand() * rand() * 6),
      from = Math.floor(rand() * a.length),
      upTo = from + Math.floor(rand() * (a.length - from + 1)),
      target = 0.5 + rand() * 6;
    const c = planSlices(a, from, upTo, target),
      sum = (x) => a.slice(x[0], x[1]).reduce((p, q) => p + q, 0);
    assert.equal(c[0][0], from);
    assert.equal(c[c.length - 1][1], upTo);
    c.forEach((x, i) => {
      if (i) assert.equal(x[0], c[i - 1][1]);
      assert.ok(
        sum(x) <= target + 1e-9 || x[1] - x[0] === 1,
        `slice ${x} of ${sum(x)} ms over ${target}`,
      );
    });
    c.slice(0, -1).forEach((x, i) =>
      assert.ok(sum(x) + a[x[1]] > target, 'each slice takes as many ops as fit'),
    );
  }
});

// the GPU queue: still, up to GPUQ.still ms submitted and not done; each submit that finishes makes room for the next
await check('the GPU queue: up to GPUQ.still ms submitted and not done', async () => {
  const w = world();
  w.gpuWork('a', [4, 4, 4, 4, 4]);
  assert.equal(w.s.budget, 12);
  assert.equal(w.sent(), 3);
  assert.equal(w.s.queued, 12);
  await w.slice();
  assert.equal(w.sent(), 4);
  assert.equal(w.s.queued, 12);
  await w.slice();
  await w.slice();
  assert.equal(w.sent(), 5);
  assert.equal(w.s.queued, 8);
  await w.slice();
  await w.slice();
  assert.equal(w.s.queued, 0);
  // a slice larger than the budget still goes, alone
  w.gpuWork('b', [20, 1]);
  assert.equal(w.sent('b'), 1);
  await w.slice('b');
  assert.equal(w.sent('b'), 2);
});

// a work once begun is submitted to its end before another starts (one network's buffers); then lower priority first,
// in the order asked within a priority
await check('a work once begun is submitted to its end; then by priority', async () => {
  const w = world();
  w.gpuWork('tile', [4, 4, 4, 4], { kind: 'image', priority: 1 });
  w.gpuWork('mini', [4], { kind: 'mini', priority: 2 });
  w.gpuWork('tile2', [4], { kind: 'image', priority: 1 });
  w.gpuWork('path', [4, 4], { kind: 'image', priority: 0 });
  assert.deepEqual(
    w.gpu.map((g) => g.name),
    ['tile', 'tile', 'tile'],
  );
  await w.slice();
  assert.deepEqual(
    w.gpu.map((g) => g.name),
    ['tile', 'tile', 'tile', 'tile'],
    'the begun work goes on, ahead of the path frame',
  );
  for (let i = 0; i < 4; i++) await w.slice();
  assert.deepEqual(
    w.gpu.slice(4).map((g) => g.name),
    ['path', 'path', 'tile2', 'mini'],
  );
});

// a kind with a work waiting on the queue starts no other job until that work is all submitted; other kinds may
await check('a kind with a work waiting on the queue starts no other job', async () => {
  const w = world();
  const src = w.source('map', 1, [...many('image', 3), ...many('mini', 2)]);
  src.next = ((next) => (can) => {
    const job = next(can);
    if (job) {
      const run = job.run;
      job.run = () => {
        w.gpuWork(job.kind, [8, 8, 8], w.s.context);
        return run();
      };
    }
    return job;
  })(src.next);
  w.s.poke();
  assert.equal(kinds(w), 'image,mini', 'one image and one mini, each with its work on the queue');
  assert.deepEqual(
    w.gpu.map((g) => g.name),
    ['image'],
  );
  await w.slice();
  await w.slice();
  assert.equal(kinds(w), 'image,image,mini', 'the image work all submitted: the next image starts');
  await w.slice();
  assert.deepEqual(
    w.gpu.map((g) => g.name),
    ['image', 'image', 'image', 'mini'],
    'in the order asked: the mini before the new image',
  );
});

// context: the job being started (its kind, its source's priority, the source, its tiles); run(): priority 0
await check('context: the job being started; run(): priority 0', async () => {
  const w = world();
  let seen = 'unset';
  w.s.source({
    name: 'm',
    priority: 2,
    next: (can) =>
      can.mini && seen === 'unset'
        ? {
            kind: 'mini',
            run: () => {
              seen = w.s.context;
              return new Promise(() => {});
            },
          }
        : null,
  });
  w.s.poke();
  assert.equal(seen.kind, 'mini');
  assert.equal(seen.priority, 2);
  assert.equal(seen.src.name, 'm', 'its source, for the turns');
  assert.equal(seen.n, 1, 'one tile when the job does not say');
  assert.equal(w.s.context, null);
  w.s.run('image', () => {
    seen = w.s.context;
  });
  assert.deepEqual(seen, { kind: 'image', priority: 0 });
});

// acknowledgements late (in some sessions every completion signal came ~66 ms after its submit): the queue goes by
// its estimate of the GPU's work still ahead, so the GPU is kept busy (4 ms slices: about one submit each 4 ms), and
// no more than the budget is estimated ahead; unacknowledged work is capped at the reporting delay plus the budget
await check('acknowledgements late: the GPU is kept busy, within the budget', async () => {
  const w = world();
  w.gpuWork('a', many(4, 1000));
  const at = [];
  const tick = async () => {
    w.advance(4);
    while (at.length < w.sent()) at.push(w.t);
    for (let i = 0; i < w.gpu.length; i++) if (!w.gpu[i].over && w.t - at[i] >= 66) await w.slice();
  };
  for (let k = 0; k < 40; k++) await tick(); // 160 ms: the delay is learnt
  const s0 = w.sent();
  for (let k = 0; k < 50; k++) await tick();
  assert.ok(
    w.sent() - s0 >= 40,
    `the GPU is kept busy while acknowledgements are 66 ms late: ${w.sent() - s0} submits of 4 ms in 200 ms`,
  );
  const s1 = w.sent();
  for (let k = 0; k < 500; k++) await tick(); // 2 s: the delay is measured again as it lapses
  assert.ok(
    w.sent() - s1 >= 0.85 * 500,
    `and still busy over 2 s: ${w.sent() - s1} submits of 4 ms in 2 s`,
  );
  assert.ok(w.s.ahead <= 16 + 1e-9, `no more than the budget is estimated ahead: ${w.s.ahead}`);
  assert.ok(
    w.s.queued <= 66 + 16 + 6 + 4 + 1e-9,
    `unacknowledged work: at most the delay and the budget: ${w.s.queued}`,
  );
});

// a GPU slower than the estimates (the store passes, heads and draws are not in them): what is on the GPU's queue stays
// near the budget, however long the fill. Lateness that is backlog is not taken for the browser's reporting delay.
await check('a GPU slower than the estimates: its queue stays near the budget', async () => {
  const w = world();
  w.gpuWork('a', many(4, 2000));
  let gpuFree = w.t;
  const ends = [];
  let maxBehind = 0;
  for (let k = 0; k < 3000; k++) {
    while (ends.length < w.sent()) {
      gpuFree = Math.max(gpuFree, w.t) + 4 * 1.15;
      ends.push(gpuFree);
    } // 15% slower than estimated
    for (let i = 0; i < w.gpu.length; i++)
      if (!w.gpu[i].over && ends[i] + 2 <= w.t) await w.slice(); // acknowledged 2 ms after
    if (k > 1000) maxBehind = Math.max(maxBehind, gpuFree - w.t);
    w.advance(1);
  }
  assert.ok(
    maxBehind <= 12 + 4 + 2 + 4,
    `the GPU's queue stays near the budget: at most ${maxBehind.toFixed(1)} ms behind`,
  );
});

// a work whose step throws is dropped (fail), and a submit that fails frees its place; the rest carries on
await check('a work whose step throws is dropped; a failed submit frees its place', async () => {
  const w = world();
  const errs = [];
  w.s.onError = () => {};
  w.s.work({
    peek: () => 1,
    step() {
      throw new Error('lost');
    },
    fail: (e) => errs.push(e.message),
  });
  assert.deepEqual(errs, ['lost']);
  w.gpuWork('a', [4, 4, 4, 4]);
  w.gpu[0].fail(new Error('gpu'));
  await new Promise((r) => setImmediate(r));
  assert.equal(w.sent(), 4);
  assert.equal(w.s.queued, 12);
});

// a hold starts no job, but work already on the queue goes on (a switch waits for it)
await check('a hold starts no job, but work already on the queue goes on', async () => {
  const w = world();
  w.gpuWork('a', [4, 4, 4, 4]);
  w.s.hold('switch');
  await w.slice();
  assert.equal(w.sent(), 4);
});

// priorities: path frames before tiles before minis before refining. A refine is a job like the others: it starts
// whenever one may (one at a time), beside tile work and whatever the input, and the queue's priorities put its GPU
// work after theirs. Input never holds it; only a hold does (a switch of settings, the page's P key, a hidden tab).
await check('priorities: path, tiles, minis, refining; only a hold holds a refine', async () => {
  const w = world();
  const calls = [];
  const refine = w.source('refine', 3, ['slice', 'slice'], {
    job: () => ({ pause: () => calls.push('pause'), resume: () => calls.push('resume') }),
  });
  const minis = w.source('minis', 2, many('mini', 5));
  w.source('map', 1, many('image', 2));
  w.source('path', 0, ['image']);
  w.s.poke();
  assert.deepEqual(
    w.running.map((r) => r.name),
    ['path', 'map', 'map', 'minis', 'minis', 'minis', 'refine'],
    'by priority, up to the ceilings; a refine beside tile work',
  );
  assert.equal(w.s.inflight.slice, 1, 'one refine at a time');
  w.s.touch();
  w.s.moved();
  w.advance(100);
  assert.deepEqual(calls, [], 'input holds no refine');
  w.s.hold('switch');
  assert.deepEqual(calls, ['pause'], 'a switch of settings holds it');
  w.s.release('switch');
  assert.deepEqual(calls, ['pause', 'resume']);
  while (w.running.length) await w.finish();
  assert.equal(minis.list.length, 0);
  assert.equal(refine.list.length, 0, 'the next refine started when the first was done');
});

// a refine's GPU work goes after tile work: while a tile's work waits, the refine's slices wait; between a tile's
// works, while the budget has room, they go
await check("a refine's GPU work goes after tile work", async () => {
  const w = world();
  w.gpuWork('refine', [4, 4], { kind: 'slice', priority: 3 });
  assert.equal(w.sent('refine'), 2, 'the queue to itself: it goes');
  w.gpuWork('tile', [4, 4, 4, 4], { kind: 'image', priority: 1 });
  w.gpuWork('refine2', [4], { kind: 'slice', priority: 3 });
  assert.equal(w.sent('tile'), 1, 'the tile takes the room left');
  await w.slice('refine');
  await w.slice('refine');
  assert.equal(w.sent('tile'), 3);
  assert.equal(w.sent('refine2'), 0, 'tile work waiting: the refine waits');
  await w.slice('tile');
  assert.equal(w.sent('tile'), 4);
  assert.equal(w.sent('refine2'), 0);
  await w.slice('tile');
  assert.equal(w.sent('refine2'), 1, 'the tile all submitted: the refine takes the room');
});

// while touched or moving, a refine starts all the same (its GPU work waits its turn in the queue)
await check('while touched or moving, a refine starts all the same', async () => {
  const w = world();
  w.source('refine', 3, ['slice']);
  w.s.touch();
  w.s.poke();
  assert.equal(kinds(w), 'slice');
  const v = world();
  v.source('refine', 3, ['slice']);
  v.s.moved();
  v.s.poke();
  assert.equal(kinds(v), 'slice');
});

// hold / release (the page's P key, a switch of model, a hidden tab, a lost GPU): nothing starts, a refine is held
await check('hold / release: nothing starts, a refine is held', async () => {
  const w = world();
  w.source('map', 1, many('image', 5));
  w.s.hold('switch');
  w.s.hold('hidden');
  w.s.poke();
  assert.equal(w.running.length, 0);
  w.s.release('switch');
  assert.equal(w.running.length, 0);
  w.s.release('hidden');
  assert.equal(w.running.length, 3, 'released: it starts without a poke');
});

// a job that rejects frees its place; a source that throws is skipped, the others still run
await check('a job that rejects frees its place; a source that throws is skipped', async () => {
  const w = world();
  const src = w.source('map', 1, many('image', 4));
  w.s.source({
    name: 'bad',
    priority: 0,
    next() {
      throw new Error('boom');
    },
  });
  const errs = [];
  w.s.onError = (e) => errs.push(e.message);
  w.s.poke();
  assert.equal(w.running.length, 3);
  assert.deepEqual(errs, ['boom']);
  w.running.shift().fail(new Error('gpu'));
  await null;
  await null;
  await null;
  assert.equal(w.s.inflight.image, 3, 'the place of a failed job is taken by the next');
  assert.equal(src.list.length, 0);
});

// a job that throws when started (not a promise) is handled the same
await check('a job that throws when started is handled the same', async () => {
  const w = world();
  let n = 0;
  w.s.source({
    name: 'x',
    priority: 1,
    next: (can) =>
      can.image && n++ < 2
        ? {
            kind: 'image',
            run() {
              throw new Error('sync');
            },
          }
        : null,
  });
  w.s.onError = () => {};
  w.s.poke();
  await null;
  await null;
  await null;
  assert.deepEqual(w.s.inflight, { image: 0, preview: 0, mini: 0, slice: 0 });
});

// run(): starts at once whatever the limits, and is counted; a refine under way is not held (the queue's priorities
// put the path frame's work first)
await check('run(): starts at once whatever the limits, and is counted', async () => {
  const w = world();
  const calls = [];
  w.source('refine', 3, ['slice'], {
    job: () => ({ pause: () => calls.push('pause'), resume: () => calls.push('resume') }),
  });
  w.s.poke();
  assert.equal(w.s.inflight.slice, 1);
  w.s.moved();
  let done;
  const p = w.s.run(
    'image',
    () =>
      new Promise((r) => {
        done = r;
      }),
  );
  assert.equal(w.s.inflight.image, 1);
  assert.deepEqual(calls, []);
  w.s.run('image', () => new Promise(() => {}));
  assert.equal(w.s.inflight.image, 2, 'past the moving limit of one');
  done(7);
  assert.equal(await p, 7);
  await null;
  await null;
  assert.equal(w.s.inflight.image, 1);
  w.s.hold('x');
  w.s.hold('x');
  w.s.release('x');
  assert.equal(w.s.held, false);
});

// a source removed (a view let go) is never asked again; the others carry on
await check('a source removed is never asked again', async () => {
  const w = world();
  const gone = {
    name: 'gone',
    priority: 0,
    asked: 0,
    next() {
      gone.asked++;
      return null;
    },
  };
  const remove = w.s.source(gone);
  w.source('map', 1, many('image', 2));
  w.s.poke();
  assert.ok(gone.asked > 0);
  const n = gone.asked;
  remove();
  remove();
  w.s.poke();
  await w.finish();
  assert.equal(gone.asked, n);
  assert.equal(w.s.inflight.image, 1);
});

// many touches arm one timer, not one each
await check('many touches arm one timer', async () => {
  let timers = 0,
    t = 0;
  const s = createSched({
    now: () => t,
    timer: () => {
      timers++;
    },
  });
  for (let i = 0; i < 500; i++) {
    t += 5;
    s.touch();
  }
  assert.equal(timers, 1);
});

// probe ack records its reporting delay before adjusting drainAt, so submits queued right behind it do not stall
await check('probe ack records its reporting delay before adjusting drainAt', async () => {
  const w = world();
  w.gpuWork('a', [4, 4, 4, 4, 4]);
  assert.equal(w.sent(), 3); // 12 ms queued at t = 1000
  w.advance(54); // submit 0 (idle probe) ack arrives 50 ms late (4 ms GPU + 50 ms delay)
  await w.slice();
  // submits 1 and 2 finished at t = 1012, well before t = 1054; with delay recorded first, ahead() is 0 and next submits go
  assert.equal(w.sent(), 5, 'probe ack did not add phantom reporting-delay backlog to drainAt');
});

// first frame(t) with t < 1000 does not count as a slow frame
await check('first frame(t) with t < 1000 does not count as a slow frame', async () => {
  let t = 500;
  const s = createSched({ now: () => t, timer: () => {} });
  s.moved();
  s.frame(t);
  assert.equal(s.stats.slowFrames, 0);
});

// the feed timer (feedTimerAt) is set again, earlier, when a priority-0 frame raises the limit (a path frame waiting: at least GPUQ.still)
await check('the feed timer is set earlier when a priority-0 frame raises the limit', async () => {
  const w = world();
  w.s.fixedBudget = 4; // budget 4
  w.gpuWork('tile', [10, 4], { kind: 'image', priority: 1 });
  assert.equal(w.sent(), 1); // waits 10 ms for tile[0]
  w.advance(1); // 9 ms left on tile[0]
  w.gpuWork('path', [4], { kind: 'image', priority: 0 }); // raises the limit to 12: fits when ahead = 8 (wait 1 ms, not 9)
  w.advance(1);
  assert.equal(w.sent(), 2, 'earlier wakeup fired once the limit rose for the priority-0 frame');
});

// drainAt clamps when queued hits 0 (genuine early-ack test) + busy startup frames do not miscalibrate interval
await check('drainAt clamps when queued hits 0; busy frames do not set the interval', async () => {
  const w = world();
  w.gpuWork('early', [10]); // drainAt = now + 10
  w.advance(2); // early ack at +2 ms (8 ms before estimated drainAt)
  await w.slice();
  assert.equal(w.s.queued, 0);
  w.gpuWork('next', [4]); // with clamp: drainAt = now + 4; without clamp: drainAt = now + 12
  w.advance(4);
  assert.equal(w.s.ahead, 0, 'drainAt clamped on early empty queue so next work ahead() reaches 0 on time');
  await w.slice();
  // Busy 45 ms startup frames must NOT pull display interval to 34 ms
  w.gpuWork('busy', [8, 8, 8, 8]);
  w.frames(15, 45);
  assert.ok(w.s.stats.interval < 20, `busy 45 ms frames did not pollute display interval: ${w.s.stats.interval}`);
  w.advance(40);
  while (w.s.queued > 0) await w.slice();
  w.frames(20, 6.94);
  assert.ok(w.s.stats.interval < 8, `clean idle frames calibrate 144 Hz interval: ${w.s.stats.interval}`);
});

// P2: PROBE_MS (10 s) drain submits idle probe and does NOT re-arm a second drain while that probe is in flight
await check('PROBE_MS drain submits an idle probe and arms no second drain', async () => {
  const w = world();
  // Seed initial delay (20 ms) at t = 1000
  w.gpuWork('seed', [4]);
  w.advance(24);
  await w.slice('seed');
  // Advance past PROBE_MS (10 s) so lates is stale (!fresh())
  w.advance(10500);
  // Queue fills: first submit is idle (queued === 0 -> probeInFlight = true), next 2 fill budget (12 ms),
  // 4th hits full() while probeInFlight is STILL true -> must NOT set probing = true!
  w.gpuWork('p', many(4, 10));
  assert.equal(w.sent('p'), 3, 'first 3 slices fill the 12 ms budget');
  // Advance 4 ms so slice 0 is estimated done (ahead drops to 8 ms -> slice 3 fits), BEFORE slice 0 acks (20 ms delay!)
  w.advance(4);
  assert.equal(
    w.sent('p'),
    4,
    'probeInFlight prevented double-drain re-arm: slice 3 submitted on timer before idle probe acked',
  );
  // Advance another 4 ms: slice 4 also goes while idle probe is still in flight
  w.advance(4);
  assert.equal(w.sent('p'), 5, 'queue keeps feeding smoothly during idle probe round-trip');
});

// moving: a slice larger than the limit (13 ms, limit 12) goes alone, and the next waits for its acknowledgement
// even when it is estimated done and the acknowledgement cap (a 12 ms reporting delay) has room
await check('moving: slices over the limit do not stack', async () => {
  const w = world({ MOVE_MS: 160 });
  w.frames(20, 16.67);
  w.gpuWork('probe', [2]); // a 12 ms reporting delay
  w.advance(14);
  await w.slice('probe');
  w.s.moved();
  w.gpuWork('big', [13, 13, 13]);
  assert.equal(w.sent('big'), 1, 'an oversized slice goes alone');
  w.advance(13);
  assert.equal(w.sent('big'), 1, 'the second waits for the acknowledgement');
  await w.slice('big');
  assert.equal(w.sent('big'), 2, 'the acknowledgement releases it');
});

// frame(t) feeds the queue when the timers lag (here: a timer that never fires)
await check('frame(t) feeds the queue when timers lag', async () => {
  let t = 5000;
  const s = createSched({ now: () => t, timer: () => {} });
  s.fixedBudget = 0;
  let sent = 0;
  s.work({
    peek: () => (sent < 5 ? 4 : null),
    step() {
      sent++;
      return new Promise(() => {});
    },
  });
  assert.equal(sent, 3, '3 x 4 ms fill the 12 ms');
  t += 4; // the first is estimated done: a 4th fits
  s.frame(t);
  s.frame(t + 1); // the 2nd call has a gap, and feeds
  assert.equal(sent, 4, 'frame(t) fed the queue with no timer');
});

// No frame time changes what the queue does: 2 s of 45 ms frames with the GPU busy, moving and still, leave the budget
// and the display's interval as they were, whether the budget is auto or fixed. The slow frames are only counted.
await check('45 ms frames for 2 s, moving and still, leave the budget unchanged', async () => {
  for (const fixed of ['auto', 0, 32])
    for (const moving of [true, false]) {
      const w = world({ MOVE_MS: 160 }),
        say = `budget ${fixed}, ${moving ? 'moving' : 'still'}`;
      w.s.fixedBudget = fixed;
      w.frames(20, 16.67); // a 60 Hz display, measured while idle
      w.gpuWork('fill', many(4, 4000));
      const b0 = w.s.budget,
        iv0 = w.s.stats.interval,
        q0 = w.s.queued;
      for (let i = 0; i < 45; i++) {
        if (moving) w.s.moved();
        w.frames(1, 45);
      }
      assert.equal(w.s.state, moving ? 'moving' : 'still', say);
      assert.equal(w.s.budget, b0, `${say}: the budget`);
      assert.equal(w.s.stats.interval, iv0, `${say}: the display's interval`);
      assert.ok(w.s.queued >= q0, `${say}: the queue is as full as it was`);
      assert.equal(w.s.stats.slowFrames, moving ? 45 : 0, `${say}: slow frames are counted while moving`);
    }
});

// A page thread that wakes only every 17 ms (a whole 60 Hz frame busy: timers and acknowledgements all land then),
// 5 ms slices, a fake serial GPU: with a 32 ms budget the GPU is over 95% busy, and what is really on its queue
// stays under the budget plus one slice. Moving or still, the same.
await check('a page waking every 17 ms keeps the GPU busy, the backlog under budget + slice', async () => {
  for (const moving of [true, false]) {
    const w = world({ MOVE_MS: 160 });
    w.s.fixedBudget = 32;
    w.gpuWork('fill', many(5, 4000));
    const ends = [];
    let gpuFree = w.t,
      idleMs = 0,
      maxBacklog = 0,
      t0 = null;
    const submitted = () => {
      while (ends.length < w.sent()) {
        if (t0 !== null) idleMs += Math.max(0, w.t - gpuFree);
        gpuFree = Math.max(gpuFree, w.t) + 5;
        ends.push(gpuFree);
      }
      if (t0 !== null) maxBacklog = Math.max(maxBacklog, gpuFree - w.t);
    };
    submitted();
    for (let k = 0; k < 300; k++) {
      if (k === 60) t0 = w.t; // 1 s in: the reporting delay is learnt
      if (moving) w.s.moved();
      w.advance(17); // the page wakes: its timers, then the acknowledgements of what the GPU has done
      submitted();
      for (let i = 0; i < w.gpu.length; i++)
        if (!w.gpu[i].over && ends[i] <= w.t) {
          await w.slice();
          submitted();
        }
    }
    const busy = 1 - idleMs / (w.t - t0),
      say = moving ? 'moving' : 'still';
    assert.ok(busy > 0.95, `${say}: the GPU is ${(100 * busy).toFixed(1)}% busy`);
    assert.ok(maxBacklog <= 32 + 5 + 1e-9, `${say}: at most ${maxBacklog.toFixed(1)} ms on the GPU's queue`);
  }
});

// reset() (a switch of model): the probe and the estimate start afresh; the display's interval and the budget are kept
await check('reset(): the estimate starts afresh, the display interval and the budget are kept', async () => {
  const w = world({ MOVE_MS: 160 });
  w.frames(20, 6.94);
  w.gpuWork('q', [4]);
  w.advance(30); // acknowledged 26 ms late: the estimate moves later (shift)
  await w.slice('q');
  const iv = w.s.stats.interval,
    b = w.s.budget;
  w.s.reset();
  assert.equal(w.s.stats.interval, iv, 'reset() keeps the display interval');
  assert.equal(w.s.budget, b, 'and the budget');
  w.gpuWork('next', [4, 4, 4, 4]);
  assert.equal(w.sent('next'), 3, 'the queue fills to the budget from now');
  assert.equal(w.s.ahead, 12);
});

// frameScale: the fixed slice and kernel limits (5 ms, 8 ms) are for a 60 Hz frame; a faster display gets them in
// proportion to its frame, so one kernel still fits a 144 Hz frame (6.9 ms); never under 0.4, never over 1
await check('frameScale: 1 at 60 Hz and slower, in proportion above, 0.4 at the least', async () => {
  for (const [gap, want] of [[16.7, 1], [33.3, 1], [8.33, 8.33 / (1000 / 60)], [6.94, 6.94 / (1000 / 60)], [4.17, 0.4]]) {
    const w = world();
    w.frames(30, gap);
    assert.ok(Math.abs(w.s.frameScale - want) < 0.01, `${gap} ms frames: ${w.s.frameScale}, want ${want}`);
  }
});


// two sources at one priority take turns by the items they carry, for their weight: the noise globe (weight 2) gets
// two cells per map tile; a source that had nothing waiting joins level with the others, with no credit saved up
await check('two sources at one priority take turns by items, for their weight', async () => {
  const w = world();
  const map = { weight: 1 },
    globe = { weight: 2 };
  const add = (name, src) => w.gpuWork(name, [4], { kind: 'image', priority: 1, src, n: 1 });
  const drain = async () => {
    while (w.gpu.some((g) => !g.over)) {
      w.advance(4);
      await w.slice();
    }
  };
  w.gpuWork('block', [100], { kind: 'image', priority: 1 });
  for (let i = 1; i <= 4; i++) add('m' + i, map), add('g' + i, globe);
  w.advance(100);
  await drain();
  assert.deepEqual(
    w.gpu.map((g) => g.name).slice(1),
    ['m1', 'g1', 'g2', 'm2', 'g3', 'g4', 'm3', 'm4'],
    'two globe cells per map tile, then the map alone',
  );
  for (let i = 5; i <= 9; i++) add('m' + i, map); // the map alone for a while
  await drain();
  w.gpuWork('block2', [100], { kind: 'image', priority: 1 });
  add('m10', map), add('m11', map);
  for (let i = 5; i <= 8; i++) add('g' + i, globe);
  w.advance(100);
  await drain();
  assert.deepEqual(
    w.gpu.map((g) => g.name).slice(-6),
    ['m10', 'g5', 'g6', 'm11', 'g7', 'g8'],
    'the globe back after a pause: turns again, not every cell first',
  );
});

if (failed.length) {
  console.error(`sched.js: ${failed.length} of ${ran} checks failed:\n  ${failed.join('\n  ')}`);
  process.exit(1);
}
console.log(`sched.js: all ${ran} checks passed`);
