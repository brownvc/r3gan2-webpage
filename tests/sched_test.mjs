// Tests for sched.js (the one scheduler of the map's GPU work). Run: node tests/sched_test.mjs
import assert from 'node:assert/strict';
import { createSched, planSlices, GPUQ, CEIL } from '../src/sched.js';
Object.assign(CEIL, { image: 3, preview: 8, mini: 3, slice: 1 }); // the ceilings these checks count on
Object.assign(GPUQ, { slice: 4, still: 12, touched: 8, moving: 8, deep: 48 }); // the queue's sizes these checks count on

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

// still: everything up to the ceilings (3 images, 8 previews), the full pipeline
{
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
}

// planSlices: consecutive op ranges covering [from, upTo), each within the target unless one op alone is over it
{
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
}

// the GPU queue: still, up to GPUQ.still ms submitted and not done; each submit that finishes makes room for the next
{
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
}

// a work once begun is submitted to its end before another starts (one network's buffers); then lower priority first,
// in the order asked within a priority
{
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
}

// a kind with a work waiting on the queue starts no other job until that work is all submitted; other kinds may
{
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
}

// context: the job being started (its kind, its source's priority, the source, its tiles); run(): priority 0
{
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
}

// moving: GPUQ.moving x level, so a movement starting at level 0 has one slice on the GPU at a time; touched: GPUQ.touched
{
  const w = world();
  w.s.moved();
  assert.equal(w.s.state, 'moving');
  assert.equal(w.s.budget, 0);
  w.gpuWork('a', many(4, 12));
  assert.equal(w.sent(), 1);
  await w.slice();
  assert.equal(w.sent(), 2);
  w.advance(100);
  w.s.moved();
  w.advance(250);
  assert.equal(w.s.state, 'moving');
  w.advance(100);
  assert.equal(w.s.state, 'touched');
  assert.equal(w.s.budget, 8);
  assert.ok(
    w.s.ahead > 0 && w.s.ahead <= 8 + 1e-9 && w.sent() > 2,
    'the view has stopped: the queue fills without a poke',
  );
  w.advance(1600);
  assert.equal(w.s.state, 'still');
  assert.ok(w.s.ahead <= 12 + 1e-9);
}

// acknowledgements late (in some sessions every completion signal came ~66 ms after its submit): the queue goes by
// its estimate of the GPU's work still ahead, so the GPU is kept busy (4 ms slices: about one submit each 4 ms), and
// no more than the budget is estimated ahead; unacknowledged work is capped at the reporting delay plus the budget
{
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
}

// a GPU slower than the estimates (the store passes, heads and draws are not in them): what is on the GPU's queue stays
// near the budget, however long the fill. Lateness that is backlog is not taken for the browser's reporting delay.
{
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
}

// moving at level 0 (a budget under one submit): the next submit goes once the one ahead is estimated done, not a
// submit's length after that
{
  const w = world();
  w.s.moved();
  w.gpuWork('a', many(4, 6));
  assert.equal(w.sent(), 1);
  w.advance(30);
  await w.slice();
  assert.equal(w.sent(), 2, 'acknowledged (26 ms late): the next goes');
  w.advance(4);
  assert.equal(w.sent(), 3, 'estimated done 4 ms later: the next goes, with no acknowledgement');
}

// a path frame (priority 0) waiting: the queue takes GPUQ.still even while moving, the begun work's slices too, so the
// frame is not held up by a movement's small budget
{
  const w = world();
  w.s.moved();
  w.gpuWork('tile', [4, 4, 4], { kind: 'image', priority: 1 });
  assert.equal(w.sent(), 1);
  w.gpuWork('path', [4, 4], { kind: 'image', priority: 0 });
  assert.deepEqual(
    w.gpu.map((g) => g.name),
    ['tile', 'tile', 'tile'],
  );
  await w.slice();
  assert.deepEqual(
    w.gpu.map((g) => g.name),
    ['tile', 'tile', 'tile', 'path'],
  );
  await w.slice();
  await w.slice();
  await w.slice();
  await w.slice();
  w.gpuWork('more', [4, 4], { kind: 'image', priority: 1 });
  assert.equal(w.sent('more'), 1, 'no frame waiting: the moving budget again');
}

// a work whose step throws is dropped (fail), and a submit that fails frees its place; the rest carries on
{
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
}

// fences that come back late do not change the budget (the estimate of what is ahead covers them); touched and
// moving keep theirs
{
  const w = world();
  w.gpuWork('a', many(4, 400));
  const b0 = w.s.budget;
  for (let i = 0; i < 40; i++) {
    w.advance(60);
    await w.slice();
  }
  assert.equal(w.s.budget, b0, 'late fences: the still budget stays');
  w.s.touch();
  assert.equal(w.s.budget, 8, 'touched: its own');
}

// a hold starts no job, but work already on the queue goes on (a switch waits for it)
{
  const w = world();
  w.gpuWork('a', [4, 4, 4, 4]);
  w.s.hold('switch');
  await w.slice();
  assert.equal(w.sent(), 4);
}

// the controller: clean frames raise the level (and the moving budget), slow frames halve it, a new movement starts
// from half of what held
{
  const w = world();
  const keepMoving = (n, gap) => {
    for (let i = 0; i < n; i++) {
      w.s.moved();
      w.frames(1, gap);
    }
  };
  w.frames(30, 16.7); // idle frames: the display's interval
  w.s.moved();
  assert.equal(w.s.budget, 0);
  keepMoving(120, 16.7);
  const up = w.s.level;
  assert.ok(
    up > 0.25 && w.s.budget > 2,
    `clean frames raise the level: ${up}, budget ${w.s.budget} ms`,
  );
  keepMoving(40, 16.7);
  for (let k = 0; k < 6; k++) {
    keepMoving(3, 40);
    keepMoving(12, 16.7);
  }
  const down = w.s.level;
  assert.ok(down < up, `slow frames lower it: ${up} -> ${down}`);
  keepMoving(200, 16.7);
  const held = w.s.level;
  assert.ok(held > down);
  w.advance(2000);
  assert.equal(w.s.state, 'still');
  w.s.moved();
  assert.ok(
    Math.abs(w.s.level - held / 2) < 1e-9,
    `the next movement starts at half: ${held} -> ${w.s.level}`,
  );
  assert.ok(
    w.s.stats.interval > 15 && w.s.stats.interval < 18.5,
    `display interval ${w.s.stats.interval}`,
  );
}

// priorities: path frames before tiles before minis before refining. A refine is a job like the others: it starts
// whenever one may (one at a time), beside tile work and whatever the input, and the queue's priorities put its GPU
// work after theirs. Input never holds it; only a hold does (a switch of settings, P, a hidden tab).
{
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
}

// a refine's GPU work goes after tile work: while a tile's work waits, the refine's slices wait; between a tile's
// works, while the budget has room, they go
{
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
}

// while touched or moving, a refine starts all the same (its GPU work waits its turn in the queue)
{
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
}

// hold / release (the P key, a switch of model, a hidden tab, a lost GPU): nothing starts, a refine is held
{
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
}

// a job that rejects frees its place; a source that throws is skipped, the others still run
{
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
}

// a job that throws when started (not a promise) is handled the same
{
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
}

// run(): starts at once whatever the limits, and is counted; a refine under way is not held (the queue's priorities
// put the path frame's work first)
{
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
}

// a source removed (a view let go) is never asked again; the others carry on
{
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
}

// many touches arm one timer, not one each
{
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
}

// probe ack records its reporting delay before adjusting drainAt, so submits queued right behind it do not stall
{
  const w = world();
  w.gpuWork('a', [4, 4, 4, 4, 4]);
  assert.equal(w.sent(), 3); // 12 ms queued at t = 1000
  w.advance(54); // submit 0 (idle probe) ack arrives 50 ms late (4 ms GPU + 50 ms delay)
  await w.slice();
  // submits 1 and 2 finished at t = 1012, well before t = 1054; with delay recorded first, ahead() is 0 and next submits go
  assert.equal(w.sent(), 5, 'probe ack did not add phantom reporting-delay backlog to drainAt');
}

// first frame(t) with t < 1000 does not count as a slow frame
{
  let t = 500;
  const s = createSched({ now: () => t, timer: () => {} });
  s.moved();
  s.frame(t);
  assert.equal(s.stats.slowFrames, 0);
}

// armed2 reschedules earlier when a priority-0 frame raises the budget
{
  const w = world();
  w.s.moved(); // budget 0
  w.gpuWork('tile', [10, 4], { kind: 'image', priority: 1 });
  assert.equal(w.sent(), 1); // waits 10 ms for tile[0]
  w.advance(1); // 9 ms left on tile[0]
  w.gpuWork('path', [4], { kind: 'image', priority: 0 }); // raises budget to 12: fits when ahead = 8 (wait 1 ms, not 9)
  w.advance(1);
  assert.equal(w.sent(), 2, 'earlier wakeup fired once budget rose for priority-0 frame');
}

// smoothMove: starts warm for clean frames (capped by display interval), keeps level across clean moves, backs off on slow frames
{
  const w = world({ smoothMove: true, MOVE_MS: 160 });
  w.frames(20, 6.94); // 144 Hz display interval
  w.s.moved();
  assert.ok(w.s.budget > 2.5 && w.s.budget < 6.94, `144 Hz smoothMove budget starts warm and under one frame: ${w.s.budget}`);
  for (let i = 0; i < 40; i++) {
    w.s.moved();
    w.frames(1, 6.94);
  }
  const hi = w.s.level;
  assert.ok(hi > 0.7 && w.s.budget < 6.94, `clean 144 Hz moves climb while staying under display interval: lvl=${hi} bud=${w.s.budget}`);
  w.advance(500);
  assert.equal(w.s.state, 'touched');
  w.s.moved();
  assert.ok(w.s.level >= 0.65, `new move after clean frames stays warm (no drop to 0): ${w.s.level}`);
  // slow frames immediately halve level and mark hadSlowMove so next move also starts lower
  const moveFrames = (n, gap) => {
    for (let i = 0; i < n; i++) {
      w.s.moved();
      w.frames(1, gap);
    }
  };
  for (let k = 0; k < 3; k++) {
    moveFrames(3, 25);
    moveFrames(30, 6.94);
  }
  const low = w.s.level;
  assert.ok(low < hi, `slow frames still back off smoothMove: ${hi} -> ${low}`);
  w.advance(500);
  w.s.moved();
  assert.ok(w.s.level <= low / 2 + 1e-9, `new move after slow frames halves level: ${low} -> ${w.s.level}`);
  // Drive level to 0, then one clean window (level=0.2) must NOT snap next move straight back to 0.8
  for (let k = 0; k < 6; k++) {
    moveFrames(3, 25);
    moveFrames(30, 6.94);
  }
  assert.equal(w.s.level, 0, 'repeated stutter drops level to 0');
  moveFrames(40, 6.94); // one clean window -> level = 0.2 (< 0.6)
  assert.ok(w.s.level > 0 && w.s.level < 0.6, `single clean window climbs gently: ${w.s.level}`);
  w.advance(500);
  w.s.moved();
  assert.ok(w.s.level < 0.25, `next move does not snap to 0.8 while hadSlowMove still active: ${w.s.level}`);
}

// drainAt clamps when queued hits 0 (genuine early-ack test) + busy startup frames do not miscalibrate interval
{
  const w = world({ smoothMove: true });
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
}

// batchCeil halves to clean power-of-two on sustained slow active frames and recovers after 1 s of clean active frames
{
  const w = world({ smoothMove: true });
  w.frames(20, 16.67); // calibrate 60 Hz idle interval
  w.gpuWork('heavy', [4, 4, 4, 4, 4, 4, 4, 4]);
  w.s.noteBatch(10); // non-power-of-two tail batch
  w.frames(4, 50); // 4 slow frames (> 36 ms & > 2.5x interval) spanning 200 ms
  w.frames(7, 50); // past 500 ms window -> halves pow2(10)=8 -> 4
  assert.equal(w.s.batchCeil, 4, `batchCeil halved to clean power of two (got ${w.s.batchCeil})`);
  w.frames(70, 16.67); // > 1000 ms clean active frames -> recovers 4 -> 8
  assert.equal(w.s.batchCeil, 8, `batchCeil recovered cleanly after 1 s (got ${w.s.batchCeil})`);
}

// moving stutter halves batchCeil on the very first 250 ms window (level 0.8 -> 0.4) instead of waiting 1+ s
{
  const w = world({ smoothMove: true });
  w.frames(20, 16.67);
  w.gpuWork('heavy', [4, 4, 4, 4, 4, 4, 4, 4]);
  w.s.noteBatch(16);
  for (let i = 0; i < 6; i++) {
    w.s.moved();
    w.frames(1, 50); // 6 x 50 ms = 300 ms (> 250 ms window) of slow moving frames
  }
  assert.equal(w.s.batchCeil, 8, `moving stutter halved batchCeil in first 250 ms window (got ${w.s.batchCeil})`);
}
// batchCeil supports high-batch workstation GPUs up to 256 and halves/recovers cleanly at 128/256
{
  const w = world({ smoothMove: true });
  assert.equal(w.s.batchCeil, 256, 'initial batchCeil allows adaptive scaling up to 256');
  w.frames(20, 16.67);
  w.gpuWork('big', [4, 4, 4, 4, 4, 4, 4, 4]);
  w.s.noteBatch(128);
  w.frames(11, 50); // > 500 ms slow active window -> halves 128 -> 64
  assert.equal(w.s.batchCeil, 64, `high-batch stutter halves 128 -> 64 (got ${w.s.batchCeil})`);
  w.frames(70, 16.67); // > 1000 ms clean active frames -> recovers 64 -> 128
  assert.equal(w.s.batchCeil, 128, `recovers 64 -> 128 (got ${w.s.batchCeil})`);
}

// busy 33 ms startup frames must not poison interval from 60 Hz to 30 Hz, and lowPower (setFastMove(false))
// keeps strictly 1 short unacknowledged slice in flight while moving at level 0 even under 25 ms reporting delay
{
  const w = world({ smoothMove: true });
  w.gpuWork('boot', [4, 4, 4, 4, 4, 4, 4, 4]);
  w.frames(15, 33.3); // busy startup stutter < 40 ms must NOT calibrate interval to 33.3 ms
  assert.ok(w.s.stats.interval < 18, `busy 33 ms startup frames did not poison 60 Hz interval: ${w.s.stats.interval}`);
  while (w.s.queued > 0) await w.slice();
  w.frames(15, 16.67); // true GPU-idle frames calibrate 60 Hz
  // Measure a 25 ms reporting delay while still
  w.gpuWork('probe', [2]);
  w.advance(27);
  await w.slice();
  // Switch to laptop / !fastGPU mode
  w.s.setFastMove(false);
  assert.equal(w.s.level, 0, 'lowPower laptop mode starts moving at level 0');
  assert.equal(w.s.budget, GPUQ.still * w.s.stillScale, 'one still budget on every GPU: no lowPower cut');
  w.s.moved();
  assert.equal(w.s.budget, 0, 'lowPower moving starts at budget 0');
  w.gpuWork('pan', [2.5, 2.5, 2.5, 2.5]);
  assert.equal(w.sent('pan'), 1, 'lowPower moving sends 1 slice');
  w.advance(10); // ahead() drops to 0, delay() is 25 ms, but slice 1 is NOT acknowledged yet
  assert.equal(w.sent('pan'), 1, 'lowPower moving does not stack unacknowledged slices while slice 1 is in flight');
  await w.slice('pan');
  assert.equal(w.sent('pan'), 2, 'acknowledging slice 1 immediately releases slice 2');
}

// P2: PROBE_MS (10 s) drain submits idle probe and does NOT re-arm a second drain while that probe is in flight
{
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
}

// Adaptive desktop budgets: still GPUQ.still * stillScale as everywhere, touched < 1 frame on 144 Hz, moving fits short slices
// under 1 display frame, and frame(t) wakes feed() when timers lag
{
  const w = world({ smoothMove: true, MOVE_MS: 160 });
  assert.equal(w.s.budget, GPUQ.still, 'one still budget on every GPU');
  w.frames(20, 6.94); // calibrate 144 Hz
  w.s.touch();
  assert.ok(w.s.budget > 5.5 && w.s.budget < 6.94, `144 Hz touched budget stays under 1 frame: ${w.s.budget}`);
  w.s.moved();
  assert.ok(w.s.budget > 4.0 && w.s.budget < 6.94, `144 Hz moving budget fits 2 short slices under 1 frame: ${w.s.budget}`);
  // Simulate a lagging timer (suppress timer firing) and confirm frame(t) wakes feed()
  let t = 5000;
  const s = createSched({ now: () => t, timer: () => {}, smoothMove: true });
  let k = 0;
  const slices = [4, 4, 4, 4, 4];
  let sent = 0;
  s.work({
    peek: () => (k < slices.length ? slices[k] : null),
    step() {
      k++;
      sent++;
      return new Promise(() => {});
    },
  });
  assert.equal(sent, 3, '3 x 4 ms slices fill the 12 ms still budget (a 4th would be 16 > 12)');
  t += 4; // 4 ms elapsed -> ahead = 8 ms, 8 + 4 = 12 <= 12, queued + 4 = 16 <= ackCap (16) -> slice 4 fits
  s.frame(t);
  s.frame(t + 1); // 2nd call has valid gap and calls feed()
  assert.equal(sent, 4, 'frame(t) woke feed() when setTimeout lagged');
}

// Closed-loop stillScale works before idle calibration (via ivEst), catches 15-25 ms lag on 144 Hz, and recovers cleanly
{
  const w = world({ smoothMove: true, MOVE_MS: 160 });
  w.gpuWork('heavy', many(5, 20));
  w.frames(5, 6.94); // busy 144 Hz frames seed ivEst without needing idle.length >= 10
  assert.ok(w.s.stats.ivEst < 8, `ivEst detects 144 Hz while busy: ${w.s.stats.ivEst}`);
  assert.equal(w.s.stillScale, 1);
  // 16 ms frames (> max(6.94+5, 1.45*6.94) = 11.94 ms) over 250 ms immediately drop stillScale & still budget
  w.frames(16, 16);
  assert.ok(w.s.stillScale < 0.7, `stillScale tightened on 16 ms lag at 144 Hz: ${w.s.stillScale}`);
  assert.ok(w.s.budget < 11, `still budget tightened proportionally: ${w.s.budget}`);
  const dipped = w.s.stillScale;
  // Clean 6.94 ms frames recover stillScale back up
  w.frames(160, 6.94);
  assert.ok(w.s.stillScale > dipped, `clean busy frames recover stillScale: ${dipped} -> ${w.s.stillScale}`);
}

// Frames slow for a reason that is not this page's GPU work (a laptop on battery, a hot phone, power saving, a slower
// display): cutting the budget does not shorten them, so the page takes the new frame time as the display's interval
// and gives the budget back, instead of sitting at the floor for good (55 s for S's view on an 880M on battery, 8 Dec).
// When frames get quicker again (plugged in), the interval follows them down.
{
  const w = world({ smoothMove: true, MOVE_MS: 160 });
  w.frames(20, 16.7); // a 60 Hz display, measured while idle
  assert.ok(Math.abs(w.s.stats.interval - 16.7) < 0.1);
  w.gpuWork('fill', many(5, 4000)); // a long fill: the GPU always busy
  w.frames(30, 24.4); // frames now steadily 24.4 ms, whatever the budget
  assert.ok(w.s.stillScale < 1, `first it cuts: ${w.s.stillScale}`);
  w.frames(160, 24.4); // ~4 s more of the same
  assert.ok(Math.abs(w.s.stats.interval - 24.4) < 0.5, `the interval follows the frames: ${w.s.stats.interval}`);
  assert.ok(w.s.stillScale >= 0.9, `the budget comes back: ${w.s.stillScale}`);
  assert.equal(w.s.batchCeil, 256, 'and the batch ceiling');
  w.frames(120, 16.7); // plugged in again: quicker frames while still busy
  assert.ok(Math.abs(w.s.stats.interval - 16.7) < 0.5, `the interval comes back down: ${w.s.stats.interval}`);
  assert.ok(w.s.stillScale >= 0.9);
}
// Frames slowed by this page's own work still cut it: when cutting shortens the frames, the interval stays.
{
  const w = world({ smoothMove: true, MOVE_MS: 160 });
  w.frames(20, 16.7);
  w.gpuWork('fill', many(5, 4000));
  for (let i = 0; i < 40; i++) w.frames(1, w.s.stillScale > 0.5 ? 30 : 16.7); // slow until cut, then fine
  assert.ok(Math.abs(w.s.stats.interval - 16.7) < 0.5, `interval kept: ${w.s.stats.interval}`);
  assert.ok(w.s.stillScale < 1, `the cut stays while it helps: ${w.s.stillScale}`);
}

// GPU compositor backpressure (wdLat / qWait) tightens stillScale/level even when JS rAF stays 6.94 ms, and oversized
// moving slices (ms > limit) never stack back-to-back while queued > 0
{
  const w = world({ smoothMove: true, MOVE_MS: 160 });
  w.frames(20, 6.94);
  // Seed small reporting delay (2 ms)
  w.gpuWork('probe', [2]);
  w.advance(4);
  await w.slice('probe');
  // Moving oversized-slice guard: budget at 144 Hz level=0.8 is ~4.55 ms; a 6 ms slice goes alone, next waits for ack
  w.s.moved();
  w.gpuWork('bigmv', [6, 6, 6]);
  assert.equal(w.sent('bigmv'), 1, 'oversized moving slice goes alone');
  w.advance(6); // ahead() drops to 0, but queued=6 > 0 and ms=6 > limit (~4.55) -> must NOT stack slice 2
  assert.equal(w.sent('bigmv'), 1, 'second oversized moving slice waits for ack instead of stacking peakQ');
  await w.slice('bigmv');
  assert.equal(w.sent('bigmv'), 2, 'acknowledging slice 1 immediately releases slice 2');
  while (w.s.queued > 0) await w.slice('bigmv');
  // Still wdLat backpressure: submit pairs so non-idle acks take 26 ms (qWait = 24 ms > qLim ~19 ms) over >250 ms
  w.advance(2000);
  assert.equal(w.s.state, 'still');
  w.gpuWork('q', many(5, 30));
  for (let i = 0; i < 12; i++) {
    w.advance(26);
    await w.slice('q');
  }
  assert.ok(w.s.stats.wdLat > 15, `wdLat tracks actual completion latency: ${w.s.stats.wdLat}`);
  assert.ok(w.s.stillScale < 1, `high qWait tightened stillScale without JS rAF drops: ${w.s.stillScale}`);
  // reset() restores fresh per-model pacing/health while preserving calibrated display interval
  w.s.noteBatch(16);
  w.frames(12, 30);
  const prevIv = w.s.stats.interval;
  w.s.reset();
  assert.equal(w.s.stillScale, 1, 'reset() restores stillScale to 1');
  assert.equal(w.s.batchCeil, 256, 'reset() restores batchCeil to 256');
  assert.equal(w.s.level, 0.8, 'reset() restores clean warm moving level');
  assert.equal(w.s.stats.wdLat, 0, 'reset() clears stale model wdLat');
  assert.equal(w.s.stats.interval, prevIv, 'reset() preserves calibrated display interval');
}

// two sources at one priority take turns by the items they carry, for their weight: the noise globe (weight 2) gets
// two cells per map tile; a source that had nothing waiting joins level with the others, with no credit saved up
{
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
}

console.log('sched.js: all checks passed');
