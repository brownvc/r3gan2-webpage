// node tests/refine_test.mjs — lab.refineSource's control flow (lab.js: refineSourceWith), with a stub scheduler and a
// stub full decoder: when a refine starts, that only one runs, when it is dropped, its commit and its failure
import assert from 'node:assert/strict';
globalThis.navigator ??= {}; // lab.js reads it as it loads
const { refineSourceWith } = await import('../src/lab.js');

// A lab of stubs. generate() stays pending until the test settles it (gen.ok / gen.fail); fullCancel rejects it as the
// lab does ('cancelled').
function setup(over = {}) {
  const log = [];
  let src = null,
    gen = null;
  const lab = {
    sched: {
      context: null,
      source(s) {
        src = s;
        return () => log.push('removed');
      },
    },
    fullPause: () => log.push('pause'),
    fullResume: () => log.push('resume'),
    fullCancel() {
      log.push('fullCancel');
      if (gen) gen.fail(new Error('cancelled'));
    },
    classVec: (mix) => [mix, mix + 1],
    generate: (...a) =>
      new Promise((ok, fail) => {
        log.push(['generate', a]);
        gen = { ok, fail };
      }),
  };
  const st = { ok: true, idle: true, wanted: true, target: { id: 7 }, okAt: true, ready: Promise.resolve() };
  const p = { sink: { s: 1 }, cancel: () => log.push('p.cancel') };
  const view = {
    name: 'test refine',
    ok: (at) => (at ? st.okAt : st.ok),
    idle: () => st.idle,
    pick: () => (log.push('pick'), st.target),
    wanted: (at) => (log.push(['wanted', at]), st.wanted),
    ready: () => st.ready,
    inputs: (at) => ({ z: 'z' + at.id, mix: 3, noise: 'noise' }),
    keepId: (at) => 'keep' + at.id,
    place: (at) => (log.push(['place', at]), p),
    commit: (at, q, r) => log.push(['commit', at, q, r]),
    failed: (e) => log.push(['failed', e.message]),
    ...over,
  };
  const rs = refineSourceWith(lab)(view);
  return { log, lab, st, p, rs, src: () => src, gen: () => gen };
}
const tick = () => new Promise((r) => setTimeout(r, 0));
const slice = { slice: true };

// registered once, at the lowest priority, under the view's name; remove is the scheduler's
{
  const t = setup();
  assert.equal(t.src().name, 'test refine');
  assert.equal(t.src().priority, 3);
  t.rs.remove();
  assert.deepEqual(t.log, ['removed']);
}

// the gate: no slice allowed, not ok, or not idle -> nothing starts and no tile is even picked
for (const [can, set] of [
  [{ slice: false }, {}],
  [slice, { ok: false }],
  [slice, { idle: false }],
]) {
  const t = setup();
  Object.assign(t.st, set);
  assert.equal(t.src().next(can), null);
  assert.equal(t.rs.refining, false);
  assert.deepEqual(t.log, []);
}

// nothing to pick -> nothing starts
{
  const t = setup();
  t.st.target = null;
  assert.equal(t.src().next(slice), null);
  assert.equal(t.rs.refining, false);
}

// a start: a 'slice' job; one at a time; the decoder's call; the commit; then the next may start
{
  const t = setup();
  const job = t.src().next(slice);
  assert.equal(job.kind, 'slice');
  assert.equal(t.rs.refining, true); // from the moment the job is handed over
  assert.equal(t.rs.at, t.st.target);
  assert.equal(t.src().next(slice), null); // one at a time
  job.pause();
  job.resume();
  assert.deepEqual(t.log, ['pick', 'pause', 'resume']);
  t.log.length = 0;
  t.lab.sched.context = { kind: 'slice', n: 1 }; // the job's context, taken in run()
  const ctx = t.lab.sched.context;
  const done = job.run();
  t.lab.sched.context = null;
  await tick();
  assert.equal(t.log[0], 'resume'); // a held decoder carries on
  assert.deepEqual(t.log[1], ['place', t.st.target]);
  const [name, a] = t.log[2];
  assert.equal(name, 'generate');
  assert.equal(a.length, 8);
  assert.equal(a[0], 'z7');
  assert.ok(a[1] instanceof Float32Array);
  assert.deepEqual([...a[1]], [3, 4]);
  assert.equal(a[2], 'noise');
  assert.equal(a[3], 'flux2');
  assert.equal(a[4], 'keep7');
  assert.equal(a[5], t.p.sink);
  assert.equal(a[6], undefined);
  assert.equal(a[7], ctx);
  assert.equal(t.rs.refining, true);
  const r = { gen: 0, ms: 5 };
  t.gen().ok(r);
  await done;
  assert.deepEqual(t.log[3], ['commit', t.st.target, t.p, r]);
  assert.equal(t.log.length, 4); // no p.cancel, no failed
  assert.equal(t.rs.refining, false);
  assert.notEqual(t.src().next(slice), null);
}

// the decoder fails to load: failed(e), nothing placed, and the slot is free again
{
  const t = setup();
  t.st.ready = Promise.reject(new Error('no room'));
  await t.src().next(slice).run();
  assert.deepEqual(t.log, ['pick', 'resume', ['failed', 'no room']]);
  assert.equal(t.rs.refining, false);
}

// the decode fails: its slot is given back, failed(e)
{
  const t = setup();
  const done = t.src().next(slice).run();
  await tick();
  t.gen().fail(new Error('device lost'));
  await done;
  assert.deepEqual(t.log.slice(-2), ['p.cancel', ['failed', 'device lost']]);
  assert.equal(t.rs.refining, false);
}

// no longer ok once the decoder is ready: dropped before anything is placed or generated, and not a failure
{
  const t = setup();
  const done = t.src().next(slice).run();
  t.st.okAt = false;
  await done;
  assert.deepEqual(t.log, ['pick', 'resume']);
  assert.equal(t.rs.refining, false);
}

// check(), each frame: nothing under way -> wanted is not asked; wanted -> left alone; not wanted -> the decode is
// cancelled (its slot given back, not a failure) and check says so
{
  const t = setup();
  assert.equal(t.rs.check(), false);
  assert.deepEqual(t.log, []);
  const done = t.src().next(slice).run();
  await tick();
  t.log.length = 0;
  assert.equal(t.rs.check(), false);
  assert.deepEqual(t.log, [['wanted', t.st.target]]);
  t.st.wanted = false;
  assert.equal(t.rs.check(), true);
  await done;
  assert.deepEqual(t.log.slice(1), [['wanted', t.st.target], 'fullCancel', 'p.cancel']);
  assert.equal(t.rs.refining, false);
}

// not wanted while the decoder is still loading (fullCancel has nothing to cancel then): check says so once, not on
// every frame of the load; once the decoder is ready the refine is dropped without starting, even if the view's ok(at)
// would let it (the globe's does not ask the view) and the target is wanted again; the next refine is checked afresh
{
  const t = setup();
  let loaded;
  t.st.ready = new Promise((r) => (loaded = r));
  const done = t.src().next(slice).run();
  t.st.wanted = false;
  assert.equal(t.rs.check(), true);
  assert.equal(t.rs.check(), false);
  assert.equal(t.rs.check(), false);
  assert.equal(t.rs.refining, true); // until the load ends
  t.st.wanted = true;
  loaded();
  await done;
  const w = ['wanted', t.st.target];
  assert.deepEqual(t.log, ['pick', 'resume', w, 'fullCancel', w, 'fullCancel', w, 'fullCancel']); // no place, generate or failed
  assert.equal(t.rs.refining, false);
  t.st.ready = Promise.resolve();
  const again = t.src().next(slice).run();
  await tick();
  t.st.wanted = false;
  assert.equal(t.rs.check(), true);
  await again;
  assert.equal(t.rs.refining, false);
}

// not wanted once the decoder is ready and generate is called, but before the full decoder is busy (the generator's
// pass is still on the queue, so fullCancel has nothing to cancel yet): check says so once, and goes on cancelling on
// every frame the target is not wanted, so the decode is cancelled when it begins instead of running to its end
{
  const t = setup();
  let busy = false;
  const cancel = t.lab.fullCancel;
  t.lab.fullCancel = () => (busy ? cancel() : t.log.push('fullCancel: nothing'));
  const done = t.src().next(slice).run();
  await tick(); // generate was called
  t.st.wanted = false;
  assert.equal(t.rs.check(), true);
  assert.equal(t.rs.check(), false);
  assert.equal(t.rs.refining, true);
  busy = true; // the decode has begun
  assert.equal(t.rs.check(), false);
  await done;
  assert.deepEqual(t.log.slice(-2), ['fullCancel', 'p.cancel']); // cancelled, its slot given back, not a failure
  assert.equal(t.rs.refining, false);
}

console.log('ok refine_test');
