// Tests for worklist.js (spinMarker: when a spin of the noise globe marks its tiles again; spinIds: the kept latents' ids;
// topK: the bounded nearest-first list of tiles to make; createTileSource: the batches of tiles the flat map and the
// globe start, and what becomes of them; trail: the anchors of a pan; panMeter: its speed).
// Run: node tests/worklist_test.mjs
import assert from 'node:assert/strict';
import { spinMarker, spinIds, topK, createTileSource, trail, panMeter } from '../src/worklist.js';
globalThis.navigator ??= {}; // lab.js reads it as it loads
const { fluxInFlightMaxWith } = await import('../src/lab.js');

// A fake clock and timers; a view whose counts of finished tiles and tiles in flight the check sets.
function world({ gap = 120, inFlight = 3 } = {}) {
  const T0 = 5000;
  const w = { t: T0, fin: 0, fl: inFlight, gap, marks: [], timers: [] };
  w.spun = spinMarker({
    gap: () => w.gap,
    finished: () => w.fin,
    inFlight: () => w.fl,
    mark: (cs) => w.marks.push({ at: w.t - T0, cs }),
    now: () => w.t,
    later: (fn, ms) => w.timers.push({ at: w.t + ms, fn }),
  });
  // time passes; each timer due runs at its own time, those it sets included
  w.advance = (ms) => {
    const end = w.t + ms;
    for (;;) {
      const due = w.timers.filter((x) => x.at <= end).sort((a, b) => a.at - b.at)[0];
      if (!due) break;
      w.timers.splice(w.timers.indexOf(due), 1);
      w.t = due.at;
      due.fn();
    }
    w.t = end;
  };
  // a drag: a pointer event every 16 ms for ms, each turning cs; each() runs before every event
  w.drag = (ms, cs, each = () => {}) => {
    for (let k = 0; k < ms / 16; k++) {
      w.advance(16);
      each();
      w.spun(cs);
      assert.ok(w.timers.length <= 1, 'more than one timer waiting');
    }
  };
  w.times = () => w.marks.map((m) => m.at);
  return w;
}

let ran = 0;
const failed = [];
const check = (name, fn) => {
  ran++;
  try {
    fn();
  } catch (e) {
    failed.push(`${name}: ${e.message}`);
  }
};

check('the first spin marks at once; no classes, no mark and no timer', () => {
  const w = world();
  w.spun(null);
  w.spun([]);
  assert.deepEqual(w.marks, []);
  assert.equal(w.timers.length, 0);
  w.spun([7]);
  assert.deepEqual(w.marks, [{ at: 0, cs: [7] }]);
  assert.equal(w.timers.length, 0);
});

check('(a) while tiles finish, it marks at most every gap', () => {
  const w = world();
  w.spun([1]);
  w.drag(600, [1], () => w.fin++);
  // each wait is 120 ms from the first event after a mark (events are 16 ms apart): 136 ms, then 128 ms apart
  assert.deepEqual(w.times(), [0, 136, 264, 392, 520]);
  for (let k = 1; k < w.marks.length; k++) assert.ok(w.marks[k].at - w.marks[k - 1].at > 120);
});

check('(a) the gap is read as it runs (the showcase: 200 ms)', () => {
  const w = world({ gap: 200 });
  w.spun([1]);
  w.drag(600, [1], () => w.fin++);
  assert.deepEqual(w.times(), [0, 216, 424]);
});

check('(b) none finished and some in flight: no mark until 1000 ms', () => {
  const w = world();
  w.spun([1]);
  w.drag(992, [1]);
  assert.deepEqual(w.times(), [0]);
  w.drag(208, [1]);
  assert.deepEqual(w.times(), [0, 1096]); // the first try past 1000 ms: 16 + 9 * 120
});

check('(b) one tile finishing lets the next try mark', () => {
  const w = world();
  w.spun([1]);
  w.drag(400, [1]);
  assert.deepEqual(w.times(), [0]);
  w.fin++;
  w.drag(400, [1]);
  assert.deepEqual(w.times(), [0, 496]); // 16 + 4 * 120; none after it: none finished since
});

check('(c) nothing in flight: it marks after gap', () => {
  const w = world({ inFlight: 0 });
  w.spun([1]);
  w.drag(300, [1]);
  assert.deepEqual(w.times(), [0, 136, 264]);
});

check('(d) classes of the calls between marks go into the next mark, each once', () => {
  const w = world();
  w.spun([1, 2]);
  w.advance(16);
  w.spun([3]);
  w.advance(16);
  w.spun([4, 3]);
  w.advance(16);
  w.spun([2]);
  assert.deepEqual(w.marks, [{ at: 0, cs: [1, 2] }]);
  w.fin++;
  w.advance(200);
  assert.deepEqual(w.marks, [
    { at: 0, cs: [1, 2] },
    { at: 136, cs: [3, 4, 2] },
  ]);
  w.advance(2000); // nothing left to mark: no more marks, no timer
  assert.equal(w.marks.length, 2);
  assert.equal(w.timers.length, 0);
});

check('a spin after a pause marks at once', () => {
  const w = world();
  w.spun([1]);
  w.fin++;
  w.advance(500);
  w.spun([2]);
  assert.deepEqual(w.marks, [
    { at: 0, cs: [1] },
    { at: 500, cs: [2] },
  ]);
});

// spinIds: the flat maps' ids for kept latents. The pool here is a Map by id, as lab.js's is (its dropLatent(id)
// deletes one id; lab.js itself needs a GPU device, so it is not loaded here).
check('a kept-latent id is the tile key and the spins of its classes', () => {
  const ids = spinIds();
  assert.equal(ids.id(77, [1, 2]), '77:0');
  ids.spun([2]);
  assert.equal(ids.id(77, [1, 2]), '77:1');
  ids.spun([1, 2, 2]); // each class once a mark
  assert.equal(ids.id(77, [1, 2]), '77:3');
  assert.equal(ids.id(78, [3]), '78:0'); // a tile without the classes turned keeps its id
  assert.equal(ids.id(79, []), '79:0');
});

check('spinIds: a spun class gives its tiles new ids (their old latents are not found); the others keep theirs', () => {
  const ids = spinIds(),
    pool = new Map(),
    tiles = new Map([
      [10, [1, 2]],
      [11, [2, 3]],
      [12, [3]],
    ]),
    id = (k) => ids.id(k, tiles.get(k));
  for (const k of tiles.keys()) pool.set(id(k), 'latent');
  pool.set('g4:7:0', 'latent'); // a globe cell's, in the same pool
  // the mark of a spin of class 1 (map.html remakeClasses): the old ids are dropped, then the spin is counted
  const old = id(10);
  for (const [k, cs] of tiles) if (cs.includes(1)) pool.delete(id(k));
  ids.spun([1]);
  assert.deepEqual([...pool.keys()], ['11:0', '12:0', 'g4:7:0']);
  assert.ok(pool.has(id(11)) && pool.has(id(12))); // still found, so still reused
  assert.notEqual(id(10), old);
  // a call in flight at the mark keeps its latent under the old id afterwards: the tile's next decode does not find it
  pool.set(old, 'stale');
  assert.ok(!pool.has(id(10)));
});

// topK: the bounded nearest-first list. A seeded generator, so a failure repeats.
const rng = (s) => () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0), s / 4294967296);
// The heap as the two views wrote it out before topK (globeview.js candD/candI; map.html nearD/nearI/nearJ/nearO, the
// same comparisons): the order topK must give, equal keys included. Returns the ids, nearest first.
function oldHeap(keys, cap) {
  const D = new Float64Array(cap),
    I = new Int32Array(cap);
  let n = 0;
  keys.forEach((d, i) => {
    if (n < cap) {
      let q = n++;
      while (q > 0) {
        const p = (q - 1) >> 1;
        if (D[p] >= d) break;
        D[q] = D[p];
        I[q] = I[p];
        q = p;
      }
      D[q] = d;
      I[q] = i;
    } else if (d < D[0]) {
      let q = 0;
      for (;;) {
        let l = (q << 1) + 1;
        if (l >= cap) break;
        const r = l + 1;
        if (r < cap && D[r] > D[l]) l = r;
        if (D[l] <= d) break;
        D[q] = D[l];
        I[q] = I[l];
        q = l;
      }
      D[q] = d;
      I[q] = i;
    }
  });
  for (let end = n - 1; end > 0; end--) {
    const topD = D[0],
      topI = I[0],
      d = D[end],
      ci = I[end];
    D[end] = topD;
    I[end] = topI;
    let q = 0;
    for (;;) {
      let l = (q << 1) + 1;
      if (l >= end) break;
      const r = l + 1;
      if (r < end && D[r] > D[l]) l = r;
      if (D[l] <= d) break;
      D[q] = D[l];
      I[q] = I[l];
      q = l;
    }
    D[q] = d;
    I[q] = ci;
  }
  return Array.from(I.subarray(0, n));
}
const fill = (h, keys) => keys.forEach((d, i) => h.push(d, i));
const got = (h) => Array.from(h.sorted().subarray(0, h.n));

check('topK: of 10,000 random keys, cap 256, sorted() is the 256 smallest of a full sort', () => {
  const r = rng(1),
    keys = Array.from({ length: 10000 }, r),
    h = topK(256);
  fill(h, keys);
  assert.equal(h.n, 256);
  const ids = got(h);
  assert.deepEqual(
    ids.map((i) => keys[i]),
    [...keys].sort((a, b) => a - b).slice(0, 256),
  );
  // keys[q] is sorted()[q]'s key
  assert.deepEqual(
    Array.from(h.keys.subarray(0, 256)),
    ids.map((i) => keys[i]),
  );
  assert.deepEqual(ids, oldHeap(keys, 256));
});

check('topK: fewer keys than the cap are all kept, nearest first; none, none', () => {
  const h = topK(256);
  assert.equal(h.n, 0);
  assert.deepEqual(got(h), []);
  fill(h, [3, 1, 2]);
  assert.equal(h.n, 3);
  assert.deepEqual(got(h), [1, 2, 0]);
});

check('topK: equal keys come out in the order the views had before (oldHeap)', () => {
  const r = rng(2);
  for (const [len, cap, kinds] of [
    [5000, 256, 40], // many ties, the cap cutting through a run of them
    [5000, 512, 3],
    [300, 1024, 5], // under the cap
    [2000, 256, 1], // all equal
    [7, 4, 2],
  ]) {
    const keys = Array.from(
        { length: len },
        () => Math.floor(r() * kinds) - (r() < 0.2 ? 1e-9 : 0),
      ),
      h = topK(cap);
    fill(h, keys);
    assert.deepEqual(got(h), oldHeap(keys, cap), `len ${len}, cap ${cap}, ${kinds} kinds`);
  }
  // and what that order is: a key equal to the farthest kept does not push it out
  const h = topK(2);
  fill(h, [5, 5, 5, 5]);
  assert.deepEqual(got(h).sort(), [0, 1]);
});

check(
  'topK: push says what fell out, so a caller can keep its own arrays by slot (the flat map)',
  () => {
    const h = topK(2);
    assert.equal(h.push(5, 0), -1); // added: nothing fell out
    assert.equal(h.push(3, 1), -1);
    assert.equal(h.push(9, 2), 2); // not near enough: the id pushed
    assert.equal(h.push(4, 2), 0); // the farthest kept
    assert.deepEqual(got(h), [1, 2]);
    // the flat map's use: (i, j, old) in its own arrays, one slot more than the cap, the slot that fell out used next
    const r = rng(3),
      cap = 64,
      tiles = Array.from({ length: 3000 }, () => [
        Math.floor(r() * 50),
        (r() * 1e6) | 0,
        (r() * 1e6) | 0,
        r() < 0.5,
      ]),
      I = new Int32Array(cap + 1),
      J = new Int32Array(cap + 1),
      O = new Uint8Array(cap + 1),
      f = topK(cap);
    let slot = 0;
    for (const [key, i, j, o] of tiles) {
      I[slot] = i;
      J[slot] = j;
      O[slot] = o ? 1 : 0;
      const out = f.push(key, slot);
      slot = out < 0 ? f.n : out;
    }
    assert.deepEqual(
      got(f).map((s) => [I[s], J[s], !!O[s]]),
      oldHeap(
        tiles.map((t) => t[0]),
        cap,
      ).map((t) => tiles[t].slice(1)),
    );
  },
);

check(
  'topK: reset empties it and sets the cap; the arrays are made again only when the cap outgrows them',
  () => {
    const r = rng(4),
      h = topK(1024);
    const keys0 = h.keys,
      ids0 = h.sorted();
    for (const cap of [256, 512, 1024, 128]) {
      const keys = Array.from({ length: 3000 }, r);
      h.reset(cap);
      assert.equal(h.n, 0);
      fill(h, keys);
      assert.equal(h.n, cap);
      assert.deepEqual(got(h), oldHeap(keys, cap));
      assert.ok(h.keys === keys0 && h.sorted() === ids0, `cap ${cap}: new arrays`); // no scan and no push made one
    }
    h.reset(2048); // larger than it was made for: it grows, once
    assert.ok(h.keys !== keys0 && h.keys.length >= 2048);
    const keys1 = h.keys,
      keys = Array.from({ length: 5000 }, r);
    fill(h, keys);
    assert.deepEqual(got(h), oldHeap(keys, 2048));
    h.reset(2048);
    h.reset(300);
    assert.ok(h.keys === keys1);
  },
);

// ---- createTileSource: the batch builder and the tile maker the flat map and the globe share ----
// A stub lab (G.run's promises are settled by the check) and a stub view: its entries are numbers, a tile's key is
// 'k' + its entry, and the sets say which are old, want a preview, have a kept latent, or finished meanwhile.
function tileWorld() {
  const w = {
    want: [],
    ep: 0,
    open: true,
    convOnly: false,
    lead0: true,
    passDec: true,
    cap: 8,
    slots: 99,
    old: new Set(),
    pv: new Set(),
    kept: new Set(),
    done: new Set(),
    depth: {}, // entry -> its decode depth (64 if not given)
    unstored: new Set(), // entries whose store pass stores nothing
    unshown: new Set(), // entries whose show() says false
    uncounted: new Set(),
    runs: [],
    deferred: [],
    log: [],
    capArgs: [],
  };
  w.G = {
    options: { decoder: 'taef2' },
    rates: { msPer: () => w.fluxMs || 0 },
    sched: {},
    caps: { budgetMB: null },
    hasLatent: (id) => w.kept.has(id),
    classVec: (mix) => new Float32Array(64).fill(mix),
    tiles: { defer: (fn) => w.deferred.push(fn) },
    runtimeBatchCap: (q) => (w.capArgs.push(q), w.cap),
    run: (items, opt) => new Promise((res, rej) => w.runs.push({ items, opt, res, rej })),
  };
  w.G.fluxInFlightMax = fluxInFlightMaxWith(w.G); // lab.js
  w.S = createTileSource(w.G, {
    want: () => w.want,
    epoch: () => w.ep,
    gate: () => w.open,
    key: (e) => 'k' + e,
    done: w.done,
    isOld: (e) => w.old.has(e),
    isPreview: (e) => w.pv.has(e),
    convOnly: () => w.convOnly,
    passPreview: () => w.lead0,
    passDecode: () => w.passDec,
    depthOf: (e, pv) => (pv ? 32 : w.depth[e] || 64),
    keepId: (e) => 'id' + e,
    batchMax: (e, pv, d, kept) =>
      Math.min(
        w.slots,
        w.G.runtimeBatchCap({ kind: pv ? 'preview' : 'image', depth: d, waveN: w.S.waveN, kept }),
      ),
    onStart: (e, pv) => w.log.push(`start ${e} ${pv ? 'pv' : 'im'}`),
    begin: (pv, d, ep, dec) => (w.log.push('warm'), { pv, d, ep, dec }),
    place: (e, k, tok, c) => ({
      c,
      cancelled: false,
      sink: { live: () => !tok.stale, encode: () => !w.unstored.has(e) },
      cancel() {
        this.cancelled = true;
        w.log.push(`cancel ${e}`);
      },
    }),
    inputs: (e) => ({ z: 'z' + e, mix: e }),
    show: (e) => !w.unshown.has(e),
    released: (ep) => w.log.push(`released ${ep}`),
    noise: () => 'NOISE',
    ended: (err) => w.log.push(err === null ? 'ok' : `fail ${err.message}`),
    counted: (rec, ep) => ep === w.ep && !w.uncounted.has(rec.e),
  });
  w.can = { preview: true, image: true };
  w.next = () => w.S.next(w.can);
  // the job's run(); -> its promise, the lab's call being the last of w.runs
  w.start = () => {
    const job = w.next();
    return { job, done: job.run(), run: w.runs[w.runs.length - 1] };
  };
  // the lab encodes every item's store pass, the deferred shows run, then its promise settles
  w.store = (run) => {
    for (const it of run.items) it.sink.encode(null, null, null);
    for (const fn of w.deferred.splice(0)) fn();
  };
  w.entries = (job) => w.runs[w.runs.length - 1].items.map((it) => it.rec.e);
  // past the fill's first tile, which is made alone
  w.past1 = async () => {
    w.want.unshift(-1);
    const s = w.start();
    w.store(s.run);
    s.run.res({ gen: 0 });
    await s.done;
    w.S.zero();
    w.log.length = 0;
    w.runs.length = 0;
    w.capArgs.length = 0;
  };
  return w;
}
const acheck = async (name, fn) => {
  ran++;
  try {
    await fn();
  } catch (e) {
    failed.push(`${name}: ${e.message}`);
  }
};

await acheck('tile source: the first tile of a fill alone, begun(), and again after a new epoch', async () => {
  const v = tileWorld();
  v.want = [1, 2, 3, 4, 5];
  v.open = false;
  assert.equal(v.next(), null); // the gate
  assert.deepEqual(v.want, [1, 2, 3, 4, 5]);
  v.open = true;
  assert.equal(v.S.begun(), false);
  const a = v.next();
  assert.deepEqual([a.kind, a.n], ['image', 1]);
  assert.equal(v.capArgs.length, 0, 'the first tile asks no batch cap');
  assert.equal(v.S.begun(), true);
  assert.equal(v.S.waveN, 1);
  assert.deepEqual(v.want, [2, 3, 4, 5]);
  const b = v.next();
  assert.equal(b.n, 4);
  assert.deepEqual(v.capArgs, [{ kind: 'image', depth: 64, waveN: 1, kept: false }]);
  assert.equal(v.S.waveN, 5);
  assert.deepEqual([...v.S.pending.keys()], ['k1', 'k2', 'k3', 'k4', 'k5']);
  v.ep = 1; // new settings
  assert.equal(v.S.begun(), false);
  v.want = [6, 7];
  assert.equal(v.next().n, 1);
  assert.equal(v.S.waveN, 1);
  assert.equal(v.S.begun(), true);
  v.S.waveN = 0; // a teleport
  assert.equal(v.next().n, 1);
});

await acheck('tile source: a batch takes the compatible tiles of the window, up to the cap', async () => {
  const w = tileWorld();
  await w.past1();
  // previews and decodes mixed; 4 has a kept latent, 6 another depth, 8 is in flight, 9 finished meanwhile
  w.want = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  for (const e of [2, 7]) w.pv.add(e);
  w.kept.add('id4');
  w.depth[6] = 128;
  w.S.pending.set('k8', { stale: false });
  w.done.add('k9');
  w.cap = 4;
  let s = w.start();
  assert.deepEqual(w.entries(), [1, 3, 5, 10]);
  assert.deepEqual(s.run.opt, { pv: false, depth: 64, noise: 'NOISE' });
  assert.deepEqual(w.want, [2, 4, 6, 7]); // 8 and 9 dropped on the way; the others keep their order
  assert.deepEqual(w.log, ['start 1 im', 'start 3 im', 'start 5 im', 'start 10 im', 'warm']);
  w.log.length = 0;
  s = w.start();
  assert.deepEqual([s.job.kind, s.job.n], ['preview', 2]);
  assert.deepEqual(w.entries(), [2, 7]);
  assert.deepEqual(s.run.opt, { pv: true, depth: 32, noise: 'NOISE' });
  s = w.start();
  assert.deepEqual(w.entries(), [4]); // kept: not with 6
  assert.equal(w.capArgs[w.capArgs.length - 1].kept, true);
  s = w.start();
  assert.deepEqual(w.entries(), [6]);
  assert.equal(s.run.opt.depth, 128);
  assert.equal(w.next(), null);
  // the cap: the view's own limit (the globe's slots) under the lab's
  w.want = [11, 12, 13, 14, 15];
  w.slots = 3;
  w.start();
  assert.deepEqual(w.entries(), [11, 12, 13]);
  w.slots = 1; // no look-ahead at all
  w.start();
  assert.deepEqual(w.entries(), [14]);
});

await acheck('tile source: the window is max(16, 4 * the cap) entries past the head', async () => {
  const w = tileWorld();
  await w.past1();
  // head 0 a decode, then previews, then decodes at 16 and 17 of what is left once the head is out
  w.want = Array.from({ length: 30 }, (_, q) => q);
  for (let q = 1; q < 30; q++) if (q !== 16 && q !== 17 && q !== 25) w.pv.add(q);
  w.cap = 3;
  w.start();
  assert.deepEqual(w.entries(), [0, 16]); // 17 is the 17th behind the head: outside 16
  w.runs.length = 0;
  w.want = Array.from({ length: 30 }, (_, q) => q);
  w.S.pending.clear();
  w.cap = 5; // 20 entries
  w.start();
  assert.deepEqual(w.entries(), [0, 16, 17]); // 25 is past them
  // an entry dropped inside the window takes the window's end with it: the same entries are looked at, no more
  w.want = Array.from({ length: 30 }, (_, q) => q);
  w.S.pending.clear();
  w.S.pending.set('k3', { stale: false });
  w.cap = 3;
  w.start();
  assert.deepEqual(w.entries(), [0, 16]); // not 17, which moved up into the 16th place
  assert.equal(w.want.includes(3), false);
});

await acheck('tile source: old tiles first; nothing behind an old head joins it but old tiles', async () => {
  const w = tileWorld();
  await w.past1();
  w.want = [1, 2, 3, 4, 5];
  for (const e of [1, 2, 4]) w.old.add(e);
  w.start();
  assert.deepEqual(w.entries(), [1, 2]); // stops at 3, the first not old
  assert.deepEqual(w.want, [3, 4, 5]);
  w.start();
  assert.deepEqual(w.entries(), [3, 5]); // a head not old passes over the old 4
  assert.deepEqual(w.want, [4]);
});

await acheck('tile source: what cannot start, and what may pass it', async () => {
  const w = tileWorld();
  await w.past1();
  const set = (want, pv, old = []) => {
    w.want = want.slice();
    w.pv = new Set(pv);
    w.old = new Set(old);
    w.S.pending.clear();
  };
  // a preview that cannot start holds everything, with TAEF2
  w.can = { preview: false, image: true };
  set([1, 2], [1]);
  assert.equal(w.next(), null);
  assert.deepEqual(w.want, [1, 2]);
  // with FLUX.2 free and no lead, the decode behind it starts
  w.G.options.decoder = 'flux2';
  assert.deepEqual(w.entries(w.start()), [2]);
  set([1, 2], [1]);
  w.lead0 = false; // the flat map's LEAD
  assert.equal(w.next(), null);
  w.lead0 = true;
  set([1, 2], [1], [1]); // an old preview is never passed
  assert.equal(w.next(), null);
  w.G.options.decoder = 'taef2';
  // a decode that cannot start is passed over for the previews behind it
  w.can = { preview: true, image: false };
  set([1, 2], [2]);
  assert.deepEqual(w.entries(w.start()), [2]);
  assert.deepEqual(w.want, [1]);
  set([1, 2], [2], [1]); // not an old one
  assert.equal(w.next(), null);
  set([1, 2], [2]);
  w.passDec = false; // the flat map: no wanted tile lacks its latent
  assert.equal(w.next(), null);
  w.passDec = true;
  // Conv alone: decodes leave the list
  w.can = { preview: true, image: true };
  w.convOnly = true;
  set([1, 2, 3, 4], [2, 4]);
  w.cap = 8;
  assert.deepEqual(w.entries(w.start()), [2, 4]);
  assert.deepEqual(w.want, []);
});

await acheck('tile source: FLUX.2 decodes in flight: two, or one on a slow or small GPU', async () => {
  const w = tileWorld();
  await w.past1();
  w.G.options.decoder = 'flux2';
  w.cap = 1;
  w.want = [1, 2, 3, 4];
  w.pv.add(4);
  w.start();
  w.start();
  assert.equal(w.S.inflight, 2);
  assert.deepEqual(w.entries(w.start()), [4]); // the third decode is passed over; the preview behind starts
  assert.equal(w.next(), null);
  for (const slow of [
    (v) => (v.fluxMs = 200),
    (v) => (v.G.caps.budgetMB = 512),
  ]) {
    const v = tileWorld();
    await v.past1();
    slow(v);
    v.G.options.decoder = 'flux2';
    v.cap = 1;
    v.want = [1, 2];
    v.start();
    assert.equal(v.next(), null, 'a second FLUX.2 decode started');
  }
  const t = tileWorld(); // TAEF2: no such limit
  await t.past1();
  t.cap = 1;
  t.want = [1, 2, 3];
  t.start();
  t.start();
  assert.equal(t.next().n, 1);
});

await acheck('tile source: a batch of decodes: inputs, the counters, pending and the hooks in order', async () => {
  const w = tileWorld();
  await w.past1();
  w.want = [1, 2, 3, 4];
  w.unstored.add(2); // its store pass stored nothing
  w.unshown.add(3); // stored, but its place did not take it
  w.uncounted.add(4); // shown, but for inputs since changed (the globe)
  const s = w.start();
  assert.equal(w.S.inflight, 4);
  assert.equal(w.S.inflightP, 0);
  const its = s.run.items;
  assert.deepEqual(
    its.map((it) => it.keepId),
    ['id1', 'id2', 'id3', 'id4'],
  );
  const ins = its.map((it) => it.inputs());
  assert.deepEqual(
    ins.map((x) => [x.z, x.c.length, x.c[0], x.c[63]]),
    [1, 2, 3, 4].map((e) => ['z' + e, 64, e, e]),
  );
  assert.equal(ins[0].c.buffer, ins[3].c.buffer); // one slab a batch
  assert.equal(its[0].sink.live, its[0].rec.p.sink.live);
  assert.deepEqual(its[0].rec.p.c, { pv: false, d: 64, ep: 0, dec: 'taef2' });
  w.log.length = 0;
  w.store(s.run);
  assert.deepEqual(
    its.map((it) => it.rec.shown),
    [true, false, false, true],
  );
  assert.equal(w.S.pending.size, 4); // decodes stay pending till the lab's promise settles
  s.run.res({ gen: 1, batch: 3 });
  await s.done;
  assert.deepEqual(w.log, ['ok', 'cancel 2', 'cancel 3']);
  assert.deepEqual([...w.done], ['k-1', 'k1', 'k4']); // the decodes shown: done, till the view clears the set
  assert.deepEqual(
    [w.S.made, w.S.previews, w.S.madeFlux, w.S.gen, w.S.byDepth, w.S.inflight, w.S.pending.size],
    [1, 0, 0, 3, { 64: 1 }, 0, 0],
  );
  // one tile: one generator pass; FLUX.2 counts its own; the slab is used again
  w.G.options.decoder = 'flux2';
  w.cap = 1;
  w.want = [5];
  const t = w.start();
  assert.equal(t.run.items[0].inputs().c.buffer, ins[0].c.buffer);
  w.G.options.decoder = 'taef2'; // switched while it runs: it still counts as FLUX.2's
  w.store(t.run);
  t.run.res({ gen: 1, batch: 7 });
  await t.done;
  assert.deepEqual([w.S.made, w.S.madeFlux, w.S.gen, w.S.byDepth], [2, 1, 4, { 64: 2 }]);
  // no generator pass (the latent was kept): gen stays
  w.want = [6];
  const u = w.start();
  w.store(u.run);
  u.run.res({ gen: 0 });
  await u.done;
  assert.equal(w.S.gen, 4);
  w.S.zero();
  assert.deepEqual([w.S.made, w.S.previews, w.S.madeFlux, w.S.gen, w.S.byDepth], [0, 0, 0, 0, {}]);
});

await acheck('tile source: previews leave pending as soon as they show, before the lab settles', async () => {
  const w = tileWorld();
  await w.past1();
  w.want = [1, 2, 3];
  w.pv = new Set([1, 2, 3]);
  w.unshown.add(3);
  const s = w.start();
  assert.deepEqual([w.S.inflight, w.S.inflightP], [0, 3]);
  w.log.length = 0;
  w.store(s.run);
  assert.equal(w.S.pending.size, 3);
  await null; // one microtask: all the previews shown in that submit, at once
  assert.deepEqual([...w.S.pending.keys()], ['k3']);
  assert.deepEqual(w.log, ['released 0']);
  assert.equal(w.S.inflightP, 3);
  s.run.res({ gen: 1 });
  await s.done;
  assert.deepEqual(w.log, ['released 0', 'ok', 'cancel 3']);
  assert.deepEqual([...w.done], ['k-1']); // a preview is not done: its decode is still to come
  assert.deepEqual([w.S.previews, w.S.made, w.S.gen, w.S.inflightP, w.S.pending.size], [2, 0, 3, 0, 0]);
  assert.deepEqual(w.S.byDepth, {});
});

await acheck('tile source: a tile cancelled by the view and started again is not let go by the old run', async () => {
  const w = tileWorld();
  await w.past1();
  w.cap = 1;
  w.want = [1];
  const a = w.start();
  const tokA = w.S.pending.get('k1');
  tokA.stale = true; // the view's cancel (a spin, new settings)
  w.S.pending.delete('k1');
  w.ep = 1;
  w.want = [1];
  const b = w.start();
  const tokB = w.S.pending.get('k1');
  assert.ok(tokB !== tokA && !tokB.stale);
  assert.equal(a.run.items[0].sink.live(), false);
  w.log.length = 0;
  a.run.res({ gen: 1 }); // nothing stored: not shown
  await a.done;
  assert.deepEqual(w.log, ['ok', 'cancel 1']);
  assert.equal(w.S.pending.get('k1'), tokB); // left alone: the tile is the new run's
  assert.equal(w.done.has('k1'), false);
  assert.deepEqual([w.S.made, w.S.inflight], [0, 1]);
  w.store(b.run);
  b.run.res({ gen: 1 });
  await b.done;
  assert.deepEqual([w.S.made, w.S.inflight, w.S.pending.size], [1, 0, 0]);
  assert.equal(w.done.has('k1'), true);
  // shown, but the settings changed before its run was over: not done, so it is made again
  w.want = [2];
  const c = w.start();
  w.store(c.run);
  w.ep = 2;
  c.run.res({ gen: 1 });
  await c.done;
  assert.equal(w.done.has('k2'), false);
  assert.equal(w.S.made, 1); // nor counted, by this view's counted
});

await acheck('tile source: a run that fails cancels what was not shown, tells the view, frees the tiles', async () => {
  const w = tileWorld();
  await w.past1();
  w.want = [1, 2];
  const s = w.start();
  w.unstored.add(2);
  w.store(s.run);
  w.log.length = 0;
  s.run.rej(new Error('lost'));
  await s.done; // the source's promise does not reject
  assert.deepEqual(w.log, ['cancel 2', 'fail lost']);
  assert.deepEqual([...w.done], ['k-1', 'k1']);
  assert.deepEqual([w.S.made, w.S.gen, w.S.inflight, w.S.pending.size], [0, 0, 0, 0]);
});

// trail: the anchors of a pan. The flat map's kind of anchor here (a point in tiles: the same under 0.75 of a tile
// away, a jump over 10), kept 400 ms and at most 5; the times are a fake clock's.
const flatTrail = (o = {}) =>
  trail({
    ms: 400,
    max: 5,
    same: (p, x, y) => Math.hypot(x - p.x, y - p.y) < 0.75,
    jump: (p, x, y) => Math.hypot(x - p.x, y - p.y) > 10,
    ...o,
  });
const anchors = (T) => T.list.map((a) => [a.x, a.y, a.t]);

check('trail: a new place is added; the same place only renews the last anchor', () => {
  const T = flatTrail();
  T.step(0, true, 0, 0);
  T.step(16, true, 1, 0);
  assert.deepEqual(anchors(T), [
    [0, 0, 0],
    [1, 0, 16],
  ]);
  T.step(32, true, 1.5, 0.2); // under 0.75 from the last: not added, and the anchor stays where it was
  assert.deepEqual(anchors(T), [
    [0, 0, 0],
    [1, 0, 32],
  ]);
  T.step(48, true, 1.75, 0); // 0.75 from it: added
  assert.equal(T.list.length, 3);
});

check('trail: a jump drops the trail and starts it at the new place', () => {
  const T = flatTrail();
  T.step(0, true, 0, 0);
  T.step(16, true, 10, 0); // 10: not over 10
  assert.equal(T.list.length, 2);
  T.step(32, true, 20.5, 0);
  assert.deepEqual(anchors(T), [[20.5, 0, 32]]);
});

check('trail: same and jump are asked with the last anchor and the new place, jump first', () => {
  const asked = [];
  const T = trail({
    ms: 700,
    max: 48,
    same: (p, c) => (asked.push(['same', p.x, c]), p.x === c), // the globe's kind: a cell
    jump: (p, c) => (asked.push(['jump', p.x, c]), c >= 100),
  });
  T.step(0, true, 7, 0);
  assert.deepEqual(asked, []); // nothing to compare the first with
  T.step(16, true, 7, 0);
  T.step(32, true, 8, 0);
  T.step(48, true, 100, 0);
  assert.deepEqual(asked, [
    ['jump', 7, 7],
    ['same', 7, 7],
    ['jump', 7, 8],
    ['same', 7, 8],
    ['jump', 8, 100],
  ]);
  assert.deepEqual(anchors(T), [[100, 0, 48]]);
});

check('trail: kept 150 ms after the pan ends, then dropped; nothing is added or trimmed meanwhile', () => {
  const T = flatTrail();
  T.step(0, true, 0, 0);
  T.step(399, true, 1, 0);
  T.step(399 + 150, false, 5, 5); // 150 ms: not yet. The first anchor is over 400 ms old and stays: no trim
  assert.deepEqual(anchors(T), [
    [0, 0, 0],
    [1, 0, 399],
  ]);
  T.step(399 + 151, false, 5, 5);
  assert.equal(T.list.length, 0);
  // hold: the pan goes on with nowhere to anchor (the globe, no cell under the centre). No reset, nothing added.
  T.step(1000, true, 0, 0);
  T.step(1016, true, 1, 0);
  T.hold(1200);
  T.step(1350, false, 0, 0); // 150 ms after the hold
  assert.equal(T.list.length, 2);
  T.step(1351, false, 0, 0);
  assert.equal(T.list.length, 0);
});

check('trail: anchors older than ms go, the newest always stays', () => {
  const T = flatTrail();
  for (let k = 0; k < 4; k++) T.step(100 * k, true, k, 0); // t = 0, 100, 200, 300
  T.step(500, true, 4, 0); // 0 is 500 ms old: gone. 100 is 400 ms old: not over 400, stays
  assert.deepEqual(
    T.list.map((a) => a.t),
    [100, 200, 300, 500],
  );
  T.step(5000, true, 5, 0);
  assert.deepEqual(anchors(T), [[5, 0, 5000]]);
});

check('trail: at most max anchors, the newest', () => {
  const T = flatTrail();
  for (let k = 0; k < 8; k++) T.step(k, true, k, 0);
  assert.deepEqual(
    T.list.map((a) => a.x),
    [3, 4, 5, 6, 7],
  );
  T.clear();
  assert.equal(T.list.length, 0);
  T.step(9, false, 0, 0); // clear also forgets when the pan was: nothing to keep
  T.step(10, true, 1, 0);
  assert.deepEqual(anchors(T), [[1, 0, 10]]);
});

check('trail: a long pan makes no more anchors than it holds at once', () => {
  const T = flatTrail();
  const seen = new Set();
  for (let k = 0; k < 300; k++) {
    if (k % 50 === 49) T.clear();
    T.step(16 * k, true, k % 40 === 39 ? 1000 * k : k, 0); // a jump now and then
    for (const a of T.list) seen.add(a);
    assert.equal(new Set(T.list).size, T.list.length); // and no anchor is in the trail twice
  }
  assert.ok(seen.size <= 6, `${seen.size} anchors made`);
});

// panMeter: the speed of a pan. step(moving, movedPx, dt, unitPx); px and units are the view's fast-move thresholds.
check('panMeter: speed is 0.55 of the last and 0.45 of the frame; unitSpeed the larger of the two, in units', () => {
  const m = panMeter({ px: 420, units: 32 });
  assert.deepEqual([m.speed, m.unitSpeed, m.fast()], [0, 0, false]);
  m.step(true, 10, 0.016, 64);
  const inst = 10 / 0.016,
    s1 = 0.55 * 0 + 0.45 * inst;
  assert.deepEqual([m.speed, m.unitSpeed], [s1, Math.max(s1, inst) / 64]);
  assert.equal(m.fast(), false); // 281 px/s, 9.8 units/s
  m.step(true, 10, 0.016, 64);
  const s2 = 0.55 * s1 + 0.45 * inst;
  assert.deepEqual([m.speed, m.unitSpeed], [s2, Math.max(s2, inst) / 64]);
  assert.equal(m.fast(), true); // 436 px/s: over px
  m.step(true, 0, 0.016, 64); // slowing: the smoothed speed is the larger now
  assert.deepEqual([m.speed, m.unitSpeed], [0.55 * s2, (0.55 * s2) / 64]);
});

check('panMeter: a frame is taken as at least 4 ms; not moving, or reset, is speed 0', () => {
  const m = panMeter({ px: 420, units: 32 });
  m.step(true, 4, 0.001, 1);
  assert.deepEqual([m.speed, m.unitSpeed, m.fast()], [450, 1000, true]);
  m.step(false, 4, 0.001, 1);
  assert.deepEqual([m.speed, m.unitSpeed, m.fast()], [0, 0, false]);
  m.step(true, 4, 0.001, 1);
  m.reset();
  assert.deepEqual([m.speed, m.unitSpeed, m.fast()], [0, 0, false]);
});

check('panMeter: fast is over px, or over units; each view passes its own', () => {
  const flat = panMeter({ px: 420, units: 32 }),
    globe = panMeter({ px: 420, units: 28 });
  for (const m of [flat, globe]) m.step(true, 75, 0.25, 10); // 300 px/s this frame: 135 smoothed, 30 units/s
  assert.deepEqual([flat.unitSpeed, flat.fast(), globe.unitSpeed, globe.fast()], [30, false, 30, true]);
  flat.reset();
  flat.step(true, 80, 0.25, 10); // 32 units/s: not over 32
  assert.deepEqual([flat.unitSpeed, flat.fast()], [32, false]);
  const slow = panMeter({ px: 100, units: 32 });
  slow.step(true, 75, 0.25, 10); // 135 px/s smoothed: over its px
  assert.equal(slow.fast(), true);
});

if (failed.length) {
  console.error(`worklist.js: ${failed.length} of ${ran} checks failed:\n  ${failed.join('\n  ')}`);
  process.exit(1);
}
console.log(`worklist.js: all ${ran} checks passed`);
