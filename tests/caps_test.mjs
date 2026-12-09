// Tests for caps.js (what this machine can run, and which features to offer). Run: node tests/caps_test.mjs
import assert from 'node:assert/strict';
import { isSmall, assess, createCaps, fitBeside, FEATURES } from '../src/caps.js';

const desktop = {
  userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/142.0',
  deviceMemory: 8,
  maxTouchPoints: 0,
};
const phone = {
  userAgent: 'Mozilla/5.0 (Linux; Android 15) Chrome/142.0 Mobile',
  deviceMemory: 8,
  maxTouchPoints: 5,
};
const ipad = {
  userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Version/19.0 Safari',
  maxTouchPoints: 5,
};
const lowMem = { ...desktop, deviceMemory: 4 };
const adapter = (o = {}) => ({ info: { vendor: 'amd', architecture: 'rdna-3', ...o } });
// A GPU with `freeMB` of memory: a buffer that does not fit is reported through the out-of-memory error scope.
function fakeDevice(freeMB, maxBufferSize = 256 * 2 ** 20) {
  let free = freeMB * 2 ** 20,
    oom = null;
  const log = { made: 0, destroyed: 0, biggest: 0 };
  return {
    log,
    limits: { maxBufferSize, maxTextureDimension2D: 8192, maxTextureArrayLayers: 256 },
    pushErrorScope() {
      oom = null;
    },
    popErrorScope: async () => oom,
    createBuffer({ size }) {
      log.made++;
      log.biggest = Math.max(log.biggest, size);
      const fits = size <= free;
      if (fits) free -= size;
      else oom = { message: 'out of memory' };
      return {
        destroy() {
          log.destroyed++;
          if (fits) free += size;
        },
      };
    },
    createTexture({ size }) {
      return this.createBuffer({ size: size[0] * size[1] * size[2] * 4 });
    },
  }; // rgba8: 4 bytes a texel
}
const FEATS = {
  big: { label: 'the big model', desktop: true },
  dec: { label: 'the decoder', desktop: true, gpuMB: 768 },
  any: { label: 'anything' },
};

// the machine
assert.equal(isSmall(desktop), false);
assert.equal(isSmall(phone), true);
assert.equal(isSmall(ipad), true);
assert.equal(isSmall(lowMem), true);
assert.equal(
  isSmall({
    userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Safari',
    maxTouchPoints: 0,
  }),
  false,
); // a Mac, not an iPad
const a = assess(desktop, adapter(), fakeDevice(4096));
assert.deepEqual(
  [a.small, a.software, a.memGB, a.limits.layers, a.limits.texture],
  [false, false, 8, 256, 8192],
);
assert.equal(
  assess(desktop, adapter({ isFallbackAdapter: true }), fakeDevice(4096)).software,
  true,
);
assert.equal(assess(desktop, { isFallbackAdapter: true }, fakeDevice(4096)).software, true); // older Chromium: on the adapter, no info

// can(): the answer without touching the GPU, with a reason to show
const caps = createCaps(desktop, adapter(), fakeDevice(4096), FEATS);
assert.deepEqual(caps.can('big'), { ok: true, why: '' });
assert.deepEqual(caps.can('never heard of it'), { ok: true, why: '' });
const onPhone = createCaps(phone, adapter(), fakeDevice(4096), FEATS);
assert.deepEqual(onPhone.can('big'), { ok: true, why: '', warn: 'may not fit on this device' }); // warned, never blocked
assert.equal(onPhone.can('any').ok, true); // nothing asked, nothing refused
const soft = createCaps(desktop, adapter({ isFallbackAdapter: true }), fakeDevice(4096), FEATS);
assert.equal(soft.can('dec').ok, false);
assert.match(soft.can('dec').why, /software/);

// room(): asks for the memory, sees whether it came, and gives it all back
const d = fakeDevice(1000),
  c2 = createCaps(desktop, adapter(), d, FEATS);
assert.equal(await c2.room(768), true);
assert.equal(d.log.made, 3);
assert.equal(d.log.destroyed, 3);
assert.equal(await c2.room(1100), false);
assert.equal(d.log.made, d.log.destroyed);
assert.equal(await c2.room(768), true); // the failed try left nothing behind
const d64 = fakeDevice(1000, 64 * 2 ** 20); // no buffer above the device's limit
assert.equal(await createCaps(desktop, adapter(), d64, FEATS).room(200), true);
assert.ok(d64.log.biggest <= 64 * 2 ** 20);
assert.equal(d64.log.made, 4);

// check(): can(), then room() for what the feature holds; the reason states the memory
assert.deepEqual(await c2.check('dec'), { ok: true, why: '' });
const tight = fakeDevice(500),
  c3 = createCaps(desktop, adapter(), tight, FEATS);
assert.deepEqual(await c3.check('dec'), {
  ok: false,
  why: 'needs about 0.75 GB of GPU memory that does not seem free here',
});
assert.deepEqual(await c3.check('big'), { ok: true, why: '' }); // no memory figure: nothing probed
const before = tight.log.made;
assert.equal((await onPhone.check('dec')).ok, true);
assert.equal(tight.log.made, before);
const pd = fakeDevice(4096);
await createCaps(phone, adapter(), pd, FEATS).check('dec');
assert.equal(pd.log.made, 0); // a small device is never probed

// fit(): a view's textures are built inside an out-of-memory check; the first try that fits is kept, and a try that
// does not fit leaves nothing behind
const tex = (dev, mib, calls = []) => ({
  mib,
  make: () => {
    calls.push(mib);
    return [dev.createTexture({ size: [1024, 256, mib] })];
  },
}); // 1 MiB a layer
const free = (ts) => {
  for (const t of ts) t.destroy();
};
const d400 = fakeDevice(400),
  c400 = createCaps(desktop, adapter(), d400, FEATS);
let fitted = await c400.fit([tex(d400, 489), tex(d400, 300)], free);
assert.equal(fitted.index, 1);
assert.equal(fitted.value.length, 1);
assert.deepEqual([d400.log.made, d400.log.destroyed], [2, 1]);
free(fitted.value);
assert.equal(await c400.fit([tex(d400, 489), tex(d400, 450)], free), null);
assert.equal(d400.log.made, d400.log.destroyed);
await assert.rejects(
  c400.fit(
    [
      {
        mib: 1,
        make: () => {
          throw new Error('no');
        },
      },
      tex(d400, 1),
    ],
    free,
  ),
  /no/,
); // a build that throws is not short of memory: its error is the caller's
assert.equal(d400.log.made, d400.log.destroyed);
assert.equal(
  (
    await c400.fit(
      [{ mib: 300, make: async () => [d400.createTexture({ size: [1024, 256, 300] })] }],
      free,
    )
  ).index,
  0,
); // a build may be async
// a budget (the link option capmb): a try over it is not built at all
const dBig = fakeDevice(4096),
  cBud = createCaps(desktop, adapter(), dBig, FEATS, { budgetMB: 250 }),
  calls = [];
fitted = await cBud.fit([tex(dBig, 200, calls), tex(dBig, 140, calls)], free, 100);
assert.equal(fitted.index, 1);
assert.deepEqual(calls, [140]);
assert.equal(cBud.budgetMB, 250);
assert.equal(await cBud.fit([tex(dBig, 200, calls)], free, 100), null);
assert.deepEqual(calls, [140]);
// Use more GPU memory (map.html: SCREENS [4, 2, 1]): at 1600 x 1000, ratio 1 and 2, both views' stores take more memory
// at 4 screenfuls than at 2, and at 2 than at 1; on a GPU with room for 2 but not 4, the fit steps down to 2
{
  const { flatSizes, globeSizes } = await import('../src/tiles.js');
  for (const r of [1, 2]) {
    const W = 1600 * r,
      H = 1000 * r,
      fl = [4, 2, 1].map((screens) => flatSizes({ W, H, screens }).mib),
      gl = [4, 2, 1].map((screens) => globeSizes({ level: 7, W, H, screens }).mib);
    assert.ok(
      fl[0] > fl[1] && fl[1] > fl[2] && gl[0] > gl[1] && gl[1] > gl[2],
      `ratio ${r}: flat ${fl}, globe ${gl} MiB at 4, 2, 1 screenfuls`,
    );
    const dev = fakeDevice(Math.ceil((fl[0] + fl[1]) / 2)),
      c = createCaps(desktop, adapter(), dev, FEATS);
    const got = await c.fit(
      fl.map((mib) => tex(dev, Math.ceil(mib))),
      free,
    );
    assert.equal(
      got.index,
      1,
      `ratio ${r}: room for ${dev.free ?? 'between 2 and 4'} MiB: 2 screenfuls`,
    );
    free(got.value);
  }
}
// cap(): a parameter capped for this machine, with the reason its control shows
c400.cap('glevel', 7, 'why');
assert.deepEqual(c400.capped('glevel'), { value: 7, why: 'why' });
assert.equal(c400.capped('other'), undefined);
assert.equal(c400.needs(604), 'needs about 0.59 GB of GPU memory that does not seem free here');

// fitBeside(): a build that does not fit beside what is held lets the held go, least recently shown first, and tries
// again after each; what it did not need to let go stays
{
  const dev = fakeDevice(1000),
    c = createCaps(desktop, adapter(), dev, FEATS);
  const hold = (...mibs) =>
    new Map(mibs.map((mib, i) => ['ab'[i], dev.createTexture({ size: [1024, 256, mib] })]));
  const drop = (held) => (k) => held.get(k).destroy();
  let held = hold(400, 300);
  let r = await fitBeside(() => c.fit([tex(dev, 600), tex(dev, 450)], free), held, drop(held));
  assert.equal(r.result.index, 0);
  assert.deepEqual(r.dropped, ['a']);
  assert.deepEqual([...held.keys()], ['b']);
  free(r.result.value);
  held.get('b').destroy();
  assert.equal(dev.log.made, dev.log.destroyed);
  held = hold(400, 300);
  r = await fitBeside(() => c.fit([tex(dev, 1100), tex(dev, 1050)], free), held, drop(held));
  assert.equal(r.result, null);
  assert.deepEqual(r.dropped, ['a', 'b']);
  assert.equal(held.size, 0);
  assert.equal(dev.log.made, dev.log.destroyed);
  // the one showing is asked about first (mayDrop): if the build could not fit even then, it keeps its tiles
  held = hold(400, 300);
  r = await fitBeside(
    () => c.fit([tex(dev, 1100), tex(dev, 1050)], free),
    held,
    drop(held),
    (k) => k !== 'b' || c.roomAfter(1050, 300),
  );
  assert.equal(r.result, null);
  assert.deepEqual(r.dropped, ['a'], 'the level showing was let go for a build that could not fit');
  assert.deepEqual([...held.keys()], ['b']);
  r = await fitBeside(
    () => c.fit([tex(dev, 900)], free),
    held,
    drop(held),
    (k) => k !== 'b' || c.roomAfter(900, 300),
  ); // 700 free and 300 given back: it fits
  assert.equal(r.result.index, 0);
  assert.deepEqual(r.dropped, ['b']);
  free(r.result.value);
  assert.equal(dev.log.made, dev.log.destroyed);
  // roomAfter(): the memory still missing once what is held is given back is asked for now; under a budget, by its sums
  assert.equal(await c.roomAfter(1300, 300), true);
  assert.equal(await c.roomAfter(1301, 300), false);
  assert.equal(await c.roomAfter(200, 300), true);
  const cb = createCaps(desktop, adapter(), dev, FEATS, { budgetMB: 800 }),
    m0 = dev.log.made;
  assert.equal(await cb.roomAfter(600, 400, 600), true);
  assert.equal(await cb.roomAfter(601, 400, 600), false);
  assert.equal(dev.log.made, m0); // nothing probed
  r = await fitBeside(
    () => c.fit([tex(dev, 600)], free),
    new Map(),
    () => assert.fail('nothing to let go'),
  );
  assert.equal(r.result.index, 0);
  assert.deepEqual(r.dropped, []);
}
// the globe's level 8 is offered on a phone or tablet too, with a warning
assert.equal(createCaps(phone, adapter(), fakeDevice(4096)).can('glevel8').warn, 'may not fit on this device');
assert.equal(FEATURES.glevel8.label, 'globe level 8');
assert.equal(createCaps(desktop, adapter(), fakeDevice(4096)).can('glevel8').ok, true);

// crash memory: a marker left in this tab (sessionStorage) by a build that killed it is, on its next page start, a
// record for the browser (localStorage) that it didn't fit
{
  const fake = (entries) => {
    const mem = new Map(entries);
    return {
      mem,
      getItem: (k) => mem.get(k) ?? null,
      setItem: (k, v) => mem.set(k, String(v)),
      removeItem: (k) => mem.delete(k),
    };
  };
  const use = (name, value) => Object.defineProperty(globalThis, name, { configurable: true, value });
  const tab = fake([['r3gan2-loading', 'l']]),
    all = fake([]);
  use('sessionStorage', tab);
  use('localStorage', all);
  const C = await import('../src/caps.js?crash'); // a fresh module: its start reads the marker
  assert.equal(tab.mem.has('r3gan2-loading'), false);
  assert.equal(C.noFit('l'), true);
  const c = C.createCaps(desktop, adapter(), fakeDevice(4096));
  assert.deepEqual(c.can('l'), { ok: false, why: 'didn’t fit here last time', nofit: true });
  C.loading('m');
  assert.equal(tab.mem.get('r3gan2-loading'), 'm'); // the marker is the tab's
  assert.equal(all.mem.has('r3gan2-loading'), false);
  C.loaded('s'); // another item's end leaves it
  assert.equal(tab.mem.get('r3gan2-loading'), 'm');
  C.loaded('m');
  assert.equal(tab.mem.has('r3gan2-loading'), false); // loaded: no record
  assert.equal(C.noFit('m'), false);
  C.tryAgain('l');
  assert.equal(C.noFit('l'), false);

  // another tab's load (the earlier marker, shared through localStorage) is never blamed, nor its old records read
  const tab2 = fake([]),
    all2 = fake([
      ['r3gan2-loading', 's'],
      ['r3gan2-nofit-m', '1'],
    ]);
  use('sessionStorage', tab2);
  use('localStorage', all2);
  const C2 = await import('../src/caps.js?other-tab');
  assert.equal(C2.noFit('s'), false);
  assert.equal(C2.noFit('m'), false);
  assert.equal(all2.mem.has('r3gan2-loading'), false); // the old marker is cleared

  // a hidden tab marks nothing (it may be discarded at any time), and hiding clears the marker
  let hide = null;
  use('document', { hidden: false, addEventListener: (ev, f) => (hide = f) });
  use('addEventListener', () => {});
  const C3 = await import('../src/caps.js?hidden');
  C3.loading('l');
  assert.equal(tab2.mem.get('r3gan2-loading'), 'l');
  document.hidden = true;
  hide();
  assert.equal(tab2.mem.has('r3gan2-loading'), false);
  C3.loading('l');
  assert.equal(tab2.mem.has('r3gan2-loading'), false);
  delete globalThis.document;
  delete globalThis.addEventListener;

  // batches. A batched build marks the model and 'batch' together; the model's end clears both
  const tab3 = fake([]),
    all3 = fake([]);
  use('sessionStorage', tab3);
  use('localStorage', all3);
  const B0 = await import('../src/caps.js?batch0');
  assert.equal(B0.batchHeld(), false);
  B0.loading('s', 'batch');
  assert.equal(tab3.mem.get('r3gan2-loading'), 's batch');
  B0.loaded('batch'); // not an item of its own
  assert.equal(tab3.mem.has('r3gan2-loading'), true);
  B0.loaded('s');
  assert.equal(tab3.mem.has('r3gan2-loading'), false);
  // a tab killed in a batched build: the model is blamed (as ever), and the next build is for one tile at a time
  B0.loading('s', 'batch');
  const B1 = await import('../src/caps.js?batch1');
  assert.equal(B1.noFit('s'), true);
  assert.equal(B1.noFit('batch'), false); // no record of its own in the browser: the hold is this tab's
  assert.equal(B1.batchHeld(), true);
  // a tab killed in that one-at-a-time build blames the model alone; the hold stays
  B1.loading('s');
  const B2 = await import('../src/caps.js?batch2');
  assert.equal(B2.batchHeld(), true);
  // once a one-at-a-time build has succeeded, the build after it may use batches again
  B2.batchBuilt();
  assert.equal(B2.batchHeld(), false);
  const B3 = await import('../src/caps.js?batch3'); // (a reload in between changes nothing)
  assert.equal(B3.batchHeld(), false);
  // a second tab killed with batches: off in this tab for good, whatever succeeds after
  B3.loading('m', 'batch');
  const B4 = await import('../src/caps.js?batch4');
  assert.equal(B4.noFit('m'), true);
  assert.equal(B4.batchHeld(), true);
  B4.batchBuilt();
  assert.equal(B4.batchHeld(), true);
  // another tab (its own sessionStorage) is not held
  use('sessionStorage', fake([]));
  const B5 = await import('../src/caps.js?batch5');
  assert.equal(B5.batchHeld(), false);

  // a batched build that took the whole machine down (the tab's sessionStorage is gone after a restart): the browser's
  // own marker (localStorage, with its time) holds batches for a day in every tab. A fresh marker is another tab's
  // build under way, and is left alone; a build that ends clears it; a tab's own crash (the case above) clears it too.
  const now = Date.now(),
    tab6 = fake([]),
    all6 = fake([['r3gan2-batchload', String(now - 120e3)]]);
  use('sessionStorage', tab6);
  use('localStorage', all6);
  const B6 = await import('../src/caps.js?batch6');
  assert.equal(B6.batchHeld(), true);
  assert.equal(all6.mem.has('r3gan2-batchload'), false);
  const until = +all6.mem.get('r3gan2-batchoff');
  assert.ok(until > now + 23 * 3600e3 && until < now + 25 * 3600e3, `held for a day: ${until - now}`);
  B6.batchBuilt();
  assert.equal(B6.batchHeld(), true); // a day, whatever succeeds
  all6.mem.set('r3gan2-batchoff', String(now - 1));
  assert.equal(B6.batchHeld(), false); // and then over
  const all7 = fake([['r3gan2-batchload', String(now - 5e3)]]);
  use('sessionStorage', fake([]));
  use('localStorage', all7);
  const B7 = await import('../src/caps.js?batch7');
  assert.equal(B7.batchHeld(), false); // another tab building now
  assert.equal(all7.mem.has('r3gan2-batchload'), true);
  B7.loading('l', 'batch');
  assert.ok(+all7.mem.get('r3gan2-batchload') >= now);
  B7.loaded('l');
  assert.equal(all7.mem.has('r3gan2-batchload'), false);
  B7.loading('l');
  assert.equal(all7.mem.has('r3gan2-batchload'), false); // a build without batches leaves no browser marker
  B7.loaded('l');
  const tab8 = fake([['r3gan2-loading', 'm batch']]),
    all8 = fake([['r3gan2-batchload', String(now - 120e3)]]);
  use('sessionStorage', tab8);
  use('localStorage', all8);
  const B8 = await import('../src/caps.js?batch8');
  assert.equal(B8.batchHeld(), true);
  assert.equal(all8.mem.has('r3gan2-batchload'), false);
  assert.equal(all8.mem.has('r3gan2-batchoff'), false); // the tab's own crash: the tab's hold, not the day's

  delete globalThis.localStorage;
  delete globalThis.sessionStorage;
  assert.equal(C.noFit('l'), false); // no storage: no memory, no error
  assert.doesNotThrow(() => C.loading('l'));
  assert.equal(C.batchHeld(), false);
  assert.doesNotThrow(() => C.batchBuilt());
}

// error-scope balance: fit() pops both scopes synchronously for sync make() and room() cleans up on throw/fractional sizes
{
  let depth = 0,
    maxDepth = 0;
  const scopedDev = {
    limits: { maxBufferSize: 256 * 2 ** 20, maxTextureDimension2D: 8192, maxTextureArrayLayers: 256 },
    pushErrorScope() {
      depth++;
      maxDepth = Math.max(maxDepth, depth);
    },
    popErrorScope() {
      depth--;
      return Promise.resolve(null);
    },
    createBuffer({ size }) {
      assert.equal(Number.isInteger(size) && size > 0, true, `buffer size ${size}`);
      return { destroy() {} };
    },
  };
  const c = createCaps(desktop, adapter(), scopedDev, FEATS);
  const p = c.fit([{ mib: 10, make: () => ({}) }], () => {});
  assert.equal(depth, 0, 'sync make() pops both error scopes before awaiting');
  await p;
  assert.equal(await c.room(0.3), true);
  assert.equal(depth, 0);
  // room({ yield: true }): uses <=128 MiB chunks, balances error scope synchronously per chunk, cleans up on OOM
  const dy = fakeDevice(300),
    cy = createCaps(desktop, adapter(), dy, FEATS);
  assert.equal(await cy.room(256, { yield: true }), true);
  assert.equal(dy.log.made, 2, '256 MiB yielding probe uses two 128 MiB chunks');
  assert.ok(dy.log.biggest <= 128 * 2 ** 20);
  assert.equal(dy.log.destroyed, 2);
  assert.equal(await cy.room(400, { yield: true }), false);
  assert.equal(dy.log.made, dy.log.destroyed, 'failed yielding probe destroys every chunk');
  assert.equal(await cy.room(256, { yield: true }), true);
  assert.equal(await c.room(300, { yield: true }), true);
  assert.equal(depth, 0, 'yielding room() leaves zero open error scopes');
}

console.log('caps.js: all checks passed');
