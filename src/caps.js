// What this machine can run, and which of the pages' features to offer on it. One table says what each feature needs;
// one assessment says what the machine is; every answer comes with a reason to show.
//   createCaps(nav, adapter, device, features?, { budgetMB }?) -> caps   (lab.js: lab.caps)
//   isSmall(navigator)  a phone or tablet, or a device reporting 4 GB of memory or less (lab.js: SMALL_DEVICE)
//   loading, loaded, noFit, tryAgain   crash memory (below)
//   FEATURES            what each gated feature needs: desktop (a hardware GPU; warned on a phone or tablet), gpuMB (GPU
//                       memory it holds while in use); exported for the tests
//   assess(...)         the machine: small, software, memGB, the GPU's limits; exported for the tests
//   caps.can(name)      -> { ok, why }, without touching the GPU: for buttons, as the page opens
//   caps.check(name)    -> Promise<{ ok, why }>: can(), then whether the feature's GPU memory is free now. Ask just
//                       before turning the feature on; free memory changes.
//   caps.room(mb)       -> Promise<bool>: whether that much GPU memory can be had now
//   caps.roomAfter(mib, freed, heldMiB) -> Promise<bool>: whether mib could be had once `freed` MiB now held is let go
//   caps.fit(tries, destroy, heldMiB) -> Promise<{ value, index } | null>: builds a view's textures inside an
//                       out-of-memory check, from the first of tries ([{ mib, make }], largest first) that fits
//   caps.cap(name, value, why), caps.capped(name) -> { value, why } | undefined: a parameter capped here, for its control
//   caps.needs(mib)     -> the reason a control shows for memory that could not be had
//   fitBeside(tryAll, held, drop, mayDrop) -> Promise<{ result, dropped }>: a build tried again as what is held is let go
// budgetMB (the link option capmb): all the GPU memory fit() may count on, for trying a smaller machine on a large one.
// No test of free memory is a promise: builds still go through lab.js's scoped(), which catches a GPU that says no.

export const FEATURES = {
  m: { label: 'R3GAN2-M', desktop: true },
  l: { label: 'R3GAN2-L', desktop: true },
  flux2: { label: 'the full FLUX.2 decoder', desktop: true, gpuMB: 400 }, // flux2dec.js holds 366 MB: weights, peak-sized registers with aliased attention
  glevel8: { label: 'globe level 8', desktop: true }, // 655,362 tiles; offered wherever its build then fits (fitBeside)
};

// A build that may not fit beside what is already held (a globe level beside the levels visited): tryAll() once; while
// it gives null and anything is held, the first of `held` is let go (drop(key); the caller keeps the least recently
// shown first, by inserting a key again each time it is shown) and the build is tried again. Whatever was not needed
// stays held. mayDrop(key) -> bool or a promise of one, asked before each is let go: false keeps it and ends the tries
// (the caller's level showing, whose finished tiles are not thrown away for a build that could not fit even then).
export async function fitBeside(tryAll, held, drop, mayDrop = () => true) {
  const dropped = [];
  let result = await tryAll();
  while (!result && held.size) {
    const key = held.keys().next().value;
    if (!(await mayDrop(key))) break;
    drop(key);
    held.delete(key);
    dropped.push(key);
    result = await tryAll();
  }
  return { result, dropped };
}

// Crash memory, for both pages: loading(item) just before a large load (a model's weights: s, m, l, ffhq; the full
// decoder: flux2), loaded(item) once it is built and has run. A marker still there as the next page opens means that
// load killed the tab: it is recorded as not fitting (noFit), until tryAgain(item) (a click on it). A page left normally
// (pagehide) clears the marker. No storage (private mode): no memory, never an error.
// ponytail: one marker for the browser; two tabs loading at once can blame each other's load.
const LOADING = 'r3gan2-loading',
  NOFIT = 'r3gan2-nofit-';
const store = (f) => {
  try {
    return f(localStorage);
  } catch (e) {
    return null;
  }
};
store((s) => {
  const k = s.getItem(LOADING);
  if (k) s.setItem(NOFIT + k, '1');
  s.removeItem(LOADING);
});
if (typeof addEventListener === 'function')
  addEventListener('pagehide', () => store((s) => s.removeItem(LOADING)));
export const loading = (item) => store((s) => s.setItem(LOADING, item));
export const loaded = (item) => store((s) => s.getItem(LOADING) === item && s.removeItem(LOADING));
export const noFit = (item) => !!store((s) => s.getItem(NOFIT + item));
export const tryAgain = (item) => store((s) => s.removeItem(NOFIT + item));
export const NOFIT_WHY = 'didn’t fit here last time',
  WARN_WHY = 'may not fit on this device';

// A small device: a phone or tablet, or one reporting 4 GB of memory or less. Not a block: it sizes caches, and puts a
// warning (WARN_WHY) on the large features.
// iPadOS Safari sends a desktop Mac user agent and has no deviceMemory: a 'Mac' with a touch screen is an iPad.
export const isSmall = (nav) =>
  /Android|iPhone|iPad|Mobile/i.test(nav.userAgent) ||
  (nav.deviceMemory || 8) <= 4 ||
  (/Macintosh/.test(nav.userAgent) && nav.maxTouchPoints > 1);

export function assess(nav, adapter, device) {
  const L = device.limits;
  return {
    small: isSmall(nav),
    software: !!((adapter.info && adapter.info.isFallbackAdapter) || adapter.isFallbackAdapter), // the browser draws on the CPU
    memGB: nav.deviceMemory || null, // system memory as the browser rounds it (Chromium only)
    limits: {
      buffer: L.maxBufferSize,
      texture: L.maxTextureDimension2D,
      layers: L.maxTextureArrayLayers,
    },
  };
}

export function createCaps(nav, adapter, device, features = FEATURES, { budgetMB } = {}) {
  const m = assess(nav, adapter, device),
    yes = { ok: true, why: '' };
  const needs = (mib) =>
    `needs about ${+(mib / 1024).toFixed(2)} GB of GPU memory that does not seem free here`;
  // { ok, why, nofit?, warn? }: nofit, it killed the tab last time (ok false, but offered: a click tries again);
  // warn, a small device, where it may not fit (ok true)
  function can(name) {
    if (noFit(name)) return { ok: false, why: NOFIT_WHY, nofit: true };
    const f = features[name];
    if (!f || !f.desktop) return yes;
    if (m.software) return { ok: false, why: 'needs a GPU: this browser is drawing in software' };
    return m.small ? { ok: true, why: '', warn: WARN_WHY } : yes;
  }
  // WebGPU does not say how much memory is free, so this asks for that much, sees whether it came (an out-of-memory
  // error says no), and frees it at once. Pass { yield: true } during active rendering to allocate smaller 128 MiB
  // chunks with a macrotask yield between chunks (each in its own synchronous error scope) so multi-hundred-MiB probes
  // never cause a synchronous multi-frame rAF freeze.
  // Limitation: a system that lends the GPU its main memory (Windows does) can say yes and then run slowly; scoped()
  // and the GPU-lost notice cover what this misses. A timed test after the allocation would catch it.
  async function room(mb, { yield: yieldChunk = false } = {}) {
    let left = Math.ceil(mb * 2 ** 20);
    if (!(left > 0)) return true;
    const chunk = Math.min((yieldChunk ? 128 : 256) * 2 ** 20, m.limits.buffer),
      bufs = [];
    if (!yieldChunk) {
      device.pushErrorScope('out-of-memory');
      let pop;
      try {
        for (; left > 0; left -= chunk)
          bufs.push(device.createBuffer({ size: Math.min(chunk, left), usage: 0x80 })); // 0x80: GPUBufferUsage.STORAGE
      } finally {
        pop = device.popErrorScope();
        for (const b of bufs) b.destroy();
      }
      return !(await pop);
    }
    try {
      for (; left > 0; left -= chunk) {
        device.pushErrorScope('out-of-memory');
        let pop;
        try {
          bufs.push(device.createBuffer({ size: Math.min(chunk, left), usage: 0x80 })); // 0x80: GPUBufferUsage.STORAGE
        } finally {
          pop = device.popErrorScope();
        }
        if (await pop) return false;
        if (left > chunk) await new Promise((r) => setTimeout(r, 0));
      }
      return true;
    } finally {
      for (const b of bufs) b.destroy();
    }
  }
  // Whether mib could be had once `freed` MiB now held is let go, asked while it is still held: room() for what
  // would still be missing; under a budget, by its sums (heldMiB: all that is held now, the part to free included).
  const roomAfter = async (mib, freed, heldMiB = 0) =>
    budgetMB != null ? heldMiB - freed + mib <= budgetMB : room(Math.max(0, mib - freed));
  async function check(name) {
    const c = can(name),
      mb = features[name] && features[name].gpuMB;
    // no probe on a small device (lab.js: SMALL_DEVICE): one that big can lose the GPU there; crash memory covers it
    if (!c.ok || c.warn || !mb || (await room(mb))) return c;
    return { ok: false, why: needs(mb) };
  }
  // A view's textures, made once when it is built: each try's make() runs inside out-of-memory and validation error
  // scopes (as lab.js's scoped), a try that fails has what it made destroyed, and the first that fits is returned (null:
  // none did). heldMiB: what the caller already holds, counted against the budget; a try over the budget is not built.
  // A make() that throws is not a matter of memory, so a smaller try would not help: its error goes to the caller.
  async function fit(tries, destroy, heldMiB = 0) {
    for (const [index, t] of tries.entries()) {
      if (budgetMB != null && heldMiB + t.mib > budgetMB) continue;
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      let value = null,
        err = null,
        vp,
        op;
      try {
        const res = t.make();
        value = res && typeof res.then === 'function' ? await res : res;
      } catch (e) {
        err = e;
      } finally {
        vp = device.popErrorScope();
        op = device.popErrorScope();
      }
      const [v, oom] = await Promise.all([vp, op]);
      if (!(v || oom || err)) return { value, index };
      if (value)
        try {
          destroy(value);
        } catch (e) {
          /* half built */
        }
      if (err) throw err;
    }
    return null;
  }
  const caps = new Map(); // parameters capped on this machine: name -> { value, why }
  return {
    ...m,
    features,
    can,
    room,
    roomAfter,
    check,
    fit,
    fitBeside,
    needs,
    budgetMB,
    cap(name, value, why) {
      caps.set(name, { value, why });
    },
    capped: (name) => caps.get(name),
  };
}
