// The map's WebGPU engine (map.html), and helpers that generator.html and globeview.js share with it.
//   createLab() -> lab   the device, model and decoder loading, generation sliced onto the GPU's queue (sched.js), kept
//                        latents and GPU timing; its members are listed above createLab
//   MODELS, weightsFile, cachedChunks, cachedBytes, cachedJSON, savedInBrowser, fileExists, fullDecoderAt, fetchRetry   the weights
//                        and the full FLUX.2 decoder's files, the copies kept in this browser (Cache Storage, shared with
//                        generator.html), and small startup files tried twice
//   f16Why, explainOff   why FP16 can't run here, and that reason on a greyed-out control
//   scoped, gpuLabel, gpuLostNotice, SMALL_DEVICE   building under WebGPU error scopes, the GPU's name for people, the
//                        notice for a lost GPU, whether this is a small device
//   rng, gauss, hash2    seeded random numbers and hashing, so every tile is reproducible
//   Z, PRESENT_MS, DATA, fmt   the generator's z size, the views' frame pacing, where the weights are downloaded from
//                        (config.js), a number formatter
import { createFastGAN } from './fastgan.js?v=20261205a';
import { DATA } from './config.js';
import { createCaps, isSmall, loading, loaded } from './caps.js?v=20261205a';
import { createFlux2Decoder } from './flux2dec.js?v=20261205a';
import { createSched, planSlices, GPUQ } from './sched.js?v=20261201a';
import { createRates, stampsToMs } from './timing.js?v=20261201a';
import { createTiles, decodeDepth } from './tiles.js?v=20261202a';
export { DATA };

// Z: the generator's z size; E: the class embedding's size (classVec)
export const Z = 64;
const E = 64;
// With the scheduler's (sched.js): the views draw a frame when it would differ from the last, at once for a change of
// the view, and for tiles arriving alone at most once every PRESENT_MS (map.html and globeview.js: frame).
export const PRESENT_MS = 50;

// A small device: a phone or tablet, or one reporting 4 GB of memory or less. Caches are sized down for it and the
// FLUX.2 memory probe is skipped (a probe that big can lose the GPU there).
export const SMALL_DEVICE = isSmall(navigator); // caps.js

// A GPU's name for people: 'amd rdna-3' -> 'AMD RDNA 3', 'nvidia ampere' -> 'NVIDIA Ampere'.
export function gpuLabel(info) {
  const V = {
    amd: 'AMD',
    nvidia: 'NVIDIA',
    intel: 'Intel',
    apple: 'Apple',
    arm: 'Arm',
    qualcomm: 'Qualcomm',
    microsoft: 'Microsoft',
  };
  const word = (w) =>
    /^[a-z]{1,4}$/.test(w) ? w.toUpperCase() : w.charAt(0).toUpperCase() + w.slice(1);
  const arch = (info.architecture || '').split('-').filter(Boolean).map(word).join(' ');
  return (
    [V[info.vendor] || word(info.vendor || ''), arch].filter(Boolean).join(' ') ||
    info.description ||
    'this GPU'
  );
}
// The GPU stopped for this page (a driver reset, a crash, or memory taken back): a notice over the page with a Reload
// button, since nothing can run on a lost device. Once per page.
export function gpuLostNotice(why) {
  if (typeof document === 'undefined' || document.getElementById('gpulost')) return;
  const d = document.createElement('div');
  d.id = 'gpulost';
  d.setAttribute('role', 'alert');
  d.innerHTML =
    '<p style="margin:0 0 12px">The GPU stopped working for this page. This can happen when it runs out of memory or its driver resets.</p>' +
    (why
      ? `<p style="margin:0 0 12px;opacity:.7;font-size:13px">${String(why).replace(/[<&]/g, '')}</p>`
      : '') +
    '<button type="button" style="font:inherit;font-weight:600;padding:6px 16px;border:0;border-radius:6px;background:#C00404;color:#fff;cursor:pointer">Reload</button>';
  Object.assign(d.style, {
    position: 'fixed',
    left: '50%',
    top: '50%',
    transform: 'translate(-50%, -50%)',
    zIndex: 1000,
    maxWidth: 'min(420px, 90vw)',
    padding: '18px 22px',
    borderRadius: '10px',
    background: '#fff',
    color: '#212529',
    boxShadow: '0 12px 40px rgba(0,0,0,.35)',
    textAlign: 'center',
    font: '15px/1.45 system-ui, sans-serif',
  });
  d.querySelector('button').onclick = () => location.reload();
  document.body.append(d);
}

// Builds with error scopes: WebGPU reports out-of-memory and invalid objects through them, not by throwing, so without
// this a network too big for the GPU would 'build' and then produce nothing. -> what build returned, or throws.
export async function scoped(device, label, build, destroy) {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let out = null,
    err = null;
  try {
    out = await build();
  } catch (e) {
    err = e;
  }
  const v = await device.popErrorScope(),
    m = await device.popErrorScope();
  if (m || v || err) {
    if (out)
      try {
        destroy(out);
      } catch (e) {
        /* half built */
      }
    throw new Error(
      m
        ? `not enough GPU memory for ${label} here`
        : v
          ? `the GPU refused ${label} (${v.message})`
          : err.message,
    );
  }
  return out;
}

// ---- random numbers: mulberry32 + Box-Muller, seeded, so every tile / image is reproducible ----
export function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
  };
}
export function gauss(n, seed) {
  const u = rng(seed),
    o = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(u())),
      a = 2 * Math.PI * u();
    o[i] = r * Math.cos(a);
    if (i + 1 < n) o[i + 1] = r * Math.sin(a);
  }
  return o;
}
export function hash2(i, j, salt) {
  let h =
    Math.imul(i | 0, 0x27d4eb2d) ^ Math.imul(j | 0, 0x165667b1) ^ Math.imul(salt | 0, 0x9e3779b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

// ---- weights, kept in Cache Storage: one copy of this code for the map and the live generator,
// so a file saved by one loads in the others ----
const get = (f) =>
  fetch(f).then((r) => (r.ok ? r : Promise.reject(new Error(`${f}: ${r.status}`))));
// A stream's chunks; a reader left early cancels it (a stored copy's read, or our half of a download's tee: the half
// going into storage carries on).
async function* chunksOf(body) {
  const r = body.getReader();
  let done = false;
  try {
    for (;;) {
      const x = await r.read();
      if ((done = x.done)) return;
      yield x.value;
    }
  } finally {
    if (!done) r.cancel().catch(() => {});
  }
}
// A file through browser storage, as its chunks (Uint8Array) arrive, so a large file is never whole in memory (fastgan.js:
// feedTensors uploads it a tensor at a time). Keyed by the server's ETag (or Last-Modified + size), so a re-upload is
// fetched again; a stored copy that ends short (say, a browser crash while saving) or can't be read is dropped and the
// rest comes from a download. A download is split in two as it arrives: one half for the caller, one streamed straight
// into storage (storing a finished buffer instead makes Chrome fail on the 528 MB L model with "Unexpected internal
// error"); fewer bytes than announced throws (a connection dropped mid-download) and nothing is kept. More is allowed,
// as a compressed body announces its compressed size. onStatus: short progress messages; what: the file as messages name
// it; log: a fuller record.
export async function* cachedChunks(
  name,
  onStatus = () => {},
  { what = 'the model', log = () => {} } = {},
) {
  const url = new URL(name, location.href).href;
  let cache = null,
    key = null,
    got = 0, // bytes given from a stored copy: a download after it skips them
    size = 0;
  const stored = async function* (res, k) {
    try {
      for await (const c of chunksOf(res.body)) {
        got += c.byteLength;
        yield c;
      }
    } catch (e) {
      log(`${name}: stored copy unreadable (${e.message}), downloading the rest`);
      await (cache || (await caches.open('r3gan2-weights'))).delete(k).catch(() => {});
    }
  };
  try {
    const h = await fetch(name, { method: 'HEAD', cache: 'no-store' });
    if (!h.ok) throw new Error(`HEAD ${h.status}`);
    key = `${url}?v=${encodeURIComponent(h.headers.get('etag') || `${h.headers.get('last-modified')}|${h.headers.get('content-length')}`)}`;
    cache = await caches.open('r3gan2-weights');
    size = +h.headers.get('content-length') || 0;
  } catch (e) {
    // Offline, or the server refused the check: a stored copy is used as it is (its size cannot be checked here).
    let k = null;
    try {
      const c = await caches.open('r3gan2-weights');
      k = (await c.keys()).find((k) => k.url.startsWith(url + '?v='));
      if (k) {
        yield* stored(await c.match(k), k);
        if (got) {
          log(`${name}: could not check the server (${e.message}); loaded from browser storage`);
          return;
        }
      }
    } catch {
      /* no storage: download */
    }
    log(`${name}: browser storage unavailable (${e.message}), downloading`);
    cache = null;
  }
  if (cache) {
    const hit = await cache.match(key).catch(() => null);
    if (hit) {
      onStatus(`Loading ${what} from this browser…`);
      yield* stored(hit, key);
      if (got && (!size || got >= size)) {
        log(`${name}: loaded from browser storage`);
        return;
      }
      if (got) {
        log(`${name}: stored copy incomplete (${got} of ${size} bytes), downloading the rest`);
        await cache.delete(key).catch(() => {});
      }
    }
  }
  const r = await get(name),
    total = +r.headers.get('content-length') || 0;
  const notSaved = (e) => {
    log(
      `${name}: not saved in this browser (${e.name}: ${e.message}), so it downloads again next time`,
    );
    if (cache) cache.delete(key).catch(() => {});
    return false;
  };
  let body = r.body,
    saving = null;
  if (cache) {
    try {
      for (const k of await cache.keys()) if (k.url.startsWith(url + '?v=')) await cache.delete(k);
      const [mine, store] = body.tee();
      body = mine;
      saving = cache
        .put(key, new Response(store, { headers: { 'content-type': 'application/octet-stream' } }))
        .catch(notSaved);
    } catch (e) {
      notSaved(e);
    }
  }
  let n = 0;
  try {
    for await (const c of chunksOf(body)) {
      const from = n;
      n += c.byteLength;
      onStatus(
        `Downloading ${what}: ${(n / 1e6).toFixed(0)}${total ? ` / ${(total / 1e6).toFixed(0)} MB` : ' MB'}`,
      );
      if (n > got) yield from >= got ? c : c.subarray(got - from); // past what a stored copy gave
    }
    if (total && n < total)
      throw new Error(`${name.split('/').pop()}: download incomplete (${n} of ${total} bytes)`);
  } catch (e) {
    // the copy streamed into storage is as short: it is not kept
    if (saving && (await saving) !== false) await cache.delete(key).catch(() => {});
    throw e;
  }
  const kept = saving ? (await saving) !== false : false; // stored before the caller asks whether it is
  log(`${name}: downloaded${kept ? ' and stored for next time' : ''}`);
}
// A small file whole, through browser storage (see cachedChunks).
export async function cachedBytes(name, onStatus, opts) {
  const parts = [];
  let n = 0;
  for await (const c of cachedChunks(name, onStatus, opts)) {
    parts.push(c);
    n += c.byteLength;
  }
  const all = new Uint8Array(n);
  n = 0;
  for (const c of parts) {
    all.set(c, n);
    n += c.byteLength;
  }
  return all.buffer;
}

// Latent preview, no decoder: each latent pixel's K x K neighbourhood (32 channels each, zeros past the tile's edge) ->
// RGB by a fixed linear map (preview.json: fitted by least squares against the TAEF2 decode
// box-shrunk to 32 px, then brightness and saturation stretched back to the target's spread, which least squares
// shrinks; the same for S, M and L), as FP32 RGB, [pixel][channel], for the store pass (tiles.js). M: weights
// [(channel, ky, kx), colour], then 3 biases.
// The fit's numbers (held-out tiles, PSNR vs the shrunk decode): 1x1 17.4 dB, 3x3 22.4 dB, 5x5 24.4 dB.
const previewCode = (K) => `
@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read_write> O: array<f32>;
@group(0) @binding(2) var<storage, read> M: array<f32>;
const K = ${K}u; const R = ${K >> 1};
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let p = g.x; if (p >= 1024u) { return; }
  let y = i32(p / 32u); let x = i32(p % 32u); let nb = 32u * K * K * 3u;
  var c = vec3f(M[nb], M[nb + 1u], M[nb + 2u]);
  for (var ky = 0u; ky < K; ky++) { for (var kx = 0u; kx < K; kx++) {
    let yy = y + i32(ky) - R; let xx = x + i32(kx) - R;
    if (yy < 0 || yy >= 32 || xx < 0 || xx >= 32) { continue; }
    let q = (u32(yy) * 32u + u32(xx)) * 32u;
    for (var ch = 0u; ch < 32u; ch++) { let w = ((ch * K + ky) * K + kx) * 3u; c += L[q + ch] * vec3f(M[w], M[w + 1u], M[w + 2u]); }
  } }
  let o = clamp(c, vec3f(0.0), vec3f(1.0)); O[3u * p] = o.x; O[3u * p + 1u] = o.y; O[3u * p + 2u] = o.z;
}`;

// The ImageNet models the demos can run (the same files and download sizes as generator.html's model choice).
export const MODELS = {
  s: { size: 'S', label: 'R3GAN2-S', params: '17 M', fid: '2.12', mb: 75 },
  m: { size: 'M', label: 'R3GAN2-M', params: '61 M', fid: '1.60', mb: 249 },
  l: { size: 'L', label: 'R3GAN2-L', params: '131 M', fid: '1.52', mb: 528 },
};
export const weightsFile = (code) => `${DATA}imagenet_${code}_weights.bin`;
// once(), and if it throws (a dropped connection, a server error), once more a second later
async function twice(once) {
  try {
    return await once();
  } catch {
    await new Promise((r) => setTimeout(r, 1000));
    return once();
  }
}
// whether the server has the file: true / false, or throws when it could not say (network, or a 5xx)
const head = (name) =>
  twice(async () => {
    const r = await fetch(name, { method: 'HEAD', cache: 'no-store' });
    if (r.status >= 500) throw new Error(`HEAD ${r.status}`);
    return r.ok;
  });
// Unreachable: a copy kept in this browser counts as here.
export const fileExists = (name) => head(name).catch(() => savedInBrowser(name));
// A small file a page needs as it opens: read(response), or null if the server says it isn't there (404); throws
// Error('network') or Error('HTTP <status>') after a second try.
export const fetchRetry = (name, read = (r) => r.json()) =>
  twice(async () => {
    const r = await fetch(name);
    if (r.status === 404) return null;
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return read(r);
  }).catch((e) => {
    throw new Error(e instanceof TypeError ? 'network' : e.message);
  });
// Where the full FLUX.2 decoder's files are (vae_dec.json / .bin, for flux2dec.js): next to the page, or with the
// weights -> { base }; null if they are in neither place. Only a definite answer is kept: when the server could not be
// asked, this ask gives null and the next asks again.
let fullAt = null;
export const fullDecoderAt = () =>
  (fullAt ??= (async () => {
    for (const base of ['', DATA])
      if ((await head(base + 'vae_dec.json')) && (await head(base + 'vae_dec.bin')))
        return { base };
    return null;
  })().catch(() => {
    fullAt = null;
    return null;
  }));
// a small file (a model's weights.json, vae_dec.json) through browser storage, as the weights, so a stored model loads
// with no connection
export const cachedJSON = async (name) =>
  JSON.parse(new TextDecoder().decode(await cachedBytes(name)));
// Why FP16 can't run here, '' if it can: each check that turns it off, with its own reason (a title for the greyed-out
// FP16 options)
export function f16Why(adapter) {
  if (!adapter.features.has('shader-f16'))
    return 'Not available: this GPU or its driver doesn’t support 16-bit storage in the browser (common with NVIDIA on Linux)';
  // Firefox reports shader-f16 but its FP16 decoder never finishes (Firefox 159, Windows: > 60 s a frame)
  if (/Firefox\//.test(navigator.userAgent))
    return 'Not available in Firefox: FP16 runs there but doesn’t finish, so this page uses FP32';
  // FP16 weights are uploaded as Float16Array (Chrome 135+)
  if (typeof Float16Array !== 'function')
    return 'Not available: this browser version is too old for FP16 (it lacks Float16Array)';
  return '';
}
// A control greyed out here: why, as its hover text (on it and its label) and for screen readers (aria-describedby a
// hidden element: its text is still read).
export function explainOff(input, why) {
  const id = input.id + '-why',
    s = document.getElementById(id) || document.createElement('span');
  s.id = id;
  s.hidden = true;
  s.textContent = why;
  if (!s.isConnected) (input.closest('label') || input).after(s);
  input.setAttribute('aria-describedby', id);
  for (const el of [input, input.closest('label')]) if (el) el.title = why;
}
export async function savedInBrowser(name) {
  // any stored version of this file (see cachedBytes)
  try {
    const url = new URL(name, location.href).href;
    return (await (await caches.open('r3gan2-weights')).keys()).some((k) =>
      k.url.startsWith(url + '?v='),
    );
  } catch (e) {
    return false;
  }
}

// A generator that can switch model, decoder and precision while running:
//   lab.setModel(code)                         s | m | l: loads the weights (browser storage first)
//   lab.setOptions({ half, gHalf, decoder })   FP16 TAEF2, FP16 generator, 'taef2' | 'flux2'
//   lab.generate(z, c, noise, decoder, keepId, sink, depth) -> { gen, ms }   stored on the GPU by the sink (tiles.js);
//                                              only its fences are read back, with the full FLUX.2 decoder too. Its GPU
//                                              work goes on the scheduler's queue in slices (sched.js: work; onQueue)
//   lab.preview(z, c, noise, keepId, sink)     the latent alone, in two colourings (null without preview.json)
//   lab.depthFor(px)                           the decode depth (generate's depth) for a tile drawn at px
//   lab.loadFull()                             loads the full FLUX.2 decoder, quietly
//   lab.latentPool(prefix, max), lab.latKeep   kept latents: a view's own pool, and the maps' ceiling
//   the rest (sched, tiles, caps, rates, opTimes, full, ...) are described where the object is returned, below.
// A switch waits for the images in flight to finish and holds new ones until it is done, so every image comes from
// one configuration.
export async function createLab({ onStatus = () => {} } = {}) {
  if (!navigator.gpu)
    throw new Error(
      'This browser does not offer WebGPU. Current Chrome, Edge and Safari have it, on computers and most phones.',
    );
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU found no usable GPU on this system.');
  const noF16 = f16Why(adapter), // '' where FP16 runs, else why not
    hasF16 = !noF16;
  // timestamp-query times each pass on the GPU: the readout's stage rates (fences, below), createFastGAN's grouped-conv
  // tilings (gconvTune) and the full decoder's bands. The link option nots=1 runs without it, as a browser that lacks
  // it does.
  const stamps =
    adapter.features.has('timestamp-query') && !new URLSearchParams(location.search).has('nots');
  const device = await adapter.requestDevice({
    requiredFeatures: [...(hasF16 ? ['shader-f16'] : []), ...(stamps ? ['timestamp-query'] : [])],
  });
  // What this machine can run (caps.js). The link option capmb=<MiB> has the views' builds count on that much GPU
  // memory and no more, to try a smaller machine here.
  const capmb = +new URLSearchParams(location.search).get('capmb');
  const caps = createCaps(navigator, adapter, device, undefined, {
    budgetMB: capmb > 0 ? capmb : undefined,
  });
  const tiles = createTiles(device); // the views' tile stores and the store pass (tiles.js)
  let lost = false,
    gpuErrors = 0,
    fdec = null; // fdec: the full FLUX.2 decoder, once loaded (below)
  const fenced = new Set(); // the rejects of the fences being waited on (below): a lost GPU settles them
  // The one scheduler of this page's GPU work (sched.js). Any input counts as a touch; a hidden tab, a lost GPU and a
  // switch of model or options hold it.
  const sched = createSched();
  for (const ev of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'wheel', 'keydown'])
    addEventListener(ev, () => sched.touch(), { passive: true, capture: true });
  const seen = () => sched[document.hidden ? 'hold' : 'release']('hidden');
  document.addEventListener('visibilitychange', seen);
  seen();
  // A full decode held then (a refine, by input) waits on no fence, so it is dropped: its generate() rejects too.
  device.lost.then((info) => {
    lost = true;
    sched.hold('lost');
    if (fdec) fdec.cancel();
    for (const no of [...fenced]) no(new Error('the GPU stopped'));
    gpuLostNotice(info.message || info.reason);
  });
  device.addEventListener('uncapturederror', (e) => {
    if (gpuErrors++ < 3) console.warn('WebGPU error:', e.error.message);
  }); // a few, not every frame's

  // ---- fences: when a submit is done, and how long each of its passes took on the GPU ----
  // A fence is a submit's query set of GPU timestamps, resolved into 48 bytes: the only thing read back to know that
  // the submit has finished. Pairs: 0 the generator's pass, 1 the decoder's (TAEF2, Conv, or one FLUX.2 slice), 2 the
  // store pass.
  //   pass(i)   the pair as a compute pass's timestampWrites;  range(i): as { querySet, begin, end }
  //   end(enc)  resolves the query set, after the passes
  //   done()    after the submit -> each pair's ms, undefined for a pair not handed out here (a reused query set
  //             still holds the last submit's stamps)
  // Without GPU timestamps pass and range give undefined, and done() is the queue's own wait, with no times. done()
  // also settles when the GPU is lost (it rejects), so nothing that waits on a fence waits for ever.
  // The query sets and buffers are reused through a free list, made on demand and never waited for: one per submit on
  // the GPU's queue (sched.js: GPUQ), a few at a time.
  const fenceFree = [],
    rates = createRates(); // rates: each stage's GPU time (timing.js), fed by every fence
  // gpuTotal: all the timed GPU work so far (ms), for the share of the time the GPU is busy with it (the readout)
  let gpuTotal = 0;
  {
    const add = rates.add.bind(rates);
    rates.add = (s, ms, ...r) => {
      if (ms > 0) gpuTotal += ms;
      return add(s, ms, ...r);
    };
  }
  const untilLost = (p) =>
    new Promise((yes, no) => {
      if (lost) {
        p.catch(() => {});
        no(new Error('the GPU stopped'));
        return;
      }
      fenced.add(no);
      p.then(yes, no).finally(() => fenced.delete(no));
    });
  function makeFence() {
    if (!stamps)
      return {
        pass: () => undefined,
        range: () => undefined,
        end() {},
        done: () => untilLost(device.queue.onSubmittedWorkDone().then(() => [])),
      };
    const f = fenceFree.pop() || {
      querySet: device.createQuerySet({ type: 'timestamp', count: 6 }),
      resolve: device.createBuffer({
        size: 48,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      }),
      map: device.createBuffer({
        size: 48,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
    };
    const used = [false, false, false];
    return {
      pass(i) {
        used[i] = true;
        return {
          querySet: f.querySet,
          beginningOfPassWriteIndex: 2 * i,
          endOfPassWriteIndex: 2 * i + 1,
        };
      },
      range(i) {
        used[i] = true;
        return { querySet: f.querySet, begin: 2 * i, end: 2 * i + 1 };
      },
      end(enc) {
        enc.resolveQuerySet(f.querySet, 0, 6, f.resolve, 0);
        enc.copyBufferToBuffer(f.resolve, 0, f.map, 0, 48);
      },
      done: () =>
        untilLost(
          f.map.mapAsync(GPUMapMode.READ).then(() => {
            const ns = new BigUint64Array(f.map.getMappedRange().slice(0));
            f.map.unmap();
            fenceFree.push(f);
            return stampsToMs(ns, used);
          }),
        ),
    };
  }
  const gpuName = gpuLabel(adapter.info || {}); // older Chromium: no adapter.info
  const names = await fetchRetry('data/classes.json');
  if (!names) throw new Error('data/classes.json: 404');
  // notes: startup files that failed to load, and what the page does without them, for its notice line
  const notes = [],
    optional = (name, without) =>
      fetchRetry(name).catch((e) => {
        notes.push(
          `Couldn’t load ${name.split('/').pop().split('?')[0]} (${e.message}), so ${without}. Reload to try again.`,
        );
        return null;
      });

  // Latent previews (when preview.json is here): many in flight, as each is only the generator and the Conv step.
  // Each is made in both colourings, the fitted map and raw (the latent itself: the centre pixel's channels 1-3 as RGB,
  // 0.5 + x / 2, each channel's spread being ~0.5), into prevRGB: the store pass's two sources for a preview.
  const prevFit = await optional('data/preview.json?v=k5b', 'tiles show no quick previews');
  const PK = prevFit ? prevFit.k || 1 : 1,
    PN = 32 * PK * PK * 3 + 3; // neighbourhood size; weights and biases
  const PREV_BYTES = 1024 * 3 * 4; // one colouring: 32 x 32 px of FP32 RGB
  let prevPipe = null,
    prevRGB = null,
    prevW = null;
  if (prevFit) {
    prevPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: previewCode(PK) }), entryPoint: 'main' },
    });
    prevRGB = device.createBuffer({ size: 2 * PREV_BYTES, usage: GPUBufferUsage.STORAGE }); // fitted, then raw
    const raw = new Float32Array(PN),
      ctr = (PK >> 1) * PK + (PK >> 1); // M[((channel * K + ky) * K + kx) * 3 + colour]
    for (let j = 0; j < 3; j++) raw[(j * PK * PK + ctr) * 3 + j] = 0.5;
    raw[PN - 3] = raw[PN - 2] = raw[PN - 1] = 0.5;
    prevW = [new Float32Array([...prevFit.w.flat(), ...prevFit.b]), raw].map((m) => {
      const b = device.createBuffer({
        size: PN * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(b, 0, m);
      return b;
    });
  }

  // TAEF2's stage heads (stageheads.json; fastgan.js: stage): a tile drawn at 128 px or less is decoded only to the stage
  // its size needs (decodeDepth: 32, 64 or 128), then the stage's head makes its image. Fitted on S; TAEF2 is the same
  // decoder for every model, so S, M and L use the same heads. Without the file every decode is a full one.
  const stageHeads = await optional(
    'data/stageheads.json?v=1',
    'small tiles take longer to decode',
  ).then((j) => j && j.heads);
  const DEPTHS = stageHeads
    ? [
        ...Object.keys(stageHeads)
          .map(Number)
          .sort((a, b) => a - b),
        256,
      ]
    : [256];
  let model = null; // { code, man, src, embed }: src() streams the weights (fetchModel)
  const nets = new Map(); // `${half}${gHalf}` -> { net, prevBG }, for the current model
  const opts = { half: hasF16, gHalf: hasF16, decoder: 'taef2' };
  async function buildNet() {
    const key = `${opts.half && hasF16}${opts.gHalf && hasF16}`;
    if (!nets.has(key)) {
      for (const [k, n] of nets) {
        n.net.destroy();
        nets.delete(k);
      } // one network at a time: each holds its own copy of the weights
      const net = await scoped(
        device,
        MODELS[model.code].label,
        () =>
          createFastGAN(device, model.man, model.src(), {
            half: opts.half && hasF16,
            gHalf: opts.gHalf && hasF16,
            heads: stageHeads,
          }),
        (n) => n.destroy(),
      );
      const prevBG =
        prevPipe &&
        prevW.map((w, n) =>
          device.createBindGroup({
            layout: prevPipe.getBindGroupLayout(0),
            entries: [
              // fitted, raw
              { binding: 0, resource: { buffer: net.lat } },
              {
                binding: 1,
                resource: { buffer: prevRGB, offset: n * PREV_BYTES, size: PREV_BYTES },
              },
              { binding: 2, resource: { buffer: w } },
            ],
          }),
        );
      nets.set(key, { net, prevBG, opMs: await opTimes(net), scale: 1, sa: 0, se: 0 });
    }
  }
  // Each op's GPU time on this GPU, for cutting a network's work into slices (sched.js: planSlices): every op in a pass
  // of its own, timed with GPU timestamps, the least of two runs (~0.1 s); without them, by the page's clock around a
  // waited submit of each op, less what an empty wait takes (which reads long, so slices come out smaller: slower, never
  // rougher). Only while nothing else uses the network (a switch, see reconfigure). An op not timed counts 0.1 ms.
  async function opTimes(net) {
    const N = net.ops.length,
      t = new Float64Array(N).fill(Infinity);
    try {
      if (stamps) {
        const qs = device.createQuerySet({ type: 'timestamp', count: 2 * N }),
          B = GPUBufferUsage;
        const res = device.createBuffer({ size: 16 * N, usage: B.QUERY_RESOLVE | B.COPY_SRC }),
          out = device.createBuffer({ size: 16 * N, usage: B.MAP_READ | B.COPY_DST });
        try {
          for (let r = 0; r < 2; r++) {
            const e = net.run(N, qs);
            e.resolveQuerySet(qs, 0, 2 * N, res, 0);
            e.copyBufferToBuffer(res, 0, out, 0, 16 * N);
            device.queue.submit([e.finish()]);
            await out.mapAsync(GPUMapMode.READ);
            const ns = new BigUint64Array(out.getMappedRange().slice(0));
            out.unmap();
            for (let k = 0; k < N; k++)
              if (ns[2 * k] && ns[2 * k + 1] >= ns[2 * k])
                t[k] = Math.min(t[k], Number(ns[2 * k + 1] - ns[2 * k]) / 1e6);
          }
        } finally {
          qs.destroy();
          res.destroy();
          out.destroy();
        }
      } else {
        const done = () => device.queue.onSubmittedWorkDone();
        let wait = Infinity;
        for (let r = 0; r < 4; r++) {
          const t0 = performance.now();
          await done();
          wait = Math.min(wait, performance.now() - t0);
        }
        for (let k = 0; k < N; k++) {
          const t0 = performance.now();
          device.queue.submit([net.run(k + 1, null, k).finish()]);
          await done();
          t[k] = Math.max(0, performance.now() - t0 - wait);
        }
      }
    } catch (e) {
      console.warn("could not time the network's steps:", e.message);
    }
    return t.map((x) => (Number.isFinite(x) ? x : 0.1));
  }

  // ---- latents kept on the GPU, so that a tile's decodes (TAEF2, then FLUX.2) can skip the generator ----
  // Keyed by the page's id for the tile; 128 KB each, at most LAT_KEEP (1,024: 128 MB; 256 on a small device; raised
  // through lab.latKeep), the one unused longest dropped
  // first. A latent stays kept when it is decoded. All are dropped when the generator changes (the model, its precision:
  // dropLatents; a decoder change keeps them; the page also
  // drops them when a tile's inputs change). A view may keep its latents within a budget of its own (latentPool(prefix,
  // max): the ids that start with prefix), so that it cannot push out the maps' (the noise globe's 162 tiles).
  const LAT_BYTES = 32768 * 4,
    LAT_KEEP = SMALL_DEVICE ? 256 : 1024,
    keptLat = new Map(),
    spareLat = [];
  const pools = [{ prefix: null, max: LAT_KEEP, kept: keptLat }]; // the first: every id no other pool's prefix claims
  const poolOf = (id) =>
    pools.find((P) => P.prefix !== null && typeof id === 'string' && id.startsWith(P.prefix)) ||
    pools[0];
  const newLat = () =>
    spareLat.pop() ||
    device.createBuffer({
      size: LAT_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
  // A pass (latentPass: the page makes every tile held again with its latents kept, a decoder change): the tiles come
  // in the same order each time, so plain LRU would evict, at each miss, the latent wanted next, and above the ceiling
  // none would ever be reused. In a pass, the maps' pool evicts the oldest latent already used in it (passOf: the pass
  // each was last kept or reused in), and with none such keeps no new one: the latents still to be reused stay.
  let latPass = 0,
    passOn = false;
  const passOf = new Map();
  function keepLatent(id, enc, net) {
    const P = poolOf(id),
      { kept, max } = P;
    let b = kept.get(id);
    if (b) kept.delete(id);
    else if (kept.size >= max) {
      let k0;
      for (const k of kept.keys())
        if (!passOn || P !== pools[0] || passOf.get(k) === latPass) {
          k0 = k;
          break;
        } // oldest first
      if (k0 === undefined) return; // every latent kept is still to be reused in this pass
      b = kept.get(k0);
      kept.delete(k0);
      passOf.delete(k0);
    } else b = newLat();
    enc.copyBufferToBuffer(net.lat, 0, b, 0, LAT_BYTES);
    kept.set(id, b);
    passOf.set(id, latPass);
  }
  // ---- a network's work on the GPU's queue (sched.js: work), in slices ----
  // From the latent to op upTo: the latent kept under keepId is copied to dst (the network's latent buffer, or a holding
  // buffer) and stays kept, as the newest; if none is, the generator runs from z, c,
  // noise, and its latent is kept under keepId and copied to dst. The ops are cut into slices of about GPUQ.slice ms
  // (each op's time on this GPU, scaled by how the slices' timed passes have compared with it since: a GPU's speed
  // drifts over a session), a submit each, with a fence: pair 0 times the generator's ops, pair 1 the decoder's,
  // and tail(encoder, fence) is called on the last one (the store pass: pair 2). The scheduler submits them as its queue
  // has room, after the work submitted before. -> { gen: whether the generator ran, ms: [generator, decoder, pair 2],
  // each summed over the slices (undefined: not timed), n: the timed passes of each }
  // Whether a latent is kept is looked up when the work's first slice is submitted, and a latent is kept in the slice
  // that finishes the generator: an earlier work may give a kept latent's buffer to another tile, or the page may drop
  // them all (keepIdNow), so one looked up before then could hold another tile's latent by then.
  // When the GPU has done what was submitted so far: what the queue waits on (sched.js: step). Not the fence: on some
  // systems a fence's mapAsync comes back tens of ms late at random while onSubmittedWorkDone does not, and a queue
  // waiting on the fences would leave the GPU idle much of the time.
  const workDone = () => untilLost(device.queue.onSubmittedWorkDone());
  function onQueue(ctx, built, upTo, { z, c, noise, keepId, drops, dst }, tail) {
    const { net, opMs } = built,
      nG = net.nG;
    return new Promise((resolve, reject) => {
      let cuts = null,
        k = 0,
        kb = null,
        gen = false;
      const ms = [0, 0, 0],
        n = [0, 0, 0],
        fences = [];
      const plan = () => {
        // until the first slice goes: what is kept now
        const id = keepIdNow(keepId, drops),
          kept = id != null && poolOf(id).kept;
        kb = (kept && kept.get(id)) || null;
        gen = !kb;
        return planSlices(opMs, gen ? 0 : Math.min(nG, upTo), upTo, GPUQ.slice / built.scale);
      };
      const raw = ([a, b]) => {
        let s = 0;
        for (let i = a; i < b; i++) s += opMs[i];
        return s;
      };
      sched.work(
        {
          peek() {
            if (!k) cuts = plan();
            return k < cuts.length ? raw(cuts[k]) * built.scale : null;
          },
          step() {
            const [a, b] = cuts[k++],
              last = k === cuts.length,
              f = makeFence(),
              e = device.createCommandEncoder();
            if (k === 1) {
              if (kb) {
                const { kept } = poolOf(keepId);
                kept.delete(keepId);
                kept.set(keepId, kb);
                passOf.set(keepId, latPass);
                e.copyBufferToBuffer(kb, 0, dst, 0, LAT_BYTES);
              } else {
                net.setInputs(z, c, noise);
                genRuns++;
              }
            }
            if (a < Math.min(b, nG)) net.encodeOps(e, a, Math.min(b, nG), f.pass(0));
            if (gen && a < nG && b >= nG) {
              // the generator's last op: its latent
              const id = keepIdNow(keepId, drops);
              if (id != null) keepLatent(id, e, net);
              if (dst !== net.lat) e.copyBufferToBuffer(net.lat, 0, dst, 0, LAT_BYTES);
            }
            if (b > Math.max(a, nG)) net.encodeOps(e, Math.max(a, nG), b, f.pass(1));
            if (last && tail) tail(e, f);
            f.end(e);
            device.queue.submit([e.finish()]);
            const est = raw([a, b]),
              ops = [a < nG, b > nG];
            const p = f.done().then((t) => {
              t.forEach((x, i) => {
                if (x !== undefined) {
                  ms[i] += x;
                  n[i]++;
                }
              });
              const got = (ops[0] ? t[0] || 0 : 0) + (ops[1] ? t[1] || 0 : 0); // the scale: from slices over 1 ms, where the timer's 0.1 ms steps matter little
              if (stamps && est > 1 && got > 0) {
                built.sa = 0.95 * built.sa + got;
                built.se = 0.95 * built.se + est;
                built.scale = Math.min(8, Math.max(1 / 8, built.sa / built.se));
              }
            });
            p.catch(() => {});
            fences.push(p); // a lost GPU rejects it before the last slice is there to report it
            if (last)
              Promise.all(fences).then(
                () => resolve({ gen, ms: ms.map((x, i) => (n[i] ? x : undefined)), n }),
                reject,
              );
            return workDone();
          },
          fail: reject,
        },
        ctx,
      );
    });
  }
  // latDrops: the drops so far. A call made before a drop was made for the tile's old inputs, so when its turn comes
  // after the drop it does not keep its latent (keepIdNow), which the tile's next decode would otherwise start from.
  let latDrops = 0;
  const keepIdNow = (keepId, drops) => (drops === latDrops ? keepId : undefined);
  function dropLatents() {
    latDrops++;
    for (const { kept } of pools) {
      for (const b of kept.values()) b.destroy();
      kept.clear();
    }
    passOf.clear();
    for (const b of spareLat) b.destroy();
    spareLat.length = 0;
  } // freed, not kept for reuse

  // ---- switching: one at a time, after the images in flight ----
  const inflight = new Set();
  let gate = null,
    chain = Promise.resolve();
  function reconfigure(fn) {
    const run = chain.then(async () => {
      let open;
      gate = new Promise((r) => {
        open = r;
      });
      sched.hold('switch');
      if (fdec && fdec.paused) fdec.cancel(); // a held full decode would keep the switch waiting
      try {
        while (inflight.size) await Promise.allSettled([...inflight]);
        await fn();
      } finally {
        gate = null;
        open();
        sched.release('switch');
      }
    });
    chain = run.catch(() => {});
    return run;
  }
  async function fetchModel(code) {
    const pre = `imagenet_${code}_`,
      what = `${MODELS[code].label} (${MODELS[code].mb} MB)`;
    // all through browser storage, so a stored model loads with no connection
    const man = await cachedJSON(DATA + pre + 'weights.json');
    const embed = new Float32Array(await cachedBytes(DATA + pre + 'embed.bin'));
    // src(): the weights as they arrive, for one build (fastgan.js uploads them as they come). Not kept in memory: a
    // rebuild (another precision, or this model again after a failed switch) reads them again, from browser storage.
    const src = async function* () {
      yield* cachedChunks(DATA + pre + 'weights.bin', (s) => onStatus(s.replace('the model', what)));
      onStatus('Building the network…');
    };
    return { code, man, src, embed };
  }
  async function useModel(m) {
    model = m;
    onStatus('Building the network…');
    await buildNet();
    onStatus('');
  }
  // The networks (GPU memory) go before the new model arrives, whose weights go to the GPU as they download. If they
  // can't be fetched (offline) or the new network can't be built (say, not enough GPU memory), the old network is built
  // again from browser storage (a download only if it was never stored), and the error goes to the caller.
  const setModel = (code) =>
    reconfigure(async () => {
      if (model && model.code === code) return;
      dropLatents(); // another generator
      const old = model;
      for (const n of nets.values()) n.net.destroy();
      nets.clear();
      loading(code); // crash memory (caps.js); buildNet runs it once (opTimes)
      try {
        await useModel(await fetchModel(code));
        loaded(code);
      } catch (e) {
        loaded(code); // an error, not a crash
        for (const n of nets.values()) n.net.destroy();
        nets.clear();
        model = null;
        onStatus('');
        if (old && old.code !== code)
          await useModel(old).catch(() => {
            model = null;
          });
        throw e;
      }
    });
  const setOptions = (o) =>
    reconfigure(async () => {
      const before = { ...opts };
      Object.assign(opts, o);
      // the generator's precision makes other latents; a decoder change (decoder, half: FP16 TAEF2) keeps them
      if (opts.gHalf !== before.gHalf) dropLatents();
      onStatus(opts.decoder === 'flux2' ? 'Loading the FLUX.2 decoder…' : 'Building the network…');
      try {
        if (opts.decoder === 'flux2') await vae();
        await buildNet();
      } catch (e) {
        // keep running on the settings that worked: buildNet freed their network, so it is built again
        Object.assign(opts, before);
        try {
          await buildNet();
        } catch (e2) {
          console.warn('could not rebuild the previous network:', e2);
        }
        throw e;
      } finally {
        onStatus('');
      }
    });

  // ---- the full FLUX.2 decoder: flux2dec.js on this device, one decode at a time, submitted in slices so that it
  // can be held (fullPause) and carried on (fullResume) or dropped (fullCancel). ----
  let say = () => {};
  let fdecReady = null,
    decChain = Promise.resolve(),
    heldRun = false,
    holdable = false,
    wantHold = false; // holdable: the decode now running may be held or dropped (a refine)
  const fullN = { slices: 0, decodes: 0, cancelled: 0, resumed: 0 };
  let fullStage = ''; // fullStage: what loading the decoder is doing now
  // quiet: no status messages (for refining in the background, see map.html); one load however many ask at once. A load
  // any caller asked for aloud says its steps till it ends, whatever quiet calls come meanwhile.
  function vae(quiet = false) {
    if (!fdecReady) say = () => {}; // a new load: quiet unless a caller asks aloud
    if (!quiet) say = onStatus;
    return (fdecReady ??= fullDecoderAt()
      .then((at) => {
        if (!at) throw new Error('the full FLUX.2 decoder is not available here');
        loading('flux2'); // crash memory (caps.js); cleared once built and timed, or on an error
        return (async () => {
          const man = await cachedJSON(at.base + 'vae_dec.json');
          // its weights as they arrive, uploaded as they come (flux2dec.js)
          const w = (async function* () {
            yield* cachedChunks(
              at.base + 'vae_dec.bin',
              (s) => {
                fullStage = s.startsWith('Downloading') ? 'dloading' : 'loading';
                say(s);
              },
              { what: 'the FLUX.2 decoder (200 MB)' },
            );
            say('Starting the FLUX.2 decoder…');
            fullStage = 'loading';
          })();
          const d = await scoped(
            device,
            'the full FLUX.2 decoder',
            () =>
              createFlux2Decoder(device, man, w, {
                onStage: (s) => {
                  fullStage = s.startsWith('timing') ? 'timing' : 'loading';
                },
              }),
            (x) => x.destroy(),
          );
          d.onSlice = () => {
            fullN.slices++;
          };
          d.fence = makeFence;
          fdec = d; // each slice waits on its fence, which times it
        })();
      })
      .finally(() => {
        fullStage = '';
        loaded('flux2');
      })
      .catch((e) => {
        fdecReady = null;
        throw e;
      }));
  }
  // One decode, in its turn: hooks.head copies the latent into the decoder with its first slice, hooks.tail uses its
  // image in its last slice's submit (flux2dec.js: run). Its slices go on the GPU's queue as the other work does
  // (sched.js: work, with ctx: the job it is for), as the queue has room. -> { dec, store, passes }
  // canHold: a refine, which fullPause / fullCancel may hold or drop; a tile's own decode never is.
  const decode = (ctx, hooks, canHold = false) => {
    if (fdec.busy && fdec.paused) fdec.cancel(); // a held decode gives way to the next one asked for
    const run = decChain.then(() => {
      fullN.decodes++;
      heldRun = false;
      holdable = canHold;
      fdec.queue = (ms, go) =>
        new Promise((yes, no) => {
          let sent = false;
          sched.work(
            {
              peek: () => (sent ? null : ms),
              step() {
                sent = true;
                go();
                yes();
                return workDone();
              },
              fail: no,
            },
            ctx,
          );
        });
      const d = fdec.run(hooks);
      if (canHold && wantHold && !gate) {
        fdec.pause();
        heldRun = true;
      } // wantHold: asked to hold before it began
      return d.then((r) => {
        rates.add('flux2', r.dec, 1, r.passes);
        return r;
      }); // its slices' GPU time, summed
    });
    decChain = run.then(
      () => {
        if (heldRun) fullN.resumed++;
      },
      (e) => {
        if (e.message === 'cancelled') fullN.cancelled++;
      },
    );
    return run;
  };

  let genRuns = 0; // generator passes run (lab.generated, for the tests)
  // keepId: the latent kept for this tile is decoded instead of running the generator again, and stays kept; if none
  // is kept the generator runs and its latent is kept (onQueue).
  // sink (tiles.js): where the image is stored, in the submit that makes it: an image has nowhere else to go, so a
  // call without one throws. Nothing is read back but the fences, and the result is { gen, ms }: whether the generator
  // ran, and each stage's GPU time (gen, dec, store), summed over its slices. ctx: the job it is for (sched.context).
  const NO_SINK = 'no sink: an image is stored on the GPU (tiles.js), never read back';
  // depth: TAEF2 to the end of that stage (32 or 64 px) and its head, or the full decode (256); FLUX.2 is always full.
  // Each depth's GPU time is a stage of the readout of its own ('taef2' for the full decode, 'taef2_64' and so on), the
  // head's pass untimed (under 0.1 ms).
  async function generateOnce(ctx, z, c, noise, decoder = opts.decoder, keepId, sink, depth = 256) {
    if (!sink) throw new Error(NO_SINK);
    const built = nets.get(`${opts.half && hasF16}${opts.gHalf && hasF16}`);
    if (!built) throw new Error('no network for these settings (it failed to build)');
    const { net } = built,
      drops = latDrops;
    let stored = false; // stored: its sink stored the image
    // Each result waits on its fences, whose GPU times feed the readout's stage rates.
    if (decoder !== 'flux2') {
      // the latent, the decoder, and the store pass in the last slice
      const st = depth < 256 ? net.stage(depth) : null;
      const r = await onQueue(
        ctx,
        built,
        st ? st.end : net.ops.length,
        { z, c, noise, keepId, drops, dst: net.lat },
        (e, f) => {
          if (st) st.head(e);
          stored = sink.encode(
            e,
            [st ? { buffer: st.img, w: depth } : { buffer: net.img, w: 256 }],
            f.range(2),
          );
        },
      );
      if (r.gen) rates.add('gen', r.ms[0], 1, r.n[0]);
      rates.add(st ? 'taef2_' + depth : 'taef2', r.ms[1], 1, r.n[1]);
      return {
        gen: r.gen,
        ms: { gen: r.gen ? r.ms[0] : undefined, dec: r.ms[1], store: stored ? r.ms[2] : undefined },
      };
    }
    // FLUX.2 (flux2dec.js), on the GPU from end to end. The latent, kept or new, is copied to a holding buffer; when the
    // decode's turn comes, its first slice copies that into the decoder and its last slice's submit stores the decoder's
    // image through the sink. A decode that is dropped rejects ('cancelled').
    const hold = newLat();
    try {
      const g = await onQueue(ctx, built, net.nG, { z, c, noise, keepId, drops, dst: hold });
      if (g.gen) rates.add('gen', g.ms[0], 1, g.n[0]);
      const r = await decode(
        ctx,
        {
          head: (e) => e.copyBufferToBuffer(hold, 0, fdec.latent, 0, LAT_BYTES),
          tail: (e, f) => {
            stored = sink.encode(e, [{ buffer: fdec.image, w: 256 }], f.range(2));
          },
        },
        opts.decoder !== 'flux2',
      );
      return {
        gen: g.gen,
        ms: { gen: g.gen ? g.ms[0] : undefined, dec: r.dec, store: stored ? r.store : undefined },
      };
    } finally {
      spareLat.push(hold);
    } // queued work runs in order, so it can be reused for later copies
  }
  // keepId: keep the latent on the GPU for this tile's decode. sink: where the preview is stored; its sources are the
  // two colourings, fitted (0) and raw (1). -> { gen, ms }, as generate's.
  async function previewOnce(ctx, z, c, noise, keepId, sink) {
    if (!sink) throw new Error(NO_SINK);
    const built = nets.get(`${opts.half && hasF16}${opts.gHalf && hasF16}`);
    if (!built) throw new Error('no network for these settings (it failed to build)');
    const { net, prevBG } = built;
    let stored = false;
    // the generator only, or the latent kept for keepId (a decoder change keeps them); the Conv step is the fence's
    // decoder pair, in the last slice (with a kept latent, the only slice)
    const r = await onQueue(
      ctx,
      built,
      net.nG,
      { z, c, noise, keepId, drops: latDrops, dst: net.lat },
      (e, f) => {
        // fitted, then raw, a pass each: the fitted colouring is the Conv step, and the fence's decoder pair times it alone
        prevBG.forEach((bg, n) => {
          const stamp = n === 0 && f.pass(1),
            pass = e.beginComputePass(stamp ? { timestampWrites: stamp } : undefined);
          pass.setPipeline(prevPipe);
          pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(16);
          pass.end();
        });
        stored = sink.encode(
          e,
          [
            { buffer: prevRGB, w: 32, off: 0 },
            { buffer: prevRGB, w: 32, off: 3072 },
          ],
          f.range(2),
        );
      },
    );
    if (r.gen) rates.add('gen', r.ms[0], 1, r.n[0]);
    rates.add('conv', r.ms[1]);
    return {
      gen: r.gen,
      ms: { gen: r.gen ? r.ms[0] : undefined, dec: r.ms[1], store: stored ? r.ms[2] : undefined },
    };
  }
  // Each call waits while a switch is under way, and counts as in flight until it finishes (see reconfigure).
  async function track(fn, ...args) {
    while (gate) await gate;
    const p = fn(...args);
    inflight.add(p);
    const done = () => inflight.delete(p);
    p.then(done, done);
    return p;
  }
  // decoder: this one image with another decoder than the current ('flux2' needs loadFull first); keepId: decode the
  // latent kept for this tile, if still kept (else the generator runs, and its latent is kept); sink: where to store
  // the image (tiles.js). -> { gen, ms }, at the fences. The job it is for (sched.context) is taken at the call.
  // depth: see generateOnce; ask depthFor(px) for the one a tile drawn at px needs.
  const generate = (z, c, noise, decoder, keepId, sink, depth) =>
    track(generateOnce, sched.context, z, c, noise, decoder, keepId, sink, depth);
  // -> { gen, ms }: the latent in the fitted colours and raw are the sink's two sources
  const preview = (z, c, noise, keepId, sink) =>
    track(previewOnce, sched.context, z, c, noise, keepId, sink);

  // Class vector for a weighted mix of classes ({ index: weight }), scaled like the main demo's blend (norm sqrt(E)).
  const cbuf = new Float32Array(E);
  function classVec(mix) {
    cbuf.fill(0);
    for (const k in mix) {
      const w = mix[k],
        o = +k * E;
      for (let i = 0; i < E; i++) cbuf[i] += w * model.embed[o + i];
    }
    let s = 0;
    for (let i = 0; i < E; i++) s += cbuf[i] * cbuf[i];
    const f = Math.sqrt(E / s);
    for (let i = 0; i < E; i++) cbuf[i] *= f;
    return cbuf;
  }
  return {
    device,
    hasF16,
    noF16, // why FP16 can't run here ('' if it can)
    notes, // startup files that failed to load, and what the page does without them (sentences)
    gpuName,
    names,
    setModel,
    setOptions,
    generate,
    classVec,
    // the depth a decode for a tile drawn at px px goes to (generate's depth); with FLUX.2, the full decode
    depthFor: (px) => (opts.decoder === 'flux2' ? 256 : decodeDepth(px, DEPTHS)),
    preview: prevFit ? preview : null,
    loadFull: () => vae(true),
    caps,
    sched,
    tiles,
    dropLatents,
    // a pass begins (every tile held made again with its latents kept: keepLatent), or, with false, it is over
    latentPass(on = true) {
      if (on) latPass++;
      passOn = on;
    },
    // the maps' kept latents' ceiling (LAT_KEEP; map.html's Use more GPU memory: 4 x). Lowered, all kept go (dropLatents).
    get latKeep() {
      return pools[0].max;
    },
    set latKeep(n) {
      if (n < pools[0].max) dropLatents();
      pools[0].max = n;
    },
    latentPool(prefix, max) {
      if (!pools.some((P) => P.prefix === prefix)) pools.push({ prefix, max, kept: new Map() });
    },
    get keptIds() {
      return pools.flatMap((P) => [...P.kept.keys()]);
    }, // the ids latents are kept under, each pool's oldest first: for the tests
    // the network's ops as timed when it was built (ms, generator and decoder summed) and the scale its slices' times
    // have given them since: for the tests and the readout's measurements
    get opTimes() {
      const b = nets.get(`${opts.half && hasF16}${opts.gHalf && hasF16}`);
      if (!b) return null;
      const sum = (a, z) => b.opMs.slice(a, z).reduce((x, y) => x + y, 0);
      // perTile: the GPU time of one tile's generator, and of its TAEF2 decode to each depth (a stage and its head, or
      // the full decode), as measured when the network was built and scaled by what its slices have taken since
      const at = (r) => {
        const st = b.net.stage && b.net.stage(r);
        return (st ? sum(b.net.nG, st.end) : sum(b.net.nG)) * b.scale;
      };
      return {
        ops: b.opMs.length,
        nG: b.net.nG,
        gen: sum(0, b.net.nG),
        dec: sum(b.net.nG),
        max: Math.max(...b.opMs),
        scale: b.scale,
        perTile: {
          gen: sum(0, b.net.nG) * b.scale,
          32: at(32),
          64: at(64),
          128: at(128),
          256: sum(b.net.nG) * b.scale,
        },
      };
    },
    get gpuMsTotal() {
      return gpuTotal;
    },
    // the full decode under way: hold it (it keeps its place), carry on, or drop it (its generate() rejects: 'cancelled')
    // (not while a switch of model or options is waiting for the images in flight: a decode held then would keep it waiting)
    fullPause() {
      wantHold = true;
      if (!gate && fdec && fdec.busy && holdable && !fdec.paused) {
        fdec.pause();
        heldRun = true;
      }
    },
    fullResume() {
      wantHold = false;
      if (fdec) fdec.resume();
    },
    fullCancel() {
      if (fdec && fdec.busy && holdable) fdec.cancel();
    },
    // full: the full decoder's counts (fullN), what loading it is doing (stage), wgsl: it is loaded (for the tests),
    // held: its decode is held, and the GPU memory it holds
    get full() {
      return {
        ...fullN,
        stage: fullStage,
        wgsl: !!fdec,
        held: !!fdec && fdec.busy && fdec.paused,
        gpuMB: fdec ? fdec.gpuMB : 0,
      };
    },
    // stamps: this device times its passes on the GPU (for the tests); rates: each stage's items per second of that
    // time (timing.js); generated: generator passes run (for the tests)
    stamps,
    rates,
    get generated() {
      return genRuns;
    },
    get lost() {
      return lost;
    },
    get N() {
      return model ? model.man.noise_total : 0;
    },
    get model() {
      return model && model.code;
    },
    get options() {
      return { ...opts };
    },
  };
}

const NF = []; // one formatter per digit count: toLocaleString with options builds a new one every call
export const fmt = (x, d = 0) =>
  (NF[d] ||= new Intl.NumberFormat('en-US', {
    minimumFractionDigits: d,
    maximumFractionDigits: d,
  })).format(x);
