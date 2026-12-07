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
import { createFastGAN, fastganBatchInfo } from './fastgan.js?v=20261206u';
import { DATA } from './config.js';
import { createCaps, isSmall, loading, loaded, noFit } from './caps.js?v=20261206u';
import { createFlux2Decoder } from './flux2dec.js?v=20261206u';
import { createSched, planSlices, GPUQ } from './sched.js?v=20261206u';
import { createRates, stampsToMs } from './timing.js?v=20261201a';
import { createTiles, decodeDepth } from './tiles.js?v=20261206u';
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
    err = null,
    vp,
    mp;
  try {
    out = await build();
  } catch (e) {
    err = e;
  } finally {
    vp = device.popErrorScope();
    mp = device.popErrorScope();
  }
  const [v, m] = await Promise.all([vp, mp]);
  if (m || v || err) {
    if (out)
      try {
        destroy(out);
      } catch (e) {
        /* half built */
      }
    const outErr = new Error(
      m
        ? `not enough GPU memory for ${label} here`
        : v
          ? `the GPU refused ${label} (${v.message})`
          : err.message,
    );
    if (m || v) outErr.gpu = true;
    throw outErr;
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
    size = 0,
    storedOk = true;
  const stored = async function* (res, k) {
    storedOk = true;
    try {
      for await (const c of chunksOf(res.body)) {
        got += c.byteLength;
        yield c;
      }
    } catch (e) {
      storedOk = false;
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
        if (got && storedOk) {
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
      if (got && storedOk && (!size || got >= size)) {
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
    storeStream = null,
    saving = null;
  if (cache) {
    try {
      for (const k of await cache.keys()) if (k.url.startsWith(url + '?v=')) await cache.delete(k);
      const [mine, store] = body.tee();
      body = mine;
      storeStream = store;
      saving = cache
        .put(key, new Response(store, { headers: { 'content-type': 'application/octet-stream' } }))
        .catch(notSaved);
    } catch (e) {
      notSaved(e);
    }
  }
  let n = 0,
    finished = false;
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
    finished = true;
  } finally {
    if (!finished) {
      // the copy streamed into storage is short or aborted: stop it and do not keep it
      if (storeStream && !storeStream.locked) storeStream.cancel().catch(() => {});
      if (saving && (await saving) !== false) await cache.delete(key).catch(() => {});
    }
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

// Latent preview, no decoder: writes BOTH colourings in a single compute pass over the latent buffer — fitted K x K
// Conv into O[0 .. maxBatch*3072) and raw (centre pixel channels 0-2: 0.5 + x / 2) into O[maxBatch*3072 ..).
// For K <= 5 (preview.json uses K = 5), uses an 8x8 workgroup tiled vec4f shared-memory kernel (<=14 KiB LDS,
// ~44x less global latent traffic & coalesced [tap, ch, rgb] weights), capturing raw channels 0-2 from shared memory.
const previewCode = (K, maxBatch) => {
  const R = K >> 1,
    RAW_OFF = maxBatch * 3072;
  if (K <= 5) {
    const S = 8 + K - 1,
      S2 = S * S,
      K2 = K * K;
    return `
@group(0) @binding(0) var<storage, read> L: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> O: array<f32>;
@group(0) @binding(2) var<storage, read> M: array<f32>;
const RAW_OFF = ${RAW_OFF}u;
var<workgroup> T: array<vec4f, ${S2 * 4}>;
var<workgroup> Ws: array<f32, ${K2 * 48}>;
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let ty0 = (wg.x >> 2u) * 8u; let tx0 = (wg.x & 3u) * 8u;
  let bi = wg.y; let bl = bi * 8192u; let bo = bi * 3072u;
  let nb = ${32 * K2 * 3}u;
  var acc = vec3f(M[nb], M[nb + 1u], M[nb + 2u]);
  var raw = vec3f(0.0);
  for (var c0 = 0u; c0 < 32u; c0 += 16u) {
    let c4 = c0 >> 2u;
    for (var e = li; e < ${S2 * 4}u; e += 64u) {
      let q = e & 3u; let p = e >> 2u;
      let yy = i32(ty0) + i32(p / ${S}u) - ${R}; let xx = i32(tx0) + i32(p % ${S}u) - ${R};
      var v = vec4f(0.0);
      if (yy >= 0 && yy < 32 && xx >= 0 && xx < 32) { v = L[bl + (u32(yy) * 32u + u32(xx)) * 8u + c4 + q]; }
      T[q * ${S2}u + p] = v;
    }
    for (var e = li; e < ${K2 * 48}u; e += 64u) {
      let tap = e / 48u; let rem = e - tap * 48u;
      Ws[e] = M[(tap * 32u + c0) * 3u + rem];
    }
    workgroupBarrier();
    if (c0 == 0u) {
      let rc = T[(l.y + ${R}u) * ${S}u + l.x + ${R}u];
      raw = clamp(rc.xyz * 0.5 + 0.5, vec3f(0.0), vec3f(1.0));
    }
    for (var tap = 0u; tap < ${K2}u; tap++) {
      let tp = (l.y + tap / ${K}u) * ${S}u + l.x + tap % ${K}u;
      let wb = tap * 48u;
      for (var q = 0u; q < 4u; q++) {
        let a = T[q * ${S2}u + tp];
        let w0 = wb + q * 12u;
        acc = fma(vec3f(a.x), vec3f(Ws[w0], Ws[w0 + 1u], Ws[w0 + 2u]), acc);
        acc = fma(vec3f(a.y), vec3f(Ws[w0 + 3u], Ws[w0 + 4u], Ws[w0 + 5u]), acc);
        acc = fma(vec3f(a.z), vec3f(Ws[w0 + 6u], Ws[w0 + 7u], Ws[w0 + 8u]), acc);
        acc = fma(vec3f(a.w), vec3f(Ws[w0 + 9u], Ws[w0 + 10u], Ws[w0 + 11u]), acc);
      }
    }
    workgroupBarrier();
  }
  let op = (ty0 + l.y) * 32u + tx0 + l.x;
  let o = clamp(acc, vec3f(0.0), vec3f(1.0));
  O[bo + 3u * op] = o.x; O[bo + 3u * op + 1u] = o.y; O[bo + 3u * op + 2u] = o.z;
  O[RAW_OFF + bo + 3u * op] = raw.x; O[RAW_OFF + bo + 3u * op + 1u] = raw.y; O[RAW_OFF + bo + 3u * op + 2u] = raw.z;
}`;
  }
  return `
@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read_write> O: array<f32>;
@group(0) @binding(2) var<storage, read> M: array<f32>;
const K = ${K}u; const R = ${R}; const RAW_OFF = ${RAW_OFF}u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let p = g.x; if (p >= 1024u) { return; }
  let bi = g.y; let bl = bi * 32768u; let bo = bi * 3072u;
  let y = i32(p / 32u); let x = i32(p % 32u); let nb = 32u * K * K * 3u;
  var c = vec3f(M[nb], M[nb + 1u], M[nb + 2u]);
  for (var ky = 0u; ky < K; ky++) { for (var kx = 0u; kx < K; kx++) {
    let yy = y + i32(ky) - R; let xx = x + i32(kx) - R;
    if (yy < 0 || yy >= 32 || xx < 0 || xx >= 32) { continue; }
    let q = bl + (u32(yy) * 32u + u32(xx)) * 32u;
    for (var ch = 0u; ch < 32u; ch++) { let w = ((ch * K + ky) * K + kx) * 3u; c += L[q + ch] * vec3f(M[w], M[w + 1u], M[w + 2u]); }
  } }
  let o = clamp(c, vec3f(0.0), vec3f(1.0));
  O[bo + 3u * p] = o.x; O[bo + 3u * p + 1u] = o.y; O[bo + 3u * p + 2u] = o.z;
  let rc = bl + p * 32u;
  let raw = clamp(vec3f(L[rc], L[rc + 1u], L[rc + 2u]) * 0.5 + 0.5, vec3f(0.0), vec3f(1.0));
  O[RAW_OFF + bo + 3u * p] = raw.x; O[RAW_OFF + bo + 3u * p + 1u] = raw.y; O[RAW_OFF + bo + 3u * p + 2u] = raw.z;
}`;
};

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
    const bases = [...new Set(DATA ? [DATA, ''] : [''])];
    let uncertain = false;
    for (const base of bases) {
      try {
        if ((await head(base + 'vae_dec.json')) && (await head(base + 'vae_dec.bin')))
          return { base };
      } catch {
        uncertain = true;
        if (
          (await savedInBrowser(base + 'vae_dec.json')) &&
          (await savedInBrowser(base + 'vae_dec.bin'))
        )
          return { base };
      }
    }
    if (uncertain) fullAt = null;
    return null;
  })());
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
//   lab.setOptions({ half, gHalf, fHalf, decoder, forceBatch })  precision, decoder ('taef2' | 'flux2'), batch override
//   lab.generate(z, c, noise, decoder, keepId, sink, depth) -> { gen, ms }   stored on the GPU by the sink (tiles.js);
//                                              only its fences are read back, with the full FLUX.2 decoder too. Its GPU
//                                              work goes on the scheduler's queue in slices (sched.js: work; onQueue)
//   lab.generateBatch(items, noise, depth) / lab.previewBatch(items, noise)  batched TAEF2 / preview execution
//   lab.preview(z, c, noise, keepId, sink)     the latent alone, in two colourings (null without preview.json)
//   lab.depthFor(px), lab.runtimeBatchCap(...) decode depth & adaptive runtime batch size selector
//   lab.loadFull()                             loads the full FLUX.2 decoder, quietly
//   lab.latentPool(prefix, max), lab.latKeep, lab.latBytes, lab.hasLatent, lab.dropLatent  kept-latent cache management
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
  const q = new URLSearchParams(location.search);
  const stamps = adapter.features.has('timestamp-query') && !q.has('nots');
  const device = await adapter.requestDevice({
    requiredFeatures: [...(hasF16 ? ['shader-f16'] : []), ...(stamps ? ['timestamp-query'] : [])],
  });
  // What this machine can run (caps.js). The link option capmb=<MiB> has the views' builds count on that much GPU
  // memory and no more, to try a smaller machine here.
  const capmb = +q.get('capmb');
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
  const sched = createSched({
    MOVE_MS: SMALL_DEVICE ? 240 : 160,
    smoothMove: !SMALL_DEVICE && !caps.software,
  });
  for (const ev of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'wheel', 'keydown'])
    addEventListener(ev, () => sched.touch(), { passive: true, capture: true });
  const seen = () => {
    sched[document.hidden ? 'hold' : 'release']('hidden');
    if (fdec) {
      if (document.hidden) fdec.pause();
      else if (!wantHold || !holdable) fdec.resume();
    }
  };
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
        release() {},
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
    let released = false;
    const free = () => {
      if (released) return;
      released = true;
      if (fenceFree.length < 32) fenceFree.push(f);
      else {
        f.querySet.destroy();
        f.resolve.destroy();
        f.map.destroy();
      }
    };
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
      release: free,
      done: () =>
        untilLost(
          f.map.mapAsync(GPUMapMode.READ).then(() => {
            const ns = new BigUint64Array(f.map.getMappedRange().slice(0));
            f.map.unmap();
            free();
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
  const PREV_BYTES = 1024 * 3 * 4, // one colouring: 32 x 32 px of FP32 RGB
    PREV_MAX_BATCH = 32; // holds up to 32 fitted previews, then 32 raw previews (768 KiB total; 32*PREV_BYTES is 256-byte aligned)
  let prevPipe = null,
    prevRGB = null,
    prevW = null;
  if (prevFit) {
    prevPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: previewCode(PK, PREV_MAX_BATCH) }),
        entryPoint: 'main',
      },
    });
    prevRGB = device.createBuffer({
      size: 2 * PREV_MAX_BATCH * PREV_BYTES,
      usage: GPUBufferUsage.STORAGE,
    }); // fitted[0..31], then raw[0..31]
    const fitW = new Float32Array(PN);
    if (PK <= 5) {
      for (let ky = 0; ky < PK; ky++)
        for (let kx = 0; kx < PK; kx++) {
          const tap = ky * PK + kx;
          for (let ch = 0; ch < 32; ch++) {
            const src = prevFit.w[(ch * PK + ky) * PK + kx],
              dst = (tap * 32 + ch) * 3;
            fitW[dst] = src[0];
            fitW[dst + 1] = src[1];
            fitW[dst + 2] = src[2];
          }
        }
      fitW.set(prevFit.b, 32 * PK * PK * 3);
    } else {
      fitW.set(prevFit.w.flat(), 0);
      fitW.set(prevFit.b, 32 * PK * PK * 3);
    }
    prevW = device.createBuffer({
      size: PN * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(prevW, 0, fitW);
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
  const nets = new Map(); // `${half}${gHalf}:${forceBatch ?? 'auto'}` -> { net, prevBG, opMs, tileMs, fastGPU, tuned, scale, sa, se, bOpMs, bCalG, bCalD, bSrcG, bSrcD, storeMs, pvTailMs, probe }
  const opts = {
    half: hasF16,
    gHalf: hasF16,
    fHalf: false, // FP16 FLUX.2 decoder: available where hasF16, off by default
    decoder: 'taef2',
    maxBatch: 1,
    maxMidBatch: 1,
    maxFullBatch: 1,
    forceBatch: null, // null: fully automatic per device; 1|2|4|8|16|32: URL override (?batch=)
  };
  // Ordered candidate [maxBatch, maxMidBatch, maxFullBatch, headroomMiB] tiers for this machine, model and precision.
  // Three-tier depth-split sizing (32 x 64² <= 16 x 128² = 4 x 256² = 32 MB FP16) lets high-end GPUs scale smoothly
  // to 16 or 32 on generator and <=64 px decodes while keeping total GPU memory utilization strictly safe via headroom
  // checks (high tiers require 256-1024 MiB spare free VRAM after allocation, and small devices stay capped <=24 MiB).
  const TIERS_1 = [[1, 1, 1, 0]],
    TIERS_2 = [[2, 2, 1, 0], ...TIERS_1],
    TIERS_4 = [[4, 4, 1, 0], ...TIERS_2];
  function autoBatchPlan(half, gHalf, force) {
    if (caps.software) return { plan: TIERS_1, info: null };
    const info = model ? fastganBatchInfo(device, model.man, { half, gHalf }) : null;
    const fp16All = half && gHalf;
    let raw;
    if (force != null) {
      const f = force >= 2 ? 1 << (31 - Math.clz32(Math.min(32, force))) : 1;
      if (f <= 1) raw = TIERS_1;
      else if (SMALL_DEVICE) raw = fp16All ? [[Math.min(f, 4), Math.min(f, 4), 1, 0], ...TIERS_2] : TIERS_1;
      else
        raw = fp16All
          ? [
              [32, 16, 4],
              [16, 16, 4],
              [8, 8, 4],
              [4, 4, 2],
              [4, 4, 1],
              [2, 2, 1],
              [1, 1, 1],
            ].map(([b, bm, bf]) => [Math.min(f, b), Math.min(f, bm), Math.min(f, bf), 0])
          : [[Math.min(f, 4), Math.min(f, 4), 1, 0], ...TIERS_2];
    } else if (SMALL_DEVICE) {
      const memOK = !navigator.deviceMemory || navigator.deviceMemory > 2;
      raw = !fp16All || !stamps
        ? TIERS_1
        : memOK && (!info || info.extraMiB(4, 4, 1) <= 24)
          ? TIERS_4
          : TIERS_2;
    } else if (!stamps) {
      raw = fp16All ? TIERS_4 : TIERS_2;
    } else {
      raw = fp16All
        ? [
            [32, 16, 4, 1024],
            [16, 16, 4, 512],
            [16, 8, 4, 512],
            [8, 8, 4, 256],
            [4, 4, 2, 0],
            ...TIERS_4,
          ]
        : [[4, 4, 1, 128], ...TIERS_2];
    }
    const prevCap = caps.capped('batch');
    const seen = new Set(),
      plan = [];
    for (const [b, bm0, bf0, hr] of raw) {
      if (prevCap && b > prevCap.value) continue;
      const bm = Math.min(bm0, b),
        bf = Math.min(bf0, bm),
        k = `${b}x${bm}x${bf}`;
      if (b > 1 && noFit(`batch${k}`)) continue;
      if (info && !info.fitsLimits(b, bm, bf)) continue;
      if (info && caps.budgetMB != null && b > 1 && info.extraMiB(b, bm, bf) > caps.budgetMB * 0.35)
        continue;
      if (!seen.has(k)) {
        seen.add(k);
        plan.push([b, bm, bf, hr]);
      }
    }
    if (!seen.has('1x1x1')) plan.push([1, 1, 1, 0]);
    return { plan, info };
  }
  const netKey = () => `${opts.half && hasF16}${opts.gHalf && hasF16}:${opts.forceBatch ?? 'auto'}`;
  async function clearNets() {
    const oldTuned = [];
    for (const n of nets.values()) {
      oldTuned.push(n.net.tuned);
      n.net.destroy();
    }
    nets.clear();
    if (oldTuned.length) await Promise.allSettled(oldTuned);
  }
  async function buildNet(trackBatchCrash = false, modelCrashKey = null) {
    const key = netKey();
    if (nets.has(key)) {
      const existing = nets.get(key);
      opts.maxBatch = existing.net.maxBatch;
      opts.maxMidBatch = existing.net.maxMidBatch;
      opts.maxFullBatch = existing.net.maxFullBatch;
      sched.setFastMove(existing.fastGPU);
      return;
    }
    await clearNets(); // one network at a time: each holds its own copy of the weights
    const half = opts.half && hasF16,
      gHalf = opts.gHalf && hasF16;
    const { plan, info } = autoBatchPlan(half, gHalf, opts.forceBatch);
    let builtNet = null,
      lastErr = null,
      activeCrashKey = null;
    for (const [b, bm, bf, hr] of plan) {
      if (b > 1 && !SMALL_DEVICE && info && caps.budgetMB == null) {
        const need = info.extraMiB(b, bm, bf) + hr;
        if (need > 0 && !(await caps.room(need))) continue;
      }
      const crashKey = trackBatchCrash && b > 1 ? `batch${b}x${bm}x${bf}` : null;
      if (crashKey) loading(crashKey);
      else if (modelCrashKey) loading(modelCrashKey);
      try {
        builtNet = await scoped(
          device,
          MODELS[model.code].label + (b > 1 ? ` (batch ${b}/${bm}/${bf})` : ''),
          () =>
            createFastGAN(device, model.man, model.src(), {
              half,
              gHalf,
              heads: stageHeads,
              maxBatch: b,
              maxMidBatch: bm,
              maxFullBatch: bf,
            }),
          (n) => n.destroy(),
        );
        activeCrashKey = crashKey;
        break;
      } catch (e) {
        if (crashKey) {
          loaded(crashKey);
          if (modelCrashKey) loading(modelCrashKey);
        }
        lastErr = e;
        if (b > 1 && e && e.gpu) {
          caps.cap('batch', Math.max(1, b >> 1), `batch ${b}/${bm}/${bf} did not fit in GPU memory`);
          continue;
        }
        throw e;
      }
    }
    if (!builtNet) throw lastErr || new Error('could not build network');
    opts.maxBatch = builtNet.maxBatch;
    opts.maxMidBatch = builtNet.maxMidBatch;
    opts.maxFullBatch = builtNet.maxFullBatch;
    const prevBG =
      prevPipe &&
      device.createBindGroup({
        layout: prevPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: builtNet.lat } },
          { binding: 1, resource: { buffer: prevRGB } },
          { binding: 2, resource: { buffer: prevW } },
        ],
      });
    let opMs;
    try {
      opMs = await opTimes(builtNet);
    } finally {
      if (activeCrashKey) {
        loaded(activeCrashKey);
        if (modelCrashKey) loading(modelCrashKey);
      }
    }
    const tileMs = opMs.reduce((a, x) => a + x, 0);
    const entry = {
      net: builtNet,
      prevBG,
      opMs,
      tileMs,
      fastGPU: !SMALL_DEVICE && !caps.software && tileMs > 0 && tileMs < 12,
      tuned: false,
      scale: 1,
      sa: 0,
      se: 0,
      bOpMs: {},
      bCalG: {},
      bCalD: {},
      bSrcG: {},
      bSrcD: {},
      storeMs: {},
      pvTailMs: {},
      probe: {},
    };
    builtNet.tuned.finally(() => {
      entry.tuned = true;
      // Drop pre-tuning batch op estimates so tuned gconv kernels calibrate cleanly on their first run
      entry.bOpMs = {};
      entry.bCalG = {};
      entry.bCalD = {};
      entry.bSrcG = {};
      entry.bSrcD = {};
    });
    nets.set(key, entry);
    sched.setFastMove(entry.fastGPU);
  }
  // Each op's GPU time on this GPU, for cutting a network's work into slices (sched.js: planSlices): with GPU
  // timestamps, per-op passes normalized against fused stage totals (generator + decoder); without timestamps,
  // whole-stage wall times distributed by architectural op weight. Only while nothing else uses the network.
  async function opTimes(net) {
    const N = net.ops.length,
      t = new Float64Array(N).fill(Infinity);
    try {
      if (stamps) {
        const qs = device.createQuerySet({ type: 'timestamp', count: Math.max(4, 2 * N) }),
          B = GPUBufferUsage;
        const res = device.createBuffer({ size: Math.max(32, 16 * N), usage: B.QUERY_RESOLVE | B.COPY_SRC }),
          out = device.createBuffer({ size: Math.max(32, 16 * N), usage: B.MAP_READ | B.COPY_DST });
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
                t[k] = Math.min(t[k], Math.max(0.005, Number(ns[2 * k + 1] - ns[2 * k]) / 1e6));
          }
          // Per-op passes include ~0.02-0.05 ms of pass-boundary overhead each, inflating 92-op sums by 30-70% on fast
          // GPUs and causing planSlices/opLim to over-slice and under-batch. Time fused generator and decoder passes
          // (min of 2 runs) and scale each stage's per-op weights to match true single-pass GPU cost on this device.
          const nG = net.nG;
          let genTot = Infinity,
            decTot = Infinity;
          for (let r = 0; r < 2; r++) {
            const e = device.createCommandEncoder();
            if (nG > 0)
              net.encodeOps(e, 0, nG, { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 });
            if (N > nG)
              net.encodeOps(e, nG, N, { querySet: qs, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 });
            e.resolveQuerySet(qs, 0, 4, res, 0);
            e.copyBufferToBuffer(res, 0, out, 0, 32);
            device.queue.submit([e.finish()]);
            await out.mapAsync(GPUMapMode.READ, 0, 32);
            const ns = new BigUint64Array(out.getMappedRange(0, 32).slice(0));
            out.unmap();
            if (nG > 0 && ns[0] && ns[1] > ns[0]) genTot = Math.min(genTot, Number(ns[1] - ns[0]) / 1e6);
            if (N > nG && ns[2] && ns[3] > ns[2]) decTot = Math.min(decTot, Number(ns[3] - ns[2]) / 1e6);
          }
          const normRange = (from, to, tot) => {
            if (!(to > from && Number.isFinite(tot) && tot > 0.05)) return;
            let sum = 0;
            for (let k = from; k < to; k++) sum += Number.isFinite(t[k]) ? t[k] : 0.1;
            if (sum > tot * 1.02) {
              const s = Math.max(0.35, tot / sum);
              for (let k = from; k < to; k++) if (Number.isFinite(t[k])) t[k] *= s;
            }
          };
          normRange(0, nG, genTot);
          normRange(nG, N, decTot);
        } finally {
          qs.destroy();
          res.destroy();
          out.destroy();
        }
      } else {
        // Without GPU timestamps (Safari, Firefox, older drivers): time the whole generator and whole decoder
        // (min of 3 runs minus empty-wait overhead) instead of 90 individual submits whose 0.5-1.5 ms IPC jitter
        // would inflate tileMs by 15x and starve moving throughput. Distribute each stage total across its ops
        // by relative architectural weight so planSlices cuts accurate slices on fast desktops and slow phones alike.
        const done = () => device.queue.onSubmittedWorkDone();
        let wait = Infinity;
        for (let r = 0; r < 4; r++) {
          const t0 = performance.now();
          await done();
          wait = Math.min(wait, performance.now() - t0);
        }
        const timeRange = async (from, to) => {
          if (to <= from) return 0;
          let best = Infinity;
          for (let r = 0; r < 3; r++) {
            const t0 = performance.now();
            device.queue.submit([net.run(to, null, from).finish()]);
            await done();
            const d = performance.now() - t0 - wait;
            if (d > 0.05) best = Math.min(best, d);
          }
          return Number.isFinite(best) ? best : Math.max(0.5, (to - from) * 0.08);
        };
        const nG = net.nG;
        const genMs = await timeRange(0, nG);
        const decMs = await timeRange(nG, N);
        const weightOf = (k) => {
          const kind = net.ops[k].kind || '';
          if (kind.startsWith('G 1x1')) return 4;
          if (kind.startsWith('G grouped')) return 2;
          if (kind.startsWith('G ')) return 0.5;
          if (kind.includes('256')) return 16;
          if (kind.includes('128')) return 4;
          if (kind.includes('64')) return 1.2;
          if (kind.includes('32')) return 0.4;
          return 0.25;
        };
        const fillRange = (from, to, total) => {
          if (to <= from) return;
          let wSum = 0;
          for (let k = from; k < to; k++) wSum += weightOf(k);
          const scale = total / (wSum || 1);
          for (let k = from; k < to; k++) t[k] = weightOf(k) * scale;
        };
        fillRange(0, nG, genMs);
        fillRange(nG, N, decMs);
      }
    } catch (e) {
      console.warn("could not time the network's steps:", e.message);
    }
    return t.map((x) => (Number.isFinite(x) ? Math.max(0.005, x) : 0.1));
  }

  // ---- latents kept on the GPU, so that a tile's decodes (TAEF2, then FLUX.2) can skip the generator ----
  // Keyed by the page's id for the tile; 64 KB (FP16 generator) or 128 KB (FP32 generator) each, at most LAT_KEEP
  // (1,024 on desktop; 256 on a small device; raised through lab.latKeep), the one unused longest dropped first.
  // A latent stays kept when it is decoded. All are dropped when the generator changes (the model, its precision:
  // dropLatents; a decoder change keeps them; the page also drops them when a tile's inputs change). A view may keep
  // its latents within a budget of its own (latentPool(prefix, max): the ids that start with prefix), so that it cannot
  // push out the maps' (the noise globe's 162 tiles).
  const LAT_BYTES = 32768 * 4,
    LAT16_BYTES = 32768 * 2,
    LAT_KEEP = SMALL_DEVICE ? 256 : 1024,
    keptLat = new Map(),
    spareLat = [],
    spareLat16 = [];
  const pools = [{ prefix: null, max: LAT_KEEP, kept: keptLat, drops: 0 }]; // the first: every id no other pool's prefix claims
  const poolOf = (id) =>
    pools.find((P) => P.prefix !== null && typeof id === 'string' && id.startsWith(P.prefix)) ||
    pools[0];
  const newLat = (is16 = false) =>
    (is16 ? spareLat16 : spareLat).pop() ||
    device.createBuffer({
      size: is16 ? LAT16_BYTES : LAT_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
  // A pass (latentPass: the page makes every tile held again with its latents kept, a decoder change): the tiles come
  // in the same order each time, so plain LRU would evict, at each miss, the latent wanted next, and above the ceiling
  // none would ever be reused. In a pass, the maps' pool evicts the oldest latent already used in it (passOf: the pass
  // each was last kept or reused in), and with none such keeps no new one: the latents still to be reused stay.
  let latPass = 0,
    passOn = false,
    passMisses = 0,
    passUsed = 0;
  const passOf = new Map();
  function markLatentUsed(id, P) {
    if (P === pools[0] && passOn) {
      if (passOf.get(id) !== latPass) passUsed++;
      passMisses = 0;
    }
    passOf.set(id, latPass);
  }
  function keepLatent(id, enc, net, bi = 0) {
    const P = poolOf(id),
      { kept, max } = P,
      is16 = !!net.lat16,
      wantBytes = is16 ? LAT16_BYTES : LAT_BYTES;
    let b = kept.get(id);
    if (b) {
      kept.delete(id);
    } else if (kept.size >= max) {
      let k0;
      if (passOn && P === pools[0]) {
        if (passUsed > 0) {
          for (const k of kept.keys())
            if (passOf.get(k) === latPass) {
              k0 = k;
              passUsed--;
              break;
            }
        }
        if (k0 === undefined) {
          // If the user panned away or zoomed far out after a decoder switch, stop pinning stale off-screen latents
          if (++passMisses < max) return;
          passOn = false;
          passMisses = 0;
          passUsed = 0;
          k0 = kept.keys().next().value;
        }
      } else {
        k0 = kept.keys().next().value;
      }
      if (k0 === undefined) return;
      b = kept.get(k0);
      kept.delete(k0);
      passOf.delete(k0);
    } else b = newLat(is16);
    if (b.size !== wantBytes) {
      b.destroy();
      b = newLat(is16);
    }
    enc.copyBufferToBuffer(is16 ? net.lat16 : net.lat, bi * wantBytes, b, 0, wantBytes);
    kept.set(id, b);
    if (P === pools[0] && passOn) {
      if (passOf.get(id) !== latPass) passUsed++;
    }
    passOf.set(id, latPass);
  }
  function dropLatent(id) {
    const P = poolOf(id),
      b = P.kept.get(id);
    if (!b) return false;
    P.kept.delete(id);
    if (P === pools[0] && passOn && passOf.get(id) === latPass && passUsed > 0) passUsed--;
    passOf.delete(id);
    const pool = b.size === LAT16_BYTES ? spareLat16 : spareLat;
    if (pool.length < 32) pool.push(b);
    else b.destroy();
    return true;
  }
  const hasLatent = (id) => id != null && poolOf(id).kept.has(id);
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
  // Per-stage median ms/tile GPU throughput tracker (complete-stage ms[0]/B for 'gen' and ms[1]/B for
  // 'dec32'..'dec256', immune to slice-boundary splits and opTimes pass-overhead differences). Ignores samples
  // while gconvTune is still running on the GPU so background tuning never poisons the settled batch size.
  function recordProbe(built, stKey, B, totalMs) {
    if (!stamps || !built.tuned || !stKey || B < 1 || (B & (B - 1)) !== 0) return;
    if (!(totalMs >= 0) || (sched.state === 'moving' && sched.stats.level < 0.7)) return;
    const st = (built.probe[stKey] ??= {});
    const p = (st[B] ??= { vals: [], fast: 0, n: 0 });
    p.n++;
    if (totalMs <= 0.4) p.fast++;
    if (totalMs > 0) {
      p.vals.push(totalMs / B);
      if (p.vals.length > 7) p.vals.shift();
    }
  }
  const workDone = () => untilLost(device.queue.onSubmittedWorkDone());
  // Display-rate- and device-adaptive GPU slice target: keeps high-refresh (120/144 Hz), laptop iGPU, and mobile frames
  // smooth while avoiding excessive pass splitting on healthy fast GPUs, tightening on 60 Hz too when level < 0.7.
  const sliceTarget = (st, built = null) => {
    const iv = sched.stats.interval || 1000 / 60;
    if (SMALL_DEVICE) return st === 'moving' ? 2.2 : st === 'touched' ? 3.2 : GPUQ.slice;
    if (built && !built.fastGPU) {
      if (st === 'moving') return sched.stats.level < 0.7 ? 1.8 : 2.5;
      if (st === 'touched') return 3.0;
      return 4.0;
    }
    if (st === 'moving') {
      if (sched.stats.level < 0.7) return Math.min(3.0, Math.max(1.8, 0.24 * iv));
      return Math.min(GPUQ.slice, Math.max(1.8, 0.44 * iv));
    }
    if (st === 'touched') return Math.min(GPUQ.slice, Math.max(3.2, 0.65 * iv));
    return GPUQ.slice;
  };
  const fluxSliceTarget = (st) => {
    const iv = sched.stats.interval || 1000 / 60;
    if (SMALL_DEVICE) return 2.5;
    if (st === 'moving') {
      const frac = sched.stats.level < 0.7 ? 0.32 : 0.4;
      return Math.min(3.2, Math.max(1.8, frac * iv));
    }
    if (st === 'touched') return Math.min(4.2, Math.max(2.5, 0.58 * iv));
    return Math.min(6.0, Math.max(4.5, 0.8 * iv));
  };
  const tailEst = (built, B, isPreview) =>
    isPreview
      ? (built.pvTailMs[B] ?? Math.min(4.0, 0.12 * B))
      : (built.storeMs[B] ?? Math.min(3.5, 0.08 * B));
  // If the tail (Conv + 4-tier store, or decode store) pushes the final slice over budget, split the last slice cleanly
  // so moving frames never wait behind an oversized final submit.
  function balanceTailSlice(cuts, bMs, target, tailMs) {
    if (!cuts.length || !(tailMs > 0.2)) return cuts;
    const [a, b] = cuts[cuts.length - 1];
    if (b - a <= 1) return cuts;
    let sum = 0;
    for (let i = a; i < b; i++) sum += bMs[i];
    if (sum + tailMs <= target * 1.2) return cuts;
    let keep = 0,
      mid = b;
    while (mid > a + 1 && keep + bMs[mid - 1] + tailMs <= target) {
      mid--;
      keep += bMs[mid];
    }
    if (mid === b) mid = b - 1;
    return [...cuts.slice(0, -1), [a, mid], [mid, b]];
  }
  function refineOpRange(built, B, bMs, lo, hi, got, isGen) {
    if (built.bOpMs[B] !== bMs || !(hi > lo && got > 0.08)) return;
    let pred = 0;
    for (let i = lo; i < hi; i++) pred += bMs[i];
    if (!(pred > 0.02)) return;
    const { opMs } = built,
      ratio = Math.min(3.0, Math.max(0.22, got / pred)),
      alpha = ratio < 0.72 || ratio > 1.38 ? 0.65 : 0.28,
      fac = 1 - alpha + alpha * ratio;
    for (let i = lo; i < hi; i++)
      bMs[i] = Math.min(Math.max(4 * B * opMs[i], 8), Math.max(0.04 * opMs[i], bMs[i] * fac));
    (isGen ? built.bCalG : built.bCalD)[B] = true;
  }
  // Per-op GPU time estimate at batch size B >= 1: B=1 starts from opMs and refines gen/dec ranges independently;
  // uncalibrated B > 1 stages dynamically re-seed from the nearest already-calibrated B > 1 whenever one becomes
  // available (so early opLim probes never freeze a cold prior, and tail/new batches avoid cold over-slicing).
  function batchOpMs(built, B) {
    const { opMs, net } = built,
      nG = net.nG,
      N = opMs.length;
    let arr = built.bOpMs[B];
    const fresh = !arr;
    if (fresh) {
      arr = new Float64Array(N);
      built.bOpMs[B] = arr;
    }
    const seedRange = (lo, hi, cal, src, isGen) => {
      if (hi <= lo || cal[B]) return;
      let refB = 0,
        refDist = Infinity;
      if (B > 1) {
        for (const k in cal) {
          const kb = +k;
          if (kb > 1 && cal[kb] && built.bOpMs[kb] && Math.abs(kb - B) < refDist) {
            refDist = Math.abs(kb - B);
            refB = kb;
          }
        }
      }
      if (!fresh && src[B] === refB) return;
      src[B] = refB;
      if (refB > 1) {
        const ref = built.bOpMs[refB],
          fac = 0.15 + 0.85 * (B / refB);
        for (let i = lo; i < hi; i++) arr[i] = Math.max(0.005, ref[i] * fac);
      } else {
        const s0 = B === 1 ? 1 : built.scale;
        for (let i = lo; i < hi; i++) {
          const mult =
            B === 1
              ? 1
              : isGen
                ? opMs[i] < 0.06
                  ? 1 + 0.35 * (B - 1)
                  : 1 + 0.65 * (B - 1)
                : 1 + 0.72 * (B - 1);
          arr[i] = opMs[i] * s0 * mult;
        }
      }
    };
    seedRange(0, nG, built.bCalG, built.bSrcG, true);
    seedRange(nG, N, built.bCalD, built.bSrcD, false);
    return arr;
  }
  // Runs B tiles (1 <= B <= net.maxBatch) together through the network in slices.
  // All-kept batches skip the generator and copy each tile's kept latent into targetLat (net.lat or FLUX.2 hold, or
  // net.lat16 + expandLatent); otherwise the generator runs once for all B tiles and keeps each live tile's latent.
  // Aborts if every item goes stale. decStage ('dec32'..'dec256') feeds per-stage GPU throughput gain tracking.
  function onQueue(ctx, built, upTo, items, noise, tail, decStage = null, stageOp = null, dst = null) {
    const { net, opMs } = built,
      nG = net.nG,
      B = items.length,
      targetLat = dst || net.lat,
      bMs = batchOpMs(built, B),
      isPreview = !!tail && upTo <= nG;
    const sum = (arr, a, b) => {
      let s = 0;
      for (let i = a; i < b; i++) s += arr[i];
      return s;
    };
    return new Promise((resolve, reject) => {
      let cuts = null,
        k = 0,
        kbs = null,
        gen = false,
        aborted = false,
        plannedMoving = false,
        gSlices = 0,
        dSlices = 0;
      const ms = [0, 0, 0],
        n = [0, 0, 0],
        fences = [];
      const allDead = () => items.every((it) => it.live && !it.live());
      const plan = (target) => {
        // until the first slice goes: what is kept now
        kbs = items.map((it) => {
          const id = keepIdNow(it.keepId, it.drops),
            kept = id != null && poolOf(id).kept,
            got = (kept && kept.get(id)) || null;
          return got && (got.size === LAT_BYTES || (got.size === LAT16_BYTES && net.lat16)) ? got : null;
        });
        const allFound = kbs.every(Boolean),
          all16 = allFound && !!net.lat16 && kbs.every((kb) => kb.size === LAT16_BYTES),
          all32 = allFound && kbs.every((kb) => kb.size === LAT_BYTES);
        gen = !(all16 || all32);
        return planSlices(bMs, gen ? 0 : Math.min(nG, upTo), upTo, target);
      };
      sched.work(
        {
          peek() {
            if (allDead()) {
              if (!aborted) {
                aborted = true;
                Promise.all(fences).then(
                  () => resolve({ gen: false, ms: [undefined, undefined, undefined], n: [0, 0, 0] }),
                  reject,
                );
              }
              return null;
            }
            const st = sched.state,
              tMs = tail ? tailEst(built, B, isPreview) : 0;
            if (!k) {
              plannedMoving = st === 'moving';
              const tgt = sliceTarget(st, built);
              cuts = balanceTailSlice(plan(tgt), bMs, tgt, tMs);
            } else if (k < cuts.length && !plannedMoving && st === 'moving') {
              plannedMoving = true;
              const tgt = sliceTarget('moving', built);
              const rest = balanceTailSlice(planSlices(bMs, cuts[k][0], upTo, tgt), bMs, tgt, tMs);
              cuts = [...cuts.slice(0, k), ...rest];
            }
            if (k >= cuts.length) return null;
            return sum(bMs, cuts[k][0], cuts[k][1]) + (k === cuts.length - 1 ? tMs : 0);
          },
          step() {
            const [a, b] = cuts[k++],
              last = k === cuts.length,
              f = makeFence(),
              e = device.createCommandEncoder();
            const gEnd = Math.min(b, nG),
              dStart = Math.max(a, nG),
              headHere = last && stageOp;
            try {
              if (k === 1) {
                sched.noteBatch(B);
                if (!gen) {
                  const all16 = !!net.lat16 && kbs[0].size === LAT16_BYTES;
                  for (let bi = 0; bi < B; bi++) {
                    const id = items[bi].keepId,
                      kb = kbs[bi],
                      P = poolOf(id),
                      { kept } = P;
                    kept.delete(id);
                    kept.set(id, kb);
                    markLatentUsed(id, P);
                    if (all16) e.copyBufferToBuffer(kb, 0, net.lat16, bi * LAT16_BYTES, LAT16_BYTES);
                    else e.copyBufferToBuffer(kb, 0, B === 1 ? targetLat : net.lat, bi * LAT_BYTES, LAT_BYTES);
                  }
                  if (all16) {
                    net.expandLatent(e, B);
                    if (B === 1 && targetLat !== net.lat) e.copyBufferToBuffer(net.lat, 0, targetLat, 0, LAT_BYTES);
                  }
                } else {
                  if (B === 1) {
                    const it = items[0],
                      inp = it.inputs ? it.inputs() : it;
                    net.setInputs(inp.z, inp.c, noise);
                  } else {
                    const zs = new Array(B),
                      cs = new Array(B);
                    for (let bi = 0; bi < B; bi++) {
                      const it = items[bi],
                        inp = it.inputs ? it.inputs() : it;
                      zs[bi] = inp.z;
                      cs[bi] = inp.c;
                    }
                    net.setInputsBatch(zs, cs, noise);
                  }
                  genRuns += B;
                }
              }
              if (a < gEnd) {
                gSlices++;
                net.encodeOps(e, a, gEnd, f.pass(0), B);
              }
              if (gen && a < nG && b >= nG) {
                // the generator's last op: its latent
                for (let bi = 0; bi < B; bi++) {
                  const it = items[bi];
                  if (B > 1 && it.live && !it.live()) continue;
                  const id = keepIdNow(it.keepId, it.drops);
                  if (id != null) keepLatent(id, e, net, bi);
                }
                if (B === 1 && targetLat !== net.lat) e.copyBufferToBuffer(net.lat, 0, targetLat, 0, LAT_BYTES);
              }
              if (b > dStart) {
                dSlices++;
                net.encodeOps(e, dStart, b, f.pass(1), B, headHere || null);
              } else if (headHere) {
                dSlices++;
                net.encodeOps(e, b, b, f.pass(1), B, headHere);
              }
              if (last && tail) tail(e, f);
              f.end(e);
              device.queue.submit([e.finish()]);
            } catch (err) {
              f.release();
              throw err;
            }
            const p = f.done().then((t) => {
              t.forEach((x, i) => {
                if (x !== undefined) {
                  ms[i] += x;
                  n[i]++;
                }
              });
              if (stamps) {
                const est = sum(opMs, a, b),
                  got = ((a < gEnd && t[0] > 0 ? t[0] : 0) + (b > dStart && t[1] > 0 ? t[1] : 0)) / B;
                if (est > (B > 1 ? 0.5 : 1) && got > 0) {
                  built.sa = 0.95 * built.sa + got;
                  built.se = 0.95 * built.se + est;
                  built.scale = Math.min(8, Math.max(B > 1 ? 0.25 : 1 / 8, built.sa / built.se));
                }
                if (a < gEnd && t[0] !== undefined) refineOpRange(built, B, bMs, a, gEnd, t[0], true);
                if (b > dStart && t[1] !== undefined) refineOpRange(built, B, bMs, dStart, b, t[1], false);
                if (last && tail) {
                  if (isPreview) {
                    const pvT = (t[1] > 0 ? t[1] : 0) + (t[2] > 0 ? t[2] : 0);
                    if (pvT > 0.05 && pvT < 40)
                      built.pvTailMs[B] = built.pvTailMs[B] != null ? 0.8 * built.pvTailMs[B] + 0.2 * pvT : pvT;
                  } else if (t[2] > 0.05 && t[2] < 30) {
                    built.storeMs[B] = built.storeMs[B] != null ? 0.8 * built.storeMs[B] + 0.2 * t[2] : t[2];
                  }
                }
              }
            });
            p.catch(() => {});
            fences.push(p); // a lost GPU rejects it before the last slice is there to report it
            if (last)
              Promise.all(fences).then(() => {
                const fullG = gen && gSlices > 0 && n[0] === gSlices,
                  fullD = dSlices > 0 && n[1] === dSlices;
                if (fullG) recordProbe(built, 'gen', B, ms[0]);
                if (decStage && fullD) recordProbe(built, decStage, B, ms[1]);
                resolve({
                  gen,
                  ms: [
                    fullG ? ms[0] : undefined,
                    fullD || (!dSlices && n[1] > 0) ? ms[1] : undefined,
                    n[2] ? ms[2] : undefined,
                  ],
                  n,
                });
              }, reject);
            return workDone();
          },
          fail: reject,
        },
        ctx,
      );
    });
  }
  // Encodes one or more live sinks into one command encoder via tiles.batch, coalescing per-tile store passes
  // and timing the store block (or standalone presenter sink) with fence pair 2.
  function encodeSinks(e, f, items, srcsFor) {
    const stored = new Array(items.length).fill(false);
    let range = null;
    const stamp = () => (range ??= f.range(2));
    tiles.batch(
      e,
      () => {
        for (let bi = 0; bi < items.length; bi++) {
          const s = items[bi].sink;
          if (!s.live || s.live()) stored[bi] = s.encode(e, srcsFor(bi), stamp);
        }
      },
      stamp,
    );
    return { stored, storeTimed: !!range };
  }
  // Per-pool drop generation: a call made before a pool's drop was made for the tile's old inputs, so when its turn
  // comes after the drop it does not keep/reuse its latent (dropLatents(true) only bumps the main pool, sparing 'ng').
  const poolDrops = (id) => (id != null ? poolOf(id).drops : 0);
  const keepIdNow = (keepId, drops) => (keepId != null && drops === poolOf(keepId).drops ? keepId : undefined);
  function dropLatents(mainOnly = false) {
    for (const P of mainOnly ? [pools[0]] : pools) {
      P.drops++;
      for (const b of P.kept.values()) b.destroy();
      P.kept.clear();
    }
    passOf.clear();
    passUsed = 0;
    passMisses = 0;
    if (mainOnly) return;
    for (const b of spareLat) b.destroy();
    spareLat.length = 0;
    for (const b of spareLat16) b.destroy();
    spareLat16.length = 0;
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
      if (fdec && (fdec.paused || (fdec.busy && holdable))) {
        fdec.cancel();
        wantHold = false;
      } // a held or holdable full decode would keep the switch waiting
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
  async function useModel(m, crashCode = null) {
    model = m;
    onStatus('Building the network…');
    await buildNet(true, crashCode);
    onStatus('');
  }
  // The networks (GPU memory) go before the new model arrives, whose weights go to the GPU as they download. If they
  // can't be fetched (offline) or the new network can't be built (say, not enough GPU memory), the old network is built
  // again from browser storage (a download only if it was never stored), and the error goes to the caller.
  const setModel = (code, initOpts = null) =>
    reconfigure(async () => {
      if (model && model.code === code) return;
      dropLatents(); // another generator
      const old = model;
      const beforeOpts = { ...opts };
      if (initOpts) Object.assign(opts, initOpts);
      opts.fHalf = !!(opts.fHalf && hasF16);
      await clearNets();
      loading(code); // crash memory (caps.js); buildNet runs it once (opTimes)
      try {
        await useModel(await fetchModel(code), code);
        loaded(code);
      } catch (e) {
        loaded(code); // an error, not a crash
        await clearNets();
        model = null;
        Object.assign(opts, beforeOpts);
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
      opts.fHalf = !!(opts.fHalf && hasF16);
      // the generator's precision makes other latents; a decoder change keeps them
      if (opts.gHalf !== before.gHalf) dropLatents();
      const fHalfChanged = opts.fHalf !== before.fHalf;
      const needFlux = opts.decoder === 'flux2' && (!fdec || fHalfChanged);
      const needNet =
        model &&
        (opts.half !== before.half ||
          opts.gHalf !== before.gHalf ||
          opts.forceBatch !== before.forceBatch ||
          !nets.has(netKey()));
      if (needFlux) onStatus('Loading the FLUX.2 decoder…');
      else if (needNet) onStatus('Building the network…');
      try {
        if (fHalfChanged && (fdec || fdecReady)) {
          await dropFlux2();
        }
        if (opts.decoder === 'flux2') await vae();
        else if ((SMALL_DEVICE || (caps.budgetMB != null && caps.budgetMB < 1024)) && (fdec || fdecReady))
          await dropFlux2();
        if (model) await buildNet(true);
      } catch (e) {
        // keep running on the settings that worked: buildNet / dropFlux2 freed their GPU buffers, so rebuild them
        Object.assign(opts, before);
        opts.fHalf = !!(opts.fHalf && hasF16);
        if (opts.decoder === 'flux2' && (!fdec || fdec.half !== opts.fHalf)) {
          await dropFlux2();
          try {
            await vae();
          } catch (e2) {
            console.warn('could not rebuild the previous FLUX.2 decoder:', e2);
          }
        }
        if (model)
          try {
            await buildNet(false);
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
    fdecHalf = null,
    decChain = Promise.resolve(),
    heldRun = false,
    holdable = false,
    wantHold = false; // holdable: the decode now running may be held or dropped (a refine)
  const fullN = { slices: 0, decodes: 0, cancelled: 0, resumed: 0 };
  let fullStage = ''; // fullStage: what loading the decoder is doing now
  async function teardownFlux2(waitReady) {
    if (fdec && fdec.busy) fdec.cancel();
    if (waitReady) await waitReady.catch(() => {});
    await decChain.catch(() => {});
    if (fdec) {
      fdec.destroy();
      fdec = null;
    }
  }
  async function dropFlux2() {
    await teardownFlux2(fdecReady);
    fdecReady = null;
    fdecHalf = null;
  }
  // quiet: no status messages (for refining in the background, see map.html); one load however many ask at once. A load
  // any caller asked for aloud says its steps till it ends, whatever quiet calls come meanwhile.
  function vae(quiet = false) {
    const wantHalf = !!(opts.fHalf && hasF16);
    if (fdecReady && fdecHalf === wantHalf) {
      if (!quiet) say = onStatus;
      return fdecReady;
    }
    const prevReady = fdecReady;
    if (!prevReady) say = () => {}; // a new load: quiet unless a caller asks aloud
    if (!quiet) say = onStatus;
    fdecHalf = wantHalf;
    const p = (async () => {
      if (prevReady) await teardownFlux2(prevReady);
      const at = await fullDecoderAt();
      if (!at) throw new Error('the full FLUX.2 decoder is not available here');
      loading('flux2'); // crash memory (caps.js); cleared once built and timed, or on an error
      try {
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
              half: wantHalf,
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
      } finally {
        fullStage = '';
        loaded('flux2');
      }
    })().catch((e) => {
      if (fdecReady === p) {
        fdecReady = null;
        fdecHalf = null;
      }
      throw e;
    });
    return (fdecReady = p);
  }
  // One decode, in its turn: hooks.head copies the latent into the decoder with its first slice, hooks.tail uses its
  // image in its last slice's submit (flux2dec.js: run). Its slices go on the GPU's queue as the other work does
  // (sched.js: work, with ctx: the job it is for), as the queue has room. -> { dec, store, passes }
  // canHold: a refine, which fullPause / fullCancel may hold or drop; a tile's own decode never is.
  const decode = (ctx, hooks, canHold = false, live = null) => {
    if (!fdec) return Promise.reject(new Error('the full FLUX.2 decoder is not loaded'));
    if (fdec.busy && fdec.paused && !document.hidden) fdec.cancel(); // a held decode gives way to the next one asked for
    const run = decChain.then(() => {
      if (live && !live()) return { dec: undefined, store: undefined, passes: 0, aborted: true };
      fullN.decodes++;
      heldRun = false;
      holdable = canHold;
      fdec.sliceMs = fluxSliceTarget(sched.state);
      // Fast GPUs with smooth frame pacing double-buffer FLUX.2 slices (<= 2 slices in flight: ~5-6 ms while moving,
      // ~8-11 ms when still) so GPU utilization stays high during drags as well as still fills. Automatically drops to
      // strict 1-slice drain + compositor breather on slower GPUs (totalMs >= 90), on small/software devices, or the
      // moment Chrome drops frames (batchCeil < 8, or sched level < 0.7 while moving).
      let prevDone = null;
      const canPipeline = () =>
        !SMALL_DEVICE &&
        !caps.software &&
        sched.batchCeil >= 8 &&
        fdec.totalMs > 0 &&
        fdec.totalMs < 90 &&
        (sched.state !== 'moving' || sched.stats.level >= 0.7);
      fdec.queue = (ms, go) =>
        new Promise((yes, no) => {
          let sent = false;
          sched.work(
            {
              peek() {
                if (sent) return null;
                if (live && !live()) {
                  sent = true;
                  fdec.cancel();
                  yes();
                  return null;
                }
                fdec.sliceMs = fluxSliceTarget(sched.state);
                return ms;
              },
              step() {
                sent = true;
                if (live && !live()) {
                  fdec.cancel();
                  yes();
                  return Promise.resolve();
                }
                fdec.sliceMs = fluxSliceTarget(sched.state);
                go();
                const wd = workDone();
                const pipe = canPipeline();
                const waitFor = pipe ? prevDone : wd;
                prevDone = wd;
                if (!waitFor) {
                  yes();
                } else {
                  waitFor.then(
                    () => {
                      if (live && !live()) {
                        fdec.cancel();
                        yes();
                        return;
                      }
                      if (pipe) {
                        yes();
                      } else {
                        const st = sched.state,
                          gap = SMALL_DEVICE
                            ? 4
                            : st === 'moving'
                              ? sched.stats.level < 0.6
                                ? 4
                                : 1
                              : 2;
                        setTimeout(yes, gap);
                      }
                    },
                    no,
                  );
                }
                return wd;
              },
              fail: no,
            },
            ctx,
          );
        });
      const d = fdec.run(hooks);
      if ((canHold && wantHold && !gate) || document.hidden) {
        fdec.pause();
        heldRun = canHold && wantHold && !gate;
      } // wantHold: asked to hold before it began; hidden tab always pauses FLUX.2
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
  const queueItems = (items) =>
    items.map((it) => ({
      z: it.z,
      c: it.c,
      inputs: it.inputs || (typeof it.z === 'function' ? it.z : null),
      keepId: it.keepId,
      drops: poolDrops(it.keepId),
      live: it.sink.live,
    }));
  const requireNet = () => {
    const built = nets.get(netKey());
    if (!built) throw new Error('no network for these settings (it failed to build)');
    return built;
  };
  async function runTAEF2(ctx, items, noise, depth = 256) {
    const built = requireNet(),
      { net } = built,
      B = items.length,
      st = depth < 256 ? net.stage(depth) : null,
      cap = depth === 256 ? net.maxFullBatch : depth === 128 ? net.maxMidBatch : net.maxBatch;
    if (B > cap) throw new Error(`batch size ${B} exceeds limit ${cap}`);
    let stored = new Array(B).fill(false),
      storeTimed = false;
    const r = await onQueue(
      ctx,
      built,
      st ? st.end : net.ops.length,
      queueItems(items),
      noise,
      (e, f) => {
        const buf = st ? st.img : net.img,
          stride = depth * depth * 3;
        ({ stored, storeTimed } = encodeSinks(e, f, items, (bi) => [
          { buffer: buf, w: depth, off: bi * stride },
        ]));
      },
      `dec${depth}`,
      st ? st.op : null,
    );
    if (r.gen && r.ms[0] !== undefined) rates.add('gen', r.ms[0], B, r.n[0]);
    if (r.ms[1] !== undefined) rates.add(st ? 'taef2_' + depth : 'taef2', r.ms[1], B, r.n[1]);
    return {
      gen: r.gen,
      batch: B,
      stored,
      ms: { gen: r.gen ? r.ms[0] : undefined, dec: r.ms[1], store: storeTimed ? r.ms[2] : undefined },
    };
  }
  async function runPreview(ctx, items, noise) {
    const built = requireNet(),
      { net, prevBG } = built,
      B = items.length;
    if (B > net.maxBatch) throw new Error(`batch size ${B} exceeds maxBatch ${net.maxBatch}`);
    let stored = new Array(B).fill(false),
      storeTimed = false;
    // the generator only, or the kept latents (a decoder change keeps them); the Conv step is the fence's
    // decoder pair, in the last slice (with kept latents, the only slice)
    const r = await onQueue(ctx, built, net.nG, queueItems(items), noise, (e, f) => {
      // single fused Conv pass writes both fitted (offset 0) and raw (offset PREV_MAX_BATCH * 3072) colourings
      const stamp = f.pass(1),
        pass = e.beginComputePass(stamp ? { timestampWrites: stamp } : undefined);
      pass.setPipeline(prevPipe);
      pass.setBindGroup(0, prevBG);
      pass.dispatchWorkgroups(16, B, 1);
      pass.end();
      ({ stored, storeTimed } = encodeSinks(e, f, items, (bi) => [
        { buffer: prevRGB, w: 32, off: bi * 3072 },
        { buffer: prevRGB, w: 32, off: (PREV_MAX_BATCH + bi) * 3072 },
      ]));
    });
    if (r.gen && r.ms[0] !== undefined) rates.add('gen', r.ms[0], B, r.n[0]);
    if (r.ms[1] !== undefined) rates.add('conv', r.ms[1], B, r.n[1]);
    return {
      gen: r.gen,
      batch: B,
      stored,
      ms: { gen: r.gen ? r.ms[0] : undefined, dec: r.ms[1], store: storeTimed ? r.ms[2] : undefined },
    };
  }
  // depth: TAEF2 to the end of that stage (32, 64, or 128 px) and its head (fused into the last decoder compute pass),
  // or the full decode (256); FLUX.2 is always full. Each depth's GPU time is its own readout stage ('taef2', 'taef2_64', ...).
  async function generateOnce(ctx, z, c, noise, decoder = opts.decoder, keepId, sink, depth = 256) {
    if (!sink) throw new Error(NO_SINK);
    if (decoder !== 'flux2') {
      const r = await runTAEF2(ctx, [{ z, c, keepId, sink }], noise, depth);
      return { gen: r.gen, stored: r.stored[0], ms: r.ms };
    }
    const built = requireNet(),
      live = sink.live;
    // FLUX.2 (flux2dec.js), on the GPU from end to end. The latent, kept or new, is copied to a holding buffer; when the
    // decode's turn comes, its first slice copies that into the decoder and its last slice's submit stores the decoder's
    // image through the sink. A decode that is dropped rejects ('cancelled').
    const hold = newLat();
    try {
      const g = await onQueue(ctx, built, built.net.nG, queueItems([{ z, c, keepId, sink }]), noise, null, null, null, hold);
      if (g.gen && g.ms[0] !== undefined) rates.add('gen', g.ms[0], 1, g.n[0]);
      const aborted = () => ({ gen: g.gen, stored: false, ms: { gen: g.gen ? g.ms[0] : undefined } });
      if (live && !live()) return aborted();
      const canHold = opts.decoder !== 'flux2';
      let stored = false,
        storeTimed = false,
        r;
      try {
        r = await decode(
          ctx,
          {
            head: (e) => e.copyBufferToBuffer(hold, 0, fdec.latent, 0, LAT_BYTES),
            tail: (e, f) => {
              const out = encodeSinks(e, f, [{ sink }], () => [{ buffer: fdec.image, w: 256 }]);
              stored = out.stored[0];
              storeTimed = out.storeTimed;
            },
          },
          canHold,
          live,
        );
      } catch (e) {
        if (!canHold && e && e.message === 'cancelled' && live && !live()) return aborted();
        throw e;
      }
      if (r.aborted) return aborted();
      return {
        gen: g.gen,
        stored,
        ms: { gen: g.gen ? g.ms[0] : undefined, dec: r.dec, store: storeTimed ? r.store : undefined },
      };
    } finally {
      if (spareLat.length < 4) spareLat.push(hold);
      else hold.destroy();
    } // queued work runs in order, so it can be reused for later copies without hoarding unused FP32 buffers
  }
  // keepId: keep the latent on the GPU for this tile's decode. sink: where the preview is stored; its sources are the
  // two colourings, fitted (0) and raw (1). -> { gen, ms }, as generate's.
  async function previewOnce(ctx, z, c, noise, keepId, sink) {
    if (!sink) throw new Error(NO_SINK);
    const r = await runPreview(ctx, [{ z, c, keepId, sink }], noise);
    return { gen: r.gen, stored: r.stored[0], ms: r.ms };
  }
  const deadBatch = (items) => {
    if (!items || !items.length) throw new Error('empty batch');
    return items.every((it) => it.sink.live && !it.sink.live())
      ? { gen: false, batch: items.length, stored: new Array(items.length).fill(false), ms: {} }
      : null;
  };
  // Batched TAEF2 decode (1 <= items.length <= opts.maxBatch). items: [{ z, c, inputs?, keepId, sink }].
  const generateBatchOnce = async (ctx, items, noise, depth = 256) =>
    deadBatch(items) || runTAEF2(ctx, items, noise, depth);
  // Batched latent preview (Conv + raw; 1 <= items.length <= opts.maxBatch). items: [{ z, c, inputs?, keepId, sink }].
  const previewBatchOnce = async (ctx, items, noise) => deadBatch(items) || runPreview(ctx, items, noise);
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
  const generateBatch = (items, noise, depth) =>
    track(generateBatchOnce, sched.context, items, noise, depth);
  // -> { gen, ms }: the latent in the fitted colours and raw are the sink's two sources
  const preview = (z, c, noise, keepId, sink) =>
    track(previewOnce, sched.context, z, c, noise, keepId, sink);
  const previewBatch = (items, noise) => track(previewBatchOnce, sched.context, items, noise);
  // Saturation-aware auto-selector for a stage ('gen' | 'dec32' | 'dec64' | 'dec128' | 'dec256'):
  // waits for gconvTune to finish, compares complete-stage median ms/tile directly (1 -> 2 -> 4 -> 8 -> 16 -> 32),
  // and settles on the highest B that gives a real GPU throughput gain. Fast GPUs (measured tileMs < 12 ms at build,
  // or >= 1.15x/1.25x gain at B=2/4) skip the B=1/2 startup dip on fast stages while still probing 8 -> 16 -> 32 (and
  // full-res dec256 always probes from B=1 so mid-range GPUs never over-batch 256² convs).
  function probeBatch(built, stKey, cap) {
    if (cap <= 1 || !stamps) return cap;
    if (!built.tuned) return Math.min(cap, 4);
    const medOf = (key, b, minN = 3) => {
      const p = built.probe[key] && built.probe[key][b];
      if (!p || p.n < minN || p.vals.length < minN) return null;
      const s = p.vals.slice().sort((a, b) => a - b),
        m = s.length >> 1;
      return s.length & 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
    };
    const fastOf = (key, b, minN = 3) => {
      const p = built.probe[key] && built.probe[key][b];
      return !!(p && p.n >= minN && p.fast >= p.n / 2);
    };
    const ready = (key, b, minN = 3) => fastOf(key, b, minN) || medOf(key, b, minN) != null;
    // True when bCur proves a real per-tile speedup over bPrev (or finishes in <=0.4 ms total, well below saturation).
    const gain = (key, bPrev, bCur, thr, minN = 3) => {
      if (fastOf(key, bCur, minN)) return true;
      const mc = medOf(key, bCur, minN);
      if (mc == null) return null;
      const prevFast = fastOf(key, bPrev, minN),
        mp = medOf(key, bPrev, minN);
      if (mp == null) {
        // bPrev quantized to 0 ms (<= 0.4 ms total): treat bCur as a gain only if still faster than 0.4 / bPrev per tile
        if (!prevFast) return null;
        return mc <= 0.45 / bPrev;
      }
      if (prevFast && mc <= mp * 1.05) return true;
      return mp / mc >= thr;
    };
    if (!built.fastGPU && !SMALL_DEVICE && !caps.software) {
      for (const k of stKey === 'gen' ? ['gen'] : ['gen', stKey]) {
        const m1 = medOf(k, 1, 3),
          heavyStage = k === 'gen' || k === 'dec128' || k === 'dec256',
          fastStage =
            built.tileMs * built.scale < 14 &&
            heavyStage &&
            (fastOf(k, 1, 3) || (m1 != null && (k === 'gen' ? m1 < 6 : m1 < 8)));
        if (!fastStage) continue;
        if (gain(k, 1, 2, 1.15, 3) === true || gain(k, 1, 4, 1.25, 3) === true) {
          built.fastGPU = true;
          sched.setFastMove(true);
          break;
        }
      }
    }
    const fastSkip = built.fastGPU && stKey !== 'dec256';
    const ladder = fastSkip
      ? [
          [8, 16, 1.02, 4],
          [16, 32, 1.04, 4],
        ]
      : [
          [1, 2, 1.08, 3],
          [2, 4, 1.05, 3],
          [4, 8, 1.04, 3],
          [8, 16, 1.02, 4],
          [16, 32, 1.04, 4],
        ];
    if (fastSkip && cap <= 8) return cap;
    for (const [lo, hi, thr, minN] of ladder) {
      if (!ready(stKey, lo, minN)) return Math.min(cap, lo);
      if (cap < hi) return lo;
      if (!ready(stKey, hi, minN)) return hi;
      if (gain(stKey, lo, hi, thr, minN) === false) return lo;
    }
    return Math.min(cap, ladder[ladder.length - 1][1]);
  }
  // Unified automatic runtime batch selector shared by flat maps and the globe:
  // adapts to 3-tier depth capacity, user motion, measured GPU speed, single-op latency, live frame drops,
  // first-wave responsiveness on slower GPUs, and measured per-stage GPU saturation (up to 32 on top hardware).
  function runtimeBatchCap({
    kind = 'image',
    depth = 256,
    moving = false,
    fastMove = false,
    zooming = false,
    cursorMode = false,
    waveN = 99,
    kept = false,
  } = {}) {
    const built = nets.get(netKey());
    if (!built) return 1;
    if (kind === 'image' && opts.decoder === 'flux2') return 1;
    let cap =
      kind === 'image' && depth === 256
        ? built.net.maxFullBatch
        : kind === 'image' && depth === 128
          ? built.net.maxMidBatch
          : built.net.maxBatch;
    if (cap <= 1) return 1;
    // Explicit ?batch=N override honours the requested batch directly (within the network's depth tier capacity).
    if (opts.forceBatch != null) return cap;
    const st = sched.state,
      lvl = sched.stats.level,
      liveTileMs = built.tileMs * built.scale;
    const isMoving = moving || zooming || st === 'moving';
    // Fast discrete GPUs with clean frame pacing keep full adaptive batching during movement/zoom (slices are already
    // cut to ~0.34-0.44x display interval and single-op latency is guarded by opLim below). Slower/integrated laptop
    // GPUs prioritize silky 60 fps responsiveness while moving (strict B = 1, short 2.5 ms slices, zero queue backlog),
    // B <= 4 while touched, and full adaptive batching once still.
    const fastSmooth = !!built.fastGPU && sched.batchCeil >= 4;
    if (isMoving) {
      if (!fastSmooth) return 1;
      if (kind === 'image' && depth >= 256) cap = Math.min(cap, fastMove ? 2 : 4);
      else if (fastMove) cap = Math.min(cap, kind === 'image' && depth >= 128 ? 4 : 16);
      else cap = Math.min(cap, kind === 'image' && depth >= 128 ? 16 : 32);
    } else if (st === 'touched') {
      cap = Math.min(cap, cursorMode ? 2 : fastSmooth ? 32 : 4);
    }
    // Gentle first-wave ramp on slower GPUs so center tiles pop in right away after resets
    if (!built.fastGPU && liveTileMs > 25 && waveN < 2) return 1;
    // Live frame-drop backoff (sched.js) + stage-aware GPU speed gate (don't cap fast 32/64 px stages by 256 px cost)
    cap = Math.min(cap, sched.batchCeil);
    if (!built.fastGPU) {
      if (liveTileMs > 120) cap = 1;
      else if (liveTileMs > 55 && kind === 'image' && depth >= 128) cap = Math.min(cap, 2);
    }
    if (!stamps) cap = Math.min(cap, SMALL_DEVICE ? 1 : 4);
    // Single-op latency guard over the ops this stage actually runs: kept-latent decodes skip generator ops 0..nG-1.
    // Tighter opLim on !fastGPU laptops keeps still/touched batches from locking frames when the user starts panning.
    const iv = sched.stats.interval || 1000 / 60,
      opLim = built.fastGPU
        ? isMoving
          ? Math.min(7, Math.max(3.5, (lvl < 0.6 ? 0.45 : 0.6) * iv))
          : st === 'touched'
            ? Math.min(10, Math.max(5.5, 0.9 * iv))
            : 12
        : st === 'touched'
          ? Math.min(5.5, Math.max(3.2, 0.4 * iv))
          : Math.min(7.5, Math.max(4.5, 0.55 * iv)),
      startOp = kept && kind === 'image' ? built.net.nG : 0,
      endOp =
        kind === 'preview'
          ? built.net.nG
          : depth < 256 && built.net.stage(depth)
            ? built.net.stage(depth).end
            : built.opMs.length;
    while (cap > 1) {
      const bMs = batchOpMs(built, cap);
      let m = 0;
      for (let i = startOp; i < endOp; i++) if (bMs[i] > m) m = bMs[i];
      if (m <= opLim) break;
      cap >>= 1;
    }
    const stageKey = kind === 'preview' ? 'gen' : `dec${depth}`;
    return probeBatch(built, stageKey, cap);
  }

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
    if (s > 0) {
      const f = Math.sqrt(E / s);
      for (let i = 0; i < E; i++) cbuf[i] *= f;
    }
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
    generateBatch,
    classVec,
    // the depth a decode for a tile drawn at px px goes to (generate's depth); with FLUX.2, the full decode
    depthFor: (px) => (opts.decoder === 'flux2' ? 256 : decodeDepth(px, DEPTHS)),
    preview: prevFit ? preview : null,
    previewBatch: prevFit ? previewBatch : null,
    hasLatent,
    runtimeBatchCap,
    loadFull: () => vae(true),
    caps,
    sched,
    tiles,
    dropLatents,
    dropLatent,
    // a pass begins (every tile held made again with its latents kept: keepLatent), or, with false, it is over
    latentPass(on = true) {
      if (on) latPass++;
      passOn = on;
      passMisses = 0;
      passUsed = 0;
    },
    // the maps' kept latents' ceiling (LAT_KEEP; map.html's Use more GPU memory: 4 x). Lowered, trims only the main pool.
    get latKeep() {
      return pools[0].max;
    },
    get latBytes() {
      return opts.gHalf && hasF16 ? LAT16_BYTES : LAT_BYTES;
    },
    set latKeep(n) {
      if (n < pools[0].max) dropLatents(true);
      pools[0].max = n;
    },
    latentPool(prefix, max) {
      if (!pools.some((P) => P.prefix === prefix)) pools.push({ prefix, max, kept: new Map(), drops: 0 });
    },
    get keptIds() {
      return pools.flatMap((P) => [...P.kept.keys()]);
    }, // the ids latents are kept under, each pool's oldest first: for the tests
    // the network's ops as timed when it was built (ms, generator and decoder summed) and the scale its slices' times
    // have given them since: for the tests and the readout's measurements
    get opTimes() {
      const b = nets.get(netKey());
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
      if (fdec && !document.hidden) fdec.resume();
    },
    fullCancel() {
      if (fdec && fdec.busy && holdable) {
        fdec.cancel();
        wantHold = false;
      }
    },
    // full: the full decoder's counts (fullN), what loading it is doing (stage), wgsl: it is loaded (for the tests),
    // held: its decode is held, and the GPU memory it holds
    get full() {
      return {
        ...fullN,
        stage: fullStage,
        wgsl: !!fdec,
        half: fdec ? fdec.half : !!(opts.fHalf && hasF16),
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
