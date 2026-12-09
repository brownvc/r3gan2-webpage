"""flux2dec.js against the reference activations and image from flux2dec_convert.py (vae_dec_ref.*, next to the page).
Run: python tests/flux2dec_check.py   (page served at http://localhost:8768)
HALF=1: the FP16 decoder ({ half: true }); the FP32 gates on the activations are then only reported, and the image is
gated at 2 of 255 levels. DUMP=file: also write the decoded image there (float32, [256, 256, 3], 0 to 1)."""
import sys, os, base64
from playwright.sync_api import sync_playwright
HALF = bool(os.environ.get('HALF'))
JS = r"""(async (half) => {
  const log = [], t0 = performance.now();
  const { createFlux2Decoder } = await import('./src/flux2dec.js?t=' + Date.now());
  const [man, ref, wbin, rbin] = await Promise.all([fetch('vae_dec.json').then((r) => r.json()), fetch('vae_dec_ref.json').then((r) => r.json()),
    fetch('vae_dec.bin').then((r) => r.arrayBuffer()), fetch('vae_dec_ref.bin').then((r) => r.arrayBuffer())]);
  const R = new Float32Array(rbin), part = (c) => R.subarray(c.off, c.off + c.shape[0] * c.shape[1]);
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }), device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query', 'shader-f16'].filter((f) => adapter.features.has(f)) });
  const errs = []; device.addEventListener('uncapturederror', (e) => { if (errs.length < 5) errs.push(e.error.message.slice(0, 300)); });
  device.pushErrorScope('validation'); device.pushErrorScope('out-of-memory');
  const t1 = performance.now(), dec = await createFlux2Decoder(device, man, wbin, { half }), build = performance.now() - t1;
  const oom = await device.popErrorScope(), val = await device.popErrorScope();
  if (oom || val) return { fatal: (oom || val).message.slice(0, 1500) };
  // the latent as the page gives it: NCHW
  const cl = part({ off: ref.latent.off, shape: [1024, 32] }), lat = new Float32Array(32768); for (let c = 0; c < 32; c++) for (let i = 0; i < 1024; i++) lat[c * 1024 + i] = cl[i * 32 + c];
  const cps = new Map(ref.checkpoints.map((c) => [c.after, c])), rows = [];
  const diff = (a, b) => { let d = 0, m = 0, bad = 0, s = 0; for (let i = 0; i < b.length; i++) { const e = Math.abs(a[i] - b[i]); if (!(e <= d)) { if (e !== e) bad++; else d = e; } if (e === e) s += e; const v = Math.abs(b[i]); if (v > m) m = v; } return { d, m, bad, mean: s / b.length }; };
  const img = await dec.decode(lat, async (k, get) => { const c = cps.get(k); if (!c) return; const r = diff(await get(), part(c)); rows.push({ k, op: man.steps[k].op, shape: c.shape, ...r }); });
  // the image, channels-last in the reference
  const want = part(ref.image), got = new Float32Array(want.length); for (let i = 0; i < 65536; i++) for (let c = 0; c < 3; c++) got[i * 3 + c] = img[c * 65536 + i];
  const im = diff(got, want), ts = [];
  for (let i = 0; i < 5; i++) { const t = performance.now(); await dec.decode(lat); ts.push(performance.now() - t); }
  ts.sort((a, b) => a - b);
  const out = { rows, image: im, ms: ts[2], all: ts.map(Math.round), build: Math.round(build), gpuMB: dec.gpuMB, ops: dec.ops.length, errs, load: Math.round(t1 - t0), half: dec.half,
    b64: btoa(Array.from(new Uint8Array(got.buffer), (x) => String.fromCharCode(x)).join('')) };
  dec.destroy(); device.destroy(); return out; })"""
fails = 0
def check(ok, msg):
    global fails; fails += not ok; print(('ok   ' if ok else 'FAIL ') + msg)
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not __import__('os').environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    pg = b.new_context(service_workers='block', viewport={'width': 800, 'height': 600}).new_page(); cons = []
    pg.on('console', lambda m: cons.append(m.text[:400]) if m.type in ('error', 'warning') else None)
    pg.goto('http://localhost:8768/README.md'); pg.set_default_timeout(600000)
    try: r = pg.evaluate(JS, HALF)
    except Exception as e: print('FAIL the page threw:', str(e)[:1500]); print('\n'.join(cons[:6])); sys.exit(1)
    if 'fatal' in r: print('FAIL building the decoder:', r['fatal']); print('\n'.join(cons[:6])); sys.exit(1)
    for c in r['rows']:
        check(c['bad'] == 0 and (HALF or c['d'] <= 1e-4 * max(1, c['m'])), f"after step {c['k']:2d} ({c['op']:5s} {c['shape'][1]:3d} ch, {c['shape'][0]:5d} px): max abs diff {c['d']:.2e} (largest value {c['m']:.1f}, relative {c['d'] / max(1, c['m']):.1e}{', NaNs ' + str(c['bad']) if c['bad'] else ''})")
    check(len(r['rows']) >= 19, f"{len(r['rows'])} reference points compared")
    im = r['image']; gate = 2 / 255 if HALF else 1 / 510
    check(bool(r['half']) == HALF, f"the decoder is {'FP16' if r['half'] else 'FP32'}")
    check(im['bad'] == 0 and im['d'] < gate, f"image: max abs diff {im['d']:.2e} (gate {gate:.2e}); in 8-bit levels max {im['d'] * 255:.3f}, mean {im['mean'] * 255:.4f}")
    if os.environ.get('DUMP'): open(os.environ['DUMP'], 'wb').write(base64.b64decode(r['b64']))
    check(not r['errs'], f"no GPU errors: {r['errs']}")
    print(f"decode: median {r['ms'] / 1000:.2f} s of {r['all']} ms | build {r['build']} ms (files {r['load']} ms) | {r['gpuMB']} MB of GPU memory | {r['ops']} kernels' dispatches per decode")
    if cons: print('console:', cons[:4])
    b.close()
print('all passed' if not fails else f'{fails} failed'); sys.exit(1 if fails else 0)
