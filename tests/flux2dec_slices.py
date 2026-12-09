"""flux2dec.js in slices: the same image as unsliced, pause / resume / cancel, and the GPU staying free for other work.
Run: python tests/flux2dec_slices.py   (page served at http://localhost:8768)"""
import sys
from playwright.sync_api import sync_playwright
JS = r"""(async () => {
  // the page animates throughout, as the map does
  const cv = document.createElement('canvas'); cv.width = 600; cv.height = 200; document.body.replaceChildren(cv); const c2 = cv.getContext('2d');
  let stamps = []; const tick = (t) => { stamps.push(t); c2.fillStyle = `hsl(${t / 10 % 360} 70% 50%)`; c2.fillRect((t / 3) % 600, 0, 40, 200); requestAnimationFrame(tick); }; requestAnimationFrame(tick);
  const worstFrame = () => { let w = 0; for (let i = 1; i < stamps.length; i++) w = Math.max(w, stamps[i] - stamps[i - 1]); return w; };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const { createFlux2Decoder } = await import('./src/flux2dec.js?t=' + Date.now());
  const [man, wbin] = await Promise.all([fetch('vae_dec.json').then((r) => r.json()), fetch('vae_dec.bin').then((r) => r.arrayBuffer())]);
  const adapter = await navigator.gpu.requestAdapter(), device = await adapter.requestDevice({ requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [] }), errs = [];
  device.addEventListener('uncapturederror', (e) => { if (errs.length < 5) errs.push(e.error.message.slice(0, 300)); });
  await sleep(500); stamps = []; const dec = await createFlux2Decoder(device, man, wbin), R = {}, SLICE = dec.sliceMs; R.slice = SLICE; R.frameBuild = worstFrame();
  const lat = new Float32Array(32768).map((_, i) => Math.sin(i * 0.37) * 1.5), lat2 = lat.map((v) => -v);
  const same = (a, b) => { if (!a || !b || a.length !== b.length) return false; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; };
  let rnd = 12345; const rand = () => (rnd = (rnd * 1103515245 + 12345) >>> 0) / 4294967296;
  const timed = async (f) => { let best = 1e9, out; for (let i = 0; i < 4; i++) { const t = performance.now(); out = await f(); best = Math.min(best, performance.now() - t); } return [best, out]; };

  // a tiny job on the same device, every 100 ms while f runs: how long the GPU keeps it waiting
  const pipe = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: '@group(0) @binding(0) var<storage, read_write> a: array<f32>; @compute @workgroup_size(1) fn main() { a[0] = a[0] + 1.; }' }), entryPoint: 'main' } });
  const pb = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE }), pg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: pb } }] });
  const probe = async () => { const t = performance.now(), e = device.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(pipe); c.setBindGroup(0, pg); c.dispatchWorkgroups(1); c.end(); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone(); return performance.now() - t; };
  const probed = async (f) => { let on = true, worst = 0, n = 0; const loop = (async () => { while (on) { worst = Math.max(worst, await probe()); n++; await sleep(20); } })(); await sleep(30); for (let i = 0; i < 3; i++) await f(); on = false; await loop; return { worst, n }; };

  dec.sliceMs = 1e9; const [tWhole, A] = await timed(() => dec.decode(lat));
  dec.sliceMs = SLICE; let slices = 0; dec.onSlice = () => { slices++; };
  const [tSliced, Bimg] = await timed(() => dec.decode(lat)); R.slices = slices / 4;
  R.tWhole = tWhole; R.tSliced = tSliced; R.slicedSame = same(A, Bimg);

  // pause and resume at 20 random slices
  { let n = 0, pauses = 0; const at = new Set(Array.from({ length: 20 }, () => Math.floor(rand() * R.slices)));
    dec.onSlice = () => { if (at.has(n++)) { pauses++; dec.pause(); setTimeout(() => dec.resume(), 50); } };
    R.pausedSame = same(A, await dec.decode(lat)); R.pauses = pauses; }
  // pause is prompt: after pause(), at most one more slice
  { let n = 0, after = -1, atPause = 0; const half = Math.floor(R.slices / 2);
    dec.onSlice = () => { n++; if (n === half) { dec.pause(); atPause = n; setTimeout(() => { after = n - atPause; dec.resume(); }, 300); } };
    R.afterPauseSame = same(A, await dec.decode(lat)); R.slicesAfterPause = after; }
  // cancel: the decode rejects, and the next one is right (a different latent in between, so stale buffers would show)
  { let n = 0; dec.onSlice = () => { if (++n === 2) { R.busyDuring = dec.busy; dec.pause(); R.pausedDuring = dec.paused; dec.resume(); } if (n === Math.floor(R.slices / 2)) dec.cancel(); };
    R.cancelled = await dec.decode(lat2).then(() => 'resolved', (e) => 'rejected: ' + e.message);
    dec.onSlice = () => {}; R.afterCancelSame = same(A, await dec.decode(lat)); R.busyAfter = dec.busy; }
  // cancel while paused
  { let n = 0; dec.onSlice = () => { if (++n === 3) { dec.pause(); setTimeout(() => dec.cancel(), 60); } };
    R.cancelledPaused = await dec.decode(lat2).then(() => 'resolved', (e) => 'rejected: ' + e.message);
    dec.onSlice = () => {}; R.afterCancelPausedSame = same(A, await dec.decode(lat)); }
  // the device stays responsive
  R.probeIdle = (await probed(() => sleep(300))).worst;
  { const gaps = []; let last = 0; dec.sliceMs = SLICE; dec.onSlice = () => { const t = performance.now(); if (last) gaps.push(t - last); last = t; };
    R.probeSliced = await probed(async () => { last = 0; await dec.decode(lat); }); dec.onSlice = null; gaps.sort((x, y) => x - y); R.gaps = [gaps[gaps.length >> 1], gaps[Math.floor(gaps.length * 0.95)], gaps[gaps.length - 1]]; }
  dec.sliceMs = 1e9; R.probeWhole = await probed(() => dec.decode(lat));
  // frames
  await sleep(300); stamps = []; await sleep(1500); R.frameIdle = worstFrame();
  dec.sliceMs = SLICE; stamps = []; for (let i = 0; i < 4; i++) await dec.decode(lat); R.frameSliced = worstFrame();
  dec.sliceMs = 1e9; stamps = []; for (let i = 0; i < 4; i++) await dec.decode(lat); R.frameWhole = worstFrame();
  // pause() with nothing running must not hold the next decode
  dec.sliceMs = SLICE; dec.onSlice = null; dec.pause(); R.idlePause = await Promise.race([dec.decode(lat).then(() => 'done'), sleep(4000).then(() => 'stuck')]); dec.resume(); await sleep(1500);
  R.errs = errs.slice(); R.gpuMB = dec.gpuMB; dec.destroy();
  // a build that fails gives its GPU buffers back; a short weights file is refused
  { let made = 0, gone = 0; const cb = device.createBuffer.bind(device);
    device.createBuffer = (d) => { const b = cb(d), ds = b.destroy.bind(b); let once = false; made++; b.destroy = () => { if (!once) { once = true; gone++; } ds(); }; return b; };
    const bad = JSON.parse(JSON.stringify(man)); bad.steps[40].w = 'no such tensor';
    R.badBuild = await createFlux2Decoder(device, bad, wbin).then(() => 'built', () => 'rejected'); R.leak = made - gone;
    R.shortFile = await createFlux2Decoder(device, man, wbin.slice(0, 4000000)).then((d) => { d.destroy(); return 'built'; }, (e) => 'rejected: ' + e.message); R.leak2 = made - gone; device.createBuffer = cb; }
  device.destroy(); return R; })()"""
fails = 0
def check(ok, msg):
    global fails; fails += not ok; print(('ok   ' if ok else 'FAIL ') + msg)
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not __import__('os').environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    pg = b.new_context(service_workers='block', viewport={'width': 800, 'height': 600}).new_page(); pg.goto('http://localhost:8768/README.md'); pg.bring_to_front(); pg.set_default_timeout(600000)
    try: r = pg.evaluate(JS)
    except Exception as e: print('FAIL the page threw:', str(e)[:1500]); sys.exit(1)
    if r['probeIdle'] > 30: print(f"NOTE this window is being held back by the browser (an idle GPU job took {r['probeIdle']:.0f} ms: is it covered?): the timing checks below mean nothing in this run")
    check(r['slicedSame'] and r['slices'] > 8, f"sliced == unsliced, every float ({r['slices']:.0f} slices of {r['slice']} ms per decode)")
    check(r['pausedSame'] and r['pauses'] >= 10, f"paused and resumed at {r['pauses']} slices: the same image")
    check(r['afterPauseSame'] and 0 <= r['slicesAfterPause'] <= 1, f"pause is prompt: {r['slicesAfterPause']} slices submitted after pause()")
    check(r['cancelled'].startswith('rejected') and r['afterCancelSame'] and not r['busyAfter'] and r['busyDuring'] is True and r['pausedDuring'] is True, f"busy and paused read true during a decode, false after; cancel: the decode is {r['cancelled']}; the next decode is right")
    check(r['cancelledPaused'].startswith('rejected') and r['afterCancelPausedSame'], f"cancel while paused: {r['cancelledPaused']}; the next decode is right")
    ps, pw = r['probeSliced'], r['probeWhole']
    check(ps['worst'] <= r['slice'] + 15 and ps['n'] > 10, f"the device stays responsive: another job waits at most {ps['worst']:.1f} ms during sliced decodes ({ps['n']} probes; idle {r['probeIdle']:.1f} ms; slices took median {r['gaps'][0]:.1f}, 95% {r['gaps'][1]:.1f}, worst {r['gaps'][2]:.1f} ms)")
    check(pw['worst'] > 200, f"  and the test can fail: unsliced, it waits {pw['worst']:.0f} ms")
    check(r['frameSliced'] <= r['frameIdle'] + 8, f"frames: worst {r['frameSliced']:.1f} ms during sliced decodes (idle {r['frameIdle']:.1f} ms; unsliced {r['frameWhole']:.1f} ms)")
    check(r['tSliced'] <= 1.6 * r['tWhole'], f"time per decode: sliced {r['tSliced']:.0f} ms, unsliced {r['tWhole']:.0f} ms ({r['tSliced'] / r['tWhole']:.2f}x)")
    check(not r['errs'], f"no GPU errors: {r['errs']}")
    check(r['frameBuild'] <= 100, f"building the decoder: worst frame {r['frameBuild']:.0f} ms")
    check(r['idlePause'] == 'done', f"pause() with nothing running does not hold the next decode: {r['idlePause']}")
    check(r['badBuild'] == 'rejected' and r['leak'] == 0, f"a build that fails gives its buffers back: {r['badBuild']}, {r['leak']} left")
    check(r['shortFile'].startswith('rejected') and r['leak2'] == 0, f"a short weights file: {r['shortFile']}")
    b.close()
print('all passed' if not fails else f'{fails} failed'); sys.exit(1 if fails else 0)
