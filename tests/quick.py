"""The quick suite, for every change: about 20 s once the browser profile is warm. Run: python tests/quick.py [url]
The Node tests (pure logic, QUICK=1 leaves out the two that sweep every cell of the real layouts) run alongside one
Chrome that loads each view once at 800 x 600 and checks it works: tiles fill, the readout times its stages, input
during a fill is answered, the globe and the noise globe make tiles, and nothing is logged as an error.
The browser keeps its profile in tests/.profile (not in git), so the weights (75 MB) are fetched and the generator's
kernels timed only on the first run. The long suites (map_tiles.py, map_page.py, ...) are for before a push, and so
is `python tests/visual.py check base` (fixed views of every drawing path against saved screenshots: it needs the GPU
for about 5 minutes, so it is not run here). After a scheduler or tile-loop change, `python tests/perf.py BASE_REF`
(paired speed check against a base commit: 10-15 minutes of GPU, laptop on AC and left alone)."""
import os, subprocess, sys, time
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
URL = (sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8768/').rstrip('/') + '/'
NODE = ['timing_test', 'tiles_test', 'sched_test', 'auto_budget_test', 'net_test', 'labels_test', 'caps_test', 'path_test', 'globe_test', 'noiseglobe_test', 'worklist_test', 'lab_run_test', 'refine_test', 'input_test', 'gpucard_test', 'showcase_test',
        'minimap_test', 'dynlabels_test', 'globenames_test']
t0 = time.time(); fails = []
def check(ok, msg):
    print(('ok   ' if ok else 'FAIL ') + msg, flush=True)
    if not ok: fails.append(msg)

procs = {n: subprocess.Popen(['node', os.path.join(HERE, n + '.mjs')], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, 'QUICK': '1'}) for n in NODE}
with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(os.path.join(HERE, '.profile'), service_workers='block', channel='chrome', headless=not __import__('os').environ.get('HEADED'), viewport={'width': 800, 'height': 600},
                                               args=['--enable-unsafe-webgpu'])
    pg = ctx.pages[0] if ctx.pages else ctx.new_page(); pg.set_default_timeout(60000); errs = []
    pg.on('pageerror', lambda e: errs.append(str(e)[:200]))
    # errors, and GPU errors (lab.js logs WebGPU's as warnings: a shader that does not compile draws nothing, silently)
    pg.on('console', lambda m: errs.append(m.text[:200]) if (m.type == 'error' and '404' not in m.text and 'favicon' not in m.text)
          or (m.type == 'warning' and ('WebGPU' in m.text or 'Invalid' in m.text)) else None)
    def view(q, ready, what):
        errs.clear(); t = time.time(); pg.goto(URL + 'map.html?' + q, wait_until='load'); pg.bring_to_front(); pg.mouse.move(5, 595)
        try: pg.wait_for_function(ready, polling=100); return time.time() - t
        except Exception as e: check(False, f'{what}: not ready ({str(e)[:80]})'); return None

    # the flat map: fills, its stages are timed, and the readout says so
    s = view('flux=0&nf=0', 'window.__v2 && __v2.viewTotal > 0 && __v2.left === 0 && __v2.made > 0', 'flat map')
    if s is not None:
        v = pg.evaluate('({ n: __v2.viewTotal, made: __v2.made, depths: __v2.depths, gen: __lab.rates.msPer("gen"), taef2: __lab.rates.msPer("taef2"), stats: document.getElementById("stats").innerText })')
        check(v['made'] >= v['n'], f"flat map fills: {v['made']} tiles in {s:.1f} s")
        check(not __import__('math').isnan(v['gen'] or float('nan')) or not pg.evaluate('__lab.stamps'), f"stage times: generator {v['gen']} ms, TAEF2 {v['taef2']} ms")
        check('Generated' in v['stats'] and 'TAEF2 (128 px)' in v['stats'], 'the readout shows the stages')  # the default view's decodes: to 128 px
        # at the starting zoom (84 px a tile: larger than 64 px and at most 128, so drawn from 128 px) TAEF2 decodes to its
        # 128 px stage and head, not fully
        check(v['depths'].get('128', 0) >= v['n'] and not v['depths'].get('256') and not v['depths'].get('64') and not v['depths'].get('32'), f"default view decodes to 128 px: {v['depths']}")
        # the tiles are on screen, not only made: little of the map's canvas is black once it is full
        import io
        from PIL import Image
        g = Image.open(io.BytesIO(pg.locator('#map').screenshot())).convert('L').resize((80, 60)); px = g.tobytes()
        dark = sum(b < 8 for b in px) / len(px)
        check(dark < 0.2, f'the tiles are drawn: {dark:.0%} of the map is black')
        # input during a fill is answered within two frames
        pg.mouse.move(400, 300); pg.mouse.wheel(0, 600); pg.wait_for_timeout(300)
        lat = pg.evaluate("""() => new Promise((ok) => { const ds = []; let n = 0; const go = () => { const t = performance.now();
            window.dispatchEvent(new WheelEvent('wheel', { deltaY: n % 2 ? -120 : 120, clientX: 400, clientY: 300 }));
            requestAnimationFrame(() => { ds.push(performance.now() - t); if (++n < 20) setTimeout(go, 40); else ok(ds.sort((a, b) => a - b)); }); }; go(); })""")
        check(lat[int(0.9 * (len(lat) - 1))] < 40, f'input during a fill gets a frame: p90 {lat[int(0.9 * (len(lat) - 1))]:.1f} ms, worst {lat[-1]:.1f} ms')
        # zoomed in to ~300% (drawn from 256 px) the tiles in view are decoded again, fully
        pg.mouse.move(400, 300); z0 = pg.evaluate('__v2.zoomPct'); pg.mouse.wheel(0, -__import__('math').log(300 / z0) / 0.0015)
        try:
            pg.wait_for_function('__v2.zoomPct > 250 && __v2.tier === 3 && __v2.left === 0 && (__v2.depths[256] || 0) > 0', polling=100, timeout=30000)
            d = pg.evaluate('({ z: __v2.zoomPct, n: __v2.viewTotal, depths: __v2.depths })')
            check(d['depths'].get('256', 0) >= d['n'], f"zoomed to {d['z']:.0f}%: the {d['n']} tiles in view decode deeper: {d['depths']}")
        except Exception as e: check(False, f"zoomed in: no deeper decodes ({pg.evaluate('({ z: __v2.zoomPct, tier: __v2.tier, left: __v2.left, depths: __v2.depths })')})")
        check(not errs, f'flat map: no console errors {errs[:2]}')
    # the globe, at its smallest level
    s = view('layout=globe&glevel=5&flux=0&nf=0', 'window.__globe && __globe.made > 20', 'globe')
    if s is not None: check(True, f'globe (level 5) makes tiles: {pg.evaluate("__globe.made")} in {s:.1f} s'); check(not errs, f'globe: no console errors {errs[:2]}')
    # the noise globe on the flat map (shown by default)
    s = view('flux=0', 'window.__noise && __noise.shown && __noise.tiles >= 20', 'noise globe')
    if s is not None: check(True, f'noise globe makes tiles: {pg.evaluate("__noise.tiles")} in {s:.1f} s'); check(not errs, f'noise globe: no console errors {errs[:2]}')
    ctx.close()

for n, pr in procs.items():
    out = pr.communicate()[0].strip().splitlines(); last = out[-1] if out else ''
    check(pr.returncode == 0, f'{n}: {last}' + ('' if pr.returncode == 0 else ' | ' + ' | '.join(l for l in out if l.startswith('FAIL'))[:300]))
print(f'{"all passed" if not fails else f"{len(fails)} failed"} in {time.time() - t0:.0f} s'); sys.exit(1 if fails else 0)
