"""The service worker (sw.js): after one visit online, the pages open with no network. About 90 s, most of it the S
model's download (75 MB): a fresh temporary profile each run, as a first-time visitor's. S only. Not part of quick.py.
    python tests/sw_offline.py [base-url]        (page on :8768)
The one browser test that lets the worker register; the others block it (service_workers='block').
  - online: the map draws; the worker's cache holds the pages' files and the shared look, no weights
  - offline: map.html draws tiles with S from browser storage; generator.html and index.html open, never visited;
    each is styled (project.css's --accent), with nothing uncaught and no console errors but failed requests
    (the generator's model does not load there: its test vectors come from Hugging Face on a visit online)
  - offline, a file changed on the server reads as the kept copy; a HEAD request still fails (lab.js relies on that)
  - online again: the changed file is fetched fresh
  - ?nosw: the worker is unregistered and its cache deleted; the weights' cache stays"""
import sys, time, pathlib, tempfile
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
BASE = (sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8768/').rstrip('/') + '/'
PROBE = HERE / '.sw_probe.txt'  # a file to change on the server; removed at the end
MAP = 'map.html?flux=0&nf=0'
READY = 'window.__v2 && __v2.viewTotal > 0 && __v2.left === 0 && __v2.made > 0'
SHELL = "caches.open('r3gan2-shell-v1')"
READ = "fetch('tests/.sw_probe.txt').then((r) => r.text())"
STYLE = """() => ({ accent: getComputedStyle(document.documentElement).getPropertyValue('--accent').trim(),
  font: getComputedStyle(document.body).fontFamily.split(',')[0], fonts: [...document.fonts].filter((f) => f.status === 'loaded').length,
  controlled: !!navigator.serviceWorker.controller })"""
fails = []
def check(ok, msg):
    print(('ok   ' if ok else 'FAIL ') + msg, flush=True)
    if not ok: fails.append(msg)

with sync_playwright() as p, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
    ctx = p.chromium.launch_persistent_context(prof, channel='chrome', headless=True, viewport={'width': 1000, 'height': 700}, args=['--enable-unsafe-webgpu'])
    ctx.set_default_timeout(180000)
    pg = ctx.new_page(); errs = []
    pg.on('pageerror', lambda e: errs.append('uncaught: ' + str(e)[:200]))
    pg.on('console', lambda m: errs.append(m.text[:200]) if m.type == 'error' else None)
    real = lambda: [e for e in errs if 'Failed to load resource' not in e]  # offline, requests fail: only those may be logged
    def opened(rel, what):
        s = pg.evaluate(STYLE)
        check(bool(s['accent']) and s['controlled'], f'offline {rel}: styled, served by the worker: {s}')
        check(not real(), f'offline {rel}: {what}, nothing uncaught ({len(errs)} failed-request lines): {real()}')
    try:
        # online: one visit to the map
        t = time.time(); pg.goto(BASE + MAP, wait_until='load'); pg.wait_for_function(READY)
        check(not errs, f"online: the map draws {pg.evaluate('__v2.made')} tiles in {time.time() - t:.0f} s: {errs}")
        pg.wait_for_function('navigator.serviceWorker.controller'); pg.wait_for_timeout(4000)  # the worker fetches what the page had loaded
        keys = pg.evaluate(f'async () => (await (await {SHELL}).keys()).map((k) => k.url)')
        big = [k for k in keys if 'huggingface' in k or k.endswith(('weights.bin', 'embed.bin', 'vae_dec.bin'))]
        out = [k for k in keys if not k.startswith(BASE)]
        need = ['index.html', 'generator.html', 'map.html', 'src/lab.js', 'src/page.js', 'src/globenames.js', 'src/gpucard.js', 'src/input.js', 'src/minimap.js', 'src/showcase.js', 'src/worklist.js', 'data/classes.json']
        check(all(BASE + f in keys for f in need) and not big, f'the cache holds {len(keys)} files ({len(out)} from outside), no weights: {big}')
        check(any('typekit' in k for k in out) and any(k.endswith('shared/project.css') for k in out), 'the cache holds the fonts\' stylesheet and project.css')
        PROBE.write_text('one'); check(pg.evaluate(READ) == 'one', 'online: the probe file reads "one"'); pg.wait_for_timeout(500)

        # offline
        ctx.set_offline(True)
        errs.clear(); t = time.time(); pg.goto(BASE + MAP, wait_until='load'); pg.wait_for_function(READY)
        v = pg.evaluate('({ made: __v2.made, model: __lab.model })')
        check(v['made'] > 0 and v['model'] == 's', f"offline map.html: {v['made']} tiles drawn with {v['model']} from browser storage in {time.time() - t:.0f} s")
        opened('map.html', 'the map runs')
        errs.clear(); pg.goto(BASE + 'generator.html', wait_until='load'); pg.wait_for_function("document.getElementById('ca').options.length === 1000")
        opened('generator.html', 'the class list is filled')
        errs.clear(); pg.goto(BASE + 'index.html', wait_until='load'); pg.wait_for_timeout(1500)
        check(len(pg.inner_text('main')) > 500, 'offline index.html: its text is there')
        opened('index.html', 'the page opens')
        PROBE.write_text('two')  # seconds after 'one': the server's Last-Modified, which Chrome revalidates by, is in whole seconds
        check(pg.evaluate(READ) == 'one', 'offline: the changed probe file reads as the kept copy ("one")')
        r = pg.evaluate("fetch('data/classes.json', { method: 'HEAD', cache: 'no-store' }).then(() => 'answered', () => 'failed')")
        check(r == 'failed', f'offline: a HEAD request is not answered by the worker: {r}')

        # online again
        ctx.set_offline(False)
        check(pg.evaluate(READ) == 'two', 'online again: the changed probe file is fetched fresh ("two")')
        pg.goto(BASE + 'index.html?nosw', wait_until='load'); pg.wait_for_timeout(1500)
        r = pg.evaluate("async () => [!!(await navigator.serviceWorker.getRegistration()), await caches.has('r3gan2-shell-v1'), await caches.has('r3gan2-weights')]")
        check(r == [False, False, True], f'?nosw: worker registered {r[0]}, its cache there {r[1]}, the weights\' cache kept {r[2]}')
    finally:
        PROBE.unlink(missing_ok=True); ctx.close()
print('all passed' if not fails else f'{len(fails)} failed'); sys.exit(1 if fails else 0)
