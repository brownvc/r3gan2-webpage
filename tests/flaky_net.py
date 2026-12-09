"""An unreliable connection (Playwright's page.route drops or cuts requests short), and a GPU without FP16.
    python tests/flaky_net.py [base-url]        (page on :8768; profile tests/.profile, as quick.py's)
  - FLUX.2's file checks: one dropped check is tried again; a failed ask gives a guess and is not remembered (the next ask tries again)
  - a download cut short: an error, nothing stored, and the next ask downloads it again
  - a model's small files (weights.json, embed.bin) load from browser storage with the network gone
  - preview.json failing twice: the map's notice line says so
  - no FP16 (shader-f16 hidden from the page): the FP16 boxes are greyed out, with the reason as title and description
SHOTS=<dir> saves task-34-notice.png and task-34-fp16.png there."""
import os, sys, pathlib
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent; ROOT = HERE.parent
BASE = (sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8768/').rstrip('/') + '/'
SHOTS = os.environ.get('SHOTS')
fails = []
def check(ok, msg):
    print(('ok   ' if ok else 'FAIL ') + msg, flush=True)
    if not ok: fails.append(msg)

# hides shader-f16, as on a GPU or driver without 16-bit storage (NVIDIA's Linux Vulkan driver)
NO_F16 = """(() => { if (!self.GPUAdapter) return;
  const d = Object.getOwnPropertyDescriptor(GPUAdapter.prototype, 'features');
  Object.defineProperty(GPUAdapter.prototype, 'features', { get() { return new Set([...d.get.call(this)].filter((k) => k !== 'shader-f16')); } });
})()"""

def drop_heads(pg, pattern, n):
    """the first n HEAD requests matching pattern fail as on a dropped connection"""
    seen = [0]
    def h(route):
        if route.request.method == 'HEAD':
            seen[0] += 1
            if seen[0] <= n: return route.abort('internetdisconnected')
        route.fallback()
    pg.route(pattern, h)
    return seen

ASK_FULL = "async () => (await import('/src/lab.js')).fullDecoderAt()"

with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(str(HERE / '.profile'), service_workers='block', channel='chrome', headless=not os.environ.get('HEADED'),
                                               viewport={'width': 1200, 'height': 800}, args=['--enable-unsafe-webgpu'])
    ctx.set_default_timeout(180000)
    def page():
        pg = ctx.new_page(); pg.goto(BASE + 'index.html', wait_until='domcontentloaded'); return pg

    # 1a. FLUX.2's HEAD checks
    pg = page(); seen = drop_heads(pg, '**/vae_dec.json', 1); at = pg.evaluate(ASK_FULL)
    check(at == {'base': ''}, f'one dropped check of vae_dec.json is tried again: {at} after {seen[0]} checks'); pg.close()
    pg = page(); seen = drop_heads(pg, '**/vae_dec.json', 2); a1 = pg.evaluate(ASK_FULL); a2 = pg.evaluate(ASK_FULL)
    check(isinstance(a1, dict) and 'base' in a1 and a2 == {'base': ''}, f'a check that failed twice gives a guess (maybe there) and is not remembered: first ask {a1}, next ask {a2}'); pg.close()

    # 1c. a download cut short: the server announces the full size, then sends half
    body = (ROOT / 'data' / 'classes.json').read_bytes()
    pg = page()
    def cut(route):
        if route.request.method != 'GET': return route.fallback()
        route.fulfill(status=200, headers={'content-type': 'application/octet-stream', 'content-length': str(len(body))}, body=body[:len(body) // 2])
    STORED = "async () => (await (await caches.open('r3gan2-weights')).keys()).filter((k) => k.url.includes('/data/classes.json')).length"
    pg.evaluate("async () => { const c = await caches.open('r3gan2-weights'); for (const k of await c.keys()) if (k.url.includes('/data/classes.json')) await c.delete(k); }")
    pg.route('**/data/classes.json', cut)
    r = pg.evaluate("""async () => { const L = await import('/src/lab.js');
        try { const b = await L.cachedBytes('data/classes.json'); return 'no error: ' + b.byteLength + ' bytes'; } catch (e) { return e.message; } }""")
    pg.wait_for_timeout(500); n = pg.evaluate(STORED)
    check('incomplete' in r and n == 0, f'a download cut short: "{r}", {n} copies stored')
    pg.unroute('**/data/classes.json')
    r = pg.evaluate("""async () => { const L = await import('/src/lab.js'), logs = [];
        const b = await L.cachedBytes('data/classes.json', undefined, { log: (s) => logs.push(s) }); return [b.byteLength, logs.join(' | ')]; }""")
    check(r[0] == len(body) and 'downloaded' in r[1], f'the next ask downloads it whole: {r[0]} of {len(body)} bytes ({r[1]})'); pg.close()

    # 1b. a model's small files from browser storage: load S once, then again with every request for its files failing
    LOAD_S = """async () => { try { const L = await import('/src/lab.js'); const lab = await L.createLab();
        await lab.setModel('s'); const m = lab.model; lab.device.destroy(); return m; } catch (e) { return 'error: ' + e.message; } }"""
    pg = page(); first = pg.evaluate(LOAD_S); pg.close()
    pg = page(); pg.route('**/imagenet_s_*', lambda route: route.abort('internetdisconnected')); again = pg.evaluate(LOAD_S); pg.close()
    check(first == 's' and again == 's', f'S loads with its files unreachable, from browser storage: online {first!r}, offline {again!r}')

    # 1d + 3. the map with preview.json failing and no FP16
    pg = ctx.new_page(); pg.add_init_script(NO_F16); asked = [0]
    def no_preview(route): asked[0] += 1; route.abort('internetdisconnected')
    pg.route('**/data/preview.json*', no_preview)
    pg.goto(BASE + 'map.html?flux=0&nf=0', wait_until='load')
    try: pg.wait_for_function("document.getElementById('startnote').textContent.includes('preview.json')", timeout=120000)
    except Exception: pass
    note = pg.inner_text('#startnote')
    check('preview.json' in note and asked[0] >= 2, f'preview.json failing ({asked[0]} tries): the notice says "{note}"')
    if SHOTS: pg.locator('#startnote').locator('xpath=..').screenshot(path=os.path.join(SHOTS, 'task-34-notice.png'))
    try: pg.wait_for_function("window.__v2 && __v2.made > 0", timeout=120000)
    except Exception: pass
    F16 = """() => ['th16', 'gh16'].map((id) => { const b = document.getElementById(id), d = b.getAttribute('aria-describedby');
        return { disabled: b.disabled, title: b.title, label: b.closest('label').title, described: d && document.getElementById(d) ? document.getElementById(d).textContent : '' }; })"""
    f = pg.evaluate(F16)
    check(all(x['disabled'] and '16-bit' in x['title'] and x['title'] == x['described'] == x['label'] for x in f), f'map: no FP16, boxes greyed out with the reason: {f[0]}')
    if SHOTS:
        pg.evaluate("document.querySelector('.rail details').open = true"); pg.locator('#th16').scroll_into_view_if_needed(); pg.hover('label:has(#th16)')
        a, b = pg.locator('label:has(#th16)').bounding_box(), pg.locator('#gpu').bounding_box()
        pg.screenshot(path=os.path.join(SHOTS, 'task-34-fp16.png'), clip={'x': a['x'] - 12, 'y': a['y'] - 40, 'width': 360, 'height': b['y'] + b['height'] - a['y'] + 60})
    pg.close()

    # 3. the generator, no FP16
    pg = ctx.new_page(); pg.add_init_script(NO_F16); pg.goto(BASE + 'generator.html', wait_until='load')
    pg.wait_for_function("document.getElementById('ca').options.length === 1000")
    pg.wait_for_timeout(2000)  # a model saved in this browser starts the GPU by itself; else Load demo does
    if pg.locator('#loadgate').is_visible(): pg.click('#loadgate')
    try: pg.wait_for_function("document.getElementById('th16').disabled", timeout=60000)
    except Exception: pass
    f = pg.evaluate(F16)
    check(all(x['disabled'] and '16-bit' in x['title'] and x['title'] == x['described'] == x['label'] for x in f), f'generator: no FP16, boxes greyed out with the reason: {f[1]}')
    pg.close()
    ctx.close()

print('all passed' if not fails else f'{len(fails)} failed'); sys.exit(1 if fails else 0)
