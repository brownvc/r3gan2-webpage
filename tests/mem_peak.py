"""Peak memory of loading a model: JS array-buffer bytes (CDP Runtime.getHeapUsage backingStorageSize, sampled every
50 ms) and GPU buffer bytes live (device.createBuffer wrapped), and their largest sum, for S, M and L (fresh download
and from browser storage) through lab.js (the map's loader), the full FLUX.2 decoder, an M -> L switch, and the
generator's own loader (S -> L, stored), whose Check line (vs PyTorch) is printed so images can be compared.
    python tests/mem_peak.py [base-url] [scenario ...]     (page on :8768; profile tests/.profile, as quick.py's)
Scenarios: s m l (fresh and stored each), switch, flux2, gen. Default: all."""
import os, sys, time, pathlib
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
args = sys.argv[1:]
BASE = (args.pop(0) if args and args[0].startswith('http') else 'http://localhost:8768/').rstrip('/') + '/'
WANT = args or ['s', 'm', 'l', 'switch', 'flux2', 'gen']
GPU = """(() => { if (!self.GPUDevice) return; let cur = 0, max = 0; const live = new Map();
  const cb = GPUDevice.prototype.createBuffer, ds = GPUBuffer.prototype.destroy;
  GPUDevice.prototype.createBuffer = function (d) { const b = cb.call(this, d); live.set(b, d.size); cur += d.size; max = Math.max(max, cur); return b; };
  GPUBuffer.prototype.destroy = function () { if (live.has(this)) { cur -= live.get(this); live.delete(this); } return ds.call(this); };
  self.__gpu = () => [cur, max]; })()"""
MB = lambda b: f'{b / 1e6:.0f}'

def forget(pg, part):
    pg.evaluate("async (p) => { const c = await caches.open('r3gan2-weights'); for (const k of await c.keys()) if (k.url.includes(p)) await c.delete(k); }", part)

def measure(pg, cdp, start, done):
    """runs start (JS, not awaited), samples until done (JS) is true -> (peak JS, peak GPU, peak sum) in bytes"""
    cdp.send('HeapProfiler.collectGarbage')
    pg.evaluate(start)
    pj = pgpu = ps = 0; first = True
    while True:
        js = cdp.send('Runtime.getHeapUsage').get('backingStorageSize', 0)
        if first: print(f'     (JS at the start: {MB(js)} MB)'); first = False
        cur, mx = pg.evaluate('self.__gpu()')
        pj, pgpu, ps = max(pj, js), max(pgpu, mx), max(ps, js + cur)
        if pg.evaluate(done): break
        time.sleep(0.05)
    err = pg.evaluate('self.__err || null')
    if err: print('     error: ' + err)
    return pj, pgpu, ps

with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(str(HERE / '.profile'), service_workers='block', channel='chrome', headless=not os.environ.get('HEADED'),
                                               viewport={'width': 1300, 'height': 900}, args=['--enable-unsafe-webgpu'])
    ctx.set_default_timeout(600000); ctx.add_init_script(GPU)
    rows = []
    def lab_page():
        pg = ctx.new_page(); pg.goto(BASE + 'index.html', wait_until='domcontentloaded')
        pg.evaluate("async () => { self.L = await import('/src/lab.js'); self.lab = await L.createLab(); }")
        return pg, ctx.new_cdp_session(pg)
    def row(what, r):
        rows.append((what, *r)); print(f'{what:34s} JS {MB(r[0]):>5} MB   GPU {MB(r[1]):>5} MB   peak sum {MB(r[2]):>5} MB', flush=True)
    RUN = "self.__done = false; self.__err = null; (%s).catch((e) => { self.__err = e.message; }).finally(() => { self.__done = true; })"
    for code in [c for c in 'sml' if c in WANT]:
        for fresh in (True, False):
            pg, cdp = lab_page()
            if fresh: forget(pg, f'imagenet_{code}_weights.bin')
            row(f'{code.upper()} {"fresh" if fresh else "stored"}', measure(pg, cdp, RUN % f"lab.setModel('{code}')", 'self.__done'))
            pg.evaluate('lab.device.destroy()'); pg.close()
    if 'switch' in WANT:
        pg, cdp = lab_page(); pg.evaluate("lab.setModel('m')")
        row('M -> L stored (map)', measure(pg, cdp, RUN % "lab.setModel('l')", 'self.__done'))
        pg.evaluate('lab.device.destroy()'); pg.close()
    if 'flux2' in WANT:
        for fresh in (True, False):
            pg, cdp = lab_page(); pg.evaluate("lab.setModel('s')")
            if fresh: forget(pg, 'vae_dec.bin')
            row(f'FLUX.2 decoder {"fresh" if fresh else "stored"}', measure(pg, cdp, RUN % "lab.setOptions({ decoder: 'flux2' })", 'self.__done'))
            pg.evaluate('lab.device.destroy()'); pg.close()
    if 'gen' in WANT:
        pg = ctx.new_page(); cdp = ctx.new_cdp_session(pg); LOG = "document.getElementById('log').textContent"
        pg.goto(BASE + 'generator.html', wait_until='load')
        pg.wait_for_function(f"document.querySelector('#loadgate') || {LOG}.includes('built')")
        if pg.query_selector('#loadgate'): pg.click('#loadgate')
        pg.wait_for_function(f"{LOG}.includes('built') && document.getElementById('status').textContent === ''")
        row('generator S -> L stored', measure(pg, cdp, "self.__err = null; document.querySelector('.mbtn[data-m=\"l\"]').click()",
                                               f"/R3GAN2-L[^\\n]*built/.test({LOG}) && document.getElementById('status').textContent === ''"))
        pg.wait_for_timeout(1000); pg.evaluate("document.getElementById('check').click()")
        pg.wait_for_function(f"/check vs PyTorch/.test({LOG})")
        print('     ' + [l for l in pg.evaluate(LOG).splitlines() if 'check vs PyTorch' in l][-1])
        pg.close()
    ctx.close()
