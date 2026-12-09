"""The globe drawn from its store's tile table on the GPU (globeview.js: the vertex shader's tileChoice; the frame only culls)
looks as it did when saved (the base was saved from the old per-cell loop, before the change).
    python tests/globe_table.py save NAME [url]    keep the views in tests/.globe_table/NAME (not in git)
    python tests/globe_table.py check NAME [url]   take them again; default url: http://localhost:8768/
    python tests/globe_table.py evict [url]        the store keeps the cells on screen (TS.onScreen) while the globe turns
    python tests/globe_table.py evict-ignore [url] the same with tiles.js served so that the rings ignore TS.onScreen: must FAIL
Level 5 (glevel=5), seed n=1, no refining, no noise globe; the panels and #labels (the path) are hidden. The names, grid and
edge are drawn with the tiles since they moved off #labels, so the bases were taken again then (the earlier ones, without them:
base/*.pre-task13.png; every pixel that changed lay on the old names and grid, grown by 2 px). When the names shown
changed (each its zoom range, a fixed rank; WordNet group names), every view with names was taken again (side by side,
only the names differ; the earlier ones can be taken again at fb4816c). Per view, one load: a shot mid-fill (LIMIT; mean
difference under 3 of 255), then one once the view is complete and still (mean under 0.5 of 255, at most 0.1% of pixels
more than 8 off and none more than 64: the shader draws the pills' outlines, whose curved ends' antialiasing differs from
the 2D canvas's by up to 49 on a one-pixel arc, 0.08% of the pixels at most; elsewhere no pixel was more than 8 off), and
then the globe left still for 2 s must not cull again (__globe.culls). zoom is CSS px a tile, so zoom=24 draws cells of
about 24 px from 64 px (past the 16 px switch point), 100 from 256 px, 150 and 250 reshaped into bricks. The Conv-only
views (dec=none: latent previews alone) check the table's PREVIEW and RAW bits: raw=1 shows the raw colouring, and
conv-switch then turns Conv on, so each preview is drawn from its other colouring (the fourth tier).
z24 and z100 were taken again when they came to be drawn from 64 px and 256 px (the earlier ones: *.pre-task21.png);
their mid-fill shots still pass."""
import io, os, sys
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = sys.argv[1]; EVICT = MODE.startswith('evict'); A = sys.argv[1 if EVICT else 2:]
NAME = '' if EVICT else A[0]
URL = (A[1] if len(A) > 1 else 'http://localhost:8768/').rstrip('/') + '/map.html?'
DIR = os.path.join(HERE, '.globe_table', NAME)
BASE = 'layout=globe&glevel=5&flux=0&nf=0&n=1'
HIDE = '#stats, #gpucard, #mini, #gmini, #minicap, #rail, #railtab, #pathwin { display: none !important; } #labels { visibility: hidden !important; }'
WRAP = '(() => { const r = document.getElementById("wrap").getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height }; })()'
G = 'window.__globe && __globe.on && __globe.level === 5'
READY = f'{G} && __globe.inView > 0 && __globe.left === 0 && __globe.made > 0'
READY_PV = f'{G} && __globe.inView > 0 && __globe.left === 0 && __globe.previews > 0'  # Conv alone: nothing is decoded
# Mid-fill (a link ending #mid): the globe's source of work (sched.js) starts latents for a third as many cells as are in
# view (K; at most 128, since latents alone stall once the 256 nearest cells wanting work all have one), and once they
# have all landed, decodes for half as many (K2), then nothing until window.__K is lifted; the shot is taken once those
# have landed. So the cells with a latent, with a decode and with nothing are the same from load to
# load (the nearest the centre first), whatever was in flight when: not a time into the fill (1.5 s in, two loads of the
# same code differed by up to 7.5 of 255), and not a count of jobs of either kind (the frame works out what to make
# every frame before the change and every 150 ms after, so the mix of latents and decodes started differs).
LIMIT = """if (location.hash === '#mid') { let G; Object.defineProperty(window, '__lab', { configurable: true, get: () => G, set(v) {
  G = v; const source = v.sched.source; window.__started = 0;
  v.sched.source = (s) => source(s.name !== 'globe' ? s : { ...s, next(can) {
    if (window.__K === Infinity) return s.next(can);  // lifted
    const g = window.__globe; if (!g || !g.inView) return null;  // not before the first frame has counted the cells in view
    window.__K ??= Math.min(128, Math.ceil(g.inView / 3)); const K2 = Math.ceil(window.__K / 2), n = window.__started;
    if (n >= window.__K + K2 || (n >= window.__K && g.previews < window.__K)) return null;
    const j = s.next(n < window.__K ? { ...can, image: false } : { ...can, preview: false }); if (j) window.__started++; return j; } });
} }); }"""
# (name, query, mid-fill shot too)
VIEWS = [('z1', 'zoom=1', True), ('z24', 'zoom=24', True), ('z60', 'zoom=60', True), ('z100', 'zoom=100', True), ('z150', 'zoom=150', True),
         ('z250', 'zoom=250', True), ('raw-60', 'zoom=60&raw=1', True), ('conv-60', 'dec=none&zoom=60', False),
         ('rawpv-60', 'dec=none&raw=1&zoom=60', False), ('conv-switch', 'dec=none&raw=1&zoom=60', False)]

failed = 0
def check(cond, what):
    global failed
    print(('ok   ' if cond else 'FAIL ') + what, flush=True); failed += not cond

def shot(pg):
    pg.mouse.move(6, 5); pg.wait_for_timeout(300)
    return np.asarray(Image.open(io.BytesIO(pg.screenshot(clip=pg.evaluate(WRAP)))).convert('RGB'), dtype=np.int16)

def still(pg):
    """until nothing more is made (made, remade, previews unchanged over 1.4 s)"""
    last = None
    while True:
        s = pg.evaluate('[__globe.made, __globe.remade, __globe.previews]')
        if s == last: return
        last = s; pg.wait_for_timeout(1400)

def compare(pg, a, name, strict):
    f = os.path.join(DIR, name + '.png')
    if MODE == 'save': Image.fromarray(a.astype(np.uint8)).save(f); print(f'saved {name}', flush=True); return
    if not os.path.exists(f): check(False, f'{name}: no saved {f} (save it: python tests/globe_table.py save {NAME})'); return
    old = np.asarray(Image.open(f).convert('RGB'), dtype=np.int16)
    if old.shape != a.shape: check(False, f'{name}: size {a.shape} vs {old.shape}'); return
    d = np.abs(a - old); m, mx, over = d.mean(), int(d.max()), (d.max(axis=2) > 8).mean()
    ok = m < 0.5 and mx <= 64 and over <= 0.001 if strict else m < 3
    if not ok: Image.fromarray(a.astype(np.uint8)).save(f[:-4] + '.new.png')
    check(ok, f"{name}: mean difference {m:.3f} of 255, largest {mx}, {over:.3%} of pixels more than 8 off ({'complete: under 0.5, at most 64, at most 0.1% more than 8' if strict else 'mid-fill: under 3'})")

def views(pg):
    for name, q, mid in VIEWS:
        pg.goto(URL + BASE + '&' + q + ('#mid' if mid else ''), wait_until='load'); pg.add_style_tag(content=HIDE); pg.mouse.move(5, 5)
        if mid:
            pg.wait_for_function('window.__K && window.__started >= __K + Math.ceil(__K / 2)', polling=50); still(pg)
            compare(pg, shot(pg), name + '-mid', False); pg.evaluate('window.__K = Infinity; __lab.sched.poke()')
        pg.wait_for_function(READY_PV if 'dec=none' in q else READY, polling=100); still(pg)
        if name == 'conv-switch':
            pg.evaluate("document.querySelector('.dtog[data-d=\"conv\"]').click()")  # the panel is hidden: clicked by script
            pg.wait_for_timeout(1000); still(pg)
            check(pg.evaluate("document.querySelector('.dtog[data-d=\"conv\"]').getAttribute('aria-pressed')") == 'true', f'{name}: Conv is on')
        compare(pg, shot(pg), name, True)
        c0 = pg.evaluate('__globe.culls'); pg.wait_for_timeout(2000); c1 = pg.evaluate('__globe.culls')
        check(c0 is not None and c1 == c0, f'{name}: complete and still for 2 s, culls {c0} -> {c1}')

# The closest zoom in a small window (400 x 300, about 41 cells culled, the margin a reshaping view keeps included;
# the 128 px tier holds 121 and the 256 px tier 49, under 41 / 0.8, so the closest view is drawn from 128 px, the
# cap fallback, and the watch covers every size above the cell's own), ArrowRight held 15 s: every frame, each cell on screen (the store's TS.onScreen: the
# culled list) that held a 64, 128 or 256 px copy on the frame before, and is still on screen, must still hold it, unless the
# cell was made again meanwhile (its smallest copy's slot changed: every decode takes a fresh one). Then back, ArrowLeft
# 15 s: the cells of the start come into view again holding the ring's oldest slots, the ones it takes next. (Going one
# way alone the ring takes the slots of cells long gone, oldest first, and ignoring onScreen fails nothing.)
WATCH = """() => { const S = __tiles.globe, w = S.table.words, R = S.table.rec, n = w.length / R, prev = new Int32Array(n * 4).fill(-1), W = window.__ev = { lost: 0, frames: 0, ex: [] };
  (function f() { if (W.stop) return; W.frames++;
    for (let c = 0; c < n; c++) {
      const o = R * c, on = S.onScreen && S.onScreen(c), p = 4 * c;
      if (on && prev[p] >= 0) for (let t = 1; t <= 3; t++) if (prev[p + t] > 0 && w[o + 2 + t] === 0 && w[o + 2] === prev[p]) { W.lost++; if (W.ex.length < 5) W.ex.push([c, t, W.frames]); }
      if (on) { for (let t = 0; t < 4; t++) prev[p + t] = w[o + 2 + t]; } else prev[p] = -1;
    }
    requestAnimationFrame(f); })(); }"""

def evict(pg):
    if MODE == 'evict-ignore':  # the rings' kept test without onScreen: the fallback, slots drawn in the last 4 frames, which nothing stamps now
        def mutant(route):
            body = route.fetch().text(); new = body.replace('get kept() { return S.onScreen; }', 'get kept() { return null; }')
            assert new != body, 'tiles.js: the kept getter was not found'; route.fulfill(body=new, headers={'content-type': 'text/javascript'})
        pg.route('**/tiles.js*', mutant)
    pg.goto(URL + BASE + '&zoom=300', wait_until='load'); pg.mouse.move(5, 5)
    pg.wait_for_function(READY, polling=100); still(pg); pg.evaluate(WATCH)
    m0, r0, caps = pg.evaluate('[__globe.made, __globe.remade, __tiles.globe.tiers.map((t) => t.cap)]')
    for k in ('ArrowRight', 'ArrowLeft'): pg.keyboard.down(k); pg.wait_for_timeout(15000); pg.keyboard.up(k)
    e = pg.evaluate('(() => { __ev.stop = true; return __ev; })()'); m1, r1 = pg.evaluate('[__globe.made, __globe.remade]')
    check(e['frames'] > 100 and m1 > m0 + 20, f"evict: the globe turned ({e['frames']} frames watched, {m1 - m0} made, {r1 - r0} remade; the tiers hold {caps})")
    check(e['lost'] == 0, f"evict: no cell on screen lost its 64, 128 or 256 px copy without being made again: {e['lost']} lost (cell, tier, frame: {e['ex']})")

with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not os.environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    c = b.new_context(service_workers='block', viewport={'width': 400, 'height': 300} if EVICT else {'width': 1200, 'height': 800}); errs = []; c.add_init_script(LIMIT)
    pg = c.new_page(); pg.set_default_timeout(180000)
    pg.on('console', lambda m: errs.append(m.text) if (m.type == 'error' and 'favicon' not in m.text) or (m.type == 'warning' and 'WebGPU error' in m.text) else None)
    pg.on('pageerror', lambda e: errs.append(str(e)))
    os.makedirs(DIR, exist_ok=True)
    try:
        evict(pg) if EVICT else views(pg)
        check(not errs, f'no errors: {errs[:3]}')
    finally:
        c.close(); b.close()
print('all passed' if not failed else f'{failed} failed'); sys.exit(1 if failed else 0)
