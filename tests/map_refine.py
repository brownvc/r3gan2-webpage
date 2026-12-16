"""Test for map.html's FLUX.2 refining (Playwright, Chrome with WebGPU; serve the repo on 8768): zoomed in, refining runs
at the lowest priority of the GPU queue whether or not the map is in use: tiles are refined while the mouse hovers or a
button is held (a drag: the queue's moving budget, so more slowly), and the frames stay smooth meanwhile. Each check starts on a fresh area (tiles left to refine) once
refining is under way there. With the page's own decoder (flux2dec.js): a decode under way is dropped when its tile
leaves the view, and when the view zooms out of the closest stage.   python tests/map_refine.py [url]"""
import sys
from playwright.sync_api import sync_playwright
INIT = '''window.__done = []; let last = -1; (function f(n) { const s = document.getElementById('stats'), m = s && /Decoded \\(FLUX\\.2\\)\\s*([\\d,]+)/.exec(s.innerText), c = m ? +m[1].replace(/,/g, '') : 0;
  window.__busy = !!s && /refining/.test(s.innerText); if (c !== last) { if (last >= 0 && c > last) window.__done.push(n); last = c; } requestAnimationFrame(f); })(0);
  // the frames' times, to say whether they stayed smooth
  window.__frames = []; (function g(t) { window.__frames.push(t); requestAnimationFrame(g); })(performance.now());
  // what could carry a tile through the CPU: the size of every buffer mapped for reading, and the bitmaps made
  window.__maps = []; window.__bitmaps = 0;
  if (typeof GPUBuffer !== 'undefined') { const m = GPUBuffer.prototype.mapAsync; GPUBuffer.prototype.mapAsync = function (...a) { if (a[0] & 1) window.__maps.push(this.size); return m.apply(this, a); }; }
  { const f = window.createImageBitmap; window.createImageBitmap = function (...a) { window.__bitmaps++; return f.apply(window, a); }; }'''
# frames between performance.now() t0 and t1: how many, the share over 25 ms apart, how many over 50 ms, the p95 gap
FRAMES = '''([t0, t1]) => { const f = window.__frames.filter((t) => t >= t0 && t <= t1), g = f.slice(1).map((t, i) => t - f[i]).sort((a, b) => a - b);
  return { n: g.length, over25: g.filter((x) => x > 25).length / Math.max(1, g.length), over50: g.filter((x) => x > 50).length, p95: g[Math.floor(0.95 * (g.length - 1))] || 0 }; }'''
args = sys.argv[1:]
ok = True
def check(good, msg):
    global ok; ok &= bool(good); print(f'{"ok  " if good else "FAIL"} {msg}')
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not __import__('os').environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    ctx = b.new_context(service_workers='block', viewport={'width': 1600, 'height': 1000}); ctx.add_init_script(INIT); pg = ctx.new_page()
    URL = args[0] if args else 'http://localhost:8768/map.html'
    pg.goto(URL + '?zoom=280', wait_until='load')
    pg.wait_for_function('window.__v2 && __v2.viewTotal > 0 && __v2.left === 0', timeout=300000)
    def fresh(dx):  # arrow-key pan to an unrefined area, then wait for refining to be under way there
        # always on to new ground, one way, by more than a view: refining (~2 tiles a second) finishes a view of ~24
        # tiles in seconds, so a short pan, or one back the way it came, lands where nothing is left to refine (dx: unused)
        pg.mouse.move(5, 995); pg.keyboard.down('ArrowDown'); pg.wait_for_timeout(3000); pg.keyboard.up('ArrowDown')
        pg.wait_for_function('__v2.left === 0', timeout=120000); n = pg.evaluate('window.__done.length')
        pg.wait_for_function(f'window.__done.length >= {n + 1}', timeout=300000, polling=20)
    now = lambda: pg.evaluate('performance.now()')
    smooth = lambda fr: fr['over25'] < 0.05 and fr['over50'] <= 2
    say = lambda fr: f"{fr['n']} frames, {100 * fr['over25']:.1f}% over 25 ms, {fr['over50']} over 50 ms, p95 {fr['p95']:.1f} ms"
    # a button held counts as a drag, so the queue has its moving budget (sched.js): refining goes on, more slowly
    fresh(1); n0 = pg.evaluate('window.__done.length'); s0 = pg.evaluate('__v2.full.slices'); t0 = now(); pg.mouse.move(800, 500); pg.mouse.down(); pg.wait_for_timeout(5000)
    k = pg.evaluate('window.__done.length') - n0; s1 = pg.evaluate('__v2.full.slices'); t1 = now(); pg.mouse.up(); fr = pg.evaluate(FRAMES, [t0, t1])
    check(k >= 1 and s1 - s0 > 20, f'button held still 5 s: {k} tiles refined meanwhile, {s1 - s0} slices of the full decoder (input holds no refine)')
    check(smooth(fr), f'and the frames stayed smooth: {say(fr)}')
    fresh(-1); n0 = pg.evaluate('window.__done.length'); t0 = now()
    for i in range(200): pg.mouse.move(800 + 30 * (i % 2), 500); pg.wait_for_timeout(25)
    k = pg.evaluate('window.__done.length') - n0; t1 = now(); fr = pg.evaluate(FRAMES, [t0, t1])
    check(k >= 2, f'hovering 5 s: {k} tiles refined meanwhile')
    check(smooth(fr), f'and the frames stayed smooth: {say(fr)}')
    # refining is no longer held while the map is in use, so the tiles in view may all be refined by now: a fresh area
    fresh(1); pg.mouse.move(5, 995); n0 = pg.evaluate('window.__done.length'); g0 = pg.evaluate('window.__lab.generated'); c0 = pg.evaluate('[window.__maps.length, window.__bitmaps]'); pg.wait_for_timeout(5000); k = pg.evaluate('window.__done.length') - n0
    check(k >= 2, f'then left alone 5 s: {k} tiles refined')
    # a refine decodes the latent kept for its tile: on a settled view the generator does not run
    try: pg.wait_for_function(f'window.__done.length >= {n0 + 3}', timeout=60000, polling=20)
    except Exception: pass
    k, g1 = pg.evaluate('window.__done.length') - n0, pg.evaluate('window.__lab.generated')
    check(k >= 3 and g1 == g0, f'{k} tiles refined on a settled view with {g1 - g0} generator passes (their latents were kept)')
    # and nothing of them is read back: each refine stores its image on the GPU, and only fences (48 bytes at most) are read
    big, reads, bitmaps = pg.evaluate(f'[window.__maps.slice({c0[0]}).filter((n) => n > 48), window.__maps.length - {c0[0]}, window.__bitmaps - {c0[1]}]')
    check(not big and reads > 20 and bitmaps == 0, f'no read-back: {reads} reads over those refines, none over 48 bytes: {big[:5]}; {bitmaps} bitmaps made')
    F = lambda: pg.evaluate('window.__v2.full')
    check(F()['loaded'] is True and F()['slices'] > 20, f"the page's own decoder is in use: {F()}")
    def caught():  # a decode under way (its slices going): -> the counters
        pg.wait_for_function('(() => { const s = __v2.full.slices; return new Promise((r) => setTimeout(() => r(__v2.full.slices > s + 3), 50)); })()', timeout=60000, polling=30)
        return F()
    # held by the scheduler (as P holds it), so that it is still under way when its tile leaves the view
    fresh(-1); f0 = caught(); pg.evaluate('__lab.sched.hold("test")')
    pg.keyboard.down('ArrowRight')  # until its tile is out of the view (the view keeps a margin of tiles)
    try: pg.wait_for_function(f"__v2.full.cancelled > {f0['cancelled']}", timeout=15000, polling=30)
    except Exception: pass
    pg.keyboard.up('ArrowRight'); pg.evaluate('__lab.sched.release("test")'); pg.wait_for_timeout(300); f1 = F()
    check(f1['cancelled'] > f0['cancelled'], f"panning its tile out of view drops the decode under way: cancelled {f0['cancelled']} -> {f1['cancelled']}")
    fresh(1); check(True, 'and refining carries on afterwards (on a fresh area: the one panned to may be all refined already)')
    fresh(1); f0 = caught()  # zoomed out, the map no longer refines: the decode under way is dropped
    pg.mouse.move(800, 500); pg.mouse.wheel(0, 1500); pg.wait_for_timeout(2500); f1 = F()
    check(not f1['held'] and f1['cancelled'] > f0['cancelled'], f"zooming out drops the decode under way: held {f1['held']}, cancelled {f0['cancelled']} -> {f1['cancelled']}")
    said = pg.evaluate("document.getElementById('dechelp').textContent")  # the FLUX.2 line: a failure's reason stays there
    check('stopped' not in said, f"no failure note: {said!r}")
    b.close()
    print('map_refine.py:', 'all passed' if ok else 'FAILED')
    sys.exit(0 if ok else 1)
