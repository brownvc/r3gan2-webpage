"""Page test for map.html: the flat maps and the globe in one page, with one set of controls (Playwright, Chrome
with WebGPU). Serve the repo with the globe's data files, then:
    python tests/map_page.py [url]
default url: http://localhost:8768/map.html"""
import sys, math, io, os, re
import numpy as np
from PIL import Image
from shotcmp import grab, compare, same, FLAT_READY, GLOBE_READY, WRAP
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8768/map.html'
V, G = 'window.__v2', 'window.__globe'

def check(cond, what):
    print(('ok   ' if cond else 'FAIL ') + what)
    if not cond: check.failed += 1
check.failed = 0

with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not __import__('os').environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    c = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800})
    pg = c.new_page(); errors = []
    pg.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
    pg.on('pageerror', lambda e: errors.append(str(e)))
    v = lambda: pg.evaluate(V)
    g = lambda: pg.evaluate(G)
    pressed = lambda sel: pg.get_attribute(sel, 'aria-pressed')

    # the flat map, as map.html: All classes fills its view (ng=0: the small noise globe starts hidden, its field on; it is
    # shown by its button further down. Shown by default: the panel pages below, which do not pass ng)
    pg.goto(URL + '?ng=0', wait_until='load')
    pg.wait_for_function(f'{V} && {V}.viewTotal > 20 && {V}.left === 0 && {V}.made > 20', timeout=180000)
    s = v(); check(s['layout'] == 'all', f"starts on All classes and fills its view: {s['made']} made of {s['viewTotal']}")
    check(pressed('.lbtn[data-l="all"]') == 'true' and pg.locator('.lbtn[data-l="globe"]').is_enabled(), 'three layouts offered; Globe enabled')
    flat_made = s['made']
    # a wheel notch on the flat map glides
    box = pg.locator('#map').bounding_box(); cx, cy = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
    pg.mouse.move(cx, cy); z0 = v()['zoomPct']; pg.mouse.wheel(0, -100); pg.wait_for_timeout(40); za = pg.evaluate('document.getElementById("zpct").textContent')
    pg.wait_for_timeout(1200); zb = v()['zoomPct']
    check(zb > 1.1 * z0, f'the wheel zooms the flat map: {z0:.0f}% -> {zb:.0f}% (label 40 ms in: {za})')
    pg.click('#zpct'); pg.wait_for_timeout(1200); check(abs(v()['zoomPct'] - 100) < 1, f"the % button returns to 100%: {v()['zoomPct']:.1f}")
    pg.wait_for_function(f'{V}.left === 0', timeout=120000); flat_made = v()['made']
    # the Fill row: a button an order, the current one pressed; a click picks it (as F does), F moves it on
    FB = "[...document.querySelectorAll('#fills button')].map((b) => [b.textContent, b.getAttribute('aria-pressed'), b.disabled, b.title])"
    PICK = "(n) => document.querySelectorAll('#fills button')[n].click()"
    fb0 = pg.evaluate(FB); pg.evaluate(PICK, 1); fb1, u1 = pg.evaluate(FB), pg.url; pg.keyboard.press('f'); fb2 = pg.evaluate(FB); pg.evaluate(PICK, 0); fb3, u3 = pg.evaluate(FB), pg.url
    on = lambda fb: [x[0] for x in fb if x[1] == 'true']
    check([x[0] for x in fb0] == ['Nearest', 'Hilbert', 'Class by class', 'Spiral', 'Dissolve', 'Cursor', 'BVC'] and fb0[1][3] == 'Hilbert curve' and on(fb0) == ['Nearest'] and on(fb1) == ['Hilbert'] and 'fill=hilbert' in u1
          and on(fb2) == ['Class by class'] and on(fb3) == ['Nearest'] and 'fill=' not in u3 and not any(x[2] for x in fb0), f'the Fill buttons: pressed {on(fb0)}, Hilbert clicked {on(fb1)}, F {on(fb2)}, Nearest clicked {on(fb3)}')

    # a path drawn on the flat map: it waits while the globe shows, and is back afterwards
    shown = lambda i: pg.evaluate(f"document.getElementById('{i}').offsetWidth > 0")
    pg.keyboard.press('d'); pg.mouse.move(cx - 150, cy); pg.mouse.down(); pg.mouse.move(cx + 150, cy + 40, steps=12); pg.mouse.up(); pg.keyboard.press('d'); pg.wait_for_timeout(600)
    check(shown('pathwin'), 'a path is drawn and its window shows')

    # the globe
    pg.click('.lbtn[data-l="globe"]')
    pg.wait_for_function(f'{G} && {G}.on && {G}.drawn >= 50', timeout=180000); pg.wait_for_timeout(600)
    s = v(); check(s['layout'] == 'globe' and pressed('.lbtn[data-l="globe"]') == 'true', 'Globe shows')
    check(not shown('pathwin'), "the flat map's path is out of sight on the globe")
    # drawing on the globe: D, a drag draws (the globe does not turn), the window plays frames along it; the dot scrubs
    def ink(pg, sel):  # the share of an element's pixels that are not black, from a screenshot of it (a WebGPU canvas has no pixels to ask for)
        im = Image.open(io.BytesIO(pg.locator(sel).screenshot())).convert('RGB'); px = list(im.get_flattened_data()) if hasattr(im, 'get_flattened_data') else list(im.getdata())
        return sum(1 for r, gg, bb in px if r + gg + bb > 30) / len(px)
    line = "() => { const c = document.getElementById('labels'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) n += d[i] > 250 && d[i + 1] > 250 && d[i + 2] > 250 && d[i + 3] > 250; return n; }"
    w0 = pg.evaluate(line); r0 = g()['rot']
    pg.keyboard.press('d'); pg.mouse.move(cx - 160, cy + 60); pg.mouse.down(); pg.mouse.move(cx + 160, cy + 120, steps=14); pg.mouse.up(); pg.keyboard.press('d'); pg.wait_for_timeout(2500)
    share = ink(pg, '#pathcv')
    check(g()['rot'] == r0 and shown('pathwin') and share > 0.3, f'a path drawn on the globe: the globe stays put, the window plays frames ({100 * share:.0f}% of its pixels drawn)')
    check(pg.evaluate(line) > w0 + 300, f'the path shows on the globe: {pg.evaluate(line) - w0} more white px')
    pg.mouse.move(cx, cy - 150); pg.mouse.down(); pg.mouse.move(cx + 90, cy - 120, steps=8); pg.wait_for_timeout(150); pg.mouse.up(); pg.wait_for_timeout(400)
    check(g()['rot'] != r0 and pg.evaluate(line) > w0 + 300, 'out of Draw mode a drag turns the globe, and the path turns with it')
    pg.click('#pathclear'); pg.wait_for_timeout(300); check(not shown('pathwin') and pg.evaluate(line) < w0 + 300, 'Clear removes it')
    vis = pg.evaluate('''() => ['map', 'globe', 'labels', 'mini', 'gmini', 'minicap', 'minisize'].map((i) => document.getElementById(i).offsetWidth > 0)''')
    check(vis == [False, True, True, False, False, False, False], f'the globe takes the map\'s place; the noise globe is hidden (ng=0): {vis}')
    dis = pg.evaluate('''() => ['size', 'draw', 'fillk', 'span', 'soft', 'trunc', 'pause', 'teleport', 'zin'].map((i) => document.getElementById(i).disabled)''')
    check(dis == [False, False, True, False, False, False, False, False, False], f'Fill is off on the globe; Region size (its level) and the rest work: {dis}')
    # the Fill buttons on the globe: Nearest pressed, its title says it is the only order, the others disabled
    fb = pg.evaluate(FB)
    check(on(fb) == ['Nearest'] and fb[0][3] == 'The globe has only this order' and not fb[0][2] and all(x[2] for x in fb[1:]), f'the Fill buttons on the globe: pressed {on(fb)}, disabled {[x[0] for x in fb if x[2]]}, title {fb[0][3]!r}')
    # F on the globe: the fill toast says the globe has one order, and nothing changes
    f0 = (pg.url, pg.evaluate(FB), g()['rot']); pg.keyboard.press('f'); pg.wait_for_timeout(100)
    toast = pg.evaluate("(() => { const e = document.getElementById('filltoast'); return [e.textContent, e.classList.contains('on')]; })()")
    check(toast == ['Fill: Nearest (the globe’s only order)', True] and (pg.url, pg.evaluate(FB), g()['rot']) == f0, f'F on the globe shows {toast} and changes nothing')
    txt = pg.inner_text('#stats'); check('This view' in txt and 'Generated' in txt and 'Centre:' not in txt, f'the map\'s readout on the globe: {txt[:60]!r}...')
    check('layout=globe' in pg.url and 'rot=' in pg.url, 'the link carries the globe and its view')
    check(abs(s['zoomPct'] - 100) < 2, f"the globe starts at 100%: {s['zoomPct']:.1f}")
    # zoom buttons and keys
    pg.click('#zin'); pg.wait_for_timeout(1000); z1 = v()['zoomPct']; check(abs(z1 - 150) < 3, f'+ zooms the globe by 1.5: {z1:.0f}%')
    pg.keyboard.press('-'); pg.wait_for_timeout(1000); check(abs(v()['zoomPct'] - 100) < 3, f"the - key zooms back: {v()['zoomPct']:.0f}%")
    # arrow key, held: a continuous turn
    r0 = g()['rot']; pg.keyboard.down('ArrowLeft'); pg.wait_for_timeout(300); r1 = g()['rot']; pg.wait_for_timeout(300); r2 = g()['rot']; pg.keyboard.up('ArrowLeft')
    pg.wait_for_timeout(200); r3 = g()['rot']; pg.wait_for_timeout(200)
    check(r1 != r0 and r2 != r1 and g()['rot'] == r3, 'an arrow key turns the globe while held, and stops when released')
    # teleport
    pg.keyboard.press('t'); pg.wait_for_timeout(200); r4 = g()['rot']
    check(max(abs(a - b) for a, b in zip(r4, r3)) > 0.05, 'T teleports the globe')
    pg.wait_for_function(f'{G}.drawn >= 50', timeout=120000)
    # Conv off and on again on the globe mid-fill, with Conv alone (so the cells keep their previews, not decoded at
    # once, which on a fast GPU leaves only a few showing a preview at any moment): a teleport to cells not made yet,
    # switched once at least 50 of them show a preview (the table's PREVIEW bits, less those of cells off screen held
    # before the teleport) and some are still to come. No cell goes black (the cells in view stay put, so the cells drawn
    # never fall), and no cell is previewed twice (a preview's other colouring is drawn from its tier, TOTHER, while that
    # holds it): from the quiet view before the teleport to the end, previews rise by at most the cells in view, one value
    # throughout. Previewed again, the 50 or more showing a preview at the switch would push it past that.
    PV = "(() => { const T = __tiles.globe.table, w = T.words; let n = 0; for (let o = 1; o < w.length; o += T.rec) n += w[o] & 1; return n; })()"
    pg.evaluate("document.querySelector('details').open = true")  # the decoders' toggles
    pg.wait_for_function(f'{V}.left === 0', timeout=180000)
    pg.click('.dtog[data-d="taef2"]'); pg.wait_for_timeout(700); pg.wait_for_function(f'{V}.left === 0', timeout=180000)  # TAEF2 off: the view's decodes back to latents first
    p0, pv0 = g()['previews'], pg.evaluate(PV); pg.keyboard.press('t')
    try: pg.wait_for_function(f'{PV} - {pv0} >= 50 && {G}.left > 0', polling=50, timeout=60000); ready = True
    except Exception: ready = False
    pg.evaluate("() => { const w = window.__cw = { fell: 0, frames: 0, last: __globe.drawn, iv: [] }; (function f() { if (w.stop) return; const s = __globe; w.fell = Math.max(w.fell, w.last - s.drawn); w.last = s.drawn; if (!w.iv.includes(s.inView)) w.iv.push(s.inView); w.frames++; requestAnimationFrame(f); })(); }")
    pv = pg.evaluate(PV) - pv0; pg.click('.dtog[data-d="conv"]'); pg.wait_for_timeout(600); raw = pressed('.dtog[data-d="conv"]'); pg.click('.dtog[data-d="conv"]'); pg.wait_for_timeout(1500)
    check(ready and pv >= 50, f"Conv switched mid-fill: {pv} cells in view showed a preview (50 or more needed, with more still to come)")
    w = pg.evaluate('() => { __cw.stop = true; return __cw; }')
    check(raw == 'false' and pressed('.dtog[data-d="conv"]') == 'true' and w['fell'] == 0 and w['frames'] > 10, f"Conv off and on mid-fill: no cell goes black ({w['frames']} frames, cells drawn fell by at most {w['fell']}; cells in view {w['iv']})")
    pg.wait_for_function(f'{V}.left === 0', timeout=180000); s = g()
    check(w['iv'] == [s['inView']] and s['previews'] - p0 <= s['inView'], f"and no cell is previewed again: {s['previews'] - p0} previews for {s['inView']} cells in view (in view through the switch: {w['iv']})")
    pg.click('.dtog[data-d="taef2"]')
    pg.wait_for_function(f'{V}.left === 0', timeout=180000)
    # pause, by its button
    pg.click('#pause'); pg.wait_for_timeout(1500); m0 = g()['made']; pg.keyboard.press('t'); pg.wait_for_timeout(2500); m1 = g()['made']
    check(m1 == m0 and v()['held'] and 'paused' in pg.inner_text('#stats'), f'the Pause button holds the globe: {m0} -> {m1} made, readout says paused')
    pg.click('#pause'); pg.wait_for_function(f'{G}.made > {m1}', timeout=60000); check(True, 'Pause again resumes')
    # seed: next
    e0 = g()['epoch']; pg.evaluate("document.querySelector('details').open = true"); pg.click('#nnext'); pg.wait_for_timeout(300)
    check(g()['epoch'] > e0, 'a new noise seed makes the globe again')
    # morphing: four stops
    rng = pg.evaluate("() => { const s = document.getElementById('span'); return [s.min, s.max, s.value]; }")
    check(rng[:2] == ['0', '3'], f'Morphing has four stops on the globe: {rng}')
    e1 = g()['epoch']; pg.evaluate("() => { const s = document.getElementById('span'); s.value = 3; s.dispatchEvent(new Event('input')); }"); pg.wait_for_timeout(2500)
    check(g()['epoch'] > e1 and '8 tiles' in pg.inner_text('#spanv') and 'gspan=8' in pg.url, f"Morphing at its last stop: {pg.inner_text('#spanv')!r}, globe made again")
    # decoders: TAEF2 off leaves Conv alone (FLUX.2 keeps its state, idle)
    pg.wait_for_function(f'{V}.left === 0', timeout=180000); fx = pressed('.dtog[data-d="flux2"]')
    pg.click('.dtog[data-d="taef2"]')
    check(pressed('.dtog[data-d="conv"]') == 'true' and pressed('.dtog[data-d="taef2"]') == 'false' and pressed('.dtog[data-d="flux2"]') == fx and pg.evaluate('__lab.options.decoder') == 'taef2', f'only Conv decodes; FLUX.2 stays pressed={fx}, the decoder TAEF2')
    pg.wait_for_timeout(500); m2 = g()['made']; pg.keyboard.press('t'); pg.wait_for_timeout(4000); s = g()
    check(s['made'] == m2 and s['drawn'] >= 30, f"Conv alone: latents only ({s['drawn']} drawn, none decoded)")
    # Conv alone, far out (more than 256 tiles in view): every tile still gets its latent
    pg.keyboard.press('-'); pg.keyboard.press('-'); pg.wait_for_timeout(1500)
    try: pg.wait_for_function(f'{V}.left === 0 && {V}.viewTotal > 300', timeout=90000); ok = True
    except Exception: ok = False
    check(ok, f"Conv alone, far out: all {v()['viewTotal']} tiles in view get a latent ({v()['left']} to go)")
    # Conv alone: a new seed makes the latents shown again (no stale tiles)
    p0 = g()['previews']; n0 = v()['viewTotal']; pg.click('#nnext'); pg.wait_for_timeout(500)
    try: pg.wait_for_function(f'{G}.previews >= {p0} + 0.9 * {n0} && {V}.left === 0', timeout=90000); ok = True
    except Exception: ok = False
    check(ok, f"Conv alone: a new seed remakes the latents in view ({g()['previews'] - p0} of {n0})")
    pg.keyboard.press('+'); pg.keyboard.press('+'); pg.wait_for_timeout(1200)
    pg.click('.dtog[data-d="taef2"]'); pg.wait_for_function(f'{G}.made > {m2}', timeout=120000); check(True, 'TAEF2 back on: tiles are decoded again')
    # the noise globe: hidden here by ng=0 (its noise is under the tiles already); shown, it steers the class it names, and
    # the link drops ng (shown is the default)
    N = 'window.__noise'
    pg.wait_for_function(f'{V}.left === 0', timeout=180000); e2 = g()['epoch']; pg.click('#ngon')
    pg.wait_for_function(f'{N} && {N}.shown && {N}.tiles >= 20', timeout=120000); pg.wait_for_timeout(600)
    cap = pg.inner_text('#minicap'); code = pg.inner_text('#ngcode'); txt = pg.inner_text('#stats')
    check(g()['epoch'] == e2 and 'drag to spin' in cap and '% of ' in cap and 'variation' in cap and 'ng=' not in pg.url, f'the noise globe shows without making tiles again: caption {cap!r}, link')
    check('0, 0, 0' in code, f'its code shows in Advanced: {code!r}')
    mb = pg.locator('#gmini').bounding_box(); mx, my = mb['x'] + mb['width'] / 2, mb['y'] + mb['height'] / 2
    def spin(dx=6, dy=-3):
        pg.mouse.move(mx, my); pg.mouse.down()
        for k in range(10): pg.mouse.move(mx + dx * k, my + dy * k)
        pg.wait_for_timeout(150); pg.mouse.up()
    pg.wait_for_function(f'{V}.left === 0', timeout=180000); n0 = pg.evaluate(N); e3 = g()['epoch']; spin(); pg.wait_for_timeout(400); n1 = pg.evaluate(N); s = g()
    check(len(n1['spun']) >= 1 and s['epoch'] == e3 and 0 < s['stale'] < s['madeCells'], f"a spin turns the named class's noise only ({list(n1['spun'])}) and remakes its tiles only: {s['stale']} of {s['madeCells']}")
    pg.wait_for_timeout(1300)  # the link follows within a second
    check(n1['view'] != n0['view'] and '0, 0, 0' not in pg.inner_text('#ngcode') and 'nc=' in pg.url, f"the small globe turns, its code and the link follow: {pg.inner_text('#ngcode')!r}")
    n2 = n1  # (a Shift-spin once turned every class's noise: gone, a spin turns the named class's only)
    v0 = n2['view']; pg.mouse.move(cx, cy); pg.mouse.down(); pg.mouse.move(cx + 80, cy + 30, steps=8); pg.wait_for_timeout(150); pg.mouse.up(); pg.wait_for_timeout(300); n3 = pg.evaluate(N)
    check(n3['view'] == v0 and max(abs(a - b) for a, b in zip(n3['front'], n3['centre'])) < 1e-3, "turning the class globe leaves the noise globe still, facing the centre's noise")
    # M is the minimap's key: the noise globe stays
    pg.keyboard.press('m'); pg.wait_for_timeout(200); h = pg.evaluate("document.getElementById('gmini').offsetWidth"); pg.keyboard.press('m'); pg.wait_for_timeout(200)
    check(h > 0 and pg.get_attribute('#ngon', 'aria-pressed') == 'true', 'M leaves the noise globe showing; its button is pressed')
    pg.wait_for_timeout(1500); url = pg.url; rot = g()['rot']  # the link follows the view within a second

    # back to All classes: its tiles are still there
    pg.click('.lbtn[data-l="all"]'); pg.wait_for_timeout(1500); s = v()
    check(s['layout'] == 'all' and s['made'] >= flat_made and pg.evaluate("document.getElementById('map').offsetWidth") > 0, f"back on All classes with its tiles kept: {s['made']} made (was {flat_made})")
    check(not pg.evaluate("document.getElementById('size').disabled || document.getElementById('draw').disabled"), 'Region size and Draw work again')
    check(shown('pathwin'), 'the drawn path and its window are back'); pg.click('#pathclear')
    q = dict(kv.split('=') for kv in pg.url.split('?')[1].split('&'))
    check(q.get('layout') == 'all' and 'x' in q and abs(float(q['zoom']) - 84) < 1, f"the link is the flat map's again: layout {q.get('layout')}, zoom {q.get('zoom')}")
    # quick toggles: one draw loop, not two (frames per second stay at the screen's rate)
    for l in ('globe', 'all', 'globe', 'all', 'globe'): pg.click(f'.lbtn[data-l="{l}"]')
    pg.wait_for_function(f'{G}.on', timeout=60000)
    pg.evaluate('window.__ticks = 0; (function t() { window.__ticks++; requestAnimationFrame(t); })()')
    f0, t0 = g()['frames'], pg.evaluate('window.__ticks')
    for i in range(40): pg.mouse.move(600 + 20 * (i % 2), 400); pg.wait_for_timeout(25)  # the pointer moves, so the globe draws at full rate
    d, n = g()['frames'] - f0, pg.evaluate('window.__ticks') - t0
    check(pg.evaluate(f'{G}.on') and v()['layout'] == 'globe' and 0.5 * n <= d <= 1.3 * n + 2, f'quick layout toggles end on the globe with one draw loop ({d} globe frames in {n} screen frames)')
    pg.click('.lbtn[data-l="all"]'); pg.wait_for_timeout(800)
    pg.wait_for_function(f'{V}.left === 0', timeout=180000); check(True, 'the flat view completes (made again after the seed change)')
    # the noise globe on the flat map: beside the minimap; a spin makes the map again; its spins came along from the globe
    pos = pg.evaluate("() => ['mini', 'gmini'].map((i) => { const r = document.getElementById(i).getBoundingClientRect(); return [Math.round(r.left), Math.round(r.width)]; })")
    check(pos[0][1] > 0 and pos[1][1] > 0 and pos[1][0] >= pos[0][0] + pos[0][1], f'on the flat map the noise globe sits beside the minimap: {pos}')
    nf = pg.evaluate(N); check(nf['spun'].keys() == n2['spun'].keys(), 'the spun classes are the same in every layout')
    pg.wait_for_function(f'{N}.tiles >= 20', timeout=120000)
    mb = pg.locator('#gmini').bounding_box(); mx, my = mb['x'] + mb['width'] / 2, mb['y'] + mb['height'] / 2
    pg.wait_for_timeout(900); k4 = pg.evaluate(N)['key']; e4 = v()['epoch']; m4 = v()['made']; spin(); pg.wait_for_timeout(900); nf2 = pg.evaluate(N); s4 = v()
    check(k4 and nf2['key'] == k4,'a spin keeps the noise globe\'s own tiles (none is made again)')
    check(s4['epoch'] == e4 and 0 < s4['spunTiles'] <= s4['tiles'] and len(nf2['spun']) >= len(nf['spun']) and nf2['view'] != nf['view'], f"a spin on the flat map turns its centre class's noise and marks only that class's tiles: {s4['spunTiles']} of {s4['tiles']} ({pg.inner_text('#minicap').splitlines()[0]!r})")
    pg.wait_for_function(f'{V}.made > {m4}', timeout=60000); check(True, 'and those tiles are made again')
    pg.wait_for_function(f'{V}.left === 0', timeout=180000)
    pg.keyboard.press('n'); pg.wait_for_timeout(500)  # N: the noise globe's key
    check(pg.evaluate("document.getElementById('gmini').offsetWidth") == 0 and 'ng=0' in pg.url and 'Centre:' not in pg.inner_text('#stats'), 'off again: no noise globe, no readout line, ng=0 in the link')
    pg.wait_for_function(f'{V}.left === 0', timeout=180000)
    # Conv alone on the flat map: a new seed makes the latents shown again (no stale tiles)
    pg.click('.dtog[data-d="taef2"]'); pg.wait_for_timeout(500); s = v(); p0, n0 = s['previews'], s['viewTotal']; pg.click('#nnext')
    try: pg.wait_for_function(f'{V}.previews >= {p0} + 0.9 * {n0}', timeout=60000); ok = True
    except Exception: ok = False
    check(ok, f"Conv alone on the flat map: a new seed remakes the latents in view ({v()['previews'] - p0} of {n0})")
    pg.click('.dtog[data-d="taef2"]'); pg.wait_for_function(f'{V}.left === 0', timeout=180000)
    # and to the globe again: its place is kept
    pg.click('.lbtn[data-l="globe"]'); pg.wait_for_function(f'{G}.on', timeout=60000); pg.wait_for_timeout(300)
    check(max(abs(a - b) for a, b in zip(g()['rot'], rot)) < 1e-6, 'the globe is where it was left')

    # a globe link opens on the globe, at its view
    pg2 = c.new_page(); pg2.on('pageerror', lambda e: errors.append(str(e))); pg2.goto(url, wait_until='load')
    pg2.wait_for_function(f'{G} && {G}.on && {G}.drawn >= 30', timeout=180000)
    check(max(abs(a - b) for a, b in zip(pg2.evaluate(f'{G}.rot'), rot)) < 1e-3, 'a globe link opens on the globe at its view')
    pg2.close()
    # Decoders: three independent toggles, each with its own pressed state, a pressed one marked with a tick; by default
    # all three on (Conv, TAEF2 decoding, FLUX.2 refining close in), FLUX.2 marked pending ('…', not a tick) until its
    # decoder is loaded. Where the full decoder is not available (its files blocked), FLUX.2 is disabled and shown off.
    TOG = "[...document.querySelectorAll('.dtog')].map((b) => [b.dataset.d, b.getAttribute('aria-pressed'), b.disabled, getComputedStyle(b, '::before').content])"
    pgd = c.new_page(); pgd.goto(URL.split('?')[0] + '?nf=0&n=1', wait_until='load'); pgd.wait_for_function(f'{V} && {V}.made > 0', timeout=180000)
    st = pgd.evaluate(TOG); pgd.close()
    check([s[:3] for s in st] == [['conv', 'true', False], ['taef2', 'true', False], ['flux2', 'true', False]] and all('✓' in s[3] for s in st), f'the decoders by default: all three on and ticked (FLUX.2 on looks on, loaded or not): {st}')
    # FLUX.2 on but its decoder not loaded looks on (ticked), marked pending (data-pending): at the default view (it
    # loads only where a view draws 256 px) it is pressed, not busy, and its title and the line under the decoders
    # (#dechelp) say it loads when you zoom in. At 140 px a tile, where refining starts: busy while it loads (aria-busy
    # seen true), then loaded (__lab.full.loaded), no longer pending or busy, and the line no longer speaks of loading.
    FX = "(() => { const b = document.querySelector('.dtog[data-d=flux2]'); return [b.getAttribute('aria-pressed'), b.hasAttribute('data-pending'), b.getAttribute('aria-busy'), getComputedStyle(b, '::before').content, b.title, __lab.full.loaded, document.getElementById('dechelp').textContent]; })()"
    pgd = c.new_page(); pgd.on('pageerror', lambda e: errors.append(str(e))); pgd.goto(URL.split('?')[0] + '?nf=0&n=1', wait_until='load'); pgd.wait_for_function(f'{V} && {V}.left === 0 && {V}.made > 0', timeout=180000)
    st = pgd.evaluate(FX); pgd.close()
    check(st[0] == 'true' and st[1] and st[2] != 'true' and '✓' in st[3] and 'loads when you zoom in' in st[4] and not st[5] and 'Zoom in close and FLUX.2 loads' in st[6], f'FLUX.2 at the default view: pressed, ticked, pending, not loaded: {st[:4]}, title …{st[4][-40:]!r}, loaded {st[5]}, line {st[6]!r}')
    BUSY = "window.__busy = []; new MutationObserver((ms) => { for (const m of ms) if (m.target.dataset && m.target.dataset.d === 'flux2') window.__busy.push(m.target.getAttribute('aria-busy')); }).observe(document, { subtree: true, attributes: true, attributeFilter: ['aria-busy'] });"
    pgd = c.new_page(); pgd.on('pageerror', lambda e: errors.append(str(e))); pgd.add_init_script(BUSY); pgd.goto(URL.split('?')[0] + '?layout=all&nf=0&mini=0&zoom=140', wait_until='load')
    pgd.wait_for_function('window.__lab && __lab.full.loaded', polling=200, timeout=300000); pgd.wait_for_timeout(500)
    st = pgd.evaluate(FX); busy = pgd.evaluate('window.__busy'); pgd.close()
    check('true' in busy and st[0] == 'true' and not st[1] and st[2] != 'true' and '✓' in st[3] and 'load' not in st[4].lower() and 'loads' not in st[6], f'FLUX.2 at 140 px a tile: busy while it loads (aria-busy {busy}), then loaded: {st[:4]}, title …{st[4][-40:]!r}, line {st[6]!r}')
    # TAEF2 off, with FLUX.2 on (the default): Conv alone. FLUX.2 is not made the decoder (no GET of its weights, the lab's
    # decoder stays TAEF2) and keeps its pressed state, idle (its title says so); a pan brings new tiles that get latents
    # only (no decode), and nothing dims. TAEF2 on again: decoding resumes and the view completes.
    pgd = c.new_page(); got = []; pgd.on('pageerror', lambda e: errors.append(str(e)))
    pgd.route('**/vae_dec.bin*', lambda r: (got.append(r.request.method), r.abort() if r.request.method == 'GET' else r.continue_()))
    pgd.goto(URL.split('?')[0] + '?nf=0&n=1&zoom=40', wait_until='load'); pgd.bring_to_front(); pgd.mouse.move(5, 5)
    pgd.wait_for_function(f'{V} && {V}.left === 0 && {V}.made > 0', timeout=180000); pgd.evaluate("document.querySelector('details').open = true")
    FXP = "document.querySelector('.dtog[data-d=flux2]').getAttribute('aria-pressed')"
    fx0, m0, p0 = pgd.evaluate(f'[{FXP}, {V}.made, {V}.previews]')
    pgd.click('.dtog[data-d="taef2"]'); pgd.keyboard.down('ArrowRight'); pgd.wait_for_timeout(500); pgd.keyboard.up('ArrowRight'); pgd.wait_for_timeout(4000)
    s = pgd.evaluate(f"[{FXP}, document.querySelector('.dtog[data-d=taef2]').getAttribute('aria-pressed'), __lab.options.decoder, {V}.made, {V}.previews, {V}.dimmed[0], document.querySelector('.dtog[data-d=flux2]').title]")
    check('GET' not in got and fx0 == 'true' and s[0] == 'true' and s[1] == 'false' and s[2] == 'taef2' and s[3] == m0 and s[4] > p0 and s[5] == 0 and 'idle' in s[6].lower(),
          f"TAEF2 off with FLUX.2 on: decoder {s[2]}, FLUX.2's weights requested {got.count('GET')} times, FLUX.2 pressed {fx0} -> {s[0]} (title …{s[6][-45:]!r}); after a pan {s[3] - m0} decoded, {s[4] - p0} latents, {s[5]} dimmed")
    pgd.click('.dtog[data-d="taef2"]')
    try: pgd.wait_for_function(f'{V}.made > {s[3]} && {V}.left === 0', timeout=180000); ok = True
    except Exception: ok = False
    check(ok and 'GET' not in got, f"TAEF2 on again: decoding resumes ({pgd.evaluate(f'{V}.made') - s[3]} decoded, {pgd.evaluate(f'{V}.left')} left)")
    pgd.close()
    # The panel never scrolls sideways: its scrolling box is no wider inside than it shows, and nothing in it ends past its
    # content edge (1 px). Asked in each state below.
    RAIL = """() => { const r = document.querySelector('.railbody'), b = r.getBoundingClientRect(), right = b.left + r.clientLeft + r.clientWidth - parseFloat(getComputedStyle(r).paddingRight), bad = [];
        for (const e of r.querySelectorAll('*')) { const q = e.getBoundingClientRect(); if (q.width > 0 && q.right > right + 1) bad.push(`${e.tagName.toLowerCase()}${e.id ? '#' + e.id : ''} +${Math.round(q.right - right)}`); }
        return [r.scrollWidth, r.clientWidth, bad.slice(0, 4)]; }"""
    def rail(pr, what):
        sw, cw, bad = pr.evaluate(RAIL); check(sw <= cw and not bad, f'the panel fits ({what}): scroll width {sw} of {cw}, past its edge: {bad}')
    # The screen shows only what the decoders on make. A filled view (the flat map; the globe), TAEF2 off: once the fill is
    # done, no tile in view is drawn from a decode (each shows its latent: PREVIEW, and none of the decodes' sizes, 64 px and up, held),
    # none dimmed meanwhile, FLUX.2's weights never asked for. TAEF2 on: the view is decoded again. [tiles in view, drawn
    # from a decode, refined] from the stores' tables (bits: PREVIEW 1, REFINED 4).
    DECF = """(() => { const F = __tiles.flat, on = F.onScreen, big = F.tiers.slice(2, 5), seen = new Set(); let n = 0, d = 0, r = 0;
        for (const T of F.tiers.slice(0, 5)) for (const k of T.keys()) if (!seen.has(k) && (!on || on(k))) { seen.add(k); n++;
            if (!F.table.flagOf(k, 1) || big.some((t) => t.has(k))) d++; if (F.table.flagOf(k, 4)) r++; } return [n, d, r]; })()"""
    DECG = """(() => { const S = __tiles.globe, on = S.onScreen, big = S.tiers.slice(2, 5); let n = 0, d = 0, r = 0;
        for (const c of S.tiers[0].keys()) if (!on || on(c)) { n++; if (!S.table.flagOf(c, 1) || big.some((t) => t.has(c))) d++; if (S.table.flagOf(c, 4)) r++; } return [n, d, r]; })()"""
    DIMMAX = "window.__dm = 0; setInterval(() => { const o = window.__globe && __globe.on ? __globe : window.__v2; if (o) __dm = Math.max(__dm, o.dimmed[0]); }, 50);"
    for what, q, V_, DEC in [('the flat map', '', V, DECF), ('the globe', '&layout=globe', G, DECG)]:
        pgd = c.new_page(); got = []; pgd.on('pageerror', lambda e: errors.append(str(e)))
        pgd.route('**/vae_dec.bin*', lambda r: (got.append(r.request.method), r.continue_()))
        pgd.goto(URL.split('?')[0] + '?nf=0&n=1' + q, wait_until='load'); pgd.bring_to_front(); pgd.mouse.move(5, 5)
        pgd.wait_for_function(f'{V_} && {V_}.left === 0 && {V_}.made > 20', timeout=180000); d0 = pgd.evaluate(DEC); g0 = pgd.evaluate('__lab.generated')
        pgd.evaluate(DIMMAX); pgd.evaluate("document.querySelector('.dtog[data-d=taef2]').click()"); pgd.wait_for_timeout(700)
        pgd.wait_for_function(f'{V_}.left === 0', timeout=180000); pgd.wait_for_timeout(500); d1, dm, g1 = pgd.evaluate(DEC), pgd.evaluate('__dm'), pgd.evaluate('__lab.generated')
        check(d0[1] == d0[0] > 20 and d1[0] > 20 and d1[1] == 0 and dm == 0 and 'GET' not in got,
              f"{what}, TAEF2 off: tiles in view drawn from a decode {d0[1]} of {d0[0]} -> {d1[1]} of {d1[0]} once filled; at most {dm} dimmed; FLUX.2's weights requested {got.count('GET')} times")
        # a decoder change keeps the latents (the lab's 1,024 cover the view): the refill runs the generator for almost none
        check(g1 - g0 <= 0.05 * d1[0], f'{what}, TAEF2 off: the latents kept, {g1 - g0} generator runs for {d1[0]} tiles in view')
        pgd.evaluate("document.querySelector('.dtog[data-d=taef2]').click()"); pgd.wait_for_timeout(700)
        pgd.wait_for_function(f'{V_}.left === 0', timeout=180000); pgd.wait_for_timeout(500); d2, dm, g2 = pgd.evaluate(DEC), pgd.evaluate('__dm'), pgd.evaluate('__lab.generated'); pgd.close()
        check(d2[1] == d2[0] > 20 and dm == 0, f'{what}, TAEF2 on again: {d2[1]} of {d2[0]} drawn from a decode; at most {dm} dimmed')
        check(g2 - g1 <= 0.05 * d2[0], f'{what}, TAEF2 on again: decoded from the kept latents, {g2 - g1} generator runs for {d2[0]} tiles in view')
    # More tiles in view than latents kept (zoom 25: ~1,100 of 1,024): a decoder toggle makes again only those beyond the
    # pool (lab.js: latentPass; plain LRU would evict, at each miss, the latent wanted next, and remake every tile).
    pgd = c.new_page(); pgd.on('pageerror', lambda e: errors.append(str(e)))
    pgd.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&mini=0&zoom=25', wait_until='load'); pgd.bring_to_front(); pgd.mouse.move(5, 5)
    pgd.wait_for_function(f'{V} && {V}.left === 0 && {V}.made > 20', timeout=180000); n, kp = pgd.evaluate(f'[{V}.viewTotal, __lab.latKeep]')
    for st in ('off', 'on'):
        g0 = pgd.evaluate('__lab.generated'); pgd.evaluate("document.querySelector('.dtog[data-d=taef2]').click()"); pgd.wait_for_timeout(700)
        pgd.wait_for_function(f'{V}.left === 0', timeout=180000); pgd.wait_for_timeout(500); g = pgd.evaluate('__lab.generated') - g0
        check(n > kp and g <= n - kp + 0.05 * n, f'zoom 25, TAEF2 {st}: {g} generator runs for {n} tiles in view ({kp} latents kept at most)')
    pgd.close()
    # FLUX.2 off at close zoom (140 px a tile, where it refines; needs the local vae_dec files): the tiles it refined go back
    # to TAEF2's decode (none in view REFINED once filled, every one decoded), none dimmed.
    if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vae_dec.bin')): print('skip FLUX.2 off: no local vae_dec.bin')
    else:
        pgd = c.new_page(); pgd.on('pageerror', lambda e: errors.append(str(e))); pgd.goto(URL.split('?')[0] + '?layout=all&nf=0&n=1&mini=0&zoom=140', wait_until='load')
        pgd.bring_to_front(); pgd.mouse.move(5, 5)
        pgd.wait_for_function(f'window.__tiles && __tiles.flat && {DECF}[2] >= 3', polling=500, timeout=400000); d0 = pgd.evaluate(DECF)
        pgd.evaluate("document.querySelector('details').open = true"); rail(pgd, '1200 px, FLUX.2 ticked')
        pgd.evaluate(DIMMAX); pgd.evaluate("document.querySelector('.dtog[data-d=flux2]').click()"); pgd.wait_for_timeout(700)
        pgd.wait_for_function(f'{V}.left === 0', timeout=180000); pgd.wait_for_timeout(500); d1, dm = pgd.evaluate(DECF), pgd.evaluate('__dm'); pgd.close()
        check(d0[2] >= 3 and d1[2] == 0 and d1[1] == d1[0] and dm == 0, f'FLUX.2 off at 140 px a tile: refined tiles in view {d0[2]} -> {d1[2]}, decoded {d1[1]} of {d1[0]}; at most {dm} dimmed')
        # The FLUX.2 weights' GET held while a load asked for aloud (setOptions: decoder flux2) is under way and a quiet one
        # (loadFull, as refining asks in the background) comes too: the loud load's steps still show in #status.
        SAY = """() => { const seen = window.__say = [], st = document.getElementById('status');
            new MutationObserver(() => seen.push(st.textContent)).observe(st, { childList: true, characterData: true, subtree: true });
            window.__sayDone = false; __lab.setOptions({ decoder: 'flux2' }).finally(() => { window.__sayDone = true; });
            setTimeout(() => __lab.loadFull().catch(() => {}), 300); }"""
        cs = b.new_context(service_workers='block', viewport={'width': 1000, 'height': 700}); pgd = cs.new_page(); pgd.on('pageerror', lambda e: errors.append(str(e))); held = []
        pgd.route('**/vae_dec.bin*', lambda r: held.append(r) if r.request.method == 'GET' else r.continue_())
        pgd.goto(URL.split('?')[0] + '?nf=0&n=1&flux=0', wait_until='load'); pgd.wait_for_function(f'{V} && {V}.made > 0', timeout=180000)
        pgd.evaluate(SAY); pgd.wait_for_timeout(1500); nh = len(held)
        for r in held: r.continue_()
        pgd.unroute('**/vae_dec.bin*'); pgd.wait_for_function('window.__sayDone', timeout=300000); seen = pgd.evaluate('window.__say'); cs.close()
        check(nh == 1 and any('Starting the FLUX.2 decoder' in s for s in seen), f"a quiet FLUX.2 load during a loud one leaves its messages: {nh} GET held; shown {list(dict.fromkeys(s[:40] for s in seen if s))}")
    # (a 404, the servers' own no: a check that cannot be made counts as maybe there, lab.js fullDecoderAt)
    pgd = c.new_page(); pgd.route('**/vae_dec.json*', lambda r: r.fulfill(status=404)); pgd.goto(URL.split('?')[0] + '?nf=0&n=1', wait_until='load'); pgd.wait_for_function(f'{V} && {V}.made > 0', timeout=180000)
    st = pgd.evaluate(TOG)
    check([s[:3] for s in st] == [['conv', 'true', False], ['taef2', 'true', False], ['flux2', 'false', True]] and '✓' not in st[2][3], f'FLUX.2 not available: disabled and shown off, no tick: {st}')
    # a decoder click there does not write FLUX.2 off into the link (flux is the reader's choice only: none here, so a
    # machine that has FLUX.2 opens the link with it on), shows FLUX.2 off and does not switch to it
    for _ in range(2): pgd.evaluate("document.querySelector('.dtog[data-d=conv]').click()"); pgd.wait_for_timeout(400)
    fx = (re.search(r'[?&]flux=(\d)', pgd.url) or [None, None])[1]; st2 = pgd.evaluate(TOG)[2][1]; dec = pgd.evaluate('window.__lab.options.decoder'); pgd.close()
    check(fx != '0' and st2 == 'false' and dec == 'taef2', f'FLUX.2 not available, Conv off and on: the link does not say FLUX.2 off (flux={fx}), FLUX.2 shows pressed={st2}, decoder {dec}')
    # The panel never scrolls sideways (rail, above), at 1200 px and at a phone's 390 px. States: the noise globe on (its
    # Noise row), Advanced open, Draw on, Use more GPU memory on with a 70-letter GPU name, the globe (its Fill buttons,
    # all but Nearest disabled), TAEF2 off (FLUX.2 idle); then FLUX.2 not available with the GPU line's longest form (four screenfuls
    # refused). (FLUX.2 ticked: above, at 140 px a tile.)
    for w, h in ((1200, 900), (390, 844)):
        cr = b.new_context(service_workers='block', viewport={'width': w, 'height': h}); pr = cr.new_page(); pr.on('pageerror', lambda e: errors.append(str(e)))
        pr.goto(URL.split('?')[0] + '?n=1', wait_until='load'); pr.wait_for_function(f'{V} && {V}.made > 0', timeout=180000)
        pr.wait_for_function("!document.getElementById('minicap').hidden", timeout=180000); rail(pr, f'{w} px, noise globe on')
        pr.evaluate("document.querySelector('details').open = true"); rail(pr, f'{w} px, Advanced open')
        pr.evaluate("document.getElementById('draw').click()"); rail(pr, f'{w} px, Draw on'); pr.evaluate("document.getElementById('draw').click()")
        pr.evaluate("__lab.gpuName = 'W'.repeat(70); document.getElementById('bigmem').click()"); pr.wait_for_function("__v2.mem.on && document.getElementById('gpu').textContent.includes('WWWW')", timeout=60000)
        rail(pr, f'{w} px, more GPU memory, a 70-letter GPU name')
        pr.evaluate("document.querySelector('.lbtn[data-l=globe]').click()"); pr.wait_for_function(f'{G} && {G}.on', timeout=180000); pr.wait_for_timeout(500); rail(pr, f'{w} px, the globe')
        pr.evaluate("document.querySelector('.dtog[data-d=taef2]').click()"); pr.wait_for_timeout(300); rail(pr, f'{w} px, the globe, TAEF2 off'); pr.close()
        pr = cr.new_page(); pr.route('**/vae_dec.json*', lambda r: r.fulfill(status=404)); pr.goto(URL.split('?')[0] + '?nf=0&n=1&mem=1&capmb=300', wait_until='load')
        pr.wait_for_function(f'{V} && {V}.made > 0', timeout=180000); pr.evaluate("document.querySelector('details').open = true"); pr.wait_for_timeout(300)
        rail(pr, f"{w} px, FLUX.2 not available, the GPU line {pr.evaluate('document.getElementById(`gpu`).textContent')[-40:]!r}"); cr.close()
    # the minimap: a dragged rectangle (of the map's shape) becomes the view; a click goes there; M or its button hides it
    pg3 = c.new_page(); pg3.on('pageerror', lambda e: errors.append(str(e))); pg3.goto(URL + '?flux=0', wait_until='load')
    pg3.wait_for_function(f'{V} && {V}.viewTotal > 20 && {V}.left === 0 && window.__path', timeout=180000)
    mb, cb = pg3.locator('#mini').bounding_box(), pg3.locator('#map').bounding_box(); A = cb['width'] / cb['height']
    at = lambda u, w: (mb['x'] + u * mb['width'], mb['y'] + w * mb['height'])
    pg3.mouse.move(*at(0.3, 0.3)); pg3.mouse.down(); pg3.mouse.move(*at(0.4, 0.32), steps=4); pg3.mouse.move(*at(0.5, 0.33), steps=4); pg3.mouse.up()
    pg3.wait_for_timeout(1500); x1, y1, s1 = pg3.evaluate('window.__path.view'); w1 = cb['width'] / s1
    pg3.mouse.click(*at(0.5, 0.5)); pg3.wait_for_timeout(700); x0, y0, s0 = pg3.evaluate('window.__path.view')
    ex, ey = (x1 - x0) / w1, (y1 - y0) / w1  # the rectangle's centre from the minimap's, in rectangle widths
    check(abs(ex + 0.5) < 0.03 and abs(ey - (0.3 + 0.1 / A - 0.5) / 0.2) < 0.03, f'a rectangle dragged on the minimap becomes the view: centre {ex:.3f}, {ey:.3f} widths from the middle')
    check(abs(s0 / s1 - 1) < 1e-3 and s1 > 0, 'a click on the minimap goes there at the same zoom')
    shown = lambda: pg3.evaluate("document.getElementById('mini').offsetWidth") > 0
    pg3.keyboard.press('m'); pg3.wait_for_timeout(300); off = not shown() and pg3.get_attribute('#minion', 'aria-pressed') == 'false' and 'mini=0' in pg3.url
    pg3.click('#minion'); pg3.wait_for_timeout(300)
    check(off and shown() and pg3.get_attribute('#minion', 'aria-pressed') == 'true' and 'mini=' not in pg3.url, 'M hides the minimap (kept in the link); its button shows it again')
    pg3.close()
    # the names' font arrives late (Typekit blocked while the page loads and the names are first placed, then let through): the names are
    # placed again by the font's widths. Each view is compared with names_shots base (compare: its usual bounds) and with a clean load in
    # this run (same(): tight, since one pill at the wrong width moves a few dozen pixels, below compare's bounds). all-100 holds one
    # name; all-25 and endless-25 hold 14 and 9.
    # The classes' atlas is made again in the font a step a frame (map.html classAtlas, stepAtlas): its job was live for more than
    # one frame (__v2.atlases.ca.frames), no frame callback from the font's arrival until the names are placed again takes over
    # 33 ms (a loose backstop: two frames at 60 Hz; made in one go it took 31-45 ms at dpr 1, and 9-11 stepped), and the classes'
    # widths are then a clean load's (__v2.widths).
    FONT = "[...document.fonts].some((f) => f.family.includes('freight') && f.status === 'loaded')"
    RAF = """(() => { const raf = window.requestAnimationFrame.bind(window); window.__cb = [];
      window.requestAnimationFrame = (f) => raf((t) => { const t0 = performance.now(); try { f(t); } finally { if (window.__cbOn) window.__cb.push(performance.now() - t0); } }); })();"""
    typekit = re.compile(r'typekit\.net'); base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.names_shots', 'base')
    for nm_, q in [('all-100', 'zoom=100'), ('all-25', 'zoom=25'), ('endless-25', 'layout=endless&zoom=25')]:
        u = URL.split('?')[0] + '?flux=0&nf=0&n=1&' + q;
        pg5 = c.new_page(); pg5.goto(u, wait_until='load'); pg5.bring_to_front(); pg5.mouse.move(5, 5); pg5.wait_for_function(FLAT_READY, polling=100, timeout=180000)
        clean, _ = grab(pg5); wclean = pg5.evaluate('__v2.widths'); pg5.close()
        pg4 = c.new_page(); pg4.add_init_script(RAF); pg4.route(typekit, lambda r: r.abort()); pg4.goto(u, wait_until='load'); pg4.bring_to_front(); pg4.mouse.move(5, 5)
        pg4.wait_for_function(FLAT_READY, polling=100, timeout=180000); pg4.wait_for_timeout(3000)
        no_font = not pg4.evaluate(FONT)
        pg4.unroute(typekit)  # the page's <link> already failed: a new one asks again (a test-side action, not page code)
        pg4.evaluate('window.__cbOn = 1')
        pg4.evaluate("() => { const l = document.createElement('link'); l.rel = 'stylesheet'; l.href = 'https://use.typekit.net/diw5pgv.css?again'; document.head.append(l); }")
        pg4.evaluate("document.fonts.addEventListener('loadingdone', () => { window.__fontDone = 1; })")  # after the page's own listener
        pg4.wait_for_function(FONT, polling=100, timeout=60000); pg4.wait_for_function('window.__fontDone', polling=50, timeout=60000); pg4.wait_for_timeout(2000); pg4.evaluate('new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))'); pg4.wait_for_function(FLAT_READY, polling=100, timeout=180000)
        cb = pg4.evaluate('window.__cb'); wlate = pg4.evaluate('__v2.widths'); fr = pg4.evaluate('__v2.atlases && __v2.atlases.ca.frames')
        img, n_ = grab(pg4); pg4.close()
        ok, line = compare(img, n_, os.path.join(base, nm_), nm_ + ' late font'); ok2, m, f = same(img, clean)
        check(no_font and ok and ok2, f'{nm_}: the font arrives late and the names are placed again in it (fallback first: {no_font}): {line}; against a clean load: mean {m:.4f}, {f:.4%} of pixels over 24')
        check((fr or 0) > 1 and cb and max(cb) <= 33 and wclean is not None and wlate == wclean, f"{nm_}: the classes' atlas made again a step a frame: its job live {fr} frames (more than 1), the longest of {len(cb)} frame callbacks from the font to the names {max(cb, default=0):.1f} ms (at most 33); widths a clean load's: {wclean is not None and wlate == wclean}")
        if nm_ == 'all-25': wclean25 = wclean
    # The font arrives and its atlas's job begins at ratio 1; the ratio goes to 2 while it is under way (the job begins again
    # at 2), and back to 1 before that is done: the atlas must still be made in the font (stepAtlas: the made one counts as
    # current only in its ratio and its font), so the widths end a clean load's. The CPU is slowed 4x meanwhile so that the
    # job outlives the round trips. (The globe's atlas goes through the same stepAtlas.) ratio(d): CDP's override, then a 1 px
    # nudge of #wrap and back, because headless Chrome sends no change event for the page's resolution query under the
    # override: the nudge makes the page's ResizeObserver read the new ratio, as that event would (a test-side action).
    # pg7's console: its errors and warnings, checked at its end (a WebGPU validation error is a warning). The fonts' aborted
    # loads are console errors of their own ("Failed to load resource"), left out.
    u = URL.split('?')[0] + '?flux=0&nf=0&n=1&zoom=25'; errs7, warns7 = [], []
    pg7 = c.new_page(); pg7.on('console', lambda m: (errs7 if m.type == 'error' else warns7).append(m.text) if m.type in ('error', 'warning') else None)
    pg7.on('pageerror', lambda e: errs7.append(str(e)))
    cdp = c.new_cdp_session(pg7); ratio = lambda d: (cdp.send('Emulation.setDeviceMetricsOverride', {'width': 1200, 'height': 800, 'deviceScaleFactor': d, 'mobile': False}), pg7.evaluate("() => new Promise((r) => { const w = document.getElementById('wrap'); w.style.width = 'calc(100% - 1px)'; requestAnimationFrame(() => requestAnimationFrame(() => { w.style.width = ''; requestAnimationFrame(r); })); })"))
    # The sequence counts as driven only if, with the ratio back at 1, the made atlas is still the one in the old font at 1
    # (the job at 2 never finished) and a job is under way; otherwise it is tried again, up to 3 times.
    for attempt in range(3):
        cdp.send('Emulation.setDeviceMetricsOverride', {'width': 1200, 'height': 800, 'deviceScaleFactor': 1, 'mobile': False}); pg7.route(typekit, lambda r: r.abort()); pg7.goto(u, wait_until='load'); pg7.bring_to_front(); pg7.mouse.move(5, 5)
        pg7.wait_for_function(FLAT_READY, polling=100, timeout=180000); pg7.wait_for_timeout(3000)
        pg7.unroute(typekit); cdp.send('Emulation.setCPUThrottlingRate', {'rate': 4})
        pg7.evaluate("() => { const l = document.createElement('link'); l.rel = 'stylesheet'; l.href = 'https://use.typekit.net/diw5pgv.css?again'; document.head.append(l); }")
        seq = []
        try:
            pg7.wait_for_function('__v2.atlases.ca.job === 1 && __v2.atlases.font > __v2.atlases.ca.font', polling='raf', timeout=60000); seq.append('job at 1 in the font')
            ratio(2); pg7.wait_for_function('__v2.atlases.ca.job === 2', polling='raf', timeout=30000); seq.append('begun again at 2')
            ratio(1); at = pg7.evaluate('__v2.atlases')
            if at['ca']['job'] and at['ca']['dpr'] == 1 and at['ca']['font'] < at['font']: seq.append(f"back to 1 with the job under way (at {at['ca']['job']}), the made atlas still the old font's")
            else: seq.append(f"back to 1, but not mid-job: {at['ca']}")
        except Exception as e: seq.append(f'not driven: {str(e)[:80]}')
        cdp.send('Emulation.setCPUThrottlingRate', {'rate': 1})
        driven = len(seq) == 3 and 'under way' in seq[2]
        if driven: break
    pg7.wait_for_function(FLAT_READY + ' && !__v2.atlases.ca.job', polling=100, timeout=180000); pg7.wait_for_timeout(1500)
    a7, w7 = pg7.evaluate('__v2.atlases'), pg7.evaluate('__v2.widths')
    check(driven and a7['ca']['font'] == a7['font'] and a7['ca']['dpr'] == 1 and w7 == wclean25, f"the font arrives, the ratio goes to 2 and back during its atlas's job (attempt {attempt + 1}): {', '.join(seq)}; the atlas is in font generation {a7['ca']['font']} of {a7['font']}, at ratio {a7['ca']['dpr']}, its widths a clean load's: {w7 == wclean25}")
    # A ratio alone (1 to 2 and back): the atlas is made again at each, its widths' users not (gen.ca the same before and
    # after each change: read just before it, so a font arriving between changes is not taken for one), and the names are
    # drawn from the new atlas where they were: Endless's (near sprites) at the same places and widths (__v2.namesAt), All
    # classes' with their sprites filled again from the new CA (__v2.filled) and as many showing. A sprite batch left on a
    # destroyed atlas would be a WebGPU validation error (pg7's console, checked below). (Not a screenshot against a clean
    # load: at ratio 2 the map is made again at that size, so its tiles differ when back at 1.)
    for nm_, q in [('endless-25', 'layout=endless&zoom=25'), ('all-25', 'zoom=25')]:
        pg7.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&' + q, wait_until='load'); pg7.mouse.move(5, 5); pg7.wait_for_function(FLAT_READY, polling=100, timeout=180000)
        nm0 = pg7.evaluate('[__v2.names, __v2.namesAt.names]'); gs = []
        for d in (2, 1):
            g = pg7.evaluate('__v2.atlases.ca.gen'); ratio(d); pg7.wait_for_function(f'devicePixelRatio === {d} && __v2.atlases.ca.dpr === {d} && !__v2.atlases.ca.job', polling=100, timeout=60000)
            pg7.wait_for_function(FLAT_READY, polling=100, timeout=180000); pg7.wait_for_timeout(1000); gs.append((g, pg7.evaluate('__v2.atlases.ca.gen')))
        nm1 = pg7.evaluate('[__v2.names, __v2.namesAt.names]'); filled = pg7.evaluate('__v2.filled')
        ok = all(a == b for a, b in gs) and nm1[0] == nm0[0] > 0 and (nm1[1] == nm0[1] if nm_.startswith('endless') else filled)
        check(ok, f"{nm_}: the ratio to 2 and back: the atlas made again at each, gen.ca before and after each {gs} (unchanged); {nm1[0]} names showing (was {nm0[0]}), {'the same places and widths: ' + str(nm1[1] == nm0[1]) if nm_.startswith('endless') else 'sprites filled from the new atlas: ' + str(filled)}")
    pg7.close()
    e7 = [e for e in errs7 if 'Failed to load resource' not in e and 'favicon' not in e]; w7_ = [w for w in warns7 if 'powerPreference' not in w and 'willReadFrequently' not in w]
    check(not e7 and not w7_, f'the font and ratio page: no console errors or warnings (WebGPU validation among them): {(e7 + w7_)[:3]}')
    # All classes' names stay while the map is made again with the same layout and region size: a new Morph length, a new noise seed (no multi-second gap)
    pg6 = c.new_page(); pg6.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&zoom=25', wait_until='load'); pg6.bring_to_front(); pg6.mouse.move(5, 5)
    pg6.wait_for_function(FLAT_READY + ' && __v2.names > 0', polling=100, timeout=180000); pg6.wait_for_timeout(1500); n0 = pg6.evaluate('__v2.names')
    watch = """(ms) => new Promise((done) => { const t0 = performance.now(); let bad = 0, frames = 0, seen = new Set();
        (function f() { frames++; if (!__v2.named || __v2.names === 0) bad++; seen.add(__v2.names); if (performance.now() - t0 < ms) requestAnimationFrame(f); else done({ bad, frames, seen: [...seen] }); })(); })"""
    pg6.evaluate("document.querySelector('details').open = true")
    pg6.evaluate("() => { const s = document.getElementById('span'); s.value = +s.value === +s.max ? +s.min : +s.max; s.dispatchEvent(new Event('input')); }")
    r = pg6.evaluate(watch, 2500); check(r['bad'] == 0 and r['seen'] == [n0], f'a new Morph length keeps the names: {r["bad"]} of {r["frames"]} frames without them (counts {r["seen"]}, was {n0})')
    pg6.wait_for_function('__v2.left === 0', timeout=120000); pg6.click('#nnext')
    r = pg6.evaluate(watch, 2500); check(r['bad'] == 0 and r['seen'] == [n0], f'a new noise seed keeps the names: {r["bad"]} of {r["frames"]} frames without them (counts {r["seen"]}, was {n0})')
    # and through a visit to the globe: the layout is the same, so the names show from the first readout back
    pg6.wait_for_function('__v2.left === 0', timeout=120000); pg6.click('.lbtn[data-l="globe"]'); pg6.wait_for_function('window.__globe && __globe.on && __v2.layout === "globe"', timeout=180000)
    pg6.click('.lbtn[data-l="all"]'); pg6.wait_for_function('__v2.layout === "all"', polling=10, timeout=10000)
    r = pg6.evaluate(watch, 2500); check(r['bad'] == 0 and r['seen'] == [n0], f'Globe and back to All classes keeps the names: {r["bad"]} of {r["frames"]} frames without them (counts {r["seen"]}, was {n0})')
    pg6.close()
    # All classes' names and outlines are drawn by WebGPU with the tiles: #over (the 2D layer) is empty while no path is drawn, and holds the path once one is.
    pg7 = c.new_page(); warns = []
    pg7.on('console', lambda m: (errors if m.type == 'error' else warns).append(m.text) if m.type in ('error', 'warning') else None)
    pg7.on('pageerror', lambda e: errors.append(str(e)))
    pg7.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&zoom=25', wait_until='load'); pg7.bring_to_front(); pg7.mouse.move(5, 5)
    pg7.wait_for_function(FLAT_READY + ' && __v2.names > 0', polling=100, timeout=180000); pg7.wait_for_timeout(1000)
    lit = "() => { const c = document.getElementById('over'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 3; i < d.length; i += 4) n += d[i] > 0; return n; }"
    m7 = pg7.evaluate('__v2.namesMem')  # MiB: what the load-time fit counted for the names, and what they hold now (dyn complete)
    check(m7['fit'] >= m7['held'] > 0, f"the stores' fit at load counted the names' GPU memory: {m7['fit']:.2f} MiB counted, {m7['held']:.2f} MiB held")
    n7, o7 = pg7.evaluate('__v2.names'), pg7.evaluate(lit)
    check(n7 > 0 and o7 == 0, f'All classes at 25%, no path: {n7} names showing and #over empty ({o7} pixels with alpha > 0)')
    pg7.keyboard.press('d'); pg7.mouse.move(cx - 150, cy); pg7.mouse.down(); pg7.mouse.move(cx + 150, cy + 40, steps=12); pg7.mouse.up(); pg7.keyboard.press('d'); pg7.wait_for_timeout(600)
    o7 = pg7.evaluate(lit); check(o7 > 0, f'a path drawn: #over holds it ({o7} pixels with alpha > 0)')
    pg7.close()
    # Endless's names too, near (zoom 25: a name fits its region) and far (zoom 3: the sparse set), far from 0 in each quadrant (x, y =
    # ±2e7 tiles, where a float32 step is 2 tiles): names showing, #over empty with no path and lit with one; each name where the doubles
    # say: the page's centres (namesAt: as the shader rounds them, in float32) within 1 px of (L.x - view.x) * sd + W / 2, and in the
    # screenshots each pill wholly in view found centred there (at least three). A pill is found by its own drawing (labels.js's,
    # made here on a 2D canvas: TPL) laid over the shot at offsets up to 6 px: its text's opaque white must be white there, and its
    # fill's pixels as dark as 0.78 of it over any tile. (At zoom 300 a region is 15 tiles, 4,500 px across: at most
    # one name shows, and often none.)
    TPL = """([text, w, h]) => { const W = 2 * Math.ceil(w / 2 + 4), H = 2 * Math.ceil(h / 2 + 4), x = new OffscreenCanvas(W, H).getContext('2d');
        x.font = '600 14px freight-sans-pro, system-ui, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle';
        x.fillStyle = 'rgba(33,37,41,0.78)'; x.beginPath(); x.roundRect(W / 2 - w / 2, H / 2 - h / 2, w, h, h / 2); x.fill();
        x.fillStyle = '#ffffff'; x.fillText(text, W / 2, H / 2 + 0.5); return [W, H, Array.from(x.getImageData(0, 0, W, H).data)]; }"""
    def pill(s, tpl, ex, ey):
        """(share, x, y): where tpl (W, H, RGBA, its centre at W / 2, H / 2) fits shot s best, its centre within 6 px of (ex, ey) rounded,
        and the share of its text and fill pixels that agree there; None when it is not wholly in view at every offset."""
        Wt, Ht, d = tpl; t = np.array(d, np.float64).reshape(Ht, Wt, 4); dark = 0.78 * np.array([33, 37, 41])
        txt = (t[..., 3] == 255) & (t[..., :3].min(axis=2) == 255); fill = (abs(t[..., 3] - 199) <= 1) & (abs(t[..., :3] - [33, 37, 41]).max(axis=2) <= 1)
        x0, y0 = round(ex) - Wt // 2, round(ey) - Ht // 2
        if x0 < 6 or y0 < 6 or x0 + Wt + 6 > s.shape[1] or y0 + Ht + 6 > s.shape[0]: return None
        def share(dx, dy):
            q = s[y0 + dy:y0 + dy + Ht, x0 + dx:x0 + dx + Wt]
            return ((q[txt].min(axis=1) >= 250).sum() + ((q[fill] >= dark - 2) & (q[fill] <= dark + 0.22 * 255 + 2)).all(axis=1).sum()) / (txt.sum() + fill.sum())
        return max((share(dx, dy), round(ex) + dx, round(ey) + dy) for dy in range(-6, 7) for dx in range(-6, 7))
    pg8 = c.new_page(); pg8.on('console', lambda m: (errors if m.type == 'error' else warns).append(m.text) if m.type in ('error', 'warning') else None)
    pg8.on('pageerror', lambda e: errors.append(str(e))); found = []
    for qx, qy, z in [(20000000, -20000000, 25), (-20000000, 20000000, 25), (20000000, 20000000, 25), (-20000000, -20000000, 25), (-20000000, 20000000, 3)]:
        what = f'Endless at ({qx:.0e}, {qy:.0e}), zoom {z}'
        pg8.goto(URL.split('?')[0] + f'?flux=0&nf=0&n=1&layout=endless&x={qx}&y={qy}&zoom={z}', wait_until='load'); pg8.bring_to_front(); pg8.mouse.move(5, 5)
        pg8.wait_for_function((FLAT_READY if z > 4 else 'window.__v2 && __v2.named') + ' && __v2.names > 0', polling=100, timeout=180000)
        img, n8 = grab(pg8); r = pg8.evaluate('__v2.namesAt') or {'view': [0] * 5, 'names': []}; o8 = pg8.evaluate(lit); vx, vy, sd, W8, H8 = r['view']
        check(n8 > 0 and o8 == 0, f'{what}, no path: {n8} names showing and #over empty ({o8} pixels with alpha > 0)')
        at = [((lx - vx) * sd + W8 / 2, (ly - vy) * sd + H8 / 2, gx, gy, w, h, t) for lx, ly, gx, gy, w, h, t in r['names']]
        d = [max(abs(gx - ex), abs(gy - ey)) for ex, ey, gx, gy, w, h, t in at]
        check(len(at) == n8 and max(d, default=0) <= 1, f"{what}: the page's {len(at)} centres within 1 px of the doubles' (worst {max(d, default=0):.2f} px)")
        s = np.asarray(img, dtype=np.float64)
        for ex, ey, gx, gy, w, h, t in at:
            p = pill(s, pg8.evaluate(TPL, [t, w, h]), ex, ey)
            if p: found.append((t, round(p[0], 3), round(max(abs(p[1] - ex), abs(p[2] - ey)), 2)))
        if qx > 0 and qy < 0 or z == 3:  # a path: #over holds it
            mb = pg8.locator('#map').bounding_box(); mx, my = mb['x'] + mb['width'] / 2, mb['y'] + mb['height'] / 2
            pg8.keyboard.press('d'); pg8.mouse.move(mx - 150, my); pg8.mouse.down(); pg8.mouse.move(mx + 150, my + 40, steps=12); pg8.mouse.up(); pg8.keyboard.press('d'); pg8.wait_for_timeout(600)
            o8 = pg8.evaluate(lit); check(o8 > 0, f'{what}, a path drawn: #over holds it ({o8} pixels with alpha > 0)')
    bad = [f for f in found if f[1] < 0.95 or f[2] > 1]
    check(len(found) >= 3 and not bad, f"in the screenshots, {len(found)} pills wholly in view, each found within 1 px of the doubles (least share of its pixels agreeing {min([f[1] for f in found], default=0)}, farthest {max([f[2] for f in found], default=0)} px); not: {bad[:4]}")
    pg8.close()
    # The globe's names and grid are drawn by WebGPU with its tiles (globeview.js), placed only when something they depend on changed:
    # complete and still for 2 s, placed at most once. After each change below, the names showing are those a forced placement gives (to
    # All classes and back: the view's show()): the shot after the change and the one after the forced placement the same (same()).
    # #labels (the 2D layer) is empty with no path and holds the path once one is drawn. (#stats and the GPU card are hidden, as their text and chart change; and the
    # path window's frame, as the forced placement clears it.)
    pg9 = c.new_page(); pg9.on('console', lambda m: (errors if m.type == 'error' else warns).append(m.text) if m.type in ('error', 'warning') else None)
    pg9.on('pageerror', lambda e: errors.append(str(e)))
    pg9.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&layout=globe&glevel=5', wait_until='load'); pg9.bring_to_front(); pg9.mouse.move(5, 5)
    pg9.add_style_tag(content='#stats, #gpucard { display: none !important; } #pathcv { visibility: hidden !important; }')
    def gstill():  # the view complete, then nothing more made for 1.4 s
        pg9.wait_for_function(GLOBE_READY, polling=100, timeout=180000); last = None
        while (s := pg9.evaluate('[__globe.made, __globe.previews, __globe.left]')) != last: last = s; pg9.wait_for_timeout(1400)
    def gshot(): gstill(); return Image.open(io.BytesIO(pg9.screenshot(clip=pg9.evaluate(WRAP)))).convert('RGB')
    def forced():  # to All classes and back: the globe's show() places its names afresh
        pg9.evaluate("document.querySelector('.lbtn[data-l=\"all\"]').click()"); pg9.wait_for_function('__v2.layout === "all"'); pg9.wait_for_timeout(500); f = pg9.evaluate('__globe.frames')
        pg9.evaluate("document.querySelector('.lbtn[data-l=\"globe\"]').click()"); pg9.wait_for_function(f'__v2.layout === "globe" && __globe.frames > {f}'); return gshot()
    def after(what):
        a = gshot(); b = forced(); ok, m, f = same(a, b)
        check(ok, f'globe, {what}: the names placed are those of a forced placement (shots: mean {m:.4f}, {f:.4%} of pixels over 24; {pg9.evaluate("__globe.labels")} names)')
    gstill(); p0 = pg9.evaluate('__globe.placed'); pg9.wait_for_timeout(2000); p1 = pg9.evaluate('__globe.placed')
    check(p0 is not None and p1 - p0 <= 1, f'the globe complete and still for 2 s: its names placed {p0} -> {p1} times')
    lit9 = lit.replace("'over'", "'labels'"); o9 = pg9.evaluate(lit9)
    check(pg9.evaluate('__globe.labels') > 0 and o9 == 0, f"the globe, no path: {pg9.evaluate('__globe.labels')} names showing and #labels empty ({o9} pixels with alpha > 0)")
    SETL = "(n) => { const s = document.getElementById('size'); s.value = n; s.dispatchEvent(new Event('input')); s.dispatchEvent(new Event('change')); }"
    pg9.evaluate(SETL, 6); pg9.wait_for_function('__globe.on && __globe.level === 6', timeout=180000); pg9.wait_for_timeout(500)
    pg9.evaluate(SETL, 5); pg9.wait_for_function('__globe.on && __globe.level === 5', timeout=180000); after('a level switch away and back')
    pg9.keyboard.down('ArrowLeft'); pg9.wait_for_timeout(400); pg9.keyboard.up('ArrowLeft'); after('the globe turned')
    pg9.keyboard.press('h'); pg9.wait_for_timeout(300); after('the panel hidden')
    pg9.keyboard.press('h'); pg9.wait_for_timeout(300); after('the panel shown again')
    gb = pg9.locator('#globe').bounding_box(); gx, gy = gb['x'] + gb['width'] / 2, gb['y'] + gb['height'] / 2
    pg9.keyboard.press('d'); pg9.mouse.move(gx - 160, gy + 60); pg9.mouse.down(); pg9.mouse.move(gx + 160, gy + 120, steps=14); pg9.mouse.up(); pg9.keyboard.press('d')
    pg9.wait_for_timeout(1000); pg9.click('#pathplay'); pg9.wait_for_timeout(500); o9 = pg9.evaluate(lit9)
    check(o9 > 0, f'the globe, a path drawn: #labels holds it ({o9} pixels with alpha > 0)')
    pb = pg9.locator('#pathbar').bounding_box(); bx, by = pb['x'] + 20, pb['y'] + pb['height'] / 2
    pg9.mouse.move(bx, by); pg9.mouse.down(); pg9.mouse.move(gx - 60, gy - 150, steps=20); pg9.mouse.up(); pg9.mouse.move(5, 5); pg9.wait_for_timeout(300)
    after('the path window dragged across the globe')
    pg9.click('#pathclear'); pg9.wait_for_timeout(500); o9 = pg9.evaluate(lit9)
    check(o9 == 0, f'the globe, the path cleared: #labels empty again ({o9} pixels with alpha > 0)')
    pg9.set_viewport_size({'width': 1000, 'height': 700}); pg9.wait_for_timeout(500); after('the window made smaller')
    pg9.close()
    # Stale tiles dimmed (keep=1; by default a slider's new value clears the map, below): after a truncation change, the tiles in view not yet made again read as stale (drawn dimmed:
    # __v2.dimmed / __globe.dimmed: [stale, of them fully dimmed at once (STALE_OLD), not]) and those made again do not, and none
    # skipped the fade; a second change part way keeps the stale ones dim (STALE_OLD); once the view is full again none is stale.
    SETT = "(x) => { const s = document.getElementById('trunc'); s.value = x; s.dispatchEvent(new Event('input')); }"
    MID = "(() => { const d = %s.dimmed; return d[0] > 0 && d[2] > 0; })()"
    for what, q, V_, READY in [('the flat map', '', '__v2', FLAT_READY), ('the globe', '&layout=globe', '__globe', GLOBE_READY)]:
        ps = c.new_page(); ps.on('console', lambda m: (errors if m.type == 'error' else warns).append(m.text) if m.type in ('error', 'warning') else None); ps.on('pageerror', lambda e: errors.append(str(e)))
        ps.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&keep=1' + q, wait_until='load'); ps.bring_to_front(); ps.mouse.move(5, 5)
        ps.wait_for_function(READY, polling=100, timeout=180000); d0 = ps.evaluate(V_ + '.dimmed')
        check(d0[0] == 0 and d0[2] > 0 and (V_ != '__v2' or ps.evaluate('__v2.drawn') == 'table'), f'{what}, full: none of the {d0[2]} tiles in view stale')
        ps.evaluate(SETT, 0.6); ps.wait_for_function(V_ + '.dimmed[0] > 0', polling=20, timeout=5000)
        ps.wait_for_function(MID % V_, polling=20, timeout=60000); ps.evaluate("document.getElementById('pause').click()")
        ps.wait_for_timeout(400); d1 = ps.evaluate(V_ + '.dimmed')  # after any store already under way
        check(d1[0] > 0 and d1[2] > 0 and d1[1] == 0, f'{what}, truncation changed, part made again: {d1[0]} tiles stale (dimmed; {d1[1]} of them at once, not faded), {d1[2]} made again (not)')
        ps.evaluate(SETT, 0.8); ps.wait_for_timeout(400); d3 = ps.evaluate(V_ + '.dimmed')  # paused: nothing is made meanwhile
        check(d3[1] == d1[0] and d3[0] == d1[0] + d1[2], f'{what}, changed again part way: the {d1[0]} stale stay fully dimmed ({d3[1]} STALE_OLD), all {d3[0]} stale')
        ps.evaluate("document.getElementById('pause').click()")
        ps.wait_for_function(f'({READY}) && {V_}.dimmed[0] === 0', polling=100, timeout=180000); d2 = ps.evaluate(V_ + '.dimmed')
        check(d2[0] == 0 and d2[2] > 0, f'{what}, full again: none of the {d2[2]} tiles in view stale')
        ps.close()
    # Dimming follows what is generated, not how it is decoded: on a full view, FP16 TAEF2 and then FP16 generator make every
    # tile again (the epoch moves) but dim none (the most __v2.dimmed / __globe.dimmed read stale over the 1.5 s after each
    # click, every frame). And a tile showing only its latent (latents first, lead=inf, paused before any decode) is not
    # dimmed by a Truncation change: it was never decoded (keep=1, as for every case below where tiles stay through a change).
    PEAK = """(V) => new Promise((done) => { const t0 = performance.now(); let peak = 0;
        (function f() { peak = Math.max(peak, window[V].dimmed[0]); if (performance.now() - t0 < 1500) requestAnimationFrame(f); else done(peak); })(); })"""
    # Without keep=1 a Truncation change clears the view and makes it again from the centre: the epoch moves, no tile reads
    # stale in any frame of the 1.5 s after it, and the view fills again.
    for what, q, V_, READY in [('the flat map', '', '__v2', FLAT_READY), ('the globe', '&layout=globe', '__globe', GLOBE_READY)]:
        ps = c.new_page(); ps.on('console', lambda m: (errors if m.type == 'error' else warns).append(m.text) if m.type in ('error', 'warning') else None); ps.on('pageerror', lambda e: errors.append(str(e)))
        ps.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1' + q, wait_until='load'); ps.bring_to_front(); ps.mouse.move(5, 5)
        ps.wait_for_function(READY, polling=100, timeout=180000); e0 = ps.evaluate(V_ + '.epoch'); ps.evaluate(SETT, 0.6); peak = ps.evaluate(PEAK, V_)
        ps.wait_for_function(READY, polling=100, timeout=180000); d2 = ps.evaluate(V_ + '.dimmed')
        check(peak == 0 and ps.evaluate(V_ + '.epoch') > e0 and d2[0] == 0 and d2[2] > 0, f'{what}, by default: a Truncation change clears the view (at most {peak} tiles stale meanwhile) and fills it again ({d2[2]} tiles, none stale)')
        ps.close()
    # The precision boxes, by default (the view cleared and made again) and, on the flat map, with keep=1 (decoded again in place):
    for what, q, V_, READY in [('the flat map', '', '__v2', FLAT_READY), ('the globe', '&layout=globe', '__globe', GLOBE_READY), ('the flat map, keep=1', '&keep=1', '__v2', FLAT_READY)]:
        ps = c.new_page(); ps.on('console', lambda m: (errors if m.type == 'error' else warns).append(m.text) if m.type in ('error', 'warning') else None); ps.on('pageerror', lambda e: errors.append(str(e)))
        ps.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&zoom=25' + q, wait_until='load'); ps.bring_to_front(); ps.mouse.move(5, 5)
        ps.evaluate("document.querySelector('details').open = true"); got = []
        for box in ('th16', 'gh16'):
            ps.wait_for_function(READY, polling=100, timeout=180000)
            on, e0 = ps.evaluate(f"[!document.getElementById('{box}').disabled, {V_}.epoch]"); ps.click('#' + box); peak = ps.evaluate(PEAK, V_)
            got.append((box, on, peak, ps.evaluate(V_ + '.epoch') - e0))
        ps.wait_for_function(READY, polling=100, timeout=180000)
        check(all(on and peak == 0 and de > 0 for _, on, peak, de in got), f'{what}: FP16 TAEF2, then FP16 generator: tiles made again, none dimmed ([box, enabled, most stale, epochs moved]: {got})')
        ps.close()
    ps = c.new_page(); ps.on('pageerror', lambda e: errors.append(str(e)))
    ps.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&zoom=25&lead=inf&keep=1', wait_until='load'); ps.bring_to_front(); ps.mouse.move(5, 5)
    ps.wait_for_function("window.__v2 && __v2.previews >= 300 && (document.getElementById('pause').click(), true)", polling=50, timeout=180000)
    ps.wait_for_timeout(600); s0 = ps.evaluate('[__v2.made, __v2.previews, __v2.dimmed]')
    ps.evaluate(SETT, 0.6); ps.wait_for_timeout(600); s1 = ps.evaluate('[__v2.made, __v2.epoch, __v2.dimmed]')
    check(s0[0] == 0 and s1[0] == 0 and s0[2][2] >= 300 and s1[2][0] == 0 and s1[2][2] == s0[2][2], f'latents only (paused, {s0[1]} latents, {s0[0]} decoded): a Truncation change dims none of the {s0[2][2]} tiles held (dimmed before {s0[2]}, after {s1[2]})')
    ps.close()
    # After a change that makes every tile again, the tiles showing an image made for the old settings are replaced before
    # any tile that has none gets its latent: a full view, paused, panned (or turned) so part of it is new, then Truncation
    # changed and the pause released. From then, every frame: once a new tile shows its latent (the table's PREVIEW bits
    # rise), the tiles in view still stale are at most those in flight (sched.js CEIL.image: 16 decodes).
    WATCH = """(V) => new Promise((done) => { const T = __tiles[V === '__v2' ? 'flat' : 'globe'].table, w = T.words, pv = () => { let n = 0; for (let o = 1; o < w.length; o += T.rec) n += w[o] & 1; return n; };
        const p0 = pv(), t0 = performance.now(); let at = null;
        (function f() { const d = window[V].dimmed; if (at === null && pv() > p0) at = d[0]; if ((at !== null && d[0] === 0) || performance.now() - t0 > 120000) done([at, d[0]]); else requestAnimationFrame(f); })(); })"""
    for what, q, V_, READY, key in [('the flat map', '', '__v2', FLAT_READY, 'ArrowRight'), ('the globe', '&layout=globe', '__globe', GLOBE_READY, 'ArrowLeft')]:
        ps = c.new_page(); ps.on('pageerror', lambda e: errors.append(str(e)))
        ps.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&zoom=25&keep=1' + q, wait_until='load'); ps.bring_to_front(); ps.mouse.move(5, 5)
        ps.wait_for_function(READY, polling=100, timeout=180000); ps.click('#pause')
        ps.keyboard.down(key); ps.wait_for_timeout(500); ps.keyboard.up(key); ps.wait_for_timeout(1500)
        ps.evaluate(SETT, 0.6); ps.wait_for_timeout(400)
        d = ps.evaluate(V_ + '.dimmed'); n = ps.evaluate(f"{V_}.viewTotal ?? {V_}.inView"); fresh = n - d[0] - d[2]
        ps.evaluate(f'(V) => {{ window.__b5 = ({WATCH})(V); }}', V_); ps.click('#pause'); at, end = ps.evaluate('window.__b5')
        check(d[0] > 100 and fresh > 50 and at is not None and at <= 16, f'{what}: {d[0]} tiles stale and {fresh} new in view; the first new latent came with {at} still stale (at most 16, the decodes in flight); {end} stale at the end')
        ps.close()
    # The same far out (the pyramid; Endless at 15 px a tile in 1000 x 700, Nearest and Hilbert): filled, paused, zoomed out
    # (the tiles decoded, from the pyramid's states, are all still in view, with new tiles round them), Truncation
    # changed, released. The lab's generate and preview are wrapped (the tile's key is the keepId): when the first new
    # tile starts, every old one has been started again.
    OLDS = """() => { const P = __tiles.pyr.index, s = window.__olds = new Set();
        for (const B of P.blocks.values()) for (let t = 0; t < B.done.length; t++) if (B.done[t] === 2) s.add((B.b * 512 + Math.floor(t / 512) + 33554432) * 67108864 + B.a * 512 + (t % 512) + 33554432);
        return s.size; }"""
    FIRSTNEW = """() => new Promise((done) => { const L = __lab, s = window.__olds, started = new Set();
        const wrap = (m, at) => { const f = L[m]; L[m] = (...a) => { const k = a[at];
            if (s.has(k)) started.add(k);
            else if (k !== undefined) { let n = 0; for (const x of s) if (!started.has(x)) n++; done([n, started.size]); L[m] = f; }
            return f(...a); }; };
        wrap('generate', 4); wrap('preview', 3); setTimeout(() => done([null, started.size]), 120000); })"""
    cf = b.new_context(service_workers='block', viewport={'width': 1000, 'height': 700})
    for fl in ('', '&fill=hilbert'):
        ps = cf.new_page(); ps.on('pageerror', lambda e: errors.append(str(e)))
        ps.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&layout=endless&zoom=15&keep=1' + fl, wait_until='load'); ps.bring_to_front(); ps.mouse.move(5, 5)
        ps.wait_for_function("window.__v2 && __v2.drawn === 'pyramid' && __v2.viewTotal > 0 && __v2.left === 0 && __v2.made > 0", polling=200, timeout=400000)
        n0 = ps.evaluate('__v2.viewTotal'); ps.click('#pause'); ps.keyboard.press('-'); ps.wait_for_timeout(1500)
        n1, olds = ps.evaluate('__v2.viewTotal'), ps.evaluate(OLDS); ps.evaluate(SETT, 0.6); ps.wait_for_timeout(400)
        ps.evaluate(f'() => {{ window.__far = ({FIRSTNEW})(); }}'); ps.click('#pause'); at, st = ps.evaluate('window.__far'); ps.close()
        check(olds > 1000 and n1 > n0 and at == 0, f"far out, {fl[6:] or 'nearest'}: {olds} tiles decoded, zoomed out from {n0} to {n1} tiles in view, Truncation changed; the first new tile started with {at} old tiles not yet started again ({st} started)")
    cf.close()
    # Use more GPU memory, in a 1000 x 700 window. Off by default (the stores' fit tries 2 screenfuls, then 1); on,
    # by its box: the link carries mem=1, the fit tries 4 first, the readout's MB rise and name the kept latents' ceiling,
    # and the globe shown next keeps 4 too; off again there, both views keep 2 and the link drops it. Far out (Endless at
    # 15 px a tile: the pyramid, ~2,950 tiles in view, more than the 1,024 latents
    # kept by default) with Conv off and every tile's latent first (lead=inf; by default a decode follows its latent, so the
    # kept latents never run short): off, most decodes run the generator again (Generated
    # about twice the tiles made); on, the 4,096 kept cover the view (Generated about the tiles made). Where the budget
    # (capmb) refuses 4, the fit steps down to 2 and the readout says so.
    cm = b.new_context(service_workers='block', viewport={'width': 1000, 'height': 700})
    def mpage(q):
        pm = cm.new_page(); pm.on('console', lambda m: (errors if m.type == 'error' else warns).append(m.text) if m.type in ('error', 'warning') else None); pm.on('pageerror', lambda e: errors.append(str(e)))
        pm.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1' + q, wait_until='load'); pm.bring_to_front(); pm.mouse.move(5, 5); return pm
    GPUT = "document.getElementById('gpu').textContent"
    GPUTT = "document.getElementById('gpu').title"  # the exact breakdown, in MB
    MB = lambda pm: float(re.search(r'Map tiles ([\d,.]+) MB', pm.evaluate(GPUTT)).group(1).replace(',', ''))
    pm = mpage(''); pm.wait_for_function(FLAT_READY, polling=100, timeout=180000)
    m0, mb0 = pm.evaluate('__v2.mem'), MB(pm)
    check(pm.locator('#bigmem').count() == 1 and not pm.is_checked('#bigmem') and m0['screens'] == 2 and 'mem=1' not in pm.url, f"Use more GPU memory: off by default, the map keeps {m0['screens']} screenfuls ({mb0} MB)")
    pm.evaluate("document.querySelector('details').open = true"); pm.click('#bigmem'); pm.wait_for_function('__v2.mem.screens === 4', polling=100, timeout=60000); pm.wait_for_function(FLAT_READY, polling=100, timeout=180000)
    m1, mb1, gl = pm.evaluate('__v2.mem'), MB(pm), pm.evaluate(GPUTT)
    check(pm.is_checked('#bigmem') and 'mem=1' in pm.url and mb1 > mb0 and m1['lat'] == 4096 and 'up to 4,096 latents' in gl, f"on: the link carries mem=1, {m1['screens']} screenfuls, the readout's MB {mb0} -> {mb1}, latents kept {m1['lat']}: {gl[-160:]!r}")
    pm.click('.lbtn[data-l="globe"]'); pm.wait_for_function(GLOBE_READY, polling=100, timeout=180000)
    check(pm.evaluate('__v2.mem.globe') == 4, f"on, the globe keeps {pm.evaluate('__v2.mem.globe')} screenfuls")
    pm.click('#bigmem'); pm.wait_for_function('!__v2.mem.on && __v2.mem.screens === 2 && __v2.mem.globe === 2', polling=100, timeout=60000); pm.wait_for_function(GLOBE_READY, polling=100, timeout=180000)
    check(not pm.is_checked('#bigmem') and 'mem=' not in pm.url and pm.evaluate('__v2.mem.lat') == 1024, f"off again (on the globe): the link drops mem, both views keep 2 screenfuls, {pm.evaluate('__v2.mem.lat')} latents kept at most; the readout: {pm.evaluate(GPUT)[-110:]!r}")
    cap = m1['tries'][0] + pm.evaluate('__v2.namesMem.fit') - 1; pm.close()
    for on in (0, 1):
        pm = mpage(f'&raw=1&layout=endless&zoom=15&lead=inf&mem={on}')
        pm.wait_for_function("window.__v2 && __v2.drawn === 'pyramid' && __v2.viewTotal > 0 && __v2.left === 0 && __v2.made > 0", polling=200, timeout=400000)
        # left reads the pyramid, which takes a tile as its store pass is encoded; made counts it at its fence: the last
        # decodes' fences, and the readout (every 250 ms), come a little later
        try: pm.wait_for_function('__v2.made >= __v2.viewTotal', polling=100, timeout=10000)
        except Exception: pass
        s = pm.evaluate('[__v2.viewTotal, __v2.made, __v2.gen, __v2.previews, __v2.mem.lat]')
        ok = s[0] > 1100 and s[1] >= s[0] and (s[2] <= 1.1 * s[1] if on else s[2] >= 1.6 * s[1])
        check(ok, f"far out, Conv off, {'on' if on else 'off'}: {s[0]} tiles in view, {s[1]} made, {s[2]} generated ({s[2] / max(1, s[1]):.2f} a tile; {s[3]} latents first, {s[4]} kept at most)")
        pm.close()
    # Far out (the pyramid), decodes follow the latents outward as close in (lead 0 by default): the first decode comes while
    # most tiles in view still have no latent, with Conv off (raw latents) and on.
    for raw in (1, 0):
        pm = mpage(f'&layout=endless&zoom=10&raw={raw}')
        pm.wait_for_function("window.__v2 && __v2.made > 0", polling=100, timeout=400000)
        s = pm.evaluate('[__v2.drawn, __v2.viewTotal, __v2.made, __v2.previews]')
        check(s[0] == 'pyramid' and s[3] < s[1] / 2, f"far out, Conv {'off' if raw else 'on'}: decoding starts with {s[3]} of the {s[1]} tiles in view given a latent ({s[2]} decoded; drawn from the {s[0]})")
        pm.close()
    pm = mpage(f'&mem=1&capmb={cap:.0f}'); pm.wait_for_function(FLAT_READY, polling=100, timeout=180000)
    m2, gl = pm.evaluate('__v2.mem'), pm.evaluate(GPUT)
    check(m2['screens'] == 2 and 'Keeping four screenfuls' in gl and 'keeps two' in gl, f"on, four refused (capmb={cap:.0f}): it keeps {m2['screens']}; the readout: {gl[-170:]!r}")
    pm.close(); cm.close()
    # Draw on change: frames presented on the main canvas a second (__v2.presents, __globe.presents), with the requestAnimationFrame
    # rate measured in the same page, for All classes at zoom 25 and for the globe at zoom 25. (c) complete and still for 2 s: at most 5
    # (the idle redraw, 4 a second); (a) 2 s of a still fill (a new seed by the page's control, then hands off): 12 to 21 (tiles alone
    # are presented at most every 50 ms); (b) ArrowRight held 2 s: at least 0.8 of the rAF rate. (d) complete and still, then each
    # change, made by the page's own controls: the last tile of a refill after a new seed, a Conv switch (with Conv alone, so the tiles
    # show latents and the switch recolours them), hiding the rail; a screenshot 400 ms later equals one after a forced draw (the flat
    # map: a pointer move; the globe: to All classes and back, which places its names afresh), mean under 0.5. (#stats, the GPU card and the minimaps
    # are hidden, as their text and drawing have their own clocks.) All classes also: names worked out again while paused, 250 ms
    # after. (e) a path playing: at least 0.8 of the rAF rate.
    RATE = """([key, ms]) => new Promise((done) => { const get = new Function('return ' + key), p0 = get(), t0 = performance.now(); let n = 0;
        requestAnimationFrame(function f() { n++; const t = performance.now() - t0; if (t < ms) requestAnimationFrame(f); else done([(get() - p0) * 1000 / t, n * 1000 / t]); }); })"""
    QUIET = """(key) => new Promise((done) => { const get = new Function('return ' + key); let c = get(), t = performance.now();
        requestAnimationFrame(function f() { const n = get(), now = performance.now(); if (n !== c) { c = n; t = now; } if (now - t >= 150) done([c, t, now]); else requestAnimationFrame(f); }); })"""
    for what, q, V_, READY in [('All classes', 'zoom=25', '__v2', FLAT_READY), ('the globe', 'layout=globe&zoom=25', '__globe', GLOBE_READY)]:
        P, LEFT = V_ + '.presents', V_ + '.left'
        CH = '__tiles.globe.changed' if 'globe' in q else '__tiles.flat.changed + __tiles.pyr.index.changed'  # the view's tiles' change count
        pd = c.new_page(); pd.on('console', lambda m: (errors if m.type == 'error' else warns).append(m.text) if m.type in ('error', 'warning') else None)
        pd.on('pageerror', lambda e: errors.append(str(e)))
        pd.goto(URL.split('?')[0] + '?flux=0&nf=0&n=1&' + q, wait_until='load'); pd.bring_to_front(); pd.mouse.move(5, 5)
        def still():  # the view complete, then nothing more made for 1 s
            last = None
            while True:
                pd.wait_for_function(READY, polling=100, timeout=180000); s = pd.evaluate(f'[{V_}.left, {V_}.made, {V_}.previews]')
                if s == last: return
                last = s; pd.wait_for_timeout(1000)
        shot = lambda: Image.open(io.BytesIO(pd.screenshot(clip=pd.evaluate(WRAP)))).convert('RGB')
        def forced():
            if 'globe' not in q: pd.mouse.move(9, 9); pd.mouse.move(12, 12); pd.wait_for_timeout(200); return shot()
            pd.evaluate("document.querySelector('.lbtn[data-l=\"all\"]').click()"); pd.wait_for_function('__v2.layout === "all"'); pd.wait_for_timeout(500); f = pd.evaluate('__globe.frames')
            pd.evaluate("document.querySelector('.lbtn[data-l=\"globe\"]').click()"); pd.wait_for_function(f'__v2.layout === "globe" && __globe.frames > {f}'); pd.wait_for_timeout(300); return shot()
        still(); pd.evaluate("document.querySelector('details').open = true"); pd.wait_for_timeout(600)
        p, r = pd.evaluate(RATE, [P, 2000]); check(p <= 5, f'{what}, complete and still for 2 s: {p:.1f} presents a second (rAF {r:.0f})')
        pd.click('#nnext'); pd.mouse.move(5, 5); pd.wait_for_timeout(600)
        l0 = pd.evaluate(LEFT); p, r = pd.evaluate(RATE, [P, 2000]); l1 = pd.evaluate(LEFT)
        check(l1 > 0 and 12 <= p <= 21, f'{what}, 2 s of a still fill ({l0} -> {l1} tiles to go): {p:.1f} presents a second (rAF {r:.0f})')
        pd.keyboard.down('ArrowRight'); p, r = pd.evaluate(RATE, [P, 2000]); pd.keyboard.up('ArrowRight')
        check(p >= 0.8 * r, f'{what}, ArrowRight held 2 s: {p:.1f} presents a second, rAF {r:.1f}')
        pd.add_style_tag(content='#stats, #gpucard, #mini, #minibtns, #minicap, #gmini { display: none !important; }')
        def after(change, act):  # complete and still; the change; a shot 400 ms after it (after the refill's last tile, for a new seed)
            still(); act()
            if change != 'seed': pd.wait_for_timeout(400); a = shot()
            else:  # the refill's last tile, timed by the store's change count (live; __v2.left is the readout's, up to 250 ms old): no
                # change for 150 ms, the shot 400 ms after the last; again if a tile came meanwhile, or the view is not complete
                pd.wait_for_function(f'{LEFT} > 0', polling=20, timeout=10000)
                while True:
                    c0, t0, t1 = pd.evaluate(QUIET, CH); pd.wait_for_timeout(max(0, t0 + 400 - t1)); a = shot()
                    if pd.evaluate(CH) == c0 and pd.evaluate(f'{LEFT} === 0'): break
            b = forced(); ok, m, f = same(a, b, mean=0.5, far=1)
            check(ok, f'{what}, {change}: a screenshot 400 ms after it equals one after a forced draw (mean {m:.4f}, {f:.4%} of pixels over 24)')
        # The changes are made by the controls' own handlers, clicked from script (no pointer or key event), with the pointer still
        # for over a second before: no input reason draws, so what shows 400 ms later was drawn for the change's own reason.
        clk = lambda sel: pd.evaluate(f"document.querySelector('{sel}').click()")
        after('seed', lambda: clk('#nnext'))
        clk('.dtog[data-d="taef2"]'); clk('#nnext')  # Conv alone: the tiles show their latents
        after('Conv switched off (latents recoloured)', lambda: clk('.dtog[data-d="conv"]'))
        clk('.dtog[data-d="conv"]'); clk('.dtog[data-d="taef2"]')
        after('the rail hidden', lambda: clk('#hiderail'))
        clk('#railtab')  # shown again: this browser remembers it
        if 'globe' not in q:  # All classes' names worked out again (Region size changed while paused, so no tile comes): 250 ms after they are, the same check
            still(); clk('#pause'); size0 = pd.evaluate("document.getElementById('size').value")
            pd.evaluate("(n) => { const s = document.getElementById('size'); s.value = n; s.dispatchEvent(new Event('input')); }", int(size0) + 4)
            pd.wait_for_function('__v2.names === 0', polling=20, timeout=10000); pd.wait_for_function('__v2.names > 0', polling=20, timeout=60000)
            pd.wait_for_timeout(250); a = shot(); b_ = forced(); ok, m, f = same(a, b_, mean=0.5, far=1)
            check(ok, f'{what}, names worked out again (paused, Region size changed): a screenshot 250 ms after equals one after a forced draw (mean {m:.4f}, {f:.4%} of pixels over 24)')
            pd.evaluate("(n) => { const s = document.getElementById('size'); s.value = n; s.dispatchEvent(new Event('input')); }", int(size0)); clk('#pause')
        # (e) a path playing on a complete view: its dot glides every frame, so presents a second at least 0.8 of the rAF rate
        still(); mb = pd.locator('#globe' if 'globe' in q else '#map').bounding_box(); mx, my = mb['x'] + mb['width'] / 2, mb['y'] + mb['height'] / 2
        pd.keyboard.press('d'); pd.mouse.move(mx - 150, my); pd.mouse.down(); pd.mouse.move(mx + 150, my + 40, steps=12); pd.mouse.up(); pd.keyboard.press('d')
        pd.wait_for_timeout(700); p, r = pd.evaluate(RATE, [P, 1500])
        check(p >= 0.8 * r, f'{what}, a path playing: {p:.1f} presents a second, rAF {r:.1f}')
        pd.close()
    check(not [w for w in warns if 'powerPreference' not in w and 'willReadFrequently' not in w], f'no warnings (WebGPU validation among them): {warns[:3]}')
    check(not [e for e in errors if 'favicon' not in e], f'no console errors: {errors[:3]}')
    c.close(); b.close()
print('all passed' if not check.failed else f'{check.failed} failed'); sys.exit(1 if check.failed else 0)
