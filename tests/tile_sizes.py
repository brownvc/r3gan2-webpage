"""Page tests: a tile is drawn from an image at least as large as it is on screen (Playwright, Chrome with WebGPU; serve
the repo on 8768):  python tests/tile_sizes.py [--only t1] [url]      default url: http://localhost:8768/map.html
Sizes are compared in device px (CSS px x devicePixelRatio). A view switches a tile to the next stored size once the tile
is larger on screen than its size, unless the store of that size cannot hold the tiles in view (the cap fallback: then
the largest size it can). The page's hooks say what it chose: __v2.sizes (flat) and __globe.sizes (globe).
  t1  flat All classes at 50, 80, 110 and 140 device px a tile, at pixel ratio 1 (1200 x 800) and 2 (1600 x 1000 CSS):
      once filled, every tile in view holds the size drawn, which is the smallest size at least the tile's size on screen
      (64, 128, 128, 256 px), every decode went to that size's depth, or the fallback is in force and that size is the
      largest the stores hold the view at
  t2  the globe (level 5) at 20, 80, 110 and 140 px a cell: the same, cell by cell (its size on screen: the
      corner-to-corner width its square image spans, at the centre of the disc), the largest size wanted 64, 128, 128,
      256 px, and decoded no deeper than the largest size drawn
  t3  no wasted decode: loaded straight at a zoom, every tile is decoded once, to the depth its size needs: 128 px at
      100 px a tile, 256 at 140 (flat); 128 at 100 px a cell (globe)
  t4  zooming in across 64 px a tile (50 -> 80) and across 128 (100 -> 160) decodes again only the tiles whose held image
      is now too small (flat)
  t5  refining (the full FLUX.2 decoder) starts where 256 px is drawn: not at the default view (84 px), at 125 px a tile
      nor the globe at 110 px a cell (no fetch of the decoder, nothing refined), but at 140 px a tile and 140 px a cell
  t6  the time-to-finish estimate prices the globe's cells at the depth its view asks for: 64 at 40 px a cell, 128 at 80,
      256 at 140
  t7  no zoom shows fewer pixels than ac5a01b: where it drew 256 px at 1600 x 1000 CSS, ratio 2 (flat 100, 110, 130, 180
      px a tile, globe 180 px a cell), the size drawn is 128 px up to 128 px and 256 past it, with no cap fallback"""
import sys, math
from playwright.sync_api import sync_playwright

args = sys.argv[1:]
ONLY = args.pop(args.index('--only') + 1) if '--only' in args else None
if '--only' in args: args.remove('--only')
URL = args[0] if args else 'http://localhost:8768/map.html'
FLAT = URL + '?layout=all&flux=0&nf=0&mini=0'
GLOBE = URL + '?layout=globe&glevel=5&flux=0&nf=0'
PX = [16, 32, 64, 128, 256]
GPX = [16, 64, 128, 256]  # the globe's (level 5)
DEPTH = lambda px: max(px, 32)  # a decode's depth for a size (lab.js: depthFor; the 16 px size's is the 32 px stage)

def check(cond, what):
    print(('ok   ' if cond else 'FAIL ') + what, flush=True)
    if not cond: check.failed += 1
check.failed = 0

FILLED = 'window.__v2 && __v2.viewTotal > 20 && __v2.left === 0 && __v2.made > 20'
# the flat view: what the page says it draws from, and how many of the tiles in view hold that size, counted from the
# store (tiles.js: tkey; a tile showing only its latent preview is not held: PREV_ONLY); lack: per size, the tiles in
# view without it (all of them where the store has no such size)
FLATR = r'''(() => {
  const v = __v2, s = v.sizes, [x, y, sd, W, H] = v.namesAt.view, use = s.use;
  const S = __tiles.flat, T = S.tier(String(use)), key = (i, j) => (j + 33554432) * 67108864 + i + 33554432;
  const i0 = Math.floor(x - W / 2 / sd), i1 = Math.floor(x + W / 2 / sd), j0 = Math.floor(y - H / 2 / sd), j1 = Math.floor(y + H / 2 / sd);
  let held = 0; const lack = { 128: 0, 256: 0 };
  for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
    const k = key(i, j); if (T.has(k) && !S.table.flagOf(k, 2)) held++;
    for (const p in lack) if (!(S.tier(p) && S.tier(p).has(k))) lack[p]++;
  }
  return { s, use, sd, held, lack, pxs: S.tiers.slice(0, -2).map((t) => t.shape.px), rect: (i1 - i0 + 1) * (j1 - j0 + 1), total: v.viewTotal, left: v.left, made: v.made, depths: { ...v.depths }, tier: v.tier, held_: v.held };
})()'''

def page(ctx, url):
    pg = ctx.new_page(); errs = []
    pg.on('console', lambda m: errs.append(m.text) if (m.type == 'error' and 'favicon' not in m.text) or (m.type == 'warning' and 'WebGPU error' in m.text) else None)
    pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.goto(url, wait_until='load')
    return pg, errs

def wait(pg, cond, timeout=600000):
    try: pg.wait_for_function(cond, timeout=timeout, polling=200); return True
    except Exception: return False

def flat_view(b, W, H, ratio, sds):
    for sd in sds:  # a context each: a page closed may hold its GPU memory (a 1 GB store at ratio 2) a while
        ctx = b.new_context(service_workers='block', viewport={'width': W, 'height': H}, device_scale_factor=ratio)
        tag = f'flat, ratio {ratio}, {sd} device px a tile'
        pg, errs = page(ctx, f'{FLAT}&zoom={sd / ratio}')
        done = wait(pg, FILLED)
        if not pg.evaluate('!!window.__v2'):
            check(False, f"{tag}: the map never drew: {pg.evaluate('document.getElementById(`status`).textContent')!r}; {errs[:3]}"); ctx.close(); continue
        r = pg.evaluate(FLATR); s = r['s']
        check(done, f"{tag}: filled ({r['left']} left of {r['total']})")
        check(abs(r['sd'] - sd) < 1e-6, f"{tag}: the view is at {r['sd']:.2f} device px a tile")
        check(r['held'] >= r['total'], f"{tag}: every tile in view holds the size drawn, {r['use']} px ({r['held']} of {r['total']})")
        if s['fallback']:
            P = r['pxs']; up = P[P.index(r['use']) + 1]; caps = dict(zip(P, s['caps']))
            check(s['want'] > r['use'] and s['n'] > 0.9 * caps[up] and (r['use'] == 16 or s['n'] <= 0.9 * caps[r['use']]),
                  f"{tag}: the cap fallback: {s['want']} px wanted, {r['use']} px drawn, the largest whose store holds the view ({s['n']:.0f} tiles counted; caps {s['caps']})")
        else:
            want = next((p for p in PX if p >= sd), PX[-1])
            check(r['use'] == want, f"{tag}: drawn from {r['use']} px, the smallest size at least the tile's {sd} device px ({want} px)")
        check(r['depths'] == {str(DEPTH(r['use'])): r['made']}, f"{tag}: every decode went to depth {DEPTH(r['use'])}: {r['made']} decodes, by depth {r['depths']}")
        check(not errs, f'{tag}: no errors: {errs[:3]}')
        ctx.close()

def t1(b):
    flat_view(b, 1200, 800, 1, [50, 80, 110, 140])
    flat_view(b, 1600, 1000, 2, [50, 80, 110, 140])

GLOBER = "({ s: __globe.sizes, inView: __globe.inView, made: __globe.made, left: __globe.left, remade: __globe.remade, depths: { ...__v2.depths }, tiers: __tiles.globe.tiers.slice(0, -1).map((t) => [t.shape.px, t.size, t.cap]) })"
GFILLED = 'window.__globe && __globe.inView > 20 && __globe.left === 0 && __globe.made > 20 && __globe.sizes.short === 0'

def t2(b):
    ctx = b.new_context(service_workers='block', viewport={'width': 1000, 'height': 700})
    for z in (20, 80, 110, 140):
        tag = f'globe level 5, {z} px a cell'
        pg, errs = page(ctx, f'{GLOBE}&zoom={z}')
        done = wait(pg, GFILLED); pg.wait_for_timeout(1000)  # __v2.depths: as of the readout, every 250 ms
        r = pg.evaluate(GLOBER); s = r['s']
        check(done, f"{tag}: filled ({r['left']} left, {r['made']} made, {r['inView']} in view)")
        check(s['short'] == 0, f"{tag}: every cell in view is drawn from the size chosen for it ({s['short']} drawn from less)")
        check(s['small'] == 0, f"{tag}: no cell's chosen size is smaller than it is on screen outside the fallback ({s['small']}; sizes wanted up to {s['want']} px, drawn up to {s['use']} px)")
        want = next(p for p in GPX if p >= z)
        check(s['want'] == want, f"{tag}: the largest size wanted is {s['want']} px ({want} px: the smallest at least the mean cell's size)")
        if s['fallback']:
            up = r['tiers'][[t[0] for t in r['tiers']].index(s['use']) + 1]
            check(s['inView'] > 0.8 * up[2], f"{tag}: the cap fallback for {s['fallback']} cells: {s['use']} px drawn, as the {up[0]} px store ({up[2]} slots) cannot hold the {s['inView']} cells in view")
        else:
            check(s['use'] == want, f"{tag}: the largest size drawn is {s['use']} px")
        top = max(map(int, r['depths'])) if r['depths'] else 0
        check(top == DEPTH(s['use']), f"{tag}: decoded no deeper than the largest size drawn needs ({DEPTH(s['use'])}): by depth {r['depths']}")
        check(not errs, f'{tag}: no errors: {errs[:3]}')
        pg.close()
    ctx.close()

def t3(b):
    for z, want in ((100, 128), (140, 256)):
        ctx = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800})
        pg, errs = page(ctx, f'{FLAT}&zoom={z}')
        done = wait(pg, FILLED); r = pg.evaluate(FLATR)
        check(done and r['made'] == r['total'] and r['depths'] == {str(want): r['made']},
              f"no wasted decode, flat at {z} px a tile: {r['made']} decodes for the {r['total']} tiles in view, by depth {r['depths']} (all {want})")
        check(not errs, f'no wasted decode, flat at {z} px: no errors: {errs[:3]}')
        pg.close(); ctx.close()
    ctx = b.new_context(service_workers='block', viewport={'width': 1000, 'height': 700})
    pg, errs = page(ctx, f'{GLOBE}&zoom=100')
    done = wait(pg, GFILLED); pg.wait_for_timeout(1000); r = pg.evaluate(GLOBER)  # __v2.depths: as of the readout, every 250 ms
    check(done and r['remade'] == 0 and r['made'] >= r['inView'] and r['depths'] == {'128': r['made']},
          f"no wasted decode, globe at 100 px a cell: {r['made']} decodes for {r['inView']} cells in view, {r['remade']} of them made again, by depth {r['depths']} (all 128)")
    check(not errs, f'no wasted decode, globe: no errors: {errs[:3]}')
    pg.close(); ctx.close()

def t4(b):
    # filled at hi px a tile (size `px`), zoomed out to lo (the size below: the new tiles get only that), then, paused,
    # zoomed back in to hi about a point near a corner, so the view holds both; released, only the tiles without `px` px
    # are decoded, each once, to its depth
    for hi, lo, px in ((80, 50, 128), (160, 100, 256)):
        ctx = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800})
        pg, errs = page(ctx, f'{FLAT}&zoom={hi}')
        tag = f'zoom in across {[p for p in PX if p < px][-1]} px ({lo} -> {hi} px a tile)'
        ok = wait(pg, FILLED)
        # a wheel notch on #map itself, at (fx, fy) of its box (the panel lies over its right side)
        wheel = lambda fx, fy, dy: pg.evaluate(f"(() => {{ const c = document.getElementById('map'), r = c.getBoundingClientRect(); c.dispatchEvent(new WheelEvent('wheel', {{ deltaY: {dy}, clientX: r.left + {fx} * r.width, clientY: r.top + {fy} * r.height, cancelable: true }})); }})()")
        wheel(0.5, 0.5, math.log(hi / lo) / 0.0015)
        ok = ok and wait(pg, f'Math.abs(__v2.namesAt.view[2] - {lo}) < 0.01', 30000) and (pg.wait_for_timeout(1000) or True) and wait(pg, FILLED)
        pg.keyboard.press('p'); pg.wait_for_timeout(300)
        wheel(0.85, 0.85, -math.log(hi / lo) / 0.0015)
        ok = ok and wait(pg, f'Math.abs(__v2.namesAt.view[2] - {hi}) < 0.01', 30000); pg.wait_for_timeout(1000)
        a = pg.evaluate(FLATR)
        pg.keyboard.press('p')
        ok = ok and wait(pg, FILLED); pg.wait_for_timeout(1000)
        z = pg.evaluate(FLATR)
        d = {k: z['depths'].get(k, 0) - a['depths'].get(k, 0) for k in z['depths'] if z['depths'].get(k, 0) != a['depths'].get(k, 0)}
        n = a['lack'][str(px)]
        check(ok and a['held_'] and a['rect'] == a['total'], f"{tag}: filled at {hi} and {lo} px a tile, paused at {hi} again ({a['total']} tiles in view, {n} of them without {px} px)")
        check(0 < n < a['total'], f"{tag}: the view holds both tiles decoded at {px} px and tiles decoded to less ({n} of {a['total']} without {px} px)")
        check(z['made'] - a['made'] == n and d == ({str(px): n} if n else {}),
              f"{tag}: released, {z['made'] - a['made']} decodes ({d}), one for each of the {n} tiles without {px} px; {z['left']} left")
        check(not errs, f'{tag}: no errors: {errs[:3]}')
        pg.close(); ctx.close()

FLUXN = "(() => { const m = /Decoded \\(FLUX\\.2\\)\\s*([\\d,]+)/.exec(document.getElementById('stats').innerText); return m ? +m[1].replace(/,/g, '') : 0; })()"  # the readout's FLUX.2 count (map_tiles.py)

def t5(b):
    # refining with the full FLUX.2 decoder (on by default) starts where 256 px is drawn: past 128 device px a tile (or a
    # cell). Below that, at 128 px (125 a tile and 110 a cell: still drawn from 128 px), no page fetches
    # the decoder (vae_dec.bin: a GET; a HEAD at load only asks whether it is there) nor refines a tile, once filled.
    for tag, url, ready, refines in [('the default view (84 px a tile)', URL + '?nf=0&mini=0', FILLED, False),
                                     ('flat at 125 px a tile', URL + '?layout=all&nf=0&mini=0&zoom=125', FILLED, False),
                                     ('flat at 140 px a tile', URL + '?layout=all&nf=0&mini=0&zoom=140', FILLED, True),
                                     ('globe level 5 at 110 px a cell', URL + '?layout=globe&glevel=5&nf=0&zoom=110', GFILLED, False),
                                     ('globe level 5 at 140 px a cell', URL + '?layout=globe&glevel=5&nf=0&zoom=140', GFILLED, True)]:
        # a context each: the decoder, once fetched, is read from the browser's storage, with no request to see
        ctx = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800}); pg = ctx.new_page(); got, errs = [], []
        pg.on('request', lambda r: got.append(r.url) if r.method == 'GET' and 'vae_dec.bin' in r.url else None)
        pg.on('pageerror', lambda e: errs.append(str(e)))
        pg.goto(url, wait_until='load')
        done = wait(pg, ready)
        if refines:
            ok = wait(pg, f'{FLUXN} >= 1', 300000); n = pg.evaluate(FLUXN)
            check(done and ok, f'refining, {tag}: refining starts ({n} tiles refined; the decoder fetched {len(got)} times)')
        else:
            pg.wait_for_timeout(5000); n = pg.evaluate(FLUXN)
            check(done and n == 0 and not got, f'no refining, {tag}: filled, then 5 s on: {n} tiles refined, the decoder fetched {len(got)} times')
        check(not errs, f'refining, {tag}: no errors: {errs[:3]}')
        ctx.close()

def t6(b):
    # the readout's time to finish prices the globe's cells still to make at the depth the view asks for (__v2.finishDepth)
    ctx = b.new_context(service_workers='block', viewport={'width': 1000, 'height': 700})
    for z, want in ((40, 64), (80, 128), (140, 256)):
        pg, errs = page(ctx, f'{GLOBE}&zoom={z}')
        ok = wait(pg, 'window.__globe && __globe.inView > 20 && window.__v2 && __v2.layout === "globe"', 300000); pg.wait_for_timeout(1500)
        d = pg.evaluate('window.__v2.finishDepth')
        check(ok and d == want, f'time to finish, globe level 5 at {z} px a cell: priced at depth {d} (the view asks for {want})')
        check(not errs, f'time to finish, {z} px: no errors: {errs[:3]}')
        pg.close()
    ctx.close()

def t7(b):
    # no zoom shows fewer pixels than ac5a01b did: at 1600 x 1000 CSS, ratio 2, every zoom where ac5a01b drew 256 px
    # (flat 100, 110, 130, 180 device px a tile; globe level 7 at 180 px a cell) is drawn from an image at least as large
    # as the tile and no smaller than that: 128 px up to 128 device px, 256 past it, with no fallback.
    # Read once the view draws (the size follows from the zoom and the stores).
    ctx = b.new_context(service_workers='block', viewport={'width': 1600, 'height': 1000}, device_scale_factor=2)
    for view, sd in [('flat', 100), ('flat', 110), ('flat', 130), ('flat', 180), ('globe', 180)]:
        tag = f'1600 x 1000 at ratio 2, {view} at {sd} device px'
        if view == 'flat':
            pg, errs = page(ctx, f'{FLAT}&zoom={sd / 2}')
            ok = wait(pg, 'window.__v2 && __v2.viewTotal > 0 && __v2.sizes && __v2.sizes.sd > 0', 300000); pg.wait_for_timeout(1500)
            s = pg.evaluate('__v2.sizes'); fb = s['fallback']
        else:
            pg, errs = page(ctx, f'{URL}?layout=globe&flux=0&nf=0&zoom={sd / 2}')
            ok = wait(pg, 'window.__globe && __globe.inView > 0 && __globe.frames > 5 && __globe.sizes', 300000); pg.wait_for_timeout(1500)
            s = pg.evaluate('__globe.sizes'); fb = s['fallback'] > 0
        want = 128 if sd <= 128 else 256
        check(ok and s['use'] == want and not fb, f"{tag}: drawn from {s['use']} px (ac5a01b: 256; {want} wanted), fallback {s['fallback']}")
        check(not errs, f'{tag}: no errors: {errs[:3]}')
        pg.close()
    ctx.close()

SECTIONS = {'t1': t1, 't2': t2, 't3': t3, 't4': t4, 't5': t5, 't6': t6, 't7': t7}
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--enable-unsafe-webgpu'])
    try:
        for name, section in SECTIONS.items():
            if ONLY in (None, name): section(b)
    finally: b.close()
print('all passed' if not check.failed else f'{check.failed} failed'); sys.exit(1 if check.failed else 0)
