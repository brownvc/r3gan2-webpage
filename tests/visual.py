"""Fixed views of every drawing path of the demo, saved and compared: the check a change that should not alter what
is drawn (a refactor) is run against. Needs the GPU (about 5 minutes for all views); not part of quick.py's default run.
python tests/visual.py save NAME [url]    keep every view in tests/.visual/NAME (not in git): <view>.png and <view>.json
python tests/visual.py check NAME [url]   take them again: per view ok / DIFF, the mean difference (of 255 a channel), the share
                                          of pixels more than 24 off, the count of names; beside each failing baseline
                                          <view>.now.png and <view>.diff.png (the difference x 4). Exit 1 on any DIFF.
python tests/visual.py twice [url]        determinism: save to a scratch name, then check against it in a fresh browser
A view passes with no page error, the same count of names, a mean difference under 0.2, under 1e-4 of its pixels over 12 off
and under 1e-5 over 24 off (MEAN, NEAR, FAR, below): two loads of one link draw the same picture, up to the GPU's float variation from load to load.
ONLY=flat-32,globe-whole (environment) takes only those views (for tuning a link). HEADED=1 shows the browser.
Every view is a 1280 x 720 window at device scale 1, model S, noise seed 7, no minimap, the readout and panels hidden."""
import io, json, os, sys, time
import numpy as np
from PIL import Image
from shotcmp import grab, same, HIDE, WRAP, FLAT_READY, GLOBE_READY
HERE = os.path.dirname(os.path.abspath(__file__))
# check's bounds (with the same count of names, and no page error): load-to-load GPU float variation measured at up to mean
# 0.09 and at most 10 of 255 off in any pixel, on 13 Dec, so more than a few pixels over 12 off is a change of the picture
MEAN, FAR = 0.2, 1e-5  # the mean difference of 255 a channel; the share of pixels with a channel more than 24 off
NEAR = (12, 1e-4)  # and the share of pixels with a channel more than 12 off
LIMIT = {'globe-whole': 90, 'globe-limb': 90}  # s to ready before the OVER warning (30 otherwise): slow views kept for coverage

M = lambda q: 'map.html?m=s&n=7&mini=0&' + q + ('' if 'flux=' in q else '&flux=0')
# the globe at level L: full, and its names worked out (__v2.named covers the globe's atlases and ranges while it shows)
GLOBE = lambda L: f'{GLOBE_READY} && __globe.level === {L} && window.__v2 && __v2.named'
# (name, link, ready, how). ready: the page's own test hooks (FLAT_READY: the view full, left === 0, names worked out).
# how: what follows ready, in shoot(). zoom= is CSS px a tile on the flat map (device px here: scale 1), and the size of a
# cell in CSS px on the globe (the radius is never under 0.21 of the window's smaller side: 151 px here).
VIEWS = [
    # flat, tiles drawn from the 32 px store (a tile is drawn from the smallest size at least its size on screen): ~950 tiles
    ('flat-32', M('zoom=32'), FLAT_READY, 'flat'),
    # flat, from the 128 px store (100 px a tile): ~120 tiles
    ('flat-128', M('zoom=100'), FLAT_READY, 'flat'),
    # flat, from the 256 px store, at its own size: ~24 tiles
    ('flat-256', M('zoom=256'), FLAT_READY, 'flat'),
    # flat far out, drawn from the pyramid: map_tiles.py's 'far' look, at the corner of a square of small regions so the
    # view holds a couple of thousand tiles, not a hundred thousand
    ('flat-far', M('zoom=12&region=4&x=9999&y=9999'), FLAT_READY, 'flat'),
    # the Endless layout (its names: the classes' own, endShown)
    ('flat-endless', M('layout=endless&zoom=100'), FLAT_READY, 'flat'),
    # FLUX.2 refining, settled: 512 px a tile (drawn from the 256 px store, where tiles are refined) so only ~8 tiles are
    # refined. Timing pinned: after FLAT_READY and the first full decode, the full decoder's slices, decodes and the tiles
    # left must not move for 3 s (nothing is being refined and nothing waits), then grab()'s 1.5 s.
    ('flat-flux', M('zoom=512&flux=1'), FLAT_READY + ' && __v2.full.decodes > 0', 'flux'),
    # the whole globe: level 5 (5,121 cells face the viewer; at level 7 it would be 82,000, minutes of work), 151 px radius
    ('globe-whole', M('layout=globe&glevel=5&zoom=1'), GLOBE(5), 'globe'),
    # many cells at the limb: level 5 at 14 px a cell, the disc 644 px across, so the cells shrink through 4 px to the limb
    # (the fade to the mean colour) all the way round
    ('globe-limb', M('layout=globe&glevel=5&zoom=14'), GLOBE(5), 'globe'),
    # level 7, mid zoom: 64 px cells (the 64 px store), ~400 cells
    ('globe-7-mid', M('layout=globe&glevel=7&zoom=64'), GLOBE(7), 'globe'),
    # level 8, mid zoom, between sizes: 96 px cells (the 128 px store), ~180 cells
    ('globe-8-mid', M('layout=globe&glevel=8&zoom=96'), GLOBE(8), 'globe'),
    # level 7, close: 256 px cells (the 256 px store), ~30 cells
    ('globe-7-close', M('layout=globe&glevel=7&zoom=256'), GLOBE(7), 'globe'),
    # the noise globe, enlarged (its button pressed once the view is full), with the golden retriever's noise (class 207,
    # the class the map opens on) turned a quarter turn by the link's nc=; shown, where every other view hides it
    ('noise-big', M('zoom=100&nc=207:0,1,0,-1,0,0,0,0,1'), FLAT_READY + ' && window.__noise && __noise.shown && __noise.decoded >= __noise.n', 'noise'),
    # stale tiles dimmed (keep=1: a slider's new value keeps the tiles, dimmed, till each is made again). Timing pinned: on
    # the full view Pause is pressed first, so nothing is made after it; then Truncation is set to 0.6 and every tile in
    # view reads stale and none fresh (__v2.dimmed); the fade to dim takes 200 ms, well inside grab()'s 1.5 s.
    ('flat-stale', M('zoom=100&keep=1'), FLAT_READY, 'stale'),
    # generator.html: one image, fixed seeds (s=, n=) and class (a = b = 207, t = 0), #cv alone. Timing pinned: #hq (the
    # FLUX.2 image laid over it some seconds later) is hidden, and #cv must hold an image unchanged for 1 s.
    ('generator', 'generator.html?m=s&s=1&n=1&a=207&b=207&t=0', 'window.__gfull && document.getElementById("ca").options.length === 1000', 'gen'),
]
WAIT = {'flux': 300000}  # ms to become ready (the full decoder is 199 MB the first time); the others 120 s
MORE = '#minisize { display: none !important; }'  # the noise globe's button: over the map wherever the noise field is on
STATE = """({ v2: window.__v2 && { layout: __v2.layout, viewTotal: __v2.viewTotal, left: __v2.left, made: __v2.made, named: __v2.named, full: __v2.full, dimmed: __v2.dimmed },
  globe: window.__globe && { on: __globe.on, level: __globe.level, left: __globe.left, made: __globe.made, inView: __globe.inView },
  noise: window.__noise && { shown: __noise.shown, decoded: __noise.decoded, n: __noise.n, spun: Object.keys(__noise.spun) } })"""
INFO = {'globe': "(() => { const s = __globe.sizes; return `level ${__globe.level}, ${__globe.inView} cells in view, drawn from ${s ? s.use : '?'} px`; })()",
        'gen': '""'}
FLAT_INFO = "`${__v2.viewTotal} tiles in view, drawn from ${__v2.sizes.use} px (${__v2.drawn})`"

def steady(pg, read, secs, limit, what):
    """read() unchanged for secs seconds (asked 4 times a second), within limit seconds"""
    t0 = at = time.time(); last = read()
    while time.time() - at < secs:
        if time.time() - t0 > limit: raise TimeoutError(f'{what}: not steady for {secs} s within {limit} s')
        pg.wait_for_timeout(250); now = read()
        if now != last: last, at = now, time.time()

def snap(pg, css, names='__v2.names'):
    """grab(), with another list of what to hide"""
    pg.evaluate('document.fonts.ready'); pg.add_style_tag(content=css); pg.wait_for_timeout(1500)
    return Image.open(io.BytesIO(pg.screenshot(clip=pg.evaluate(WRAP)))).convert('RGB'), pg.evaluate(names)

def shoot(pg, url, link, ready, how):
    """-> (image, names showing, seconds to ready, a line about the view)"""
    t = time.time(); pg.goto(url + link, wait_until='load'); pg.bring_to_front(); pg.mouse.move(5, 5)
    pg.wait_for_function(ready, polling=100, timeout=WAIT.get(how, 120000)); secs = time.time() - t
    info = pg.evaluate(INFO.get(how, FLAT_INFO))
    if how == 'gen':
        pg.add_style_tag(content='#hq, #fps, #status { display: none !important; }')
        cv = lambda: Image.open(io.BytesIO(pg.locator('#cv').screenshot())).convert('RGB')
        while max(hi - lo for lo, hi in cv().getextrema()) < 32:  # still blank
            if time.time() - t > 120: raise TimeoutError('#cv holds no image after 120 s')
            pg.wait_for_timeout(250)
        steady(pg, lambda: cv().tobytes(), 1, 60, '#cv'); return cv(), 0, time.time() - t, info
    if how == 'flux':
        steady(pg, lambda: pg.evaluate('[__v2.full.slices, __v2.full.decodes, __v2.left]'), 3, 240, 'refining')
        secs = time.time() - t; info += f", {pg.evaluate('__v2.full.decodes')} tiles refined"
    if how == 'stale':
        pg.evaluate("document.getElementById('pause').click()"); pg.wait_for_timeout(400)  # after any store under way
        pg.evaluate("(() => { const s = document.getElementById('trunc'); s.value = 0.6; s.dispatchEvent(new Event('input')); })()")
        pg.wait_for_function('__v2.dimmed[0] > 0 && __v2.dimmed[2] === 0', polling=50, timeout=10000)
        info += f", stale / of them stale before / fresh: {pg.evaluate('__v2.dimmed')}"
    if how == 'noise':
        spun = pg.evaluate('Object.keys(__noise.spun)')
        if spun != ['207']: raise ValueError(f"the link's nc= was not taken: classes turned {spun}")
        pg.evaluate("document.getElementById('minisize').click()"); pg.mouse.move(5, 5)
        img, names = snap(pg, HIDE.replace('#gmini, ', '') + MORE)  # the noise globe stays; its caption and button go
        return img, names, secs, info + f", noise globe: {pg.evaluate('__noise.decoded')} cells"
    pg.add_style_tag(content=MORE); img, names = grab(pg, how == 'globe')
    return img, names, secs, info

def run(mode, name, url):
    """save or check every view (or ONLY's) in a browser of its own -> (how many failed, how many were taken on)"""
    from playwright.sync_api import sync_playwright
    d = os.path.join(HERE, '.visual', name); bad = ran = 0
    if mode == 'save': os.makedirs(d, exist_ok=True)
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(os.path.join(HERE, '.profile'), service_workers='block', channel='chrome', headless=not os.environ.get('HEADED'),
                                                   viewport={'width': 1280, 'height': 720}, device_scale_factor=1, args=['--enable-unsafe-webgpu'])
        pg = ctx.pages[0] if ctx.pages else ctx.new_page(); pg.set_default_timeout(60000); errs = []
        pg.on('pageerror', lambda e: errs.append(str(e)[:200]))
        # no HTTP cache: the profile's has served a map.html from before an edit (the weights are in Cache Storage, and stay)
        cdp = ctx.new_cdp_session(pg); cdp.send('Network.enable'); cdp.send('Network.setCacheDisabled', {'cacheDisabled': True})
        for view, link, ready, how in VIEWS:
            if ONLY and view not in ONLY: continue
            f = os.path.join(d, view); errs.clear(); ran += 1
            try: img, names, secs, info = shoot(pg, url, link, ready, how)
            except Exception as e:
                try: st = pg.evaluate(STATE)
                except Exception: st = '?'
                print(f'FAIL {view}: not taken ({str(e).splitlines()[0][:160]}); {link}; page: {st}; errors: {errs[:2]}', flush=True); bad += 1; continue
            lim = LIMIT.get(view, 30); took = f"ready in {secs:.1f} s{f' (OVER {lim} s: choose a smaller view)' if secs > lim else ''}; {info}"
            if errs:  # the page threw while the view was made: not a picture to keep or to pass
                print(f'DIFF {view}: page error: {errs[0]} ({len(errs)} in all); {took}', flush=True); bad += 1; continue
            if mode == 'save':
                img.save(f + '.png'); json.dump({'names': names, 'link': link}, open(f + '.json', 'w'))
                print(f'saved {view}: names {names}, {img.size}; {took}', flush=True); continue
            if not (os.path.exists(f + '.png') and os.path.exists(f + '.json')):
                print(f'DIFF {view}: no saved {f}.png / .json (python tests/visual.py save {name})', flush=True); bad += 1; continue
            old = Image.open(f + '.png').convert('RGB'); n0 = json.load(open(f + '.json'))['names']
            if old.size != img.size: ok, line = False, f'size {img.size} vs {old.size}'
            else:
                ok, mean, far = same(img, old, MEAN, FAR)
                near = (np.abs(np.asarray(img, dtype=np.int16) - np.asarray(old, dtype=np.int16)).max(axis=2) > NEAR[0]).mean()
                ok = ok and near < NEAR[1] and names == n0
                line = f'mean diff {mean:.4f}, {near:.4%} of pixels over {NEAR[0]}, {far:.4%} over 24, names {names} (was {n0})'
            print(f"{'ok  ' if ok else 'DIFF'} {view}: {line}; {took}", flush=True); bad += not ok
            for x in ('.now.png', '.diff.png'):  # an earlier failure's, out of date now
                if os.path.exists(f + x): os.remove(f + x)
            if not ok:
                img.save(f + '.now.png')
                if old.size == img.size:
                    dd = np.abs(np.asarray(img, dtype=np.int16) - np.asarray(old, dtype=np.int16))
                    Image.fromarray(np.clip(4 * dd, 0, 255).astype(np.uint8)).save(f + '.diff.png')
        ctx.close()
    return bad, ran

ONLY = [x for x in os.environ.get('ONLY', '').split(',') if x]
if __name__ == '__main__':
    a = sys.argv[1:]; mode = a[0] if a else ''
    if mode not in ('save', 'check', 'twice') or (mode != 'twice' and len(a) < 2): print(__doc__); sys.exit(0 if mode in ('-h', '--help') else 2)
    rest = a[1:] if mode == 'twice' else a[2:]
    url = (rest[0] if rest else 'http://localhost:8768/').rstrip('/') + '/'
    # before any browser: a mistyped view or baseline name is not a run
    unknown = [x for x in ONLY if x not in [v[0] for v in VIEWS]]
    if unknown: print(f"ONLY: no view named {', '.join(unknown)} (views: {', '.join(v[0] for v in VIEWS)})"); sys.exit(2)
    if mode == 'check':
        d = os.path.join(HERE, '.visual', a[1])
        if not (os.path.isdir(d) and any(x.endswith('.png') for x in os.listdir(d))):
            print(f'no saved views in {d} (python tests/visual.py save {a[1]})'); sys.exit(2)
    if mode == 'twice':
        bad, ran = run('save', '_twice', url)
        if not bad: bad, ran = run('check', '_twice', url)
    else: bad, ran = run(mode, a[1], url)
    if not ran: bad = 1
    print(f"{'all ok' if not bad else f'{bad} failed'}: {ran} of {len(VIEWS)} views"); sys.exit(1 if bad else 0)
