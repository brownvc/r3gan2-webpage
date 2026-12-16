"""Is the working tree slower than a base commit? A paired check, for scheduler and tile-loop changes. Needs the GPU
(about 15-20 minutes at 4 rounds), the laptop on AC and left alone; not part of quick.py.
python tests/perf.py BASE_REF [--rounds 4]
BASE_REF is checked out into a temporary git worktree and served on 127.0.0.1:8769 (A); the working tree is the server
already running on 8768 (B). Every scenario runs on both, `rounds` times, with a 60 s cool-down
between rounds; which side goes first alternates by scenario and by round (A B, B A, ...: the second of a pair runs on a
GPU the first has warmed, so over an even number of rounds each side is second as often), in one headed Chrome with the tests' profile (tests/.profile), so each side's weights are fetched once
ever (they are kept per origin: localhost:8769's on this script's first run). The HTTP cache is off, so each side runs
the files its server has now. The worktree and its server are removed at the end, also on an error or Ctrl-C.
Scenarios (model S, noise seed 2026, 1280 x 720 at device scale 1, the panel open as a visitor first sees it):
  1 globe fill        the 3080 comparison's link (level 7, zoom 5.3): tiles a second over the 30 s after the first tile
  2 flat fill         32 px a tile (~950 tiles): tiles a second from the first tile, for 30 s or until the view is full
  3 flat drag         64 px a tile, full; then ArrowRight held 10 s (the page's own pan, 300 CSS px/s): tiles a second
                      during it, and the mean of the longest 5% of the page's frame intervals (requestAnimationFrame
                      times; a mean, since a percentile of them moves in steps of a display frame)
  4 noise-globe drag  Globe layout (level 7, 64 px cells), full; the noise globe dragged in a circle for 5 s: cells
                      finished a second during it (only the spun classes' cells are made again)
  5 FLUX.2 refine     flux=1 at 512 px a tile: seconds from the view full (settled) until its refines are done
                      (the full decoder's counts unchanged for 3 s); not measured unless every tile in view is
                      refined, and A and B of a round refine the same number
Per measure: the median of A, of B, B/A, the spread of A ((max - min) / median among its rounds run first, and among
those run second: the larger; n/a under 4 rounds), the order effect (A run second / A run first, medians), and
  FAIL   a rate (tiles/s, cells/s) with B/A < 0.93, or a time (refine s, worst frames) with B/A > 1.10
  NOISY  A's own spread is over that margin (7% for a rate, 10% for a time): no verdict, run more rounds
  PASS   otherwise.
Exit 1 only on a measured FAIL; 2 on any NOISY or any run not measured (no verdict) with no FAIL, and on any set-up
error (no server on 8768, or not this working tree's; 8769 taken; BASE_REF not a commit); 0 when every measure PASSes.
--only 1,3 runs those scenarios; --cool S the cool-down; --no-warm skips the unmeasured first load of each side (flat,
globe + noise globe, FLUX.2: so weights, decoder and kernel timings are in place before round 1); --selftest checks
the arithmetic without a browser."""
import argparse, math, os, shutil, statistics, subprocess, sys, tempfile, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
A_PORT = 8769
RATE_MIN, TIME_MAX = 0.93, 1.10  # FAIL: a rate's B/A under RATE_MIN, a time's over TIME_MAX
FILL_MS, PAN_MS, SPIN_MS = 30000, 10000, 5000
PAN_PX_S = 300  # the page's arrow-key pan (pathMotion, map.html)
IGNORED = ['vae_dec.json', 'vae_dec.bin', 'vae_dec_ref.json', 'vae_dec_ref.bin']  # not in git, but served next to the page: A gets them too

Q = 'map.html?m=s&n=2026&mini=0'
L_GLOBE = 'map.html?m=s&flux=0&n=2026&ng=0&mini=0&layout=globe&glevel=7&zoom=5.3'  # the 3080 comparison's link, as it is
L_FLAT = Q + '&flux=0&ng=0&zoom=32'
L_DRAG = Q + '&flux=0&ng=0&zoom=64'
L_NOISE = Q + '&flux=0&layout=globe&glevel=7&zoom=64'
L_FLUX = Q + '&flux=1&ng=0&zoom=512'
# higher is better ('hi': a rate) or lower ('lo': a time)
KIND = {'1 globe fill, tiles/s': 'hi', '2 flat fill, tiles/s': 'hi', '3 flat drag, tiles/s': 'hi', '3 flat drag, worst 5% frame ms': 'lo',
        '4 noise-globe drag, cells/s': 'hi', '5 FLUX.2 refine, s': 'lo'}

# In every page, before its own scripts: the panel as a first visit has it (it is remembered per origin, and A and B are
# two origins); __perf.s, a row [ms, made, left, full-decoder slices, decodes] each time one of them changes (asked every
# 20 ms; __globe's counts move every frame, __v2's with the readout, every 250 ms); __perf.f, frame times while __perf.raf.
INIT = """(() => {
  try { localStorage.removeItem('r3gan2-map-panel'); } catch (e) {}
  const P = (window.__perf = { s: [], f: [], raf: false });
  setInterval(() => {
    const v = window.__v2, g = window.__globe && window.__globe.on ? window.__globe : null;
    if (!v && !g) return;
    const f = v && v.full, r = [performance.now(), g ? g.made : v.made, g ? g.left : v.left, f ? f.slices : 0, f ? f.decodes : 0], l = P.s[P.s.length - 1];
    if (!l || l[1] !== r[1] || l[2] !== r[2] || l[3] !== r[3] || l[4] !== r[4]) P.s.push(r);
  }, 20);
  const tick = (t) => { if (P.raf) P.f.push(t); requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
})();"""
FULL = 'window.__v2 && __v2.viewTotal > 0 && __v2.left === 0 && __v2.made > 0'  # the flat view is filled
GLOBE_FULL = 'window.__globe && __globe.on && __globe.left === 0 && __globe.made > 20 && window.__noise && __noise.shown'
FIRST = 'window.__perf && __perf.s.some((r) => r[1] > 0)'  # the first tile is made
# FILL_MS after the first tile, or the view full (nothing left, and no count moved for 0.5 s)
FILLED = """(() => { const s = __perf.s, i = s.findIndex((r) => r[1] > 0), l = s[s.length - 1], now = performance.now();
  return i >= 0 && (now - s[i][0] > %d || (l[2] === 0 && now - l[0] > 500)); })()""" % FILL_MS
# refining is over: a full decode done, and no count moved for 3 s
REFINED = '(() => { const s = __perf.s, l = s[s.length - 1]; return !!l && l[4] > 0 && performance.now() - l[0] > 3000; })()'
STATE = """({ v2: window.__v2 && { layout: __v2.layout, viewTotal: __v2.viewTotal, left: __v2.left, made: __v2.made, full: __v2.full },
  globe: window.__globe && { on: __globe.on, level: __globe.level, left: __globe.left, made: __globe.made },
  noise: window.__noise && { shown: __noise.shown, decoded: __noise.decoded, n: __noise.n }, rows: window.__perf && __perf.s.length })"""

def rate(rows, t0, t1, col=1):
    """count a second between the first and the last time column col changed within [t0, t1] ms. Between changes,
    not over the whole window: __v2's counts are as of the readout's last tick, so the window's ends would be 250 ms out."""
    ch, last = [], None
    for r in rows:
        if r[col] != last:
            last = r[col]
            if t0 <= r[0] <= t1: ch.append(r)
    if len(ch) < 2 or ch[-1][0] - ch[0][0] < 1000:
        raise ValueError(f'too little made to time: {len(ch)} changes of the count in {(t1 - t0) / 1000:.1f} s (a larger view, or the hook is not there on this side)')
    return (ch[-1][col] - ch[0][col]) / (ch[-1][0] - ch[0][0]) * 1000

def p95(xs):
    xs = sorted(xs); return xs[int(0.95 * (len(xs) - 1))]

def worst(d):
    """the mean of the longest 5% of d"""
    d = sorted(d); return statistics.mean(d[int(.95 * len(d)):])

def order(r, i):
    """the sides in running order, for round r (from 0) and the i-th scenario"""
    return 'AB' if (r + i) % 2 == 0 else 'BA'

def exit_code(bad, failed, noisy):
    """1: a FAIL; 2: no FAIL but a NOISY or a run not measured; 0: every measure PASSed"""
    return 1 if bad else 2 if failed or noisy else 0

def refined_all(n, in_view):
    if n < in_view: raise RuntimeError(f'{n} tiles refined of the {in_view} in view')
    return n

def verdict(kind, A, B, first=None):
    """first: for each of A's rounds, whether A ran before B in it (None: in all).
    -> (median A, median B, B/A, A's spread, PASS / FAIL / NOISY, the order effect). The spread is (max - min) / median
    among A's rounds of one order (run first, or run second), the larger of the two: across the orders it would also
    hold the order effect, which is the same every time. None when neither order has two rounds. The order effect:
    the median of A run second / of A run first (None unless there are both)."""
    a, b = statistics.median(A), statistics.median(B); ratio = b / a if a else math.inf
    first = first or [True] * len(A)
    G = [[x for x, f in zip(A, first) if f], [x for x, f in zip(A, first) if not f]]
    sp = [(max(g) - min(g)) / statistics.median(g) for g in G if len(g) > 1 and statistics.median(g)]
    spread = max(sp) if sp else None
    effect = statistics.median(G[1]) / statistics.median(G[0]) if G[0] and G[1] and statistics.median(G[0]) else None
    margin = 1 - RATE_MIN if kind == 'hi' else TIME_MAX - 1
    if spread is not None and spread > margin: v = 'NOISY'
    else: v = 'FAIL' if (ratio < RATE_MIN if kind == 'hi' else ratio > TIME_MAX) else 'PASS'
    return a, b, ratio, spread, v, effect

def selftest():
    assert verdict('hi', [100, 101, 99], [95, 96, 94])[4] == 'PASS' and verdict('hi', [100, 101, 99], [92, 93, 91])[4] == 'FAIL'
    assert verdict('lo', [10, 10.2], [11, 11.1])[4] == 'PASS' and verdict('lo', [10, 10.2], [11.5, 11.6])[4] == 'FAIL'
    assert verdict('hi', [100, 110, 90], [50, 50, 50])[4] == 'NOISY' and verdict('lo', [10, 10.9], [20, 20])[4] == 'FAIL'
    assert verdict('hi', [100], [80])[3] is None and verdict('hi', [100], [80])[4] == 'FAIL'
    # a steady order effect of 15% (A second is slower) is not noise: the spread is within each order
    o = [True, False, True, False]; v = verdict('hi', [100, 85, 101, 86], [100, 86, 101, 85], o)
    assert v[4] == 'PASS' and abs(v[3] - 1 / 85.5) < 1e-9 and abs(v[5] - 85.5 / 100.5) < 1e-9
    assert verdict('hi', [100, 85, 101, 86], [100, 86, 101, 85])[4] == 'NOISY'  # as it read with the orders mixed
    assert verdict('hi', [100, 85, 120, 86], [100, 86, 101, 85], o)[4] == 'NOISY'  # real noise within one order
    v = verdict('hi', [100, 85], [80, 70], [True, False]); assert v[3] is None and v[4] == 'FAIL' and v[5] == 0.85  # one round an order: no spread
    assert verdict('hi', [100, 101], [100, 100])[5] is None
    rows = [[0, 0, 9, 0, 0], [1000, 10, 8, 0, 0], [1100, 10, 7, 0, 0], [2000, 30, 5, 0, 0], [3000, 50, 0, 0, 0], [9000, 60, 0, 0, 0]]
    assert rate(rows, 1000, 5000) == 20 and abs(rate(rows, 0, 3000) - 50 / 3) < 1e-9
    try: rate(rows, 2500, 5000); assert False
    except ValueError: pass
    assert p95(range(101)) == 95 and p95([16.7] * 99 + [50]) == 16.7
    assert abs(worst([16.7] * 95 + [33.3] * 5) - 33.3) < 1e-9 and abs(worst([16.7] * 98 + [33.3, 50]) - (3 * 16.7 + 33.3 + 50) / 5) < 1e-9 and worst([20]) == 20
    assert [order(r, i) for r in range(2) for i in range(3)] == ['AB', 'BA', 'AB', 'BA', 'AB', 'BA']
    for i in range(5): assert sum(order(r, i)[1] == 'B' for r in range(4)) == 2  # over 4 rounds each side is second twice
    assert [exit_code(*x) for x in [(True, True, True), (True, False, False), (False, True, False), (False, False, True), (False, False, False)]] == [1, 1, 2, 2, 0]
    assert refined_all(8, 8) == 8 and refined_all(9, 8) == 9
    try: refined_all(7, 8); assert False
    except RuntimeError: pass
    # the rounds and the table, with no browser: a page that does nothing, scenarios that give set values
    import contextlib, io
    class Page:
        def goto(self, *a, **k): pass
        def evaluate(self, *a, **k): return '?'
    def fake(slow=1.0, broken=False, counts=(8, 8), n=5):
        def one(pg, url): return {'1 globe fill, tiles/s': 100.0 if url == 'A' else 100.0 * slow}, 'fake'
        def two(pg, url):
            if broken and url == 'B': raise RuntimeError('no tiles')
            return {'2 flat fill, tiles/s': 50.0}, 'fake'
        def three(pg, url): return {'3 flat drag, tiles/s': 20.0, '3 flat drag, worst 5% frame ms': 30.0}, 'fake'
        def four(pg, url): return {'4 noise-globe drag, cells/s': 40.0}, 'fake'
        def five(pg, url): return {'5 FLUX.2 refine, s': 12.0}, 'fake', counts[url == 'B']
        out = io.StringIO()
        with contextlib.redirect_stdout(out): code = rounds_of(Page(), [], {'A': 'A', 'B': 'B'}, 4, [], 0, False, [('1', one), ('2', two), ('3', three), ('4', four), ('5', five)][:n])
        return code, out.getvalue()
    code, out = fake(); assert code == 0 and out.count('  PASS  ') == 6 and 'ERROR' not in out and 'round 4 B  5 FLUX.2 refine, s: 12.00' in out, out
    code, out = fake(slow=0.9); assert code == 1 and out.count('  FAIL  ') == 1 and out.count('  PASS  ') == 5, out
    code, out = fake(broken=True); assert code == 2 and out.count('NOT MEASURED (no tiles)') == 4 and '2 flat fill, tiles/s           ERROR: 4 of A and 0 of B' in out and out.count('  PASS  ') == 5, out
    code, out = fake(counts=(8, 7)); assert code == 2 and out.count('NOT COMPARABLE (A did 8, B 7') == 4 and '5 FLUX.2 refine, s             ERROR' in out, out
    code, out = fake(slow=0.9, broken=True); assert code == 1, out  # a FAIL outranks a run not measured
    code, out = fake(n=4); assert code == 2 and '5 FLUX.2 refine, s             ERROR: 0 of A and 0 of B' in out, out  # a scenario that never ran
    print('selftest ok')

# ---- the scenarios: (pg, the side's url) -> ({measure: value}, a line about the run[, a count A and B must share]) ----
def load(pg, url, link, ready, timeout=120000):
    pg.goto(url + link, wait_until='load'); pg.bring_to_front(); pg.mouse.move(5, 5)
    pg.wait_for_function(ready, polling=100, timeout=timeout)

def fill(label, link):
    def run(pg, url):
        load(pg, url, link, FIRST); pg.wait_for_function(FILLED, polling=100, timeout=FILL_MS + 15000)
        rows = pg.evaluate('__perf.s'); t0 = next(r[0] for r in rows if r[1] > 0); win = [r for r in rows if r[0] <= t0 + FILL_MS]
        return {label: rate(rows, t0, t0 + FILL_MS)}, f'{win[-1][1]} made in {(win[-1][0] - t0) / 1000:.1f} s, {win[-1][2]} left; in view {pg.evaluate("__v2.viewTotal")}'
    return run

def drag(pg, url):
    load(pg, url, L_DRAG, FULL); pg.wait_for_timeout(1000)
    n = pg.evaluate('__v2.viewTotal'); v0 = pg.evaluate('__path.view')
    pg.keyboard.down('ArrowRight')
    try:
        t0 = pg.evaluate('(__perf.f.length = 0, __perf.raf = true, performance.now())'); pg.wait_for_timeout(PAN_MS)
        t1 = pg.evaluate('(__perf.raf = false, performance.now())')
    finally: pg.keyboard.up('ArrowRight')
    pg.wait_for_timeout(600); v1 = pg.evaluate('__path.view'); rows, f = pg.evaluate('[__perf.s, __perf.f]')  # 600 ms: __path is the readout's
    moved, want = (v1[0] - v0[0]) * v1[2], PAN_PX_S * (t1 - t0) / 1000
    # the window lost the keyboard (the page drops the arrows on blur), or the view reached the map's edge
    if moved < 0.5 * want: raise RuntimeError(f'the view moved {moved:.0f} CSS px of {want:.0f}: was the browser window left in front, untouched?')
    if len(f) < 20: raise RuntimeError(f'{len(f)} frames in {(t1 - t0) / 1000:.1f} s')
    d = [b - a for a, b in zip(f, f[1:])]
    return ({'3 flat drag, tiles/s': rate(rows, t0, t1), '3 flat drag, worst 5% frame ms': worst(d)},
            f'moved {moved:.0f} of {want:.0f} px, {len(f)} frames, mean {sum(d) / len(d):.1f} ms, p95 {p95(d):.1f} ms, max {max(d):.0f} ms; in view {n}')

def spin(pg, url):
    load(pg, url, L_NOISE, GLOBE_FULL)
    try: pg.wait_for_function('__noise.decoded >= __noise.n', polling=100, timeout=60000)  # the noise globe's own tiles, so they are not made in the drag
    except Exception: pass
    pg.wait_for_function(GLOBE_FULL, polling=100, timeout=30000); pg.wait_for_timeout(1000)
    b = pg.evaluate('(() => { const r = document.getElementById("gmini").getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2, Math.min(r.width, r.height)]; })()')
    cx, cy, R = b[0], b[1], 0.3 * b[2]
    at = pg.evaluate('([x, y]) => { const e = document.elementFromPoint(x, y); return e ? e.id || e.tagName : "nothing"; }', [cx, cy])
    if at != 'gmini' or R < 10: raise RuntimeError(f'the noise globe is not there to drag: {at} at its centre, {b[2]:.0f} px across')
    n = pg.evaluate('__globe.inView'); pg.mouse.move(cx, cy); pg.mouse.down()
    try:
        t0 = pg.evaluate('performance.now()'); w0 = time.time()
        while (t := time.time() - w0) < SPIN_MS / 1000:  # a circle, half a turn a second: the same speed all the way round, however many moves fit
            pg.mouse.move(cx + R * math.cos(math.pi * t), cy + R * math.sin(math.pi * t)); pg.wait_for_timeout(16)
        t1 = pg.evaluate('performance.now()')
    finally: pg.mouse.up()
    rows = pg.evaluate('__perf.s'); spun = pg.evaluate('Object.keys(__noise.spun)')
    if not spun: raise RuntimeError('the drag turned no class (__noise.spun is empty)')
    return {'4 noise-globe drag, cells/s': rate(rows, t0, t1)}, f'classes turned {spun}; cells in view {n}'

def refine(pg, url):
    load(pg, url, L_FLUX, FULL, 300000); pg.wait_for_function(REFINED, polling=100, timeout=300000)
    rows = pg.evaluate('__perf.s'); ts = next(r[0] for r in rows if r[1] > 0 and r[2] == 0); te = rows[-1][0]
    if te <= ts: raise RuntimeError('refining was over before the view was full')
    t1 = next((r[0] for r in rows if r[3] > 0), ts); n = refined_all(rows[-1][4], pg.evaluate('__v2.viewTotal'))
    # n (the third value): what A and B of a round must agree on, or neither's time is kept
    return {'5 FLUX.2 refine, s': (te - ts) / 1000}, f'{n} tiles refined, {rows[-1][3]} slices; {(te - t1) / 1000:.1f} s from the first slice; in view {pg.evaluate("__v2.viewTotal")}', n

SCEN = [('1', fill('1 globe fill, tiles/s', L_GLOBE)), ('2', fill('2 flat fill, tiles/s', L_FLAT)), ('3', drag), ('4', spin), ('5', refine)]
WARM = [(L_FLAT, FULL, 300000), (L_NOISE, GLOBE_FULL, 300000), (L_FLUX, FULL + ' && __v2.full.decodes > 0', 600000)]

def rounds_of(pg, errs, urls, rounds, only, cool, warm, scen):
    """the warm-up, the rounds and the table, on a page that is open (errs: its page errors, a list) -> the exit code.
    Apart from the launch (measure()), so that --selftest runs it on a stand-in page with stand-in scenarios."""
    got = {k: {'A': [], 'B': [], 'A1': []} for k in KIND}  # A1: for each of A's values, whether A ran first
    failed = []
    def state():
        try: return pg.evaluate(STATE)
        except Exception: return '?'
    if warm:
        for side in 'AB':
            for link, ready, ms in WARM:
                t = time.time()
                try: load(pg, urls[side], link, ready, ms); print(f'warm {side}: {time.time() - t:.0f} s  {link}', flush=True)
                except Exception as e: print(f'warm {side}: NOT READY ({str(e).splitlines()[0][:120]})  {link}; page: {state()}', flush=True)
        pg.goto('about:blank')
    for r in range(rounds):
        if r or warm: print(f'cooling down {cool} s', flush=True); time.sleep(cool)
        for i, (name, fn) in enumerate(scen):
            if only and name not in only: continue
            same = {}
            for side in order(r, i):
                errs.clear()
                try:
                    vals, info, *n = fn(pg, urls[side]); same[side] = n
                    for k, v in vals.items():
                        got[k][side].append(v)
                        if side == 'A': got[k]['A1'].append(order(r, i)[0] == 'A')
                        print(f'round {r + 1} {side}  {k}: {v:.2f}   ({info})', flush=True)
                except Exception as e:
                    failed.append(name); print(f'round {r + 1} {side}  scenario {name}: NOT MEASURED ({str(e).splitlines()[0][:200]}); page: {state()}; errors: {errs[:2]}', flush=True)
                finally: pg.goto('about:blank')  # the GPU idle between runs
            if len(same) == 2 and same['A'] != same['B']:
                failed.append(name); print(f"round {r + 1}     scenario {name}: NOT COMPARABLE (A did {same['A'][0]}, B {same['B'][0]}: not the same work)", flush=True)
    print(f"\n{'measure':30} {'A (base)':>10} {'B (tree)':>10} {'B/A':>7} {'A spread':>9} {'A 2nd/1st':>9}  rule")
    bad = noisy = False
    for k, kind in KIND.items():
        A, B = got[k]['A'], got[k]['B']
        if only and k[0] not in only: continue
        if not A or not B or k[0] in failed: failed.append(k[0]); print(f'{k:30} ERROR: {len(A)} of A and {len(B)} of B measured in {rounds} rounds'); continue
        a, b, ratio, spread, v, eff = verdict(kind, A, B, got[k]['A1']); bad = bad or v == 'FAIL'; noisy = noisy or v == 'NOISY'
        rule = f'B/A >= {RATE_MIN}' if kind == 'hi' else f'B/A <= {TIME_MAX}'
        print(f"{k:30} {a:10.2f} {b:10.2f} {ratio:7.3f} {'n/a' if spread is None else f'{spread:.1%}':>9} {'n/a' if eff is None else f'{eff:.3f}':>9}  {v}  ({rule})")
    return exit_code(bad, failed, noisy)

def measure(urls, rounds, only, cool, warm):
    try: from playwright.sync_api import sync_playwright
    except ImportError as e: stop(f'Playwright is not installed for {sys.executable} ({e}): pip install playwright')
    with sync_playwright() as p:
        try: ctx = p.chromium.launch_persistent_context(os.path.join(HERE, '.profile'), service_workers='block', channel='chrome', headless=False,
                                                        viewport={'width': 1280, 'height': 720}, device_scale_factor=1, args=['--enable-unsafe-webgpu'])
        except Exception as e: stop(f'Chrome did not start (is another test using tests/.profile?): {str(e).splitlines()[0][:200]}')
        try:
            ctx.add_init_script(INIT); pg = ctx.pages[0] if ctx.pages else ctx.new_page(); pg.set_default_timeout(60000); errs = []
            pg.on('pageerror', lambda e: errs.append(str(e)[:200]))
            cdp = ctx.new_cdp_session(pg); cdp.send('Network.enable'); cdp.send('Network.setCacheDisabled', {'cacheDisabled': True})
            return rounds_of(pg, errs, urls, rounds, only, cool, warm, SCEN)
        finally: ctx.close()

def reachable(url):
    try: return urllib.request.urlopen(url + 'map.html', timeout=5).status == 200
    except Exception: return False

def stop(text):
    """a set-up error: exit 2 (1 is kept for a measured FAIL)"""
    print(text, flush=True); sys.exit(2)

def git(*a): return subprocess.run(['git', '-C', ROOT, *a], capture_output=True, text=True)

def main(argv=None):
    ap =argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('base_ref', nargs='?', metavar='BASE_REF', help='the commit the working tree is compared with')
    ap.add_argument('--rounds', type=int, default=4, help='even, so each side runs second as often'); ap.add_argument('--only', default='', help='scenarios to run, e.g. 1,3')
    ap.add_argument('--cool', type=int, default=60, help='seconds of cool-down between rounds'); ap.add_argument('--no-warm', action='store_true')
    ap.add_argument('--url', default='http://localhost:8768/', help="the working tree's server"); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest: selftest(); sys.exit(0)
    if not a.base_ref or a.rounds < 1: ap.error('BASE_REF, and at least one round')  # argparse's own exit code: 2
    B = a.url.rstrip('/') + '/'; A = f'http://localhost:{A_PORT}/'
    if not reachable(B): stop(f'no map.html at {B}: start the working tree\'s server (python -m http.server 8768 --bind 127.0.0.1, from {ROOT})')
    try: served = urllib.request.urlopen(B + 'tests/perf.py', timeout=5).read()
    except Exception as e: served = str(e).encode()
    if served != open(__file__, 'rb').read():
        stop(f'{B} is not serving this working tree ({ROOT}): its tests/perf.py differs from this file. Start the server from this folder.')
    if a.rounds < 4: print(f'note: with {a.rounds} rounds the NOISY check is off (it needs two rounds of each order, so 4): every measure reads PASS or FAIL', flush=True)
    if a.rounds % 2: print(f'note: {a.rounds} rounds is odd, so one side runs second (on a warmer GPU) once more than the other', flush=True)
    if reachable(A): stop(f'something already serves {A} (an earlier run\'s server?): stop it first')
    sha = git('rev-parse', '--short', a.base_ref + '^{commit}')
    if sha.returncode: stop(f'not a commit: {a.base_ref} ({sha.stderr.strip()})')
    print(f"A = {a.base_ref} ({sha.stdout.strip()}) on {A}; B = the working tree ({git('rev-parse', '--short', 'HEAD').stdout.strip()}"
          f" + {len(git('status', '--porcelain', '-uno').stdout.splitlines())} changed files) on {B}; {a.rounds} rounds", flush=True)
    wt = tempfile.mkdtemp(prefix='r3gan2-perf-'); srv = None; code = 2
    try:
        r = git('worktree', 'add', '--detach', wt, a.base_ref)
        if r.returncode: stop(f'git worktree add failed: {r.stderr.strip()}')
        for f in IGNORED:  # a hard link (the same drive), else a copy
            if os.path.exists(os.path.join(ROOT, f)):
                try: os.link(os.path.join(ROOT, f), os.path.join(wt, f))
                except OSError: shutil.copy2(os.path.join(ROOT, f), os.path.join(wt, f))
        srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(A_PORT), '--bind', '127.0.0.1', '--directory', wt], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t = time.time()
        while not reachable(A):
            if srv.poll() is not None or time.time() - t > 20: stop(f'the base\'s server did not start on {A}')
            time.sleep(0.3)
        code = measure({'A': A, 'B': B}, a.rounds, [x for x in a.only.split(',') if x], a.cool, not a.no_warm)
    finally:  # also on Ctrl-C and sys.exit
        if srv and srv.poll() is None:
            srv.terminate()
            try: srv.wait(10)
            except Exception: srv.kill()
        if git('worktree', 'remove', '--force', wt).returncode: shutil.rmtree(wt, ignore_errors=True); git('worktree', 'prune')
    sys.exit(code)

if __name__ == '__main__': main()
