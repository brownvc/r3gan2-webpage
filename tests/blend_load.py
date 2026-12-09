"""Raising the Class border blend does not load the page's thread. With the noise field on (the default), each tile's z
needs its class mix's three noise directions (globe.js: directions), an eigendecomposition made on the page's thread as
the tile starts. At the blend's maximum, 0.4, a tile mixes ~13 classes; the matrix is kept at most z's 64 on a side (at
d78806f it was 8 x classes on a side, ~105, and the page nearly froze).
  load: All classes' first view filling, blend 0.1 then 0.4 back to back (the same load on the machine for both), WIN s
    each from the first tile started. Page-thread time (CDP TaskDuration) per tile started at 0.4 is at most RATIO times
    that at 0.1; at 0.4 there are at most LONGN tasks over 50 ms (the longtask observer); the longest is printed, not
    bounded (its ms depend on the machine's speed).
  inputs: the tiles' z and class vectors at blend 0.4 (noise seed 1; the default is random) are those saved at d78806f
    (tests/.blend_load/base.json, not in git), by tile, to within TOL.
Both bounds are a ratio and a count, with room for a machine loaded by other work.
    python tests/blend_load.py [url]          default url: http://localhost:8768/map.html
    python tests/blend_load.py save [url]     save the inputs' base (run at d78806f)"""
import json, os, sys
from playwright.sync_api import sync_playwright

SAVE = len(sys.argv) > 1 and sys.argv[1] == 'save'; A = sys.argv[2 if SAVE else 1:]
URL = A[0] if A else 'http://localhost:8768/map.html'
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.blend_load', 'base.json')
WIN, RATIO, LONGN, TOL, COMMON = 15, 4.5, 20, 1e-4, 100
# The lab's preview and generate wrapped as the page sets window.__lab: starts counted, the first's time, and each tile's
# inputs by tile, the last asked for (makeTile passes its key as keep: preview's 4th argument, generate's 5th). The last:
# the first tiles start before the noise field is on (map.html: motionReady, then setNoiseGlobe), and are made again, so
# only tiles started once the readout says the field is on (__noise.on, set with the readout: it may lag, never lead).
HOOK = """(() => { const t = window.__t = { starts: 0, first: -1, inputs: {}, long: [] }; let lab;
  new PerformanceObserver((l) => { for (const e of l.getEntries()) t.long.push([e.startTime, e.duration]); }).observe({ type: 'longtask', buffered: true });
  Object.defineProperty(window, '__lab', { configurable: true, get: () => lab, set(G) { lab = G;
    for (const [f, at] of [['preview', 3], ['generate', 4]]) { const o = G[f].bind(G); G[f] = (...a) => {
      t.starts++; if (t.first < 0) t.first = performance.now();
      const k = a[at]; if (k !== undefined && window.__noise && __noise.on) t.inputs[k] = [Array.from(a[0]), Array.from(a[1])];
      return o(...a); }; } } }); })()"""

def fill(b, soft):  # -> page-thread ms per tile started, the long tasks' durations (ms), tiles started, the inputs kept
    pg = b.new_context(service_workers='block', viewport={'width': 1600, 'height': 1000}).new_page(); pg.set_default_timeout(180000)
    cdp = pg.context.new_cdp_session(pg); cdp.send('Performance.enable')
    pg.add_init_script(HOOK); pg.goto(URL + f'?soft={soft}&flux=0&n=1', wait_until='load')
    pg.wait_for_function('window.__t.first > 0', polling=50)
    task = lambda: next(m['value'] for m in cdp.send('Performance.getMetrics')['metrics'] if m['name'] == 'TaskDuration')
    m0, (n0, t0) = task(), pg.evaluate('[__t.starts, performance.now()]')
    pg.wait_for_timeout(WIN * 1000)
    m1, r = task(), pg.evaluate(f'({{ n: __t.starts, long: __t.long.filter(([s]) => s >= {t0}).map(([, d]) => d), inputs: __t.inputs }})')
    pg.close(); n = r['n'] - n0
    return 1000 * (m1 - m0) / max(n, 1), r['long'], n, r['inputs']

ok = True
def check(good, msg):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + msg)
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not os.environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    if SAVE:
        *_, inputs = fill(b, 0.4); os.makedirs(os.path.dirname(BASE), exist_ok=True)
        json.dump(inputs, open(BASE, 'w')); print(f'saved {len(inputs)} tiles\' inputs at blend 0.4 to {BASE}'); b.close(); sys.exit(0)
    lo, lo_long, lo_n, _ = fill(b, 0.1); hi, hi_long, hi_n, inputs = fill(b, 0.4)
    check(hi <= RATIO * lo, f'blend 0.4: {hi:.1f} ms of page-thread time a tile started ({hi_n} in {WIN} s), {hi / lo:.1f}x the {lo:.1f} ms at 0.1 ({lo_n} tiles; at most {RATIO}x)')
    check(len(hi_long) <= LONGN, f'blend 0.4: {len(hi_long)} page-thread tasks over 50 ms (at most {LONGN}; at 0.1: {len(lo_long)}), the longest {max(hi_long, default=0):.0f} ms (at 0.1: {max(lo_long, default=0):.0f})')
    if not os.path.exists(BASE): check(False, f'no base at {BASE}: run "save" at d78806f')
    else:
        base = json.load(open(BASE)); common = [k for k in inputs if k in base]
        dz = max((abs(x - y) for k in common for x, y in zip(inputs[k][0], base[k][0])), default=float('inf'))
        dc = max((abs(x - y) for k in common for x, y in zip(inputs[k][1], base[k][1])), default=float('inf'))
        check(len(common) >= COMMON and dz <= TOL and dc <= TOL, f'blend 0.4: {len(common)} tiles\' inputs as saved (at least {COMMON}): z within {dz:.1e}, class vector within {dc:.1e} (at most {TOL})')
    b.close()
sys.exit(0 if ok else 1)
