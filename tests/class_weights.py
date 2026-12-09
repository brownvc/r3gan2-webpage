"""A tile's class mix (map.html: classWeights) is the same, bit for bit, as when saved: 100 fixed tiles in All classes (a row
and a column across region borders, the square's corners) and 100 in Endless (rows at x 2e7, y -2e7 and the reverse, and
near the origin on the negative side). The weights are compared as the hex of their float64 bytes, the classes exactly.
    python tests/class_weights.py save NAME [url]    keep them in tests/.class_weights/NAME.json (not in git)
    python tests/class_weights.py check NAME [url]   read them again and compare; default url: http://localhost:8768/
Each layout is asked twice in one load (the second read comes from the memo) and both must match. Then the memo's clearing:
the blend, Morphing, region size and layout, each changed in place after All classes' tiles were read, give what a fresh
load with that setting gives (and not what they gave before)."""
import json, os, sys
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
MODE, NAME = sys.argv[1], sys.argv[2]
URL = (sys.argv[3] if len(sys.argv) > 3 else 'http://localhost:8768/').rstrip('/') + '/map.html?flux=0&nf=0&n=1&mini=0&'
FILE = os.path.join(HERE, '.class_weights', NAME + '.json')
TILES = {
    'all': [[i, 22] for i in range(60)] + [[100, j] for j in range(200, 236)] + [[0, 0], [479, 0], [0, 479], [479, 479]],
    'endless': [[20000000 + k, -20000000] for k in range(40)] + [[-20000000 - k, 20000007] for k in range(30)] + [[-3 - k, -5] for k in range(30)],
}
SET = "(() => { const e = document.getElementById('%s'); e.value = '%s'; e.dispatchEvent(new Event('input')); })()"
CHANGES = [('blend', 'layout=all&soft=0.2', SET % ('soft', '0.2'), 'all'), ('Morphing', 'layout=all&span=2', SET % ('span', '2'), 'all'),
           ('region size', 'layout=all&region=20', SET % ('size', '20'), 'all'),
           ('layout', 'layout=endless', "document.querySelector('.lbtn[data-l=\"endless\"]').click()", 'endless')]
HEX = """(ts) => __v2.weights(ts).map((w) => [w.cs, Array.from(new Uint8Array(Float64Array.from(w.ws).buffer), (b) => b.toString(16).padStart(2, '0')).join('')])"""

failed = 0
def check(cond, what):
    global failed
    print(('ok   ' if cond else 'FAIL ') + what, flush=True); failed += not cond

got = {}
with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(os.path.join(HERE, '.profile'), service_workers='block', channel='chrome', headless=not os.environ.get('HEADED'),
                                               viewport={'width': 800, 'height': 600}, args=['--enable-unsafe-webgpu'])
    pg = ctx.pages[0] if ctx.pages else ctx.new_page(); pg.set_default_timeout(180000)
    try:
        for lay, ts in TILES.items():
            pg.goto(URL + 'layout=' + lay, wait_until='load'); pg.wait_for_function('window.__v2 && __v2.layout === %r' % lay, polling=100)
            a, b = pg.evaluate(HEX, ts), pg.evaluate(HEX, ts)
            check(a == b, f'{lay}: the same twice in one load')
            mixed = sum(len(cs) > 1 for cs, _ in a)
            check(mixed >= 10, f'{lay}: {mixed} of {len(ts)} tiles hold more than one class (borders covered)')
            got[lay] = a
        # a setting changed in place, with the memo holding these tiles, gives what a fresh load with it gives (All classes' tiles)
        ts = TILES['all']
        for what, q, js, lay in CHANGES:
            pg.goto(URL + 'layout=all', wait_until='load'); pg.wait_for_function('window.__v2 && __v2.layout === "all"', polling=100)
            before = pg.evaluate(HEX, ts)
            pg.evaluate(js); pg.wait_for_function('__v2.layout === %r' % lay, polling=100); pg.wait_for_timeout(600)  # the sliders act after 150 ms
            a = pg.evaluate(HEX, ts)
            pg.goto(URL + q, wait_until='load'); pg.wait_for_function('window.__v2 && __v2.layout === %r' % lay, polling=100)
            b = pg.evaluate(HEX, ts)
            check(a == b and a != before, f'{what} changed in place: as a fresh load with it ({sum(x == y for x, y in zip(a, b))} of {len(b)} tiles)')
    finally:
        ctx.close()
if MODE == 'save':
    os.makedirs(os.path.dirname(FILE), exist_ok=True); json.dump(got, open(FILE, 'w')); print(f'saved {FILE}')
else:
    old = json.load(open(FILE))
    for lay, ts in TILES.items():
        bad = [(t, o, g) for t, o, g in zip(ts, old[lay], got[lay]) if o != g]
        check(not bad and len(old[lay]) == len(got[lay]), f'{lay}: {len(ts) - len(bad)} of {len(ts)} tiles bit for bit' + (f'; first: {bad[0]}' if bad else ''))
print('all passed' if not failed else f'{failed} failed'); sys.exit(1 if failed else 0)
