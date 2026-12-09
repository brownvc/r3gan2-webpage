"""Where the page thread's time goes while tiles are made: a JS CPU profile (self time by function and line, and by
file) and the frame callback's time, for a far-zoom fill, a held pan, flick drags, and the globe filling.
python tests/cpu_audit.py [cases...]   (cases: fill pan flick globe; default all)
 fill and globe are timed until the view is filled (at most 8 s), pan 8 s"""
import json, os, sys, collections
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__))
CASES = sys.argv[1:] or ['fill', 'pan', 'flick', 'globe']
INIT = """window.__cb = []; { const raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (cb) => raf((t) => { const a = performance.now(); try { cb(t); } finally { window.__cb.push(performance.now() - a); } }); }"""
Q = {'fill': 'zoom=25&flux=0&nf=0', 'pan': 'zoom=25&flux=0&nf=0', 'flick': 'flux=0&nf=0', 'globe': 'layout=globe&flux=0&nf=0'}
# fill and globe: the window ends when the view is filled (up to 8 s), not always at 8 s: a view that fills in 4 s read as half its rate
FILLED = """() => new Promise((done) => { const t0 = performance.now(); let started = false; const iv = setInterval(() => {
  const v = window.__globe && __globe.on ? __globe : __v2; if (v.left > 0) started = true;
  if ((started && v.left === 0) || performance.now() - t0 > 8000) { clearInterval(iv); done(); } }, 100); })"""

def summary(prof, wall):
    nodes = {n['id']: n for n in prof['nodes']}; parent = {}
    for n in prof['nodes']:
        for c in n.get('children', []): parent[c] = n['id']
    self_t = collections.Counter(); by_file = collections.Counter(); incl = collections.Counter()
    s, d = prof['samples'], prof['timeDeltas']
    for i in range(len(s) - 1):
        n = nodes[s[i]]; cf = n['callFrame']; dt = d[i + 1] / 1000
        f = cf['url'].rsplit('/', 1)[-1].split('?')[0] or '(native)'
        self_t[f"{cf['functionName'] or '(anon)'} {f}:{cf['lineNumber'] + 1}"] += dt; by_file[f] += dt
        seen = set(); k = s[i]
        while k in nodes:  # inclusive: every page function on the stack, once
            c = nodes[k]['callFrame']; ff = c['url'].rsplit('/', 1)[-1].split('?')[0]
            if ff and ff != '(native)':
                key = f"{c['functionName'] or '(anon)'} {ff}:{c['lineNumber'] + 1}"
                if key not in seen: incl[key] += dt; seen.add(key)
            k = parent.get(k)
    sec = wall / 1000; skip = {'(idle) (native):0', '(program) (native):0'}
    return {'by_file': {k: round(v / sec, 1) for k, v in by_file.most_common(10)},
            'self': [[k, round(v / sec, 2)] for k, v in self_t.most_common(40) if k not in skip][:22],
            'incl': [[k, round(v / sec, 1)] for k, v in incl.most_common(25)]}

out = {}
with sync_playwright() as p:
    for case in CASES:
        ctx = p.chromium.launch_persistent_context(os.path.join(HERE, '.profile'), service_workers='block', channel='chrome', headless=False, viewport={'width': 1600, 'height': 1000}, args=['--enable-unsafe-webgpu'])
        ctx.add_init_script(INIT); pg = ctx.pages[0] if ctx.pages else ctx.new_page(); pg.set_default_timeout(180000)
        pg.goto('http://localhost:8768/map.html?' + Q[case], wait_until='load'); pg.bring_to_front(); pg.mouse.move(5, 995)
        pg.wait_for_function('window.__lab && window.__v2 && __v2.viewTotal > 0')
        cdp = ctx.new_cdp_session(pg); cdp.send('Profiler.enable'); cdp.send('Profiler.setSamplingInterval', {'interval': 200})
        if case in ('pan', 'flick'): pg.wait_for_timeout(3000)
        if case == 'pan': pg.mouse.move(800, 500); pg.keyboard.down('ArrowRight'); pg.wait_for_timeout(500)
        v0 = pg.evaluate('[__v2.made, __v2.previews, performance.now()]'); pg.evaluate('window.__cb.length = 0'); cdp.send('Profiler.start')
        if case in ('fill', 'globe'): pg.evaluate(FILLED)
        elif case == 'pan': pg.wait_for_timeout(8000)
        else:
            for k in range(10):
                dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]; x, y = 800 - 200 * dx, 500 - 200 * dy; pg.mouse.move(x, y); pg.mouse.down()
                for i in range(1, 9): pg.mouse.move(x + 50 * dx * i, y + 50 * dy * i); pg.wait_for_timeout(12)
                pg.mouse.up(); pg.wait_for_timeout(600)
        prof = cdp.send('Profiler.stop')['profile']; v1 = pg.evaluate('[__v2.made, __v2.previews, performance.now()]'); cb = sorted(pg.evaluate('window.__cb'))
        if case == 'pan': pg.keyboard.up('ArrowRight')
        ctx.close()
        wall = v1[2] - v0[2]; S = summary(prof, wall)
        S['made_per_s'] = round((v1[0] - v0[0]) / wall * 1000, 1); S['latents_per_s'] = round((v1[1] - v0[1]) / wall * 1000, 1)
        S['frame_cb_ms'] = {'n_per_s': round(len(cb) / wall * 1000, 1), 'med': round(cb[len(cb) // 2], 2), 'p95': round(cb[int(0.95 * (len(cb) - 1))], 2), 'max': round(cb[-1], 2), 'sum_ms_per_s': round(sum(cb) / wall * 1000, 1)} if cb else None
        out[case] = S
        print(f"== {case}: decodes {S['made_per_s']}/s, latents {S['latents_per_s']}/s, rAF callbacks {S['frame_cb_ms']}", flush=True)
        print('   by file ms/s', S['by_file'])
        print('   inclusive ms/s:'); [print(f'     {v:7.1f}  {k}') for k, v in S['incl'][:16]]
        print('   self ms/s:'); [print(f'     {v:7.2f}  {k}') for k, v in S['self'][:18]]
json.dump(out, open(os.path.join(HERE, '.cpu_audit.json'), 'w'), indent=1)
