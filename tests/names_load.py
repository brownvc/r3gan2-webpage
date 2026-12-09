"""The starting view's names are built while the page loads, not a step a frame once the map is live (map.html: before
the first frame; setGlobe's load). With the CPU slowed 4x, when the first tile is made All classes' names are worked out
(__v2.dyn) and their sprites filled (__v2.filled); on a globe link, when its first cell is made, the globe's names atlas is
made (__v2.gla) and its names' ranges (__globe.ranges, which wait for the groups' atlas too). On a cold load (the network
slowed to COLD bytes a second, so the weights take seconds; the CPU not slowed) the names are made while the weights load:
the page's 'names at load' timings all start and end before the model is ready (the lab's setModel and setOptions have
finished), so no names work runs between it and the first tile, and on All classes the first tile is asked for within
READY_MS of the model being ready: no worse than at 6fc61b8, plus a margin. (The stores' fit runs after the model is
ready, inside that bound. It is not applied to the globe, whose mesh and view are built after the model is ready.) If the globe's
class layout cannot be had (blocked) or All classes' class-square.json cannot, the tiles still start, and the load's
names work ends: no 'names at load' timing is added over WAIT s after the first tile; and if the weights cannot be had
(with the globe's layout held, never answered) the page says so and the load's names work ends too.
On a warm load at 4x CPU (the weights from the browser's cache, too soon for the names), the names' rest is made in one
go once the model is ready, under the status 'Preparing the names…': the status is set before the rest begins, and the
rest does not run inside a frame's rendering steps (its rAF callbacks, before style, layout and paint), where it would
hold that frame, and the status with it, until it is done. Seen through the long-animation-frame timings: no long frame
has renderStart <= the rest's start <= styleAndLayoutStart. (Not a screenshot; the order the page uses, a frame then a
task, is what puts the paint first.)
    python tests/names_load.py [url]     default url: http://localhost:8768/map.html"""
import os, sys
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8768/map.html'
# The lab's G.preview and G.generate (each tile's start) wrapped as the page sets window.__lab. Per view (flat, or the
# globe once it shows): req, the first call's time; made, the first to finish, and the names' state then (at), read
# through the live getters of __v2 and __globe. ready: when the last of the lab's setModel and setOptions calls made
# before the first tile finished.
HOOK = """(() => { const t = window.__t = { ready: -1, flat: { req: -1, made: -1, at: null }, globe: { req: -1, made: -1, at: null } }; let lab;
  const look = () => { const v = window.__v2, g = window.__globe; return { dyn: !!(v && v.dyn), filled: !!(v && v.filled), gla: !!(v && v.gla), ranges: !!(g && g.ranges) }; };
  Object.defineProperty(window, '__lab', { configurable: true, get: () => lab, set(G) { lab = G;
    for (const f of ['setModel', 'setOptions']) { const o = G[f].bind(G); G[f] = (...a) => { const p = o(...a);
      p.then(() => { if (t.flat.req < 0 && t.globe.req < 0) t.ready = Math.max(t.ready, performance.now()); }, () => {}); return p; }; }
    for (const f of ['preview', 'generate']) { const o = G[f].bind(G); G[f] = (...a) => {
      const s = t[window.__globe && __globe.on ? 'globe' : 'flat']; if (s.req < 0) s.req = performance.now();
      const p = o(...a); Promise.resolve(p).then(() => { if (s.made < 0) { s.made = performance.now(); s.at = look(); } }, () => {}); return p; }; } } }); })()"""

def first_made(b, q, view):
    pg = b.new_context(service_workers='block', viewport={'width': 1600, 'height': 1000}).new_page(); pg.set_default_timeout(180000)
    cdp = pg.context.new_cdp_session(pg); cdp.send('Emulation.setCPUThrottlingRate', {'rate': 4})
    pg.add_init_script(HOOK); pg.goto(URL + q, wait_until='load')
    pg.wait_for_function(f'window.__t.{view}.made > 0', polling=100)
    s = pg.evaluate(f'window.__t.{view}'); pg.close(); return s

COLD = 15e6
def cold(b, q, view):
    pg = b.new_context(service_workers='block', viewport={'width': 1600, 'height': 1000}).new_page(); pg.set_default_timeout(180000)
    cdp = pg.context.new_cdp_session(pg); cdp.send('Network.enable')
    cdp.send('Network.emulateNetworkConditions', {'offline': False, 'latency': 0, 'downloadThroughput': COLD, 'uploadThroughput': -1})
    pg.add_init_script(HOOK); pg.goto(URL + q, wait_until='load')
    pg.wait_for_function(f'window.__t.{view}.req > 0', polling=100)
    s = pg.evaluate(f"({{ ...window.__t.{view}, ready: window.__t.ready, names: performance.getEntriesByName('names at load').map((e) => e.startTime + e.duration), starts: performance.getEntriesByName('names at load').map((e) => e.startTime) }})"); pg.close()
    s['end'] = max(s['names'], default=-1); s['start'] = max(s.pop('starts'), default=-1); return s

READY_MS, WAIT = 450, 3
def blocked(b, q, pattern):  # -> the first tile's time and the 'names at load' timings' count then and WAIT s later
    pg = b.new_context(service_workers='block', viewport={'width': 1600, 'height': 1000}).new_page(); pg.set_default_timeout(180000)
    pg.route(pattern, lambda r: r.abort()); pg.add_init_script(HOOK); pg.goto(URL + q, wait_until='load')
    pg.wait_for_function('window.__t.flat.req > 0 || window.__t.globe.req > 0', polling=100); pg.wait_for_timeout(1000)
    n0 = pg.evaluate("performance.getEntriesByName('names at load').length"); pg.wait_for_timeout(1000 * WAIT)
    n1 = pg.evaluate("performance.getEntriesByName('names at load').length"); s = pg.evaluate('window.__t'); pg.close()
    return s, n0, n1

def no_weights(b):  # the weights' download fails (their HEAD still answers), the globe's layout is never answered
    pg = b.new_context(service_workers='block', viewport={'width': 1600, 'height': 1000}).new_page(); pg.set_default_timeout(180000)
    pg.route('**/imagenet_*_weights.bin*', lambda r: r.continue_() if r.request.method == 'HEAD' else r.abort())
    held = []; pg.route('**/imagenet_*_classlayout.json', lambda r: held.append(r))  # held: answered (aborted) only once the check is done
    pg.add_init_script(HOOK); pg.goto(URL + '?layout=globe&flux=0&nf=0', wait_until='load')
    pg.wait_for_function("document.getElementById('status').textContent.startsWith('Error')", polling=100); pg.wait_for_timeout(1000)
    n0 = pg.evaluate("performance.getEntriesByName('names at load').length"); pg.wait_for_timeout(1000 * WAIT)
    n1 = pg.evaluate("performance.getEntriesByName('names at load').length"); st = pg.evaluate("document.getElementById('status').textContent")
    for r in held: r.abort()
    pg.context.close(); return st, n0, n1

PAINT = """window.addEventListener('DOMContentLoaded', () => { const p = window.__p = { set: -1, loaf: [], can: PerformanceObserver.supportedEntryTypes.includes('long-animation-frame') };
  new MutationObserver(() => { if (p.set < 0 && document.getElementById('status').textContent.startsWith('Preparing')) p.set = performance.now(); }).observe(document.getElementById('status'), { childList: true, characterData: true, subtree: true });
  if (p.can) new PerformanceObserver((l) => { for (const e of l.getEntries()) p.loaf.push([e.startTime, e.duration, e.renderStart, e.styleAndLayoutStart]); }).observe({ type: 'long-animation-frame', buffered: true }); })"""
def warm_rest(b):  # a warm load at 4x CPU: the status's time, the rest's start, and the long frames that hold it in their rendering
    ctx = b.new_context(service_workers='block', viewport={'width': 1600, 'height': 1000}); ctx.add_init_script(HOOK)
    pg = ctx.new_page(); pg.set_default_timeout(180000); pg.goto(URL + '?zoom=25&flux=0&nf=0', wait_until='load')
    pg.wait_for_function('window.__t.flat.req > 0', polling=100); pg.wait_for_timeout(1500); pg.close()  # the weights now in the browser's cache
    pg = ctx.new_page(); pg.set_default_timeout(180000); ctx.new_cdp_session(pg).send('Emulation.setCPUThrottlingRate', {'rate': 4})
    pg.add_init_script(PAINT); pg.goto(URL + '?zoom=25&flux=0&nf=0', wait_until='load'); pg.wait_for_function('window.__t.flat.req > 0', polling=100); pg.wait_for_timeout(500)
    s = pg.evaluate("({ ready: __t.ready, req: __t.flat.req, ...window.__p, rest: performance.getEntriesByName('names at load').map((e) => e.startTime).filter((t) => t > __t.ready) })"); ctx.close()
    s['rest'] = s['rest'][0] if s['rest'] else -1
    s['held'] = [f for f in s['loaf'] if f[2] > 0 and f[2] <= s['rest'] <= f[3]]
    return s

ok = True
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not os.environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    s = first_made(b, '?zoom=25&flux=0&nf=0', 'flat'); a = s['at']; good = a['dyn'] and a['filled']; ok &= good
    print(('ok   ' if good else 'FAIL ') + f"All classes, CPU 4x: first tile asked at {s['req']:.0f} ms, made at {s['made']:.0f} ms; then the names worked out: {a['dyn']}, their sprites filled: {a['filled']}")
    s = first_made(b, '?layout=globe&flux=0&nf=0', 'globe'); a = s['at']; good = a['gla'] and a['ranges']; ok &= good
    print(('ok   ' if good else 'FAIL ') + f"Globe, CPU 4x: first cell asked at {s['req']:.0f} ms, made at {s['made']:.0f} ms; then its names atlas made: {a['gla']}, its names' ranges: {a['ranges']}")
    s = cold(b, '?zoom=25&flux=0&nf=0', 'flat'); good = 0 < s['end'] <= s['ready'] and s['start'] < s['ready'] and s['req'] - s['ready'] < READY_MS; ok &= good
    print(('ok   ' if good else 'FAIL ') + f"All classes, cold load: the names made by {s['end']:.0f} ms ({len(s['names'])} parts, the last begun at {s['start']:.0f} ms), the model ready at {s['ready']:.0f} ms, the first tile asked for {s['req'] - s['ready']:.0f} ms after it (under {READY_MS})")
    s = cold(b, '?layout=globe&flux=0&nf=0', 'globe'); good = 0 < s['end'] <= s['ready']; ok &= good
    print(('ok   ' if good else 'FAIL ') + f"Globe, cold load: the names made by {s['end']:.0f} ms ({len(s['names'])} parts), the model ready at {s['ready']:.0f} ms (first cell asked for at {s['req']:.0f} ms)")
    s, n0, n1 = blocked(b, '?layout=globe&flux=0&nf=0', '**/imagenet_*_classlayout.json'); good = s['flat']['req'] > 0 and n1 == n0; ok &= good
    print(('ok   ' if good else 'FAIL ') + f"Globe link, its class layout blocked: the map's first tile asked for at {s['flat']['req']:.0f} ms; 'names at load' timings {n0}, then {n1} {WAIT} s later (none added)")
    s, n0, n1 = blocked(b, '?zoom=25&flux=0&nf=0', '**/class-square.json*'); good = s['flat']['req'] > 0 and n1 == n0; ok &= good
    print(('ok   ' if good else 'FAIL ') + f"All classes link, class-square.json blocked: the map's first tile asked for at {s['flat']['req']:.0f} ms; 'names at load' timings {n0}, then {n1} {WAIT} s later (none added)")
    st, n0, n1 = no_weights(b); good = st.startswith('Error') and n1 == n0; ok &= good
    print(('ok   ' if good else 'FAIL ') + f"Globe link, the weights failing and its layout held: the page says '{st[:60]}'; 'names at load' timings {n0}, then {n1} {WAIT} s later (none added)")
    s = warm_rest(b); good = s['can'] and s['rest'] > 0 and 0 < s['set'] <= s['rest'] and not s['held']; ok &= good
    print(('ok   ' if good else 'FAIL ') + f"All classes, warm load at 4x CPU: the model ready at {s['ready']:.0f} ms, 'Preparing the names…' set at {s['set']:.0f} ms, the rest begun at {s['rest']:.0f} ms (none: -1), within a frame's rendering: {[[round(x) for x in f] for f in s['held']]} (long-animation-frame timings: {s['can']})")
    b.close()
sys.exit(0 if ok else 1)
