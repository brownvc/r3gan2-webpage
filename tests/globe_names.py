"""The globe's names: decided once per layout (a zoom range each, globenames.js: nameRanges), so they hold still while it turns,
never cover each other, and go from WordNet group names far out to class names close in (Playwright, Chrome with WebGPU).
    python tests/globe_names.py [--only 13] [url]     default url: http://localhost:8768/map.html; --only: those tests
Reads __globe.names: the names shown, [id, x, y, w, h, a, b] each (id < 1000 a class, else 1000 + its class-square.json node;
x, y its centre and w, h its box in CSS px in the canvas; a, b its zoom range, as __globe.zoom, the radius in CSS px).
  1  steady: 5 s of a steady 120 px/s drag at zoom 16 (1200 x 800, filled and named): no name flips twice within a second
     (shows, hides and shows again, or the reverse), and under 6 show or hide events a second
  2  no overlaps: at three zooms and three turns, no two names' boxes overlap by more than a pill's height (x and y together)
  3  hierarchy: the whole globe in view, at least 5 group names show (the panel hidden); at zoom 16, at least 8 classes and every
     name's range holds the zoom; between, a group and a class outside it show together
  4  same view, same names: two loads of one link, and the same view reached by dragging away and back
  5  cross-fade: at a zoom in the last quarter octave of a group's range, the group and classes inside it show together, the
     classes' ranges starting at the band's start (they fade in as the group fades out)
  6  at rest, a group whose name is under the panel hides nothing: classes inside it, in view beside the panel, show
  7  fades: turning (the left arrow held, about 1 s), no name's opacity (__globe.fades) changes by more than the frame's
     dt / 200 ms (NAME_FADE_MS) + 0.05 between frames, and some are seen part-faded; then still and filled, 1.5 s on, at most 6 frames
     drawn in a second (idle) and none part-faded. FADE_SHOTS=folder saves 6 shots while turning and one at rest.
Views other than 1's wait for the names alone (__v2.named), not the tiles: the names do not depend on them."""
import sys, os, json, time, math
from playwright.sync_api import sync_playwright

A = sys.argv[1:]; ONLY = A.pop(A.index('--only') + 1) if '--only' in A else '1234567'
if '--only' in A: A.remove('--only')
URL = A[0] if A else 'http://localhost:8768/map.html'
BASE = URL.split('?')[0] + '?flux=0&nf=0&layout=globe'
HERE = os.path.dirname(os.path.abspath(__file__))
PATHS = json.load(open(os.path.join(HERE, os.pardir, 'data', 'class-square.json')))['paths']
PTS = json.load(open(os.path.join(HERE, os.pardir, 'data', 'imagenet_s_classlayout.json')))['points']  # model s, the page's first
CLASSES = json.load(open(os.path.join(HERE, os.pardir, 'data', 'classes.json')))
BLOCKED = {CLASSES.index(n) for n in ['bikini', 'brassiere', 'maillot', 'maillot tank suit', 'miniskirt', 'swimming trunks', 'diaper']}  # map.html's
MEMBERS = {}  # node -> its classes not left out
for c, p in enumerate(PATHS):
    if c not in BLOCKED:
        for v in p[:-1]: MEMBERS.setdefault(v, []).append(c)
def anchor(v):  # a group's anchor (globenames.js: nameGroups): its class nearest its mean direction
    m = [sum(PTS[c][k] for c in MEMBERS[v]) for k in range(3)]
    return max(MEMBERS[v], key=lambda c: sum(PTS[c][k] * m[k] for k in range(3)))
def facing(z, s=0.0):  # rotation rows bringing unit z to the front, upright (globeview.js: facing), then turned so it shows s radii right
    a = [0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0]
    x = [a[1] * z[2] - a[2] * z[1], a[2] * z[0] - a[0] * z[2], a[0] * z[1] - a[1] * z[0]]; r = math.hypot(*x); x = [v / r for v in x]
    y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]; c = math.sqrt(1 - s * s)
    return [c * x[i] + s * z[i] for i in range(3)] + y + [-s * x[i] + c * z[i] for i in range(3)]
def project(R, c, S, W, H):  # class c's anchor on screen (CSS px in the canvas) and its vz
    p = PTS[c]; d = lambda k: sum(R[3 * k + i] * p[i] for i in range(3))
    return W / 2 + d(0) * S, H / 2 - d(1) * S, d(2)
rotq = lambda R: 'rot=' + ','.join(f'{v:.6f}' for v in R)
Q = 2 ** -0.25  # a quarter octave: labels.js's fade
GLOBE_READY = 'window.__globe && __globe.on && __globe.left === 0 && __globe.made > 20'
NAMED = 'window.__globe && __globe.on && window.__v2 && __v2.layout === "globe" && __v2.named'
PILL = 20  # a class name's pill height, CSS px

def check(cond, what):
    print(('ok   ' if cond else 'FAIL ') + what, flush=True)
    if not cond: check.failed += 1
check.failed = 0

# a frame recorder of its own: the ids of the names shown in each frame, with the page's clock
REC = """(() => { window.__rec = { on: false, f: [] };
  (function tick() { const r = window.__rec, g = window.__globe;
    if (r.on) r.f.push([performance.now(), g && Array.isArray(g.names) ? g.names.map((n) => n[0]) : null]);
    requestAnimationFrame(tick); })(); })()"""
# and each name's opacity in each frame (__globe.fades; without it, 1 for each name shown)
FREC = """(() => { window.__frec = { on: false, f: [] };
  (function tick() { const r = window.__frec, g = window.__globe;
    if (r.on && g) r.f.push([performance.now(), Object.fromEntries(g.fades ? g.fades.map((f) => [f[0], f[1]]) : (g.names || []).map((n) => [n[0], 1]))]);
    requestAnimationFrame(tick); })(); })()"""

def overlaps(ns):  # pairs of boxes overlapping in x and y, by more than a pill's height together
    bad = []
    for i in range(len(ns)):
        for j in range(i + 1, len(ns)):
            a, c = ns[i], ns[j]; ox = (a[3] + c[3]) / 2 - abs(a[1] - c[1]); oy = (a[4] + c[4]) / 2 - abs(a[2] - c[2])
            if ox > 0 and oy > 0 and math.hypot(ox, oy) > PILL: bad.append((a[0], c[0], round(ox), round(oy)))
    return bad

def steady(fr):  # the frames' shown ids -> (seconds, names seen, median a frame, show/hide events, names flipping twice within 1 s)
    T = (fr[-1][0] - fr[0][0]) / 1000 if len(fr) > 1 else 0
    trans, prev, events = {}, set(fr[0][1]) if fr else set(), 0  # trans: id -> [seconds of each show or hide]
    seen = set(prev)
    for ms, ids in fr[1:]:
        cur = set(ids)
        for i in cur ^ prev: trans.setdefault(i, []).append(ms / 1000); events += 1
        seen |= cur; prev = cur
    # a steady drag moves a name across an edge or an overlay once, and the narrowest overlay with a name takes over 1 s to cross
    bad = [i for i, ts in trans.items() if any(t2 - t1 <= 1 for t1, t2 in zip(ts, ts[1:]))]
    med = sorted(len(f[1]) for f in fr)[len(fr) // 2] if fr else 0
    return T, seen, med, events, bad

with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not os.environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    ctx = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800})
    errors = []
    def page(q, tiles=False):
        pg = ctx.new_page(); pg.set_default_timeout(240000)
        pg.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
        pg.on('pageerror', lambda e: errors.append(str(e)))
        pg.goto(BASE + '&' + q, wait_until='load'); pg.bring_to_front(); pg.mouse.move(5, 5)
        try: pg.wait_for_function(NAMED + (' && ' + GLOBE_READY if tiles else ''), polling=100)
        except Exception as e: print(f'(not named: {str(e)[:120]})'); return pg, False
        pg.wait_for_timeout(400)  # a few frames: placed
        if not pg.evaluate('Array.isArray(__globe.names)'): print('(no __globe.names hook)'); return pg, False
        return pg, True
    names = lambda pg: pg.evaluate('__globe.names') or []
    ids = lambda pg: sorted(n[0] for n in names(pg))
    def centre(pg):
        bb = pg.locator('#globe').bounding_box(); return bb['x'] + bb['width'] / 2, bb['y'] + bb['height'] / 2
    def drag(pg, dx, dy=0, steps=12):  # held still before the release: no fling
        x, y = centre(pg); pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + dx, y + dy, steps=steps); pg.wait_for_timeout(200); pg.mouse.up(); pg.wait_for_timeout(400)
    rot16 = R16 = None

    # ---- 1: steady under rotation ----
    if '1' in ONLY:
        pg, ok = page('zoom=16', tiles=True)
        if not ok: check(False, '1 steady: the globe at zoom 16 is named and exposes __globe.names')
        else:
            # the readout hidden: its box grows and shrinks as its lines change (an overlay moving, not the turn)
            pg.add_style_tag(content='#stats, #gpucard { display: none !important; }'); pg.wait_for_timeout(400)
            pg.evaluate(REC); x, y = centre(pg); x0 = x - 300
            pg.mouse.move(x0, y); pg.mouse.down(); pg.evaluate('window.__rec.on = true'); t0 = time.time()
            while (t := time.time() - t0) < 5: pg.mouse.move(x0 + 120 * t, y)
            pg.evaluate('window.__rec.on = false'); pg.wait_for_timeout(200); pg.mouse.up()
            T, seen, med, events, bad = steady([f for f in pg.evaluate('window.__rec.f') if f[1] is not None])
            check(T > 4 and not bad, f'1 steady: {T:.1f} s, {len(seen)} names seen (median {med} a frame); {len(bad)} flip twice within 1 s {bad[:8]}')
            rate = events / T if T else 99
            check(rate < 6, f'1 steady: {events} show/hide events, {rate:.1f} a second (under 6)')
            rot16 = pg.evaluate('__globe.rot'); R16 = pg.evaluate('__globe.zoom')
        pg.close()

    # ---- 2: no overlaps at three zooms and three turns; 3: hierarchy ----
    ratio = None
    if any(k in ONLY for k in '2356'):
        pg, ok = page('glevel=5&zoom=16')
        ratio = 16 / pg.evaluate('__globe.zoom') if ok else None  # level 5: the link's zoom (CSS px a tile) for a radius of 1 CSS px
        wr = pg.evaluate('(() => { const r = document.getElementById("wrap").getBoundingClientRect(); return [r.width, r.height]; })()')
        RA = {x[0]: x for x in pg.evaluate('__globe.ranges') or []} if ok else {}  # id -> [id, a, b], every name's range
        pg.close()
        if R16 is None:
            pg, ok = page('zoom=16'); R16 = pg.evaluate('__globe.zoom'); pg.close()
        if not ratio: check(False, '2, 3: the globe at level 5 is named and exposes __globe.names')
        RFAR = 0.48 * min(wr)  # the whole globe in view
    if ('2' in ONLY or '3' in ONLY) and ratio:
        if '2' in ONLY:
            for R in [RFAR, math.sqrt(RFAR * R16), R16]:
                pg, ok = page(f'glevel=5&zoom={R * ratio:.3f}')
                if not ok: check(False, f'2 radius {R:.0f}: named'); pg.close(); continue
                for k in range(3):
                    ns = names(pg); bad = overlaps(ns)
                    check(len(ns) > 0 and not bad, f'2 no overlaps, radius {R:.0f} CSS px, turn {k}: {len(ns)} names, {len(bad)} pairs overlapping {bad[:4]}')
                    drag(pg, 260, 90)
                pg.close()
        if '3' in ONLY:
            pg, ok = page(f'glevel=5&zoom={RFAR * ratio:.3f}')
            if ok: pg.keyboard.press('h'); pg.wait_for_timeout(600)  # the panel hidden: the whole globe in view
            ns = names(pg) if ok else []; g = [n for n in ns if n[0] >= 1000]
            check(len(g) >= 5, f'3 far out (radius {RFAR:.0f}, the panel hidden): {len(ns)} names, {len(g)} of them groups: {[n[0] - 1000 for n in g][:10]}')
            pg.close()
            pg, ok = page('zoom=16')
            ns = names(pg) if ok else []; z = pg.evaluate('__globe.zoom') if ok else 0; cl = [n for n in ns if n[0] < 1000]
            out = [n for n in ns if not (n[5] < z < n[6])]
            check(len(cl) >= 8 and not out, f'3 zoom 16 (radius {z:.0f}): {len(cl)} classes, {len(ns) - len(cl)} groups; {len(out)} names shown outside their range')
            pg.close()
            both = None
            for k in range(1, 6):
                R = RFAR * (R16 / RFAR) ** (k / 6)
                pg, ok = page(f'glevel=5&zoom={R * ratio:.3f}')
                ns = names(pg) if ok else []; pg.close()
                gs = [n[0] - 1000 for n in ns if n[0] >= 1000]; cs = [n[0] for n in ns if n[0] < 1000]
                for v in gs:
                    o = [c for c in cs if v not in PATHS[c]]
                    if o: both = (R, v, len(o)); break
                if both: break
            check(both is not None, f'3 between: a group and classes outside it shown together: {both and f"radius {both[0]:.0f}, node {both[1]}, {both[2]} classes outside it"}')

    # ---- 4: same view, same names ----
    if '4' in ONLY:
        rq = f"zoom=16&rot={','.join(f'{v:.4f}' for v in rot16)}" if rot16 else 'zoom=16'
        sets, away = [], None
        for k in range(2):
            pg, ok = page(rq); sets.append(ids(pg) if ok else None)
            if k == 0: pg.close()
        if ok: drag(pg, 300, 0, 20); away = ids(pg); drag(pg, -300, 0, 20); sets.append(ids(pg))
        same = sets[0] is not None and len(sets) == 3 and sets[0] == sets[1] == sets[2]
        check(same and away != sets[0], f'4 same view, same names: {[len(s) if s is not None else None for s in sets]} names in the two loads and after a drag away ({len(away or [])} there) and back; identical: {same}')
        pg.close()

    # Groups whose classes have ranges starting before zoom z(group): (count, node, z) best first
    def groups_by(zf):
        out = []
        for i, (_, a, b) in RA.items():
            if i < 1000 or not math.isfinite(b): continue
            z = zf(a, b)
            if z is None: continue
            n = sum(1 for c in MEMBERS.get(i - 1000, []) if c in RA and RA[c][1] < z)
            out.append((n, i - 1000, z))
        return sorted(out, reverse=True)
    # ---- 5: the cross-fade at a group's end ----
    if '5' in ONLY and ratio:
        res = None
        for n, v, z in groups_by(lambda a, b: b * 2 ** -0.125 if a < b * Q else None)[:6]:  # mid-band
            pg, ok = page(f'glevel=5&zoom={z * ratio:.4f}&' + rotq(facing(PTS[anchor(v)])))
            ns = names(pg) if ok else []; pg.close()
            if not any(x[0] == 1000 + v for x in ns): continue  # the group is not kept here (a box ranked above it): try another
            ms = [x for x in ns if x[0] < 1000 and x[0] in MEMBERS[v]]; gb = RA[1000 + v][2]
            res = (v, z, gb, len(ms), [round(x[5]) for x in ms]); break
        check(res is not None and res[3] > 0 and all(a >= res[2] * Q - 0.5 for a in res[4]),
              f'5 cross-fade: {res and f"node {res[0]} at radius {res[1]:.0f}, its band {res[2] * Q:.0f} to {res[2]:.0f}: {res[3]} of its classes show with it, starting at {res[4][:6]}"}')
    # ---- 6: at rest, a group under the panel hides nothing ----
    if '6' in ONLY and ratio:
        pg, ok = page('glevel=5&zoom=16')
        if ok and pg.evaluate('document.getElementById("rail").hidden'): pg.keyboard.press('h'); pg.wait_for_timeout(400)  # the panel shown
        geo = pg.evaluate('(() => { const g = document.getElementById("globe").getBoundingClientRect(), r = document.getElementById("rail").getBoundingClientRect(); return [g.width, g.height, r.left - g.left]; })()')
        pg.close(); W, H, P = geo; best = None
        for n, v, z in groups_by(lambda a, b: 0.95 * b * Q if a < 0.95 * b * Q else None)[:60]:  # late in the range where it hides what is inside it
            R = facing(PTS[anchor(v)], min(0.9, (P + 30 - W / 2) / z))  # its anchor 30 px under the panel
            vis = []
            for c in MEMBERS[v]:
                if c not in RA or RA[c][1] >= z: continue
                x, y, vz = project(R, c, z, W, H)
                if vz > 0.3 and 60 < x < P - 80 and 40 < y < H - 40 and not (x < 320 and y < 130): vis.append(c)
            if len(vis) >= 2 and (best is None or len(vis) > len(best[3])): best = (v, z, R, vis)
        if best is None: check(False, '6 at rest: no group found with classes in view beside the panel')
        else:
            v, z, R, vis = best
            pg, ok = page(f'glevel=5&zoom={z * ratio:.4f}&' + rotq(R)); pg.wait_for_timeout(1000)  # at rest
            ns = names(pg) if ok else []; pg.close()
            shown = [x[0] for x in ns if x[0] in vis]
            check(ok and not any(x[0] == 1000 + v for x in ns) and shown,
                  f'6 at rest: node {v} under the panel at radius {z:.0f}; {len(shown)} of the {len(vis)} classes inside it in view beside the panel show')
    # ---- 7: names fade in and out over NAME_FADE_MS, and the frames stop once the fades are done ----
    if '7' in ONLY:
        pg, ok = page('zoom=16')
        if not ok: check(False, '7 fades: the globe at zoom 16 is named')
        else:
            pg.add_style_tag(content='#stats, #gpucard { display: none !important; }'); pg.wait_for_timeout(400)
            pg.evaluate(FREC); pg.evaluate('window.__frec.on = true'); pg.keyboard.down('ArrowLeft')
            shots = os.environ.get('FADE_SHOTS')  # a folder: 6 shots of the turning globe, then one at rest
            box = pg.evaluate('(() => { const r = document.getElementById("globe").getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; })()')
            clip = {'x': box[0] + box[2] / 2 - 400, 'y': box[1] + box[3] / 2 - 250, 'width': 800, 'height': 500}
            if shots:
                for k in range(6): pg.screenshot(path=os.path.join(shots, f'task-33-fade-{k + 1}.png'), clip=clip); pg.wait_for_timeout(30)
            pg.wait_for_timeout(1000 if not shots else 600)
            pg.keyboard.up('ArrowLeft'); pg.evaluate('window.__frec.on = false')
            fr = pg.evaluate('window.__frec.f'); jumps, mids, n = [], 0, 0
            for (t0, fa), (t1, fb) in zip(fr, fr[1:]):
                lim = (t1 - t0) / 200 + 0.05
                for i in set(fa) | set(fb):
                    d = abs(fb.get(i, 0) - fa.get(i, 0)); n += 1
                    if d > lim: jumps.append((i, round(fa.get(i, 0), 2), round(fb.get(i, 0), 2), round(t1 - t0)))
                mids += sum(1 for v in fb.values() if 0 < v < 1)
            check(len(fr) > 20 and not jumps and mids > 0, f'7 fades: {len(fr)} frames turning, {n} name-frames, {mids} part-faded; {len(jumps)} opacity jumps over dt / 200 ms {jumps[:6]}')
            pg.wait_for_function(GLOBE_READY, polling=100); pg.wait_for_timeout(1500)  # still and filled: past NAME_SETTLE + NAME_FADE_MS and the page's IDLE_DRAW
            p0 = pg.evaluate('__globe.presents'); pg.wait_for_timeout(1000); p1 = pg.evaluate('__globe.presents')
            part = pg.evaluate('(__globe.fades || []).filter((f) => f[1] > 0 && f[1] < 1).length')
            check(p1 - p0 <= 6 and part == 0, f'7 at rest: {p1 - p0} frames drawn in 1 s (idle: about 4), {part} names part-faded')
            if shots: pg.screenshot(path=os.path.join(shots, 'task-33-rest.png'), clip=clip)
        pg.close()
    check(not errors, f'no page errors: {errors[:3]}')
    b.close()
sys.exit(1 if check.failed else 0)
