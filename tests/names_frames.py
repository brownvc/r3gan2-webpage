"""All classes' names, made again (here for a new Region size), are made over several frames: between __v2.dyn (the regions
built) and __v2.filled (the names' sprites filled) there is at least one frame, so no frame callback does it all. (At load
they are made in one go before the first frame: tests/names_load.py.)
    python tests/names_frames.py [url]     default url: http://localhost:8768/map.html"""
import os, sys
from playwright.sync_api import sync_playwright

URL = (sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8768/map.html') + '?zoom=25&flux=0&nf=0'
# a frame counter of its own from the change; the frame at which dyn is first seen false (dropped), then true, then filled
HOOK = """(() => { window.__t = { f: 0, gone: -1, dyn: -1, filled: -1 };
  (function tick() { const t = window.__t, v = window.__v2; t.f++;
    if (t.gone < 0) { if (!v.dyn) t.gone = t.f; } else { if (v.dyn && t.dyn < 0) t.dyn = t.f; if (v.filled && t.filled < 0) t.filled = t.f; }
    if (t.filled < 0) requestAnimationFrame(tick); })(); })()"""
SETL = "(n) => { const s = document.getElementById('size'); s.value = n; s.dispatchEvent(new Event('input')); s.dispatchEvent(new Event('change')); }"

with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not os.environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    pg = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800}).new_page(); pg.set_default_timeout(180000)
    pg.goto(URL, wait_until='load')
    pg.wait_for_function('window.__v2 && __v2.named')
    pg.evaluate(HOOK); pg.evaluate(SETL, 20)
    pg.wait_for_function('window.__t.filled > 0')
    t = pg.evaluate('window.__t'); ok = 0 < t['gone'] <= t['dyn'] < t['filled']
    print(('ok   ' if ok else 'FAIL ') + f"a new Region size: the names dropped at frame {t['gone']}, dyn seen at frame {t['dyn']}, sprites filled at {t['filled']}")
    # the globe: named is never true in a frame where its names atlas (gla) is not made
    GHOOK = """(() => { window.__g = { f: 0, bad: 0, gla: -1 };
      (function tick() { const g = window.__g, v = window.__v2; g.f++;
        if (v && v.layout === 'globe') { if (v.gla && g.gla < 0) g.gla = g.f; if (v.named && !v.gla) g.bad++; }
        if (g.f < 600) requestAnimationFrame(tick); })(); })()"""
    pg2 = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800}, device_scale_factor=3).new_page(); pg2.set_default_timeout(180000)
    cdp = pg2.context.new_cdp_session(pg2); cdp.send('Emulation.setCPUThrottlingRate', {'rate': 8})  # slow frames: the readout (every 250 ms) can come before the atlas is made
    pg2.add_init_script(f"window.addEventListener('DOMContentLoaded', () => {GHOOK})")
    pg2.goto(URL.split('?')[0] + '?layout=globe&flux=0&nf=0', wait_until='load')
    pg2.wait_for_function('window.__g && window.__g.f >= 600')
    g = pg2.evaluate('window.__g'); ok2 = g['gla'] > 0 and g['bad'] == 0
    print(('ok   ' if ok2 else 'FAIL ') + f"globe: gla made at frame {g['gla']}, {g['bad']} frames with named but no atlas")
    # and after the pixel ratio changes (3 -> 1 -> 2), named is never true while either of the globe's names atlases (the
    # classes', gla; the groups', gga) is at another ratio than the page's
    # (the readout is a snapshot every 250 ms: only those taken after the change count)
    RHOOK = """(() => { window.__r = { f: 0, bad: 0, named: 0, on: true }; const v0 = window.__v2;
      (function tick() { const r = window.__r, v = window.__v2; r.f++;
        if (v && v !== v0 && v.layout === 'globe' && v.named) { r.named++; const a = v.atlases, d = devicePixelRatio; if (a.gla.dpr !== d || (a.gga.dpr && a.gga.dpr !== d)) r.bad++; }
        if (r.on) requestAnimationFrame(tick); })(); })()"""
    pg2.wait_for_function('window.__v2 && __v2.named'); bad = named = 0
    for d in (1, 2):
        cdp.send('Emulation.setDeviceMetricsOverride', {'width': 1200, 'height': 800, 'deviceScaleFactor': d, 'mobile': False})
        pg2.evaluate(RHOOK)
        # the map's area resized a frame (as map_page does): its ResizeObserver reads the new ratio
        pg2.evaluate("() => new Promise((r) => { const w = document.getElementById('wrap'); w.style.width = 'calc(100% - 1px)'; requestAnimationFrame(() => requestAnimationFrame(() => { w.style.width = ''; requestAnimationFrame(r); })); })")
        pg2.wait_for_function(f'devicePixelRatio === {d} && window.__v2 && __v2.named && __v2.atlases.gla.dpr === {d} && __v2.atlases.gga.dpr === {d}')
        pg2.wait_for_timeout(1000); r = pg2.evaluate('(() => { window.__r.on = false; return window.__r; })()'); bad += r['bad']; named += r['named']
    ok3 = bad == 0
    print(('ok   ' if ok3 else 'FAIL ') + f"globe, the ratio changed twice: {bad} of {named} frames named with an atlas at another ratio")
    ok = ok and ok2 and ok3
    b.close()
sys.exit(0 if ok else 1)
