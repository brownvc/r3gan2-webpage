"""labels.js draws the names and lines as the page's 2D canvas does (tests/labels_page.html, read back from a texture):
    python tests/labels_page.py [url]     default url: http://localhost:8768/
(a) a pill, a halo and a globe name at fractional positions match today's drawing at the rounded ones (within 2 of 255),
    and Atlas.width is today's width; (b) a sixteenth of an octave above a: a quarter of the alpha; (c) outside a < s < b:
    nothing; zero: a = 0 shows at full alpha at any zoom, with every instance float uploaded finite; (d) a 2 px segment: exactly its rows and columns, square caps; depth: with a depth format a shape covers a
    pixel once (its overlapping caps too) and a later shape draws over it; (e) far from 0 (origin 2^25): where the
    doubles say; layers: past the texture height limit, a second layer drawn right, the layers no taller than an even
    share plus a shelf, Atlas.bytes the texture's and atlasBytes the same unmade; uploads: a draw uploads only the
    instances set since the last; edges: an empty atlas draws nothing, and an atlas of halo and other names throws; mem: the
    1,000 class names' 'pill' atlas at dpr 2 within its bound (the page says which); (f) after device.destroy() and a new
    device, (a) again. Any console error or warning (WebGPU validation included) fails."""
import os, sys
from playwright.sync_api import sync_playwright

URL = (sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8768/').rstrip('/') + '/tests/labels_page.html'

failed = 0
def check(cond, what):
    global failed
    print(('ok   ' if cond else 'FAIL ') + what, flush=True); failed += not cond

with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not os.environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    c = b.new_context(service_workers='block', viewport={'width': 800, 'height': 600}); errs = []
    pg = c.new_page(); pg.set_default_timeout(120000)
    pg.on('console', lambda m: errs.append(f'{m.type}: {m.text}') if m.type in ('error', 'warning') else None)
    pg.on('pageerror', lambda e: errs.append(str(e)))
    try:
        pg.goto(URL, wait_until='load')
        try: pg.wait_for_function('window.ready === true', timeout=10000)
        except Exception: check(False, f'page ready: {errs[:3]}')
        else:
            for name, ok, detail in pg.evaluate('runChecks()'): check(ok, f'({name}) {detail}')
        check(not errs, f'no console errors or warnings: {errs[:3]}')
    finally:
        c.close(); b.close()
print('all passed' if not failed else f'{failed} failed'); sys.exit(1 if failed else 0)
