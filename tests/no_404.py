"""No page makes a same-origin request that fails or returns status >= 400 (quick.py ignores console 404s, so a soft-failing fetch passes it).
python tests/no_404.py [base-url]"""
import sys, time
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright

BASE = (sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8768/').rstrip('/') + '/'
GLOBE_READY = 'window.__globe && __globe.on && __globe.left === 0 && __globe.made > 20'
PAGES = [
    ('map.html?flux=0&n=1&layout=globe', GLOBE_READY),
    ('generator.html', 'document.getElementById("ca").options.length === 1000'),
    ('index.html', None),
    ('tests/labels_page.html', None),
]

def check(c, rel, ready):
    pg = c.new_page(); url = BASE + rel; origin = urlparse(url).netloc
    bad, open_, last = [], set(), [time.time()]
    mine = lambda u: urlparse(u).netloc == origin and not u.split('?')[0].endswith('favicon.ico')
    def on_req(r): open_.add(r); last[0] = time.time()
    def on_done(r): open_.discard(r); last[0] = time.time()
    def on_resp(r):
        if mine(r.url) and r.status >= 400: bad.append(f'{r.status} {r.url}')
    def on_fail(r):
        open_.discard(r); last[0] = time.time()
        if mine(r.url) and 'ERR_ABORTED' not in (r.failure or ''): bad.append(f'{r.failure} {r.url}')
    pg.on('request', on_req); pg.on('requestfinished', on_done); pg.on('response', on_resp); pg.on('requestfailed', on_fail)
    try:
        pg.goto(url, wait_until='load')
        if ready: pg.wait_for_function(ready, timeout=180000)
        while open_ or time.time() - last[0] < 2: pg.wait_for_timeout(200)
    except Exception as e:
        bad.append(f'not ready: {str(e).splitlines()[0]}')
    pg.close()
    print(('ok   ' if not bad else 'FAIL ') + rel + ('' if not bad else ': ' + '; '.join(bad)))
    return not bad

with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--enable-unsafe-webgpu'])
    c = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800})
    failed = sum(not check(c, rel, ready) for rel, ready in PAGES)
    b.close()
print('all passed' if not failed else f'{failed} failed')
sys.exit(1 if failed else 0)
