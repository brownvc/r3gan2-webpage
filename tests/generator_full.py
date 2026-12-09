"""generator.html with the page's own FLUX.2 decoder (flux2dec.js; its files next to the page): the check against PyTorch,
and that a new image drops the still-image decode of the old one.   python tests/generator_full.py   (page on :8768)"""
import re, sys, io
from PIL import Image
from playwright.sync_api import sync_playwright
ok = True
def check(good, msg):
    global ok; ok &= bool(good); print(f'{"ok  " if good else "FAIL"} {msg}')
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not __import__('os').environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    pg = b.new_context(service_workers='block', viewport={'width': 1300, 'height': 900}).new_page(); errs = []
    pg.on('pageerror', lambda e: errs.append(str(e)[:200])); pg.on('console', lambda m: errs.append(m.text[:200]) if m.type == 'error' and 'favicon' not in m.text and '404' not in m.text else None)
    pg.goto('http://localhost:8768/generator.html', wait_until='load'); pg.set_default_timeout(300000)
    pg.wait_for_selector('#loadgate', timeout=30000); pg.click('#loadgate')
    LOG = "document.getElementById('log').textContent"; F = lambda: pg.evaluate('window.__gfull')
    pg.wait_for_function(f"{LOG}.includes('Full FLUX.2 decoder ready')")
    pg.wait_for_function("document.getElementById('hq').classList.contains('on')")
    f = F(); check(f and f['wgsl'] and f['decodes'] >= 1, f"the still image is decoded by the page's own decoder: {f}")
    # a new image while the old one's decode is under way drops that decode
    caught = None
    for attempt in range(10):
        pg.evaluate("document.getElementById('next').click()")
        try: pg.wait_for_function('window.__gfull.busy', timeout=5000, polling=10)
        except Exception: continue
        f0 = F(); pg.evaluate("document.getElementById('next').click()"); pg.wait_for_timeout(250); f1 = F()
        if f1['cancelled'] > f0['cancelled']: caught = (f0, f1); break
    check(caught, f"a new image drops the decode under way: cancelled {caught and caught[0]['cancelled']} -> {caught and caught[1]['cancelled']}")
    pg.wait_for_function("document.getElementById('hq').classList.contains('on') && window.__gfull.shown", timeout=30000)
    check(True, 'and the image now on screen gets its full decode')
    # the overlay is drawn from the decoder's image buffer on the GPU; Save reads that buffer for its PNG
    pg.wait_for_timeout(700)  # its fade
    pg.evaluate("document.getElementById('cv').style.visibility = 'hidden'")  # the live canvas under it
    im = Image.open(io.BytesIO(pg.locator('#hq').screenshot())).convert('RGB'); px = list(im.get_flattened_data()) if hasattr(im, 'get_flattened_data') else list(im.getdata())
    share = sum(1 for r, g, bb in px if r + g + bb > 30) / len(px)
    pg.evaluate("document.getElementById('cv').style.visibility = ''")
    check(share > 0.3 and pg.evaluate("document.getElementById('hq').getContext('2d') === null"), f'the overlay shows the full decode ({100 * share:.0f}% of its pixels lit) and has no 2D context')
    with pg.expect_download() as dl: pg.evaluate("document.getElementById('save').click()")
    png = Image.open(dl.value.path()).convert('RGB'); ex = png.getextrema()
    check(png.size == (256, 256) and max(hi - lo for lo, hi in ex) > 30 and 'flux2' in dl.value.suggested_filename, f'Save gives the full decode as a PNG: {dl.value.suggested_filename}, {png.size}, channel ranges {ex}')
    # the check against PyTorch, with the full decoder for every frame (FP32 generator: the FP16 one's latent is ~0.08 off; FP32
    # decoder: the FP16 decoder box, on by default, is FLUX.2's too now, and FP16 FLUX.2 is up to 2 of 255 levels off)
    pg.evaluate("(() => { for (const [id, on] of [['gh16', false], ['th16', false], ['full', true]]) { const f = document.getElementById(id); f.checked = on; f.dispatchEvent(new Event('change')); } })()"); pg.wait_for_timeout(2500)
    pg.evaluate("document.getElementById('check').click()"); pg.wait_for_function(f"/full FLUX.2 decoder[^\\n]*check vs PyTorch/.test({LOG})")
    line = [l for l in pg.evaluate(LOG).splitlines() if 'check vs PyTorch' in l][-1]; m = re.search(r'image max\|diff\| ([\d.e+-]+)', line)
    check(m and float(m.group(1)) < 1 / 510 and 'WGSL' in line, f'check against PyTorch: {line}')
    pg.evaluate("document.getElementById('bench').click()"); pg.wait_for_function(f"/full FLUX.2 decoder[^\\n]*median of/.test({LOG})")
    print('     ' + [l for l in pg.evaluate(LOG).splitlines() if 'median of' in l][-1])
    check(not errs, f'no console errors: {errs[:3]}')
    b.close()
sys.exit(0 if ok else 1)
