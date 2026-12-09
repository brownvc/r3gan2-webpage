"""The near view drawn from the tile table on the GPU (tiles.js: FL.view, FL.drawView, tileChoice) looks as it did when saved
(the base was saved while the old per-tile loop was still there to compare with, and matched it).
    python tests/flat_table.py save NAME [url]    keep the complete views in tests/.flat_table/NAME (not in git)
    python tests/flat_table.py check NAME [url]   take them again: drawn by the table, mean difference under 0.5 of 255,
                                                  at most 0.006% of pixels more than 8 off and none more than 64; default
                                                  url: http://localhost:8768/
(The shader draws the names' pills, whose curved ends' antialiasing differs from the 2D canvas's by up to 42
on a one-pixel arc, at most 44 pixels, 0.005%, in a view; elsewhere no pixel was more than 8 off.)
Per view (seed n=1, no refining, no noise globe), one load until the view is complete. Only #map is compared: #over (the
path) and the panels are hidden; both layouts' names are drawn with the tiles, so All classes' views wait for them
(named). The Endless bases were taken again with their names in (each differed from the old only within one name's pill).
The two Conv-only views (dec=none: latent previews alone) show the previews in each colouring (raw=1: the Conv toggle
off), drawn from the raw sizes through the table's PREVIEW bit.
all-100, endless-100, endless-far and endless-neg were taken again when a tile came to be drawn from an image at least its
size on screen (84 and 100 px a tile: 256 px, not 64 px magnified), and all-130 (no longer faded with the 64 px copy
there); the earlier ones are kept as *.pre-task21.png."""
import io, os, sys
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
MODE, NAME = sys.argv[1], sys.argv[2]
URL = (sys.argv[3] if len(sys.argv) > 3 else 'http://localhost:8768/').rstrip('/') + '/map.html?'
DIR = os.path.join(HERE, '.flat_table', NAME)
BASE = 'flux=0&nf=0&n=1&mini=0'
HIDE = '#stats, #gpucard, #mini, #gmini, #minicap, #rail, #railtab, #pathwin { display: none !important; } #over { visibility: hidden !important; }'
WRAP = '(() => { const r = document.getElementById("wrap").getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height }; })()'
READY = 'window.__v2 && __v2.viewTotal > 0 && __v2.left === 0 && __v2.made > 0 && __v2.named'
READY_PV = 'window.__v2 && __v2.viewTotal > 0 && __v2.left === 0 && __v2.previews > 0 && __v2.named'  # Conv only: nothing is decoded
VIEWS = [('all-60', 'zoom=60'), ('all-100', 'zoom=100'), ('all-130', 'zoom=130'), ('all-400', 'zoom=400'),
         ('endless-100', 'layout=endless&zoom=100'), ('endless-far', 'layout=endless&x=20000000&y=-20000000'),
         ('endless-neg', 'layout=endless&x=-3&y=-5'), ('conv-100', 'dec=none&zoom=100'), ('raw-100', 'dec=none&zoom=100&raw=1')]

failed = 0
def check(cond, what):
    global failed
    print(('ok   ' if cond else 'FAIL ') + what, flush=True); failed += not cond

def shot(pg):
    pg.mouse.move(6, 5); pg.wait_for_timeout(1200)  # the pointer keeps it drawing (idle: 4 frames a second)
    return np.asarray(Image.open(io.BytesIO(pg.screenshot(clip=pg.evaluate(WRAP)))).convert('RGB'), dtype=np.int16)

with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not os.environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    c = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800}); errs = []
    pg = c.new_page(); pg.set_default_timeout(180000)
    pg.on('console', lambda m: errs.append(m.text) if (m.type == 'error' and 'favicon' not in m.text) or (m.type == 'warning' and 'WebGPU error' in m.text) else None)
    pg.on('pageerror', lambda e: errs.append(str(e)))
    os.makedirs(DIR, exist_ok=True)
    try:
        for name, q in VIEWS:
            pg.goto(URL + BASE + '&' + q, wait_until='load'); pg.add_style_tag(content=HIDE); pg.mouse.move(5, 5)
            pg.wait_for_function(READY_PV if 'dec=none' in q else READY, polling=100)
            a, by, f = shot(pg), pg.evaluate('__v2.drawn'), os.path.join(DIR, name + '.png')
            check(by == 'table', f'{name}: drawn by {by!r}')
            if MODE == 'save': Image.fromarray(a.astype(np.uint8)).save(f); print(f'saved {name}', flush=True); continue
            if not os.path.exists(f): check(False, f'{name}: no saved {f} (save it: python tests/flat_table.py save {NAME})'); continue
            old = np.asarray(Image.open(f).convert('RGB'), dtype=np.int16)
            if old.shape != a.shape: check(False, f'{name}: size {a.shape} vs {old.shape}'); continue
            d = np.abs(a - old); m, mx, over = d.mean(), int(d.max()), (d.max(axis=2) > 8).mean(); ok = m < 0.5 and mx <= 64 and over <= 6e-5
            if not ok: Image.fromarray(a.astype(np.uint8)).save(f[:-4] + '.new.png')
            check(ok, f'{name}: mean difference {m:.3f} of 255, largest {mx}, {over:.4%} of pixels more than 8 off')
        check(not errs, f'no errors: {errs[:3]}')
    finally:
        c.close(); b.close()
print('all passed' if not failed else f'{failed} failed'); sys.exit(1 if failed else 0)
