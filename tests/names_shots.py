"""Names are drawn by WebGPU with the map's tiles (labels.js), so a change to the map's drawing can silently move or drop
them. This keeps fixed views
(screenshot of the map plus the page's own count of names showing) and compares later runs against them.
python tests/names_shots.py save NAME     keep the 9 views in tests/.names_shots/NAME (not in git)
python tests/names_shots.py check NAME    take them again: per view ok / DIFF; the same count of names, the mean difference under
                                          1.0 of 255 a channel, and under 0.5% of pixels more than 24 off.   [url as 3rd argument]
The INK views' outlines also carry the same ink as the base's (ink()): that needs NAME/<view>-tiles.png (the view's tiles alone)
and NAME/<view>-nonames.png (tiles and outlines, no names). The page draws its outlines with the tiles now, so those were taken
from commit cf1e419 (outlines on #over): with #over hidden, and with drawDyn's names loop emptied, in a scratch copy. The globe's
names, grid and edge are drawn with its tiles too: globe-4's were taken from commit b307179 (all on #labels), with #labels hidden,
and with drawLabels' names loop emptied (by a route). When the names shown changed (each its zoom range, a fixed rank,
WordNet group names), globe-1 and globe-4 (globes 23 and 91 CSS px across) were taken again (none and "animal"), and
globe-4-nonames.png is a shot of a build that showed no name there (the b307179 one is kept as
globe-4-nonames.pre-task19.png; before the retake the grid and edge had +1.12% ink against it). The earlier globe-1 and globe-4
can be taken again at fb4816c.
Far out (FAR) the pixel bounds are not applied, only the count of names and the ink: the tiles there are black, so each of the
dense outlines' antialiased edges (the base) against an aliased quad's (now) is a pixel more than 24 off: 1.0% and 1.5% of them.
all-100 was taken again when its tiles came to be drawn from 256 px at 100 px a tile, not 64 px magnified (the earlier one:
all-100.pre-task21.png; its one name is the same). map_page.py's late-font check compares with it too."""
import json, os, sys
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from shotcmp import grab, compare, FLAT_READY, GLOBE_READY
HERE = os.path.dirname(os.path.abspath(__file__))
MODE, NAME = sys.argv[1], sys.argv[2]
URL = (sys.argv[3] if len(sys.argv) > 3 else 'http://localhost:8768/').rstrip('/') + '/map.html?'
DIR = os.path.join(HERE, '.names_shots', NAME)
BASE = 'flux=0&nf=0&n=1'
VIEWS = [('all-25', 'zoom=25'), ('all-100', 'zoom=100'), ('all-400', 'zoom=400'), ('endless-25', 'layout=endless&zoom=25'),
         ('endless-300', 'layout=endless&zoom=300'), ('globe-1', 'layout=globe&glevel=5&zoom=1'), ('globe-4', 'layout=globe&glevel=5&zoom=4'),
         ('all-1', 'zoom=1'), ('all-1.41', 'zoom=1.41')]
# the views whose outlines' ink is checked: at 25 CSS px a tile, and far out, where a raster step is 1 and 1.4 device px and
# a shape's segments overlap most (the zoom's lower limit at dpr 1, and half an octave above it)
INK = {'all-25', 'all-1', 'all-1.41', 'globe-4'}  # and the globe's grid and edge at globe-4 (globe-1's are all near its one name)
FAR = {'all-1', 'all-1.41'}  # ready once the names are worked out: nothing is made out there (the tiles stay black)

def shoot(pg, name, q):
    pg.goto(URL + BASE + '&' + q, wait_until='load'); pg.bring_to_front(); pg.mouse.move(5, 5)
    globe = q.startswith('layout=globe')
    pg.wait_for_function(GLOBE_READY if globe else 'window.__v2 && __v2.named' if name in FAR else FLAT_READY, polling=100, timeout=180000)
    print(f'{name}: ready', flush=True)
    return grab(pg, globe)

def ink(img, f, name):
    """(ok, line): the outlines' ink, away from the names, against the base's. Ink: the sum over pixels of the white laid over the
    tiles, (shot - tiles) / (255 - tiles), so a line moved by antialiasing or by snapping keeps its ink and a pixel covered twice
    (two quads overlapping at a corner) adds. Away from the names: 16 px cells holding a pixel where the base and its no-names
    copy differ by more than 8, and their neighbours, are left out. Measured, against the base (all-25, all-1, all-1.41): a clean
    load of the base's page -0.003% (all-25); one quad per edge (commit 080ff2d) +1.41% (all-25); runs that only meet (5313705)
    -0.10%, +6.22%, +3.29%; one cover a shape (depth test) -0.1%, +0.20%, +0.10%. So under 0.5% either way.
    The globe's grid and edge (globe-4), against b307179's: quads that overlap where a circle's segments meet +47.05%; one cover a
    circle (depth test) +1.12% (and at zoom 24, 62% of the view away from 53 names: +9.71% and +0.71%). So under 2% there."""
    base_ = os.path.dirname(f)
    t, nn = os.path.join(base_, name + '-tiles.png'), os.path.join(base_, name + '-nonames.png')
    if not (os.path.exists(t) and os.path.exists(nn)): return False, f'DIFF {name} outlines: no {t} or {nn}'
    L = lambda p: np.asarray(Image.open(p).convert('RGB'), dtype=np.float64)
    tiles, base, new = L(t), L(f + '.png'), np.asarray(img, dtype=np.float64)
    names = np.abs(base - L(nn)).max(axis=2) > 8; H, W = names.shape; cells = np.zeros((H // 16 + 3, W // 16 + 3), bool)
    ys, xs = np.nonzero(names); cells[ys // 16 + 1, xs // 16 + 1] = True
    near = np.zeros_like(cells[1:-1, 1:-1])
    for dy in range(3):
        for dx in range(3): near |= cells[dy:dy + near.shape[0], dx:dx + near.shape[1]]
    away = ~np.kron(near, np.ones((16, 16), bool))[:H, :W]
    a = lambda x: ((x - tiles) / np.maximum(255 - tiles, 1)).mean(axis=2)[away].sum()
    r = a(new) / a(base) - 1; ok = abs(r) < (0.02 if name.startswith('globe') else 0.005)
    return ok, f"{'ok  ' if ok else 'DIFF'} {name} {'grid and edge' if name.startswith('globe') else 'outlines'}: ink {r:+.2%} against the base's, away from the names ({away.mean():.0%} of the view)"

if __name__ == '__main__':
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(os.path.join(HERE, '.profile'), service_workers='block', channel='chrome', headless=not __import__('os').environ.get('HEADED'), viewport={'width': 1200, 'height': 800},
                                                   args=['--enable-unsafe-webgpu'])
        pg = ctx.pages[0] if ctx.pages else ctx.new_page(); pg.set_default_timeout(60000)
        os.makedirs(DIR, exist_ok=True); bad = 0
        for name, q in VIEWS:
            img, names = shoot(pg, name, q); f = os.path.join(DIR, name)
            if MODE == 'save':
                img.save(f + '.png'); json.dump({'names': names}, open(f + '.json', 'w')); print(f'saved {name}: {names} names, {img.size}', flush=True); continue
            ok, line = compare(img, names, f, name)
            if name in FAR and 'size' not in line:  # the count of names only (see above)
                ok = names == json.load(open(f + '.json'))['names']; line = ('ok   ' if ok else 'DIFF ') + line[5:] + ' (pixel bounds not applied far out)'
            print(line, flush=True); bad += not ok
            if name in INK and 'size' not in line:
                ok2, line2 = ink(img, f, name); print(line2, flush=True); bad += not ok2; ok = ok and ok2
            if not ok and 'size' not in line: img.save(f + '.new.png')
        ctx.close()
    print('all ok' if not bad else f'{bad} differ'); sys.exit(1 if bad else 0)
