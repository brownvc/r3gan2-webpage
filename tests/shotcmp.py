"""Shared by names_shots.py and map_page.py: take a view's screenshot (plus the page's count of names showing) and compare it with a saved one."""
import io, json, os
import numpy as np
from PIL import Image
HIDE = '#stats, #gpucard, #mini, #gmini, #minicap, #rail, #railtab, #pathwin { display: none !important; }'
FLAT_READY = 'window.__v2 && __v2.viewTotal > 0 && __v2.left === 0 && __v2.made > 0 && __v2.named'
GLOBE_READY = 'window.__globe && __globe.on && __globe.left === 0 && __globe.made > 20'
WRAP = '(() => { const r = document.getElementById("wrap").getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height }; })()'

def grab(pg, globe=False):
    """the page is ready: hide the panels, let a few frames settle (names fade in), then (image of #wrap, names showing)"""
    pg.evaluate('document.fonts.ready'); pg.add_style_tag(content=HIDE); pg.wait_for_timeout(1500)
    names = pg.evaluate('__globe.labels' if globe else '__v2.names')
    return Image.open(io.BytesIO(pg.screenshot(clip=pg.evaluate(WRAP)))).convert('RGB'), names

def same(a, b, mean=0.002, far=1e-5):
    """(ok, mean diff, share of pixels over 24 off): two shots of one view. Tight: two clean loads differ by under 0.0005 and no pixel over 24;
    a name's pill drawn at the wrong width moves a few dozen pixels a name, which compare()'s bounds do not see."""
    d = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16)); m, f = d.mean(), (d.max(axis=2) > 24).mean()
    return m < mean and f < far, m, f

def compare(img, names, f, name):
    """against the saved f + '.png' / '.json': (ok, one line). The same count of names, mean difference under 1.0 of 255, under 0.5% of pixels over 24."""
    if not (os.path.exists(f + '.png') and os.path.exists(f + '.json')):
        return False, f'DIFF {name}: no saved {f}.png / .json (save them: python tests/names_shots.py save {os.path.basename(os.path.dirname(f))})'
    old = Image.open(f + '.png').convert('RGB'); n0 = json.load(open(f + '.json'))['names']
    if old.size != img.size: return False, f'DIFF {name}: size {img.size} vs {old.size}'
    d = np.abs(np.asarray(img, dtype=np.int16) - np.asarray(old, dtype=np.int16)); mean = d.mean(); far = (d.max(axis=2) > 24).mean()
    ok = names == n0 and mean < 1.0 and far < 0.005
    return ok, f"{'ok  ' if ok else 'DIFF'} {name}: names {names} (was {n0}), mean diff {mean:.3f}, {far:.2%} of pixels over 24"
