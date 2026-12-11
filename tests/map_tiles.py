"""Page tests for map.html's tiles staying on the GPU (Playwright, Chrome with WebGPU; serve the repo on 8768):
    python tests/map_tiles.py [--only t1] [--level8] [--golden [dir]] [--against dir] [url]
default url: http://localhost:8768/map.html. A section per step of the work; --only runs one. --level8: t6 also builds
the globe's level 8 (twice, about 0.5 and 1 GB of GPU memory); without it those checks are skipped with a note.
--golden: only saves the flat map's screenshots (LOOKS) for t7 to compare with, taken before a change to how it draws;
--against: where t7 finds them. Both default to .superpowers/golden-map beside the tests (not in git).
  t1  fences: "done" is a 48-byte read of GPU timestamps, and the readout's stage rates come from them
  t2  tiles.js: the store pass writes what a read-back would give; the globe fills from its store with no tile read
      back, makes its textures once, makes them again only for a larger window, and is capped when they do not fit
  t3  the path window presents its frames from the GPU
  t4  FLUX.2 on the GPU end to end: latent in by buffer copy, image out through the store pass; latents stay kept
  t5  the noise globe on WebGPU: its tiles go to its own store, made once when it is first shown, and are drawn from it
  t6  globe levels: Region size picks the level (5 to 8) on the globe; each level is a view of its own, built once and
      kept with its tiles; one that does not fit beside the others has them let go, and failing that is not offered
  t7  the flat map on WebGPU: it looks as it did on a 2D canvas, its tiles, far-zoom pyramid and minimap are drawn from
      textures made once at page load, nothing is read back, and a build that does not fit keeps one screenful
  t8  both colourings of a latent preview are stored, so the Conv switch makes no tile again; the readout's Generated
      counts the view's own tiles; and over one session on every view nothing but fences is read back
  t9  a larger window whose globe build finds no room is tried once for that size, not on every still frame
  t10 the flat renderer uploads only the squares that changed: none while the view is still
  t11 the noise globe keeps its latents within its own budget, so the map's decodes find theirs
  t12 eviction: a long pan both ways makes no tile over and over; under pressure (one screenful of stores, a diagonal
      pan) the stores keep the tiles on screen
  t13 keepFull far out: FLUX.2 tiles the pyramid alone holds are not made again when the decoder switches to TAEF2
  t14 far out with Conv off: a view of more tiles than r16 holds is previewed once each, and then decoded"""
import sys, os, re, time
from playwright.sync_api import sync_playwright

args = sys.argv[1:]
ONLY = args.pop(args.index('--only') + 1) if '--only' in args else None
if '--only' in args: args.remove('--only')
LEVEL8 = '--level8' in args
if LEVEL8: args.remove('--level8')
GOLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, '.superpowers', 'golden-map')
def folder(flag):  # --flag [dir] -> the folder, or None without the flag
    if flag not in args: return None
    k = args.index(flag); args.pop(k)
    return args.pop(k) if k < len(args) and not args[k].startswith(('-', 'http')) else GOLD
GOLDEN, AGAINST = folder('--golden'), folder('--against') or GOLD
URL = args[0] if args else 'http://localhost:8768/map.html'
V, L, CPU = 'window.__v2', 'window.__lab', 'window.__cpu'

# Counts of everything that could carry a tile through the CPU (window.__cpu), from before the page's own code runs:
#   maps: the size of every buffer mapped for reading; bitmaps: createImageBitmap calls; ext: copyExternalImageToTexture
#   calls; imgdata: ImageData made, and 2D getImageData / putImageData calls; tex: textures created; texcopy: texture to
#   texture copies. genonly: the readout has shown a "generator only" row. names: of those, the names' atlases' (labels.js:
#   atlas: the names' text drawn on a 2D canvas, its coverage read back with getImageData on
#   an OffscreenCanvas and written to the atlas texture): the textures created there, their layers, the copies and the 2D
#   pixel reads made there; buffers: the buffers made there (the sprites' and lines' batches, two each, and the atlases'
#   item tables) not yet destroyed.
COUNT = r'''(() => {
  const C = window.__cpu = { maps: [], bitmaps: 0, ext: 0, imgdata: 0, tex: 0, texcopy: 0, genonly: false, names: { tex: 0, layers: 0, ext: 0, imgdata: 0, live: new Set(), get buffers() { return this.live.size; } } };
  const wrap = (o, name, note) => { const f = o && o[name]; if (f) o[name] = function (...a) { note(this, a); return f.apply(this || window, a); }; };
  const byLabels = () => /\/labels\.js/.test(new Error().stack || '');  // called from labels.js
  if (typeof GPUBuffer !== 'undefined') {
    wrap(GPUBuffer.prototype, 'mapAsync', (b, a) => { if (a[0] & 1) C.maps.push(b.size); });  // GPUMapMode.READ
    wrap(GPUQueue.prototype, 'copyExternalImageToTexture', () => { C.ext++; if (byLabels()) C.names.ext++; });
    wrap(GPUDevice.prototype, 'createTexture', (d, a) => { C.tex++; if (byLabels()) { const s = a[0].size; C.names.tex++; C.names.layers += (Array.isArray(s) ? s[2] : s.depthOrArrayLayers) || 1; } });
    wrap(GPUCommandEncoder.prototype, 'copyTextureToTexture', () => { C.texcopy++; });
    const mk = GPUDevice.prototype.createBuffer; GPUDevice.prototype.createBuffer = function (...a) { const b = mk.apply(this, a); if (byLabels()) C.names.live.add(b); return b; };
    wrap(GPUBuffer.prototype, 'destroy', (b) => { C.names.live.delete(b); });
  }
  wrap(window, 'createImageBitmap', () => { C.bitmaps++; });
  wrap(CanvasRenderingContext2D.prototype, 'getImageData', () => { C.imgdata++; });
  wrap(CanvasRenderingContext2D.prototype, 'putImageData', () => { C.imgdata++; });
  for (const k of ['getImageData', 'putImageData']) wrap(OffscreenCanvasRenderingContext2D.prototype, k, () => { C.imgdata++; if (byLabels()) C.names.imgdata++; });
  window.ImageData = new Proxy(ImageData, { construct(T, a) { C.imgdata++; return new T(...a); } });
  (function watch() { const s = document.getElementById('stats'); if (s && s.textContent.includes('generator only')) C.genonly = true; requestAnimationFrame(watch); })();
})();'''

def check(cond, what):
    print(('ok   ' if cond else 'FAIL ') + what)
    if not cond: check.failed += 1
check.failed = 0
def note(what): print('note ' + what)  # a report line, never a failure

FILLED = f'{V} && {V}.viewTotal > 20 && {V}.left === 0 && {V}.made > 20'
ROWS = "[...document.querySelectorAll('#stats tr')].map((r) => [...r.cells].map((c) => c.textContent.trim()))"  # the readout's rows, cell by cell
RATES = "Object.fromEntries(['gen', 'conv', 'taef2', 'taef2_32', 'taef2_64', 'taef2_128', 'flux2'].map((s) => [s, __lab.rates.rate(s)]))"
MSPER = "Object.fromEntries(['gen', 'conv', 'taef2', 'taef2_32', 'taef2_64', 'taef2_128', 'flux2'].map((s) => [s, __lab.rates.msPer(s)]))"
def decoded(pg):  # the depth most of the view decoded to (lab.js: a TAEF2 stage and its head, or the full decode): its rate and row
    d = pg.evaluate('__v2.depths'); d = max(d, key=d.get) if d else '256'
    return ('taef2', '– TAEF2 (256 px)') if d == '256' else (f'taef2_{d}', f'– TAEF2 ({d} px)')

# One latent preview, with the compute passes it encodes noted: of those that run only the colourings (16 workgroups
# a colouring), whether each is timed as the fence's decoder pair (query 2), and how many colourings it runs.
CONVPASS = r"""async () => {
  const G = window.__lab, seen = [], E = GPUCommandEncoder.prototype, P = GPUComputePassEncoder.prototype, begin = E.beginComputePass, disp = P.dispatchWorkgroups;
  E.beginComputePass = function (d) { const p = begin.call(this, d); p.__rec = { pair: d && d.timestampWrites ? d.timestampWrites.beginningOfPassWriteIndex : null, n: [] }; seen.push(p.__rec); return p; };
  P.dispatchWorkgroups = function (...a) { if (this.__rec) this.__rec.n.push(a.join()); return disp.apply(this, a); };
  try { await G.preview(new Float32Array(64).fill(0.1), Float32Array.from(G.classVec({ 207: 1 })), new Float32Array(G.N), undefined, { encode: () => false }); }
  finally { E.beginComputePass = begin; P.dispatchWorkgroups = disp; }
  return seen.filter((r) => r.n.length && r.n.every((x) => x === '16')).map((r) => ({ timed: r.pair === 2, colourings: r.n.length }));
}"""

def t1(page):
    # fences: every result waits on its fence, and the stage rates are GPU times
    pg, errs, perrs = page(URL)
    pg.wait_for_function(FILLED, timeout=180000)
    if not pg.evaluate(f'!!{L}'):
        check(False, 'fences: window.__lab is undefined'); pg.close(); return
    dk, drow = decoded(pg); STAGES = ['Generated', 'Decoded (Conv)', drow]
    # the Conv step (~0.02 ms, a pass of its own) is under the timer's 0.1 ms tick: timing.js gives it no rate until its
    # summed time stands clear of the tick's noise, which may be never; it is checked only when it has one
    try: pg.wait_for_function(f"['gen', '{dk}'].every((s) => __lab.rates.rate(s) > 0)", timeout=15000)
    except Exception: pass
    r = pg.evaluate(f"({{ stamps: __lab.stamps, rate: {RATES}, ms: {MSPER}, made: __v2.made, previews: __v2.previews, n48: __cpu.maps.filter((n) => n === 48).length, big: __cpu.maps.filter((n) => n > 48).length }})")
    rate, ms = r['rate'], r['ms']
    f3 = lambda x: 'none' if x is None else f'{x:.3f}'
    check(r['stamps'] is True, f"fences: the device has GPU timestamps (__lab.stamps {r['stamps']})")
    check(all((rate[s] or 0) > 0 for s in ('gen', dk)) and (rate['conv'] is None or rate['conv'] > 0), f"fences: stage rates per second of GPU time: gen {f3(rate['gen'])}, conv {f3(rate['conv'])}, {dk} {f3(rate[dk])}")
    check(ms[dk] is not None and (ms['conv'] is None or ms[dk] > ms['conv']), f"fences: ms of GPU time per item: gen {f3(ms['gen'])}, conv {f3(ms['conv'])}, {dk} {f3(ms[dk])} (TAEF2 over Conv)")
    check(r['n48'] >= r['made'], f"fences: {r['n48']} fence reads of 48 bytes for {r['made']} decodes and {r['previews']} previews ({r['big']} larger reads: the images, until the store pass)")
    # readout: each stage row shows a rate
    TIMED = [n for n in STAGES if n != 'Decoded (Conv)' or rate['conv'] is not None]  # the rows with a rate to show
    try: pg.wait_for_function(f"(() => {{ const rows = {ROWS}; return {TIMED}.every((n) => rows.some((c) => c[0] === n && c[2].endsWith('/s'))); }})()", timeout=5000)
    except Exception: pass
    rows = {c[0]: c for c in pg.evaluate(ROWS)}
    check(all(n in rows for n in STAGES) and all(rows[n][-1].endswith('/s') for n in TIMED), f"readout: the stage rows end in /s: {[rows.get(n) for n in STAGES]}")
    # table base: what the comparison table's base would be on the GPU clock (a report)
    base = pg.evaluate("({ page: __v2.rate, gen: __lab.rates.msPer('gen'), dec: __lab.rates.msPer('taef2') })")
    gpu = 1000 / (base['gen'] + base['dec']) if base['gen'] is not None and base['dec'] is not None and base['gen'] + base['dec'] > 0 else None
    note(f"table base: page-clock decode rate {f3(base['page'])}/s beside 1000 / (msPer gen + msPer taef2) = {f3(gpu)}/s; generator-only row seen: {pg.evaluate(CPU + '.genonly')}")
    # the Conv row's time is the fitted colouring's alone: the raw colouring runs in a pass of its own, not timed
    if pg.evaluate(f'!!{L}.preview'):
        cp = pg.evaluate(CONVPASS)
        check(cp == [{'timed': True, 'colourings': 1}, {'timed': False, 'colourings': 1}], f"fences: a preview's Conv pair times one colouring, and the other runs in a pass of its own, not timed: {cp}")
    check(not errs, f'fences: no errors: {errs[:3]}')
    pg.close()

    # no timestamps: the map still fills, and no stage rate is shown
    pg, errs, perrs = page(URL + '?nots=1')
    pg.wait_for_function(FILLED, timeout=180000); pg.wait_for_timeout(2000)
    r = pg.evaluate(f"({{ stamps: __lab.stamps, rate: {RATES}, rows: {ROWS}, genonly: __cpu.genonly, made: __v2.made }})")
    rows = {c[0]: c for c in r['rows']}; STAGES = ['Generated', 'Decoded (Conv)', decoded(pg)[1]]
    check(r['stamps'] is False and all(x is None for x in r['rate'].values()), f"no timestamps: nots=1 fills ({r['made']} made) with __lab.stamps {r['stamps']} and no rate: {r['rate']}")
    check(all(n in rows and rows[n][-1] == '' for n in STAGES), f"no timestamps: the three rate cells are empty: {[rows.get(n) for n in STAGES]}")
    check(r['genonly'] is False, 'no timestamps: no "generator only" row was shown')
    check(not errs, f'no timestamps: no errors: {errs[:3]}')
    pg.close()

    # lost GPU: nothing waits on a read-back any more, so every result in flight must still settle
    pg, errs, perrs = page(URL + '?zoom=120')
    try: pg.wait_for_function(f'{L} && {V} && {V}.viewTotal > 0 && {V}.left > 0 && ({L}.device.destroy(), true)', timeout=180000, polling=50); caught = True
    except Exception: caught = False
    check(caught, 'lost GPU: the device was destroyed while tiles were still to make')
    if caught:
        try: pg.wait_for_function("document.getElementById('gpulost') && Object.values(__lab.sched.inflight).every((n) => n === 0)", timeout=3000, polling=50); settled = True
        except Exception: settled = False
        fl = pg.evaluate(f"({{ notice: !!document.getElementById('gpulost'), inflight: __lab.sched.inflight, left: __v2.left }})")
        check(settled, f"lost GPU: within 3 s the notice shows and nothing is in flight: notice {fl['notice']}, in flight {fl['inflight']}")
        pg.wait_for_timeout(1000); left = pg.evaluate(f'{V}.left')
        check(left == fl['left'] and left > 0, f"lost GPU: {fl['left']} tiles to go, {left} a second later")
        check(not perrs, f'lost GPU: no page error: {perrs[:3]}')
    pg.close()

    # lost GPU while a refine is held (as the scheduler's holds do: P, a switch of settings): the held decode settles too
    pg, errs, perrs = page(URL + '?zoom=280')
    held = None
    try:
        pg.wait_for_function(f'{V} && {V}.viewTotal > 0 && {V}.left === 0', timeout=180000); pg.mouse.move(5, 795)
        for attempt in range(12):
            pg.wait_for_function('(() => { const s = __v2.full.slices; return new Promise((r) => setTimeout(() => r(__v2.full.slices > s + 3), 50)); })()', timeout=300000 if attempt == 0 else 60000, polling=30)
            f = pg.evaluate(f'({L}.sched.hold("test"), {{ full: {V}.full, inflight: {L}.sched.inflight }})')
            if f['full']['held']: held = f; break
            pg.evaluate(f'{L}.sched.release("test")'); pg.wait_for_timeout(500)
    except Exception: pass
    check(held is not None and held['inflight']['slice'] == 1, f"lost GPU, refine held: a hold holds a refine under way: {held and held['inflight']}")
    if held:
        pg.evaluate(f'{L}.device.destroy()')
        try: pg.wait_for_function("document.getElementById('gpulost') && Object.values(__lab.sched.inflight).every((n) => n === 0)", timeout=3000, polling=50); settled = True
        except Exception: settled = False
        fl = pg.evaluate(f"({{ notice: !!document.getElementById('gpulost'), inflight: {L}.sched.inflight, held: {L}.full.held }})")
        check(settled, f"lost GPU, refine held: within 3 s the notice shows and nothing is in flight: notice {fl['notice']}, in flight {fl['inflight']}, decode still held: {fl['held']}")
        check(not perrs, f'lost GPU, refine held: no page error: {perrs[:3]}')
    pg.close()

# One image and one latent preview, stored by the store pass into a test store on the lab's device, whose slots are
# then read with readTile: the smaller sizes against the box means of the 256 px tile (that the 256 px tile is the
# right image is tests/flux2dec_check.py's and the generator page's PyTorch check's to say). -> the largest
# differences, in levels of 255; spread: the 256 px tile's largest less its smallest value (an image, not a flat colour).
STORE = r'''async () => {
  const G = window.__lab, T = G.tiles, u = (() => { let s = 12345; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; }; })();
  const gauss = (n) => Float32Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()));
  const z = gauss(64), noise = gauss(G.N), c = Float32Array.from(G.classVec({ 207: 1 }));
  // the largest difference between a tile (RGBA, n across) and the f x f box means of an image (RGBA, n * f across)
  const diff = (tile, img, n, f) => { let d = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) for (let k = 0; k < 3; k++) {
      let s = 0; for (let j = 0; j < f; j++) for (let i = 0; i < f; i++) s += img[4 * ((y * f + j) * n * f + x * f + i) + k];
      d = Math.max(d, Math.abs(tile[4 * (y * n + x) + k] - s / (f * f)));
    } return d; };
  // every border texel equals its nearest tile texel, and the texels inside are the tile
  const bordered = (b, tile, n) => { const m = n + 2, cl = (v) => Math.min(n, Math.max(1, v));
    for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) for (let k = 0; k < 4; k++) {
      if (b[4 * (y * m + x) + k] !== b[4 * (cl(y) * m + cl(x)) + k]) return false;
      if (x >= 1 && x <= n && y >= 1 && y <= n && b[4 * (y * m + x) + k] !== tile[4 * ((y - 1) * n + x - 1) + k]) return false;
    } return true; };
  const out = { image: {}, border: {}, preview: {} }, spread = (d) => { let lo = 255, hi = 0; for (let i = 0; i < d.length; i++) if (i % 4 < 3) { lo = Math.min(lo, d[i]); hi = Math.max(hi, d[i]); } return hi - lo; };
  out.nosink = [await G.generate(z, c, noise).then(() => false, () => true), !G.preview || await G.preview(z, c, noise).then(() => false, () => true)];  // without a sink there is nowhere for an image to go
  let S = T.store([16, 32, 64, 256].map((px) => ({ name: String(px), px, slots: 1 }))), slots = S.tiers.map((t) => t.take('a'));
  out.ret = await G.generate(z, c, noise, undefined, undefined, T.sink(S.tiers.map((t, i) => t.target(slots[i]))));
  out.committed = S.tiers.every((t, i) => t.commit('a', slots[i]));
  const img = await S.readTile('256', S.tier('256').slotOf('a')); out.spread = spread(img);
  for (const t of S.tiers) { const tile = await S.readTile(t.name, t.slotOf('a')); out.image[t.name] = diff(tile, img, t.shape.px, 256 / t.shape.px); out.border[t.name] = bordered(await S.readTile(t.name, t.slotOf('a'), true), tile, t.shape.px); }
  S.destroy();
  if (G.preview) {
    S = T.store([{ name: 'fit', px: 32, slots: 1 }, { name: 'raw', px: 32, slots: 1 }, { name: '16', px: 16, slots: 1 }]); slots = S.tiers.map((t) => t.take('a'));
    out.pret = await G.preview(z, c, noise, undefined, T.sink([S.tiers[0].target(slots[0], 0), S.tiers[1].target(slots[1], 1), S.tiers[2].target(slots[2], 0)]));
    const fit = await S.readTile('fit', slots[0]), raw = await S.readTile('raw', slots[1]);
    out.preview.fit = spread(fit); out.preview.raw = spread(raw);
    out.preview['16'] = diff(await S.readTile('16', slots[2]), fit, 16, 2); out.preview.border = bordered(await S.readTile('16', slots[2], true), await S.readTile('16', slots[2]), 16);
    out.preview.differ = diff(fit, raw, 32, 1);  // the two colourings are not one image
    S.destroy();
  }
  return out;
}'''
# The globe's sizes for the window it has, from the page's own tiles.js: two screenfuls, one, and what the view holds.
SIZES = r'''async () => {
  const { globeSizes, tierShape } = await import('./src/tiles.js'), cv = document.getElementById('globe'), at = (screens) => globeSizes({ level: 7, W: cv.width, H: cv.height, screens });
  const two = at(2), one = at(1), S = window.__tiles.globe;
  const F = window.__tiles.flat, flat = F ? F.gpuMB + window.__tiles.pyr.gpuMB : 0;  // what the flat map holds: counted against capmb before the globe is built
  // and the names' textures and sprites, counted beside it since 5313705 (map.html: heldMiB): the upper bound counted at
  // load (495556a), or what they hold if that is more, whenever the flat map's names are worked out
  const m = window.__v2.namesMem, names = Math.max(m.fit, m.held);
  return { flat, names, two: two.mib, one: one.mib, least: globeSizes({ level: 5, W: cv.width, H: cv.height, screens: 1 }).mib, cap64one: tierShape(64, one.tiers[1].slots).cap, cap64two: tierShape(64, two.tiers[1].slots).cap, gpuMB: S && S.gpuMB, cap64: S && S.tier('64').cap, line: document.getElementById('gpu').textContent };
}'''
GLOBE = 'window.__globe'

def lit(pg, sel):  # the share of an element's pixels that are not black, from a screenshot of it
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(pg.locator(sel).screenshot())).convert('RGB'); px = list(im.get_flattened_data()) if hasattr(im, 'get_flattened_data') else list(im.getdata())
    return sum(1 for r, g, b in px if r + g + b > 30) / len(px)

def t2(page):
    pg, errs, perrs = page(URL)
    pg.wait_for_function(FILLED, timeout=180000)
    if not pg.evaluate(f'!!({L} && {L}.tiles)'):
        check(False, 'store pass: window.__lab.tiles is undefined'); pg.close(); return
    # store pass: one image through generate() with a sink of four sizes
    try: r = pg.evaluate(STORE)
    except Exception as e: check(False, f'store pass: the page threw: {str(e)[:300]}'); pg.close(); return
    d = r['image']
    check(r['committed'] and r['spread'] > 30, f"store pass: the 256 px tile holds an image (its values span {r['spread']} of 255)")
    check(all(d[n] <= 1.5 for n in ('16', '32', '64')), f"store pass: 16, 32, 64 px are its box means, within {d['16']:.2f}, {d['32']:.2f}, {d['64']:.2f}")
    check(all(r['border'][n] for n in ('16', '32', '64', '256')), f"store pass: every border texel equals its nearest tile texel: {r['border']}")
    ms = r['ret']['ms']
    check(r['ret']['gen'] is True and (ms.get('store') is not None) == pg.evaluate(f'{L}.stamps'), f"store pass: generate with a sink resolves at its fence: {r['ret']}")
    check(r['nosink'] == [True, True], f"store pass: generate and preview without a sink throw: {r['nosink']}")
    if r['preview']:
        q = r['preview']
        check(q['fit'] > 30 and q['raw'] > 30 and q['differ'] > 8, f"preview: source 0 and source 1 are two colourings of an image (values spanning {q['fit']} and {q['raw']}; fitted against raw: {q['differ']:.0f})")
        check(q['16'] <= 1.5 and q['border'], f"preview: a 16 px slot holds the 2 x 2 means, within {q['16']:.2f}, with its border {q['border']}")
        check(r['pret']['gen'] is True, f"preview: with a sink it resolves at its fence: {r['pret']}")
    else: note('preview: no preview.json here, not checked')

    # the globe fills with no tile read back, and makes its textures once. It is built in an 800 x 600 window:
    # its 64 px tier holds the cells in view at 16 px a cell, which in 1200 x 800 is already its fixed ceiling
    # (7,688), so a larger window (below) would not make it again; 800 x 600 is under every tier's ceiling
    pg.set_viewport_size({'width': 800, 'height': 600}); pg.wait_for_timeout(1000)
    box = pg.locator('#wrap').bounding_box(); cx, cy = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
    pg.click('.lbtn[data-l="globe"]')
    pg.wait_for_function(f'{GLOBE} && {GLOBE}.on && {V}.gla', timeout=180000)  # its names atlas is made a step a frame: counted before c0
    c0 = pg.evaluate(f"({{ maps: {CPU}.maps.length, bitmaps: {CPU}.bitmaps, ext: {CPU}.ext, tex: {CPU}.tex, texcopy: {CPU}.texcopy }})")
    pg.wait_for_function(f'{GLOBE}.made > 50 && {V}.layout === "globe" && {V}.left === 0', timeout=180000)
    c1 = pg.evaluate(f"({{ big: {CPU}.maps.slice({c0['maps']}).filter((n) => n > 48), n: {CPU}.maps.length - {c0['maps']}, bitmaps: {CPU}.bitmaps, ext: {CPU}.ext, made: {GLOBE}.made, previews: {GLOBE}.previews }})")
    check(not c1['big'] and c1['n'] >= c1['made'], f"globe, no read-back: {c1['made']} decodes and {c1['previews']} previews with {c1['n']} reads, none over 48 bytes: {c1['big'][:5]}")
    check(c1['bitmaps'] == c0['bitmaps'] and c1['ext'] == c0['ext'], f"globe, no read-back: no bitmap made ({c1['bitmaps'] - c0['bitmaps']}) and none copied to a texture ({c1['ext'] - c0['ext']})")
    share = lit(pg, '#globe'); check(share > 0.3, f'globe shows: {100 * share:.0f}% of its pixels are lit')
    z = pg.evaluate(SIZES)
    # the flat map's two screenfuls (and its table) at this 800 x 600 window, where the capped build below loads
    flat800 = pg.evaluate("(async () => { const { flatSizes, tableRec } = await import('./src/tiles.js'), c = document.getElementById('map'); const z = flatSizes({ W: c.width, H: c.height }); return z.mib + 512 * 512 * 4 * tableRec(z.tiers.length) / 2 ** 20; })()")
    check(z['gpuMB'] is not None and abs(z['gpuMB'] - z['two']) < 1, f"built once: the globe holds {z['gpuMB']:.1f} MiB, and globeSizes for this window says {z['two']:.1f}")
    check(str(round(z['gpuMB'])) in z['line'], f"built once: the GPU line shows it: {z['line']!r}")
    pg.mouse.move(cx, cy); pg.mouse.down(); pg.mouse.move(cx + 120, cy + 40, steps=8); pg.mouse.up(); pg.wait_for_timeout(300)
    pg.mouse.wheel(0, -300); pg.wait_for_timeout(1200); pg.mouse.wheel(0, 300); pg.wait_for_timeout(1200)
    pg.wait_for_function(f'{V}.left === 0', timeout=180000)
    c2 = pg.evaluate(f"({{ tex: {CPU}.tex, texcopy: {CPU}.texcopy }})")
    check(c2 == {'tex': c0['tex'], 'texcopy': c0['texcopy']}, f"built once: no texture created or copied through a fill, a drag and a zoom in and out: {c0['tex']} -> {c2['tex']} created, {c0['texcopy']} -> {c2['texcopy']} copied")

    # resize: a larger window makes the 64, 128 and 256 px tiers again, when the page is still; the per-cell tier stays
    pg.mouse.move(5, 5); pg.wait_for_timeout(500)
    b = pg.evaluate(f"({{ previews: {GLOBE}.previews, cap64: __tiles.globe.tier('64').cap, small: __tiles.globe.tiers[0].size }})")
    pg.set_viewport_size({'width': 1900, 'height': 1200}); pg.wait_for_timeout(3000)
    c3 = pg.evaluate(f"({{ tex: {CPU}.tex, texcopy: {CPU}.texcopy, cap64: __tiles.globe.tier('64').cap, small: __tiles.globe.tiers[0].size }})")
    # 4: the 64, 128 and 256 px tiers, and (the globe's grid is drawn by WebGPU with a depth test) the depth
    # buffer, which must be the canvas's size (map.html: depthNow)
    check(c3['tex'] == c2['tex'] + 4 and c3['texcopy'] == c2['texcopy'], f"resize: 1900 x 1200 made 4 textures again (3 tiers, the grid's depth buffer) and copied none: {c2['tex']} -> {c3['tex']} created, {c3['texcopy'] - c2['texcopy']} copied")
    check(c3['cap64'] == 7688 and c3['small'] >= b['small'], f"resize: the 64 px tier holds {c3['cap64']} (was {b['cap64']}); the per-cell tier kept its {b['small']} tiles ({c3['small']})")
    quiet = f"(() => {{ const ok = () => {V}.left === 0 && {GLOBE}.inView > 50 && Object.values({L}.sched.inflight).every((n) => n === 0); return ok() && new Promise((r) => setTimeout(() => r(ok()), 800)); }})()"  # twice, 0.8 s apart
    try: pg.wait_for_function(quiet, timeout=180000); again = True
    except Exception: again = False
    a = pg.evaluate(f"({{ previews: {GLOBE}.previews, inView: {GLOBE}.inView, drawn: {GLOBE}.drawn }})")
    check(again and a['drawn'] >= a['inView'], f"resize: the view fills again: {a['drawn']} drawn of {a['inView']} in view")
    check(a['previews'] - b['previews'] < a['inView'], f"resize: {a['previews'] - b['previews']} cells previewed for {a['inView']} in view (the cells already made kept their 16 px copies)")
    share = lit(pg, '#globe'); check(share > 0.3, f'resize: the larger globe shows: {100 * share:.0f}% of its pixels are lit')
    pg.set_viewport_size({'width': 1200, 'height': 800}); pg.wait_for_timeout(3000)
    c4 = pg.evaluate(f"({{ tex: {CPU}.tex, texcopy: {CPU}.texcopy }})")
    # 1: the grid's depth buffer, at the canvas's size again (since 9cb8bf2); no tier
    check(c4 == {'tex': c3['tex'] + 1, 'texcopy': c3['texcopy']}, f"resize: back at 1200 x 800 no tier is made again, only the grid's depth buffer: {c3['tex']} -> {c4['tex']} created")

    # switch in flight: the network is destroyed and rebuilt while tiles are on their way to the store
    if pg.evaluate(f'{L}.hasF16'):
        m0 = pg.evaluate(f'{GLOBE}.made'); pg.keyboard.press('t')
        try: pg.wait_for_function(f'{V}.left > 0', timeout=5000, polling=20); going = True
        except Exception: going = False
        pg.evaluate("(() => { const f = document.getElementById('gh16'); f.checked = !f.checked; f.dispatchEvent(new Event('change')); })()")  # the checkbox sits in a folded part of the panel
        try: pg.wait_for_function(f'{V}.left === 0 && {GLOBE}.made > {m0} && !document.getElementById("gh16").disabled', timeout=240000); done = True
        except Exception: done = False
        check(going and done, f"switch in flight: FP16 switched with tiles to go ({going}); the view then fills: {pg.evaluate(GLOBE + '.made') - m0} more made")
    else: note('switch in flight: no FP16 here, not checked')
    check(not errs, f'globe: no errors: {errs[:3]}')
    pg.close()

    # capped build: with room for one screenful only, the globe opens at one; with less, it is not opened
    # (in 800 x 600, as the globe above: in 1200 x 800 the 64 px tier is at its ceiling in both)
    mid = flat800 + (z['one'] + z['two']) / 2  # the flat map's stores are built first, and held
    pg, errs, perrs = page(f'{URL}?layout=globe&capmb={mid:.0f}', lambda p: p.set_viewport_size({'width': 800, 'height': 600}))
    pg.wait_for_function(f'{GLOBE} && {GLOBE}.on && {GLOBE}.made > 20', timeout=180000)
    k = pg.evaluate(SIZES)
    check(k['cap64'] == z['cap64one'] and k['cap64'] < z['cap64two'], f"capped build: with capmb={mid:.0f} the 64 px tier holds one screenful: {k['cap64']} (two: {z['cap64two']})")
    check('one screenful' in k['line'] and 'GB' in k['line'], f"capped build: the GPU line says so: {k['line']!r}")
    check(not errs, f'capped build: no errors: {errs[:3]}')
    pg.close()
    low = z['flat'] + z['least'] - 5
    pg, errs, perrs = page(f"{URL}?layout=globe&capmb={low:.0f}")  # less than its smallest level needs (t6: with room for a lower level, that one opens)
    pg.wait_for_function(FILLED, timeout=180000)
    k = pg.evaluate(f"({{ layout: {V}.layout, title: document.querySelector('.lbtn[data-l=\"globe\"]').title, note: document.getElementById('cfgnote').textContent, globe: !!window.__tiles.globe }})")
    check(k['layout'] != 'globe' and not k['globe'] and 'GB' in k['title'], f"capped build: with capmb={low:.0f} the globe is not opened, and its button says why: {k['title']!r}")
    check(not errs, f'capped build: the flat map fills, no errors: {errs[:3]}')
    pg.close()

def t3(page):
    # the path window: its frames are drawn from the generator's image buffer, with nothing read back
    pg, errs, perrs = page(URL + '?flux=0')  # no refining: on the flat map that still reads its images back
    pg.wait_for_function(FILLED + ' && window.__path', timeout=180000)
    box = pg.locator('#map').bounding_box(); cx, cy = box['x'] + 430, box['y'] + 420  # clear of the readout, the minimap and the panel
    pg.keyboard.press('d'); pg.mouse.move(cx - 150, cy - 40); pg.mouse.down(); pg.mouse.move(cx + 150, cy + 60, steps=16); pg.mouse.up(); pg.keyboard.press('d')
    pg.wait_for_function('window.__path.n > 20 && document.getElementById("pathwin").offsetWidth > 0', timeout=10000); pg.wait_for_timeout(500)
    a = pg.evaluate(f"({{ s: __path.s, maps: {CPU}.maps.length, gen: {L}.generated }})")
    pg.wait_for_timeout(2000)
    b = pg.evaluate(f"({{ s: __path.s, big: {CPU}.maps.slice({a['maps']}).filter((n) => n > 48), n: {CPU}.maps.length - {a['maps']}, gen: {L}.generated, flat: document.getElementById('pathcv').getContext('2d') === null }})")
    check(b['s'] != a['s'] and b['gen'] > a['gen'], f"path window: the playhead advances ({a['s']:.1f} -> {b['s']:.1f}) over {b['gen'] - a['gen']} frames in 2 s")
    share = lit(pg, '#pathcv'); check(share > 0.3, f'path window: it plays frames: {100 * share:.0f}% of its pixels are lit')
    check(not b['big'] and b['n'] >= b['gen'] - a['gen'], f"path window: {b['n']} reads in those 2 s, none over 48 bytes: {b['big'][:5]}")
    check(b['flat'], 'path window: #pathcv has no 2D context')
    pg.click('#pathclear'); pg.wait_for_timeout(300)
    check(pg.evaluate('document.getElementById("pathwin").offsetWidth') == 0 and pg.evaluate('window.__path.n') == 0, 'path window: Clear hides it')
    check(not errs, f'path window: no errors: {errs[:3]}')
    pg.close()

# The full FLUX.2 decoder through generate(), stored through a 256 px sink and read with readTile; with a keep id, the
# second call decodes the latent kept by the first, and both give the image of a call without one. Then a kept latent whose buffer is given to
# another tile between a call and its turn: 'ta' is kept and is the oldest when generate(..., 'ta') is called, and by
# that call's turn the previews queued ahead of it have taken its buffer, so the generator must run for it.
# -> the largest differences, in levels of 255.
FULL = r'''async () => {
  const G = window.__lab, T = G.tiles, u = (() => { let s = 4321; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; }; })();
  const gauss = (n) => Float32Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()));
  const z = gauss(64), z2 = gauss(64), noise = gauss(G.N), c = Float32Array.from(G.classVec({ 207: 1 }));
  const diff = (a, b) => { let d = 0; for (let i = 0; i < a.length; i++) if (i % 4 < 3) d = Math.max(d, Math.abs(a[i] - b[i])); return d; };
  const S = T.store([{ name: '256', px: 256, slots: 8 }]), t = S.tiers[0], out = {};
  const stored = async (key, ...a) => { const s = t.take(key), ret = await G.generate(...a, T.sink([t.target(s)])); t.commit(key, s); return { ret, tile: await S.readTile('256', s) }; };
  await G.loadFull();
  const a = await stored('a', z, c, noise, 'flux2', undefined), img = a.tile;
  const k1 = await stored('k1', z, c, noise, 'flux2', 't4 kept'), k2 = await stored('k2', z, c, noise, 'flux2', 't4 kept');
  let lo = 255, hi = 0; for (let i = 0; i < img.length; i++) if (i % 4 < 3) { lo = Math.min(lo, img[i]); hi = Math.max(hi, img[i]); }
  const ta = await stored('o', z, c, noise, 'taef2', undefined);
  Object.assign(out, { spread: hi - lo, ret: a.ret, kept: [diff(k1.tile, img), diff(k2.tile, img)], gens: [k1.ret.gen, k2.ret.gen] });
  out.other = diff(a.tile, ta.tile);  // the two decoders' images are not one image
  if (G.preview) {
    const none = { encode: () => false }, img1 = ta.tile, g0 = G.generated;
    await G.preview(z, c, noise, 'ta', none);
    for (let i = 0; i < 1000; i += 20) await Promise.all(Array.from({ length: 20 }, (_, j) => G.preview(z2, c, noise, 'tb' + (i + j), none)));
    const first = await stored('r0', z2, c, noise, 'taef2', 'ta');  // 'ta' is still kept: its latent is decoded, whatever z says
    for (let i = 0; i < 1000; i += 20) await Promise.all(Array.from({ length: 20 }, (_, j) => G.preview(z2, c, noise, 'tc' + (i + j), none)));
    const fill = Array.from({ length: 40 }, (_, j) => G.preview(z2, c, noise, 'td' + j, none)), r = stored('r1', z, c, noise, 'taef2', 'ta');
    await Promise.all(fill); const got = await r;
    out.reassigned = { stillKept: diff(first.tile, img1), gen0: first.ret.gen, d: diff(got.tile, img1), gen: got.ret.gen, passes: G.generated - g0 };
  }
  S.destroy(); return out;
}'''
# A refine held while other tiles wrap the ring: 'a' takes the first slot of a 4-slot test store for a FLUX.2 decode,
# which is held (as a hold of the scheduler holds a refine); four TAEF2 tiles are then stored, the fourth in a's slot; the decode is let
# go. Every tile shown is then read (readTile) and compared with a fresh decode of its own inputs.
# -> reused: a's slot went to another tile; own: the largest difference, in levels of 255, between a slot and its own
# tile (ownReused: for the slot that was a's); committedA, storedA: what a's commit and its result's store time say.
CHURN = r"""async () => {
  const G = window.__lab, T = G.tiles, u = (() => { let s = 2468; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; }; })();
  const gauss = (n) => Float32Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()));
  const noise = gauss(G.N), c = Float32Array.from(G.classVec({ 207: 1 })), zs = Array.from({ length: 5 }, () => gauss(64));
  const diff = (a, b) => { let d = 0; for (let i = 0; i < a.length; i++) if (i % 4 < 3) d = Math.max(d, Math.abs(a[i] - b[i])); return d; };
  const S = T.store([{ name: '256', px: 256, slots: 4 }]), t = S.tiers[0], R = T.store([{ name: '256', px: 256, slots: 1 }]), r = R.tiers[0];
  await G.loadFull();
  const sa = t.take('a'), ta = t.target(sa); G.fullPause();
  const A = G.generate(zs[0], c, noise, 'flux2', undefined, T.sink([ta]));
  for (let n = 0; n < 1000 && !G.full.held; n++) await new Promise((y) => setTimeout(y, 20));
  const out = { heldA: G.full.held, slots: {}, own: 0 };
  for (let i = 1; i <= 4; i++) { const s = t.take('b' + i), tg = t.target(s); await G.generate(zs[i], c, noise, 'taef2', undefined, T.sink([tg])); if (t.commit('b' + i, s, tg.gen)) out.slots['b' + i] = s; }
  out.reused = Object.values(out.slots).includes(sa);
  G.fullResume(); const ra = await A; out.committedA = t.commit('a', sa, ta.gen); out.storedA = ra.ms.store !== undefined;
  for (let i = 1; i <= 4; i++) {
    const s = t.slotOf('b' + i); if (s === undefined) continue;
    const q = r.take('x'), tg = r.target(q); await G.generate(zs[i], c, noise, 'taef2', undefined, T.sink([tg])); r.commit('x', q, tg.gen);
    const d = diff(await S.readTile('256', s), await R.readTile('256', q)); out.own = Math.max(out.own, d); if (s === sa) out.ownReused = d;
  }
  S.destroy(); R.destroy(); return out;
}"""
FLUXN = "(() => { const m = /Decoded \\(FLUX\\.2\\)\\s*([\\d,]+)/.exec(document.getElementById('stats').innerText); return m ? +m[1].replace(/,/g, '') : 0; })()"  # the readout's FLUX.2 count

def t4(page):
    # flux2 store == decode: the decoder's image goes to the store on the GPU, and is the image a read-back gives
    pg, errs, perrs = page(URL + '?flux=0')
    pg.wait_for_function(FILLED, timeout=180000)
    try: r = pg.evaluate(FULL)
    except Exception as e: r = None; check(False, f'flux2 store == decode: the page threw: {str(e)[:300]}')
    if r:
        ms = r['ret']['ms']
        check(r['spread'] > 30 and r['other'] > 8, f"flux2 store == decode: the 256 px tile holds the decoder's image (its values span {r['spread']} of 255; against TAEF2's: {r['other']:.0f})")
        check(r['ret']['gen'] is True and (ms.get('dec') is not None and ms.get('store') is not None) == pg.evaluate(f'{L}.stamps'), f"flux2 store == decode: with a sink it resolves at its last slice's fence: {r['ret']}")
        check(r['gens'] == [True, False] and max(r['kept']) <= 1, f"kept latents: with a keep id the generator runs once ({r['gens']}), and both decodes are that image, within {r['kept'][0]:.2f} and {r['kept'][1]:.2f}")
        q = r.get('reassigned')
        if q:
            check(q['gen0'] is False and q['stillKept'] <= 1, f"kept latents: one still kept after 1,000 others is decoded as it is (generator ran: {q['gen0']}; within {q['stillKept']:.2f})")
            check(q['gen'] is True and q['d'] <= 1, f"kept latents: one let go between the call and its turn is made again, not read from its buffer's new owner (generator ran: {q['gen']}; within {q['d']:.2f} of its image)")
        else: note('kept latents: no preview.json here, reassignment not checked')
        try: w = pg.evaluate(CHURN)
        except Exception as e: w = None; check(False, f'slot ownership: the page threw: {str(e)[:300]}')
        if w:
            check(w['heldA'] and w['reused'] and len(w['slots']) == 4, f"slot ownership: a refine is held with its slot taken ({w['heldA']}), and the ring gives that slot to another tile ({w['reused']}; slots shown: {w['slots']})")
            check(w['own'] <= 1 and w.get('ownReused', 255) <= 1, f"slot ownership: after the refine is let go, every slot shown holds its own tile: within {w['own']:.2f} of a fresh decode (the slot that was the refine's: {w.get('ownReused', -1):.2f})")
            check(w['committedA'] is False and w['storedA'] is False, f"slot ownership: the refine stored nothing and its commit says so: commit {w['committedA']}, store pass timed {w['storedA']}")
    check(not errs, f'flux2 store == decode: no errors: {errs[:3]}')
    pg.close()

    # globe refine: close in, refines decode kept latents, and nothing but fences is read back
    pg, errs, perrs = page(URL + '?layout=globe&zoom=280')
    pg.wait_for_function(f'{GLOBE} && {GLOBE}.on && {V}.layout === "globe" && {V}.left === 0 && {V}.made > 0', timeout=180000)
    try: pg.wait_for_function(f'{FLUXN} >= 1', timeout=180000, polling=50); n0 = pg.evaluate(FLUXN)
    except Exception: n0 = None
    check(n0 is not None, f"globe refine: refining starts when the globe is close in ({pg.evaluate(V + '.full')})")
    if n0 is not None:
        a = pg.evaluate(f"({{ gen: {L}.generated, maps: {CPU}.maps.length }})")
        try: pg.wait_for_function(f'{FLUXN} >= {n0 + 2}', timeout=120000, polling=50)
        except Exception: pass
        b = pg.evaluate(f"({{ n: {FLUXN}, gen: {L}.generated, big: {CPU}.maps.slice({a['maps']}).filter((n) => n > 48), reads: {CPU}.maps.length - {a['maps']}, ms: {L}.rates.msPer('flux2') }})")
        check(b['n'] >= n0 + 2 and b['gen'] == a['gen'], f"globe refine: {b['n'] - n0} more tiles refined with {b['gen'] - a['gen']} generator passes")
        check(not b['big'] and b['reads'] > 20, f"globe refine: {b['reads']} reads meanwhile, none over 48 bytes: {b['big'][:5]}")
        note(f"globe refine: {b['ms'] and round(b['ms'])} ms of GPU time a refine")
    check(not errs, f'globe refine: no errors: {errs[:3]}')
    pg.close()

    # noise globe decodes reuse latents: its 162 previews run the generator, its decodes do not
    pg, errs, perrs = page(URL + '?layout=globe&flux=0')
    pg.wait_for_function(f'{GLOBE} && {GLOBE}.on && {V}.layout === "globe" && {V}.left === 0 && {V}.made > 0', timeout=180000)
    g0 = pg.evaluate(f'{L}.generated'); pg.click('#ngon')
    try: pg.wait_for_function('window.__noise && __noise.shown && __noise.decoded >= 20', timeout=120000); shown = True
    except Exception: shown = False
    s = pg.evaluate(f"({{ gen: {L}.generated, n: window.__noise && __noise.n, decoded: window.__noise && __noise.decoded, tiles: window.__noise && __noise.tiles, left: {V}.left }})")
    check(shown and s['gen'] - g0 <= s['n'], f"noise globe decodes reuse latents: {s['decoded']} of its {s['n']} tiles decoded, {s['gen'] - g0} generator passes since it was shown")
    check(not errs, f'noise globe: no errors: {errs[:3]}')
    pg.close()

NOISE = 'window.__noise'
# Up to n tiles of one size in the noise globe's store, each read back: its largest less its smallest colour value.
SPREAD = r'''async ([name, n]) => {
  const S = window.__tiles.noise, T = S.tier(name), out = [];
  for (const k of [...T.keys()].slice(0, n)) {
    const d = await S.readTile(name, T.slotOf(k)); let lo = 255, hi = 0;
    for (let i = 0; i < d.length; i++) if (i % 4 < 3) { lo = Math.min(lo, d[i]); hi = Math.max(hi, d[i]); }
    out.push(hi - lo);
  }
  return out;
}'''

def disc(pg):  # #gmini from a screenshot of it: is a pixel within 8 px of its centre ring-coloured; the share of bright pixels within 0.8 of its radius
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(pg.locator('#gmini').screenshot())).convert('RGB'); w, h = im.size; px = im.load(); cx, cy, rad = w / 2, h / 2, min(w, h) / 2
    ring = any(r > 200 and 140 < g < 210 and b < 130 for x in range(w) for y in range(h) if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= 64 for r, g, b in [px[x, y]])
    inner = [sum(px[x, y]) > 300 for x in range(w) for y in range(h) if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= (0.8 * rad) ** 2]
    return ring, sum(inner) / len(inner)

def t5(page):
    # the noise globe: its tiles are stored on the GPU and drawn from there, on #gmini itself
    pg, errs, perrs = page(URL + '?layout=globe&flux=0')  # no refining: the decoder's build-time timing reads a few hundred bytes
    pg.wait_for_function(f'{GLOBE} && {GLOBE}.on && {V}.layout === "globe" && {V}.left === 0 && {V}.made > 0', timeout=180000)
    z = pg.evaluate(SIZES); two = z['flat'] + z['names'] + z['two']  # the flat map's stores, its names (5313705) and the globe's
    c0 = pg.evaluate(f"({{ maps: {CPU}.maps.length, bitmaps: {CPU}.bitmaps, tex: {CPU}.tex, texcopy: {CPU}.texcopy }})")
    pg.keyboard.press('n')
    try: pg.wait_for_function(f'window.__tiles.noise && {NOISE} && {NOISE}.shown', timeout=10000)
    except Exception: pass
    if not pg.evaluate('!!window.__tiles.noise'):
        check(False, 'noise globe: window.__tiles.noise is undefined'); pg.close(); return
    c1 = pg.evaluate(f"({{ tex: {CPU}.tex, texcopy: {CPU}.texcopy }})")
    check(c1['tex'] == c0['tex'] + 2, f"built once: showing it the first time made its 2 textures: {c0['tex']} -> {c1['tex']} created")
    try: pg.wait_for_function(f'{NOISE}.tiles >= 100 && {NOISE}.decoded >= 20', timeout=180000); filled = True
    except Exception: filled = False
    s = pg.evaluate(f"({{ tiles: {NOISE}.tiles, decoded: {NOISE}.decoded, n: {NOISE}.n, big: {CPU}.maps.slice({c0['maps']}).filter((n) => n > 48), reads: {CPU}.maps.length - {c0['maps']}, bitmaps: {CPU}.bitmaps, flat: document.getElementById('gmini').getContext('2d') === null }})")
    check(filled, f"noise globe: it fills: {s['tiles']} of its {s['n']} tiles stored, {s['decoded']} decoded")
    check(not s['big'] and s['reads'] >= s['tiles'] and s['bitmaps'] == c0['bitmaps'], f"noise globe, no read-back: {s['reads']} reads while it filled, none over 48 bytes: {s['big'][:5]}; {s['bitmaps'] - c0['bitmaps']} bitmaps made")
    check(s['flat'], 'noise globe: #gmini has no 2D context')
    sp = pg.evaluate(SPREAD, ['32', 20]); check(len(sp) == 20 and min(sp) > 30, f'noise globe: 20 of its 32 px tiles hold an image (largest less smallest value: {min(sp)} to {max(sp)})')
    sp = pg.evaluate(SPREAD, ['64', 5]); check(len(sp) == 5 and min(sp) > 30, f'noise globe: 5 of its 64 px tiles hold a decode ({min(sp)} to {max(sp)})')
    pg.mouse.move(5, 5); pg.wait_for_timeout(300); ring, share = disc(pg)
    check(ring, 'noise globe: the ring is drawn at its centre')
    check(share > 0.2, f'noise globe: its tiles show: {100 * share:.0f}% of the pixels within 0.8 of its radius are bright')
    # built once: nothing is made again through a spin, N off and on, and the Larger button
    mb = pg.locator('#gmini').bounding_box(); mx, my = mb['x'] + mb['width'] / 2, mb['y'] + mb['height'] / 2
    v0 = pg.evaluate(f'{NOISE}.view'); pg.mouse.move(mx, my); pg.mouse.down()
    for k in range(10): pg.mouse.move(mx + 6 * k, my - 3 * k)
    pg.wait_for_timeout(150); pg.mouse.up(); pg.wait_for_timeout(500)
    t0 = pg.evaluate(f'{NOISE}.tiles'); pg.keyboard.press('n'); pg.wait_for_timeout(300); off = pg.evaluate("document.getElementById('gmini').offsetWidth")
    pg.keyboard.press('n'); pg.wait_for_function(f'{NOISE}.shown', timeout=10000); pg.wait_for_timeout(300)
    check(pg.evaluate(f'{NOISE}.view') != v0 and off == 0 and pg.evaluate(f'{NOISE}.tiles') >= t0, f"built once: a spin turns it, N puts it away and brings it back with its tiles ({t0} -> {pg.evaluate(NOISE + '.tiles')})")
    pg.click('#minisize'); pg.wait_for_timeout(600); w = pg.evaluate("document.getElementById('gmini').width"); ring, share = disc(pg)
    check(w > mb['width'] * 1.5 and ring and share > 0.2, f"built once: Larger redraws it at {w} px: ring {ring}, {100 * share:.0f}% bright")
    c2 = pg.evaluate(f"({{ tex: {CPU}.tex, texcopy: {CPU}.texcopy }})")
    check(c2 == c1, f"built once: no texture created or copied through its fill, a spin, N off and on, and Larger: {c1['tex']} -> {c2['tex']} created, {c1['texcopy']} -> {c2['texcopy']} copied")
    check(not errs, f'noise globe: no errors: {errs[:3]}')
    pg.close()

    # its build does not fit: with the globe holding all but 2 MiB of the memory there is, the small globe stays away and says why;
    # the same whether the flat map's names are worked out before the globe's build or not (late: the globe's worker script
    # held 8 s by the test, so that they are)
    for late in (False, True):
        hold = (lambda p_: p_.route(re.compile(r'globework\.js'), lambda r: (time.sleep(8), r.continue_()))) if late else None
        pg, errs, perrs = page(f'{URL}?layout=globe&flux=0&capmb={two + 2:.0f}', hold); w = ', names first' if late else ''
        pg.wait_for_function(f'{GLOBE} && {GLOBE}.on && {V}.layout === "globe" && {GLOBE}.made > 20', timeout=180000)
        c0 = pg.evaluate(f'{CPU}.tex'); pg.keyboard.press('n'); pg.wait_for_timeout(1000)
        k = pg.evaluate(f"({{ w: document.getElementById('gmini').offsetWidth, note: document.getElementById('cfgnote').textContent, store: !!window.__tiles.noise, pressed: document.getElementById('ngon').getAttribute('aria-pressed'), tex: {CPU}.tex, names: {V}.namesMem }})")
        check(k['w'] == 0 and not k['store'] and k['pressed'] == 'false' and k['tex'] == c0, f"capped build{w}: with capmb={two + 2:.0f} the noise globe is not shown (button pressed: {k['pressed']}; {k['tex'] - c0} textures made; names {k['names']['held']:.1f} MiB held, {k['names']['fit']:.1f} counted at load)")
        check('noise globe' in k['note'] and '4 MB' in k['note'], f"capped build{w}: the note says why: {k['note']!r}")
        check(not errs, f'capped build{w}: no errors: {errs[:3]}')
        pg.close()

# The globe's sizes at a level, for the window it has: the memory of one and of two screenfuls, the 64 px tier's
# capacity at one.
LSIZES = r'''async (level) => {
  const { globeSizes, tierShape } = await import('./src/tiles.js'), cv = document.getElementById('globe'), at = (screens) => globeSizes({ level, W: cv.width, H: cv.height, screens });
  return { one: at(1).mib, two: at(2).mib, cap64one: tierShape(64, at(1).tiers[1].slots).cap };
}'''
SETL = "(n) => { const s = document.getElementById('size'); s.value = n; s.dispatchEvent(new Event('input')); s.dispatchEvent(new Event('change')); }"  # Region size, moved and released
GSTATE = r'''(() => {
  const s = document.getElementById('size'), p = document.getElementById('span'), n = document.getElementById('sizenote'), g = window.__globe || {};
  return { level: g.level, cells: g.cells, rot: g.rot, made: g.made, dis: s.disabled, val: s.value, min: s.min, max: s.max, span: [p.min, p.max], densv: document.getElementById('densv').textContent,
    note: n.hidden ? '' : n.textContent, url: location.search, levels: window.__tiles.levels, built: window.__tiles.built, line: document.getElementById('gpu').textContent,
    tex: __cpu.tex, texcopy: __cpu.texcopy, gen: __lab.generated };
})()'''
def at_level(n, more=''):  # the globe shows level n, and every tile in view is made
    return f'{GLOBE} && {GLOBE}.on && {GLOBE}.level === {n} && {GLOBE}.left === 0 && {GLOBE}.inView > 20 && {GLOBE}.drawn >= {GLOBE}.inView{more}'
# ms a frame over 2 s (a key is held meanwhile, so the globe turns)
INTERVAL = "async () => { const f0 = __globe.frames, t0 = performance.now(); await new Promise((r) => setTimeout(r, 2000)); return (performance.now() - t0) / Math.max(1, __globe.frames - f0); }"

def t6(page):
    # zoom 40: at no level here do the cells reshape into the grid, which rolls the view; no refining
    G6 = '?layout=globe&zoom=40&flux=0'
    pg, errs, perrs = page(URL + G6)
    pg.wait_for_function(f'{GLOBE} && {GLOBE}.on && {V}.layout === "globe" && {V}.left === 0 && {V}.made > 0', timeout=180000)
    d = pg.evaluate(GSTATE)
    if d['level'] is None:
        check(False, 'default: window.__globe.level is undefined'); pg.close(); return
    check(d['level'] == 7 and d['cells'] == 163842, f"default: a link without glevel opens level {d['level']} with {d['cells']} tiles")
    check(not d['dis'] and [d['val'], d['min']] == ['7', '5'] and 'glevel=7' in d['url'], f"default: Region size is on, at {d['val']} of {d['min']} to {d['max']}; the link has glevel=7: {'glevel=7' in d['url']}")
    check('level 7' in d['densv'] and '163,842' in d['densv'] and '13 across' in d['densv'], f"default: its label reads {d['densv']!r}")
    sz = {n: pg.evaluate(LSIZES, n) for n in (5, 6, 7, 8)}; can8 = pg.evaluate(f"{L}.caps.can('glevel8').ok")
    flat = pg.evaluate(SIZES)['flat']  # the flat map's stores are held too: the budgets below are the globe's, with them
    check(d['max'] == ('8' if can8 else '7'), f"default: the largest level on offer is {d['max']} (level 8 offered here: {can8})")
    box = pg.locator('#wrap').bounding_box(); cx, cy = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2

    # level by slider: a build, with the view kept
    pg.evaluate(SETL, 6)
    try: pg.wait_for_function(f'{GLOBE}.level === 6', timeout=30000)
    except Exception: pass
    s = pg.evaluate(GSTATE); turned = max(abs(a - b) for a, b in zip(s['rot'], d['rot']))
    check(s['level'] == 6 and s['cells'] == 40962 and 'glevel=6' in s['url'], f"level by slider: Region size at 6 shows level {s['level']} with {s['cells']} tiles; the link has glevel=6: {'glevel=6' in s['url']}")
    check(turned < 1e-3, f'level by slider: the view is kept (the rotation moved by {turned:.1e})')
    check(s['tex'] == d['tex'] + 5 and s['texcopy'] == d['texcopy'], f"no texture outside a build: level 6's build made its 5 textures (its tiers) and copied none: {d['tex']} -> {s['tex']} created")
    try: pg.wait_for_function(at_level(6, f' && {GLOBE}.made > 20'), timeout=180000); filled = True
    except Exception: filled = False
    f6 = pg.evaluate(GSTATE); both = sz[6]['two'] + sz[7]['two']
    check(filled and f6['levels'] == [7, 6], f"level by slider: it fills ({f6['made']} made); levels held, least recently shown first: {f6['levels']}")
    check(str(round(both)) in f6['line'], f"level by slider: the GPU line states what both hold ({both:.0f} MiB): {f6['line']!r}")
    note(f"level 6: built in {(f6['built'] or {}).get('6', 0):.0f} ms; level 7 in {(f6['built'] or {}).get('7', 0):.0f} ms; globeSizes here: " + ', '.join(f"level {n} {sz[n]['two']:.0f} MiB ({sz[n]['one']:.0f} at one screenful)" for n in (5, 6, 7, 8)))

    # visited level keeps its tiles
    pg.evaluate(SETL, 7)
    try: pg.wait_for_function(at_level(7), timeout=2000, polling=50); back = True
    except Exception: back = False
    b = pg.evaluate(GSTATE)
    check(back and b['gen'] == f6['gen'], f"visited level keeps its tiles: back at 7 every tile in view shows within 2 s ({back}), with {b['gen'] - f6['gen']} generator passes")
    def stir(n):  # a drag, a zoom in and out, and the fill that follows
        pg.mouse.move(cx, cy); pg.mouse.down(); pg.mouse.move(cx + 120, cy + 40, steps=8); pg.mouse.up(); pg.wait_for_timeout(300)
        pg.mouse.wheel(0, -300); pg.wait_for_timeout(1200); pg.mouse.wheel(0, 300); pg.wait_for_timeout(1200)
        pg.wait_for_function(at_level(n), timeout=180000)
    stir(7)
    # kept latents: the lab keeps them for every view, so an id carries its level, and a cell number at one level is
    # never another level's latent. (A level's build drops every kept latent, as any remake does: level 6's are from
    # its fill, level 7's from the cells the drag brought into view.)
    ids = [str(i) for i in pg.evaluate(f'{L}.keptIds')]; by = {'6': 0, '7': 0}
    for i in ids:
        g = i.partition(':')[0]
        if g[:1] == 'g' and g[1:] in by and i.count(':') == 2: by[g[1:]] += 1
    check(by['6'] > 0 and by['7'] > 0, f"kept latents: of {len(ids)} kept, {by['7']} are level 7's and {by['6']} level 6's, each under an id with its level (the newest: {ids[-1] if ids else None!r})")
    pg.evaluate(SETL, 6); pg.wait_for_function(f'{GLOBE}.level === 6', timeout=30000); stir(6)
    pg.evaluate(SETL, 7); pg.wait_for_function(at_level(7), timeout=180000)
    e = pg.evaluate(GSTATE)
    check([e['tex'], e['texcopy']] == [s['tex'], d['texcopy']], f"no texture outside a build: none created or copied through a fill, a drag and a zoom at levels 7 and 6, and two returns to 7: {s['tex']} -> {e['tex']} created, {e['texcopy'] - d['texcopy']} copied")
    check(e['levels'] == [6, 7], f"visited level keeps its tiles: both levels are still held: {e['levels']}")
    check(not errs, f'levels: no errors: {errs[:3]}')
    pg.close()

    # link
    pg, errs, perrs = page(URL + '?layout=globe&glevel=5&flux=0')
    try: pg.wait_for_function(at_level(5), timeout=180000)
    except Exception: pass
    k = pg.evaluate(GSTATE)
    check(k['level'] == 5 and k['cells'] == 10242 and k['val'] == '5', f"link: glevel=5 opens level {k['level']} with {k['cells']} tiles, Region size at {k['val']}")
    check(k['span'] == ['0', '1'], f"link: Morphing has two stops at level 5: {k['span']}")
    note(f"level 5: built in {(k['built'] or {}).get('5', 0):.0f} ms; {k['line']!r}")
    check(not errs, f'link: no errors: {errs[:3]}')
    pg.close()

    # the level asked for does not fit when the globe is opened: the next one down that does is shown, with the reason
    pg, errs, perrs = page(f"{URL}{G6}&capmb={flat + sz[7]['one'] - 5:.0f}")
    try: pg.wait_for_function(at_level(6), timeout=180000)
    except Exception: pass
    k = pg.evaluate(GSTATE)
    check(k['level'] == 6 and k['max'] == '6' and k['levels'] == [6], f"not offered: with capmb={flat + sz[7]['one'] - 5:.0f} the globe opens at level {k['level']}, the largest on offer ({k['max']})")
    check('Level 7' in k['note'] and 'GB' in k['note'], f"not offered: the note says why: {k['note']!r}")
    check(not errs, f'not offered: no errors: {errs[:3]}')
    pg.close()
    if not can8:
        note('level 8 is not offered on this device: its checks are skipped'); return

    # not offered: level 8 does not fit even alone, so level 7, the level showing, is not let go for the try: it
    # keeps its tiles, and nothing is made again
    pg, errs, perrs = page(f"{URL}{G6}&capmb={flat + sz[8]['one'] - 2:.0f}")
    # b once the fill is over: a cell counts as made (left) when its store pass is encoded, and in made only at its
    # fence, so at_level alone can hold with decodes still in flight (each a made more after b); nothing in flight,
    # twice 0.8 s apart with made unchanged
    settled = f"(() => {{ const m = {GLOBE}.made, ok = () => Object.values({L}.sched.inflight).every((n) => n === 0); return ok() && new Promise((r) => setTimeout(() => r(ok() && {GLOBE}.made === m), 800)); }})()"
    pg.wait_for_function(at_level(7, f' && {GLOBE}.made > 20'), timeout=180000); pg.wait_for_function(settled, timeout=60000); b = pg.evaluate(GSTATE)
    pg.evaluate(SETL, 8)
    try:  # the note, then a moment in which a view built again would show tiles to make
        pg.wait_for_function("document.getElementById('sizenote').textContent.includes('Level 8')", timeout=60000)
        pg.wait_for_timeout(1500); pg.wait_for_function(at_level(7), timeout=2000, polling=50); kept = True
    except Exception: kept = False
    k = pg.evaluate(GSTATE)
    check(kept and k['level'] == 7 and k['levels'] == [7] and [k['tex'], k['made'], k['gen']] == [b['tex'], b['made'], b['gen']], f"not offered: with capmb={flat + sz[8]['one'] - 2:.0f} Region size at 8 leaves level {k['level']} showing the tiles it had: tiles made {b['made']} -> {k['made']}, {k['gen'] - b['gen']} generator passes, {k['tex'] - b['tex']} textures made (levels held: {k['levels']})")
    check([k['max'], k['val']] == ['7', '7'] and 'Level 8' in k['note'] and 'GB' in k['note'], f"not offered: the slider ends at {k['max']}, and the note says why: {k['note']!r}")
    check(not errs, f'not offered: no errors: {errs[:3]}')
    pg.close()
    if not LEVEL8:
        note('level 8 is not built without --level8: "let go" and the level 8 report are skipped'); return

    # let go: level 8 fits at one screenful once level 7 is let go
    mid = flat + (sz[8]['one'] + sz[8]['two']) / 2
    pg, errs, perrs = page(f'{URL}{G6}&capmb={mid:.0f}')
    pg.wait_for_function(at_level(7), timeout=180000)
    pg.evaluate(SETL, 8)
    try: pg.wait_for_function(f'{GLOBE}.level === 8 && {GLOBE}.made > 20 && {GLOBE}.drawn > 0.5 * {GLOBE}.inView', timeout=240000)  # half its cells in view have at least a preview
    except Exception: pass
    k = pg.evaluate(f"({{ level: {GLOBE}.level, cells: {GLOBE}.cells, made: {GLOBE}.made, t8: !!__tiles.globe.tier('8'), t16: !!__tiles.globe.tier('16'), cap64: __tiles.globe.tier('64').cap, levels: __tiles.levels, gpuMB: __tiles.globe.gpuMB, line: document.getElementById('gpu').textContent }})")
    check(k['level'] == 8 and k['cells'] == 655362 and k['t8'] and not k['t16'], f"let go: with capmb={mid:.0f} level {k['level']} shows, {k['cells']} tiles, its smallest size 8 px ({k['made']} made)")
    check(k['cap64'] == sz[8]['cap64one'] and k['levels'] == [8], f"let go: level 7 was let go ({k['levels']}) and the 64 px tier holds one screenful: {k['cap64']}")
    check(abs(k['gpuMB'] - sz[8]['one']) < 1 and 'one screenful' in k['line'], f"let go: it holds {k['gpuMB']:.1f} MiB (globeSizes: {sz[8]['one']:.1f}): {k['line']!r}")
    share = lit(pg, '#globe'); check(share > 0.1, f'let go: level 8 shows: {100 * share:.0f}% of its pixels are lit')
    check(not errs, f'let go: no errors: {errs[:3]}')
    pg.close()

    # level 8 with the memory this machine has (a report): shown, or not offered with the note; its build time, and
    # the frame interval at the farthest zoom while the globe turns, beside level 7's
    pg, errs, perrs = page(URL + G6)
    pg.wait_for_function(at_level(7), timeout=180000)
    def far():  # zoomed out as far as it goes, then ms a frame while an arrow key turns the globe
        pg.mouse.move(cx, cy)
        for _ in range(4): pg.mouse.wheel(0, 1500); pg.wait_for_timeout(150)
        pg.wait_for_timeout(1500); pg.keyboard.down('ArrowLeft'); ms = pg.evaluate(INTERVAL); pg.keyboard.up('ArrowLeft')
        return ms, pg.evaluate(f'({{ inView: {GLOBE}.inView, drawn: {GLOBE}.drawn, stats: {L}.sched.stats }})')
    ms7, g7 = far()
    pg.evaluate(SETL, 8)
    try: pg.wait_for_function(f"{GLOBE}.level === 8 || document.getElementById('sizenote').textContent.includes('Level 8')", timeout=240000)
    except Exception: pass
    k = pg.evaluate(GSTATE); shown = k['level'] == 8; noted = 'Level 8' in k['note']
    check(shown or noted, f"level 8: {'shown' if shown else 'not offered: ' + repr(k['note'])}; levels held {k['levels']}; {k['line']!r}")
    note(f"level 7 at the farthest zoom: {ms7:.1f} ms a frame with {g7['inView']} cells in view ({g7['drawn']} drawn); the scheduler's display interval {g7['stats']['interval']:.1f} ms, {g7['stats']['slowFrames']} slow frames so far")
    if shown:
        ms8, g8 = far()
        note(f"level 8: built in {(k['built'] or {}).get('8', 0):.0f} ms; at the farthest zoom {ms8:.1f} ms a frame with {g8['inView']} cells in view ({g8['drawn']} drawn); the scheduler's display interval {g8['stats']['interval']:.1f} ms, {g8['stats']['slowFrames']} slow frames so far")
    check(not errs, f'level 8: no errors: {errs[:3]}')
    pg.close()

# The flat map's looks: four links whose view fills completely, then a screenshot of #map (with what lies over it).
# n: a fixed noise seed; no minimap (its box and thumbnails are checked apart); no refining. The far views are at the
# corner of a square of small regions, so that they hold a few thousand tiles and not a hundred thousand: 'far' is
# decoded tiles from the pyramid's finest level, drawn larger; 'farlat' is latents alone, drawn smaller.
LOOKS = [('zoom84', '?n=7&layout=all&mini=0&flux=0&zoom=84'), ('zoom30', '?n=7&layout=all&mini=0&flux=0&zoom=30'),
         ('far', '?n=7&layout=all&mini=0&flux=0&zoom=12&region=4&x=9999&y=9999'), ('farlat', '?n=7&layout=all&mini=0&flux=0&zoom=6&region=4&x=9999&y=9999&dec=none')]
SHOWN = f'{V} && {V}.viewTotal > 20 && {V}.left === 0 && ({V}.made > 20 || {V}.previews > 20)'
def named(pg):  # the view's names worked out (with them, since 080ff2d, their atlas and sprites made, and the outlines' depth buffer)
    for k in range(150):  # the names are worked out a slice a frame, and a page left alone draws 4 frames a second: the pointer keeps it awake (30 s at most)
        if pg.evaluate(f'{V}.named') is True: break
        pg.mouse.move(5 + k % 2, 5); pg.wait_for_timeout(200)
def look(pg):  # the view complete and its names worked out, a moment more, then #map as the page shows it
    pg.wait_for_function(SHOWN, timeout=600000); named(pg)
    pg.mouse.move(5, 5); pg.wait_for_timeout(1500)
    return pg.locator('#map').screenshot()
def differ(a, b):  # two PNGs -> the mean absolute difference per channel (of 255), and the share of pixels with a channel more than 48 off
    import io
    from PIL import Image, ImageChops
    A, B = (Image.open(io.BytesIO(x)).convert('RGB') for x in (a, b))
    if A.size != B.size: return 255.0, 1.0
    d = ImageChops.difference(A, B); n = A.size[0] * A.size[1]; r, g, bl = d.split()
    mean = sum(i * c for band in (r, g, bl) for i, c in enumerate(band.histogram())) / (3 * n)
    return mean, sum(ImageChops.lighter(ImageChops.lighter(r, g), bl).histogram()[49:]) / n
def golden(page, to):
    os.makedirs(to, exist_ok=True)
    for name, q in LOOKS:
        pg, errs, perrs = page(URL + q); png = look(pg)
        with open(os.path.join(to, name + '.png'), 'wb') as f: f.write(png)
        print(f"saved {name}.png: {pg.evaluate(V + '.viewTotal')} tiles in view, {pg.evaluate(V + '.made')} decoded, {pg.evaluate(V + '.previews')} latents; errors: {errs[:3]}")
        pg.close()
def looks(pg, name):  # 'looks as before': this page against its golden screenshot
    path = os.path.join(AGAINST, name + '.png'); png = look(pg)
    if not os.path.exists(path): note(f'looks as before, {name}: no golden screenshot at {path} (python tests/map_tiles.py --golden, before the change), not compared'); return png
    with open(path, 'rb') as f: mean, off = differ(f.read(), png)
    if mean >= 6 or off >= 0.02:
        with open(os.path.join(AGAINST, name + '.now.png'), 'wb') as f: f.write(png)  # beside the golden, to look at
    check(mean < 6 and off < 0.02, f'looks as before, {name}: mean difference {mean:.2f} of 255 a channel, {100 * off:.2f}% of pixels more than 48 off')
    return png
def region(png, box=None):  # a screenshot (or a part of it: left, top, right, bottom) as RGB pixels
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert('RGB'); im = im.crop(box) if box else im
    return im, (list(im.get_flattened_data()) if hasattr(im, 'get_flattened_data') else list(im.getdata()))
def bright(pg, box):  # the share of lit pixels in a part of #map clear of the readout and the panel
    im, px = region(pg.locator('#map').screenshot(), box)
    return sum(1 for r, g, b_ in px if r + g + b_ > 30) / len(px)
# The flat map's sizes for the window it has, from the page's own tiles.js, and what it holds.
FSIZES = r"""async () => {
  // flatSizes, and the stores' table of 512 x 512 records (tiles.js: tableRec words each; 9 MiB)
  const { flatSizes, tierShape, tableRec } = await import('./src/tiles.js'), cv = document.getElementById('map'), at = (screens) => { const z = flatSizes({ W: cv.width, H: cv.height, screens }); return { ...z, mib: z.mib + 512 * 512 * 4 * tableRec(z.tiers.length) / 2 ** 20 }; };
  const two = at(2), one = at(1), S = window.__tiles.flat, P = window.__tiles.pyr;
  return { two: two.mib, one: one.mib, gpuMB: S.gpuMB + P.gpuMB, pages: P.pages, caps: S.tiers.map((t) => t.cap), cap16one: tierShape(16, one.tiers[0].slots).cap, textures: S.tiers.length + 1, line: document.getElementById('gpu').textContent };
}"""
# 5 tiles of each of the two smallest sizes, read back with their borders: how many have every border texel equal to
# its nearest tile texel, and the least spread of values in one (an image, not a flat colour).
BORDERS = r"""async () => {
  const S = window.__tiles.flat, out = {};
  for (const name of ['16', '32']) {
    const T = S.tier(name), n = T.shape.px, m = n + 2, cl = (v) => Math.min(n, Math.max(1, v)); let tried = 0, ok = 0, spread = 255;
    for (const k of [...T.keys()].slice(0, 5)) {
      const b = await S.readTile(name, T.slotOf(k), true); let good = true, lo = 255, hi = 0; tried++;
      for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) for (let c = 0; c < 4; c++) {
        const v = b[4 * (y * m + x) + c]; if (v !== b[4 * (cl(y) * m + cl(x)) + c]) good = false;
        if (c < 3) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
      }
      if (good) ok++; spread = Math.min(spread, hi - lo);
    }
    out[name] = { tried, ok, spread };
  }
  return out;
}"""
TEX = f"({{ tex: {CPU}.tex, texcopy: {CPU}.texcopy }})"

def t7(page):
    # the main page: the first of LOOKS, at the default zoom
    pg, errs, perrs = page(URL + LOOKS[0][1]); msgs = []; pg.on('console', lambda m: msgs.append(m.text))
    pg.wait_for_function(SHOWN, timeout=180000)
    if not pg.evaluate("!!document.getElementById('over')"):
        check(False, 'canvases: #over is missing'); pg.close(); return
    looks(pg, LOOKS[0][0]); t0 = pg.evaluate(TEX); nb0 = pg.evaluate(f'{CPU}.names.buffers')  # after the names are worked out (looks waits for them), which makes their textures (080ff2d)
    # since 080ff2d the names are drawn by WebGPU on #map with the tiles: #over holds only a path, and none is drawn here
    c = pg.evaluate("(() => { const o = document.getElementById('over'), m = document.getElementById('map'), d = o.getContext('2d') && o.getContext('2d').getImageData(0, 0, o.width, o.height).data; let n = 0; if (d) for (let i = 3; i < d.length; i += 4) n += d[i] > 0; return { map2d: m.getContext('2d') !== null, over2d: !!d, ink: n, names: __v2.names, held: __v2.namesMem.held }; })()")
    check(not c['map2d'] and c['over2d'] and c['ink'] == 0 and c['names'] > 0 and c['held'] > 0, f"canvases: #map has no 2D context ({not c['map2d']}); #over has one, blank with no path on it ({c['ink']} pixels drawn); {c['names']} names show, drawn by WebGPU from {c['held']:.1f} MiB of atlases and sprites")
    z = pg.evaluate(FSIZES)
    check(abs(z['gpuMB'] - z['two']) < 1, f"built once: the flat map holds {z['gpuMB']:.1f} MiB (tiles and {z['pages']} pyramid pages), and flatSizes for this window says {z['two']:.1f}")
    check(str(round(z['gpuMB'])) in z['line'], f"built once: the GPU line shows it: {z['line']!r}")
    b = pg.evaluate(BORDERS)
    check(all(b[n]['tried'] == 5 and b[n]['ok'] == 5 and b[n]['spread'] > 30 for n in ('16', '32')), f"borders: of 5 tiles each at 16 and 32 px, every border texel equals its nearest tile texel in {b['16']['ok']} and {b['32']['ok']} (least spread of values {b['16']['spread']}, {b['32']['spread']})")
    # no read-back: a fresh fill (a teleport) reads nothing but fences, and makes no bitmap
    c0 = pg.evaluate(f"({{ maps: {CPU}.maps.length, bitmaps: {CPU}.bitmaps, ext: {CPU}.ext, imgdata: {CPU}.imgdata, made: {V}.made, previews: {V}.previews }})")
    pg.keyboard.press('t')
    try: pg.wait_for_function(f"{V}.left > 0", timeout=5000, polling=20); pg.wait_for_function(f"{V}.left === 0 && {V}.made > {c0['made']} + 20", timeout=180000); again = True
    except Exception: again = False
    c1 = pg.evaluate(f"({{ big: {CPU}.maps.slice({c0['maps']}).filter((n) => n > 48), n: {CPU}.maps.length - {c0['maps']}, bitmaps: {CPU}.bitmaps, ext: {CPU}.ext, imgdata: {CPU}.imgdata, made: {V}.made, previews: {V}.previews }})")
    check(again and not c1['big'] and c1['n'] >= c1['made'] - c0['made'], f"no read-back: a fresh fill of {c1['made'] - c0['made']} decodes and {c1['previews'] - c0['previews']} latents made {c1['n']} reads, none over 48 bytes: {c1['big'][:5]}")
    check([c1['bitmaps'], c1['ext']] == [c0['bitmaps'], c0['ext']], f"no read-back: no bitmap made ({c1['bitmaps'] - c0['bitmaps']}), none copied to a texture ({c1['ext'] - c0['ext']}); image data made meanwhile: {c1['imgdata'] - c0['imgdata']}")
    # size per zoom: + once, then - six times, each read a moment after its glide: the size drawn follows the px a tile,
    # the smallest size at least as large as the tile on screen
    box = pg.locator('#map').bounding_box(); pg.mouse.move(box['x'] + 430, box['y'] + 420); seen = []
    for key in ['+', '-', '-', '-', '-', '-', '-']:
        pg.keyboard.press(key); pg.wait_for_timeout(1300)
        v = pg.evaluate(f"({{ sd: {V}.zoomPct / 100 * (innerWidth < 600 ? 56 : 84) * devicePixelRatio, tier: {V}.tier }})")
        seen.append((round(v['sd'], 1), v['tier'], -1 if v['sd'] <= 16 else 0 if v['sd'] <= 32 else 1 if v['sd'] <= 64 else 2 if v['sd'] <= 128 else 3))
    check(all(t == want for _, t, want in seen) and {t for _, t, _ in seen} == {-1, 0, 1, 2}, f"size per zoom: (device px a tile, size drawn: -1 is 16 px, 2 is 128 px, 3 is 256 px): {[(sd, t) for sd, t, _ in seen]}")
    far = bright(pg, (290, 0, 850, 800))
    check(seen[-1][0] < 16 and far > 0.05, f"far: at {seen[-1][0]} px a tile the pyramid draws what is made so far: {100 * far:.0f}% of the map between the readout and the panel is lit")
    # built once: no texture through all of that, a Region size change, Endless and back, and the minimap on and off
    pg.click('#zpct'); pg.wait_for_timeout(1300)
    pg.evaluate("(() => { const s = document.getElementById('size'); s.value = 14; s.dispatchEvent(new Event('input')); })()"); pg.wait_for_timeout(1500)
    pg.click('.lbtn[data-l="endless"]'); pg.wait_for_timeout(1500); pg.click('.lbtn[data-l="all"]'); pg.wait_for_timeout(500)
    pg.keyboard.press('m'); pg.wait_for_timeout(700); shown = pg.evaluate("document.getElementById('mini').offsetWidth"); pg.keyboard.press('m'); pg.wait_for_timeout(300)
    pg.wait_for_function(SHOWN, timeout=180000); named(pg); t1_ = pg.evaluate(TEX)
    # 1: All classes' group names' atlas (GA), made again with the names for the new region size, which show other
    # groups (5313705: the group names' own atlas, of the names showing); no store, pyramid or depth buffer
    check(t1_ == {'tex': t0['tex'] + 1, 'texcopy': t0['texcopy']} and shown > 0, f"built once: through fills at every tile size and far out, a Region size change, Endless and back, and the minimap on and off, one texture created (the group names' atlas for the new region size) and none copied: {t0['tex']} -> {t1_['tex']} created, {t0['texcopy']} -> {t1_['texcopy']} copied")
    # the names' sprites and outlines made again for the new region size: the batches they replace are destroyed
    nb1 = pg.evaluate(f'{CPU}.names.buffers'); check(nb0 > 0 and nb1 == nb0, f"names' buffers: {nb0} held with the names worked out, {nb1} after they are made again for a new region size")
    # resize: a larger window makes the flat map's textures again, when the page is still, and the view fills again
    pg.mouse.move(5, 5); pg.wait_for_timeout(500)
    pg.set_viewport_size({'width': 1900, 'height': 1200}); pg.wait_for_timeout(3500)
    t2_ = pg.evaluate(TEX); z2 = pg.evaluate(FSIZES)
    check(t2_['tex'] == t1_['tex'] + z2['textures'] and t2_['texcopy'] == t1_['texcopy'], f"resize: 1900 x 1200 made the flat map's {z2['textures']} textures again and copied none: {t1_['tex']} -> {t2_['tex']} created, {t2_['texcopy'] - t1_['texcopy']} copied")
    check(abs(z2['gpuMB'] - z2['two']) < 1 and z2['gpuMB'] > z['gpuMB'] and str(round(z2['gpuMB'])) in z2['line'], f"resize: it holds {z2['gpuMB']:.1f} MiB (flatSizes for the larger window: {z2['two']:.1f}; before: {z['gpuMB']:.1f}): {z2['line']!r}")
    try: pg.wait_for_function(SHOWN + f" && Object.values({L}.sched.inflight).every((n) => n === 0)", timeout=180000); again = True
    except Exception: again = False
    share = bright(pg, (290, 0, 1500, 1200)); check(again and share > 0.8, f"resize: the view fills again ({pg.evaluate(V + '.viewTotal')} tiles in view; {100 * share:.0f}% of the map between the readout and the panel is lit)")
    pg.set_viewport_size({'width': 1200, 'height': 800}); pg.wait_for_timeout(3000)
    t3_ = pg.evaluate(TEX); check(t3_ == t2_, f"resize: back at 1200 x 800 nothing is made again: {t2_['tex']} -> {t3_['tex']} created")
    # switch in flight: the network is destroyed and rebuilt while tiles are on their way to the store
    if pg.evaluate(f'{L}.hasF16'):
        m0 = pg.evaluate(f'{V}.made'); pg.keyboard.press('t')
        try: pg.wait_for_function(f'{V}.left > 0', timeout=5000, polling=20); going = True
        except Exception: going = False
        pg.evaluate("(() => { const f = document.getElementById('gh16'); f.checked = !f.checked; f.dispatchEvent(new Event('change')); })()")  # the checkbox sits in a folded part of the panel
        try: pg.wait_for_function(f'{V}.left === 0 && {V}.made > {m0} && !document.getElementById("gh16").disabled', timeout=240000); done = True
        except Exception: done = False
        check(going and done, f"switch in flight: FP16 switched with tiles to go ({going}); the view then fills: {pg.evaluate(V + '.made') - m0} more made")
    else: note('switch in flight: no FP16 here, not checked')
    check(not errs, f'flat map: no errors: {errs[:3]}')
    # lost GPU: the frame loop stops drawing, and says so once, not every frame
    pg.evaluate(f'{L}.device.destroy()')
    try: pg.wait_for_function("!!document.getElementById('gpulost')", timeout=3000, polling=50); lost = True
    except Exception: lost = False
    n0 = len(msgs); pg.wait_for_timeout(2000)
    check(lost and len(msgs) - n0 < 6, f"lost GPU: the notice shows ({lost}), and {len(msgs) - n0} console messages came in the next 2 s: {msgs[n0:n0 + 3]}")
    check(not perrs, f'lost GPU: no page error: {perrs[:3]}')
    pg.close()

    # zoom 30: the look, then the minimap: its box, and the tiles made as thumbnails inside it
    pg, errs, perrs = page(URL + LOOKS[1][1]); looks(pg, LOOKS[1][0])
    pg.keyboard.press('m'); pg.wait_for_timeout(2500)
    flat = pg.evaluate("document.getElementById('mini').getContext('2d') === null")
    im, px = region(pg.locator('#mini').screenshot()); w, h = im.size; white = [(k % w, k // w) for k, (r, g, b_) in enumerate(px) if min(r, g, b_) > 160 and 10 <= k % w < w - 10 and 10 <= k // w < h - 10]
    inside, share = 0, 0.0
    if white:
        x0, x1, y0, y1 = min(x for x, _ in white), max(x for x, _ in white), min(y for _, y in white), max(y for _, y in white)
        inner = [px[y * w + x] for y in range(y0 + 3, y1 - 2) for x in range(x0 + 3, x1 - 2)]; inside = len(inner); share = sum(1 for q in inner if max(q) > 100) / max(1, inside)
    check(flat and len(white) > 50, f'minimap: #mini has no 2D context ({flat}), and its box is drawn: {len(white)} white pixels')
    check(inside > 30 and share > 0.3, f'minimap: inside the box, {100 * share:.0f}% of {inside} pixels are brighter than the class colours (the tiles made, as thumbnails)')
    check(not errs, f'minimap: no errors: {errs[:3]}')
    pg.close()

    # far out, at the corner of a square of small regions: the pyramid alone draws the view
    for name, q in LOOKS[2:]:
        pg, errs, perrs = page(URL + q); png = looks(pg, name)
        v = pg.evaluate(f"({{ pct: {V}.zoomPct, total: {V}.viewTotal, made: {V}.made, previews: {V}.previews, tiles: {V}.tiles }})")
        im, px = region(png, (300, 0, 600, 400)); share = sum(1 for r, g, b_ in px if r + g + b_ > 30) / len(px)  # in the square's quarter, clear of the readout
        check(v['pct'] < 16 and share > 0.5, f"far, {name}: at {v['pct']:.0f}% zoom, {v['total']} tiles in view ({v['made']} decoded, {v['previews']} latents): {100 * share:.0f}% of the square's part of #map is lit")
        check(not errs, f'far, {name}: no errors: {errs[:3]}')
        pg.close()

    # capped build: with room for one screenful only, the map keeps one; with none, the page says what it needs
    mid = (z['one'] + z['two']) / 2
    pg, errs, perrs = page(f'{URL}?flux=0&capmb={mid:.0f}')
    pg.wait_for_function(FILLED, timeout=180000); k = pg.evaluate(FSIZES)
    check(abs(k['gpuMB'] - k['one']) < 1 and k['caps'][0] == k['cap16one'], f"capped build: with capmb={mid:.0f} the map fills holding one screenful: {k['gpuMB']:.1f} MiB (flatSizes: {k['one']:.1f}; two: {k['two']:.1f})")
    check('one screenful' in k['line'] and 'GB' in k['line'], f"capped build: the GPU line says so: {k['line']!r}")
    # a larger window whose builds do not fit: the stores stay as they were, so the map keeps its tiles (a: once the
    # names are worked out, which makes their atlas and the outlines' depth buffer, since 080ff2d)
    named(pg); a = pg.evaluate(f"({{ epoch: {V}.epoch, tex: {CPU}.tex, tiles: {V}.tiles, gen: {L}.generated }})")
    pg.set_viewport_size({'width': 1900, 'height': 1200}); pg.wait_for_timeout(3000)
    try: pg.wait_for_function(FILLED, timeout=180000)
    except Exception: pass
    k2 = pg.evaluate(FSIZES); b = pg.evaluate(f"({{ epoch: {V}.epoch, tex: {CPU}.tex, tiles: {V}.tiles, gen: {L}.generated, total: {V}.viewTotal }})")
    check(k2['one'] > mid and abs(k2['gpuMB'] - k['gpuMB']) < 1 and b['tex'] == a['tex'], f"resize, nothing rebuilt: at 1900 x 1200 one screenful would be {k2['one']:.1f} MiB, over capmb={mid:.0f}: the stores are as they were ({k2['gpuMB']:.1f} MiB, {b['tex'] - a['tex']} textures made)")
    check(b['epoch'] == a['epoch'] and b['tiles'] >= a['tiles'], f"resize, nothing rebuilt: the map keeps its tiles: settings epoch {a['epoch']} -> {b['epoch']}, {a['tiles']} -> {b['tiles']} tiles held, {b['gen'] - a['gen']} generator passes for {b['total']} tiles in the larger view")
    check(not errs, f'capped build: no errors: {errs[:3]}')
    pg.close()
    pg, errs, perrs = page(f'{URL}?flux=0&capmb=10')
    try: pg.wait_for_function("document.getElementById('status').textContent.includes('GB')", timeout=180000)
    except Exception: pass
    said = pg.evaluate("document.getElementById('status').textContent")
    check('no memory' in said and 'GB' in said and not pg.evaluate('!!window.__tiles.flat'), f'capped build: with capmb=10 the page says what the map needs: {said!r}')
    check(not perrs and not errs, f'capped build: no page error: {(perrs + errs)[:3]}')
    pg.close()

# Conv on or off, by a real click on its button (OPENED: its part of the panel is opened first, before the screenshot
# to compare with, since the panel lies over the map). -> ms from the click to the second frame drawn after it.
OPENED = "(() => { const d = document.querySelector('.dtog[data-d=\"conv\"]').closest('details'); if (d) d.open = true; })()"
CONV = "(() => { const b = document.querySelector('.dtog[data-d=\"conv\"]'); window.__t8 = null; b.addEventListener('click', () => { const t0 = performance.now(); requestAnimationFrame(() => requestAnimationFrame(() => { window.__t8 = performance.now() - t0; })); }, { once: true }); })()"
def shot(pg, sel):  # the view left of the panel (which a click on its button scrolls, and it lies over the view), as a PNG
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(pg.locator(sel).screenshot())).convert('RGB'); out = io.BytesIO(); im.crop((0, 0, 850, im.size[1])).save(out, 'PNG')
    return out.getvalue()
def conv(pg):
    pg.evaluate(CONV); pg.click('.dtog[data-d="conv"]'); pg.wait_for_function('window.__t8 !== null', timeout=5000)
    return pg.evaluate('window.__t8')
LATENTS = f'{V} && {V}.viewTotal > 20 && {V}.left === 0 && {V}.previews > 20'

def t8(page):
    # switch at once, flat: latents alone, close in; the other colouring is drawn from the tiles held, none made again
    for name, q, within in (('flat', '?n=7&dec=none&zoom=30&flux=0', 200), ('far', LOOKS[3][1], 1000)):
        pg, errs, perrs = page(URL + q)
        pg.wait_for_function(LATENTS + f" && Object.values({L}.sched.inflight).every((n) => n === 0)", timeout=600000); pg.evaluate(OPENED); pg.mouse.move(5, 5); pg.wait_for_timeout(1500)
        if not pg.evaluate(f"'gen' in {V}"):
            check(False, f'switch at once, {name}: window.__v2.gen is undefined'); pg.close(); return
        a = pg.evaluate(f"({{ gen: {L}.generated, previews: {V}.previews, zoom: {V}.zoomPct }})"); png0 = shot(pg, '#map')
        ms = conv(pg)
        if name == 'far': pg.wait_for_timeout(700)  # far out the pyramid's squares are drawn again, 4,096 a frame
        png1 = shot(pg, '#map'); pg.wait_for_timeout(1000)
        b = pg.evaluate(f"({{ gen: {L}.generated, previews: {V}.previews }})"); d1, _ = differ(png0, png1)
        check(d1 > 5 and (name == 'far' or ms < within), f"switch{' at once' if name == 'flat' else ''}, {name}: at {a['zoom']:.0f}% zoom the map shows the other colouring {'within 1 s' if name == 'far' else f'two frames ({ms:.0f} ms) after the click'}: mean difference {d1:.1f} of 255")
        check(b == {'gen': a['gen'], 'previews': a['previews']}, f"switch, {name}: a second later no tile was made again: {b['gen'] - a['gen']} generator passes, {b['previews'] - a['previews']} previews")
        conv(pg); pg.wait_for_timeout(1200); d2, _ = differ(png0, shot(pg, '#map')); c = pg.evaluate(f'{L}.generated')
        check(d2 < 1 and c == a['gen'], f"switch, {name}: switched back, the map is as it was: mean difference {d2:.2f}; {c - a['gen']} generator passes")
        check(not errs, f'switch, {name}: no errors: {errs[:3]}')
        pg.close()
    # switch, globe
    pg, errs, perrs = page(URL + '?layout=globe&dec=none&flux=0&zoom=40')
    pg.wait_for_function(f'{GLOBE} && {GLOBE}.on && {V}.layout === "globe" && {V}.left === 0 && {GLOBE}.previews > 20 && Object.values({L}.sched.inflight).every((n) => n === 0)', timeout=240000); pg.evaluate(OPENED); pg.mouse.move(5, 5); pg.wait_for_timeout(1500)
    a = pg.evaluate(f"({{ gen: {L}.generated, previews: {GLOBE}.previews, inView: {GLOBE}.inView }})"); png0 = shot(pg, '#globe')
    ms = conv(pg); png1 = shot(pg, '#globe'); pg.wait_for_timeout(1000)
    b = pg.evaluate(f"({{ gen: {L}.generated, previews: {GLOBE}.previews }})"); d1, _ = differ(png0, png1)
    check(d1 > 5, f"switch, globe: {a['inView']} cells in view show the other colouring two frames ({ms:.0f} ms) after the click: mean difference {d1:.1f} of 255")
    check(b == {'gen': a['gen'], 'previews': a['previews']}, f"switch, globe: a second later no cell was made again: {b['gen'] - a['gen']} generator passes, {b['previews'] - a['previews']} previews")
    conv(pg); pg.wait_for_timeout(1200); d2, _ = differ(png0, shot(pg, '#globe'))
    check(d2 < 1 and pg.evaluate(f'{L}.generated') == a['gen'], f"switch, globe: switched back, the globe is as it was: mean difference {d2:.2f}")
    check(not errs, f'switch, globe: no errors: {errs[:3]}')
    pg.close()

    # one scope: the readout's Generated counts the generator passes for this view's own tiles: not a path's frames
    pg, errs, perrs = page(URL + '?flux=0')
    pg.wait_for_function(FILLED + ' && window.__path', timeout=180000)
    pg.click('#ngon')
    try: pg.wait_for_function('window.__noise && __noise.shown && __noise.tiles >= 100', timeout=120000)
    except Exception: pass
    box = pg.locator('#map').bounding_box(); cx, cy = box['x'] + 430, box['y'] + 420
    pg.keyboard.press('d'); pg.mouse.move(cx - 150, cy - 40); pg.mouse.down(); pg.mouse.move(cx + 150, cy + 60, steps=16); pg.mouse.up(); pg.keyboard.press('d')
    pg.wait_for_function('window.__path.n > 20 && document.getElementById("pathwin").offsetWidth > 0', timeout=10000)
    pg.wait_for_function(f"{V}.left === 0 && __noise.tiles >= 162 && ['map', 'noise globe'].every((s) => !({L}.sched.inflight[s] > 0))", timeout=120000); pg.wait_for_timeout(1500)
    SCOPE = f"(() => {{ const r = {ROWS}.find((c) => c[0] === 'Generated'); return {{ row: r ? +r[1].replace(/,/g, '') : null, gen: {V}.gen, lab: {L}.generated, noise: __noise.tiles, made: {V}.made, previews: {V}.previews }}; }})()"
    a = pg.evaluate(SCOPE); pg.wait_for_timeout(2000); b = pg.evaluate(SCOPE)
    check(a['row'] == a['gen'] and b['row'] == b['gen'] and a['gen'] > 20, f"one scope: the Generated row is the view's own count: {a['row']} shown, __v2.gen {a['gen']} (the lab has run {a['lab']} passes, with the noise globe's {a['noise']} tiles and the path's frames)")
    check(b['gen'] == a['gen'] and b['lab'] > a['lab'], f"one scope: over 2 s of a path playing the lab ran {b['lab'] - a['lab']} generator passes and Generated rose by {b['gen'] - a['gen']}")
    check(not errs, f'one scope: no errors: {errs[:3]}')
    pg.close()

    # acceptance: one session over every view; nothing but fences is read, no image object is made, no texture is
    # copied, and textures are created only when a view is built
    pg, errs, perrs = page(URL)
    pg.wait_for_function(FILLED + ' && window.__path', timeout=180000); named(pg); pg.wait_for_timeout(1000)  # page load: with the names' textures (080ff2d)
    box = pg.locator('#map').bounding_box(); cx, cy = box['x'] + 430, box['y'] + 420; pg.mouse.move(cx, cy)
    tex = [('page load', pg.evaluate(TEX))]
    for _ in range(4):  # close in, where tiles are refined: where 256 px is drawn, past 128 device px a tile (the
        # starting zoom draws from 128 px)
        if pg.evaluate(f'{V}.tier') == 3: break
        pg.keyboard.press('+'); pg.wait_for_timeout(1300)
    try: pg.wait_for_function(f'{FLUXN} >= 1', timeout=300000, polling=50); n0 = pg.evaluate(FLUXN)
    except Exception: n0 = None
    check(n0 is not None, f"acceptance: close in and left alone, refining starts ({pg.evaluate(V + '.full')})")
    m0 = pg.evaluate(f'{CPU}.maps.length'); early = pg.evaluate(f'{CPU}.maps.filter((n) => n > 48)')  # until here: the decoder's own timing of its bands, as it is built
    if n0 is not None:
        try: pg.wait_for_function(f'{FLUXN} >= {n0 + 3}', timeout=240000, polling=50)
        except Exception: pass
        check(pg.evaluate(FLUXN) >= n0 + 3, f'acceptance: {pg.evaluate(FLUXN) - n0} more tiles refined')
    for _ in range(7): pg.keyboard.press('-'); pg.wait_for_timeout(500)  # far out
    pg.wait_for_timeout(3000); far = pg.evaluate(f'{V}.zoomPct'); pg.click('#zpct'); pg.wait_for_function(FILLED, timeout=240000)
    pg.keyboard.press('d'); pg.mouse.move(cx - 150, cy - 40); pg.mouse.down(); pg.mouse.move(cx + 150, cy + 60, steps=16); pg.mouse.up(); pg.keyboard.press('d')
    pg.wait_for_function('window.__path.n > 20', timeout=10000); pg.wait_for_timeout(2000); tex.append(('refines, a far zoom, a path playing', pg.evaluate(TEX)))
    pg.click('#ngon')
    try: pg.wait_for_function('window.__noise && __noise.shown && __noise.tiles >= 100', timeout=120000)
    except Exception: pass
    tex.append(('the noise globe, first shown', pg.evaluate(TEX)))
    pg.click('.lbtn[data-l="globe"]'); pg.wait_for_function(at_level(7), timeout=240000); tex.append(('the globe, level 7', pg.evaluate(TEX)))
    pg.evaluate(SETL, 6); pg.wait_for_function(at_level(6), timeout=240000); tex.append(('level 6', pg.evaluate(TEX)))
    pg.evaluate(SETL, 7); pg.wait_for_function(at_level(7), timeout=240000); pg.wait_for_timeout(1000); tex.append(('back at level 7', pg.evaluate(TEX)))
    c = pg.evaluate(f"({{ big: {CPU}.maps.slice({m0}).filter((n) => n > 48), n: {CPU}.maps.length - {m0}, bitmaps: {CPU}.bitmaps, ext: {CPU}.ext, names: {CPU}.names, imgdata: {CPU}.imgdata, texcopy: {CPU}.texcopy, noise: __noise.tiles, level: {GLOBE}.level }})")
    check(not c['big'] and c['n'] > 200, f"acceptance: after the FLUX.2 decoder was built, {c['n']} reads (refines, a far zoom to {far:.0f}%, a path, the noise globe's {c['noise']} tiles, the globe at levels 7 and 6), none over 48 bytes: {c['big'][:5]}")
    note(f"acceptance: reads over 48 bytes before that (the decoder timing its bands as it is built): {len(early)}, the largest {max(early) if early else 0} bytes")
    # 2D pixel reads: only the names' atlases' (their text is drawn on a 2D canvas, its coverage read back with
    # getImageData), and no copies of an image to a texture, nor anything else
    q = c['names']
    check([c['bitmaps'], c['ext'], c['imgdata'] - q['imgdata'], c['texcopy']] == [0, 0, 0, 0] and q['layers'] > 0 and q['imgdata'] >= q['layers'], f"acceptance: in the whole session {c['bitmaps']} bitmaps, {c['ext']} copies of an image to a texture, {c['imgdata']} image-data objects or 2D pixel reads and writes ({q['imgdata']} the names' atlases', for the {q['layers']} layers of the {q['tex']} made), {c['texcopy']} texture copies")
    made = [tex[k][1]['tex'] - tex[k - 1][1]['tex'] for k in range(1, len(tex))]
    # level 7: its 5 textures, the globe's names' atlas and its group names' atlas, made when the globe first shows
    check(made == [0, 2, 7, 5, 0], f"acceptance: textures are created only at a build: {tex[0][1]['tex']} at page load; then " + '; '.join(f'{tex[k][0]}: {made[k - 1]}' for k in range(1, len(tex))))
    check(not errs, f'acceptance: no errors: {errs[:3]}')
    pg.close()

def t9(page):
    # a larger window whose build does not fit: the globe tries once for that size, not again on every still frame
    # (no capmb makes every try fail, since the size it has always fits, so the lab's fit is made to find no room). Built
    # in 800 x 600: in 1200 x 800 its 64 px tier is at its ceiling (t2); 800 x 600 is under every ceiling
    pg, errs, perrs = page(URL + '?layout=globe&flux=0', lambda p: p.set_viewport_size({'width': 800, 'height': 600}))
    pg.wait_for_function(f'{GLOBE} && {GLOBE}.on && {GLOBE}.made > 20', timeout=180000)
    pg.mouse.move(5, 5)
    pg.evaluate(f"(() => {{ window.__fits = 0; const C = {L}.caps; C.fit = async () => {{ window.__fits++; return null; }}; }})()")
    pg.set_viewport_size({'width': 1500, 'height': 1000}); pg.wait_for_timeout(4000)
    n = pg.evaluate('window.__fits')
    check(n == 1, f'failed grow: a larger window whose build finds no room is tried {n} time(s) in 4 s (once for its size)')
    check(not errs, f'failed grow: no errors: {errs[:3]}')
    pg.close()

def t10(page):
    # the flat renderer uploads the squares that changed since the frame before, and none when the view is still
    pg, errs, perrs = page(URL + '?flux=0')
    pg.wait_for_function(FILLED, timeout=180000); pg.mouse.move(5, 5); pg.wait_for_timeout(2000)
    WB = "(() => { window.__wb = []; const f = GPUQueue.prototype.writeBuffer; GPUQueue.prototype.writeBuffer = function (b, o, d, d0, n) { window.__wb.push(n !== undefined ? n * (d.BYTES_PER_ELEMENT || 1) : d.byteLength); return f.apply(this, arguments); }; })()"
    pg.evaluate(WB); pg.wait_for_timeout(2000)
    still = pg.evaluate("({ big: __wb.filter((n) => n >= 48 * 8).length, calls: __wb.length })")
    check(still['calls'] > 0 and still['big'] == 0, f"instances: a still view uploads no squares over 2 s ({still['big']} uploads of 8 squares or more, of {still['calls']} buffer writes)")
    box = pg.locator('#map').bounding_box(); x, y = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
    pg.evaluate('window.__wb.length = 0'); pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 200, y + 50, steps=10); pg.mouse.up(); pg.wait_for_timeout(300)
    moved = pg.evaluate("__wb.filter((n) => n >= 48 * 8).length")
    check(moved > 0, f'instances: a drag uploads the squares that moved ({moved} uploads)')
    check(not errs, f'instances: no errors: {errs[:3]}')
    pg.close()

def t11(page):
    # the noise globe's latents are kept apart from the map's: with every latent in view made first (lead=inf) on a view
    # of ~940 tiles, its 162 tiles once pushed ~230 of the map's out of the lab's 1,024 before their decodes
    pg, errs, perrs = page(URL + '?flux=0&zoom=32&lead=inf')  # 1200 x 800 at 32 px a tile; the noise globe shows by default
    pg.wait_for_function(f'{FILLED} && window.__noise && __noise.tiles > 0', timeout=240000); pg.wait_for_timeout(3000)
    k = pg.evaluate(f"({{ made: {V}.made, latents: {V}.previews, gen: {V}.gen, noise: __noise.tiles, ids: {L}.keptIds.map(String) }})")
    ng = sum(1 for i in k['ids'] if i.startswith('ng'))
    check(k['gen'] == k['latents'] and k['noise'] > 0, f"t11 kept latents: with the noise globe showing ({k['noise']} tiles), {k['made']} decodes ran the generator {k['gen'] - k['latents']} times (their latents were kept)")
    check(0 < ng <= 162 and len(k['ids']) - ng <= 1024, f"t11 kept latents: the noise globe keeps {ng} (at most 162), the map {len(k['ids']) - ng} (at most 1,024)")
    check(not errs, f't11 kept latents: no errors: {errs[:3]}')
    pg.close()

# Each animation frame: which tiles are made (commits to the 16 px size, and to r16 for latent previews: a decode is the
# difference), and of the tiles on screen (the stores' onScreen) once shown (a size drawn at this zoom holds them), which
# show nothing, with the tile's make count at that moment. And the 32 px store, which tier 0 draws from: a tile that held
# a slot there while on screen and has lost it while still on screen (counted again only once it has left the screen and
# come back).
WATCH = r"""(() => {
  const S = window.__tiles.flat, T = (n) => S.tier(n), made = new Map(), prev = new Map(), shown = new Set(), out = new Set(), black = [];
  const wrap = (t, m) => { const c = t.commit; t.commit = function (k, s, g) { const r = c.call(this, k, s, g); if (r) m.set(k, (m.get(k) || 0) + 1); return r; }; };
  for (const k of T('16').keys()) { made.set(k, 2); prev.set(k, 1); }  // the view filled before the watch: a latent and a decode each
  wrap(T('16'), made); wrap(T('r16'), prev);
  const T32 = T('32'), held32 = new Set(); let lost32 = 0;
  const has = (k) => T('32').has(k) || T('16').has(k) || T('64').has(k) || T('128').has(k) || T('256').has(k);  // what tier 0 draws from (tileChoice: any larger size when nothing smaller is held)
  window.__watch = { stop: false, result: () => {
    const lost = black.filter(([k, m]) => made.get(k) <= m), dec = [...made].map(([k, n]) => n - (prev.get(k) || 0));
    return { tiles: made.size, shown: shown.size, black: black.length, lost: lost.length, most: Math.max(0, ...dec), over2: dec.filter((n) => n > 2).length, lost32 };
  } };
  (function tick() {
    const on = S.onScreen;
    if (on) {
      for (const k of made.keys()) {
        if (!on(k)) continue;
        if (has(k)) { shown.add(k); out.delete(k); } else if (shown.has(k) && !out.has(k)) { out.add(k); black.push([k, made.get(k)]); }
      }
      for (const k of held32) if (!on(k)) held32.delete(k); else if (!T32.has(k)) { lost32++; held32.delete(k); }
      for (const k of T32.keys()) if (on(k)) held32.add(k);
    }
    if (!window.__watch.stop) requestAnimationFrame(tick);
  })();
})()"""

def t12(page):
    # eviction: a pan of 40 s at 25 px a tile (about 240 tiles each way, five screens) through stores of two screens: no
    # tile in view goes black unless it is made again, and none is decoded more than twice (once each way)
    pg, errs, perrs = page(URL + '?flux=0&nf=0&mini=0&layout=endless&zoom=25')
    pg.wait_for_function(FILLED, timeout=180000); pg.evaluate(WATCH)
    box = pg.locator('#map').bounding_box(); pg.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    for key in ('ArrowRight', 'ArrowLeft'): pg.keyboard.down(key); pg.wait_for_timeout(20000); pg.keyboard.up(key)
    pg.wait_for_timeout(1000); r = pg.evaluate('window.__watch.stop = true, window.__watch.result()')
    check(r['shown'] > 2000 and r['lost'] == 0, f"eviction: of {r['shown']} tiles shown ({r['tiles']} made), {r['black']} went black in view, {r['lost']} of them not made again")
    check(r['over2'] == 0, f"eviction: no tile decoded more than twice ({r['over2']} were; most {r['most']})")
    check(not errs, f'eviction: no errors: {errs[:3]}')
    pg.close()
    # Under pressure: a ring passes over a tile only after a store's worth of other tiles is made, and a straight pan makes
    # about one screenful while a tile crosses the screen, so the stores (two screenfuls, rounded up) are never pressed by
    # it. Here the stores hold one screenful (capmb=280: two do not fit; in a 1000 x 700 window the 32 px store, sized
    # for 16 px a tile, holds 2,809 tiles for a view of about 2,440 at 17 px), and the view moves diagonally
    # (up and left, as fast as the fill keeps up with: about 5.7 new tiles a px on each axis, at the fill's rate measured
    # on the first view, up to 37 px/s), during which a tile that enters at a corner sees about twice a screenful made
    # before it leaves. With onScreen ignored, about 1,800 tiles lost their 32 px slot on screen (at 25 px a tile in a
    # 1200 x 800 window, with the earlier store sizes); the stores must keep every one.
    pg, errs, perrs = page(URL + '?flux=0&nf=0&mini=0&layout=endless&zoom=17&capmb=280', lambda p: p.set_viewport_size({'width': 1000, 'height': 700}))
    pg.wait_for_function(f'{V} && {V}.made > 0', timeout=180000, polling=50); t0, m0 = time.time(), pg.evaluate(f'{V}.made')
    pg.wait_for_function(FILLED, timeout=180000, polling=50); rate = (pg.evaluate(f'{V}.made') - m0) / (time.time() - t0)
    v = max(10, min(37, rate / 4.4)); steps = round(600 / (v / 10))
    z = pg.evaluate("({ cap: __tiles.flat.tier('32').cap, view: __v2.viewTotal, tier: __v2.tier })")
    check(z['tier'] == 0 and z['view'] < z['cap'] < 2 * z['view'], f"under pressure: one screenful: the 32 px store holds {z['cap']} tiles for a view of {z['view']} (tier {z['tier']})")
    pg.evaluate(WATCH); box = pg.locator('#map').bounding_box()
    for _ in range(3):  # the pointer down and right, 600 px on each axis a drag, so the view goes up and left
        x, y = box['x'] + 200, box['y'] + 150; pg.mouse.move(x, y); pg.mouse.down()
        for _ in range(steps): x += v / 10; y += v / 10; pg.mouse.move(x, y); pg.wait_for_timeout(100)
        pg.mouse.up()
    pg.wait_for_timeout(1000); r = pg.evaluate('window.__watch.stop = true, window.__watch.result()')
    check(r['shown'] > 2 * z['cap'] and r['black'] == 0 and r['lost32'] == 0, f"under pressure: at {v:.0f} px/s (the fill: {rate:.0f} tiles/s), of {r['shown']} tiles shown, {r['lost32']} lost their 32 px slot while on screen, {r['black']} went black")
    check(not errs, f'under pressure: no errors: {errs[:3]}')
    pg.close()

def t13(page):
    # keepFull far out: with FLUX.2 as the decoder, a small window's far view (the pyramid) is filled; its tiles then
    # lose every slot (dropped from every size, as eviction would: their records go, their blocks stay held); switching
    # the decoder to TAEF2 does not alter FLUX.2's images, so those tiles are not made again
    pg = c.new_page(); errs = []
    pg.on('console', lambda m: errs.append(m.text) if (m.type == 'error' and 'favicon' not in m.text) or (m.type == 'warning' and 'WebGPU error' in m.text) else None)
    pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.set_viewport_size({'width': 200, 'height': 160}); pg.goto(URL + '?nf=0&mini=0&flux=0&dec=flux2&layout=endless&zoom=15', wait_until='load')
    pg.wait_for_function(FILLED, timeout=300000, polling=100); pg.wait_for_timeout(500)
    z = pg.evaluate(f"({{ drawn: {V}.drawn, view: {V}.viewTotal, dec: __lab.options.decoder }})")
    n = pg.evaluate("(() => { let n = 0; for (const T of __tiles.flat.tiers) for (const k of [...T.keys()]) n += T.drop(k); return n; })()")
    m0, g0 = pg.evaluate(f'{V}.made'), pg.evaluate(f'{V}.gen')
    pg.evaluate("document.querySelector('.dtog[data-d=\"taef2\"]').click()")
    pg.wait_for_function("__lab.options.decoder === 'taef2'", timeout=60000); pg.wait_for_timeout(5000)
    r = pg.evaluate(f"({{ left: {V}.left, made: {V}.made, gen: {V}.gen }})")
    check(z['drawn'] == 'pyramid' and z['dec'] == 'flux2' and n > 0, f"keepFull far out: a far view ({z['drawn']}, {z['view']} tiles) filled with {z['dec']}; {n} slots dropped")
    check(r['left'] == 0 and r['made'] == m0 and r['gen'] == g0, f"keepFull far out: after switching to TAEF2, none of its FLUX.2 tiles is made again ({r['left']} left, made {m0} -> {r['made']}, generator passes {g0} -> {r['gen']})")
    check(not errs, f'keepFull far out: no errors: {errs[:3]}')
    pg.close()

def t14(page):
    # far out with Conv off: the view holds more tiles than r16 has slots, so r16 evicts raw previews as the view fills;
    # the far view (the pyramid) still shows them, so the fill finishes with each tile previewed about once, and with
    # TAEF2 on the decodes then follow. At the corner of a square of small regions: about 12,000 tiles, 1.6 times r16's
    # slots at 1200 x 800, previewed in about two minutes
    q = URL + '?layout=all&zoom=4&region=4&x=9999&y=9999&raw=1&flux=0&n=1&mini=0'
    pg, errs, perrs = page(q + '&dec=none')
    try: pg.wait_for_function(f'{V} && {V}.viewTotal > 20 && {V}.left === 0', timeout=300000, polling=200); done = True
    except Exception: done = False
    R = f"({{ left: {V}.left, total: {V}.viewTotal, previews: {V}.previews, made: {V}.made, drawn: {V}.drawn, cap: __tiles.flat.tier('r16').cap }})"
    r = pg.evaluate(R); pg.wait_for_timeout(3000); p2 = pg.evaluate(f'{V}.previews')
    check(done and r['drawn'] == 'pyramid' and r['total'] > r['cap'] and r['previews'] <= 1.1 * r['total'] and p2 == r['previews'], f"far, Conv off: all {r['total']} tiles in view previewed ({r['left']} left; r16 holds {r['cap']}) with {r['previews']} previews, {p2} 3 s later")
    check(not errs, f'far, Conv off: no errors: {errs[:3]}')
    pg.close()
    pg, errs, perrs = page(q)
    try: pg.wait_for_function(f'{V} && {V}.made > 200', timeout=300000, polling=200); dec = True
    except Exception: dec = False
    r = pg.evaluate(R)
    check(dec, f"far, Conv off, TAEF2 on: the decodes follow the previews: {r['made']} decoded, {r['previews']} previews, {r['left']} of {r['total']} left")
    check(not errs, f'far, Conv off, TAEF2 on: no errors: {errs[:3]}')
    pg.close()

SECTIONS = {'t1': t1, 't2': t2, 't3': t3, 't4': t4, 't5': t5, 't6': t6, 't7': t7, 't8': t8, 't9': t9, 't10': t10, 't11': t11, 't12': t12, 't13': t13, 't14': t14}

with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=not __import__('os').environ.get('HEADED'), args=['--enable-unsafe-webgpu'])
    c = b.new_context(service_workers='block', viewport={'width': 1200, 'height': 800}); c.add_init_script(COUNT)
    def page(url, before=None):  # -> the page, its errors (console errors, WebGPU error warnings, page errors), its page errors alone; before(pg): before it loads
        pg = c.new_page(); errs, perrs = [], []
        if before: before(pg)
        pg.on('console', lambda m: errs.append(m.text) if (m.type == 'error' and 'favicon' not in m.text) or (m.type == 'warning' and 'WebGPU error' in m.text) else None)
        pg.on('pageerror', lambda e: (errs.append(str(e)), perrs.append(str(e))))
        pg.goto(url, wait_until='load')
        return pg, errs, perrs
    try:
        if GOLDEN: golden(page, GOLDEN)
        else:
            for name, section in SECTIONS.items():
                if ONLY in (None, name): section(page)
    finally:
        c.close(); b.close()
if GOLDEN: sys.exit(0)
print('all passed' if not check.failed else f'{check.failed} failed'); sys.exit(1 if check.failed else 0)
