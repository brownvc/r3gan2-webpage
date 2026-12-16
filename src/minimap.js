// The flat maps' minimap (map.html: the #mini canvas): the class regions as muted colours, the tiles made as thumbnails
// over them, the view as a box. Flat only: map.html hides the canvas on the globe (the noise globe takes its place) and
// when its button or M turns it off, and nothing is drawn while it is hidden.
// It reads only the class field (arithmetic, no generation) and the far-zoom pyramid, so it makes no tile. All classes:
// the whole square. Endless: six regions or five views, whichever is wider, centred on the view.
// Drawn by WebGPU in one pass on #mini: the class colours (a small texture, filled from the lattice below, at most MG
// cells across), the pyramid's pages over them (tiles.js: flat), then the view's box and the rectangle being dragged,
// as outlines 1.5 px wide (the dragged one dashed: 4 on, 3 off).
// Drag: a rectangle of the map area's shape, which becomes the view on release (the zoom glides there). Click: go to
// that point at this zoom. Both are measured on the minimap as it was when the press began.
// Exports: createMinimap({ ... }) -> minimap; frameOf, classRGB, dragBox, dragGoal (pure, tests/minimap_test.mjs)
//   canvas: #mini; dev, format: the GPU device and the canvas format; pages: a tiles.js flat drawer for the pyramid's
//   pages, of that format (map.html makes it: the stores are its own)
//   view: the flat view { x, y, s } (tiles, CSS px per tile), written here by a click; MAX_S: the largest zoom
//   squareSide(): the side in tiles of All classes' square, or null on Endless; region(): a region's side in tiles
//   cssW(), cssH(), minS(): the map area's CSS size and the smallest flat zoom
//   lost(): the GPU device is lost; epoch(): the settings' count (a new one: the class colours are worked out again)
//   bgUntil(): when this frame's share for work done in slices ends (performance.now's clock)
//   tileIn(i, j), classWeights(i, j) -> { cs, ws }: the tile is in the world; its classes and their weights
//   drawPyr(F, s, ox, oy, i0, i1, j0, j1): map.html's, puts the pyramid's pages for those tiles into the drawer F
//   glide(zg): drop the view's fling and set its zoom goal ({ s, mx, my }, or null for none)
//   minimap.draw()       draw it now (map.html: every 250 ms, every frame while the colours are being worked out, and
//                        when the view jumps); the listeners here draw after a drag's every move
//   minimap.building     read only: the class colours are being worked out (a slice each draw, until bgUntil())
// Nothing is touched at import.
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const MG = 97;

// The frame the minimap shows: [centre x, centre y, tiles across, cells across]. All classes (side: its square's, in
// tiles): the whole square and a margin. Endless (side null): six regions (LC tiles each) or five views, whichever is
// wider, centred on the view.
export const frameOf = (side, LC, view, cssW, cssH) =>
  side !== null
    ? [side / 2, side / 2, side * 1.04, 96]
    : [view.x, view.y, Math.max(6 * LC, (5 * Math.max(cssW, cssH)) / view.s), 50];

const rgbs = new Map(); // a muted colour per class: hsl(golden-angle hue, 30%, 24%) as RGB, for blending
export function classRGB(c) {
  let v = rgbs.get(c);
  if (!v) {
    const h = (c * 137.508) % 360,
      s = 0.3,
      l = 0.24,
      k0 = s * Math.min(l, 1 - l);
    const f = (n) => {
      const k = (n + h / 30) % 12;
      return 255 * (l - k0 * Math.max(-1, Math.min(k - 3, 9 - k, 1)));
    };
    v = [f(0), f(8), f(4)];
    rgbs.set(c, v);
  }
  return v;
}

// A press D ({ u0, v0, r }: where it began, and its rectangle once it is a drag; fractions of the minimap) now at
// (u, v), the minimap px CSS px across, the map area's width over its height A: the rectangle [u, v, w, h] dragged, of
// the map area's shape, or null while it is still a click (under 4 px from the press, and no rectangle yet).
export function dragBox(D, u, v, px, A) {
  const du = u - D.u0,
    dv = v - D.v0;
  if (!D.r && Math.hypot(du, dv) * px < 4) return null;
  const w = Math.max(Math.abs(du), Math.abs(dv) * A, 1e-3),
    h = w / A;
  return [du < 0 ? D.u0 - w : D.u0, dv < 0 ? D.v0 - h : D.v0, w, h];
}

// A press released (D.f: the frame when it began): where the view goes, { x, y, zg }. A click: that point at this zoom
// (zg null: the view jumps there). A drag: its rectangle becomes the view, by a zoom glide zg = { s, mx, my }, which
// keeps one screen point still: the one that takes this view to that one (it may be off screen).
export function dragGoal(D, view, cssW, cssH, minS, MAX_S) {
  const [cx, cy, span] = D.f,
    r = D.r ?? [D.u0, D.v0, 0, 0];
  const x = cx + (r[0] + r[2] / 2 - 0.5) * span,
    y = cy + (r[1] + r[3] / 2 - 0.5) * span;
  const s = D.r ? clamp(cssW / (r[2] * span), minS, MAX_S) : view.s,
    q = 1 / view.s - 1 / s;
  return Math.abs(s / view.s - 1) < 1e-3
    ? { x, y, zg: null }
    : { x, y, zg: { s, mx: cssW / 2 + (x - view.x) / q, my: cssH / 2 + (y - view.y) / q } };
}

export function createMinimap({
  canvas,
  dev,
  format,
  pages,
  view,
  MAX_S,
  squareSide,
  region,
  cssW,
  cssH,
  minS,
  lost,
  epoch,
  bgUntil,
  tileIn,
  classWeights,
  drawPyr,
  glide,
}) {
  const mgpu = (() => {
    const mctx = canvas.getContext('webgpu');
    mctx.configure({ device: dev, format, alphaMode: 'opaque' });
    const grid = dev.createTexture({
      size: [MG, MG],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const module = dev.createShaderModule({
      code: `
// bg: where the lattice lies on the canvas (x, y and size in px) and its cells across (0: none yet); box, drag: the two
// rectangles in px (x0, y0, x1, y1; drag is empty when its x1 is not past its x0); px: device px per CSS px
struct U { bg: vec4f, box: vec4f, drag: vec4f, px: vec4f };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var grid: texture_2d<f32>;
struct V { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) k: u32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
  return V(vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0), k);
}
// how much of the pixel at p a rectangle's outline covers, w px wide; dash > 0: dashed, 4 px on and 3 off (times dash),
// measured from its top left corner clockwise
fn outline(p: vec2f, r: vec4f, w: f32, dash: f32) -> f32 {
  let c = 0.5 * (r.xy + r.zw); let size = r.zw - r.xy; let q = abs(p - c) - 0.5 * size;
  var a = clamp(0.5 * w + 0.5 - abs(max(q.x, q.y)), 0.0, 1.0);
  if (dash > 0.0) {
    var t = 0.0;
    if (q.y >= q.x) { t = select(size.x + size.y + r.z - p.x, p.x - r.x, p.y < c.y); }  // along the top, or back along the bottom
    else { t = select(2.0 * size.x + size.y + r.w - p.y, size.x + p.y - r.y, p.x > c.x); }  // down the right, or up the left
    a *= step(fract(t / (7.0 * dash)), 4.0 / 7.0);
  }
  return a;
}
// instance 0: the class colours, one cell of the lattice a texel; instance 1: the outlines, in white
@fragment fn fs(v: V) -> @location(0) vec4f {
  if (v.k == 0u) {
    let g = (v.pos.xy - u.bg.xy) / max(u.bg.z, 1e-6);
    if (u.bg.w == 0.0 || g.x < 0.0 || g.y < 0.0 || g.x >= 1.0 || g.y >= 1.0) { return vec4f(0.0); }
    return textureLoad(grid, vec2i(g * u.bg.w), 0);
  }
  var a = outline(v.pos.xy, u.box, 1.5 * u.px.x, 0.0);
  if (u.drag.z > u.drag.x) { a = max(a, outline(v.pos.xy, u.drag, 1.5 * u.px.x, u.px.x)); }
  return vec4f(a);
}`,
    });
    const blend = {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    };
    const pipe = dev.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend }] },
    });
    const parBuf = dev.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const bind = dev.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: parBuf } },
        { binding: 1, resource: grid.createView() },
      ],
    });
    return {
      ctx: mctx,
      grid,
      pipe,
      bind,
      parBuf,
      par: new Float32Array(16),
      pages,
    };
  })();
  const frame = () => frameOf(squareSide(), region(), view, cssW(), cssH());
  // Two layers. Behind: each cell's class blend as a muted colour, on a lattice fixed in the world, computed only when
  // the settings change (epoch) or the frame moves by a cell (Endless), as it costs a class blend per cell: far too
  // much to redo at every redraw. In front: the tiles made, from the far-zoom pyramid (a few pages, not one square per
  // cell).
  let miniBg = { key: '' },
    miniJob = { key: '' };
  function draw() {
    if (canvas.hidden || lost()) return;
    const md = devicePixelRatio || 1,
      px = Math.round(canvas.clientWidth * md);
    if (!px) return;
    if (canvas.width !== px) canvas.width = canvas.height = px;
    // Endless: the lattice's cell is a power of two, so it changes only once per octave of zoom (not on every zoom
    // step), and a frame that moved keeps the cells it has (shifted): a pan computes only the new rows and columns.
    const all = squareSide() !== null,
      [cx, cy, span, MN] = frame(),
      k = px / span,
      x0 = cx - span / 2,
      y0 = cy - span / 2;
    const cell = all ? span / MN : 2 ** Math.ceil(Math.log2(span / MN));
    // Endless: the region built is snapped to blocks of 8 cells with a margin, so the small shifts and size changes of a
    // zoom (the frame follows the view) keep the same region instead of restarting the build at every step.
    let ga, gb, n;
    if (all) {
      ga = Math.floor(x0 / cell);
      gb = Math.floor(y0 / cell);
      n = MN + 1;
    } else {
      const BK = 8,
        a0 = Math.floor(x0 / cell) - 2,
        b0 = Math.floor(y0 / cell) - 2,
        w = Math.ceil(span / cell) + 4;
      ga = Math.floor(a0 / BK) * BK;
      gb = Math.floor(b0 / BK) * BK;
      n = Math.ceil(Math.max(a0 + w - ga, b0 + w - gb) / BK) * BK;
    }
    const key = `${epoch()}|${cell}|${ga}|${gb}|${n}`;
    // The background (each cell's class colours) is built a few rows per frame, until bgUntil(), so a slow CPU never freezes
    // on it; until it is done the previous one shows where it was.
    if (miniBg.key !== key) {
      if (miniJob.key !== key) {
        const old = miniJob;
        miniJob = {
          key,
          ga,
          gb,
          cell,
          n,
          b: 0,
          a: 0,
          im: { data: new Uint8ClampedArray(4 * n * n) },
          have: null,
          epoch: epoch(),
        }; // im: the cells' colours, RGBA
        const J = miniJob;
        // The same lattice, moved or resized: copy what overlaps, from the finished background and from a build that
        // was under way (its finished rows and copied cells), so an interrupted build is never thrown away.
        for (const P of [miniBg, old]) {
          if (!P.im || P.cell !== cell || P.epoch !== epoch()) continue;
          J.have ||= new Uint8Array(n * n);
          const done = (pa, pb) => P === miniBg || pb < P.b || (P.have && P.have[pb * P.n + pa]);
          for (let b = 0; b < n; b++) {
            const pb = gb + b - P.gb;
            if (pb < 0 || pb >= P.n) continue;
            for (let a = 0; a < n; a++) {
              const pa = ga + a - P.ga;
              if (pa < 0 || pa >= P.n || J.have[b * n + a] || !done(pa, pb)) continue;
              const o = 4 * (b * n + a),
                q = 4 * (pb * P.n + pa);
              J.im.data[o] = P.im.data[q];
              J.im.data[o + 1] = P.im.data[q + 1];
              J.im.data[o + 2] = P.im.data[q + 2];
              J.im.data[o + 3] = P.im.data[q + 3];
              J.have[b * n + a] = 1;
            }
          }
        }
      }
      const J = miniJob;
      // 16 cells at a time (J.a: the next in row J.b, whose cells count as done only once the row is), so a frame's
      // share is not overrun by a whole row
      while (J.b < n && performance.now() < bgUntil()) {
        for (const e = Math.min(n, J.a + 16), b = J.b; J.a < e; J.a++) {
          const a = J.a;
          if (J.have && J.have[b * n + a]) continue;
          const i = Math.floor((ga + a + 0.5) * cell),
            j = Math.floor((gb + b + 0.5) * cell);
          if (!tileIn(i, j)) continue; // left transparent: black
          let r = 0,
            gg = 0,
            bl = 0;
          const { cs, ws } = classWeights(i, j);
          for (let k = 0; k < cs.length; k++) {
            const v = classRGB(cs[k]),
              wt = ws[k];
            r += wt * v[0];
            gg += wt * v[1];
            bl += wt * v[2];
          }
          const o = 4 * (b * n + a);
          J.im.data[o] = r;
          J.im.data[o + 1] = gg;
          J.im.data[o + 2] = bl;
          J.im.data[o + 3] = 255;
        }
        if (J.a === n) {
          J.a = 0;
          J.b++;
        }
      }
      if (J.b >= n) {
        // done: into the minimap's texture (n is at most 97 for All classes, 64 for Endless)
        dev.queue.writeTexture({ texture: mgpu.grid }, J.im.data, { bytesPerRow: 4 * n }, [n, n]);
        miniBg = { key, ga, gb, cell, n, im: J.im, epoch: epoch() };
        miniJob = { key: '' };
      }
    }
    const U = mgpu.par,
      B = miniBg,
      F = mgpu.pages;
    if (B.im) {
      U[0] = (B.ga * B.cell - x0) * k;
      U[1] = (B.gb * B.cell - y0) * k;
      U[2] = B.n * B.cell * k;
      U[3] = B.n;
    } else U[3] = 0;
    const vw = (cssW() / view.s / span) * px,
      vh = (cssH() / view.s / span) * px;
    const vxp = ((view.x - cx) / span) * px + px / 2,
      vyp = ((view.y - cy) / span) * px + px / 2;
    U[4] = vxp - vw / 2;
    U[5] = vyp - vh / 2;
    U[6] = vxp + vw / 2;
    U[7] = vyp + vh / 2;
    const dragRect = miniDrag?.r; // the rectangle being dragged: the view to come
    if (dragRect) {
      U[8] = dragRect[0] * px;
      U[9] = dragRect[1] * px;
      U[10] = (dragRect[0] + dragRect[2]) * px;
      U[11] = (dragRect[1] + dragRect[3]) * px;
    } else U.fill(0, 8, 12);
    U[12] = md;
    dev.queue.writeBuffer(mgpu.parBuf, 0, U);
    F.reset(px, px);
    drawPyr(
      F,
      k,
      -x0 * k,
      -y0 * k,
      Math.floor(x0),
      Math.ceil(x0 + span),
      Math.floor(y0),
      Math.ceil(y0 + span),
    );
    const enc = dev.createCommandEncoder(),
      pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: mgpu.ctx.getCurrentTexture().createView(),
            clearValue: [0, 0, 0, 1],
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      });
    pass.setPipeline(mgpu.pipe);
    pass.setBindGroup(0, mgpu.bind);
    pass.draw(3, 1, 0, 0);
    F.draw(pass);
    pass.setPipeline(mgpu.pipe);
    pass.setBindGroup(0, mgpu.bind);
    pass.draw(3, 1, 0, 1);
    pass.end();
    dev.queue.submit([enc.finish()]);
  }
  let miniDrag = null; // { f: frame(), u0, v0, r: the rectangle [u, v, w, h] once it is a drag }, as fractions of the minimap
  const miniAt = (e) => {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, r.width];
  };
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button) return;
    canvas.setPointerCapture(e.pointerId);
    const [u, v] = miniAt(e);
    miniDrag = { f: frame(), u0: u, v0: v, r: null };
  });
  canvas.addEventListener('pointermove', (e) => {
    const D = miniDrag;
    if (!D) return;
    const [u, v, px] = miniAt(e),
      r = dragBox(D, u, v, px, cssW() / cssH());
    if (!r) return; // still a click
    D.r = r;
    draw();
  });
  canvas.addEventListener('pointerup', () => {
    const D = miniDrag;
    miniDrag = null;
    if (!D) return;
    const g = dragGoal(D, view, cssW(), cssH(), minS(), MAX_S);
    if (!g.zg) {
      view.x = g.x;
      view.y = g.y;
    }
    glide(g.zg);
    draw();
  });
  canvas.addEventListener('pointercancel', () => {
    miniDrag = null;
    draw();
  });
  return {
    draw,
    get building() {
      return !!miniJob.key;
    },
  };
}
