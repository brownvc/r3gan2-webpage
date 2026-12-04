// The maps' names as sprites from one texture atlas, and their lines, drawn by WebGPU.
//   packShelves(sizes, maxW) -> { W, H, at }   the atlas's layout: shelves in the order given, 1 px apart (pure)
//   createLabels(device, format) -> L          the GPU part, for render passes on targets of that format:
//     L.atlas(items, dpr) -> Atlas   items: [{ text, style }], style 'pill' (a class's name on the flat maps: map.html's
//       DYN_FONT.cls), 'halo' (a group's name: DYN_FONT.grp) or 'globe' (a class's name on the globe); an atlas's items are
//       all 'halo' or none (it throws otherwise). Only the text's coverage is stored, drawn at dpr on an OffscreenCanvas
//       with 2D-canvas text calls (paint), in a 2D array texture (a second layer once the shelves pass
//       device.limits.maxTextureDimension2D): r8unorm for 'pill' and 'globe' (the text's), rg8unorm for 'halo' (R the
//       fill's, G the stroke's). The shader draws the rest (fs): the pill, rgba(33,37,41,0.78) with radius half its
//       height, under white text; the halo, white text at 0.92 over its 4 dpr stroke at rgba(0,0,0,0.65).
//       A name's cell holds its ink alone; its quad (the sprite's) is larger, to hold the pill.
//       Atlas: rect(n) -> [u0, v0, u1, v1, wPx, hPx] (its cell; for the tests), width(n) (CSS px, as the page measured it: measureText
//       plus the style's padding), bytes (its texture's and item table's), destroy(); cells (the item table, 8 words an
//       item: struct I in CODE), table (the same in a storage buffer) and view are for L.sprites. Past the height limit
//       the shelves are shared out evenly over the layers (all layers of an array texture have one size).
//     L.atlasJob(items, dpr) -> job   L.atlas in steps of about 4 ms: job.next() does one step (measuring some names, painting
//       some, or reading a band of a layer's rows into the texture) and says { done, value }, the Atlas once done. job.bytes:
//       its texture's and item table's, 0 until they are made. job.return() drops it and destroys them half-made. L.atlas
//       runs the job to its end.
//     L.sprites(atlas, cap) -> Sp    Sp.set(n, x, y, item, a, b, op = 1): sprite n is atlas item `item` at (x, y) from Sp.origin,
//       shown for zooms a < s < b (a may be 0, b Infinity), its alpha times op; Sp.count, Sp.origin = [ox, oy];
//       Sp.draw(pass, { W, H, sd, s, ox, oy, alpha }): ox, oy the origin's place on the target in device px (computed in
//       doubles by the caller), sd device px a unit. Each sprite's centre is round(o + rel * sd), its quad its item's size
//       in pixels, the text's coverage copied texel for texel; its alpha clamp(min(1, ln(s / a) / Q4, ln(b / s) / Q4), 0,
//       1) * alpha * op, Q4 = ln 2 / 4 (it fades in over the first quarter octave and out over the last). Premultiplied over.
//     L.lines(cap, depthFormat?) -> Ln   Ln.set(n, x0, y0, x1, y1, a0, weight, shape = 0), Ln.count, Ln.origin;
//       Ln.draw(pass, { W, H, sd, s, ox, oy, widthPx, alpha, fade }): each segment white, a quad widthPx wide with square
//       caps (half a width past each end), alpha * weight * (fade ? clamp(ln(s / a0) / Q4, 0, 1) : 1); quads that
//       overlap add up (premultiplied over). With depthFormat, the pass has a depth attachment of that format cleared to
//       0, and each segment is drawn at its shape's depth, compare 'greater' with depth write: a shape covers a pixel
//       once however many of its segments overlap there, and a later shape still draws over it, as if each shape were
//       one stroke. Shapes 0 to 65,533, set in increasing order (exact in depth16unorm). With sd = 1 and ox = oy = 0
//       the positions are device px (the globe's).
//     L.atlasBytes(items, dpr): the bytes L.atlas(items, dpr) takes, worked out without drawing.
//   A draw uploads only the instances set since the last one, and the parameters into one uniform buffer: so one
//   draw of each Sp or Ln per submit.
// Nothing touches the GPU or the DOM at import, so Node runs packShelves (tests/labels_test.mjs); tests/labels_page.py
// checks the drawing against the 2D canvas's.

// Limitation: a cell wider than maxW gets a shelf of its own and makes W wider (a name over 1,024 CSS px at dpr 4)
export function packShelves(sizes, maxW) {
  const at = [];
  let x = 0,
    y = 0,
    h = 0,
    W = 0;
  for (const [w, hh] of sizes) {
    if (x && x + w > maxW) {
      y += h + 1;
      x = 0;
      h = 0;
    }
    at.push([x, y]);
    W = Math.max(W, x + w);
    x += w + 1;
    h = Math.max(h, hh);
  }
  return { W, H: at.length ? y + h : 0, at };
}

const Q4 = Math.log(2) / 4;
// map.html's DYN_FONT: the font, its letter spacing and the padding added to the measured width, in CSS px
const FONT = {
  pill: ['600 14px freight-sans-pro, system-ui, sans-serif', 0, 16],
  halo: ['600 17px freight-sans-pro, system-ui, sans-serif', 1.5, 8],
};
// The font at k device px a CSS px, as the page sets it: the flat maps' size rounded to whole px, the globe's not.
const fontAt = (style, k) =>
  style === 'globe'
    ? [`600 ${13 * k}px system-ui, sans-serif`, 0]
    : [
        FONT[style][0].replace(/\d+px/, (m) => `${Math.round(parseInt(m) * k)}px`),
        FONT[style][1] * k,
      ];
const fonter = (ctx) => {
  let cur = '';
  return (style, k) => {
    // setting a font is slow: only when it changes
    if (cur === style + k) return;
    cur = style + k;
    const [f, ls] = fontAt(style, k);
    ctx.font = f;
    ctx.letterSpacing = `${ls}px`;
  };
};
// One name's text on (x, y) in device px (a pill's 0.5 dpr below the pill's centre), in opaque white for its coverage: stroke false the fill, true the halo's
// stroke. The context set up by ink(): font, textAlign 'center', textBaseline 'middle', white, the stroke's width and join.
const paint = (ctx, text, style, x, y, dpr, stroke) =>
  stroke
    ? ctx.strokeText(text, x, y)
    : ctx.fillText(text, x, y + (style === 'halo' ? 0 : 0.5 * dpr));
const ink = (cv, dpr) => {
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = ctx.strokeStyle = '#fff';
  ctx.lineJoin = 'round';
  ctx.lineWidth = 4 * dpr;
  return [ctx, fonter(ctx)];
};

// Sprites: one instance each, p = (x, y) from the origin, ln a, ln b; c.x = its atlas item, c.y its opacity (f32 bits). An item (I, the atlas's
// table): c = its cell's corner in the atlas x | y << 16, its size w | h << 16, layer, the cell's corner in the quad
// x | y << 16; q = the quad's size w | h << 16 (even); tw, th = the pill's size in device px (0 for a halo); k = the text's
// alpha. The quad's corner is on a whole pixel and its size even, so each pixel is one texel.
// Lines: p = the ends, q = ln a0, weight, depth (the shape's). U: view = W, H, ox, oy; z = sd, ln s, alpha, widthPx; fade.x.
const CODE = `
struct U { view: vec4f, z: vec4f, fade: vec4f };
struct S { p: vec4f, c: vec4u };
struct I { c: vec4u, q: u32, tw: f32, th: f32, k: f32 };
struct L { p: vec4f, q: vec4f };
@group(0) @binding(0) var<uniform> u: U;
const Q4 = ${Q4};
fn clip(p: vec2f) -> vec4f { return vec4f(p.x / u.view.x * 2.0 - 1.0, 1.0 - p.y / u.view.y * 2.0, 0.0, 1.0); }
fn corner(vi: u32) -> vec2f { return vec2f(f32(vi & 1u), f32(vi >> 1u)); }
fn two(v: u32) -> vec2u { return vec2u(v & 0xFFFFu, v >> 16u); }

@group(0) @binding(1) var<storage, read> sp: array<S>;
@group(0) @binding(2) var atlas: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read> items: array<I>;
struct SO { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) at: vec2f, @location(1) @interpolate(flat) n: u32, @location(2) @interpolate(flat) a: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SO {
  let it = sp[ii]; var o: SO;
  o.a = clamp(min(1.0, min((u.z.y - it.p.z) / Q4, (it.p.w - u.z.y) / Q4)), 0.0, 1.0) * u.z.z * bitcast<f32>(it.c.y);
  if (o.a <= 0.0) { o.pos = vec4f(2.0, 2.0, 0.0, 1.0); return o; }  // not shown: a quad of no area
  let wh = vec2f(two(items[it.c.x].q));
  o.at = floor(u.view.zw + it.p.xy * u.z.x + 0.5) - wh / 2.0;
  o.pos = clip(o.at + corner(vi) * wh); o.n = it.c.x; return o;
}
// The text's coverage from its cell, texel for texel, over the pill (a rounded rect centred on the quad, antialiased by its
// distance over one pixel; the canvas's GPU raster takes 4 samples of a flattened curve, so the two may differ by up to
// half a pixel's coverage on the outline: tests/labels_page.html) or over the halo's stroke; premultiplied.
@fragment fn fs(i: SO) -> @location(0) vec4f {
  let e = items[i.n]; let p = floor(i.pos.xy - i.at); let t = vec2i(p) - vec2i(two(e.c.w)); var cov = vec2f(0.0);
  if (all(t >= vec2i(0)) && all(t < vec2i(two(e.c.y)))) { cov = textureLoad(atlas, vec2i(two(e.c.x)) + t, e.c.z, 0).rg; }
  let r = min(e.tw, e.th) / 2.0; let d = abs(p + 0.5 - vec2f(two(e.q)) / 2.0) - vec2f(e.tw, e.th) / 2.0 + r;
  let pill = select(0.0, clamp(0.5 + r - length(max(d, vec2f(0.0))) - min(max(d.x, d.y), 0.0), 0.0, 1.0), e.th > 0.0);
  let s = 0.65 * cov.y; let f = e.k * cov.x;
  let under = vec4f(33.0 / 255.0, 37.0 / 255.0, 41.0 / 255.0, 1.0) * (0.78 * pill * (1.0 - s)) + vec4f(0.0, 0.0, 0.0, s);
  return (under * (1.0 - f) + vec4f(f)) * i.a;
}

@group(0) @binding(1) var<storage, read> ln: array<L>;
struct LO { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) a: f32 };
@vertex fn vl(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LO {
  let it = ln[ii]; var o: LO;
  o.a = u.z.z * it.q.y * select(1.0, clamp((u.z.y - it.q.x) / Q4, 0.0, 1.0), u.fade.x != 0.0);
  if (o.a <= 0.0) { o.pos = vec4f(2.0, 2.0, 0.0, 1.0); return o; }
  let p0 = u.view.zw + it.p.xy * u.z.x; let p1 = u.view.zw + it.p.zw * u.z.x; let d = p1 - p0; let len = length(d);
  let t = select(vec2f(1.0, 0.0), d / len, len > 0.0); let n = vec2f(-t.y, t.x); let h = 0.5 * u.z.w; let c = corner(vi);
  o.pos = clip(mix(p0 - t * h, p1 + t * h, c.x) + n * h * (2.0 * c.y - 1.0)); o.pos.z = it.q.z; return o;
}
@fragment fn fl(i: LO) -> @location(0) vec4f { return vec4f(i.a); }`;

export function createLabels(device, format) {
  const mod = device.createShaderModule({ code: CODE });
  const over = {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
  };
  const pipe = (vs, fs, depthStencil) =>
    device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: mod, entryPoint: vs },
      fragment: { module: mod, entryPoint: fs, targets: [{ format, blend: over }] },
      primitive: { topology: 'triangle-strip' },
      depthStencil,
    });
  const spritePipe = pipe('vs', 'fs'),
    linePipes = {};
  const linePipe = (df) =>
    (linePipes[df || ''] ||= pipe(
      'vl',
      'fl',
      df ? { format: df, depthWriteEnabled: true, depthCompare: 'greater' } : undefined,
    ));

  // An atlas's layout, without drawing: widths, cells (sizes), where each goes (cells: the item table, struct I), nch
  // (the texture's channels). A generator: it yields when T.t (the step's start) is over STEP ms old; run with T.t =
  // Infinity it never yields.
  const STEP = 4,
    late = (T) => performance.now() - T.t > STEP;
  function* plan(items, dpr, T) {
    const n = items.length,
      halo = n > 0 && items[0].style === 'halo',
      widths = new Float64Array(n),
      sizes = [],
      quads = [];
    if (items.some((it) => (it.style === 'halo') !== halo))
      throw new Error('labels.js: an atlas is all halo names or none');
    const mctx = new OffscreenCanvas(1, 1).getContext('2d'),
      mfont = fonter(mctx);
    mctx.textAlign = 'center';
    mctx.textBaseline = 'middle';
    for (let i = 0; i < n; i++) {
      if (late(T)) {
        yield;
        T.t = performance.now();
      }
      const { text, style } = items[i];
      // the width the page measures: flat maps at the CSS font; the globe at the device font, in device px
      if (style === 'globe') {
        mfont(style, dpr);
        widths[i] = mctx.measureText(text).width / dpr + 14;
      } else {
        mfont(style, 1);
        widths[i] = mctx.measureText(text).width + FONT[style][2];
      }
      // the cell: the text's ink (the halo's stroke reaches past it) and a pixel to spare, in whole px from the quad's
      // centre, the text's place being dy below it; the quad: the pill (none for a halo) and the cell, even in size
      mfont(style, dpr);
      const m = mctx.measureText(text),
        sw = halo ? 2 * dpr : 0,
        dy = halo ? 0 : 0.5 * dpr;
      const x0 = Math.floor(-m.actualBoundingBoxLeft - sw) - 1,
        x1 = Math.ceil(m.actualBoundingBoxRight + sw) + 1;
      const y0 = Math.floor(dy - m.actualBoundingBoxAscent - sw) - 1,
        y1 = Math.ceil(dy + m.actualBoundingBoxDescent + sw) + 1;
      const hx = Math.max(halo ? 0 : Math.ceil((widths[i] * dpr) / 2) + 1, -x0, x1),
        hy = Math.max(halo ? 0 : Math.ceil((style === 'globe' ? 10 : 11) * dpr) + 1, -y0, y1);
      sizes.push([x1 - x0, y1 - y0]);
      quads.push([2 * hx, 2 * hy, x0, y0]);
    }
    // Shelves into layers: a cell that would pass a layer's height starts the next layer at its shelf's top. Past the
    // limit, a layer's height is the share of the layers' count needed, plus a shelf: each layer is filled to at least
    // that share, so that many layers hold them all, and none is much taller than another.
    const maxH = device.limits.maxTextureDimension2D,
      { W, H, at } = packShelves(sizes, Math.min(4096, maxH));
    const nl = Math.ceil(H / maxH),
      lim = nl > 1 ? Math.min(maxH, Math.ceil(H / nl) + Math.max(...sizes.map((s) => s[1]))) : maxH;
    const cells = new Uint32Array(8 * n),
      fl = new Float32Array(cells.buffer),
      layerH = [0];
    let base = 0;
    for (let i = 0; i < n; i++) {
      const [x, y] = at[i],
        [w, h] = sizes[i],
        [qw, qh, x0, y0] = quads[i],
        k = 8 * i;
      if (y + h - base > lim) {
        base = y;
        layerH.push(0);
      }
      const l = layerH.length - 1;
      layerH[l] = Math.max(layerH[l], y - base + h);
      cells.set(
        [
          x | ((y - base) << 16),
          w | (h << 16),
          l,
          (qw / 2 + x0) | ((qh / 2 + y0) << 16),
          qw | (qh << 16),
        ],
        k,
      );
      fl.set(
        halo ? [0, 0, 0.92] : [widths[i] * dpr, (items[i].style === 'pill' ? 22 : 20) * dpr, 1],
        k + 5,
      );
    }
    const TW = Math.max(1, W),
      TH = Math.max(1, ...layerH),
      nch = halo ? 2 : 1;
    return {
      widths,
      cells,
      layerH,
      TW,
      TH,
      nch,
      bytes: TW * TH * layerH.length * nch + Math.max(32, cells.byteLength),
    };
  }
  // The atlas in steps of about STEP ms: a generator whose next() does one step; done, its value is the Atlas. job.bytes is
  // the texture's and item table's once they exist (0 before); job.return() drops the job and destroys them half-made.
  // The names are drawn a band at a time: whole shelves of a layer, at most ROWS_PX pixels of all channels (more only for
  // a shelf taller than that), on one canvas a channel the band's size, read back, written to the layer and cleared.
  // Simplification: ROWS_PX is fixed; if a step runs long, time the steps and size the bands by that
  const ROWS_PX = 1 << 18;
  function atlasJob(items, dpr) {
    const job = (function* () {
      const T = { t: performance.now() },
        n = items.length,
        { widths, cells, layerH, TW, TH, nch, bytes } = yield* plan(items, dpr, T);
      if (late(T)) {
        yield;
        T.t = performance.now();
      }
      const tex = device.createTexture({
        size: [TW, TH, layerH.length],
        format: nch > 1 ? 'rg8unorm' : 'r8unorm',
        usage: 0x6,
      }); // TEXTURE_BINDING | COPY_DST
      const table = device.createBuffer({ size: Math.max(32, cells.byteLength), usage: 0x88 }); // STORAGE | COPY_DST
      device.queue.writeBuffer(table, 0, cells);
      job.bytes = bytes;
      let done = false;
      // item j's shelf: [the next shelf's first item, the shelf's bottom row]
      const shelf = (j) => {
        const l = cells[8 * j + 2],
          y = cells[8 * j] >>> 16;
        let k = j,
          b = 0;
        for (; k < n && cells[8 * k + 2] === l && cells[8 * k] >>> 16 === y; k++)
          b = Math.max(b, y + (cells[8 * k + 1] >>> 16));
        return [k, b];
      };
      const rows = Math.max(1, Math.floor(ROWS_PX / nch / TW));
      let ch = rows;
      for (let i = 0; i < n; i++) ch = Math.max(ch, cells[8 * i + 1] >>> 16);
      const cv = n ? Array.from({ length: nch }, () => ink(new OffscreenCanvas(TW, ch), dpr)) : []; // the fill's, the stroke's
      try {
        for (let i = 0; i < n; ) {
          const l = cells[8 * i + 2],
            y0 = cells[8 * i] >>> 16;
          let [j, y1] = shelf(i);
          for (
            let k, b;
            j < n && cells[8 * j + 2] === l && (([k, b] = shelf(j)), b - y0 <= rows);
            j = k
          )
            y1 = b;
          for (; i < j; i++) {
            if (late(T)) {
              yield;
              T.t = performance.now();
            }
            // the text on the quad's centre: the cell's corner, less its corner in the quad, plus half the quad
            const { text, style } = items[i],
              c = cells.subarray(8 * i),
              x = (c[0] & 0xffff) - (c[3] & 0xffff) + (c[4] & 0xffff) / 2;
            const y = (c[0] >>> 16) - y0 - (c[3] >>> 16) + (c[4] >>> 16) / 2;
            // (a pixel read draws it now: the canvas would put off its drawing until the band's read, all in one step)
            cv.forEach(([ctx, font], s) => {
              font(style, dpr);
              paint(ctx, text, style, x, y, dpr, s);
              ctx.getImageData(0, 0, 1, 1);
            });
          }
          // the canvases' alpha (the coverage) into the layer's channels, then cleared for the next band
          if (late(T)) {
            yield;
            T.t = performance.now();
          }
          const h = y1 - y0,
            px = cv.map(([ctx]) => ctx.getImageData(0, 0, TW, h).data),
            out = new Uint8Array(TW * h * nch);
          px.forEach((d, s) => {
            for (let q = 0; q < TW * h; q++) out[q * nch + s] = d[4 * q + 3];
          });
          device.queue.writeTexture(
            { texture: tex, origin: [0, y0, l] },
            out,
            { bytesPerRow: TW * nch },
            [TW, h],
          );
          cv.forEach(([ctx]) => ctx.clearRect(0, 0, TW, h));
        }
        done = true;
        const view = tex.createView({ dimension: '2d-array' });
        return {
          cells,
          table,
          view,
          bytes,
          rect(i) {
            const c = cells.subarray(8 * i),
              x = c[0] & 0xffff,
              y = c[0] >>> 16,
              w = c[1] & 0xffff,
              h = c[1] >>> 16;
            return [x / TW, y / TH, (x + w) / TW, (y + h) / TH, w, h];
          },
          width: (i) => widths[i],
          destroy() {
            tex.destroy();
            table.destroy();
          },
        };
      } finally {
        if (!done) {
          tex.destroy();
          table.destroy();
        }
      } // dropped by job.return()
    })();
    job.bytes = 0;
    return job;
  }
  function atlas(items, dpr) {
    const job = atlasJob(items, dpr);
    let r;
    while (!(r = job.next()).done);
    return r.value;
  } // run to its end: T.t is fresh each step, so yields are cheap

  // Up to cap instances of 8 words, drawn by pipeline p with binding 1 the instances and `extra` the rest; write(f, u,
  // o, ...v) puts one at word o. Only the span set since the last draw is uploaded.
  function batch(p, cap, extra, write) {
    const data = new ArrayBuffer(Math.max(1, cap) * 32),
      f = new Float32Array(data),
      u = new Uint32Array(data),
      par = new Float32Array(12);
    const buf = device.createBuffer({ size: data.byteLength, usage: 0x88 }),
      parBuf = device.createBuffer({ size: par.byteLength, usage: 0x48 }); // STORAGE | COPY_DST; UNIFORM | COPY_DST
    const bind = device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: parBuf } },
        { binding: 1, resource: { buffer: buf } },
        ...extra,
      ],
    });
    let lo = Infinity,
      hi = 0;
    const B = {
      count: 0,
      origin: [0, 0],
      set(n, ...v) {
        if (n >= cap) return;
        lo = Math.min(lo, n);
        hi = Math.max(hi, n + 1);
        write(f, u, 8 * n, ...v);
      },
      draw(pass, { W, H, sd, s, ox, oy, alpha, widthPx = 0, fade = false }) {
        const n = Math.min(B.count, cap);
        if (!n) return;
        par.set([W, H, ox, oy, sd, Math.log(s), alpha, widthPx, fade ? 1 : 0]);
        device.queue.writeBuffer(parBuf, 0, par);
        if (hi > lo) {
          device.queue.writeBuffer(buf, 32 * lo, data, 32 * lo, 32 * (hi - lo));
          lo = Infinity;
          hi = 0;
        }
        pass.setPipeline(p);
        pass.setBindGroup(0, bind);
        pass.draw(4, n);
      },
      destroy() {
        buf.destroy();
        parBuf.destroy();
      }, // replaced: work already submitted still draws from it
    };
    return B;
  }
  const sprites = (A, cap) =>
    batch(
      spritePipe,
      cap,
      [
        { binding: 2, resource: A.view },
        { binding: 3, resource: { buffer: A.table } },
      ],
      (f, u, o, x, y, item, a, b, op = 1) => {
        f[o] = x;
        f[o + 1] = y;
        f[o + 2] = Math.max(Math.log(a), -1e30);
        f[o + 3] = Math.min(Math.log(b), 1e30); // a = 0, b = Infinity: WGSL has no inf
        u[o + 4] = item;
        f[o + 5] = op;
      },
    );
  const lines = (cap, depthFormat) =>
    batch(linePipe(depthFormat), cap, [], (f, u, o, x0, y0, x1, y1, a0, weight, shape = 0) => {
      f[o] = x0;
      f[o + 1] = y0;
      f[o + 2] = x1;
      f[o + 3] = y1;
      f[o + 4] = Math.log(a0);
      f[o + 5] = weight;
      f[o + 6] = (shape + 1) / 65535;
    });
  const atlasBytes = (items, dpr) => plan(items, dpr, { t: Infinity }).next().value.bytes;

  return { atlas, atlasJob, atlasBytes, sprites, lines };
}
