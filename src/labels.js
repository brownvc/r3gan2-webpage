// The maps' names as sprites from one texture atlas, and their lines, drawn by WebGPU.
//   packShelves(sizes, maxW) -> { W, H, at }   the atlas's layout: shelves in the order given, 1 px apart (pure)
//   p90(ks, key), nameTree(paths, keep)        the two pieces the flat maps' names (buildDyn) and the globe's
//                                              (globenames.js: nameGroups, nameRanges) share: the weighted 90th percentile
//                                              a group's name gives way at, and the class tree's maps (pure)
//   buildDyn({ ... }) -> generator of { labs, chains }   All classes' names: where each shows and over which zooms,
//                                              from the class regions alone, in slices (see it below)
//   createLabels(device, format) -> L          the GPU part, for render passes on targets of that format:
//     L.atlas(items, dpr) -> Atlas   items: [{ text, style }], style 'pill' (a class's name on the flat maps: FONT.pill
//       below), 'halo' (a group's name: FONT.halo) or 'globe' (a class's name on the globe); an atlas's items are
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
// Nothing touches the GPU or the DOM at import, so Node runs the pure part (tests/labels_test.mjs, and buildDyn against
// saved results: tests/dynlabels_test.mjs); tests/labels_page.py checks the drawing against the 2D canvas's.

// Limitation: a cell wider than maxW gets a shelf of its own and makes W wider (a name over 1,024 CSS px at dpr 4)
// The n-weighted 90th percentile of key over ks ([{ n, [key] }], any iterable, left as it is): the least value with 0.9
// of the weight at or under it. A group's name gives way where 90% of what is inside it has started: n is an area on
// the flat maps, a count of classes on the globe. Infinity for none.
export const p90 = (ks, key) => {
  ks = [...ks].sort((p, q) => p[key] - q[key]);
  const part = 0.9 * ks.reduce((s, k) => s + k.n, 0);
  let acc = 0;
  for (const k of ks) {
    acc += k.n;
    if (acc >= part) return k[key];
  }
  return Infinity;
};

// The class tree as maps, from each class's path (paths[c]: node ids, the root first, the class's own node last), over
// the classes in keep alone (an iterable of class numbers; the maps keep the order they are met in, which the views'
// names follow: the flat maps pass the classes a layout shows, the globe those not blocked, in class order).
//   kids: node -> Set of its child nodes        (no entry for a class's own node)
//   leafOf: a class's own node -> the class
//   depth: node -> its depth, the root's 0      (every node met)
//   members: node -> [the classes under it]     (the same keys as kids)
export function nameTree(paths, keep) {
  const kids = new Map(),
    leafOf = new Map(),
    depth = new Map(),
    members = new Map();
  for (const c of keep) {
    const p = paths[c];
    leafOf.set(p[p.length - 1], c);
    for (let d = 0; d < p.length; d++) {
      if (!depth.has(p[d])) depth.set(p[d], d);
      if (d + 1 === p.length) break;
      if (!kids.has(p[d])) {
        kids.set(p[d], new Set());
        members.set(p[d], []);
      }
      kids.get(p[d]).add(p[d + 1]);
      members.get(p[d]).push(c);
    }
  }
  return { kids, leafOf, depth, members };
}

// The names of All classes (map.html: drawDyn): dynamic map labelling (Been, Daiches & Yap, IEEE TVCG 2006), worked out
// once per map.
// Every WordNet group and class gets a fixed zoom range [a, b] (CSS px per tile) in which its name shows, so what shows
// depends only on the zoom, never on panning or on what showed before: nothing flickers, and no name pops back.
//  - Where: the pole of inaccessibility of its patch (the point farthest inside it), on a raster of the class regions
//    (a pixel per tile, coarser for big squares) with a chamfer distance transform per depth of the tree.
//  - From a: the zoom where the name fits in the patch's inscribed circle.
//  - Until b (groups): the zoom where sub-groups covering 90% of the patch have started (sub-groups that never show
//    count by theirs), at least an octave after a. Classes never end. A group with the same classes as its only
//    sub-group goes by the sub-group's name (the most specific name for a patch).
//  - No overlaps: bigger patches first; a name starts only once its box clears every name shown at that zoom (boxes
//    move apart as the zoom grows, so this only delays its a). The two depend on each other, so a few rounds.
// Each name fades in over the first quarter octave of its range and out over the last, and its patch's outline shows at
// the same strength while tiles are small, so the shapes of the regions read too.
// buildDyn({ side, region, paths, nodes, names, classAt, classWidth, slice }): a generator; its value once done is
// { labs, chains }. side: the square's side in tiles; region: a region's (the placing's buckets); paths, nodes: the
// class tree (paths[c]: node ids from the root to the class's own; nodes[v]: a node's name); names[c]: a class's
// name; classAt(x, y): the class at a point of the square, -1 for none; classWidth(c): its name's width in CSS px, as
// its atlas measured it; slice(): true when the caller's time for this step is up (it yields there).
//   labs: the names that show, biggest patches first: { v, c, name, leaf, w, h, n, x, y, box, e, a0, a, b }: its node,
//     its class (-1 for a group), its size in CSS px, its patch's area in raster pixels, its point in tiles, its
//     patch's bounds and outline (e: x0, y0, x1, y1 a segment, in tiles), the zoom it fits at, and its range [a, b)
//   chains: per class shown, its path's groups (and itself) that have names, root first (for the outlines)
// Pure but for the canvas that measures the groups' names (tests/dynlabels_test.mjs gives Node one).
export function* buildDyn({
  side: E,
  region: LC,
  paths: P,
  nodes,
  names,
  classAt,
  classWidth,
  slice,
}) {
  const st = Math.max(1, Math.ceil(E / 512)),
    R = Math.ceil(E / st),
    N = R * R;
  const cls = new Int16Array(N);
  const row = (y) => {
    for (let x = 0; x < R; x++) cls[y * R + x] = classAt((x + 0.5) * st, (y + 0.5) * st);
  };
  for (let y = 0; y < R; y++) {
    row(y);
    if (slice()) yield;
  }
  const present = [...new Set(cls)].filter((c) => c >= 0),
    { depth, kids, leafOf } = nameTree(P, present);
  const D = Math.max(...present.map((c) => P[c].length)),
    L = new Int32Array(N),
    dist = new Float32Array(N);
  // Per node of the tree, by its id (typed arrays, not maps: these are read for every pixel at every depth): its depth,
  // its patch's area in pixels, its pixel farthest inside and that distance; order: the nodes as their patches are met.
  const NN = nodes.length,
    dep = new Int8Array(NN).fill(-1),
    area = new Int32Array(NN),
    best = new Float32Array(NN).fill(-1),
    at = new Int32Array(NN),
    order = [],
    edges = new Map();
  for (const [v, d] of depth) dep[v] = d;
  // Each depth of the tree in steps over the raster, each a plain function (browsers optimise those better than loops
  // written in the generator itself), and each step in bands of BAND rows (or columns) in order, so
  // a frame's slice ends after a fraction of a pass. step(d, lo, hi): lines lo to hi of the R + 1 there are.
  const BAND = 32,
    seg = (d, v, x0, y0, x1, y1) => {
      if (v >= 0 && dep[v] === d) {
        let e = edges.get(v);
        if (!e) edges.set(v, (e = []));
        e.push(x0 * st, y0 * st, x1 * st, y1 * st);
      }
    };
  const steps = [
    (d, lo, hi) => {
      for (let q = lo * R, e = Math.min(hi, R) * R; q < e; q++) {
        const c = cls[q];
        L[q] = c < 0 ? -1 : P[c][Math.min(d, P[c].length - 1)];
      }
    },
    (d, lo, hi) => {
      for (let y = lo; y < Math.min(hi, R); y++)
        for (let x = 0; x < R; x++) {
          // 0.5 on a patch's edge (and the raster's), else far
          const q = y * R + x,
            v = L[q];
          dist[q] =
            !x ||
            !y ||
            x === R - 1 ||
            y === R - 1 ||
            L[q - 1] !== v ||
            L[q + 1] !== v ||
            L[q - R] !== v ||
            L[q + R] !== v
              ? 0.5
              : 1e9;
        }
    },
    (d, lo, hi) => {
      for (let y = Math.max(1, lo); y < Math.min(hi, R); y++)
        for (let x = 1; x < R - 1; x++) {
          const q = y * R + x;
          dist[q] = Math.min(
            dist[q],
            dist[q - 1] + 1,
            dist[q - R] + 1,
            dist[q - R - 1] + Math.SQRT2,
            dist[q - R + 1] + Math.SQRT2,
          );
        }
    },
    // back up from row R - 2: band lo, hi is rows R - 2 - lo down to R - 1 - hi
    (d, lo, hi) => {
      for (let y = R - 2 - lo; y >= Math.max(0, R - 1 - hi); y--)
        for (let x = R - 2; x >= 1; x--) {
          const q = y * R + x;
          dist[q] = Math.min(
            dist[q],
            dist[q + 1] + 1,
            dist[q + R] + 1,
            dist[q + R + 1] + Math.SQRT2,
            dist[q + R - 1] + Math.SQRT2,
          );
        }
    },
    (d, lo, hi) => {
      for (let q = lo * R, e = Math.min(hi, R) * R; q < e; q++) {
        const v = L[q];
        if (v < 0 || dep[v] !== d) continue;
        if (!area[v]++) order.push(v);
        if (dist[q] > best[v]) {
          best[v] = dist[q];
          at[v] = q;
        }
      }
    },
    // Outlines: the edges between pixels of different patches at this depth, merged into runs, for both sides.
    (d, lo, hi) => {
      for (let y = lo; y < Math.min(hi, R + 1); y++) {
        let s = 0,
          pu = y > 0 ? L[(y - 1) * R] : -2,
          pw = y < R ? L[y * R] : -2;
        for (let x = 1; x <= R; x++) {
          const u = x < R && y > 0 ? L[(y - 1) * R + x] : -2,
            w = x < R && y < R ? L[y * R + x] : -2;
          if (x === R || u !== pu || w !== pw) {
            if (pu !== pw) {
              seg(d, pu, s, y, x, y);
              seg(d, pw, s, y, x, y);
            }
            s = x;
            pu = u;
            pw = w;
          }
        }
      }
    },
    (d, lo, hi) => {
      for (let x = lo; x < Math.min(hi, R + 1); x++) {
        let s = 0,
          pu = x > 0 ? L[x - 1] : -2,
          pw = x < R ? L[x] : -2;
        for (let y = 1; y <= R; y++) {
          const u = y < R && x > 0 ? L[y * R + x - 1] : -2,
            w = y < R && x < R ? L[y * R + x] : -2;
          if (y === R || u !== pu || w !== pw) {
            if (pu !== pw) {
              seg(d, pu, x, s, x, y);
              seg(d, pw, x, s, x, y);
            }
            s = y;
            pu = u;
            pw = w;
          }
        }
      }
    },
  ];
  for (let d = 0; d < D; d++)
    for (const step of steps)
      for (let lo = 0; lo <= R; lo += BAND) {
        if (slice()) yield;
        step(d, lo, lo + BAND);
      }
  // The names: groups that are not just their only sub-group, and the classes. A class is as wide as its atlas
  // measured it; a group is measured here, in the font its atlas draws it in ('halo').
  const mc = new OffscreenCanvas(1, 1).getContext('2d');
  mc.font = FONT.halo[0];
  mc.letterSpacing = `${FONT.halo[1]}px`;
  const subs = (v) => [...(kids.get(v) || [])].filter((u) => area[u] > 0);
  const kept = new Set(
    order.filter((v) => {
      const k = subs(v);
      return !(k.length === 1 && area[k[0]] === area[v]);
    }),
  );
  const rep = (u) => (kept.has(u) ? [u] : subs(u).flatMap(rep)); // a sub-group, or what names it
  const lab = (v) => {
    const leaf = !subs(v).length,
      c = leaf ? leafOf.get(v) : -1,
      name = leaf ? names[c] : nodes[v];
    const q = at[v],
      w = leaf ? classWidth(c) : mc.measureText(name).width + FONT.halo[2],
      e = edges.get(v) || [];
    let x0 = Infinity,
      y0 = Infinity,
      x1 = -Infinity,
      y1 = -Infinity;
    for (let t = 0; t < e.length; t += 2) {
      x0 = Math.min(x0, e[t]);
      x1 = Math.max(x1, e[t]);
      y0 = Math.min(y0, e[t + 1]);
      y1 = Math.max(y1, e[t + 1]);
    }
    const a0 = (0.9 * w) / (2 * Math.max(best[v], 0.5) * st); // where the name fits
    return {
      v,
      c,
      name,
      leaf,
      w,
      h: 22,
      n: area[v],
      x: ((q % R) + 0.5) * st,
      y: (Math.floor(q / R) + 0.5) * st,
      box: [x0, y0, x1, y1],
      e,
      a0,
      a: a0,
      b: Infinity,
    };
  };
  const labs = [];
  for (const v of kept) {
    if (slice()) yield;
    labs.push(lab(v));
  }
  const byV = new Map(labs.map((l) => [l.v, l]));
  const kidsOf = new Map(
    labs
      .filter((l) => !l.leaf)
      .map((l) => [
        l,
        subs(l.v)
          .flatMap(rep)
          .map((u) => byV.get(u)),
      ]),
  );
  // when 90% of the area has started: the area-weighted 90th percentile (p90)
  for (const [l, ks] of kidsOf) l.b = Math.max(p90(ks, 'a0'), l.a0 * 2); // at least an octave, so fully shown a while
  labs.sort((p, q) => q.n - p.n || p.a0 - q.a0);
  // Two names' boxes overlap below zoom z, which is under a0 unless they are within (w + w') / 2 + 6 tiles of each
  // other times 1 / a0 across and (h + h') / 2 + 4 down: so only the names placed in that box (found through a grid
  // of buckets, LC tiles a side) can delay a name, and they are taken in the order they were placed, as all of them were.
  const wmax = Math.max(...labs.map((l) => l.w)),
    hmax = Math.max(...labs.map((l) => l.h)),
    GN = Math.ceil(E / LC) + 1;
  const bucket = (t) => Math.min(GN - 1, Math.max(0, Math.floor(t / LC)));
  let placed = [];
  function place(l, grid, near) {
    l.a = l.a0;
    const rx = ((l.w + wmax) / 2 + 6) / l.a0,
      ry = ((l.h + hmax) / 2 + 4) / l.a0;
    near.length = 0;
    for (let by = bucket(l.y - ry); by <= bucket(l.y + ry); by++)
      for (let bx = bucket(l.x - rx); bx <= bucket(l.x + rx); bx++)
        for (const k of grid[by * GN + bx]) near.push(k);
    near.sort((p, q) => p - q);
    for (let moved = true; moved && l.a < l.b; ) {
      moved = false;
      for (const k of near) {
        // their boxes overlap below zoom z: no overlap while both show
        const m = placed[k],
          dx = Math.abs(l.x - m.x),
          dy = Math.abs(l.y - m.y);
        const z = Math.min(
            dx ? ((l.w + m.w) / 2 + 6) / dx : Infinity,
            dy ? ((l.h + m.h) / 2 + 4) / dy : Infinity,
          ),
          hi = Math.min(l.b, m.b, z);
        if (Math.max(l.a, m.a) < hi) {
          l.a = hi;
          moved = true;
        }
      }
    }
    if (l.a < l.b) {
      grid[bucket(l.y) * GN + bucket(l.x)].push(placed.length);
      placed.push(l);
    }
  }
  // Overlaps can delay sub-groups past their group's end, leaving a patch unnamed: so a group then lasts until most of
  // its sub-groups have actually started, and the overlaps are worked out again (a few rounds settle it).
  for (let round = 0; round < 4; round++) {
    placed = [];
    const grid = Array.from({ length: GN * GN }, () => []),
      near = [];
    for (const l of labs) {
      if (slice()) yield;
      place(l, grid, near);
    }
    // A sub-group that never shows counts by its own sub-groups (those that do), down to the classes.
    const shown = new Set(placed),
      eff = (k) => (shown.has(k) || !kidsOf.has(k) ? [k] : kidsOf.get(k).flatMap(eff));
    let longer = false;
    for (const [l, ks] of kidsOf) {
      const b = p90(ks.flatMap(eff), 'a');
      if (b > l.b) {
        l.b = b;
        longer = true;
      }
    }
    if (!longer) break;
  }
  // Outlines: per class, its path's groups (and itself) that have names, root first.
  const chains = present.map((c) => P[c].map((v) => byV.get(v)).filter(Boolean));
  return { labs: placed, chains };
}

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
// The flat maps' fonts, the one copy (an atlas draws and measures in them; buildDyn measures the groups' names in
// 'halo'): the font, its letter spacing and the padding added to the measured width, in CSS px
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
