// The class globe at one level of its tiling, as a view of map.html, as a module. The page owns the panel, the lab (G)
// and the settings; this view reads them live through env.sh and is told when they change (settings, remake, unrefine,
// loadModel). The page makes one view per level chosen and keeps them (a level visited keeps its tiles): they share
// the canvases, and only the one showing draws and listens.
import { gauss, Z, PRESENT_MS, fetchRetry } from './lab.js?v=20261213a';
import {
  classMix,
  cellMix,
  tierFor,
  gridTargets,
  anchorWeights,
  nearestSpacing,
  cellsNear,
} from './globe.js?v=20261209d';
import {
  globeSizes,
  SAMPLE_WGSL,
  tileChoiceCode,
  cellAddr,
  BAND,
  PREVIEW,
  RAW,
  REFINED,
  STALE,
  STALE_OLD,
} from './tiles.js?v=20261213a';
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

// Morphing on the globe: an anchor image every 1 tile up to maxSpan(level) tiles (2, 4, 8, 8 at levels 5 to 8: an
// 8-tile morph at level 5 would span more than two classes). The anchors are the vertices of the tiling that many
// levels coarser (anchorLevelAt).
export const maxSpan = (level) => 2 ** Math.min(3, level - 4);
export const anchorLevelAt = (level, span) =>
  level - Math.round(Math.log2(clamp(span, 1, maxSpan(level))));
// Where this model's class codes put each class on the globe (GD: the globe files' folder)
export async function globeFiles(GD, code) {
  const lay = await fetchRetry(GD + `imagenet_${code}_classlayout.json`);
  if (!lay) throw new Error(`imagenet_${code}_classlayout.json: 404`);
  return { points: Float32Array.from(lay.points.flat()), n10: lay.neighbours10 };
}

// env, what the page gives the view:
//  - G (the lab), Q (the link's parameters), $ (element by id), GD (the globe files' folder), S100 (CSS px per tile at
//    100% zoom), blocked (classes left out), NG (the noise globe: noiseglobe.js).
//  - sh, the page's settings, read live: psi, soft, span (1, 2, 4 or 8), noiseSeed, NOISE, latRaw, convOnly, arrows
//    (the arrow keys held), screens (the screenfuls of tiles a store's fit tries, most first); wake() (keep frames
//    coming), idle (the page has been left alone), input (an input came moments ago), animating (a path is playing).
//  - ok() and fail(e): a tile made, or failed. refineOK(), refineReady() and refineFailed(e): the full FLUX.2 decoder,
//    when zoomed in and idle.
//  - level (5 to 8); mesh ({ g, nb, bk } from globework.js: the level's tiling, with g.anchorLevel, its cells'
//    neighbours and its cells by place); anchors(anchorLevel) -> a promise of another Morphing stop's { anchorOf,
//    anchorTri }; start ({ rot, radius }: the view to open at, or null).
//  - sizes (what its tile store holds: tiles.js's globeSizes for the level and the window) and screens (the screenfuls
//    those are for); sized() (the store was made again for a larger window); held() (the MiB of GPU memory the page's
//    views hold, this one included).
//  - pen: the page's path tool, offered each pointer first (down, move, up, cancel, hover, zoomed, edge, carry).
//  - spun(cs): the noise globe was spun while this view showed (cs: the classes turned).
//  - For the names and grid: labels (the page's labels.js object); atlas(dpr) (the page's atlas of the class names in
//    labels.js's 'globe' style: the last one finished, null while the first is being made; asked every frame, it steps
//    the job); tree (class-square.json's { nodes, paths }: the WordNet groups, or null); groupAtlas(dpr, key, texts)
//    (the page's atlas of these group names, key their texts joined, in labels.js's 'halo' style, or null until one
//    for them is made; asked every frame after atlas, it steps its job); atlasBusy() (a names atlas job is under way:
//    keep frames coming); boxes() (the overlays' boxes, CSS px in the map's area); depth(w, h) (a depth16unorm texture
//    of that size); fresh(cache, ...names) (the page's change counters: size, boxes, font, look); overlay(ctx, dpr)
//    (draws the path on #labels, clearing it, only while one is on it).
//  - files (the page's promise of this model's globeFiles, asked for at the start) and namer() (-> the page's
//    createNamer, built from them while the model loaded, or null): for the view the page opens with, on a globe link;
//    any other view fetches and builds its own.
export async function createGlobeView(env) {
  const { G, Q, $, GD, S100, blocked, sh, NG } = env,
    dev = G.device,
    LEVEL = env.level;
  const gone = new AbortController(); // destroy(): the view's listeners go with it
  let model = G.model,
    GF = await (env.files || globeFiles(GD, model)); // the model as asked for: G.model may change during the fetch

  // ---- the tiling ----
  // Morphing: anchors every 1, 2, 4 or 8 cells are the tiling's vertices 0 to 3 levels coarser. The mesh comes with
  // one stop's tables (g.anchorLevel); another stop's are swapped in (anchorsNow).
  const anchorLevel = () => anchorLevelAt(LEVEL, sh.span);
  const g = env.mesh.g,
    N = g.n;
  let gLevel = g.anchorLevel;
  const anchorTables = new Map([[gLevel, { anchorOf: g.anchorOf, anchorTri: g.anchorTri }]]);
  const rad = new Float32Array(N); // each cell's circumradius: the image is scaled so the cell fits it at any rotation
  const cellData = new Float32Array(N * 32); // per cell: centre + radius, then 6 corners (a pentagon repeats its last), 8 vec4
  for (let i = 0; i < N; i++) {
    const s = g.cellStart[i],
      k = g.cellStart[i + 1] - s;
    let r = 0;
    cellData.set(g.centres.subarray(3 * i, 3 * i + 3), i * 32);
    for (let j = 0; j < 6; j++) {
      const q = 3 * (s + Math.min(j, k - 1));
      cellData.set(g.corners.subarray(q, q + 3), i * 32 + 4 + 4 * j);
      r = Math.max(
        r,
        Math.hypot(
          g.corners[q] - g.centres[3 * i],
          g.corners[q + 1] - g.centres[3 * i + 1],
          g.corners[q + 2] - g.centres[3 * i + 2],
        ),
      );
    }
    rad[i] = r;
    cellData[i * 32 + 3] = r;
  }
  // The cells by place (globework.js: cellBuckets): a frame visits only those that can be on screen (cellsNear);
  // maxRad, for their margin.
  const BK = env.mesh.bk,
    near = new Int32Array(N),
    maxRad = rad.reduce((m, r) => Math.max(m, r), 0);

  const unit = (v) => {
    const r = Math.hypot(...v) || 1;
    return v.map((x) => x / r);
  };

  // Per tile: its class mix (cached per cell) and its z.
  let mixCache = new Array(N),
    knownMix = [];
  const centre = (i) => [g.centres[3 * i], g.centres[3 * i + 1], g.centres[3 * i + 2]];
  // As on the map, anchors: an anchor image (class mix, z) every 1, 2, 4 or 8 cells (the vertices of the tiling 0 to 3
  // levels coarser: Morphing), and each cell blends the 3 around it (anchorWeights): the class mix, and z, put back at
  // the typical length sqrt(Z). So a region's tiles morph from one sample to the next, and across a border into the next class.
  let ancMix = new Map(),
    ancZ = new Map();
  const anchorMix = (a) => {
    let m = ancMix.get(a);
    if (!m) {
      m = classMix(
        GF.points,
        centre(a),
        sh.soft,
        blocked,
        (GF.spacing ??= nearestSpacing(GF.points, blocked)),
      );
      ancMix.set(a, m);
    }
    return m;
  };
  const anchorZ = (a) => {
    let z = ancZ.get(a);
    if (!z) {
      z = gauss(Z, (sh.noiseSeed * 10243 + a) % 2147483647);
      ancZ.set(a, z);
    }
    return z;
  };
  const mixAt = (i) => {
    let m = mixCache[i];
    if (!m) {
      m = mixCache[i] = cellMix(g, i, anchorMix);
      knownMix.push(i);
    }
    return m;
  };
  function z0At(i) {
    const z = new Float32Array(Z);
    let s = 0;
    for (const [a, w] of anchorWeights(g, i)) {
      if (!w) continue;
      const n = anchorZ(a);
      for (let k = 0; k < Z; k++) z[k] += w * n[k];
    }
    for (let k = 0; k < Z; k++) s += z[k] * z[k];
    s = Math.sqrt(Z / s);
    for (let k = 0; k < Z; k++) z[k] *= s;
    return z;
  }
  // Each tile's z: its base z, with the noise globe's point for it when the noise globe is on (noiseglobe.js). qCache:
  // each cell's point of the noise field.
  let qCache = new Array(N);
  function tileInputs(i) {
    const mix = mixAt(i),
      q = (qCache[i] ??= NG.field(centre(i)));
    return { z: NG.z(z0At(i), mix, q), mix };
  }

  // A path's frame at any point p of the globe: as a tile's inputs, blended at p among the anchors round the cell
  // nearest p, so frames morph smoothly between cells.
  // the nearest cell by brute force over all cells (at most 30 frames a second); a spatial index if it ever costs too much
  function inputsAt(p) {
    let i = 0,
      best = -2;
    for (let k = 0; k < N; k++) {
      const d = g.centres[3 * k] * p[0] + g.centres[3 * k + 1] * p[1] + g.centres[3 * k + 2] * p[2];
      if (d > best) {
        best = d;
        i = k;
      }
    }
    const mix = {},
      z0 = new Float32Array(Z);
    let t = 0,
      s = 0;
    for (const [a, w] of anchorWeights(g, i, p, NB)) {
      if (!w) continue;
      const m = anchorMix(a),
        n = anchorZ(a);
      for (const c in m) {
        mix[c] = (mix[c] || 0) + w * m[c];
        t += w * m[c];
      }
      for (let k = 0; k < Z; k++) z0[k] += w * n[k];
    }
    for (const c in mix) {
      mix[c] /= t;
      if (mix[c] < 0.005) delete mix[c];
    }
    for (let k = 0; k < Z; k++) s += z0[k] * z0[k];
    s = Math.sqrt(Z / s);
    for (let k = 0; k < Z; k++) z0[k] *= s;
    return { z: NG.z(z0, mix, NG.field(p)), mix };
  }

  // ---- tile images: a store of GPU texture arrays at 16, 64, 128 and 256 px (tiles.js), all made here, once, at the
  // sizes env.sizes gives (at level 8 the smallest is 8 px). Every tile made keeps a copy at the smallest size (that tier,
  // TCELL, has a slot for every cell); 64, 128 and 256 px keep the most recently made (the oldest made is replaced
  // first, but not a cell in view: TS.onScreen). A cell draws from the largest it has that its size on screen needs
  // (the shader chooses, from the table), and only a tier that holds every cell in view (tierFor), or tiles in view
  // would be remade forever.
  // A tile is written to its slots by the store pass in the submit that makes it (a sink), and shown from them once
  // that submit is done: slots are taken before the call and committed at its fence.
  // A latent preview is stored in both colourings (Conv's and raw), so that the Conv switch makes none again: the one
  // showing when it is made goes to TCELL, the other to a last tier, TOTHER, at the smallest size, which holds the
  // 25,992 made most recently (globeSizes). The tiers index their cells through one table (tiles.js: tileTable, one
  // record a cell, its slot in each tier), whose bits say what TCELL shows: PREVIEW, a latent preview (else nothing, or
  // a decode), in its raw colouring if RAW, else Conv's; REFINED, the full FLUX.2 decoder's image. A cell's bits go
  // with its last slot. ----
  const MAXI = Math.ceil(N / 2) + 1024;
  let sizes = env.sizes;
  const TS = G.tiles.store(sizes.tiers, cellData.byteLength + 2 * MAXI * 16, {
    table: { entries: N, addr: cellAddr },
  }); // with the store: the cell, instance and morph buffers
  const TB = TS.table;
  let TIERS, TCELL, T32, RCELL, R32, CAPS; // TIERS: the five sizes [16/8, 32, 64, 128, 256]; RCELL/R32: raw previews
  const tiersNow = () => {
    TIERS = TS.tiers.slice(0, 5);
    [TCELL, T32] = TIERS;
    [, , , , , RCELL, R32] = TS.tiers;
    CAPS = TIERS.map((T, t) => (t ? T.cap : Infinity));
  };
  tiersNow();
  const PX = TIERS.map((T) => T.shape.px),
    TOP = PX.length - 1; // the sizes' px: the switch points (tierFor; the shader's copy below), fixed for the view; TOP: the largest's index
  const made = new Int32Array(N).fill(-1); // the epoch each cell's images were made for (-1: none)
  const ver = new Int32Array(N); // bumped when one cell's inputs change (its class's noise spun) without a new epoch
  let epoch = 0;
  function clearTiles() {
    TS.clear();
    made.fill(-1);
  } // and the table's records, bits and all
  // Where one cell's result goes: a fresh slot in each of these tiers, and a sink that stores to them only while the
  // cell's inputs are still the ones asked for. commit(): the result is in; its slots are shown (false: one was taken
  // again or cleared meanwhile, or nothing was stored, so the cell is not made). cancel(): the result is stale or
  // failed; its slots are free. srcs: the store pass's source for each tier (a preview's raw colouring is 1). late:
  // the slots are taken when the store pass is encoded (tiles.js: sink), not now.
  function place(cell, ep, v, tiers, srcs = [], late = false, tok = null) {
    let targets = null,
      used = null;
    const take = () => {
      used = typeof tiers === 'function' ? tiers() : tiers;
      return (targets = used.map((T, t) => T.target(T.take(cell), srcs[t] || 0)));
    };
    return {
      sink: G.tiles.sink(
        late ? take : take(),
        () => !dead && ep === epoch && v === ver[cell] && (!tok || !tok.stale),
      ),
      commit() {
        if (
          !targets ||
          !used ||
          !used.every((T, t) => !T.dead && T.owns(targets[t].slot, targets[t].gen))
        ) {
          this.cancel();
          return false;
        }
        let all = true;
        used.forEach((T, t) => {
          if (!T.commit(cell, targets[t].slot, targets[t].gen)) all = false;
        });
        sh.wake();
        return all;
      },
      cancel() {
        if (targets && used)
          used.forEach((T, t) => T.cancel(cell, targets[t].slot, targets[t].gen));
      },
    };
  }

  // ---- drawing ----
  const cv = $('globe'),
    lc = $('labels'),
    lctx = lc.getContext('2d'),
    wrap = $('wrap');
  const ctx = cv.getContext('webgpu'),
    fmtTex = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device: dev, format: fmtTex, alphaMode: 'opaque' });
  let dpr = 1,
    W = 0,
    H = 0;
  let cw = 0,
    ch = 0; // the canvas's CSS size
  let sizedAt = 0; // when the canvas last changed size: the store follows a larger window once it has kept one size (grow)
  // The canvases are shared by every level's view: only the one showing sizes them (show() does when it takes over),
  // and only when their size changes, since setting a canvas's size clears it.
  const resize = () => {
    dpr = devicePixelRatio || 1;
    cw = wrap.clientWidth;
    ch = wrap.clientHeight;
    const w = Math.round(cw * dpr),
      h = Math.round(ch * dpr);
    if (w !== W || h !== H) sizedAt = performance.now();
    W = w;
    H = h;
    if (cv.width !== w || cv.height !== h) {
      cv.width = lc.width = w;
      cv.height = lc.height = h;
    }
  };
  const watch = new ResizeObserver(() => {
    if (on) resize();
  });
  watch.observe(wrap);
  resize();
  const cellBuf = dev.createBuffer({
    size: cellData.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  dev.queue.writeBuffer(cellBuf, 0, cellData);
  // 16 bytes an instance, as globeSizes and the store's gpuMB count it, though only one u32 (its cell) is used
  const instBuf = dev.createBuffer({
    size: MAXI * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const uniBuf = dev.createBuffer({
    size: 224,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const morphBuf = dev.createBuffer({
    size: MAXI * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const shader = dev.createShaderModule({
    code: `
// rotation rows; sc = (px per unit x, y in clip units, device px per unit, 0); gr = the grid's row direction on screen and
// its cells' half width and half height (unit-sphere units); g = each tier's layout in the store (tiles.js: store.geom);
// t = the cells in view, the stale cells' dimming (tiles.js: staleDim's f) x 65535, -, the colouring wanted (1: raw);
// c = the sizes' slots (c[0..3]: 32, 64, 128 and 256 px)
struct U { r0: vec4f, r1: vec4f, r2: vec4f, sc: vec4f, gr: vec4f, g: array<vec4f, 7>, t: vec4u, c: vec4u };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(12) var<storage, read> morph: array<vec4f>;  // per instance: its brick place (x, y), how far reshaped, its row slide (+-1)
@group(0) @binding(1) var<storage, read> cells: array<vec4f>;
@group(0) @binding(2) var<storage, read> inst: array<u32>;     // per instance: its cell
@group(0) @binding(11) var<storage, read> tab: array<u32>;     // the store's tile table (tiles.js: tileTable, cellAddr: a record a cell)
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var t16: texture_2d_array<f32>;
@group(0) @binding(5) var t32: texture_2d_array<f32>;
@group(0) @binding(6) var t64: texture_2d_array<f32>;
@group(0) @binding(7) var t128: texture_2d_array<f32>;
@group(0) @binding(8) var t256: texture_2d_array<f32>;
@group(0) @binding(9) var rcell: texture_2d_array<f32>;        // smallest size raw latent preview
@group(0) @binding(10) var r32: texture_2d_array<f32>;         // 32 px raw latent preview
// ts: the tier and slot drawn, and a fade's other tier and slot, mixed in by w
struct O { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) ts: vec4u, @location(2) shade: f32, @location(3) @interpolate(flat) w: f32, @location(4) @interpolate(flat) st: u32 };  // st: STALE, STALE_OLD (bits 0, 1)
fn rot(p: vec3f) -> vec3f { return vec3f(dot(u.r0.xyz, p), dot(u.r1.xyz, p), dot(u.r2.xyz, p)); }
// globe.js's tierFor, its switch points the sizes' px (PX): inView > 0.8 cap, in whole numbers
fn tierFor(px: f32) -> u32 {
  var t = 0u; ${PX.slice(0, -1)
    .map((p, i) => `if (px > ${p}.0) { t = ${i + 1}u; }`)
    .join(' ')}
  while (t > 0u && u.t.x * 5u > u.c[t - 1u] * 4u) { t--; }
  return t;
}
// tiles.js's bandWeight, its band BAND: below the switch point at
fn bandWeight(s: f32, at: f32) -> f32 { let x = clamp(log(s / at) / log(${BAND}) + 1.0, 0.0, 1.0); return x * x * (3.0 - 2.0 * x); }
${tileChoiceCode}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O {
  let cell = inst[ii]; let b = cell * 8u; let r = cell * ${TB.rec}u; let c4 = cells[b]; let c = rot(c4.xyz);  // r: its table record
  // the size drawn: largest held up to tierFor(px), faded across BAND below 32/64/128 switch points.
  // Previews live in Conv (t16, t32) and raw (rcell, r32) so Conv toggles instantaneously at full 32 px.
  let fl = tab[r + 1u]; let px = 2.0 * c4.w * u.sc.z; let upT = tierFor(px * ${BAND});
  let pv = (fl & 1u) != 0u;
  let raw = pv && u.t.w != 0u && (tab[r + 7u] != 0u || tab[r + 8u] != 0u);
  let s0 = select(tab[r + 2u], tab[r + 7u], raw);
  let s1 = select(tab[r + 3u], tab[r + 8u], raw);
  let ch = tileChoice(array<u32, 5>(s0, s1, tab[r + 4u], tab[r + 5u], tab[r + 6u]), tierFor(px),
    vec4f(0.0, ${PX.slice(1, -1)
      .map((p, i) => `select(0.0, bandWeight(px, ${p}.0), upT >= ${i + 2}u)`)
      .join(', ')}), select(1u, 3u, pv));
  var o: O;
  if (ch.ok == 0u) { o.pos = vec4f(2.0, 2.0, 0.0, 1.0); return o; }  // nothing held: not drawn
  let ta = select(ch.a, ch.a + 5u, raw && ch.a < 2u);
  o.ts = vec4u(ta, ch.sa, ch.b, ch.sb); o.w = ch.w; o.st = (fl >> 4u) & 3u;
  let tri = vi / 3u; let k = vi % 3u;
  var q = c;
  if (k == 1u) { q = rot(cells[b + 1u + tri].xyz); }
  if (k == 2u) { q = rot(cells[b + 1u + (tri + 1u) % 6u].xyz); }
  // the tile's upright frame on the surface: its top towards the top of the screen
  var up = vec3f(0.0, 1.0, 0.0) - c.y * c;
  if (length(up) < 1e-4) { up = vec3f(0.0, 0.0, 1.0) - c.z * c; }
  up = normalize(up); let rt = cross(up, c); let d = q - c;
  var p = q.xy; var uv = vec2f(0.5) + vec2f(dot(d, rt), -dot(d, up)) / (2.0 * c4.w);
  // close in: the hexagon reshapes into its grid rectangle, in two phases, neither opening a gap. First (s1) it
  // flattens into a brick where the lattice puts it (m.xy): its corners lie between its neighbours (30, 90, 150...
  // degrees from the row direction); the four diagonal ones go to the brick's corners, the two across the row to its top
  // and bottom middles, and since every corner is shared by three cells that all send it to the same place, the cells
  // stay edge to edge (a brick wall). Then (s2) alternate rows slide a quarter cell (m.w: which way) along their now
  // straight seams, lining the columns up. The image goes to the whole brick (full width, cropped top and bottom).
  let m = morph[ii];
  if (m.z > 0.0) {
    let e = u.gr.xy; let f = vec2f(-e.y, e.x); let B = m.xy;
    let s1 = smoothstep(0.0, 1.0, clamp(2.0 * m.z, 0.0, 1.0)); let s2 = smoothstep(0.0, 1.0, clamp(2.0 * m.z - 1.0, 0.0, 1.0));
    var s = B;
    if (k != 0u) {
      let dd = q.xy - c.xy; let a = dot(dd, e) / max(length(dd), 1e-9); let sb = select(-1.0, 1.0, dot(dd, f) > 0.0);
      if (abs(a) < 0.25) { s = B + sb * u.gr.w * f; } else { s = B + sign(a) * u.gr.z * e + sb * u.gr.w * f; }
    }
    let uvs = vec2f(0.5) + vec2f(dot(s - B, e), -dot(s - B, f)) / (2.0 * u.gr.z);
    p = mix(p, s, s1) + s2 * m.w * 0.5 * u.gr.z * e; uv = mix(uv, uvs, s1);
  }
  o.pos = vec4f(p.x * u.sc.x, p.y * u.sc.y, 0.5, 1.0);
  o.uv = uv; o.shade = 0.55 + 0.45 * max(c.z, 0.0);
  return o;
}
${SAMPLE_WGSL}
// only the cell's own tier is read (an explicit level may be sampled in a branch): reading all four per pixel would
// take GPU time the tiles' work needs, most on a high-density screen. tileColor (tiles.js) takes up to 2 x 2 taps where
// a cell is drawn smaller than its stored size (far out, the limb); a cell fading between two sizes reads both.
fn cellColor(t: u32, slot: u32, uv: vec2f, fw: vec2f) -> vec4f {
  let g = u.g[t];
  if (t == 1u) { return tileColor(t32, smp, g, slot, uv, fw); }
  if (t == 2u) { return tileColor(t64, smp, g, slot, uv, fw); }
  if (t == 3u) { return tileColor(t128, smp, g, slot, uv, fw); }
  if (t == 4u) { return tileColor(t256, smp, g, slot, uv, fw); }
  if (t == 5u) { return tileColor(rcell, smp, g, slot, uv, fw); }
  if (t == 6u) { return tileColor(r32, smp, g, slot, uv, fw); }
  return tileColor(t16, smp, g, slot, uv, fw);
}
// A cell's mean colour: 4 x 4 single taps at fixed points across the whole tile. The points are the tile's, not the
// pixel's, so the mean holds still as the cell moves.
fn cellMean(t: u32, slot: u32) -> vec4f {
  var c = vec4f(0.0);
  for (var b = 0u; b < 4u; b++) { for (var a = 0u; a < 4u; a++) {
    c += cellColor(t, slot, (vec2f(f32(a), f32(b)) + 0.5) / 4.0, vec2f(0.0));
  } }
  return c / 16.0;
}
@fragment fn fs(i: O) -> @location(0) vec4f {
  let fw = fwidth(i.uv);
  var col = cellColor(i.ts.x, i.ts.y, i.uv, fw);
  if (i.w > 0.0) { col = mix(col, cellColor(i.ts.z, i.ts.w, i.uv, fw), i.w); }
  // A cell under 4 px across fades to its mean colour, all of it by 1.5 px: its picture there would only flicker (each
  // pixel a different texel from frame to frame), and its mean is what it looks like shrunk that far anyway.
  let fade = 1.0 - smoothstep(1.5, 4.0, 1.0 / max(max(fw.x, fw.y), 1e-6));
  if (fade > 0.0) {
    var mean = cellMean(i.ts.x, i.ts.y);
    if (i.w > 0.0) { mean = mix(mean, cellMean(i.ts.z, i.ts.w), i.w); }
    col = mix(col, mean, fade);
  }
  if (i.st != 0u) { return vec4f(staleDim(col.rgb, select(f32(u.t.y) / 65535.0, 1.0, i.st > 1u)) * i.shade, 1.0); }
  return vec4f(col.rgb * i.shade, 1.0);
}`,
  });
  const pipe = dev.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'vs' },
    fragment: { module: shader, entryPoint: 'fs', targets: [{ format: fmtTex }] },
    primitive: { topology: 'triangle-list' },
    multisample: { count: 4 },
  });
  // The tiles are drawn with 4x MSAA (resolved to the canvas): the cells' edges would otherwise crawl as they shrink
  // and move. The fragment shader still runs once a pixel; the texture follows the canvas's size.
  let msaa = null;
  const msaaView = (w, h) => {
    if (!msaa || msaa.width !== w || msaa.height !== h) {
      if (msaa) msaa.destroy();
      msaa = dev.createTexture({ size: [w, h], format: fmtTex, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    return msaa.createView();
  };
  const smp = dev.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  // The store's textures are bound again whenever it has made any anew (grow: a larger window).
  let bind = null;
  function rebind() {
    tiersNow();
    bind = dev.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniBuf } },
        { binding: 1, resource: { buffer: cellBuf } },
        { binding: 2, resource: { buffer: instBuf } },
        { binding: 3, resource: smp },
        ...TIERS.map((T, t) => ({ binding: 4 + t, resource: T.view() })),
        { binding: 9, resource: RCELL.view() },
        { binding: 10, resource: R32.view() },
        { binding: 11, resource: { buffer: TS.tableBuffer } },
        { binding: 12, resource: { buffer: morphBuf } },
      ],
    });
  }
  rebind();
  // A window made larger: once it has kept one size for 500 ms (dragging a window's edge is no input to the page) and
  // the page is still, a tier that the new size asks more slots of than it has is made again: two screenfuls, else one,
  // else as it was. Only the 64, 128 and 256 px tiers depend on the window, so every cell keeps its 16 px copy, and the
  // cells in view are decoded again. A smaller window changes nothing. If no build fits at all, the tiers that failed
  // are let go (shed: no failed texture stays bound) and the size is not recorded, so the next change of the window's
  // size tries again (grewAt: not every frame until then).
  let sizedW = W,
    sizedH = H,
    growing = false,
    growP = null,
    grewAt = -1,
    screens = env.screens || 2; // sizedW, sizedH: the largest window the store was sized for
  // force (the page's Use more GPU memory switched: refit): every try of sh.screens, smaller than what is held too
  async function grow(force = false) {
    if (growP) {
      if (!force) return growP;
      await growP.catch(() => {});
      if (dead) return;
    }
    const run = (async () => {
      growing = true;
      const w = W,
        h = H,
        at = sizedAt;
      try {
        if (dead) return;
        let fit = true;
        const sizesAt = (n) => ({
          ...globeSizes({
            level: LEVEL,
            W: w,
            H: h,
            screens: n,
            budgetMB: G.caps.budgetMB,
            memGB: G.caps.memGB,
            small: G.caps.small,
          }),
          screens: n,
        });
        const more = (z) => z.tiers.some((t, i) => t.slots > TS.tiers[i].cap);
        const tries = sh.screens.map(sizesAt).filter((z) => force || more(z));
        if (tries.length) {
          tries.push({ ...sizes, screens });
          // each try binds what it made at once (a frame may be drawn before the check comes back); the memory is
          // checked beside what the page's other views hold (the other levels kept)
          fit = await G.caps.fit(
            tries.map((z) => ({
              mib: z.mib,
              make: () => {
                if (dead) return [];
                const fresh = TS.resize(z.tiers);
                rebind();
                return fresh;
              },
            })),
            (fresh) => {
              for (const T of fresh) T.bad = true;
            },
            Math.max(0, env.held() - TS.gpuMB),
          );
          if (dead) {
            TS.destroy();
            return;
          }
          if (fit) {
            sizes = tries[fit.index];
            screens = sizes.screens;
          } else if (TS.shed()) rebind();
          env.sized();
        }
        if (fit) {
          sizedW = Math.max(sizedW, w);
          sizedH = Math.max(sizedH, h);
        } else grewAt = at;
      } finally {
        growing = false;
        if (growP === run) growP = null;
      }
    })();
    return (growP = run);
  }

  // ---- view: rotation (3x3, rows) and zoom (CSS px per unit radius) ----
  const facing = (zr) => {
    // a rotation (rows) that brings unit vector zr to the front, upright
    const a = Math.abs(zr[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const xr = unit([
      a[1] * zr[2] - a[2] * zr[1],
      a[2] * zr[0] - a[0] * zr[2],
      a[0] * zr[1] - a[1] * zr[0],
    ]);
    return [
      ...xr,
      zr[1] * xr[2] - zr[2] * xr[1],
      zr[2] * xr[0] - zr[0] * xr[2],
      zr[0] * xr[1] - zr[1] * xr[0],
      ...zr,
    ];
  };
  // Start as the map does: at the golden retriever, at the map's starting zoom (S100 CSS px per tile), unless the link
  // gives rot= or zoom=.
  const gr = G.names.indexOf('golden retriever');
  let Rm = facing([GF.points[3 * gr], GF.points[3 * gr + 1], GF.points[3 * gr + 2]]);
  if (Q.has('rot')) {
    const tok = Q.get('rot').split(',');
    const r = tok.length === 9 && tok.every((x) => x.trim() !== '') ? tok.map(Number) : null;
    if (r && r.every(Number.isFinite)) {
      const n0 = Math.hypot(r[0], r[1], r[2]);
      if (n0 > 1e-6) {
        const r0 = [r[0] / n0, r[1] / n0, r[2] / n0],
          d = r[3] * r0[0] + r[4] * r0[1] + r[5] * r0[2],
          r1u = [r[3] - d * r0[0], r[4] - d * r0[1], r[5] - d * r0[2]],
          n1 = Math.hypot(...r1u);
        if (n1 > 1e-6) {
          const r1 = r1u.map((x) => x / n1);
          Rm = [
            ...r0,
            ...r1,
            r0[1] * r1[2] - r0[2] * r1[1],
            r0[2] * r1[0] - r0[0] * r1[2],
            r0[0] * r1[1] - r0[1] * r1[0],
          ];
        }
      }
    }
  }
  const fitR = () => 0.42 * Math.min(wrap.clientWidth, wrap.clientHeight);
  const meanRad = rad.reduce((s, x) => s + x, 0) / N;
  const maxZoom = () => 300 / (2 * meanRad); // a tile ~300 CSS px across
  const qZoom = +Q.get('zoom');
  const startZoom =
    (Q.get('layout') === 'globe' && Number.isFinite(qZoom) && qZoom > 0 ? qZoom : S100) /
    (2 * meanRad);
  let zoom = fitR() > 0 ? clamp(startZoom, fitR() * 0.5, maxZoom()) : startZoom,
    zoomGoal = zoom,
    lastFrame = performance.now();
  // A level chosen from another level's view opens where that one was: the same rotation and the same radius on
  // screen (within this level's zoom range), so the same classes are in view with more or fewer tiles.
  const moveTo = (at) => {
    Rm = at.rot.slice();
    zoom = zoomGoal = clamp(at.radius, fitR() * 0.5, maxZoom());
  };
  if (env.start) moveTo(env.start);
  const mul = (A, B) =>
    [0, 1, 2].flatMap((i) =>
      [0, 1, 2].map((j) => A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]),
    );
  function turn(ax, ay) {
    // rotate the globe: ax about the screen's vertical axis, ay about its horizontal axis
    const cy = Math.cos(ax),
      sy = Math.sin(ax),
      cx = Math.cos(ay),
      sx = Math.sin(ay);
    Rm = mul(mul([1, 0, 0, 0, cx, -sx, 0, sx, cx], [cy, 0, sy, 0, 1, 0, -sy, 0, cy]), Rm);
    // re-orthonormalise now and then against drift
    const r0 = unit(Rm.slice(0, 3)),
      r1u = Rm.slice(3, 6),
      d = r1u.reduce((s, x, i) => s + x * r0[i], 0),
      r1 = unit(r1u.map((x, i) => x - d * r0[i]));
    const r2 = [
      r0[1] * r1[2] - r0[2] * r1[1],
      r0[2] * r1[0] - r0[0] * r1[2],
      r0[0] * r1[1] - r0[1] * r1[0],
    ];
    Rm = [...r0, ...r1, ...r2];
  }
  // A flick, as on the map: the drag's velocity (smoothed, px/s) carries on after the release and dies away (e^-4t);
  // a release more than 80 ms after the last move does not fling. apply(dx, dy) moves by pixels.
  function flinger(apply) {
    let vx = 0,
      vy = 0,
      t = 0,
      on = false,
      last = 0;
    return {
      down() {
        vx = vy = 0;
        on = false;
        t = performance.now();
      },
      move(dx, dy) {
        const now = performance.now(),
          dt = Math.max(1, now - t) / 1000;
        vx = 0.8 * vx + (0.2 * dx) / dt;
        vy = 0.8 * vy + (0.2 * dy) / dt;
        t = now;
      },
      up() {
        on = performance.now() - t <= 80 && Math.hypot(vx, vy) > 30;
        last = performance.now();
      },
      get on() {
        return on;
      },
      step() {
        const now = performance.now(),
          dt = Math.min(0.05, (now - last) / 1000);
        last = now;
        if (!on) return;
        apply(vx * dt, vy * dt);
        const k = Math.exp(-4 * dt);
        vx *= k;
        vy *= k;
        if (Math.hypot(vx, vy) < 4) on = false;
      },
    };
  }
  const globeFling = flinger((dx, dy) => turn(dx / zoom, dy / zoom));
  const pointers = new Map();
  // The page's path tool is offered each pointer first (env.pen: Draw mode, or a drag on the path's dot); one it
  // takes draws or scrubs, and does not turn the globe. Positions for it are CSS px within the canvas.
  // Every level's view listens on the one canvas: each listener returns at once unless its view is the one showing.
  let penId = null,
    penAt = [0, 0];
  const at = (e) => {
    const r = cv.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  cv.addEventListener(
    'pointerdown',
    (e) => {
      if (!on || e.button) return; // only the main button (or a touch), as on the flat maps
      cv.setPointerCapture(e.pointerId);
      if (penId !== null) {
        env.pen.cancel();
        pointers.set(penId, penAt);
        penId = null;
      } // a second finger: the stroke ends and the two pinch, as on the flat maps
      else if (!pointers.size && env.pen.down(...at(e), e)) {
        penId = e.pointerId;
        penAt = [e.clientX, e.clientY];
        return;
      }
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      cv.classList.add('drag');
      globeFling.down();
    },
    { signal: gone.signal },
  );
  cv.addEventListener(
    'pointermove',
    (e) => {
      if (!on) return;
      if (e.pointerId === penId) {
        penAt = [e.clientX, e.clientY];
        env.pen.move(...at(e), e);
        return;
      }
      const p = pointers.get(e.pointerId);
      if (!p) {
        env.pen.hover(...at(e));
        return;
      }
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()],
          d0 = Math.hypot(a[0] - b[0], a[1] - b[1]);
        pointers.set(e.pointerId, [e.clientX, e.clientY]);
        const [c, dd] = [...pointers.values()],
          d1 = Math.hypot(c[0] - dd[0], c[1] - dd[1]);
        if (d0 > 0) {
          G.sched.moved();
          zoom = zoomGoal = clamp((zoom * d1) / d0, fitR() * 0.5, maxZoom());
        }
        globeFling.down();
        return; // a pinch does not fling
      }
      if (pointers.size !== 1) return;
      const dx = e.clientX - p[0],
        dy = e.clientY - p[1];
      G.sched.moved();
      turn(dx / zoom, dy / zoom);
      globeFling.move(dx, dy);
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
    },
    { signal: gone.signal },
  );
  const up = (e) => {
    if (!on) return;
    if (e.pointerId === penId) {
      penId = null;
      env.pen.up(e);
      return;
    }
    if (!pointers.delete(e.pointerId)) return;
    if (!pointers.size) {
      cv.classList.remove('drag');
      globeFling.up();
    }
  };
  const cancel = (e) => {
    if (!on) return;
    if (e.pointerId === penId) {
      penId = null;
      env.pen.cancel();
      return;
    }
    if (!pointers.delete(e.pointerId)) return;
    globeFling.down();
    if (!pointers.size) cv.classList.remove('drag');
  };
  cv.addEventListener('pointerup', up, { signal: gone.signal });
  cv.addEventListener('pointercancel', cancel, { signal: gone.signal });
  // The wheel sets a goal; the frame glides the zoom there (time constant 0.1 s), so a notch is a short glide, not a jump.
  cv.addEventListener(
    'wheel',
    (e) => {
      if (!on) return;
      e.preventDefault();
      G.sched.moved();
      env.pen.zoomed();
      zoomGoal = clamp(
        zoomGoal * Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)),
        fitR() * 0.5,
        maxZoom(),
      );
    },
    { passive: false, signal: gone.signal },
  );

  // ---- generation: the tiles in view that lack an image for this epoch (or a large enough one), nearest the centre
  // first, as many in flight as the lab has slots ----
  // As on the map: a cell showing nothing gets its latent preview first (G.preview, 32 px, kept on the GPU for its
  // decode), then is decoded; previews and decodes each have their own slots, and both go nearest the centre first.
  let inflight = 0,
    inflightP = 0,
    madeN = 0,
    madeFlux = 0,
    previewsN = 0,
    genN = 0,
    remadeN = 0,
    want = [],
    on = false,
    looping = false; // genN: generator passes for this view's own tiles
  let left = 0,
    leftP = 0,
    busy = 0,
    busyP = 0; // for the readout: in view still to decode, still to preview; the stages' clocks
  const pending = new Map();
  // rePv: cells whose latent preview is made again (Conv was switched, and the colouring now wanted is no longer
  // held: the frame says which). REFINED (the table's bit): cells whose image is the full FLUX.2 decoder's. When the
  // view is close in (env.refineOK), the tiles in view are made again with the full decoder, nearest the centre first,
  // one at a time, as on the flat maps.
  const rePv = new Set();
  let refining = false,
    refinedN = 0,
    refAt = null; // refAt: the tile being refined
  // Conv alone: a cell's latent preview is all it gets, so it is made again whenever its inputs change. pvFor: the
  // epoch each cell's preview was made for. needPv: the cell needs a latent preview (first, or again).
  const pvFor = new Int32Array(N).fill(-1);
  // needOf: the size each cell in view was last asked for (tierFor: an index into TIERS), which says how deep its decode
  // goes (lab.js: depthFor), as on the flat maps. byDepth: decodes made to each depth, for the readout.
  const needOf = new Int8Array(N),
    byDepth = {};
  const needPv = (i) =>
    !TCELL.has(i) || rePv.has(i) || (sh.convOnly && made[i] !== epoch && pvFor[i] !== epoch);
  // old: the cell shows an image made for older settings (a decode, or with Conv alone a latent), so it is made again before
  // any cell that has nothing (scan: first in want; nextCell: nothing behind it starts while it cannot)
  const old = (i) =>
    !!TB.words[i * TB.rec] &&
    made[i] !== epoch &&
    (sh.convOnly ? needPv(i) : !TB.flagOf(i, PREVIEW));
  function refine(cells) {
    const cell = cells.find((c) => made[c] === epoch && !TB.flagOf(c, REFINED));
    if (cell === undefined) return null;
    refining = true;
    const ep = epoch,
      v = ver[cell],
      at = (refAt = { cell, ep, v }); // at.stale: FLUX.2 was turned off (unrefine)
    const keep = `g${LEVEL}:${cell}:${v}`; // makeCell's id for the cell: its latent, if it is still kept
    let p = null; // where its image goes (place), once the decoder is ready
    return {
      kind: 'slice',
      pause: () => G.fullPause(),
      resume: () => G.fullResume(),
      run: () => {
        G.fullResume();
        const ctx = G.sched.context; // this job, taken now: generate is called later, outside run() (lab.js: generate)
        return (
          env
            .refineReady()
            // late: a refine may be held for as long as the page is in use, so its slots are taken when its image is stored
            .then(() => {
              if (dead || ep !== epoch || v !== ver[cell] || at.stale || !env.refineOK())
                return null;
              const { z, mix } = tileInputs(cell);
              p = place(cell, ep, v, () => TIERS, [], true, at);
              return G.generate(
                z,
                Float32Array.from(G.classVec(mix)),
                sh.NOISE,
                'flux2',
                keep,
                p.sink,
                undefined,
                ctx,
              );
            })
            .then((r) => {
              if (!r) return;
              if (r.gen) genN++;
              if (dead || ep !== epoch || v !== ver[cell] || at.stale) p.cancel();
              else if (p.commit()) {
                TB.flag(cell, PREVIEW | RAW | STALE | STALE_OLD, false);
                TB.flag(cell, REFINED, true);
                RCELL.drop(cell);
                R32.drop(cell);
                refinedN++;
              }
            })
            .catch((e) => {
              if (p) p.cancel();
              if (e.message !== 'cancelled') env.refineFailed(e);
            })
            .finally(() => {
              refining = false;
            })
        );
      },
    };
  }
  // The globe's tiles, as a source of the scheduler (sched.js), which decides how many may be in flight: the next
  // cell (or adaptive batch of cells) of `want` that may start now (can.preview: a latent may; can.image: a decode).
  let waveN = 0,
    waveEp = -1;
  function nextCell(can) {
    if (!on || sh.sliderBusy || sh.switching || (!can.preview && !can.image)) return null;
    if (waveEp !== epoch) {
      waveEp = epoch;
      waveN = 0;
    }
    const flux = G.options.decoder === 'flux2',
      fluxMs = flux ? G.rates.msPer('flux2') || 0 : 0,
      fluxLim =
        flux &&
        ((G.sched.stillScale ?? 1) < 0.7 ||
          G.sched.level < 0.6 ||
          (fluxMs > 0 && fluxMs > 180) ||
          (G.caps.budgetMB != null && G.caps.budgetMB < 1024))
          ? 1
          : 2,
      fluxBusy = flux && inflight >= fluxLim,
      panning = pointers.size > 0 || globeFling.on || sh.arrows.size > 0,
      zooming = !panning && Math.abs(zoomGoal / zoom - 1) > 0.012;
    for (let k = 0; k < want.length; ) {
      const cell = want[k];
      if (pending.has(cell)) {
        want.splice(k, 1);
        continue;
      }
      const pv = !!G.preview && needPv(cell);
      if (!pv && sh.convOnly) {
        want.splice(k, 1);
        continue;
      } // Conv alone: the latents are all there is
      if (pv ? !can.preview : !can.image || fluxBusy) {
        // When FLUX.2 is idle and ready for its next decode, don't stall it behind an in-flight preview batch (unless
        // this cell is an old stale tile that must replace before fresh work); never skip stale old tiles to paint
        // fresh empty cells outside the generated region.
        if (pv ? !(flux && can.image && !fluxBusy && !old(cell)) : old(cell)) return null;
        k++;
        continue;
      }
      want.splice(k, 1);
      const tok0 = { stale: false };
      pending.set(cell, tok0);
      const d0 = pv ? 32 : G.depthFor(TIERS[needOf[cell]].shape.px);
      const keep0 = G.preview ? `g${LEVEL}:${cell}:${ver[cell]}` : undefined,
        kept0 = keep0 !== undefined && G.hasLatent(keep0);
      const activeTiers = pv ? [TCELL, T32, RCELL, R32] : TIERS.filter((T) => T.shape.px <= d0),
        minSlots = activeTiers.reduce((m, T) => Math.min(m, T.shape.cap), 256);
      const bMax = Math.min(
        minSlots,
        G.runtimeBatchCap({
          kind: pv ? 'preview' : 'image',
          depth: d0,
          moving: panning,
          fastMove: panning && (panSpeed > 420 || panCellSpeed > 28),
          zooming,
          waveN,
          kept: kept0,
        }),
      );
      const batch = [{ cell, tok: tok0 }];
      if (bMax > 1) {
        const isOld0 = old(cell);
        // Look ahead across a bounded spherical window (4 * bMax) to assemble full compatible batches when previews,
        // kept-latent decodes, or cells straddling geodesic tier thresholds interleave at similar distances.
        let m = k,
          lookEnd = Math.min(want.length, k + Math.max(16, 4 * bMax));
        while (batch.length < bMax && m < lookEnd) {
          const nc = want[m];
          if (pending.has(nc)) {
            want.splice(m, 1);
            lookEnd--;
            continue;
          }
          const nisOld = old(nc);
          if (nisOld !== isOld0) {
            if (isOld0) break;
            m++;
            continue;
          }
          const npv = !!G.preview && needPv(nc);
          if (!npv && sh.convOnly) {
            want.splice(m, 1);
            lookEnd--;
            continue;
          }
          const nkeep = G.preview ? `g${LEVEL}:${nc}:${ver[nc]}` : undefined;
          if (
            npv !== pv ||
            (!pv && G.depthFor(TIERS[needOf[nc]].shape.px) !== d0) ||
            (nkeep !== undefined && G.hasLatent(nkeep)) !== kept0
          ) {
            m++;
            continue;
          }
          want.splice(m, 1);
          lookEnd--;
          const ntok = { stale: false };
          pending.set(nc, ntok);
          batch.push({ cell: nc, tok: ntok });
        }
      }
      waveN += batch.length;
      return { kind: pv ? 'preview' : 'image', n: batch.length, run: () => makeCells(batch, pv, d0) };
    }
    return null;
  }
  const classPool = [];
  // A latent preview goes to [TCELL, T32] (Conv, source 0) and [RCELL, R32] (raw, source 1), matching the flat map;
  // a decode goes to every size up to its depth d and drops larger sizes + raw previews. Shown from the moment the
  // store pass is encoded: the GPU runs submits in order, so every frame drawn after draws the stored image.
  // Look-ahead (noiseglobe.js: warmer), as on the flat maps: the head of want, as it is when each task runs. A cell
  // whose latent is kept needs no inputs. A cell in flight is no longer in want, and its work computes its inputs only
  // in its first step(), which can come after the look-ahead's first task: neighbouring cells of one blend often share
  // a cache key (mixes equal to 1/1000), and the later cell's mix may then be the one the entry is computed from.
  // Harmless (a rounding-level difference, and the cells and the noise globe read the same entry), but not identical
  // to a fill without the look-ahead.
  const warmAhead = NG.warmer(
    (m) => {
      if (!on || m >= want.length) return undefined;
      const c = want[m];
      return pending.has(c) || (G.preview && G.hasLatent(`g${LEVEL}:${c}:${ver[c]}`)) ? null : c;
    },
    (m) => mixAt(want[m]),
  );
  function makeCells(batch, pv, d) {
    const B = batch.length;
    warmAhead(epoch); // the next works' noise directions, while the GPU runs this one
    if (pv) inflightP += B;
    else inflight += B;
    const ep = epoch,
      dec = G.options.decoder,
      sizes = pv ? null : TIERS.filter((T) => T.shape.px <= d);
    let cSlab = classPool.pop(),
      pvDone = null;
    if (!cSlab || cSlab.length < B * 64) cSlab = new Float32Array(Math.max(32, B) * 64);
    const releasePv = () => {
      if (!pvDone) return;
      const list = pvDone;
      pvDone = null;
      let released = 0;
      for (let k = 0; k < list.length; k++) {
        const r = list[k];
        if (pending.get(r.cell) === r.tok) {
          pending.delete(r.cell);
          released++;
        }
      }
      if (released) {
        if (ep === epoch && !sh.convOnly) pvReady = true;
        sh.wake();
        pump();
      }
    };
    const items = batch.map(({ cell, tok }, bi) => {
      if (!pv && made[cell] === ep) remadeN++;
      // keep carries ver (so a stale latent is never decoded) and level (shared across globe levels)
      const v = ver[cell],
        keep = G.preview ? `g${LEVEL}:${cell}:${v}` : undefined;
      // Compute tileInputs + classVec lazily so kept-latent decodes skip ~50% of CPU input work
      const inputs = () => {
        const { z, mix } = tileInputs(cell),
          c = cSlab.subarray(bi * 64, (bi + 1) * 64);
        c.set(G.classVec(mix));
        return { z, c };
      };
      const p = pv
        ? place(cell, ep, v, [TCELL, T32, RCELL, R32], [0, 0, 1, 1], false, tok)
        : place(cell, ep, v, sizes, [], false, tok);
      const rec = { cell, v, tok, p, shown: false };
      const show = () => {
        if (pv) {
          if (made[cell] === ep || !p.commit()) return false;
          for (const T of TIERS) if (T !== TCELL && T !== T32) T.drop(cell);
          TB.flag(cell, REFINED | RAW | STALE | STALE_OLD, false);
          TB.flag(cell, PREVIEW, true); // after commit; shader selects Conv or raw via u.t.w
          pvFor[cell] = ep;
          rePv.delete(cell);
          return true;
        }
        if (!p.commit()) return false;
        TB.flag(cell, PREVIEW | RAW | REFINED | STALE | STALE_OLD, false);
        if (dec === 'flux2') TB.flag(cell, REFINED, true);
        RCELL.drop(cell);
        R32.drop(cell);
        for (const T of TIERS) if (T.shape.px > d) T.drop(cell);
        made[cell] = ep;
        return true;
      };
      rec.sink = {
        live: p.sink.live,
        encode(e, srcs, stamp) {
          const ok = p.sink.encode(e, srcs, stamp);
          if (ok)
            G.tiles.defer(() => {
              rec.shown = show();
              if (pv && rec.shown) {
                if (!pvDone) {
                  pvDone = [rec];
                  Promise.resolve().then(releasePv);
                } else pvDone.push(rec);
              }
            });
          return ok;
        },
      };
      return { inputs, keepId: keep, sink: rec.sink, rec };
    });
    const run =
      B === 1
        ? pv
          ? G.preview(items[0].inputs, null, sh.NOISE, items[0].keepId, items[0].sink)
          : G.generate(items[0].inputs, null, sh.NOISE, undefined, items[0].keepId, items[0].sink, d)
        : pv
          ? G.previewBatch(items, sh.NOISE)
          : G.generateBatch(items, sh.NOISE, d);
    return run
      .then((r) => {
        env.ok();
        if (r.gen) genN += B === 1 ? 1 : r.batch || B;
        for (const { rec } of items) {
          if (!rec.shown) rec.p.cancel();
          if (ep !== epoch || rec.v !== ver[rec.cell] || rec.tok.stale || !rec.shown) continue;
          if (pv) previewsN++;
          else {
            madeN++;
            byDepth[d] = (byDepth[d] || 0) + 1;
            if (dec === 'flux2') madeFlux++;
          }
        }
      })
      .catch((e) => {
        for (const { rec } of items) if (!rec.shown) rec.p.cancel();
        env.fail(e);
      })
      .finally(() => {
        if (classPool.length < 8) classPool.push(cSlab);
        for (const { rec } of items) {
          if (pending.get(rec.cell) === rec.tok) pending.delete(rec.cell);
        }
        if (pv) inflightP -= B;
        else inflight -= B;
      });
  }
  const unTiles = G.sched.source({ name: 'globe', priority: 1, next: nextCell }); // destroy() takes both sources out again
  function pump() {
    G.sched.poke();
  }
  // Refining as a source: refCells, the cells in view nearest the centre first, is set each frame (null: not now).
  let refCells = null;
  const unRefine = G.sched.source({
    name: 'globe refine',
    priority: 3,
    next: (can) => (can.slice && on && !refining && refCells ? refine(refCells) : null),
  });
  // keepFull: the change does not alter the full FLUX.2 decoder's images, so the cells it made stay as they are.
  // dim: the change alters what is generated, so the others' decoded images show dimmed (STALE, fading in over 200 ms
  // from now; one already stale stays fully dimmed: STALE_OLD), as on the flat maps; a decoder or precision change dims
  // none, and a cell showing only its latent (never decoded) is never dimmed.
  let dimAt = -1e9;
  function cancelInflight() {
    for (const tok of pending.values()) tok.stale = true;
    pending.clear();
    want = [];
    refCells = null;
    if (refAt) refAt.stale = true;
    if (refining) G.fullCancel();
    scanAt = -1e9;
    scannedCh = -1;
    pvReady = false;
    cellTrail.length = 0;
    lastTrailAt = -1e9;
  }
  function reset(keepLat = false) {
    epoch++;
    cancelInflight();
    clearTiles();
    pvFor.fill(-1);
    rePv.clear();
    if (!keepLat) G.dropLatents(true); // preserve noise globe 'ng' latent pool
    recull = true;
    sh.wake();
  }
  // keepLat: the inputs are unchanged (a decoder change), so the kept latents stay (the lab drops them on a generator change)
  function remake(keepFull = false, dim = !keepFull, keepLat = false) {
    // new inputs: every tile is made again; old images show until replaced
    epoch++;
    cancelInflight();
    if (!keepLat) G.dropLatents(true); // preserve noise globe 'ng' latent pool
    rePv.clear();
    if (dim) dimAt = performance.now();
    for (let c = 0; c < N; c++) {
      if (!TB.words[c * TB.rec]) continue; // no record: nothing held
      if (TB.flagOf(c, REFINED)) {
        if (keepFull) {
          made[c] = epoch;
          continue;
        }
        TB.flag(c, REFINED, false);
      }
      if (!dim || TB.flagOf(c, PREVIEW)) continue;
      if (TB.flagOf(c, STALE)) TB.flag(c, STALE_OLD, true);
      TB.flag(c, STALE, true);
    }
    sh.wake();
  }
  // FLUX.2 off: the cells it refined count as not made, so TAEF2 decodes them again (old); each shows its refined
  // image till then
  function unrefine() {
    if (refAt) refAt.stale = true;
    if (refining) G.fullCancel();
    for (let c = 0; c < N; c++)
      if (TB.words[c * TB.rec] && TB.flagOf(c, REFINED)) {
        TB.flag(c, REFINED, false);
        made[c] = -1;
      }
    scanAt = -1e9; // what to make, worked out again
    scannedCh = -1;
    sh.wake();
  }
  let stale = 0,
    madeCells = 0; // the last spin: cells holding its classes, of all cells with inputs so far
  function remakeClasses(cs) {
    // these classes' noise turned: only the cells holding them are made again
    stale = 0;
    madeCells = 0;
    const cset = new Set(cs);
    for (const i of knownMix) {
      const m = mixCache[i];
      if (!m) continue;
      madeCells++;
      let hit = false;
      for (const c in m)
        if (cset.has(+c)) {
          hit = true;
          break;
        }
      if (!hit) continue;
      G.dropLatent(`g${LEVEL}:${i}:${ver[i]}`);
      ver[i]++;
      made[i] = -1;
      pvFor[i] = -1;
      stale++;
      TB.flag(i, REFINED, false);
      const tok = pending.get(i);
      if (tok) {
        tok.stale = true;
        pending.delete(i);
      }
      if (refining && refAt && refAt.cell === i) {
        refAt.stale = true;
        G.fullCancel();
      }
    }
    want = [];
    scanAt = -1e9;
    scannedCh = -1;
    pvReady = false;
    sh.wake();
  }

  // ---- the frame ----
  // The shader chooses each cell's size from the table (vs), so the frame does no per-cell work of its own:
  // cull() lists the cells that can show (the instances, one cell each) only when the view changed, and stamps them
  // (onView: the store's rings keep their slots, TS.onScreen); scan() works out what to make, from that list and the
  // table, after each cull and otherwise every 150 ms, or sooner when `want` runs short.
  const inst = new Uint32Array(MAXI),
    dist = new Float32Array(MAXI),
    onView = new Int32Array(N).fill(-1);
  let n = 0,
    drawn = 0,
    inView = 0,
    centreCell = -1,
    cullNo = 0,
    culls = 0,
    recull = true,
    scanAt = -1e9,
    scanPending = false,
    pvReady = false,
    scannedCh = -1,
    scannedVer = -1,
    scannedEp = -1,
    scannedConv = false,
    scannedRaw = false,
    scannedRef = false,
    sizesNow = null; // sizesNow: the last scan's, __globe.sizes
  const seen = new Float64Array(13); // what the last cull saw: Rm, S, W, H, morphT
  const onScreen = (cell) => onView[cell] === cullNo;
  // Close in, the cells reshape into a rectangular grid (gridTargets): fully from 200 CSS px tiles, not at all under 110,
  // smoothly between. gst keeps the cells' grid places from frame to frame.
  const NB = env.mesh.nb,
    morphArr = new Float32Array(MAXI * 4);
  let gst = {},
    morphT = 0,
    gridded = 0,
    grid = [1, 0, 0, 0], // grid: the uniform's gr
    morphDirty = true, // true when morphBuf needs re-uploading zeros on morphT === 0
    morphZeroTo = 0, // number of instances already zeroed in morphBuf
    wholeGlobe = false; // true when the last cull held the entire unclipped front hemisphere (pure zoom needs no recull)
  const smooth = (x) => {
    const t = clamp(x, 0, 1);
    return t * t * (3 - 2 * t);
  };
  let frames = 0,
    presents = 0,
    drawnAt = -1e9,
    drawnCh = -1; // frames run and presented on the canvas (for the tests); the last drawn: when, its change count
  const WANT = 1024,
    candD = new Float64Array(WANT), // (old cells' keys get a -1e-9 tie-break)
    candI = new Int32Array(WANT),
    QWANT = 160,
    QVISIT = 2048,
    bfsSeen = new Int32Array(N),
    bfsQ = new Int32Array(QVISIT),
    bfsRing = new Uint16Array(QVISIT),
    trailQ = new Int32Array(QVISIT);
  const TRAIL_MS = 700,
    TRAIL_MAX_CELLS = 220,
    cellTrail = [];
  let bfsNo = 0,
    lastTrailAt = -1e9,
    panSpeed = 0, // smoothed screen-space pan velocity (CSS px/s)
    panCellSpeed = 0; // instantaneous/smoothed cell velocity (cells/s)
  function recordCellTrail(now, active) {
    if (active) lastTrailAt = now;
    if (!active && now - lastTrailAt > 150) {
      cellTrail.length = 0;
      return;
    }
    if (!active || centreCell < 0) return;
    const prev = cellTrail.length ? cellTrail[cellTrail.length - 1] : null;
    if (!prev) {
      cellTrail.push({ c: centreCell, t: now });
    } else if (prev.c === centreCell) {
      prev.t = now;
    } else {
      const dot =
        g.centres[3 * prev.c] * g.centres[3 * centreCell] +
        g.centres[3 * prev.c + 1] * g.centres[3 * centreCell + 1] +
        g.centres[3 * prev.c + 2] * g.centres[3 * centreCell + 2];
      // Discard trail on huge discontinuous jumps (> ~40 deg); otherwise append anchor
      if (dot < 0.76) cellTrail.length = 0;
      cellTrail.push({ c: centreCell, t: now });
    }
    while (cellTrail.length > 1 && now - cellTrail[0].t > TRAIL_MS) cellTrail.shift();
    if (cellTrail.length > 48) cellTrail.splice(0, cellTrail.length - 48);
  }
  const uni = new ArrayBuffer(224),
    uniF = new Float32Array(uni),
    uniU = new Uint32Array(uni);
  function cull(S) {
    seen.set(Rm);
    seen[9] = S;
    seen[10] = W;
    seen[11] = H;
    seen[12] = morphT;
    recull = false;
    cullNo++;
    culls++;
    n = 0;
    inView = 0;
    centreCell = -1;
    let best = -2;
    const vis = morphT > 0 ? [] : null,
      vpos = morphT > 0 ? new Map() : null;
    const hw = W / 2,
      hh = H / 2,
      mgnMax = maxRad * S * (1 + 3 * morphT);
    // the cells that can show (all of them when the near side is in view); cull() is order-independent so skip sorting
    const nv = cellsNear(BK, Rm, Math.hypot(hw + mgnMax, hh + mgnMax) / S, near, false),
      every = nv < 0;
    for (let t = 0, e = every ? N : nv; t < e; t++) {
      const i = every ? t : near[t],
        x = g.centres[3 * i],
        y = g.centres[3 * i + 1],
        zc = g.centres[3 * i + 2];
      const vz = Rm[6] * x + Rm[7] * y + Rm[8] * zc;
      if (vz <= 0) continue;
      const vx = (Rm[0] * x + Rm[1] * y + Rm[2] * zc) * S,
        vy = (Rm[3] * x + Rm[4] * y + Rm[5] * zc) * S,
        rp = rad[i] * S;
      const mgn = rp * (1 + 3 * morphT); // while reshaping, cells just past the edges too: drifting in, they fill them
      if (Math.abs(vx) > hw + mgn || Math.abs(vy) > hh + mgn) continue;
      inView++;
      onView[i] = cullNo;
      if (vis) {
        vis.push(i);
        vpos.set(i, [vx, vy]);
      }
      if (vz > best) {
        best = vz;
        centreCell = i;
      } // the point facing the viewer
      if (n < MAXI) {
        inst[n] = i;
        dist[n] = vx * vx + vy * vy;
        n++;
      }
    }
    // gridTargets reads only this list, the cells' places on screen, the neighbours and gst (its own last result), so it
    // runs here: while the view rolls level below, Rm changes every frame and so does the cull
    gridded = 0;
    if (vis && centreCell >= 0) {
      const tg = gridTargets(vis, vpos, NB, gst, centreCell, [
          hw + 0.5 * mgnMax,
          hh + 0.5 * mgnMax,
        ]),
        L = Math.hypot(...gst.e1);
      // the view rolls (about its own axis) towards level rows, as fast as the morph has set in; the next frame's
      // positions follow
      const th = Math.atan2(gst.e1[1], gst.e1[0]);
      let rc = 1,
        rs = 0;
      if (Math.abs(th) > 1e-4) {
        // The last 2e-3 rad (a pixel or two at the window's edge) in one step. A step smaller than that asks for no
        // frame of its own: it is taken by the frames that come anyway (4 a second when idle). Just past the morph's
        // start the steps are tiny (morphT near 0), and waking for each ran the frames at full rate for minutes.
        const a = Math.abs(th) < 2e-3 ? -th : -th * Math.min(1, 0.2 * morphT);
        if (Math.abs(a) >= 2e-3) sh.wake();
        rc = Math.cos(a);
        rs = Math.sin(a);
        Rm = mul([rc, -rs, 0, rs, rc, 0, 0, 0, 1], Rm);
      }
      const e1x = rc * gst.e1[0] - rs * gst.e1[1],
        e1y = rs * gst.e1[0] + rc * gst.e1[1];
      grid = [e1x / L, e1y / L, (0.5 * L) / S, ((Math.sqrt(3) / 4) * L) / S];
      for (let j = 0; j < n; j++) {
        const t = tg.get(inst[j]);
        const w = t ? t.w : 0;
        if (w > 0) gridded++;
        morphArr[4 * j] = t ? (rc * t.B[0] - rs * t.B[1]) / S : 0;
        morphArr[4 * j + 1] = t ? (rs * t.B[0] + rc * t.B[1]) / S : 0;
        morphArr[4 * j + 2] = morphT * w;
        morphArr[4 * j + 3] = t ? t.slide : 0;
      }
      morphDirty = true;
      morphZeroTo = 0;
      wholeGlobe = false;
      if (n) dev.queue.writeBuffer(morphBuf, 0, morphArr, 0, 4 * n);
    } else {
      gst = {};
      grid = [1, 0, 0, 0];
      wholeGlobe = every && S + mgnMax <= Math.min(hw, hh);
      if (n && (morphDirty || n > morphZeroTo)) {
        morphArr.fill(0, 0, 4 * n);
        dev.queue.writeBuffer(morphBuf, 0, morphArr, 0, 4 * n);
        morphDirty = false;
        morphZeroTo = n;
      }
    }
    if (n) dev.queue.writeBuffer(instBuf, 0, inst, 0, n);
  }
  function scan(S) {
    scanAt = performance.now();
    scannedCh = TS.changed;
    scannedVer = TS.version;
    scannedEp = epoch;
    scannedConv = !!sh.convOnly;
    scannedRaw = !!sh.latRaw;
    pvReady = false;
    left = 0;
    leftP = 0;
    drawn = 0;
    let cn = 0;
    const wantRefine = !refining && env.refineOK(),
      near2 = []; // when it may start is the scheduler's to say
    scannedRef = wantRefine;
    const wantRaw = !!sh.latRaw, // the colouring wanted (RAW)
      convOnly = !!sh.convOnly,
      wantCap = Math.min(WANT, Math.max(256, (G.options.maxBatch || 32) * 4)),
      words = TB.words,
      rec = TB.rec,
      ep = epoch;
    let maxTier = TOP;
    while (maxTier > 0 && inView > 0.8 * CAPS[maxTier]) maxTier--;
    const sz = { want: 0, use: 0, fallback: 0, short: 0, small: 0 }; // __globe.sizes
    for (let j = 0; j < n; j++) {
      const i = inst[j],
        px = 2 * rad[i] * S;
      let wish = 0;
      while (wish < TOP && px > PX[wish]) wish++;
      const need = wish < maxTier ? wish : maxTier;
      needOf[i] = need; // wish: without the cap fallback
      const o = i * rec,
        hasRec = words[o] !== 0,
        fl = hasRec ? words[o + 1] : 0,
        hasCell = hasRec && words[o + 2] !== 0;
      // Re-preview if raw colouring is missing, or if zoomed in enough for 32 px and the 32 px preview slot was evicted
      if (
        (fl & PREVIEW) !== 0 &&
        ((wantRaw && words[o + 7] === 0) ||
          (convOnly && need >= 1 && words[o + (wantRaw ? 8 : 3)] === 0))
      )
        rePv.add(i);
      const nPv = !hasCell || rePv.has(i) || (convOnly && made[i] !== ep && pvFor[i] !== ep);
      if (nPv) {
        leftP++;
        left++;
      } else if (!convOnly && made[i] !== ep) left++;
      let have = -1;
      if (hasRec) {
        have = need;
        while (have >= 0 && words[o + 2 + have] === 0) have--; // as the shader draws it: the largest held up to need
      }
      if (have >= 0) drawn++;
      if (PX[wish] > sz.want) sz.want = PX[wish];
      if (PX[need] > sz.use) sz.use = PX[need];
      if (need < wish) sz.fallback++;
      else if (PX[need] < px) sz.small++;
      if (have < need) sz.short++;
      if (wantRefine && have === TOP) near2.push([dist[j], i]); // refined where drawn from 256 px (the full decode)
      // Conv alone: only cells that need a latent are wanted (the rest would fill the queue and never leave it)
      if ((convOnly ? nPv : made[i] !== ep || have < need) && !pending.has(i)) {
        // Maintain top-wantCap closest cells in a binary max-heap (candD[0] is largest kept distance), avoiding
        // O(n * wantCap) linear shifts on large hemispheres. Stale old(i) cells use a -1e-9 tie-break at equal radius.
        const isOld = hasRec && made[i] !== ep && (convOnly ? nPv : (fl & PREVIEW) === 0);
        const d = isOld ? dist[j] - 1e-9 : dist[j];
        if (cn < wantCap) {
          let q = cn++;
          while (q > 0) {
            const p = (q - 1) >> 1;
            if (candD[p] >= d) break;
            candD[q] = candD[p];
            candI[q] = candI[p];
            q = p;
          }
          candD[q] = d;
          candI[q] = i;
        } else if (d < candD[0]) {
          let q = 0;
          for (;;) {
            let l = (q << 1) + 1;
            if (l >= wantCap) break;
            const r = l + 1;
            if (r < wantCap && candD[r] > candD[l]) l = r;
            if (candD[l] <= d) break;
            candD[q] = candD[l];
            candI[q] = candI[l];
            q = l;
          }
          candD[q] = d;
          candI[q] = i;
        }
      }
    }
    // Heapsort candD/candI[0..cn-1] in place into ascending order (zero extra allocations).
    for (let end = cn - 1; end > 0; end--) {
      const topD = candD[0],
        topI = candI[0],
        d = candD[end],
        ci = candI[end];
      candD[end] = topD;
      candI[end] = topI;
      let q = 0;
      for (;;) {
        let l = (q << 1) + 1;
        if (l >= end) break;
        const r = l + 1;
        if (r < end && candD[r] > candD[l]) l = r;
        if (candD[l] <= d) break;
        candD[q] = candD[l];
        candI[q] = candI[l];
        q = l;
      }
      candD[q] = d;
      candI[q] = ci;
    }
    want = Array.from(candI.subarray(0, cn));
    refCells =
      wantRefine && near2.length ? near2.sort((a, b) => a[0] - b[0]).map((c) => c[1]) : null;
    sizesNow = { ...sz, inView, caps: CAPS.slice(1) };
  }
  // Fast O(1) BFS around centreCell sorted by exact spherical-cap distance (1 - dot(c, forward)) so `want` refreshes
  // every frame during spins/zooms (~0.05 ms even on 655k-cell L8) and ALWAYS expands as a true circle/sphere around
  // centreCell. During pans/flings (useTrail=true), Pass A walks backwards along multi-frame cellTrail (geodesic spine
  // + 1-ring hex flanks) into a separate queue without seeding radial BFS rings along the trail, then Pass B expands a
  // pure circular BFS strictly from centreCell — painting an unbroken 3-cell ribbon that blends into a clean circle
  // with zero rectangular expansion collar at the end of a flick.
  function quickScan(S, useTrail = false) {
    if (centreCell < 0 || onView[centreCell] !== cullNo) return false;
    if (bfsNo > 1e9 - 2) {
      bfsSeen.fill(0);
      bfsNo = 0;
    }
    const wantRaw = !!sh.latRaw,
      fx = Rm[6],
      fy = Rm[7],
      fz = Rm[8],
      cand = [];
    const evalCell = (i, keyMode, idx) => {
      const px = 2 * rad[i] * S,
        need = tierFor(px, inView, CAPS, PX);
      needOf[i] = need;
      if (
        TB.flagOf(i, PREVIEW) &&
        ((wantRaw && !RCELL.has(i)) || (sh.convOnly && need >= 1 && !(wantRaw ? R32 : T32).has(i)))
      )
        rePv.add(i);
      const nPv = needPv(i);
      let have = need;
      while (have >= 0 && !TIERS[have].has(i)) have--;
      if ((sh.convOnly ? nPv : made[i] !== epoch || have < need) && !pending.has(i)) {
        const d = 1 - (g.centres[3 * i] * fx + g.centres[3 * i + 1] * fy + g.centres[3 * i + 2] * fz);
        const isOld = old(i);
        // Pure camera-relative ordering (trail spine -> 1-ring flanks -> circular BFS from centreCell): both stale
        // old(i) cells and empty cells directly under the camera / pan trail generate immediately, while staying put
        // after a noise-globe spin still regenerates the spun centre first without outer-rim two-place previews.
        const key =
          keyMode === 1
            ? (isOld || nPv ? -2.2e6 : -1.8e6) + idx - (isOld ? 0.5 : 0)
            : keyMode === 2
              ? (isOld || nPv ? -1.2e6 : -0.8e6) + idx - (isOld ? 0.5 : 0)
              : isOld
                ? d - 1e-9
                : d;
        cand.push([key, i]);
        return true;
      }
      return false;
    };
    let trailNo = 0;
    if (useTrail && cellTrail.length >= 2) {
      trailNo = ++bfsNo;
      let tLen = 0;
      const pushTrail = (cell) => {
        if (cell < 0 || bfsSeen[cell] === trailNo || onView[cell] !== cullNo || tLen >= QVISIT) return;
        bfsSeen[cell] = trailNo;
        trailQ[tLen++] = cell;
      };
      // Pass A1: greedy geodesic walk backwards through multi-frame cellTrail anchors (newest -> oldest)
      pushTrail(centreCell);
      let cur = centreCell;
      for (let s = cellTrail.length - 1; s >= 0 && tLen < TRAIL_MAX_CELLS; s--) {
        const target = cellTrail[s].c;
        if (target < 0 || target === cur) continue;
        const tx = g.centres[3 * target],
          ty = g.centres[3 * target + 1],
          tz = g.centres[3 * target + 2];
        for (let step = 0; step < TRAIL_MAX_CELLS && cur !== target && tLen < TRAIL_MAX_CELLS; step++) {
          let bestV = -1,
            bestDot = g.centres[3 * cur] * tx + g.centres[3 * cur + 1] * ty + g.centres[3 * cur + 2] * tz;
          const off = 6 * cur;
          for (let k = 0; k < 6; k++) {
            const v = NB[off + k];
            if (v < 0 || onView[v] !== cullNo) continue;
            const dot = g.centres[3 * v] * tx + g.centres[3 * v + 1] * ty + g.centres[3 * v + 2] * tz;
            if (dot > bestDot) {
              bestDot = dot;
              bestV = v;
            }
          }
          if (bestV < 0) break;
          pushTrail(bestV);
          cur = bestV;
        }
      }
      const spineEnd = tLen;
      // Pass A2: 1-ring hex flanks along every spine cell (widens spine into a seamless 3-cell ribbon without
      // ever seeding outward radial BFS rings perpendicular to the trail)
      for (let p = 0; p < spineEnd && tLen < QVISIT; p++) {
        const off = 6 * trailQ[p];
        for (let k = 0; k < 6; k++) {
          const v = NB[off + k];
          if (v >= 0) pushTrail(v);
        }
      }
      for (let p = 0; p < tLen; p++) evalCell(trailQ[p], p < spineEnd ? 1 : 2, p);
    }
    const trailCandN = cand.length;
    let tail = 0,
      stopRing = 65535;
    if (cand.length < QWANT) {
      // Pass B: pure circular BFS strictly seeded at centreCell; flows seamlessly through trail cells without
      // re-evaluating them so extra GPU budget always expands as a true circle around centreCell.
      const capNo = ++bfsNo;
      let head = 0;
      const inTrail0 = trailNo !== 0 && bfsSeen[centreCell] === trailNo;
      bfsSeen[centreCell] = capNo;
      bfsQ[0] = centreCell;
      bfsRing[0] = inTrail0 ? 0x8000 : 0;
      tail = 1;
      while (head < tail) {
        const raw = bfsRing[head],
          ring = raw & 0x7fff,
          inTrail = (raw & 0x8000) !== 0,
          i = bfsQ[head++];
        if (!inTrail && evalCell(i, 0, 0) && cand.length === QWANT) {
          // Expand 35% more BFS rings past the ring that hit QWANT (hexagon circumradius/inradius is 1.155) so the
          // enclosing BFS polygon strictly contains the entire exact Euclidean circle of the QWANT closest cells.
          stopRing = ring + Math.max(2, Math.ceil(0.35 * ring));
        }
        if (ring < stopRing && tail < QVISIT) {
          const off = 6 * i,
            nr = ring + 1;
          for (let k = 0; k < 6; k++) {
            const v = NB[off + k];
            if (v >= 0 && bfsSeen[v] !== capNo && onView[v] === cullNo) {
              const vt = trailNo !== 0 && bfsSeen[v] === trailNo;
              bfsSeen[v] = capNo;
              bfsQ[tail] = v;
              bfsRing[tail] = nr | (vt ? 0x8000 : 0);
              tail++;
              if (tail >= QVISIT) break;
            }
          }
        }
      }
    }
    // If Pass B hit QVISIT before completing the enclosing circle (e.g. a huge already-painted disc), avoid returning
    // a truncated partial BFS ring: either keep only the exact Pass A trail cells or fall back to full scan(S).
    if (tail >= QVISIT && (bfsRing[tail - 1] & 0x7fff) <= stopRing) {
      if (!trailCandN) return false;
      cand.length = trailCandN;
    }
    if (!cand.length) return false;
    cand.sort((a, b) => a[0] - b[0]);
    const m = Math.min(QWANT, cand.length);
    want = new Array(m);
    for (let k = 0; k < m; k++) want[k] = cand[k][1];
    return true;
  }
  function frame() {
    if (!on) {
      looping = false;
      return;
    } // another layout is showing: show() starts the frames again
    requestAnimationFrame(frame); // first, so an error below costs one frame, not the globe
    // Left alone with nothing under way, 4 frames a second, not 60 (see wake in map.html).
    if (
      pointers.size ||
      penId !== null ||
      globeFling.on ||
      zoom !== zoomGoal ||
      sh.arrows.size ||
      inflight ||
      inflightP ||
      pending.size ||
      sh.animating ||
      env.atlasBusy() ||
      (namer && namer.busy()) ||
      hystOn ||
      fading ||
      performance.now() - dimAt < 260
    )
      sh.wake();
    if (sh.idle && performance.now() - lastFrame < 250) return;
    if ((devicePixelRatio || 1) !== dpr) resize();
    if (!W || !H || G.lost) return; // (the next frame is already asked for, above)
    globeFling.step();
    if (
      (W > sizedW || H > sizedH) &&
      !growing &&
      sizedAt !== grewAt &&
      performance.now() - sizedAt > 500 &&
      G.sched.state === 'still'
    )
      grow();
    TS.frame = frames; // the store's frame count: a slot taken in this frame is kept in it
    const now = performance.now(),
      dtf = Math.min(1, (now - lastFrame) / 1000),
      kz = 1 - Math.exp(-(now - lastFrame) / 100);
    lastFrame = now;
    // each stage's clock runs while it has work in flight, as on the flat maps (for the readout's time to finish)
    if (inflight > 0) busy += dtf;
    if (inflightP > 0) busyP += dtf;
    // arrow keys, held: the view moves 300 px a second, as on the flat maps (left: towards what is on the left)
    for (const k of sh.arrows) {
      const a = ARROWS[k],
        d = (300 * Math.min(0.1, dtf)) / zoom;
      if (a) turn(-a[0] * d, -a[1] * d);
    }
    // while the pen is down near an edge the globe turns that way (up to 600 px a second), and the stroke follows the pen
    const ed = env.pen.edge();
    if (ed) {
      const d = (600 * Math.min(0.1, dtf)) / zoom;
      turn(-ed[0] * d, -ed[1] * d);
    }
    if (ed || sh.arrows.size) env.pen.carry();
    zoom = Math.abs(zoomGoal / zoom - 1) < 1e-4 ? zoomGoal : zoom * (zoomGoal / zoom) ** kz;
    const S = zoom * dpr,
      sx = (2 * S) / W,
      sy = (2 * S) / H;
    morphT = smooth((2 * meanRad * zoom - 110) / 90);
    const movingNow =
      pointers.size > 0 ||
      globeFling.on ||
      Math.abs(zoomGoal / zoom - 1) > 0.012 ||
      sh.arrows.size > 0;
    if (movingNow) {
      G.sched.moved();
    } // the view is changing: less in flight (sched.js)
    if (refining && refAt && (refAt.ep !== epoch || refAt.v !== ver[refAt.cell] || refAt.stale))
      G.fullCancel(); // the refine under way: dropped if its tile changed, or FLUX.2 was turned off
    const rotChanged = Rm.some((v, k) => v !== seen[k]),
      sizeChanged = seen[10] !== W || seen[11] !== H,
      morphChanged = seen[12] !== morphT,
      zoomChanged = seen[9] !== S;
    const dAng = seen[6] || seen[7] || seen[8] ? Math.hypot(Rm[6] - seen[6], Rm[7] - seen[7], Rm[8] - seen[8]) : 0;
    const instPx = (dAng * zoom) / Math.max(0.004, dtf),
      cellPx = Math.max(1, 2 * meanRad * zoom);
    panSpeed = movingNow ? 0.55 * panSpeed + 0.45 * instPx : 0;
    panCellSpeed = movingNow ? Math.max(panSpeed, instPx) / cellPx : 0;
    const moved = recull || zoomChanged || sizeChanged || morphChanged || rotChanged;
    if (moved) {
      // Pure zoom while the entire front hemisphere already fits inside the screen keeps the exact same visible
      // instance list and zero morph buffer: skip the 655k-cell cull and 6.5 MB upload on L8!
      const pureWholeZoom =
        wholeGlobe &&
        !recull &&
        !rotChanged &&
        !sizeChanged &&
        !morphChanged &&
        morphT === 0 &&
        S + maxRad * S <= Math.min(W / 2, H / 2);
      if (pureWholeZoom) {
        seen[9] = S;
      } else {
        cull(S);
      }
      const panningTrail = pointers.size > 0 || globeFling.on || sh.arrows.size > 0 || !!ed;
      recordCellTrail(now, panningTrail);
      const useTrail = cellTrail.length >= 2;
      // Refresh `want` every frame via O(1) spherical-cap quickScan while moving so pans/flings bridge the multi-frame
      // cellTrail into an unbroken ribbon, and stationary fills stay strictly circular; run full scan() calmly.
      const scanGap = movingNow ? (n > 20000 ? 180 : 90) : 0;
      if (now - scanAt >= scanGap) {
        scan(S);
        if (useTrail) quickScan(S, true);
        scanPending = false;
      } else if (!quickScan(S, useTrail) && (want.length < 16 || now - scanAt >= 50)) {
        scan(S);
        scanPending = false;
      } else {
        scanPending = true;
      }
      gridLines(S);
    } else {
      recordCellTrail(now, false);
      const lowWant = want.length < Math.max(32, G.options.maxBatch || 32);
      const settingsChanged =
        epoch !== scannedEp ||
        TS.version !== scannedVer ||
        !!sh.convOnly !== scannedConv ||
        !!sh.latRaw !== scannedRaw ||
        (!refining && env.refineOK()) !== scannedRef ||
        rePv.size > 0;
      if (
        scanPending ||
        settingsChanged ||
        (pvReady && lowWant) ||
        (left > 0 &&
          (now - scanAt > 150 ||
            (want.length === 0 && pending.size === 0) ||
            (lowWant && now - scanAt >= 50))) ||
        (TS.changed !== scannedCh && now - scanAt > 150)
      ) {
        scan(S);
        if (cellTrail.length >= 2) quickScan(S, true);
        scanPending = false;
      }
    }
    // the names: placed again only when the view, the overlays' boxes, the font or the window changed, their ranges were
    // worked out again (namesNow), or an atlas was made again (its sprites with it)
    const A = env.atlas(dpr); // null while the first is being made (a step a frame): no names yet
    if (A && A !== spA) {
      if (Sp) Sp.destroy();
      Sp = env.labels.sprites(A, 1000);
      spA = A;
    }
    const R = namesNow(A),
      ov = env.boxes(),
      same = env.fresh(labC, 'size', 'boxes', 'font', 'look');
    if (moved) namesMovedAt = now;
    const place =
      moved ||
      !same ||
      Sp !== placedSp ||
      Sg !== placedSg ||
      R !== placedR ||
      fading ||
      (hystOn && now - namesMovedAt > NAME_SETTLE);
    if (place && Sp) placeNames(S, ov, R, now - namesMovedAt <= NAME_SETTLE);
    // Drawn only when the frame would differ from the last one drawn (as the flat maps', map.html: frame): at once when the
    // view or its names changed, for an input in the last 500 ms or a path playing; for tiles alone (the store's change
    // count moved) at most every PRESENT_MS; otherwise not, except when idle (every frame the idle gate above lets through,
    // 4 a second: the safety net).
    if (
      place ||
      sh.input ||
      sh.animating ||
      sh.idle ||
      now - dimAt < 260 ||
      (TS.changed !== drawnCh && now - drawnAt >= PRESENT_MS)
    ) {
      drawnAt = now;
      drawnCh = TS.changed;
      uniF.set([
        ...Rm.slice(0, 3),
        0,
        ...Rm.slice(3, 6),
        0,
        ...Rm.slice(6, 9),
        0,
        sx,
        sy,
        S,
        0,
        ...grid,
        ...TS.geom,
      ]);
      uniU.set(
        [
          inView,
          Math.round(65535 * Math.min(1, Math.max(0, (now - dimAt) / 200))),
          0,
          sh.latRaw ? 1 : 0,
          ...CAPS.slice(1),
        ],
        48,
      );
      dev.queue.writeBuffer(uniBuf, 0, uni);
      TS.syncTable(); // the table's records written since the last frame
      const enc = dev.createCommandEncoder(),
        cur = ctx.getCurrentTexture(),
        target = cur.createView();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: msaaView(cur.width, cur.height),
            resolveTarget: target,
            clearValue: [0, 0, 0, 1],
            loadOp: 'clear',
            storeOp: 'discard',
          },
        ],
      });
      if (n) {
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bind);
        pass.draw(18, n);
      }
      pass.end();
      // then the edge and grid (a pass of their own, for the depth test), then the names; positions in device px
      const at = { W, H, sd: 1, s: 1, ox: 0, oy: 0 },
        color = [{ view: target, loadOp: 'load', storeOp: 'store' }];
      const lp = enc.beginRenderPass({
        colorAttachments: color,
        depthStencilAttachment: {
          view: env.depth(W, H).createView(),
          depthClearValue: 0,
          depthLoadOp: 'clear',
          depthStoreOp: 'discard',
        },
      });
      Ln.draw(lp, { ...at, widthPx: dpr, alpha: 1 });
      lp.end();
      // the names at the zoom their ranges are in (the radius, CSS px): groups, then classes (an atlas each)
      if (Sp) {
        const np = enc.beginRenderPass({ colorAttachments: color });
        if (Sg) Sg.draw(np, { ...at, s: zoom, alpha: 1 });
        Sp.draw(np, { ...at, s: zoom, alpha: 1 });
        np.end();
      }
      dev.queue.submit([enc.finish()]);
      presents++;
      env.overlay(lctx, dpr); // the page's path on #labels (cleared and drawn only while one is on it)
    }
    if (GF.spacing) pump();
    else GF.spacing = nearestSpacing(GF.points, blocked); // worked out in a frame of its own, before the first cells start
    // for the tests: labels, the names showing; names, read-only, those names as [id, x, y, w, h, a, b] (id: a class, or
    // 1000 + its group's node in class-square.json; centre and box, CSS px in the canvas; a, b: its zoom range, as zoom,
    // the radius in CSS px); ranges, every name's [id, a, b]; namesBuilt: [groups kept, their build's ms and frames, the
    // ranges' build's ms and frames]; sizes, read-only, as of the last scan, over the cells in view (a cell's size on
    // screen: tierFor's, globe.js): want and use, the largest px wanted (the smallest size at least a cell's size on
    // screen) and chosen (the same unless the cap fallback); fallback, the cells drawn from a smaller size than wanted
    // because its store cannot hold the cells in view; small, the cells chosen a size smaller than on screen otherwise
    // (0 by the rule, up to 256 px a cell: past it no size is larger); short, the cells drawing from less than chosen
    // (not yet made to it); inView; caps, the 64, 128 and 256 px stores' slots
    window.__globe = {
      level: LEVEL,
      cells: N,
      left,
      frames: ++frames,
      drawn,
      inView,
      made: madeN,
      model: G.model,
      rot: Rm.slice(),
      zoom,
      epoch,
      psi: sh.psi,
      on,
      labels: nLabels,
      get sizes() {
        return sizesNow && { ...sizesNow, caps: sizesNow.caps.slice() };
      },
      get names() {
        return shown.map((n) => n.slice());
      },
      // every name with an opacity over 0 at the last placement: [id, opacity (placeNames), drawn 1 or 0]
      get fades() {
        return fades.map((n) => n.slice());
      },
      get ranges() {
        const R = namer && namer.NR;
        return R ? R.names.map((l) => [l.id, l.a, l.b]) : null;
      },
      namesBuilt:
        namer && namer.GR.groups && namer.NR
          ? [namer.GR.groups.length, namer.GR.ms, namer.GR.frames, namer.NR.ms, namer.NR.frames]
          : null,
      placed,
      previews: previewsN,
      remade: remadeN,
      morph: morphT,
      gridded,
      gridAngle: gst.e1 ? (Math.atan2(gst.e1[1], gst.e1[0]) * 180) / Math.PI : 0,
      stale,
      madeCells,
      culls,
      get dimmed() {
        let st = 0,
          old = 0,
          fr = 0;
        for (let j = 0; j < n; j++) {
          const i = inst[j];
          if (!TB.words[i * TB.rec]) continue;
          if (TB.flagOf(i, STALE)) {
            st++;
            if (TB.flagOf(i, STALE_OLD)) old++;
          } else fr++;
        }
        return [st, old, fr];
      },
      dimAt,
      get presents() {
        return presents;
      },
    };
  }

  // Over the tiles: the globe's edge, a grid fixed to the globe (strongest far out, where it shows the sphere), and
  // the names in their zoom ranges (namesNow), each only where it is inside the window and under no overlay.
  // Both are worked out here only when what they depend on changed (the frame), in device px, and drawn by WebGPU
  // (labels.js: env.labels): the lines (Ln) with a depth test, so a circle covers a pixel once where its segments meet,
  // as one canvas stroke of it did; the names as sprites from the page's atlases of them (Sp: env.atlas; Sg: env.groupAtlas).
  const CIRC = new Float32Array(11 * 361 * 3); // the grid's 5 parallels and 6 meridians, 361 unit points each
  for (let k = 0; k < 11; k++)
    for (let t = 0; t <= 360; t++) {
      const a = (2 * Math.PI * t) / 360,
        la = Math.PI * ((k + 1) / 6 - 0.5),
        lo = (Math.PI * (k - 5)) / 6;
      CIRC.set(
        k < 5
          ? [Math.cos(la) * Math.cos(a), Math.sin(la), Math.cos(la) * Math.sin(a)]
          : [Math.cos(a) * Math.cos(lo), Math.sin(a), Math.cos(a) * Math.sin(lo)],
        3 * (361 * k + t),
      );
    }
  // Each level's Ln (128 KB), Sp (31 KB) and Sg (up to 12 KB) are left out of the GPU memory counted; count them if
  // levels multiply.
  const Ln = env.labels.lines(128 + 11 * 360, 'depth16unorm');
  let Sp = null,
    spA = null,
    nLabels = 0,
    placed = 0,
    placedSp = null,
    placedSg = null,
    placedR = null,
    shown = [],
    hystOn = false,
    namesMovedAt = -1e9,
    fading = false, // a name's opacity on its way to 0 or 1 (placeNames): frames keep coming until none is
    fadeAt = 0,
    fades = []; // __globe.fades
  const labC = {}; // shown: __globe.names
  function gridLines(S) {
    // the edge, 128 segments (shape 0), then each circle's segments facing the viewer (shapes 1 to 11), skipping segments
    // completely outside the viewport so close-in views don't upload and clip thousands of off-screen lines each frame
    const tilePx = 2 * meanRad * S,
      ga = 0.08 + 0.22 * clamp((60 * dpr - tilePx) / (50 * dpr), 0, 1),
      pad = 4 * dpr,
      hw = W / 2,
      hh = H / 2;
    let n = 0;
    const offscreen = (ax, ay, bx, by) =>
      (ax < -pad && bx < -pad) ||
      (ax > W + pad && bx > W + pad) ||
      (ay < -pad && by < -pad) ||
      (ay > H + pad && by > H + pad);
    if (S - pad <= Math.hypot(hw, hh)) {
      for (let t = 0; t < 128; t++) {
        const a = (Math.PI * t) / 64,
          b = (Math.PI * (t + 1)) / 64,
          ax = hw + S * Math.cos(a),
          ay = hh + S * Math.sin(a),
          bx = hw + S * Math.cos(b),
          by = hh + S * Math.sin(b);
        if (offscreen(ax, ay, bx, by)) continue;
        Ln.set(n++, ax, ay, bx, by, 1, 0.25, 0);
      }
    }
    for (let k = 0; k < 11; k++) {
      let px = 0,
        py = 0,
        front = false;
      for (let t = 0; t <= 360; t++) {
        const o = 3 * (361 * k + t),
          x = CIRC[o],
          y = CIRC[o + 1],
          z = CIRC[o + 2],
          f = Rm[6] * x + Rm[7] * y + Rm[8] * z > 0;
        const qx = hw + S * (Rm[0] * x + Rm[1] * y + Rm[2] * z),
          qy = hh - S * (Rm[3] * x + Rm[4] * y + Rm[5] * z);
        if (f && front && !offscreen(px, py, qx, qy)) Ln.set(n++, px, py, qx, qy, 1, ga, k + 1);
        px = qx;
        py = qy;
        front = f;
      }
    }
    Ln.count = n;
  }
  // The names: each (a class, or a WordNet group from env.tree) has a fixed anchor on the sphere, a range of zooms [a, b)
  // in CSS px of the globe's radius (zoom) where it fits, and a fixed rank; the build works these out once per layout, and
  // a frame keeps, in rank order, the names in range whose boxes clear those kept before them. The shader's fade
  // (labels.js) does the appearing and disappearing over each range.
  //  - Groups: those not just their only sub-group (as buildDyn's), of the classes not left out, kept if contiguous on
  //    this model's layout: r90 (the angle from their mean direction holding 90% of their classes) at most CAP_X times
  //    the radius of a cap holding their share of the sphere, and at least INSIDE of the classes within r90 theirs.
  //    Anchored at the class nearest their mean direction; from a = FIT w / (2 r90) (where the name fits r90) to b =
  //    min(max(the member-weighted p90 of their children's a (sub-groups kept, else what names their classes), 2 a),
  //    B_MAX a): until most of what is inside it fits by itself, but at most two octaves (a group with many classes of
  //    its own, outside any sub-group kept, would otherwise wait for them, its one name standing for a large part of the
  //    globe over many zooms).
  //  - Classes: at their points, from a = FIT w / (2 r1), r1 the radius of a cap holding one class's share of the sphere
  //    (where the name fits a class's share, as a group's fits its r90), never ending.
  //  - Rank: groups first, larger first (then a, then node), then classes with more room first (nearestSpacing, largest
  //    first; then index). Never the distance from the screen's centre: a rank that changes as the globe turns makes
  //    names swap places from frame to frame.
  // Built when the layout (GF), the classes left out or the atlases' widths change, never when the view moves or the
  // window changes: a step a frame (nameGroups, then nameRanges: generators, about NAME_STEP ms a step), no names until
  // done (for new widths, the last ones meanwhile).
  const NAME_GAP = 6; // CSS px kept clear between two names: more spaces them out, so fewer show at a zoom
  const NAME_HYST = 4; // CSS px, while the view moves: a name shown in the last frame may overlap one ranked above it by this much on each side and stay; more holds names longer against a neighbour sliding over them (fewer flips), less lets them touch less
  const NAME_SETTLE = 300; // ms: the view still this long, the names are placed again without NAME_HYST and ghosts (placeNames), so a view at rest shows the names of the view alone
  const NAME_VZ = 0.3; // names drawn only where the surface faces the viewer within 73 degrees: smaller draws them nearer the limb, where they are squeezed together and slide fastest as the globe turns; larger leaves the limb unnamed (and fewer group names in view far out)
  // The names' build (createNamer) for this layout and the classes left out, and the groups' sprites (Sg, from its groups'
  // atlas); the page's from the load (env.namer(), asked when the view first names: it may come after the view is
  // built), if it is for this GF.
  let namer = null,
    Sg = null,
    sgA = null;
  function namesNow(A) {
    if (!namer && env.namer) {
      const n = env.namer();
      if (n && n.GF === GF) namer = n;
    }
    if (!namer || namer.GF !== GF || namer.nb !== blocked.size) {
      if (namer) namer.drop();
      namer = createNamer(GF, env.tree, blocked);
    }
    const R = namer.step(A, (key, texts) => env.groupAtlas(dpr, key, texts)),
      AG = namer.AG;
    if (AG && AG !== sgA) {
      if (Sg) Sg.destroy();
      Sg = env.labels.sprites(AG, namer.GR.groups.length);
      sgA = AG;
    }
    return R;
  }
  // A frame's names. In rank order, a name in range at this zoom (a < zoom < b) is kept if it faces the viewer (vz >=
  // NAME_VZ), its box (its width by its pill's height, 20 CSS px, or a group's 22, NAME_GAP / 2 around) is inside the
  // window and under no overlay (NAME_GAP from both), clears every box kept before it, and is not inside a kept group. A
  // group kept stands for everything inside it, sub-groups and classes, whether their boxes touch its own or not, until
  // the last quarter octave of its range, where the shader fades it out (labels.js): there what is inside it takes its
  // own place by rank again, its range starting where that band does, so it fades in as the group fades out.
  // While the view moves (hyst), and for NAME_SETTLE ms after:
  //  - a name shown in the last frame keeps its place against a box ranked above it that overlaps it by up to NAME_HYST on
  //    each side: as the globe turns, boxes slide past each other at slightly different speeds, and without this, names
  //    on the edge of touching flip back and forth;
  //  - a name that would be kept but for the window's edge or an overlay is not drawn, but its box still counts (a
  //    ghost), and a group's ghost whose centre is within the canvas still stands for what is inside it: a name (or a
  //    group's members) sliding under the panel or off the edge does not free its place for names ranked below it,
  //    which would pop up beside the panel's edge only to go under it a moment later.
  // Once the view has been still NAME_SETTLE ms the names are placed again without either (hystOn), so the names of a
  // view at rest are a function of the view alone (a name under an overlay or past an edge then simply is not kept).
  // shown: [id, x, y, w, h, a, b] each (CSS px in the canvas)
  // The kept boxes are in a typed array, scanned for each name (about 1,000 in range, tens kept); a grid if that ever
  // costs too much.
  const FADE = 2 ** -0.25; // labels.js's fade: a sprite fades out over the last quarter octave of its range
  // Each name's opacity (R.op, times the zoom range's fade) moves linearly towards 1 while it is kept and towards 0 while
  // not, over NAME_FADE_MS each way, whatever the reason it is kept or dropped. A name fading out is drawn where its anchor
  // is now, at the start of its range as last kept (R.fa), and its box reserves nothing (names below it may take the place
  // at once: the two cross-fade); behind the globe or off the canvas it fades undrawn.
  const NAME_FADE_MS = 200;
  let kbox = new Float64Array(0),
    obox = new Float64Array(0);
  function placeNames(S, ov, R, hyst) {
    // ov: the overlays' boxes, CSS px in the map's area; R: namesNow's (null: none yet)
    placed++;
    placedSp = Sp;
    placedSg = Sg;
    placedR = R;
    const pts = GF.points,
      gap = NAME_GAP * dpr,
      g2 = gap / 2;
    let nc = 0,
      ng = 0,
      nk = 0;
    shown = [];
    fades = [];
    // a fade starts in the frame its name is first kept or dropped (step 0); after that the frames come at full rate
    const now = performance.now(),
      step = fading ? (now - fadeAt) / NAME_FADE_MS : 0;
    fadeAt = now;
    fading = false;
    if (obox.length < 4 * ov.length) obox = new Float64Array(4 * ov.length);
    for (let i = 0; i < ov.length; i++)
      for (let j = 0; j < 4; j++) obox[4 * i + j] = ov[i][j] * dpr + (j < 2 ? -g2 : g2); // NAME_GAP / 2 more round each
    hystOn = !!R && hyst;
    const hs = hystOn ? NAME_HYST * dpr : 0;
    if (R) {
      const t = R.prev;
      R.prev = R.kept;
      R.kept = t;
      R.kept.fill(0);
      if (kbox.length < 4 * R.names.length) kbox = new Float64Array(4 * R.names.length);
      R.op ||= new Float32Array(R.names.length);
      R.fa ||= new Float64Array(R.names.length);
    }
    for (let k = 0; R && k < R.names.length; k++) {
      const l = R.names[k];
      if (!(l.a < zoom && zoom < l.b)) continue;
      let p = l.p,
        fa = l.a;
      for (; p >= 0; p = R.names[p].p) {
        if (!R.kept[p]) continue;
        const e = R.names[p].b * FADE;
        if (zoom < e) break; // inside a group kept
        if (e > fa) fa = e; // its group fading out: this fades in over the same band
      }
      if (p >= 0) continue;
      const x = pts[3 * l.c],
        y = pts[3 * l.c + 1],
        zc = pts[3 * l.c + 2];
      if (Rm[6] * x + Rm[7] * y + Rm[8] * zc < NAME_VZ) continue;
      const px = W / 2 + (Rm[0] * x + Rm[1] * y + Rm[2] * zc) * S,
        py = H / 2 - (Rm[3] * x + Rm[4] * y + Rm[5] * zc) * S;
      const h = l.g ? 22 : 20,
        hw = (l.w * dpr + gap) / 2,
        hh = (h * dpr + gap) / 2,
        x0 = px - hw,
        y0 = py - hh,
        x1 = px + hw,
        y1 = py + hh;
      const m = R.prev[k] ? -hs : 0; // shown in the last frame: NAME_HYST of overlap allowed while moving
      let hit = false;
      for (let q = 0; q < 4 * nk && !hit; q += 4)
        hit =
          x0 < kbox[q + 2] + m && kbox[q] - m < x1 && y0 < kbox[q + 3] + m && kbox[q + 1] - m < y1;
      if (hit) continue;
      let out = x0 < g2 || y0 < g2 || x1 > W - g2 || y1 > H - g2;
      for (let q = 0; q < 4 * ov.length && !out; q += 4)
        out = x0 < obox[q + 2] && obox[q] < x1 && y0 < obox[q + 3] && obox[q + 1] < y1;
      if (out && !hystOn) continue;
      kbox[4 * nk] = x0;
      kbox[4 * nk + 1] = y0;
      kbox[4 * nk + 2] = x1;
      kbox[4 * nk + 3] = y1;
      nk++;
      if (out) {
        if (px >= 0 && px <= W && py >= 0 && py <= H) R.kept[k] = 2;
        continue;
      } // a ghost (see above)
      R.kept[k] = 1;
      const o = (R.op[k] = Math.min(1, R.op[k] + step));
      if (o < 1) fading = true;
      R.fa[k] = fa;
      if (l.g) Sg.set(ng++, px, py, l.item, fa, l.b, o);
      else Sp.set(nc++, px, py, l.item, fa, l.b, o);
      shown.push([l.id, px / dpr, py / dpr, l.w, h, fa, l.b]);
      fades.push([l.id, o, 1]);
    }
    // the names fading out (NAME_FADE_MS)
    for (let k = 0; R && k < R.names.length; k++) {
      if (R.kept[k] === 1 || !R.op[k]) continue;
      const o = (R.op[k] = Math.max(0, R.op[k] - step));
      if (!o) continue;
      fading = true;
      const l = R.names[k],
        x = pts[3 * l.c],
        y = pts[3 * l.c + 1],
        zc = pts[3 * l.c + 2];
      const px = W / 2 + (Rm[0] * x + Rm[1] * y + Rm[2] * zc) * S,
        py = H / 2 - (Rm[3] * x + Rm[4] * y + Rm[5] * zc) * S,
        hw = (l.w * dpr) / 2,
        hh = ((l.g ? 22 : 20) * dpr) / 2;
      const vis =
        Rm[6] * x + Rm[7] * y + Rm[8] * zc >= 0 &&
        px + hw > 0 &&
        px - hw < W &&
        py + hh > 0 &&
        py - hh < H;
      if (vis && l.g) Sg.set(ng++, px, py, l.item, R.fa[k], l.b, o);
      else if (vis) Sp.set(nc++, px, py, l.item, R.fa[k], l.b, o);
      fades.push([l.id, o, vis ? 1 : 0]);
    }
    Sp.count = nc;
    if (Sg) Sg.count = ng;
    nLabels = shown.length;
  }

  // ---- the noise globe (noiseglobe.js): this view is its host while it shows ----
  // These classes' noise turned: only the cells holding them are made again. A spin calls this on
  // every pointer event, and marking the cells is a loop over all of them, so it runs at most every 120 ms.
  let spunAt = 0,
    spunTimer = 0,
    spunSet = new Set();
  function spun(cs) {
    if (!cs || !cs.length) return;
    for (const c of cs) spunSet.add(c);
    const go = () => {
      spunTimer = 0;
      if (dead || !spunSet.size) return; // already done by a call that came first
      spunAt = performance.now();
      remakeClasses([...spunSet]);
      spunSet = new Set();
    };
    if (performance.now() - spunAt > 120) go();
    else if (!spunTimer) spunTimer = setTimeout(go, 120);
  }
  const ngHost = {
    centre: () =>
      centreCell < 0
        ? null
        : {
            mix: mixAt(centreCell),
            q: NG.field(Rm.slice(6, 9)),
            id: `g${LEVEL}:${gLevel}:${centreCell}`,
            z0: () => z0At(centreCell),
          },
    spun(cs) {
      spun(cs);
      env.spun(cs);
    },
    idle: () => !inflight && !inflightP && !want.length,
  };

  // Morphing's stop changed: the cells' anchors are the vertices of another level of the tiling. A stop's tables are
  // kept once had; one not had yet is built off the page's thread (env.anchors: seconds at the finest levels), and only
  // for the view showing (another asks when it is next shown). The tiles are made again when the tables are in; until
  // then they are made as before.
  const asking = new Set();
  let dead = false,
    spanResetPending = false;
  function anchorsNow(doRemake = true, doReset = false) {
    const L = anchorLevel();
    if (L === gLevel) return;
    if (doReset) spanResetPending = true;
    const a = anchorTables.get(L);
    if (a) {
      gLevel = L;
      g.anchorOf = a.anchorOf;
      g.anchorTri = a.anchorTri;
      mixCache = new Array(N);
      knownMix = [];
      const useReset = doReset || spanResetPending;
      spanResetPending = false;
      if (doRemake) {
        if (useReset) reset();
        else remake();
      }
      return;
    }
    if (!on || asking.has(L)) return;
    asking.add(L);
    env.anchors(L).then(
      (t) => {
        anchorTables.set(L, t);
        asking.delete(L);
        if (!dead) anchorsNow(true, spanResetPending);
      },
      (e) => {
        asking.delete(L);
        if (!dead) env.fail(e);
      },
    );
  }

  // ---- what the page drives ----
  return {
    level: LEVEL,
    cells: N,
    maxSpan: maxSpan(LEVEL),
    get model() {
      return model;
    },
    get n10() {
      return GF.n10;
    },
    view: () => ({ rot: Rm.slice(), radius: zoom }), // where it looks: for the next level's view to open at
    show(at) {
      // at: another level's view(), to take over from. Each loop is started once: a hide and show within one frame must not start a second
      if (on) return;
      on = true;
      lastFrame = performance.now();
      g.corners = g.cellStart = g.faces = g.around = null; // only a build reads them (about 80 MB at level 8), and a view shown is built
      if (at) {
        moveTo(at);
        globeFling.down();
      }
      resize();
      anchorsNow();
      recull = true;
      TS.onScreen = onScreen; // the canvas was another view's: cull afresh
      if (!looping) {
        looping = true;
        requestAnimationFrame(frame);
      }
      NG.attach(ngHost);
    },
    hide() {
      on = false;
      cancelInflight();
      TS.onScreen = null;
      pointers.clear();
      globeFling.down();
      if (penId !== null) {
        penId = null;
        env.pen.cancel();
      }
      cv.classList.remove('drag');
      NG.detach(ngHost);
    },
    // The view is let go (its build did not fit, or another level needed its memory): its listeners, its scheduler
    // sources and its GPU memory go. Results still in flight for it are neither stored nor shown.
    destroy() {
      if (on) NG.detach(ngHost);
      on = false;
      dead = true;
      clearTimeout(spunTimer);
      spunTimer = 0;
      globeFling.down();
      if (penId !== null) {
        penId = null;
        env.pen.cancel();
      }
      epoch++;
      cancelInflight();
      gone.abort();
      watch.disconnect();
      unTiles();
      unRefine();
      TS.destroy();
      for (const b of [cellBuf, instBuf, uniBuf, morphBuf]) b.destroy();
      if (msaa) msaa.destroy();
      Ln.destroy();
      if (Sp) Sp.destroy();
      if (Sg) Sg.destroy();
    },
    get tiles() {
      return TS;
    }, // the store, for the tests
    get named() {
      return !!(namer && namer.NR && !namer.NJ && namer.GF === GF && placedR === namer.NR);
    }, // its names' ranges are worked out for this layout, its atlases and window, and placed
    // Its names in one go, for the page to ask just before it first shows the globe it loads with (map.html setGlobe):
    // the frames' own steps (env.atlas, namesNow: the groups, their atlas, the ranges), run to their end (most often
    // done already, while the model loaded: env.namer).
    nameNow() {
      resize();
      let n = 0;
      while (!(namesNow(env.atlas(dpr)) && !namer.NJ)) n++;
      return n > 0;
    }, // -> whether any was left
    get gpuMB() {
      return TS.gpuMB;
    },
    get screens() {
      return screens;
    },
    refit: () => grow(true), // the GPU memory it holds; screenfuls of 64, 128 and 256 px tiles kept
    remake,
    unrefine,
    reset,
    cancelInflight,
    spun, // the noise globe was spun while another layout, or another level, showed
    settings(what) {
      // a setting changed ('soft', 'span', 'seed', 'reset' or 'all'): drop what it feeds and start fresh from the centre
      // (sh.keep, the link's keep=1: the tiles stay on screen, dimmed, and are made again)
      if (what === 'soft' || what === 'all') {
        mixCache = new Array(N);
        knownMix = [];
        ancMix = new Map();
      }
      if (what === 'span' || what === 'all') {
        anchorsNow(what === 'span', what === 'span' && !sh.keep);
        if (what === 'span') return;
      } // its tiles are made again once the stop's tables are in
      if (what === 'seed' || what === 'all') {
        qCache = new Array(N);
        ancZ = new Map();
      } // the page gives the noise globe its new field first
      if (sh.keep) remake();
      else reset();
    },
    async loadModel(code, resetView = false) {
      // each model places the classes its own way: its files, and a globe made afresh
      if (code === model && !resetView) return;
      if (code !== model) {
        GF = await globeFiles(GD, code);
        model = code;
        mixCache = new Array(N);
        knownMix = [];
        ancMix = new Map();
      }
      madeN = madeFlux = previewsN = genN = remadeN = refinedN = 0;
      busy = busyP = 0;
      for (const k in byDepth) delete byDepth[k];
      dimAt = -1e9;
      if (resetView) {
        globeFling.down();
        pointers.clear();
        gst = {};
        panSpeed = panCellSpeed = 0;
        const p0 = gr >= 0 ? [GF.points[3 * gr], GF.points[3 * gr + 1], GF.points[3 * gr + 2]] : [0, 0, 1];
        Rm = facing(p0);
        zoom = zoomGoal = clamp(S100 / (2 * meanRad), fitR() * 0.5, maxZoom());
      }
      reset(false);
    },
    // for the page's path tool: the point of the globe under a canvas position (null: off the globe), where a point
    // shows ([x, y] CSS px in the canvas, and its depth: > 0 facing the viewer), a frame's inputs there, the tile sizes
    pick(px, py) {
      const x = (px - cw / 2) / zoom,
        y = -(py - ch / 2) / zoom,
        r2 = x * x + y * y;
      if (r2 >= 1) return null;
      const zc = Math.sqrt(1 - r2);
      return [
        Rm[0] * x + Rm[3] * y + Rm[6] * zc,
        Rm[1] * x + Rm[4] * y + Rm[7] * zc,
        Rm[2] * x + Rm[5] * y + Rm[8] * zc,
      ];
    },
    project: (p) => [
      cw / 2 + (Rm[0] * p[0] + Rm[1] * p[1] + Rm[2] * p[2]) * zoom,
      ch / 2 - (Rm[3] * p[0] + Rm[4] * p[1] + Rm[5] * p[2]) * zoom,
      Rm[6] * p[0] + Rm[7] * p[1] + Rm[8] * p[2],
    ],
    inputsAt,
    tileAngle: 2 * meanRad, // a tile's size on the unit sphere
    tilePx: () => 2 * meanRad * zoom,
    radius: () => zoom, // the globe's radius, CSS px
    get epoch() {
      return epoch;
    },
    zoomBy(f) {
      zoomGoal = clamp(zoomGoal * f, fitR() * 0.5, maxZoom());
    },
    zoomPct: () => (200 * meanRad * zoom) / S100,
    zoomReset() {
      zoomGoal = clamp(S100 / (2 * meanRad), fitR() * 0.5, maxZoom());
    },
    // Smooth idle showcase step: rotate by (ax, ay) radians and glide cell size toward cellPx (0 = fit full globe)
    showcaseStep(ax, ay, cellPx, moving = true) {
      if (dead || !on) return;
      globeFling.down();
      if (ax || ay) turn(ax, ay);
      if (cellPx === 0) zoomGoal = clamp(fitR() * 0.92, fitR() * 0.5, maxZoom());
      else if (cellPx > 0) zoomGoal = clamp(cellPx / (2 * meanRad), fitR() * 0.5, maxZoom());
      if (moving) G.sched.moved();
      sh.wake();
    },
    showcaseStop() {
      globeFling.down();
      zoomGoal = zoom;
    },
    teleport() {
      // a random turn: any point of the globe, equally likely
      const u = 2 * Math.random() - 1,
        t = 2 * Math.PI * Math.random(),
        r = Math.sqrt(1 - u * u);
      Rm = facing([r * Math.cos(t), r * Math.sin(t), u]);
      globeFling.down(); // and a flick under way stops
      waveN = 0;
      cellTrail.length = 0;
      lastTrailAt = -1e9;
    },
    repreview() {
      rePv.clear();
    }, // Conv on or off: the frame draws each latent's other colouring, and has those no longer held previewed again
    // depth: what a decode of the cells in view goes to, the largest they ask for (the page's time to finish)
    counters: () => ({
      viewTotal: inView,
      left,
      leftP,
      made: madeN,
      madeFlux,
      byDepth,
      previews: previewsN,
      gen: genN,
      busy,
      busyP,
      refinedN,
      refining,
      depth: G.depthFor(sizesNow ? sizesNow.use : PX[0]),
    }),
    writeURL(q) {
      const r = (x) => +x.toFixed(4);
      q.set('rot', Rm.map(r).join(','));
      q.set('zoom', (2 * meanRad * zoom).toFixed(2));
    },
  };
}

const B_MAX = 4; // a group gives way at most two octaves after it fits: more lets one broad name (artifact, animal) stand for everything inside it over more zooms
const CAP_X = 1.5; // contiguity: how far past its share of the sphere a group may spread (more: looser groups named)
const INSIDE = 0.7; // contiguity: the share of the classes within its r90 that must be its own (less: groups mixed with others named)
const FIT = 0.9; // a name shows from where FIT of its width spans its room (buildDyn's)
const NAME_STEP = 4;
const p90 = (ks, key) => {
  // when 90% of the members fit: the member-weighted 90th percentile of key (buildDyn's)
  ks = [...ks].sort((p, q) => p[key] - q[key]);
  const part = 0.9 * ks.reduce((s, k) => s + k.n, 0);
  let acc = 0;
  for (const k of ks) {
    acc += k.n;
    if (acc >= part) return k[key];
  }
  return Infinity;
};
// the groups kept on this layout: { groups: [{ v, n, r90, anchor, kids: [{ g } | { c }] }], texts, key }
function* nameGroups(GF, tree, blocked, T) {
  const pts = GF.points,
    groups = [],
    texts = [];
  if (!tree) return { groups, texts, key: '' };
  const members = new Map(),
    kids = new Map(),
    leafOf = new Map();
  let nc = 0;
  tree.paths.forEach((p, c) => {
    if (blocked.has(c)) return;
    nc++;
    leafOf.set(p[p.length - 1], c);
    for (let d = 0; d + 1 < p.length; d++) {
      if (!members.has(p[d])) {
        members.set(p[d], []);
        kids.set(p[d], new Set());
      }
      members.get(p[d]).push(c);
      kids.get(p[d]).add(p[d + 1]);
    }
  });
  const dot = (c, u) => pts[3 * c] * u[0] + pts[3 * c + 1] * u[1] + pts[3 * c + 2] * u[2],
    idx = new Map();
  for (const [v, ms] of members) {
    if (kids.get(v).size < 2) continue; // just its only sub-group, which names it
    if (performance.now() - T.t > NAME_STEP) {
      yield;
      T.t = performance.now();
    }
    const u = [0, 0, 0];
    for (const c of ms) for (let k = 0; k < 3; k++) u[k] += pts[3 * c + k];
    const r = Math.hypot(...u);
    if (!r) continue;
    for (let k = 0; k < 3; k++) u[k] /= r;
    const n = ms.length,
      an = ms.map((c) => Math.acos(Math.min(1, Math.max(-1, dot(c, u))))).sort((p, q) => p - q),
      r90 = an[Math.ceil(0.9 * n) - 1];
    if (r90 > CAP_X * Math.acos(1 - (2 * n) / nc)) continue;
    const cr = Math.cos(r90);
    let inside = 0,
      mine = 0,
      anchor = ms[0],
      best = -2;
    for (let c = 0; c < pts.length / 3; c++) if (!blocked.has(c) && dot(c, u) >= cr) inside++;
    for (const c of ms) {
      const d = dot(c, u);
      if (d >= cr) mine++;
      if (d > best) {
        best = d;
        anchor = c;
      }
    }
    if (mine < INSIDE * inside) continue;
    idx.set(v, groups.length);
    groups.push({ v, n, r90, anchor });
    texts.push(tree.nodes[v]);
  }
  if (performance.now() - T.t > NAME_STEP) {
    yield;
    T.t = performance.now();
  }
  // a group's children: its sub-groups kept, else what names their classes, down to the classes (buildDyn's rep)
  const rep = (u) =>
    idx.has(u)
      ? [{ g: idx.get(u) }]
      : leafOf.has(u)
        ? [{ c: leafOf.get(u) }]
        : [...kids.get(u)].flatMap(rep);
  for (const g of groups) g.kids = [...kids.get(g.v)].flatMap(rep);
  return { groups, texts, key: texts.join('\n') };
}
// the names in rank order: { id, c (the class at its anchor), item (in its atlas), g (a group), w (CSS px), a, b, p (the
// rank of the group it is inside, -1 for none) } (a < b: names that never fit are left out)
function* nameRanges(GF, blocked, base, A, AG, T) {
  const pts = GF.points,
    sp = (GF.spacing ??= nearestSpacing(pts, blocked)),
    cl = [],
    one = Math.acos(1 - 2 / (pts.length / 3 - blocked.size));
  for (let c = 0; c < pts.length / 3; c++)
    if (!blocked.has(c)) {
      const w = A.width(c);
      cl[c] = {
        id: c,
        c,
        item: c,
        g: false,
        w,
        n: 1,
        a: (FIT * w) / (2 * one),
        b: Infinity,
        up: null,
      };
    }
  if (performance.now() - T.t > NAME_STEP) {
    yield;
    T.t = performance.now();
  }
  const gl = base.groups.map((g, k) => {
    const w = AG.width(k);
    return {
      id: 1000 + g.v,
      c: g.anchor,
      item: k,
      g: true,
      w,
      n: g.n,
      a: (FIT * w) / (2 * g.r90),
      b: Infinity,
      up: null,
    };
  });
  gl.forEach((l, k) => {
    const ks = base.groups[k].kids.map((r) => (r.g !== undefined ? gl[r.g] : cl[r.c]));
    for (const q of ks) q.up = l;
    l.b = Math.min(Math.max(p90(ks, 'a'), 2 * l.a), B_MAX * l.a);
  });
  const order = [...gl]
    .sort((p, q) => q.n - p.n || p.a - q.a || p.id - q.id)
    .concat(cl.filter(Boolean).sort((p, q) => sp[q.c] - sp[p.c] || p.c - q.c))
    .filter((l) => l.a < l.b);
  const rank = new Map(order.map((l, k) => [l, k]));
  const inside = (u) => {
    while (u && !rank.has(u)) u = u.up;
    return u ? rank.get(u) : -1;
  };
  return order.map(({ id, c, item, g, w, a, b, up }) => ({
    id,
    c,
    item,
    g,
    w,
    a,
    b,
    p: inside(up),
  }));
}
// The globe's names for one layout (GF), the classes left out (blocked) and the WordNet groups (tree, or null): the
// groups kept (GR), then the ranges for the atlases asked with (NR: the last made, for GR and the atlases' widths, an
// atlas made again at another ratio keeping them; NJ: those under way, NR's meanwhile if they are for GR). step(A,
// groupAtlas) does one step of about NAME_STEP ms (the groups', the groups' atlas's, or the ranges') and returns NR
// (null while the first are worked out); groupAtlas(key, texts): the page's atlas of these group names, or null until
// one for them is made (AG: the last returned). A view asks every frame (namesNow); on a globe link the page runs one to
// its end while the model loads, and hands it to the view it opens with (env.namer).
const sameWidths = (X, Y, n) => {
  for (let i = 0; i < n; i++) if (X.width(i) !== Y.width(i)) return false;
  return true;
};
const stepped = (J) => {
  const T = J.T,
    t0 = (T.t = performance.now()),
    r = J.job.next();
  J.ms += performance.now() - t0;
  J.frames++;
  return r;
};
export function createNamer(GF, tree, blocked) {
  const T0 = {},
    N = {
      GF,
      nb: blocked.size,
      GR: {
        gf: GF,
        nb: blocked.size,
        T: T0,
        job: nameGroups(GF, tree, blocked, T0),
        ms: 0,
        frames: 0,
        groups: null,
      },
      NR: null,
      NJ: null,
      AG: null,
    };
  N.drop = () => {
    if (N.NJ) N.NJ.job.return();
    N.NJ = null;
  };
  N.busy = () => !N.GR.groups || !!N.NJ; // keep frames coming
  N.step = (A, groupAtlas) => {
    const t0 = performance.now(),
      GR = N.GR;
    if (!GR.groups) {
      const r = stepped(GR);
      if (r.done) Object.assign(GR, r.value);
      return null;
    }
    const ng = GR.groups.length,
      AG = ng ? groupAtlas(GR.key, GR.texts) : null; // null until one of these groups is made
    if (!A || (ng && !AG)) return null;
    N.AG = AG;
    const cur = (J) =>
      J &&
      J.GR === GR &&
      (J.A === A || sameWidths(J.A, A, GF.points.length / 3)) &&
      (J.AG === AG || sameWidths(J.AG, AG, ng));
    if (cur(N.NR)) {
      N.NR.A = A;
      N.NR.AG = AG;
      N.drop();
      return N.NR;
    }
    if (cur(N.NJ)) {
      N.NJ.A = A;
      N.NJ.AG = AG;
    } else {
      N.drop();
      const T = {};
      N.NJ = {
        GR,
        A,
        AG,
        T,
        job: nameRanges(GF, blocked, GR, A, AG, T),
        ms: 0,
        frames: 0,
        names: null,
      };
    }
    if (performance.now() - t0 > NAME_STEP) return N.NR; // the groups' atlas took this step's share: the ranges' step next
    const J = N.NJ,
      r = stepped(J);
    if (r.done) {
      J.names = r.value;
      J.kept = new Uint8Array(r.value.length);
      J.prev = new Uint8Array(r.value.length);
      N.NR = J;
      N.NJ = null;
    }
    return N.NR;
  };
  return N;
}
