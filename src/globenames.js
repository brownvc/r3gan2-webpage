// The globe's names and grid (globeview.js), the part that needs no GPU and none of a view's state but what it is handed.
//   createNamer(GF, tree, blocked) -> N   the names' build for one layout: the groups kept, each name's zoom range and
//                                         rank, a step a frame (N.step); the page builds one too, while a model loads
//   createPlacer() -> P                   a frame's names: P.place(...) sets the sprites of those kept and fading, with
//                                         hysteresis while the view moves; P holds what the view and its tests read
//   gridLines(Ln, ...)                    the globe's edge and its grid of 11 circles, as line segments
//   NAME_SETTLE                           ms the view is still before its names are placed without hysteresis
// The view keeps what holds GPU objects or the page's env: the sprites and the lines (labels.js), namesNow (which namer,
// the groups' sprites) and when to place (globeview.js: frame). The flat maps' names are another algorithm (labels.js:
// buildDyn: fixed ranges, nothing per frame); the two share p90 and nameTree.
import { nearestSpacing } from './globe.js?v=20261214e';
import { p90, nameTree } from './labels.js?v=20261214e';
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// ---- the edge and the grid ----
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
export function gridLines(Ln, S, Rm, W, H, dpr, meanRad) {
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

// ---- the names ----
// The names: each (a class, or a WordNet group from the tree) has a fixed anchor on the sphere, a range of zooms [a, b)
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
export const NAME_SETTLE = 300; // ms: the view still this long, the names are placed again without NAME_HYST and ghosts (place), so a view at rest shows the names of the view alone
const NAME_VZ = 0.3; // names drawn only where the surface faces the viewer within 73 degrees: smaller draws them nearer the limb, where they are squeezed together and slide fastest as the globe turns; larger leaves the limb unnamed (and fewer group names in view far out)
const B_MAX = 4; // a group gives way at most two octaves after it fits: more lets one broad name (artifact, animal) stand for everything inside it over more zooms
const CAP_X = 1.5; // contiguity: how far past its share of the sphere a group may spread (more: looser groups named)
const INSIDE = 0.7; // contiguity: the share of the classes within its r90 that must be its own (less: groups mixed with others named)
const FIT = 0.9; // a name shows from where FIT of its width spans its room (buildDyn's)
const NAME_STEP = 4;
// the groups kept on this layout: { groups: [{ v, n, r90, anchor, kids: [{ g } | { c }] }], texts, key }
function* nameGroups(GF, tree, blocked, T) {
  const pts = GF.points,
    groups = [],
    texts = [];
  if (!tree) return { groups, texts, key: '' };
  const keep = tree.paths.map((p, c) => c).filter((c) => !blocked.has(c)),
    nc = keep.length,
    { members, kids, leafOf } = nameTree(tree.paths, keep); // labels.js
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
    l.b = Math.min(Math.max(p90(ks, 'a'), 2 * l.a), B_MAX * l.a); // p90 (labels.js): when 90% of the members fit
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
// A view's placer. P.place(pts, Rm, W, H, dpr, zoom, S, ov, R, hyst, Sp, Sg) places a frame's names: pts the layout's
// points (GF.points), Rm the view's rotation (rows), W x H the canvas in device px, zoom the globe's radius in CSS px
// and S in device px, ov the overlays' boxes (CSS px in the map's area), R the namer's ranges (N.step's; null: none
// yet), hyst whether the view moved in the last NAME_SETTLE ms, Sp and Sg the classes' and the groups' sprites
// (labels.js; Sg null while there are no groups). It leaves on P:
//   placed (how many placements), placedSp, placedSg, placedR (what the last was for: the view places again when one
//   differs), shown ([id, x, y, w, h, a, b] each, CSS px in the canvas: __globe.names), nLabels (their count),
//   fades ([id, opacity, drawn 1 or 0] for every name with an opacity over 0: __globe.fades), fading (an opacity is on
//   its way to 0 or 1: frames keep coming until none is), hystOn (placed with hysteresis and ghosts: placed again
//   without them once the view has settled)
// Nothing is allocated per placement but shown and fades (the two box arrays grow to the most names and overlays met).
export function createPlacer() {
  const P = {
    placed: 0,
    placedSp: null,
    placedSg: null,
    placedR: null,
    shown: [],
    fades: [],
    nLabels: 0,
    fading: false,
    hystOn: false,
    place,
  };
  let fadeAt = 0;
  let kbox = new Float64Array(0),
    obox = new Float64Array(0);
  function place(pts, Rm, W, H, dpr, zoom, S, ov, R, hyst, Sp, Sg) {
    P.placed++;
    P.placedSp = Sp;
    P.placedSg = Sg;
    P.placedR = R;
    const gap = NAME_GAP * dpr,
      g2 = gap / 2;
    let nc = 0,
      ng = 0,
      nk = 0;
    const shown = (P.shown = []),
      fades = (P.fades = []);
    // a fade starts in the frame its name is first kept or dropped (step 0); after that the frames come at full rate
    const now = performance.now(),
      step = P.fading ? (now - fadeAt) / NAME_FADE_MS : 0;
    fadeAt = now;
    P.fading = false;
    if (obox.length < 4 * ov.length) obox = new Float64Array(4 * ov.length);
    for (let i = 0; i < ov.length; i++)
      for (let j = 0; j < 4; j++) obox[4 * i + j] = ov[i][j] * dpr + (j < 2 ? -g2 : g2); // NAME_GAP / 2 more round each
    const hystOn = (P.hystOn = !!R && hyst);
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
      if (o < 1) P.fading = true;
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
      P.fading = true;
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
    P.nLabels = shown.length;
  }
  return P;
}
