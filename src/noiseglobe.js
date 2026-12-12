// The noise globe of map.html, for every layout, in two parts. Both the noise field and the small globe that shows and
// spins it are on by default for a model with noise directions (nf=0 disables the field, ng=0 starts with the small
// globe hidden; its button under the minimap, or N, toggles it). With the field on, each tile's noise along its class's 3
// strongest directions comes from a point of the small globe: a smooth random field over the map gives each tile a
// point, and each class turns that point by its own rotation. Spinning the small globe turns the rotation of the class
// its caption names (the class at the view's centre). With the field off, tiles keep their
// purely random noise and nothing here does any work. The small globe's tiles stay on the GPU: they are stored in its
// own two textures (tiles.js), made once, the first time it is shown, and it is drawn from them with WebGPU.
import { geodesic, directions, tileZ, noiseField, noisePoint } from './globe.js?v=20261209d';
import { tierShape, SAMPLE_WGSL } from './tiles.js?v=20261207o';
import { fetchRetry } from './lab.js?v=20261212a';

const unit = (v) => {
  const r = Math.hypot(...v) || 1;
  return v.map((x) => x / r);
};
const mul = (A, B) =>
  [0, 1, 2].flatMap((i) =>
    [0, 1, 2].map((j) => A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]),
  );
const tr = (A) => [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];
const ortho = (M) => {
  // re-orthonormalise rows against drift
  const r0 = unit(M.slice(0, 3)),
    r1u = M.slice(3, 6),
    d = r1u.reduce((s, x, i) => s + x * r0[i], 0),
    r1 = unit(r1u.map((x, i) => x - d * r0[i]));
  return [
    ...r0,
    ...r1,
    r0[1] * r1[2] - r0[2] * r1[1],
    r0[2] * r1[0] - r0[0] * r1[2],
    r0[0] * r1[1] - r0[1] * r1[0],
  ];
};
const I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const mixKey = (mix) => {
  let s = '';
  for (const k in mix) {
    if (s) s += ',';
    s += k + ':' + Math.round(mix[k] * 1000);
  }
  return s;
};
// A flick, as on the maps: the drag's velocity (smoothed, px/s) carries on after the release and dies away (e^-6t); a
// release more than 80 ms after the last move does not fling.
function flinger(apply) {
  let vx = 0,
    vy = 0,
    t = 0,
    on = false,
    last = 0;
  return {
    get on() {
      return on;
    },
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
      on = performance.now() - t <= 80 && Math.hypot(vx, vy) > 50;
      last = performance.now();
    },
    step() {
      const now = performance.now(),
        dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (!on) return;
      apply(vx * dt, vy * dt);
      const k = Math.exp(-6 * dt);
      vx *= k;
      vy *= k;
      if (Math.hypot(vx, vy) < 10) on = false;
    },
  };
}

// A model's noise directions, as fetched: [noiseaxes.json, noiseaxes.bin (an ArrayBuffer)], each null if it isn't there.
// The page asks for the first model's as it opens, beside the weights, and hands them over (env.axes), so that the
// first tiles do not wait for them after everything else is ready.
export const axesFiles = (GD, code) =>
  Promise.all([
    fetchRetry(GD + `imagenet_${code}_noiseaxes.json`),
    fetchRetry(GD + `imagenet_${code}_noiseaxes.bin`, (r) => r.arrayBuffer()),
  ]);

// env: G (the lab), Q (the link's parameters), $ (element by id), GD (the folder of each model's noise directions),
// sh (the page's settings, live: psi, noiseSeed, noiseStr, NOISE, latRaw, convOnly; wake() keeps frames coming, idle
// is true once the page has been left alone), held() (the MiB of GPU memory the page's views hold, counted when its
// own textures are made), axes (optional: { code, files: axesFiles(GD, code) }, already asked for).
// A layout that shows attaches itself as the host: { centre(): null or { mix, q, id, z0() } (the class mix, field
// point, an id and the base z at the view's centre), spun(classes) (these classes' noise turned;
// the host makes their tiles again), idle() (the layout has no work of its own), begun?() (it has started the first
// tile of its fill: the globe waits for that one) }.
export function createNoiseGlobe(env) {
  const { G, Q, $, GD, sh } = env;
  let waitSince = 0; // since when miniNext has waited for the host's first tile
  const wrap = $('wrap'),
    mini = $('gmini');
  let on = false,
    shown = false,
    host = null,
    model = null,
    axes = null,
    R0 = null,
    dirCache = new Map(),
    pureDirs = new Array(1000),
    dirN = 0; // directions() run so far

  // ---- each model's noise directions: per class, its 8 strongest directions of variation (noiseaxes.bin) ----
  let early = env.axes; // { code, files }: the first model's, asked for as the page opened (map.html)
  async function loadModel(code) {
    if (code === model) return;
    const files = early && early.code === code ? early.files : axesFiles(GD, code);
    early = null; // used once: a later try asks again
    const [aj, ab] = await files.catch((e) => {
      throw new Error(`its files didn’t load (${e.message}). Reload to try again`);
    });
    if (!aj || !ab) throw new Error('its files aren’t here');
    const rec = new Float32Array(ab),
      C = rec.length / 521;
    if (C !== 1000) throw new Error(`noiseaxes.bin holds ${C} classes, not 1000`);
    const a = {
      trace: new Float32Array(C),
      lambda: new Float32Array(C * 8),
      U: new Float32Array(C * 512),
    };
    for (let c = 0; c < C; c++) {
      a.trace[c] = rec[c * 521];
      a.lambda.set(rec.subarray(c * 521 + 1, c * 521 + 9), c * 8);
      a.U.set(rec.subarray(c * 521 + 9, c * 521 + 521), c * 512);
    }
    axes = a;
    R0 = Float32Array.from(aj.R0.flat());
    model = code;
    dirCache = new Map();
    pureDirs = new Array(C);
    reset(false);
  }
  function dirsFor(mix) {
    let c0 = -1,
      nc = 0;
    for (const k in mix) {
      if (mix[k] > 0) {
        c0 = +k;
        if (++nc > 1) break;
      }
    }
    if (nc === 1 && c0 >= 0 && c0 < pureDirs.length) {
      let d = pureDirs[c0];
      if (!d) {
        pureDirs[c0] = d = directions(mix, axes, R0);
        dirN++;
      }
      return d;
    }
    const key = mixKey(mix);
    let d = dirCache.get(key);
    if (!d) {
      d = directions(mix, axes, R0);
      dirN++;
      dirCache.set(key, d);
      if (dirCache.size > 20000) dirCache.delete(dirCache.keys().next().value);
    }
    return d;
  }

  // ---- the rotations: Mc holds each class whose noise was spun on its own (identity otherwise). The link carries
  // nc=class:9 numbers;.... A tile blending classes blends their turned points by its class weights, so a
  // spin reaches into the next class only through the border tiles. ----
  const parseMat = (s) => {
    const tok = (s || '').split(',');
    if (tok.length !== 9 || tok.some((x) => x.trim() === '')) return null;
    const M = tok.map(Number);
    if (!M.every(Number.isFinite)) return null;
    const n0 = Math.hypot(M[0], M[1], M[2]);
    if (!(n0 > 1e-6)) return null;
    const r0 = [M[0] / n0, M[1] / n0, M[2] / n0],
      d = M[3] * r0[0] + M[4] * r0[1] + M[5] * r0[2],
      n1 = Math.hypot(M[3] - d * r0[0], M[4] - d * r0[1], M[5] - d * r0[2]);
    return n1 > 1e-6 ? ortho(M) : null;
  };
  let NF = noiseField(sh.noiseSeed);
  const Mc = new Map();
  for (const part of (Q.get('nc') || '').split(';')) {
    const [c, m] = part.split(':'),
      M = parseMat(m);
    if (c !== '' && Number.isInteger(+c) && +c >= 0 && +c < G.names.length && M) Mc.set(+c, M);
  }
  function noiseOf(mix, q) {
    let x = 0,
      y = 0,
      z = 0;
    const q0 = q[0],
      q1 = q[1],
      q2 = q[2];
    for (const c in mix) {
      const M = Mc.get(+c),
        w = mix[c];
      if (M) {
        x += w * (M[0] * q0 + M[3] * q1 + M[6] * q2);
        y += w * (M[1] * q0 + M[4] * q1 + M[7] * q2);
        z += w * (M[2] * q0 + M[5] * q1 + M[8] * q2);
      } else {
        x += w * q0;
        y += w * q1;
        z += w * q2;
      }
    }
    const r = Math.sqrt(x * x + y * y + z * z) || 1;
    return [x / r, y / r, z / r];
  }
  const ready = () => on && axes && model === G.model;
  // A tile's z from its base z0 (N(0, I) at the typical length): on, its part along the class mix's 3 directions is
  // the noise point (tileZ); off, z0 as it is. Either way scaled by psi.
  function z(z0, mix, q) {
    if (ready()) return tileZ(dirsFor(mix).V, noiseOf(mix, q), sh.psi, z0, true);
    const out = new Float32Array(z0.length);
    for (let k = 0; k < out.length; k++) out[k] = sh.psi * z0[k];
    return out;
  }
  // Look-ahead: directions() is the page thread's one real cost per tile (0.1-1 ms, more with more classes in the mix),
  // and a tile's own work pays it inside its submit, for the whole batch at once. So a layout warms the cache ahead:
  // warm(mix) puts a mix's directions there (true: it had to compute them), and warmer(idOf, mixOf) gives the layout
  // a kick(epoch) to call as it starts a work. idOf(m) is the m-th tile to come (null: that one needs no inputs;
  // undefined: no more) and mixOf(m) its mix, read afresh by every task, so a list that changed meanwhile (a pan, a
  // new seed, new settings) is just the new list: there is nothing to cancel. Each task (a MessageChannel message,
  // between the scheduler's) computes at most one directions() and posts the next; the walk ends when the tiles to
  // come are all there. A tile looked at once is not looked at again (seen: its mix is neither built nor keyed a
  // second time) until the layout's epoch or the model changes. Directions depend on the mix and the model alone;
  // two mixes within 1/1000 of each other share a cache entry, the first comer's, as they always did, and warming
  // can change which comes first (see the layouts' notes).
  // ponytail: seen trusts the layout's epoch to change whenever a tile's mix does; where it does not, that tile is
  // just not warmed (its own work computes as before). Give kick a mix version if a profile ever shows such misses.
  function warm(mix) {
    if (!ready()) return false;
    const n = dirN;
    dirsFor(mix);
    return dirN !== n;
  }
  function warmer(idOf, mixOf) {
    const ch = new MessageChannel(),
      seen = new Set();
    let posted = false,
      epoch,
      seenFor = null;
    const post = () => {
      posted = true;
      ch.port2.postMessage(0);
    };
    ch.port1.onmessage = () => {
      posted = false;
      const n = Math.max(16, 2 * (G.options.maxBatch || 0));
      if (seenFor !== dirCache || seen.size > 20000) seen.clear(); // another model's cache; or too many to keep
      seenFor = dirCache;
      for (let m = 0, id; m < n && ready() && (id = idOf(m)) !== undefined; m++) {
        if (id === null || seen.has(id)) continue;
        seen.add(id);
        if (warm(mixOf(m))) return post();
      }
    };
    return (ep) => {
      if (ep !== epoch) seen.clear();
      epoch = ep;
      if (!posted && ready()) post();
    };
  }
  // the classes the caption names, whose noise a spin turns: the strongest at the view centre, and the next if >= 0.3
  const named = (mix) => {
    const top = Object.keys(mix)
      .sort((a, b) => mix[b] - mix[a])
      .map(Number);
    return top.length > 1 && mix[top[1]] >= 0.3 ? top.slice(0, 2) : top.slice(0, 1);
  };

  // ---- the small globe. It is drawn turned by Vm, which only a drag on it changes: it never moves on its own.
  // Underneath, Dm turns, unseen, so the noise at the view's centre is always at the front, under the ring: the point
  // drawn at s holds the noise Dm^T s. Moving the map changes what the small globe's tiles hold, not where it points. ----
  // Hm = Dm^T Vm is the noise each drawn tile holds (the tile drawn at Vm y holds Hm y). Only a move of the map changes
  // it; a spin never does, so a spin makes none of the small globe's tiles again.
  let Dm = I3.slice(),
    Vm = I3.slice(),
    Hm = I3.slice(),
    cen = null,
    cenAt = -1;
  const centre = () => {
    // the host's view centre, asked for at most every 8 ms
    const now = performance.now();
    if (now - cenAt > 8) {
      cenAt = now;
      cen = host ? host.centre() : null;
    }
    return cen;
  };
  const noiseCentre = () => {
    const c = centre();
    return c ? noiseOf(c.mix, c.q) : null;
  };
  function faceMini() {
    // the smallest turn of Dm that brings the centre's noise to the front; false: none was needed
    const n = noiseCentre();
    if (!n) return false;
    const v = [0, 1, 2].map((a) => Dm[3 * a] * n[0] + Dm[3 * a + 1] * n[1] + Dm[3 * a + 2] * n[2]);
    if (v[2] > 1 - 1e-9) return false;
    if (v[2] < -0.9999) {
      Dm = mul([1, 0, 0, 0, -1, 0, 0, 0, -1], Dm);
      return true;
    }
    const k = [v[1], -v[0], 0],
      K = [0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0],
      K2 = mul(K, K),
      f = 1 / (1 + v[2]);
    Dm = ortho(
      mul(
        [0, 1, 2, 3, 4, 5, 6, 7, 8].map((j) => (j % 4 === 0) + K[j] + K2[j] * f),
        Dm,
      ),
    );
    return true;
  }
  function spinBy(ax, ay, opts = null) {
    // rotate the named class(es)' noise by (ax, ay) radians; also rotates the small globe canvas if shown
    const c = centre();
    if (!c || !ready()) return false;
    if (!opts || opts.moveSched !== false) G.sched.moved(); // keep the GPU queue light while dragging the small globe
    if (faceMini()) Hm = mul(tr(Dm), Vm); // a move of the map since the last frame is taken up first (as in drawMini), so only the drag turns the drawn globe
    const cy = Math.cos(ax),
      sy = Math.sin(ax),
      cx = Math.cos(ay),
      sx = Math.sin(ay);
    const R = mul([1, 0, 0, 0, cx, -sx, 0, sx, cx], [cy, 0, sy, 0, 1, 0, -sy, 0, cy]);
    // the drawn globe turns by R; the view centre's noise becomes the point now at the front: M <- M Dm^T R Dm, for the
    // named classes (plus any extra visible classes requested by Preview mode)
    const X = mul(tr(Dm), mul(R, Dm));
    const cs = named(c.mix);
    if (opts && opts.extraClasses) {
      for (const k of opts.extraClasses) if (!cs.includes(k)) cs.push(k);
    }
    for (const k of cs) Mc.set(k, ortho(mul(Mc.get(k) ?? I3, X)));
    host.spun(cs);
    Dm = ortho(mul(R, Dm));
    cenAt = -1;
    // where the centre blends in classes the spin did not turn, its noise lands a little off the front: the drawn
    // globe takes up that last turn too (it is under the finger), so its tiles keep their noise: Vm = Dm Hm
    faceMini();
    Vm = ortho(mul(Dm, Hm));
    return true;
  }
  function spinMini(dx, dy) {
    // a drag (or flick) of dx, dy CSS px
    const r = mini.clientWidth / 2;
    if (!(r > 0)) return;
    spinBy(dx / r, dy / r);
  }
  const miniFling = flinger(spinMini);
  let mdrag = null,
    mid = -1; // one pointer spins it: a second finger, or another mouse button, is ignored
  mini.addEventListener('pointerdown', (e) => {
    if (e.button || mdrag) return;
    mini.setPointerCapture(e.pointerId);
    mid = e.pointerId;
    mdrag = [e.clientX, e.clientY];
    miniFling.down();
  });
  mini.addEventListener('pointermove', (e) => {
    if (!mdrag || e.pointerId !== mid) return;
    const dx = e.clientX - mdrag[0],
      dy = e.clientY - mdrag[1];
    mdrag = [e.clientX, e.clientY];
    spinMini(dx, dy);
    miniFling.move(dx, dy);
  });
  const mup = (e) => {
    if (!mdrag || e.pointerId !== mid) return;
    miniFling.up();
    mdrag = null;
  };
  const mcancel = (e) => {
    if (!mdrag || e.pointerId !== mid) return;
    miniFling.down();
    mdrag = null;
  };
  mini.addEventListener('pointerup', mup);
  mini.addEventListener('pointercancel', mcancel);

  // Its tiles: 162 points of the noise sphere, for the class mix at the view's centre, which its caption names. When
  // that mix changes, the old mix's tiles fade out and the new ones fill in.
  const mg = geodesic(2);
  let miniKey = '',
    miniMix = '',
    miniMixSince = 0;
  G.latentPool('ng', mg.n); // its tiles' latents (ids 'ng...', below) are kept apart from the maps', one per tile
  const miniMixOf = [];
  const miniRad = Array.from({ length: mg.n }, (_, i) => {
    // each cell's circumradius
    let m = 0;
    for (let j = mg.cellStart[i]; j < mg.cellStart[i + 1]; j++)
      m = Math.max(
        m,
        Math.hypot(...[0, 1, 2].map((t) => mg.corners[3 * j + t] - mg.centres[3 * i + t])),
      );
    return m;
  });
  $('minisize').onclick = () => {
    const big = wrap.classList.toggle('minibig'),
      b = $('minisize'),
      t = big ? 'Smaller noise globe' : 'Larger noise globe';
    b.setAttribute('aria-pressed', String(big));
    b.title = t;
    b.setAttribute('aria-label', t);
    drawnCh = -1;
  };
  // ---- its tiles and its picture, on the GPU ----
  // The store (tiles.js): a 32 px tier for the latent previews and a 64 px tier for the decodes, 170 slots each: the 162
  // cells and the takes in flight, so a tile made again never takes the slot of one still shown. One layer each (476 and
  // 924 px, 4 MiB), the same on every window. A cell draws its 64 px tile once it is decoded (miniDec), else its 32 px one.
  // Should a slot be taken from a tile that shows, the cell is made again.
  const SPECS = [
    {
      name: '32',
      px: 32,
      slots: 170,
      onEvict: (i) => {
        if (!miniDec[i]) miniOf[i] = '';
      },
    },
    {
      name: '64',
      px: 64,
      slots: 170,
      onEvict: (i) => {
        if (miniDec[i]) {
          miniDec[i] = false;
          if (!T32.has(i)) miniOf[i] = '';
        }
      },
    },
  ];
  const MIB = SPECS.reduce((n, t) => n + tierShape(t.px, t.slots).bytes, 0) / 2 ** 20;
  let TS = null,
    T32 = null,
    T64 = null,
    gpu = null,
    building = null;
  const slotOf = (i) => (miniDec[i] ? T64 : T32).slotOf(i); // the slot cell i is drawn from (undefined: it has no tile)
  const stored = () => {
    let t = 0;
    if (TS) for (let i = 0; i < mg.n; i++) if (slotOf(i) !== undefined) t++;
    return t;
  }; // the cells that have a tile
  // The picture, in one pass on #gmini itself (premultiplied: a disc on a transparent square), back to front: the disc
  // with its grid (instance 0 of a triangle over the whole canvas), the cells, the ring (instance 1 of that triangle).
  const WGSL = `
// r0 to r2: Vm's rows; sz: the canvas's px, the disc's radius in px, device px per CSS px; g: each tier's layout in the
// store (tiles.js: store.geom)
struct U { r0: vec4f, r1: vec4f, r2: vec4f, sz: vec4f, g: array<vec4f, 2> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> cells: array<vec4f>;  // per cell: centre + circumradius, then 6 corners (a pentagon repeats its last)
@group(0) @binding(2) var<storage, read> inst: array<vec4u>;   // cell, tier, slot, alpha (a float's bits)
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var t32: texture_2d_array<f32>;
@group(0) @binding(5) var t64: texture_2d_array<f32>;
struct B { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) k: u32 };
@vertex fn vbg(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> B {
  return B(vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0), k);
}
@fragment fn fbg(v: B) -> @location(0) vec4f {
  let r = u.sz.y; let q = (v.pos.xy - 0.5 * u.sz.x) / r; let d = length(q);  // the pixel on the unit disc, y down
  // the disc: #3a4a66 to #0e1420 along a 2D canvas's radial gradient from a circle of r / 10 a third of the way up and
  // left to the disc's own: the largest t whose circle (centre and radius both blended by t) passes through the pixel
  let pd = q + 1.0 / 3.0; let a = 2.0 / 9.0 - 0.81; let b = (pd.x + pd.y) / 3.0 + 0.09; let c = dot(pd, pd) - 0.01;
  let t = clamp((b - sqrt(max(b * b - a * c, 0.0))) / a, 0.0, 1.0);
  var col = mix(vec3f(58.0, 74.0, 102.0), vec3f(14.0, 20.0, 32.0), t) / 255.0;
  // a coordinate grid fixed to the noise globe, so its turning shows: a line every 30 degrees of latitude and longitude
  // of the sphere's point under the pixel (Vm^T s), one device px wide, white at 0.28
  let s = vec3f(q.x, -q.y, sqrt(max(1.0 - d * d, 0.0)));
  let p = u.r0.xyz * s.x + u.r1.xyz * s.y + u.r2.xyz * s.z;
  let f = vec2f(asin(clamp(p.y, -1.0, 1.0)), atan2(p.z, p.x)) * (6.0 / 3.14159265);
  let e = abs(fract(f - 0.5) - 0.5) / max(fwidth(f), vec2f(1e-6));
  col = mix(col, vec3f(1.0), 0.28 * clamp(1.0 - min(e.x, e.y), 0.0, 1.0));
  let disc = clamp((1.0 - d) * r + 0.5, 0.0, 1.0);
  // the ring: #E8B04A, 6 CSS px in radius and 2 wide
  let ring = clamp(u.sz.z + 0.5 - abs(d * r - 6.0 * u.sz.z), 0.0, 1.0);
  return select(vec4f(col, 1.0) * disc, vec4f(232.0, 176.0, 74.0, 255.0) / 255.0 * ring, v.k == 1u);
}
struct O { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) ts: vec2u, @location(2) @interpolate(flat) look: vec2f };
fn rot(p: vec3f) -> vec3f { return vec3f(dot(u.r0.xyz, p), dot(u.r1.xyz, p), dot(u.r2.xyz, p)); }
// each tile is a cell of the sphere, a fan of 6 triangles, with its image laid upright on the cell's tangent plane (as
// globeview.js's cells) and shaded towards the edge; look: its alpha, its shade
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O {
  let it = inst[ii]; let b = it.x * 8u; let c4 = cells[b]; let c = rot(c4.xyz);
  let tri = vi / 3u; let k = vi % 3u;
  var q = c;
  if (k == 1u) { q = rot(cells[b + 1u + tri].xyz); }
  if (k == 2u) { q = rot(cells[b + 1u + (tri + 1u) % 6u].xyz); }
  var up = vec3f(0.0, 1.0, 0.0) - c.y * c;
  if (length(up) < 1e-4) { up = vec3f(0.0, 0.0, 1.0) - c.z * c; }
  up = normalize(up); let rt = cross(up, c); let d = q - c;
  var o: O;
  o.pos = vec4f(q.xy * (2.0 * u.sz.y / u.sz.x), 0.5, 1.0);
  o.uv = vec2f(0.5) + vec2f(dot(d, rt), -dot(d, up)) / (2.0 * c4.w);
  o.ts = it.yz; o.look = vec2f(bitcast<f32>(it.w), 1.0 - 0.45 * (1.0 - c.z));
  return o;
}
${SAMPLE_WGSL}
@fragment fn fs(i: O) -> @location(0) vec4f {
  var col: vec4f;
  if (i.ts.x == 1u) {
    let b = tileAt(u.g[1], i.ts.y, i.uv);
    col = textureSampleLevel(t64, smp, b.xy, i32(b.z), 0.0);
  } else {
    let a = tileAt(u.g[0], i.ts.y, i.uv);
    col = textureSampleLevel(t32, smp, a.xy, i32(a.z), 0.0);
  }
  return vec4f(col.rgb * i.look.y, 1.0) * i.look.x;
}`;
  // Made once, the first time the small globe is shown: its two textures, inside an out-of-memory check (caps.js: fit),
  // then what draws it. -> '' when it can be shown, or why it cannot: its memory could not be had.
  async function build() {
    const dev = G.device,
      fit = await G.caps.fit(
        [{ mib: MIB, make: () => G.tiles.store(SPECS) }],
        (S) => S.destroy(),
        env.held ? env.held() : 0,
      );
    if (!fit)
      return `The noise globe needs ${Math.round(MIB)} MB of GPU memory that does not seem free here.`;
    const format = navigator.gpu.getPreferredCanvasFormat(),
      ctx = mini.getContext('webgpu');
    ctx.configure({ device: dev, format, alphaMode: 'premultiplied' });
    const cellData = new Float32Array(mg.n * 32);
    for (let i = 0; i < mg.n; i++) {
      const s = mg.cellStart[i],
        k = mg.cellStart[i + 1] - s;
      cellData.set(mg.centres.subarray(3 * i, 3 * i + 3), i * 32);
      cellData[i * 32 + 3] = miniRad[i];
      for (let j = 0; j < 6; j++) {
        const q = 3 * (s + Math.min(j, k - 1));
        cellData.set(mg.corners.subarray(q, q + 3), i * 32 + 4 + 4 * j);
      }
    }
    const cellBuf = dev.createBuffer({
      size: cellData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    dev.queue.writeBuffer(cellBuf, 0, cellData);
    const instBuf = dev.createBuffer({
      size: mg.n * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const uniBuf = dev.createBuffer({
      size: 96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const module = dev.createShaderModule({ code: WGSL }),
      over = {
        color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      };
    const pipe = (v, f) =>
      dev.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: v },
        fragment: { module, entryPoint: f, targets: [{ format, blend: over }] },
      });
    const bgPipe = pipe('vbg', 'fbg'),
      cellPipe = pipe('vs', 'fs');
    const store = fit.value,
      uni = { binding: 0, resource: { buffer: uniBuf } };
    gpu = {
      dev,
      ctx,
      uniBuf,
      instBuf,
      bgPipe,
      cellPipe,
      bgBind: dev.createBindGroup({ layout: bgPipe.getBindGroupLayout(0), entries: [uni] }),
      cellBind: dev.createBindGroup({
        layout: cellPipe.getBindGroupLayout(0),
        entries: [
          uni,
          { binding: 1, resource: { buffer: cellBuf } },
          { binding: 2, resource: { buffer: instBuf } },
          { binding: 3, resource: dev.createSampler({ magFilter: 'linear', minFilter: 'linear' }) },
          ...store.tiers.map((T, t) => ({ binding: 4 + t, resource: T.view() })),
        ],
      }),
    };
    [T32, T64] = store.tiers;
    TS = store;
    return '';
  }
  let looping = false,
    lastMini = 0,
    drawnCh = -1,
    drawnS = 0,
    drawnDpr = 0,
    drawnMix = '',
    drawnFade = -1;
  const drawnVm = new Float64Array(9).fill(NaN);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) drawnCh = -1;
  });
  const vis = () => on && shown && !!host && !!TS;
  const inst = new Uint32Array(mg.n * 4),
    instA = new Float32Array(inst.buffer),
    uni = new Float32Array(24);
  function drawMini() {
    if (!vis()) {
      looping = false;
      return;
    }
    requestAnimationFrame(drawMini); // first, so an error below costs one frame, not the small globe
    const now = performance.now();
    // left alone with nothing under way: 4 frames a second, not 60 (see wake in map.html)
    if (mdrag || miniFling.on) G.sched.moved();
    if (mdrag || miniFling.on || miniPend.size) sh.wake();
    if (sh.idle && now - lastMini < 250) return;
    lastMini = now;
    const dpr = devicePixelRatio || 1,
      s = Math.round(mini.clientWidth * dpr),
      resized = mini.width !== s || mini.height !== s;
    if (resized) {
      mini.width = s;
      mini.height = s;
    }
    if (!s || G.lost) return; // nothing to draw on, or with
    miniFling.step();
    if (faceMini()) Hm = mul(tr(Dm), Vm);
    const D = Vm,
      fade = Math.max(0, 1 - (now - miniMixSince) / 500); // another class's tiles fade out over 0.5 s
    let vmChanged = false;
    for (let k = 0; k < 9; k++) {
      if (D[k] !== drawnVm[k]) {
        vmChanged = true;
        break;
      }
    }
    const fading = fade > 0 || drawnFade > 0;
    if (
      !sh.idle &&
      !resized &&
      !vmChanged &&
      !fading &&
      s === drawnS &&
      dpr === drawnDpr &&
      TS.changed === drawnCh &&
      miniMix === drawnMix
    )
      return; // nothing changed since the last draw (the next frame is already asked for, above)
    drawnS = s;
    drawnDpr = dpr;
    drawnCh = TS.changed;
    drawnMix = miniMix;
    drawnFade = fade;
    for (let k = 0; k < 9; k++) drawnVm[k] = D[k];
    let n = 0;
    for (let i = 0; i < mg.n; i++) {
      // the cells facing the viewer that have a tile
      const slot = slotOf(i);
      if (slot === undefined) continue;
      const a = miniMixOf[i] === miniMix ? 1 : fade;
      if (a <= 0) continue;
      if (
        D[6] * mg.centres[3 * i] + D[7] * mg.centres[3 * i + 1] + D[8] * mg.centres[3 * i + 2] <=
        0
      )
        continue;
      inst[4 * n] = i;
      inst[4 * n + 1] = miniDec[i] ? 1 : 0;
      inst[4 * n + 2] = slot;
      instA[4 * n + 3] = a;
      n++;
    }
    uni[0] = D[0];
    uni[1] = D[1];
    uni[2] = D[2];
    uni[3] = 0;
    uni[4] = D[3];
    uni[5] = D[4];
    uni[6] = D[5];
    uni[7] = 0;
    uni[8] = D[6];
    uni[9] = D[7];
    uni[10] = D[8];
    uni[11] = 0;
    uni[12] = s;
    uni[13] = s / 2 - 2 * dpr;
    uni[14] = dpr;
    uni[15] = 0;
    uni.set(TS.geom, 16);
    const { dev, ctx } = gpu;
    dev.queue.writeBuffer(gpu.uniBuf, 0, uni);
    if (n) dev.queue.writeBuffer(gpu.instBuf, 0, inst, 0, 4 * n);
    const enc = dev.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: ctx.getCurrentTexture().createView(),
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    pass.setPipeline(gpu.bgPipe);
    pass.setBindGroup(0, gpu.bgBind);
    pass.draw(3, 1, 0, 0);
    if (n) {
      pass.setPipeline(gpu.cellPipe);
      pass.setBindGroup(0, gpu.cellBind);
      pass.draw(18, n);
    }
    // the ring: the noise at the view's centre, which the small globe always turns to its front
    pass.setPipeline(gpu.bgPipe);
    pass.setBindGroup(0, gpu.bgBind);
    pass.draw(3, 1, 0, 1);
    pass.end();
    dev.queue.submit([enc.finish()]);
  }
  // A tile drawn at Vm y holds the noise Hm y, so its key carries that turn (rounded: a small turn keeps the
  // tiles; a spin leaves Hm as it is, so it keeps them all). The tiles facing the viewer get their Conv-decoded
  // latent (32 px, cheap) and then their 64 px TAEF2 decode from the kept 'ng' latents, taking turns with the map's
  // tiles; the back follows once the map is idle or the globe is spun. Front first; old tiles stay drawn until
  // replaced. While the map moves across classes, a new key is taken only once it stays settled for SETTLE_MS.
  const miniOf = [],
    miniDec = [],
    miniPend = new Set(),
    SETTLE_MS = 220;
  let nextKey = '',
    nextSince = 0,
    keyNo = 0, // keyNo: counts the keys taken, for the ids the lab keeps the tiles' latents under
    pendPv = 0, // preview cells currently in flight (decodes wait for pendPv === 0, then pipeline cleanly)
    miniWaveN = 0;
  function reset(resetRot = false) {
    miniFling.down();
    mdrag = null;
    miniKey = '';
    nextKey = '';
    nextSince = 0;
    keyNo++;
    miniWaveN = 0;
    miniOf.length = 0;
    miniDec.length = 0;
    miniMix = '';
    miniMixOf.length = 0;
    miniMixSince = 0;
    if (TS) TS.clear();
    drawnCh = -1;
    drawnMix = '';
    drawnFade = -1;
    cenAt = -1;
    if (resetRot) {
      Mc.clear();
      Dm = I3.slice();
      Vm = I3.slice();
      Hm = I3.slice();
      drawnVm.fill(NaN);
    }
  }
  // the small globe's tiles, as a source of the scheduler (sched.js: 'mini'): the next adaptive batch, if one may start
  function miniNext(can) {
    if (!can.mini || !vis() || !ready() || sh.switching) return null;
    const c = centre();
    if (!c) return null;
    // the host's first tile goes first: it is the one the eye is on (for at most 250 ms: a view with nothing to make
    // never begins)
    if (host.begun && !host.begun()) {
      if (performance.now() - (waitSince ||= performance.now()) < 250) return null;
    } else waitSince = 0;
    const H = Hm,
      mix = c.mix,
      mk = mixKey(mix);
    const key = [
      mk,
      c.id,
      sh.span,
      sh.psi,
      sh.noiseSeed,
      sh.noiseStr,
      G.model,
      G.options.half,
      G.options.gHalf,
      sh.latRaw,
      H.map((x) => Math.round(x * 20)).join(),
    ].join('|'); // id: its base z
    // Another class only once the camera has stopped (sched.js: no view change for MOVE_MS): a pan or turn across the
    // map passes over many classes, and the globe would start each one's tiles and caption on the way (12 Dec).
    if (miniMix && mk !== miniMix && G.sched.state === 'moving') return null;
    if (key !== miniKey) {
      if (key !== nextKey) {
        nextKey = key;
        nextSince = performance.now();
      }
      // On first open (nothing built yet), start immediately instead of sitting blank for SETTLE_MS.
      if (miniKey && performance.now() - nextSince < SETTLE_MS) return null;
    }
    if (key !== miniKey) {
      miniKey = key;
      keyNo++;
      miniWaveN = 0;
    }
    if (mk !== miniMix) {
      miniMix = mk;
      miniMixSince = performance.now();
      sh.wake();
      // the caption's second line: the share of the variation the 3 directions carry, for the classes it names
      // ponytail: the "(at ψ = 1)" note follows ψ only when the mix next changes
      const nm = named(mix).map((t) => G.names[t]);
      $('minivar').textContent =
        `${Math.round(100 * dirsFor(mix).share)}% of ` +
        (nm.length > 1 ? `the variation of ${nm[0]} and ${nm[1]}` : `${nm[0]}’s variation`) +
        (sh.psi !== 1 ? ' (at ψ = 1)' : '');
    }
    // Never hold more in-flight takes than the spare slots above mg.n (196 - 162 = 34), so a live tile is never evicted.
    const maxInflight = Math.min(32, Math.max(1, Math.min(T32.cap, T64.cap) - mg.n));
    if (miniPend.size >= maxInflight) return null;
    const idle = host.idle(),
      front = (k) =>
        Vm[6] * mg.centres[3 * k] + Vm[7] * mg.centres[3 * k + 1] + Vm[8] * mg.centres[3 * k + 2];
    // The cells facing the viewer first, previews then their decodes, taking turns with the map's tiles (the
    // scheduler's weights); the rest wait until the map has nothing to make or the globe is being spun. -0.15: a cell
    // whose centre is just past the limb still shows (162 cells, about 9 degrees across each).
    const spin = !!mdrag || miniFling.on,
      seen = (k) => idle || spin || front(k) > -0.15;
    let dec = false;
    const cand = [];
    for (let k = 0; k < mg.n; k++)
      if (miniOf[k] !== key && !miniPend.has(k) && seen(k)) cand.push([front(k), k]);
    // the full decoder is too slow for 162 small tiles; Conv alone: latents are all there is
    if (!cand.length && pendPv === 0 && !sh.convOnly && G.options.decoder !== 'flux2') {
      dec = true;
      for (let k = 0; k < mg.n; k++)
        if (!miniDec[k] && !miniPend.has(k) && miniOf[k] === key && seen(k)) cand.push([front(k), k]);
    }
    if (!cand.length) return null;
    cand.sort((a, b) => b[0] - a[0]);
    const pv = !dec && !!G.preview,
      d64 = G.depthFor(64),
      kNo = keyNo,
      firstIdx = cand[0][1],
      kept0 = dec && G.hasLatent(`ng${kNo}:${firstIdx}`),
      canBatch = pv ? !!G.previewBatch : !!G.generateBatch,
      bCap =
        canBatch && G.runtimeBatchCap
          ? G.runtimeBatchCap({
              kind: pv ? 'preview' : 'image',
              depth: pv ? 32 : d64,
              moving: spin, // its own spin only: the map's work beside it takes turns, it is not a movement
              waveN: miniWaveN,
              kept: kept0,
            })
          : 1;
    // Keep batches moderate while the main map is busy (so #gmini fills in ~0.3 s without stalling the map);
    // use full adaptive batches when the map is idle.
    const bMax = Math.max(1, Math.min(bCap, idle ? 16 : 8, maxInflight - miniPend.size));
    const batch = [firstIdx];
    for (let j = 1; j < cand.length && batch.length < bMax; j++) {
      const ci = cand[j][1];
      if (dec && G.hasLatent(`ng${kNo}:${ci}`) !== kept0) continue;
      batch.push(ci);
    }
    const B = batch.length;
    miniWaveN += B;
    for (const ci of batch) miniPend.add(ci);
    if (pv) pendPv += B;
    const V = dirsFor(mix).V,
      z0 = c.z0(),
      cv = Float32Array.from(G.classVec(mix)),
      T = pv ? T32 : T64,
      src = pv && sh.latRaw ? 1 : 0;
    const makeZ = (ci) => {
      const y0 = mg.centres[3 * ci],
        y1 = mg.centres[3 * ci + 1],
        y2 = mg.centres[3 * ci + 2],
        q = [
          H[0] * y0 + H[1] * y1 + H[2] * y2,
          H[3] * y0 + H[4] * y1 + H[5] * y2,
          H[6] * y0 + H[7] * y1 + H[8] * y2,
        ];
      return tileZ(V, q, sh.psi, z0);
    };
    return {
      kind: 'mini',
      n: B,
      run: () => {
        const recs = [];
        const finish = () => {
          for (const rec of recs) if (!rec.shown) T.cancel(rec.ci, rec.slot, rec.tg.gen);
          for (const ci of batch) miniPend.delete(ci);
          if (pv) pendPv -= B;
        };
        try {
          const items = batch.map((ci) => {
            const slot = T.take(ci),
              tg = T.target(slot, src),
              keep = `ng${kNo}:${ci}`,
              rec = { ci, slot, tg, shown: false },
              baseSink = G.tiles.sink([tg], () => key === miniKey);
            const commit = () => {
              if (key !== miniKey || !T.commit(ci, slot, tg.gen)) return false;
              if (pv) T64.drop(ci); // its decode was an earlier key's
              miniOf[ci] = key;
              miniDec[ci] = !pv;
              miniMixOf[ci] = mk;
              sh.wake();
              return true;
            };
            const sink = {
              live: baseSink.live,
              encode(e, srcs, stamp) {
                const ok = baseSink.encode(e, srcs, stamp);
                if (ok) G.tiles.defer(() => (rec.shown = commit()));
                return ok;
              },
            };
            recs.push(rec);
            return {
              inputs: () => ({ z: makeZ(ci), c: cv }),
              keepId: keep,
              sink,
            };
          });
          const p =
            B === 1
              ? pv
                ? G.preview(items[0].inputs, null, sh.NOISE, items[0].keepId, items[0].sink)
                : G.generate(items[0].inputs, null, sh.NOISE, undefined, items[0].keepId, items[0].sink, d64)
              : pv
                ? G.previewBatch(items, sh.NOISE)
                : G.generateBatch(items, sh.NOISE, d64);
          return p.catch((e) => console.error(e)).finally(finish);
        } catch (e) {
          finish();
          return Promise.reject(e);
        }
      },
    };
  }
  // Priority 1, as the map and the globe: the scheduler gives it turns on the GPU's queue beside them, by tiles made.
  G.sched.source({ name: 'noise globe', priority: 1, weight: 2, next: miniNext }); // two cells per map tile
  setInterval(() => {
    if (vis() && ready() && !sh.switching) G.sched.poke();
  }, 50); // its key settles with time (SETTLE_MS), not with an event

  function refresh() {
    // shown while it is on and a layout is attached
    const v = vis();
    for (const id of ['gmini', 'minicap', 'minisize']) $(id).hidden = !v;
    wrap.classList.toggle('ng', v);
    if (!v) {
      miniFling.down();
      mdrag = null;
    } else {
      drawnCh = -1;
      if (ready()) G.sched.poke();
      if (!looping) {
        looping = true;
        requestAnimationFrame(drawMini);
      }
    }
  }
  // The named classes' rotations as a code to read and copy: each as a rotation vector in degrees (axis times angle).
  function code() {
    const c = centre();
    if (!ready() || !c) return '';
    const deg = (M) => {
      const a = Math.acos(Math.max(-1, Math.min(1, (M[0] + M[4] + M[8] - 1) / 2))),
        s = 2 * Math.sin(a);
      const v =
        a < 1e-6
          ? [0, 0, 0]
          : Math.abs(s) < 1e-6
            ? [180, 0, 0]
            : [M[7] - M[5], M[2] - M[6], M[3] - M[1]].map((x) => ((x / s) * a * 180) / Math.PI);
      return v.map((x) => (Math.abs(x) < 0.05 ? '0' : x.toFixed(1))).join(', ');
    };
    return named(c.mix)
      .map((k) => `${G.names[k]}: ${deg(Mc.get(k) ?? I3)}`)
      .join('; ');
  }
  let onSeq = 0;
  return {
    get on() {
      return on;
    }, // the field is in the tiles' noise
    get shown() {
      return on && shown;
    }, // the small globe is asked for
    // -> a promise of '' once it shows or is put away, or of why it cannot be shown (it then stays away). The first
    // time, its textures are made (build); a second call meanwhile waits on the same build.
    async setShown(b) {
      shown = b;
      cenAt = -1;
      let why = '';
      if (b && !TS) {
        try {
          why = await (building ??= build().finally(() => {
            building = null;
          }));
        } catch (e) {
          console.error(e);
          why = `The noise globe couldn’t start: ${e.message || e}`;
        }
        if (why) shown = false;
      }
      refresh();
      return why;
    },
    get tiles() {
      return TS;
    }, // its store (null until it is first shown), for the tests
    async setOn(b) {
      const req = ++onSeq,
        target = G.model;
      if (b && model !== target) await loadModel(target);
      if (req !== onSeq || (b && model !== G.model)) return;
      on = b;
      cenAt = -1;
      refresh();
    },
    attach(h) {
      host = h;
      cenAt = -1;
      refresh();
    },
    detach(h) {
      if (host === h) {
        host = null;
        refresh();
      }
    },
    seed() {
      NF = noiseField(sh.noiseSeed);
    }, // a new noise seed: a new field (the hosts drop the points they cached)
    reset,
    spinBy,
    field: (p) => noisePoint(NF, p),
    z,
    warm,
    warmer,
    code,
    writeURL(q) {
      const r = (x) => +x.toFixed(4);
      if (on && !shown) q.set('ng', 0);
      else q.delete('ng'); // on by default: only record ng=0 when hidden
      // nf=0 (the field off) is only ever the link's own: a field that is off because it has not loaded yet, or failed
      // to, must not turn itself off for the next visit
      if (on) q.delete('nf');
      q.delete('nm');
      if (Mc.size) q.set('nc', [...Mc].map(([c, M]) => `${c}:${M.map(r).join(',')}`).join(';'));
      else q.delete('nc');
    },
    state: () => ({
      on,
      shown: vis(),
      tiles: stored(),
      decoded: miniDec.filter(Boolean).length,
      n: mg.n,
      spun: Object.fromEntries(Mc),
      view: Vm.slice(),
      front: Dm.slice(6, 9),
      centre: noiseCentre(),
      caption: `${$('minicapt').textContent}\n${$('minivar').textContent}`,
      key: miniKey,
    }),
  };
}
