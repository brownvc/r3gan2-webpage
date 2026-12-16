// Tiles that stay on the GPU: one store module for every view of map.html. A view makes its own store from it: array
// textures of bordered slots, one texture per tile size, all created when the view is built and never grown. A tile is
// written into its slots by the store pass, in the submit that made its image, and drawn from them by the view's own
// shader through SAMPLE_WGSL. Nothing here reads a tile back, except the tests' readTile. The flat map's renderer is
// here too (T.flat); the globe's is globeview.js.
//   LAYER, tierShape, slotRect, createSlots   a tier's layout and its slots' owners (pure; LAYER, slotRect and
//                                      createSlots are exported for the tests)
//   BAND, bandWeight                   the fade between two stored sizes (pure)
//   capTier, FLAT_ROOM, GLOBE_ROOM     the cap fallback: the largest size whose store holds the view (pure)
//   decodeDepth                        how deep a tile is decoded for the size it is drawn from (pure)
//   tkey, tij, ti, tj                  a flat map tile's (i, j) as one number, and back (pure; ti and tj: i or j
//                                      alone, no array)
//   globeSizes, flatSizes, cellsAt     what each view holds, from the window and the map's parameters (pure)
//   windowGrew                         when a view's stores are fitted again to a larger window (pure)
//   createPyrIndex                     the far-zoom pyramid's blocks and pages (pure)
//   tileTable, tableRec, flatAddr, cellAddr   one record per tile of its slots in every tier and its state bits (pure)
//   PREVIEW, PREV_ONLY, REFINED, RAW, STALE, STALE_OLD   the state bits
//   SAMPLE_WGSL, tileChoiceCode        WGSL: drawing a tile from a store; which stored size a view drawing from the
//                                      table draws a tile from
//   createTiles(device) -> T           T.store(tiers), T.sink(targets, live), T.presenter(canvas), T.pyramid({ pages }),
//                                      T.flat(...): the GPU part
// Nothing touches the GPU or the DOM at import, and usage flags are numbers, so Node runs the pure part
// (tests/tiles_test.mjs).

// ---- a tier's layout ----
// Every slot has a one-pixel border of its tile's own edge colours, so a slot is px + 2 across and drawing a tile with
// a linear filter never reaches its neighbour. A layer is as many slots across as fit in LAYER px (64 tiles of 256 px),
// and no wider than the slots asked for need.
export const LAYER = 2064;
export function tierShape(px, slots) {
  const step = px + 2,
    per = Math.min(Math.floor(LAYER / step), Math.ceil(Math.sqrt(slots))),
    side = per * step,
    layers = Math.ceil(slots / (per * per));
  return { px, step, per, side, layers, cap: per * per * layers, bytes: side * side * 4 * layers };
}
// A slot's corner in its layer, border included (the tile starts at x + 1, y + 1); slots go row by row, layer by layer.
export function slotRect(shape, slot) {
  const p2 = shape.per * shape.per,
    r = slot % p2;
  return {
    x: (r % shape.per) * shape.step,
    y: Math.floor(r / shape.per) * shape.step,
    layer: Math.floor(slot / p2),
  };
}

// ---- a switch of stored size, faded ----
// A view switches a tile to the next stored size once the tile is larger on screen (device px) than the size it is
// drawn from: each switch point is that size's px, so no size is drawn magnified (unless its view's stores cannot hold
// the larger one: the cap fallback, capTier below). Near a switch point, when the tile holds both
// sizes, the two are drawn and mixed across a band below it, where neither is magnified: the larger copy's weight, 0
// at at / band and 1 at the switch point `at`, smooth and even in log scale (so zooming in and out cross it alike).
// BAND: the band's width as a ratio, 1.25 squared (the fade starts at at / BAND); globeview.js's WGSL copy of
// bandWeight takes it from here.
export const BAND = 1.5625;
export function bandWeight(s, at, band = BAND) {
  const x = Math.min(1, Math.max(0, Math.log(s / at) / Math.log(band) + 1));
  return x * x * (3 - 2 * x);
}

// ---- the cap fallback ----
// A store that holds fewer tiles than its view shows would evict tiles in view and make them again forever, so a view
// draws from a smaller size instead, magnified: from tier t (an index into caps, the stores' slot counts, smallest
// size first), the largest tier at or below t whose store holds the n tiles in view with room to spare (n at most
// room * caps[t]); tier 0 is the last resort, whatever it holds. -> a tier. The one rule of both views: map.html's and
// globe.js's tierFor call it, and globeview.js's WGSL tierFor is its copy in whole numbers (tests/tiles_test.mjs).
// FLAT_ROOM: the flat map's room (n: the most tiles its window can show at a zoom), a tenth to spare.
// GLOBE_ROOM: the globe's room (n: the cells in view now), a fifth to spare.
export const FLAT_ROOM = 0.9,
  GLOBE_ROOM = 0.8;
export function capTier(t, n, caps, room) {
  while (t > 0 && n > room * caps[t]) t--;
  return t;
}

// ---- how deep a tile is decoded ----
// A tile drawn from a size of px px is decoded only as far as that size needs: to the shallowest of depths (lab.js:
// TAEF2's stages with a head, and its full 256 px decode) at least px. A decode to depth d is stored to every size up to
// d (the store pass shrinks it) and to none above, so a tile's sizes say how deep it was made. -> a depth in depths
export const decodeDepth = (px, depths) => depths.find((d) => d >= px) ?? depths[depths.length - 1];
// A flat map tile's key: one number for (i, j), exact for |i|, |j| < 2^25 (33554432 = 2^25, 67108864 = 2^26). Not an
// 'i,j' string: a frame looks up every tile in view (up to 55,000) in up to seven Maps, and a string key would be made
// and hashed for each lookup.
export const tkey = (i, j) => (j + 33554432) * 67108864 + i + 33554432;
export const ti = (k) => (k % 67108864) - 33554432,
  tj = (k) => Math.floor(k / 67108864) - 33554432,
  tij = (k) => [ti(k), tj(k)];

// ---- who holds each slot ----
// A tile is written to a slot when its work is submitted and shown only once that work is done (its fence), so a slot
// is taken first and committed later:
//   take(key) -> slot      a freed slot if there is one, else the next of the ring that is off screen, whose tile
//                          loses it (onEvict(key) if it was shown). The key's own shown slot stays shown until the commit.
//   seen(slot)             a renderer drew from the slot in this frame (now(): the store's frame count)
//   gen(slot)              the number of this take of the slot, read at once: what its owner shows from then on
//   owns(slot, gen)        whether that take still awaits its fence there. A slot can be taken again first (the ring came
//                          round, or a clear): then the earlier take must write nothing there, and the store pass does
//                          not (createTiles: sink), since by then the slot is another tile's.
//   commit(key, slot, gen) -> false if the slot was taken again or cleared since; else the key now shows this slot and
//                          its earlier one is freed
//   cancel(key, slot, gen) the take came to nothing (a stale result): the slot is free again
//   has, slotOf, keys, size: the tiles shown;  drop(key, slot?): a shown tile gives up its slot;  clear(): everything does
// Freed slots go first because every make takes a fresh slot: a store with a slot for every tile keeps them all only
// if a remade tile's old slot is used before the ring evicts anyone.
// The ring passes over a slot drawn in the last LATELY frames (a tile evicted while on screen is wanted and made again
// at once, and may evict another), one still awaiting its fence, and the one its own tile shows; a tile just made
// counts as drawn. Only when every slot is one of those does it take its next whatever it is. A store whose renderer
// never counts frames (now() stays 0) therefore keeps the plain ring.
// opts.index: who shows which slot, { get(key), set(key, slot), delete(key), clear() } (default: a Map; a store with a
// table: the table, tileTable). set is called only by a commit that succeeds, delete whenever a shown tile loses its
// slot (evicted by a take, or a drop), so a slot taken again before its earlier take's fence is never in it.
// opts.kept(key), read at each take: whether a shown tile is on screen, in place of "drawn in the last LATELY frames"
// (a slot taken or drawn this frame still counts).
// opts.changed(), called on every commit, drop, eviction and clear: what a store counts (S.changed).
const LATELY = 4,
  NEVER = -(2 ** 30);
export function createSlots(cap, onEvict = () => {}, now = () => 0, opts = {}) {
  const changed = opts.changed || (() => {});
  const key = new Array(cap),
    st = new Uint8Array(cap); // per slot: its tile, and 0 free, 1 taken, 2 shown
  const own = new Uint32Array(cap),
    drawn = new Int32Array(cap).fill(NEVER); // per slot: its takes so far; the frame it was last drawn in
  const kept = (s, k, f, K) =>
    (K ? (st[s] === 2 && K(key[s])) || drawn[s] === f : f - drawn[s] < LATELY) ||
    st[s] === 1 ||
    (st[s] === 2 && key[s] === k);
  const mine = (k, s, g) =>
    !opts.dead && st[s] === 1 && key[s] === k && (g === undefined || own[s] === g);
  const shown = opts.index || new Map(),
    free = [];
  let next = 0,
    n = 0; // n: the slots shown
  return {
    take(k) {
      const f = now(),
        K = opts.kept;
      let s = free.pop(),
        evicted,
        wasShown = false;
      if (s === undefined) {
        let c = 0;
        s = next;
        while (c < cap && kept(s, k, f, K)) {
          s = (s + 1) % cap;
          c++;
        }
        if (c === cap) {
          s = next;
          if (st[s] === 2 && key[s] === k && cap > 1) s = (s + 1) % cap;
        } // all kept: the next, but not the slot this tile is showing
        next = (s + 1) % cap;
        if (st[s] === 2) {
          wasShown = true;
          evicted = key[s];
          n--;
          shown.delete(evicted);
        }
      }
      key[s] = k;
      st[s] = 1;
      own[s]++;
      drawn[s] = f;
      if (wasShown) {
        onEvict(evicted);
        changed();
      }
      return s;
    },
    seen(s) {
      drawn[s] = now();
    },
    gen: (s) => own[s],
    owns: (s, g) => !opts.dead && st[s] === 1 && own[s] === g,
    commit(k, s, g) {
      if (!mine(k, s, g)) return false;
      const old = shown.get(k);
      if (old !== undefined) {
        st[old] = 0;
        free.push(old);
      } else n++;
      st[s] = 2;
      shown.set(k, s);
      changed();
      return true;
    },
    cancel(k, s, g) {
      if (mine(k, s, g)) {
        st[s] = 0;
        free.push(s);
      }
    },
    has: (k) => shown.get(k) !== undefined,
    slotOf: (k) => shown.get(k),
    *keys() {
      for (let s = 0; s < cap; s++) if (st[s] === 2) yield key[s];
    },
    // s: the slot, when the index no longer has it (a store's table gave the tile's record to a stranger)
    drop(k, s = shown.get(k)) {
      if (s !== undefined && st[s] === 2 && key[s] === k) {
        n--;
        shown.delete(k);
        st[s] = 0;
        free.push(s);
        changed();
        return true;
      }
      return false;
    },
    // the ring carries on from where it was, so a take still awaiting its fence is not handed the same slot again
    clear() {
      shown.clear();
      st.fill(0);
      drawn.fill(NEVER);
      free.length = 0;
      n = 0;
      changed();
    },
    get size() {
      return n;
    },
    cap,
  };
}

// ---- the table: one record per tile, of its slot in every tier and its state bits ----
// What the page reads (and a renderer, from a GPU copy, S.tableBuffer) to know where a tile is: a Uint32Array of
// `entries` records of rec = tableRec(nTiers) words, [tag, flags, slot + 1 in each tier], tag 0 an empty record: 8 words
// (32 bytes) up to 6 tiers, one more for each tier past that (the flat map's 7: 9). addr(key) ->
// [entry, tag >= 1]: two tiles of one entry (flatAddr: 512 apart) have different tags, and showing one where the other's
// record sits empties it (show returns the other: the store makes it give up its slots in every tier). keys holds each
// record's tile for that, on the CPU only.
//   slotOf(key, tier), show(key, tier, slot) -> stranger, hide(key, tier), flag(key, bit, on), flagOf(key, bit),
//   clear(tier?) (one tier's slots, or everything), dirtyRows() (rows of 512 records written since clean),
//   dirtySpans() (coalesced [startEntry, entryCount] runs of 64-record dirty chunks for syncTable), clean()
// STALE: made for settings since changed (a remake), drawn dimmed (staleDim), fading in from the last remake, until its
// new image replaces it; STALE_OLD: already stale at that remake, so dimmed fully (a second remake keeps it dim)
export const PREVIEW = 1,
  PREV_ONLY = 2,
  REFINED = 4,
  RAW = 8,
  STALE = 16,
  STALE_OLD = 32; // RAW: the globe's colouring of a preview
// The flat map's tiles: the plane is wrapped every 512 tiles; the tag says which 512 x 512 block the tile is in. i's
// block has 15 bits, not 16, so that the largest tag is 2^31 and every tag fits a u32 above 0 (with 16 for both, the
// block of (-1, -1) would be 2^32, which a u32 holds as 0, "empty"): blocks 2^24 tiles apart share a tag. The page
// tells them apart by the record's key (tileTable: keys), so each is a stranger to the other there.
export const flatAddr = (k) => {
  const [i, j] = tij(k);
  return [(j & 511) * 512 + (i & 511), 1 + ((i >> 9) & 0x7fff) * 65536 + ((j >> 9) & 0xffff)];
};
export const cellAddr = (k) => [k, 1]; // the globe's cells: one record each
export const tableRec = (nTiers) => Math.max(8, nTiers + 2);
const DIRTY_CHUNK = 64,
  DIRTY_SHIFT = 6;
export function tileTable(entries, nTiers, addr) {
  const R = tableRec(nTiers),
    words = new Uint32Array(entries * R),
    keys = new Float64Array(entries),
    nChunks = Math.ceil(entries / DIRTY_CHUNK),
    dirtyFlag = new Uint8Array(nChunks),
    dirtyList = [];
  let allDirty = false;
  const mark = (e) => {
    if (allDirty) return;
    const c = e >> DIRTY_SHIFT;
    if (!dirtyFlag[c]) {
      dirtyFlag[c] = 1;
      dirtyList.push(c);
    }
  };
  const at = (k) => {
    const [e, tag] = addr(k);
    return words[e * R] === tag && keys[e] === k ? e * R : -1;
  }; // the tile's record's first word, or -1
  const vacate = (o) => {
    if (!words.subarray(o + 2, o + 2 + nTiers).some((v) => v)) words[o] = words[o + 1] = 0;
  }; // no slot left: no record
  return {
    words,
    rec: R,
    slotOf(k, t) {
      const o = at(k),
        v = o < 0 ? 0 : words[o + 2 + t];
      return v ? v - 1 : undefined;
    },
    show(k, t, s) {
      const [e, tag] = addr(k),
        o = e * R;
      let stranger;
      if (words[o] !== tag || keys[e] !== k) {
        if (words[o]) stranger = keys[e];
        words.fill(0, o, o + R);
        words[o] = tag;
        keys[e] = k;
      }
      words[o + 2 + t] = s + 1;
      mark(e);
      return stranger;
    },
    hide(k, t) {
      const o = at(k);
      if (o < 0) return;
      words[o + 2 + t] = 0;
      vacate(o);
      mark(o / R);
    },
    flag(k, bit, on) {
      const o = at(k);
      if (o < 0) return;
      words[o + 1] = on ? words[o + 1] | bit : words[o + 1] & ~bit;
      mark(o / R);
    },
    flagOf: (k, bit) => {
      const o = at(k);
      return o >= 0 && (words[o + 1] & bit) !== 0;
    },
    // Simplification: one tier's clear reads every record (512 x 512 for the flat map); clears are rare (new settings,
    // a window remade)
    clear(t) {
      if (t === undefined) {
        words.fill(0);
        for (let i = 0; i < dirtyList.length; i++) dirtyFlag[dirtyList[i]] = 0;
        dirtyList.length = 0;
        allDirty = entries > 0;
        return;
      }
      for (let e = 0; e < entries; e++)
        if (words[e * R + 2 + t]) {
          words[e * R + 2 + t] = 0;
          mark(e);
          vacate(e * R);
        }
    },
    dirtySpans() {
      if (allDirty) return entries > 0 ? [[0, entries]] : [];
      if (!dirtyList.length) return [];
      dirtyList.sort((a, b) => a - b);
      const out = [];
      let s = dirtyList[0],
        e = s;
      for (let i = 1; i < dirtyList.length; i++) {
        const c = dirtyList[i];
        if (c === e + 1) e = c;
        else {
          const a = s * DIRTY_CHUNK;
          out.push([a, Math.min(entries, (e + 1) * DIRTY_CHUNK) - a]);
          s = e = c;
        }
      }
      const a = s * DIRTY_CHUNK;
      out.push([a, Math.min(entries, (e + 1) * DIRTY_CHUNK) - a]);
      return out;
    },
    dirtyRows() {
      if (allDirty) return Array.from({ length: Math.ceil(entries / 512) }, (_, r) => r);
      const rows = new Set();
      for (let i = 0; i < dirtyList.length; i++) rows.add(dirtyList[i] >> 3);
      return [...rows].sort((a, b) => a - b);
    },
    clean() {
      allDirty = false;
      for (let i = 0; i < dirtyList.length; i++) dirtyFlag[dirtyList[i]] = 0;
      dirtyList.length = 0;
    },
  };
}

// ---- what each view holds ----
// Sizes whose tiles are only needed for what is on screen hold `screens` screenfuls at the zoom where they show most
// tiles, up to fixed capacities, which are for two screenfuls and scale with `screens` (so that where they bind, one
// screenful still asks for less: the memory fit's fallback); a store with a slot for every tile of the map is sized by
// the map. W, H: the view in device px. small: a phone or tablet (lab.js's SMALL_DEVICE). mib: the GPU memory the view
// then holds.
const MIB = 2 ** 20,
  tierBytes = (tiers) => tiers.reduce((n, t) => n + tierShape(t.px, t.slots).bytes, 0);
export const cellsAt = (level) => 10 * 4 ** level + 2; // the globe's tiles at a mesh level
// A view's stores follow a larger window (its grow), asked every frame: the canvas (W x H) is larger than the stores were
// sized for (sizedW x sizedH), no fit is under way (growing), this size has not been tried and failed (grewAt: the
// sizedAt of the last fit that found no room), the canvas has kept this size for more than 500 ms (sizedAt: when it
// last changed), and the view is still (state: the scheduler's). now: the clock (ms), for the tests.
export const windowGrew = (
  { W, H, sizedW, sizedH, growing, sizedAt, grewAt },
  state,
  now = performance.now(),
) =>
  (W > sizedW || H > sizedH) &&
  !growing &&
  sizedAt !== grewAt &&
  now - sizedAt > 500 &&
  state === 'still';
const HEX = (3 * Math.sqrt(3)) / 8; // a hexagon's area over the square of its corner-to-corner width
const memScale = (budgetMB, memGB) => {
  if (budgetMB != null) return Math.max(0.2, Math.min(1, budgetMB / 1024));
  if (memGB != null && memGB < 8) return Math.max(0.25, Math.min(1, (memGB / 8) ** 1.15));
  return null;
};
const lerpCaps = (lo, hi, s, unit = null) => {
  const t = Math.max(0, Math.min(1, (s - 0.2) / 0.8));
  if (t >= 1) return hi.slice();
  return hi.map((h, i) => {
    const v = lo[i] + (h - lo[i]) * t;
    return unit ? Math.max(unit[i], Math.round(v / unit[i]) * unit[i]) : Math.round(v);
  });
};
// The globe: its smallest size holds every cell (and the takes in flight); 32, 64, 128 and 256 px hold the cells in
// view at the px of the size below them (the smallest size's, 32, 64, 128) a cell, past which globe.js's tierFor draws
// them. Level 8's smallest size is 8 px. The last two tiers (r16/r8 and r32) hold the raw colouring of latent previews
// so that Conv toggles instantaneously and previews render at full 32 x 32 px on screen (matching flatSizes).
export function globeSizes({ level, W, H, screens = 2, small = false, budgetMB = null, memGB = null }) {
  const cells = cellsAt(level),
    all = cells + 64,
    px = [level < 8 ? 16 : 8, 32, 64, 128, 256],
    ms = memScale(budgetMB, memGB),
    CAP =
      ms != null
        ? lerpCaps([3600, 961, 900, 64], [14400, 7688, 6750, 512], small && budgetMB == null ? Math.min(ms, 0.5) : ms)
        : small
          ? [7200, 1922, 2475, 128]
          : [14400, 7688, 6750, 512];
  const inView = (c) => Math.min(cells / 2, ((W + c) * (H + c)) / (HEX * c * c));
  const lru = CAP.map((c, i) => ({
    name: String(px[i + 1]),
    px: px[i + 1],
    slots: Math.min(Math.ceil((c * screens) / 2), all, Math.ceil(screens * inView(px[i]))),
  }));
  const tiers = [
    { name: String(px[0]), px: px[0], slots: all },
    ...lru,
    { name: 'r' + px[0], px: px[0], slots: Math.min(25992, all) },
    { name: 'r32', px: 32, slots: lru[0].slots },
  ];
  // with the tiers: the cell buffer (128 bytes a cell), the tile table (tableRec(7)*4 bytes a cell) and the instance and morph buffers
  return {
    cells,
    tiers,
    mib:
      (tierBytes(tiers) +
        cells * (128 + tableRec(tiers.length) * 4) +
        (Math.ceil(cells / 2) + 1024) * 32) /
      MIB,
  };
}
// The flat map: each size holds the tiles on screen at the fewest device px a tile it is drawn at: the px of the size
// below it, past which it is drawn (16 for the 16 px size too, under which the pyramid draws); the far-zoom pyramid
// holds, in pages of 512 px (1 MiB), the screen at the level drawn and every coarser one, at the zoom where that is
// most. r16 and r32 hold the latent previews' raw colouring, with the slots of 16 and 32 (close in, previews are
// drawn from 32 px), so that the Conv switch need not make them again. As on the globe, the 256 px ceiling is as many
// as it held before the 128 px size was added (900, small 300), and the 128 px one two screenfuls at 64 px a tile of a
// 3840 x 2160 view (4,433; small: a 1170 x 2532 phone's, 1,686), in whole layers of 225 slots. The 16, 32 and 64 px
// ceilings are whole layers: 4, 4 and 8 (small: 2, 2 and 4) of 12,996, 3,600 and 961 slots. When budgetMB or memGB < 8
// is provided, tier ceilings and pyramid pages scale continuously with available memory rather than a binary cliff.
export function flatSizes({ W, H, screens = 2, small = false, budgetMB = null, memGB = null }) {
  const ms = memScale(budgetMB, memGB),
    sEff = ms != null ? (small && budgetMB == null ? Math.min(ms, 0.5) : ms) : null,
    baseCap =
      sEff != null
        ? lerpCaps(
            [12996, 3600, 1922, 450, 128],
            [51984, 14400, 7688, 4500, 900],
            sEff,
            [12996, 3600, 961, 225, 64],
          )
        : small
          ? [25992, 7200, 3844, 1800, 300]
          : [51984, 14400, 7688, 4500, 900],
    CAP = baseCap.map((c) => Math.ceil((c * screens) / 2)),
    PX = [16, 32, 64, 128, 256];
  const tiers = PX.map((px, i) => {
    const s = PX[Math.max(0, i - 1)];
    return {
      name: String(px),
      px,
      slots: Math.min(CAP[i], Math.ceil(screens * (W / s + 2) * (H / s + 2))),
    };
  });
  tiers.push({ ...tiers[0], name: 'r16' }, { ...tiers[1], name: 'r32' });
  const held = (s, P) =>
    [8, 4, 2, 1]
      .filter((Q) => Q <= P)
      .reduce(
        (n, Q) => n + (Math.ceil((W * Q) / (512 * s)) + 1) * (Math.ceil((H * Q) / (512 * s)) + 1),
        0,
      );
  const maxPages =
    sEff != null
      ? Math.max(32, 16 * Math.round((32 + (384 - 32) * Math.max(0, Math.min(1, (sEff - 0.2) / 0.8))) / 16))
      : small
        ? 96
        : 384;
  const pages = Math.min(
    maxPages,
    16 * Math.ceil((screens * Math.max(held(4, 8), held(2, 4), held(1, 2))) / 16),
  );
  return { tiers, pages, mib: tierBytes(tiers) / MIB + pages };
}

// ---- the far-zoom pyramid's index: which page holds which tiles ----
// For views with more tiles than the tiers hold. The plane is cut into blocks of blk x blk tiles. A block keeps each
// tile's state (done: 0 nothing, 1 latent preview, 2 decoded) and, for each level p = 8, 4, 2, 1 px a tile, the pages
// (blk px squares of a texture) that hold its tiles shrunk to p px: p x p pages a block (at p = 8 a page holds 64 x 64
// tiles, at p = 1 one holds the whole block). The pages are a fixed number, handed out as tiles are made:
//   cells(i, j, level, frameNo)  when a tile's work is submitted -> where it is written, one { page, x, y, p, fresh,
//                                held() } per level that has a page (fresh: the page was just given, so it is cleared
//                                first; held(): the page is still that block's), or null if the tile is already made
//                                past `level` (a decoded tile is never replaced by a preview)
//   mark(i, j, level)            when that work is done (its fence): the tile's state
//   quads(s, i0, i1, j0, j1, frameNo) -> [{ page, sx, sy, sw, ci, cj, n }]: what draws tiles [i0, i1] x [j0, j1] at s px
//                                a tile, from the level with the smallest p at least s (so it is only ever shrunk):
//                                page's square (sx, sy, sw) shows the n x n tiles from (ci * n, cj * n). With a frame
//                                number the blocks drawn count as drawn in that frame; without one (the minimap) not.
//   blocks, blockAt(i, j), madeAt(i, j), clear(pages); changed: a count that rises on every mark and clear
// A level takes a free page; with none free, the least recently drawn block gives up all of its pages, but never one
// drawn in the last 4 frames (its tiles would be made again and again). Failing that the two finest levels go without,
// and are drawn from a coarser one (the sx, sy, sw of quads); the two coarsest, without which a tile would not show at
// all, take the page of the finest level that has one, from the block least recently drawn. Coarsest first, so that the
// finest are the ones to go without.
export function createPyrIndex({ pages, blk = 512, levels = [8, 4, 2, 1] }) {
  const blocks = new Map(),
    free = [];
  let last = null,
    changed = 0;
  const bkey = (a, b) => (a + 2 ** 20) * 2 ** 21 + (b + 2 ** 20);
  function clear(n = pages) {
    pages = n;
    blocks.clear();
    last = null;
    free.length = 0;
    for (let p = n - 1; p >= 0; p--) free.push(p);
    changed++;
  }
  clear();
  function blockAt(i, j) {
    // the block holding tile (i, j), or undefined
    const a = Math.floor(i / blk),
      b = Math.floor(j / blk);
    if (last && last.a === a && last.b === b && blocks.get(last.k) === last) return last;
    const B = blocks.get(bkey(a, b));
    if (B) last = B;
    return B;
  }
  const touch = (B) => {
    blocks.delete(B.k);
    blocks.set(B.k, B);
  }; // most recently drawn last
  const at = (B, i, j) => (j - B.b * blk) * blk + i - B.a * blk;
  const madeAt = (i, j) => {
    const B = blockAt(i, j);
    return B ? B.done[at(B, i, j)] : 0;
  };
  function pageFor(B, L, frameNo) {
    if (!free.length)
      for (const old of [...blocks.values()]) {
        if (old === B || frameNo - (old.drawn ?? -1e9) < 4) continue;
        blocks.delete(old.k);
        for (const l of old.pg) for (const p of l) if (p !== undefined) free.push(p);
        if (free.length) break;
      }
    if (free.length) return free.pop();
    if (L >= levels.length - 2)
      for (let M = 0; M < L; M++)
        for (const X of blocks.values()) {
          const c = X.pg[M].findIndex((p) => p !== undefined);
          if (c >= 0) {
            const p = X.pg[M][c];
            X.pg[M][c] = undefined;
            return p;
          }
        }
    return undefined;
  }
  function cells(i, j, level, frameNo) {
    let B = blockAt(i, j);
    if (!B) {
      const a = Math.floor(i / blk),
        b = Math.floor(j / blk);
      B = {
        a,
        b,
        k: bkey(a, b),
        done: new Uint8Array(blk * blk),
        pg: levels.map((p) => new Array(p * p)),
        drawn: undefined,
      };
      blocks.set(B.k, B);
    }
    if (B.done[at(B, i, j)] > level) return null;
    touch(B);
    const ti = i - B.a * blk,
      tj = j - B.b * blk,
      out = [];
    for (let L = levels.length - 1; L >= 0; L--) {
      const p = levels[L],
        n = blk / p,
        c = Math.floor(tj / n) * p + Math.floor(ti / n);
      let page = B.pg[L][c];
      const fresh = page === undefined;
      if (fresh) {
        page = pageFor(B, L, frameNo);
        if (page === undefined) continue;
        B.pg[L][c] = page;
      }
      out.unshift({
        page,
        x: (ti % n) * p,
        y: (tj % n) * p,
        p,
        fresh,
        held: () => B.pg[L][c] === page && blocks.get(B.k) === B,
      });
    }
    return out;
  }
  function mark(i, j, level) {
    const B = blockAt(i, j);
    if (B) B.done[at(B, i, j)] = level;
    if (B && B.old && level) B.old[at(B, i, j)] = 0; // made again: no longer old (map.html: oldAt)
    changed++;
  }
  function quads(s, i0, i1, j0, j1, frameNo) {
    const L = Math.max(
        0,
        levels.findLastIndex((p) => p >= s),
      ),
      p = levels[L],
      n = blk / p,
      out = [];
    for (let cj = Math.floor(j0 / n); cj <= Math.floor(j1 / n); cj++)
      for (let ci = Math.floor(i0 / n); ci <= Math.floor(i1 / n); ci++) {
        const B = blocks.get(bkey(Math.floor(ci / p), Math.floor(cj / p)));
        if (!B) continue;
        let page = B.pg[L][(cj - B.b * p) * p + ci - B.a * p],
          sx = 0,
          sy = 0,
          sw = blk;
        for (let L2 = L + 1; page === undefined && L2 < levels.length; L2++) {
          // a level that went without: a coarser one
          const p2 = levels[L2],
            n2 = blk / p2,
            ci2 = Math.floor((ci * n) / n2),
            cj2 = Math.floor((cj * n) / n2);
          page = B.pg[L2][(cj2 - B.b * p2) * p2 + ci2 - B.a * p2];
          sx = (ci * n - ci2 * n2) * p2;
          sy = (cj * n - cj2 * n2) * p2;
          sw = n * p2;
        }
        if (page === undefined) continue;
        out.push({ page, sx, sy, sw, ci, cj, n });
        if (frameNo !== undefined && B.drawn !== frameNo) {
          touch(B);
          B.drawn = frameNo;
        }
      }
    return out;
  }
  return {
    blocks,
    blockAt,
    madeAt,
    cells,
    mark,
    quads,
    clear,
    get changed() {
      return changed;
    },
  };
}

// ---- the store pass: a decoder's image buffer -> a slot, border included ----
// I is FP32 RGB, [pixel][channel], w px across from float `off` (fastgan.js's image, the FLUX.2 decoder's, a latent
// preview). Each target texel is the plain mean, in stored values, of the (w / px)^2 source texels under it (the ratios
// are whole, so the box filter is exact), read at clamp(position - 1, 0, px - 1) so that the border repeats the edge.
// One pass per target, drawn as instance k so that it reads its own row of U. A presenter (below) draws a canvas with
// the same code and no border.
const STORE_WGSL = `
struct P { at: vec4u, src: vec4u };  // at: the slot's corner (x, y), the tile's px, source texels per texel; src: first float, source width, border px, layer px (vsq)
@group(0) @binding(0) var<storage, read> I: array<f32>;
@group(0) @binding(1) var<storage, read> U: array<P>;
struct V { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) k: u32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return V(vec4f(p * 2.0 - 1.0, 0.0, 1.0), k);
}
@vertex fn vsq(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
  let p = U[k]; let step = f32(p.at.z + 2u * p.src.z);
  let q = vec2f(p.at.xy) + vec2f(f32(i & 1u), f32(i >> 1u)) * step;
  let inv = 2.0 / f32(p.src.w);
  return V(vec4f(q.x * inv - 1.0, 1.0 - q.y * inv, 0.0, 1.0), k);
}
@fragment fn fs(v: V) -> @location(0) vec4f {
  let p = U[v.k]; let f = p.at.w;
  let t = vec2u(clamp(vec2i(v.pos.xy) - vec2i(p.at.xy) - i32(p.src.z), vec2i(0), vec2i(i32(p.at.z) - 1))) * f;
  var c = vec3f(0.0);
  for (var j = 0u; j < f; j++) { for (var i = 0u; i < f; i++) {
    let q = p.src.x + ((t.y + j) * p.src.y + t.x + i) * 3u;
    c += vec3f(I[q], I[q + 1u], I[q + 2u]);
  } }
  return vec4f(c / f32(f * f), 1.0);
}
@fragment fn fz() -> @location(0) vec4f { return vec4f(0.0); }  // nothing here: a pyramid page before its first tile`;

// A square of the far-zoom pyramid or a smaller cascaded tier, from a tile's copy in a larger tier: each texel is the
// plain mean of the (parent px / child px)^2 texels under it. src.w packs (layerPx << 1) | border (0 for pyramid, 1 for tier).
const DOWN_WGSL = `
struct P { at: vec4u, src: vec4u };
@group(0) @binding(0) var T: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> U: array<P>;
struct V { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) k: u32 };
@vertex fn vsq(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
  let p = U[k]; let b = p.src.w & 1u; let step = f32(p.at.z + 2u * b);
  let q = vec2f(p.at.xy) + vec2f(f32(i & 1u), f32(i >> 1u)) * step;
  let inv = 2.0 / f32(p.src.w >> 1u);
  return V(vec4f(q.x * inv - 1.0, 1.0 - q.y * inv, 0.0, 1.0), k);
}
@fragment fn fs(v: V) -> @location(0) vec4f {
  let p = U[v.k]; let f = p.at.w; let b = i32(p.src.w & 1u);
  let t = vec2u(clamp(vec2i(v.pos.xy) - vec2i(p.at.xy) - b, vec2i(0), vec2i(i32(p.at.z) - 1))) * f + p.src.xy;
  var c = vec4f(0.0);
  for (var j = 0u; j < f; j++) { for (var i = 0u; i < f; i++) { c += textureLoad(T, t + vec2u(i, j), p.src.z, 0); } }
  return c / f32(f * f);
}`;

// Many squares of the pyramid at once, each from a tile's copy in a tier, as DOWN_WGSL: one instance a square, its
// parameters in a vertex buffer (at: the square's corner in its layer, its px, tile texels per texel; src: the tile's
// corner inside its border, and its layer). A pyramid layer is 2048 px.
const PAINT_WGSL = `
@group(0) @binding(0) var T: texture_2d_array<f32>;
struct V { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) at: vec4u, @location(1) @interpolate(flat) src: vec4u };
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) at: vec4u, @location(1) src: vec4u) -> V {
  let p = vec2f(at.xy) + vec2f(f32(i & 1u), f32(i >> 1u)) * f32(at.z);
  return V(vec4f(p.x / 1024.0 - 1.0, 1.0 - p.y / 1024.0, 0.0, 1.0), at, src);
}
@fragment fn fs(v: V) -> @location(0) vec4f {
  let f = v.at.w; let t = (vec2u(v.pos.xy) - v.at.xy) * f + v.src.xy;
  var c = vec4f(0.0);
  for (var j = 0u; j < f; j++) { for (var i = 0u; i < f; i++) { c += textureLoad(T, t + vec2u(i, j), v.src.z, 0); } }
  return c / f32(f * f);
}`;

// What every renderer includes to draw from a store. g: the tier's row of store.geom (slots across a layer, a slot's
// px with its border, the layer's px); uv 0..1 spans the tile exactly, inside its border. tileAt -> xy: the position
// in the layer, 0..1; z: the layer.
// tileColor: the tile's colour over one pixel. fw: fwidth(uv), taken by the caller where control flow is uniform. A
// pixel that covers more than one texel (the tile drawn smaller than it is stored) is the mean of k x k bilinear taps
// spread evenly across it, k the texels it spans on its longer side (up to 4): close to a box filter over the pixel's
// footprint, so a tile shrunk while zooming does not shimmer. The smaller tiers are the smaller copies (and the far
// pyramid the coarser ones), so a view draws each tile from a size near its size on screen and needs few taps, except
// for a fallback drawn from a much larger copy. The border keeps a tap at the edge on its own tile.
export const SAMPLE_WGSL = `
fn tileAt(g: vec4f, slot: u32, uv: vec2f) -> vec3f {
  let per = u32(g.x); let p2 = per * per; let r = slot % p2;
  let at = vec2f(f32(r % per), f32(r / per)) * g.y + 1.0 + clamp(uv, vec2f(0.0), vec2f(1.0)) * (g.y - 2.0);
  return vec3f(at / g.z, f32(slot / p2));
}
// A tile's colour over a pixel's footprint fw (in uv): one bilinear tap while the pixel covers at most one texel;
// beyond that k x k, k = ceil(F) from 2 to 4 (F: texels the pixel covers on its longer axis), spread evenly over
// +-(F - 1) / 2 texels on each axis, so the filter widens smoothly from a single tap (no step as the zoom changes), is
// the usual 2 x 2 supersample at a 2x shrink, and a tile drawn from a much larger copy does not shimmer.
// ponytail: 4 x 4 at most; past a 4x shrink the taps spread apart (mipmaps, if that ever shows).
fn tileColor(t: texture_2d_array<f32>, s: sampler, g: vec4f, slot: u32, uv: vec2f, fw: vec2f) -> vec4f {
  let n = g.y - 2.0; let f = fw * n; let F = max(f.x, f.y);
  if (F <= 1.0) { let p = tileAt(g, slot, uv); return textureSampleLevel(t, s, p.xy, i32(p.z), 0.0); }
  let k = u32(clamp(ceil(F), 2.0, 4.0)); let o = max(f - 1.0, vec2f(0.0)) / n;
  var c = vec4f(0.0);
  for (var b = 0u; b < k; b++) { for (var a = 0u; a < k; a++) {
    let p = tileAt(g, slot, uv + (vec2f(f32(a), f32(b)) / f32(k - 1u) - 0.5) * o);
    c += textureSampleLevel(t, s, p.xy, i32(p.z), 0.0);
  } }
  return c / f32(k * k);
}
// A stale tile (STALE): f (0..1, the fade's progress since the remake) of the way to 38% brightness, 30% desaturated.
fn staleDim(c: vec3f, f: f32) -> vec3f { return mix(c, vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722))), 0.3 * f) * (1.0 - 0.62 * f); }`;

// Which stored size a tile is drawn from, for a view that draws from the tile table on the GPU (the flat map's
// drawView; the globe). s: the tile's slot + 1 in five sizes, smallest first (0: none; the globe, with four, passes 0
// first). top: the largest size the zoom asks for (1 to 4). w[k] (k = 1, 2, 3): the fade weight (bandWeight) between
// sizes k and k + 1, used only strictly between 0 and 1 and when the tile has both. flags: bit 0, a larger size than
// asked for when nothing smaller is held (the smallest held); bit 1, no fade between sizes 1 and 2. -> size a from slot
// sa, mixed with size b from slot sb by w (0: a alone); ok 0: nothing to draw. In order: a fade, the largest first, if
// the tile has both; the largest size asked for that it has, down to 2; size 1, then 0; then (bit 0) a larger one.
export const tileChoiceCode = `
struct Choice { a: u32, sa: u32, b: u32, sb: u32, w: f32, ok: u32 };
fn tileChoice(s5: array<u32, 5>, top: u32, w4: vec4f, flags: u32) -> Choice {
  var s = s5; var w = w4;  // (indexed by a variable)
  for (var k = 3u; k >= 1u; k--) {
    if (k == 1u && (flags & 2u) != 0u) { break; }
    if (w[k] > 0.0 && w[k] < 1.0 && s[k] != 0u && s[k + 1u] != 0u) { return Choice(k, s[k] - 1u, k + 1u, s[k + 1u] - 1u, w[k], 1u); }
  }
  for (var k = min(top, 4u); k >= 2u; k--) { if (s[k] != 0u) { return Choice(k, s[k] - 1u, 0u, 0u, 0.0, 1u); } }
  if (s[1] != 0u) { return Choice(1u, s[1] - 1u, 0u, 0u, 0.0, 1u); }
  if (s[0] != 0u) { return Choice(0u, s[0] - 1u, 0u, 0u, 0.0, 1u); }
  if ((flags & 1u) != 0u) { for (var k = 2u; k <= 4u; k++) { if (s[k] != 0u) { return Choice(k, s[k] - 1u, 0u, 0u, 0.0, 1u); } } }
  return Choice(0u, 0u, 0u, 0u, 0.0, 0u);
}`;

// The far-zoom pyramid's texture: pages of 512 px (createPyrIndex's blk), 16 to a layer of 2048 px, with no border.
// Where no tile has been written a page is clear (alpha 0), so that what is under it shows (the minimap's colours).
const PAGE = 512,
  pageAt = (page) => ({ layer: page >> 4, x: (page & 3) * PAGE, y: ((page >> 2) & 3) * PAGE });

// The flat maps' renderer: tiles from a store's tiers and pages from a pyramid, as squares on the canvas. One instance
// each: its square in canvas px (exact: the vertex shader puts its edges on whole pixels and maps the texture from
// the exact square, so no tile is resized by a rounding that changes from frame to frame), the part drawn (a tile:
// 0..1; a page: the part of it, in its texels), and where it is: tier and slot (tier n, the tier count, is the pyramid, with its page),
// and for a tile fading between two sizes (bandWeight) the other size's tier and slot and its weight. A tile is drawn
// by tileColor (SAMPLE_WGSL). A page is sampled half a texel inside its part, so it never shows its neighbour's edge,
// and a pixel over more than one of its texels takes k x k taps across it, as a tile's does. n: the store's tiers (the
// five sizes, then the raw 16 and 32: the flat map's); rec: its table's words a record (tableRec).
// vv draws a view straight from the store's tile table instead (drawView): one instance per tile of a rectangle.
const flatCode = (n, rec) => `
// the canvas in px; each tier's layout (store.geom); the view drawn from the table (vv): at = its tile (i0, j0)'s
// corner in px and the px a tile, fade = the fades (tileChoice's w); ij = i0, j0, its columns, top; world = the tiles
// drawn (iMin, jMin, iMax, jMax); raw.x: latent previews drawn from the raw sizes; raw.y: the stale tiles' dimming
// (staleDim's f) x 65535
struct U { size: vec4f, g: array<vec4f, ${n}>, at: vec4f, fade: vec4f, ij: vec4i, world: vec4i, raw: vec4u };
struct I { rect: vec4f, uv: vec4f, src: vec4u };  // src: tier, slot (or page), the other tier (255: none) + its weight x 65535 << 16, its slot
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> inst: array<I>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var pyr: texture_2d_array<f32>;
${Array.from({ length: n }, (_, t) => `@group(0) @binding(${4 + t}) var t${t}: texture_2d_array<f32>;`).join('\n')}
@group(0) @binding(${4 + n}) var<storage, read> tab: array<u32>;  // the tile table (tileTable: ${rec} words a record)
struct O { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) src: vec4u, @location(2) @interpolate(flat) part: vec4f, @location(3) @interpolate(flat) rect: vec4f };
// Drawn half a pixel larger than its exact square on every side, with the texture mapped from the exact square: the
// fragment shader weights each pixel by how much of it the square covers (fs), so a pixel on the edge between two
// tiles is the two mixed by their shares of it, and an edge moves smoothly as the view does.
fn square(vi: u32, rect: vec4f, uv: vec4f, src: vec4u) -> O {
  let c = vec2f(f32(vi & 1u), f32(vi >> 1u));
  let p = mix(rect.xy - 0.5, rect.zw + 0.5, c); let e = max(rect.zw - rect.xy, vec2f(1e-6));
  return O(vec4f(p.x / u.size.x * 2.0 - 1.0, 1.0 - p.y / u.size.y * 2.0, 0.0, 1.0), mix(uv.xy, uv.zw, (p - rect.xy) / e), src, uv, rect);
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O { let it = inst[ii]; return square(vi, it.rect, it.uv, it.src); }
${tileChoiceCode}
// Tile (i0 + ii % cols, j0 + ii / cols) from its record (flatAddr: entry and tag, computed as the page does), if the
// record is its own; drawn as tileChoice says, else not at all (a square of no area). Its edges are x0 + column * sd
// and + sd: neighbours share the computed edge. Words 2..6 are the 16, 32, 64, 128 and 256 px tiers, 7 and 8 the raw
// 16 and 32.
@vertex fn vv(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O {
  var none: O; none.pos = vec4f(2.0, 2.0, 0.0, 1.0);
  let cols = u32(u.ij.z); let c = vec2u(ii % cols, ii / cols); let ij = u.ij.xy + vec2i(c);
  if (any(ij < u.world.xy) || any(ij > u.world.zw)) { return none; }
  let o = (u32(ij.y & 511) * 512u + u32(ij.x & 511)) * ${rec}u;
  if (tab[o] != 1u + (u32((ij.x >> 9u) & 0x7FFF) << 16u) + u32((ij.y >> 9u) & 0xFFFF)) { return none; }
  let raw = u.raw.x != 0u && (tab[o + 1u] & 1u) != 0u;  // PREVIEW
  let s = array<u32, 5>(select(tab[o + 2u], tab[o + ${n}u], raw), select(tab[o + 3u], tab[o + ${n + 1}u], raw), tab[o + 4u], tab[o + 5u], tab[o + 6u]);
  let ch = tileChoice(s, u32(u.ij.w), u.fade, 1u);
  if (ch.ok == 0u) { return none; }
  let ta = select(ch.a, ch.a + ${n - 2}u, raw && ch.a < 2u);  // a size's tier: the raw ones are the last two
  let tb = select(255u, ch.b | (u32(round(min(ch.w, 1.0) * 65535.0)) << 16u), ch.w > 0.0)  // b is 2 or more: never raw
    | ((tab[o + 1u] & 48u) << 4u);  // STALE and STALE_OLD (bits 8 and 9; a page's are 0)
  let r = vec4f(u.at.xy + vec2f(c) * u.at.z, u.at.xy + vec2f(c + 1u) * u.at.z);
  return square(vi, r, vec4f(0.0, 0.0, 1.0, 1.0), vec4u(ta, ch.sa, tb, ch.sb));
}
${SAMPLE_WGSL}
fn page(src: vec4u, q: vec2f) -> vec4f {
  let o = vec2f(f32(src.y % 4u), f32((src.y % 16u) / 4u)) * ${PAGE}.0;
  return textureSampleLevel(pyr, smp, (o + q) / ${4 * PAGE}.0, i32(src.y / 16u), 0.0);
}
fn tile(t: u32, slot: u32, uv: vec2f, fw: vec2f) -> vec4f {
  var c = vec4f(0.0);
${Array.from({ length: n }, (_, t) => `  if (t == ${t}u) { c = tileColor(t${t}, smp, u.g[${t}], slot, uv, fw); }`).join('\n')}
  return c;
}
// The share of this pixel ([x - 0.5, x + 0.5] about its centre) that the square r covers.
fn cover(pc: vec2f, r: vec4f) -> f32 {
  let a = clamp(min(pc + 0.5, r.zw) - max(pc - 0.5, r.xy), vec2f(0.0), vec2f(1.0)); return a.x * a.y;
}
// Premultiplied, times the pixel's coverage. On #map the squares add (one, one) over a cleared pass, so two neighbours
// sharing a pixel give A c + B (1 - c); on the minimap they go over its colours.
@fragment fn fs(i: O) -> @location(0) vec4f { return colour(i) * cover(i.pos.xy, i.rect); }
fn colour(i: O) -> vec4f {
  let fw = fwidth(i.uv);
  if (i.src.x == ${n}u) {  // a page (uv in its texels): as tileColor, one tap or four spread with the footprint
    if (max(fw.x, fw.y) <= 1.0) { return page(i.src, clamp(i.uv, i.part.xy + 0.5, i.part.zw - 0.5)); }
    let o = 0.5 * max(fw - 1.0, vec2f(0.0));
    var col = vec4f(0.0);
    for (var b = 0u; b < 2u; b++) { for (var a = 0u; a < 2u; a++) {
      col += page(i.src, clamp(i.uv + (vec2f(f32(a), f32(b)) * 2.0 - 1.0) * o, i.part.xy + 0.5, i.part.zw - 0.5));
    } }
    return col * 0.25;
  }
  var c = tile(i.src.x, i.src.y, i.uv, fw);
  let t2 = i.src.z & 255u; let w = f32(i.src.z >> 16u) / 65535.0;
  if (t2 != 255u && w > 0.0) { c = mix(c, tile(t2, i.src.w, i.uv, fw), w); }  // fading to the other size
  if ((i.src.z & 768u) != 0u) { return vec4f(staleDim(c.rgb, select(f32(u.raw.y) / 65535.0, 1.0, (i.src.z & 512u) != 0u)), 1.0); }
  return vec4f(c.rgb, 1.0);
}`;

// One per device (lab.js: lab.tiles).
//   T.store(tiers, alsoBytes, opts?) -> Store   tiers: [{ name, px, slots, onEvict? }]. Every texture is created here, whole.
//     opts.table = { entries, addr }: the tiers index their tiles through one tileTable (S.table, its GPU copy
//     S.tableBuffer, counted in gpuMB; S.syncTable() uploads what changed), and S.onScreen(key), when set, is what
//     their rings keep. A store made anew (resize) fills the table again from the tiers it kept.
//     Store: tiers, tier(name), geom (per tier: per, step, side, 0), version, changed (a count that rises on every
//     commit, drop, eviction and clear: a view draws again when it has moved), frame (the view's frame count, set by
//     its renderer each frame: what a tier's seen(slot) stamps), gpuMB (with alsoBytes: the view's other
//     buffers), clear(), resize(tiers), shed(), destroy(), readTile(name, slot, border) (the tests' read-back: RGBA bytes).
//     A Tier is its slots (createSlots) with name, index, shape, view() and target(slot, src) -> a place to store to,
//     for the take just made of that slot (it carries the take's number, gen: what to commit or cancel with).
//   T.sink(targets, live) -> { encode(enc, srcs, stamp) -> whether anything was stored }
//     srcs: [{ buffer, w, off = 0 }], a target's src naming one; stamp: { querySet, begin, end } (lab.js: a fence's
//     range), begin written by the first pass and end by the last. Nothing is encoded when !live(), nor to a tier that
//     has been made again, nor to a slot that is no longer its target's own take's (it was taken again meanwhile: the
//     commit then says false). targets may be a function giving them, called when the store pass is encoded and only
//     if live(): for work that may be held long before then (a refine), whose slots are best taken at that moment.
//     encode must be followed by queue.submit in the same turn: its parameters are one uniform buffer, rewritten each
//     time, as fastgan.js's setInputs does with the network's inputs.
//   T.presenter(canvas) -> a sink that draws srcs[0] on the canvas, with clear()
//   T.pyramid({ pages }) -> Pyramid      the far-zoom pyramid: one texture of `pages` pages, made here, whole.
//     Pyramid: index (createPyrIndex), targets(cells, from) -> places to store to: index.cells' squares, each written
//     from the tile's own copy at `from`, a slot target that comes before them in the same sink (a page just given is
//     cleared at once, in a submit of its own); repaint(enc, items) draws tiles' squares again from copies still held
//     (items: up to 4,096 of { tier, slot, cells }; to be submitted in the same turn); view(), pages, version, gpuMB,
//     clear(), resize(pages) (made again, empty, if the number changed: -> whether it was), destroy()
//   T.flat(format, store, pyramid, cap) -> the flat maps' renderer on a canvas of that format, for up to cap squares:
//     reset(W, H, frame) starts a frame (frame: the view's frame count, which the store then takes); page(x0, y0,
//     x1, y1, page, sx, sy, sw) adds a square of the pyramid (canvas px, exact; sx, sy, sw: the part of the page);
//     draw(pass) draws them; count;
//     view({ W, H, i0, j0, cols, rows, x0, y0, sd, tier, fades, latRaw, dim, world }) and drawView(pass): the near view
//     drawn from the store's table on the GPU (syncTable, one uniform write, one instance a tile; tileChoiceCode)
export function createTiles(device) {
  const module = device.createShaderModule({ code: STORE_WGSL });
  const pipe = device.createRenderPipeline({
    layout: 'auto',
    primitive: { topology: 'triangle-strip' },
    vertex: { module, entryPoint: 'vsq' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
  });
  let down = null;
  function ensureDown() {
    if (down) return;
    const m = device.createShaderModule({ code: DOWN_WGSL });
    down = device.createRenderPipeline({
      layout: 'auto',
      primitive: { topology: 'triangle-strip' },
      vertex: { module: m, entryPoint: 'vsq' },
      fragment: { module: m, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    });
  }
  const MAXT = 16,
    BATCH_MAXT = 4096,
    par = new Uint32Array(8 * BATCH_MAXT),
    uni = device.createBuffer({ size: 8 * BATCH_MAXT * 4, usage: 0x88 }), // STORAGE | COPY_DST
    encUsed = new WeakMap(); // per command encoder: slots of uni already written in this submit
  let activeBatch = null;
  const binds = new WeakMap(); // per source buffer, so a destroyed network's go with it
  function bindFor(buffer) {
    let b = binds.get(buffer);
    if (!b) {
      b = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer } },
          { binding: 1, resource: { buffer: uni } },
        ],
      });
      binds.set(buffer, b);
    }
    return b;
  }

  function sink(targets, live = () => true) {
    const few = (ts) => {
      if (ts.length > MAXT) throw new Error(`a sink takes at most ${MAXT} targets`);
      return ts;
    };
    if (typeof targets !== 'function') few(targets);
    // a slot is written only while it is still its target's own take's: a slot taken again since is another tile's
    const mine = (t) => !t.tier.dead && t.tier.owns(t.slot, t.gen);
    function enqueue(enc, srcs) {
      // not to a tier or pyramid that has been made again, nor to a pyramid page that is no longer its block's, nor to
      // one whose tile's own copy is not written here
      const all = !live() ? [] : typeof targets === 'function' ? few(targets()) : targets;
      const ts = all.filter((t) => (t.from ? !t.tier.dead && mine(t.from) && t.held() : mine(t)));
      if (!ts.length) return false;
      // Coalesced instanced batch store with mip-cascade: queues draws per (px level, view) and flushes in strictly
      // descending px order (256 -> 128 -> 64 -> 32 -> 16 -> 8 -> pyramid), issuing one instanced quad draw per
      // (view, bindGroup) run instead of per-tile viewport/scissor/draw loops.
      const used = encUsed.get(enc) || 0;
      if (used + activeBatch.count + ts.length > BATCH_MAXT)
        throw new Error(
          `too many store targets in one submit (${used + activeBatch.count + ts.length} > ${BATCH_MAXT})`,
        );
      const bySrc = new Map();
      for (let k = 0; k < ts.length; k++) {
        const t = ts[k];
        if (t.from) continue;
        let arr = bySrc.get(t.src);
        if (!arr) bySrc.set(t.src, (arr = []));
        arr.push(t);
      }
      const addDraw = (levelPx, view, isDown, bgKey, u8) => {
        activeBatch.count++;
        let lvl = activeBatch.levels.get(levelPx);
        if (!lvl) activeBatch.levels.set(levelPx, (lvl = new Map()));
        let list = lvl.get(view);
        if (!list) lvl.set(view, (list = []));
        list.push({ isDown, bgKey, u8 });
      };
      for (const [srcIdx, arr] of bySrc) {
        arr.sort((a, b) => b.tier.shape.px - a.tier.shape.px);
        const s = srcs[srcIdx];
        let prev = null;
        for (let m = 0; m < arr.length; m++) {
          const t = arr[m],
            q = slotRect(t.tier.shape, t.slot),
            px = t.tier.shape.px,
            view = t.tier.layer(q.layer);
          if (prev && prev.tier.shape.px > px && prev.tier.shape.px % px === 0) {
            const pq = slotRect(prev.tier.shape, prev.slot);
            addDraw(px, view, true, prev.tier, [
              q.x,
              q.y,
              px,
              prev.tier.shape.px / px,
              pq.x + 1,
              pq.y + 1,
              pq.layer,
              (t.tier.shape.side << 1) | 1,
            ]);
          } else {
            addDraw(px, view, false, s.buffer, [
              q.x,
              q.y,
              px,
              s.w / px,
              s.off || 0,
              s.w,
              1,
              t.tier.shape.side,
            ]);
          }
          prev = t;
        }
      }
      for (let k = 0; k < ts.length; k++) {
        const t = ts[k];
        if (!t.from) continue;
        const q = slotRect(t.from.tier.shape, t.from.slot),
          r = t.rect;
        addDraw(0, r.view, true, t.from.tier, [
          r.x,
          r.y,
          r.size,
          t.from.tier.shape.px / r.size,
          q.x + 1,
          q.y + 1,
          q.layer,
          (4 * PAGE) << 1,
        ]);
      }
      return true;
    }
    return {
      live,
      encode(enc, srcs, stamp) {
        if (activeBatch && activeBatch.enc === enc) return enqueue(enc, srcs);
        let stored = false;
        batch(
          enc,
          () => {
            stored = enqueue(enc, srcs);
          },
          stamp,
        );
        return stored;
      },
    };
  }
  // Defers a slot-commit callback until batch() has successfully encoded every render pass (or runs immediately if
  // called outside batch()), guaranteeing atomic commits if a later tile throws during encode.
  function defer(fn) {
    if (activeBatch) activeBatch.commits.push(fn);
    else fn();
  }
  // Runs fn() while coalescing every sink.encode(enc, ...) call into one uniform upload and one instanced render pass
  // per (mip px level, texture layer) in strictly descending px order (tier writes -> mip cascade -> pyramid).
  // -> whether any target was encoded.
  function batch(enc, fn, stamp) {
    const prev = activeBatch;
    const q = {
      enc,
      count: 0,
      levels: new Map(),
      commits: [],
    };
    activeBatch = q;
    try {
      fn();
    } finally {
      activeBatch = prev;
    }
    if (!q.count) {
      for (let ci = 0; ci < q.commits.length; ci++) q.commits[ci]();
      return false;
    }
    const base = encUsed.get(enc) || 0;
    const st = typeof stamp === 'function' ? stamp() : stamp;
    const sortedPx = [...q.levels.keys()].sort((a, b) => b - a);
    const passes = [];
    let writeSlot = 0;
    for (const px of sortedPx) {
      for (const [view, draws] of q.levels.get(px)) {
        // Group contiguous runs by (isDown, bgKey) so each (view, bindGroup) becomes 1 instanced draw(4, count)
        const runs = [new Map(), new Map()];
        for (let di = 0; di < draws.length; di++) {
          const d = draws[di],
            byBg = runs[d.isDown ? 1 : 0];
          let grp = byBg.get(d.bgKey);
          if (!grp) byBg.set(d.bgKey, (grp = []));
          grp.push(d.u8);
        }
        const passRuns = [];
        for (let rk = 0; rk < 2; rk++) {
          const byBg = runs[rk];
          if (!byBg.size) continue;
          const isDown = rk === 1;
          if (isDown) ensureDown();
          for (const [bgKey, u8s] of byBg) {
            const firstIdx = base + writeSlot;
            for (let i = 0; i < u8s.length; i++) {
              par.set(u8s[i], 8 * writeSlot);
              writeSlot++;
            }
            passRuns.push({
              isDown,
              bg: isDown ? bindFrom(bgKey) : bindFor(bgKey),
              firstIdx,
              count: u8s.length,
            });
          }
        }
        passes.push({ view, passRuns });
      }
    }
    encUsed.set(enc, base + writeSlot);
    device.queue.writeBuffer(uni, base * 32, par, 0, 8 * writeSlot);
    for (let pi = 0; pi < passes.length; pi++) {
      const { view, passRuns } = passes[pi],
        wBegin = st && pi === 0 && st.begin != null,
        wEnd = st && pi === passes.length - 1 && st.end != null;
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view, loadOp: 'load', storeOp: 'store' }],
        ...(wBegin || wEnd
          ? {
              timestampWrites: {
                querySet: st.querySet,
                ...(wBegin ? { beginningOfPassWriteIndex: st.begin } : {}),
                ...(wEnd ? { endOfPassWriteIndex: st.end } : {}),
              },
            }
          : {}),
      });
      let lastPipe = null;
      for (let ri = 0; ri < passRuns.length; ri++) {
        const r = passRuns[ri],
          pl = r.isDown ? down : pipe;
        if (pl !== lastPipe) {
          pass.setPipeline(pl);
          lastPipe = pl;
        }
        pass.setBindGroup(0, r.bg);
        pass.draw(4, r.count, 0, r.firstIdx);
      }
      pass.end();
    }
    for (let ci = 0; ci < q.commits.length; ci++) q.commits[ci]();
    return true;
  }

  // A canvas shown straight from an image buffer (the path window, the generator page's full-decoder overlay): a sink
  // whose one target is the canvas, drawn whole from srcs[0] with the store pass's code and no border. Not fastgan.js's
  // attach(), which is bound to one network's buffer. The canvas is configured once, here; it has its own pipeline (a
  // canvas's format is not the stores') and its own parameters, so it may share a submit with a store's sink.
  let showPipe = null;
  function presenter(canvas) {
    const format = navigator.gpu.getPreferredCanvasFormat(),
      ctx = canvas.getContext('webgpu');
    ctx.configure({ device, format, alphaMode: 'opaque' });
    showPipe ??= device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    });
    const p = new Uint32Array(8),
      u = device.createBuffer({ size: 32, usage: 0x88 }),
      bg = new WeakMap(); // STORAGE | COPY_DST
    const pass = (enc, stamp) =>
      enc.beginRenderPass({
        colorAttachments: [
          {
            view: ctx.getCurrentTexture().createView(),
            clearValue: [0, 0, 0, 1],
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        ...(stamp
          ? {
              timestampWrites: {
                querySet: stamp.querySet,
                beginningOfPassWriteIndex: stamp.begin,
                endOfPassWriteIndex: stamp.end,
              },
            }
          : {}),
      });
    return {
      encode(enc, srcs, stamp) {
        const s = srcs[0],
          px = canvas.width;
        let b = bg.get(s.buffer);
        if (!b) {
          b = device.createBindGroup({
            layout: showPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: s.buffer } },
              { binding: 1, resource: { buffer: u } },
            ],
          });
          bg.set(s.buffer, b);
        }
        p.set([0, 0, px, s.w / px, s.off || 0, s.w, 0, 0]);
        device.queue.writeBuffer(u, 0, p);
        const st = typeof stamp === 'function' ? stamp() : stamp;
        const r = pass(enc, st);
        r.setPipeline(showPipe);
        r.setBindGroup(0, b);
        r.draw(3);
        r.end();
        return true;
      },
      clear() {
        const enc = device.createCommandEncoder();
        pass(enc).end();
        device.queue.submit([enc.finish()]);
      },
    };
  }

  function store(specs, alsoBytes = 0, opts = {}) {
    const tb = opts.table && tileTable(opts.table.entries, specs.length, opts.table.addr);
    // with a table, a tier's index is its column of it; a tile shown where another's record sits makes that other (the
    // stranger) give up its slots in every tier, as if each ring had evicted it
    let clearingAll = false;
    const column = (col) => ({
      get: (k) => tb.slotOf(k, col()),
      delete: (k) => tb.hide(k, col()),
      clear: () => {
        if (!clearingAll) tb.clear(col());
      },
      set(k, s) {
        const o = opts.table.addr(k)[0] * tb.rec,
          was = S.tiers.map((T, t) => tb.words[o + 2 + t] - 1),
          x = tb.show(k, col(), s);
        if (x !== undefined)
          S.tiers.forEach((T, t) => {
            if (was[t] >= 0 && T.drop(x, was[t])) T.spec.onEvict?.(x);
          });
      },
    });
    function make(spec, index) {
      const shape = tierShape(spec.px, spec.slots);
      const tex = device.createTexture({
        size: [shape.side, shape.side, shape.layers],
        format: 'rgba8unorm',
        usage: 0x15,
      }); // COPY_SRC (readTile) | TEXTURE_BINDING | RENDER_ATTACHMENT
      const all = tex.createView({ dimension: '2d-array' }),
        layers = Array.from({ length: shape.layers }, (_, l) =>
          tex.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }),
        );
      const so = {
        index: tb ? column(() => tier.index) : undefined,
        get kept() {
          return S.onScreen;
        },
        get dead() {
          return tier.dead;
        },
        changed: () => {
          S.changed++;
        },
      };
      const tier = Object.assign(
        createSlots(shape.cap, spec.onEvict, () => S.frame, so),
        {
          name: spec.name,
          index,
          spec,
          shape,
          tex,
          dead: false,
          bad: false,
          view: () => all,
          layer: (l) => layers[l],
          target: (slot, src = 0) => ({ tier, slot, src, gen: tier.gen(slot) }),
        },
      );
      return tier;
    }
    // a tier let go: results still in flight for it are neither stored nor shown
    const kill = (t) => {
      t.clear();
      t.dead = true;
      t.tex.destroy();
    };
    const S = {
      tiers: specs.map(make),
      tier: (name) => S.tiers.find((t) => t.name === name),
      geom: new Float32Array(4 * specs.length),
      version: 0,
      changed: 0,
      frame: 0,
      // with a table: it, its GPU copy (table.rec words a record), and syncTable(), which uploads the rows written
      // since the last; onScreen(key): whether a shown tile is on screen, which every tier's ring then keeps (createSlots: kept)
      table: tb,
      tableBuffer: tb ? device.createBuffer({ size: tb.words.byteLength, usage: 0x88 }) : undefined,
      onScreen: null, // STORAGE | COPY_DST
      syncTable() {
        for (const [start, count] of tb.dirtySpans()) {
          const a = start * tb.rec,
            n = count * tb.rec;
          device.queue.writeBuffer(S.tableBuffer, a * 4, tb.words, a, n);
        }
        tb.clean();
      },
      get gpuMB() {
        return (
          (S.tiers.reduce((n, t) => n + t.shape.bytes, 0) +
            alsoBytes +
            (tb ? tb.words.byteLength : 0)) /
          MIB
        );
      },
      clear() {
        if (tb) {
          clearingAll = true;
          try {
            for (const t of S.tiers) t.clear();
            tb.clear();
          } finally {
            clearingAll = false;
          }
        } else {
          for (const t of S.tiers) t.clear();
        }
      },
      // A window made larger. A tier whose shape changes gets a new texture and loses its slots, so its tiles are made
      // again (they are reproducible, and a slot's place changes with the slot count); a tier whose shape is the same
      // keeps its texture and its tiles. version says when a renderer must bind the textures again. -> the tiers made
      // anew: if their build did not fit, mark them bad and the next resize makes them again.
      resize(next) {
        const fresh = [],
          before = S.tiers;
        // with a table: what the tiers show, and the tiles' flags, before any tier moves or goes; filled in again below
        const held = tb
          ? before.map((t) =>
              [...t.keys()].map((k) => {
                const [e, tag] = opts.table.addr(k);
                return [
                  k,
                  t.slotOf(k),
                  tb.words[e * tb.rec] === tag ? tb.words[e * tb.rec + 1] : 0,
                ];
              }),
            )
          : [];
        const tiers = next.map((spec, i) => {
          const old = S.tier(spec.name),
            sh = tierShape(spec.px, spec.slots);
          if (
            old &&
            !old.bad &&
            old.shape.px === sh.px &&
            old.shape.side === sh.side &&
            old.shape.layers === sh.layers
          ) {
            old.index = i;
            return old;
          }
          const t = make(spec, i);
          fresh.push(t);
          return t;
        });
        for (const t of S.tiers) if (!tiers.includes(t)) kill(t);
        S.tiers = tiers;
        geom();
        if (tb) {
          tb.clear();
          before.forEach((t, b) => {
            if (tiers.includes(t)) for (const [k, s] of held[b]) tb.show(k, t.index, s);
          });
          for (const h of held) for (const [k, , f] of h) if (f) tb.flag(k, f, true);
        }
        if (fresh.length) S.version++;
        return fresh;
      },
      // When no build of a resize fitted: each tier whose build did not (bad) is made again with one slot, so that no
      // failed texture stays in use; the next resize makes it at its size. -> whether any was.
      shed() {
        return (
          S.tiers.some((t) => t.bad) &&
          S.resize(S.tiers.map((t) => (t.bad ? { ...t.spec, slots: 1 } : t.spec))).length > 0
        );
      },
      destroy() {
        for (const t of S.tiers) kill(t);
        S.tableBuffer?.destroy();
      },
      async readTile(name, slot, border = false) {
        const t = S.tier(name),
          r = slotRect(t.shape, slot),
          n = t.shape.px + (border ? 2 : 0),
          o = border ? 0 : 1,
          row = Math.ceil((n * 4) / 256) * 256;
        const buf = device.createBuffer({ size: row * n, usage: 0x9 }); // MAP_READ | COPY_DST
        const enc = device.createCommandEncoder();
        enc.copyTextureToBuffer(
          { texture: t.tex, origin: [r.x + o, r.y + o, r.layer] },
          { buffer: buf, bytesPerRow: row },
          [n, n, 1],
        );
        device.queue.submit([enc.finish()]);
        await buf.mapAsync(1); // GPUMapMode.READ
        const m = new Uint8Array(buf.getMappedRange()),
          out = new Uint8Array(n * n * 4);
        for (let y = 0; y < n; y++) out.set(m.subarray(y * row, y * row + n * 4), y * n * 4);
        buf.unmap();
        buf.destroy();
        return out;
      },
    };
    function geom() {
      S.tiers.forEach((t, i) => S.geom.set([t.shape.per, t.shape.step, t.shape.side, 0], 4 * i));
    }
    geom();
    return S;
  }

  // The far-zoom pyramid: one texture, made here, whole; its index says which page holds which tiles. A tile is
  // written to its squares in the submit that makes it, like its slots: each level is the box mean of the tile's own
  // copy in a tier (DOWN_WGSL), read in a pass after the one that wrote that copy.
  let wipe = null,
    paint = null;
  const PAINT_MAX = 4 * 4096,
    paintData = new Uint32Array(8 * PAINT_MAX),
    paintBinds = new WeakMap();
  let paintBuf = null; // repaint's instances
  const fromBinds = new WeakMap(); // per tier read from, so those of a tier made again go with it
  function bindFrom(tier) {
    ensureDown();
    let b = fromBinds.get(tier);
    if (!b) {
      b = device.createBindGroup({
        layout: down.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: tier.view() },
          { binding: 1, resource: { buffer: uni } },
        ],
      });
      fromBinds.set(tier, b);
    }
    return b;
  }
  function pyramid({ pages }) {
    wipe ??= device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fz', targets: [{ format: 'rgba8unorm' }] },
    });
    ensureDown();
    const make = (n) => {
      const layers = Math.max(1, Math.ceil(n / 16)),
        tex = device.createTexture({
          size: [4 * PAGE, 4 * PAGE, layers],
          format: 'rgba8unorm',
          usage: 0x14,
        }); // TEXTURE_BINDING | RENDER_ATTACHMENT
      return {
        tex,
        layers,
        dead: false,
        all: tex.createView({ dimension: '2d-array' }),
        layer: Array.from({ length: layers }, (_, l) =>
          tex.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }),
        ),
      };
    };
    if (!paint) {
      const m = device.createShaderModule({ code: PAINT_WGSL });
      paint = device.createRenderPipeline({
        layout: 'auto',
        primitive: { topology: 'triangle-strip' },
        fragment: { module: m, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
        vertex: {
          module: m,
          entryPoint: 'vs',
          buffers: [
            {
              arrayStride: 32,
              stepMode: 'instance',
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'uint32x4' },
                { shaderLocation: 1, offset: 16, format: 'uint32x4' },
              ],
            },
          ],
        },
      });
      paintBuf = device.createBuffer({ size: paintData.byteLength, usage: 0x28 }); // VERTEX | COPY_DST
    }
    let X = make(pages),
      n = pages;
    // a page just given to these tiles still holds its last ones: cleared first
    const wipeFresh = (enc, cells) => {
      for (const c of cells)
        if (c.fresh) {
          const o = pageAt(c.page),
            pass = enc.beginRenderPass({
              colorAttachments: [{ view: X.layer[o.layer], loadOp: 'load', storeOp: 'store' }],
            });
          pass.setPipeline(wipe);
          pass.setViewport(o.x, o.y, PAGE, PAGE, 0, 1);
          pass.setScissorRect(o.x, o.y, PAGE, PAGE);
          pass.draw(3);
          pass.end();
        }
    };
    const P = {
      index: createPyrIndex({ pages, blk: PAGE }),
      version: 0,
      bad: false,
      get pages() {
        return n;
      },
      get gpuMB() {
        return (X.layers * 16 * PAGE * PAGE * 4) / MIB;
      },
      view: () => X.all,
      targets(cells, from) {
        if (cells.some((c) => c.fresh)) {
          const enc = device.createCommandEncoder();
          wipeFresh(enc, cells);
          device.queue.submit([enc.finish()]);
        } // in queue order, before the tile
        return cells.map((c) => {
          const o = pageAt(c.page);
          return {
            tier: X,
            rect: { view: X.layer[o.layer], x: o.x + c.x, y: o.y + c.y, size: c.p },
            from,
            held: c.held,
          };
        });
      },
      // Tiles' squares drawn again from their copies in a tier (the Conv switch, far out: the pyramid holds the
      // colouring showing, the store both). One pass per tier read and pyramid layer written, a square an instance.
      // Its instances are one buffer, written here: the caller submits enc before the next repaint.
      repaint(enc, items) {
        if (X.dead) return;
        const runs = new Map(); // per tier read and layer written: its squares' parameters
        for (const it of items.slice(0, PAINT_MAX / 4)) {
          if (it.tier.dead) continue;
          const held = it.cells.filter((c) => c.held());
          if (!held.length) continue;
          wipeFresh(enc, held);
          const q = slotRect(it.tier.shape, it.slot),
            px = it.tier.shape.px;
          for (const c of held) {
            const o = pageAt(c.page),
              key = it.tier.index * 1024 + o.layer;
            let r = runs.get(key);
            if (!r) {
              r = { tier: it.tier, layer: o.layer, at: [] };
              runs.set(key, r);
            }
            r.at.push(o.x + c.x, o.y + c.y, c.p, px / c.p, q.x + 1, q.y + 1, q.layer, 0);
          }
        }
        let n = 0;
        for (const r of runs.values()) {
          paintData.set(r.at, 8 * n);
          r.first = n;
          n += r.at.length / 8;
        }
        if (!n) return;
        device.queue.writeBuffer(paintBuf, 0, paintData, 0, 8 * n);
        for (const r of runs.values()) {
          let bg = paintBinds.get(r.tier);
          if (!bg) {
            bg = device.createBindGroup({
              layout: paint.getBindGroupLayout(0),
              entries: [{ binding: 0, resource: r.tier.view() }],
            });
            paintBinds.set(r.tier, bg);
          }
          const pass = enc.beginRenderPass({
            colorAttachments: [{ view: X.layer[r.layer], loadOp: 'load', storeOp: 'store' }],
          });
          pass.setPipeline(paint);
          pass.setBindGroup(0, bg);
          pass.setVertexBuffer(0, paintBuf);
          pass.draw(4, r.at.length / 8, 0, r.first);
          pass.end();
        }
      },
      clear() {
        P.index.clear();
      },
      // A window made larger: made again, empty, at the new number of pages (or the same number, if its last build did
      // not fit: bad). Results still in flight for the old texture are not stored.
      resize(m) {
        if (m === n && !P.bad) return false;
        X.dead = true;
        X.tex.destroy();
        X = make(m);
        n = m;
        P.index.clear(m);
        P.bad = false;
        P.version++;
        return true;
      },
      destroy() {
        X.dead = true;
        X.tex.destroy();
      },
    };
    return P;
  }

  // The flat maps' renderer (flatCode): the squares of one frame, kept in one array that is filled again each frame,
  // and drawn as instances of one strip. A square is written only where it differs from the one the array held there,
  // and only that span of the array is uploaded (lo to hi, in floats; none when the frame is the last one again). It
  // binds the textures again when the store or the pyramid has made any anew.
  // add: the squares add up (#map, drawn on a cleared pass: exact at shared edges); else they go over what is there.
  // cap: squares are pyramid pages only (the near view is drawn from the table: view, drawView). quads gives at most one
  // per page square in view, each at least 256 device px across (its level's p >= s, and s >= 1 device px a tile: map.html
  // minS), so an 8192 x 8192 canvas draws at most 34 x 34 = 1,156; put drops any past cap.
  function flat(format, store, pyr, cap = 4096, add = true) {
    const N = store.tiers.length,
      mod = device.createShaderModule({ code: flatCode(N, tableRec(N)) });
    const over = add
      ? {
          color: { srcFactor: 'one', dstFactor: 'one' },
          alpha: { srcFactor: 'one', dstFactor: 'one' },
        }
      : {
          color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        };
    const fpipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'vs' },
      fragment: { module: mod, entryPoint: 'fs', targets: [{ format, blend: over }] },
      primitive: { topology: 'triangle-strip' },
    });
    const data = new ArrayBuffer(cap * 48),
      f = new Float32Array(data),
      u = new Uint32Array(data),
      V = 4 + 4 * N,
      par = new Float32Array(V + 20),
      pi = new Int32Array(par.buffer);
    const instBuf = device.createBuffer({ size: data.byteLength, usage: 0x88 }),
      parBuf = device.createBuffer({ size: par.byteLength, usage: 0x48 }); // STORAGE | COPY_DST; UNIFORM | COPY_DST
    const smp = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    let n = 0,
      bind = null,
      sv = -1,
      pv = -1,
      lo = Infinity,
      hi = 0,
      vpipe = null,
      vbind = null,
      vn = 0;
    function rebind() {
      sv = store.version;
      pv = pyr.version;
      const common = [
        { binding: 0, resource: { buffer: parBuf } },
        { binding: 2, resource: smp },
        { binding: 3, resource: pyr.view() },
        ...store.tiers.map((T, t) => ({ binding: 4 + t, resource: T.view() })),
      ];
      bind = device.createBindGroup({
        layout: fpipe.getBindGroupLayout(0),
        entries: [...common, { binding: 1, resource: { buffer: instBuf } }],
      });
      if (vpipe)
        vbind = device.createBindGroup({
          layout: vpipe.getBindGroupLayout(0),
          entries: [...common, { binding: 4 + N, resource: { buffer: store.tableBuffer } }],
        });
    }
    const put = (x0, y0, x1, y1, u0, v0, u1, v1, src, at) => {
      if (n >= cap) return;
      const o = 12 * n++;
      // against the float32 values the array holds: a double (an edge at its exact position) never equals its float32
      // rounding, so compared as doubles every square would be written and uploaded again each frame
      const F = Math.fround;
      if (
        f[o] === F(x0) &&
        f[o + 1] === F(y0) &&
        f[o + 2] === F(x1) &&
        f[o + 3] === F(y1) &&
        f[o + 4] === F(u0) &&
        f[o + 5] === F(v0) &&
        f[o + 6] === F(u1) &&
        f[o + 7] === F(v1) &&
        u[o + 8] === src &&
        u[o + 9] === at
      )
        return;
      f[o] = x0;
      f[o + 1] = y0;
      f[o + 2] = x1;
      f[o + 3] = y1;
      f[o + 4] = u0;
      f[o + 5] = v0;
      f[o + 6] = u1;
      f[o + 7] = v1;
      u[o + 8] = src;
      u[o + 9] = at;
      lo = Math.min(lo, o);
      hi = Math.max(hi, o + 12);
    };
    return {
      reset(W, H, frame) {
        n = 0;
        par[0] = W;
        par[1] = H;
        if (frame !== undefined) store.frame = frame;
      },
      page(x0, y0, x1, y1, page, sx, sy, sw) {
        put(x0, y0, x1, y1, sx, sy, sx + sw, sy + sw, N, page);
      },
      draw(pass) {
        if (!n) return;
        if (sv !== store.version || pv !== pyr.version) rebind();
        par.set(store.geom, 4);
        device.queue.writeBuffer(parBuf, 0, par);
        if (hi > lo) {
          device.queue.writeBuffer(instBuf, 4 * lo, data, 4 * lo, 4 * (hi - lo));
          lo = Infinity;
          hi = 0;
        }
        pass.setPipeline(fpipe);
        pass.setBindGroup(0, bind);
        pass.draw(4, n);
      },
      // The near view, straight from the store's table (vv): the rectangle of cols x rows tiles from (i0, j0), whose
      // corner is at (x0, y0) device px (computed in doubles by the caller: i, j are never positions in float32), sd px a
      // tile; tier: the largest size the zoom asks for (-1..3); fades: [w1, w2, w3], tileChoice's fades (tileChoiceCode);
      // latRaw: latent previews drawn from the raw sizes; dim: the stale tiles' dimming (staleDim's f, 0..1); world: the
      // tiles drawn (default all).
      view({
        W,
        H,
        i0,
        j0,
        cols,
        rows,
        x0,
        y0,
        sd,
        tier,
        fades,
        latRaw,
        dim = 0,
        world = [-2147483648, -2147483648, 2147483647, 2147483647],
      }) {
        par[0] = W;
        par[1] = H;
        par.set([x0, y0, sd, 0, 0, ...fades], V);
        pi.set(
          [
            i0,
            j0,
            cols,
            Math.max(1, tier + 1),
            ...world,
            latRaw ? 1 : 0,
            Math.round(dim * 65535),
            0,
            0,
          ],
          V + 8,
        );
        vn = cols * rows;
      },
      drawView(pass) {
        store.syncTable();
        if (!vn) return;
        if (!vpipe) {
          // Near-view tiles composite over the pyramid fallback drawn first in the same pass, so tiles evicted from
          // the near store during wide cruises stay seamlessly visible instead of flashing black on zoom-in.
          const viewBlend = {
            color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
          };
          vpipe = device.createRenderPipeline({
            layout: 'auto',
            vertex: { module: mod, entryPoint: 'vv' },
            fragment: { module: mod, entryPoint: 'fs', targets: [{ format, blend: viewBlend }] },
            primitive: { topology: 'triangle-strip' },
          });
          vbind = null;
        }
        if (!vbind || sv !== store.version || pv !== pyr.version) rebind();
        par.set(store.geom, 4);
        device.queue.writeBuffer(parBuf, 0, par);
        pass.setPipeline(vpipe);
        pass.setBindGroup(0, vbind);
        pass.draw(4, vn);
      },
      get count() {
        return n;
      },
    };
  }
  return { store, sink, batch, defer, presenter, pyramid, flat };
}
