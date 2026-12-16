// What the map's views share about their lists of tiles to make: when a spin of the noise globe marks the tiles of
// the classes it turned to be made again, the same rule for the flat map (map.html) and the globe (globeview.js);
// the flat maps' ids for the latents kept for their tiles, which a spin outdates; the bounded nearest-first list
// each view's scan gathers its tiles to make into; the source that starts those tiles in batches and counts them;
// and a pan's trail of anchors and its speed, which the scans and the batch sizes follow.
// No GPU or DOM is touched, so it runs under Node (tests/worklist_test.mjs).
// Exports: spinMarker, spinIds, topK, createTileSource, trail, panMeter.
//
//   topK(cap) -> { reset(cap), push(key, id), sorted(), n, keys }
//     The cap pushes of least key, then nearest first: a binary max-heap over two typed arrays (keys[0] the farthest
//     kept), sorted in place. Nothing is allocated by a push, a sort or a reset; the arrays are made again only when
//     reset is given a cap larger than they are.
//     reset(cap)     empties it and sets the cap, at the start of a scan
//     push(key, id)  id is an Int32, the caller's index into its own arrays. Returns what fell out: -1 if it was
//                    added with room to spare, id itself if it was not near enough, else the id of the farthest
//                    kept, which it replaced. A caller with more than one value a tile (the flat map: i, j, old)
//                    keeps them in arrays of cap + 1 slots and pushes the slot: the slot that fell out is free for
//                    the next push (after a -1, slot n is).
//     sorted()       sorts, and returns the ids: the first n are the kept, nearest first, and keys[q] is the key of
//                    the q-th. It is the list's own array, not a copy; push nothing more before the next reset.
//     n              how many are kept
//     Equal keys: a key equal to the farthest kept does not replace it, so with the cap reached the earlier push
//     stays. Among those kept, equal keys come out in the heap's order, not the order pushed; it is the same order
//     for the same pushes, and the order both views had when each wrote the heap out itself (the test holds it to that).
//
//   spinIds() -> { id(key, classes), spun(classes) }
//     id(key, classes)  the id the tile's latent is kept under (lab.js: keepId): its key and the spins so far of the
//                       classes it is made with, `${key}:${spins}`. Built by this alone wherever a latent is kept,
//                       looked up or dropped, so the ids agree.
//     spun(classes)     a mark of a spin: each class turned counts one spin more (once, if given twice). From then on
//                       every tile made with one of them has a new id, so a latent of the old noise is never found:
//                       not one kept before, nor one a call in flight keeps afterwards. Drop the old ids before
//                       calling it; one not dropped is only unused, till the pool pushes it out.
//     The count is by class, not by tile: the tiles are without end and their records go when their images do, but a
//     kept latent outlives its image, and a class's count reaches every tile made with it, visited by the mark or not.
//
//   spinMarker({ gap, finished, inFlight, mark, now?, later? }) -> spun(classes)
//     gap()        the least ms between two marks
//     finished()   a count that rises whenever the view finishes a tile (previews included)
//     inFlight()   the tiles the view has in flight now
//     mark(cs)     marks the tiles holding the classes cs to be made again
//     now, later   the clock and the timer (performance.now and setTimeout if not given; the tests give their own)
//   spun(classes): the noise globe turned these classes. A spin calls it on every pointer event. The classes of the
//   calls between two marks all go into the next mark, each once.
//
//   createTileSource(G, A) -> S
//     The tiles a view starts and what becomes of them, for the flat map and the globe alike: the next batch of the
//     view's list that may start now (S.next, the view's source in the scheduler, sched.js), and the batch's run (the
//     lab's G.run, the tiles shown as their store passes are encoded, the counts). G: the lab (lab.js). A: the view,
//     as functions (e: an entry of its list, whatever the view keeps there; k: the entry's key):
//       want()                 the list of tiles to make, nearest first; the view makes it and orders it, the source
//                              takes entries out (those started, in flight, or not to be made)
//       epoch()                the view's count of settings changes; a run for an older one counts for nothing
//       gate(can)              false: no tile may start now (the view is hidden, paused, a slider is held). Called
//                              first in every next, so a view may also read there what it wants once a call (the
//                              flat map sets viewD, its one decode depth, which its depthOf then gives)
//       key(e)                 the tile's key in pending
//       done?                  a Set of keys, the view's to clear (the flat map's doneSince: finished since the list
//                              was made): an entry whose key it has is dropped, and the source adds a decode's key
//                              when its run is over, if it was shown, for this epoch, and not cancelled
//       isOld(e)               the tile shows an image made for older settings
//       isPreview(e, k)        its latent preview is to be made, not its image
//       convOnly()             latents are all there is: an entry that is not a preview is dropped
//       passPreview()          a decode may start ahead of a preview that cannot, with FLUX.2 (the flat map: only with
//                              no lead, LEAD === 0)
//       passDecode()           the tiles behind a decode that cannot start may (the flat map: only while a wanted tile
//                              still lacks its latent)
//       depthOf(e, pv)         the depth it is decoded to; decodes of different depths do not share a batch
//       keepId(e, k)           the id its latent is kept under (undefined: not kept); read when the tile is chosen and
//                              again when its batch runs
//       batchMax(e, pv, d, kept)  the most tiles the batch may have: the lab's runtimeBatchCap, given what the view
//                              knows of its own motion (and S.waveN), which the view may lower (the globe: to its
//                              smallest store's slots). Not asked for the fill's first tile, which is made alone
//       onStart?(e, pv)        the tile has left the list and will start (the flat map's counts of what is left)
//       begin(pv, d, ep, dec)  a batch is about to run (the views start the noise globe's look-ahead here) -> the
//                              view's own record of the batch (what it reads now and needs when the tiles show),
//                              handed to place and show
//       place(e, k, tok, ctx)  -> where the tile's result goes: { sink: { live, encode }, cancel() } (tok.stale: the
//                              view cancelled it)
//       inputs(e)              -> { z, mix }, read when the work runs (not at all for a kept latent)
//       show(e, k, p, ctx)     its store pass is encoded: the view commits it -> whether it is shown
//       released(ep)           previews shown have left pending: more can start
//       noise()                the generator's noise
//       ended(err)             a run ended: well (err is null), or it failed
//       counted?(rec, ep)      false: a tile shown is not counted (the globe: its inputs have changed since). rec:
//                              the tile in its batch, { e, k, tok, p, shown } (p: its place); ep: the run's epoch
//     S.next(can)              the scheduler source's next: { kind, n, run } or null
//     S.pending                Map key -> { stale }: the tiles in flight. To cancel one the view sets stale and
//                              deletes it; its run then leaves the key alone
//     S.inflight, S.inflightP  decodes and previews in flight
//     S.waveN, S.begun()       tiles started in this epoch (the view may zero it: a teleport); whether the first has.
//                              The first tile of an epoch is made alone, the soonest it can show
//     S.made, S.previews, S.madeFlux, S.gen, S.byDepth, S.zero()   decodes and previews shown, those FLUX.2's,
//                              generator passes (the view adds its refines'), decodes by depth; all to zero
//     Decodes with the full FLUX.2 decoder in flight: two, or one when a decode takes over
//     180 ms, or the GPU's budget is under 1 GB.
//
//   trail({ ms, max, same, jump }) -> T
//     The anchors of a pan, oldest first: where the view's centre (or the cursor) has been in the last ms, so a scan
//     can bridge the tiles a fast pan skipped between two frames. The flat map and the globe each keep one; an
//     anchor is { x, y, t }: the place as the view gives it (the flat map: a point in tiles; the globe: x its cell,
//     y unused) and when it was last there.
//       ms, max              an anchor is dropped once older than ms, and the oldest beyond max are (the views pass
//                            their own: per-view tuning)
//       jump(last, x, y)     the place is too far from the last anchor to be the same pan: the trail starts over
//                            there. Asked first
//       same(last, x, y)     the place is the last anchor's still: nothing is added, the anchor's time is renewed
//     T.step(now, active, x, y)  once a frame. active: a pan (or the cursor's move) is under way, and (x, y) is where
//                            it is. Not active: nothing is added or dropped, till 150 ms after the last active step,
//                            when the whole trail is.
//     T.hold(now)            active, with no place to give (the globe: no cell under the centre): only keeps the
//                            trail from that drop
//     T.list                 the anchors; the trail's own array, to read. At least 2: there is a path to bridge
//     T.clear()              drops them all (a teleport, a change of settings)
//     An anchor dropped is used again for the next one added, so a pan allocates nothing once max + 1 are made;
//     keep no anchor past the frame.
//
//   panMeter({ px, units }) -> M
//     The speed of a pan, smoothed, and whether it is fast (the batches are smaller then: lab.js, runtimeBatchCap).
//     M.step(moving, movedPx, dt, unitPx)  once a frame: the view moved movedPx CSS px in dt s (taken as 4 ms at
//                            least), and its unit (the flat map: a tile; the globe: a cell) is unitPx CSS px. Not
//                            moving: both speeds are 0.
//     M.speed                CSS px/s: 0.55 of the last and 0.45 of this frame's
//     M.unitSpeed            units/s, of the larger of M.speed and this frame's: a fast start counts at once
//     M.fast()               M.speed is over px or M.unitSpeed over units (the views pass their own thresholds)
//     M.reset()              both speeds to 0
//
// A spin marks again only once a tile has finished since the last mark (or nothing is in flight, or 1 s has passed):
// marking drops every tile in flight, so on a slow GPU or model, marking every 120 ms finished none.
export function spinMarker({
  gap,
  finished,
  inFlight,
  mark,
  now = () => performance.now(),
  later = setTimeout,
}) {
  let at = 0, // when it last marked
    done = -1, // finished() at that mark
    waiting = false, // a try is on the timer
    set = new Set(); // the classes turned since that mark
  const go = () => {
    if (!set.size) return; // already done by a call that came first
    at = now();
    done = finished();
    mark([...set]);
    set = new Set();
  };
  const tryGo = () => {
    waiting = false;
    const t = now() - at,
      g = gap();
    if (t > g && (finished() !== done || !inFlight() || t > 1000)) go();
    else {
      waiting = true;
      later(tryGo, g);
    }
  };
  return (classes) => {
    if (!classes || !classes.length) return;
    for (const c of classes) set.add(c);
    if (!waiting) tryGo();
  };
}
export function spinIds() {
  const spins = new Map(); // class -> its spins so far
  return {
    id(key, classes) {
      let n = 0;
      for (const c of classes) n += spins.get(c) | 0;
      return `${key}:${n}`;
    },
    spun(classes) {
      for (const c of new Set(classes)) spins.set(c, (spins.get(c) | 0) + 1);
    },
  };
}
export function topK(cap) {
  let D = new Float64Array(cap), // the keys; a max-heap while pushing, ascending once sorted
    I = new Int32Array(cap), // their ids
    n = 0;
  const h = {
    n: 0,
    keys: D,
    reset(c) {
      cap = c;
      n = h.n = 0;
      if (c > D.length) {
        h.keys = D = new Float64Array(c);
        I = new Int32Array(c);
      }
    },
    push(key, id) {
      let q, out;
      if (n < cap) {
        // room: add at the end and sift up
        q = n++;
        h.n = n;
        out = -1;
        while (q > 0) {
          const p = (q - 1) >> 1;
          if (D[p] >= key) break;
          D[q] = D[p];
          I[q] = I[p];
          q = p;
        }
      } else if (key < D[0]) {
        // nearer than the farthest kept: replace it and sift down
        q = 0;
        out = I[0];
        for (;;) {
          let l = (q << 1) + 1;
          if (l >= cap) break;
          const r = l + 1;
          if (r < cap && D[r] > D[l]) l = r;
          if (D[l] <= key) break;
          D[q] = D[l];
          I[q] = I[l];
          q = l;
        }
      } else return id;
      D[q] = key;
      I[q] = id;
      return out;
    },
    // Heapsort in place: the farthest goes to the end, the heap shrinks by one, till none is left.
    sorted() {
      for (let end = n - 1; end > 0; end--) {
        const d = D[end],
          id = I[end];
        D[end] = D[0];
        I[end] = I[0];
        let q = 0;
        for (;;) {
          let l = (q << 1) + 1;
          if (l >= end) break;
          const r = l + 1;
          if (r < end && D[r] > D[l]) l = r;
          if (D[l] <= d) break;
          D[q] = D[l];
          I[q] = I[l];
          q = l;
        }
        D[q] = d;
        I[q] = id;
      }
      return I;
    },
  };
  return h;
}
export function createTileSource(G, A) {
  const pending = new Map(), // key -> { stale }: the tiles in flight
    pool = []; // the batches' class slabs, used again (up to 8)
  let waveEp = -1; // the epoch waveN counts in
  const S = {
    pending,
    inflight: 0,
    inflightP: 0,
    waveN: 0,
    made: 0,
    previews: 0,
    madeFlux: 0,
    gen: 0,
    byDepth: {},
    begun: () => waveEp === A.epoch() && S.waveN > 0,
    zero() {
      S.made = S.previews = S.madeFlux = S.gen = 0;
      for (const k in S.byDepth) delete S.byDepth[k];
    },
    // Tiles start in the order of want. Previews and decodes each have their own number in flight. A decode that
    // cannot start is passed over (if the view lets it: passDecode), so the latents behind it can start; a latent
    // that cannot start holds everything behind it, unless FLUX.2 is free for a decode and the view lets that lead
    // (passPreview). A tile showing an image made for older settings (isOld) is never passed, so new tiles further
    // out never overtake it.
    next(can) {
      if (!A.gate(can)) return null;
      const ep = A.epoch();
      if (waveEp !== ep) {
        waveEp = ep;
        S.waveN = 0;
      }
      const want = A.want(),
        done = A.done,
        flux = G.options.decoder === 'flux2',
        fluxBusy = flux && S.inflight >= G.fluxInFlightMax(); // lab.js: 1 or 2
      for (let n = 0; n < want.length; ) {
        const e = want[n],
          k = A.key(e);
        if (pending.has(k) || (done && done.has(k))) {
          want.splice(n, 1);
          continue;
        }
        const pv = A.isPreview(e, k);
        if (!pv && A.convOnly()) {
          want.splice(n, 1);
          continue;
        } // Conv alone: the latents are all there is
        if (pv ? !can.preview : !can.image || fluxBusy) {
          // When FLUX.2 is idle and ready for its next decode, don't stall it behind a preview that cannot start
          // (unless this is an old tile, which must be replaced before fresh work); never skip old tiles to paint
          // fresh empty ones behind them.
          if (
            pv
              ? !(flux && A.passPreview() && can.image && !fluxBusy && !A.isOld(e))
              : A.isOld(e) || !A.passDecode()
          )
            return null;
          n++;
          continue;
        }
        want.splice(n, 1);
        if (A.onStart) A.onStart(e, pv);
        const tok0 = { stale: false };
        pending.set(k, tok0);
        const d = A.depthOf(e, pv),
          keep0 = A.keepId(e, k),
          kept0 = keep0 !== undefined && G.hasLatent(keep0);
        // the fill's first tile alone, the soonest it can show (the noise globe waits for it: begun)
        const bMax = S.waveN === 0 ? 1 : A.batchMax(e, pv, d, kept0);
        const batch = [{ e, k, tok: tok0 }];
        if (bMax > 1) {
          const isOld0 = A.isOld(e);
          // Look ahead across a bounded window (4 * bMax, at least 16) to assemble full compatible batches without
          // fragmenting into ragged 2/3/5/7 sizes when previews, kept-latent decodes and decodes of another depth
          // interleave at similar distances.
          let m = n,
            lookEnd = Math.min(want.length, n + Math.max(16, 4 * bMax));
          while (batch.length < bMax && m < lookEnd) {
            const ne = want[m],
              nk = A.key(ne);
            if (pending.has(nk) || (done && done.has(nk))) {
              want.splice(m, 1);
              lookEnd--;
              continue;
            }
            if (A.isOld(ne) !== isOld0) {
              if (isOld0) break;
              m++;
              continue;
            }
            const npv = A.isPreview(ne, nk);
            if (!npv && A.convOnly()) {
              want.splice(m, 1);
              lookEnd--;
              continue;
            }
            const nkeep = A.keepId(ne, nk);
            if (
              npv !== pv ||
              (!pv && A.depthOf(ne, false) !== d) ||
              (nkeep !== undefined && G.hasLatent(nkeep)) !== kept0
            ) {
              m++;
              continue;
            }
            want.splice(m, 1);
            lookEnd--;
            if (A.onStart) A.onStart(ne, npv);
            const ntok = { stale: false };
            pending.set(nk, ntok);
            batch.push({ e: ne, k: nk, tok: ntok });
          }
        }
        S.waveN += batch.length;
        return { kind: pv ? 'preview' : 'image', n: batch.length, run: () => make(batch, pv, d) };
      }
      return null;
    },
  };
  // Each tile is written to its place by the store pass in the submit that makes it; nothing comes back but its
  // fence. Shown from the moment its store pass is encoded: the GPU runs submits in order, so every frame drawn after
  // draws the stored image. A stale tile (tok.stale) aborts on the next slice.
  function make(batch, pv, d) {
    const B = batch.length,
      ep = A.epoch(),
      dec = G.options.decoder,
      ctx = A.begin(pv, d, ep, dec);
    if (pv) S.inflightP += B;
    else S.inflight += B;
    let cSlab = pool.pop(),
      pvDone = null;
    if (!cSlab || cSlab.length < B * 64) cSlab = new Float32Array(Math.max(32, B) * 64);
    const releasePv = () => {
      if (!pvDone) return;
      const list = pvDone;
      pvDone = null;
      let released = 0;
      for (let m = 0; m < list.length; m++) {
        const r = list[m];
        if (pending.get(r.k) === r.tok) {
          pending.delete(r.k);
          released++;
        }
      }
      if (released) A.released(ep);
    };
    const items = batch.map(({ e, k, tok }, bi) => {
      const keep = A.keepId(e, k);
      // The inputs and the class vector are computed lazily, so kept-latent decodes skip ~50% of CPU input work
      const inputs = () => {
        const { z, mix } = A.inputs(e),
          c = cSlab.subarray(bi * 64, (bi + 1) * 64);
        c.set(G.classVec(mix));
        return { z, c };
      };
      const p = A.place(e, k, tok, ctx);
      const rec = { e, k, tok, p, shown: false };
      rec.sink = {
        live: p.sink.live,
        encode(enc, srcs, stamp) {
          const ok = p.sink.encode(enc, srcs, stamp);
          if (ok)
            G.tiles.defer(() => {
              rec.shown = A.show(e, k, p, ctx);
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
    return G.run(items, { pv, depth: d, noise: A.noise() })
      .then((r) => {
        A.ended(null);
        if (r.gen) S.gen += B === 1 ? 1 : r.batch || B;
        for (const { rec } of items) {
          if (!rec.shown) {
            rec.p.cancel();
            continue;
          }
          if (A.counted && !A.counted(rec, ep)) continue;
          if (pv) S.previews++;
          else {
            S.made++;
            S.byDepth[d] = (S.byDepth[d] || 0) + 1;
            if (dec === 'flux2') S.madeFlux++;
          }
        }
      })
      .catch((err) => {
        for (const { rec } of items) if (!rec.shown) rec.p.cancel();
        A.ended(err);
      })
      .finally(() => {
        if (pool.length < 8) pool.push(cSlab);
        for (const { rec } of items) {
          if (pending.get(rec.k) === rec.tok) {
            pending.delete(rec.k);
            if (A.done && !pv && rec.shown && ep === A.epoch() && !rec.tok.stale) A.done.add(rec.k);
          }
        }
        if (pv) S.inflightP -= B;
        else S.inflight -= B;
      });
  }
  return S;
}
export function trail({ ms, max, same, jump }) {
  const list = [], // the anchors, oldest first
    free = []; // those dropped, for the next added
  let lastAt = -1e9; // the last active step (or hold)
  const drop = () => {
    while (list.length) free.push(list.pop());
  };
  return {
    list,
    clear() {
      drop();
      lastAt = -1e9;
    },
    hold(now) {
      lastAt = now;
    },
    step(now, active, x, y) {
      if (!active) {
        if (now - lastAt > 150) drop();
        return;
      }
      lastAt = now;
      const prev = list.length ? list[list.length - 1] : null;
      let add = true;
      if (prev) {
        if (jump(prev, x, y)) drop();
        else if (same(prev, x, y)) {
          prev.t = now;
          add = false;
        }
      }
      if (add) {
        const a = free.pop() || { x: 0, y: 0, t: 0 };
        a.x = x;
        a.y = y;
        a.t = now;
        list.push(a);
      }
      while (list.length > 1 && now - list[0].t > ms) free.push(list.shift());
      while (list.length > max) free.push(list.shift());
    },
  };
}
export function panMeter({ px, units }) {
  const M = {
    speed: 0,
    unitSpeed: 0,
    step(moving, movedPx, dt, unitPx) {
      if (!moving) {
        M.speed = M.unitSpeed = 0;
        return;
      }
      const inst = movedPx / Math.max(0.004, dt);
      M.speed = 0.55 * M.speed + 0.45 * inst;
      M.unitSpeed = Math.max(M.speed, inst) / unitPx;
    },
    fast: () => M.speed > px || M.unitSpeed > units,
    reset() {
      M.speed = M.unitSpeed = 0;
    },
  };
  return M;
}
