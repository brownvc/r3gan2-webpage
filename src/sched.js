// The one scheduler of the map's GPU work. Everything that puts work on the GPU (the flat map's tiles, the globe's,
// the noise globe's, path frames, refining with the full decoder) is a source here, and this decides when each next
// piece starts and how much of its GPU work is on the GPU's queue at once. No GPU or DOM is touched at import, so the
// logic runs under Node (tests/sched_test.mjs).
// Exports: createSched() -> sched (below); planSlices, which cuts a network's ops into submits; the limits CEIL and
// GPUQ (below).
//
//   sched.source({ name, priority, weight?, next(can) -> job | null })   lower priority goes first. can: { image,
//                         preview, mini, slice } says which kinds may start now; job = { kind, n?, run() -> Promise,
//                         pause?(), resume?() } (n: the tiles it carries, 1 if not said). Sources at one priority take
//                         turns on the GPU's queue by the tiles they have had, for their weight (1 if not said).
//                         Returns a function that removes the source.
//   sched.poke()          a source has new work, or a new order
//   sched.touch()         any input;  sched.moved(): the view changed (pan, zoom, fling, glide, arrow keys, playback)
//   sched.frame(t)        a frame of the page was drawn at time t (for the frame times)
//   sched.run(kind, fn)   work that starts now whatever the limits, counted like the rest (a path's frame)
//   sched.hold(why) / release(why)    held for any reason, nothing starts and a refine under way is held
//   sched.setFastMove(on) sets initial warm/conservative pacing hint from measured GPU speed
//   sched.reset()         resets per-model pacing/health state (called on model swap; preserves display interval & delay)
//   sched.noteBatch(b)    records peak batch size submitted in the current window for frame-drop backoff
//   sched.batchCeil       live power-of-two batch cap (1..256), halved on sustained frame drops and restored smoothly
//   sched.stillScale      live closed-loop compositor-health scale (0.2..1.0) shrinking still/touched budget & sliceTarget
//   sched.state           'moving' (the view changed in the last MOVE_MS) | 'touched' (input in the last IDLE_MS) | 'still'
//   sched.work(w, ctx)    GPU work for the queue (below): w = { peek() -> ms of its next submit, or null when it has no
//                         more; step() -> submits that, and returns a promise of when the GPU has done it; fail?(e) }
//   sched.context         while a job's run() (or run's fn) is being called: { kind, priority, src, n }, else null. A caller
//                         that makes GPU work takes it then and hands it to work(), which orders the queue by it.
//
// Kinds: 'image' (a tile's full pass), 'preview' (its latent only), 'mini' (a noise-globe tile), 'slice' (a refine
// with the full decoder: one at a time, the decoder's buffers being one). A refine starts whenever its source has one,
// beside tile work and whatever the input: its GPU work has the lowest priority on the queue (below), so it takes only
// the room tile work leaves, and the queue's budget keeps the frames coming. A hold (lab.js holds the scheduler for a
// switch of model or options, a hidden tab and a lost GPU) holds a refine under way through its pause(), and it
// carries on through resume().
//
// The GPU's queue. The page's own frames are drawn on the same device, so a frame waits for every submit queued ahead
// of it, and a tile's work as one submit would hold the frames for its whole length. So each work is cut into submits
// of about GPUQ.slice ms of GPU time (planSlices), and only a budget of them is submitted and not yet done (by the
// estimate described at drainAt, below): GPUQ.still when the page is left alone, GPUQ.touched after input, and while
// the view moves GPUQ.moving x level, where level (0 to 1) follows the frames: a quarter-second with two or more frames
// over max(interval + 4, 1.35 * interval) halves it, two clean ones in a row add 0.15; a movement starts at half the level the last
// one ended at (the first at 0: one submit at a time). A submit goes when it fits, or alone when nothing is queued.
// A path frame (run(): priority 0) waiting on the queue lets it hold at least GPUQ.still, for the work begun ahead of
// it as well, so that a movement's small budget does not hold the frame up.
// Works share one network's buffers, so a work once begun is submitted to its end before another begins; then the
// lowest priority first, and in the order asked within one. A kind with a work waiting to be submitted starts no other
// job, so a job is ready behind the one being submitted and the rest stay unstarted, free to follow the view.
//
//   CEIL[kind]     jobs of a kind in flight (started and not done) at most. It bounds what they hold (each its slots in
//                  the stores, its fence's query set and buffers, a FLUX.2 decode a 128 KB latent), not the pacing,
//                  which is the queue's. One refine, as there is one full decoder.
//   GPUQ.slice     ms of GPU time a submit aims at: short, so that a frame never waits long behind one.
//   GPUQ.still     ms queued at most when the page is left alone: enough that the GPU still has work while a submit
//                  makes its way through the browser's GPU process.
//   GPUQ.touched   ms queued at most after input: less, as a frame may be wanted soon.
//   GPUQ.moving    ms queued at most while the view moves, times level: enough to keep the GPU busy during a pan,
//                  little enough that each frame's own submit reaches the GPU soon.
//   GPUQ.deep      the ceiling (ms) on one acknowledgement's lateness in stats.late.
export const CEIL = { image: 16, preview: 16, mini: 8, slice: 1 };
export const GPUQ = { slice: 5, still: 32, touched: 32, moving: 32, deep: 48 };

// Ops [from, upTo) cut into consecutive slices of at most target ms (ms[k]: op k's time), each taking as many ops as
// fit; an op over target is a slice of its own. No ops: one empty slice. -> [[from, b], [b, c], ..., [y, upTo]]
export function planSlices(ms, from, upTo, target) {
  if (upTo <= from) return [[from, from]];
  const out = [];
  let a = from,
    sum = 0;
  for (let k = from; k < upTo; k++) {
    if (k > a && sum + ms[k] > target) {
      out.push([a, k]);
      a = k;
      sum = 0;
    }
    sum += ms[k];
  }
  out.push([a, upTo]);
  return out;
}

export function createSched({
  now = () => performance.now(),
  timer = (fn, ms) => setTimeout(fn, ms),
  MOVE_MS = 300,
  IDLE_MS = 1500,
  smoothMove = false,
} = {}) {
  const sources = [],
    inflight = { image: 0, preview: 0, mini: 0, slice: 0 },
    holds = new Set(),
    refines = new Set();
  let lastMove = -1e9,
    lastTouch = -1e9,
    fastMove = !!smoothMove,
    level = fastMove ? 0.8 : 0,
    hadSlowMove = false,
    context = null;
  // lowPower: a desktop/laptop browser whose active GPU did not meet fastGPU (<12 ms/tile). Uses strict moving queue
  // ceilings and zero delay()-padded backlog while moving so compute never starves compositor frames on laptop GPUs.
  const lowPower = () => !!smoothMove && !fastMove;
  // frame times: idle gaps give the display's interval; fastGaps estimates high-refresh displays even before idle
  // calibration completes; quarter-second busy windows drive level (moving) and stillScale (still/touched)
  const idle = [],
    fastGaps = [];
  const MAX_BATCH = 256;
  let interval = 1000 / 60,
    lastFrame = null,
    winStart = null,
    winSlow = 0,
    clean = 0,
    slowFrames = 0,
    stillScale = 1,
    lastRafSlowAt = -1e9,
    batchCeil = MAX_BATCH,
    peakBatch = 1,
    bWinStart = null,
    bWinSlow = 0,
    bCleanMs = 0,
    bGaps = [], // this busy window's frame gaps
    epGap = 0, // the median gap when this run of cuts began (stillScale left 1)
    moveClean = 0;
  const ivEst = () =>
    idle.length >= 10
      ? interval
      : fastGaps.length >= 3
        ? Math.min(interval, fastGaps.slice().sort((a, b) => a - b)[fastGaps.length >> 1])
        : interval;
  const state = () => {
    const t = now();
    return t - lastMove < MOVE_MS ? 'moving' : t - lastTouch < IDLE_MS ? 'touched' : 'still';
  };
  // the queue: works not yet all submitted ({ w, kind, priority, seq }), the one begun, and the ms submitted and not done
  const works = [];
  let begun = null,
    queued = 0,
    seq = 0,
    feeding = false,
    late = 0;
  // drainAt: when the GPU is estimated to finish all that was submitted (each submit's ms, measured GPU time, after the
  // later of now and the last). The budget is checked against that estimate, never more than what is unacknowledged,
  // and the queue looks again on a timer when the estimate says there is room, not when an acknowledgement comes: on
  // some systems every completion signal (a fence's mapAsync and onSubmittedWorkDone alike) arrives tens of ms after
  // the GPU is done, and a queue that waited on them would leave the GPU mostly idle.
  // The estimate leaves out the store passes, heads, draws and the gaps between submits, so on its own it runs ahead of
  // the GPU. Each acknowledgement corrects it: the submit acknowledged was done by then less the reporting delay, so
  // when that is later than estimated, the estimate of all the work after it moves later by as much (shift: the
  // corrections so far). Never earlier: an acknowledgement says only that the work is done.
  // The reporting delay is the least lateness of the last 3 submits made with nothing unacknowledged (the GPU had done
  // all it was given, so their lateness is the browser's reporting, not work ahead of them), of those acknowledged in the
  // last PROBE_MS (10 s): such a submit can still wait behind other GPU work (the first one, behind the page's start-up).
  // With no fresh probe in the last 10 s it reuses lastDelay until the next time the queue is full and probes (letting
  // queued drain to 0 so the next submit refreshes it, without re-arming probing while that probe is in flight).
  // ACK_CAP (ms): unacknowledged work (queued: submitted, not yet acknowledged) is also capped at the reporting delay
  // plus the budget and one slice, and at most ACK_CAP, against estimates far too low. The delay comes only from
  // submits made with nothing unacknowledged: measured from every acknowledgement it would include the backlog itself,
  // the cap would rise with it, and the queue would run far ahead of the frames.
  let drainAt = 0,
    shift = 0,
    armed2At = Infinity,
    probing = false,
    probeInFlight = false,
    lastDelay = 0,
    wdLat = 0,
    qWinStart = null,
    qWinHigh = 0,
    qCleanAt = 0;
  const ACK_CAP = 250,
    PROBE_MS = 10000,
    lates = [];
  const delay = () => {
    const t = now();
    let d = Infinity;
    for (const [at, l] of lates) if (t - at < PROBE_MS) d = Math.min(d, l);
    if (d !== Infinity) {
      lastDelay = d;
      return d;
    }
    return lastDelay;
  };
  const fresh = () => lates.some(([at]) => now() - at < PROBE_MS),
    full = () => {
      if (!fresh() && !probeInFlight) probing = true;
    }; // the queue is full: probe if the delay is not measured (never re-arm while an idle probe awaits ack)
  // what is still ahead of the GPU: the estimate, but never more than what is not yet acknowledged (that much is done)
  const ahead = () => Math.min(Math.max(0, drainAt - now()), queued);
  // (late, how late acknowledgements come, is kept for the stats only: the queue goes by its estimate, see drainAt)
  let deep = 'auto'; // the default: the budget follows the GPU (11 Dec)
  // deep (B key, a test): ms of GPU work queued whatever the state (0: the normal budget; 'auto': below)
  // ponytail: one flat 32 ms budget in every state and on every GPU, not cut for slow frames (11 Dec: tried with the B
  // key on an 880M; the 9-14 ms budgets, and 4.5 ms x level on a GPU not classed fast, left the GPU about half idle in
  // Preview and after a click). Upgrade: a gentler cut if a slower GPU stutters at 32.
  // deep 'auto' (B key, a test): the budget follows the GPU, from 16 ms. Looked at on an acknowledgement, once 400 ms
  // have passed with work to do (dry time, nothing queued and nothing waiting, is left out, so an idle page changes
  // nothing). Halved when the GPU is behind its estimates: the least-late acknowledgement of a submit made with work
  // ahead of it came over max(slice, budget / 4) after the reporting delay. Else doubled when the budget held work back
  // and the GPU was under 90% busy: ms acknowledged plus the estimate's corrections (shift), per ms of wall time.
  // ponytail: busy is from the queue's own estimates, not live timestamps, and a late page thread delays every
  // acknowledgement alike (the least of a window is taken against that); 4 s without growing after a cut is the only
  // hysteresis. Upgrade: lab.js's gpuMsTotal through a hook if this misreads.
  // A doubling is kept only if the next window is at least 5% busier; if not, the budget goes back down and does not
  // grow again for 10 s (11 Dec: lateness alone never brought it down from 256 ms, as a deep queue with good estimates
  // is never late). ponytail: at most 64 ms, as the budget is also pan lag (32 ms felt right on an 880M).
  const AUTO_MAX = 64;
  let grewFrom = null, // busy in the window before the last doubling, until the window after it is judged
    auto = 16,
    aAt = null, // this window: its start, ms acknowledged, shift at its start, least lateness, held back?, dry ms
    aAck = 0,
    aShift = 0,
    aLate = Infinity,
    aHeld = false,
    aDry = 0,
    dryAt = null,
    aWait = 0; // no growing before this time
  // Auto never goes below one display frame plus one slice (ivEst: the frame interval the page gets): the page tops up
  // the queue about once a frame, so less leaves the GPU dry by construction, and the view's draw cannot come sooner than
  // the next frame anyway (12 Dec: halving to 4 ms during a noise globe spin finished no tiles).
  const aFloor = () => Math.min(AUTO_MAX, ivEst() + GPUQ.slice);
  const budget = () => (deep === 'auto' ? Math.max(auto, aFloor()) : deep || GPUQ.still);
  function autoAck(tn, ms, ex) {
    if (!queued && !works.length && dryAt === null) dryAt = tn;
    if (deep !== 'auto') return;
    if (aAt === null) {
      aAt = tn;
      aAck = aDry = 0;
      aShift = shift;
      aLate = Infinity;
      aHeld = false;
      return;
    }
    aAck += ms;
    aLate = Math.min(aLate, ex);
    const wall = tn - aAt - aDry;
    if (wall < 400) return;
    const busy = (aAck + shift - aShift) / wall,
      was = grewFrom;
    grewFrom = null;
    if (aLate !== Infinity && aLate > Math.max(GPUQ.slice, auto / 4)) {
      auto = Math.max(aFloor(), auto / 2);
      aWait = tn + 4000;
    } else if (was !== null && busy < was * 1.05) {
      auto = Math.max(aFloor(), auto / 2); // the doubling bought nothing: back down
      aWait = tn + 10000;
    } else if (aHeld && tn >= aWait && busy < 0.9 && auto < AUTO_MAX) {
      grewFrom = busy;
      auto = Math.min(auto * 2, AUTO_MAX);
    }
    aAt = null;
  }
  function can() {
    if (holds.size) return null;
    const free = (k) => inflight[k] < CEIL[k] && !works.some((x) => x.kind === k);
    return {
      image: free('image'),
      preview: free('preview'),
      mini: free('mini'),
      slice: free('slice'),
    };
  }
  const call = (ctx, fn) => {
    const was = context;
    context = ctx;
    try {
      return fn();
    } finally {
      context = was;
    }
  };
  function start(job, priority, src = null) {
    inflight[job.kind]++;
    if (job.kind === 'slice') refines.add(job);
    let p;
    try {
      p = Promise.resolve(call({ kind: job.kind, priority, src, n: job.n || 1 }, () => job.run()));
    } catch (e) {
      p = Promise.reject(e);
    }
    p.catch(() => {}).then(() => {
      inflight[job.kind]--;
      refines.delete(job);
      pump();
    }); // its own source deals with a failure
  }
  function pump() {
    if (!holds.size)
      for (const src of sources)
        for (let n = 0; n < 64; n++) {
          const c = can();
          if (!c || !(c.image || c.preview || c.mini || c.slice)) break;
          let job = null;
          try {
            job = src.next(c);
          } catch (e) {
            self.onError(e);
          }
          if (!job) break;
          start(job, src.priority, src);
        }
    settle();
    feed();
  }
  // Submits from the works while they fit. A work that has none left leaves the queue, and its kind may start again
  // (pumped after this turn: a job started here would put its work on the queue in the middle of this loop).
  function feed() {
    if (feeding) return;
    feeding = true;
    let left = false;
    try {
      for (;;) {
        const x =
          begun ||
          works.reduce(
            (b, y) =>
              !b ||
              y.priority < b.priority ||
              (y.priority === b.priority && (vt(y) < vt(b) || (vt(y) === vt(b) && y.seq < b.seq)))
                ? y
                : b,
            null,
          );
        if (!x) break;
        let ms, done;
        try {
          ms = x.w.peek();
        } catch (e) {
          drop(x, e);
          continue;
        }
        if (ms == null) {
          works.splice(works.indexOf(x), 1);
          if (begun === x) begun = null;
          left = true;
          continue;
        }
        const frameWaits = works.some((y) => y.priority === 0); // a path frame: not held up by a probe or a small budget
        if (probing && queued > 0 && !fresh() && !frameWaits) break; // let empty: each acknowledgement feeds again
        probing = false;
        const limit = frameWaits ? Math.max(GPUQ.still, budget()) : budget(),
          a = ahead();
        if (a > 0 && a + ms > limit) {
          aHeld = true;
          full(); // full: look again when enough of it is estimated done (no acknowledgement needed)
          // when it fits (a + ms <= limit), or, for a submit larger than the budget, when nothing is ahead (a = 0)
          const wait = Math.max(1, ms <= limit ? a + ms - limit : a),
            at = now() + wait;
          if (at < armed2At) {
            armed2At = at;
            timer(() => {
              if (armed2At <= at) armed2At = Infinity;
              feed();
            }, wait);
          }
          break;
        }
        const stNow = state(),
          mv = stNow === 'moving',
          iv = ivEst();
        // When moving at level ~0 on an adaptive GPU (slow GPU or sustained moving stutter), allow strictly one short
        // unacknowledged slice in flight; also never stack a second oversized slice (ms > limit) while another moving
        // slice is unacknowledged so heavy models cannot overshoot peakQ/wdLat behind the compositor.
        if (smoothMove && mv && !frameWaits && queued > 0 && (level < 0.1 || ms > limit)) {
          full();
          break;
        }
        const slicePad = Math.min(GPUQ.slice, Math.max(2.5, GPUQ.slice * stillScale));
        const ackCap =
          lowPower() && mv
            ? Math.min(ACK_CAP, limit + Math.min(GPUQ.slice, 3.0))
            : fastMove && mv
              ? Math.min(
                  ACK_CAP,
                  Math.min(delay(), Math.max(4, 0.7 * iv)) +
                    limit +
                    Math.min(GPUQ.slice, Math.max(2.0, 0.35 * iv)),
                )
              : Math.min(ACK_CAP, delay() + limit + slicePad);
        if (queued > 0 && queued + ms > ackCap) {
          full();
          break;
        } // acknowledgements behind: wait for them
        try {
          done = x.w.step();
        } catch (e) {
          drop(x, e);
          continue;
        }
        const t = now(),
          idle = queued === 0,
          subSt = stNow;
        if (idle) probeInFlight = true;
        if (begun !== x && x.src) x.src.vt = vt(x) + x.n / (x.src.weight || 1); // served: its tiles, for its weight
        begun = x;
        queued += ms;
        drainAt = Math.max(t, drainAt) + ms;
        const mark = drainAt - shift;
        Promise.resolve(done)
          .catch(() => {})
          .then(() => {
            // a failed submit is its work's to report
            const tn = now();
            const l = Math.max(0, tn - t - a - ms);
            late += 0.1 * (Math.min(GPUQ.deep, l) - late);
            if (idle) {
              probeInFlight = false;
              lates.push([tn, l]);
              if (lates.length > 3) lates.shift();
            }
            const err = tn - delay() - (mark + shift);
            if (err > 0) {
              drainAt += err;
              shift += err;
            } // done later than estimated
            const wd = Math.max(0, tn - t);
            wdLat = wdLat === 0 ? wd : wdLat + 0.18 * (Math.min(GPUQ.deep * 2, wd) - wdLat);
            // GPU-side compositor backpressure loop: Chrome JS rAF can stay 6.9 ms while D3D12 queues 15-26 ms ahead
            // of present. Track actual queue+exec wait (wd - delay()) and gently tighten stillScale/level when high.
            if (smoothMove && !idle) {
              const ivA = ivEst(),
                mvAck = subSt === 'moving' && state() === 'moving',
                qWait = Math.max(0, wd - delay()),
                curBud = budget(),
                qLim = mvAck
                  ? Math.max(8.5, curBud + 3, 1.2 * ivA)
                  : Math.max(18, curBud + 4, 2.0 * ivA);
              if (qWinStart === null) qWinStart = tn;
              if (qWait > qLim) {
                qWinHigh++;
                qCleanAt = tn;
              }
              if (tn - qWinStart >= 250) {
                if (qWinHigh >= 3) {
                  if (mvAck) level = Math.max(0.25, level * 0.75);
                  else stillScale = Math.max(0.35, +(stillScale * 0.85).toFixed(3));
                  qCleanAt = tn;
                } else if (
                  qWinHigh === 0 &&
                  !mvAck &&
                  stillScale < 1 &&
                  tn - qCleanAt >= 500 &&
                  tn - lastRafSlowAt >= 1000
                ) {
                  stillScale = Math.min(1, +(stillScale + 0.08).toFixed(3));
                  qCleanAt = tn;
                }
                qWinStart = tn;
                qWinHigh = 0;
              }
            }
            queued = Math.max(0, queued - ms);
            if (queued < 1e-6) {
              queued = 0;
              if (drainAt > tn) drainAt = tn;
            }
            feed();
            autoAck(tn, ms, a > 0 ? Math.max(0, l - delay()) : Infinity);
          });
      }
    } finally {
      feeding = false;
    }
    if (left) Promise.resolve().then(pump);
  }
  const vt = (y) => (y.src && y.src.vt) || 0; // a work's source: tiles it has had on the queue, over its weight
  function drop(x, e) {
    works.splice(works.indexOf(x), 1);
    if (begun === x) begun = null;
    if (x.w.fail)
      try {
        x.w.fail(e);
      } catch (e2) {
        self.onError(e2);
      }
    else self.onError(e);
    Promise.resolve().then(pump);
  }
  // a refine under way is held only while the scheduler is
  function settle() {
    const go = !holds.size;
    for (const j of refines)
      if (go === !!j.held) {
        j.held = !go;
        const f = go ? j.resume : j.pause;
        if (f)
          try {
            f.call(j);
          } catch (e) {
            self.onError(e);
          }
      }
  }
  // while not still, a look every 100 ms: the state changes with time alone (the view stops, the page is left alone)
  let armed = false;
  const arm = () => {
    if (!armed) {
      armed = true;
      timer(() => {
        armed = false;
        pump();
        if (state() !== 'still') arm();
      }, 100);
    }
  };
  const self = {
    // the function returned removes the source (a view that is let go leaves nothing behind)
    source(src) {
      sources.push(src);
      sources.sort((a, b) => a.priority - b.priority);
      return () => {
        const i = sources.indexOf(src);
        if (i >= 0) sources.splice(i, 1);
      };
    },
    poke: pump,
    // run(kind, fn): work that starts now whatever the limits (a path's frame), counted like the rest, first on the queue
    run(kind, fn) {
      let p;
      inflight[kind]++;
      try {
        p = Promise.resolve(call({ kind, priority: 0 }, fn));
      } catch (e) {
        p = Promise.reject(e);
      }
      p.catch(() => {}).then(() => {
        inflight[kind]--;
        pump();
      });
      settle();
      return p;
    },
    work(w, ctx) {
      // a source with nothing waiting joins level with the least served of those waiting: no credit saved up while idle
      const src = (ctx && ctx.src) || null;
      if (src && !works.some((y) => y.src === src)) {
        const vts = works.filter((y) => y.src).map(vt);
        if (vts.length) src.vt = Math.max(src.vt || 0, Math.min(...vts));
      }
      works.push({
        src,
        n: (ctx && ctx.n) || 1,
        w,
        kind: ctx ? ctx.kind : 'image',
        priority: ctx ? ctx.priority : 1,
        seq: seq++,
      });
      if (dryAt !== null) {
        aDry += now() - dryAt; // (auto) the time with no work
        dryAt = null;
      }
      feed();
    },
    get context() {
      return context;
    },
    touch() {
      lastTouch = now();
      arm();
      settle();
    },
    moved() {
      if (state() !== 'moving') {
        level = fastMove && !hadSlowMove ? Math.max(0.8, Math.min(level, 0.95)) : level / 2;
        winStart = null;
        winSlow = 0;
        clean = 0;
      } // a new movement
      lastMove = lastTouch = now();
      arm();
      settle();
    },
    setFastMove(on) {
      const next = !!smoothMove && !!on;
      if (next === fastMove) return;
      fastMove = next;
      if (!fastMove && state() !== 'moving' && level > 0.25) level = 0;
      else if (fastMove && !hadSlowMove && state() !== 'moving' && level < 0.8) level = 0.8;
      if (fastMove && works.length) feed();
    },
    reset() {
      level = fastMove ? 0.8 : 0;
      hadSlowMove = false;
      stillScale = 1;
      batchCeil = MAX_BATCH;
      peakBatch = 1;
      winStart = null;
      winSlow = 0;
      clean = 0;
      moveClean = 0;
      bWinStart = null;
      bWinSlow = 0;
      bCleanMs = 0;
      bGaps.length = 0;
      epGap = 0;
      lastRafSlowAt = -1e9;
      wdLat = 0;
      qWinStart = null;
      qWinHigh = 0;
      qCleanAt = 0;
      late = 0;
      probing = false;
      probeInFlight = false;
      if (queued === 0) {
        drainAt = now();
        shift = 0;
      }
      armed2At = Infinity;
    },
    frame(t) {
      if (lastFrame === null) {
        lastFrame = t;
        return;
      }
      const gap = t - lastFrame;
      lastFrame = t;
      if (!(gap > 0 && gap < 1000)) return;
      if (gap >= 4 && gap <= 20 && fastGaps.length < 20) fastGaps.push(gap);
      const gpuBusy = queued > 0 || works.length > 0;
      const backoffBatch = () => {
        const ref = peakBatch > 1 ? Math.min(batchCeil, peakBatch) : batchCeil;
        const p2 = 1 << (31 - Math.clz32(Math.max(1, ref)));
        batchCeil = Math.max(1, p2 >> 1);
        bCleanMs = 0;
        peakBatch = 1;
      };
      const iv = ivEst();
      if (state() !== 'moving') {
        // the display's interval: the median of recent GPU-idle frames only (never let busy startup fill frames
        // poison a 60/120 Hz screen down to 30 Hz and blind the slow-frame detector).
        if (gap < 100 && !gpuBusy) {
          idle.push(gap);
          if (idle.length > 60) idle.shift();
          if (idle.length >= 10)
            interval = Math.min(
              34,
              Math.max(4, idle.slice().sort((a, b) => a - b)[idle.length >> 1]),
            );
        }
        // Closed-loop compositor-health controller while GPU work is active (works even before idle calibration via
        // ivEst): in any 250 ms busy window with >=2 frames over max(iv + 5, 1.45 * iv), steps down stillScale
        // (shrinking queue depth & sliceTarget) and halves batchCeil once stillScale <= 0.55; recovers on clean windows.
        if (gpuBusy) {
          if (bWinStart === null) bWinStart = t - gap;
          bGaps.push(gap);
          const slow = gap > Math.max(iv + 5, 1.45 * iv);
          if (slow) {
            bWinSlow++;
            bCleanMs = 0;
            lastRafSlowAt = t;
          } else {
            bCleanMs += gap;
          }
          if (t - bWinStart >= 250) {
            const med = bGaps.slice().sort((a, b) => a - b)[bGaps.length >> 1];
            // Frames slow for a reason that is not this page's work (on battery, hot, power saving, a slower display):
            // a whole window run at a deep cut is as slow as when the cutting began, so cutting does not help. The
            // frames' time is then the display's interval now; the budget and batches come back. ponytail: one
            // test (a deep cut that did not shorten the median gap by 10%); upgrade to a cut-vs-gap fit if it misfires.
            if (bWinSlow >= 2 && stillScale <= 0.35 && epGap && med >= 0.9 * epGap) {
              interval = Math.min(34, med);
              idle.length = 0;
              fastGaps.length = 0;
              stillScale = 1;
              batchCeil = MAX_BATCH;
              epGap = 0;
            } else if (bWinSlow >= 2) {
              if (stillScale === 1) epGap = med;
              stillScale = Math.max(0.2, +(stillScale * 0.65).toFixed(3));
              if (stillScale <= 0.55) backoffBatch();
            } else {
              if (stillScale < 1 && bCleanMs >= 500) stillScale = Math.min(1, +(stillScale + 0.1).toFixed(3));
              peakBatch = 1;
              // quicker frames than the interval (plugged in again): the interval follows them down
              if (bGaps.length >= 5 && med < 0.85 * interval) interval = Math.max(4, med);
            }
            if (stillScale === 1) epGap = 0;
            bWinStart = t;
            bWinSlow = 0;
            bGaps.length = 0;
          }
          if (bCleanMs >= 1000) {
            if (batchCeil < MAX_BATCH) batchCeil = Math.min(MAX_BATCH, batchCeil << 1);
            if (stillScale < 1) stillScale = Math.min(1, +(stillScale + 0.15).toFixed(3));
            bCleanMs = 0;
          }
        } else {
          bWinStart = null;
          bWinSlow = 0;
          bGaps.length = 0;
        }
        if (works.length) feed();
        return;
      }
      if (winStart === null) winStart = t - gap;
      if (gap > Math.max(iv + 4, 1.35 * iv)) {
        winSlow++;
        slowFrames++;
        lastRafSlowAt = t;
      }
      if (t - winStart < 250) {
        if (works.length) feed();
        return;
      }
      if (winSlow >= 2) {
        hadSlowMove = true;
        level = level < 0.1 ? 0 : level / 2;
        if (smoothMove && level <= 0.4 && gpuBusy) backoffBatch();
        clean = 0;
        moveClean = 0;
      } else if (++clean >= (fastMove ? 1 : 2)) {
        level = Math.min(1, level + (fastMove ? 0.2 : 0.15));
        if (level >= 0.6) hadSlowMove = false;
        clean = 0;
        if (smoothMove && level >= 0.8 && batchCeil < MAX_BATCH && ++moveClean >= 4) {
          batchCeil = Math.min(MAX_BATCH, batchCeil << 1);
          moveClean = 0;
        }
      }
      winStart = t;
      winSlow = 0;
      peakBatch = 1;
      if (works.length) feed();
    },
    hold(why) {
      if (!holds.has(why)) {
        holds.add(why);
        settle();
      }
    },
    release(why) {
      if (holds.delete(why)) pump();
    },
    onError(e) {
      console.warn('sched:', e);
    },
    get state() {
      return state();
    },
    get level() {
      return level;
    },
    noteBatch(b) {
      if (b > peakBatch) peakBatch = b;
    },
    get batchCeil() {
      return batchCeil;
    },
    get stillScale() {
      return stillScale;
    },
    get held() {
      return holds.size > 0;
    },
    get base() {
      return GPUQ.still; // the budget when deep is 0
    },
    get deep() {
      return deep;
    },
    set deep(on) {
      deep = on === 'auto' ? on : +on || 0;
      auto = 16; // auto starts again each time it is chosen
      aAt = null;
      aWait = 0;
      grewFrom = null; // a doubling judged under the old budget would otherwise halve the new one at once
      if (works.length) feed();
    },
    get budget() {
      return budget();
    },
    get queued() {
      return queued;
    },
    get ahead() {
      return ahead();
    }, // for the tests
    get inflight() {
      return { ...inflight };
    },
    get stats() {
      return {
        interval,
        ivEst: ivEst(),
        slowFrames,
        level,
        stillScale,
        wdLat,
        state: state(),
        holds: [...holds],
        queued,
        works: works.length,
        late,
      };
    },
  };
  return self;
}
