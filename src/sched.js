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
//   sched.frame(t)        a frame of the page was drawn at time t: the display's interval and the count of slow frames
//                         (sched.stats), and a look at the queue. No frame time changes what the queue does.
//   sched.run(kind, fn)   work that starts now whatever the limits, counted like the rest (a path's frame)
//   sched.hold(why) / release(why)    held for any reason, nothing starts and a refine under way is held
//   sched.reset()         the probe and the estimate start afresh (a switch of model); the display's interval, the
//                         reporting delay and the budget are kept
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
// of a few ms of GPU time (planSlices), and only a budget of them is submitted and not yet done (by the estimate
// described at drainAt, below). A submit goes when it fits, or alone when nothing is queued.
// The budget: ms of GPU work submitted and not yet done, the same in every state. By default it follows the GPU
// ('auto', autoAck below): from 16 ms, halved when acknowledgements come late, doubled (to AUTO_MAX at most) when
// the budget held work back and the GPU was under 90% busy, never under one frame plus one slice. A number
// (sched.fixedBudget = ms; the B key in map.html) fixes it instead; 0 means GPUQ.still.
// The budget is the only thing that paces the queue: the slice length (GPUQ.slice) and the batch limits (lab.js:
// runtimeBatchCap) are the same in every state, and follow only the display's frame (sched.frameScale).
// A path frame (run(): priority 0) waiting on the queue lets it hold at least GPUQ.still, for the work begun ahead of
// it as well, so that a small budget does not hold the frame up.
// Works share one network's buffers, so a work once begun is submitted to its end before another begins; then the
// lowest priority first, and in the order asked within one. A kind with a work waiting to be submitted starts no other
// job, so a job is ready behind the one being submitted and the rest stay unstarted, free to follow the view.
//
//   CEIL[kind]     jobs of a kind in flight (started and not done) at most. It bounds what they hold (each its slots in
//                  the stores, its fence's query set and buffers, a FLUX.2 decode a 128 KB latent), not the pacing,
//                  which is the queue's. One refine, as there is one full decoder.
//   GPUQ.slice     the length (ms) of one slice at 60 Hz, in every state (lab.js cuts the generator's and both
//                  decoders' work by GPUQ.slice * sched.frameScale), and a term in the auto floor and the
//                  acknowledgement cap: short, so that a frame never waits long behind one.
//   sched.frameScale  the display's frame over a 60 Hz frame, from 0.4 to 1: lab.js scales the slice and its 8 ms
//                  kernel limit by it, so a faster display (144 Hz: 6.9 ms) still fits a kernel in a frame.
//   GPUQ.still     the budget (ms) when sched.fixedBudget is 0, and the least a waiting path frame lets the queue hold.
export const CEIL = { image: 16, preview: 16, mini: 8, slice: 1 };
export const GPUQ = { slice: 5, still: 32 };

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
} = {}) {
  const sources = [],
    inflight = { image: 0, preview: 0, mini: 0, slice: 0 },
    holds = new Set(),
    refines = new Set();
  let lastMove = -1e9,
    lastTouch = -1e9,
    context = null;
  // frame times: idle gaps give the display's interval; fastGaps estimates high-refresh displays even before idle
  // calibration completes. The interval is the auto budget's floor (aFloor) and the measure of a slow frame.
  const idle = [],
    fastGaps = [];
  let interval = 1000 / 60,
    lastFrame = null,
    slowFrames = 0;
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
    feeding = false;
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
    feedTimerAt = Infinity,
    probing = false,
    probeInFlight = false,
    lastDelay = 0;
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
  // The budget: ms of GPU work submitted and not yet done, the same in every state. By default it follows the GPU
  // ('auto', autoAck below): from 16 ms, halved when acknowledgements come late, doubled (to AUTO_MAX at most) when
  // the budget held work back and the GPU was under 90% busy, never under one frame plus one slice. A number
  // (sched.fixedBudget = ms; the B key in map.html) fixes it instead; 0 means GPUQ.still.
  let fixedBudget = 'auto';
  // The auto rule in full. The budget is looked at on an acknowledgement, once a window (AUTO_WINDOW_MS) has passed with
  // work to do (dry time, nothing queued and nothing waiting, is left out, so an idle page changes nothing). Halved
  // when the GPU is behind its estimates: the least-late acknowledgement of a submit made with work ahead of it came
  // over max(slice, budget / 4) after the reporting delay. Else doubled when the budget held work back and the GPU was
  // under AUTO_BUSY_MAX busy: ms acknowledged plus the estimate's corrections (shift), per ms of wall time.
  // ponytail: busy is from the queue's own estimates, not live timestamps, and a late page thread delays every
  // acknowledgement alike (the least of a window is taken against that); AUTO_SHRINK_WAIT_MS without growing after a
  // cut is the only hysteresis. Upgrade: lab.js's gpuMsTotal through a hook if this misreads.
  // A doubling is kept only if the next window is busier by AUTO_GROW_GAIN; if not, the budget goes back down and does
  // not grow again for AUTO_REGROW_WAIT_MS: lateness alone never brings a large budget down, as a long queue with good
  // estimates is never late. ponytail: at most AUTO_MAX ms, as the budget is also pan lag.
  const AUTO_MAX = 64,
    AUTO_WINDOW_MS = 400, // a window: this long with work to do
    AUTO_SHRINK_WAIT_MS = 4000, // no growing for this long after a halving for lateness
    AUTO_REGROW_WAIT_MS = 10000, // no growing for this long after a doubling that bought nothing
    AUTO_BUSY_MAX = 0.9, // the GPU busier than this: no doubling
    AUTO_GROW_GAIN = 1.05; // a doubling is kept when the next window is this many times as busy
  // this window: its start (null: none open), ms acknowledged, shift at its start, least lateness, did the budget hold
  // work back?, ms with no work
  const win = { start: null, ackMs: 0, shift0: 0, minLate: Infinity, heldBack: false, dryMs: 0 };
  let busyBeforeGrow = null, // busy in the window before the last doubling, until the window after it is judged
    auto = 16,
    dryAt = null, // since when there has been no work (null: there is work)
    noGrowBefore = 0; // no growing before this time
  // Auto never goes below one display frame plus one slice (ivEst: the frame interval the page gets): the page tops up
  // the queue about once a frame, so less leaves the GPU dry by construction, and the view's draw cannot come sooner than
  // the next frame anyway (a budget halved to 4 ms during a noise globe spin finishes no tiles).
  const aFloor = () => Math.min(AUTO_MAX, ivEst() + GPUQ.slice);
  const budget = () => (fixedBudget === 'auto' ? Math.max(auto, aFloor()) : fixedBudget || GPUQ.still);
  function autoAck(tn, ms, ex) {
    if (!queued && !works.length && dryAt === null) dryAt = tn;
    if (fixedBudget !== 'auto') return;
    if (win.start === null) {
      win.start = tn;
      win.ackMs = win.dryMs = 0;
      win.shift0 = shift;
      win.minLate = Infinity;
      win.heldBack = false;
      return;
    }
    win.ackMs += ms;
    win.minLate = Math.min(win.minLate, ex);
    const wall = tn - win.start - win.dryMs;
    if (wall < AUTO_WINDOW_MS) return;
    const busy = (win.ackMs + shift - win.shift0) / wall,
      was = busyBeforeGrow;
    busyBeforeGrow = null;
    if (win.minLate !== Infinity && win.minLate > Math.max(GPUQ.slice, auto / 4)) {
      auto = Math.max(aFloor(), auto / 2);
      noGrowBefore = tn + AUTO_SHRINK_WAIT_MS;
    } else if (was !== null && busy < was * AUTO_GROW_GAIN) {
      auto = Math.max(aFloor(), auto / 2); // the doubling bought nothing: back down
      noGrowBefore = tn + AUTO_REGROW_WAIT_MS;
    } else if (win.heldBack && tn >= noGrowBefore && busy < AUTO_BUSY_MAX && auto < AUTO_MAX) {
      busyBeforeGrow = busy;
      auto = Math.min(auto * 2, AUTO_MAX);
    }
    win.start = null;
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
          win.heldBack = true;
          full(); // full: look again when enough of it is estimated done (no acknowledgement needed)
          // when it fits (a + ms <= limit), or, for a submit larger than the budget, when nothing is ahead (a = 0)
          const wait = Math.max(1, ms <= limit ? a + ms - limit : a),
            at = now() + wait;
          if (at < feedTimerAt) {
            feedTimerAt = at;
            timer(() => {
              if (feedTimerAt <= at) feedTimerAt = Infinity;
              feed();
            }, wait);
          }
          break;
        }
        // While the view moves, a slice over the limit (one kernel of a heavy model on a slow GPU) is not stacked on
        // unacknowledged work, though the estimate says the work ahead is done: the view's frames wait behind both.
        if (state() === 'moving' && !frameWaits && queued > 0 && ms > limit) {
          full();
          break;
        }
        const ackCap = Math.min(ACK_CAP, delay() + limit + GPUQ.slice);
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
          idle = queued === 0;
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
  let stateTimerSet = false;
  const arm = () => {
    if (!stateTimerSet) {
      stateTimerSet = true;
      timer(() => {
        stateTimerSet = false;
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
        win.dryMs += now() - dryAt; // (auto) the time with no work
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
      lastMove = lastTouch = now();
      arm();
      settle();
    },
    reset() {
      probing = false;
      probeInFlight = false;
      if (queued === 0) {
        drainAt = now();
        shift = 0;
      }
      feedTimerAt = Infinity;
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
      const iv = ivEst();
      if (state() === 'moving') {
        if (gap > Math.max(iv + 4, 1.35 * iv)) slowFrames++; // for the stats only
      } else if (gap < 100 && !queued && !works.length) {
        // the display's interval: the median of recent GPU-idle frames only (never let busy startup fill frames
        // poison a 60/120 Hz screen down to 30 Hz).
        idle.push(gap);
        if (idle.length > 60) idle.shift();
        if (idle.length >= 10)
          interval = Math.min(34, Math.max(4, idle.slice().sort((a, b) => a - b)[idle.length >> 1]));
      }
      if (works.length) feed(); // a frame covers a late timer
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
    get held() {
      return holds.size > 0;
    },
    get fixedBudget() {
      return fixedBudget;
    },
    set fixedBudget(on) {
      fixedBudget = on === 'auto' ? on : +on || 0;
      auto = 16; // auto starts again each time it is chosen
      win.start = null;
      noGrowBefore = 0;
      busyBeforeGrow = null; // a doubling judged under the old budget would otherwise halve the new one at once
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
    get frameScale() {
      return Math.min(1, Math.max(0.4, ivEst() / (1000 / 60)));
    },
    get stats() {
      return {
        interval,
        ivEst: ivEst(),
        slowFrames,
        state: state(),
        holds: [...holds],
        queued,
        works: works.length,
      };
    },
  };
  return self;
}
