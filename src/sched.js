// The one scheduler of the map's GPU work. Everything that puts work on the GPU (the flat map's tiles, the globe's,
// the noise globe's, path frames, refining with the full decoder) is a source here, and this decides when each next
// piece starts and how much of its GPU work is on the GPU's queue at once. No GPU or DOM is touched at import, so the
// logic runs under Node (tests/sched_test.mjs).
// Exports: createSched() -> sched (below); planSlices, which cuts a network's ops into submits; the limits CEIL and
// GPUQ (below).
//
//   sched.source({ name, priority, next(can) -> job | null })   lower priority goes first. can: { image, preview, mini,
//                         slice } says which kinds may start now; job = { kind, run() -> Promise, pause?(), resume?() }.
//                         Returns a function that removes the source.
//   sched.poke()          a source has new work, or a new order
//   sched.touch()         any input;  sched.moved(): the view changed (pan, zoom, fling, glide, arrow keys, playback)
//   sched.frame(t)        a frame of the page was drawn at time t (for the frame times)
//   sched.run(kind, fn)   work that starts now whatever the limits, counted like the rest (a path's frame)
//   sched.hold(why) / release(why)    held for any reason, nothing starts and a refine under way is held
//   sched.state           'moving' (the view changed in the last MOVE_MS) | 'touched' (input in the last IDLE_MS) | 'still'
//   sched.work(w, ctx)    GPU work for the queue (below): w = { peek() -> ms of its next submit, or null when it has no
//                         more; step() -> submits that, and returns a promise of when the GPU has done it; fail?(e) }
//   sched.context         while a job's run() (or run's fn) is being called: { kind, priority }, else null. A caller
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
// over 1.5 display intervals halves it, two clean ones in a row add 0.15; a movement starts at half the level the last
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
export const GPUQ = { slice: 6, still: 32, touched: 12, moving: 16, deep: 48 };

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
    level = 0,
    context = null;
  // frame times: idle gaps give the display's interval; while moving, quarter-second windows drive the level
  const idle = [];
  let interval = 1000 / 60,
    lastFrame = 0,
    winStart = 0,
    winSlow = 0,
    clean = 0,
    slowFrames = 0;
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
  // last second: such a submit can still wait behind other GPU work (the first one, behind the page's start-up). With no
  // such submit in the last second it counts as 0, and the next time the queue is full it is let empty (probing: nothing
  // goes until every acknowledgement is in), so that the next submit measures it: about one acknowledgement's wait a
  // second while work is waiting.
  // ACK_CAP (ms): unacknowledged work (queued: submitted, not yet acknowledged) is also capped at the reporting delay
  // plus the budget and one slice, and at most ACK_CAP, against estimates far too low. The delay comes only from
  // submits made with nothing unacknowledged: measured from every acknowledgement it would include the backlog itself,
  // the cap would rise with it, and the queue would run far ahead of the frames.
  let drainAt = 0,
    shift = 0,
    armed2 = false,
    probing = false;
  const ACK_CAP = 250,
    lates = [];
  const delay = () => {
    const t = now();
    let d = Infinity;
    for (const [at, l] of lates) if (t - at < 1000) d = Math.min(d, l);
    return d === Infinity ? 0 : d;
  };
  const fresh = () => lates.some(([at]) => now() - at < 1000),
    full = () => {
      if (!fresh()) probing = true;
    }; // the queue is full: probe if the delay is not measured
  // what is still ahead of the GPU: the estimate, but never more than what is not yet acknowledged (that much is done)
  const ahead = () => Math.min(Math.max(0, drainAt - now()), queued);
  // (late, how late acknowledgements come, is kept for the stats only: the queue goes by its estimate, see drainAt)
  const budget = () => {
    const st = state();
    return st === 'still' ? GPUQ.still : st === 'touched' ? GPUQ.touched : GPUQ.moving * level;
  };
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
  function start(job, priority) {
    inflight[job.kind]++;
    if (job.kind === 'slice') refines.add(job);
    let p;
    try {
      p = Promise.resolve(call({ kind: job.kind, priority }, () => job.run()));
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
          start(job, src.priority);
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
              !b || y.priority < b.priority || (y.priority === b.priority && y.seq < b.seq) ? y : b,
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
          full(); // full: look again when enough of it is estimated done (no acknowledgement needed)
          // when it fits (a + ms <= limit), or, for a submit larger than the budget, when nothing is ahead (a = 0)
          if (!armed2) {
            armed2 = true;
            timer(
              () => {
                armed2 = false;
                feed();
              },
              Math.max(1, ms <= limit ? a + ms - limit : a),
            );
          }
          break;
        }
        if (queued > 0 && queued + ms > Math.min(ACK_CAP, delay() + limit + GPUQ.slice)) {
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
        begun = x;
        queued += ms;
        drainAt = Math.max(t, drainAt) + ms;
        const mark = drainAt - shift;
        Promise.resolve(done)
          .catch(() => {})
          .then(() => {
            // a failed submit is its work's to report
            const l = Math.max(0, now() - t - a - ms);
            late += 0.1 * (Math.min(GPUQ.deep, l) - late);
            const err = now() - delay() - (mark + shift);
            if (err > 0) {
              drainAt += err;
              shift += err;
            } // done later than estimated
            if (idle) {
              lates.push([now(), l]);
              if (lates.length > 3) lates.shift();
            }
            queued = Math.max(0, queued - ms);
            if (queued < 1e-6) queued = 0;
            feed();
          });
      }
    } finally {
      feeding = false;
    }
    if (left) Promise.resolve().then(pump);
  }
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
      works.push({
        w,
        kind: ctx ? ctx.kind : 'image',
        priority: ctx ? ctx.priority : 1,
        seq: seq++,
      });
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
        level /= 2;
        winStart = 0;
        winSlow = 0;
        clean = 0;
      } // a new movement
      lastMove = lastTouch = now();
      arm();
      settle();
    },
    frame(t) {
      const gap = t - lastFrame;
      lastFrame = t;
      if (!(gap > 0 && gap < 1000)) return;
      if (state() !== 'moving') {
        // the display's interval: the median of recent frames with nothing moving
        if (gap < 100) {
          idle.push(gap);
          if (idle.length > 60) idle.shift();
          if (idle.length >= 10)
            interval = Math.min(
              34,
              Math.max(4, idle.slice().sort((a, b) => a - b)[idle.length >> 1]),
            );
        }
        return;
      }
      if (!winStart) winStart = t - gap;
      if (gap > 1.5 * interval) {
        winSlow++;
        slowFrames++;
      }
      if (t - winStart < 250) return;
      if (winSlow >= 2) {
        level = level < 0.1 ? 0 : level / 2;
        clean = 0;
      } else if (++clean >= 2) {
        level = Math.min(1, level + 0.15);
        clean = 0;
        feed();
      }
      winStart = t;
      winSlow = 0;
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
    get held() {
      return holds.size > 0;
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
        slowFrames,
        level,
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
