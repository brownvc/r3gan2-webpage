// GPU times for the map's readout. A submit's passes are stamped with GPU timestamps (lab.js: a fence), and each
// stage row of the readout (Generated, Conv, TAEF2, FLUX.2) shows items per second of that stage's own GPU time. No
// GPU or DOM is touched at import, so the logic runs under Node (tests/timing_test.mjs).
// Exports: stampsToMs (a fence's timestamps -> ms per pass) and createRates (per-stage rates; lab.js: lab.rates).

// Timestamps of a resolved query set -> each pass's milliseconds. Pair i is ns[2i] (begin), ns[2i + 1] (end), in
// nanoseconds. used[i]: the pair was written by this submit (a reused query set still holds the last one's values). A
// stamp never written reads 0, and that is not a time; a pass shorter than the timer's tick is 0 ms.
export function stampsToMs(ns, used) {
  return used.map((u, i) => {
    const a = ns[2 * i],
      b = ns[2 * i + 1];
    return u && a !== 0n && b !== 0n && b >= a ? Number(b - a) / 1e6 : undefined;
  });
}

// Stage rates over windows of GPU time:
//   add(stage, ms, items = 1, passes = 1)   a result: its GPU time, what it made, the timed passes it took
//   rate(stage) -> items per second of GPU time, msPer(stage) -> ms an item; null until a window has closed
//   reset()                                 a new setup: every rate is null again
//   onRate(stage, ms, items, passes)        (an option) called with every add's arguments, before it is counted
// A stage's window closes once it is windowMs old and holds enough passes to mean something; until then it keeps
// growing, and at maxMs it starts again empty. The rate shown is the last closed window's, so it stays when the work
// stops. Enough passes: the timer ticks in steps of tickMs (0.1 ms in Chrome), so a sum of n times is off by about
// 0.4 tickMs sqrt(n); asking for 4 tickMs sqrt(n) keeps that under a tenth. A 0.05 ms pass needs 64 passes, a 0.02 ms
// one 400.
export function createRates({
  now = () => performance.now(),
  windowMs = 1000,
  maxMs = 10000,
  tickMs = 0.1,
  minPasses = 8,
  onRate = null,
} = {}) {
  const stages = new Map(); // stage -> { t0, ms, items, passes, rate, msPer }
  const of = (stage) => {
    let s = stages.get(stage);
    if (!s) stages.set(stage, (s = { t0: 0, ms: 0, items: 0, passes: 0, rate: null, msPer: null }));
    return s;
  };
  const empty = (s) => {
    s.ms = s.items = s.passes = 0;
  };
  function close(s) {
    if (
      !s.items ||
      now() - s.t0 < windowMs ||
      s.passes < minPasses ||
      s.ms < 4 * tickMs * Math.sqrt(s.passes)
    )
      return;
    s.rate = s.items / (s.ms / 1000);
    s.msPer = s.ms / s.items;
    empty(s);
  }
  return {
    add(stage, ms, items = 1, passes = 1) {
      if (onRate) onRate(stage, ms, items, passes);
      if (!(ms >= 0)) return; // not measured (no GPU timestamps here)
      const s = of(stage);
      close(s);
      if (s.passes && now() - s.t0 > maxMs) empty(s);
      if (!s.passes) s.t0 = now();
      s.ms += ms;
      s.items += items;
      s.passes += passes;
      close(s);
    },
    rate(stage) {
      const s = of(stage);
      close(s);
      return s.rate;
    },
    msPer(stage) {
      const s = of(stage);
      close(s);
      return s.msPer;
    },
    reset() {
      stages.clear();
    },
  };
}
