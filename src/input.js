// Pointer input the views share: the flick after a drag (the globe's and the noise globe's), the wheel's zoom factor
// (the flat maps' and the globe's), the arrow keys' directions (the same two), and the two 3x3 helpers the globes turn
// with. No DOM, no GPU: tests/input_test.mjs.

export const unit = (v) => {
  const r = Math.hypot(...v) || 1;
  return v.map((x) => x / r);
};
// 3x3 matrices as 9 numbers, by rows
export const mul = (A, B) =>
  [0, 1, 2].flatMap((i) =>
    [0, 1, 2].map((j) => A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]),
  );

// The arrow keys that move a view, by KeyboardEvent.key: [dx, dy] in screen directions (y down).
export const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

// One wheel event's zoom factor: deltaY in pixels (deltaMode 0), or in lines or pages.
export const wheelFactor = (e) => Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015));

// A flick: the drag's velocity (smoothed, px/s) carries on after the release and dies away (e^(-decay t)). A release
// more than 80 ms after the last move, or no faster than `start` px/s, does not fling; a fling under `stop` px/s ends.
// apply(dx, dy) moves by pixels. down() at a press, and wherever a fling must end; track(dx, dy) at each move of the
// drag; release() when it is let go; step() every frame. now: the clock (ms), for the tests.
export function flinger(
  apply,
  { decay = 4, start = 30, stop = 4, now = () => performance.now() } = {},
) {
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
      t = now();
    },
    track(dx, dy) {
      const n = now(),
        dt = Math.max(1, n - t) / 1000;
      vx = 0.8 * vx + (0.2 * dx) / dt;
      vy = 0.8 * vy + (0.2 * dy) / dt;
      t = n;
    },
    release() {
      on = now() - t <= 80 && Math.hypot(vx, vy) > start;
      last = now();
    },
    step() {
      const n = now(),
        dt = Math.min(0.05, (n - last) / 1000);
      last = n;
      if (!on) return;
      apply(vx * dt, vy * dt);
      const k = Math.exp(-decay * dt);
      vx *= k;
      vy *= k;
      if (Math.hypot(vx, vy) < stop) on = false;
    },
  };
}
