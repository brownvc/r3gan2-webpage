// Tests for input.js (the flick and the wheel shared by the views). Run: node tests/input_test.mjs
import assert from 'node:assert/strict';
import { flinger, wheelFactor, unit, mul, ARROWS } from '../src/input.js';

const near = (a, b, what) => assert.ok(Math.abs(a - b) < 1e-9, `${what}: ${a} vs ${b}`);
// A flinger on a clock the test moves (ms), recording what it applies.
function rig(opt) {
  const c = { t: 1000, moves: [] };
  c.f = flinger((dx, dy) => c.moves.push([dx, dy]), { ...opt, now: () => c.t });
  c.drag = (dx, dy, ms) => {
    c.t += ms;
    c.f.track(dx, dy);
  };
  c.frame = (ms) => {
    c.t += ms;
    c.moves.length = 0;
    c.f.step();
    return c.moves[0];
  };
  return c;
}

// Smoothing: v = 0.8 v + 0.2 d / dt, from zero at down(); the first frame after the release moves by v dt.
{
  const c = rig();
  c.f.down();
  c.drag(10, -5, 10); // 1000, -500 px/s: v = 200, -100
  c.drag(20, 0, 10); // 2000, 0 px/s: v = 560, -80
  c.f.release();
  assert.equal(c.f.on, true);
  const m = c.frame(10);
  near(m[0], 560 * 0.01, 'vx');
  near(m[1], -80 * 0.01, 'vy');
  // then it has decayed by exp(-decay dt), decay 4 by default
  const m2 = c.frame(20);
  near(m2[0], 560 * Math.exp(-4 * 0.01) * 0.02, 'decayed vx');
  near(m2[1], -80 * Math.exp(-4 * 0.01) * 0.02, 'decayed vy');
}

// A move in the same millisecond counts as 1 ms; a frame longer than 50 ms counts as 50 ms.
{
  const c = rig();
  c.f.down();
  c.drag(1, 0, 0); // 1000 px/s: v = 200
  c.f.release();
  near(c.frame(400)[0], 200 * 0.05, 'long frame');
}

// No fling: the last move more than 80 ms before the release (80 ms itself still flings).
{
  const c = rig();
  c.f.down();
  c.drag(50, 0, 10);
  c.t += 81;
  c.f.release();
  assert.equal(c.f.on, false);
  assert.equal(c.frame(16), undefined);
  const d = rig();
  d.f.down();
  d.drag(50, 0, 10);
  d.t += 80;
  d.f.release();
  assert.equal(d.f.on, true);
}

// No fling: a speed not above `start` (30 by default; the noise globe's 50).
{
  const slow = (opt, px) => {
    const c = rig(opt);
    c.f.down();
    c.drag(px, 0, 10); // v = 20 px
    c.f.release();
    return c.f.on;
  };
  assert.equal(slow(undefined, 1.4), false); // 28 px/s
  assert.equal(slow(undefined, 1.6), true); // 32
  assert.equal(slow({ start: 50 }, 2.4), false); // 48
  assert.equal(slow({ start: 50 }, 2.6), true); // 52
  assert.equal(slow({ start: 0 }, 0.001), true);
  assert.equal(slow({ start: 0 }, 0), false);
}

// It stops once under `stop`, after that frame's move; the decay and stop are the caller's.
{
  const c = rig({ decay: 6, start: 50, stop: 10 });
  c.f.down();
  c.drag(3, 0, 10); // v = 60
  c.f.release();
  let v = 60,
    n = 0;
  while (c.f.on) {
    near(c.frame(50)[0], v * 0.05, 'frame ' + n);
    v *= Math.exp(-6 * 0.05);
    n++;
    assert.equal(c.f.on, v >= 10);
  }
  assert.equal(n, 6); // 60 e^(-0.3 n) < 10 first at n = 6
  assert.equal(c.frame(50), undefined);
}

// down() ends a fling and forgets the velocity.
{
  const c = rig();
  c.f.down();
  c.drag(50, 50, 10);
  c.f.release();
  c.f.down();
  assert.equal(c.f.on, false);
  c.f.release();
  assert.equal(c.f.on, false);
}

// The wheel: pixels (deltaMode 0) and lines (deltaMode 1); away from the user zooms in.
near(wheelFactor({ deltaY: 100, deltaMode: 0 }), Math.exp(-0.15), 'wheel px');
near(wheelFactor({ deltaY: -3, deltaMode: 1 }), Math.exp(0.15), 'wheel lines');
assert.equal(wheelFactor({ deltaY: 0, deltaMode: 0 }), 1);

// unit and mul (3x3, rows)
assert.deepEqual(unit([3, 0, 4]), [0.6, 0, 0.8]);
assert.deepEqual(unit([0, 0, 0]), [0, 0, 0]);
assert.deepEqual(mul([1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 0, 0, 0, 1, 0, 0, 0, 1]), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
assert.deepEqual(mul([0, 1, 0, 0, 0, 1, 1, 0, 0], [1, 2, 3, 4, 5, 6, 7, 8, 9]), [4, 5, 6, 7, 8, 9, 1, 2, 3]);

assert.deepEqual(ARROWS, { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] });
assert.equal(ARROWS.Enter, undefined);

console.log('input_test: ok');
