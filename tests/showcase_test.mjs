// Tests for showcase.js (the map's idle showcase: its speed and zoom curves, its phases). Run: node tests/showcase_test.mjs
// Stand-ins for the page: a flat view, elements that only keep what is written to them, no globe, no noise globe.
import assert from 'node:assert/strict';
import { createShowcase, transitSpeed, transitZoom } from '../src/showcase.js';

const near = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

// The speed along the path: from rest, at most a little over 1, falling steadily to rest over the slow-down.
{
  near(transitSpeed(0, 1), 0);
  near(transitSpeed(1, 1), 0);
  for (let q = 0; q <= 1; q += 0.01) {
    const v = transitSpeed(q, 1);
    assert.ok(v >= 0 && v <= 0.92 + 0.14 + 1e-9, `speed ${v} at ${q}`);
  }
  for (let q = 0.53; q <= 1; q += 0.01)
    assert.ok(transitSpeed(q, 1) < transitSpeed(q - 0.01, 1), `slowing at ${q}`);
}
// The zoom: from where it was, out to the cruise size by a quarter, held to 0.6, then in to the close-up.
{
  near(transitZoom(0, 84, 14, 147), 84);
  near(transitZoom(0.25, 84, 14, 147), 14);
  near(transitZoom(0.5, 84, 14, 147), 14);
  near(transitZoom(1, 84, 14, 147), 147, 1e-6);
  for (let q = 0.01; q < 0.25; q += 0.01)
    assert.ok(transitZoom(q, 84, 14, 147) < transitZoom(q - 0.01, 84, 14, 147), `out at ${q}`);
  for (let q = 0.61; q <= 1; q += 0.01)
    assert.ok(transitZoom(q, 84, 14, 147) > transitZoom(q - 0.01, 84, 14, 147), `in at ${q}`);
}
// The phases on a flat map: transit (to its target, at the close-up size), inspect (4.8 s), transit again.
{
  const els = {},
    $ = (id) =>
      (els[id] ||= {
        attrs: {},
        hidden: true,
        setAttribute(k, v) {
          this.attrs[k] = v;
        },
      }),
    view = { x: 240, y: 240, s: 84 },
    held = { on: false },
    calls = [];
  const sc = createShowcase({
    $,
    view,
    S100: 84,
    MAX_S: 640,
    globeOn: () => false,
    gv: () => null,
    noiseGlobe: () => null,
    dpr: () => 1,
    minS: () => 1,
    cssW: () => 1280,
    cssH: () => 720,
    tileIn: () => true,
    classMix: () => ({}),
    squareSide: () => 480,
    canStart: () => true,
    frozen: () => held.on,
    clearModes: () => calls.push('clearModes'),
    halt: () => calls.push('halt'),
    wake: () => calls.push('wake'),
  });
  assert.equal(sc.phase, 'cruise'); // before the first start
  sc.step(0, 0.016); // off: nothing
  assert.deepEqual([view.x, view.y, view.s], [240, 240, 84]);
  sc.start();
  assert.deepEqual(calls, ['clearModes', 'halt', 'wake']);
  assert.ok(sc.on && sc.moving && sc.phase === 'transit');
  assert.ok(sc.phaseDur >= 6.5 && sc.phaseDur <= 9.5, `transit of ${sc.phaseDur} s`);
  assert.equal(els.showcase.attrs['aria-pressed'], 'true');
  assert.equal(els.showcasepill.hidden, false);
  const [tx, ty] = sc.pts.slice(6),
    dur = sc.phaseDur,
    pattern = sc.pattern;
  let t = 0,
    minS = view.s;
  held.on = true; // P: the showcase waits
  sc.step(0, 0.016);
  assert.equal(sc.phaseT, 0);
  held.on = false;
  while (sc.phase === 'transit' && t < 20) {
    sc.step(0, 0.016);
    t += 0.016;
    minS = Math.min(minS, view.s);
  }
  near(t, dur, 0.02);
  assert.equal(sc.phase, 'inspect');
  near(view.x, tx, 1e-6);
  near(view.y, ty, 1e-6);
  near(minS, 14); // the wide cruise: 14 device px per tile
  near(view.s, 147, 1e-6); // the close-up: 175%
  assert.equal(sc.phaseDur, 4.8);
  sc.step(0, 0.016);
  assert.equal(sc.moving, false); // at rest for the close-up's first 0.9 s
  for (t = 0.016; sc.phase === 'inspect' && t < 20; t += 0.016) sc.step(0, 0.016);
  near(t, 4.8, 0.02);
  assert.equal(sc.phase, 'transit');
  assert.notEqual(sc.pattern, pattern); // never the same shape twice running
  assert.ok(Math.hypot(view.x - tx, view.y - ty) > 0.5, 'the close-up drifts');
  sc.stop();
  assert.ok(!sc.on && !sc.moving);
  assert.equal(els.showcase.attrs['aria-pressed'], 'false');
  assert.equal(els.showcasepill.hidden, true);
  assert.equal(calls.at(-1), 'halt');
}
console.log('showcase_test: ok');
