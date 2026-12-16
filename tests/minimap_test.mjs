// Tests for minimap.js (the flat maps' minimap). Its pure parts by hand; and the whole of it, on stand-ins for the
// canvas and the GPU, against what map.html's own copy wrote for the same session before it moved
// (tests/minimap_fixture.json, captured from that code at 5203ff7): every uniform buffer, every class-colour texture,
// every pyramid request, and where each click and drag sent the view.
// Run: node tests/minimap_test.mjs    (--write: write the fixture again from the code as it is, after a meant change)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { createMinimap, frameOf, classRGB, dragBox, dragGoal } from '../src/minimap.js';

const near = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

// ---- the pure parts ----
// The frame: All classes, the square and a margin, 96 cells; Endless, six regions or five views, 50 cells
assert.deepEqual(frameOf(96, 16, { x: 1, y: 2, s: 20 }, 800, 600), [48, 48, 96 * 1.04, 96]);
assert.deepEqual(frameOf(null, 16, { x: 1, y: 2, s: 20 }, 800, 600), [1, 2, 200, 50]); // 5 * 800 / 20
assert.deepEqual(frameOf(null, 16, { x: 1, y: 2, s: 100 }, 800, 600), [1, 2, 96, 50]); // 6 * 16
assert.deepEqual(frameOf(0, 16, { x: 1, y: 2, s: 20 }, 800, 600), [0, 0, 0, 96]); // a square of no regions is still one
// A class's colour: hsl(c * 137.508, 30%, 24%), the same array each time
{
  const v = classRGB(0); // hue 0: red most
  near(v[0], 255 * (0.24 + 0.072));
  near(v[1], 255 * (0.24 - 0.072));
  near(v[2], 255 * (0.24 - 0.072));
  assert.equal(classRGB(0), v);
  for (let c = 0; c < 1000; c++)
    for (const x of classRGB(c)) assert.ok(x >= 255 * 0.168 - 1e-9 && x <= 255 * 0.312 + 1e-9);
}
// A drag's rectangle: none within 4 px of the press; then the map area's shape (A = 4 / 3), from the press's corner
// towards the pointer, as wide as the pointer is far (across, or down times A); once a drag, always one
{
  const D = { u0: 0.5, v0: 0.5, r: null };
  assert.equal(dragBox(D, 0.51, 0.5, 200, 4 / 3), null); // 2 px
  assert.deepEqual(dragBox(D, 0.7, 0.55, 200, 4 / 3), [0.5, 0.5, 0.7 - 0.5, (0.7 - 0.5) / (4 / 3)]);
  const up = dragBox(D, 0.45, 0.2, 200, 4 / 3); // up and left: down counts, 0.3 * 4 / 3 across
  near(up[2], 0.4);
  near(up[3], 0.3);
  near(up[0], 0.1);
  near(up[1], 0.2);
  D.r = up;
  assert.deepEqual(dragBox(D, 0.5, 0.5, 200, 4 / 3), [0.5, 0.5, 1e-3, 1e-3 / (4 / 3)]); // back at the press: tiny, not null
}
// Released: a click goes to that point at this zoom; a drag's rectangle becomes the view by a glide whose still point
// takes this view there; a rectangle of this view's own size is a jump too; the zoom stays within its limits
{
  const view = { x: 10, y: 20, s: 20 },
    f = [48, 48, 100, 96];
  assert.deepEqual(dragGoal({ f, u0: 0.25, v0: 0.75, r: null }, view, 800, 600, 0.5, 640), {
    x: 23,
    y: 73,
    zg: null,
  });
  const g = dragGoal({ f, u0: 0, v0: 0, r: [0.2, 0.3, 0.1, 0.075] }, view, 800, 600, 0.5, 640);
  near(g.x, 48 + (0.25 - 0.5) * 100);
  near(g.y, 48 + (0.3375 - 0.5) * 100);
  near(g.zg.s, 80); // 800 px over 10 tiles
  // the point (mx, my) is over the same tile before and after: view + (m - c) / s
  near(view.x + (g.zg.mx - 400) / view.s, g.x + (g.zg.mx - 400) / g.zg.s);
  near(view.y + (g.zg.my - 300) / view.s, g.y + (g.zg.my - 300) / g.zg.s);
  assert.equal(
    dragGoal({ f, u0: 0, v0: 0, r: [0.1, 0.1, 0.4, 0.3] }, view, 800, 600, 0.5, 640).zg,
    null,
  ); // 40 tiles across: this zoom
  assert.equal(
    dragGoal({ f, u0: 0, v0: 0, r: [0, 0, 1e-3, 1e-3] }, view, 800, 600, 0.5, 640).zg.s,
    640,
  );
}

// ---- the whole of it, on stand-ins: a session, and everything it wrote ----
const sha = (b) => createHash('sha256').update(b).digest('hex').slice(0, 16);
function session(create) {
  const log = [],
    put = (...a) => log.push(a);
  globalThis.devicePixelRatio = 2;
  globalThis.GPUTextureUsage = { TEXTURE_BINDING: 4, COPY_DST: 2 };
  globalThis.GPUBufferUsage = { UNIFORM: 64, COPY_DST: 8 };
  const on = {},
    canvas = {
      hidden: false,
      clientWidth: 200,
      width: 0,
      height: 0,
      getContext: () => ({ configure() {}, getCurrentTexture: () => ({ createView: () => 0 }) }),
      addEventListener: (t, f) => (on[t] = f),
      setPointerCapture() {},
      getBoundingClientRect: () => ({ left: 10, top: 20, width: 200, height: 200 }),
    };
  const pass = { setPipeline() {}, setBindGroup() {}, draw: (...a) => put('draw', ...a), end() {} };
  const dev = {
    createTexture: () => ({ createView: () => 0 }),
    createShaderModule: () => 0,
    createRenderPipeline: () => ({ getBindGroupLayout: () => 0 }),
    createBuffer: () => 0,
    createBindGroup: () => 0,
    createCommandEncoder: () => ({ beginRenderPass: () => pass, finish: () => 0 }),
    queue: {
      writeBuffer: (b, o, U) => put('uniforms', [...U]),
      writeTexture: (t, data, l, size) => put('colours', size, l.bytesPerRow, sha(data)),
      submit: () => put('submit'),
    },
  };
  const pages = { reset: (...a) => put('pages', ...a), draw: () => put('pages drawn') };
  // the page's state: All classes on a square of 6 regions of 16 tiles, an 800 x 600 map area
  const S = { side: 96, LC: 16, cssW: 800, cssH: 600, epoch: 3, lost: false, slices: 0 },
    view = { x: 40, y: 50, s: 20 };
  const mm = create({
    canvas,
    dev,
    format: 'bgra8unorm',
    pages,
    view,
    MAX_S: 640,
    squareSide: () => S.side,
    region: () => S.LC,
    cssW: () => S.cssW,
    cssH: () => S.cssH,
    minS: () => 0.5,
    lost: () => S.lost,
    epoch: () => S.epoch,
    // the frame's share: all the time there is, or (slices: n) gone at every nth asking
    bgUntil: () => (S.slices && ++S.asked % S.slices === 0 ? 0 : Infinity),
    tileIn: (i, j) =>
      S.side === null || (i >= 0 && j >= 0 && i < S.side && j < S.side && (i + j) % 11 > 0),
    classWeights: (i, j) => ({
      cs: [(((i * 7 + j * 13) % 1000) + 1000) % 1000, (((i >> 3) * 31 + (j >> 3)) & 511) + 100],
      ws: [0.7, 0.3],
    }),
    drawPyr: (F, ...a) => put('pyramid', F === pages, ...a),
    glide: (zg) => put('glide', zg, view.x, view.y),
  });
  S.asked = 0;
  const built = (what) => {
    let n = 0;
    do {
      mm.draw();
      n++;
    } while (mm.building && n < 5000);
    put(what, n, mm.building, canvas.width, canvas.height);
  };
  const ev = (t, x, y, button = 0) =>
    on[t]({ clientX: 10 + x, clientY: 20 + y, button, pointerId: 1 });
  assert.equal(mm.building, false);
  S.slices = 7;
  built('all classes, in slices');
  mm.draw(); // built: only drawn
  S.slices = 0;
  ev('pointerdown', 50, 60);
  ev('pointermove', 52, 61); // 2 px: still a click
  ev('pointerup', 52, 61);
  put('after a click', view.x, view.y, view.s);
  ev('pointerdown', 50, 60, 2); // not the main button: nothing
  ev('pointerup', 50, 60);
  ev('pointermove', 90, 90); // no press: nothing
  ev('pointerdown', 20, 30);
  ev('pointermove', 120, 90);
  ev('pointermove', 100, 140);
  ev('pointerup', 100, 140);
  put('after a drag', view.x, view.y, view.s);
  ev('pointerdown', 150, 150);
  ev('pointermove', 100, 100);
  ev('pointercancel', 0, 0);
  ev('pointerup', 100, 100); // cancelled: nothing
  put('after a cancel', view.x, view.y, view.s);
  // Endless: the lattice follows the view; a pan keeps the cells it has, a zoom past an octave starts again
  S.side = null;
  view.x = 1000.3;
  view.y = -2000.7;
  S.slices = 5;
  built('endless');
  view.x += 9;
  view.y -= 30;
  built('endless, panned');
  view.x += 40;
  mm.draw();
  view.x += 40; // moved again while building: what is built so far is kept
  built('endless, panned twice while building');
  view.s = 4;
  built('endless, zoomed out');
  S.slices = 0;
  S.epoch++;
  built('endless, new settings');
  S.cssW = 300;
  S.cssH = 900;
  canvas.clientWidth = 120;
  built('endless, a tall window and a smaller minimap');
  ev('pointerdown', 100, 100);
  ev('pointermove', 180, 110);
  ev('pointerup', 180, 110);
  put('after a drag, tall', view.x, view.y, view.s);
  const n = log.length;
  canvas.hidden = true;
  mm.draw();
  canvas.hidden = false;
  S.lost = true;
  mm.draw();
  S.lost = false;
  canvas.clientWidth = 0;
  mm.draw();
  assert.equal(log.length, n, 'hidden, lost or of no size: nothing drawn');
  return log;
}

// The fixture holds the session's marks, texture writes and glides in full, and the rest (every draw's uniforms, pyramid
// request and calls, 349 draws) as one hash
const all = JSON.parse(JSON.stringify(session(createMinimap))), // as a file holds it
  BULK = ['uniforms', 'pages', 'pyramid', 'pages drawn', 'draw', 'submit'],
  bulk = all.filter((e) => BULK.includes(e[0]));
const got = {
  marks: all.filter((e) => !BULK.includes(e[0])),
  draws: bulk.filter((e) => e[0] === 'submit').length,
  bulk: sha(JSON.stringify(bulk)),
};
const file = new URL('./minimap_fixture.json', import.meta.url);
if (process.argv.includes('--write')) {
  fs.writeFileSync(file, JSON.stringify(got, null, 1) + '\n');
  console.log(`wrote ${file.pathname}: ${got.marks.length} marks, ${got.draws} draws`);
  process.exit(0);
}
const want = JSON.parse(fs.readFileSync(file, 'utf8'));
assert.deepEqual(got, want);
const count = (k) => got.marks.filter((e) => e[0] === k).length;
assert.ok(count('colours') >= 7 && count('glide') === 3 && got.draws > 300, 'the session ran');
// each draw: the uniforms, the pyramid's pages asked for, then the colours, the pages and the outlines in one pass
assert.deepEqual(
  bulk.slice(0, 7).map((e) => e[0]),
  ['uniforms', 'pages', 'pyramid', 'draw', 'pages drawn', 'draw', 'submit'],
);
// the view's box: 40 x 30 tiles about (40, 50), the square's centre (48, 48) at the middle, 400 / 99.84 px a tile
{
  const k = 400 / 99.84,
    box = [200 + (20 - 48) * k, 200 + (35 - 48) * k, 200 + (60 - 48) * k, 200 + (65 - 48) * k];
  bulk[0][1].slice(4, 8).forEach((v, i) => near(v, box[i], 1e-4));
}
assert.deepEqual(bulk[0][1].slice(8, 13), [0, 0, 0, 0, 2]); // no drag; 2 device px a CSS px

console.log('minimap_test: ok');
