// Tests for labels.js's pure part (packShelves: the atlas's layout). Run: node tests/labels_test.mjs
import assert from 'node:assert/strict';
import { packShelves } from '../src/labels.js';

// 1,000 names' cells (widths 40-260, heights 28 and 40) at 4096 across: none overlap (1 px apart), all inside W x H,
// W within maxW, and shelves filled in the order given (left to right along a shelf, shelves top to bottom)
{
  let seed = 1;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const sizes = Array.from({ length: 1000 }, () => [
    40 + Math.floor(rnd() * 221),
    rnd() < 0.5 ? 28 : 40,
  ]);
  const { W, H, at } = packShelves(sizes, 4096);
  assert.ok(W <= 4096 && W > 0 && H > 0, `size ${W} x ${H}`);
  assert.equal(at.length, sizes.length);
  const r = at.map(([x, y], i) => [x, y, x + sizes[i][0], y + sizes[i][1]]);
  for (const [x0, y0, x1, y1] of r)
    assert.ok(x0 >= 0 && y0 >= 0 && x1 <= W && y1 <= H, `inside: ${[x0, y0, x1, y1]}`);
  // overlap, with each rect grown by the 1 px gap: sorted by x0, only rects starting before this one ends can meet it
  const byX = r.map((q, i) => i).sort((i, j) => r[i][0] - r[j][0]);
  for (let a = 0; a < byX.length; a++)
    for (let b = a + 1; b < byX.length && r[byX[b]][0] < r[byX[a]][2] + 1; b++) {
      const p = r[byX[a]],
        q = r[byX[b]];
      assert.ok(
        !(p[1] < q[3] + 1 && q[1] < p[3] + 1),
        `${byX[a]} and ${byX[b]} closer than 1 px: ${p} ${q}`,
      );
    }
  for (let i = 1; i < at.length; i++) {
    const [x, y] = at[i],
      [px, py] = at[i - 1];
    assert.ok(y > py || (y === py && x > px), `order: ${i} at ${at[i]} after ${at[i - 1]}`);
  }
  assert.ok(new Set(at.map(([, y]) => y)).size > 1, 'more than one shelf');
}
// none at all: an empty layout
assert.deepEqual(packShelves([], 4096), { W: 0, H: 0, at: [] });

console.log('labels.js: all checks passed');
