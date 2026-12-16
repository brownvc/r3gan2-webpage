// Tests for labels.js's pure part (packShelves: the atlas's layout). Run: node tests/labels_test.mjs
import assert from 'node:assert/strict';
import { packShelves, p90, nameTree } from '../src/labels.js';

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

// p90: the n-weighted 90th percentile of a key; the list is left as it was
{
  const ks = [
    { n: 1, a: 5 },
    { n: 8, a: 1 },
    { n: 1, a: 3 },
  ];
  assert.equal(p90(ks, 'a'), 3); // 8 of 10 by a = 1, 9 of 10 by a = 3
  assert.equal(ks[0].a, 5);
  assert.equal(p90([{ n: 9, a: 1 }, { n: 1, a: 7 }], 'a'), 1);
  assert.equal(p90([{ n: 1, a: 2 }, { n: 1, a: 4 }], 'a'), 4);
  assert.equal(p90([{ n: 3, a0: 6 }], 'a0'), 6);
  assert.equal(p90([], 'a'), Infinity);
  assert.equal(p90(new Set([{ n: 1, a: 2 }]), 'a'), 2); // any iterable
}
// nameTree: the class tree's maps from each kept class's path (root first, its own node last), walked in keep's order
{
  // 0 { 1 { 3: class 0, 4: class 1 }, 2 { 5: class 2 } }, 6: class 3 (a class at the root)
  const paths = [[0, 1, 3], [0, 1, 4], [0, 2, 5], [6]];
  const all = nameTree(paths, [0, 1, 2, 3]);
  assert.deepEqual([...all.leafOf], [[3, 0], [4, 1], [5, 2], [6, 3]]);
  assert.deepEqual([...all.kids].map(([v, s]) => [v, [...s]]), [[0, [1, 2]], [1, [3, 4]], [2, [5]]]);
  assert.deepEqual([...all.members], [[0, [0, 1, 2]], [1, [0, 1]], [2, [2]]]);
  assert.deepEqual([...all.depth], [[0, 0], [1, 1], [3, 2], [4, 2], [2, 1], [5, 2], [6, 0]]);
  assert.equal(all.kids.has(3), false); // a class's own node has no kids
  // only the classes kept, in the order given (the maps' orders follow it)
  const some = nameTree(paths, new Set([2, 0]));
  assert.deepEqual([...some.leafOf], [[5, 2], [3, 0]]);
  assert.deepEqual([...some.kids].map(([v, s]) => [v, [...s]]), [[0, [2, 1]], [2, [5]], [1, [3]]]);
  assert.deepEqual([...some.members], [[0, [2, 0]], [2, [2]], [1, [0]]]);
  const none = nameTree(paths, []);
  assert.equal(none.kids.size + none.leafOf.size + none.depth.size + none.members.size, 0);
}

console.log('labels.js: all checks passed');
