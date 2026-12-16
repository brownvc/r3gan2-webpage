// Tests for labels.js's buildDyn (All classes' names: where each shows and over which zooms), against what map.html's
// own copy gave for the same worlds before it moved (tests/dynlabels_fixture.json, captured from that code at dfe4609).
// Run: node tests/dynlabels_test.mjs    (--write: write the fixture again from the code as it is, after a meant change)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { buildDyn } from '../src/labels.js';

// Node has no canvas: a stand-in that measures by the text's length and keeps the font it was given
const canvases = [];
globalThis.OffscreenCanvas = class {
  getContext() {
    const c = {
      font: '',
      letterSpacing: '',
      measureText: (t) => ({ width: 9.25 * t.length + 0.5 }),
    };
    canvases.push(c);
    return c;
  }
};

// A world of K classes on a square of AG x AG regions, LC tiles each: blocks of regions with wavy borders, some empty;
// a tree of five groups under the root, sub-groups under those, one group (the fifth) with a single sub-group holding
// all its classes, some classes straight under a group and one under the root; and a last class no region shows.
function world(AG, LC, K) {
  const side = AG * LC,
    nodes = ['entity'],
    names = [],
    paths = [];
  const id = (name) => nodes.push(name) - 1;
  const tops = Array.from({ length: 5 }, (_, t) => id('group ' + 'ab'.repeat(1 + ((t * 7) % 5)))),
    mids = new Map();
  for (let c = 0; c <= K; c++) {
    names.push(`class ${c}` + 'z'.repeat(c % 9));
    const t = Math.min(4, Math.floor((c * 5) / K)),
      m = t === 4 ? 0 : Math.floor((c * 20) / K) % 4,
      key = t * 4 + m;
    if (!mids.has(key)) mids.set(key, id(`sub ${key} ` + 'c'.repeat((key * 5) % 7)));
    const leaf = id(names[c]);
    paths.push(
      c === 0
        ? [0, leaf]
        : c % 7 === 3 && t !== 4
          ? [0, tops[t], leaf]
          : [0, tops[t], mids.get(key), leaf],
    );
  }
  const nb = Math.ceil(Math.sqrt(K)),
    lim = (v) => Math.min(side - 1e-9, Math.max(0, v));
  const classAt = (x, y) => {
    const u = lim(x + 0.35 * LC * Math.sin(y * 0.37)),
      v = lim(y + 0.35 * LC * Math.sin(x * 0.23));
    const c = Math.floor((u * nb) / side) + nb * Math.floor((v * nb) / side);
    return c < K ? c : -1;
  };
  return {
    side,
    region: LC,
    paths,
    nodes,
    names,
    classAt,
    classWidth: (c) => 16 + 6.75 * names[c].length,
  };
}
const run = (w, slice) => {
  const job = buildDyn({ ...w, slice });
  let r,
    steps = 0;
  while (!(r = job.next()).done) steps++;
  return { dyn: r.value, steps };
};
// A result as plain data: every field of every name (its outline as a count and a sum), and the chains by node
const plain = ({ labs, chains }) => ({
  labs: labs.map((l) => [
    l.v,
    l.c,
    l.name,
    l.leaf,
    l.w,
    l.h,
    l.n,
    l.x,
    l.y,
    l.box,
    l.a0,
    l.a,
    l.b === Infinity ? 'inf' : l.b,
    l.e.length,
    l.e.reduce((s, v) => s + v, 0),
  ]),
  chains: chains.map((ch) => ch.map((l) => l.v)),
});
const sha = (o) => createHash('sha256').update(JSON.stringify(o)).digest('hex');

const small = world(6, 8, 8), // a raster pixel per tile
  big = world(40, 16, 190); // 640 tiles across: a pixel per 2 x 2 tiles
const A = run(small, () => false),
  B = run(big, () => false);
const got = { small: plain(A.dyn), big: sha(plain(B.dyn)), bigNames: B.dyn.labs.length };
const file = new URL('./dynlabels_fixture.json', import.meta.url);
if (process.argv.includes('--write')) {
  fs.writeFileSync(file, JSON.stringify(got) + '\n');
  console.log(`wrote ${file.pathname}: ${got.small.labs.length} and ${got.bigNames} names`);
  process.exit(0);
}
const want = JSON.parse(fs.readFileSync(file, 'utf8'));
assert.deepEqual(got.small, want.small);
assert.equal(got.bigNames, want.bigNames);
assert.equal(got.big, want.big);
assert.ok(got.small.labs.length > 5 && got.bigNames > 100, 'the worlds have names');
assert.equal(A.steps, 0); // never told to stop: one step

// The groups are measured in labels.js's 'halo' font (the one their atlas draws them in), the canvas made once a build
assert.equal(canvases.length, 2);
for (const c of canvases) {
  assert.equal(c.font, '600 17px freight-sans-pro, system-ui, sans-serif');
  assert.equal(c.letterSpacing, '1.5px');
}
{
  const g = A.dyn.labs.find((l) => !l.leaf);
  assert.equal(g.w, 9.25 * g.name.length + 0.5 + 8); // its measured width and the halo's padding
  assert.equal(g.h, 22);
}

// Built in slices, however often it stops: the same names
{
  const C = run(small, () => true);
  assert.ok(C.steps > 50, `stopped ${C.steps} times`);
  assert.deepEqual(plain(C.dyn), got.small);
  let n = 0;
  assert.equal(sha(plain(run(big, () => n++ % 3 === 0).dyn)), got.big);
}

// What shows depends only on the zoom: every name has a range a < b from its fit on, and no two names' boxes (6 px
// apart across, 4 px down) overlap at any zoom at which both show
for (const { labs } of [A.dyn, B.dyn]) {
  for (const l of labs) assert.ok(l.a >= l.a0 && l.a < l.b, `${l.name}: ${l.a0} ${l.a} ${l.b}`);
  for (let i = 0; i < labs.length; i++)
    for (let j = 0; j < i; j++) {
      const l = labs[i],
        m = labs[j],
        dx = Math.abs(l.x - m.x),
        dy = Math.abs(l.y - m.y);
      const z = Math.min(
        dx ? ((l.w + m.w) / 2 + 6) / dx : Infinity,
        dy ? ((l.h + m.h) / 2 + 4) / dy : Infinity,
      ); // they overlap below zoom z
      assert.ok(Math.max(l.a, m.a) >= Math.min(l.b, m.b, z), `${l.name} and ${m.name} overlap`);
    }
}
// Classes never end; a group ends at least an octave after its fit; the group with one sub-group of all its classes
// goes by the sub-group's name; the class no region shows has no name
for (const { labs, chains } of [A.dyn, B.dyn]) {
  for (const l of labs) assert.ok(l.leaf ? l.b === Infinity : l.b >= 2 * l.a0, l.name);
  assert.ok(
    !labs.some((l) => l.name === 'group ' + 'ab'.repeat(4)),
    'the fifth group is not named',
  );
  for (const ch of chains)
    assert.ok(ch.length && ch[ch.length - 1].leaf, 'a chain ends at its class');
}
assert.ok(!A.dyn.labs.some((l) => l.name === small.names[8]));
assert.equal(A.dyn.chains.length, 8);

console.log('labels.js buildDyn: all checks passed');
