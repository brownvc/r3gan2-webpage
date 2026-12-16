// node tests/lab_run_test.mjs — lab.run's choice between preview, generate, previewBatch and generateBatch (lab.js: runWith)
import assert from 'node:assert/strict';
globalThis.navigator ??= {}; // lab.js reads it as it loads
const { runWith, fluxInFlightMaxWith } = await import('../src/lab.js');

// stubs that record their name and exactly the arguments they were given
const calls = [];
const stub =
  (name) =>
  (...a) => (calls.push([name, a]), name);
const fns = {
  preview: stub('preview'),
  generate: stub('generate'),
  previewBatch: stub('previewBatch'),
  generateBatch: stub('generateBatch'),
};
const run = runWith(fns);
const noise = new Float32Array(4);
const item = (i) => ({ inputs: () => i, keepId: 'k' + i, sink: { n: i }, rec: i });
const one = [item(0)],
  three = [item(0), item(1), item(2)];
const last = () => calls.pop();

// one tile, preview: preview(inputs, null, noise, keepId, sink), five arguments
assert.equal(run(one, { pv: true, depth: 64, noise }), 'preview');
assert.deepEqual(last(), ['preview', [one[0].inputs, null, noise, 'k0', one[0].sink]]);

// one tile, image: generate(inputs, null, noise, undefined, keepId, sink, depth), seven arguments (no ctx: the
// lab's generate takes the scheduler's)
assert.equal(run(one, { pv: false, depth: 64, noise }), 'generate');
assert.deepEqual(last(), ['generate', [one[0].inputs, null, noise, undefined, 'k0', one[0].sink, 64]]);

// several, preview: previewBatch(items, noise), the items array itself
assert.equal(run(three, { pv: true, depth: 64, noise }), 'previewBatch');
let c = last();
assert.equal(c[1].length, 2);
assert.equal(c[1][0], three);
assert.equal(c[1][1], noise);

// several, image: generateBatch(items, noise, depth)
assert.equal(run(three, { pv: false, depth: 128, noise }), 'generateBatch');
c = last();
assert.equal(c[1].length, 3);
assert.equal(c[1][0], three);
assert.equal(c[1][1], noise);
assert.equal(c[1][2], 128);

// one call each, and only the chosen one
assert.equal(calls.length, 0);

// without preview.json the lab's preview and previewBatch are null: images still run
const noPv = runWith({ ...fns, preview: null, previewBatch: null });
assert.equal(noPv(one, { pv: false, depth: 32, noise }), 'generate');
assert.equal(noPv(three, { pv: false, depth: 32, noise }), 'generateBatch');
calls.length = 0;

// lab.fluxInFlightMax: FLUX.2 decodes in flight at once, 2, or 1 on a device that is slow or short of memory
{
  const world = () => {
    const w = { ms: 0 };
    w.lab = {
      options: { decoder: 'flux2' },
      rates: { msPer: (stage) => (assert.equal(stage, 'flux2'), w.ms) },
      sched: {},
      caps: { budgetMB: null },
    };
    w.max = fluxInFlightMaxWith(w.lab);
    return w;
  };
  assert.equal(world().max(), 2);
  for (const [slow, want] of [
    [(w) => (w.ms = 181), 1],
    [(w) => (w.ms = 180), 2],
    [(w) => (w.ms = undefined), 2], // not timed yet
    [(w) => (w.lab.caps.budgetMB = 1023), 1],
    [(w) => (w.lab.caps.budgetMB = 1024), 2],
  ]) {
    const w = world();
    slow(w);
    assert.equal(w.max(), want, String(slow));
    w.lab.options.decoder = 'taef2'; // only the full decoder is held to 1
    w.lab.rates.msPer = () => assert.fail('the rate is not read for TAEF2');
    assert.equal(w.max(), 2);
  }
}

console.log('ok lab_run_test');
