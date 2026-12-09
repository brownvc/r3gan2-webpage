// Tests for lab.js's downloads on a bad network (cachedChunks, cachedBytes, fileExists, fullDecoderAt), with a fake
// fetch and a fake Cache Storage. No GPU. Run: node tests/net_test.mjs
import assert from 'node:assert/strict';

globalThis.location = { href: 'http://page.test/' };
// Cache Storage: put() reads the response's body to its end, and keeps nothing if the body fails
const kept = new Map();
const cache = {
  keys: async () => [...kept.keys()].map((url) => ({ url })),
  match: async (k) => (kept.has(k.url || k) ? new Response(kept.get(k.url || k)) : undefined),
  delete: async (k) => kept.delete(k.url || k),
  put: async (k, res) => {
    kept.set(k, new Uint8Array(await res.arrayBuffer()));
  },
};
globalThis.caches = { open: async () => cache };
// The network: each test sets how a HEAD and a GET are answered. (signal) -> Response, or throws.
let onHead, onGet;
globalThis.fetch = async (url, { method = 'GET', signal } = {}) =>
  method === 'HEAD' ? onHead(String(url), signal) : onGet(String(url), signal);
const aborted = () => new DOMException('The operation was aborted.', 'AbortError');
const bytes = (n, v = 7) => new Uint8Array(n).fill(v);
// a body of chunks, then (hang) silence until the request is aborted
const body = (chunks, signal, hang = false) =>
  new ReadableStream({
    start(c) {
      for (const x of chunks) c.enqueue(x);
      if (!hang) c.close();
      else signal.addEventListener('abort', () => c.error(aborted()));
    },
  });
const headOK = (n) => async () =>
  new Response(null, { headers: { etag: '"a"', 'content-length': String(n) } });
const reply = (stream, n) => new Response(stream, { headers: { 'content-length': String(n) } });
const fails = async (p) => {
  try {
    await p;
  } catch (e) {
    return e.message;
  }
  return 'no error';
};
const tick = (ms) => new Promise((r) => setTimeout(r, ms));
const alive = setInterval(() => {}, 1000); // Node does not wait for AbortSignal.timeout's timer on its own

const L = await import('../src/lab.js');
L.NET.idle = 60;
L.NET.head = 60;
const stored = () => kept.size;

// a whole download: every byte, and one copy stored
onHead = headOK(300);
onGet = async (u, s) => reply(body([bytes(100), bytes(200)], s), 300);
assert.equal((await L.cachedBytes('w.bin')).byteLength, 300);
assert.equal(stored(), 1);
// then from storage, with the server gone
onHead = onGet = async () => {
  throw new TypeError('Failed to fetch');
};
assert.equal((await L.cachedBytes('w.bin')).byteLength, 300);
kept.clear();

// a download cut short: an error, nothing stored
onHead = headOK(300);
onGet = async (u, s) => reply(body([bytes(100)], s), 300);
assert.match(await fails(L.cachedBytes('w.bin')), /download incomplete \(100 of 300 bytes\)/);
assert.equal(stored(), 0);

// a body that stops coming: given up after NET.idle, nothing stored
{
  onGet = async (u, s) => reply(body([bytes(100)], s, true), 300);
  const t0 = performance.now(),
    said = await fails(L.cachedBytes('w.bin'));
  assert.equal(said, 'Download stalled');
  assert.ok(performance.now() - t0 < 1000, 'a stall ends within NET.idle, not never');
  await tick(20);
  assert.equal(stored(), 0);
}
// a response that never comes: the same
onGet = (u, s) => new Promise((yes, no) => s.addEventListener('abort', () => no(aborted())));
assert.equal(await fails(L.cachedBytes('w.bin')), 'Download stalled');
// no connection: said plainly
onGet = async () => {
  throw new TypeError('Failed to fetch');
};
assert.equal(await fails(L.cachedBytes('w.bin')), 'Download failed');
// a server's refusal keeps its status
onGet = async () => new Response(null, { status: 503 });
assert.match(await fails(L.cachedBytes('w.bin')), /w\.bin: 503/);

// a caller slower than NET.idle with each chunk is not a stall: the watch is on the network only
{
  onGet = async (u, s) => reply(body([bytes(100), bytes(100), bytes(100)], s), 300);
  let n = 0;
  for await (const c of L.cachedChunks('w.bin')) {
    n += c.byteLength;
    await tick(2 * L.NET.idle);
  }
  assert.equal(n, 300);
  assert.equal(stored(), 1);
  kept.clear();
}

// a check with no answer is given up after NET.head; unanswered means "maybe here", a 404 means no
onHead = (u, s) => new Promise((yes, no) => s.addEventListener('abort', () => no(aborted())));
assert.equal(await L.fileExists('w.bin'), true);
onHead = async () => new Response(null, { status: 404 });
assert.equal(await L.fileExists('w.bin'), false);
onHead = headOK(1);
assert.equal(await L.fileExists('w.bin'), true);

// the full decoder's place. Unanswered: with the weights (DATA), or where a copy is stored; not remembered.
onHead = async () => {
  throw new TypeError('Failed to fetch');
};
assert.deepEqual(await L.fullDecoderAt(), { base: L.DATA });
kept.set('http://page.test/vae_dec.bin?v=x', bytes(1));
assert.deepEqual(await L.fullDecoderAt(), { base: '' });
kept.clear();
// answered no: null, and that is kept (no further checks)
let heads = 0;
onHead = async () => (heads++, new Response(null, { status: 404 }));
assert.equal(await L.fullDecoderAt(), null);
const asked = heads;
assert.equal(await L.fullDecoderAt(), null);
assert.equal(heads, asked);

// an error as a sentence
assert.equal(L.sentence(new Error('not enough GPU memory here')), 'Not enough GPU memory here.');
assert.equal(L.sentence('Download stalled'), 'Download stalled.');
assert.equal(L.sentence(new Error('Try again.')), 'Try again.');

clearInterval(alive);
console.log('lab.js downloads: all checks passed');
