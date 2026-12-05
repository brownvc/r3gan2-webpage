// The full FLUX.2 decoder in hand-written WGSL, on the page's own GPU device. Weights and the list of steps come from
// vae_dec.json / vae_dec.bin, made by flux2dec_convert.py in the R3GAN2 code repo. Activations are channels-last
// ([pixels, channels]) FP32, in three registers; every kernel works on a band of rows given in a uniform, so a decode
// is a flat list of dispatches that can be submitted a few at a time (see run()).
//   createFlux2Decoder(device, manifest, weights, { tune, onStage, sliceMs }) -> a decoder (self, at the end of build);
//   weights: an ArrayBuffer, or chunks as they download (fastgan.js: feedTensors):
//     run()                         one decode on the GPU, self.latent -> self.image, a slice at a time; the page's way
//     pause(), resume(), cancel()   hold, carry on with, or drop the decode in flight
//     sliceMs, onSlice, fence, queue  how run() slices, times and queues its work (settable at any time)
//     latent, image                 the GPU buffers run() reads and writes; readImage() reads the image back
//     decode(latent) -> image       numbers to numbers, for the tests and the generator page: latent Float32Array
//                                   NCHW [32, 32, 32]; image Float32Array NCHW [3, 256, 256] in [0, 1]
//     ms, busy, paused, gpuMB, ops, destroy()

import { feedTensors } from './fastgan.js?v=20261205a';

const U = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n'); // unrolled code, named variables (see fastgan.js)
const HEAD = `struct P { row0: u32, rows: u32, oy: i32, ox: i32, wofs: u32, py: u32, px: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;`;
// Conv threads: PX pixels of a row x CV vec4s of output channels; wg: the workgroup, in (pixel groups, rows, output
// channel groups), from a sweep of these sizes over the whole decode. Many output channels per workgroup matter most:
// its threads then share the input tile they read.
const TUNE = { PX: 8, CV: 2, wg: [2, 2, 16] };

// K x K conv (K = 1, 2, 3), zero padding, bias. Thread = PX pixels of a row x 4 CV output channels (see TUNE). Input
// read as vec4 over channels, weights as vec4 over output channels, [tap][cout / 4][cin]: per 4 input channels and row
// of taps, PX + K - 1 input loads and 4 K weight loads feed 4 K PX vec4 FMAs.
// The row and column offsets of the taps come from the uniform (-1 for 3 x 3). up: the four-phase form of a nearest 2x
// upsample followed by a 3 x 3 conv: K = 2 on the input grid, one phase (py, px) per dispatch, writing output pixel
// (2 y + py, 2 x + px), with phase-summed weights (upWeights).
function convCode({ K, Cin, Cout, Hin, Win, up }, { PX, CV, wg }) {
  const Ci4 = Cin / 4,
    Co4 = Cout / 4,
    NX = PX + K - 1,
    S = up ? 2 : 1;
  return `${HEAD}
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read> Wt: array<vec4f>;
@group(0) @binding(3) var<storage, read> Bs: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4f>;
@compute @workgroup_size(${wg.join(', ')}) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows || g.x * ${PX}u >= ${Win}u || g.z * ${CV}u >= ${Co4}u) { return; }
  let y = i32(p.row0 + g.y); let x0 = i32(g.x * ${PX}u); let co = g.z * ${CV}u;
${U(PX * CV, (i) => `  var a${i} = vec4f(0.);`)}
  for (var ky = 0; ky < ${K}; ky++) {
    let yy = y + p.oy + ky;
    if (yy < 0 || yy >= ${Hin}) { continue; }
    let rb = yy * ${Win};
${U(NX, (i) => `    let c${i} = x0 + p.ox + ${i}; let m${i} = c${i} >= 0 && c${i} < ${Win}; let i${i} = u32(rb + clamp(c${i}, 0, ${Win - 1})) * ${Ci4}u;`)}
    let wb = p.wofs + (u32(ky) * ${K * Co4}u + co) * ${Cin}u;
    for (var ci = 0u; ci < ${Ci4}u; ci++) {
${U(NX, (i) => `      let x${i} = select(vec4f(0.), X[i${i} + ci], m${i});`)}
${U(K * CV, (t) => {
  const kx = Math.floor(t / CV),
    v = t % CV;
  return `      { let w = wb + ${(kx * Co4 + v) * Cin}u + ci * 4u; let w0 = Wt[w]; let w1 = Wt[w + 1u]; let w2 = Wt[w + 2u]; let w3 = Wt[w + 3u];
${U(PX, (i) => `        a${i * CV + v} += x${i + kx}.x * w0 + x${i + kx}.y * w1 + x${i + kx}.z * w2 + x${i + kx}.w * w3;`)} }`;
})}
    }
  }
  let ob = u32(y * ${S} + i32(p.py)) * ${Win * S}u + u32(x0 * ${S}) + p.px;
${U(PX * CV, (t) => `  Y[(ob + ${Math.floor(t / CV) * S}u) * ${Co4}u + co + ${t % CV}u] = a${t} + Bs[co + ${t % CV}u];`)}
}`;
}
// [taps][cin][cout] -> [taps][cout / 4][cin] as vec4 over 4 output channels
function convWeights(w, taps, Cin, Cout) {
  const Co4 = Cout / 4,
    o = new Float32Array(taps * Cin * Cout);
  for (let t = 0; t < taps; t++)
    for (let ci = 0; ci < Cin; ci++) {
      const src = (t * Cin + ci) * Cout;
      for (let cz = 0; cz < Co4; cz++) {
        const d = ((t * Co4 + cz) * Cin + ci) * 4;
        o[d] = w[src + cz * 4];
        o[d + 1] = w[src + cz * 4 + 1];
        o[d + 2] = w[src + cz * 4 + 2];
        o[d + 3] = w[src + cz * 4 + 3];
      }
    }
  return o;
}
// 3 x 3 weights -> one phase's (ph = py * 2 + px) 2 x 2 taps on the input grid, [tap][cin][cout]: rows {0} | {1, 2} for
// py = 0, {0, 1} | {2} for py = 1; columns alike.
function upWeights(w, Cin, Cout, ph) {
  const n = Cin * Cout,
    o = new Float32Array(4 * n),
    R = [
      [[0], [1, 2]],
      [[0, 1], [2]],
    ];
  for (let a = 0; a < 2; a++)
    for (let b = 0; b < 2; b++) {
      const d = (a * 2 + b) * n;
      let first = true;
      for (const ky of R[ph >> 1][a])
        for (const kx of R[ph & 1][b]) {
          const s = (ky * 3 + kx) * n;
          if (first) {
            o.set(w.subarray(s, s + n), d);
            first = false;
          } else for (let i = 0; i < n; i++) o[d + i] += w[s + i];
        }
    }
  return o;
}

// The last layer: 3 x 3 conv to RGB, then clamp((y + 1) / 2, 0, 1). Thread = one pixel, three sums. Weights
// [tap][cin / 4][rgb] as vec4 over 4 input channels.
function rgbCode({ Cin, H, W }) {
  const Ci4 = Cin / 4;
  return `${HEAD}
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read> Wt: array<vec4f>;
@group(0) @binding(3) var<storage, read> Bs: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(64, 1, 1) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows || g.x >= ${W}u) { return; }
  let y = i32(p.row0 + g.y); let x = i32(g.x); var s = vec3f(0.);
  for (var ky = 0; ky < 3; ky++) { for (var kx = 0; kx < 3; kx++) {
    let yy = y + ky - 1; let xx = x + kx - 1;
    if (yy < 0 || yy >= ${H} || xx < 0 || xx >= ${W}) { continue; }
    let xb = u32(yy * ${W} + xx) * ${Ci4}u; let wb = u32(ky * 3 + kx) * ${Ci4 * 3}u;
    for (var c = 0u; c < ${Ci4}u; c++) { let v = X[xb + c]; let w = wb + c * 3u; s += vec3f(dot(v, Wt[w]), dot(v, Wt[w + 1u]), dot(v, Wt[w + 2u])); }
  } }
  let o = (u32(y) * ${W}u + g.x) * 3u; let r = clamp((s + Bs[0].xyz + 1.) * .5, vec3f(0.), vec3f(1.));
  Y[o] = r.x; Y[o + 1u] = r.y; Y[o + 2u] = r.z;
}`;
}
function rgbWeights(w, Cin) {
  const Ci4 = Cin / 4,
    o = new Float32Array(9 * Cin * 3);
  for (let t = 0; t < 9; t++)
    for (let ci = 0; ci < Cin; ci++)
      for (let ch = 0; ch < 3; ch++)
        o[((t * Ci4 + (ci >> 2)) * 3 + ch) * 4 + (ci & 3)] = w[(t * Cin + ci) * 3 + ch];
  return o;
}

// Group norm (32 groups) in three kernels. statsCode: per row and group, the sum and the sum of squares (thread = a
// row of one group). finalCode: per group, mean and variance from the rows' sums, then per channel a scale and a
// shift (AB). applyCode: y = x * scale + shift, then SiLU if silu. Thread = one vec4 of channels.
function statsCode({ C, W }) {
  const C4 = C / 4,
    G4 = C / 128;
  return `${HEAD}
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Pt: array<f32>;
@compute @workgroup_size(32, 1, 1) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows) { return; }
  let row = p.row0 + g.y; var s = vec4f(0.); var q = vec4f(0.);
  for (var x = 0u; x < ${W}u; x++) { let b = (row * ${W}u + x) * ${C4}u + g.x * ${G4}u; for (var j = 0u; j < ${G4}u; j++) { let v = X[b + j]; s += v; q += v * v; } }
  let o = (row * 32u + g.x) * 2u; Pt[o] = s.x + s.y + s.z + s.w; Pt[o + 1u] = q.x + q.y + q.z + q.w;
}`;
}
function finalCode({ C, H, W, eps }) {
  const CG = C / 32;
  return `${HEAD}
@group(0) @binding(1) var<storage, read> Pt: array<f32>;
@group(0) @binding(2) var<storage, read> Gm: array<f32>;
@group(0) @binding(3) var<storage, read> Bt: array<f32>;
@group(0) @binding(4) var<storage, read_write> AB: array<f32>;
@compute @workgroup_size(32, 1, 1) fn main(@builtin(global_invocation_id) g: vec3u) {
  var s = 0.; var q = 0.;
  for (var r = 0u; r < ${H}u; r++) { let o = (r * 32u + g.x) * 2u; s += Pt[o]; q += Pt[o + 1u]; }
  let n = ${(H * W * CG).toFixed(1)}; let mean = s / n; let rs = inverseSqrt(max(q / n - mean * mean, 0.) + ${eps});
  for (var j = 0u; j < ${CG}u; j++) { let c = g.x * ${CG}u + j; let a = Gm[c] * rs; AB[c] = a; AB[${C}u + c] = Bt[c] - mean * a; }
  _ = p.rows;
}`;
}
function applyCode({ C, W, silu }) {
  const C4 = C / 4;
  return `${HEAD}
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read> AB: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4f>;
@compute @workgroup_size(64, 1, 1) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows) { return; }
  let i = (p.row0 + g.y) * ${W * C4}u + g.x; let c = g.x % ${C4}u;
  ${silu ? 'let y = X[i] * AB[c] + AB[' + C4 + 'u + c]; Y[i] = y / (1. + exp(-y));' : 'Y[i] = X[i] * AB[c] + AB[' + C4 + 'u + c];'}
}`;
}
function addCode({ C, W }) {
  return `${HEAD}
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@compute @workgroup_size(64, 1, 1) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows) { return; }
  let i = (p.row0 + g.y) * ${(W * C) / 4}u + g.x; Y[i] = Y[i] + X[i];
}`;
}
// Attention over N tokens of C channels, one head: scores S = q k^T / sqrt(C) (thread = one score), a softmax per row
// (thread = a row), and the mix O = S v (thread = a token x 4 channels). Rows of the band are tokens.
function scoreCode({ C, N }) {
  return `${HEAD}
@group(0) @binding(1) var<storage, read> Q: array<vec4f>;
@group(0) @binding(2) var<storage, read> K: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;
@compute @workgroup_size(64, 1, 1) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows) { return; }
  let i = p.row0 + g.y; var s = 0.;
  for (var c = 0u; c < ${C / 4}u; c++) { s += dot(Q[i * ${C / 4}u + c], K[g.x * ${C / 4}u + c]); }
  S[i * ${N}u + g.x] = s * ${(1 / Math.sqrt(C)).toFixed(9)};
}`;
}
function softmaxCode({ N }) {
  return `${HEAD}
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@compute @workgroup_size(1, 1, 1) fn main(@builtin(global_invocation_id) g: vec3u) {
  let b = (p.row0 + g.y) * ${N}u; var m = S[b]; var t = 0.;
  for (var j = 1u; j < ${N}u; j++) { m = max(m, S[b + j]); }
  for (var j = 0u; j < ${N}u; j++) { let e = exp(S[b + j] - m); S[b + j] = e; t += e; }
  for (var j = 0u; j < ${N}u; j++) { S[b + j] = S[b + j] / t; }
}`;
}
function mixCode({ C, N }) {
  return `${HEAD}
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> O: array<vec4f>;
@compute @workgroup_size(64, 1, 1) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows) { return; }
  let i = p.row0 + g.y; var a = vec4f(0.);
  for (var j = 0u; j < ${N}u; j++) { a += S[i * ${N}u + j] * V[j * ${C / 4}u + g.x]; }
  O[i * ${C / 4}u + g.x] = a;
}`;
}

// A build that fails (a shader this GPU refuses, a file that is not the one expected) gives its buffers back.
export async function createFlux2Decoder(device, man, weights, opts = {}) {
  const made = [];
  try {
    return await build(device, man, weights, opts, made);
  } catch (e) {
    for (const b of made) b.destroy();
    throw e;
  }
}
async function build(device, man, weights, opts, made) {
  const tune = { ...TUNE, ...opts.tune },
    { PX, CV, wg: WG } = tune;
  const B = GPUBufferUsage;
  let bytes = 0;
  const buffer = (size, usage = B.STORAGE) => {
    size = Math.ceil(size / 16) * 16;
    const b = device.createBuffer({ size, usage });
    made.push(b);
    bytes += size;
    return b;
  };
  // A buffer of len floats for tensor name, filled with make(its values) as the weights arrive (feedTensors, after the
  // steps are laid out), so the file is never whole in memory.
  const wants = [],
    put = (name, len, make) => {
      const t = man.tensors[name],
        b = buffer(len * 4, B.STORAGE | B.COPY_DST);
      wants.push({
        off: t.off,
        n: t.shape.reduce((a, b) => a * b, 1),
        use: async (w) => {
          const a = await make(w);
          device.queue.writeBuffer(b, 0, a.buffer, a.byteOffset, a.byteLength);
        },
      });
      return b;
    };
  const tensor = new Map(),
    up = (name) => {
      if (!tensor.has(name))
        tensor.set(
          name,
          put(name, man.tensors[name].shape.reduce((a, b) => a * b, 1), (w) => w),
        );
      return tensor.get(name);
    };
  // channels of each step's output (add and attn keep their input's)
  const chan = [];
  {
    const rc = { 0: 32 };
    man.steps.forEach((s, k) => {
      rc[s.dst] = chan[k] = s.cout || s.c || rc[s.src];
    });
  }
  const REG = Math.max(
    ...man.steps.map((s, k) => (s.op === 'rgb' ? 0 : s.size * s.size * chan[k] * 4)),
  );
  const reg = [0, 1, 2].map(() => buffer(REG, B.STORAGE | B.COPY_DST | B.COPY_SRC));
  const image = buffer(65536 * 3 * 4, B.STORAGE | B.COPY_SRC),
    imageOut = buffer(65536 * 3 * 4, B.MAP_READ | B.COPY_DST);
  let regOut = null; // for tap (tests): made when first asked for
  const part = buffer(256 * 32 * 2 * 4),
    ab = buffer(2 * 512 * 4); // group norm: the rows' sums, and scale and shift per channel

  // One bind group layout per count of read-only buffers: the uniform (a dynamic offset picks the dispatch's
  // parameters), n read-only storage buffers, one read-write.
  const layouts = new Map(),
    pipes = new Map();
  const layout = (n) => {
    if (!layouts.has(n))
      layouts.set(
        n,
        device.createBindGroupLayout({
          entries: [
            {
              binding: 0,
              visibility: 4,
              buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 },
            },
            ...Array.from({ length: n + 1 }, (_, i) => ({
              binding: i + 1,
              visibility: 4,
              buffer: { type: i < n ? 'read-only-storage' : 'storage' },
            })),
          ],
        }),
      );
    return layouts.get(n);
  };
  const pipe = (code, n) => {
    if (!pipes.has(code))
      pipes.set(
        code,
        device.createComputePipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [layout(n)] }),
          compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
        }),
      );
    return pipes.get(code);
  };

  // ops: each a kernel over `rows` rows, in order. { step, code, bufs (read-only..., read-write), rows, wg(rows) ->
  // workgroups, par: [{ oy, ox, wofs, py, px }] (one dispatch each, per band), cost (multiply-adds per row) }
  const ops = [],
    op = (step, code, bufs, rows, wg, cost, par = [{}]) =>
      ops.push({ step, code, bufs, rows, wg, cost, par });
  const conv = (k, src, dst, w, bias, { K, Cin, Cout, size, upc }) => {
    const Hin = upc ? size / 2 : size,
      o = { K: upc ? 2 : K, Cin, Cout, Hin, Win: Hin, up: !!upc },
      per = (upc ? 4 : K * K) * (Cout / 4) * Cin;
    const par = upc
      ? [0, 1, 2, 3].map((ph) => ({
          oy: (ph >> 1) - 1,
          ox: (ph & 1) - 1,
          wofs: ph * per,
          py: ph >> 1,
          px: ph & 1,
        }))
      : [{ oy: -(K >> 1), ox: -(K >> 1) }];
    op(
      k,
      convCode(o, tune),
      [src, w, bias, dst],
      Hin,
      (r) => [Math.ceil(Hin / PX / WG[0]), Math.ceil(r / WG[1]), Math.ceil(Cout / 4 / CV / WG[2])],
      Hin * (upc ? 16 : K * K) * Cin * Cout,
      par,
    );
  };
  const norm = (k, src, dst, n, size, silu) => {
    const o = { C: n.c, H: size, W: size, eps: n.eps, silu };
    op(k, statsCode(o), [src, part], size, (r) => [1, r, 1], size * n.c);
    op(k, finalCode(o), [part, up(n.g), up(n.b), ab], 1, () => [1, 1, 1], 1);
    op(k, applyCode(o), [src, ab, dst], size, (r) => [(size * n.c) / 256, r, 1], size * n.c);
  };
  const tmp = new Map(),
    temp = (name, size) => {
      if (!tmp.has(name)) tmp.set(name, buffer(size));
      return tmp.get(name);
    };
  let tY = performance.now(); // arranging the weights is done on the page's thread: a step at a time, with breaks
  for (const [k, s] of man.steps.entries()) {
    const src = reg[s.src],
      dst = s.dst === 'image' ? image : reg[s.dst];
    if (s.op === 'conv1')
      conv(k, src, dst, put(s.w, s.cin * s.cout, (w) => convWeights(w, 1, s.cin, s.cout)), up(s.b), {
        K: 1,
        Cin: s.cin,
        Cout: s.cout,
        size: s.size,
      });
    else if (s.op === 'conv3' && s.up) {
      // a phase at a time, with a break after each: together they would hold the page too long
      const n = 4 * s.cin * s.cout;
      const w4 = put(s.w, 4 * n, async (w) => {
        const o = new Float32Array(4 * n);
        for (let ph = 0; ph < 4; ph++) {
          o.set(convWeights(upWeights(w, s.cin, s.cout, ph), 4, s.cin, s.cout), ph * n);
          await new Promise((r) => setTimeout(r));
        }
        return o;
      });
      conv(k, src, dst, w4, up(s.b), {
        K: 3,
        Cin: s.cin,
        Cout: s.cout,
        size: s.size,
        upc: true,
      });
    } else if (s.op === 'conv3')
      conv(k, src, dst, put(s.w, 9 * s.cin * s.cout, (w) => convWeights(w, 9, s.cin, s.cout)), up(s.b), {
        K: 3,
        Cin: s.cin,
        Cout: s.cout,
        size: s.size,
      });
    else if (s.op === 'norm') norm(k, src, dst, s, s.size, s.silu);
    else if (s.op === 'add')
      op(
        k,
        addCode({ C: chan[k], W: s.size }),
        [src, dst],
        s.size,
        (r) => [(s.size * chan[k]) / 256, r, 1],
        s.size * chan[k],
      );
    else if (s.op === 'rgb') {
      const bias = (w) => {
        const b = new Float32Array(4);
        b.set(w);
        return b;
      };
      op(
        k,
        rgbCode({ Cin: s.cin, H: s.size, W: s.size }),
        [src, put(s.w, 9 * s.cin * 3, (w) => rgbWeights(w, s.cin)), put(s.b, 4, bias), dst],
        s.size,
        (r) => [Math.ceil(s.size / 64), r, 1],
        s.size * 27 * s.cin,
      );
    } else if (s.op === 'attn') {
      const C = s.norm.c,
        N = s.size * s.size,
        tb = (n) => temp(n, N * C * 4),
        h = tb('h'),
        S = temp('S', N * N * 4),
        o = { C, N };
      norm(k, src, h, s.norm, s.size, false);
      for (const a of 'qkv')
        conv(k, h, tb(a), put(s[a].w, C * C, (w) => convWeights(w, 1, C, C)), up(s[a].b), {
          K: 1,
          Cin: C,
          Cout: C,
          size: s.size,
        });
      op(k, scoreCode(o), [tb('q'), tb('k'), S], N, (r) => [N / 64, r, 1], N * C);
      op(k, softmaxCode(o), [S], N, (r) => [1, r, 1], N * 3);
      op(k, mixCode(o), [S, tb('v'), tb('o')], N, (r) => [C / 256, r, 1], N * C);
      conv(k, tb('o'), dst, put(s.o.w, C * C, (w) => convWeights(w, 1, C, C)), up(s.o.b), {
        K: 1,
        Cin: C,
        Cout: C,
        size: s.size,
      });
      op(
        k,
        addCode({ C, W: s.size }),
        [src, dst],
        s.size,
        (r) => [(s.size * C) / 256, r, 1],
        s.size * C,
      );
    }
    if (performance.now() - tY > 8) {
      await new Promise((r) => setTimeout(r));
      tY = performance.now();
    }
  }
  const stage = opts.onStage || (() => {}); // what the build is doing, for the page to show
  stage('compiling its shaders');
  await Promise.all([
    feedTensors(device, weights, wants), // while the shaders compile
    ...ops.map(async (o) => {
      o.pipe = await pipe(o.code, o.bufs.length - 1);
      o.makeGroup = (params) =>
        device.createBindGroup({
          layout: layout(o.bufs.length - 1),
          entries: [
            { binding: 0, resource: { buffer: params, size: 32 } },
            ...o.bufs.map((b, i) => ({ binding: i + 1, resource: { buffer: b } })),
          ],
        });
    }),
  ]);

  // The decode as dispatches: each op cut into bands of rows, one dispatch per band and parameter set, each with an
  // estimate of its time (ms). Their parameters sit in one uniform buffer, 256 bytes apart.
  let disp = [],
    params = null;
  function plan(bandRows = (o) => o.rows) {
    disp = [];
    for (const o of ops) {
      const br = Math.max(1, Math.min(o.rows, bandRows(o)));
      for (let r = 0; r < o.rows; r += br)
        for (const q of o.par) {
          const rows = Math.min(br, o.rows - r);
          disp.push({ o, row0: r, rows, q, ms: ((o.ms || 0) * rows) / o.rows / o.par.length });
        }
    }
    const data = new ArrayBuffer(disp.length * 256),
      u = new Uint32Array(data),
      i32 = new Int32Array(data);
    disp.forEach((d, i) => {
      const b = i * 64;
      u[b] = d.row0;
      u[b + 1] = d.rows;
      i32[b + 2] = d.q.oy || 0;
      i32[b + 3] = d.q.ox || 0;
      u[b + 4] = d.q.wofs || 0;
      u[b + 5] = d.q.py || 0;
      u[b + 6] = d.q.px || 0;
      d.off = i * 256;
    });
    if (params) params.destroy();
    params = device.createBuffer({ size: data.byteLength, usage: B.UNIFORM | B.COPY_DST });
    made.push(params);
    device.queue.writeBuffer(params, 0, data);
    for (const o of ops) o.group = o.makeGroup(params);
  }
  // fence: stamps the pass and is resolved in this submit (see self.fence); head(encoder), tail(encoder, fence): the
  // caller's own commands before and after the pass (see run)
  const submit = (from, to, fence, head, tail) => {
    const stamp = fence && fence.pass(1),
      e = device.createCommandEncoder();
    if (head) head(e);
    const c = e.beginComputePass(stamp ? { timestampWrites: stamp } : undefined);
    for (let i = from; i < to; i++) {
      const d = disp[i];
      c.setPipeline(d.o.pipe);
      c.setBindGroup(0, d.o.group, [d.off]);
      c.dispatchWorkgroups(...d.o.wg(d.rows));
    }
    c.end();
    if (tail) tail(e, fence);
    if (fence) fence.end(e);
    device.queue.submit([e.finish()]);
  };
  const done = () => device.queue.onSubmittedWorkDone();
  // Each op's time on this GPU, then its bands: BAND_MS of rows or less each (whole workgroups of rows for the convs).
  // Bands are first cut from a guess (300 G multiply-adds a second for the convs, 4 G elements for the rest), so that
  // timing never puts more than about a band on the GPU at once. Then one band of each op is timed and scaled to the
  // op: with the GPU's own clock where the device has timestamp queries (each band in a pass of its own), else by the
  // page's clock around a waited submit, less what an empty wait takes (which reads long, so bands come out smaller:
  // slower, never rougher). The least of reps runs. A timing far from the guess is not believed (a hidden page's waits
  // are slow, other work may be on the GPU): it is kept within 1/64 to 16 times the guess.
  const BAND_MS = 8,
    guess = (o) => (o.cost * o.rows) / (o.code.includes('Wt:') ? 3e8 : 4e6);
  const bandOf = (o) => {
    const q = o.code.includes('Wt:') ? WG[1] : 1;
    return Math.max(q, Math.floor((o.rows * BAND_MS) / o.ms / q) * q);
  };
  async function measure(reps = 2) {
    for (const o of ops) o.ms = guess(o);
    plan(bandOf);
    const first = [];
    for (let i = 0; i < disp.length; i++) if (i === 0 || disp[i].o !== disp[i - 1].o) first.push(i); // each op's first band
    const t = first.map(() => Infinity),
      stamps = device.features.has('timestamp-query');
    if (stamps) {
      const qs = device.createQuerySet({ type: 'timestamp', count: 2 * first.length }),
        res = buffer(16 * first.length, B.QUERY_RESOLVE | B.COPY_SRC),
        out = buffer(16 * first.length, B.MAP_READ | B.COPY_DST);
      for (let r = 0; r < reps; r++)
        for (let a = 0; a < first.length; ) {
          const e = device.createCommandEncoder();
          let b = a,
            est = 0;
          do {
            // ops up to about a band's worth of guessed time per submit
            const i = first[b],
              o = disp[i].o,
              c = e.beginComputePass({
                timestampWrites: {
                  querySet: qs,
                  beginningOfPassWriteIndex: 2 * b,
                  endOfPassWriteIndex: 2 * b + 1,
                },
              });
            c.setPipeline(o.pipe);
            for (let k = i; k < i + o.par.length; k++) {
              c.setBindGroup(0, o.group, [disp[k].off]);
              c.dispatchWorkgroups(...o.wg(disp[k].rows));
            }
            c.end();
            est += disp[i].ms * o.par.length;
            b++;
          } while (
            b < first.length &&
            est + disp[first[b]].ms * disp[first[b]].o.par.length <= BAND_MS
          );
          e.resolveQuerySet(qs, 2 * a, 2 * (b - a), res, 0);
          e.copyBufferToBuffer(res, 0, out, 0, 16 * (b - a));
          device.queue.submit([e.finish()]);
          await out.mapAsync(GPUMapMode.READ, 0, 16 * (b - a));
          const ns = new BigUint64Array(out.getMappedRange(0, 16 * (b - a)).slice(0));
          out.unmap();
          for (let k = a; k < b; k++) {
            const d = Number(ns[2 * (k - a) + 1] - ns[2 * (k - a)]) / 1e6;
            if (d > 0) t[k] = Math.min(t[k], d);
          }
          a = b;
        }
      qs.destroy();
    } else {
      let wait = Infinity;
      for (let r = 0; r < 4; r++) {
        const t0 = performance.now();
        await done();
        wait = Math.min(wait, performance.now() - t0);
      }
      for (let r = 0; r < reps; r++)
        for (let k = 0; k < first.length; k++) {
          const i = first[k],
            t0 = performance.now();
          submit(i, i + disp[i].o.par.length);
          await done();
          t[k] = Math.min(t[k], performance.now() - t0 - wait);
        }
    }
    first.forEach((i, k) => {
      const o = disp[i].o,
        g = guess(o);
      o.ms = Number.isFinite(t[k])
        ? Math.min(16 * g, Math.max(g / 64, (t[k] * o.rows) / disp[i].rows))
        : g;
    });
    plan(bandOf);
  }
  await measure();

  const read = async (src, out, size) => {
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(src, 0, out, 0, size);
    device.queue.submit([e.finish()]);
    await out.mapAsync(GPUMapMode.READ, 0, size);
    const a = new Float32Array(out.getMappedRange(0, size).slice(0));
    out.unmap();
    return a;
  };
  // A decode is submitted a slice at a time: dispatches adding up to about sliceMs, then a wait for the GPU to finish
  // them (or, with self.queue, for the queue to take the next one), so other work on the device (and the page's
  // drawing) gets in between and a pause takes effect within one slice. A hidden page is not sliced: nothing is drawn,
  // and its waits are slow (the browser holds them back).
  // SLICE_MS, in GPU time: with the wait after it, a slice should end within a frame. Longer slices can run into a
  // second frame; shorter ones make more slices, and so more waits, per decode.
  const SLICE_MS = 8;
  let busy = false,
    paused = null,
    cancelled = false;
  // run(): one decode on the GPU, from the latent in self.latent to the image in self.image; nothing is read back.
  //   head(encoder)         on the first slice's encoder, before its pass: the place to copy the latent in
  //   tail(encoder, fence)  on the last slice's encoder, after its pass: the place to use the image, in the submit that
  //                         finishes it (fence: that submit's, null without self.fence). Never called for a decode
  //                         cancelled before its last slice.
  //   tap(k, get)           called after step k's dispatches are submitted; get() reads that step's output register
  //                         (tests)
  // -> { dec, store, passes }: the slices' GPU time in ms (see self.ms), the time of the fence's pair 2 if tail took it
  // (lab.js: its store pass), and the number of passes.
  async function run({ head, tail, tap } = {}) {
    if (busy) throw new Error('the full decoder is busy');
    busy = true;
    cancelled = false;
    try {
      // With self.fence, each submit's pass is timed and its fence is what the slice waits on. ms: their sum, undefined
      // once any of them has no time (no GPU timestamps here).
      let ms = 0,
        store,
        passes = 0;
      const fences = [];
      const timed = (f, last) => {
        const p = f.done().then((t) => {
          if (last) store = t[2];
          if (t[1] === undefined) ms = undefined;
          else if (ms !== undefined) ms += t[1];
        });
        p.catch(() => {});
        fences.push(p);
        return p;
      }; // awaited below; a lost GPU rejects there
      for (let i = 0; i < disp.length; ) {
        const whole =
            !(self.sliceMs < 1e8) ||
            (typeof document !== 'undefined' && document.visibilityState === 'hidden'),
          budget = self.sliceMs;
        let j = i,
          est = 0;
        while (
          j < disp.length &&
          (j === i || whole || est + disp[j].ms <= budget) &&
          !(tap && j > i && disp[j].o.step !== disp[i].o.step)
        )
          est += disp[j++].ms;
        const f = self.fence ? self.fence() : null,
          last = j === disp.length,
          queue = self.queue && !whole && !tap ? self.queue : null;
        let fenced = null;
        const go = () => {
          submit(i, j, f, i === 0 && head, last && tail);
          passes++;
          fenced = f && timed(f, last);
          return fenced || done();
        };
        if (queue) await queue(est, go);
        else go();
        if (tap) {
          const k = disp[i].o.step,
            s = man.steps[k];
          regOut ||= buffer(REG, B.MAP_READ | B.COPY_DST);
          if ((j === disp.length || disp[j].o.step !== k) && s.dst !== 'image')
            await tap(k, () => read(reg[s.dst], regOut, s.size * s.size * chan[k] * 4));
        }
        i = j;
        if (!whole && i < disp.length) {
          if (!queue) await (fenced || done());
          if (self.onSlice) self.onSlice(i, disp.length);
          if (paused) await paused.promise;
          if (cancelled) throw new Error('cancelled');
        }
      }
      await (fences.length ? Promise.all(fences) : done());
      self.ms = { dec: fences.length ? ms : undefined, passes };
      if (cancelled) throw new Error('cancelled');
      return { ...self.ms, store };
    } finally {
      busy = false;
      resume();
    } // a pause that came too late to hold anything does not hold the next decode
  }
  // The image of the last decode, read back on demand: FP32 RGB, [pixel][channel] (the generator page's Save PNG, a
  // caller that still wants pixels, decode below).
  const readImage = () => read(image, imageOut, 65536 * 3 * 4);
  // A decode from numbers to numbers, for the comparisons with PyTorch and the generator page's every-frame path:
  // latent NCHW [32, 32, 32] -> image NCHW [3, 256, 256] in [0, 1]. tap: as run's.
  async function decode(latent, tap) {
    if (busy) throw new Error('the full decoder is busy');
    const lat = new Float32Array(1024 * 32);
    for (let c = 0; c < 32; c++)
      for (let i = 0; i < 1024; i++) lat[i * 32 + c] = latent[c * 1024 + i];
    device.queue.writeBuffer(reg[0], 0, lat);
    await run({ tap });
    const px = await readImage(),
      img = new Float32Array(3 * 65536); // asked for before anything else can start a decode
    for (let i = 0; i < 65536; i++) {
      img[i] = px[i * 3];
      img[65536 + i] = px[i * 3 + 1];
      img[131072 + i] = px[i * 3 + 2];
    }
    return img;
  }
  // pause(): no slice is submitted after the one in flight, and the decode keeps its place; resume() carries on.
  // cancel(): the decode in flight rejects ('cancelled') at its next slice; the next decode starts clean.
  const pause = () => {
    if (busy && !paused) {
      let go;
      paused = {
        promise: new Promise((r) => {
          go = r;
        }),
        go,
      };
    }
  };
  const resume = () => {
    if (paused) {
      const p = paused;
      paused = null;
      p.go();
    }
  };
  const cancel = () => {
    if (busy) cancelled = true;
    resume();
  };
  // sliceMs and onSlice(dispatches done, of how many) may be set at any time.
  // fence: null, or a function giving a fence for each submit (lab.js): its pass(1) stamps the submit's pass with GPU
  // timestamps, end(encoder) resolves them, and done() is waited on in place of the queue, the last slice's too.
  // queue: null, or queue(ms, go) -> a promise (lab.js: the scheduler's queue of GPU work, sched.js): go() submits the
  // next slice (about ms of GPU time) and returns a promise of when the GPU has done it; the promise settles once go has
  // been called. Then a slice is not waited for before the next is asked for: the queue decides how many are on the GPU.
  // ms: { dec, passes } for the last decode finished: its GPU time in ms (undefined unless every pass was timed) and
  // the number of passes it took.
  // latent: where run() reads its latent (FP32, [pixel][channel], 131,072 bytes: fastgan.js's latent buffer copies
  // straight in); image: where it leaves its image (FP32 RGB, [pixel][channel]: what tiles.js's store pass reads).
  const self = {
    sliceMs: opts.sliceMs || SLICE_MS,
    onSlice: null,
    fence: null,
    queue: null,
    ms: null,
    latent: reg[0],
    image,
    run,
    readImage,
    decode,
    pause,
    resume,
    cancel,
    get busy() {
      return busy;
    },
    get paused() {
      return !!paused;
    },
    gpuMB: Math.ceil(bytes / 2 ** 20),
    ops,
    destroy() {
      cancel();
      for (const b of made) b.destroy();
      if (params) params.destroy();
    },
  };
  return self;
}
