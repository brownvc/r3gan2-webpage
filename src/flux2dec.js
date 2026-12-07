// The full FLUX.2 decoder in hand-written WGSL, on the page's own GPU device. Weights and the list of steps come from
// vae_dec.json / vae_dec.bin, made by flux2dec_convert.py in the R3GAN2 code repo. Activations are channels-last
// ([pixels, channels]) FP32 by default (or FP16 when { half: true } and the device supports shader-f16 + Float16Array;
// latent input, RGB output, GroupNorm stats/apply, softmax, biases, and conv partial-sum flushes stay FP32 for accuracy
// and overflow safety), in three per-register peak-sized buffers; every kernel works on a band of rows given in a
// uniform, so a decode is a flat list of dispatches that can be submitted a few at a time (see run()).
// Portability: every kernel uses <= 13.1 KB workgroup memory, <= 256 threads/workgroup, and zero
// dynamically-indexed local arrays, so it runs fast and cleanly across desktops, laptops, integrated GPUs, phones, and
// browsers without shader-f16 or timestamp-query.
//   createFlux2Decoder(device, manifest, weights, { onStage, sliceMs, fuse, half }) -> a decoder (self, at the end of build);
//   weights: an ArrayBuffer, or chunks as they download (fastgan.js: feedTensors):
//     run()                         one decode on the GPU, self.latent -> self.image, a slice at a time; the page's way
//     pause(), resume(), cancel()   hold, carry on with, or drop the decode in flight
//     sliceMs, onSlice, fence, queue  how run() slices, times and queues its work (settable at any time)
//     latent, image                 the GPU buffers run() reads and writes (always FP32); readImage() reads the image back
//     decode(latent) -> image       numbers to numbers, for the tests and the generator page: latent Float32Array
//                                   NCHW [32, 32, 32]; image Float32Array NCHW [3, 256, 256] in [0, 1]
//     half, totalMs, ms, busy, paused, gpuMB, ops, destroy()

import { feedTensors, bitcastOK } from './fastgan.js?v=20261207o';

const U = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n'); // unrolled code, named variables (see fastgan.js)
const XYZW = ['x', 'y', 'z', 'w'];
const HEAD = `struct P { row0: u32, rows: u32, oy: i32, ox: i32, wofs: u32, py: u32, px: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;`;

// DXIL (Chrome on D3D12) lowers vec4h shared-memory reads to 4 scalar 16-bit loads, whereas bitcasting vec4h <-> vec2u
// keeps a single 64-bit LDS load/store (probed once per device via fastgan.js: bitcastOK for naga/Firefox compatibility).
const BITCAST_H =
  'alias wv4 = vec2u;\nfn wput(v: vec4h) -> vec2u { return bitcast<vec2u>(v); }\nfn wget(v: vec2u) -> vec4h { return bitcast<vec4h>(v); }\n';
const PLAIN_H =
  'alias wv4 = vec4h;\nfn wput(v: vec4h) -> vec4h { return v; }\nfn wget(v: vec4h) -> vec4h { return v; }\n';
const f16Head = (wv2u) => `enable f16;\n${wv2u ? BITCAST_H : PLAIN_H}${HEAD}`;
const wv = (half, wv2u) => ({
  head: half ? f16Head(wv2u) : HEAD,
  v4: half ? 'vec4h' : 'vec4f',
  wv4: half ? 'wv4' : 'vec4f',
  put: (x) => (half ? `wput(${x})` : x),
  get: (x) => (half ? `wget(${x})` : x),
  toF: (x) => (half ? `vec4f(${x})` : x),
  toV: (x) => (half ? `vec4h(${x})` : x),
});

// FP32 32x32x32 latent -> FP16 reg[0] (8,192 vec4 elements, 32 workgroups of 256 threads).
function castLatentCode() {
  return `enable f16;\n${HEAD}
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4h>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  _ = p.rows;
  if (g.x < 8192u) { Y[g.x] = vec4h(X[g.x]); }
}`;
}

// Portable tiled 1x1 conv (GEMM over band pixels x Cout): 64 pixels x 64 output channels, 128 threads
// (workgroup_size(8, 16), 4 rows x 2 vec4 cols per thread, zero dynamic local arrays, <= 9.0 KB LDS, 0 bank conflicts).
// FP16 stages K_STEP = 32 (8.7 KB LDS), runs packed f16 FMAs, and flushes partial sums to f32 every 16 k for accuracy.
// Weights are raw [Cin][Cout/4] vec4 (zero CPU repacking). Optional fused residual: 'buf' (+ R[o]) or 'inplace' (+ Y[o]).
function gemm1x1Code({ Cin, Cout, Win, resid = null, half = false, wv2u = false }) {
  const Ci4 = Cin / 4,
    Co4 = Cout / 4,
    yBind = resid === 'buf' ? 5 : 4,
    T = wv(half, wv2u),
    KS = half ? 32 : 16,
    K4 = KS / 4,
    AS = K4 + 1,
    rShift = half ? 3 : 2,
    elems = half ? 512 : 256,
    aA = half ? 'pA' : 'accA',
    aB = half ? 'pB' : 'accB',
    residExpr =
      resid === 'buf'
        ? ` + ${T.toF('R[o]')}`
        : resid === 'inplace'
          ? ` + ${T.toF('Y[o]')}`
          : '';
  const kBlock = (kqOff) => {
    const inner = U(
      4,
      (kq) => `      {
${U(4, (i) => `        let a${i} = ${T.get(`As[(l.y * 4u + ${i}u) * ${AS}u + ${kqOff + kq}u]`)};`)}
${U(
  4,
  (kk) => `        {
          let b0 = ${T.get(`Ws[${(kqOff + kq) * 4 + kk}u * 16u + l.x]`)};
          let b1 = ${T.get(`Ws[${(kqOff + kq) * 4 + kk}u * 16u + l.x + 8u]`)};
${U(4, (i) => `          ${aA}${i} = fma(${T.v4}(a${i}.${XYZW[kk]}), b0, ${aA}${i}); ${aB}${i} = fma(${T.v4}(a${i}.${XYZW[kk]}), b1, ${aB}${i});`)}
        }`,
)}
      }`,
    );
    if (!half) return inner;
    return `    {
${U(4, (i) => `      var pA${i} = vec4h(0.0); var pB${i} = vec4h(0.0);`)}
${inner}
${U(4, (i) => `      accA${i} += vec4f(pA${i}); accB${i} += vec4f(pB${i});`)}
    }`;
  };
  const storeCol = (colOff, acc) => `  {
    let n4 = n04 + l.x${colOff ? ` + ${colOff}u` : ''};
    if (n4 < ${Co4}u) {
      let bv = Bs[n4];
${U(
  4,
  (i) => `      {
        let m = m0 + l.y * 4u + ${i}u;
        if (m < nP) {
          let o = (baseP + m) * ${Co4}u + n4;
          Y[o] = ${T.toV(`${acc}${i} + bv${residExpr}`)};
        }
      }`,
)}
    }
  }`;
  return `${T.head}
@group(0) @binding(1) var<storage, read> X: array<${T.v4}>;
@group(0) @binding(2) var<storage, read> Wt: array<${T.v4}>;
@group(0) @binding(3) var<storage, read> Bs: array<vec4f>;
${resid === 'buf' ? `@group(0) @binding(4) var<storage, read> R: array<${T.v4}>;` : ''}
@group(0) @binding(${yBind}) var<storage, read_write> Y: array<${T.v4}>;
var<workgroup> As: array<${T.wv4}, ${64 * AS}>;
var<workgroup> Ws: array<${T.wv4}, ${elems}>;
@compute @workgroup_size(8, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let baseP = p.row0 * ${Win}u;
  let nP = p.rows * ${Win}u;
  let m0 = wg.y * 64u;
  let n04 = wg.x * 16u;
${U(4, (i) => `  var accA${i} = vec4f(0.0); var accB${i} = vec4f(0.0);`)}
  for (var k0 = 0u; k0 < ${Cin}u; k0 += ${KS}u) {
    let k04 = k0 >> 2u;
    for (var e = li; e < ${elems}u; e += 128u) {
      let r = e >> ${rShift}u; let c = e & ${K4 - 1}u;
      let m = m0 + r;
      var va = ${T.v4}(0.0);
      if (m < nP && k04 + c < ${Ci4}u) { va = X[(baseP + m) * ${Ci4}u + k04 + c]; }
      As[r * ${AS}u + c] = ${T.put('va')};
      let kr = e >> 4u; let nc = e & 15u;
      let n4 = n04 + nc;
      var vb = ${T.v4}(0.0);
      if (k0 + kr < ${Cin}u && n4 < ${Co4}u) { vb = Wt[(k0 + kr) * ${Co4}u + n4]; }
      Ws[e] = ${T.put('vb')};
    }
    workgroupBarrier();
${kBlock(0)}${half ? '\n' + kBlock(4) : ''}
    workgroupBarrier();
  }
${storeCol(0, 'accA')}
${storeCol(8, 'accB')}
}`;
}

// Portable LDS-tiled K x K conv (K = 3, or K = 2 for 4-phase fused 2x nearest upsample + 3x3 conv).
// Workgroup: 16 x 8 output pixels x 64 output channels, 256 threads = workgroup_size(8, 32) (4 px x 2 vec4 cols/thread;
// 8 x 8 / 128 threads at Hin <= 32 for 2x workgroups), <= 13.1 KB LDS, ~60 regs/thread in FP16.
// FP16 stages 16 channels/iteration, executes packed f16 FMAs, and flushes partial sums to FP32 every ky/c0 chunk
// (48-64 MACs) for accuracy and overflow safety across all resolutions (32² through 256²).
// Weights stay in natural [tap][cin][cout/4] vec4 layout (100% coalesced loads, zero CPU repacking for K=3).
function convCode({ K, Cin, Cout, Hin, Win, up, resid = null, half = false, wv2u = false }) {
  const Ci4 = Cin / 4,
    Co4 = Cout / 4,
    TW = Hin <= 32 ? 8 : 16,
    TH = 8,
    WY = TW === 8 ? 16 : 32,
    NT = 8 * WY,
    PW = TW + K - 1,
    PH = TH + K - 1,
    NP = PW * PH,
    S = up ? 2 : 1,
    yBind = resid === 'buf' ? 5 : 4,
    T = wv(half, wv2u),
    CS = half ? 16 : 8,
    Q = CS / 4,
    qShift = half ? 2 : 1,
    wShift = half ? 8 : 7,
    wsCount = (K === 3 ? 3 : 4) * CS * 16,
    aA = half ? 'pA' : 'A',
    aB = half ? 'pB' : 'B',
    initP = half ? U(4, (x) => `      var pA${x} = vec4h(0.0); var pB${x} = vec4h(0.0);`) + '\n' : '',
    flushP = half ? '\n' + U(4, (x) => `      A${x} += vec4f(pA${x}); B${x} += vec4f(pB${x});`) : '';
  const loadW = (tapLine) => `      for (var e = li; e < ${wsCount}u; e += ${NT}u) {
        let nc = e & 15u; let ci = (e >> 4u) & ${CS - 1}u; ${tapLine}
        let co4 = co04 + nc;
        var vw = ${T.v4}(0.0);
        if (c0 + ci < ${Cin}u && co4 < ${Co4}u) { vw = Wt[p.wofs + (tap * ${Cin}u + c0 + ci) * ${Co4}u + co4]; }
        Ws[e] = ${T.put('vw')};
      }`;
  const innerQ = (tapIdx) => `      for (var q = 0u; q < ${Q}u; q++) {
        let rp = q * ${NP}u + (row + ky) * ${PW}u + xs;
${U(3 + K, (i) => `        let x${i} = ${T.get(`Xs[rp + ${i}u]`)};`)}
${U(
  K,
  (kx) => `        {
${U(
  4,
  (cc) => `          {
            let wi = ((${tapIdx(kx)} * ${CS}u + q * 4u + ${cc}u) << 4u) + l.x;
            let b0 = ${T.get('Ws[wi]')}; let b1 = ${T.get('Ws[wi + 8u]')};
${U(4, (x) => `            ${aA}${x} = fma(${T.v4}(x${x + kx}.${XYZW[cc]}), b0, ${aA}${x}); ${aB}${x} = fma(${T.v4}(x${x + kx}.${XYZW[cc]}), b1, ${aB}${x});`)}
          }`,
)}
        }`,
)}
      }`;
  const kLoop =
    K === 3
      ? `    for (var ky = 0u; ky < 3u; ky++) {
${loadW(`let kx = e >> ${wShift}u; let tap = ky * 3u + kx;`)}
      workgroupBarrier();
${initP}${innerQ((kx) => `${kx}u`)}${flushP}
      workgroupBarrier();
    }`
      : `${loadW(`let tap = e >> ${wShift}u;`)}
    workgroupBarrier();
${initP}    for (var ky = 0u; ky < 2u; ky++) {
${innerQ((kx) => `(ky * 2u + ${kx}u)`)}
    }${flushP}
    workgroupBarrier();`;
  return `${T.head}
@group(0) @binding(1) var<storage, read> X: array<${T.v4}>;
@group(0) @binding(2) var<storage, read> Wt: array<${T.v4}>;
@group(0) @binding(3) var<storage, read> Bs: array<vec4f>;
${resid === 'buf' ? `@group(0) @binding(4) var<storage, read> R: array<${T.v4}>;` : ''}
@group(0) @binding(${yBind}) var<storage, read_write> Y: array<${T.v4}>;
var<workgroup> Xs: array<${T.wv4}, ${Q * NP}>;
var<workgroup> Ws: array<${T.wv4}, ${wsCount}>;
@compute @workgroup_size(8, ${WY})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let x0 = wg.x * ${TW}u;
  let y0 = wg.y * ${TH}u;
  let co04 = wg.z * 16u;
  let row = l.y & 7u;
  let xs = (l.y >> 3u) * 4u;
${U(4, (x) => `  var A${x} = vec4f(0.0); var B${x} = vec4f(0.0);`)}
  for (var c0 = 0u; c0 < ${Cin}u; c0 += ${CS}u) {
    let c4 = c0 >> 2u;
    for (var e = li; e < ${Q * NP}u; e += ${NT}u) {
      let q = e & ${Q - 1}u; let idx = e >> ${qShift}u;
      let yy = i32(p.row0 + y0) + p.oy + i32(idx / ${PW}u);
      let xx = i32(x0) + p.ox + i32(idx % ${PW}u);
      var vx = ${T.v4}(0.0);
      if (yy >= 0 && yy < ${Hin} && xx >= 0 && xx < ${Win} && c4 + q < ${Ci4}u) {
        vx = X[(u32(yy) * ${Win}u + u32(xx)) * ${Ci4}u + c4 + q];
      }
      Xs[q * ${NP}u + idx] = ${T.put('vx')};
    }
${kLoop}
  }
  if (y0 + row < p.rows) {
    let coA = co04 + l.x; let coB = coA + 8u;
    let vA = coA < ${Co4}u; let vB = coB < ${Co4}u;
    let bA = select(vec4f(0.0), Bs[min(coA, ${Co4 - 1}u)], vA);
    let bB = select(vec4f(0.0), Bs[min(coB, ${Co4 - 1}u)], vB);
    let oy = (p.row0 + y0 + row) * ${S}u + p.py;
${U(
  4,
  (x) => `    {
      let ox = x0 + xs + ${x}u;
      if (ox < ${Win}u) {
        let o = (oy * ${Win * S}u + ox * ${S}u + p.px) * ${Co4}u + coA;
        if (vA) { Y[o] = ${T.toV(`A${x} + bA${resid === 'buf' ? ` + ${T.toF('R[o]')}` : ''}`)}; }
        if (vB) { Y[o + 8u] = ${T.toV(`B${x} + bB${resid === 'buf' ? ` + ${T.toF('R[o + 8u]')}` : ''}`)}; }
      }
    }`,
)}
  }
}`;
}

// 3 x 3 weights -> one phase's (ph = py * 2 + px) 2 x 2 taps on the input grid, [tap][cin][cout]: rows {0} | {1, 2} for
// py = 0, {0, 1} | {2} for py = 1; columns alike. Already in [tap][cin][cout/4] vec4f layout (no further transpose).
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

// The last layer: 2D LDS-tiled 3 x 3 conv to RGB (8 x 8 tile, 16-channel chunks -> <= 6.25 KB LDS, 9x fewer global reads),
// then clamp((y + 1) / 2, 0, 1). Weights [tap][cin / 4][rgb] as vec4 over 4 input channels. Output Y is always FP32 RGB.
function rgbCode({ Cin, H, W, half = false, wv2u = false }) {
  const Ci4 = Cin / 4,
    T = wv(half, wv2u);
  return `${T.head}
@group(0) @binding(1) var<storage, read> X: array<${T.v4}>;
@group(0) @binding(2) var<storage, read> Wt: array<${T.v4}>;
@group(0) @binding(3) var<storage, read> Bs: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> T: array<${T.wv4}, 400>;
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let x0 = wg.x * 8u; let y0 = wg.y * 8u;
  var s = vec3f(0.0);
  for (var c4 = 0u; c4 < ${Ci4}u; c4 += 4u) {
    for (var e = li; e < 400u; e += 64u) {
      let q = e & 3u; let idx = e >> 2u;
      let yy = i32(p.row0 + y0) + i32(idx / 10u) - 1;
      let xx = i32(x0) + i32(idx % 10u) - 1;
      var v = ${T.v4}(0.0);
      if (yy >= 0 && yy < ${H} && xx >= 0 && xx < ${W} && c4 + q < ${Ci4}u) {
        v = X[(u32(yy) * ${W}u + u32(xx)) * ${Ci4}u + c4 + q];
      }
      T[q * 100u + idx] = ${T.put('v')};
    }
    workgroupBarrier();
    for (var tap = 0u; tap < 9u; tap++) {
      let tp = (l.y + tap / 3u) * 10u + l.x + tap % 3u;
      let wb = (tap * ${Ci4}u + c4) * 3u;
      for (var q = 0u; q < 4u; q++) {
        if (c4 + q < ${Ci4}u) {
          let v = ${T.toF(T.get('T[q * 100u + tp]'))};
          let w = wb + q * 3u;
          s += vec3f(dot(v, ${T.toF('Wt[w]')}), dot(v, ${T.toF('Wt[w + 1u]')}), dot(v, ${T.toF('Wt[w + 2u]')}));
        }
      }
    }
    workgroupBarrier();
  }
  if (y0 + l.y < p.rows && x0 + l.x < ${W}u) {
    let o = ((p.row0 + y0 + l.y) * ${W}u + x0 + l.x) * 3u;
    let r = clamp((s + Bs[0].xyz + 1.0) * 0.5, vec3f(0.0), vec3f(1.0));
    Y[o] = r.x; Y[o + 1u] = r.y; Y[o + 2u] = r.z;
  }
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

// Group norm (32 groups) in three kernels. Reductions and scale/shift always run in FP32 so squared activations
// (up to ~800² = 640,000 > f16 max 65,504) never overflow.
// statsCode: 256-thread coalesced per-row reduction (for C in {128, 256, 512}, every thread stays in one fixed group
// across the entire row stride -> 100% coalesced reads + 2 KB LDS reduction). Scalar fallback if C < 128.
function statsCode({ C, W, half = false }) {
  const C4 = C / 4,
    G4 = C / 128,
    pre = half ? 'enable f16;\n' : '',
    v4 = half ? 'vec4h' : 'vec4f',
    sc = half ? 'f16' : 'f32';
  if (C >= 128 && C % 128 === 0 && C4 <= 256 && 256 % C4 === 0) {
    const copies = 256 / C4;
    return `${pre}${HEAD}
@group(0) @binding(1) var<storage, read> X: array<${v4}>;
@group(0) @binding(2) var<storage, read_write> Pt: array<f32>;
var<workgroup> smS: array<f32, 256>;
var<workgroup> smQ: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (wg.y >= p.rows) { return; }
  let row = p.row0 + wg.y;
  let base = row * ${W * C4}u;
  var s = vec4f(0.0); var q = vec4f(0.0);
  for (var i = li; i < ${W * C4}u; i += 256u) {
    let v = vec4f(X[base + i]);
    s += v;
    q = fma(v, v, q);
  }
  smS[li] = s.x + s.y + s.z + s.w;
  smQ[li] = q.x + q.y + q.z + q.w;
  workgroupBarrier();
  if (li < 32u) {
    var ts = 0.0; var tq = 0.0;
    for (var k = 0u; k < ${copies}u; k++) {
      for (var j = 0u; j < ${G4}u; j++) {
        let idx = k * ${C4}u + li * ${G4}u + j;
        ts += smS[idx]; tq += smQ[idx];
      }
    }
    let o = (row * 32u + li) * 2u;
    Pt[o] = ts; Pt[o + 1u] = tq;
  }
}`;
  }
  const CG = C / 32;
  return `${pre}${HEAD}
@group(0) @binding(1) var<storage, read> X: array<${sc}>;
@group(0) @binding(2) var<storage, read_write> Pt: array<f32>;
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows) { return; }
  let row = p.row0 + g.y; var s = 0.0; var q = 0.0;
  for (var x = 0u; x < ${W}u; x++) {
    let b = (row * ${W}u + x) * ${C}u + g.x * ${CG}u;
    for (var j = 0u; j < ${CG}u; j++) { let v = f32(X[b + j]); s += v; q = fma(v, v, q); }
  }
  let o = (row * 32u + g.x) * 2u; Pt[o] = s; Pt[o + 1u] = q;
}`;
}
function finalCode({ C, H, W, eps }) {
  const CG = C / 32;
  return `${HEAD}
@group(0) @binding(1) var<storage, read> Pt: array<f32>;
@group(0) @binding(2) var<storage, read> Gm: array<f32>;
@group(0) @binding(3) var<storage, read> Bt: array<f32>;
@group(0) @binding(4) var<storage, read_write> AB: array<f32>;
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3u) {
  var s = 0.0; var q = 0.0;
  for (var r = 0u; r < ${H}u; r++) { let o = (r * 32u + g.x) * 2u; s += Pt[o]; q += Pt[o + 1u]; }
  let n = ${(H * W * CG).toFixed(1)}; let mean = s / n; let rs = inverseSqrt(max(q / n - mean * mean, 0.0) + ${eps});
  for (var j = 0u; j < ${CG}u; j++) { let c = g.x * ${CG}u + j; let a = Gm[c] * rs; AB[c] = a; AB[${C}u + c] = Bt[c] - mean * a; }
  _ = p.rows;
}`;
}
function applyCode({ C, W, silu, half = false }) {
  const C4 = C / 4,
    pre = half ? 'enable f16;\n' : '',
    v4 = half ? 'vec4h' : 'vec4f',
    cast = half ? 'vec4h' : '';
  return `${pre}${HEAD}
@group(0) @binding(1) var<storage, read> X: array<${v4}>;
@group(0) @binding(2) var<storage, read> AB: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<${v4}>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows || g.x >= ${W * C4}u) { return; }
  let i = (p.row0 + g.y) * ${W * C4}u + g.x; let c = g.x % ${C4}u;
  ${silu ? `let y = vec4f(X[i]) * AB[c] + AB[${C4}u + c]; Y[i] = ${cast}(y / (1.0 + exp(-y)));` : `Y[i] = ${cast}(vec4f(X[i]) * AB[c] + AB[${C4}u + c]);`}
}`;
}
function addCode({ C, W, half = false }) {
  const WC4 = (W * C) / 4,
    pre = half ? 'enable f16;\n' : '',
    v4 = half ? 'vec4h' : 'vec4f';
  return `${pre}${HEAD}
@group(0) @binding(1) var<storage, read> X: array<${v4}>;
@group(0) @binding(2) var<storage, read_write> Y: array<${v4}>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= p.rows || g.x >= ${WC4}u) { return; }
  let i = (p.row0 + g.y) * ${WC4}u + g.x; Y[i] = ${half ? 'vec4h(vec4f(Y[i]) + vec4f(X[i]))' : 'Y[i] + X[i]'};
}`;
}

// Attention over N tokens of C channels, one head:
// scoreCode: tiled 32 x 32 GEMM S = Q K^T / sqrt(C) (64 threads, <= 5.0 KB LDS, 0 bank conflicts, 64x fewer global reads).
// Attention scores S stay FP32 so softmax is exact in both FP32 and FP16 modes.
function scoreCode({ C, N, half = false, wv2u = false }) {
  const C4 = C / 4,
    scale = (1 / Math.sqrt(C)).toFixed(9),
    T = wv(half, wv2u);
  return `${T.head}
@group(0) @binding(1) var<storage, read> Q: array<${T.v4}>;
@group(0) @binding(2) var<storage, read> K: array<${T.v4}>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;
var<workgroup> Qs: array<${T.wv4}, 160>;
var<workgroup> Ks: array<${T.wv4}, 160>;
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let m0 = wg.y * 32u; let n0 = wg.x * 32u;
${U(4, (i) => U(4, (j) => `  var a${i}${j} = 0.0;`))}
  for (var k4 = 0u; k4 < ${C4}u; k4 += 4u) {
    for (var e = li; e < 128u; e += 64u) {
      let r = e >> 2u; let c = e & 3u;
      var vq = ${T.v4}(0.0);
      if (m0 + r < p.rows && k4 + c < ${C4}u) { vq = Q[(p.row0 + m0 + r) * ${C4}u + k4 + c]; }
      Qs[r * 5u + c] = ${T.put('vq')};
      var vk = ${T.v4}(0.0);
      if (n0 + r < ${N}u && k4 + c < ${C4}u) { vk = K[(n0 + r) * ${C4}u + k4 + c]; }
      Ks[r * 5u + c] = ${T.put('vk')};
    }
    workgroupBarrier();
${U(
  4,
  (kq) => `    {
${U(4, (i) => `      let q${i} = ${T.toF(T.get(`Qs[(l.y * 4u + ${i}u) * 5u + ${kq}u]`))};`)}
${U(4, (j) => `      let k${j} = ${T.toF(T.get(`Ks[(l.x * 4u + ${j}u) * 5u + ${kq}u]`))};`)}
${U(4, (i) => U(4, (j) => `      a${i}${j} += dot(q${i}, k${j});`))}
    }`,
)}
    workgroupBarrier();
  }
${U(
  4,
  (i) =>
    U(
      4,
      (j) => `  if (m0 + l.y * 4u + ${i}u < p.rows && n0 + l.x * 4u + ${j}u < ${N}u) {
    S[(p.row0 + m0 + l.y * 4u + ${i}u) * ${N}u + n0 + l.x * 4u + ${j}u] = a${i}${j} * ${scale};
  }`,
    ),
)}
}`;
}

// softmaxCode: 128-thread parallel row softmax (0.5 KB LDS). For N <= 1024 and multiple of 128 (FLUX.2: N = 1024),
// keeps 8 floats in registers for a single global read + single global write. General loop fallback for any other N.
function softmaxCode({ N }) {
  const fast = N <= 1024 && N % 128 === 0,
    E = fast ? N / 128 : 0;
  const body = fast
    ? `${U(E, (k) => `  let v${k} = S[b + li + ${k * 128}u];`)}
  var lm = v0;
${U(E - 1, (k) => `  lm = max(lm, v${k + 1});`)}
  sm[li] = lm;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (li < s) { sm[li] = max(sm[li], sm[li + s]); } workgroupBarrier(); }
  let m = sm[0];
  workgroupBarrier();
${U(E, (k) => `  let e${k} = exp(v${k} - m);`)}
  sm[li] = ${Array.from({ length: E }, (_, k) => `e${k}`).join(' + ')};
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (li < s) { sm[li] += sm[li + s]; } workgroupBarrier(); }
  let inv = 1.0 / sm[0];
${U(E, (k) => `  S[b + li + ${k * 128}u] = e${k} * inv;`)}`
    : `  var lm = -3.4028234e38;
  for (var j = li; j < ${N}u; j += 128u) { lm = max(lm, S[b + j]); }
  sm[li] = lm;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (li < s) { sm[li] = max(sm[li], sm[li + s]); } workgroupBarrier(); }
  let m = sm[0];
  workgroupBarrier();
  var ls = 0.0;
  for (var j = li; j < ${N}u; j += 128u) { let e = exp(S[b + j] - m); S[b + j] = e; ls += e; }
  sm[li] = ls;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (li < s) { sm[li] += sm[li + s]; } workgroupBarrier(); }
  let inv = 1.0 / sm[0];
  for (var j = li; j < ${N}u; j += 128u) { S[b + j] = S[b + j] * inv; }`;
  return `${HEAD}
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
var<workgroup> sm: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (wg.y >= p.rows) { return; }
  let b = (p.row0 + wg.y) * ${N}u;
${body}
}`;
}

// mixCode: tiled 32 x 64 GEMM O = S V (128 threads, <= 6.1 KB LDS, 0 bank conflicts, bounds-guarded for any C and N).
function mixCode({ C, N, half = false, wv2u = false }) {
  const C4 = C / 4,
    T = wv(half, wv2u);
  return `${T.head}
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<${T.v4}>;
@group(0) @binding(3) var<storage, read_write> O: array<${T.v4}>;
var<workgroup> Ss: array<f32, 544>;
var<workgroup> Vs: array<${T.wv4}, 256>;
@compute @workgroup_size(8, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let m0 = wg.y * 32u; let n04 = wg.x * 16u;
  var a00 = vec4f(0.0); var a01 = vec4f(0.0);
  var a10 = vec4f(0.0); var a11 = vec4f(0.0);
  for (var j0 = 0u; j0 < ${N}u; j0 += 16u) {
    for (var e = li; e < 512u; e += 128u) {
      let r = e >> 4u; let c = e & 15u;
      var sv = 0.0;
      if (m0 + r < p.rows && j0 + c < ${N}u) { sv = S[(p.row0 + m0 + r) * ${N}u + j0 + c]; }
      Ss[r * 17u + c] = sv;
    }
    for (var e = li; e < 256u; e += 128u) {
      let r = e >> 4u; let nc = e & 15u;
      var vv = ${T.v4}(0.0);
      if (j0 + r < ${N}u && n04 + nc < ${C4}u) { vv = V[(j0 + r) * ${C4}u + n04 + nc]; }
      Vs[e] = ${T.put('vv')};
    }
    workgroupBarrier();
    let r0 = l.y * 2u; let r1 = r0 + 1u;
    for (var k = 0u; k < 16u; k++) {
      let s0 = Ss[r0 * 17u + k]; let s1 = Ss[r1 * 17u + k];
      let v0 = ${T.toF(T.get('Vs[k * 16u + l.x]'))}; let v1 = ${T.toF(T.get('Vs[k * 16u + l.x + 8u]'))};
      a00 = fma(vec4f(s0), v0, a00); a01 = fma(vec4f(s0), v1, a01);
      a10 = fma(vec4f(s1), v0, a10); a11 = fma(vec4f(s1), v1, a11);
    }
    workgroupBarrier();
  }
  let r0 = m0 + l.y * 2u; let r1 = r0 + 1u;
  let c0 = n04 + l.x; let c1 = c0 + 8u;
  if (r0 < p.rows) {
    let o = (p.row0 + r0) * ${C4}u;
    if (c0 < ${C4}u) { O[o + c0] = ${T.toV('a00')}; }
    if (c1 < ${C4}u) { O[o + c1] = ${T.toV('a01')}; }
  }
  if (r1 < p.rows) {
    let o = (p.row0 + r1) * ${C4}u;
    if (c0 < ${C4}u) { O[o + c0] = ${T.toV('a10')}; }
    if (c1 < ${C4}u) { O[o + c1] = ${T.toV('a11')}; }
  }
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
  const B = GPUBufferUsage;
  const fuse = opts.fuse !== false; // fuse conv+add residuals (pass { fuse: false } only for step-by-step pre-add tap debugging)
  const half = !!opts.half && device.features.has('shader-f16') && typeof Float16Array === 'function';
  const wv2u = half && (await bitcastOK(device));
  const elemB = half ? 2 : 4;
  const align = device.limits?.minStorageBufferOffsetAlignment || 256;
  const alignUp = (n, a = 16) => Math.ceil(n / a) * a;
  let bytes = 0,
    destroyed = false;
  const buffer = (size, usage = B.STORAGE) => {
    size = alignUp(size, 16);
    const b = device.createBuffer({ size, usage });
    made.push(b);
    bytes += size;
    return b;
  };
  // A buffer of len values (FP16 when asHalf else FP32) for tensor name, filled as the weights arrive (feedTensors, after
  // the steps are laid out), so the file is never whole in memory. make(w) -> Float32Array (null/omitted: upload raw w
  // directly), or putStream(name, len, upload(w, buf), asHalf) for phase-by-phase streamed uploads without giant JS arrays.
  const wants = [];
  let h16 = null; // reused FP16 upload scratch; freed once feedTensors finishes
  const writeF = (buf, byteOffset, src, asHalf) => {
    if (!asHalf) {
      device.queue.writeBuffer(buf, byteOffset, src.buffer, src.byteOffset, src.byteLength);
      return;
    }
    const len = src.length + (src.length & 1); // writeBuffer requires 4-byte multiples
    if (!(h16?.length >= len)) h16 = new Float16Array(len);
    const a = h16.subarray(0, len);
    a.set(src);
    if (len > src.length) a[len - 1] = 0;
    device.queue.writeBuffer(buf, byteOffset, a.buffer, a.byteOffset, a.byteLength);
  };
  const putStream = (name, len, upload, asHalf = false) => {
    const t = man.tensors[name],
      b = buffer(len * (asHalf ? 2 : 4), B.STORAGE | B.COPY_DST);
    wants.push({
      off: t.off,
      n: t.shape.reduce((a, b) => a * b, 1),
      use: async (w) => {
        if (!destroyed) await upload(w, b);
      },
    });
    return b;
  };
  const put = (name, len, make = null, asHalf = false) =>
    putStream(
      name,
      len,
      async (w, b) => {
        const a = make ? await make(w) : w;
        if (!destroyed) writeF(b, 0, a, asHalf);
      },
      asHalf,
    );
  const tensor = new Map(),
    upW = (name, asHalf) => {
      const key = asHalf ? name + ':h' : name;
      if (!tensor.has(key))
        tensor.set(
          key,
          put(name, man.tensors[name].shape.reduce((a, b) => a * b, 1), null, asHalf),
        );
      return tensor.get(key);
    },
    up = (name) => upW(name, half), // conv weights: FP16 when half, else FP32
    up32 = (name) => upW(name, false); // biases and GroupNorm parameters: always FP32

  // Channels of each step's output + exact per-register peak byte size + backward register liveness (for safe aliasing & fusion).
  const steps = man.steps;
  const chan = [];
  const regSize = [32 * 32 * 32 * elemB, 16, 16]; // reg[0] always holds at least the 32x32x32 latent
  {
    const rc = { 0: 32 };
    steps.forEach((s, k) => {
      rc[s.dst] = chan[k] = s.cout || s.c || rc[s.src];
      if (s.op !== 'rgb' && typeof s.dst === 'number')
        regSize[s.dst] = Math.max(regSize[s.dst], s.size * s.size * chan[k] * elemB);
    });
  }
  const liveAfter = new Array(steps.length);
  {
    const live = new Set();
    for (let k = steps.length - 1; k >= 0; k--) {
      liveAfter[k] = new Set(live);
      const s = steps[k];
      if (s.op === 'add') {
        if (typeof s.dst === 'number') live.add(s.dst);
        if (typeof s.src === 'number') live.add(s.src);
      } else {
        if (typeof s.dst === 'number') live.delete(s.dst);
        if (typeof s.src === 'number') live.add(s.src);
      }
    }
  }
  const maxReg = Math.max(...regSize);
  const reg = regSize.map((sz) => buffer(sz, B.STORAGE | B.COPY_DST | B.COPY_SRC));
  // External latent input is always 32x32x32 FP32; in FP16 mode a tiny 128 KB staging buffer is cast into reg[0].
  const latentBuf = half ? buffer(32 * 32 * 32 * 4, B.STORAGE | B.COPY_DST | B.COPY_SRC) : reg[0];
  const image = buffer(65536 * 3 * 4, B.STORAGE | B.COPY_SRC);
  let imageOut = null; // lazy: only created if readImage() / decode() is called (map.html never reads pixels back)
  let regOut = null; // lazy: only created if tap() is called in tests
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
  // workgroups, cost (multiply-adds or elements per row), compute (true for GEMM/conv, false for elementwise),
  // rowAlign (band-row quantization), par: [{ oy, ox, wofs, py, px }] (one dispatch each, per band) }
  const ops = [],
    op = (step, code, bufs, rows, wg, cost, { par = [{}], compute = false, rowAlign = 1 } = {}) =>
      ops.push({ step, code, bufs, rows, wg, cost, par, compute, rowAlign });

  const conv1 = (k, src, dst, w, bias, { Cin, Cout, size, resid = null, residBuf = null }) => {
    const bufs = resid === 'buf' ? [src, w, bias, residBuf, dst] : [src, w, bias, dst];
    op(
      k,
      gemm1x1Code({ Cin, Cout, Win: size, resid, half, wv2u }),
      bufs,
      size,
      (r) => [Math.ceil(Cout / 64), Math.ceil((r * size) / 64), 1],
      size * Cin * Cout,
      { compute: true, rowAlign: Math.max(1, Math.ceil(64 / size)) },
    );
  };
  const conv3 = (k, src, dst, w, bias, { Cin, Cout, size, upc = false, resid = null, residBuf = null }) => {
    const Hin = upc ? size / 2 : size,
      K = upc ? 2 : 3,
      per = (upc ? 4 : 9) * Cin * (Cout / 4);
    const par = upc
      ? [0, 1, 2, 3].map((ph) => ({
          oy: (ph >> 1) - 1,
          ox: (ph & 1) - 1,
          wofs: ph * per,
          py: ph >> 1,
          px: ph & 1,
        }))
      : [{ oy: -1, ox: -1 }];
    const bufs = resid === 'buf' ? [src, w, bias, residBuf, dst] : [src, w, bias, dst],
      tw = Hin <= 32 ? 8 : 16;
    op(
      k,
      convCode({ K, Cin, Cout, Hin, Win: Hin, up: !!upc, resid, half, wv2u }),
      bufs,
      Hin,
      (r) => [Math.ceil(Hin / tw), Math.ceil(r / 8), Math.ceil(Cout / 64)],
      Hin * (upc ? 16 : 9) * Cin * Cout,
      { par, compute: true, rowAlign: 8 },
    );
  };
  const norm = (k, src, dst, n, size, silu) => {
    const o = { C: n.c, H: size, W: size, eps: n.eps, silu, half };
    op(k, statsCode(o), [src, part], size, (r) => [1, r, 1], size * n.c);
    op(k, finalCode(o), [part, up32(n.g), up32(n.b), ab], 1, () => [1, 1, 1], 1);
    op(k, applyCode(o), [src, ab, dst], size, (r) => [Math.ceil((size * (n.c / 4)) / 256), r, 1], size * n.c);
  };
  const tmp = new Map(),
    temp = (name, size) => {
      if (!tmp.has(name)) tmp.set(name, buffer(size));
      return tmp.get(name);
    };
  const slice = (buf, offset, size) => ({ buffer: buf, offset, size });

  if (half) op(-1, castLatentCode(), [latentBuf, reg[0]], 1, () => [32, 1, 1], 32768);

  let tY = performance.now(); // arranging the weights is done on the page's thread: a step at a time, with breaks
  for (let k = 0; k < steps.length; k++) {
    const s = steps[k],
      next = fuse ? steps[k + 1] : null,
      src = reg[s.src],
      dst = s.dst === 'image' ? image : reg[s.dst];
    if (s.op === 'conv1') {
      // Fuse ResNet shortcut conv1(src -> tmp) + add(tmp -> out) into in-place conv1(src -> out, resid='inplace')
      // whenever tmp is dead after the add and out != src (saves reading/writing 32-96 MB at 128² & 256²).
      const fuseShortcut =
        next &&
        next.op === 'add' &&
        next.src === s.dst &&
        next.dst !== s.src &&
        next.dst !== s.dst &&
        next.size === s.size &&
        !liveAfter[k + 1].has(s.dst);
      if (fuseShortcut) {
        conv1(k + 1, src, reg[next.dst], up(s.w), up32(s.b), {
          Cin: s.cin,
          Cout: s.cout,
          size: s.size,
          resid: 'inplace',
        });
        k++;
      } else {
        conv1(k, src, dst, up(s.w), up32(s.b), { Cin: s.cin, Cout: s.cout, size: s.size });
      }
    } else if (s.op === 'conv3' && s.up) {
      // Stream one upsample phase at a time into the GPU buffer (avoids allocating a 24 MB 4-phase array on JS heap).
      const n = 4 * s.cin * s.cout;
      const w4 = putStream(
        s.w,
        4 * n,
        async (w, b) => {
          for (let ph = 0; ph < 4; ph++) {
            if (destroyed) return;
            const a = upWeights(w, s.cin, s.cout, ph);
            writeF(b, ph * n * elemB, a, half);
            await new Promise((r) => setTimeout(r));
          }
        },
        half,
      );
      conv3(k, src, dst, w4, up32(s.b), { Cin: s.cin, Cout: s.cout, size: s.size, upc: true });
    } else if (s.op === 'conv3') {
      // Fuse ResNet residual conv3(src -> dst) + add(skip -> dst) into a single conv3 reading skip as binding(4).
      const fuseResid =
        next &&
        next.op === 'add' &&
        next.dst === s.dst &&
        next.src !== s.dst &&
        next.size === s.size;
      if (fuseResid) {
        conv3(k + 1, src, dst, up(s.w), up32(s.b), {
          Cin: s.cin,
          Cout: s.cout,
          size: s.size,
          resid: 'buf',
          residBuf: reg[next.src],
        });
        k++;
      } else {
        conv3(k, src, dst, up(s.w), up32(s.b), { Cin: s.cin, Cout: s.cout, size: s.size });
      }
    } else if (s.op === 'norm') norm(k, src, dst, s, s.size, s.silu);
    else if (s.op === 'add')
      op(
        k,
        addCode({ C: chan[k], W: s.size, half }),
        [src, dst],
        s.size,
        (r) => [Math.ceil((s.size * (chan[k] / 4)) / 256), r, 1],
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
        rgbCode({ Cin: s.cin, H: s.size, W: s.size, half, wv2u }),
        [src, put(s.w, 9 * s.cin * 3, (w) => rgbWeights(w, s.cin), half), put(s.b, 4, bias, false), dst],
        s.size,
        (r) => [Math.ceil(s.size / 8), Math.ceil(r / 8), 1],
        s.size * 27 * s.cin,
        { compute: true, rowAlign: 8 },
      );
    } else if (s.op === 'attn') {
      const C = s.norm.c,
        N = s.size * s.size,
        ncBytes = alignUp(N * C * elemB, align),
        nnBytes = alignUp(N * N * 4, align),
        o = { C, N, half, wv2u };
      // Alias all attention temporaries (h, q, k, v, o, S) onto dead regions of reg[0..2] with strictly
      // disjoint GPUBuffers per dispatch (WebGPU usage-scope safe!). Falls back to temp() if a manifest can't fit.
      const freeReg = [0, 1, 2].find((r) => r !== s.src && r !== s.dst && !liveAfter[k].has(r));
      const canAlias =
        freeReg !== undefined &&
        s.src !== s.dst &&
        regSize[freeReg] >= Math.max(ncBytes, nnBytes) &&
        regSize[s.dst] >= 3 * ncBytes &&
        regSize[s.src] >= 2 * ncBytes;
      let hBuf, qBuf, kBuf, vBuf, oBuf, sBuf, srcSlice;
      if (canAlias) {
        hBuf = slice(reg[freeReg], 0, ncBytes);
        sBuf = slice(reg[freeReg], 0, nnBytes); // overwrites hBuf once Q/K/V are done
        qBuf = slice(reg[s.dst], 0, ncBytes);
        kBuf = slice(reg[s.dst], ncBytes, ncBytes);
        vBuf = slice(reg[s.dst], 2 * ncBytes, ncBytes);
        srcSlice = slice(reg[s.src], 0, ncBytes);
        oBuf = slice(reg[s.src], ncBytes, ncBytes); // preserves src at [0, ncBytes)
      } else {
        const tb = (n) => temp(n, N * C * elemB);
        hBuf = tb('h');
        qBuf = tb('q');
        kBuf = tb('k');
        vBuf = tb('v');
        oBuf = tb('o');
        sBuf = temp('S', N * N * 4);
        srcSlice = src;
      }
      norm(k, srcSlice, hBuf, s.norm, s.size, false);
      conv1(k, hBuf, qBuf, up(s.q.w), up32(s.q.b), { Cin: C, Cout: C, size: s.size });
      conv1(k, hBuf, kBuf, up(s.k.w), up32(s.k.b), { Cin: C, Cout: C, size: s.size });
      conv1(k, hBuf, vBuf, up(s.v.w), up32(s.v.b), { Cin: C, Cout: C, size: s.size });
      op(k, scoreCode(o), [qBuf, kBuf, sBuf], N, (r) => [Math.ceil(N / 32), Math.ceil(r / 32), 1], N * C, {
        compute: true,
        rowAlign: 32,
      });
      op(k, softmaxCode(o), [sBuf], N, (r) => [1, r, 1], N * 3);
      op(k, mixCode(o), [sBuf, vBuf, oBuf], N, (r) => [Math.ceil(C / 64), Math.ceil(r / 32), 1], N * C, {
        compute: true,
        rowAlign: 32,
      });
      // Final output projection + residual add fused into one pass (within the single attn step k, so tap(k) is exact)
      conv1(k, oBuf, dst, up(s.o.w), up32(s.o.b), {
        Cin: C,
        Cout: C,
        size: s.size,
        resid: 'buf',
        residBuf: srcSlice,
      });
    }
    if (performance.now() - tY > 8) {
      await new Promise((r) => setTimeout(r));
      tY = performance.now();
    }
  }
  const stage = opts.onStage || (() => {}); // what the build is doing, for the page to show
  stage('compiling its shaders');
  let compileAll = null;
  try {
    compileAll = (async () => {
      let tC = performance.now();
      const jobs = [];
      for (const o of ops) {
        if (destroyed) return;
        const n = o.bufs.length - 1;
        if (!pipes.has(o.code)) {
          pipe(o.code, n);
          if (performance.now() - tC > 6) {
            await new Promise((r) => setTimeout(r));
            tC = performance.now();
          }
        }
        jobs.push(
          pipe(o.code, n).then((p) => {
            if (destroyed) return;
            o.pipe = p;
            o.makeGroup = (params) =>
              device.createBindGroup({
                layout: layout(n),
                entries: [
                  { binding: 0, resource: { buffer: params, size: 32 } },
                  ...o.bufs.map((b, i) => ({
                    binding: i + 1,
                    resource: b.buffer ? b : { buffer: b },
                  })),
                ],
              });
          }),
        );
      }
      await Promise.all(jobs);
    })();
    await Promise.all([feedTensors(device, weights, wants), compileAll]); // while the shaders compile
    wants.length = 0;
    h16 = null;
  } catch (e) {
    wants.length = 0;
    h16 = null;
    destroyed = true;
    if (compileAll) compileAll.catch(() => {});
    throw e;
  }

  // The decode as dispatches: each op cut into bands of rows, one dispatch per band and parameter set, each with an
  // estimate of its time (ms). Their parameters sit in one uniform buffer, 256 bytes apart.
  let disp = [],
    params = null,
    paramsBytes = 0;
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
    if (params) {
      params.destroy();
      bytes -= paramsBytes;
    }
    paramsBytes = alignUp(data.byteLength, 16);
    params = device.createBuffer({ size: paramsBytes, usage: B.UNIFORM | B.COPY_DST });
    bytes += paramsBytes;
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
    let lastPipe = null;
    for (let i = from; i < to; i++) {
      const d = disp[i];
      if (d.o.pipe !== lastPipe) {
        c.setPipeline(d.o.pipe);
        lastPipe = d.o.pipe;
      }
      c.setBindGroup(0, d.o.group, [d.off]);
      c.dispatchWorkgroups(...d.o.wg(d.rows));
    }
    c.end();
    if (tail) tail(e, fence);
    if (fence) fence.end(e);
    device.queue.submit([e.finish()]);
  };
  const done = () => device.queue.onSubmittedWorkDone();

  // Each op's time on this GPU, then its bands: BAND_MS per individual phase dispatch (whole workgroups of rows for
  // tiled ops). Probes one light 32² conv first to calibrate this GPU's actual compute rate before initial banding, so
  // fast GPUs keep full workgroup occupancy (avoiding artificial tiny-band death spirals) while slower laptops, iGPUs,
  // and phones still get safe <= 3 ms bands before measure() runs.
  const BAND_MS = 3.0;
  let macsPerMs = 1.2e9,
    elemPerMs = 8e6;
  const guess = (o) => (o.cost * o.rows) / (o.compute ? macsPerMs : elemPerMs);
  const bandOf = (o) => {
    const q = o.rowAlign || 1,
      perPar = (o.ms || 0) / o.par.length;
    if (!(perPar > BAND_MS)) return o.rows;
    return Math.max(q, Math.floor((o.rows * BAND_MS) / perPar / q) * q);
  };
  async function measure(reps = 2) {
    const stamps = device.features.has('timestamp-query');
    let wallWait = Infinity;
    if (!stamps) {
      for (let r = 0; r < 4; r++) {
        const t0 = performance.now();
        await done();
        wallWait = Math.min(wallWait, performance.now() - t0);
      }
    }
    const readStamps = async (e, qs, res, out, firstQ, nPairs) => {
      const sz = 16 * nPairs;
      e.resolveQuerySet(qs, firstQ, 2 * nPairs, res, 0);
      e.copyBufferToBuffer(res, 0, out, 0, sz);
      device.queue.submit([e.finish()]);
      await out.mapAsync(GPUMapMode.READ, 0, sz);
      try {
        return new BigUint64Array(out.getMappedRange(0, sz).slice(0));
      } finally {
        out.unmap();
      }
    };
    // Step 1: calibrate this GPU's real MAC/ms rate on one light unbanded 32² conv (only ~2.4G MACs: <0.5 ms on desktop,
    // ~5-15 ms on slow iGPUs/phones) so initial banding matches the actual hardware instead of hardcoding 1.2e9.
    const probeOp = ops.find((o) => o.compute && o.par.length === 1 && o.rows <= 32 && o.cost * o.rows >= 1e9);
    if (probeOp) {
      plan((o) => o.rows);
      const pi = disp.findIndex((d) => d.o === probeOp);
      if (pi >= 0) {
        let pBest = Infinity;
        if (stamps) {
          const qs = device.createQuerySet({ type: 'timestamp', count: 2 }),
            res = device.createBuffer({ size: 16, usage: B.QUERY_RESOLVE | B.COPY_SRC }),
            out = device.createBuffer({ size: 16, usage: B.MAP_READ | B.COPY_DST });
          try {
            for (let r = 0; r < 2; r++) {
              const e = device.createCommandEncoder(),
                c = e.beginComputePass({
                  timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
                });
              c.setPipeline(probeOp.pipe);
              c.setBindGroup(0, probeOp.group, [disp[pi].off]);
              c.dispatchWorkgroups(...probeOp.wg(disp[pi].rows));
              c.end();
              const ns = await readStamps(e, qs, res, out, 0, 1);
              const d = Number(ns[1] - ns[0]) / 1e6;
              if (d > 0.02) pBest = Math.min(pBest, d);
            }
          } finally {
            qs.destroy();
            res.destroy();
            out.destroy();
          }
        } else {
          // Run 1 probe first (safe on slow phones/iGPUs); if fast (< 6 ms), repeat 8x in one pass to average out IPC jitter.
          const runN = async (n) => {
            const t0 = performance.now(),
              e = device.createCommandEncoder(),
              c = e.beginComputePass();
            c.setPipeline(probeOp.pipe);
            c.setBindGroup(0, probeOp.group, [disp[pi].off]);
            for (let k = 0; k < n; k++) c.dispatchWorkgroups(...probeOp.wg(disp[pi].rows));
            c.end();
            device.queue.submit([e.finish()]);
            await done();
            return (performance.now() - t0 - wallWait) / n;
          };
          const d1 = await runN(1);
          if (d1 < 6) {
            const d8 = await runN(8);
            if (d8 > 0.05) pBest = d8;
            else if (d1 > 0.05) pBest = d1;
          } else if (d1 > 0.05) {
            pBest = d1;
          }
        }
        if (Number.isFinite(pBest) && pBest > 0.02) {
          macsPerMs = Math.max(0.2e9, Math.min(120e9, (probeOp.cost * probeOp.rows) / pBest));
          elemPerMs = Math.max(8e6, (macsPerMs / 1.2e9) * 8e6);
        }
      }
    }
    for (const o of ops) o.ms = guess(o);
    plan(bandOf);
    if (!stamps) return; // calibrated macsPerMs already scales every op accurately without per-op IPC jitter
    const first = [];
    for (let i = 0; i < disp.length; i++) if (i === 0 || disp[i].o !== disp[i - 1].o) first.push(i); // each op's first band
    const t = first.map(() => Infinity);
    const qs = device.createQuerySet({ type: 'timestamp', count: 2 * first.length }),
      res = device.createBuffer({
        size: 16 * first.length,
        usage: B.QUERY_RESOLVE | B.COPY_SRC,
      }),
      out = device.createBuffer({
        size: 16 * first.length,
        usage: B.MAP_READ | B.COPY_DST,
      });
    try {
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
          const ns = await readStamps(e, qs, res, out, 2 * a, b - a);
          for (let k = a; k < b; k++) {
            const d = Number(ns[2 * (k - a) + 1] - ns[2 * (k - a)]) / 1e6;
            if (d > 0) t[k] = Math.min(t[k], d);
          }
          a = b;
        }
    } finally {
      qs.destroy();
      res.destroy();
      out.destroy();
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
  let totalMs = 0;
  try {
    await measure();
    totalMs = ops.reduce((a, o) => a + (o.ms || 0), 0);
  } catch (e) {
    if (params) {
      params.destroy();
      params = null;
    }
    throw e;
  }

  const read = async (src, out, size, asHalf = false) => {
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(src, 0, out, 0, size);
    device.queue.submit([e.finish()]);
    await out.mapAsync(GPUMapMode.READ, 0, size);
    try {
      const buf = out.getMappedRange(0, size).slice(0);
      return asHalf ? Float32Array.from(new Float16Array(buf)) : new Float32Array(buf);
    } finally {
      out.unmap();
    }
  };

  // A decode is submitted a slice at a time: dispatches adding up to about sliceMs, then a wait for the GPU to finish
  // them (or, with self.queue, for the queue to take the next one), so Chrome's compositor, other browser tabs, and the
  // page's drawing get clean GPU turns in between and a pause takes effect within one slice. Always stays sliced even
  // when hidden so switching tabs never blasts an unpreemptible whole-network compute pass onto the shared GPU.
  const SLICE_MS = 5;
  let busy = false,
    paused = null,
    cancelled = false,
    timeScale = 1; // live EMA of actual GPU slice time / measured band estimate

  async function runInner({ head, tail, tap } = {}) {
    cancelled = false;
    // With self.fence, each submit's pass is timed and its fence is what the slice waits on. ms: their sum, undefined
    // once any of them has no time (no GPU timestamps here).
    let ms = 0,
      store,
      passes = 0,
      prevDone = null;
    const fences = [];
    const pipeLocal = totalMs > 0 && totalMs < 90;
    const timed = (f, last, rawEst) => {
      const p = f.done().then((t) => {
        if (last) store = t[2];
        if (t[1] === undefined) ms = undefined;
        else {
          if (ms !== undefined) ms += t[1];
          if (t[1] > 0.2 && rawEst > 0.2) {
            const r = Math.min(4, Math.max(0.5, t[1] / rawEst));
            timeScale = 0.75 * timeScale + 0.25 * r;
          }
        }
      });
      p.catch(() => {});
      fences.push(p);
      return p;
    }; // awaited below; a lost GPU rejects there
    for (let i = 0; i < disp.length; ) {
      if (paused) await paused.promise;
      if (cancelled || destroyed) throw new Error('cancelled');
      const whole = !(self.sliceMs < 1e8),
        budget = self.sliceMs;
      let j = i,
        rawEst = 0,
        est = 0;
      while (
        j < disp.length &&
        (j === i || whole || est + disp[j].ms * timeScale <= budget) &&
        !(tap && j > i && disp[j].o.step !== disp[i].o.step)
      ) {
        rawEst += disp[j].ms;
        est += disp[j].ms * timeScale;
        j++;
      }
      const last = j === disp.length,
        queue = self.queue && !whole && !tap ? self.queue : null;
      let submitted = false,
        curDone = null;
      const go = () => {
        if (cancelled || destroyed || paused) return;
        submitted = true;
        const f = self.fence ? self.fence() : null;
        submit(i, j, f, i === 0 && head, last && tail);
        passes++;
        return (f && timed(f, last, rawEst)) || done();
      };
      if (queue) {
        await queue(est, go);
        if (cancelled || destroyed) throw new Error('cancelled');
        if (!submitted) continue; // pause() arrived while queued: hold at top of loop and retry slice i on resume()
      } else {
        curDone = go();
      }
      if (tap) {
        const k = disp[i].o.step;
        if (k >= 0) {
          const s = steps[k];
          regOut ||= buffer(maxReg, B.MAP_READ | B.COPY_DST);
          if ((j === disp.length || disp[j].o.step !== k) && s.dst !== 'image')
            await tap(k, () => read(reg[s.dst], regOut, s.size * s.size * chan[k] * elemB, half));
        }
      }
      i = j;
      if (!whole && i < disp.length) {
        if (!queue) {
          curDone.catch(() => {});
          if (pipeLocal) {
            // Fast GPU: keep 1 slice ahead (<= 2 in flight) for high GPU utilization without stalling the compositor.
            if (prevDone) await prevDone;
            prevDone = curDone;
          } else {
            await curDone;
            await new Promise((r) => setTimeout(r, 0));
          }
        }
        if (self.onSlice) self.onSlice(i, disp.length);
      }
    }
    await (fences.length ? Promise.all(fences) : done());
    self.ms = { dec: fences.length ? ms : undefined, passes };
    if (cancelled || destroyed) throw new Error('cancelled');
    return { ...self.ms, store };
  }

  async function withBusy(fn) {
    if (destroyed) throw new Error('the full decoder was destroyed');
    if (busy) throw new Error('the full decoder is busy');
    busy = true;
    try {
      return await fn();
    } finally {
      busy = false;
      resume();
    } // a pause that came too late to hold anything does not hold the next decode
  }
  // run({ head, tail, tap }): one decode on the GPU, from self.latent to self.image; nothing is read back.
  //   head(enc)        optional hook encoded before the first slice (e.g. copy kept latent into self.latent)
  //   tail(enc, fence) optional hook encoded after the last slice (e.g. store self.image into tile cache)
  //   tap(step, read)  optional per-step inspection callback for PyTorch verification tests
  const run = (opts = {}) => withBusy(() => runInner(opts));
  const readImageInner = () => {
    imageOut ||= buffer(65536 * 3 * 4, B.MAP_READ | B.COPY_DST);
    return read(image, imageOut, 65536 * 3 * 4);
  };
  // The image of the last decode, read back on demand: FP32 RGB, [pixel][channel] (generator.html Save PNG, decode below).
  const readImage = () => {
    if (destroyed) return Promise.reject(new Error('the full decoder was destroyed'));
    return readImageInner();
  };
  // A decode from numbers to numbers, for the comparisons with PyTorch and the generator page's every-frame path:
  // latent NCHW [32, 32, 32] -> image NCHW [3, 256, 256] in [0, 1]. Holds busy across readImage() so concurrent calls
  // cannot overwrite self.image mid-readback.
  const decode = (latent, tap) =>
    withBusy(async () => {
      const lat = new Float32Array(1024 * 32);
      for (let c = 0; c < 32; c++)
        for (let i = 0; i < 1024; i++) lat[i * 32 + c] = latent[c * 1024 + i];
      device.queue.writeBuffer(latentBuf, 0, lat);
      await runInner({ tap });
      const px = await readImageInner(),
        img = new Float32Array(3 * 65536);
      for (let i = 0; i < 65536; i++) {
        img[i] = px[i * 3];
        img[65536 + i] = px[i * 3 + 1];
        img[131072 + i] = px[i * 3 + 2];
      }
      return img;
    });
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
  // Public decoder handle:
  //   sliceMs, onSlice, fence, queue  runtime slicing, progress, GPU timestamping, and scheduler hooks
  //   latent, image                   always-FP32 GPU input/output buffers
  //   half, busy, paused, gpuMB, totalMs, ms, ops, run(), readImage(), decode(), pause(), resume(), cancel(), destroy()
  const self = {
    sliceMs: opts.sliceMs || SLICE_MS,
    onSlice: null,
    fence: null,
    queue: null,
    ms: null,
    latent: latentBuf,
    image,
    run,
    readImage,
    decode,
    pause,
    resume,
    cancel,
    get half() {
      return half;
    },
    get busy() {
      return busy;
    },
    get paused() {
      return !!paused;
    },
    get gpuMB() {
      return Math.ceil(bytes / 2 ** 20);
    },
    get totalMs() {
      return totalMs;
    },
    ops,
    destroy() {
      destroyed = true;
      cancel();
      for (const b of made) b.destroy();
      made.length = 0;
      if (params) {
        params.destroy();
        params = null;
      }
    },
  };
  return self;
}
