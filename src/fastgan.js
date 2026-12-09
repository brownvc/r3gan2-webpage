// R3GAN2 generators and the TAEF2 latent decoder in hand-written WGSL. Activations are channels-last ([pixels,
// channels]), FP32 or FP16. Weights come pre-folded (gains, LReLU gains, alphas, weight normalization), made by
// dump_wgsl.py in the R3GAN2 code repo, so every kernel is plain conv/GEMM arithmetic with a fused epilogue. One
// command buffer per frame.
//   createFastGAN(device, manifest, weights, { half, gHalf, heads, maxBatch, maxMidBatch, maxFullBatch }) ->
//     { ops, nG, lat, img, maxBatch, maxMidBatch, maxFullBatch, setInputs, setInputsBatch, stage, run, encodeOps,
//     attach, tiling, tuned, read, destroy } (each described in finish, at the end of the file). weights: an
//     ArrayBuffer, or chunks as they download (see feedTensors), uploaded as they come. Three-tier depth-split batch
//     caps (1..256): maxBatch for generator and <=64 px TAEF2, maxMidBatch for 128 px TAEF2, maxFullBatch for 256 px
//     TAEF2 (32 x 64² = 16 MB <= 16 x 128² = 4 x 256² = 32 MB in FP16, sharing one TAEF2 buffer size).
//   fastganBatchInfo(device, manifest, { half, gHalf })   3-tier depth-split activation memory and hardware-limit checks
//   feedTensors(device, weights, wants)   the weights to their GPU buffers a tensor at a time (also flux2dec.js)
// What it runs:
//  - The generator. A latent model (ImageNet) writes a FLUX.2 latent (32 x 32 x 32, lat), which TAEF2 decodes to a
//    256 x 256 image (img); a pixel-space model (FFHQ) writes its image directly and has no decoder.
//  - Precision. half: TAEF2's activations and weights in FP16 (the latent and the image stay FP32). gHalf: the
//    generator's trunk in FP16 (its head and the latent stay FP32; latent models only).
//  - Stage heads for small tiles. heads (lab.js: stageheads.json): 5x5 convs from an earlier TAEF2 stage's features to
//    RGB, fitted by least squares, that decode a tile to 32, 64 or 128 px without running TAEF2 to its end (stage()).
//  - Kernel switches in the link, for comparisons: novec4, nopoly, nogemmt, nowino and nowide put a plainer kernel in
//    place of a faster one; retune times the grouped-conv tilings again.

const lrelu = 'select(0.2 * v, v, v >= 0.0)';

// Y[P,N] = X[P,K] W[K,N] (+bias) (+noise[p]*s[n]) (lrelu) (+Y, i.e. residual in place) (relu)
function gemmCode(f, noiseP = 0) {
  return `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> d: vec4u;  // P, N, K, noise offset
${f.bias ? '@group(0) @binding(4) var<storage, read> Bv: array<f32>;' : ''}
${f.noise ? '@group(0) @binding(5) var<storage, read> Sv: array<f32>;\n@group(0) @binding(6) var<storage, read> NZ: array<fp32>;' : ''}
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let P = d.x; let N = d.y; let K = d.z;
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  var acc: array<f32, 16>;
  for (var k0 = 0u; k0 < K; k0 += 16u) {
    for (var e = li; e < 1024u; e += 256u) {
      let m = e / 16u; let k = e % 16u;
      var a = f32(0.0); if (m0 + m < P && k0 + k < K) { a = X[(m0 + m) * K + k0 + k]; }
      As[k * 64u + m] = a;
      let kb = e / 64u; let n = e % 64u;
      var b = f32(0.0); if (k0 + kb < K && n0 + n < N) { b = Wt[(k0 + kb) * N + n0 + n]; }
      Bs[e] = b;
    }
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) {
      var a: array<f32, 4>; var b: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { a[i] = As[k * 64u + l.y * 4u + i]; b[i] = Bs[k * 64u + l.x * 4u + i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] = fma(a[i], b[j], acc[i * 4u + j]); } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) {
    let m = m0 + l.y * 4u + i; let n = n0 + l.x * 4u + j;
    if (m < P && n < N) {
      var v = acc[i * 4u + j];
      ${f.bias ? 'v += Bv[n];' : ''}
      ${f.noise ? `v += f32(NZ[d.w + (m % ${noiseP}u)]) * Sv[n];` : ''}
      ${f.lrelu ? `v = ${lrelu};` : ''}
      ${f.resid ? 'v += Y[m * N + n];' : ''}
      ${f.clamp ? 'v = clamp(v, 0.0, 1.0);' : ''}
      Y[m * N + n] = v;
    }
  } }
}`;
}

// Generator 1x1 convs (vec4): wider register-tiled GEMM with global->register software pipelining and KS = 16.
// - FP16 wide (N % 128 == 0, all R3GAN2-S/M/L G 1x1 & T gn p1): 64 x 128 tile, 128 threads (workgroup_size(16, 8),
//   8 rows x 2 vec4 cols = 8x8 outputs/thread, 6.5 KiB LDS, 0.25 B/FLOP LDS traffic -> 2x lower LDS & X bandwidth).
// - FP16 narrow (N % 64 == 0, e.g. T gn p2) & FP32 (head.w3, non-f16 fallback): 64 x 64 tile, 128 threads
//   (workgroup_size(8, 16), 4 rows x 2 vec4 cols = 4x8 outputs/thread, 4.5 KiB FP16 / 9.2 KiB FP32 LDS).
// Zero dynamically-indexed local arrays (safe on Intel/Apple/mobile), bank-conflict-free odd-stride As (5), and hoisted
// bias/noise-scale loads. FP16 flushes packed f16 products to fp32 every 16 k (bit-exact vs prior 16-k flush cadence).
// Guards m < d.x on loads/stores so head.w3 (P = 16 * batch) and growBatch() work cleanly for all B = 1..256.
function gemmVCode(f, noiseP = 0, wide = false) {
  const KS = 16,
    K4S = 4,
    AS = 5, // odd stride: zero shared-memory bank conflicts on As reads
    BM = 64,
    WX = wide ? 16 : 8,
    WY = wide ? 8 : 16,
    RM = BM / WY, // 8 rows/thread (wide) or 4 rows/thread (narrow/FP32)
    BN4 = wide ? 32 : 16, // 128 cols (32 vec4) or 64 cols (16 vec4)
    NT = 128,
    NLOAD_A = BM * K4S, // 256 -> 2 vec4/thread
    NLOAD_B = KS * BN4, // 512 (wide: 4 vec4/thread) or 256 (narrow: 2 vec4/thread)
    LA = NLOAD_A / NT,
    LB = NLOAD_B / NT,
    nShift = wide ? 5 : 4,
    nMask = BN4 - 1;
  const loadA = (k04Expr, dst) =>
    U(
      LA,
      (j) => `    {
      let e = li + ${j * NT}u; let r = e >> 2u; let c = e & 3u;
      ${dst(j, `X[min(m0 + r, d.x - 1u) * K4 + (${k04Expr}) + c]`)}
    }`,
    );
  const loadB = (k0Expr, dst) =>
    U(
      LB,
      (j) => `    {
      let e = li + ${j * NT}u;
      ${dst(j, `Wt[((${k0Expr}) + (e >> ${nShift}u)) * N4 + n04 + (e & ${nMask}u)]`)}
    }`,
    );
  const kInner = U(
    4,
    (kq) => `        {
${U(RM, (i) => `          let a${i} = wget(As[(l.y * ${RM}u + ${i}u) * ${AS}u + ${kq}u]);`)}
${U(
  4,
  (kk) => `          {
            let b0 = wget(Bs[${kq * 4 + kk}u * ${BN4}u + l.x]);
            let b1 = wget(Bs[${kq * 4 + kk}u * ${BN4}u + l.x + ${WX}u]);
${U(
  RM,
  (i) =>
    `            ${f.half ? `pA${i}` : `accA${i}`} = fma(vec4f(a${i}.${XYZW[kk]}), b0, ${f.half ? `pA${i}` : `accA${i}`}); ${f.half ? `pB${i}` : `accB${i}`} = fma(vec4f(a${i}.${XYZW[kk]}), b1, ${f.half ? `pB${i}` : `accB${i}`});`,
)}
          }`,
)}
        }`,
  );
  const kBlock = f.half
    ? `      {
${U(RM, (i) => `        var pA${i} = vec4f(0.0); var pB${i} = vec4f(0.0);`)}
${kInner}
${U(RM, (i) => `        accA${i} += vec4<fp32>(pA${i}); accB${i} += vec4<fp32>(pB${i});`)}
      }`
    : kInner;
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> Wt: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(3) var<uniform> d: vec4u;  // P, N, K, noise offset
${f.bias ? '@group(0) @binding(4) var<storage, read> Bv: array<vec4f>;' : ''}
${f.noise ? '@group(0) @binding(5) var<storage, read> Sv: array<vec4f>;\n@group(0) @binding(6) var<storage, read> NZ: array<fp32>;' : ''}
var<workgroup> As: array<wv4, ${BM * AS}>;   // 64 rows x 4 vec4 (+1 pad)
var<workgroup> Bs: array<wv4, ${NLOAD_B}>;   // 16 k x ${BN4} vec4 (${BN4 * 4} n)
@compute @workgroup_size(${WX}, ${WY})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let N4 = d.y / 4u; let K4 = d.z / 4u;
  let m0 = wg.y * 64u; let n04 = wg.x * ${BN4}u;
${U(RM, (i) => `  var accA${i} = vec4<fp32>(0.0); var accB${i} = vec4<fp32>(0.0);`)}
${U(LA, (j) => `  var ra${j}: vec4f;`)}
${U(LB, (j) => `  var rb${j}: vec4f;`)}
${loadA('0u', (j, expr) => `ra${j} = ${expr};`)}
${loadB('0u', (j, expr) => `rb${j} = ${expr};`)}
  for (var k0 = 0u; k0 < d.z; k0 += 16u) {
${U(LA, (j) => `    { let e = li + ${j * NT}u; As[(e >> 2u) * ${AS}u + (e & 3u)] = wput(ra${j}); }`)}
${U(LB, (j) => `    Bs[li + ${j * NT}u] = wput(rb${j});`)}
    workgroupBarrier();
    if (k0 + 16u < d.z) {
      let k1 = k0 + 16u; let k14 = k1 >> 2u;
${loadA('k14', (j, expr) => `ra${j} = ${expr};`)}
${loadB('k1', (j, expr) => `rb${j} = ${expr};`)}
    }
${kBlock}
    workgroupBarrier();
  }
  let n4a = n04 + l.x; let n4b = n4a + ${WX}u;
  ${f.bias ? 'let bvA = vec4<fp32>(Bv[n4a]); let bvB = vec4<fp32>(Bv[n4b]);' : ''}
  ${f.noise ? 'let svA = vec4<fp32>(Sv[n4a]); let svB = vec4<fp32>(Sv[n4b]);' : ''}
${U(
  RM,
  (i) => `  {
    let m = m0 + l.y * ${RM}u + ${i}u;
    if (m < d.x) {
      let oa = m * N4 + n4a; let ob = oa + ${WX}u;
      ${f.noise ? `let nz = NZ[d.w + (m % ${noiseP}u)];` : ''}
      var vA = accA${i}; var vB = accB${i};
      ${f.bias ? 'vA += bvA; vB += bvB;' : ''}
      ${f.noise ? 'vA += nz * svA; vB += nz * svB;' : ''}
      ${f.lrelu ? 'vA = select(0.2 * vA, vA, vA >= vec4<fp32>(0.0)); vB = select(0.2 * vB, vB, vB >= vec4<fp32>(0.0));' : ''}
      ${f.resid ? 'vA += vec4<fp32>(Y[oa]); vB += vec4<fp32>(Y[ob]);' : ''}
      Y[oa] = vec4f(vA); Y[ob] = vec4f(vB);
    }
  }`,
)}
}`;
}

// The generator's 1x1 convs (gemmVCode's job), shapes baked in. A workgroup of 64 threads makes a 32 x 64 tile; a thread
// 4 rows x 2 vec4 (columns strided by 32). k in steps of 8, the next step's X and W loaded into registers before this
// step's FMAs. Split-K S > 1 (small P, few tiles): workgroup z sums K / S of k into FP32 partials, gemmTReduce adds them
// and applies the epilogue. FP32 only: in FP16 it does not beat gemmVCode over the whole generator. Tile sizes from a
// sweep (32-128 tiles, 2-8 x 1-4 per thread, k 8-32, split 1-8): the best varied by shape, this was near the top on
// all. Needs P % 32, N % 64 and K % (8 S) == 0.
function gemmTCode(P, N, K, S, f, maxBatch = 1) {
  const N4 = N / 4,
    K4 = K / 4,
    ks = K / S,
    Pmax = P * maxBatch;
  const epi = (i, j) =>
    S > 1
      ? `Part[(wg.z * ${Pmax}u + mr${i}) * ${N4}u + nc${j}] = acc${i}${j};`
      : `{ var v = acc${i}${j}; let o = mr${i} * ${N4}u + nc${j};
    ${gemmTEpi(f, `nc${j}`, `mr${i}`, P)} }`;
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> Wt: array<vec4f>;
${S > 1 ? '@group(0) @binding(7) var<storage, read_write> Part: array<vec4<fp32>>;' : gemmTBinds(f)}
var<workgroup> As: array<wv4, 64>;   // 32 rows x 2 vec4 (8 k)
var<workgroup> Bs: array<wv4, 128>;  // 8 k x 16 vec4 (64 n)
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let tx = li % 8u; let ty = li / 8u;
  let m0 = wg.y * 32u; let n04 = wg.x * 16u; let kb = wg.z * ${ks}u;
  ${U(4, (i) => U(2, (j) => `var acc${i}${j} = vec4<fp32>(0.0);`))}
  var ra = X[(m0 + li / 2u) * ${K4}u + kb / 4u + li % 2u];
  var rb0 = Wt[(kb + li / 16u) * ${N4}u + n04 + li % 16u];
  var rb1 = Wt[(kb + 4u + li / 16u) * ${N4}u + n04 + li % 16u];
  for (var k0 = kb; k0 < kb + ${ks}u; k0 += 8u) {
    As[li] = wput(ra); Bs[li] = wput(rb0); Bs[li + 64u] = wput(rb1);
    workgroupBarrier();
    if (k0 + 8u < kb + ${ks}u) {
      let k1 = k0 + 8u;
      ra = X[(m0 + li / 2u) * ${K4}u + k1 / 4u + li % 2u];
      rb0 = Wt[(k1 + li / 16u) * ${N4}u + n04 + li % 16u];
      rb1 = Wt[(k1 + 4u + li / 16u) * ${N4}u + n04 + li % 16u];
    }
    for (var kq = 0u; kq < 2u; kq++) {
      ${U(4, (i) => `let a${i} = wget(As[(ty * 4u + ${i}u) * 2u + kq]);`)}
      ${U(4, (k) => U(2, (j) => `let b${k}${j} = wget(Bs[(kq * 4u + ${k}u) * 16u + tx + ${8 * j}u]);`))}
      ${U(4, (i) => U(2, (j) => U(4, (k) => `acc${i}${j} = fma(vec4f(a${i}[${k}]), b${k}${j}, acc${i}${j});`)))}
    }
    workgroupBarrier();
  }
  ${U(4, (i) => `let mr${i} = m0 + ty * 4u + ${i}u;`)}
  ${U(2, (j) => `let nc${j} = n04 + tx + ${8 * j}u;`)}
  ${U(4, (i) => U(2, (j) => epi(i, j)))}
}`;
}
const gemmTBinds = (f) => `@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
${f.bias ? '@group(0) @binding(4) var<storage, read> Bv: array<vec4f>;' : ''}
${f.noise ? '@group(0) @binding(3) var<uniform> d: vec4u;  // noise offset in d.w\n@group(0) @binding(5) var<storage, read> Sv: array<vec4f>;\n@group(0) @binding(6) var<storage, read> NZ: array<fp32>;' : ''}`;
const gemmTEpi = (f, n, m, noiseP = 0) => `${f.bias ? `v += vec4<fp32>(Bv[${n}]);` : ''}
    ${f.noise ? `v += NZ[d.w + (${m} % ${noiseP}u)] * vec4<fp32>(Sv[${n}]);` : ''}
    ${f.lrelu ? 'v = select(0.2 * v, v, v >= vec4<fp32>(0.0));' : ''}
    ${f.resid ? 'v += vec4<fp32>(Y[o]);' : ''}
    Y[o] = vec4f(v);`;
// Adds gemmTCode's S partial sums and applies the epilogue; a thread per output vec4 (P * N / 4 is a multiple of 64).
const gemmTReduce = (P, N, S, f, maxBatch = 1) => `
${gemmTBinds(f)}
@group(0) @binding(7) var<storage, read_write> Part: array<vec4<fp32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let o = gid.x; let m = o / ${N / 4}u; let n = o % ${N / 4}u;
  var v = Part[o];
  for (var s = 1u; s < ${S}u; s++) { v += Part[s * ${(P * maxBatch * N) / 4}u + o]; }
  ${gemmTEpi(f, 'n', 'm', P)}
}`;

// The generator's last layer, Y[P, 32] = X[P, K] W[K, 32], vectorized to vec4 with BOTH X and Wt staged in workgroup
// memory (eliminating 8x redundant global Wt reads; 5 KB LDS FP16 / 10 KB FP32). When dualOut is true (gHalf), writes
// both FP16 lat16 (Y) and FP32 lat (Y32) in one pass, removing the separate expandOp pass during generation.
// Needs P % 8 == 0 and K % 64 == 0 (S, M, L: K = 512, 1024, 1536).
function head32Code(dualOut = false) {
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> Wt: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(3) var<uniform> d: vec4u;  // P, 32, K
${dualOut ? '@group(0) @binding(4) var<storage, read_write> Y32: array<vec4<fp32>>;' : ''}
var<workgroup> Xs: array<wv4, 136>;  // 8 rows x 16 vec4 (+1 pad: 64 k)
var<workgroup> Ws: array<wv4, 512>;  // 64 k x 8 vec4 (32 out)
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let K4 = d.z / 4u; let m0 = wg.x * 8u;
  var acc = vec4<fp32>(0.0);
  for (var k0 = 0u; k0 < d.z; k0 += 64u) {
    let k04 = k0 / 4u;
    for (var e = li; e < 128u; e += 64u) {
      let r = e >> 4u; let c = e & 15u;
      Xs[r * 17u + c] = wput(X[(m0 + r) * K4 + k04 + c]);
    }
    for (var e = li; e < 512u; e += 64u) {
      Ws[e] = wput(Wt[(k0 + (e >> 3u)) * 8u + (e & 7u)]);
    }
    workgroupBarrier();
    for (var k1 = 0u; k1 < 16u; k1 += 4u) {
      var part = vec4f(0.0);
      for (var kq = 0u; kq < 4u; kq++) {
        let a = wget(Xs[l.y * 17u + k1 + kq]);
        let wb = (k1 + kq) * 32u + l.x;
        part = fma(vec4f(a.x), wget(Ws[wb]), part);
        part = fma(vec4f(a.y), wget(Ws[wb + 8u]), part);
        part = fma(vec4f(a.z), wget(Ws[wb + 16u]), part);
        part = fma(vec4f(a.w), wget(Ws[wb + 24u]), part);
      }
      acc += vec4<fp32>(part);
    }
    workgroupBarrier();
  }
  let o = (m0 + l.y) * 8u + l.x;
  let vh = vec4f(acc);
  Y[o] = vh;
  ${dualOut ? 'Y32[o] = vec4<fp32>(vh);' : ''}
}`;
}

// Grouped 3x3 conv, 32 channels per group, LReLU. Workgroup: one group x an 8x8 pixel tile; thread = (co, row).
const gconvCode = `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;   // [g, tap, ci, co]
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> d: vec4u;               // H, W, channels
var<workgroup> T: array<f32, 3200>;                        // 10 x 10 x 32
@compute @workgroup_size(32, 8)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let H = d.x; let Wd = d.y; let Ct = d.z; let g = wg.y; let bo = wg.z * H * Wd * Ct;
  let tilesX = Wd / 8u; let ty0 = (wg.x / tilesX) * 8u; let tx0 = (wg.x % tilesX) * 8u;
  for (var e = li; e < 3200u; e += 256u) {
    let c = e % 32u; let p = e / 32u;
    let yy = i32(ty0) + i32(p / 10u) - 1; let xx = i32(tx0) + i32(p % 10u) - 1;
    var v = f32(0.0);
    if (yy >= 0 && yy < i32(H) && xx >= 0 && xx < i32(Wd)) { v = X[bo + (u32(yy) * Wd + u32(xx)) * Ct + g * 32u + c]; }
    T[e] = v;
  }
  workgroupBarrier();
  let co = l.x; let ry = l.y;
  var acc: array<f32, 8>;
  for (var tap = 0u; tap < 9u; tap++) {
    let ky = tap / 3u; let kx = tap % 3u;
    for (var ci = 0u; ci < 32u; ci++) {
      let w = Wt[((g * 9u + tap) * 32u + ci) * 32u + co];
      for (var x = 0u; x < 8u; x++) { acc[x] = fma(T[((ry + ky) * 10u + x + kx) * 32u + ci], w, acc[x]); }
    }
  }
  for (var x = 0u; x < 8u; x++) { let v = acc[x]; Y[bo + ((ty0 + ry) * Wd + tx0 + x) * Ct + g * 32u + co] = ${lrelu}; }
}`;

// Grouped 3x3 conv, vec4 version: workgroup = one 32-channel group x a TW x TH pixel tile; thread = PX pixels of a row
// x 4 output channels (8 threads across the 32). Input tile in shared memory as vec4; sliding-window loop interchange
// (q outside kx) reuses PX+2 shared-memory loads across all 3 horizontal taps (2.0-2.67x fewer T LDS loads with zero
// extra live registers). Batch sits in wg.y and group g in wg.z so all batch items for a group share its 18 KB weights
// hot in L1/L2. gconvTune times gconvCands once per GPU/precision/batch tier and caches the fastest in localStorage.
// FP16: sums in f16 of at most 36 terms (3 taps x 12 ci), flushed to fp32 after q = 3, 6 and 8 in each kernel row. On
// 17 samples per model this is as close to the FP32 latent as a flush per tap (32 terms); a flush per half-row (48
// terms) was about 14% further from it (RMS), and a flush every 2 q (24 terms) cost 15-25% of this kernel's time.
const gconvCands = (res, half = false) => [
  { TW: 8, TH: 4, PX: 2 },
  { TW: 8, TH: 8, PX: 4 },
  { TW: 8, TH: 8, PX: 8 },
  ...(res >= 16
    ? [
        { TW: 16, TH: 4, PX: 8 },
        ...(half ? [{ TW: 16, TH: 8, PX: 8 }] : []),
        { TW: 16, TH: 4, PX: 16 },
      ]
    : []),
];
function gconvVCode({ TW, TH, PX }, half) {
  const HW = TW + 2,
    NP = (TH + 2) * HW,
    XS = TW / PX,
    NT = TH * XS * 8;
  const ax = (x, kx) => `a${(x + kx) % PX}`;
  const qRange = (qStart, qEnd) => `      for (var q = ${qStart}u; q < ${qEnd}u; q++) {
        let qb = q * ${NP}u + rb;
${U(PX, (x) => `        var a${x} = wget(T[qb + ${x}u]);`)}
${U(
  3,
  (kx) => `        {
          ${kx === 1 ? `a0 = wget(T[qb + ${PX}u]);` : kx === 2 ? `a1 = wget(T[qb + ${PX + 1}u]);` : ''}
          let wb = ((g * 9u + ky * 3u + ${kx}u) * 32u + q * 4u) * 8u + cq;
${U(
  4,
  (cc) => `          {
            let w = Wt[wb + ${cc * 8}u];
${U(PX, (x) => {
  const s = half ? `p${x}` : `acc${x}`;
  return `            ${s} = fma(vec4f(${ax(x, kx)}.${XYZW[cc]}), w, ${s});`;
})}
          }`,
)}
        }`,
)}
      }`;
  const kyBody = half
    ? [
        [0, 3],
        [3, 6],
        [6, 8],
      ]
        .map(
          ([qa, qb]) => `    {
${U(PX, (x) => `      var p${x} = vec4f(0.0);`)}
${qRange(qa, qb)}
${U(PX, (x) => `      acc${x} += vec4<fp32>(p${x});`)}
    }`,
        )
        .join('\n')
    : qRange(0, 8);
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> Wt: array<vec4f>;  // [g, tap, ci, co/4]
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(3) var<uniform> d: vec4u;                // H, W, channels
var<workgroup> T: array<wv4, ${NP * 8}>;                    // [8 vec4][NP pixels]: <= 11.25 KB FP16 / 13.5 KB FP32
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let H = d.x; let Wd = d.y; let C4 = d.z / 4u; let g = wg.z; let bo = wg.y * H * Wd * C4;
  let tilesX = Wd / ${TW}u; let ty0 = (wg.x / tilesX) * ${TH}u; let tx0 = (wg.x % tilesX) * ${TW}u;
  for (var e = li; e < ${NP * 8}u; e += ${NT}u) {
    let q = e % 8u; let p = e / 8u;
    let yy = i32(ty0) + i32(p / ${HW}u) - 1; let xx = i32(tx0) + i32(p % ${HW}u) - 1;
    var v = vec4f(0.0);
    if (yy >= 0 && yy < i32(H) && xx >= 0 && xx < i32(Wd)) { v = X[bo + (u32(yy) * Wd + u32(xx)) * C4 + g * 8u + q]; }
    T[q * ${NP}u + p] = wput(v);
  }
  workgroupBarrier();
  let cq = li % 8u; let row = li / ${8 * XS}u; let x0 = ((li / 8u) % ${XS}u) * ${PX}u;
  ${U(PX, (x) => `var acc${x} = vec4<fp32>(0.0);`)}
  for (var ky = 0u; ky < 3u; ky++) {
    let rb = (row + ky) * ${HW}u + x0;
${kyBody}
  }
  let ob = bo + ((ty0 + row) * Wd + tx0 + x0) * C4 + g * 8u + cq;
  ${U(PX, (x) => `{ let v = vec4f(acc${x}); Y[ob + ${x}u * C4] = select(0.2 * v, v, v >= vec4f(0.0)); }`)}
}`;
}

// Unrolled code: U(n, f) writes f(0) ... f(n-1) on separate lines. The TAEF2 convs keep their per-thread sums in named
// variables, never in arrays indexed by a loop counter: some shader compilers (Intel's) put such arrays in memory,
// which is far slower.
const U = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n');
const XYZW = 'xyzw';

// Final TAEF2 layer, 64 -> RGB KxK conv with bias and clamp to [0,1].
// Workgroup: 8x8 output pixels, one thread per pixel with three FP32 sums; the input tile is loaded as vec4 (4x fewer
// global & shared-memory loads) and the weights of one 16-channel chunk sit in shared memory. The sums and the image
// stay FP32 also when inputs and weights are FP16 (vec3f is untouched by th()), keeping FP16 close to PyTorch.
// K: the kernel's size (3; the stage heads' 5). WT: the weights' type, 'f32' (FP16 with the decoder, as its other
// weights) or 'fp32' (FP32 always: the stage heads, whose weights are fitted, not trained in FP16).
function convRGBCode(K = 3, WT = 'f32') {
  const S = 8 + K - 1,
    R = K >> 1,
    w3 = (a) => (WT === 'fp32' ? `vec3f(${a})` : `vec3f(vec3<f32>(${a}))`);
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> Wt: array<${WT}>;   // [tap, ci, 3]
@group(0) @binding(2) var<storage, read_write> Y: array<fp32>;  // the image stays FP32
@group(0) @binding(3) var<uniform> d: vec4u;               // output H, W, Cin
@group(0) @binding(4) var<storage, read> Bv: array<${WT}>;
var<workgroup> T: array<wv4, ${S * S * 4}>;                        // [4 vec4][S x S pixels]: conflict-free reads
var<workgroup> Ws: array<${WT}, ${K * K * 48}>;                        // K x K taps x 16 ci x 3
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let H = d.x; let Wd = d.y; let Cin = d.z; let C4 = Cin / 4u;
  let bx = wg.z * H * Wd * C4; let by = wg.z * H * Wd * 3u;
  let tilesX = Wd / 8u; let ty0 = (wg.x / tilesX) * 8u; let tx0 = (wg.x % tilesX) * 8u;
  var acc = vec3f(0.0);
  for (var c0 = 0u; c0 < Cin; c0 += 16u) {
    let c4 = c0 / 4u;
    for (var e = li; e < ${S * S * 4}u; e += 64u) {
      let q = e & 3u; let p = e >> 2u;
      let yy = i32(ty0) + i32(p / ${S}u) - ${R}; let xx = i32(tx0) + i32(p % ${S}u) - ${R};
      var v = vec4f(0.0);
      if (yy >= 0 && yy < i32(H) && xx >= 0 && xx < i32(Wd)) { v = X[bx + (u32(yy) * Wd + u32(xx)) * C4 + c4 + q]; }
      T[q * ${S * S}u + p] = wput(v);
    }
    for (var e = li; e < ${K * K * 48}u; e += 64u) { Ws[e] = Wt[((e / 48u) * Cin + c0 + (e % 48u) / 3u) * 3u + e % 3u]; }
    workgroupBarrier();
    for (var tap = 0u; tap < ${K * K}u; tap++) {
      let tp = (l.y + tap / ${K}u) * ${S}u + l.x + tap % ${K}u;
      let wb = tap * 48u;
      for (var q = 0u; q < 4u; q++) {
        let a = vec4<fp32>(wget(T[q * ${S * S}u + tp]));
        let w0 = wb + q * 12u;
        acc = fma(vec3f(a.x), ${w3('Ws[w0], Ws[w0 + 1u], Ws[w0 + 2u]')}, acc);
        acc = fma(vec3f(a.y), ${w3('Ws[w0 + 3u], Ws[w0 + 4u], Ws[w0 + 5u]')}, acc);
        acc = fma(vec3f(a.z), ${w3('Ws[w0 + 6u], Ws[w0 + 7u], Ws[w0 + 8u]')}, acc);
        acc = fma(vec3f(a.w), ${w3('Ws[w0 + 9u], Ws[w0 + 10u], Ws[w0 + 11u]')}, acc);
      }
    }
    workgroupBarrier();
  }
  acc = clamp(acc + ${w3('Bv[0], Bv[1], Bv[2]')}, vec3f(0.0), vec3f(1.0));
  let o = by + ((ty0 + l.y) * Wd + tx0 + l.x) * 3u;
  Y[o] = acc.x; Y[o + 1u] = acc.y; Y[o + 2u] = acc.z;
}`;
}

// Dense 3x3 conv (TAEF2), Cin multiple of 16, Cout = 64. Optional nearest 2x upsample of the input folded into the
// reads, bias, in-place residual, ReLU, clamp. Register-blocked: workgroup = 8x8 pixels x 64 co, thread = 8 pixels
// (one row) x 8 co.
// Input tile per 16-channel chunk and the weights of one tap at a time sit in shared memory.
function conv3gCode(f) {
  return `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;   // [tap, ci, 64]
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> d: vec4u;               // output H, W, Cin
${f.bias ? '@group(0) @binding(4) var<storage, read> Bv: array<f32>;' : ''}
var<workgroup> T: array<f32, 1600>;                        // 10 x 10 x 16
var<workgroup> Ws: array<f32, 1024>;                       // 16 ci x 64 co
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let H = d.x; let Wd = d.y; let Cin = d.z;
  let tilesX = Wd / 8u; let ty0 = (wg.x / tilesX) * 8u; let tx0 = (wg.x % tilesX) * 8u;
  let Hin = ${f.ups ? 'H / 2u' : 'H'}; let Win = ${f.ups ? 'Wd / 2u' : 'Wd'};
  let bx = wg.z * Hin * Win * Cin; let by = wg.z * H * Wd * 64u;
  let ty = l.y; let cb = l.x * 8u;
  var acc: array<f32, 64>;
  for (var c0 = 0u; c0 < Cin; c0 += 16u) {
    for (var e = li; e < 1600u; e += 64u) {
      let c = e % 16u; let p = e / 16u;
      let yy = i32(ty0) + i32(p / 10u) - 1; let xx = i32(tx0) + i32(p % 10u) - 1;
      var v = f32(0.0);
      if (yy >= 0 && yy < i32(H) && xx >= 0 && xx < i32(Wd)) {
        let sy = ${f.ups ? 'u32(yy) / 2u' : 'u32(yy)'}; let sx = ${f.ups ? 'u32(xx) / 2u' : 'u32(xx)'};
        v = X[bx + (sy * Win + sx) * Cin + c0 + c];
      }
      T[e] = v;
    }
    for (var tap = 0u; tap < 9u; tap++) {
      workgroupBarrier();
      for (var e = li; e < 1024u; e += 64u) { Ws[e] = Wt[(tap * Cin + c0 + e / 64u) * 64u + e % 64u]; }
      workgroupBarrier();
      let ky = tap / 3u; let kx = tap % 3u;
      for (var ci = 0u; ci < 16u; ci++) {
        var a: array<f32, 8>; var b: array<f32, 8>;
        for (var x = 0u; x < 8u; x++) { a[x] = T[((ty + ky) * 10u + x + kx) * 16u + ci]; }
        for (var j = 0u; j < 8u; j++) { b[j] = Ws[ci * 64u + cb + j]; }
        for (var x = 0u; x < 8u; x++) { for (var j = 0u; j < 8u; j++) { acc[x * 8u + j] = fma(a[x], b[j], acc[x * 8u + j]); } }
      }
    }
    workgroupBarrier();
  }
  for (var x = 0u; x < 8u; x++) { for (var j = 0u; j < 8u; j++) {
    let co = cb + j; let idx = by + ((ty0 + ty) * Wd + tx0 + x) * 64u + co;
    var v = acc[x * 8u + j];
    ${f.bias ? 'v += Bv[co];' : ''}
    ${f.resid ? 'v += Y[idx];' : ''}
    ${f.relu ? 'v = max(v, 0.0);' : ''}
    Y[idx] = v;
  } }
}`;
}

// conv3gCode with vec4 everywhere: tile and weights in shared memory as vec4, 16 vec4 loads per 64 vec4 FMAs.
function conv3vCode(f) {
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> Wt: array<vec4f>;  // [tap, ci, 64/4]
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(3) var<uniform> d: vec4u;                // output H, W, Cin
${f.bias ? '@group(0) @binding(4) var<storage, read> Bv: array<vec4f>;' : ''}
var<workgroup> T: array<wv4, 400>;                        // 10 x 10 pixels x 4 vec4 (16 channels)
var<workgroup> Ws: array<wv4, 256>;                       // 16 ci x 16 vec4 (64 co)
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let H = d.x; let Wd = d.y; let Cin = d.z; let C4 = Cin / 4u;
  let tilesX = Wd / 8u; let ty0 = (wg.x / tilesX) * 8u; let tx0 = (wg.x % tilesX) * 8u;
  let Hin = ${f.ups ? 'H / 2u' : 'H'}; let Win = ${f.ups ? 'Wd / 2u' : 'Wd'};
  let bx = wg.z * Hin * Win * C4; let by = wg.z * H * Wd * 16u;
  let ty = l.y; let cb4 = l.x * 2u;
${U(8, (x) => `  var A${x} = vec4f(0.0); var B${x} = vec4f(0.0);`)}
  for (var c0 = 0u; c0 < Cin; c0 += 16u) {
    for (var e = li; e < 400u; e += 64u) {
      let q = e % 4u; let p = e / 4u;
      let yy = i32(ty0) + i32(p / 10u) - 1; let xx = i32(tx0) + i32(p % 10u) - 1;
      var v = vec4f(0.0);
      if (yy >= 0 && yy < i32(H) && xx >= 0 && xx < i32(Wd)) {
        let sy = ${f.ups ? 'u32(yy) / 2u' : 'u32(yy)'}; let sx = ${f.ups ? 'u32(xx) / 2u' : 'u32(xx)'};
        v = X[bx + (sy * Win + sx) * C4 + c0 / 4u + q];
      }
      T[e] = wput(v);
    }
    for (var tap = 0u; tap < 9u; tap++) {
      workgroupBarrier();
      for (var e = li; e < 256u; e += 64u) { Ws[e] = wput(Wt[(tap * Cin + c0 + e / 16u) * 16u + e % 16u]); }
      workgroupBarrier();
      let ky = tap / 3u; let kx = tap % 3u;
      for (var q = 0u; q < 4u; q++) {
        let t0 = ((ty + ky) * 10u + kx) * 4u + q;
${U(8, (x) => `        let a${x} = wget(T[t0 + ${4 * x}u]);`)}
${U(
  4,
  (cc) => `        {
          let b0 = wget(Ws[(q * 4u + ${cc}u) * 16u + cb4]); let b1 = wget(Ws[(q * 4u + ${cc}u) * 16u + cb4 + 1u]);
${U(8, (x) => `          A${x} = fma(vec4f(a${x}.${XYZW[cc]}), b0, A${x}); B${x} = fma(vec4f(a${x}.${XYZW[cc]}), b1, B${x});`)}
        }`,
)}
      }
    }
    workgroupBarrier();
  }
${U(16, (i) => {
  const x = i >> 1,
    hh = i & 1;
  return `  {
    let o = by + ((ty0 + ty) * Wd + tx0 + ${x}u) * 16u + cb4 + ${hh}u;
    var v = ${hh ? 'B' : 'A'}${x};
    ${f.bias ? `v += Bv[cb4 + ${hh}u];` : ''}
    ${f.resid ? 'v += Y[o];' : ''}
    ${f.relu ? 'v = max(v, vec4f(0.0));' : ''}
    Y[o] = v;
  }`;
})}
}`;
}

// Wide TAEF2 conv (Cout = 64, both FP16 and FP32): 16x8 pixels x 64 co per 128-thread workgroup, staging 16 channels
// in FP16 or 8 channels in FP32 (T laid out [Q][180] for 0 bank conflicts) and 3 taps (one kernel row) of Ws at a time
// (11.9 KiB LDS in both FP16 and FP32 for high occupancy across desktops, laptops, and mobile GPUs). Uses 8-strided
// output columns (l.x, l.x + 8) for cleaner LDS/store alignment and hoists bias loads outside the 8-pixel store loop.
function conv3wCode(f, half = true) {
  const CS = half ? 16 : 8,
    Q = CS / 4,
    TSZ = 180 * Q,
    WSZ = 3 * CS * 16,
    qShift = half ? 2 : 1,
    rShift = half ? 8 : 7,
    rMask = CS * 16 - 1;
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> Wt: array<vec4f>;  // [tap, ci, 64/4]
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(3) var<uniform> d: vec4u;                // output H, W, Cin
${f.bias ? '@group(0) @binding(4) var<storage, read> Bv: array<vec4f>;' : ''}
var<workgroup> T: array<wv4, ${TSZ}>;                       // [${Q} vec4][10 x 18 pixels] (${CS} channels, 0 bank conflicts)
var<workgroup> Ws: array<wv4, ${WSZ}>;                      // 3 taps x ${CS} ci x 16 vec4 (64 co)
@compute @workgroup_size(8, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let H = d.x; let Wd = d.y; let Cin = d.z; let C4 = Cin / 4u;
  let tilesX = Wd / 16u; let ty0 = (wg.x / tilesX) * 8u; let tx0 = (wg.x % tilesX) * 16u;
  let Hin = ${f.ups ? 'H / 2u' : 'H'}; let Win = ${f.ups ? 'Wd / 2u' : 'Wd'};
  let bx = wg.z * Hin * Win * C4; let by = wg.z * H * Wd * 16u;
  let row = l.y / 2u; let xs = (l.y % 2u) * 8u;
${U(8, (x) => `  var A${x} = vec4f(0.0); var B${x} = vec4f(0.0);`)}
  for (var c0 = 0u; c0 < Cin; c0 += ${CS}u) {
    let c4 = c0 / 4u;
    for (var e = li; e < ${TSZ}u; e += 128u) {
      let q = e & ${Q - 1}u; let p = e >> ${qShift}u;
      let yy = i32(ty0) + i32(p / 18u) - 1; let xx = i32(tx0) + i32(p % 18u) - 1;
      var v = vec4f(0.0);
      if (yy >= 0 && yy < i32(H) && xx >= 0 && xx < i32(Wd)) {
        let sy = ${f.ups ? 'u32(yy) / 2u' : 'u32(yy)'}; let sx = ${f.ups ? 'u32(xx) / 2u' : 'u32(xx)'};
        v = X[bx + (sy * Win + sx) * C4 + c4 + q];
      }
      T[q * 180u + p] = wput(v);
    }
    for (var ky = 0u; ky < 3u; ky++) {
      for (var e = li; e < ${WSZ}u; e += 128u) {
        let kx = e >> ${rShift}u; let r = e & ${rMask}u;
        Ws[e] = wput(Wt[((ky * 3u + kx) * Cin + c0 + (r >> 4u)) * 16u + (r & 15u)]);
      }
      workgroupBarrier();
      for (var kx = 0u; kx < 3u; kx++) {
        let rp = (row + ky) * 18u + xs + kx;
        for (var q = 0u; q < ${Q}u; q++) {
          let t0 = q * 180u + rp;
${U(8, (x) => `          let a${x} = wget(T[t0 + ${x}u]);`)}
${U(
  4,
  (cc) => `          {
            let wi = (kx * ${CS}u + q * 4u + ${cc}u) * 16u + l.x;
            let b0 = wget(Ws[wi]); let b1 = wget(Ws[wi + 8u]);
${U(8, (x) => `            A${x} = fma(vec4f(a${x}.${XYZW[cc]}), b0, A${x}); B${x} = fma(vec4f(a${x}.${XYZW[cc]}), b1, B${x});`)}
          }`,
)}
        }
      }
      workgroupBarrier();
    }
  }
  ${f.bias ? 'let bvA = Bv[l.x]; let bvB = Bv[l.x + 8u];' : ''}
${U(8, (x) => `  {
    let oa = by + ((ty0 + row) * Wd + tx0 + xs + ${x}u) * 16u + l.x; let ob = oa + 8u;
    var vA = A${x}; var vB = B${x};
    ${f.bias ? 'vA += bvA; vB += bvB;' : ''}
    ${f.resid ? 'vA += Y[oa]; vB += Y[ob];' : ''}
    ${f.relu ? 'vA = max(vA, vec4f(0.0)); vB = max(vB, vec4f(0.0));' : ''}
    Y[oa] = vA; Y[ob] = vB;
  }`)}
}`;
}

// TAEF2 upsample conv (nearest 2x, then 3x3, Cout = 64, no epilogue) as four 2x2 convs on the input, one per output
// phase (py, px), with phase-summed weights (convUpWeights): 4 taps instead of 9, exact. Loads only the exact 9x17
// halo each phase reads (153 px vs 180 px, 15% fewer global reads) and stages 16 channels at a time ([4][153] T:
// 0 bank conflicts in FP16, 2x better X cache-line utilization, 13.1 KB total LDS in FP16 and in FP32 with c0+=8).
function convUpCode(Hi, Wi, half = true) {
  const Wo = 2 * Wi,
    CS = half ? 16 : 8,
    Q = CS / 4,
    NT_LOAD = 153 * Q,
    NW_LOAD = 4 * CS * 16;
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;   // [Hi*Wi][16]
@group(0) @binding(1) var<storage, read> Wp: array<vec4f>;  // [phase 4][tap 4][ci 64][16]
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
var<workgroup> T: array<wv4, ${NT_LOAD}>;    // [${Q} vec4][9 x 17 pixels]
var<workgroup> Ws: array<wv4, ${NW_LOAD}>;   // 4 taps x ${CS} ci x 16 vec4 (64 co)
@compute @workgroup_size(8, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let ix0 = (wg.x % ${Wi / 16}u) * 16u; let iy0 = (wg.x / ${Wi / 16}u) * 8u;
  let ph = wg.y; let py = ph >> 1u; let px = ph & 1u;
  let bx = wg.z * ${Hi * Wi * 16}u; let by = wg.z * ${4 * Hi * Wi * 16}u;
  let row = l.y / 2u; let xs = (l.y % 2u) * 8u; let cb4 = l.x * 2u;
${U(8, (x) => `  var A${x} = vec4f(0.0); var B${x} = vec4f(0.0);`)}
  for (var c0 = 0u; c0 < 64u; c0 += ${CS}u) {
    let c4 = c0 / 4u;
    for (var e = li; e < ${NT_LOAD}u; e += 128u) {
      let q = e % ${Q}u; let p = e / ${Q}u;
      let yy = i32(iy0) + i32(py) + i32(p / 17u) - 1; let xx = i32(ix0) + i32(px) + i32(p % 17u) - 1;
      var v = vec4f(0.0);
      if (yy >= 0 && yy < ${Hi} && xx >= 0 && xx < ${Wi}) { v = X[bx + (u32(yy) * ${Wi}u + u32(xx)) * 16u + c4 + q]; }
      T[q * 153u + p] = wput(v);
    }
    for (var e = li; e < ${NW_LOAD}u; e += 128u) {
      let tap = e / ${CS * 16}u; let r = e % ${CS * 16}u;
      Ws[e] = wput(Wp[((ph * 4u + tap) * 64u + c0 + (r >> 4u)) * 16u + (r & 15u)]);
    }
    workgroupBarrier();
    for (var tap = 0u; tap < 4u; tap++) {
      let a = tap >> 1u; let b = tap & 1u;
      let rp = (row + a) * 17u + xs + b;
      for (var q = 0u; q < ${Q}u; q++) {
        let t0 = q * 153u + rp;
${U(8, (x) => `        let a${x} = wget(T[t0 + ${x}u]);`)}
${U(
  4,
  (cc) => `        {
          let wi = (tap * ${CS}u + q * 4u + ${cc}u) * 16u + cb4;
          let b0 = wget(Ws[wi]); let b1 = wget(Ws[wi + 1u]);
${U(8, (x) => `          A${x} = fma(vec4f(a${x}.${XYZW[cc]}), b0, A${x}); B${x} = fma(vec4f(a${x}.${XYZW[cc]}), b1, B${x});`)}
        }`,
)}
      }
    }
    workgroupBarrier();
  }
${U(8, (x) => `  { let o = by + ((2u * (iy0 + row) + py) * ${Wo}u + 2u * (ix0 + xs + ${x}u) + px) * 16u + cb4; Y[o] = A${x}; Y[o + 1u] = B${x}; }`)}
}`;
}
// [tap][ci][co] 3x3 weights -> [phase][tap][ci][co]: rows {0} | {1, 2} for py = 0, {0, 1} | {2} for py = 1; columns alike.
function convUpWeights(w, Cin = 64, Cout = 64) {
  const sets = [
      [[0], [1, 2]],
      [[0, 1], [2]],
    ],
    out = new Float32Array(16 * Cin * Cout);
  for (let py = 0; py < 2; py++)
    for (let px = 0; px < 2; px++)
      for (let a = 0; a < 2; a++)
        for (let b = 0; b < 2; b++) {
          const o = ((py * 2 + px) * 4 + a * 2 + b) * Cin * Cout;
          for (const ky of sets[py][a])
            for (const kx of sets[px][b]) {
              const s = (ky * 3 + kx) * Cin * Cout;
              for (let i = 0; i < Cin * Cout; i++) out[o + i] += w[s + i];
            }
        }
  return out;
}

// Small-image TAEF2 3x3 conv (Cin = Cout = 64, stride 1) as Winograd F(2x2, 3x3): 16 multiplies per 2x2 outputs
// instead of 36. Workgroup: 8 x 4 output pixels (4 x 2 tiles) x 64 co, 128 threads: 4x the workgroups of conv3w,
// which leaves most of the GPU idle on a 32x32 image (8 workgroups). Per 16-channel chunk: input patch -> shared,
// input transform (thread = tile x ci), then the 16 GEMMs (thread = component x 8 co over the 8 tiles); at the end
// the sums meet in shared memory (two halves of co, to fit 16 KB in FP16) for the output transform (thread = tile x
// 4 co). FP16 only: in FP32 the shared memory would exceed 16 KB. Used at 32² only: there it is much faster than
// conv3w and closer to an FP64 reference, while at 64² it gains little and at 128² it is slower.
function convWinoCode(H, W, f) {
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;   // [H*W][16]
@group(0) @binding(1) var<storage, read> Uw: array<vec4f>;  // [16 components][64 ci][16]
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
${f.bias ? '@group(0) @binding(3) var<storage, read> Bv: array<vec4f>;' : ''}
var<workgroup> Pt: array<vec4f, 240>;   // 6 rows x 10 cols x 4 vec4 (16 channels)
var<workgroup> Vs: array<f32, 2304>;    // [component][ci 16][tile 8 + 1 pad]: 0 bank conflicts
var<workgroup> Ms: array<wv4, 1152>;    // [component][tile 8][8 vec4 + 1 pad]: 0 bank conflicts (15.7 KB total <= 16 KB)
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let ox0 = (wg.x % ${W / 8}u) * 8u; let oy0 = (wg.x / ${W / 8}u) * 4u;
  let bo = wg.z * ${H * W * 16}u;
  let xi = li / 8u; let cob = li % 8u;
${U(8, (t) => `  var A${t} = vec4f(0.0); var B${t} = vec4f(0.0);`)}
  for (var c0 = 0u; c0 < 64u; c0 += 16u) {
    for (var e = li; e < 240u; e += 128u) {
      let q = e % 4u; let p = e / 4u;
      let yy = i32(oy0) + i32(p / 10u) - 1; let xx = i32(ox0) + i32(p % 10u) - 1;
      var v = vec4f(0.0);
      if (yy >= 0 && yy < ${H} && xx >= 0 && xx < ${W}) { v = X[bo + (u32(yy) * ${W}u + u32(xx)) * 16u + c0 / 4u + q]; }
      Pt[e] = v;
    }
    workgroupBarrier();
    {  // V = B^T d B, B^T = [1 0 -1 0; 0 1 1 0; 0 -1 1 0; 0 1 0 -1]
      let t = li / 16u; let ci = li % 16u; let tx = t % 4u; let ty = t / 4u; let q = ci / 4u; let cc = ci % 4u;
${U(4, (i) => U(4, (j) => `      let d${i}${j} = Pt[((ty * 2u + ${i}u) * 10u + tx * 2u + ${j}u) * 4u + q][cc];`))}
${U(4, (j) => `      let t0${j} = d0${j} - d2${j}; let t1${j} = d1${j} + d2${j}; let t2${j} = d2${j} - d1${j}; let t3${j} = d1${j} - d3${j};`)}
${U(
  4,
  (
    i,
  ) => `      Vs[(${i * 4}u * 16u + ci) * 9u + t] = t${i}0 - t${i}2; Vs[(${i * 4 + 1}u * 16u + ci) * 9u + t] = t${i}1 + t${i}2;
      Vs[(${i * 4 + 2}u * 16u + ci) * 9u + t] = t${i}2 - t${i}1; Vs[(${i * 4 + 3}u * 16u + ci) * 9u + t] = t${i}1 - t${i}3;`,
)}
    }
    workgroupBarrier();
    for (var ci = 0u; ci < 16u; ci++) {
      let base = (xi * 16u + ci) * 9u;
      let wi = (xi * 64u + c0 + ci) * 16u + cob * 2u;
      let b0 = Uw[wi]; let b1 = Uw[wi + 1u];
${U(8, (t) => `      { let a = vec4f(Vs[base + ${t}u]); A${t} = fma(a, b0, A${t}); B${t} = fma(a, b1, B${t}); }`)}
    }
    workgroupBarrier();
  }
  for (var h = 0u; h < 2u; h++) {
    if (cob / 4u == h) {
      let c = (cob % 4u) * 2u;
${U(8, (t) => `      Ms[(xi * 8u + ${t}u) * 9u + c] = wput(A${t}); Ms[(xi * 8u + ${t}u) * 9u + c + 1u] = wput(B${t});`)}
    }
    workgroupBarrier();
    if (li < 64u) {  // Y = A^T M A, A^T = [1 1 1 0; 0 1 -1 -1]
      let t = li / 8u; let cl = li % 8u; let c4 = h * 8u + cl; let tx = t % 4u; let ty = t / 4u;
${U(4, (i) => U(4, (j) => `      let m${i}${j} = wget(Ms[(${i * 4 + j}u * 8u + t) * 9u + cl]);`))}
${U(4, (j) => `      let s0${j} = m0${j} + m1${j} + m2${j}; let s1${j} = m1${j} - m2${j} - m3${j};`)}
${U(
  4,
  (k) => `      {
        let o = bo + ((oy0 + ty * 2u + ${k >> 1}u) * ${W}u + ox0 + tx * 2u + ${k & 1}u) * 16u + c4;
        var v = ${['s00 + s01 + s02', 's01 - s02 - s03', 's10 + s11 + s12', 's11 - s12 - s13'][k]};
        ${f.bias ? 'v += Bv[c4];' : ''}
        ${f.resid ? 'v += Y[o];' : ''}
        ${f.relu ? 'v = max(v, vec4f(0.0));' : ''}
        Y[o] = v;
      }`,
)}
    }
    workgroupBarrier();
  }
}`;
}
// [tap][ci][co] 3x3 weights -> U = G g G^T per (ci, co), stored [component][ci][co].
function convWinoWeights(w, Cin = 64, Cout = 64) {
  const G = [
      [1, 0, 0],
      [0.5, 0.5, 0.5],
      [0.5, -0.5, 0.5],
      [0, 0, 1],
    ],
    u = new Float32Array(16 * Cin * Cout);
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++)
      for (let a = 0; a < 3; a++)
        for (let b = 0; b < 3; b++) {
          const k = G[i][a] * G[j][b];
          if (!k) continue;
          const s = (a * 3 + b) * Cin * Cout,
            o = (i * 4 + j) * Cin * Cout;
          for (let e = 0; e < Cin * Cout; e++) u[o + e] += k * w[s + e];
        }
  return u;
}

// Vectorized element cast (d.x = number of vec4 elements per batch item; all callers pass multiples of 4).
const castCode = (from, to) => `${from === 'f16' || to === 'f16' ? 'enable f16;' : ''}
@group(0) @binding(0) var<storage, read> X: array<vec4<${from}>>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4<${to}>>;
@group(0) @binding(3) var<uniform> d: vec4u;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) { let i = gid.x; if (i < d.x) { let o = gid.y * d.x + i; Y[o] = vec4<${to}>(X[o]); } }`;

// R3GAN2 InterpolativeUpsampler: transposed conv, stride 2, separable taps [1,3,3,1]/4, optional per-channel gain.
// Vectorized branchless 2x2 vec4 gather (replaces 16-tap branchy scalar loop; d.z = C/4, d.w = output vec4 count).
function upCode(gain) {
  return `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(3) var<uniform> d: vec4u;               // input h, w, C/4, output vec4 count
${gain ? '@group(0) @binding(4) var<storage, read> Gv: array<vec4f>;' : ''}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= d.w) { return; }
  let C4 = d.z; let bx = gid.y * d.x * d.y * C4; let by = gid.y * d.w;
  let w2 = d.y * 2u; let c4 = i % C4; let p = i / C4;
  let ox = p % w2; let oy = p / w2;
  let ny = oy >> 1u; let nx = ox >> 1u;
  let fy = select(i32(ny) - 1, i32(ny) + 1, (oy & 1u) != 0u);
  let fx = select(i32(nx) - 1, i32(nx) + 1, (ox & 1u) != 0u);
  let vy = fy >= 0 && fy < i32(d.x); let vx = fx >= 0 && fx < i32(d.y);
  var acc = vec4f(0.5625) * X[bx + (ny * d.y + nx) * C4 + c4];
  if (vx) { acc = fma(vec4f(0.1875), X[bx + (ny * d.y + u32(fx)) * C4 + c4], acc); }
  if (vy) { acc = fma(vec4f(0.1875), X[bx + (u32(fy) * d.y + nx) * C4 + c4], acc); }
  if (vy && vx) { acc = fma(vec4f(0.0625), X[bx + (u32(fy) * d.y + u32(fx)) * C4 + c4], acc); }
  Y[by + i] = acc${gain ? ' * Gv[c4]' : ''};
}`;
}

// Head basis: out[t, g*32+o] = lrelu(sum_c h[g*32+c] * wb[g, t, c, o]), 16 positions x `hidden` channels.
const basisCode = (hidden) => `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= ${16 * hidden}u) { return; }
  let bx = gid.y * ${hidden}u; let by = gid.y * ${16 * hidden}u;
  let o = i % 32u; let g = (i / 32u) % ${hidden / 32}u; let t = i / ${hidden}u;
  var v = 0.0;
  for (var c = 0u; c < 32u; c++) { v = fma(X[bx + g * 32u + c], Wt[((g * 16u + t) * 32u + c) * 32u + o], v); }
  Y[by + i] = ${lrelu};
}`;

// R3GAN2 PolyphaseUpsampler, channel ratio 2 (Cin -> Cin/2): pre-filter U[c](Y, X) = gain * x[Y/2, X/2, 2c + s] with
// s = X%2 for even c, Y%2 for odd c (phase gather + pixel shuffle), then the 3x3 filter [1,2,1]^2/16, zero padded.
const upP2Code = `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> d: vec4u;               // input h, w, Cin, output count
@group(0) @binding(4) var<storage, read> Gv: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= d.w) { return; }
  var K = array<f32, 3>(0.25, 0.5, 0.25);
  let bx = gid.y * d.x * d.y * d.z; let by = gid.y * d.w;
  let Co = d.z / 2u; let H2 = i32(d.x * 2u); let W2 = i32(d.y * 2u);
  let c = i % Co; let p = i / Co; let ox = i32(p % u32(W2)); let oy = i32(p / u32(W2));
  var acc = f32(0.0);
  for (var ky = 0; ky < 3; ky++) {
    let yy = oy + ky - 1; if (yy < 0 || yy >= H2) { continue; }
    for (var kx = 0; kx < 3; kx++) {
      let xx = ox + kx - 1; if (xx < 0 || xx >= W2) { continue; }
      let s = select(u32(yy & 1), u32(xx & 1), c % 2u == 0u); let src = 2u * c + s;
      acc += K[ky] * K[kx] * X[bx + (u32(yy / 2) * d.y + u32(xx / 2)) * d.z + src] * Gv[src];
    }
  }
  Y[by + i] = acc;
}`;

// TAEF2 input: latent -> FLUX.2 BN-normalized latent (A, B) -> TAESD soft clamp tanh(x/3)*3 (vec4 vectorized).
const preCode = `
@group(0) @binding(0) var<storage, read> X: array<vec4<fp32>>;
@group(0) @binding(1) var<storage, read> Av: array<vec4<fp32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(4) var<storage, read> Bv: array<vec4<fp32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= 8192u) { return; }
  let bo = gid.y * 8192u;
  Y[bo + i] = vec4f(tanh(clamp((X[bo + i] * Av[i] + Bv[i]) / 3.0, vec4<fp32>(-15.0), vec4<fp32>(15.0))) * 3.0);
}`;

// GroupNorm(4 groups, 256 channels) statistics over all pixels: one workgroup per group.
const gnStatsCode = `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<fp32>;
@group(0) @binding(3) var<uniform> d: vec4u;               // pixels
var<workgroup> s1: array<fp32, 256>;
var<workgroup> s2: array<fp32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let g = wg.x; let n = d.x * 64u; let bx = wg.y * d.x * 256u; let by = wg.y * 8u;
  var a: fp32 = 0.0; var b: fp32 = 0.0;
  for (var e = li; e < n; e += 256u) { let v = fp32(X[bx + (e / 64u) * 256u + g * 64u + e % 64u]); a += v; b += v * v; }
  s1[li] = a; s2[li] = b;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { s1[li] += s1[li + s]; s2[li] += s2[li + s]; } workgroupBarrier(); }
  if (li == 0u) { let m = s1[0] / fp32(n); Y[by + 2u * g] = m; Y[by + 2u * g + 1u] = inverseSqrt(max(s2[0] / fp32(n) - m * m, 0.0) + 1e-5); }
}`;
const gnNormCode = `
@group(0) @binding(0) var<storage, read> St: array<fp32>;
@group(0) @binding(1) var<storage, read> Gw: array<fp32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> d: vec4u;               // element count
@group(0) @binding(4) var<storage, read> Gb: array<fp32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= d.x) { return; }
  let c = i % 256u; let g = c / 64u; let bs = gid.y * 8u; let bo = gid.y * d.x + i;
  Y[bo] = f32(max((fp32(Y[bo]) - St[bs + 2u * g]) * St[bs + 2u * g + 1u] * Gw[c] + Gb[c], 0.0));
}`;
// TAEF2 kernels are written for f32 with 'fp32' where FP32 must stay; th() turns them into FP16 when HALF.
// Shared-memory vec4 arrays are declared array<wv4, N>, written as wput(v) and read as wget(x). In FP16 they hold
// vec2u: DXIL (Chrome on D3D12) has no vector types, so a vec4h shared-memory read becomes four 16-bit LDS loads, while
// a vec2u read stays one 64-bit load and the bitcast costs nothing. FP32: vec4f.
// That bitcast is valid WGSL, but naga (Firefox, wgpu 25-30) rejects bitcasts that change the component count, so
// createFastGAN tests it once (bitcastOK) and otherwise keeps vec4h in shared memory.
const BITCAST =
  'alias wv4 = vec2u;\nfn wput(v: vec4h) -> vec2u { return bitcast<vec2u>(v); }\nfn wget(v: vec2u) -> vec4h { return bitcast<vec4h>(v); }\n';
const PLAIN = (v) =>
  `alias wv4 = ${v};\nfn wput(v: ${v}) -> ${v} { return v; }\nfn wget(v: ${v}) -> ${v} { return v; }\n`;
const bitcastCache = new WeakMap();
export async function bitcastOK(device) {
  let p = bitcastCache.get(device);
  if (!p) {
    p = (async () => {
      device.pushErrorScope('validation');
      const m = device.createShaderModule({
        code: `enable f16;\n${BITCAST}@compute @workgroup_size(1) fn main() { _ = wget(wput(vec4h(1.0))); }`,
      });
      const [err, info] = await Promise.all([device.popErrorScope(), m.getCompilationInfo()]);
      return !err && !info.messages.some((x) => x.type === 'error');
    })();
    bitcastCache.set(device, p);
  }
  return p;
}

const VEC4 = !globalThis.location?.search?.includes('novec4');
const POLY = !globalThis.location?.search?.includes('nopoly'); // TAEF2 upsample convs as 4 phase convs
const GEMMT = !globalThis.location?.search?.includes('nogemmt'); // FP32 generator 1x1 convs: gemmTCode, not gemmVCode
const WINO = !globalThis.location?.search?.includes('nowino'); // TAEF2 32² convs as Winograd F(2x2, 3x3) (FP16)
// Grouped-conv tilings picked by timing (gconvTune), per GPU, precision, and batch tier: { [map size]: index into gconvCands }.
// Saved in localStorage when there is one (not in workers); ?retune times them again.
const gconvKey = (device, h, batched = false) => {
  const i = device.adapterInfo || {};
  return `r3gan2-gconv-3|${i.vendor}|${i.architecture}|${i.description}|${h ? 16 : 32}|${batched ? 'b' : '1'}`;
};
const gconvLoad = (key) => {
  try {
    return globalThis.location?.search?.includes('retune')
      ? {}
      : JSON.parse(globalThis.localStorage?.getItem(key) || '{}');
  } catch {
    return {};
  }
};
const gconvSave = (key, v) => {
  try {
    globalThis.localStorage?.setItem(key, JSON.stringify(v));
  } catch {
    /* storage off */
  }
};
// Hands weight tensors to their users in file order as the bytes arrive, so a weights file is never whole in memory
// (one tensor at a time): src an ArrayBuffer or an async iterable of Uint8Array chunks (lab.js: cachedChunks); wants
// [{ off, n, use(Float32Array) }], offset and length in floats. Every ~32 MB the uploads so far are flushed and waited
// for, so the GPU's staging copies do not pile up either. Throws if the bytes end before the last wanted tensor.
// Also used by flux2dec.js.
export async function feedTensors(device, src, wants) {
  wants = [...wants].sort((a, b) => a.off - b.off);
  if (src instanceof ArrayBuffer) src = [new Uint8Array(src)];
  // one scratch buffer for every tensor (a use must not keep it): a new one each would be garbage as large as the file
  const scratch = new ArrayBuffer(4 * Math.max(0, ...wants.map((w) => w.n)));
  let i = 0,
    pos = 0, // bytes of src before the current chunk
    t = null, // the bytes of wants[i]'s tensor, as they come
    fill = 0,
    sent = 0,
    tY = performance.now();
  for await (const c of src) {
    const end = pos + c.byteLength;
    while (i < wants.length) {
      const a = wants[i].off * 4,
        len = wants[i].n * 4;
      if (a >= end) break;
      t ??= new Uint8Array(scratch, 0, len);
      const from = Math.max(a + fill, pos),
        to = Math.min(a + len, end);
      if (from < to) {
        t.set(c.subarray(from - pos, to - pos), from - a);
        fill = to - a;
      }
      if (fill < len) break;
      const f = new Float32Array(scratch, 0, len / 4);
      for (; i < wants.length && wants[i].off * 4 === a; i++) await wants[i].use(f);
      t = null;
      fill = 0;
      if ((sent += len) > 32e6) {
        sent = 0;
        device.queue.submit([]);
        await device.queue.onSubmittedWorkDone();
      }
      if (performance.now() - tY > 8) {
        await new Promise((r) => setTimeout(r)); // breaks for the page's own work
        tY = performance.now();
      }
    }
    pos = end;
  }
  if (i < wants.length) throw new Error(`the weights file is incomplete (${pos} bytes)`);
}
// Exact 3-slot activation scratch planner shared by fastganBatchInfo() and createFastGAN():
// Generator stages ping-pong inside 3 shared buffers S[0..2] and TAEF2 reuses those exact same 3 buffers once the
// generator finishes, while all RGB decode outputs (32/64/128/256 px) share one output buffer. Cuts batch scratch
// VRAM roughly in half (~80-180 MB saved at B=32) with zero overlap between live tensors.
function scratchPlan(man, B, BM, BF, { half = false, gHalf = false } = {}) {
  const widths = man.widths,
    hidden = man.head_hidden || 1024,
    inDim = man.in_dim || 129,
    rgb = man.output === 'rgb';
  const gh = gHalf && !rgb,
    h = half && !rgb,
    gB = gh ? 2 : 4,
    tB = h ? 2 : 4;
  const slots = [0, 0, 0];
  const use = (s, elems, bpe) => {
    const n = elems * bpe;
    if (n > slots[s]) slots[s] = n;
  };
  use(0, B * hidden, 4); // h1
  use(1, B * 16 * hidden, 4); // hb
  use(2, B * 16 * widths[0], 4); // h3
  use(0, B * 64 * widths[0], 4); // up(4->8) FP32
  let xs = 0,
    y1s = 1,
    y2s = 2;
  if (gh) {
    use(2, B * 64 * widths[0], gB); // cast f32->f16 into S[2]
    xs = 2;
    y1s = 0;
    y2s = 1;
  }
  let res = 8;
  for (let s = 0; s < widths.length; s++) {
    const C = widths[s],
      P = res * res;
    use(xs, B * P * C, gB);
    use(y1s, B * P * 2 * C, gB);
    use(y2s, B * P * 2 * C, gB);
    if (s < widths.length - 1) {
      use(y1s, B * 4 * P * widths[s + 1], gB);
      [xs, y1s] = [y1s, xs];
      res *= 2;
    }
  }
  if (!rgb) {
    const bigElems = Math.max(BF * 256 * 256 * 64, BM * 128 * 128 * 64, B * 64 * 64 * 64);
    use(0, bigElems, tB); // cur
    use(1, bigElems, tB); // t1 / t0 / pbuf
    use(2, bigElems, tB); // t2
  }
  const imgBytes = rgb
    ? B * res * res * 3 * 4
    : Math.max(BF * 256 * 256, BM * 128 * 128, B * 64 * 64) * 3 * 4;
  const fixedPerTile =
    inDim * 4 +
    (!gh && GEMMT ? (1 << 18) * 4 : 0) +
    (rgb ? 0 : 1024 * 32 * 4 + (gh ? 1024 * 32 * 2 : 0) + 8 * 4);
  const totalBytes = slots[0] + slots[1] + slots[2] + imgBytes + B * fixedPerTile;
  const maxSingleBytes = Math.max(slots[0], slots[1], slots[2], imgBytes);
  return { slots, imgBytes, totalBytes, maxSingleBytes };
}
export function fastganBatchInfo(device, man, { half = false, gHalf = false } = {}) {
  const opts = { half, gHalf },
    planOf = (b, bMid = b, bFull = bMid) => scratchPlan(man, b, bMid, bFull, opts);
  const lim =
    device && device.limits
      ? Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)
      : 128 * 2 ** 20;
  const baseBytes = planOf(1, 1, 1).totalBytes;
  const fitsLimits = (b, bMid = b, bFull = bMid) => planOf(b, bMid, bFull).maxSingleBytes <= lim;
  const extraMiB = (b, bMid = b, bFull = bMid) =>
    Math.max(0, planOf(b, bMid, bFull).totalBytes - baseBytes) / 2 ** 20;
  return {
    fitsLimits,
    extraMiB,
  };
}
export async function createFastGAN(
  device,
  man,
  wbin,
  {
    half = false,
    gHalf = false,
    heads = null,
    maxBatch = 1,
    maxMidBatch = maxBatch,
    maxFullBatch = maxMidBatch,
  } = {},
) {
  let B = Math.max(1, Math.min(256, Math.floor(maxBatch) || 1)),
    BM = Math.max(1, Math.min(B, Math.floor(maxMidBatch) || 1)),
    BF = Math.max(1, Math.min(BM, Math.floor(maxFullBatch) || 1));
  const wv2u = (half || gHalf) && (await bitcastOK(device));
  const th = (code, half) =>
    half
      ? 'enable f16;\nalias fp32 = f32;\n' +
        (wv2u ? BITCAST : PLAIN('vec4h')) +
        code.replaceAll('f32', 'f16').replaceAll('vec4f', 'vec4h')
      : 'alias fp32 = f32;\n' + PLAIN('vec4f') + code;
  const T = man.tensors;
  const USE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const owned = []; // every buffer this network creates, so destroy() can free them all
  const own = (b) => {
    owned.push(b);
    return b;
  };
  const pending = [];
  let aborted = false;
  const cleanup = () => {
    aborted = true;
    for (const b of owned) b.destroy();
    owned.length = 0;
    if (pending.length) Promise.allSettled(pending);
  };
  try {
  const buf = (n, bytes = 4) =>
    own(device.createBuffer({ size: Math.max(16, Math.ceil((n * bytes) / 16) * 16), usage: USE })); // bytes: per element (FP16 weights: 2)
  const wcache = {},
    wants = []; // filled from the weights as they arrive (feedTensors), once the network is laid out
  let h16 = null; // FP16 scratch for the uploads
  // Weight buffer for a manifest tensor, optionally transformed (convUpWeights, convWinoWeights: 3 x 3 taps -> 16);
  // h: upload as FP16 (Float16Array: Chrome 135+).
  const W = (name, h = false, transform = null) => {
    const key = name + (transform ? ':' + transform.name : '') + (h ? ':h' : '');
    if (!wcache[key]) {
      if (!T[name]) throw new Error('missing weight ' + name);
      const [o, n] = T[name];
      const b = buf(transform ? (n / 9) * 16 : n, h ? 2 : 4);
      wants.push({
        off: o,
        n,
        use: (w) => {
          if (aborted) return;
          const src = transform ? transform(w) : w;
          if (h) {
            const len = src.length + (src.length & 1); // writes are 4-byte multiples
            if (!(h16?.length >= len)) h16 = new Float16Array(len); // reused: writeBuffer copies at once
            const a = h16.subarray(0, len);
            a.set(src);
            if (len > src.length) a[len - 1] = 0;
            device.queue.writeBuffer(b, 0, a);
          }
          else device.queue.writeBuffer(b, 0, src);
        },
      });
      wcache[key] = b;
    }
    return wcache[key];
  };
  // the pipelines, and the weights streamed into their buffers; a failure (say, a download cut short) frees them all
  const ready = () =>
    Promise.all([...pending, feedTensors(device, wbin, wants)])
      .then(() => {
        h16 = null;
        wants.length = 0;
        pending.length = 0;
      })
      .catch((e) => {
        h16 = null;
        wants.length = 0;
        cleanup();
        throw e;
      });
  const pipes = {};
  // Pipelines compile asynchronously and in parallel (a browser may use several threads), so a cold build (no shader
  // cache) is shorter than with createComputePipeline one at a time. Bind groups are made once each pipeline is ready.
  const pipe = (code) =>
    (pipes[code] ??= device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    }));
  const uni = (a) => {
    const b = own(
      device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    );
    device.queue.writeBuffer(b, 0, new Uint32Array([...a, 0, 0, 0, 0].slice(0, 4)));
    return b;
  };
  const ops = [];
  const bind = (p, binds) =>
    device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: Object.entries(binds).map(([k, buffer]) => ({ binding: +k, resource: { buffer } })),
    });
  const make = (kind, code, binds, wx, wy = 1, wz = 1, ba = null) => {
    const o = { kind, wx, wy, wz, ba, binds };
    pending.push(
      pipe(code).then((p) => {
        if (aborted) return;
        o.p = p;
        o.bg = bind(p, binds);
      }),
    );
    return o;
  };
  const op = (...a) => {
    const o = make(...a);
    ops.push(o);
    return o;
  };
  const PART = 1 << 18, // FP32 partial sums for split-K GEMMs (floats per tile)
    vecUnis = []; // [uniBuf, P] for vecExact gemmVCode ops whose d.x = P * B grows on growBatch
  let part = null;
  const gemm = (kind, X, w, Y, P, K, N, f = {}, extra = {}) => {
    const b = { 0: X, 1: W(w, f.half), 2: Y };
    if (f.bias) b[4] = W(extra.bias, f.half);
    if (f.noise) {
      b[5] = W(extra.s, f.half);
      b[6] = noise;
    }
    if (
      GEMMT &&
      !f.half &&
      kind.startsWith('G 1x1') &&
      P % 32 === 0 &&
      N % 64 === 0 &&
      K % 8 === 0
    ) {
      // Split K until there are ~64 workgroups (8x8 and 16x16 images have only 16-64 tiles)
      let S = 1;
      while (S < 8 && (P / 32) * (N / 64) * S < 64 && K % (16 * S) === 0 && P * N * 2 * S <= PART)
        S *= 2;
      const e = {
        ...(f.bias && { 4: b[4] }),
        ...(f.noise && { 3: uni([P, N, K, extra.off || 0]), 5: b[5], 6: b[6] }),
      };
      if (S === 1) {
        op(
          kind,
          th(gemmTCode(P, N, K, 1, f, B), false),
          { 0: X, 1: b[1], 2: Y, ...e },
          N / 64,
          P / 32,
          1,
          'y',
        );
        return;
      }
      part ??= buf(PART * B);
      op(
        kind,
        th(gemmTCode(P, N, K, S, f, B), false),
        { 0: X, 1: b[1], 7: part },
        N / 64,
        P / 32,
        S,
        'y',
      );
      op(
        kind,
        th(gemmTReduce(P, N, S, f, B), false),
        { 2: Y, 7: part, ...e },
        (P * N) / 256,
        1,
        1,
        'x',
      );
      return;
    }
    const kAlign = 16;
    const wide = !!(f.half && N % 128 === 0);
    const bn = wide ? 128 : 64;
    const vecExact = VEC4 && P % 64 === 0 && N % 64 === 0 && K % kAlign === 0;
    if (vecExact) {
      b[3] = uni([P * B, N, K, extra.off || 0]);
      vecUnis.push([b[3], P]);
      op(
        kind,
        th(gemmVCode(f, f.noise ? P : 0, wide), f.half),
        b,
        Math.ceil(N / bn),
        Math.ceil(P / 64),
        1,
        'y',
      );
      return;
    }
    // Use fast gemmVCode for head.w3 (P = 16, N % 64 == 0, K % 16 == 0) across all B >= 1 via m < d.x guard
    const useVec = VEC4 && P >= 16 && N % 64 === 0 && K % kAlign === 0;
    const code = th(useVec ? gemmVCode(f, f.noise ? P : 0, wide) : gemmCode(f, f.noise ? P : 0), f.half);
    b[3] = uni([P, N, K, extra.off || 0]);
    const o = { kind, wx: Math.ceil(N / (useVec ? bn : 64)), wy: Math.ceil(P / 64), wz: 1, ba: null, binds: b, pBatch: P, bgs: null, makeBg: null };
    pending.push(
      pipe(code).then((p) => {
        if (aborted) return;
        o.p = p;
        o.bgs = [];
        o.makeBg = (bi) =>
          (o.bgs[bi] ??= bind(p, { ...o.binds, 3: bi === 1 ? o.binds[3] : uni([bi * P, N, K, extra.off || 0]) }));
        o.bg = o.makeBg(1);
      }),
    );
    ops.push(o);
  };
  const conv3 = (kind, X, w, Y, H, Wd, Cin, Cout, f = {}, bias) => {
    if (
      f.ups &&
      POLY &&
      Cin === 64 &&
      Cout === 64 &&
      !f.bias &&
      !f.relu &&
      !f.resid &&
      (Wd / 2) % 16 === 0 &&
      (H / 2) % 8 === 0
    ) {
      op(
        kind,
        th(convUpCode(H / 2, Wd / 2, !!f.half), f.half),
        { 0: X, 1: W(w, f.half, convUpWeights), 2: Y },
        (H / 16) * (Wd / 32),
        4,
        1,
        'z',
      );
      return;
    }
    if (
      f.half &&
      WINO &&
      !f.ups &&
      Cin === 64 &&
      Cout === 64 &&
      H * Wd <= 1024 &&
      Wd % 8 === 0 &&
      H % 4 === 0
    ) {
      const b = { 0: X, 1: W(w, true, convWinoWeights), 2: Y };
      if (f.bias) b[3] = W(bias, true);
      op(kind, th(convWinoCode(H, Wd, f), true), b, (Wd / 8) * (H / 4), 1, 1, 'z');
      return;
    }
    const b = { 0: X, 1: W(w, f.half), 2: Y, 3: uni([H, Wd, Cin, Cout]) };
    if (f.bias) b[4] = W(bias, f.half);
    const wide =
      VEC4 &&
      Cout === 64 &&
      Wd % 16 === 0 &&
      Cin % (f.half ? 16 : 8) === 0 &&
      !globalThis.location?.search?.includes('nowide');
    // Cout is 64 everywhere except the final RGB layer (bias + clamp, no upsample or residual).
    op(
      kind,
      th(
        Cout === 3 ? convRGBCode() : wide ? conv3wCode(f, !!f.half) : VEC4 ? conv3vCode(f) : conv3gCode(f),
        f.half,
      ),
      b,
      (H / 8) * (Wd / (wide ? 16 : 8)),
      1,
      1,
      'z',
    );
  };
  const up = (X, Y, h, w, C, gain, hf = false) => {
    const c4 = C / 4,
      n4 = 4 * h * w * c4,
      b = { 0: X, 2: Y, 3: uni([h, w, c4, n4]) };
    if (gain) b[4] = W(gain, hf);
    op('G upsample', th(upCode(!!gain), hf), b, Math.ceil(n4 / 256), 1, 1, 'y');
  };

  // ---- generator ----
  // Sizes come from the manifest; ImageNet-S manifests predate these fields, hence the defaults.
  const widths = man.widths,
    nb = man.blocks_per_stage,
    trans = man.transitions || widths.slice(1).map(() => 'i');
  const hidden = man.head_hidden || 1024,
    inDim = man.in_dim || 129,
    rgb = man.output === 'rgb';
  const gh = gHalf && !rgb, // generator trunk in FP16 (head and latent stay FP32); ImageNet only
    gB = gh ? 2 : 4;
  // Three shared activation scratch buffers S[0..2] reused across generator head, generator stages, and TAEF2 blocks,
  // plus one shared RGB output buffer (img) reused across dec256 and all stage heads (only one ever runs per batch).
  const sp = scratchPlan(man, B, BM, BF, { half, gHalf }),
    S = sp.slots.map((bytes) => buf(bytes, 1));
  let sharedImg = buf(sp.imgBytes, 1),
    inp = buf(B * inDim),
    lat = null,
    lat16 = null,
    st = null,
    expandOp = null;
  const noise = buf(man.noise_total || 5376);
  const h1 = S[0],
    hb = S[1],
    h3 = S[2];
  gemm('G head', inp, 'head.w1', h1, 1, inDim, hidden, { lrelu: true });
  op(
    'G head',
    basisCode(hidden),
    { 0: h1, 1: W('head.wb'), 2: hb },
    Math.ceil((16 * hidden) / 256),
    1,
    1,
    'y',
  );
  gemm('G head', hb, 'head.w3', h3, 16, hidden, widths[0]);
  let res = 8,
    x = S[0],
    y1 = S[1],
    y2 = S[2],
    off = 0;
  up(h3, x, 4, 4, widths[0]);
  if (gh) {
    const n4 = (64 * widths[0]) / 4;
    op(
      'G head',
      castCode('f32', 'f16'),
      { 0: x, 2: S[2], 3: uni([n4]) },
      Math.ceil(n4 / 256),
      1,
      1,
      'y',
    );
    x = S[2];
    y1 = S[0];
    y2 = S[1];
  }
  const gKey = gconvKey(device, gh, B > 1),
    gSaved = gconvLoad(gKey),
    gTune = [];
  for (let s = 0; s < widths.length; s++) {
    const C = widths[s],
      P = res * res;
    for (let b = 0; b < nb[s]; b++) {
      const p = `s${s}b${b}`;
      gemm(
        'G 1x1 in',
        x,
        p + '.w1',
        y1,
        P,
        C,
        2 * C,
        { bias: true, noise: true, lrelu: true, half: gh },
        { bias: p + '.b1', s: p + '.s1', off },
      );
      off += P;
      const gb = { 0: y1, 1: W(p + '.w2', gh), 2: y2, 3: uni([res, res, 2 * C]) },
        cands = gconvCands(res, gh);
      const pick = cands[gSaved[res]],
        gc = pick || cands[2]; // until tuned: 8 x 8 / 8 px (fast & 6.25 KB FP16 / 12.5 KB FP32)
      const o = op(
        'G grouped 3x3',
        th(VEC4 ? gconvVCode(gc, gh) : gconvCode, gh),
        gb,
        VEC4 ? P / (gc.TW * gc.TH) : P / 64,
        VEC4 ? 1 : (2 * C) / 32,
        VEC4 ? (2 * C) / 32 : 1,
        VEC4 ? 'y' : 'z',
      );
      if (VEC4 && !pick) gTune.push({ o, res, binds: gb, n: P * 2 * C });
      gemm('G 1x1 out', y2, p + '.w3', x, P, 2 * C, C, { resid: true, half: gh });
    }
    if (s < widths.length - 1) {
      const p2 = trans[s] === 'p2',
        xn = y1;
      if (p2)
        op(
          'G upsample',
          th(upP2Code, gh),
          { 0: x, 2: xn, 3: uni([res, res, C, 4 * P * widths[s + 1]]), 4: W(`s${s}.tgain`, gh) },
          Math.ceil((4 * P * widths[s + 1]) / 256),
          1,
          1,
          'y',
        );
      else up(x, xn, res, res, C, `s${s}.tgain`, gh);
      [x, y1] = [xn, x];
      res *= 2;
    }
  }
  // The head's input: z, then the class vector (if any), then a constant 1, which carries the first layer's bias.
  let inBuf = new Float32Array(B * inDim);
  for (let bi = 0; bi < B; bi++) inBuf[bi * inDim + inDim - 1] = 1;
  // The noise is uploaded only when it is a different array (the page makes a new one per noise seed or truncation):
  // for FFHQ it is several hundred KB, too much to send again every frame.
  let lastNoise = null;
  const setInputs = (z, c, n) => {
    inBuf.set(z, 0);
    if (c) inBuf.set(c, z.length);
    device.queue.writeBuffer(inp, 0, inBuf, 0, inDim);
    if (n !== lastNoise) {
      device.queue.writeBuffer(noise, 0, n);
      lastNoise = n;
    }
  };
  const setInputsBatch = (zs, cs, n) => {
    const count = zs.length;
    if (count < 1 || count > B) throw new Error(`batch size ${count} exceeds maxBatch ${B}`);
    for (let bi = 0; bi < count; bi++) {
      const o = bi * inDim;
      inBuf.set(zs[bi], o);
      if (cs && cs[bi]) inBuf.set(cs[bi], o + zs[bi].length);
    }
    device.queue.writeBuffer(inp, 0, inBuf, 0, count * inDim);
    if (n !== lastNoise) {
      device.queue.writeBuffer(noise, 0, n);
      lastNoise = n;
    }
    return count;
  };
  if (rgb) {
    // pixel-space model (FFHQ): the aggregation layer writes display RGB in [0,1] straight into the image
    gemm(
      'G head',
      x,
      'agg.w',
      sharedImg,
      res * res,
      widths[widths.length - 1],
      3,
      { bias: true, clamp: true },
      { bias: 'agg.b' },
    );
    await ready();
    return finish({
      nG: ops.length,
      setInputs,
      setInputsBatch,
    });
  }
  lat = buf(B * 1024 * 32);
  const K = widths[widths.length - 1];
  if (gh) {
    lat16 = buf(B * 1024 * 32, 2);
    // Dual-write FP16 lat16 + FP32 lat in one head32 pass, eliminating expandOp during generation!
    op(
      'G head',
      th(head32Code(true), true),
      { 0: x, 1: W('agg.w', true), 2: lat16, 3: uni([1024, 32, K]), 4: lat },
      128,
      1,
      1,
      'x',
    );
    // Standalone vec4 expandOp is only used by net.expandLatent() when loading kept FP16 latents for decode
    expandOp = make(
      'G head',
      castCode('f16', 'f32'),
      { 0: lat16, 2: lat, 3: uni([8192]) },
      32,
      1,
      1,
      'y',
    );
  } else {
    op(
      'G head',
      th(head32Code(false), false),
      { 0: x, 1: W('agg.w', false), 2: lat, 3: uni([1024, 32, K]) },
      128,
      1,
      1,
      'x',
    );
  }
  const nG = ops.length;

  // ---- TAEF2 (reuses the generator's 3 scratch slots S[0..2]) ----
  const h = half; // TAEF2 activations and weights in FP16; the latent and the image stay FP32
  let cur = S[0],
    t1 = S[1],
    t2 = S[2];
  op('T pre', th(preCode, h), { 0: lat, 1: W('t.A'), 2: t1, 4: W('t.B') }, 32, 1, 1, 'y');
  res = 32;
  conv3(
    'T conv 32²',
    t1,
    't.c0.w',
    cur,
    32,
    32,
    32,
    64,
    { bias: true, relu: true, half: h },
    't.c0.b',
  );
  st = buf(B * 8);
  const ends = {}; // ends: each stage's last op and features, by resolution
  for (const i of man.taef2_blocks) {
    const k = `T conv ${res}²`;
    if (T[`t.b${i}.p1`]) {
      const P = res * res;
      gemm('T groupnorm pool', cur, `t.b${i}.p1`, t1, P, 64, 256, { half: h });
      op('T groupnorm pool', th(gnStatsCode, h), { 0: t1, 2: st, 3: uni([P]) }, 4, 1, 1, 'y');
      op(
        'T groupnorm pool',
        th(gnNormCode, h),
        { 0: st, 1: W(`t.b${i}.gnw`), 2: t1, 3: uni([P * 256]), 4: W(`t.b${i}.gnb`) },
        Math.ceil((P * 256) / 256),
        1,
        1,
        'y',
      );
      gemm('T groupnorm pool', t1, `t.b${i}.p2`, cur, P, 256, 64, { resid: true, half: h });
    }
    conv3(
      k,
      cur,
      `t.b${i}.c0.w`,
      t1,
      res,
      res,
      64,
      64,
      { bias: true, relu: true, half: h },
      `t.b${i}.c0.b`,
    );
    conv3(
      k,
      t1,
      `t.b${i}.c1.w`,
      t2,
      res,
      res,
      64,
      64,
      { bias: true, relu: true, half: h },
      `t.b${i}.c1.b`,
    );
    conv3(
      k,
      t2,
      `t.b${i}.c2.w`,
      cur,
      res,
      res,
      64,
      64,
      { bias: true, resid: true, relu: true, half: h },
      `t.b${i}.c2.b`,
    );
    const u = man.taef2_ups[String(i)];
    if (u) {
      ends[res] = { end: ops.length, feat: cur }; // a stage's last block is done: its features, before the upsample
      conv3(`T conv ${2 * res}²`, cur, `t.${u}.w`, t1, 2 * res, 2 * res, 64, 64, {
        ups: true,
        half: h,
      });
      [cur, t1] = [t1, cur];
      res *= 2;
    }
  }
  const img = sharedImg;
  conv3(
    'T conv 256²',
    cur,
    't.out.w',
    img,
    256,
    256,
    64,
    3,
    { bias: true, clamp: true, half: h },
    't.out.b',
  );
  // Stage heads (lab.js: stageheads.json): a decode to an earlier stage runs TAEF2's ops up to that stage's end, then
  // its head, a 5x5 conv of the stage's 64 features to RGB, fitted by least squares against the full decode shrunk to
  // that size. Each head shares the single RGB output buffer (only one stage ever runs at a time); weights stay FP32.
  const stages = {};
  for (const [r, hd] of Object.entries(heads || {})) {
    const e = ends[r],
      K = hd.k,
      n = K * K;
    if (!e) continue;
    const w = new Float32Array(n * 64 * 3); // from unfold order [(ci, ky, kx), colour] to [tap, ci, colour]
    for (let ci = 0; ci < 64; ci++)
      for (let t = 0; t < n; t++)
        for (let c = 0; c < 3; c++) w[(t * 64 + ci) * 3 + c] = hd.w[ci * n + t][c];
    const wb = buf(w.length),
      bb = buf(3);
    device.queue.writeBuffer(wb, 0, w);
    device.queue.writeBuffer(bb, 0, new Float32Array(hd.b));
    const o = make(
      `T head ${r}²`,
      th(convRGBCode(K, 'fp32'), h),
      { 0: e.feat, 1: wb, 2: img, 3: uni([+r, +r, 64, 3]), 4: bb },
      (r / 8) * (r / 8),
      1,
      1,
      'z',
    );
    o.maxBatch = +r >= 256 ? BF : +r >= 128 ? BM : B;
    stages[r] = { end: e.end, img, op: o };
  }

  const midStart = ends[64] ? ends[64].end : nG,
    fullStart = ends[128] ? ends[128].end : nG;
  await ready();
  return finish({ nG, midStart, fullStart, setInputs, setInputsBatch, stages });

  // Runs in the background once the network is returned; until it finishes, grouped convs use the default tiling.
  // Compiles the candidate tilings, times each on the first grouped conv of each map size (several dispatches per pass,
  // best of 3, output to a scratch buffer so frames in flight are untouched) and switches every grouped conv of that
  // size to the fastest, between frames. Each candidate gives identical results; only speed differs. GPU timestamps
  // when the device has them, else wall clock (which includes a submit round trip, so close candidates can swap).
  // Once per GPU. It runs after returning, not before, because compiling the candidates can take seconds in some
  // browsers.
  async function gconvTune() {
    const sizes = [...new Set(gTune.map((e) => e.res))];
    if (!sizes.length) return;
    const dead = () => !owned.length; // destroy() ran: the buffers are gone
    const ts = device.features.has('timestamp-query');
    const qs = ts && device.createQuerySet({ type: 'timestamp', count: 2 });
    const qb =
      ts &&
      device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
    const qr =
      ts &&
      device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const time = async (c, binds, out, wz, tuneB, reps) => {
      if (dead()) return Infinity;
      if (c.src !== binds[0]) {
        c.src = binds[0];
        c.bg = bind(c.p, { ...binds, 2: out });
      }
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass(
        ts
          ? {
              timestampWrites: {
                querySet: qs,
                beginningOfPassWriteIndex: 0,
                endOfPassWriteIndex: 1,
              },
            }
          : {},
      );
      pass.setPipeline(c.p);
      pass.setBindGroup(0, c.bg);
      for (let k = 0; k < reps; k++) pass.dispatchWorkgroups(c.wx, tuneB, wz);
      pass.end();
      if (ts) {
        enc.resolveQuerySet(qs, 0, 2, qb, 0);
        enc.copyBufferToBuffer(qb, 0, qr, 0, 16);
      }
      const t0 = performance.now();
      device.queue.submit([enc.finish()]);
      if (!ts) {
        await device.queue.onSubmittedWorkDone();
        return performance.now() - t0;
      }
      await qr.mapAsync(GPUMapMode.READ);
      let t;
      try {
        t = new BigUint64Array(qr.getMappedRange().slice(0));
      } finally {
        qr.unmap();
      }
      return t[1] > t[0] ? Number(t[1] - t[0]) : Infinity;
    };
    try {
      for (const res of sizes) {
        if (dead()) return;
        const list = gTune.filter((e) => e.res === res),
          { o, binds, n } = list[0],
          P = res * res,
          tuneB = B > 1 ? Math.min(B, Math.max(4, Math.floor((16 << 20) / (n * gB)))) : 1;
        const out = device.createBuffer({ size: n * tuneB * gB, usage: GPUBufferUsage.STORAGE });
        try {
          const runs = await Promise.all(
            gconvCands(res, gh).map(async (g) => {
              const p = await pipe(th(gconvVCode(g, gh), gh));
              if (dead()) return null;
              return { p, src: binds[0], bg: bind(p, { ...binds, 2: out }), wx: P / (g.TW * g.TH) };
            }),
          );
          if (dead() || runs.some((r) => !r)) return;
          const reps = Math.max(2, Math.round((ts ? 8192 : 16384) / (P * tuneB))),
            best = runs.map(() => Infinity); // a few ms per measurement
          for (let r = 0; r < 3 && !dead(); r++)
            for (const [i, c] of runs.entries())
              if (!dead()) best[i] = Math.min(best[i], await time(c, binds, out, o.wz, tuneB, reps));
          if (dead()) return;
          const minT = Math.min(...best);
          if (!Number.isFinite(minT)) continue;
          const k = best.indexOf(minT);
          for (const e of list) {
            e.o.p = runs[k].p;
            e.o.bg = bind(runs[k].p, e.binds);
            e.o.wx = runs[k].wx;
          }
          gSaved[res] = k;
        } finally {
          out.destroy();
        }
      }
      if (Object.keys(gSaved).length) gconvSave(gKey, gSaved);
    } finally {
      if (ts) {
        qs.destroy();
        qb.destroy();
        qr.destroy();
      }
    }
  }

  function encode(
    enc,
    upTo,
    querySet,
    from = 0,
    timestampWrites,
    batch = 1,
    midStart = ops.length,
    fullStart = ops.length,
    extraOp = null,
  ) {
    const cap = Math.min(upTo > fullStart ? BF : upTo > midStart ? BM : B, extraOp?.maxBatch ?? B);
    if (batch < 1 || batch > cap) throw new Error(`batch size ${batch} exceeds limit ${cap}`);
    const dispatch = (pass, o) => {
      pass.setPipeline(o.p);
      pass.setBindGroup(0, o.makeBg ? o.makeBg(batch) : o.bg);
      pass.dispatchWorkgroups(
        o.ba === 'x' ? o.wx * batch : o.wx,
        o.pBatch ? Math.ceil((batch * o.pBatch) / 64) : o.ba === 'y' ? o.wy * batch : o.wy,
        o.ba === 'z' ? o.wz * batch : o.wz,
      );
    };
    // timestampWrites: the one pass's own stamps (lab.js: a fence)
    if (!querySet) {
      const pass = enc.beginComputePass(timestampWrites ? { timestampWrites } : undefined);
      for (let i = from; i < upTo; i++) dispatch(pass, ops[i]);
      if (extraOp) dispatch(pass, extraOp);
      pass.end();
    } else {
      // one pass per op, timestamped, for profiling
      for (let i = from, k = 0; i < upTo; i++, k++) {
        const pass = enc.beginComputePass({
          timestampWrites: {
            querySet,
            beginningOfPassWriteIndex: 2 * k,
            endOfPassWriteIndex: 2 * k + 1,
          },
        });
        dispatch(pass, ops[i]);
        pass.end();
      }
    }
  }
  // Shared tail for both model types (function declarations are hoisted, so the FFHQ early return can use it).
  function finish({
    nG,
    midStart = ops.length,
    fullStart = ops.length,
    setInputs,
    setInputsBatch,
    stages = {},
  }) {
    // Atomically promotes activation scratch capacity in place (without re-uploading weights or recompiling shaders)
    // when a high-end GPU proves it has not yet saturated at the current batch cap. Rolls back cleanly on OOM.
    async function growBatch(newB, newBM = newB, newBF = newBM) {
      if (rgb || part || aborted || !owned.length) return false;
      const nB = Math.max(B, Math.min(256, Math.floor(newB) || B)),
        nBM = Math.max(BM, Math.min(nB, Math.floor(newBM) || BM)),
        nBF = Math.max(BF, Math.min(nBM, Math.floor(newBF) || BF));
      if (nB === B && nBM === BM && nBF === BF) return true;
      const nsp = scratchPlan(man, nB, nBM, nBF, { half, gHalf });
      const fresh = [];
      const mk = (n, bytes = 4) => {
        const b = device.createBuffer({ size: Math.max(16, Math.ceil((n * bytes) / 16) * 16), usage: USE });
        fresh.push(b);
        return b;
      };
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      let nS, nImg, nInp, nLat, nLat16, nSt;
      try {
        nS = nsp.slots.map((bytes) => mk(bytes, 1));
        nImg = mk(nsp.imgBytes, 1);
        nInp = mk(nB * inDim);
        nLat = mk(nB * 1024 * 32);
        nLat16 = gh ? mk(nB * 1024 * 32, 2) : null;
        nSt = mk(nB * 8);
      } catch {
        device.popErrorScope();
        device.popErrorScope();
        for (const b of fresh) b.destroy();
        return false;
      }
      const [vErr, oomErr] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
      if (vErr || oomErr || aborted || !owned.length) {
        for (const b of fresh) b.destroy();
        return false;
      }
      const swap = new Map([
        [S[0], nS[0]],
        [S[1], nS[1]],
        [S[2], nS[2]],
        [sharedImg, nImg],
        [inp, nInp],
        [lat, nLat],
        [st, nSt],
        ...(lat16 ? [[lat16, nLat16]] : []),
      ]);
      B = nB;
      BM = nBM;
      BF = nBF;
      S[0] = nS[0];
      S[1] = nS[1];
      S[2] = nS[2];
      sharedImg = nImg;
      inp = nInp;
      lat = nLat;
      lat16 = nLat16;
      st = nSt;
      inBuf = new Float32Array(B * inDim);
      for (let bi = 0; bi < B; bi++) inBuf[bi * inDim + inDim - 1] = 1;
      for (const [u, P] of vecUnis) device.queue.writeBuffer(u, 0, new Uint32Array([P * B]));
      const rebind = (o) => {
        if (!o || !o.binds || !o.p) return;
        let hit = false;
        for (const k in o.binds) {
          const nb = swap.get(o.binds[k]);
          if (nb) {
            o.binds[k] = nb;
            hit = true;
          }
        }
        if (!hit) return;
        if (o.makeBg) {
          o.bgs.length = 0;
          o.bg = o.makeBg(1);
        } else {
          o.bg = bind(o.p, o.binds);
        }
      };
      for (const o of ops) rebind(o);
      if (expandOp) rebind(expandOp);
      for (const [r, sg] of Object.entries(stages)) {
        sg.img = sharedImg;
        sg.op.maxBatch = +r >= 256 ? BF : +r >= 128 ? BM : B;
        rebind(sg.op);
      }
      for (let i = owned.length - 1; i >= 0; i--) if (swap.has(owned[i])) owned.splice(i, 1);
      owned.push(...fresh);
      for (const old of swap.keys()) old.destroy();
      return true;
    }
    const drawCode = `
  @group(0) @binding(0) var<storage, read> I: array<f32>;
  @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  }
  @fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let k = (u32(pos.y) * 256u + u32(pos.x)) * 3u;
    return vec4f(I[k], I[k + 1u], I[k + 2u], 1.0);
  }`;
    return {
      ops,
      nG,
      get lat() {
        return lat;
      },
      get lat16() {
        return lat16;
      },
      get img() {
        return sharedImg;
      },
      get maxBatch() {
        return B;
      },
      get maxMidBatch() {
        return BM;
      },
      get maxFullBatch() {
        return BF;
      },
      growBatch,
      setInputs,
      setInputsBatch,
      // Expand B FP16 latents copied into lat16 into FP32 lat (when gHalf is on).
      expandLatent(enc, batch = 1) {
        if (!expandOp) return;
        if (batch < 1 || batch > B) throw new Error(`batch size ${batch} exceeds maxBatch ${B}`);
        const pass = enc.beginComputePass();
        pass.setPipeline(expandOp.p);
        pass.setBindGroup(0, expandOp.bg);
        pass.dispatchWorkgroups(expandOp.wx, batch, 1);
        pass.end();
      },
      // A decode to a stage (32, 64 or 128 px, when its head was given): ops [nG, end) and then head(enc, batch), which
      // writes that stage's FP32 RGB image to img. op is also exposed so encodeOps can fuse it into the final pass.
      stage: (r) =>
        stages[r]
          ? {
              end: stages[r].end,
              img: stages[r].img,
              op: stages[r].op,
              head: (enc, batch = 1, timestampWrites) =>
                encode(enc, 0, null, 0, timestampWrites, batch, midStart, fullStart, stages[r].op),
            }
          : null,
      // Grouped-conv tiling per map size, e.g. '8²:8x8/4px 16²:8x8/8px 32²:16x4/16px', and a promise that resolves once
      // the background timing has picked them (at once when they came from localStorage): gconvTune
      get tiling() {
        return Object.entries(gSaved)
          .map(([r, k]) => {
            const g = gconvCands(+r, gh)[k];
            return g ? `${r}²:${g.TW}x${g.TH}/${g.PX}px` : '';
          })
          .join(' ');
      },
      tuned: gconvTune().catch((e) => console.warn('grouped-conv tuning stopped:', e.message)),
      // Draw the image buffer straight into a 256x256 WebGPU canvas: returns draw(encoder).
      attach(canvas) {
        const ctx = canvas.getContext('webgpu'),
          format = navigator.gpu.getPreferredCanvasFormat();
        // Configure once per canvas: reconfiguring clears it, which would flash black when switching models.
        if (canvas.__r3device !== device) {
          ctx.configure({ device, format, alphaMode: 'opaque' });
          canvas.__r3device = device;
        }
        const m = device.createShaderModule({ code: drawCode });
        const rp = device.createRenderPipeline({
          layout: 'auto',
          vertex: { module: m, entryPoint: 'vs' },
          fragment: { module: m, entryPoint: 'fs', targets: [{ format }] },
        });
        const bg = device.createBindGroup({
          layout: rp.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: sharedImg } }],
        });
        return (enc) => {
          const pass = enc.beginRenderPass({
            colorAttachments: [
              {
                view: ctx.getCurrentTexture().createView(),
                loadOp: 'clear',
                storeOp: 'store',
                clearValue: [0, 0, 0, 1],
              },
            ],
          });
          pass.setPipeline(rp);
          pass.setBindGroup(0, bg);
          pass.draw(3);
          pass.end();
        };
      },
      // ops [from, upTo): run(nG) is the generator alone; run(ops.length, null, nG) decodes whatever is in lat.
      run(upTo = ops.length, querySet = null, from = 0, batch = 1) {
        const enc = device.createCommandEncoder();
        encode(enc, upTo, querySet, from, undefined, batch, midStart, fullStart);
        return enc;
      },
      encodeOps(enc, from, upTo, timestampWrites, batch = 1, extraOp = null) {
        encode(enc, upTo, null, from, timestampWrites, batch, midStart, fullStart, extraOp);
      }, // ops [from, upTo) (+ optional stage head) into an existing encoder, as one pass
      destroy() {
        for (const b of owned) b.destroy();
        owned.length = 0;
      },
      async read(b, n) {
        const s = device.createBuffer({
          size: n * 4,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        try {
          const enc = device.createCommandEncoder();
          enc.copyBufferToBuffer(b, 0, s, 0, n * 4);
          device.queue.submit([enc.finish()]);
          await s.mapAsync(GPUMapMode.READ);
          try {
            return new Float32Array(s.getMappedRange().slice(0));
          } finally {
            s.unmap();
          }
        } finally {
          s.destroy();
        }
      },
    };
  }
  } catch (e) {
    cleanup();
    throw e;
  }
}
