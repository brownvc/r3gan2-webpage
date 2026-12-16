// The map's hardware card, top left above the readout (map.html: #gpucard): the GPU's name, this page's GPU work
// with its chart, images a second. Nothing is touched at import; the card's elements are found through $ when it is
// made, so the arithmetic runs under Node with stand-ins (tests/gpucard_test.mjs).
// Exports: createGpuCard({ G, $, counters, convOnly }) -> card
//   G: the lab (stamps, gpuMsTotal, sched, the device's name and kind, caps, options); $: element by id;
//   counters(): the shown view's counters (map.html); convOnly(): no decoder but Conv is on (for the precision tag)
//   card.tick()               every frame: without GPU timestamps, one sample of the estimate from the work queued
//   card.update(now, C, kM)   every readout tick (240 ms): the rates from the counters C, the text, the chart;
//                             kM: the readout's short numbers (map.html: hud)
//   card.reset(C)             another view's counters: the peak forgotten, the rates measured from C on
//   card.util, card.speed     read only: the share shown (0..1) and images a second, smoothed
// It says only what is measured here, and what each number is:
//  - the percentage and the chart: the GPU time this page's tile work took (the lab's timestamps: G.gpuMsTotal)
//    as a share of the time passed. This page's work, not the device's utilization, which no page can read.
//    Without GPU timestamps (Safari, Firefox, nots=1) there is nothing to measure: the number is then a guess
//    from the work queued, and is always shown as "Estimated", in the card and on the chart;
//  - img/s: images decoded (TAEF2 or FLUX.2), counted as they finish; latents alone are named latents;
//  - the kind of device (dedicated, integrated, ...) is guessed from its name (lab.js), and says so.
const GPU_HIST_N = 64;
export function createGpuCard({ G, $, counters, convOnly }) {
  const gpuCard = {
    hist: new Float32Array(GPU_HIST_N),
    bhist: new Float32Array(GPU_HIST_N), // debug: the GPU queue's budget (ms, sched.js) at each tick
    util: 0,
    speed: 0,
    peak: 0,
    lastT: 0,
    lastGpuMs: G.gpuMsTotal,
    lastMade: 0,
    lastGen: 0,
    idleTicks: 0,
    busyLoad: 0,
    totalTicks: 0,
    shown: false,
    cv: $('gpuchart'),
    ctx: $('gpuchart').getContext('2d'),
    imgAt: 0, // when an image was last decoded
    lat: 0, // latents a second, smoothed (shown while no image is decoded)
    chartLabel: `This page’s GPU work${G.stamps ? '' : ' (estimated)'}`,
  };
  // a click opens or closes the card without focusing its head line (Chrome would ring it); Tab still focuses it
  $('gpucard').querySelector('summary').onmousedown = (e) => e.preventDefault();
  const imagesOf = (C) => C.made + (C.refinedN || 0); // decoded: by the tiles' decoder, or refined by FLUX.2
  function drawGpuChart() {
    const c = gpuCard.cv,
      g2 = gpuCard.ctx;
    if (!c || !g2 || document.hidden || !$('gpucard').open) return; // closed: nothing to draw
    const k = devicePixelRatio || 1,
      cw = Math.max(1, c.clientWidth || 248),
      ch = Math.max(1, c.clientHeight || 44),
      pw = Math.round(cw * k),
      ph = Math.round(ch * k);
    if (c.width !== pw || c.height !== ph) {
      c.width = pw;
      c.height = ph;
    }
    g2.clearRect(0, 0, pw, ph);
    const padT = Math.round(11 * k),
      padB = Math.round(2 * k),
      plotH = Math.max(1, ph - padT - padB);
    // Subtle 50% horizontal guide line
    const midY = Math.round(padT + plotH * 0.5) + 0.5;
    g2.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    g2.lineWidth = Math.max(1, k * 0.75);
    g2.beginPath();
    g2.moveTo(0, midY);
    g2.lineTo(pw, midY);
    g2.stroke();
    const hist = gpuCard.hist,
      n = hist.length,
      dx = pw / (n - 1),
      baseY = ph - padB;
    const yOf = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;
    // Lighter red gradient fill under the utilization line
    const grad = g2.createLinearGradient(0, padT, 0, baseY);
    grad.addColorStop(0, 'rgba(239, 68, 68, 0.44)');
    grad.addColorStop(1, 'rgba(239, 68, 68, 0.06)');
    g2.beginPath();
    g2.moveTo(0, baseY);
    for (let i = 0; i < n; i++) g2.lineTo(i * dx, yOf(hist[i]));
    g2.lineTo(pw, baseY);
    g2.closePath();
    g2.fillStyle = grad;
    g2.fill();
    // Vibrant red utilization line
    g2.beginPath();
    for (let i = 0; i < n; i++) {
      const x = i * dx,
        y = yOf(hist[i]);
      if (i === 0) g2.moveTo(x, y);
      else g2.lineTo(x, y);
    }
    g2.strokeStyle = '#ef4444';
    g2.lineWidth = 1.75 * k;
    g2.lineJoin = 'round';
    g2.lineCap = 'round';
    g2.stroke();
    // Subtle live point dot at right edge
    const lastV = hist[n - 1];
    if (lastV > 0.01) {
      g2.beginPath();
      g2.arc(pw - 1.5 * k, yOf(lastV), 2.2 * k, 0, Math.PI * 2);
      g2.fillStyle = '#ff6b6b';
      g2.fill();
    }
    // debug: the queue's budget, a thin blue line on its own scale (top: 64 ms), and its value in the header
    const BUD_TOP = 64,
      bh = gpuCard.bhist;
    g2.beginPath();
    for (let i = 0; i < n; i++) {
      const y = yOf(bh[i] / BUD_TOP);
      if (i === 0) g2.moveTo(i * dx, y);
      else g2.lineTo(i * dx, y);
    }
    g2.strokeStyle = 'rgba(96, 165, 250, 0.9)';
    g2.lineWidth = 1 * k;
    g2.stroke();
    // Crisp specific label & axis scale markers inside the chart header band
    const fs = Math.round(9.5 * k);
    g2.font = `500 ${fs}px system-ui, -apple-system, sans-serif`;
    g2.textBaseline = 'top';
    g2.textAlign = 'left';
    g2.fillStyle = 'rgba(255, 255, 255, 0.56)';
    g2.fillText(gpuCard.chartLabel, Math.round(5 * k), Math.round(2 * k));
    g2.textAlign = 'right';
    g2.fillStyle = 'rgba(255, 255, 255, 0.36)';
    g2.fillText('100%', pw - Math.round(4 * k), Math.round(2 * k));
    g2.fillStyle = 'rgba(96, 165, 250, 0.9)';
    // the most GPU work the queue keeps submitted and not yet done (sched.js budget), and who set it
    const dm = G.sched.fixedBudget,
      how = dm === 'auto' ? 'auto' : 'fixed, B';
    g2.textAlign = 'left';
    g2.textBaseline = 'bottom';
    g2.fillText(
      `Queued GPU work ≤ ${bh[n - 1].toFixed(1)} ms (${how})`,
      Math.round(5 * k),
      ph - Math.round(2 * k),
    );
    g2.textBaseline = 'top';
    g2.textAlign = 'right';
    if (ch >= 38) {
      g2.textBaseline = 'middle';
      g2.fillStyle = 'rgba(255, 255, 255, 0.24)';
      g2.fillText('50%', pw - Math.round(4 * k), midY);
    }
  }
  function updateGpuCard(now, C, kM) {
    if (!gpuCard.shown) {
      gpuCard.shown = true;
      $('gpucard').hidden = false;
      $('gpudev').textContent = G.gpuDevice || G.gpuName || 'WebGPU Processor';
      gpuCard.lastT = gpuCard.imgAt = now;
      gpuCard.lastGpuMs = G.gpuMsTotal;
      gpuCard.lastMade = imagesOf(C);
      gpuCard.lastGen = C.gen;
      drawGpuChart();
      return;
    }
    const dtMs = Math.max(80, now - gpuCard.lastT),
      dtS = dtMs / 1000,
      busyNow = C.inflight > 0 || C.inflightP > 0 || G.sched.stats.queued > 0; // work in flight or queued, in either view
    let rawUtil = 0;
    if (G.stamps) {
      const dGpu = Math.max(0, G.gpuMsTotal - gpuCard.lastGpuMs);
      rawUtil = Math.max(0, Math.min(1, dGpu / dtMs));
    } else if (gpuCard.totalTicks > 0) {
      rawUtil = Math.max(0, Math.min(1, gpuCard.busyLoad / gpuCard.totalTicks));
    }
    gpuCard.busyLoad = 0;
    gpuCard.totalTicks = 0;
    if (rawUtil === 0 && !busyNow) {
      gpuCard.idleTicks++;
      gpuCard.util = gpuCard.idleTicks >= 2 || gpuCard.util < 0.03 ? 0 : gpuCard.util * 0.45;
    } else {
      gpuCard.idleTicks = 0;
      gpuCard.util = gpuCard.util * 0.42 + rawUtil * 0.58;
    }
    // Images a second: only images decoded in this window count. Busy with none finished (a slow decoder, or
    // latents alone being made): no faster than one image since the last, so the number falls instead of standing.
    const dMade = Math.max(0, imagesOf(C) - gpuCard.lastMade),
      dGen = Math.max(0, C.gen - gpuCard.lastGen),
      instSpd = dMade / dtS;
    if (instSpd > 0) {
      gpuCard.speed = gpuCard.speed > 0 ? gpuCard.speed * 0.45 + instSpd * 0.55 : instSpd;
      if (gpuCard.speed > gpuCard.peak) gpuCard.peak = gpuCard.speed;
      gpuCard.imgAt = now;
    } else if (!busyNow) {
      gpuCard.speed = gpuCard.idleTicks >= 2 || gpuCard.speed < 1 ? 0 : gpuCard.speed * 0.4;
    } else gpuCard.speed = Math.min(gpuCard.speed, 1000 / Math.max(1, now - gpuCard.imgAt));
    gpuCard.lat =
      dGen > 0 ? (gpuCard.lat > 0 ? gpuCard.lat * 0.45 + (dGen / dtS) * 0.55 : dGen / dtS) : 0;
    gpuCard.lastT = now;
    gpuCard.lastGpuMs = G.gpuMsTotal;
    gpuCard.lastMade = imagesOf(C);
    gpuCard.lastGen = C.gen;
    gpuCard.hist.copyWithin(0, 1);
    gpuCard.hist[GPU_HIST_N - 1] = gpuCard.util;
    gpuCard.bhist.copyWithin(0, 1);
    gpuCard.bhist[GPU_HIST_N - 1] = G.sched.budget;
    // the device's kind: software is the browser's own word (caps.js); any other is guessed from the GPU's name
    const pct = Math.round(gpuCard.util * 100),
      pctTxt = G.stamps ? `${pct}%` : `Estimated ${pct}%`,
      kind = G.gpuInfo && G.gpuInfo.kind,
      kindTxt = G.caps.software
        ? 'Software (CPU)'
        : kind && kind !== 'Processor'
          ? `${kind} (guess)`
          : '',
      rate = (v) => (v < 10 ? v.toFixed(1) : kM(Math.round(v), 1e3)),
      o = G.options,
      gH = G.hasF16 && o.gHalf,
      dH = G.hasF16 && o.half,
      precTag = convOnly()
        ? gH
          ? 'FP16'
          : 'FP32'
        : gH === dH
          ? gH
            ? 'FP16'
            : 'FP32'
          : 'FP16/32';
    const spdTxt =
      gpuCard.speed >= 0.05
        ? `${rate(gpuCard.speed)} img/s`
        : gpuCard.lat > 0
          ? `${rate(gpuCard.lat)} latents/s`
          : 'Idle';
    const utilEl = $('gpuutil');
    utilEl.textContent = pctTxt;
    utilEl.classList.toggle('idle', pct === 0);
    $('gpuspd').textContent = (kindTxt ? `${kindTxt} · ` : '') + spdTxt;
    $('gpuprec').textContent = precTag;
    const peakTxt = gpuCard.peak >= 0.05 ? ` · Peak: ${rate(gpuCard.peak)} img/s` : '';
    $('gpucard').title =
      `${G.gpuDevice || G.gpuName}${kindTxt ? ` (${kindTxt})` : ''}, WebGPU ${precTag} · ${gpuCard.chartLabel}: ${pctTxt} · ${spdTxt}${peakTxt}. ` +
      (G.stamps
        ? 'The percentage is the GPU time this page’s tiles took, by the GPU’s own timestamps, as a share of the time passed: not the whole device’s utilization.'
        : 'This browser gives no GPU timestamps, so the percentage is estimated from the work queued, not measured.') +
      ' img/s counts images decoded.';
    drawGpuChart();
  }
  // Without GPU timestamps, the estimate: each frame adds how full the GPU queue is (the work submitted and not yet
  // done over its budget, at least a quarter while anything is queued), or a quarter for work in flight with nothing
  // queued; update() turns the frames since its last call into a share.
  function tick() {
    if (G.stamps) return;
    gpuCard.totalTicks++;
    const ss = G.sched.stats;
    if (ss.queued > 0) {
      gpuCard.busyLoad += Math.max(0.25, Math.min(1, G.sched.ahead / Math.max(2, G.sched.budget)));
    } else {
      const C = counters();
      if (C.inflight > 0 || C.inflightP > 0) gpuCard.busyLoad += 0.25;
    }
  }
  function reset(C) {
    gpuCard.peak = 0;
    gpuCard.lastGpuMs = G.gpuMsTotal;
    gpuCard.lastMade = imagesOf(C);
    gpuCard.lastGen = C.gen;
  }
  return {
    tick,
    update: updateGpuCard,
    reset,
    get util() {
      return gpuCard.util;
    },
    get speed() {
      return gpuCard.speed;
    },
  };
}
