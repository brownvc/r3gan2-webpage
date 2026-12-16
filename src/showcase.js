// The map's idle showcase (map.html: the #showcase button and the V key): an autopilot camera that flies the view
// around the map to show live generation, with the #showcasepill badge while it runs. Any pointer move of 5 px, a
// press, the wheel, a key or a hidden tab stops it. On the flat maps it writes view.x, view.y and view.s; on the
// globe it calls the globe view's showcaseStep and showcaseStop. Nothing is touched at import.
// The phases (showcase.phase), as stepped here:
//   transit  a flight of 6.5 to 9.5 s (to 9 s on the globe) to a new place: zoom out to the wide cruise size, hold
//            it while gliding, then zoom in to the close-up size as the speed falls to zero; one of four path
//            shapes, never the last one's
//   inspect  the close-up: 4.8 s drifting slowly over the samples, or with the noise globe on, 5.8 s standing still
//            while the noise globe turns; then the next transit
//   cruise   only the value of phase before the first start: no code steps it (the wide cruise is transit's middle)
// Exports: createShowcase({ ... }) -> showcase; transitSpeed, transitZoom (pure, tests/showcase_test.mjs)
//   $: element by id; view: the flat view { x, y, s } (tiles, CSS px per tile), written here
//   S100, MAX_S: CSS px per tile at 100% zoom, and the largest
//   globeOn(), gv(), noiseGlobe(): the globe layout is shown; the globe view and the noise globe (either may be null)
//   dpr(), minS(), cssW(), cssH(): the device pixel ratio, the smallest flat zoom, the canvas's CSS size
//   tileIn(i, j), classMix(i, j): the tile is in the world; its classes' weights (for the noise spin's classes)
//   squareSide(): the side in tiles of the 2D Hilbert square, or null on the other layouts
//   canStart(): no model switch is running and the view exists; frozen(): a switch, a pause or P holds it
//   clearModes(): leave the path tool and P; halt(): drop the view's fling and zoom goal; wake(): ask for a frame
//   showcase.start(), .stop()   on and off (each does nothing if already there)
//   showcase.step(now, dt)      every frame while on: dt in seconds
//   showcase.listen()           once: the button's click and the page's stop listeners (pointer, wheel, hidden tab)
//   showcase.on, .moving, .phase, .pattern, .phaseT, .phaseDur, .spinNoise   read only outside this module
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const sm = (t) => t * t * (3 - 2 * t); // smoothstep on 0..1

// ---- the two zoom levels (CSS px per tile) ----
const CRUISE_DEVICE_PX = 14; // the wide cruise size aims at this many device pixels per tile
const CRUISE_OVER_MIN = 1.08; // ... but stays this factor above the smallest zoom
const CRUISE_MIN_PX = 10; // ... and at least this many CSS px per tile
const CRUISE_MAX_ZOOM = 0.22; // ... and at most this share of 100% zoom
const CRUISE_MAX_PX = 17; // ... and at most this many CSS px per tile
const CLOSE_ZOOM = 1.75; // the close-up size as a multiple of 100% zoom
const CLOSE_MIN_PX = 130; // ... at least this many CSS px per tile
const CLOSE_MAX_OF_MAX = 0.78; // ... at most this share of the largest zoom
const CLOSE_MAX_PX = 210; // ... and at most this many CSS px per tile
const GLOBE_CRUISE_ZOOM = 0.16; // the globe's wide cruise cell size, as a multiple of 100% zoom
const GLOBE_CLOSE_ZOOM = 1.65; // the globe's close-up cell size, as a multiple of 100% zoom
const GLOBE_START_MIN_ZOOM = 0.14; // a globe transit's starting cell size is taken as at least this multiple of 100%

// ---- transit: the speed along the path, 0..1 over the phase's share q (transitSpeed) ----
const LAUNCH_END = 0.22; // the launch out of the close-up ends at this share of the transit
const LAUNCH_POW = 2.6; // tuned: the launch's ease-out exponent (larger = a sharper start)
const GLIDE_LEN = 0.3; // the glide's share of the transit (from LAUNCH_END to DECEL_START)
const DECEL_START = 0.52; // from this share on the speed falls to zero
const GLIDE_BASE = 0.92; // the glide's speed, about which it sways
const GLIDE_SWAY = 0.14; // the sway's size
const GLIDE_SWAY_TURNS = 1.35; // the sway runs through this many half sine waves over the glide
const DECEL_POW = 1.9; // tuned: the exponent on the quarter cosine of the slow-down
const SWAY_PHASE_MIN = 0.4; // each transit's sway starts at a random phase from this (radians) ...
const SWAY_PHASE_SPAN = 1.2; // ... over this range

// ---- transit: the zoom over the phase's share q (transitZoom) ----
const ZOOM_OUT_END = 0.25; // the pull-out to the cruise size ends at this share of the transit
const ZOOM_IN_START = 0.6; // the zoom into the close-up starts at this share (the view counts as moving from here)

// ---- transit: timing and the distance table ----
const ARC_N = 64; // steps in the table that turns the phase's share into distance along the path
const MIN_TILE_PX = 12; // the tile size used for the speed in tiles is never below this (CSS px)
const TRANSIT_MIN_S = 6.5; // a transit lasts at least this long (s)
const TRANSIT_MAX_S = 9.5; // ... and on the flat maps at most this long
const GLOBE_TRANSIT_SPAN_S = 2.5; // on the globe: TRANSIT_MIN_S plus a random part of this
const PEAK_PX_MIN = 340; // tuned: each transit's nominal peak screen speed, CSS px/s: from this ...
const PEAK_PX_SPAN = 100; // ... over this range (it only sets the flat transit's length in time)
const MEAN_OF_PEAK = 0.58; // tuned: the mean speed taken as this share of the peak, for the transit's length in time
const MIN_TILE_SPEED = 8; // the mean speed used for that length is never below this (tiles/s)

// ---- transit: where the flat maps fly to (tiles) ----
const SQUARE_PAD = 44; // 2D Hilbert: targets keep this far from the square's edge (tiles) ...
const SQUARE_PAD_SHARE = 0.1; // ... or this share of its side, if smaller
const TARGET_TRIES = 18; // 2D Hilbert: random candidates tried for the next target
const TARGET_NEAR = 65; // ... kept only if at least this far from here
const TARGET_FAR = 145; // ... and at most this far
const RECENT_N = 3; // the last places remembered, so the next target is away from them
const RECENT_CAP = 140; // a candidate's score: its distance to the nearest remembered place, up to this ...
const SCORE_JITTER = 40; // ... plus a random part of this
const HOP_MIN = 85; // a target by heading alone (2D Endless, or no candidate kept) is this far ...
const HOP_SPAN_SQUARE = 40; // ... plus a random part of this in the square
const HOP_SPAN_ENDLESS = 55; // ... or of this on the endless plane
const TURN_MIN = 0.7; // 2D Endless: after the first close-up the heading turns by at least this (radians) ...
const TURN_SPAN = 2.1; // ... plus a random part of this, to either side
const CONTROL_PAD = 24; // 2D Hilbert: the path's control points keep this far from the edge (tiles) ...
const CONTROL_PAD_SHARE = 0.05; // ... or this share of the side, if smaller

// ---- transit: the four path shapes (a cubic Bezier: control points at shares f1, f2 of the chord, pushed
// sideways by a share of its length) ----
const CTRL_F1 = 0.33; // straight and sCurve: the control points' places along the chord
const CTRL_F2 = 0.67;
const STRAIGHT_BOW = 0.04; // straight: a slight S, this share of the chord to each side
const SCURVE_BOW = 0.28; // sCurve: the control points go to opposite sides by this share ...
const SCURVE_BOW_SPAN = 0.12; // ... plus a random part of this
const ARC_F1 = 0.3; // wideArc: the control points' places along the chord
const ARC_F2 = 0.7;
const ARC_BOW = 0.26; // wideArc: both control points go to one side by this share ...
const ARC_BOW_SPAN = 0.14; // ... plus a random part of this
const SWOOP_F1 = 0.44; // swoop (straight at first, then a late bank into the close-up): the control points' places
const SWOOP_F2 = 0.82;
const SWOOP_BOW1 = 0.05; // swoop: the first control point, slightly to the other side
const SWOOP_BOW2 = 0.3; // swoop: the second control point's push ...
const SWOOP_BOW2_SPAN = 0.12; // ... plus a random part of this

// ---- transit on the globe (it turns by a heading, with no path) ----
const GLOBE_TURN_RATE = 0.27; // at full speed, radians/s: split by the heading between globeview.js turn()'s two angles
const GLOBE_SCURVE_SWING = 0.7; // sCurve: the heading swings by this (radians) to each side over the transit
const GLOBE_ARC_TURN = 1.15; // wideArc: the heading turns steadily by this (radians) over the transit
const GLOBE_SWOOP_TURN = 1.3; // swoop: the heading turns by this (radians) ...
const GLOBE_SWOOP_START = 0.45; // ... from this share of the transit on

// ---- what counts as moving (the page then keeps less GPU work in flight) ----
const MOVING_SPEED = 0.03; // a transit moves while its speed (0..1) is above this
const MOVING_ZOOM_PX = 1; // ... or while it started more than this far from the cruise size (CSS px per tile)
const GLOBE_MOVING_ZOOM_PX = 2; // ... the same on the globe
const MOVING_BELL = 0.05; // a close-up's drift moves while its bell (0..1) is above this

// ---- inspect ----
const INSPECT_S = 4.8; // the close-up lasts this long (s) when it drifts
const INSPECT_SPIN_S = 5.8; // ... and this long when the noise globe turns
const ACT_START_S = 0.9; // the drift or the turn starts this long into the close-up (s)
const SPIN_END_S = 4.5; // the noise globe's turn ends at this time (s)
const DRIFT_END_S = 4.2; // the drift is on until this time (s)
const DRIFT_BELL_S = 3.3; // the drift's speed is a half sine wave of this length (s), from ACT_START_S
const SPIN_RATE = 1.65; // the noise globe's turn at the bell's peak: spinBy's first angle (radians/s)
const SPIN_NOD = 0.5; // ... and spinBy's second angle: one cosine wave over the turn, under the bell (radians/s)
const DRIFT_TILES = 1.45; // flat maps: the drift's speed at the bell's peak (tiles/s)
const DRIFT_WANDER = 0.22; // flat maps: the drift's heading wanders by up to this (radians/s)
const WANDER_RATE = 0.7; // the wander's angular frequency, the globe's side drift too (radians/s)
const GLOBE_DRIFT = 0.042; // the globe's drift at the bell's peak, radians/s: turn()'s first angle (the vertical axis)
const GLOBE_DRIFT_SIDE = 0.45; // ... and turn()'s second angle wanders by up to this share of it
// the noise spin's classes: those with a weight of at least SPIN_CLASS_MIN at any point of a grid of
// (2 * SPIN_GRID_X + 1) by (2 * SPIN_GRID_Y + 1) points over the view
const SPIN_GRID_X = 2;
const SPIN_GRID_Y = 1;
const SPIN_GRID_DIV_X = 2.2; // the grid's outermost column is at SPIN_GRID_X / this of the half width
const SPIN_GRID_DIV_Y = 1.2; // the grid's outermost row is at SPIN_GRID_Y / this of the half height
const SPIN_CLASS_MIN = 0.15;

// ---- starting and stopping ----
const GRACE_MS = 450; // pointer moves this soon after the start do not stop it (tuned)
const STOP_MOVE_PX = 5; // a pointer move of this many CSS px stops it

// Speed along the path over a transit's share q, 0..1: a fast launch out of the close-up, a gliding sway (freq: its
// phase), then a long slow-down to 0 as the view zooms in.
export const transitSpeed = (q, freq) => {
  if (q < LAUNCH_END) return 1 - (1 - q / LAUNCH_END) ** LAUNCH_POW;
  if (q < DECEL_START) {
    const t = (q - LAUNCH_END) / GLIDE_LEN;
    return GLIDE_BASE + GLIDE_SWAY * Math.sin(t * Math.PI * GLIDE_SWAY_TURNS + freq);
  }
  const t = (q - DECEL_START) / (1 - DECEL_START);
  return Math.cos((t * Math.PI) / 2) ** DECEL_POW;
};
// Tile size over a transit's share q: out from s0 to the wide cruise size, held there, then slowly into the close-up
// (both changes smoothstepped in the logarithm).
export const transitZoom = (q, s0, sCruise, sClose) => {
  if (q < ZOOM_OUT_END)
    return Math.exp(
      Math.log(s0) + (Math.log(sCruise) - Math.log(s0)) * sm(clamp(q / ZOOM_OUT_END, 0, 1)),
    );
  if (q < ZOOM_IN_START) return sCruise;
  return Math.exp(
    Math.log(sCruise) +
      (Math.log(sClose) - Math.log(sCruise)) *
        sm(clamp((q - ZOOM_IN_START) / (1 - ZOOM_IN_START), 0, 1)),
  );
};

export function createShowcase({
  $,
  view,
  S100,
  MAX_S,
  globeOn,
  gv,
  noiseGlobe,
  dpr,
  minS,
  cssW,
  cssH,
  tileIn,
  classMix,
  squareSide,
  canStart,
  frozen,
  clearModes,
  halt,
  wake,
}) {
  const sc = {
    on: false,
    phase: 'cruise',
    phaseT: 0, // seconds into the phase
    phaseDur: 6, // the phase's length (s)
    ang: 0.45, // the heading (radians)
    tTotal: 0, // seconds since the start
    startS: 0, // view.s when the phase began
    graceUntil: 0,
    anchor: null, // the pointer's place: at the start if known, then at each move within GRACE_MS (if still unknown, at
    // the first move after); a move STOP_MOVE_PX from it stops the showcase
    moving: false,
    spinNoise: false, // this close-up turns the noise globe
    spinDir: 1,
    closeups: 0,
    peakPx: 400,
    curveBias: 0.25, // the side the path bends to: 1 or -1 once a transit is planned
    curveFreq: 0.6, // the glide's sway phase
    gStartPx: 84, // the globe's cell size when the phase began
    spinClasses: null,
    pattern: '', // the path's shape: straight, sCurve, wideArc or swoop
    pts: null, // the flat path's four Bezier points: x, y each
    arcS: new Float32Array(ARC_N + 1), // distance along the path (0..1) at each step of the phase's share
    recent: [],
    start,
    stop,
    step,
    listen,
  };
  let lastPtr = null;
  const cruiseS = () =>
    clamp(
      CRUISE_DEVICE_PX / dpr(),
      Math.max(minS() * CRUISE_OVER_MIN, CRUISE_MIN_PX),
      Math.min(S100 * CRUISE_MAX_ZOOM, CRUISE_MAX_PX),
    );
  const sampleS = () =>
    clamp(S100 * CLOSE_ZOOM, CLOSE_MIN_PX, Math.min(MAX_S * CLOSE_MAX_OF_MAX, CLOSE_MAX_PX));
  function visibleClasses() {
    if (globeOn()) return null;
    const out = new Set(),
      hw = cssW() / (2 * view.s),
      hh = cssH() / (2 * view.s);
    for (let ry = -SPIN_GRID_Y; ry <= SPIN_GRID_Y; ry++) {
      for (let rx = -SPIN_GRID_X; rx <= SPIN_GRID_X; rx++) {
        const i = Math.floor(view.x + (rx / SPIN_GRID_DIV_X) * hw),
          j = Math.floor(view.y + (ry / SPIN_GRID_DIV_Y) * hh);
        if (!tileIn(i, j)) continue;
        const mix = classMix(i, j);
        for (const k in mix) if (mix[k] >= SPIN_CLASS_MIN) out.add(+k);
      }
    }
    return out.size ? [...out] : null;
  }
  // The next transit: its shape, its distance table, and on the flat maps its target and path. Returns its length (s).
  function planTransit() {
    const PATS = ['straight', 'sCurve', 'wideArc', 'swoop'];
    const choices = PATS.filter((p) => p !== sc.pattern);
    sc.pattern = choices[Math.floor(Math.random() * choices.length)];
    sc.curveFreq = SWAY_PHASE_MIN + Math.random() * SWAY_PHASE_SPAN;
    sc.curveBias = Math.random() < 0.5 ? 1 : -1;
    sc.peakPx = PEAK_PX_MIN + Math.random() * PEAK_PX_SPAN;
    // The table: the speed in tiles (transitSpeed over transitZoom's tile size) summed and normalized, so the speed
    // on screen (CSS px/s) rises cleanly out of a close-up and falls steadily to 0 while zooming in.
    const N = ARC_N,
      arc = sc.arcS,
      cS = cruiseS(),
      zS = sampleS(),
      s0 = globeOn() ? sc.gStartPx : view.s;
    arc[0] = 0;
    let prevV = transitSpeed(0, sc.curveFreq) / Math.max(MIN_TILE_PX, transitZoom(0, s0, cS, zS));
    for (let i = 1; i <= N; i++) {
      const q = i / N,
        v = transitSpeed(q, sc.curveFreq) / Math.max(MIN_TILE_PX, transitZoom(q, s0, cS, zS));
      arc[i] = arc[i - 1] + 0.5 * (prevV + v);
      prevV = v;
    }
    const tot = arc[N] || 1;
    for (let i = 1; i <= N; i++) arc[i] /= tot;
    if (globeOn()) {
      sc.ang = Math.random() * Math.PI * 2;
      sc.pts = null;
      return TRANSIT_MIN_S + Math.random() * GLOBE_TRANSIT_SPAN_S;
    }
    const lim = squareSide(); // null: the endless plane
    const p0x = view.x,
      p0y = view.y;
    let p3x = p0x,
      p3y = p0y;
    if (lim != null) {
      const pad = Math.min(SQUARE_PAD, lim * SQUARE_PAD_SHARE);
      let bestScore = -1;
      for (let tries = 0; tries < TARGET_TRIES; tries++) {
        const cx = pad + Math.random() * (lim - 2 * pad),
          cy = pad + Math.random() * (lim - 2 * pad),
          d = Math.hypot(cx - p0x, cy - p0y);
        if (d < TARGET_NEAR || d > TARGET_FAR) continue;
        let minRec = 1e9;
        for (const [rx, ry] of sc.recent) minRec = Math.min(minRec, Math.hypot(cx - rx, cy - ry));
        const score = Math.min(minRec, RECENT_CAP) + Math.random() * SCORE_JITTER;
        if (score > bestScore) {
          bestScore = score;
          p3x = cx;
          p3y = cy;
        }
      }
      if (bestScore < 0) {
        const a = Math.random() * Math.PI * 2,
          d = HOP_MIN + Math.random() * HOP_SPAN_SQUARE;
        p3x = clamp(p0x + Math.cos(a) * d, pad, lim - pad);
        p3y = clamp(p0y + Math.sin(a) * d, pad, lim - pad);
      }
    } else {
      const a =
        sc.closeups > 0
          ? sc.ang + (Math.random() < 0.5 ? 1 : -1) * (TURN_MIN + Math.random() * TURN_SPAN)
          : Math.random() * Math.PI * 2;
      const d = HOP_MIN + Math.random() * HOP_SPAN_ENDLESS;
      p3x = p0x + Math.cos(a) * d;
      p3y = p0y + Math.sin(a) * d;
    }
    sc.recent.push([p3x, p3y]);
    if (sc.recent.length > RECENT_N) sc.recent.shift();
    const dx = p3x - p0x,
      dy = p3y - p0y,
      dist = Math.max(1, Math.hypot(dx, dy)),
      nx = -dy / dist,
      ny = dx / dist,
      side = sc.curveBias;
    sc.ang = Math.atan2(dy, dx);
    let b1 = 0,
      b2 = 0,
      f1 = CTRL_F1,
      f2 = CTRL_F2;
    if (sc.pattern === 'straight') {
      b1 = side * STRAIGHT_BOW * dist;
      b2 = -side * STRAIGHT_BOW * dist;
    } else if (sc.pattern === 'sCurve') {
      const amp = (SCURVE_BOW + Math.random() * SCURVE_BOW_SPAN) * dist;
      b1 = side * amp;
      b2 = -side * amp;
    } else if (sc.pattern === 'wideArc') {
      const amp = (ARC_BOW + Math.random() * ARC_BOW_SPAN) * dist;
      f1 = ARC_F1;
      f2 = ARC_F2;
      b1 = side * amp;
      b2 = side * amp;
    } else {
      // swoop: a fast straight launch, then a late curving bank into the close-up
      f1 = SWOOP_F1;
      f2 = SWOOP_F2;
      b1 = -side * SWOOP_BOW1 * dist;
      b2 = side * (SWOOP_BOW2 + Math.random() * SWOOP_BOW2_SPAN) * dist;
    }
    let p1x = p0x + dx * f1 + nx * b1,
      p1y = p0y + dy * f1 + ny * b1,
      p2x = p0x + dx * f2 + nx * b2,
      p2y = p0y + dy * f2 + ny * b2;
    if (lim != null) {
      const cpad = Math.min(CONTROL_PAD, lim * CONTROL_PAD_SHARE);
      p1x = clamp(p1x, cpad, lim - cpad);
      p1y = clamp(p1y, cpad, lim - cpad);
      p2x = clamp(p2x, cpad, lim - cpad);
      p2y = clamp(p2y, cpad, lim - cpad);
    }
    sc.pts = [p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y];
    // The path's length is estimated (the mean of the chord and the control polygon) and the time scaled to it, so
    // every shape glides at about the same relaxed speed.
    const chord = dist,
      poly =
        Math.hypot(p1x - p0x, p1y - p0y) +
        Math.hypot(p2x - p1x, p2y - p1y) +
        Math.hypot(p3x - p2x, p3y - p2y),
      estLen = 0.5 * (chord + poly),
      avgTileSpd = (sc.peakPx * MEAN_OF_PEAK) / Math.max(MIN_TILE_PX, cruiseS());
    return clamp(estLen / Math.max(MIN_TILE_SPEED, avgTileSpd), TRANSIT_MIN_S, TRANSIT_MAX_S);
  }
  function enterPhase(phase) {
    const g = gv();
    sc.phase = phase;
    sc.phaseT = 0;
    sc.startS = view.s;
    sc.gStartPx =
      globeOn() && g ? Math.max(S100 * GLOBE_START_MIN_ZOOM, (g.zoomPct() / 100) * S100) : S100;
    if (phase === 'transit') {
      sc.spinClasses = null;
      sc.phaseDur = planTransit();
    } else {
      const NG = noiseGlobe();
      sc.closeups++;
      sc.spinNoise = !!(NG && NG.on);
      sc.spinDir = Math.random() < 0.5 ? 1 : -1;
      sc.spinClasses = sc.spinNoise ? visibleClasses() : null;
      sc.phaseDur = sc.spinNoise ? INSPECT_SPIN_S : INSPECT_S;
    }
  }
  function start() {
    if (sc.on || !canStart()) return;
    clearModes();
    halt();
    sc.on = true;
    sc.tTotal = 0;
    sc.moving = true;
    sc.graceUntil = performance.now() + GRACE_MS;
    sc.anchor = lastPtr ? [lastPtr[0], lastPtr[1]] : null;
    sc.closeups = 0;
    sc.spinNoise = false;
    sc.pattern = '';
    sc.recent = [[view.x, view.y]];
    enterPhase('transit');
    $('showcase').setAttribute('aria-pressed', 'true');
    $('showcasepill').hidden = false;
    wake();
  }
  function stop() {
    if (!sc.on) return;
    sc.on = false;
    sc.moving = false;
    sc.anchor = null;
    halt();
    const g = gv();
    if (globeOn() && g) g.showcaseStop();
    $('showcase').setAttribute('aria-pressed', 'false');
    $('showcasepill').hidden = true;
  }
  function step(now, dt) {
    if (!sc.on || frozen()) return;
    sc.phaseT += dt;
    sc.tTotal += dt;
    const u = Math.min(1, sc.phaseT / Math.max(0.01, sc.phaseDur));
    const g = gv();
    if (globeOn() && g) {
      const gCruisePx = S100 * GLOBE_CRUISE_ZOOM,
        gSamplePx = S100 * GLOBE_CLOSE_ZOOM;
      if (sc.phase === 'transit') {
        const sp = transitSpeed(u, sc.curveFreq),
          px = transitZoom(u, sc.gStartPx, gCruisePx, gSamplePx),
          side = sc.curveBias;
        let hdg = sc.ang;
        if (sc.pattern === 'sCurve') hdg += side * GLOBE_SCURVE_SWING * Math.sin(u * Math.PI * 2);
        else if (sc.pattern === 'wideArc') hdg += side * GLOBE_ARC_TURN * u;
        else if (sc.pattern === 'swoop')
          hdg +=
            side *
            GLOBE_SWOOP_TURN *
            sm(clamp((u - GLOBE_SWOOP_START) / (1 - GLOBE_SWOOP_START), 0, 1));
        const turn = GLOBE_TURN_RATE * sp * dt;
        sc.moving =
          sp > MOVING_SPEED ||
          u >= ZOOM_IN_START ||
          Math.abs(sc.gStartPx - gCruisePx) > GLOBE_MOVING_ZOOM_PX;
        g.showcaseStep(Math.cos(hdg) * turn, Math.sin(hdg) * turn, px, sc.moving);
        if (u >= 1) enterPhase('inspect');
      } else {
        if (sc.spinNoise) {
          // A full stop while the noise globe turns, so the samples change crisply across the whole close-up
          const NG = noiseGlobe(),
            spinning = sc.phaseT >= ACT_START_S && sc.phaseT <= SPIN_END_S;
          if (spinning && NG) {
            const w = (sc.phaseT - ACT_START_S) / (SPIN_END_S - ACT_START_S),
              bell = Math.sin(Math.PI * w);
            NG.spinBy(
              sc.spinDir * SPIN_RATE * bell * dt,
              SPIN_NOD * Math.cos(w * Math.PI * 2) * bell * dt,
              { moveSched: false },
            );
          }
          sc.moving = false;
          g.showcaseStep(0, 0, gSamplePx, false);
        } else {
          const browsing = sc.phaseT >= ACT_START_S && sc.phaseT <= DRIFT_END_S,
            bell = browsing ? Math.sin((Math.PI * (sc.phaseT - ACT_START_S)) / DRIFT_BELL_S) : 0,
            spd = GLOBE_DRIFT * bell;
          sc.moving = bell > MOVING_BELL;
          g.showcaseStep(
            spd * dt,
            spd * GLOBE_DRIFT_SIDE * Math.cos(sc.tTotal * WANDER_RATE) * sc.curveBias * dt,
            gSamplePx,
            sc.moving,
          );
        }
        if (u >= 1) enterPhase('transit');
      }
      return;
    }
    // The flat maps (2D Hilbert and 2D Endless): a cubic Bezier flight, placed along its length by the distance table
    if (sc.phase === 'transit') {
      const cS = cruiseS(),
        zS = sampleS(),
        sp = transitSpeed(u, sc.curveFreq);
      view.s = clamp(transitZoom(u, sc.startS, cS, zS), minS(), MAX_S);
      if (sc.pts) {
        const f = u * ARC_N,
          idx = Math.min(ARC_N - 1, Math.floor(f)),
          s = sc.arcS[idx] + (sc.arcS[idx + 1] - sc.arcS[idx]) * (f - idx),
          ms = 1 - s,
          b0 = ms * ms * ms,
          b1 = 3 * ms * ms * s,
          b2 = 3 * ms * s * s,
          b3 = s * s * s,
          P = sc.pts;
        view.x = b0 * P[0] + b1 * P[2] + b2 * P[4] + b3 * P[6];
        view.y = b0 * P[1] + b1 * P[3] + b2 * P[5] + b3 * P[7];
      }
      sc.moving =
        sp > MOVING_SPEED || u >= ZOOM_IN_START || Math.abs(sc.startS - cS) > MOVING_ZOOM_PX;
      if (u >= 1) enterPhase('inspect');
    } else {
      if (sc.spinNoise) {
        // The camera stops while the noise globe turns for every class in view, so the whole screen changes
        // smoothly at full resolution
        const NG = noiseGlobe(),
          spinning = sc.phaseT >= ACT_START_S && sc.phaseT <= SPIN_END_S;
        if (spinning && NG) {
          const w = (sc.phaseT - ACT_START_S) / (SPIN_END_S - ACT_START_S),
            bell = Math.sin(Math.PI * w);
          NG.spinBy(
            sc.spinDir * SPIN_RATE * bell * dt,
            SPIN_NOD * Math.cos(w * Math.PI * 2) * bell * dt,
            { extraClasses: sc.spinClasses, moveSched: false },
          );
        }
        sc.moving = false;
      } else {
        const browsing = sc.phaseT >= ACT_START_S && sc.phaseT <= DRIFT_END_S,
          bell = browsing ? Math.sin((Math.PI * (sc.phaseT - ACT_START_S)) / DRIFT_BELL_S) : 0,
          browseSpd = DRIFT_TILES * bell * dt;
        sc.moving = bell > MOVING_BELL;
        if (browseSpd > 0) {
          sc.ang += DRIFT_WANDER * Math.sin(sc.tTotal * WANDER_RATE) * dt;
          view.x += Math.cos(sc.ang) * browseSpd;
          view.y += Math.sin(sc.ang) * browseSpd;
        }
      }
      if (u >= 1) enterPhase('transit');
    }
  }
  function listen() {
    $('showcase').onclick = () => (sc.on ? stop() : start());
    addEventListener(
      'pointermove',
      (e) => {
        lastPtr = [e.clientX, e.clientY];
        if (!sc.on) return;
        const now = performance.now();
        if (now < sc.graceUntil) {
          sc.anchor = lastPtr;
          return;
        }
        if (!sc.anchor) {
          sc.anchor = lastPtr;
          return;
        }
        if (Math.hypot(e.clientX - sc.anchor[0], e.clientY - sc.anchor[1]) >= STOP_MOVE_PX) stop();
      },
      { capture: true, passive: true },
    );
    addEventListener(
      'pointerdown',
      (e) => {
        if (sc.on && !(e.target && e.target.closest && e.target.closest('#showcase'))) stop();
      },
      { capture: true, passive: true },
    );
    addEventListener(
      'wheel',
      () => {
        if (sc.on) stop();
      },
      { capture: true, passive: true },
    );
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && sc.on) stop();
    });
  }
  return sc;
}
