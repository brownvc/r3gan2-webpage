// The map's path tool, without the page: a drawn path (smoothed, evenly spaced points in world tile units, strokes
// joined by straight bridges, closed or self-crossing parts made loops, the oldest points dropped past a cap) and the
// playhead that travels it at a steady speed (following the pen, then boomeranging along an open path or circling a
// loop); and the pen, the pointer that draws it or drags its dot, the same for every view of the map.
//   createPen(host)             stroke, scrub, owns(id), end(), zoomed(), edge(); view(proj) -> down, move, up, hover,
//                               cancel, zoomed, edge, carry (what globeview.js calls env.pen)
//   Path({ step, maxPoints })   penDown(x, y, step?), penMove(x, y), penUp(), clear(); points, base, tip, point(abs),
//                               loop, drawing, epoch
//   Playhead(path)              advance(speed) -> the point it is at, or null; at()

const lerp = (p, q, u) => ({ x: p.x + (q.x - p.x) * u, y: p.y + (q.y - p.y) * u });
const dist = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
// Do segments pq and rs cross (strictly, so segments that only touch at an end do not count)?
function crosses(p, q, r, s) {
  const d = (q.x - p.x) * (s.y - r.y) - (q.y - p.y) * (s.x - r.x);
  if (!d) return false;
  const u = ((r.x - p.x) * (s.y - r.y) - (r.y - p.y) * (s.x - r.x)) / d,
    v = ((r.x - p.x) * (q.y - p.y) - (r.y - p.y) * (q.x - p.x)) / d;
  return u > 0 && u < 1 && v > 0 && v < 1;
}

export class Path {
  // step: spacing of the points (world units; each stroke sets its own, from the zoom it is drawn at).
  // maxPoints: past this many points the oldest go. A stroke ending within 6 steps of its own start is closed (penUp).
  constructor({ step = 0.05, maxPoints = 3000 } = {}) {
    this.step = step;
    this.maxPoints = maxPoints;
    this.clear();
  }
  clear() {
    this.points = [];
    this.base = 0;
    this.loop = null;
    this.drawing = false;
    this.f = null;
    this.start = 0;
    this.stroke = 0;
    this.epoch = (this.epoch || 0) + 1;
  }
  get tip() {
    return this.base + this.points.length - 1;
  } // absolute index of the newest point (-1: none)
  point(abs) {
    return this.points[abs - this.base];
  }
  #add(x, y, bridge, trim = true) {
    this.points.push({ x, y, bridge });
    const n = this.points.length;
    if (n >= 5 && !bridge) {
      // the new segment against all but the last few: a crossing closes a loop
      const p = this.points[n - 2],
        q = this.points[n - 1];
      for (let k = n - 5; k >= 0; k--) {
        if (crosses(p, q, this.points[k], this.points[k + 1])) {
          this.loop = { a: this.base + k + 1, b: this.base + n - 2 };
          break;
        }
      }
    }
    if (trim) this.#trim();
  }
  #trim() {
    // endless drawing: the oldest points go (one splice)
    const n = this.points.length;
    if (n > this.maxPoints) {
      const d = n - this.maxPoints;
      this.points.splice(0, d);
      this.base += d;
      if (this.loop && this.loop.a < this.base) this.loop = null;
      if (this.start < this.base) this.start = this.base;
    }
  }
  penDown(x, y, step = this.step) {
    this.loop = null; // a new stroke: the playhead follows it, not an old loop
    if (this.points.length && dist(this.point(this.tip), { x, y }) > (step * this.maxPoints) / 4)
      this.clear(); // far away (a teleport): a new path
    this.stroke++;
    this.step = step;
    this.drawing = true;
    this.f = { x, y };
    if (!this.points.length) this.#add(x, y, false);
    else {
      const t = this.point(this.tip),
        d = dist(t, this.f);
      if (d > 2 * step) {
        // elsewhere: a straight bridge from the tip
        const n = Math.ceil(d / step);
        for (let k = 1; k <= n; k++) {
          const m = lerp(t, this.f, k / n);
          this.#add(m.x, m.y, true, false);
        }
        this.#trim();
      }
    }
    this.start = this.tip;
  }
  penMove(x, y) {
    if (!this.drawing) return;
    // A jump far beyond any hand movement (the view moved under the pen; zooms restart the stroke in the map): a new
    // stroke. A fast drag (hundreds of px between two mouse events) must stay one solid stroke.
    if (dist(this.point(this.tip), { x, y }) > (this.maxPoints / 4) * this.step) {
      this.penUp();
      this.penDown(x, y, this.step);
      return;
    }
    const f = this.f;
    f.x += (x - f.x) * 0.35;
    f.y += (y - f.y) * 0.35; // the hand's wobble smoothed out
    for (
      let t = this.point(this.tip), d = dist(t, f);
      d >= this.step;
      t = this.point(this.tip), d = dist(t, f)
    ) {
      const m = lerp(t, f, this.step / d);
      this.#add(m.x, m.y, false);
    }
  }
  penUp() {
    if (!this.drawing) return;
    this.drawing = false;
    const s = this.point(this.start),
      t = this.point(this.tip);
    if (s && this.tip - this.start >= 10 && dist(s, t) <= 6 * this.step)
      this.loop = { a: this.start, b: this.tip };
  }
}

export class Playhead {
  constructor(path) {
    this.path = path;
    this.epoch = path.epoch;
    this.stroke = path.stroke;
    this.s = path.base;
    this.dir = 1;
    this.arrived = false;
  }
  // The point at s, between the two path points around it.
  at() {
    const P = this.path,
      k = Math.max(0, Math.min(P.points.length - 1, this.s - P.base)),
      i = Math.floor(k);
    const p = P.points[i],
      q = P.points[Math.min(i + 1, P.points.length - 1)];
    return p ? lerp(p, q, k - i) : null;
  }
  // One frame's move, speed in points per frame, always the same speed. It follows the pen to the newest
  // point; once there and the pen is up, it circles the loop if there is one, else goes back and forth along the path.
  advance(speed) {
    const P = this.path,
      tip = P.tip;
    if (tip < P.base) return null;
    if (this.epoch !== P.epoch) {
      this.epoch = P.epoch;
      this.stroke = P.stroke;
      this.s = P.base;
      this.dir = 1;
      this.arrived = false;
    } // a new path
    if (this.s < P.base) this.s = P.base;
    if (P.drawing || this.stroke !== P.stroke) {
      this.stroke = P.stroke;
      this.arrived = false;
      this.dir = 1;
    }
    if (!this.arrived) {
      const lag = tip - this.s;
      if (lag > 0) this.s += Math.min(lag, speed);
      if (!P.drawing && this.s >= tip) {
        this.s = tip;
        this.arrived = true;
        this.dir = -1;
      }
    } else if (P.loop) {
      const { a, b } = P.loop;
      this.s = Math.min(Math.max(this.s, a), b) + speed;
      if (this.s > b) this.s = a + ((this.s - b) % Math.max(1e-9, b - a));
    } else {
      const L = tip - P.base;
      if (L <= 0) {
        this.s = P.base;
      } else {
        const period = 2 * L,
          cur = Math.max(P.base, Math.min(tip, this.s));
        let p = this.dir > 0 ? cur - P.base : period - (cur - P.base);
        p = (((p + speed) % period) + period) % period;
        if (p < L) {
          this.s = P.base + p;
          this.dir = 1;
        } else {
          this.s = P.base + period - p;
          this.dir = -1;
        }
      }
    }
    return this.at();
  }
}

// The pen: the pointer that draws a path or drags its dot (scrubs), for any view of the map. One pen holds the state;
// each view (the flat canvas, the globe) drives it through view(proj), giving its own projection.
//   host: path() -> the Path now drawn on, drawMode(), onDot(px, py), scrubTo(px, py), animate(), onStart() (a stroke
//         began), size() -> [w, h] of the view in CSS px.
//   proj: cv (the canvas, for the classes 'scrub' and 'ondot'), start(px, py) (a stroke's first point) and at(px, py)
//         -> [x, y] in the path's coordinates, or null where the view has no point there; step() -> the spacing of a
//         stroke's points at the present zoom.
// Positions are CSS px within the canvas. A pointer the pen takes (down -> true) is the pen's until up or cancel. The
// caller keeps its own list of pointers, and moves its own view by edge() (then carry()).
export function createPen(host) {
  const pen = {
    stroke: null, // the pointer drawing: { id, x, y, x0, y0, on }; on: it has moved 6 px, so the stroke has begun
    scrub: null, // the id of the pointer dragging the dot
    owns: (id) => id === pen.scrub || (!!pen.stroke && id === pen.stroke.id),
    // The stroke ends (the pointer is let go, or taken from the pen).
    end() {
      if (!pen.stroke) return;
      if (pen.stroke.on) host.path().penUp();
      pen.stroke = null;
    },
    // The view zoomed under the pen: the stroke goes on as a new one at the new zoom's spacing (no flood of points).
    zoomed() {
      const s = pen.stroke;
      if (s && s.on) {
        host.path().penUp();
        s.on = false;
        s.x0 = s.x;
        s.y0 = s.y;
      }
    },
    // The pen is down near an edge: which way, and how far into the 40 px margin (-1 to 1 each way); else null.
    edge() {
      const s = pen.stroke;
      if (!s || !s.on) return null;
      const M = 40,
        f = (v, n) =>
          Math.max(-1, Math.min(1, v < M ? -(M - v) / M : v > n - M ? (v - (n - M)) / M : 0)),
        [w, h] = host.size(),
        dx = f(s.x, w),
        dy = f(s.y, h);
      return dx || dy ? [dx, dy] : null;
    },
    view: (proj) => ({
      // A first pointer: on the dot it scrubs (any mode); in Draw mode it draws. True: the pen has taken it.
      down(px, py, e) {
        if (e.button === 0 && host.onDot(px, py)) {
          pen.scrub = e.pointerId;
          proj.cv.classList.add('scrub');
          host.scrubTo(px, py);
          host.animate();
          return true;
        }
        if (!host.drawMode()) return false;
        if (pen.scrub !== null) {
          // a scrub whose pointerup never came (focus taken mid-drag): it ends, or this drag would scrub, not draw
          pen.scrub = null;
          proj.cv.classList.remove('scrub');
        }
        if (e.button === 0)
          pen.stroke = { id: e.pointerId, x: px, y: py, x0: px, y0: py, on: false };
        return e.button === 0 || e.button === 2;
      },
      move(px, py, e) {
        if (e.pointerId === pen.scrub) {
          host.scrubTo(px, py);
          return;
        }
        const s = pen.stroke;
        if (!s || e.pointerId !== s.id) return;
        s.x = px;
        s.y = py;
        if (!s.on) {
          // the stroke begins once the pointer has moved 6 px, so a tap or a pinch draws nothing
          if (Math.hypot(px - s.x0, py - s.y0) < 6) return;
          const p0 = proj.start(s.x0, s.y0);
          if (!p0) return;
          s.on = true;
          host.path().penDown(p0[0], p0[1], proj.step());
          host.onStart();
        }
        const p = proj.at(px, py);
        if (p) host.path().penMove(p[0], p[1]);
      },
      up(e) {
        if (e.pointerId === pen.scrub) {
          pen.scrub = null;
          proj.cv.classList.remove('scrub');
        } else if (pen.stroke && e.pointerId === pen.stroke.id) pen.end();
      },
      hover(px, py) {
        proj.cv.classList.toggle('ondot', !!host.onDot(px, py));
      },
      // A second finger, or the pointer was taken away: scrubbing or the stroke ends.
      cancel() {
        if (pen.scrub !== null) {
          pen.scrub = null;
          proj.cv.classList.remove('scrub');
        }
        pen.end();
      },
      zoomed: pen.zoomed,
      edge: pen.edge,
      // The view moved under the pen (an edge scroll, an arrow key): the stroke follows the pen.
      carry() {
        const s = pen.stroke;
        if (s && s.on) {
          const p = proj.at(s.x, s.y);
          if (p) host.path().penMove(p[0], p[1]);
        }
      },
    }),
  };
  return pen;
}
