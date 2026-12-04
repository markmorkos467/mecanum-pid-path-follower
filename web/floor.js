// Draws the 5 x 5 m OptiTrack floor on a <canvas> and converts between meters and pixels.
// World frame (same as the controller): origin in the middle, +x = Motive +X, +y = Motive -Z
// (see frame_rotation_deg in config/mocap.yaml). The drawing can be turned on the screen to
// match the room (setView, from config/web.yaml view_rotation_deg): px() and world() are the
// only places that convert, so everything drawn turns together. Used by draw.html and
// live.html. showPose() adds the robot's live OptiTrack position on a second, transparent
// canvas laid over the floor, so it can update 10 times a second without redrawing the page.

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

class Floor {
  constructor(canvas, half = 2.5, pad = 0.25) {
    this.c = canvas; this.ctx = canvas.getContext("2d");
    this.half = half; this.pad = pad; this.safety = null;
    this.vc = 1; this.vs = 0;     // cos and sin of the view rotation (0 = +x right, +y up)
    this.walls = [];              // room landmarks along the floor edges (config/web.yaml walls)
    this.resize();
    window.addEventListener("resize", () => { this.resize(); if (this.onresize) this.onresize(); });
  }
  resize() {
    const r = this.c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    this.c.width = Math.round(r.width * dpr); this.c.height = Math.round(r.width * dpr);
    this.dpr = dpr;
    this.scale = this.c.width / (2 * (this.half + this.pad));     // pixels per meter
    if (this.over) { this.over.width = this.c.width; this.over.height = this.c.height; this.drawPose(); }
  }

  // ---- live OptiTrack pose (GET /api/pose, src/web_pose.py) --------------------------------
  // opts.trail: seconds of trail to keep (0 = none). opts.pollMs: how often to ask.
  // Polling pauses while the tab is hidden; web.py closes its listener when nobody asks.
  showPose(opts = {}) {
    const wrap = document.createElement("div");
    wrap.className = "floor-wrap";
    this.c.parentNode.insertBefore(wrap, this.c); wrap.appendChild(this.c);
    this.over = document.createElement("canvas"); this.over.className = "floor-over";
    wrap.appendChild(this.over);
    this.octx = this.over.getContext("2d");
    this.trailS = opts.trail || 0; this.trail = []; this.pose = null;
    this.resize();
    const poll = () => {
      if (document.hidden) { setTimeout(poll, 500); return; }
      fetch("/api/pose").then(r => r.json()).then(p => {
        this.pose = p;
        if (p.ok && !p.stale && this.trailS) {
          const now = performance.now() / 1000, l = this.trail[this.trail.length - 1];
          if (!l || Math.hypot(p.x - l[0], p.y - l[1]) > 0.005) this.trail.push([p.x, p.y, now]);
          while (this.trail.length && now - this.trail[0][2] > this.trailS) this.trail.shift();
        }
        this.drawPose(); setTimeout(poll, opts.pollMs || 100);
      }).catch(() => { this.pose = { ok: false, error: "web.py not answering" }; this.drawPose(); setTimeout(poll, 1000); });
    };
    poll();
  }
  drawPose() {
    if (!this.over) return;
    const g = this.octx, p = this.pose, d = this.dpr;
    g.clearRect(0, 0, this.over.width, this.over.height);
    if (this.trail.length > 1) {        // draw on the overlay by swapping the context for a moment
      const main = this.ctx; this.ctx = g;
      this.line(this.trail, css("--accent"), 1.5, [2, 3]);
      this.ctx = main;
    }
    let text, color = css("--muted");
    if (p && p.ok) {
      const col = p.stale ? css("--muted") : css("--live");
      const c = Math.cos(p.th), s = Math.sin(p.th), size = 0.16;
      // the robot as a triangle outline pointing where it faces, with a dot at its center
      const pts = [[size, 0], [-size * 0.7, size * 0.6], [-size * 0.7, -size * 0.6]]
        .map(([a, b]) => this.px(p.x + c * a - s * b, p.y + s * a + c * b));
      g.beginPath(); pts.forEach(([X, Y], i) => i ? g.lineTo(X, Y) : g.moveTo(X, Y)); g.closePath();
      g.fillStyle = col; g.globalAlpha = 0.25; g.fill(); g.globalAlpha = 1;
      g.strokeStyle = col; g.lineWidth = 2.5 * d; g.stroke();
      const [X, Y] = this.px(p.x, p.y), [HX, HY] = this.px(p.x + 0.28 * c, p.y + 0.28 * s);
      g.beginPath(); g.arc(X, Y, 3 * d, 0, 2 * Math.PI); g.fillStyle = col; g.fill();
      g.beginPath(); g.moveTo(X, Y); g.lineTo(HX, HY); g.stroke();     // heading line out the front
      text = `OptiTrack  x ${p.x.toFixed(2)} m   y ${p.y.toFixed(2)} m   θ ${(p.th * 180 / Math.PI).toFixed(0)}°`;
      if (p.stale) { text += `   (lost ${p.age.toFixed(1)} s)`; color = css("--warn"); }
      else color = css("--live");
    } else text = p ? p.error : "OptiTrack: waiting...";
    g.font = `600 ${12 * d}px system-ui, sans-serif`; g.textAlign = "left"; g.textBaseline = "top";
    const w = g.measureText(text).width;
    g.fillStyle = css("--panel"); g.globalAlpha = 0.85; g.fillRect(6 * d, 6 * d, w + 12 * d, 20 * d); g.globalAlpha = 1;
    g.fillStyle = color; g.fillText(text, 12 * d, 10 * d); g.textBaseline = "alphabetic";
  }
  setView(deg) { const a = (deg || 0) * Math.PI / 180; this.vc = Math.cos(a); this.vs = Math.sin(a); }
  // Everything the page needs from config/web.yaml (sent by /api/config).
  setRoom(web) {
    web = web || {};
    this.setView(web.view_rotation_deg); this.walls = web.walls || [];
    this.obstacles = web.obstacles || [];
  }
  // world -> screen axes: rotate by the view angle (2D rotation matrix).
  uv(x, y) { return [this.vc * x - this.vs * y, this.vs * x + this.vc * y]; }
  // world meters -> canvas pixels: rotate, then flip v (canvas y grows downward) and move the
  // origin to the middle.
  px(x, y) {
    const o = this.half + this.pad, [u, v] = this.uv(x, y);
    return [(u + o) * this.scale, (o - v) * this.scale];
  }
  world(clientX, clientY) {   // mouse position -> meters (the inverse of px: transpose rotation)
    const r = this.c.getBoundingClientRect(), o = this.half + this.pad;
    const X = (clientX - r.left) * this.dpr, Y = (clientY - r.top) * this.dpr;
    const u = X / this.scale - o, v = o - Y / this.scale;
    return [this.vc * u + this.vs * v, -this.vs * u + this.vc * v];
  }
  // Text at world point (x, y), moved `gap` pixels in the screen direction of the world vector
  // (ox, oy), so labels land on the right side whichever way the view is turned.
  label(text, x, y, ox, oy, gap) {
    const g = this.ctx, [X, Y] = this.px(x, y), [X1, Y1] = this.px(x + ox, y + oy);
    const dx = X1 - X, dy = Y1 - Y, n = Math.hypot(dx, dy) || 1;
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(text, X + gap * this.dpr * dx / n, Y + gap * this.dpr * dy / n);
    g.textBaseline = "alphabetic";
  }
  background() {
    const g = this.ctx, h = this.half, s = this.scale;
    g.clearRect(0, 0, this.c.width, this.c.height);
    g.lineWidth = 1 * this.dpr;
    for (let v = -h; v <= h + 1e-9; v += 0.25) {
      const strong = Math.abs(v * 2 - Math.round(v * 2)) < 1e-6;    // every 0.5 m
      g.strokeStyle = strong ? css("--grid-strong") : css("--grid");
      let [x0, y0] = this.px(v, -h), [x1, y1] = this.px(v, h);
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
      [x0, y0] = this.px(-h, v); [x1, y1] = this.px(h, v);
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    }
    g.fillStyle = css("--muted"); g.font = `${11 * this.dpr}px system-ui, sans-serif`;
    for (let v = -2; v <= 2; v += 1) {    // x ticks along the -y edge, y ticks along the -x edge
      this.label("x " + v, v, -h, 0, -1, 14);
      this.label("y " + v, -h, v, -1, 0, 16);
    }
    // tracked area edge, and the safe area the robot must stay inside
    g.strokeStyle = css("--ink"); g.lineWidth = 1.5 * this.dpr;
    this.rect(-h, h, -h, h);
    if (this.safety) {
      const m = this.safety.stop_margin + 0.15, S = this.safety;
      g.setLineDash([6 * this.dpr, 5 * this.dpr]); g.strokeStyle = css("--warn");
      this.rect(S.x_min + m, S.x_max - m, S.y_min + m, S.y_max - m);
      g.setLineDash([]);
    }
    this.walls.forEach(w => this.wall(w));
    // fixed floor obstacles (config/web.yaml obstacles): solid red circles, true size.
    // The radius is in meters, so it scales with the floor (0.0254 m per inch).
    (this.obstacles || []).forEach(o => {
      const [X, Y] = this.px(o.x, o.y), r = (o.diameter_in || 0) * 0.0254 / 2 * this.scale;
      g.beginPath(); g.arc(X, Y, r, 0, 2 * Math.PI); g.fillStyle = "rgb(220, 30, 30)"; g.fill();
    });
    // origin and the +x / +y directions
    const [ox, oy] = this.px(0, 0);
    g.strokeStyle = css("--bad"); g.lineWidth = 2 * this.dpr;
    let [ex, ey] = this.px(0.4, 0);
    g.beginPath(); g.moveTo(ox, oy); g.lineTo(ex, ey); g.stroke();
    g.strokeStyle = css("--good"); [ex, ey] = this.px(0, 0.4);
    g.beginPath(); g.moveTo(ox, oy); g.lineTo(ex, ey); g.stroke();
    g.fillStyle = css("--bad"); this.label("+x", 0.4, 0, 1, 0, 10);
    g.fillStyle = css("--good"); this.label("+y", 0, 0.4, 0, 1, 10);
  }
  // A room landmark along one edge of the floor, e.g. {side: "-y", label: "windows"}: a strip
  // of window panes just inside that edge, with its name. Drawn in world coordinates through
  // px(), so it stays on the right edge whichever way the view is turned. It only helps you
  // see how the grid sits in the room; nothing else uses it.
  wall(w) {
    const g = this.ctx, h = this.half, d = 0.07;              // strip width in meters
    const sx = { "+x": 1, "-x": -1 }[w.side] || 0, sy = { "+y": 1, "-y": -1 }[w.side] || 0;
    if (!sx && !sy) return;
    // point at position t (-h..h) along the edge, `in` meters in from the edge
    const at = (t, inset) => sx ? [sx * (h - inset), t] : [t, sy * (h - inset)];
    g.fillStyle = "rgba(90, 160, 230, 0.35)"; g.beginPath();
    [at(-h, 0), at(h, 0), at(h, d), at(-h, d)].forEach(([x, y], i) => {
      const [X, Y] = this.px(x, y); i ? g.lineTo(X, Y) : g.moveTo(X, Y); });
    g.closePath(); g.fill();
    g.strokeStyle = "rgb(60, 130, 210)"; g.lineWidth = 1.5 * this.dpr;
    for (let t = -h; t <= h + 1e-9; t += 0.5) {               // pane dividers every 0.5 m
      const [X0, Y0] = this.px(...at(t, 0)), [X1, Y1] = this.px(...at(t, d));
      g.beginPath(); g.moveTo(X0, Y0); g.lineTo(X1, Y1); g.stroke();
    }
    g.fillStyle = "rgb(60, 130, 210)"; g.font = `${12 * this.dpr}px system-ui, sans-serif`;
    const [lx, ly] = at(0, d + 0.12);
    this.label(w.label || "", lx, ly, 0, 0, 0);
  }
  rect(x0, x1, y0, y1) {   // outline of a world-frame box (drawn through px, so it turns too)
    const g = this.ctx;
    g.beginPath(); [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].forEach(([x, y], i) => {
      const [X, Y] = this.px(x, y); i ? g.lineTo(X, Y) : g.moveTo(X, Y); });
    g.closePath(); g.stroke();
  }
  line(pts, color, width = 2, dash = null) {
    if (!pts || pts.length < 2) return;
    const g = this.ctx; g.strokeStyle = color; g.lineWidth = width * this.dpr;
    g.setLineDash(dash ? dash.map(d => d * this.dpr) : []);
    g.beginPath(); pts.forEach((p, i) => { const [x, y] = this.px(p[0], p[1]); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke(); g.setLineDash([]);
  }
  dot(x, y, r, fill, stroke) {
    const g = this.ctx, [X, Y] = this.px(x, y);
    g.beginPath(); g.arc(X, Y, r * this.dpr, 0, 2 * Math.PI);
    if (fill) { g.fillStyle = fill; g.fill(); }
    if (stroke) { g.strokeStyle = stroke; g.lineWidth = 2 * this.dpr; g.stroke(); }
  }
  robot(x, y, th, color, size = 0.18) {   // a triangle pointing where the robot faces
    const g = this.ctx, c = Math.cos(th), s = Math.sin(th);
    const pts = [[size, 0], [-size * 0.7, size * 0.6], [-size * 0.7, -size * 0.6]]
      .map(([a, b]) => this.px(x + c * a - s * b, y + s * a + c * b));
    g.beginPath(); pts.forEach(([X, Y], i) => i ? g.lineTo(X, Y) : g.moveTo(X, Y)); g.closePath();
    g.fillStyle = color; g.globalAlpha = 0.85; g.fill(); g.globalAlpha = 1;
  }
  arrow(x, y, th, len, color) {
    const g = this.ctx, [X0, Y0] = this.px(x, y), [X1, Y1] = this.px(x + len * Math.cos(th), y + len * Math.sin(th));
    g.strokeStyle = color; g.fillStyle = color; g.lineWidth = 2.5 * this.dpr;
    g.beginPath(); g.moveTo(X0, Y0); g.lineTo(X1, Y1); g.stroke();
    const a = Math.atan2(Y1 - Y0, X1 - X0), h = 9 * this.dpr;
    g.beginPath(); g.moveTo(X1, Y1);
    g.lineTo(X1 - h * Math.cos(a - 0.45), Y1 - h * Math.sin(a - 0.45));
    g.lineTo(X1 - h * Math.cos(a + 0.45), Y1 - h * Math.sin(a + 0.45)); g.closePath(); g.fill();
  }
}

// Color for a value 0..1 (blue -> green -> yellow -> red), for speed and error coloring.
function heat(u) {
  u = Math.max(0, Math.min(1, u));
  const stops = [[47, 111, 222], [26, 160, 110], [230, 180, 40], [200, 50, 40]];
  const k = Math.min(stops.length - 2, Math.floor(u * (stops.length - 1))), f = u * (stops.length - 1) - k;
  const c = stops[k].map((v, i) => Math.round(v + f * (stops[k + 1][i] - v)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function nav(active) {
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("active", a.dataset.page === active));
}
