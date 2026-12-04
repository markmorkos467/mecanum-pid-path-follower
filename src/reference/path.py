"""Any path you can draw, turned into an evenly sampled curve the robot can follow.

From drawing to path, step by step:
  1. Points: from the drawing tool (web page), a file in paths/, or a preset shape.
  2. Smooth curve: a cubic spline through (or near) the points. Hand-drawn points are
     wobbly; the controller would chase every wobble, so the spline irons them out
     (`smoothing` = how much it may deviate from the points).
  3. Resample by ARC LENGTH s (distance along the path), every few millimeters, so every
     sample is the same distance apart no matter how the points were spaced.
  4. Direction psi(s): the angle of the tangent at each sample (which way "along the path" is).
  5. Speed limit v_brake(s): `speed` everywhere, except near the end, where it falls to 0 so
     that braking at `accel` stops the robot exactly on the end point (v^2 = 2 a d).

There is NO clock here: nothing says where the robot should be at a given time. Each step,
reference/tracker.py finds where the robot is on the path and decides what to do from there.

This module knows nothing about the controller; it is only geometry.
"""
import math

import numpy as np

PRESETS = ("circle", "square", "rectangle", "racetrack", "figure8", "line")
# Settings a path file (or the web page) may set for itself, on top of config/path.yaml.
PATH_FILE_KEYS = ("speed", "accel", "smoothing", "laps")


# ---- preset shapes: return (points Nx2, closed) -------------------------------------------

def preset_points(name, cfg):
    """Points for a preset shape. cfg: the `presets` section of config/path.yaml."""
    c = cfg.get(name, {}) if cfg else {}
    cx, cy = c.get("center", [0.0, 0.0])
    if name == "circle":
        r = float(c.get("radius", 1.0))
        a = np.linspace(-math.pi / 2, 1.5 * math.pi, 1441)[:-1]        # start at the bottom, CCW
        return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]), True
    if name == "square":
        side = float(c.get("side", 1.5))
        return _rounded_rectangle(side, side, float(c.get("corner_radius", 0.25))) + [cx, cy], True
    if name == "rectangle":
        return _rounded_rectangle(float(c.get("width", 3.0)), float(c.get("height", 1.5)),
                                  float(c.get("corner_radius", 0.3))) + [cx, cy], True
    if name == "racetrack":
        return _racetrack(float(c.get("straight", 2.2)), float(c.get("end_radius", 0.6)),
                          float(c.get("s_radius", 0.6)), float(c.get("s_angle_deg", 45.0))) + [cx, cy], True
    if name == "figure8":
        a = float(c.get("size", 1.2))         # half-width of the 8
        t = np.linspace(0, 2 * math.pi, 1601)[:-1]
        return np.column_stack([cx + a * np.sin(t), cy + 0.5 * a * np.sin(2 * t)]), True
    if name == "line":
        L = float(c.get("length", 2.0))
        a = math.radians(float(c.get("angle_deg", 0.0)))
        d = 0.5 * L * np.array([math.cos(a), math.sin(a)])
        return np.array([[cx, cy] - d, [cx, cy] + d]), False
    raise ValueError("unknown preset %r (choose from %s)" % (name, ", ".join(PRESETS)))


def _racetrack(straight, end_radius, s_radius, s_angle_deg, ds=0.005):
    """A racetrack centered on (0, 0), counter-clockwise, made only of straight lines and circular
    arcs, so every curve has an exact, known radius (curvature 1/R):

        bottom:  a long straight of length `straight` along +x (y = -end_radius)
        right:   a 180 deg turn of radius end_radius
        top:     a short straight, an S-bend that bulges outward (+y): arcs of s_radius turning
                 -a, +2a, -a (net 0, so it leaves in the same direction it came), a short straight
        left:    a 180 deg turn of radius end_radius, back to the start

    The two top straights are sized so the S-bend fits exactly between the ends:
    each = (straight - 4 s_radius sin a) / 2. On a straight the path needs no sideways
    acceleration; in a curve at speed v it needs v^2 / R (1.7 m/s^2 at 1 m/s on R = 0.6 m). Where a
    straight meets an arc the curvature jumps, which is what the controller has to catch.
    """
    a = math.radians(s_angle_deg)
    top = 0.5 * (straight - 4.0 * s_radius * math.sin(a))
    if top < 0:
        raise ValueError("racetrack: the S-bend (s_radius %.2f, %g deg) is wider than the straight "
                         "(%.2f m)" % (s_radius, s_angle_deg, straight))
    segments = [(straight, None), (end_radius, math.pi), (top, None), (s_radius, -a),
                (s_radius, 2 * a), (s_radius, -a), (top, None), (end_radius, math.pi)]
    p, h = np.array([-0.5 * straight, -end_radius]), 0.0
    pts = [p]
    for length_or_radius, turn in segments:
        if turn is None:                                    # straight: step along the heading
            n = max(1, int(round(length_or_radius / ds)))
            steps = np.outer(np.arange(1, n + 1) / n * length_or_radius, [math.cos(h), math.sin(h)])
            pts.extend(p + steps)
        else:                                               # arc: walk around its center
            r = length_or_radius
            side = 1.0 if turn > 0 else -1.0                # center to the left (CCW) or right
            center = p + side * r * np.array([-math.sin(h), math.cos(h)])
            n = max(1, int(round(abs(turn) * r / ds)))
            ang = (h - side * math.pi / 2) + np.arange(1, n + 1) / n * turn
            pts.extend(np.column_stack([center[0] + r * np.cos(ang), center[1] + r * np.sin(ang)]))
            h += turn
        p = pts[-1]
    return np.array(pts[:-1])                               # the last point repeats the first


def _rounded_rectangle(width, height, corner_radius):
    """A rectangle with rounded corners, centered on (0, 0), width along x, height along y.

    The corners are quarter circles because a true corner has infinite curvature: the robot
    would have to stop there to follow it exactly. Starts in the middle of the bottom edge and
    goes counter-clockwise."""
    hx, hy = width / 2.0, height / 2.0
    rc = min(max(corner_radius, 0.01), hx, hy)
    ex, ey = hx - rc, hy - rc                           # corner-circle centers
    centers = [(ex, -ey), (ex, ey), (-ex, ey), (-ex, -ey)]
    pts = [np.column_stack([np.linspace(0, ex, 50), np.full(50, -hy)])]
    for k, (ox, oy) in enumerate(centers):
        a = np.linspace(-math.pi / 2 + k * math.pi / 2, k * math.pi / 2, 40)
        pts.append(np.column_stack([ox + rc * np.cos(a), oy + rc * np.sin(a)]))
        if k < 3:                                       # the straight edge to the next corner
            nx, ny = centers[k + 1]
            p0 = np.array([ox + rc * math.cos(k * math.pi / 2), oy + rc * math.sin(k * math.pi / 2)])
            p1 = np.array([nx + rc * math.cos(k * math.pi / 2), ny + rc * math.sin(k * math.pi / 2)])
            n = max(2, int(80 * np.linalg.norm(p1 - p0) / max(width, height)) + 2)
            pts.append(p0 + np.outer(np.linspace(0, 1, n), p1 - p0))
    pts.append(np.column_stack([np.linspace(-ex, 0, 50), np.full(50, -hy)]))
    return _dedupe(np.vstack(pts))[:-1]                 # drop the repeated start point


def _dedupe(pts, eps=1e-6):
    keep = np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > eps]
    return pts[keep]


# ---- the path ------------------------------------------------------------------------------

class Path(object):

    def __init__(self, points, closed=False, smoothing=0.0, speed=0.3, accel=0.3, laps=1,
                 end_hold_s=2.0, ds=0.005, name="path", spline=True):
        """points: Nx2 waypoints (m, world frame). closed: the path returns to its start.
        smoothing: 0 = pass through every point; larger = smoother, may cut corners (m^2 per point).
        speed (m/s): along the path. accel (m/s^2): speeding up at the start, braking at the end.
        laps: times around a closed path. end_hold_s: how long the robot holds the end point.
        spline: False = use the points as they are (presets, which are already dense and exact)."""
        self.name = name
        self.closed = bool(closed)
        self.speed, self.accel = float(speed), float(accel)
        if self.speed <= 0 or self.accel <= 0:
            raise ValueError("speed and accel must be positive")
        self.laps = max(1, int(laps)) if self.closed else 1
        self.end_hold_s = float(end_hold_s)
        self.waypoints = _dedupe(np.asarray(points, dtype=float).reshape(-1, 2))
        if len(self.waypoints) < 2:
            raise ValueError("a path needs at least 2 distinct points")

        if spline:
            lap = self._smooth(self.waypoints, self.closed, float(smoothing))  # dense, one lap
        else:
            lap = np.vstack([self.waypoints, self.waypoints[:1]]) if self.closed else self.waypoints
        self.lap_xy = _resample(lap, ds)                                      # one lap, even ds
        xy = self.lap_xy
        if self.closed:
            xy = np.vstack([np.tile(xy[:-1], (self.laps, 1)), xy[:1]])
        self.xy = xy
        seg = np.hypot(*np.diff(xy, axis=0).T)
        self.s = np.r_[0.0, np.cumsum(seg)]
        self.ds = float(np.mean(seg))
        self.length = float(self.s[-1])
        d = np.gradient(xy, self.s, axis=0)
        self.psi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))      # direction of travel, continuous
        # Braking: the fastest speed from which the robot can still stop at the end.
        remaining = self.length - self.s
        self.v_brake = np.minimum(self.speed, np.sqrt(2.0 * self.accel * remaining))
        # Rough time along the path (speed up, cruise, brake): only for the run's time limit.
        ramp = self.speed / self.accel
        self.duration = self.length / self.speed + ramp
        self._settings = dict(smoothing=smoothing, speed=speed, accel=accel, laps=laps,
                              end_hold_s=end_hold_s, ds=ds)

    @staticmethod
    def _smooth(pts, closed, smoothing):
        """Dense points along a smooth curve through (or near) pts."""
        if len(pts) == 2 and not closed:
            return np.linspace(pts[0], pts[1], 200)
        from scipy.interpolate import splev, splprep
        p = np.vstack([pts, pts[:1]]) if closed else pts
        k = min(3, len(p) - 1 - (1 if closed else 0))
        if k < 1:
            return np.linspace(p[0], p[-1], 200)
        # splprep's s is the total allowed squared deviation, so scale by the point count.
        tck, _ = splprep([p[:, 0], p[:, 1]], s=smoothing * len(p), per=1 if closed else 0, k=k)
        u = np.linspace(0, 1, max(2000, 20 * len(p)))
        x, y = splev(u, tck)
        return np.column_stack([x, y])

    @classmethod
    def from_spec(cls, spec, cfg, **overrides):
        """spec: a preset name ('square') or a path file ('paths/my_path.yaml').
        cfg: config/path.yaml contents. overrides: replace any setting (speed=0.3, ...)."""
        import yaml
        settings = {k: cfg[k] for k in ("speed", "accel", "laps", "end_hold_s", "smoothing")
                    if k in cfg}
        if spec in PRESETS:
            pts, closed = preset_points(spec, cfg.get("presets", {}))
            settings["smoothing"] = 0.0
            settings["spline"] = spec == "line"   # presets are already dense and exact
            name = spec
        else:
            with open(spec) as f:
                data = yaml.safe_load(f)
            pts, closed = np.array(data["points"], dtype=float), bool(data.get("closed", False))
            for k in PATH_FILE_KEYS:
                if k in data:
                    settings[k] = data[k]
            name = data.get("name") or spec.rsplit("/", 1)[-1].replace(".yaml", "")
        settings.update({k: v for k, v in overrides.items() if v is not None})
        return cls(pts, closed=closed, name=name, **settings)

    # ---- starting from anywhere --------------------------------------------------------

    def nearest_index(self, x, y):
        """Index into lap_xy of the path point closest to (x, y)."""
        return int(np.argmin((self.lap_xy[:, 0] - x) ** 2 + (self.lap_xy[:, 1] - y) ** 2))

    def starting_near(self, x, y):
        """The path a robot at (x, y) should follow: a closed path re-ordered to start at its
        point nearest the robot (same loop, same laps), so no time is wasted driving to the
        "official" start; an open path unchanged (all of the drawing gets driven)."""
        if not self.closed:
            return self
        k = self.nearest_index(x, y)
        lap = self.lap_xy[:-1]                  # the last point repeats the first
        new = Path(np.vstack([lap[k:], lap[:k]]), closed=True, spline=False, name=self.name,
                   **self._settings)
        new.waypoints = self.waypoints          # keep the drawing's own points for display
        return new

    def entry_point(self, offset=0.0):
        """Where a run starts following: the first sample, moved `offset` m to the LEFT of the
        direction of travel (negative: right). A nonzero offset starts the run with a
        cross-track step (the Ziegler-Nichols test, path.yaml entry.offset)."""
        c, s = math.cos(self.psi[0]), math.sin(self.psi[0])
        return np.array([self.xy[0, 0] - offset * s, self.xy[0, 1] + offset * c])

    # ---- geometry helpers -----------------------------------------------------------------

    def distance_to_path(self, x, y):
        """Shortest distance from each point (x, y) to the path (one lap): the CROSS-TRACK
        error, i.e. how far off the drawn line the robot is.

        Find the nearest sample, then measure to the line SEGMENTS on either side of it
        (projecting onto each), so the answer doesn't depend on how far apart samples are."""
        x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
        ref = self.lap_xy[::2]                  # ~1 cm apart
        n = len(ref)
        out = np.empty(len(x))
        for i in range(0, len(x), 500):         # chunks keep memory small on the Jetson
            px, py = x[i:i + 500], y[i:i + 500]
            d2 = (px[:, None] - ref[None, :, 0]) ** 2 + (py[:, None] - ref[None, :, 1]) ** 2
            k = np.argmin(d2, axis=1)
            best = np.sqrt(d2[np.arange(len(k)), k])
            for a, b in ((k - 1, k), (k, k + 1)):          # segment before and after
                a, b = np.clip(a, 0, n - 1), np.clip(b, 0, n - 1)
                ax_, ay_ = ref[a, 0], ref[a, 1]
                dx, dy = ref[b, 0] - ax_, ref[b, 1] - ay_
                L2 = dx * dx + dy * dy
                u = np.where(L2 > 0, ((px - ax_) * dx + (py - ay_) * dy) / np.maximum(L2, 1e-12), 0.0)
                u = np.clip(u, 0.0, 1.0)
                best = np.minimum(best, np.hypot(px - (ax_ + u * dx), py - (ay_ + u * dy)))
            out[i:i + 500] = best
        return out

    def check_bounds(self, x_min, x_max, y_min, y_max, margin=0.0):
        """Return a message if any part of the path is outside the box (shrunk by margin)."""
        lo = self.xy.min(axis=0)
        hi = self.xy.max(axis=0)
        if lo[0] < x_min + margin or hi[0] > x_max - margin or \
                lo[1] < y_min + margin or hi[1] > y_max - margin:
            return ("path spans x %.2f..%.2f, y %.2f..%.2f m; allowed %.2f..%.2f, %.2f..%.2f"
                    % (lo[0], hi[0], lo[1], hi[1], x_min + margin, x_max - margin,
                       y_min + margin, y_max - margin))
        return None

    def to_dict(self, max_points=600):
        """A light summary for the web page and the run logs (decimated samples)."""
        step = max(1, len(self.lap_xy) // max_points)
        return {"name": self.name, "closed": self.closed, "laps": self.laps,
                "speed": self.speed, "accel": self.accel,
                "length_m": self.length, "duration_s": self.duration,
                "xy": np.round(self.lap_xy[::step], 4).tolist(),
                "waypoints": np.round(self.waypoints, 4).tolist()}


def _resample(pts, ds):
    """Points every ds meters along the polyline pts (linear interpolation)."""
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    n = max(2, int(math.ceil(s[-1] / ds)) + 1)
    s_new = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(s_new, s, pts[:, 0]), np.interp(s_new, s, pts[:, 1])])
