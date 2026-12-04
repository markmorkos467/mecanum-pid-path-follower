"""Following a path by its closest point: where am I on the path, and which way is "along"?

Every control step (no clock, no look-ahead):
  1. "Where am I on the road?"  Find the path sample CLOSEST to the robot (index k, arc length
     s). Only a short stretch around the last answer is searched (path.yaml search_back /
     search_ahead), so the robot can't jump to another part of the path where it crosses itself
     (a figure 8) or comes close to itself.
  2. The road frame at that point:  t = the path's direction (tangent),  n = t turned 90 deg to
     the LEFT (normal).
  3. Cross-track error:  e_ct = (p_closest - p_robot) . n, the signed distance to the path's
     tangent line. + means the path is to the robot's left. This is the one number the PID
     sees (control/position_pid.py), and the PID pushes the robot along n.
  4. Speed along t: path.yaml `speed`, ramped up from rest at `accel`, and never above the
     path's braking limit, which brings it to rest at the end (reference/path.py v_brake).
     The speed doesn't depend on the error, so a gain change never changes how fast the robot
     goes, only how well it steers.

The run goes through three modes:
  entry  drive straight to the entry point (path.yaml `entry`): the nearest point of a closed
         path, the first point of an open one, optionally offset sideways (the Ziegler-Nichols
         test starts with a known cross-track step this way).
  path   the steps above.
  end    within end_radius of the end: the target is the end point itself; the PID holds the
         robot there (x and y) for the path's end_hold_s, then the run is finished.

On a curve, the robot always drives along the tangent where it IS, so every turn has to come
from the feedback: the path bends away, e_ct grows, the PID pushes. There is no feedforward of
the path's shape; that is the price of the simple design, and it shows the PID's limits well.
"""
import math

import numpy as np

ENTRY, PATH, END = "entry", "path", "end"
MODE_CODE = {ENTRY: 0, PATH: 1, END: 2}     # for the numeric run log


class Reference(object):
    """What the tracker tells the controller this step."""

    __slots__ = ("mode", "target", "t", "n", "e_ct", "v", "s")

    def __init__(self, mode, target, t=(1.0, 0.0), n=(0.0, 1.0), e_ct=float("nan"), v=0.0,
                 s=float("nan")):
        self.mode = mode          # ENTRY, PATH or END
        self.target = target      # (x, y): the closest path point / the entry point / the end
        self.t = t                # unit tangent (direction of travel) at the closest point
        self.n = n                # unit normal, to the left of t
        self.e_ct = e_ct          # signed cross-track error, m (path mode only)
        self.v = v                # speed along t, m/s (path mode only)
        self.s = s                # arc length of the closest point, m


class PathTracker(object):

    def __init__(self, path, search_back=0.05, search_ahead=0.30, end_radius=0.03,
                 entry_radius=0.02, entry_offset=0.0, min_speed=0.0):
        """path: a reference.path.Path (already re-ordered with starting_near, if wanted).
        end_radius: switch to holding the end point this close to it (m).
        entry_radius: switch from entry to path following this close to the entry point (m).
        entry_offset: enter this far to the left (+) / right (-) of the path (m).
        min_speed: the speed along the path never drops below this (m/s), not even while
            braking for the end. The wheels are open loop and static friction stops them below
            ~0.10 m/s (measured), so braking all the way to 0 stalls the robot a few
            cm short of the end point. A floor just above that deadband lets it crawl the last
            centimeters to end_radius, where the PID takes over and holds the point.
            """
        self.path = path
        ds = path.ds
        self.back = max(1, int(round(search_back / ds)))
        self.ahead = max(2, int(round(search_ahead / ds)))
        self.end_radius = float(end_radius)
        self.min_speed = float(min_speed)
        self.entry_radius = float(entry_radius)
        self.entry = path.entry_point(entry_offset)
        self.reset()

    @classmethod
    def from_config(cls, path, cfg):
        """cfg: config/path.yaml contents."""
        e = cfg.get("entry", {})
        return cls(path, float(cfg.get("search_back", 0.05)), float(cfg.get("search_ahead", 0.30)),
                   entry_radius=float(e.get("radius", 0.02)),
                   entry_offset=float(e.get("offset", 0.0)),
                   min_speed=float(cfg.get("min_speed", 0.0)))

    def reset(self):
        self.mode = ENTRY
        self.k = 0                # index of the closest path sample
        self.v = 0.0              # speed command along the path (m/s), ramped
        self.t = 0.0              # time since start (s)
        self.t_path = None        # when path following began
        self.t_end = None         # when the end hold began
        self._stall = None        # (time, distance) for the entry stall check
        self.ref = None

    @property
    def finished(self):
        return self.t_end is not None and self.t - self.t_end >= self.path.end_hold_s

    def update(self, pose, dt):
        """pose: (x, y, theta). Returns this step's Reference."""
        self.t += dt
        x, y = float(pose[0]), float(pose[1])
        if self.mode == ENTRY:
            dist = math.hypot(self.entry[0] - x, self.entry[1] - y)
            if dist <= self.entry_radius or self._stalled(dist):
                self.mode, self.t_path = PATH, self.t
            else:
                self.ref = Reference(ENTRY, (float(self.entry[0]), float(self.entry[1])))
                return self.ref
        if self.mode == PATH:
            self.ref = self._follow(x, y, dt)
            if self.ref is not None:
                return self.ref
            self.mode, self.t_end = END, self.t
        p = self.path
        self.ref = Reference(END, (float(p.xy[-1, 0]), float(p.xy[-1, 1])), s=p.length)
        return self.ref

    def _stalled(self, dist):
        """Entry stuck short of the point: the motors' static friction (deadband) can stop a
        gentle P controller a centimeter or two away. Close enough (<10 cm) and no progress
        (<1 mm in 0.5 s): start anyway; the cross-track error starts wherever the robot is."""
        if self._stall is None or dist < self._stall[1] - 0.001:
            self._stall = (self.t, dist)
            return False
        return dist < 0.10 and self.t - self._stall[0] >= 0.5

    def _follow(self, x, y, dt):
        """Steps 1-4 of the module docstring. Returns None once the end is reached."""
        p = self.path
        n_samples = len(p.s)
        lo, hi = max(0, self.k - self.back), min(n_samples, self.k + self.ahead + 1)
        d2 = (p.xy[lo:hi, 0] - x) ** 2 + (p.xy[lo:hi, 1] - y) ** 2
        self.k = lo + int(np.argmin(d2))
        s = float(p.s[self.k])
        if p.length - s <= self.end_radius:
            return None
        psi = float(p.psi[self.k])
        tx, ty = math.cos(psi), math.sin(psi)
        nx, ny = -ty, tx
        px, py = float(p.xy[self.k, 0]), float(p.xy[self.k, 1])
        e_ct = (px - x) * nx + (py - y) * ny
        self.v = min(float(p.v_brake[self.k]), self.v + p.accel * dt)
        self.v = min(max(self.v, self.min_speed), p.speed)   # never into the friction deadband
        return Reference(PATH, (px, py), (tx, ty), (nx, ny), e_ct, self.v, s)

    @property
    def max_duration(self):
        """A safety cap on the run time (s): there is no timetable, so the run normally ends
        when the robot reaches the end; this only stops a run that never gets there."""
        return 10.0 + 1.5 * self.path.duration + self.path.end_hold_s

    def log_fields(self):
        r = self.ref
        if r is None:
            return {}
        return {"mode": MODE_CODE[r.mode], "e_ct": r.e_ct, "v_cmd": r.v, "s_near": r.s}
