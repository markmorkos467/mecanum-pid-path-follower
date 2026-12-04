"""The position controller: one PID gain set, no feedforward, no heading control.

Every control step (50 Hz), with the Reference from reference/tracker.py:

  path mode:   v_world = v * t  +  PID(e_ct) * n
                 t, n  the path's direction and its left normal at the closest point
                 v     the speed along the path (path.yaml), NOT from feedback
                 e_ct  the signed cross-track error; the PID pushes the robot back to the line
  end mode:    v_world = [PID_x(x_end - x), PID_y(y_end - y)]     (the same gains on x and y)
  entry mode:  v_world = entry_kp * (entry - p)   (a gentle P, path.yaml entry; not the tuned PID)

  omega = 0 always: the heading is not controlled. Whatever way the robot faces, the world
  velocity is rotated into the body frame by the MEASURED heading, so the robot still moves
  the right way; only the heading itself is left to drift (watch it in the plots).
  Then mecanum inverse kinematics -> 4 wheel speeds -> duty cycle to the RoboClaws (open loop).

Why one PID is enough: a mecanum robot moves in x and y independently, and position is the
integral of velocity, so sideways the plant is (nearly) an INTEGRATOR:  d(e_ct)/dt = -v_n.
  P on an integrator:  d(e)/dt = -Kp e  ->  the error decays with time constant 1/Kp.
  Delays (motor lag ~0.1 s, OptiTrack + Wi-Fi + serial) make a high Kp overshoot and finally
  oscillate: that gain is the "ultimate gain" Ku of the Ziegler-Nichols method
  (tuning/zn.py, scripts/zn_tune.py).
  I removes an error that persists: a steady drift (one slow wheel, a floor slope), and on a
  curve the outward drift from driving along a tangent that is always a moment old.
  D damps the oscillation that delays cause, and reacts as soon as the error starts to grow.

Switching between the path PID (one number, e_ct) and the x/y PIDs at the end is "bumpless":
the integral is handed over (projected onto x and y), so the I term doesn't jump.
"""
import math

import numpy as np

from models.kinematics import MecanumKinematics
from reference.tracker import END, ENTRY, PATH
from .pid import PID


class PositionController(object):

    def __init__(self, robot, cfg, entry_cfg=None):
        """robot: config.RobotParams. cfg: config/pid.yaml contents. entry_cfg: path.yaml entry."""
        self.kin = MecanumKinematics.from_params(robot)
        self.w_max = robot.wheel_speed_max
        self.dt = 1.0 / float(cfg.get("rate_hz", 50.0))
        self.out_limit = float(cfg.get("out_limit", float("inf")))
        self.pid_ct = PID.from_config(cfg)     # path mode: the cross-track error
        # End mode: the same gains on x and y, but WITHOUT a per-axis output limit: clipping
        # x and y separately would bend the direction (a target at 30 deg driven at 45 deg).
        # compute() limits the length of the (x, y) vector instead; i_limit still bounds I.
        point_cfg = dict(cfg, out_limit=None)
        self.pid_x = PID.from_config(point_cfg)
        self.pid_y = PID.from_config(point_cfg)
        e = entry_cfg or {}
        self.entry_kp = float(e.get("kp", 2.0))
        self.entry_speed = float(e.get("speed", 0.3))
        self.reset()

    def reset(self):
        for pid in (self.pid_ct, self.pid_x, self.pid_y):
            pid.reset()
        self.mode = None
        self.last_n = (0.0, 1.0)
        self._log = {}

    def compute(self, pose, ref):
        """pose: estimated [x, y, theta]. ref: a reference.tracker.Reference.
        Returns the body velocity command [vx, vy, omega] (omega = 0)."""
        x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
        if ref.mode != self.mode:
            self._switch(ref)
        nan = float("nan")
        log = dict.fromkeys(("p", "i", "d", "u_pid", "e_x", "e_y"), nan)
        if ref.mode == PATH:
            corr = self.pid_ct.update(ref.e_ct, self.dt)
            vx_w = ref.v * ref.t[0] + corr * ref.n[0]
            vy_w = ref.v * ref.t[1] + corr * ref.n[1]
            self.last_n = ref.n
            log.update(p=self.pid_ct.p, i=self.pid_ct.i, d=self.pid_ct.d, u_pid=corr)
        else:
            ex, ey = ref.target[0] - x, ref.target[1] - y
            if ref.mode == END:
                vx_w, vy_w = self.pid_x.update(ex, self.dt), self.pid_y.update(ey, self.dt)
                limit = self.out_limit
                # Report the terms along the error direction (one number each, like path mode).
                dist = math.hypot(ex, ey)
                ux, uy = (ex / dist, ey / dist) if dist > 1e-9 else (0.0, 0.0)
                log.update(p=self.pid_x.p * ux + self.pid_y.p * uy,
                           i=self.pid_x.i * ux + self.pid_y.i * uy,
                           d=self.pid_x.d * ux + self.pid_y.d * uy)
            else:
                vx_w, vy_w = self.entry_kp * ex, self.entry_kp * ey
                limit = self.entry_speed
            # Limit the LENGTH of the velocity vector, not x and y separately: clipping each
            # axis on its own would bend the direction of travel.
            speed = math.hypot(vx_w, vy_w)
            if speed > limit:
                vx_w, vy_w = vx_w * limit / speed, vy_w * limit / speed
            log.update(e_x=ex, e_y=ey, u_pid=math.hypot(vx_w, vy_w))

        # World -> body frame, using where the robot is ACTUALLY facing.
        c, s = math.cos(th), math.sin(th)
        u = np.array([c * vx_w + s * vy_w, -s * vx_w + c * vy_w, 0.0])
        self._log = log
        return u

    def _switch(self, ref):
        """Mode change: hand the integral over so the I term continues smoothly."""
        if ref.mode == PATH:
            self.pid_ct.reset()             # entry used no integral
        elif ref.mode == END and self.mode == PATH:
            i_ct, (nx, ny) = self.pid_ct.integral, self.last_n
            for pid, share in ((self.pid_x, nx), (self.pid_y, ny)):
                pid.reset()
                pid.integral = i_ct * share  # the I push was along n; split it into x and y
        elif ref.mode in (END, ENTRY):
            self.pid_x.reset()
            self.pid_y.reset()
        self.mode = ref.mode

    def log_fields(self):
        """Extra columns for the run log: the PID's P, I and D terms (m/s) for the tuning plots."""
        return self._log
