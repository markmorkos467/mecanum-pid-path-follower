"""Simulated mecanum robot, used as the stand-in for the real one.

It is deliberately NOT identical to the model the controller uses (see config/sim.yaml):
  - each wheel spins a bit slower than commanded (wheel_gain): the wheels run open loop
  - static friction: small commands don't turn a wheel at all (deadband)
  - wheel radius and geometry are a few % off
  - motors take time to spin up (first-order lag, time constant tau)
  - commands arrive late (command_latency)
  - the motors have a hard speed limit
  - OptiTrack poses are noisy and occasionally missing

First-order lag: the actual wheel speed w chases the target like
    dw/dt = (target - w) / tau
Over one substep h, the exact solution closes a fraction (1 - exp(-h/tau)) of the gap.
After tau seconds the wheel has reached ~63% of a step change.
"""
import collections
import math

import numpy as np

from interfaces import PoseMeasurement
from models.kinematics import MecanumKinematics, body_to_world
from utils.angles import wrap_to_pi


class MecanumPlant(object):

    def __init__(self, robot, sim_cfg, mismatch=True, noise=True, seed=0):
        """robot: config.RobotParams (the MODEL). sim_cfg: dict from sim.yaml.
        mismatch / noise: turn the imperfections on or off (both off = the "ideal" sim)."""
        mm = sim_cfg["mismatch"] if mismatch else {}
        self.wheel_gain = np.asarray(mm.get("wheel_gain", [1.0] * 4), dtype=float)
        r_true = robot.wheel_radius * mm.get("wheel_radius_scale", 1.0)
        L_scale = mm.get("track_scale", 1.0)
        # The TRUE kinematics of the simulated robot (the controller uses the nominal ones).
        self.kin_true = MecanumKinematics(r_true, robot.lx * L_scale, robot.ly * L_scale)
        self.tau = float(mm.get("motor_time_constant", 0.0))
        self.latency = float(mm.get("command_latency", 0.0))
        self.w_max_true = float(mm.get("wheel_speed_max_rad_s", np.inf))
        self.deadband = float(mm.get("deadband_rad_s", 0.0))

        self.noise_std = np.asarray(sim_cfg["pose_noise_std"], float) if noise else np.zeros(3)
        self.dropout_p = float(sim_cfg["dropout_probability"]) if noise else 0.0
        # Wi-Fi gaps: no frames for gap_s seconds, every gap_every_s seconds (0 = none).
        self.gap_s = float(sim_cfg.get("gap_s", 0.0)) if noise else 0.0
        self.gap_every_s = float(sim_cfg.get("gap_every_s", 0.0))
        self.substep = float(sim_cfg["substep"])
        # A seeded random generator makes every run with the same seed identical,
        # which is essential for debugging and tests.
        self.rng = np.random.RandomState(seed)

        p0 = sim_cfg["initial_pose"]
        self.x = np.array([p0["x"], p0["y"], math.radians(p0["theta_deg"])], dtype=float)
        self.t = 0.0
        self.w = np.zeros(4)                   # actual wheel speeds
        self._active_cmd = np.zeros(4)
        self._pending = collections.deque()    # (time it takes effect, command). Models latency.

    def command(self, wheel_speeds):
        cmd = np.clip(np.asarray(wheel_speeds, dtype=float), -self.w_max_true, self.w_max_true)
        self._pending.append((self.t + self.latency, cmd))

    def advance(self, duration):
        """Move simulated time forward by `duration` seconds, integrating in small substeps."""
        n = max(1, int(round(duration / self.substep)))
        h = duration / n
        blend = 1.0 - math.exp(-h / self.tau) if self.tau > 0 else 1.0
        for _ in range(n):
            # Commands whose latency has passed become active (1e-9 absorbs float rounding).
            while self._pending and self._pending[0][0] <= self.t + 1e-9:
                self._active_cmd = self._pending.popleft()[1]
            target = self.wheel_gain * self._deadzone(self._active_cmd)
            self.w += blend * (target - self.w)
            v_body = self.kin_true.forward(self.w)
            self.x = self.x + h * body_to_world(self.x[2], v_body)
            self.t += h

    def _deadzone(self, cmd):
        """Static friction: below the deadband the wheel doesn't turn; above it, the command
        loses the deadband (a motor needs some duty just to overcome friction)."""
        if self.deadband <= 0:
            return cmd
        return np.sign(cmd) * np.maximum(np.abs(cmd) - self.deadband, 0.0)

    def measure(self):
        """A simulated OptiTrack frame: true pose + noise, heading wrapped, sometimes missing."""
        if self.rng.rand() < self.dropout_p:
            return None
        if self.gap_s > 0 and self.gap_every_s > 0 and \
                (self.t % self.gap_every_s) > self.gap_every_s - self.gap_s:
            return None
        noisy = self.x + self.rng.normal(0.0, 1.0, 3) * self.noise_std
        return PoseMeasurement(float(noisy[0]), float(noisy[1]), float(wrap_to_pi(noisy[2])), self.t)
