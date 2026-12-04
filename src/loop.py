"""The control loop: read pose -> estimate -> check safety -> tracker -> PID -> wheels -> log.

ControlLoop.step() performs ONE control step. Who calls it, and when, depends on the setting:
  - Simulation (sim/runner.py) calls it in a plain for-loop, as fast as the computer
    allows, advancing the simulated robot by dt between calls.
  - The real robot uses run_realtime() below, which calls it exactly every dt
    seconds of wall-clock time.

One step:
  1. pose from OptiTrack (or dead reckoning if the frame is missing: estimation/estimator.py)
  2. safety checks
  3. reference/tracker.py: where the robot is on the path -> mode, cross-track error, speed
  4. control/position_pid.py: -> body velocity [vx, vy, 0]
  5. mecanum inverse kinematics -> 4 wheel speeds, all scaled down together if one is too fast
  6. the actuator (RoboClaws: duty cycle, open loop; or the simulated motors)

SAFETY is layered: if any single layer fails, another one still stops the robot.
  1. Here: stop if OptiTrack goes stale or the robot nears the workspace edge.
  2. run_realtime(): a try/finally stops the motors on ANY exit, including Ctrl+C and crashes.
  3. The RoboClaws stop the motors if no command arrives for 0.2 s (their serial timeout),
     which covers the case where this whole program freezes or the USB cable is unplugged.
"""
import time

import numpy as np

from models.kinematics import scale_to_limit
from utils.angles import wrap_to_pi


class SafetyConfig(object):
    """Hard limits, from config/safety.yaml."""

    def __init__(self, cfg):
        m = float(cfg["stop_margin"])
        self.x_min, self.x_max = cfg["x_min"] + m, cfg["x_max"] - m
        self.y_min, self.y_max = cfg["y_min"] + m, cfg["y_max"] - m
        self.max_stale_time = float(cfg["max_stale_time"])


class ControlLoop(object):

    def __init__(self, pose_source, actuator, tracker, controller, estimator, safety,
                 logger=None, extra_log=None, on_step=None):
        """tracker: reference/tracker.py PathTracker. controller: control/position_pid.py.
        extra_log: optional function returning a dict of extra values to log each step
        (the simulator uses it to record the TRUE pose, which a real robot can't know).
        on_step: optional function called with each step's logged values (live telemetry)."""
        self.pose_source = pose_source
        self.actuator = actuator
        self.tracker = tracker
        self.controller = controller
        self.estimator = estimator
        self.safety = safety
        self.logger = logger
        self.extra_log = extra_log
        self.on_step = on_step
        self.kin = controller.kin
        self.dt = controller.dt
        self.u_applied = np.zeros(3)
        self.theta0 = 0.0            # heading at the start: the drift is measured from it
        self.stop_reason = None
        self.done = False            # True when the path finished (not a safety stop)

    def try_start(self, t):
        """Try to start the run at time t. Returns False if there's no pose yet (just try again)."""
        meas = self.pose_source.read()
        if meas is None:
            return False
        self.estimator.reset()
        est = self.estimator.update(meas, np.zeros(3))
        self.theta0 = float(est.x[2])
        self.tracker.reset()
        self.controller.reset()
        self.u_applied = np.zeros(3)
        self.stop_reason = None
        self.done = False
        return True

    def step(self, t):
        """Run one control step at time t. Returns False if the robot was stopped or is done."""
        meas = self.pose_source.read()
        est = self.estimator.update(meas, self.u_applied, self._measured_body_velocity())

        reason = self._safety_problem(est)
        if reason:
            self.stop(reason)
            return False

        ref = self.tracker.update(est.x, self.dt)
        u = self.controller.compute(est.x, ref)
        wheels = scale_to_limit(self.kin.inverse(u), self.controller.w_max)
        self.actuator.send(wheels)
        self.u_applied = self.kin.forward(wheels)

        if self.logger is not None or self.on_step is not None:
            fields = dict(
                t=t,
                x=est.x[0], y=est.x[1], theta=wrap_to_pi(est.x[2]),
                x_ref=ref.target[0], y_ref=ref.target[1], theta_ref=wrap_to_pi(self.theta0),
                vx=self.u_applied[0], vy=self.u_applied[1], omega=self.u_applied[2],
                w_fl=wheels[0], w_fr=wheels[1], w_bl=wheels[2], w_br=wheels[3],
                fresh=float(est.fresh), stale_ms=1000.0 * est.stale_time,
            )
            fields.update(self.tracker.log_fields())
            fields.update(self.controller.log_fields())
            if self.extra_log is not None:
                fields.update(self.extra_log())
            if self.logger is not None:
                self.logger.log(**fields)
            if self.on_step is not None:
                self.on_step(fields)
        # The path is done (reached the end and held there): end the run normally.
        if self.tracker.finished:
            self.done = True
            self.actuator.stop()
            return False
        return True

    def _measured_body_velocity(self):
        """Body velocity [vx, vy, omega] from the wheel speeds the encoders measured, or None.

        The RoboClaw actuator reads the wheel speeds right after each command and keeps them
        in `measured` (rad/s, nan if a read failed). The forward kinematics turn four wheel
        speeds into the robot's body velocity (a least-squares fit, since 4 wheels > 3 DOF).
        The estimator dead-reckons with this when an OptiTrack frame is missing. Actuators
        without encoders (the simulator) have no `measured`, and then the estimator falls
        back to the commanded velocity."""
        w = getattr(self.actuator, "measured", None)
        if w is None:
            return None
        w = np.asarray(w, dtype=float)
        if w.shape != (4,) or not np.all(np.isfinite(w)):
            return None          # one wheel unread: the other three can't fill in safely
        return self.kin.forward(w)

    def _safety_problem(self, est):
        """Return a description of what's wrong, or None if it's safe to continue."""
        if est is None:
            return "no OptiTrack pose received"
        if est.stale_time > self.safety.max_stale_time:
            return "OptiTrack frames stale for {:.2f} s".format(est.stale_time)
        x, y = est.x[0], est.x[1]
        s = self.safety
        if not (s.x_min <= x <= s.x_max and s.y_min <= y <= s.y_max):
            return "robot left the safe workspace at ({:.2f}, {:.2f})".format(x, y)
        return None

    def stop(self, reason):
        self.actuator.stop()
        self.u_applied = np.zeros(3)
        self.stop_reason = reason


def run_realtime(loop, duration, start_timeout=2.0):
    """Run the loop on the real robot at a fixed rate for `duration` seconds.

    Fixed-rate timing: instead of "sleep(dt)" after each step (which drifts, because the
    step itself takes time), we keep a schedule of tick times and sleep until the next
    one. If a step runs late (an "overrun"), we count it, and if we've fallen more than a
    whole step behind, we reset the schedule instead of rushing to catch up.
    time.monotonic() is used because it never jumps backward (unlike the wall clock,
    which network time sync can change).

    Returns the number of overruns.
    """
    dt = loop.dt
    t0 = time.monotonic()
    overruns = 0
    try:
        while not loop.try_start(time.monotonic() - t0):
            if time.monotonic() - t0 > start_timeout:
                raise RuntimeError("no OptiTrack pose within {} s".format(start_timeout))
            time.sleep(0.01)

        next_tick = time.monotonic()
        while True:
            t = time.monotonic() - t0
            if t > duration:
                break
            if not loop.step(t):
                if loop.stop_reason:
                    print("STOPPED:", loop.stop_reason)
                break
            next_tick += dt
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                overruns += 1
                if delay < -dt:
                    next_tick = time.monotonic()
    finally:
        # Runs no matter how the block above exits: normal end, Ctrl+C
        # (KeyboardInterrupt), or an exception. The motors ALWAYS get stopped.
        loop.actuator.stop()
    return overruns
