"""Keyboard driving from the web page (the Drive panel on the Live page, web/drive.js): browser keys -> RoboClaw wheel speeds.

How it works:
  1. The page watches keydown/keyup, so it knows exactly which keys are HELD (a terminal can't
     tell; see teleop.py). Several at once work: W+A drives diagonally, W+Q curves.
  2. While driving is enabled, the page posts the held keys ~10 times a second, even when
     nothing changes. That stream is a DEAD-MAN SWITCH: if it stops for deadman_s (the tab
     lost focus, the laptop slept, Wi-Fi dropped), the robot stops.
  3. A thread here runs at rate_hz: held keys -> body velocity [vx, vy, omega] (teleop.yaml
     speeds x the speed slider) -> slew-rate limit (smooth starts and stops) -> inverse
     kinematics -> wheel speeds -> the RoboClaws as duty cycle (open loop, like the path runs).

The RoboClaw ports are opened only while driving is enabled, and EXCLUSIVELY (roboclaw.py), so
run_real.py and this can never drive at the same time. They are released when you click
Disable, after idle_release_s with no keys, or on any error.

There is no OptiTrack here: nothing keeps the robot inside the floor area; the driver must.
"""
import threading
import time

import numpy as np

from config import RobotParams, load_machine_config, load_yaml
from models.kinematics import MecanumKinematics, scale_to_limit
from teleop import KEY_DIRECTIONS, SCALE_MAX, SCALE_MIN, rate_limit


def keys_to_direction(keys):
    """Held keys -> unit body direction [vx, vy, omega]. Opposite keys cancel; each part is
    clipped to -1..1, so W+A is a diagonal at full forward AND full sideways speed (the wheel
    limit then scales it down if needed)."""
    d = np.zeros(3)
    for k in keys:
        if k in KEY_DIRECTIONS:
            d += KEY_DIRECTIONS[k]
    return np.clip(d, -1.0, 1.0)


class WebDrive(object):

    def __init__(self, actuator_factory=None, cfg=None, robot=None):
        """actuator_factory: () -> a WheelActuator (default: the two RoboClaws). For tests."""
        self.cfg = cfg or load_yaml("teleop")
        self.robot = robot or RobotParams.load()
        self.kin = MecanumKinematics.from_params(self.robot)
        self.speeds = np.array([self.cfg["speed_vx"], self.cfg["speed_vy"], self.cfg["speed_omega"]])
        self.accel_max = np.asarray(self.cfg["accel_max"], dtype=float)
        self.rate = float(self.cfg.get("rate_hz", 20))
        self.deadman = float(self.cfg.get("web_deadman_s", 0.4))
        self.idle_release = float(self.cfg.get("web_idle_release_s", 120))
        self._factory = actuator_factory or self._roboclaws
        self._lock = threading.Lock()
        self._thread = None
        self._running = False
        self.act = None
        self.keys = frozenset()
        self.scale = 1.0
        self.last_msg = 0.0          # time of the last key message (dead-man)
        self.last_key = 0.0          # time a drive key was last held (idle release)
        self.u = np.zeros(3)         # rate-limited body command being sent
        self.w = np.zeros(4)         # wheel speeds sent (rad/s)
        self.measured = np.full(4, np.nan)
        self.battery = None
        self.error = None

    @staticmethod
    def _roboclaws():
        from hardware.roboclaw_actuator import RoboClawWheelActuator
        return RoboClawWheelActuator.from_config(load_machine_config())

    # ---- called from the HTTP threads ---------------------------------------------------

    def enable(self):
        with self._lock:
            if self._running:
                return self.status()
            self.error = None
            try:
                self.act = self._factory()
            except Exception as e:                      # ports busy, boards off, ...
                self.act = None
                self.error = str(e)
                return self.status()
            now = time.monotonic()
            self.keys, self.u, self.last_msg, self.last_key = frozenset(), np.zeros(3), now, now
            self._running = True
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self.status()

    def disable(self, reason=None):
        with self._lock:
            self._running = False
            t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)
        with self._lock:
            self._thread = None
            if reason:
                self.error = reason
        return self.status()

    def command(self, keys, scale=None, stop=False):
        """The page's held keys (iterable of 'w','a',...). stop: zero now, skipping the ramp."""
        with self._lock:
            now = time.monotonic()
            self.keys = frozenset(k for k in keys if k in KEY_DIRECTIONS)
            if scale is not None:
                self.scale = float(min(SCALE_MAX, max(SCALE_MIN, scale)))
            if stop:
                self.keys, self.u = frozenset(), np.zeros(3)
            self.last_msg = now
            if self.keys:
                self.last_key = now
        return self.status()

    def status(self):
        def f(a):
            return [None if not np.isfinite(v) else round(float(v), 3) for v in a]
        return {"enabled": self._running, "keys": sorted(self.keys), "scale": self.scale,
                "u": f(self.u), "w_cmd": f(self.w), "w_meas": f(self.measured),
                "battery": self.battery, "error": self.error,
                "speeds": self.speeds.tolist(), "deadman_s": self.deadman,
                "idle_release_s": self.idle_release}

    # ---- the drive thread -----------------------------------------------------------------

    def _run(self):
        dt = 1.0 / self.rate
        next_t = time.monotonic()
        last_batt = 0.0
        reason = None
        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                    now = time.monotonic()
                    if now - self.last_msg > self.deadman:
                        self.keys = frozenset()          # dead-man: no messages, no motion
                    if now - self.last_key > self.idle_release:
                        reason = "released the motors after %.0f s without keys" % self.idle_release
                        break
                    target = self.scale * self.speeds * keys_to_direction(self.keys)
                    self.u = rate_limit(self.u, target, self.accel_max, dt)
                    u = self.u.copy()
                w = scale_to_limit(self.kin.inverse(u), self.robot.wheel_speed_max)
                self.act.send(w)                # also reads the measured speeds back
                self.w = w
                self.measured = getattr(self.act, "measured", np.full(4, np.nan))
                if now - last_batt > 1.0 and hasattr(self.act, "read_battery"):
                    last_batt = now
                    volts = [v for v in self.act.read_battery().values() if v == v]   # drop nan
                    if volts:
                        self.battery = round(min(volts), 1)
                next_t += dt
                time.sleep(max(0.0, next_t - time.monotonic()))
        except Exception as e:                  # a USB error, ...: stop and report it
            reason = "stopped: %s" % e
        finally:
            try:
                self.act.close()                # stops the motors, releases the ports
            except Exception:
                pass
            with self._lock:
                self.act = None
                self._running = False
                self.u, self.w, self.keys = np.zeros(3), np.zeros(4), frozenset()
                if reason:
                    self.error = reason
