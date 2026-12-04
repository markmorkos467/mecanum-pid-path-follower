"""WheelActuator for the robot: wheel speeds (rad/s) -> two RoboClaw 2x7A controllers.

The control loop only calls send([w_fl, w_fr, w_bl, w_br]) in rad/s (see interfaces.py). This
class turns those into RoboClaw commands, following config/roboclaw.yaml:

  - which controller and which motor channel (M1/M2) drives each wheel (`controllers`),
  - `invert`: a per-wheel sign flip, so that +speed always rolls the robot forward
    (the left and right motors are mirror images, so one side spins "backward" for forward),
  - OPEN LOOP duty cycle: duty = speed / top speed, where top speed is QPPS converted to rad/s
    (38.4 rad/s). Simple, needs no wheel-speed gains, but the real speed depends on the load
    and the battery; the position PID corrects what is left. (The RoboClaws' own velocity PI,
    the "speed" command, is not used in this project.)

Unit conversion (one place, so it can't be done wrong twice):
    counts/s = rad/s * counts_per_rev / (2 pi)          (360 counts per wheel turn here)

After each command it also READS the measured wheel speeds from the encoders: every run log
shows command vs measured speed for each wheel, and the estimator dead-reckons with them when
an OptiTrack frame is missing.
"""
import math

import numpy as np

from config import load_machine_config, load_yaml
from interfaces import WheelActuator
from .roboclaw import RoboClaw

WHEELS = ("fl", "fr", "bl", "br")


class RoboClawWheelActuator(WheelActuator):

    def __init__(self, controllers, cfg, read_back=True):
        """controllers: {"front": RoboClaw, "rear": RoboClaw}. cfg: the contents of roboclaw.yaml."""
        self.controllers = controllers
        self.counts_per_rad = float(cfg["encoder_counts_per_rev"]) / (2.0 * math.pi)
        self.qpps = float(cfg["qpps"])
        self.top_speed = self.qpps / self.counts_per_rad      # rad/s at 100% duty
        self.read_back = read_back

        # For each wheel: (controller name, channel 1 or 2, sign).
        invert = cfg.get("invert", {})
        self.where = {}
        for name, c in cfg["controllers"].items():
            for ch in (1, 2):
                wheel = c["m%d" % ch]
                self.where[wheel] = (name, ch, -1.0 if invert.get(wheel, False) else 1.0)
        if sorted(self.where) != sorted(WHEELS):
            raise ValueError("roboclaw.yaml: controllers must assign each of fl, fr, bl, br once")

        self.last_command = np.zeros(4)   # what we sent, in rad/s (wheel frame: + = forward)
        self.measured = np.zeros(4)       # what the encoders said, rad/s (nan if a read failed)

    @classmethod
    def from_config(cls, machine=None, read_back=True, cfg=None):
        cfg = cfg or load_yaml("roboclaw")
        machine = machine or load_machine_config()
        baud = int(machine.get("roboclaw_baud", 38400))
        controllers = {}
        try:
            for name, c in cfg["controllers"].items():
                controllers[name] = RoboClaw.open(machine["roboclaw_%s_port" % name],
                                                  int(c["address"]), baud)
            act = cls(controllers, cfg, read_back)
            for rc in controllers.values():
                rc.set_serial_timeout(float(cfg.get("serial_timeout_s", 0.2)))
        except Exception:
            for rc in controllers.values():     # don't leave a port open (and locked)
                rc.close()
            raise
        return act

    # ---- conversion helpers (also used by scripts/roboclaw_test.py) --------------------

    def _per_controller(self, values):
        """Wheel-order values -> {controller: [M1 value, M2 value]}, with the invert signs applied."""
        out = {name: [0.0, 0.0] for name in self.controllers}
        for i, wheel in enumerate(WHEELS):
            name, ch, sign = self.where[wheel]
            out[name][ch - 1] = sign * values[i]
        return out

    # ---- WheelActuator ---------------------------------------------------------------

    def send(self, wheel_speeds):
        w = np.asarray(wheel_speeds, dtype=float)
        self.last_command = w.copy()
        for name, (m1, m2) in self._per_controller(w).items():
            rc = self.controllers[name]
            rc.duty(m1 / self.top_speed, m2 / self.top_speed)
        if self.read_back:
            self.measured = self.read_speeds()

    def send_duty(self, duties):
        """Open-loop duty (-1..1) per wheel, in wheel order. For tests and identification."""
        for name, (m1, m2) in self._per_controller(duties).items():
            self.controllers[name].duty(m1, m2)

    def read_speeds(self):
        """Measured wheel speeds in rad/s, wheel order, + = rolling forward."""
        out = np.full(4, np.nan)
        for i, wheel in enumerate(WHEELS):
            name, ch, sign = self.where[wheel]
            try:
                out[i] = sign * self.controllers[name].read_speed(ch) / self.counts_per_rad
            except IOError:
                pass   # a missed read only costs one log sample; never stop driving for it
        return out

    def read_currents(self):
        """Motor current of each wheel in amps (wheel order, magnitude; nan if a read failed).

        One read per RoboClaw gives both of its channels. The magnitude only: the sign the
        RoboClaw reports depends on the motor's wiring, and for "how hard is this motor working"
        we only need the size."""
        out = np.full(4, np.nan)
        for name, rc in self.controllers.items():
            try:
                m = rc.read_currents()
            except IOError:
                continue
            for i, wheel in enumerate(WHEELS):
                w_name, ch, _sign = self.where[wheel]
                if w_name == name:
                    out[i] = abs(m[ch - 1])
        return out

    def read_battery(self):
        """Main (motor) battery voltage seen by each RoboClaw, {"front": V, "rear": V}
        (nan if a read failed). Both sit on the same battery, so they should agree within
        ~0.1 V; under load the voltage dips (the battery's internal resistance), and a dip
        that crosses roboclaw.yaml main_battery_min_v makes the RoboClaw cut its motors.
        """
        out = {}
        for name, rc in self.controllers.items():
            try:
                out[name] = rc.read_main_battery()
            except IOError:
                out[name] = float("nan")
        return out

    def read_encoders(self):
        """Encoder counts per wheel (with the invert signs, so + = forward)."""
        out = []
        for wheel in WHEELS:
            name, ch, sign = self.where[wheel]
            out.append(int(sign * self.controllers[name].read_encoder(ch)))
        return out

    def stop(self):
        for rc in self.controllers.values():
            try:
                rc.stop()
            except IOError:
                pass   # still try the other controller; its serial timeout is the backup
        self.last_command = np.zeros(4)

    def close(self):
        self.stop()
        for rc in self.controllers.values():
            rc.close()
