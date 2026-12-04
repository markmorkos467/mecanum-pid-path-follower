"""A PID controller, written to be read, tuned, and plotted.

    u(t) = Kp * e(t)  +  Ki * integral(e dt)  +  Kd * de/dt          e = target - measured

What each term does (and what turning it up looks like in the plots):
  P  "push in proportion to the error now". More Kp: faster response, smaller error, but
     with delays in the loop (motor lag, mocap latency) too much Kp overshoots and oscillates.
  I  "push harder the longer an error has lasted". Removes steady errors that P alone
     leaves, e.g. a wheel that is a bit slow or a floor that isn't level. Too much Ki: slow
     oscillation and overshoot, because the integral keeps pushing after the error is gone.
  D  "push against the error changing", like a shock absorber: damps overshoot. It amplifies
     sensor noise (it differentiates), so it is low-pass filtered here.

Two practical details every real PID needs:
  Anti-windup: when the output hits its limit, the actuator can't do more, but the integral
    would keep growing ("winding up") and later cause a big overshoot. Here the integral
    simply stops growing while the output is saturated in the direction of the error.
  Angles: a heading error of 350 deg is really -10 deg. With wrap=True the error is wrapped
    into (-pi, pi], so the robot turns the short way.

Every term is stored (self.p, self.i, self.d) so the logs can show which term did what.
"""
import math

from utils.angles import wrap_to_pi


class PID(object):

    def __init__(self, kp=0.0, ki=0.0, kd=0.0, out_limit=float("inf"), i_limit=float("inf"),
                 d_filter_tau=0.0, wrap=False):
        """out_limit: |u| is clipped to this. i_limit: |Ki * integral| is clipped to this.
        d_filter_tau: time constant (s) of the low-pass filter on the D term (0 = no filter).
        wrap: treat the error as an angle (radians)."""
        self.kp, self.ki, self.kd = float(kp), float(ki), float(kd)
        self.out_limit = float(out_limit)
        self.i_limit = float(i_limit)
        self.d_filter_tau = float(d_filter_tau)
        self.wrap = bool(wrap)
        self.reset()

    @classmethod
    def from_config(cls, cfg, wrap=False):
        """cfg: a dict like {kp: 1.5, ki: 0, kd: 0, out_limit: 0.5, i_limit: 0.2, d_filter_tau: 0.05}."""
        get = lambda k, default: float(cfg.get(k, default)) if cfg.get(k) is not None else default
        return cls(get("kp", 0.0), get("ki", 0.0), get("kd", 0.0), get("out_limit", float("inf")),
                   get("i_limit", float("inf")), get("d_filter_tau", 0.0), wrap)

    def reset(self):
        self.integral = 0.0      # integral of the error (error * seconds)
        self.prev_error = None
        self.d_filtered = 0.0
        self.p = self.i = self.d = self.u = 0.0
        self.error = 0.0

    def update(self, error, dt):
        """Return the control output for this error. dt: seconds since the last update."""
        if self.wrap:
            error = wrap_to_pi(error)
        self.error = error

        # D: rate of change of the error, low-pass filtered. The filter is first order:
        # each step moves a fraction alpha of the way toward the new raw derivative.
        if self.prev_error is None or dt <= 0:
            raw_d = 0.0
        else:
            de = error - self.prev_error
            if self.wrap:
                de = wrap_to_pi(de)
            raw_d = de / dt
        alpha = 1.0 if self.d_filter_tau <= 0 else dt / (self.d_filter_tau + dt)
        self.d_filtered += alpha * (raw_d - self.d_filtered)
        self.prev_error = error

        self.p = self.kp * error
        self.d = self.kd * self.d_filtered

        # I with anti-windup: try integrating; keep it only if that doesn't push an already
        # saturated output further into saturation.
        new_integral = self.integral + error * dt
        i_try = self._clip(self.ki * new_integral, self.i_limit)
        u_try = self.p + i_try + self.d
        saturated = abs(u_try) > self.out_limit and (u_try * error > 0)
        if not saturated:
            self.integral = new_integral
            if self.ki > 0 and abs(self.ki * self.integral) > self.i_limit:
                self.integral = math.copysign(self.i_limit / self.ki, self.integral)
        self.i = self._clip(self.ki * self.integral, self.i_limit)

        self.u = self._clip(self.p + self.i + self.d, self.out_limit)
        return self.u

    @staticmethod
    def _clip(v, limit):
        return max(-limit, min(limit, v))
