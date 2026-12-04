"""State estimator: heading unwrapping and dead reckoning through OptiTrack dropouts.

1. HEADING UNWRAP. OptiTrack reports theta in (-pi, pi], so a robot that slowly turns past
   180 deg would see its heading jump from +pi to -pi. The estimator keeps a continuous theta
   that just keeps growing (e.g. 7.5 rad after one and a bit turns). See utils/angles.py.

2. DROPOUTS. If a frame is missing (markers hidden, a Wi-Fi hiccup), the estimator predicts
   the pose by integrating the velocity ("dead reckoning") and reports how long it's been
   since a real frame. loop.py stops the robot if that gets too long (safety.yaml
   max_stale_time). The velocity it integrates is, in order of preference:
     - the MEASURED wheel speeds from the RoboClaw encoders, turned into a body velocity with
       the forward kinematics. This is what the wheels really did, so it already contains the
       motor lag, battery sag and wheel-to-wheel differences (which matter with open-loop
       wheels). It can't see the wheels SLIPPING on the floor (the encoder counts
       the wheel, not the ground), which is why it's only trusted for a fraction of a second.
     - otherwise (the simulator, or a failed encoder read) the last COMMAND. Open loop, the
       wheels run ~10% slower than commanded, so this is the less accurate guess.

POSE FILTERING: OptiTrack is accurate to well under a millimeter, and any low-pass filter adds
lag, which hurts control more than the noise does. So the measured pose is used as-is (a Kalman
filter would be the next step if noise ever mattered).
"""
from typing import NamedTuple

import numpy as np

from models.kinematics import step
from utils.angles import unwrap_near


class StateEstimate(NamedTuple):
    x: np.ndarray        # [x, y, theta]; theta continuous (unwrapped)
    stale_time: float    # seconds since the last new OptiTrack frame (0 if this step had one)
    fresh: bool          # True if this step used a new measurement


class Estimator(object):

    def __init__(self, dt):
        self.dt = float(dt)
        self.reset()

    def reset(self):
        self.x = None                 # current estimate (None until the first frame)
        self.stale_time = 0.0
        self._last_meas_t = None

    def update(self, meas, u_applied, u_measured=None):
        """Process one control step.

        meas       : interfaces.PoseMeasurement, or None if nothing was received
        u_applied  : the body command that was active since the previous update
        u_measured : the body velocity measured by the wheel encoders [vx, vy, omega],
                     or None if there is none (sim, failed read). Used for dead reckoning.
        Returns a StateEstimate, or None if no frame has ever been received.
        """
        is_new = meas is not None and (self._last_meas_t is None or meas.t > self._last_meas_t)
        if is_new:
            theta = meas.theta if self.x is None else unwrap_near(meas.theta, self.x[2])
            self.x = np.array([meas.x, meas.y, theta])
            self._last_meas_t = meas.t
            self.stale_time = 0.0
        else:
            if self.x is None:
                return None
            # No new frame: dead-reckon, from the encoders if we have them.
            u = u_measured if u_measured is not None else u_applied
            self.x = step(self.x, u, self.dt)
            self.stale_time += self.dt
        return StateEstimate(x=self.x.copy(), stale_time=self.stale_time, fresh=is_new)
