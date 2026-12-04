"""Abstract interfaces between the control loop and the hardware.

loop.py only ever talks to a PoseSource and a WheelActuator. The simulator
(sim/sim_interfaces.py) and the real robot (OptiTrack + RoboClaw motor drivers)
each provide their own versions. So the EXACT same control code
runs in simulation and on the robot, and whatever works in sim is what runs on
hardware.
"""
import abc
from typing import NamedTuple, Optional

import numpy as np


class PoseMeasurement(NamedTuple):
    x: float       # m, world frame
    y: float       # m, world frame
    theta: float   # rad, may be wrapped to (-pi, pi]; the estimator unwraps it
    t: float       # s, time the pose was captured (used to detect repeated/stale frames)


class PoseSource(abc.ABC):

    @abc.abstractmethod
    def read(self):
        # type: () -> Optional[PoseMeasurement]
        """Return the newest pose, or None if nothing is available.

        Returning the same frame twice is fine: the estimator compares timestamps
        to tell whether a frame is new.
        """

    def close(self):
        pass


class WheelActuator(abc.ABC):

    @abc.abstractmethod
    def send(self, wheel_speeds):
        # type: (np.ndarray) -> None
        """Command wheel speeds [fl, fr, bl, br] in rad/s."""

    @abc.abstractmethod
    def stop(self):
        """Stop all motors immediately."""

    def close(self):
        self.stop()
