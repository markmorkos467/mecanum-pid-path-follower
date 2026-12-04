"""PoseSource and WheelActuator implementations backed by the simulated plant.

These are the sim versions of the interfaces in interfaces.py. On the real robot,
an OptiTrack client and a serial motor link take their place, and nothing else changes.
"""
import numpy as np

from interfaces import PoseSource, WheelActuator


class SimPoseSource(PoseSource):

    def __init__(self, plant):
        self.plant = plant

    def read(self):
        return self.plant.measure()


class SimWheelActuator(WheelActuator):

    def __init__(self, plant):
        self.plant = plant

    @property
    def measured(self):
        """The simulated wheel speeds, like the RoboClaws' encoder read-back: the estimator
        dead-reckons with them when an OptiTrack frame is missing (loop.py)."""
        return self.plant.w.copy()

    def send(self, wheel_speeds):
        self.plant.command(wheel_speeds)

    def stop(self):
        self.plant.command(np.zeros(4))
