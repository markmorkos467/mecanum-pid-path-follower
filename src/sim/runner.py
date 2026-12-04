"""Wires all the pieces together into a simulation, and runs it.

Used by scripts/run_sim.py, scripts/zn_tune.py, scripts/compare_gains.py and the tests, so all
of them run exactly the same setup.
"""
import math
import time

from config import RobotParams, load_yaml
from control.position_pid import PositionController
from estimation.estimator import Estimator
from loop import ControlLoop, SafetyConfig
from reference.tracker import PathTracker
from utils.logger import RunLogger
from .plant import MecanumPlant
from .sim_interfaces import SimPoseSource, SimWheelActuator

CONFIG_NAMES = ("robot", "pid", "path", "safety", "sim")


class SimSetup(object):
    """Everything a simulation run needs, plus the configs used (saved in the log)."""

    def __init__(self, plant, loop, tracker, robot, configs):
        self.plant = plant
        self.loop = loop
        self.tracker = tracker
        self.robot = robot
        self.configs = configs


def build_sim(path, configs=None, mismatch=True, noise=True, seed=0, start=None):
    """Build a simulation that follows `path` (a reference.path.Path).

    configs: {"pid": {...}, "path": {...}, ...} as loaded by runs.load_run_configs (with any
    --set overrides); missing ones are read from config/*.yaml.
    start: (x, y, theta_deg) where the simulated robot starts. None: exactly on the entry point
    (path.yaml entry.offset to the side of the path's start), facing 0 deg, as if placed by hand,
    so the run starts following at once.
    """
    configs = dict(configs or {})
    for name in CONFIG_NAMES:
        if name not in configs:
            configs[name] = load_yaml(name)
    robot = RobotParams(configs["robot"])
    ctrl = PositionController(robot, configs["pid"], configs["path"].get("entry"))
    tracker = PathTracker.from_config(path, configs["path"])
    if start is None:
        start = (float(tracker.entry[0]), float(tracker.entry[1]), 0.0)
    configs["sim"] = dict(configs["sim"], initial_pose={
        "x": float(start[0]), "y": float(start[1]), "theta_deg": float(start[2])})
    plant = MecanumPlant(robot, configs["sim"], mismatch=mismatch, noise=noise, seed=seed)

    def true_pose():
        # Only a simulation can log this: the real robot never knows its exact pose.
        # meas_* = the simulated wheel speeds, like the encoder read-back on the real robot.
        return {"x_true": plant.x[0], "y_true": plant.x[1],
                "theta_true": math.atan2(math.sin(plant.x[2]), math.cos(plant.x[2])),
                "meas_fl": plant.w[0], "meas_fr": plant.w[1],
                "meas_bl": plant.w[2], "meas_br": plant.w[3]}

    loop = ControlLoop(SimPoseSource(plant), SimWheelActuator(plant), tracker, ctrl,
                       Estimator(ctrl.dt), SafetyConfig(configs["safety"]),
                       logger=RunLogger(), extra_log=true_pose)
    return SimSetup(plant, loop, tracker, robot, configs)


def run_sim(setup, duration=None, realtime=False):
    """Run the simulation for `duration` simulated seconds (None: until the path is done, capped
    by the tracker's max_duration). Returns the RunLogger.

    Simulated time only moves when plant.advance() is called, so this runs as fast
    as the computer can go, not in real time.
    """
    loop, plant = setup.loop, setup.plant
    for _ in range(100):   # a start frame may be "dropped"; just try again
        if loop.try_start(plant.t):
            break
    else:
        raise RuntimeError("simulated OptiTrack never produced a pose")

    duration = duration or setup.tracker.max_duration
    n_steps = int(round(duration / loop.dt))
    wall0 = time.monotonic()
    for k in range(n_steps):
        if not loop.step(plant.t):
            break
        plant.advance(loop.dt)
        if realtime:   # pace to the wall clock (for the live view)
            delay = wall0 + (k + 1) * loop.dt - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    loop.actuator.stop()
    return loop.logger
