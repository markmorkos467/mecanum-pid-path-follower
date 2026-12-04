# src/: the Python code

`pip install -e .` (in `requirements.txt`) puts this folder on Python's import path, so the
scripts and tests import these modules by name: `from control.pid import PID`,
`from config import load_yaml`.

How data flows on each control step (see `loop.py`):

```
OptiTrack pose (hardware/optitrack.py) -> estimation/estimator.py (dead reckoning on dropouts)
    -> reference/tracker.py (closest path point: cross-track error, direction, speed)
    -> control/position_pid.py (PID) -> models/kinematics.py
    -> hardware/roboclaw_actuator.py -> duty cycle (open loop) -> wheels
```

| Folder / file | What it is |
|---|---|
| `control/` | the controller: `pid.py` (a PID), `position_pid.py` (how it is used) |
| `reference/` | the path (`path.py`) and how the robot moves along it (`tracker.py`) |
| `tuning/` | Ziegler-Nichols tuning (`zn.py`) |
| `models/` | the math model of how a mecanum robot moves (kinematics) |
| `estimation/` | cleans up the OptiTrack pose (heading unwrap, dropouts) |
| `hardware/` | OptiTrack client and the RoboClaw driver |
| `sim/` | a simulated robot, so everything can be tried without hardware |
| `utils/` | small helpers (angle wrapping, run logs) |
| `config.py` | reads `config/*.yaml` and converts units |
| `loop.py` | the control loop and its safety checks |
| `runs.py`, `metrics.py`, `path_plots.py` | run setup, error numbers, plots |
| `telemetry.py` | sends live data to the web page's Live tab |
| `teleop.py`, `web_drive.py` | keyboard driving from the Drive panel on the web Live page |
