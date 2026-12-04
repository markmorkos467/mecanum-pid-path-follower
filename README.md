<p align="center">
Middle Tennessee State University<br>
ENGR 3540: Feedback Control<br>
Fall 2026
</p>

# Mecanum PID Path Following

Path following for a four-wheel mecanum robot with **one PID controller** on the cross-track
error, tuned with the **Ziegler–Nichols ultimate-gain method** in simulation and then on the
real robot. Pose comes from an OptiTrack motion-capture system, the control loop runs in Python
at 50 Hz on a Jetson Orin Nano, and the wheels are driven open loop through two RoboClaw motor
drivers.

The robot follows any planar path, either a preset (line, circle, square, rectangle, racetrack,
figure 8) or one drawn by hand in the browser.

**Results on the real robot** (cross-track RMS error; gains from the same tuning rule at each speed):

| Speed | Gains (kp / ki / kd) | Circle | Rectangle / Racetrack | Figure 8 | Step overshoot |
|---|---|---|---|---|---|
| 0.6 m/s | 10.4 / 7.9 / 1.1 | 0.42 cm | 0.75 cm (rectangle) | 0.74 cm | 18% |
| 1.0 m/s | 8.58 / 4.87 / 1.24 (final) | 0.94 cm | 2.8 cm (racetrack) | 5.3 cm | 13% |

A P-only controller had 1.5–5 times the error on the same paths.

## How it works

```
path ──► tracker: closest point, cross-track error e_ct, tangent t, normal n
              │
              ▼
          PID(e_ct) ──► v_world = v·t + PID(e_ct)·n,  ω = 0
                              │  rotate into the body frame by the measured heading
                              ▼
                  mecanum inverse kinematics ──► 4 wheel speeds ──► RoboClaw duty (open loop)
                                                                          │
OptiTrack pose ──► estimator (heading unwrap, encoder dead reckoning) ◄───┘ robot moves
```

- **Holonomic base, one loop.** Mecanum wheels can move sideways without turning, so the
  sideways correction is a direct velocity command along the path normal. The robot drives
  along the path at a set speed, and the PID only has to push it back onto the line.
- **Plant model.** Sideways, the robot is an integrator with a motor lag and a loop delay,
  G(s) = g·e^(−sT) / (s(τs + 1)). The delay is what makes the loop oscillate at high gain,
  and that ultimate gain Ku is what the Ziegler–Nichols test measures.
- **Deliberately left out:** feedforward, look-ahead, a wheel-speed loop and heading control.
  That keeps the PID the only feedback loop, so every result traces back to its three gains.
- **PID details:** conditional-integration anti-windup, separate I-term limit, low-pass
  filtered derivative, output limit, and bumpless transfer when the run switches to holding
  the end point.
- **Safety in layers:** a stop on stale OptiTrack data or near the workspace edge, a
  try/finally stop on any exit, and the RoboClaws' own 0.2 s serial-timeout watchdog.
- **Dead reckoning:** short OptiTrack dropouts are bridged with the wheel encoders.

## Tuning: Ziegler–Nichols on an integrating plant

1. P only: start the robot about 4 cm beside a straight line and raise kp run by run until
   the error oscillates with constant amplitude. `src/tuning/zn.py` measures that from the
   log (the ratio of successive half-swings: below 1 decays, 1 sustained, above 1 grows).
2. In simulation, `scripts/zn_tune.py --sim` finds Ku and Tu by bisection. On the robot,
   each P-only run is checked with `scripts/zn_tune.py --log <run>.npz`.
3. Gains from the table. Classic ZN overshoots 45–50% here: the plant is already an
   integrator, so any integral term makes a step overshoot, and a fast one makes it worse.
   A slower integral works much better. The final rule, found in simulation and confirmed
   on the robot, is **kp = 0.52 Ku, Ti = 2.2 Tu, Td = 0.18 Tu**.

Measured on the robot: Ku = 20 1/s, Tu = 0.60 s at 0.6 m/s; Ku = 16.5, Tu = 0.80 s at 1.0 m/s.
Tu matched the simulator; Ku did not, and it changed with speed, axis and battery voltage.

## Quick start (simulation, no hardware needed)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
python scripts/run_sim.py --preset figure8 --speed 0.5
python scripts/run_sim.py --path paths/example_loop.yaml
python scripts/zn_tune.py --sim --plot
python scripts/compare_gains.py --zn 16.3 0.66 --gains "P:4,0,0" --plots
```

Each run saves `logs/sim_<date>_<time>.npz` (every signal and setting), a `.csv` and a
6-panel plot. Any config value can be changed for one run, e.g. `--set kp=6 --set ki=0`.
`python scripts/web.py` serves the web pages on port 8000: **Runs** (plots, metrics,
comparisons), **Draw** (draw and save a path) and **Live** (the current run, plus keyboard
driving).

## Running on the robot

1. Add the OptiTrack NatNet SDK client to `sensing/` (not included for license reasons;
   see [sensing/README.md](sensing/README.md)).
2. Set the Motive PC's IP and the RoboClaw ports in `config/machine.yaml`, or in a
   git-ignored `config/machine.local.yaml`.
3. Check everything without moving: `python scripts/run_real.py --check`.
4. Run: `python scripts/run_real.py --preset circle --speed 0.6`. A Ziegler–Nichols step:
   `python scripts/run_real.py --preset line --offset 0.04 --set kp=14 --set ki=0 --set kd=0 --set out_limit=1.0`.

Hardware tools: `scripts/roboclaw_test.py` (find the boards, wheel directions, top speed,
motor step response, current check) and `scripts/drive_straight.py` (yaw offset, speed ratio
and heading drift, driving open loop).

## Hardware

| | |
|---|---|
| Base | 97 mm mecanum wheels; 15 in × 10 5/16 in (wheel edge to edge) |
| Motors | 4 × 37GB-520, 12 V, 1:30 gearbox (38.4 rad/s no-load at the wheel) |
| Encoders | 360 counts per wheel turn |
| Drivers | 2 × Basicmicro RoboClaw 2x7A over USB (packet serial, own driver in `src/hardware/roboclaw.py`) |
| Computer | NVIDIA Jetson Orin Nano Super |
| Pose | OptiTrack cameras + Motive, NatNet stream over Wi-Fi at 120 Hz |

## Repository layout

```
config/     every tunable number (YAML): gains, path speeds and presets, robot geometry, limits
src/
  loop.py               one control step: pose → estimator → safety → tracker → PID → wheels → log
  control/              pid.py (the PID), position_pid.py (the control law and run modes)
  reference/            path.py (presets, drawn paths, arc-length resampling), tracker.py (closest point)
  models/kinematics.py  mecanum inverse/forward kinematics
  estimation/           heading unwrap, dead reckoning
  tuning/zn.py          oscillation analysis, Ziegler–Nichols tables, Ku search
  hardware/             OptiTrack client, RoboClaw driver and wheel actuator
  sim/                  simulated robot: motor lag, delay, deadband, wheel mismatch, noise, dropouts
  metrics.py, path_plots.py, runs.py, telemetry.py, web_*.py
scripts/    run_sim, run_real, zn_tune, compare_gains, plot_run, drive_straight, roboclaw_test, web
web/        browser pages (plain HTML/JS, served by scripts/web.py)
tests/      98 pytest tests
paths/      example drawn paths
```

The simulator runs the exact same control code as the robot (only the pose source and the
wheel actuator are swapped) and deliberately differs from the controller's model, so a design
that only works with a perfect model fails in simulation first.
