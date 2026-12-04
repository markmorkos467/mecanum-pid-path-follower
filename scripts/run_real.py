#!/usr/bin/env python3
"""Follow a path on the real robot: OptiTrack pose -> position PID -> RoboClaw duty (open loop).

    python scripts/run_real.py --check                       # OptiTrack + RoboClaws, no motion
    python scripts/run_real.py --preset square               # drive it
    python scripts/run_real.py --path paths/wave.yaml --set kp=7 --tag kp7
    python scripts/run_real.py --preset line --offset 0.04 --set kp=6 --set ki=0 --set kd=0 \\
        --set out_limit=1.0 --tag zn6                        # one Ziegler-Nichols step (zn_tune.py)

Same control code as run_sim.py; only two hardware pieces differ: OptiTrack instead of the
simulated pose, and the RoboClaws (hardware/roboclaw_actuator.py) instead of simulated motors.
That is what the interfaces in interfaces.py are for.

Start: from ANYWHERE in the area, facing any way (the heading is not controlled; it stays
roughly where it starts). The run first drives straight to the entry point (the nearest point
of a closed path, the first point of an open one; --offset puts it beside the path), then
follows the path. The drive to the entry point is left out of the metrics.

Watching: run `python scripts/web.py` in another SSH window and open its Live page on your
laptop: the drawn path and the robot's trail appear as it drives. Afterwards the run's plot
is on the Runs page (and in logs/real_<date>_<time>.png).

Safety (layers, any one stops the motors): OptiTrack stale for max_stale_time, the robot near
the edge of the area (safety.yaml), Ctrl+C, any crash (try/finally), and finally the RoboClaws'
own serial timeout (no command for 0.2 s -> motors off) if this program freezes or dies.
"""
import argparse
import math
import sys
import time

from config import RobotParams, load_machine_config
from control.position_pid import PositionController
from estimation.estimator import Estimator
from hardware.optitrack import OptiTrackPoseSource
from hardware.roboclaw_actuator import RoboClawWheelActuator
from loop import ControlLoop, SafetyConfig, run_realtime
from metrics import format_metrics
from path_plots import run_label
from reference.path import PRESETS
from reference.tracker import PathTracker
from runs import finish_run, gains_summary, load_run_configs, make_path
from telemetry import TelemetrySender, json_num, controller_info, telemetry_hook, throttled
from utils.logger import RunLogger


def wait_for_pose(pose_source, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        pose = pose_source.read()
        if pose is not None:
            return pose
        time.sleep(0.05)
    if pose_source.rejected:
        sys.exit("Motive is streaming rigid body %s but has lost track of it (frames are frozen "
                 "or marked untracked). Check the markers in Motive." % pose_source.rigid_body_id)
    sys.exit("No OptiTrack frames. Is Motive streaming, and is mocap.yaml rigid_body_id right?")


def check(pose_source, configs):
    """No motion: OptiTrack frame rate and pose, RoboClaw battery."""
    pose = wait_for_pose(pose_source)
    n0, t0 = pose_source.frames, time.time()
    time.sleep(2.0)
    rate = (pose_source.frames - n0) / (time.time() - t0)
    pose = pose_source.read()
    print("OptiTrack: rigid body %s at (%.3f, %.3f) m facing %.1f deg, %.0f frames/s"
          % (pose_source.rigid_body_id, pose.x, pose.y, math.degrees(pose.theta), rate))
    act = RoboClawWheelActuator.from_config(cfg=configs["roboclaw"])
    try:
        for name, rc in act.controllers.items():
            print("RoboClaw %-5s battery %.1f V" % (name, rc.read_main_battery()))
    finally:
        act.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS)
    ap.add_argument("--path", help="a path file from the drawing page, e.g. paths/wave.yaml")
    ap.add_argument("--speed", type=float, help="path speed (m/s), overrides path.yaml / the file")
    ap.add_argument("--laps", type=int)
    ap.add_argument("--offset", type=float,
                    help="enter this far (m) to the LEFT of the path (path.yaml entry.offset)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="change a setting for this run, e.g. kp=7 (saved in the log)")
    ap.add_argument("--tag", default="", help="a short note saved with the run and added to the log file name")
    ap.add_argument("--duration", type=float, help="seconds (default: until the path ends)")
    ap.add_argument("--check", action="store_true", help="check OptiTrack and the RoboClaws; no motion")
    ap.add_argument("--force", action="store_true", help="start even if the path leaves the safe area")
    ap.add_argument("--yes", action="store_true", help="don't ask for Enter before driving")
    args = ap.parse_args()

    if args.offset is not None:
        args.set.append("path.entry.offset=%r" % args.offset)
    configs, changed = load_run_configs(args.set)
    path, problem = make_path(configs, args.preset, args.path, changed=changed,
                              speed=args.speed, laps=args.laps)
    robot = RobotParams(configs["robot"])
    machine = load_machine_config()
    pose_source = OptiTrackPoseSource.from_config(machine)
    actuator = None
    sender = TelemetrySender()
    try:
        if args.check:
            return check(pose_source, configs)
        if problem and not args.force:
            sys.exit("Path leaves the safe area: %s (use --force to try anyway)" % problem)

        pose = wait_for_pose(pose_source)
        path = path.starting_near(pose.x, pose.y)
        tracker = PathTracker.from_config(path, configs["path"])
        dist = math.hypot(tracker.entry[0] - pose.x, tracker.entry[1] - pose.y)
        max_dist = float(configs["path"].get("entry", {}).get("max_dist", 3.0))
        print("Path %s: %.2f m at %.2f m/s, %d lap(s). %s"
              % (path.name, path.length, path.speed, path.laps, gains_summary(configs["pid"])))
        print("Robot at (%.2f, %.2f) facing %.0f deg; entry point (%.2f, %.2f) is %.2f m away."
              % (pose.x, pose.y, math.degrees(pose.theta), tracker.entry[0], tracker.entry[1], dist))
        if dist > max_dist and not args.force:
            sys.exit("Not starting: the entry point is more than %.1f m away (path.yaml entry "
                     "max_dist): a sign the pose or the path is wrong." % max_dist)

        ctrl = PositionController(robot, configs["pid"], configs["path"].get("entry"))
        actuator = RoboClawWheelActuator.from_config(machine, cfg=configs["roboclaw"])

        def wheel_log():   # what the encoders measured: command vs measured, open loop
            m = actuator.measured
            return {"meas_fl": m[0], "meas_fr": m[1], "meas_bl": m[2], "meas_br": m[3]}

        # The Live page also gets the OptiTrack stream health and the motor battery voltage
        # (once a second: each read is a serial round trip the 50 Hz loop shouldn't pay often).
        battery = throttled(lambda: {"bat": {k: json_num(v) for k, v in actuator.read_battery().items()}}, 1.0)

        def live_extra():
            d = pose_source.stats()
            d.update(battery())
            return d

        logger = RunLogger()
        loop = ControlLoop(pose_source, actuator, tracker, ctrl, Estimator(ctrl.dt),
                           SafetyConfig(configs["safety"]), logger=logger, extra_log=wheel_log,
                           on_step=telemetry_hook(sender, path, extra=live_extra))
        meta = {"args": vars(args), "configs": configs, "overrides": changed, "tag": args.tag,
                "controller": "pid", "real_robot": True}
        duration = args.duration or tracker.max_duration
        if not args.yes:
            input("Ready to drive (at most %.0f s). Press Enter to start (Ctrl+C stops)..." % duration)
        sender.start(path.to_dict(), run_label(dict(meta, path=path.to_dict())), duration,
                     info=controller_info(configs, changed))
        try:
            overruns = run_realtime(loop, duration)     # stops the motors on any exit
        except KeyboardInterrupt:
            loop.stop_reason, overruns = "Ctrl+C", -1    # still save the log and plot below
        print("Done. %s Overruns: %d." % ("STOPPED EARLY: %s." % loop.stop_reason
                                           if loop.stop_reason else "Ran the full path.", overruns))
        meta.update(stop_reason=loop.stop_reason, overruns=overruns)
        npz, png, metrics = finish_run(logger, path, meta, "real", robot.wheel_speed_max)
        sender.end(loop.stop_reason, metrics, png, npz)
        if npz:
            print("Results (OptiTrack pose):")
            print(format_metrics(metrics))
            print("Log:  %s\nPlot: %s" % (npz, png))
    except KeyboardInterrupt:
        print("\nSTOPPED by Ctrl+C")
    except EOFError:
        print("\nSTOPPED: no keyboard input")
    finally:
        if actuator is not None:
            actuator.close()           # stops the motors first
        pose_source.close()
        sender.close()


if __name__ == "__main__":
    main()
