#!/usr/bin/env python3
"""Drive straight forward and back on the floor, and compare what OptiTrack saw with the command.

    python scripts/drive_straight.py                       # 0.6 m at 0.2 m/s, forward then back
    python scripts/drive_straight.py --distance 1.0 --speed 0.3 --yes

All four wheels get the same speed command, which for a mecanum robot means "straight
forward" (duty cycle, open loop: no wheel-speed loop, no path controller, no OptiTrack
feedback). OptiTrack only WATCHES. From its track this measures:

  yaw offset    The rigid body's "forward" in Motive is wherever its markers happened to put
                it, not exactly the robot's front. Driving straight, the robot moves along its
                true front, so: offset = travel direction - measured heading. Forward and
                backward are averaged: a small drift sideways (unequal wheels, roller slip)
                tilts the two directions oppositely, so it cancels in the average.
                -> config/mocap.yaml: yaw_offset_deg
  speed ratio   measured speed / commanded speed. Open loop this includes how much slower
                the loaded motors turn than the no-load duty scale assumes (config/sim.yaml
                wheel_gain), plus wheel slip and the effective wheel radius (mecanum rollers
                compress; the contact point isn't at the full 97 mm diameter).
  drift, turn   sideways speed and turning while it should go straight: the motors don't
                match exactly. The position PID corrects the drift during a real run; nothing
                corrects the turning (no heading control), so this is the heading drift rate.

Safety: stops on Ctrl+C, a stale OptiTrack pose (safety.yaml max_stale_time), the robot
getting near the edge of the area (stop_margin), any error (try/finally), and the RoboClaws'
own serial timeout. Checks before moving that the path ahead stays inside the area.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from config import LOG_DIR, RobotParams, load_machine_config, load_yaml  # noqa: E402
from hardware.optitrack import OptiTrackPoseSource  # noqa: E402
from hardware.roboclaw_actuator import RoboClawWheelActuator  # noqa: E402
from utils.angles import wrap_to_pi  # noqa: E402


class Abort(Exception):
    pass


def wait_for_pose(pose_source, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        p = pose_source.read()
        if p is not None:
            return p
        time.sleep(0.05)
    raise Abort("No OptiTrack pose. Is Motive streaming rigid body %s?" % pose_source.rigid_body_id)


def drive_leg(act, pose_source, v, distance, r, safety, ramp=0.5):
    """One straight leg at body speed v (m/s, sign = direction). Returns logged arrays.

    The speed ramps up and down over `ramp` seconds (a trapezoid profile): a sudden jump to
    full speed makes the rollers slip, which would spoil the measurement."""
    duration = abs(distance / v) + ramp      # trapezoid: area = v * (duration - ramp) = distance
    t_log, pose_log, cmd_log, meas_log = [], [], [], []
    t0 = time.monotonic()
    while True:
        t = time.monotonic() - t0
        if t > duration:
            break
        scale = min(1.0, t / ramp, (duration - t) / ramp)
        vc = v * max(0.0, scale)
        act.send(np.full(4, vc / r))          # all wheels equal = straight (wheel rad/s = v / r)
        p = pose_source.read()
        if p is None or time.monotonic() - p.t > safety["max_stale_time"]:
            raise Abort("OptiTrack pose stale: stopped")
        m = safety["stop_margin"]
        if not (safety["x_min"] + m < p.x < safety["x_max"] - m and
                safety["y_min"] + m < p.y < safety["y_max"] - m):
            raise Abort("Too close to the edge of the area at (%.2f, %.2f): stopped" % (p.x, p.y))
        t_log.append(t)
        pose_log.append((p.x, p.y, p.theta))
        cmd_log.append(vc)
        meas_log.append(act.measured.copy())
        time.sleep(0.02)
    act.stop()
    return np.array(t_log), np.array(pose_log), np.array(cmd_log), np.array(meas_log)


def analyze(t, pose, cmd, v):
    """Travel direction, heading, speeds over the constant-speed part of one leg."""
    cruise = np.abs(cmd) >= 0.95 * abs(v)
    if cruise.sum() < 10:
        raise Abort("Too few samples at full speed; use a longer --distance")
    tc, xy, th = t[cruise], pose[cruise, :2], np.unwrap(pose[cruise, 2])
    d = xy[-1] - xy[0]
    travel = math.atan2(d[1], d[0])
    if v < 0:
        travel = wrap_to_pi(travel + math.pi)  # backward: the robot's front points the other way
    heading = float(np.mean(th))
    dt = tc[-1] - tc[0]
    # Speed along and across the robot's own axes (body frame): rotate the world displacement
    # by -heading. +x forward, +y left.
    c, s = math.cos(heading), math.sin(heading)
    fwd = (c * d[0] + s * d[1]) / dt
    side = (-s * d[0] + c * d[1]) / dt
    return dict(offset=math.degrees(wrap_to_pi(travel - heading)),
                heading=math.degrees(heading), speed=float(np.hypot(*d) / dt),
                ratio=float(abs(fwd) / abs(v)), side=float(side),
                turn=math.degrees((th[-1] - th[0]) / dt), dist=float(np.hypot(*d)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--distance", type=float, default=0.6, help="m per leg (default 0.6)")
    p.add_argument("--speed", type=float, default=0.2, help="m/s (default 0.2)")
    p.add_argument("--forward-only", action="store_true", help="don't drive back")
    p.add_argument("--yes", action="store_true", help="don't ask before moving")
    args = p.parse_args()
    if not 0.05 <= args.speed <= 0.5:
        sys.exit("--speed must be 0.05..0.5 m/s")

    robot = RobotParams.load()
    safety = load_yaml("safety")
    mocap = load_yaml("mocap")
    machine = load_machine_config()
    pose_source = OptiTrackPoseSource.from_config(machine)
    act = None
    try:
        start = wait_for_pose(pose_source)
        ahead = (start.x + args.distance * math.cos(start.theta),
                 start.y + args.distance * math.sin(start.theta))
        m = safety["stop_margin"] + 0.1
        if not (safety["x_min"] + m < ahead[0] < safety["x_max"] - m and
                safety["y_min"] + m < ahead[1] < safety["y_max"] - m):
            raise Abort("Driving %.2f m forward from (%.2f, %.2f) facing %.0f deg would reach "
                        "(%.2f, %.2f), too near the edge. Move or turn the robot."
                        % (args.distance, start.x, start.y, math.degrees(start.theta), *ahead))
        print("Robot at (%.2f, %.2f) facing %.1f deg. Will drive %.2f m %s at %.2f m/s."
              % (start.x, start.y, math.degrees(start.theta), args.distance,
                 "forward" if args.forward_only else "forward, then back", args.speed))
        if not args.yes and input("Area clear? [y/N] ").strip().lower() != "y":
            raise Abort("Cancelled.")

        act = RoboClawWheelActuator.from_config(machine)
        legs = [("forward", args.speed)] + ([] if args.forward_only else [("backward", -args.speed)])
        results, logs = {}, {}
        for name, v in legs:
            t, pose, cmd, meas = drive_leg(act, pose_source, v, args.distance,
                                           robot.wheel_radius, safety)
            results[name] = analyze(t, pose, cmd, v)
            logs[name] = (t, pose, cmd, meas)
            time.sleep(1.0)                       # settle before the next leg
    except Abort as e:
        sys.exit(str(e))
    finally:
        if act is not None:
            act.close()
        pose_source.close()

    print("\nleg        moved   speed    vs command   sideways    turning   heading   travel - heading")
    for name, r in results.items():
        print("  %-8s %5.3f m  %5.3f m/s   %5.3f       %+6.3f m/s  %+5.1f deg/s %7.1f deg   %+5.2f deg"
              % (name, r["dist"], r["speed"], r["ratio"], r["side"], r["turn"], r["heading"], r["offset"]))
    off = float(np.mean([r["offset"] for r in results.values()]))
    current = float(mocap.get("yaw_offset_deg", 0.0))
    print("\nHeading error while driving straight: %+.2f deg (average of the legs)." % off)
    print("Set config/mocap.yaml: yaw_offset_deg to %.1f  (now %.1f; the error is added to it)."
          % (current + off, current))
    ratio = float(np.mean([r["ratio"] for r in results.values()]))
    print("Speed ratio %.3f: the robot moves %.0f%% of the commanded distance (wheel radius %.1f mm\n"
          "in robot.yaml acts like %.1f mm on this floor)."
          % (ratio, ratio * 100, robot.wheel_radius * 1000, robot.wheel_radius * ratio * 1000))

    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / ("straight_%s.npz" % time.strftime("%Y%m%d_%H%M%S"))
    arrays = {}
    for name, (t, pose, cmd, meas) in logs.items():
        arrays.update({name + "_t": t, name + "_pose": pose, name + "_cmd": cmd, name + "_meas": meas})
    np.savez(str(path), speed=args.speed, distance=args.distance,
             yaw_offset_deg_used=current, **arrays)
    print("saved %s" % path)


if __name__ == "__main__":
    main()
