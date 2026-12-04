#!/usr/bin/env python3
"""Run the position PID against the simulated robot, print metrics, and save a log + plot.

    python scripts/run_sim.py --preset circle                  # gains from config/pid.yaml
    python scripts/run_sim.py --path paths/my_drawing.yaml
    python scripts/run_sim.py --preset circle --set kp=6 --set ki=10 --tag pi
    python scripts/run_sim.py --preset figure8 --speed 0.5
    python scripts/run_sim.py --preset line --offset 0.04 --set kp=12 --set ki=0   # a ZN step test
    python scripts/run_sim.py --preset square --start 0.5 -1.2 30   # start elsewhere, drive to the path
    python scripts/run_sim.py --preset square --ideal          # perfect robot, no noise

By default the simulated robot starts on the path's entry point, as if placed there by hand
(--offset puts it that far to the left of the path; negative: right).

Every run saves logs/sim_<date>_<time>.npz/.csv/.png; see them in the web page
(python scripts/web.py) or compare runs there.
"""
import argparse

from metrics import format_metrics
from path_plots import run_label
from reference.path import PRESETS
from runs import finish_run, gains_summary, load_run_configs, make_path
from sim.runner import build_sim, run_sim
from telemetry import TelemetrySender, controller_info, telemetry_hook


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=PRESETS)
    parser.add_argument("--path", help="a path file, e.g. paths/my_drawing.yaml")
    parser.add_argument("--speed", type=float, help="path speed (m/s), overrides path.yaml")
    parser.add_argument("--laps", type=int)
    parser.add_argument("--offset", type=float,
                        help="start this far (m) to the LEFT of the path (path.yaml entry.offset)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="change a setting for this run, e.g. kp=3 or path.accel=0.5")
    parser.add_argument("--tag", default="", help="a short note saved with the run and added to the log file name")
    parser.add_argument("--duration", type=float, help="seconds (default: until the path ends)")
    parser.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "DEG"),
                        help="start the robot here and drive to the path first (as run_real does)")
    parser.add_argument("--ideal", action="store_true", help="no model mismatch and no sensor noise")
    parser.add_argument("--seed", type=int, default=0, help="random seed for noise and dropouts")
    parser.add_argument("--no-plot", action="store_true", help="skip the PNG (faster)")
    parser.add_argument("--live", action="store_true",
                        help="run in real time and stream to the web page's Live view (scripts/web.py)")
    args = parser.parse_args()

    if args.offset is not None:
        args.set.append("path.entry.offset=%r" % args.offset)
    configs, changed = load_run_configs(args.set)
    path, problem = make_path(configs, args.preset, args.path, changed=changed,
                              speed=args.speed, laps=args.laps)
    if problem:
        print("WARNING: path near/outside the workspace:", problem)
    if args.start:
        path = path.starting_near(args.start[0], args.start[1])
    setup = build_sim(path, configs, mismatch=not args.ideal, noise=not args.ideal,
                      seed=args.seed, start=args.start)
    duration = args.duration or setup.tracker.max_duration
    print("Simulating %s (%.2f m at %.2f m/s, %d lap(s)). %s"
          % (path.name, path.length, path.speed, path.laps, gains_summary(configs["pid"])))
    meta = {"args": vars(args), "configs": configs, "overrides": changed, "tag": args.tag,
            "controller": "pid", "real_robot": False, "simulated": True, "ideal": args.ideal}
    sender = None
    if args.live:
        sender = TelemetrySender()
        sender.start(path.to_dict(), run_label(dict(meta, path=path.to_dict())), duration, simulated=True,
                     info=controller_info(configs, changed))
        setup.loop.on_step = telemetry_hook(sender, path, ("x_true", "y_true", "theta_true"))
    logger = run_sim(setup, duration, realtime=args.live)
    if setup.loop.stop_reason:
        print("STOPPED EARLY:", setup.loop.stop_reason)
    meta["stop_reason"] = setup.loop.stop_reason
    npz, png, metrics = finish_run(logger, path, meta, "sim", setup.robot.wheel_speed_max,
                                   use_true_pose=True, plot=not args.no_plot)
    if sender:
        sender.end(setup.loop.stop_reason, metrics, png, npz)
    print("Results (true pose):")
    print(format_metrics(metrics))
    print("Log:  %s\nPlot: %s" % (npz, png))


if __name__ == "__main__":
    main()
