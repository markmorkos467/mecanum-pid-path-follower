#!/usr/bin/env python3
"""Compare PID gain sets in the simulator, over the same set of test runs.

    python scripts/compare_gains.py --zn 16.3 0.64                # every rule of the ZN table
    python scripts/compare_gains.py --gains "P:4,0,0" --gains "mine:7,6,0.5"
    python scripts/compare_gains.py --zn 16.3 0.64 --gains "P:4,0,0" --scenarios step circle_05
    python scripts/compare_gains.py --zn 16.3 0.64 --seeds 3 --plots

Each gain set (kp, ki, kd) drives every scenario (several seeds: the noise and dropouts
differ), and the averages go into one table, printed and saved as logs/compare_gains.md.
--plots also saves one comparison figure per scenario (logs/compare_<scenario>.png).

Scenarios (name: path, speed, start):
  step         line along x at 0.3 m/s, starting 4 cm beside it: the step response, strafing
  step_fwd     line along y, the same: the step response, driving forward
  circle_03    circle, 0.3 m/s          circle_05    circle, 0.5 m/s
  rectangle_05 rectangle, 0.5 m/s       figure8_05   figure 8, 0.5 m/s
"""
import argparse
import os

import numpy as np

from config import LOG_DIR
from runs import finish_run, load_run_configs, make_path
from sim.runner import build_sim, run_sim
from tuning.zn import zn_table

SCENARIOS = {
    "step": ("line", 0.3, 0.04, 0.0),           # preset, speed, entry offset, line angle
    "step_fwd": ("line", 0.3, 0.04, 90.0),
    "circle_03": ("circle", 0.3, 0.0, None),
    "circle_05": ("circle", 0.5, 0.0, None),
    "rectangle_05": ("rectangle", 0.5, 0.0, None),
    "figure8_05": ("figure8", 0.5, 0.0, None),
}
COLUMNS = (("cross_track_rms_cm", "RMS cm"), ("cross_track_max_cm", "max cm"),
           ("overshoot_pct", "overshoot %"), ("settle_s", "settle s"),
           ("end_error_cm", "end cm"), ("wheel_saturation_pct", "sat %"))


def run_one(name, gains, scenario, seed, extra_sets):
    preset, speed, offset, angle = SCENARIOS[scenario]
    kp, ki, kd = gains
    sets = ["kp=%r" % kp, "ki=%r" % ki, "kd=%r" % kd, "path.entry.offset=%r" % offset] + extra_sets
    if angle is not None:
        sets.append("path.presets.line.angle_deg=%r" % angle)
    configs, changed = load_run_configs(sets)
    path, _ = make_path(configs, preset, changed=changed, speed=speed)
    setup = build_sim(path, configs, seed=seed)
    logger = run_sim(setup)
    meta = {"configs": configs, "overrides": changed, "tag": "%s_%s" % (name, scenario),
            "controller": "pid", "simulated": True, "stop_reason": setup.loop.stop_reason}
    npz, _, m = finish_run(logger, path, meta, "cmp", setup.robot.wheel_speed_max,
                           use_true_pose=True, plot=False)
    if setup.loop.stop_reason:
        m["stopped"] = 1.0
    return npz, m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zn", type=float, nargs=2, metavar=("KU", "TU"),
                    help="add every rule of the Ziegler-Nichols table for this Ku, Tu")
    ap.add_argument("--gains", action="append", default=[], metavar="NAME:KP,KI,KD")
    ap.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="any other setting for all runs, e.g. out_limit=0.5")
    ap.add_argument("--plots", action="store_true", help="one comparison PNG per scenario")
    ap.add_argument("--out", default=str(LOG_DIR / "compare_gains.md"))
    args = ap.parse_args()

    sets = []
    if args.zn:
        sets += [(r["rule"], (r["kp"], r["ki"], r["kd"])) for r in zn_table(*args.zn)]
    for g in args.gains:
        name, nums = g.split(":")
        sets.append((name, tuple(float(v) for v in nums.split(","))))
    if not sets:
        ap.error("give --zn and/or --gains")

    lines = []
    for scenario in args.scenarios:
        head = "| gains | kp | ki | kd | " + " | ".join(c for _, c in COLUMNS) + " |"
        lines += ["", "### %s (%s at %g m/s%s), mean of %d seeds" % (
            scenario, SCENARIOS[scenario][0], SCENARIOS[scenario][1],
            ", 4 cm step" if SCENARIOS[scenario][2] else "", args.seeds), "",
            head, "|" + "---|" * (4 + len(COLUMNS))]
        first_npz = []
        for name, gains in sets:
            ms = []
            for seed in range(args.seeds):
                npz, m = run_one(name, gains, scenario, seed, args.set)
                ms.append(m)
                if seed == 0:
                    first_npz.append(npz)
            row = []
            for key, _ in COLUMNS:
                vals = np.array([m.get(key, np.nan) for m in ms], dtype=float)
                row.append("-" if np.all(np.isnan(vals)) else "%.2f" % np.nanmean(vals))
            stopped = sum(1 for m in ms if m.get("stopped"))
            label = name + (" (STOPPED %d)" % stopped if stopped else "")
            lines.append("| %s | %.3g | %.3g | %.3g | %s |" % (label, gains[0], gains[1], gains[2],
                                                             " | ".join(row)))
            print(lines[-1], flush=True)
        if args.plots:
            from path_plots import compare_runs
            png = compare_runs(first_npz, str(LOG_DIR / ("compare_%s.png" % scenario)),
                               title="%s: gain sets compared (seed 0)" % scenario)
            lines.append("")
            lines.append("Plot: %s" % os.path.relpath(png))
    text = "\n".join(lines)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    print(text)
    print("\nSaved %s" % args.out)


if __name__ == "__main__":
    main()
