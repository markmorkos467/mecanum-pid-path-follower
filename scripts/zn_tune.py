#!/usr/bin/env python3
"""Ziegler-Nichols tuning of the position PID: find Ku and Tu, print the gain table.

The test (the same in the sim and on the robot): P only, the robot starts a few cm beside a
straight line (the `line` preset) and drives along it; the cross-track error then oscillates
around the line. Below Ku the oscillation dies out, above it grows. See src/tuning/zn.py for the
theory, and why the step must be small.

Simulation: find Ku by bisection, in both directions the robot can be pushed sideways:
    python scripts/zn_tune.py --sim                      # both axes, then the gain table
    python scripts/zn_tune.py --sim --axis strafe --speed 0.5
    python scripts/zn_tune.py --sim --plot               # also a PNG of runs below / at / above Ku

  strafe   the line runs along world x and the robot faces 0 deg (+x): the PID pushes it
           sideways (body y), through the rollers
  forward  the line runs along world y: the PID pushes it forward/backward (body x)
  With ONE gain set, the gains come from the axis with the SMALLER Ku (the first to oscillate).

Real robot: one P-only run per kp, raised step by step until the oscillation is sustained:
    python scripts/run_real.py --preset line --offset 0.04 --set kp=6 --set ki=0 --set kd=0 \\
        --set out_limit=1.0 --tag zn6
    python scripts/zn_tune.py --log logs/real_..._zn6.npz        # decays / sustained / grows?
    python scripts/zn_tune.py --ku 20 --tu 0.60                  # the gain table from the measured Ku, Tu
"""
import argparse
import math
import sys

import numpy as np

from runs import load_run_configs, make_path
from sim.runner import build_sim, run_sim
from tuning.zn import find_ku, format_table, oscillation, zn_table
from utils.logger import load_run

AXES = {"strafe": 0.0, "forward": 90.0}     # line angle (deg) for each axis; robot faces 0 deg


def error_trace(log):
    """t, e_ct while following the path (no entry, no end hold, no braking at the end)."""
    t, e = np.asarray(log["t"]), np.asarray(log["e_ct"])
    on = np.isfinite(e)
    if "mode" in log:
        on &= np.asarray(log["mode"]) == 1
    if "v_cmd" in log and on.any():
        # Leave out the braking at the end: cut after the last step at cruise speed.
        v = np.where(on, np.asarray(log["v_cmd"]), 0.0)
        last_cruise = np.nonzero(v >= 0.95 * v.max())[0][-1]
        on[last_cruise + 1:] = False
    if not on.any():
        return np.array([]), np.array([])
    return t[on] - t[on][0], e[on]


def analyze(t, e, step, kp, out_limit):
    """Oscillation of e(t). Swings beyond 2 * out_limit / kp (where the PID output saturates)
    are no longer linear and end the measurement (tuning/zn.py oscillation)."""
    max_swing = max(2.0 * out_limit / max(kp, 1e-6), 2.0 * abs(step))
    return oscillation(t, e, hysteresis=max(0.002, 0.05 * abs(step)), max_swing=max_swing)


def sim_test(axis, kp, args, seed=0):
    """One P-only run in the sim. Returns (t, e, oscillation dict, log)."""
    sets = ["kp=%r" % kp, "ki=0", "kd=0", "out_limit=%r" % args.out_limit,
            "path.entry.offset=%r" % args.offset, "path.presets.line.angle_deg=%r" % AXES[axis],
            "path.presets.line.length=%r" % args.length] + args.set
    configs, changed = load_run_configs(sets)
    path, _ = make_path(configs, "line", changed=changed, speed=args.speed)
    setup = build_sim(path, configs, mismatch=not args.ideal, noise=not args.ideal, seed=seed)
    log = run_sim(setup).as_arrays()
    t, e = error_trace(log)
    return t, e, analyze(t, e, args.offset, kp, args.out_limit), log


def tune_axis(axis, args):
    print("\n== %s: line at %g deg, start %+.0f cm beside it, %.2f m/s ==" % (
        axis, AXES[axis], 100 * args.offset, args.speed))

    def growth_at(kp):
        gs, ps = [], []
        for seed in range(args.seeds):
            _, _, osc, _ = sim_test(axis, kp, args, seed)
            # Grew into saturation: counts as growing whatever the flattened ratio says.
            # Its period is distorted by the saturation too, so it isn't used for Tu.
            gs.append(max(osc["growth"], 1.05) if osc["capped"] else osc["growth"])
            ps.append(float("nan") if osc["capped"] else osc["period"])
        return float(np.mean(gs)), float(np.nanmean(ps)) if np.any(np.isfinite(ps)) else float("nan"), None

    def show(kp, g, period):
        verdict = "decays" if g < 0.97 else ("GROWS" if g > 1.03 else "~sustained")
        print("  kp %6.2f   swing ratio %.3f  period %.3f s   %s" % (kp, g, period, verdict))

    ku, tu, tries = find_ku(growth_at, args.kp_lo, args.kp_hi, on_try=show)
    print("  -> Ku = %.2f 1/s, Tu = %.3f s" % (ku, tu))
    return ku, tu


def plot_runs(axis, ku, tu, args):
    """Error traces at 0.8, 1.0 and 1.15 x Ku: what 'decays / sustained / grows' looks like."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from config import LOG_DIR
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, c in ((0.8, "C0"), (1.0, "C2"), (1.15, "C3")):
        t, e, osc, _ = sim_test(axis, k * ku, args)
        ax.plot(t, 100 * e, c, lw=1.2, label="kp = %.2f x Ku = %.1f   (swing ratio %.2f)" % (
            k, k * ku, osc["growth"]))
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlim(0, min(t[-1], 10 * tu))
    ax.set_xlabel("t since the start (s)")
    ax.set_ylabel("cross-track error e_ct (cm)")
    ax.set_title("Ziegler-Nichols test, %s axis (sim): Ku = %.2f 1/s, Tu = %.3f s" % (axis, ku, tu))
    ax.grid(alpha=0.3)
    ax.legend()
    LOG_DIR.mkdir(exist_ok=True)
    out = str(LOG_DIR / ("zn_%s.png" % axis))
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  plot: %s" % out)


def from_log(npz):
    log, meta = load_run(npz)
    pid = meta.get("configs", {}).get("pid", {})
    t, e = error_trace(log)
    if not len(e):
        sys.exit("No path-following samples with e_ct in %s." % npz)
    step = e[0]
    osc = analyze(t, e, step, float(pid.get("kp", 1)), float(pid.get("out_limit", 1)))
    print("%s\n  kp %g ki %g kd %g, step %.1f cm" % (npz, pid.get("kp", 0), pid.get("ki", 0),
                                                     pid.get("kd", 0), 100 * step))
    if pid.get("ki") or pid.get("kd"):
        print("  NOTE: the ZN test is P only (ki = kd = 0).")
    if osc["n_swings"] < 2:
        print("  No oscillation to measure: kp is well below Ku. Raise it.")
        return
    g = osc["growth"]
    if osc["capped"]:
        print("  The oscillation grew past the PID's output limit: ABOVE Ku, lower kp.")
        return
    verdict = ("decays: below Ku, raise kp" if g < 0.97 else
               "GROWS: above Ku, lower kp" if g > 1.03 else "about sustained: this kp is Ku")
    print("  swing ratio %.3f over %d half-swings, period %.3f s: %s"
          % (g, osc["n_swings"], osc["period"], verdict))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="find Ku and Tu in the simulator")
    ap.add_argument("--axis", choices=("strafe", "forward", "both"), default="both")
    ap.add_argument("--offset", type=float, default=0.04, help="starting step beside the line (m)")
    ap.add_argument("--speed", type=float, default=0.3, help="speed along the line (m/s)")
    ap.add_argument("--length", type=float, default=3.6, help="line length (m)")
    ap.add_argument("--out-limit", type=float, default=1.0,
                    help="PID output limit during the test (m/s): high, so the loop stays linear")
    ap.add_argument("--kp-lo", type=float, default=4.0)
    ap.add_argument("--kp-hi", type=float, default=30.0)
    ap.add_argument("--seeds", type=int, default=1, help="sim runs per kp (noise differs), averaged")
    ap.add_argument("--ideal", action="store_true", help="no model mismatch and no sensor noise")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="any other setting, e.g. sim.mismatch.command_latency=0.05")
    ap.add_argument("--plot", action="store_true", help="save logs/zn_<axis>.png")
    ap.add_argument("--log", help="analyze a real (or sim) run log instead")
    ap.add_argument("--ku", type=float, help="print the table for this Ku (with --tu)")
    ap.add_argument("--tu", type=float)
    args = ap.parse_args()

    if args.log:
        return from_log(args.log)
    if args.ku:
        if not args.tu:
            sys.exit("--ku needs --tu")
        print("Ku = %g 1/s, Tu = %g s\n%s" % (args.ku, args.tu, format_table(zn_table(args.ku, args.tu))))
        return
    if not args.sim:
        sys.exit("Choose --sim, --log FILE, or --ku/--tu (see --help).")

    axes = ("strafe", "forward") if args.axis == "both" else (args.axis,)
    found = {}
    for axis in axes:
        found[axis] = tune_axis(axis, args)
        if args.plot:
            plot_runs(axis, found[axis][0], found[axis][1], args)
    axis = min(found, key=lambda a: found[a][0])
    ku, tu = found[axis]
    print("\nOne gain set: use the smaller Ku, the %s axis: Ku = %.2f 1/s, Tu = %.3f s"
          % (axis, ku, tu))
    print(format_table(zn_table(ku, tu)))
    if not math.isfinite(tu):
        print("WARNING: no period was measured.")


if __name__ == "__main__":
    main()
