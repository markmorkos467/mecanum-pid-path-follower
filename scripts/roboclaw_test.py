#!/usr/bin/env python3
"""Check and calibrate the two RoboClaw motor controllers, one step at a time.

No motion:
    python scripts/roboclaw_test.py --scan            find RoboClaws on the USB ports
    python scripts/roboclaw_test.py --info            versions, battery, encoders, PID settings
    python scripts/roboclaw_test.py --hand            live encoder counts: turn wheels by hand

Motion (robot ON A STAND, wheels off the floor; asks before moving unless --yes):
    python scripts/roboclaw_test.py --wheel fl --duty 0.2        one wheel, 2 s, open loop
    python scripts/roboclaw_test.py --qpps                        100% duty per wheel -> top speed
    python scripts/roboclaw_test.py --step 10                     duty step for 10 rad/s, all wheels,
                                                                  plotted: the motors' lag and gain
    python scripts/roboclaw_test.py --current                     each wheel alone at 100% duty:
                                                                  steady-state current vs the others
    python scripts/roboclaw_test.py --current 0.5 --measure 6     other duty (negative = backward)

The direction check (--wheel): with +duty, the wheel must roll the robot FORWARD. If it doesn't,
flip that wheel in config/roboclaw.yaml: invert.

The step (--step) is open loop, like the path runs: it shows each motor's time constant (63% of
the final speed) and how far below the command it settles (config/sim.yaml wheel_gain). On the
floor rather than the stand it would show the loaded values the simulator needs.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from config import LOG_DIR, load_machine_config, load_yaml  # noqa: E402
from hardware.roboclaw import RoboClaw, RoboClawError  # noqa: E402
from hardware.roboclaw_actuator import WHEELS, RoboClawWheelActuator  # noqa: E402


def scan():
    # by-id names include the board's USB serial number (unique once set in Motion Studio, see
    # machine.yaml); by-path names the physical USB socket. Both are listed.
    ports = (sorted(glob.glob("/dev/serial/by-id/*")) + sorted(glob.glob("/dev/serial/by-path/*"))
             or sorted(glob.glob("/dev/ttyACM*")))
    if not ports:
        print("No USB serial ports found. Is the RoboClaw powered? (Its USB only enumerates when\n"
              "the logic side has power: main battery or the LB input.)  Check: lsusb")
        return
    for dev in ports:
        for addr in range(0x80, 0x88):
            try:
                rc = RoboClaw.open(dev, addr, timeout=0.05)
                rc.retries = 1
                v = rc.read_version()
                print("%s  address 0x%02X  %s" % (dev, addr, v))
                rc.close()
                break
            except (RoboClawError, OSError):
                try:
                    rc.close()
                except Exception:
                    pass
        else:
            print("%s  no RoboClaw answered at 0x80..0x87" % dev)
    print("\nPut each board's /dev/serial/by-id/... name in config/machine.yaml (roboclaw_front_port,\n"
          "roboclaw_rear_port). If both boards show the same by-id name, give them different USB\n"
          "serial numbers in Motion Studio, or use the by-path names (they follow the USB socket).")


def info(act, cfg):
    for name, rc in act.controllers.items():
        print("== %s (address 0x%02X, %s)" % (name, rc.address, rc.port.port))
        print("   firmware      %s" % rc.read_version())
        print("   main battery  %.1f V   (roboclaw.yaml limits %.1f..%.1f V)"
              % (rc.read_main_battery(), cfg["main_battery_min_v"], cfg["main_battery_max_v"]))
        print("   logic battery %.1f V" % rc.read_logic_battery())
        for ch in (1, 2):
            wheel = cfg["controllers"][name]["m%d" % ch]
            p, i, d, q = rc.read_velocity_pid(ch)
            print("   M%d = %s  encoder %8d  velocity PID P=%.4f I=%.4f D=%.4f QPPS=%d"
                  % (ch, wheel, rc.read_encoder(ch), p, i, d, q))


def hand(act):
    print("Turn each wheel exactly ONE turn forward by hand (mark the tire). Expect about %d counts.\n"
          "Ctrl+C to quit." % round(act.counts_per_rad * 2 * np.pi))
    start = np.array(act.read_encoders())
    try:
        while True:
            c = np.array(act.read_encoders()) - start
            print("\r" + "  ".join("%s %6d" % (w, v) for w, v in zip(WHEELS, c)), end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


def confirm(args, what):
    if args.yes:
        return
    if input("%s\nRobot on a stand, wheels free? [y/N] " % what).strip().lower() != "y":
        sys.exit("Cancelled.")


def wait(args):
    if args.delay > 0:
        print("Moving in %.0f s: lift the robot." % args.delay, flush=True)
        time.sleep(args.delay)


def drive_wheel(act, wheel, duty, seconds):
    d = np.zeros(4)
    d[WHEELS.index(wheel)] = duty
    print("Driving %s at duty %+.2f for %.1f s: it should roll the robot %s."
          % (wheel, duty, seconds, "FORWARD" if duty > 0 else "BACKWARD"))
    t_end = time.time() + seconds
    while time.time() < t_end:
        act.send_duty(d)       # resend: the RoboClaw's serial timeout stops it otherwise
        w = act.read_speeds()
        print("\r  measured: " + "  ".join("%s %+6.1f" % (n, v) for n, v in zip(WHEELS, w))
              + " rad/s", end="", flush=True)
        time.sleep(0.05)
    print()


def measure_qpps(act, seconds=3.0):
    print("Each wheel at 100% duty for %.0f s (one at a time)..." % seconds)
    results = {}
    for i, wheel in enumerate(WHEELS):
        d = np.zeros(4)
        d[i] = 1.0
        samples = []
        t0 = time.time()
        while time.time() - t0 < seconds:
            act.send_duty(d)
            if time.time() - t0 > 1.0:      # skip the first second: the motor is still speeding up
                samples.append(act.read_speeds()[i])
            time.sleep(0.02)
        act.stop()
        time.sleep(1.0)
        w = float(np.nanmean(samples))
        results[wheel] = w
        print("  %s: %.1f rad/s = %.0f counts/s" % (wheel, w, w * act.counts_per_rad))
    lowest = min(results.values()) * act.counts_per_rad
    print("\nSet roboclaw.yaml: qpps to about %.0f (the slowest wheel, so every wheel can reach it).\n"
          "Battery voltage matters: note it (--info) with the result." % lowest)


def current_test(act, duty, settle, measure):
    """Each wheel alone at a fixed duty: steady-state current and speed, compared across wheels.

    Why this finds a bad motor: with the wheels in the air the motor only has to overcome
    FRICTION (brushes, bearings, gearbox, a rubbing wheel). Motor torque is proportional to
    current (torque = Kt * I), so the no-load current measures that friction. Four motors of
    the same model should draw about the same; one that draws clearly more is fighting extra
    drag. The same motor also runs SLOWER: the voltage is V = I*R + Ke*w, so more current
    means more voltage lost in the winding resistance R and less left for speed w.

    We compare each wheel to the MEDIAN of the four, not to the average: one bad motor pulls
    the average up, but barely moves the median.
    """
    # The current sensor's zero: with every motor stopped it should read 0. Whatever it
    # reads now is an offset, and it's part of every later reading too.
    act.stop()
    time.sleep(0.5)
    zero = np.nanmean([act.read_currents() for _ in range(10)], axis=0)
    print("Current with all motors stopped (sensor zero): "
          + "  ".join("%s %.2f A" % (w, z) for w, z in zip(WHEELS, zero)))
    print("Each wheel alone at duty %+.2f: %.0f s to settle, then %.0f s averaged.\n"
          % (duty, settle, measure))

    runs = {}
    for i, wheel in enumerate(WHEELS):
        name, ch, sign = act.where[wheel]
        rc = act.controllers[name]
        d = np.zeros(4)
        d[i] = duty
        t_log, amps, speed, volts = [], [], [], []
        t0 = time.time()
        try:
            while time.time() - t0 < settle + measure:
                act.send_duty(d)       # resend: the serial timeout stops the motor otherwise
                t_log.append(time.time() - t0)
                try:
                    amps.append(abs(rc.read_currents()[ch - 1]))
                except IOError:
                    amps.append(np.nan)
                try:
                    speed.append(sign * rc.read_speed(ch) / act.counts_per_rad)
                except IOError:
                    speed.append(np.nan)
                try:
                    volts.append(rc.read_main_battery())
                except IOError:
                    volts.append(np.nan)
                print("\r  %s: %5.2f A  %+6.1f rad/s  %4.1f V   "
                      % (wheel, amps[-1], speed[-1], volts[-1]), end="", flush=True)
                time.sleep(0.02)
        finally:
            act.stop()
        print()
        t, amps, speed, volts = map(np.array, (t_log, amps, speed, volts))
        on = t >= settle
        runs[wheel] = dict(t=t, amps=amps, speed=speed, volts=volts,
                           mean=float(np.nanmean(amps[on])), std=float(np.nanstd(amps[on])),
                           peak=float(np.nanmax(amps[~on])) if np.any(~on) else float("nan"),
                           w=float(np.nanmean(speed[on])), v=float(np.nanmean(volts[on])))
        time.sleep(1.5)            # let it spin down so the next wheel starts from rest

    # ---- summary ---------------------------------------------------------------------
    # A spinning motor always draws SOME current (friction), but a healthy one in the air may
    # draw less than the RoboClaw can resolve: its reading sits at ~0 below roughly 0.1 A
    # (all four read 0.00-0.09 A at speed in the air). Such a reading says "small", not
    # how small, so leave it out of the median instead of letting it drag the median down.
    for r in runs.values():
        r["bogus"] = r["mean"] < 0.1 and abs(r["w"]) > 5.0
    good = [r["mean"] for r in runs.values() if not r["bogus"]]
    med_i = float(np.nanmedian(good)) if good else float("nan")
    med_w = float(np.nanmedian([abs(r["w"]) for r in runs.values()]))
    print("\nwheel  current (A)   +/-    startup peak   speed (rad/s)   battery   vs median")
    flagged = []
    for wheel in WHEELS:
        r = runs[wheel]
        ratio = r["mean"] / med_i if med_i > 0 else float("nan")
        notes = []
        if r["bogus"]:
            notes.append("below what the RoboClaw can measure (fine: not high)")
        # HIGH needs both: 1.5x the others AND at least 0.2 A more (at these small currents
        # a 1.5x ratio alone can be sensor noise; the RoboClaw reads in 10 mA steps).
        if ratio > 1.5 and r["mean"] - med_i > 0.2:
            notes.append("HIGH current")
        if med_w > 0 and abs(r["w"]) < 0.85 * med_w:
            notes.append("SLOW")
        if np.isnan(r["w"]):
            notes.append("no encoder speed")
        if [n for n in notes if not n.startswith("below")]:   # "too small to measure" is fine
            flagged.append(wheel)
        print("  %s    %6.2f     %5.2f     %6.2f        %+7.1f       %5.1f V   %4.2fx  %s"
              % (wheel, r["mean"], r["std"], r["peak"], r["w"], r["v"], ratio, ", ".join(notes)))
    print("\nMedian: %.2f A, %.1f rad/s. Sensor zero offsets are NOT subtracted above (see the "
          "first line)." % (med_i, med_w))
    if not good:
        print("Every wheel's steady current is below what the RoboClaw can measure (~0.1 A), so\n"
              "none is drawing too much. To compare such small currents, use a meter in series,\n"
              "or test with load (on the floor), where the currents are bigger.")
    elif flagged:
        print("Check: %s. HIGH current + SLOW together = mechanical drag (gearbox, bearing, a wheel\n"
              "or hub rubbing, a bent shaft). Turn that wheel by hand, motor unplugged, and compare\n"
              "how stiff it feels. To tell motor from driver channel: swap that motor onto another\n"
              "channel; if the high current moves with the motor, it's the motor/gearbox."
              % ", ".join(flagged))
    else:
        print("No wheel stands out from the others.")

    # ---- log and plot ----------------------------------------------------------------
    LOG_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / ("current_%s.npz" % stamp)
    arrays = {}
    for wheel, r in runs.items():
        for k in ("t", "amps", "speed", "volts"):
            arrays["%s_%s" % (wheel, k)] = r[k]
    np.savez(str(path), duty=duty, settle=settle, zero=zero, **arrays)
    print("saved %s" % path)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for wheel in WHEELS:
        r = runs[wheel]
        ax1.plot(r["t"], r["amps"], label="%s  %.2f A" % (wheel, r["mean"]))
        ax2.plot(r["t"], r["speed"], label="%s  %.1f rad/s" % (wheel, r["w"]))
    for ax in (ax1, ax2):
        ax.axvspan(settle, settle + measure, color="0.9", zorder=0)   # the averaged window
        ax.grid(alpha=0.3)
        ax.legend()
    ax1.set_ylabel("motor current (A)")
    ax2.set_ylabel("wheel speed (rad/s)")
    ax2.set_xlabel("t since that wheel started (s); shaded = averaged")
    ax1.set_title("Each wheel alone at duty %+.2f, wheels in the air  %s" % (duty, stamp))
    png = str(path).replace(".npz", ".png")
    fig.savefig(png, dpi=120, bbox_inches="tight")
    print("plot  %s" % png)


def step_test(act, target, seconds, args):
    """Duty step on all wheels (open loop) for `target` rad/s, logged at ~50 Hz, then plotted."""
    t_log, cmd_log, meas_log = [], [], []
    t0 = time.time()
    try:
        while True:
            t = time.time() - t0
            if t > seconds + 1.0:
                break
            w_cmd = target if 0.5 <= t < 0.5 + seconds else 0.0   # 0.5 s of zero first
            act.send(np.full(4, w_cmd))
            t_log.append(t)
            cmd_log.append(w_cmd)
            meas_log.append(act.measured.copy())
            time.sleep(0.02)
    finally:
        act.stop()
    t, cmd, meas = np.array(t_log), np.array(cmd_log), np.array(meas_log)

    LOG_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / ("step_%s.npz" % stamp)
    np.savez(str(path), t=t, cmd=cmd, meas=meas, mode="duty", target=target)
    print("saved %s" % path)

    # First-order model of each motor, open loop:  speed(t) = gain * target * (1 - e^(-t/tau)).
    # gain: where it settles / the command (below 1: load, battery, friction).
    # tau: the time to reach 63% of that final speed (the motor's time constant). These are the
    # numbers config/sim.yaml uses (wheel_gain, motor_time_constant); the dead time before the
    # wheel starts moving is part of command_latency.
    on = (t >= 0.5) & (t < 0.5 + seconds)
    for i, wheel in enumerate(WHEELS):
        y = meas[on, i]
        tt = t[on] - 0.5
        final = np.nanmean(y[-max(1, len(y) // 5):])                 # average of the last 20%
        reached = np.nonzero(y >= 0.632 * final)[0] if final > 0 else []
        tau = tt[reached[0]] if len(reached) else float("nan")
        moving = np.nonzero(y >= 0.05 * final)[0] if final > 0 else []
        dead = tt[moving[0]] if len(moving) else float("nan")
        print("  %s: gain %.2f (settles at %.1f of %.1f rad/s), time to 63%% %.3f s, "
              "starts moving after %.3f s" % (wheel, final / target, final, target, tau, dead))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, cmd, "k--", label="target")
    for i, wheel in enumerate(WHEELS):
        ax.plot(t, meas[:, i], label=wheel)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("wheel speed (rad/s)")
    ax.set_title("Wheel speed step (duty, open loop) %s" % stamp)
    ax.grid(alpha=0.3)
    ax.legend()
    png = str(path).replace(".npz", ".png")
    fig.savefig(png, dpi=120, bbox_inches="tight")
    print("plot  %s" % png)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", action="store_true")
    p.add_argument("--info", action="store_true")
    p.add_argument("--hand", action="store_true")
    p.add_argument("--wheel", choices=WHEELS)
    p.add_argument("--duty", type=float, default=0.2, help="for --wheel, -1..1 (default 0.2)")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--qpps", action="store_true")
    p.add_argument("--step", type=float, metavar="RAD_S", help="speed step target in rad/s")
    p.add_argument("--current", type=float, nargs="?", const=1.0, metavar="DUTY",
                   help="steady-state current of each wheel alone at DUTY (default 1.0 = 100%%)")
    p.add_argument("--settle", type=float, default=2.0,
                   help="for --current: seconds to skip before averaging (startup spike)")
    p.add_argument("--measure", type=float, default=4.0,
                   help="for --current: seconds to average")
    p.add_argument("--yes", action="store_true", help="don't ask before moving")
    p.add_argument("--delay", type=float, default=0.0,
                   help="wait this many seconds before moving (time to lift the robot)")
    args = p.parse_args()

    if args.scan:
        scan()
        return
    cfg = load_yaml("roboclaw")
    try:
        act = RoboClawWheelActuator.from_config(load_machine_config(), cfg=cfg)
    except (RoboClawError, OSError) as e:
        sys.exit("Could not open the RoboClaws: %s\nTry: python scripts/roboclaw_test.py --scan" % e)
    try:
        if args.info:
            info(act, cfg)
        if args.hand:
            hand(act)
        if args.wheel:
            if abs(args.duty) > 0.5:
                sys.exit("--duty above 0.5 isn't needed for a direction check")
            confirm(args, "Wheel %s at duty %+.2f for %.1f s." % (args.wheel, args.duty, args.seconds))
            wait(args)
            drive_wheel(act, args.wheel, args.duty, args.seconds)
        if args.qpps:
            confirm(args, "Each wheel at FULL speed for 3 s.")
            wait(args)
            measure_qpps(act)
        if args.current is not None:
            if not -1.0 <= args.current <= 1.0:
                sys.exit("--current DUTY must be between -1 and 1")
            confirm(args, "Each wheel alone at duty %+.2f for %.0f s."
                    % (args.current, args.settle + args.measure))
            wait(args)
            current_test(act, args.current, args.settle, args.measure)
        if args.step is not None:
            confirm(args, "All 4 wheels step to %.1f rad/s for %.1f s." % (args.step, args.seconds))
            wait(args)
            step_test(act, args.step, args.seconds, args)
    finally:
        act.close()


if __name__ == "__main__":
    main()
