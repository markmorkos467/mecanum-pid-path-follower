"""Ziegler-Nichols tuning, ultimate-gain (closed-loop) method: measure Ku and Tu, read the gains.

The method (Ziegler and Nichols, 1942):
  1. P only (ki = kd = 0). Give the loop a small step: here the robot starts a few cm beside a
     straight line (path.yaml entry.offset) and drives along it.
  2. Raise kp until the error oscillates with CONSTANT amplitude: smaller and it dies out,
     larger and it grows. That kp is the ULTIMATE GAIN Ku; the oscillation's period is the
     ULTIMATE PERIOD Tu.
  3. Read the gains from a table (zn_table below).

Why Ku exists at all here: sideways, the robot is an integrator (position = integral of
velocity) with a motor lag tau and a delay T (motors, serial, OptiTrack, Wi-Fi):
        G(s) = g * e^(-sT) / (s (tau s + 1))
P control oscillates where the loop's phase reaches -180 deg: the integrator gives -90, the lag
up to another -90 and the delay -wT more. Without the delay the lag alone never quite gets
there, and the loop would never oscillate however high kp went. So Ku is set by the delays,
and Tu is about 4x the total delay.

Why the step must be SMALL: the PID's output is limited (pid.yaml out_limit) and so are the
wheels. With kp near Ku (~20/s), a 30 cm step would ask for 6 m/s: the output saturates, the
loop is no longer linear, and the "oscillation" becomes a relay-like limit cycle whose amplitude
says nothing about Ku. A 4 cm step at kp 20 asks for 0.8 m/s: linear.

The open-loop "reaction curve" method of Ziegler-Nichols does NOT apply: it needs a plant that
settles at a new value after a step, and an integrator never settles (it keeps moving).

Classic ZN gains aim for a quarter-amplitude decay: fast but ~25-50% overshoot, which for a
position loop means driving past the line. The table also has gentler rules (Tyreus-Luyben,
"some overshoot", "no overshoot") for comparison.
"""
import math

import numpy as np


def extrema(t, e, hysteresis):
    """Peaks and troughs of e(t), ignoring wiggles smaller than `hysteresis`.

    Walks along the signal keeping the running max (when rising) or min (when falling); a
    turning point is recorded only once the signal has come back by more than `hysteresis`.
    Simple and robust against sensor noise, unlike looking for sign changes of de/dt.
    Returns a list of (t, e) turning points, alternating max and min."""
    out = []
    if len(e) < 3:
        return out
    hi_i = lo_i = 0
    direction = 0                     # +1 looking for a max, -1 looking for a min, 0 unknown
    for i in range(1, len(e)):
        if e[i] > e[hi_i]:
            hi_i = i
        if e[i] < e[lo_i]:
            lo_i = i
        if direction >= 0 and e[hi_i] - e[i] > hysteresis and (direction == 1 or hi_i > lo_i):
            out.append((float(t[hi_i]), float(e[hi_i])))
            direction, lo_i = -1, i
        elif direction <= 0 and e[i] - e[lo_i] > hysteresis and (direction == -1 or lo_i > hi_i):
            out.append((float(t[lo_i]), float(e[lo_i])))
            direction, hi_i = 1, i
    return out


def oscillation(t, e, hysteresis=0.002, skip=1, min_swing=0.004, max_swing=float("inf"),
                max_swings=10):
    """Period and growth of an oscillation in e(t).

    Half-swings: the size of each move from a turning point to the next, |e_k - e_(k-1)|.
    growth: the median ratio of each half-swing to the previous one. < 1 decays (kp < Ku),
            ~1 sustained (kp = Ku), > 1 grows (kp > Ku). Using swings (peak to trough) rather
            than peaks makes it independent of where the oscillation is centered: a steady
            offset (a P loop with a drift) doesn't matter.
    period: twice the median time between turning points.
    skip: half-swings to drop at the start (the first move is the step itself, not the
          oscillation).
    min_swing: stop at the first half-swing smaller than this (m): a decaying oscillation
          ends in sensor noise, and noise swings would make the decay look like growth 1.
    max_swing, max_swings: stop after the first half-swing bigger than max_swing (m), and use
          at most max_swings: a GROWING oscillation soon hits the output limit and settles into
          a limit cycle of constant size, which would also look like growth 1. The output
          saturates at |e| = out_limit / kp, so a swing of 2 * out_limit / kp is a good limit.
    Returns a dict (n_swings 0 when there's nothing to measure; capped True when a swing went
    past max_swing, i.e. it grew into saturation)."""
    t, e = np.asarray(t, float), np.asarray(e, float)
    pts = extrema(t, e, hysteresis)
    if len(pts) < 2:
        return {"n_swings": 0, "growth": 0.0, "period": float("nan"), "amplitude": 0.0,
                "capped": False}
    tp = np.array([p[0] for p in pts])
    ep = np.array([p[1] for p in pts])
    # Half-swings, starting with the move from the start value to the first turning point.
    all_swings = np.abs(np.diff(np.r_[e[0], ep]))
    all_times = np.r_[t[0], tp]
    # Noise wiggles before the robot starts moving (the loop's delay) are not swings.
    lead = 0
    while lead < len(all_swings) and all_swings[lead] < min_swing:
        lead += 1
    all_swings, all_times = all_swings[lead:], all_times[lead:]
    # A swing beyond max_swing means the oscillation GREW: a stable loop starting from a step
    # never swings more than (1 + overshoot) x the step, and max_swing is at least 2 x the step.
    # Past that point saturation flattens the swings, so the ratio alone would hide the growth.
    capped = bool(np.any(all_swings[skip:] > max_swing))
    for first in (skip, 0):     # if dropping the first swing leaves too little, keep it
        swings, times = all_swings[first:], all_times[first:]
        small = np.nonzero(swings < min_swing)[0]
        big = np.nonzero(swings > max_swing)[0]
        # Stop BEFORE the first swing lost in noise, and AFTER the first one past the limit
        # (that one still shows the growth; later ones are distorted by saturation).
        n = min(int(small[0]) if len(small) else len(swings),
                max(int(big[0]) + 1, 2) if len(big) else len(swings), max_swings)
        swings, times = swings[:n], times[:n + 1]
        if len(swings) >= 2:
            break
    if len(swings) < 2:
        return {"n_swings": int(len(swings)), "growth": 0.0, "period": float("nan"),
                "amplitude": float(swings[-1] / 2) if len(swings) else 0.0, "capped": capped}
    ratios = swings[1:] / np.maximum(swings[:-1], 1e-9)
    return {"n_swings": int(len(swings)), "growth": float(np.median(ratios)),
            "period": 2.0 * float(np.median(np.diff(times[1:]))) if len(times) > 2 else float("nan"),
            "amplitude": float(swings[-1] / 2), "capped": capped}


# Rules: (name, kp / Ku, Ti / Tu, Td / Tu). Ti = None: no I; Td = 0: no D.
#   kp = a * Ku,  ki = kp / Ti,  kd = kp * Td
RULES = (
    ("ZN P", 0.50, None, 0.0),
    ("ZN PI", 0.45, 1 / 1.2, 0.0),
    ("ZN PID", 0.60, 0.5, 0.125),
    ("Pessen integral", 0.70, 0.4, 0.15),
    ("some overshoot", 1 / 3.0, 0.5, 1 / 3.0),
    ("no overshoot", 0.20, 0.5, 1 / 3.0),
    ("Tyreus-Luyben PI", 1 / 3.2, 2.2, 0.0),
    ("Tyreus-Luyben PID", 1 / 2.2, 2.2, 1 / 6.3),
)


def zn_table(ku, tu):
    """Gains from the ultimate gain ku (1/s) and period tu (s): a list of dicts
    {rule, kp, ki, kd, Ti, Td}, in pid.yaml units (kp 1/s, ki 1/s^2, kd s)."""
    rows = []
    for name, a, ti, td in RULES:
        kp = a * ku
        Ti = None if ti is None else ti * tu
        Td = td * tu
        rows.append({"rule": name, "kp": kp, "ki": 0.0 if Ti is None else kp / Ti,
                     "kd": kp * Td, "Ti": Ti, "Td": Td})
    return rows


def format_table(rows):
    lines = ["  %-19s %8s %8s %8s    %-8s %-8s" % ("rule", "kp", "ki", "kd", "Ti (s)", "Td (s)")]
    for r in rows:
        lines.append("  %-19s %8.3g %8.3g %8.3g    %-8s %-8s" % (
            r["rule"], r["kp"], r["ki"], r["kd"],
            "-" if r["Ti"] is None else "%.3g" % r["Ti"], "-" if not r["Td"] else "%.3g" % r["Td"]))
    return "\n".join(lines)


def find_ku(growth_at, kp_lo, kp_hi, tol=0.02, max_iter=12, on_try=None):
    """Find the kp where the oscillation neither grows nor decays (growth = 1), by bisection.

    growth_at(kp) -> (growth, period, info): runs the P-only test at kp (a simulation).
    kp_lo must decay (growth < 1) and kp_hi must grow (> 1); they are widened if not.
    Returns (ku, tu, tries): tries is the list of (kp, growth, period) that were run.
    Bisection: halve the interval [decays, grows] until it is tol (2%) wide.
    """
    tries = []

    def run(kp):
        g, period, _ = growth_at(kp)
        tries.append((kp, g, period))
        if on_try is not None:
            on_try(kp, g, period)
        return g, period

    g_lo, _ = run(kp_lo)
    while g_lo >= 1.0 and kp_lo > 0.1:
        kp_hi, kp_lo = kp_lo, kp_lo / 2.0
        g_lo, _ = run(kp_lo)
    g_hi, p_hi = run(kp_hi)
    while g_hi < 1.0 and kp_hi < 1000:
        kp_lo, kp_hi = kp_hi, kp_hi * 1.5
        g_hi, p_hi = run(kp_hi)
    for _ in range(max_iter):
        if kp_hi - kp_lo <= tol * kp_hi:
            break
        mid = 0.5 * (kp_lo + kp_hi)
        g, p = run(mid)
        if g < 1.0:
            kp_lo = mid
        else:
            kp_hi, p_hi = mid, p
    ku = 0.5 * (kp_lo + kp_hi)
    # Tu: the median period of the tries that were nearly sustained (one try can be thrown off
    # by noise); if there are none, the one closest to Ku.
    near_one = [p for kp, g, p in tries if 0.9 <= g <= 1.1 and math.isfinite(p)]
    if near_one:
        tu = float(np.median(near_one))
    else:
        near = sorted((abs(kp - ku), p) for kp, g, p in tries if math.isfinite(p))
        tu = near[0][1] if near else p_hi
    return ku, tu, tries
