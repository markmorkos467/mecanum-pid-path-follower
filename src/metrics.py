"""Numbers that summarize how well a run went, so runs can be compared objectively.

path_metrics()  any run: cross-track error while following the path, the end point, heading drift
step_metrics()  a run that starts beside the path (path.yaml entry.offset): the step response
"""
import numpy as np

from utils.angles import wrap_to_pi

PATH_MODE = 1        # reference/tracker.py MODE_CODE
END_MODE = 2


def _rms(a):
    """Root mean square: sqrt(mean(a^2)). Like an average size of the error, but big errors
    count extra."""
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a ** 2))) if a.size else float("nan")


def path_metrics(log, w_max, use_true_pose=False):
    """Tracking metrics for a run along any path.

    cross-track   distance from the robot to the drawn line while following it (path mode;
                  the drive to the entry point is left out): the SHAPE error, what you see in
                  the top-view plot. Needs the `cross_track` column (runs.finish_run adds it).
    end           distance to the end point when the run ended (the hold at the end).
    heading drift how far the heading turned from where it started (nothing controls it).
    wheels        % of steps with a wheel at the speed limit; commanded vs measured speed.
    """
    px = "x_true" if use_true_pose and "x_true" in log else "x"
    py = "y_true" if use_true_pose and "y_true" in log else "y"
    pth = "theta_true" if use_true_pose and "theta_true" in log else "theta"
    t = np.asarray(log["t"])
    mode = np.asarray(log.get("mode", np.full(len(t), PATH_MODE)))
    on_path = mode == PATH_MODE
    cross = np.asarray(log.get("cross_track", np.full(len(t), np.nan)))[on_path]
    drift = np.degrees(wrap_to_pi(np.asarray(log[pth]) - log["theta"][0]))
    wheels = np.vstack([log["w_fl"], log["w_fr"], log["w_bl"], log["w_br"]])
    saturated = np.abs(wheels).max(axis=0) >= 0.98 * w_max

    m = {
        "duration_s": float(t[-1] - t[0]) if len(t) else 0.0,
        "path_time_s": float(np.sum(on_path)) * float(np.median(np.diff(t))) if len(t) > 1 else 0.0,
        "cross_track_rms_cm": 100 * _rms(cross),
        "cross_track_max_cm": 100 * float(np.max(cross)) if cross.size else float("nan"),
        "end_error_cm": float("nan"),
        "heading_drift_max_deg": float(np.max(np.abs(drift))) if drift.size else float("nan"),
        "wheel_saturation_pct": 100.0 * float(np.mean(saturated)),
    }
    if np.any(mode == END_MODE):
        m["end_error_cm"] = 100 * float(np.hypot(log[px][-1] - log["x_ref"][-1],
                                                 log[py][-1] - log["y_ref"][-1]))
    if "meas_fl" in log:
        meas = np.vstack([log["meas_fl"], log["meas_fr"], log["meas_bl"], log["meas_br"]])
        m["wheel_speed_err_rms_rad_s"] = _rms((meas - wheels).ravel())
    m.update(step_metrics(log))
    return m


def step_metrics(log, min_step=0.01, band=0.10):
    """Step-response numbers from the signed cross-track error e_ct, if the run started with a
    sideways step of at least min_step m (entry offset). {} otherwise.

    overshoot   how far past the line the robot went, in % of the starting error
    settle      time until |e_ct| stays inside `band` (10%) of the starting error, or 5 mm,
                whichever is larger
    IAE         integral of |e_ct| dt (cm*s): one number for "how much error, for how long"
    """
    if "e_ct" not in log:
        return {}
    t = np.asarray(log["t"])
    e = np.asarray(log["e_ct"])
    on = np.isfinite(e) & (np.asarray(log.get("mode", np.ones(len(t)))) == PATH_MODE)
    if np.sum(on) < 10:
        return {}
    t, e = t[on] - t[on][0], e[on]
    e0 = e[0]
    if abs(e0) < min_step:
        return {}
    rel = e / e0                       # 1 at the start, 0 on the line, < 0 past it
    over = max(0.0, -float(np.min(rel))) * 100.0
    tol = max(band, 0.005 / abs(e0))
    outside = np.nonzero(np.abs(rel) > tol)[0]
    settle = float(t[outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(t) else (
        0.0 if not len(outside) else float("nan"))
    dt = np.diff(t, prepend=t[0])
    return {"step_cm": 100 * float(e0), "overshoot_pct": over, "settle_s": settle,
            "iae_cm_s": 100 * float(np.sum(np.abs(e) * dt))}


def format_metrics(m):
    return "\n".join("  {:<26} {:.4g}".format(k, v) for k, v in m.items())
