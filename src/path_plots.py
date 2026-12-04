"""Plots for path-following runs: one figure per run, and a figure comparing several runs.

plot_path_run(npz)        top view (drawn vs driven path), cross-track error, heading drift,
                          wheel speeds, P/I/D terms
compare_runs([npz, ...])  overlays runs, labeled by the setting that differs between them

matplotlib is imported inside the functions with the "Agg" backend (draws straight to a
PNG file, no window), so this works on the headless Jetson and inside the web server.
"""
import numpy as np

from utils.angles import wrap_to_pi
from utils.logger import load_run

WHEELS = ("fl", "fr", "bl", "br")
COMPARE_COLUMNS = {"cross_track_rms_cm": "cross-track RMS (cm)",
                   "cross_track_max_cm": "cross-track max (cm)",
                   "overshoot_pct": "step overshoot (%)", "settle_s": "settle (s)",
                   "end_error_cm": "end error (cm)", "heading_drift_max_deg": "heading drift (deg)",
                   "wheel_saturation_pct": "wheels saturated (%)"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _pose(log):
    """The pose to judge the run by: the TRUE pose in a simulation, OptiTrack on the robot."""
    if "x_true" in log:
        return log["x_true"], log["y_true"], log["theta_true"], "true pose (sim)"
    return log["x"], log["y"], log["theta"], "OptiTrack"


def run_label(meta):
    """Short description of a run: path, gains, speed, tag."""
    pid = meta.get("configs", {}).get("pid", {})
    path = meta.get("path", {})
    parts = [path.get("name", "?"),
             "PID kp %g ki %g kd %g" % (pid.get("kp", 0), pid.get("ki", 0), pid.get("kd", 0)),
             "%g m/s" % path.get("speed", 0)]
    offset = meta.get("configs", {}).get("path", {}).get("entry", {}).get("offset", 0)
    if offset:
        parts.append("start %+g cm beside" % (100 * offset))
    if meta.get("tag"):
        parts.append("[%s]" % meta["tag"])
    return "  ".join(parts)


def _shade_modes(a, t, log):
    """Grey background where the robot was NOT following the path (entry, end hold)."""
    if "mode" not in log:
        return
    off = np.asarray(log["mode"]) != 1
    if off.any():
        a.fill_between(t, 0, 1, where=off, color="0.9", transform=a.get_xaxis_transform(),
                       zorder=0, label="entry / end hold")


def plot_path_run(npz_path, save=None):
    """Draw the standard 6-panel figure for one run and save it as PNG. Returns the PNG path."""
    plt = _plt()
    log, meta = load_run(npz_path)
    t = log["t"] - log["t"][0]
    x, y, th, pose_name = _pose(log)
    path = meta.get("path", {})
    m = meta.get("metrics", {})

    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    fig.suptitle(run_label(meta) + "\n" + str(npz_path).rsplit("/", 1)[-1], fontsize=11)

    # 1. Top view: the drawn path vs where the robot went, colored by distance from the line.
    a = ax[0, 0]
    if path.get("xy"):
        pxy = np.array(path["xy"])
        a.plot(pxy[:, 0], pxy[:, 1], "k--", lw=1.2, label="drawn path")
    cross = np.array(log["cross_track"]) * 100 if "cross_track" in log else None
    if cross is not None:
        sc = a.scatter(x, y, c=cross, s=4, cmap="viridis", vmin=0,
                       vmax=max(1.0, np.nanpercentile(cross, 98)))
        fig.colorbar(sc, ax=a, label="distance from drawn path (cm)", fraction=0.046)
    else:
        a.plot(x, y, lw=1.5, label="robot")
    a.plot(x[0], y[0], "go", ms=8, label="start")
    a.plot(x[-1], y[-1], "rs", ms=7, label="end")
    step = max(1, int(round(1.0 / max(np.median(np.diff(t)), 1e-3))))   # heading arrow every ~1 s
    a.quiver(x[::step], y[::step], np.cos(th[::step]), np.sin(th[::step]), angles="xy",
             scale=25, width=0.004, color="C3", label="heading (not controlled)")
    a.set_aspect("equal")
    a.set_xlabel("x (m)")
    a.set_ylabel("y (m)")
    a.grid(alpha=0.3)
    a.legend(fontsize=8, loc="best")
    a.set_title("Path seen from above (%s)" % pose_name)

    # 2. The error the PID sees.
    a = ax[0, 1]
    _shade_modes(a, t, log)
    if "e_ct" in log:
        a.plot(t, 100 * log["e_ct"], label="e_ct: signed cross-track error (cm), what the PID sees")
    if cross is not None:
        a.plot(t, cross, lw=0.8, alpha=0.6, label="distance from the drawn line (cm)")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("t (s)")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
    a.set_title("Cross-track error (+ = path to the robot's left)")

    # 3. Heading: nothing controls it, so this shows how much it drifts.
    a = ax[0, 2]
    a.plot(t, np.degrees(wrap_to_pi(th - th[0])), label="heading change since the start (deg)")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("t (s)")
    a.set_ylabel("deg")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
    a.set_title("Heading drift (omega is always 0)")

    # 4. Wheels: commanded (solid) vs measured by the encoders (dotted). Open loop: the gap is
    # what load, battery and motor differences do to a duty command.
    a = ax[1, 0]
    for i, w in enumerate(WHEELS):
        a.plot(t, log["w_" + w], color="C%d" % i, lw=1.2, label=w + " command")
        if "meas_" + w in log:
            a.plot(t, log["meas_" + w], ":", color="C%d" % i, lw=1.2, label=w + " measured")
    if meta.get("w_max"):
        for s in (1, -1):
            a.axhline(s * meta["w_max"], color="r", lw=0.6, ls="--")
    a.set_xlabel("t (s)")
    a.set_ylabel("rad/s")
    a.grid(alpha=0.3)
    a.legend(fontsize=7, ncol=2)
    a.set_title("Wheel speeds: command (duty, open loop) vs measured")

    # 5. Where the sideways correction came from: P, I and D.
    a = ax[1, 1]
    _shade_modes(a, t, log)
    if "p" in log:
        a.plot(t, log["p"], label="P term (m/s)")
        a.plot(t, log["i"], label="I term (m/s)")
        a.plot(t, log["d"], label="D term (m/s)")
    if "v_cmd" in log:
        a.plot(t, log["v_cmd"], "k", lw=1.0, alpha=0.6, label="speed along the path (m/s)")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("t (s)")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
    a.set_title("PID terms (path: along the normal; end: toward the end point)")

    # 6. Numbers.
    a = ax[1, 2]
    a.axis("off")
    lines = ["RESULTS"] + ["  %-26s %8.3g" % (k, v) for k, v in m.items()]
    pid = meta.get("configs", {}).get("pid", {})
    lines += ["", "PID (pid.yaml)  rate %g Hz" % pid.get("rate_hz", 0),
              "  kp %g  ki %g  kd %g  limit %g m/s  i_limit %g  d_filter %g s"
              % (pid.get("kp", 0), pid.get("ki", 0), pid.get("kd", 0), pid.get("out_limit", 0),
                 pid.get("i_limit", 0), pid.get("d_filter_tau", 0))]
    lines += ["", "PATH  %s: %.2f m, %.2f m/s, %d lap(s)"
              % (path.get("name"), path.get("length_m", 0), path.get("speed", 0), path.get("laps", 1))]
    if meta.get("overrides"):
        lines += ["", "CHANGED FOR THIS RUN (--set)"] + ["  %s = %s" % kv for kv in meta["overrides"].items()]
    if meta.get("stop_reason"):
        lines += ["", "STOPPED: %s" % meta["stop_reason"]]
    a.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9)

    fig.tight_layout()
    out = save or str(npz_path).replace(".npz", ".png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def _flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = prefix + str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif not isinstance(v, list):
            out[key] = v
    return out


def differing_settings(metas):
    """Settings (pid.*, path.*, path name, tag) that are not the same in every run."""
    flat = []
    for meta in metas:
        cfg = meta.get("configs", {})
        f = _flatten({"pid": cfg.get("pid", {}), "path": cfg.get("path", {})})
        f = {k: v for k, v in f.items() if not k.startswith("path.presets")}
        f["path.name"] = meta.get("path", {}).get("name")
        f["tag"] = meta.get("tag")
        f["controller"] = meta.get("controller")
        flat.append(f)
    keys = sorted(set().union(*flat))
    return [k for k in keys if len(set(str(f.get(k)) for f in flat)) > 1], flat


def compare_runs(npz_paths, save, title=None):
    """Overlay several runs: top view, cross-track error and heading drift vs time, and a table.

    Each run is labeled with the settings that differ between the runs (e.g. "pid.kp=3"),
    so a gain sweep reads directly from the legend."""
    plt = _plt()
    runs = [load_run(p) for p in npz_paths]
    keys, flat = differing_settings([m for _, m in runs])
    labels = []
    for i, f in enumerate(flat):
        lab = ", ".join("%s=%s" % (k.replace("pid.", ""), f.get(k)) for k in keys if k != "tag")
        if f.get("tag"):
            lab = (lab + "  " if lab else "") + "[%s]" % f["tag"]
        labels.append(lab or "run %d" % (i + 1))

    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 1.3])
    a_top = fig.add_subplot(gs[0, 0])
    a_ct = fig.add_subplot(gs[0, 1])
    a_hd = fig.add_subplot(gs[0, 2])
    a_tab = fig.add_subplot(gs[1, :])
    fig.suptitle(title or ("Comparison: " + (", ".join(k.replace("pid.", "") for k in keys) or "runs")),
                 fontsize=13)

    drawn = runs[0][1].get("path", {}).get("xy")
    if drawn:
        d = np.array(drawn)
        a_top.plot(d[:, 0], d[:, 1], "k--", lw=1.5, label="drawn path")
    rows = []
    for i, ((log, meta), lab) in enumerate(zip(runs, labels)):
        t = log["t"] - log["t"][0]
        x, y, th, _ = _pose(log)
        c = "C%d" % i
        a_top.plot(x, y, color=c, lw=1.3, label=lab)
        if "e_ct" in log:      # signed: shows which side, so overshoot is visible
            a_ct.plot(t, 100 * log["e_ct"], color=c, lw=1.2, label=lab)
        elif "cross_track" in log:
            a_ct.plot(t, 100 * log["cross_track"], color=c, lw=1.2, label=lab)
        a_hd.plot(t, np.degrees(wrap_to_pi(th - th[0])), color=c, lw=1.2, label=lab)
        m = meta.get("metrics", {})
        rows.append([lab] + ["%.2f" % m.get(k, float("nan")) for k in COMPARE_COLUMNS])
    if drawn:
        span = np.ptp(np.array(drawn), axis=0)
        if span.max() < 10 * max(span.min(), 1e-3):   # a long thin path (a line) stays readable
            a_top.set_aspect("equal")
    a_top.grid(alpha=0.3)
    a_top.legend(fontsize=8)
    a_top.set_xlabel("x (m)")
    a_top.set_ylabel("y (m)")
    a_top.set_title("Path seen from above")
    for a, ttl, yl in ((a_ct, "Cross-track error e_ct (+ = path to the left)", "cm"),
                       (a_hd, "Heading drift", "deg")):
        a.axhline(0, color="k", lw=0.5)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
        a.set_xlabel("t (s)")
        a.set_ylabel(yl)
        a.set_title(ttl)
    a_tab.axis("off")
    tab = a_tab.table(cellText=rows, colLabels=["run"] + [COMPARE_COLUMNS[k] for k in COMPARE_COLUMNS],
                      loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.5)
    for i in range(len(rows)):
        tab[(i + 1, 0)].get_text().set_color("C%d" % i)
    fig.tight_layout()
    fig.savefig(save, dpi=110)
    plt.close(fig)
    return save
