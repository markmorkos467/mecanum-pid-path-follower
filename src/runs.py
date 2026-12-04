"""Shared setup and wrap-up for path-following runs, in simulation and on the robot.

load_run_configs()  every config a run needs, with the --set overrides applied
make_path()         the Path from --preset / --path (+ --speed / --laps)
finish_run()        after a run: cross-track error column, metrics, .npz/.csv log, PNG plot

Keeping this in one place means a simulated run and a real run produce logs and plots in
exactly the same format, so they can be compared side by side.
"""
from config import apply_overrides, load_yaml
from metrics import path_metrics
from reference.path import PATH_FILE_KEYS, Path

CONFIG_NAMES = ("robot", "pid", "path", "safety", "roboclaw", "sim")


def load_run_configs(overrides=None):
    configs = {name: load_yaml(name) for name in CONFIG_NAMES}
    changed = apply_overrides(configs, overrides or [])
    return configs, changed


def make_path(configs, preset=None, path_file=None, changed=None, **settings):
    """settings: speed, laps, ... from the command line (None = keep).
    changed: the --set overrides (load_run_configs); a `--set path.speed=0.5` style override
    also beats what a path FILE says, so a tuning series can use one drawn path.
    Returns (path, problem): problem is a message if the path leaves the safe area."""
    spec = path_file or preset or "square"
    for key, value in (changed or {}).items():
        name = key[len("path."):] if key.startswith("path.") else None
        if name in PATH_FILE_KEYS and settings.get(name) is None:
            settings[name] = value
    path = Path.from_spec(spec, configs["path"], **settings)
    s = configs["safety"]
    problem = path.check_bounds(s["x_min"], s["x_max"], s["y_min"], s["y_max"],
                                margin=s["stop_margin"] + 0.15)
    return path, problem


def finish_run(logger, path, meta, prefix, w_max, use_true_pose=False, plot=True):
    """Add the cross-track column, compute metrics, save log + PNG. Returns (npz, png, metrics)."""
    log = logger.as_arrays()
    if len(log.get("t", [])) == 0:
        return None, None, {}
    px = "x_true" if use_true_pose and "x_true" in log else "x"
    py = "y_true" if use_true_pose and "y_true" in log else "y"
    logger.add_column("cross_track", path.distance_to_path(log[px], log[py]))
    log = logger.as_arrays()
    metrics = path_metrics(log, w_max, use_true_pose=use_true_pose)
    meta = dict(meta, metrics=metrics, path=path.to_dict(), w_max=w_max)
    npz = logger.save(prefix=prefix, meta=meta, tag=meta.get("tag", ""))
    png = None
    if plot:
        from path_plots import plot_path_run
        png = plot_path_run(npz)
    return npz, png, metrics


def gains_summary(pid):
    """'kp 4 ki 0 kd 0 (limit 0.4 m/s)': printed before a run."""
    return "PID kp %g ki %g kd %g (correction limit %g m/s)" % (
        pid.get("kp", 0), pid.get("ki", 0), pid.get("kd", 0), pid.get("out_limit", 0))
