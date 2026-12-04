"""Live telemetry: the control loop sends each step's pose and errors to the web server.

The robot's run script and the web server (scripts/web.py) are separate programs on the same
Jetson. They talk over UDP to 127.0.0.1: the sender fires a small JSON packet each step and
never waits for an answer. If the web server isn't running, the packets are simply lost and
the robot doesn't care. That property matters: the live plot must NEVER slow down or stop the
control loop.

Packet types (JSON objects):
  {"type": "start", "run": id, "path": {...}, "label": "...", "duration": s,
   "info": {"controller": "pid", "rate_hz": 50, "gains": {...}, "overrides": {...}}}
  {"type": "step",  "run": id, "t", "x", "y", "th", "xr", "yr", "thr", "ct", "eh",
   + on the real robot the OptiTrack stream health: "fr" (frames so far), "rej" (frames
   rejected as untracked/frozen), "gap" (longest wait between frames since the last packet,
   ms), "age" (how old the newest pose is, ms)
   + wheel speeds in rad/s, wheel order fl, fr, bl, br: "w" (commanded) and "wm" (measured
   by the encoders, or the simulated wheels), + = rolling forward
   + on the real robot "bat": {"front": V, "rear": V}, the motor battery, read once a second
   + "vc": the speed command along the path (m/s), "md": the mode (0 entry, 1 path, 2 end)}
  {"type": "end",   "run": id, "stop_reason": ..., "metrics": {...}, "png": "logs/..."}
"""
import json
import math
import socket
import time

DEFAULT_PORT = 8765


class TelemetrySender(object):

    def __init__(self, host="127.0.0.1", port=DEFAULT_PORT, every=2):
        """every: send one step packet per this many control steps (50 Hz / 2 = 25 Hz is
        plenty for a plot)."""
        self.addr = (host, int(port))
        self.every = max(1, int(every))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.run = time.strftime("%Y%m%d_%H%M%S")
        self.count = 0

    def _send(self, obj):
        try:
            self.sock.sendto(json.dumps(obj, separators=(",", ":")).encode(), self.addr)
        except (OSError, ValueError):
            pass   # nobody listening, or a full buffer: drop it, never block the robot

    def start(self, path_dict, label="", duration=0.0, simulated=False, info=None):
        """info: what the page shows about the controller (controller_info())."""
        self._send({"type": "start", "run": self.run, "path": path_dict, "label": label,
                    "duration": duration, "simulated": simulated, "info": info or {}})

    def step(self, t, pose, ref, cross_track, extra=None):
        """pose, ref: (x, y, theta). extra: () -> dict of more fields, called only for the
        steps that are actually sent (so a counter it resets covers all steps in between)."""
        self.count += 1
        if self.count % self.every:
            return
        eh = math.degrees(math.atan2(math.sin(pose[2] - ref[2]), math.cos(pose[2] - ref[2])))
        msg = {"type": "step", "run": self.run, "t": round(t, 3),
               "x": round(pose[0], 4), "y": round(pose[1], 4), "th": round(pose[2], 4),
               "xr": round(ref[0], 4), "yr": round(ref[1], 4), "thr": round(ref[2], 4),
               "ct": round(100 * cross_track, 2), "eh": round(eh, 2)}
        if extra is not None:
            msg.update(extra())
        self._send(msg)

    def end(self, stop_reason=None, metrics=None, png=None, npz=None):
        self._send({"type": "end", "run": self.run, "stop_reason": stop_reason,
                    "metrics": metrics or {}, "png": png, "npz": npz})

    def close(self):
        self.sock.close()


def controller_info(configs, overrides=None):
    """The controller settings the Live page shows next to the run: how fast it runs and its
    gains. overrides: the --set changes, so the page can mark the numbers that differ from
    the yaml files."""
    pid = configs["pid"]
    gains = {k: pid[k] for k in ("kp", "ki", "kd", "out_limit", "i_limit", "d_filter_tau")
             if k in pid}
    return {"controller": "pid", "rate_hz": pid.get("rate_hz"), "gains": gains,
            "overrides": dict(overrides or {})}


WHEELS = ("fl", "fr", "bl", "br")


def json_num(v, digits=2):
    """A float for JSON, or None for nan/inf: Python's json writes NaN, which a browser's
    JSON.parse refuses (it isn't valid JSON), and one bad packet would freeze the page."""
    v = float(v)
    return round(v, digits) if math.isfinite(v) else None


def throttled(fn, period_s):
    """Wrap fn so it really runs at most once per period_s; in between, the last result is
    returned again. For slow reads (the battery voltage is a serial round trip to each
    RoboClaw) that the 50 Hz loop must not pay for on every step."""
    state = {"t": None, "value": {}}

    def wrapped():
        now = time.monotonic()
        if state["t"] is None or now - state["t"] >= period_s:
            state["t"] = now
            state["value"] = fn()
        return state["value"]
    return wrapped


def telemetry_hook(sender, path, pose_keys=("x", "y", "theta"), extra=None):
    """A function for ControlLoop's on_step slot: sends each step's pose, reference and
    cross-track error, plus the wheel speeds (commanded w_* and measured meas_*, when the loop
    logs them). pose_keys: which logged pose to show (the sim can show the true one).
    extra: () -> dict of more fields for the packet (the real robot: OptiTrack stats, battery)."""
    t0 = [None]

    def hook(f):
        if t0[0] is None:
            t0[0] = f["t"]
        pose = (f[pose_keys[0]], f[pose_keys[1]], f[pose_keys[2]])
        ct = float(path.distance_to_path(pose[0], pose[1])[0])

        def more():   # only built for the steps that are actually sent
            d = {}
            if "w_fl" in f:
                d["w"] = [json_num(f["w_" + k]) for k in WHEELS]
            if "meas_fl" in f:
                d["wm"] = [json_num(f["meas_" + k]) for k in WHEELS]
            if "v_cmd" in f:     # the speed along the path and the mode
                d["vc"] = json_num(f["v_cmd"], 3)
                d["md"] = int(f["mode"])
            if extra is not None:
                d.update(extra())
            return d
        sender.step(f["t"] - t0[0], pose, (f["x_ref"], f["y_ref"], f["theta_ref"]), ct, more)
    return hook
