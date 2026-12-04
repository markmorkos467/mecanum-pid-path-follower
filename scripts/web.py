#!/usr/bin/env python3
"""Web pages for the robot, served by the Jetson. Open http://<jetson-ip>:8000 on your laptop.

    python scripts/web.py            # then browse to http://<jetson-ip>:8000
    python scripts/web.py --port 8080

Pages (files in web/):
  Runs   every saved run (sim and real): plot, metrics, gains; tick runs and press Compare
  Draw   draw a path on the 5 x 5 m floor (click points or freehand), preview, save to paths/
  Live   the current run as it happens: drawn path, robot trail, errors
         and the Drive panel: drive the robot with W/A/S/D/Q/E from the laptop's keyboard
         (web/drive.js, src/web_drive.py)
Draw and Live also show where OptiTrack sees the robot right now (/api/pose, src/web_pose.py).

It also listens for live telemetry from run_real.py / run_sim.py --live (UDP on 127.0.0.1:8765,
see src/telemetry.py). Leave it running in its own SSH window (or with tmux/nohup).

Built on Python's standard library only (http.server), so there is nothing extra to install.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import socket
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from config import LOG_DIR, REPO_ROOT, load_yaml  # noqa: E402
from reference.path import PRESETS, Path  # noqa: E402
from telemetry import DEFAULT_PORT  # noqa: E402

WEB_DIR = REPO_ROOT / "web"
PATH_DIR = REPO_ROOT / "paths"
TYPES = {".html": "text/html; charset=utf-8", ".js": "application/javascript", ".css": "text/css",
         ".png": "image/png", ".csv": "text/csv", ".json": "application/json",
         ".npz": "application/octet-stream", ".yaml": "text/plain; charset=utf-8"}


# ---- live telemetry -------------------------------------------------------------------------

class Live(object):
    """The newest run's telemetry, filled by a UDP listener thread, read by the HTTP threads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.run = None          # {"run", "path", "label", "duration", "simulated", "ended", ...}
        self.points = []

    def handle(self, msg):
        with self.lock:
            kind = msg.get("type")
            if kind == "start":
                self.run = dict(msg, ended=False, started=time.time())
                self.points = []
            elif self.run is None or msg.get("run") != self.run.get("run"):
                return
            elif kind == "step":
                # Columns 0-8 always; 9-12 = OptiTrack stats (frames, rejected, gap ms,
                # pose age ms), null in the simulator, which has no OptiTrack; 13-14 = wheel
                # speeds commanded / measured ([fl, fr, bl, br] rad/s); 15 = battery
                # {"front": V, "rear": V}, real robot only; 16 = mode (0 entry, 1 path, 2 end),
                # 17 = speed command along the path (m/s).
                self.points.append([msg["t"], msg["x"], msg["y"], msg["th"], msg["xr"],
                                    msg["yr"], msg["thr"], msg["ct"], msg["eh"],
                                    msg.get("fr"), msg.get("rej"), msg.get("gap"), msg.get("age"),
                                    msg.get("w"), msg.get("wm"), msg.get("bat"),
                                    msg.get("md"), msg.get("vc")])
            elif kind == "end":
                self.run.update(ended=True, stop_reason=msg.get("stop_reason"),
                                metrics=msg.get("metrics"), png=msg.get("png"), npz=msg.get("npz"))

    def snapshot(self, since):
        with self.lock:
            if self.run is None:
                return {"run": None}
            return {"run": self.run, "since": since, "total": len(self.points),
                    "points": self.points[since:]}


LIVE = Live()


def udp_listener(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", port))
    while True:
        data, _ = sock.recvfrom(65535)
        try:
            LIVE.handle(json.loads(data.decode()))
        except (ValueError, KeyError):
            pass


# ---- runs -------------------------------------------------------------------------------------

_meta_cache = {}


def run_info(npz):
    """Light summary of one run (cached by file modification time: reading npz is slow-ish)."""
    mtime = os.path.getmtime(npz)
    hit = _meta_cache.get(npz)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        with np.load(npz) as d:
            meta = json.loads(d["meta_json"].item()) if "meta_json" in d.files else {}
    except Exception:
        meta = {}
    from path_plots import run_label
    name = os.path.basename(npz)
    info = {
        "file": name, "time": mtime,
        "png": name.replace(".npz", ".png") if os.path.exists(npz.replace(".npz", ".png")) else None,
        "kind": "real" if meta.get("real_robot") else ("sim" if meta.get("simulated") or name.startswith("sim") else "?"),
        "controller": meta.get("controller"), "path": meta.get("path", {}).get("name"),
        "label": run_label(meta) if meta.get("path") else meta.get("controller", ""),
        "tag": meta.get("tag", ""), "metrics": meta.get("metrics", {}),
        "overrides": meta.get("overrides", {}), "stop_reason": meta.get("stop_reason"),
        "comparable": bool(meta.get("path")),
    }
    _meta_cache[npz] = (mtime, info)
    return info


def list_runs():
    files = sorted(glob.glob(str(LOG_DIR / "*.npz")), key=os.path.getmtime, reverse=True)
    return [run_info(f) for f in files if not os.path.basename(f).startswith("step_")]


def compare_png(names):
    from path_plots import compare_runs
    files = [str(LOG_DIR / os.path.basename(n)) for n in names]
    for f in files:
        if not os.path.exists(f):
            raise FileNotFoundError(os.path.basename(f))
    key = hashlib.md5("|".join(files).encode()).hexdigest()[:10]
    out = str(LOG_DIR / ("compare_%s.png" % key))
    newest = max(os.path.getmtime(f) for f in files)
    if not os.path.exists(out) or os.path.getmtime(out) < newest:
        compare_runs(files, out)
    return out


# ---- paths ------------------------------------------------------------------------------------

def path_settings(body):
    cfg = load_yaml("path")
    keys = ("speed", "accel", "laps", "smoothing", "end_hold_s")
    s = {k: cfg[k] for k in keys if k in cfg}
    for k in keys:
        if body.get(k) not in (None, ""):
            s[k] = int(body[k]) if k == "laps" else float(body[k])
    return s


def preview(body):
    pts = body.get("points") or []
    if len(pts) < 2:
        return {"ok": False, "error": "draw at least 2 points"}
    p = Path(pts, closed=bool(body.get("closed")), **path_settings(body))
    safety = load_yaml("safety")
    problem = p.check_bounds(safety["x_min"], safety["x_max"], safety["y_min"], safety["y_max"],
                             margin=safety["stop_margin"] + 0.15)
    d = p.to_dict(max_points=800)
    lap_n = len(p.lap_xy)
    step = max(1, lap_n // 800)
    # Curvature (1/radius) for the "tightest turn" number, averaged over ~6 cm: the raw
    # derivative of a sampled direction is spiky.
    k = np.abs(np.gradient(p.psi[:lap_n], p.s[:lap_n]))
    win = max(1, int(round(0.06 / p.ds)))
    k = np.convolve(k, np.ones(win) / win, "same")
    d.update(ok=True, warning=problem, speed_profile=np.round(p.v_brake[:lap_n:step], 3).tolist(),
             max_curvature=float(np.max(k[win:-win])) if len(k) > 2 * win else float(np.max(k)))
    return d


def save_path(body):
    name = re.sub(r"[^A-Za-z0-9_\-]", "_", (body.get("name") or "").strip())
    if not name:
        raise ValueError("give the path a name")
    if name in PRESETS:
        raise ValueError("%s is a preset name; pick another" % name)
    pts = [[round(float(x), 4), round(float(y), 4)] for x, y in body["points"]]
    data = {"name": name, "closed": bool(body.get("closed")), "points": pts}
    for k in ("speed", "smoothing", "laps"):
        if body.get(k) not in (None, ""):
            data[k] = body[k]
    PATH_DIR.mkdir(exist_ok=True)
    f = PATH_DIR / (name + ".yaml")
    with open(str(f), "w") as fh:
        fh.write("# Drawn in the web page (scripts/web.py), %s. Coordinates in meters, world frame.\n"
                 % time.strftime("%Y-%m-%d %H:%M"))
        yaml.safe_dump(data, fh, default_flow_style=None, sort_keys=False)
    return {"ok": True, "file": "paths/%s.yaml" % name}


def list_paths():
    cfg = load_yaml("path")
    out = []
    for name in PRESETS:
        p = Path.from_spec(name, cfg)
        out.append({"name": name, "preset": True, "closed": p.closed, "points": p.to_dict(300)["xy"]})
    for f in sorted(glob.glob(str(PATH_DIR / "*.yaml"))):
        try:
            with open(f) as fh:
                d = yaml.safe_load(fh)
            out.append(dict(d, preset=False, file="paths/" + os.path.basename(f)))
        except Exception:
            pass
    return out


# ---- HTTP ---------------------------------------------------------------------------------------

def json_safe(obj):
    """Replace NaN and +-inf with None (null), all the way down.

    Python's json.dumps writes float('nan') as the bare word NaN, but NaN is NOT valid JSON, so
    the browser's JSON.parse rejects the WHOLE response. One run with a NaN metric (e.g. a run
    that stopped at once, so its RMS errors are NaN) would blank the entire Runs tab.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        pass   # keep the terminal quiet

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(json_safe(body), allow_nan=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path):
        ext = os.path.splitext(path)[1]
        with open(path, "rb") as f:
            self._send(200, f.read(), TYPES.get(ext, "application/octet-stream"))

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/runs"):
                return self._file(str(WEB_DIR / "runs.html"))
            if u.path in ("/draw", "/live"):
                return self._file(str(WEB_DIR / (u.path[1:] + ".html")))
            if u.path == "/drive":                     # the Drive panel is on the Live page
                return self._file(str(WEB_DIR / "live.html"))
            if u.path.startswith("/static/"):
                return self._file(str(WEB_DIR / os.path.basename(u.path)))
            if u.path.startswith("/logs/"):
                f = LOG_DIR / os.path.basename(u.path)
                return self._file(str(f)) if f.exists() else self._send(404, {"error": "not found"})
            if u.path == "/api/runs":
                return self._send(200, list_runs())
            if u.path == "/api/compare":
                names = [n for n in q.get("runs", [""])[0].split(",") if n]
                if len(names) < 1:
                    return self._send(400, {"error": "pick runs"})
                return self._file(compare_png(names))
            if u.path == "/api/paths":
                return self._send(200, list_paths())
            if u.path == "/api/config":
                rc = load_yaml("roboclaw")
                return self._send(200, {"safety": load_yaml("safety"), "path": load_yaml("path"),
                                       "web": load_yaml("web"),
                                       "wheel_speed_max": load_yaml("robot").get("wheel_speed_max_rad_s"),
                                       "battery": {"min_v": rc.get("main_battery_min_v"),
                                                   "max_v": rc.get("main_battery_max_v")}})
            if u.path == "/api/live":
                return self._send(200, LIVE.snapshot(int(q.get("since", ["0"])[0])))
            if u.path == "/api/drive":
                return self._send(200, drive().status())
            if u.path == "/api/pose":
                return self._send(200, pose().status())
            return self._send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            return self._send(500, {"error": str(e)})

    def do_POST(self):
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if u.path == "/api/preview":
                return self._send(200, preview(body))
            if u.path == "/api/save_path":
                return self._send(200, save_path(body))
            if u.path == "/api/drive":
                d, action = drive(), body.get("action")
                if action == "enable":
                    return self._send(200, d.enable())
                if action == "disable":
                    return self._send(200, d.disable())
                return self._send(200, d.command(body.get("keys", []), body.get("scale"),
                                                 bool(body.get("stop"))))
            return self._send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            return self._send(400, {"ok": False, "error": str(e)})


_DRIVE = []


def drive():
    """The one WebDrive (keyboard driving), made on first use so the other pages work even
    where the robot code can't load the hardware."""
    if not _DRIVE:
        from web_drive import WebDrive
        _DRIVE.append(WebDrive())
    return _DRIVE[0]


_POSE = []
_POSE_LOCK = threading.Lock()


def pose():
    """The one WebPose (live OptiTrack pose for the floor drawings), made on first use."""
    with _POSE_LOCK:
        if not _POSE:
            from web_pose import WebPose
            _POSE.append(WebPose())
        return _POSE[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--telemetry-port", type=int, default=DEFAULT_PORT)
    args = ap.parse_args()
    threading.Thread(target=udp_listener, args=(args.telemetry_port,), daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    ips = sorted({a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)})
    print("Serving on port %d. Open on your laptop:  http://<this-jetson>:%d   (this machine: %s)"
          % (args.port, args.port, ", ".join(ips)))
    print("Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if _DRIVE:
            _DRIVE[0].disable()     # stop the motors and release the ports
        if _POSE:
            _POSE[0].close()


if __name__ == "__main__":
    main()
