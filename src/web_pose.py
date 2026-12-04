"""The robot's live OptiTrack pose for the web pages (Draw, Live, Drive), even when no run is going.

scripts/web.py is a separate program from run_real.py, so it opens its OWN OptiTrack listener
(hardware/optitrack.py). That is safe only with MULTICAST streaming (config/mocap.yaml
use_multicast: true): Motive sends each frame once to a group address, and every program that
joined the group gets its own copy, so run_real.py loses nothing. With UNICAST, Motive sends to
one port on this computer and only ONE of the programs listening there gets each packet: the web
page would steal frames from the controller. So in unicast mode this stays off, and the pages
show the robot only during runs (from run_real.py's telemetry).

The listener starts when a page first asks for the pose and stops after idle_stop_s with no
requests (no page open, or the tab hidden), so web.py costs nothing when nobody is looking.
If it can't start (no OptiTrack reachable from this computer), it tries again every retry_s.
"""
import threading
import time

from config import load_machine_config, load_yaml


class WebPose(object):

    def __init__(self, source_factory=None, cfg=None, multicast=None):
        """source_factory: () -> a PoseSource with read() and close() (default: OptiTrack). For tests."""
        cfg = cfg if cfg is not None else load_yaml("web")
        self.idle_stop = float(cfg.get("pose_idle_stop_s", 60))
        self.retry = float(cfg.get("pose_retry_s", 5))
        self.stale = float(cfg.get("pose_stale_s", 0.5))
        if multicast is None:
            multicast = bool(load_yaml("mocap").get("use_multicast", True))
        self.multicast = multicast
        self._factory = source_factory or self._optitrack
        self._lock = threading.Lock()
        self.source = None
        self.error = None
        self._last_try = -1e9
        self._last_request = 0.0
        self._watcher = None

    @staticmethod
    def _optitrack():
        from hardware.optitrack import OptiTrackPoseSource
        return OptiTrackPoseSource.from_config(load_machine_config())

    def status(self):
        """The newest pose for /api/pose. Starts the listener if needed."""
        now = time.monotonic()
        if not self.multicast:
            return {"ok": False, "error": "OptiTrack is on unicast (mocap.yaml): shown only during runs"}
        with self._lock:
            self._last_request = now
            if self.source is None and now - self._last_try >= self.retry:
                self._last_try = now
                try:
                    self.source = self._factory()
                    self.error = None
                    if self._watcher is None:
                        self._watcher = threading.Thread(target=self._watch, daemon=True)
                        self._watcher.start()
                except Exception as e:          # no OptiTrack here, network down, ...
                    self.source = None
                    self.error = "OptiTrack: %s" % e
            src, err = self.source, self.error
        if src is None:
            return {"ok": False, "error": err or "starting OptiTrack..."}
        p = src.read()
        if p is None:
            return {"ok": False, "error": "no OptiTrack frames for the robot's rigid body yet"}
        age = time.monotonic() - p.t
        return {"ok": True, "x": round(p.x, 4), "y": round(p.y, 4), "th": round(p.theta, 4),
                "age": round(age, 3), "stale": age > self.stale}

    def _watch(self):
        """Close the listener once no page has asked for idle_stop seconds."""
        while True:
            time.sleep(1.0)
            with self._lock:
                if self.source is not None and time.monotonic() - self._last_request > self.idle_stop:
                    src, self.source = self.source, None
                    self._watcher = None
                else:
                    continue
            try:
                src.close()
            except Exception:
                pass
            return

    def close(self):
        with self._lock:
            src, self.source = self.source, None
        if src is not None:
            src.close()
