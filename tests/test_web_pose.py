"""WebPose: the live OptiTrack pose behind /api/pose (src/web_pose.py), with a fake pose source."""
import time

from interfaces import PoseMeasurement
from web_pose import WebPose

CFG = {"pose_idle_stop_s": 60, "pose_retry_s": 5, "pose_stale_s": 0.5}


class FakeSource(object):
    def __init__(self, pose=None):
        self.pose, self.closed = pose, False

    def read(self):
        return self.pose

    def close(self):
        self.closed = True


def test_reports_the_newest_pose():
    src = FakeSource(PoseMeasurement(1.0, -0.5, 0.3, time.monotonic()))
    st = WebPose(lambda: src, CFG, multicast=True).status()
    assert st["ok"] and st["x"] == 1.0 and st["y"] == -0.5 and st["th"] == 0.3
    assert not st["stale"]


def test_old_pose_is_stale():
    src = FakeSource(PoseMeasurement(0.0, 0.0, 0.0, time.monotonic() - 2.0))
    st = WebPose(lambda: src, CFG, multicast=True).status()
    assert st["ok"] and st["stale"]


def test_no_frames_yet():
    st = WebPose(lambda: FakeSource(None), CFG, multicast=True).status()
    assert not st["ok"] and "no OptiTrack frames" in st["error"]


def test_unicast_never_opens_a_listener():
    """With unicast, a second listener would steal frames from run_real.py."""
    opened = []
    wp = WebPose(lambda: opened.append(1) or FakeSource(), CFG, multicast=False)
    assert not wp.status()["ok"]
    assert opened == []


def test_failed_start_waits_before_retrying():
    tries = []

    def broken():
        tries.append(1)
        raise OSError("no network")
    wp = WebPose(broken, CFG, multicast=True)
    st = wp.status()
    assert not st["ok"] and "no network" in st["error"]
    wp.status()
    assert len(tries) == 1          # within pose_retry_s: no second try


def test_close_closes_the_source():
    src = FakeSource(PoseMeasurement(0.0, 0.0, 0.0, time.monotonic()))
    wp = WebPose(lambda: src, CFG, multicast=True)
    wp.status()
    wp.close()
    assert src.closed and wp.source is None
