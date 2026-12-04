"""Tests for web_drive.py (the web page's keyboard driving), with a fake actuator: no hardware."""
import time

import numpy as np

from config import RobotParams, load_yaml
from web_drive import WebDrive, keys_to_direction


class FakeActuator(object):
    def __init__(self):
        self.sent = []
        self.closed = False
        self.measured = np.zeros(4)

    def send(self, w):
        self.sent.append(np.array(w))
        self.measured = np.array(w)

    def close(self):
        self.closed = True


def make(**cfg):
    acts = []

    def factory():
        acts.append(FakeActuator())
        return acts[-1]
    c = dict(load_yaml("teleop"), rate_hz=100, accel_max=[100, 100, 100], **cfg)
    return WebDrive(actuator_factory=factory, cfg=c, robot=RobotParams.load()), acts


def wait_until(cond, timeout=1.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_keys_combine_and_cancel():
    assert np.allclose(keys_to_direction({"w", "a"}), [1, 1, 0])     # diagonal
    assert np.allclose(keys_to_direction({"w", "s"}), [0, 0, 0])     # opposite keys cancel
    assert np.allclose(keys_to_direction({"e", "x", "?"}), [0, 0, -1])


def test_forward_key_drives_all_wheels_forward_then_stops():
    d, acts = make()
    assert d.enable()["enabled"]
    d.command(["w"])
    assert wait_until(lambda: acts[0].sent and acts[0].sent[-1].min() > 1.0)   # all wheels +
    w = acts[0].sent[-1]
    assert np.allclose(w, w[0])                       # straight: equal wheel speeds
    d.command([])                                     # key released
    assert wait_until(lambda: np.allclose(acts[0].sent[-1], 0))
    d.disable()
    assert acts[0].closed and not d.status()["enabled"]


def test_deadman_stops_when_messages_stop():
    d, acts = make(web_deadman_s=0.1)
    d.enable()
    d.command(["w"])
    assert wait_until(lambda: acts[0].sent and acts[0].sent[-1].min() > 1.0)
    # no further messages: within ~0.1 s the keys are dropped and the robot stops
    assert wait_until(lambda: np.allclose(acts[0].sent[-1], 0), timeout=1.0)
    d.disable()


def test_idle_release_closes_the_ports():
    d, acts = make(web_idle_release_s=0.1)
    d.enable()
    assert wait_until(lambda: not d.status()["enabled"], timeout=1.0)
    assert acts[0].closed and "released" in d.status()["error"]


def test_enable_failure_is_reported_not_raised():
    def broken():
        raise IOError("port in use")
    d = WebDrive(actuator_factory=broken, cfg=load_yaml("teleop"), robot=RobotParams.load())
    st = d.enable()
    assert not st["enabled"] and "port in use" in st["error"]
