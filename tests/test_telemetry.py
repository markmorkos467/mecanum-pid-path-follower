"""Tests for telemetry.py: the packets the Live page gets (controller info, OptiTrack stats)."""
import json
import socket

from runs import load_run_configs
from telemetry import TelemetrySender, controller_info, telemetry_hook, throttled


def test_controller_info_marks_overrides():
    configs, changed = load_run_configs(["ki=1"])
    info = controller_info(configs, changed)
    assert info["controller"] == "pid" and info["rate_hz"] == configs["pid"]["rate_hz"]
    assert info["gains"]["ki"] == 1 and info["gains"]["kp"] == configs["pid"]["kp"]
    assert info["overrides"] == {"pid.ki": 1}


def test_step_packet_carries_extra_fields_only_when_sent():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    tx = TelemetrySender(port=rx.getsockname()[1], every=2)
    calls = []

    def extra():
        calls.append(1)
        return {"fr": 120, "gap": 9.5}
    tx.start({}, info={"controller": "pid"})
    assert json.loads(rx.recv(65535))["info"]["controller"] == "pid"
    tx.step(0.0, (0, 0, 0), (0, 0, 0), 0.0, extra)     # skipped (every=2)
    tx.step(0.02, (0, 0, 0), (0, 0, 0), 0.0, extra)    # sent
    msg = json.loads(rx.recv(65535))
    assert msg["fr"] == 120 and msg["gap"] == 9.5 and len(calls) == 1
    tx.close()
    rx.close()


def test_hook_sends_wheel_speeds_and_turns_nan_into_null():
    """A failed encoder read logs nan; the packet must carry null instead, because the
    browser's JSON.parse rejects NaN and the Live page would stop updating."""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    tx = TelemetrySender(port=rx.getsockname()[1], every=1)

    class Path(object):
        def distance_to_path(self, x, y):
            return (0.01,)
    hook = telemetry_hook(tx, Path(), extra=lambda: {"bat": {"front": 12.1, "rear": 12.0}})
    f = {"t": 5.0, "x": 0, "y": 0, "theta": 0, "x_ref": 0, "y_ref": 0, "theta_ref": 0,
         "w_fl": 1.234, "w_fr": 2, "w_bl": 3, "w_br": 4,
         "meas_fl": float("nan"), "meas_fr": 2.1, "meas_bl": 2.9, "meas_br": 4.0}
    hook(f)
    raw = rx.recv(65535).decode()
    assert "NaN" not in raw
    msg = json.loads(raw)
    assert msg["w"] == [1.23, 2, 3, 4] and msg["wm"] == [None, 2.1, 2.9, 4.0]
    assert msg["bat"] == {"front": 12.1, "rear": 12.0} and msg["t"] == 0.0
    tx.close()


def test_throttled_reuses_the_last_value_between_reads():
    calls = []

    def read():
        calls.append(1)
        return {"n": len(calls)}
    f = throttled(read, 60.0)
    assert f() == {"n": 1} and f() == {"n": 1} and len(calls) == 1
    g = throttled(read, 0.0)
    g(); g()
    assert len(calls) == 3
