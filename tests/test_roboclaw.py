"""Tests for hardware/roboclaw.py and roboclaw_actuator.py, with a fake RoboClaw (no hardware).

To check the real controllers (no motion):  python scripts/roboclaw_test.py --info
"""
import math
import struct

import numpy as np
import pytest

from hardware.roboclaw import RoboClaw, RoboClawError, crc16, write_packet
from hardware.roboclaw_actuator import RoboClawWheelActuator


class FakePort(object):
    """Records what was written; answers reads with replies we queue up."""

    def __init__(self):
        self.written = []
        self.replies = []      # list of bytes, one per write() call
        self.pending = b""

    def reset_input_buffer(self):
        self.pending = b""

    def write(self, data):
        self.written.append(bytes(data))
        if self.replies:
            self.pending += self.replies.pop(0)

    def read(self, n):
        out, self.pending = self.pending[:n], self.pending[n:]
        return out

    def close(self):
        pass


def reply(address, command, data):
    """What a real RoboClaw would send back for a read command."""
    return data + struct.pack(">H", crc16(bytes(bytearray([address, command])) + data))


def test_crc16_known_value():
    # CRC-16/XMODEM (same polynomial and start value) check value for "123456789".
    assert crc16(b"123456789") == 0x31C3


def test_write_packet_layout():
    # Duty M1M2 = 0, 0 at address 0x80: [0x80, 34, 0,0, 0,0, crc_hi, crc_lo]
    p = write_packet(0x80, 34, b"\x00\x00\x00\x00")
    assert p[:6] == b"\x80\x22\x00\x00\x00\x00"
    assert struct.unpack(">H", p[6:])[0] == crc16(p[:6])


def test_duty_and_speed_packets():
    port = FakePort()
    port.replies = [b"\xff", b"\xff"]
    rc = RoboClaw(port, 0x80)
    rc.duty(0.5, -1.0)
    assert port.written[0][2:6] == struct.pack(">hh", 16384, -32767)
    rc.speed(1000, -200)
    assert port.written[1][1] == 37
    assert port.written[1][2:10] == struct.pack(">ii", 1000, -200)


def test_read_speed_uses_the_signed_value_not_the_status_byte():
    port = FakePort()
    port.replies = [reply(0x81, 19, struct.pack(">iB", 1500, 1)),     # status byte set, speed +
                    reply(0x81, 19, struct.pack(">iB", -1500, 1))]
    rc = RoboClaw(port, 0x81)
    assert rc.read_speed(2) == 1500
    assert rc.read_speed(2) == -1500


def test_bad_crc_is_retried_then_fails():
    port = FakePort()
    good = reply(0x80, 24, struct.pack(">H", 121))
    bad = good[:-1] + bytes(bytearray([good[-1] ^ 1]))
    port.replies = [bad, good]
    assert RoboClaw(port).read_main_battery() == pytest.approx(12.1)
    port.replies = [bad, bad, bad]
    with pytest.raises(RoboClawError):
        RoboClaw(port).read_main_battery()


def test_missing_ack_raises():
    with pytest.raises(RoboClawError):
        RoboClaw(FakePort()).duty(0, 0)


def test_version_and_pid_roundtrip():
    port = FakePort()
    port.replies = [reply(0x80, 21, b"USB Roboclaw 2x7a v4.2.8\n\0")]
    assert RoboClaw(port).read_version() == "USB Roboclaw 2x7a v4.2.8"

    port = FakePort()
    port.replies = [b"\xff"]
    RoboClaw(port).set_velocity_pid(1, p=2.5, i=0.25, d=0.0, qpps=4400)
    d, p, i, q = struct.unpack(">IIII", port.written[0][2:18])   # manual order: D, P, I, QPPS
    assert (d, p, i, q) == (0, int(2.5 * 65536), int(0.25 * 65536), 4400)


class FakeRC(object):
    def __init__(self):
        self.calls = []
        self.speeds = {1: 0, 2: 0}

    def speed(self, m1, m2, accel=0):
        self.calls.append(("speed", m1, m2))

    def duty(self, m1, m2):
        self.calls.append(("duty", m1, m2))

    def read_speed(self, ch):
        return self.speeds[ch]

    def stop(self):
        self.calls.append(("stop",))


CFG = {
    "controllers": {"front": {"address": 0x80, "m1": "fl", "m2": "fr"},
                    "rear": {"address": 0x81, "m1": "bl", "m2": "br"}},
    "invert": {"fl": False, "fr": True, "bl": False, "br": True},
    "encoder_counts_per_rev": 720, "qpps": 4400,
}


def test_actuator_maps_wheels_units_and_invert():
    front, rear = FakeRC(), FakeRC()
    act = RoboClawWheelActuator({"front": front, "rear": rear}, CFG)
    # top speed = 4400 counts/s / 720 counts per turn = 6.11 turns/s; 1 turn/s = 720 counts/s
    act.send([2 * math.pi, 2 * math.pi, -math.pi, 0.0])
    d = 720.0 / 4400
    assert front.calls[-1] == ("duty", pytest.approx(d), pytest.approx(-d))   # fr inverted
    assert rear.calls[-1] == ("duty", pytest.approx(-d / 2), pytest.approx(0))

    front.speeds = {1: 360, 2: -720}   # fr is inverted, so -720 counts/s is +1 turn/s forward
    assert np.allclose(act.read_speeds()[:2], [math.pi, 2 * math.pi])


def test_actuator_reads_currents_in_wheel_order():
    front, rear = FakeRC(), FakeRC()
    front.read_currents = lambda: (0.5, -1.25)     # fl, fr (sign dropped)
    rear.read_currents = lambda: (0.75, 2.0)       # bl, br
    act = RoboClawWheelActuator({"front": front, "rear": rear}, CFG)
    assert np.allclose(act.read_currents(), [0.5, 1.25, 0.75, 2.0])

    def broken():
        raise IOError("no reply")
    rear.read_currents = broken                    # a failed read gives nan, not a crash
    c = act.read_currents()
    assert np.allclose(c[:2], [0.5, 1.25]) and np.all(np.isnan(c[2:]))


def test_actuator_duty_mode_scales_by_top_speed():
    front, rear = FakeRC(), FakeRC()
    act = RoboClawWheelActuator({"front": front, "rear": rear}, CFG)
    act.send([act.top_speed / 2, 0, 0, 0])
    assert front.calls[-1][1] == pytest.approx(0.5)


def test_actuator_rejects_bad_mapping():
    bad = dict(CFG, controllers={"front": {"address": 0x80, "m1": "fl", "m2": "fl"},
                                 "rear": {"address": 0x81, "m1": "bl", "m2": "br"}})
    with pytest.raises(ValueError):
        RoboClawWheelActuator({"front": FakeRC(), "rear": FakeRC()}, bad)
