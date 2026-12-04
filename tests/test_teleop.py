"""Tests for teleop.py: key hold timing (dead-man), ramping, stop, speed scale."""
import numpy as np

from teleop import KeyHold, Teleop, rate_limit


def make():
    return Teleop([0.4, 0.6, 1.5], [0.8, 0.8, 3.0], hold_first=0.6, hold_repeat=0.15)


def test_single_press_holds_for_first_window_then_releases():
    h = KeyHold(0.6, 0.15)
    h.press("w", 0.0)
    assert h.current(0.5) == "w"
    assert h.current(0.61) is None


def test_auto_repeat_switches_to_short_window():
    h = KeyHold(0.6, 0.15)
    h.press("w", 0.0)
    h.press("w", 0.5)          # first auto-repeat after the delay
    h.press("w", 0.53)
    assert h.current(0.65) == "w"
    assert h.current(0.69) is None   # let go: stops 0.15 s after the last repeat


def test_new_key_replaces_old_and_gets_first_window():
    h = KeyHold(0.6, 0.15)
    h.press("w", 0.0)
    h.press("w", 0.03)
    h.press("a", 0.05)
    assert h.current(0.5) == "a"


def test_rate_limit_caps_change_per_step():
    u = rate_limit([0, 0, 0], [1.0, -1.0, 0.01], [0.8, 0.8, 3.0], 0.05)
    assert np.allclose(u, [0.04, -0.04, 0.01])


def test_command_ramps_up_and_back_down_when_released():
    t = make()
    t.handle_key("W", 0.0)               # capitals work too
    for i in range(11):
        u = t.step(i * 0.05, 0.05)
    assert np.allclose(u, [0.4, 0, 0])   # 0.04 per step: full speed after 0.5 s...
    for i in range(11, 30):              # ...no more keys: released at 0.6 s, ramps down
        u = t.step(i * 0.05, 0.05)
    assert np.allclose(u, 0)


def test_space_stops_at_once_and_x_quits():
    t = make()
    t.handle_key("q", 0.0)
    t.step(0.0, 0.05)
    t.step(0.05, 0.05)
    assert t.u[2] > 0
    t.handle_key(" ", 0.1)
    assert np.allclose(t.u, 0) and np.allclose(t.step(0.1, 0.05), 0)
    t.handle_key("x", 0.2)
    assert t.quit


def test_speed_scale_limits():
    t = make()
    for _ in range(20):
        t.handle_key("+", 0.0)
    assert t.scale == 1.5
    for _ in range(20):
        t.handle_key("-", 0.0)
    assert t.scale == 0.3
    t.handle_key("d", 0.0)
    assert np.allclose(t.target(0.0), [0, -0.18, 0])
