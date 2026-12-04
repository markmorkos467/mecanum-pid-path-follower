"""Tests for reference/tracker.py: closest point, cross-track sign, speed, and the run's modes."""
import numpy as np
import pytest

from config import load_yaml
from reference.path import Path
from reference.tracker import END, ENTRY, PATH, PathTracker

CFG = {"speed": 0.25, "accel": 0.5, "end_hold_s": 1.0, "presets": {}}


def _line(**kw):
    return Path.from_spec("line", dict(CFG, **kw))       # (-1, 0) -> (1, 0), along +x


def test_cross_track_sign_and_road_frame():
    """On a line along +x, a robot 3 cm to the right of it (y lower) has the path on its
    left: e_ct = +0.03; t = +x, n = +y (left)."""
    tr = PathTracker(_line())
    tr.mode = PATH
    ref = tr.update((-0.9, -0.03, 0.0), 0.02)
    assert ref.mode == PATH
    assert ref.e_ct == pytest.approx(0.03, abs=1e-6)
    assert ref.t == pytest.approx((1.0, 0.0)) and ref.n == pytest.approx((0.0, 1.0))
    assert ref.target[0] == pytest.approx(-0.9, abs=0.003) and ref.target[1] == pytest.approx(0.0)


def test_speed_ramps_from_rest_and_brakes_at_the_end():
    tr = PathTracker(_line())
    tr.mode = PATH
    assert tr.update((-1.0, 0.0, 0.0), 0.02).v == pytest.approx(0.01)   # accel 0.5 * 0.02 s
    for x in np.linspace(-1.0, 0.95, 200):                             # drive along it
        ref = tr.update((x, 0.0, 0.0), 0.02)
        if x < 0.8:
            v_cruise = ref.v
    assert v_cruise == pytest.approx(0.25)                             # 5 cm before the end:
    assert ref.v == pytest.approx(np.sqrt(2 * 0.5 * 0.05), abs=0.01)


def test_entry_then_path_then_end_hold_then_finished():
    tr = PathTracker(_line(), entry_radius=0.02)
    ref = tr.update((-1.0, 0.5, 0.0), 0.02)
    assert ref.mode == ENTRY and ref.target == pytest.approx((-1.0, 0.0))
    assert tr.update((-1.0, 0.01, 0.0), 0.02).mode == PATH            # within 2 cm
    tr.k = len(tr.path.s) - 1
    assert tr.update((1.0, 0.0, 0.0), 0.02).mode == END
    assert not tr.finished
    for _ in range(50):                                                # 1 s hold
        tr.update((1.0, 0.0, 0.0), 0.02)
    assert tr.finished


def test_entry_offset_and_stall():
    tr = PathTracker(_line(), entry_offset=0.04)
    assert tr.entry == pytest.approx((-1.0, 0.04))
    # stuck 3 cm away (motor deadband): after 0.5 s without progress it starts anyway
    modes = [tr.update((-1.0, 0.07, 0.0), 0.02).mode for _ in range(30)]
    assert modes[0] == ENTRY and modes[-1] == PATH


def test_closest_point_does_not_jump_across_a_crossing():
    """The figure 8 crosses itself at the center: the closest point must stay on the branch
    the robot is driving, not jump to the other one."""
    p = Path.from_spec("figure8", load_yaml("path"))
    tr = PathTracker(p)
    tr.mode = PATH
    k_cross = int(np.argmin(np.hypot(p.xy[:, 0], p.xy[:, 1])[10:len(p.xy) // 2])) + 10
    k_prev = 0
    for k in range(0, k_cross + 200, 10):      # drive along the path through the crossing
        tr.update((p.xy[k, 0], p.xy[k, 1], 0.0), 0.02)
        assert tr.k >= k_prev
        k_prev = tr.k
    assert abs(tr.k - (k_cross + 190)) < 20


def test_min_speed_keeps_the_robot_out_of_the_friction_deadband():
    """The speed along the path never drops below min_speed: not at the start (the ramp from
    rest would ask for 0.01 m/s) and not 4 cm before the end (braking alone: sqrt(2 a d) =
    0.2 m/s), so open-loop wheels never sit in their static-friction deadband."""
    tr = PathTracker(_line(), min_speed=0.24)
    tr.mode = PATH
    ref = tr.update((-0.99, 0.0, 0.0), 0.02)              # just started: ramp would give 0.01
    assert ref.v == pytest.approx(0.24)
    for x in np.linspace(-0.9, 0.96, 200):                # drive to 4 cm before the end
        ref = tr.update((x, 0.0, 0.0), 0.02)
    assert ref.mode == PATH and ref.v == pytest.approx(0.24)   # braking alone: ~0.2 m/s
