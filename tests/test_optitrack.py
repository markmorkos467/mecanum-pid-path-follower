"""Tests for hardware/optitrack.py that don't need Motive: the frame handling only."""
import math

from hardware.optitrack import FROZEN_FRAMES, OptiTrackPoseSource, to_world


def bare_source():
    # Skip __init__ (it starts the network client) and set only what the callback uses.
    src = OptiTrackPoseSource.__new__(OptiTrackPoseSource)
    src.rigid_body_id = 2
    src.rotation, src.yaw_offset = math.radians(90.0), 0.0
    src.latest, src.frames, src.rejected = None, 0, 0
    src._last_raw, src._repeats = None, 0
    src._last_arrival, src._max_gap = None, 0.0
    return src


def test_rotation_moves_position_and_heading_together():
    x, y, th = to_world(1.0, 0.0, 0.0, math.radians(90.0), 0.0)
    assert abs(x) < 1e-12 and abs(y - 1.0) < 1e-12        # Motive +x is world +y
    assert abs(th - math.radians(90.0)) < 1e-12           # and so is the heading


def test_untracked_frames_are_ignored():
    src = bare_source()
    src._on_rigid_body(2, (1.0, 2.0, 0.1), (0, 0, 0, 1), False)
    assert src.read() is None and src.rejected == 1


def test_other_rigid_bodies_are_ignored():
    src = bare_source()
    src._on_rigid_body(5, (1.0, 2.0, 0.1), (0, 0, 0, 1), True)
    assert src.read() is None and src.frames == 0


def test_frozen_pose_stops_updating():
    src = bare_source()
    for i in range(FROZEN_FRAMES + 5):
        src._on_rigid_body(2, (1.0, 2.0, 0.1), (0, 0, 0, 1), True)   # identical every frame
    assert src.rejected == 5
    t_frozen = src.read().t
    src._on_rigid_body(2, (1.0, 2.0, 0.1), (0, 0, 0, 1), True)
    assert src.read().t == t_frozen                       # no new pose while frozen
    src._on_rigid_body(2, (1.0001, 2.0, 0.1), (0, 0, 0, 1), True)   # real jitter again
    assert src.read().t > t_frozen


def test_stats_report_counts_and_longest_gap(monkeypatch):
    import hardware.optitrack as ot
    clock = [100.0]
    monkeypatch.setattr(ot.time, "monotonic", lambda: clock[0])
    src = bare_source()
    for dt in (0.0, 0.008, 0.008, 0.150, 0.008):      # one 150 ms Wi-Fi gap
        clock[0] += dt
        src._on_rigid_body(2, (1.0 + clock[0], 2.0, 0.1), (0, 0, 0, 1), True)
    s = src.stats()
    assert s["fr"] == 5 and s["rej"] == 0
    assert abs(s["gap"] - 150.0) < 0.01 and s["age"] == 0.0
    clock[0] += 0.004
    src._on_rigid_body(2, (9.0, 2.0, 0.1), (0, 0, 0, 1), True)
    assert abs(src.stats()["gap"] - 4.0) < 0.01         # the gap resets after each report
