"""Tests for reference/path.py: geometry, the braking limit, entry point, and the drawn-path file."""
import math

import numpy as np
import pytest
import yaml

from reference.path import PRESETS, Path, preset_points

CFG = {"speed": 0.3, "accel": 0.3, "presets": {}}


def test_circle_length_and_direction():
    p = Path.from_spec("circle", CFG)            # radius 1, starts at the bottom, CCW
    assert p.length == pytest.approx(2 * math.pi, rel=1e-3)
    assert p.psi[0] == pytest.approx(0.0, abs=0.01)           # at the bottom, heading +x
    assert p.psi[-1] - p.psi[0] == pytest.approx(2 * math.pi, abs=0.02)   # one full turn


def test_rectangle_size_corners_and_length():
    cfg = {"rectangle": {"width": 3.0, "height": 1.0, "corner_radius": 0.2, "center": [0.5, 0.0]}}
    pts, closed = preset_points("rectangle", cfg)
    assert closed
    assert pts[:, 0].min() == pytest.approx(-1.0) and pts[:, 0].max() == pytest.approx(2.0)
    assert pts[:, 1].min() == pytest.approx(-0.5) and pts[:, 1].max() == pytest.approx(0.5)
    p = Path.from_spec("rectangle", dict(CFG, presets=cfg))
    # 2 * (straight width + straight height) + one full circle from the four quarter corners
    assert p.length == pytest.approx(2 * (2.6 + 0.6) + 2 * math.pi * 0.2, rel=0.01)


def test_line_angle():
    p = Path.from_spec("line", dict(CFG, presets={"line": {"length": 2.0, "angle_deg": 90}}))
    assert np.allclose(p.xy[0], [0, -1], atol=1e-6) and np.allclose(p.xy[-1], [0, 1], atol=1e-6)
    assert p.psi[0] == pytest.approx(math.pi / 2)


def test_braking_limit_reaches_zero_at_the_end():
    p = Path.from_spec("line", CFG)
    assert p.v_brake[0] == pytest.approx(0.3)
    assert p.v_brake[-1] == 0.0
    # v^2 = 2 a d: 0.15 m before the end, at most sqrt(2 * 0.3 * 0.15) = 0.3 m/s
    k = np.argmin(np.abs(p.s - (p.length - 0.15)))
    assert p.v_brake[k] == pytest.approx(0.3, abs=0.01)
    assert np.all(p.v_brake <= 0.3 + 1e-12)


def test_entry_point_offset_is_to_the_left():
    p = Path.from_spec("line", CFG)              # along +x: left is +y
    assert np.allclose(p.entry_point(0.04), p.xy[0] + [0, 0.04])
    assert np.allclose(p.entry_point(-0.04), p.xy[0] - [0, 0.04])


def test_starting_near_reorders_a_closed_path_only():
    p = Path.from_spec("circle", CFG)
    q = p.starting_near(0.0, 2.0)                # above the circle: nearest point (0, 1)
    assert np.allclose(q.xy[0], [0.0, 1.0], atol=0.01)
    assert q.length == pytest.approx(p.length, rel=1e-3)
    line = Path.from_spec("line", CFG)
    assert line.starting_near(1.0, 1.0) is line


def test_distance_to_path():
    p = Path.from_spec("circle", CFG)
    d = p.distance_to_path(np.array([0.0, 1.2, 0.0]), np.array([0.0, 0.0, -0.95]))
    assert d == pytest.approx([1.0, 0.2, 0.05], abs=2e-3)


def test_drawn_path_file(tmp_path):
    f = tmp_path / "wave.yaml"
    f.write_text(yaml.safe_dump({"name": "wave", "closed": False, "speed": 0.2,
                                 "points": [[-1, 0], [0, 0.5], [1, 0]]}))
    p = Path.from_spec(str(f), CFG)
    assert p.name == "wave" and p.speed == 0.2
    assert np.allclose(p.xy[0], [-1, 0], atol=1e-6) and np.allclose(p.xy[-1], [1, 0], atol=1e-6)


def test_set_override_beats_a_path_file(tmp_path):
    from runs import load_run_configs, make_path
    f = tmp_path / "p.yaml"
    f.write_text("name: p\nclosed: false\npoints: [[0, 0], [1, 0]]\nspeed: 0.2\n")
    configs, changed = load_run_configs([])
    assert make_path(configs, path_file=str(f))[0].speed == 0.2
    configs, changed = load_run_configs(["path.speed=0.45"])
    assert make_path(configs, path_file=str(f), changed=changed)[0].speed == 0.45


@pytest.mark.parametrize("name", PRESETS)
def test_presets_fit_in_the_workspace(name):
    from config import load_yaml
    p = Path.from_spec(name, load_yaml("path"))
    assert p.check_bounds(-2.5, 2.5, -2.5, 2.5, margin=0.3) is None


def test_racetrack_is_lines_and_round_arcs_clear_of_the_floor_obstacles():
    """The racetrack closes on itself, is ~8.4 m, never turns tighter than its 0.6 m radius (no
    rectangle-style 0.3 m corners), and the robot's corners (0.23 m) stay clear of the obstacles."""
    from config import load_yaml
    cfg = load_yaml("path")
    pts, closed = preset_points("racetrack", cfg["presets"])
    assert closed and np.hypot(*(pts[-1] - pts[0])) < 0.01          # last point meets the first
    p = Path.from_spec("racetrack", cfg)
    assert p.length == pytest.approx(8.4, abs=0.1)
    kappa = np.abs(np.gradient(p.psi, p.s))
    assert np.percentile(kappa, 99.5) < 1 / 0.58                    # tightest turn r = 0.6 m
    assert np.mean(kappa < 0.05) > 0.3                              # and real straights
    for o in load_yaml("web")["obstacles"]:
        gap = np.hypot(p.xy[:, 0] - o["x"], p.xy[:, 1] - o["y"]).min()
        assert gap - 0.23 - o["diameter_in"] * 0.0254 / 2 > 0.2
