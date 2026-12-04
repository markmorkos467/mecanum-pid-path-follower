"""Tests for control/pid.py, control/position_pid.py, and the whole loop in simulation."""
import math

import numpy as np
import pytest

from config import RobotParams, load_yaml
from control.pid import PID
from control.position_pid import PositionController
from reference.tracker import END, ENTRY, PATH, Reference
from runs import finish_run, load_run_configs, make_path
from sim.runner import build_sim, run_sim


def test_p_only_is_proportional():
    pid = PID(kp=2.0)
    assert pid.update(0.5, 0.02) == pytest.approx(1.0)
    assert (pid.p, pid.i, pid.d) == (pytest.approx(1.0), 0.0, 0.0)


def test_integral_removes_steady_error_on_an_integrator_with_a_disturbance():
    # plant: dx/dt = u + w (w = -0.1, like a slow wheel). P alone settles at an offset; PI at 0.
    def run(ki):
        pid, x = PID(kp=2.0, ki=ki), 0.0
        for _ in range(3000):
            x += 0.01 * (pid.update(1.0 - x, 0.01) - 0.1)
        return 1.0 - x
    assert run(0.0) == pytest.approx(0.05, abs=1e-3)    # offset = w / kp
    assert abs(run(1.0)) < 1e-3


def test_anti_windup_stops_integrating_while_saturated():
    pid = PID(kp=1.0, ki=10.0, out_limit=0.5)
    for _ in range(500):
        pid.update(5.0, 0.01)          # big error, output stuck at the limit
    assert pid.u == pytest.approx(0.5)
    assert abs(pid.integral) < 0.1     # without anti-windup it would be ~25


def test_angle_error_is_wrapped_the_short_way():
    pid = PID(kp=1.0, wrap=True)
    assert pid.update(math.radians(350), 0.02) == pytest.approx(math.radians(-10))


def test_d_term_reacts_to_change():
    pid = PID(kd=1.0)
    pid.update(0.0, 0.1)
    assert pid.update(0.1, 0.1) == pytest.approx(1.0)


# ---- the position controller ----------------------------------------------------------------

def _controller(**gains):
    cfg = dict(load_yaml("pid"), kp=2.0, ki=0.0, kd=0.0, out_limit=0.4)
    cfg.update(gains)
    return PositionController(RobotParams(load_yaml("robot")), cfg, {"kp": 2.0, "speed": 0.3})


def test_path_mode_cruise_plus_sideways_correction_and_no_turning():
    c = _controller()
    ref = Reference(PATH, (0.0, 0.0), t=(1.0, 0.0), n=(0.0, 1.0), e_ct=0.05, v=0.3, s=0.0)
    u = c.compute((0.0, -0.05, 0.0), ref)
    assert u == pytest.approx([0.3, 2.0 * 0.05, 0.0])    # forward at v, left at kp * e_ct


def test_command_is_rotated_by_the_measured_heading():
    """Facing +y (90 deg), "move along world +x" is body -y (to the robot's right)."""
    c = _controller()
    ref = Reference(PATH, (0.0, 0.0), t=(1.0, 0.0), n=(0.0, 1.0), e_ct=0.0, v=0.3, s=0.0)
    u = c.compute((0.0, 0.0, math.pi / 2), ref)
    assert u == pytest.approx([0.0, -0.3, 0.0], abs=1e-9)


def test_point_modes_limit_the_speed_vector_not_each_axis():
    c = _controller(kp=10.0)
    u = c.compute((0.0, 0.0, 0.0), Reference(END, (1.0, 0.5)))
    assert np.hypot(u[0], u[1]) == pytest.approx(0.4)        # pid.yaml out_limit
    assert u[1] / u[0] == pytest.approx(0.5)                 # straight at the target
    u = c.compute((0.0, 0.0, 0.0), Reference(ENTRY, (0.0, 0.1)))
    assert u == pytest.approx([0.0, 0.2, 0.0])               # entry kp 2 * 0.1 m


def test_integral_is_handed_over_at_the_end():
    c = _controller(ki=5.0)
    ref = Reference(PATH, (0.0, 0.0), t=(1.0, 0.0), n=(0.0, 1.0), e_ct=0.02, v=0.2, s=0.0)
    for _ in range(50):
        c.compute((0.0, -0.02, 0.0), ref)
    i_ct = c.pid_ct.integral
    c.compute((0.0, 0.0, 0.0), Reference(END, (0.0, 0.0)))
    assert c.pid_y.integral == pytest.approx(i_ct, rel=0.05)  # along n = +y
    assert abs(c.pid_x.integral) < 1e-9


# ---- closed loop in the simulator -----------------------------------------------------------

@pytest.mark.parametrize("preset", ["square", "rectangle", "circle", "figure8"])
def test_pid_follows_presets_in_sim(preset):
    configs, _ = load_run_configs()
    path, problem = make_path(configs, preset)
    assert problem is None
    setup = build_sim(path, configs, seed=1)
    logger = run_sim(setup)
    assert setup.loop.stop_reason is None and setup.loop.done
    _, _, m = finish_run(logger, path, {"configs": configs}, "test", setup.robot.wheel_speed_max,
                         use_true_pose=True, plot=False)
    assert m["cross_track_rms_cm"] < 2.0
    assert m["end_error_cm"] < 2.0
    assert m["wheel_saturation_pct"] == 0


def test_run_from_elsewhere_drives_to_the_path_first():
    configs, _ = load_run_configs()
    path, _ = make_path(configs, "square")
    path = path.starting_near(0.5, -1.4)
    setup = build_sim(path, configs, seed=2, start=(0.5, -1.4, 30.0))
    logger = run_sim(setup)
    assert setup.loop.done
    modes = logger.as_arrays()["mode"]
    assert modes[0] == 0 and 1 in modes and modes[-1] == 2


def test_step_offset_start_gives_step_metrics():
    configs, changed = load_run_configs(["path.entry.offset=0.04"])
    path, _ = make_path(configs, "line", changed=changed)
    setup = build_sim(path, configs, seed=0)
    logger = run_sim(setup)
    _, _, m = finish_run(logger, path, {"configs": configs}, "test", setup.robot.wheel_speed_max,
                         use_true_pose=True, plot=False)
    assert m["step_cm"] == pytest.approx(-4.0, abs=0.3)      # robot left of the path
    assert 0 <= m["overshoot_pct"] < 60 and m["settle_s"] < 3.0
