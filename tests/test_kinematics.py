"""Tests for models/kinematics.py and utils/angles.py.

Run all tests with:  pytest        (or a single file:  pytest tests/test_kinematics.py -v)
pytest finds functions named test_* and reports any failed `assert`.
"""
import numpy as np
import pytest

from config import RobotParams
from models.kinematics import MecanumKinematics, scale_to_limit, step
from utils.angles import unwrap_near, wrap_to_pi


# A "fixture" is a reusable test input: pytest passes it to any test with a parameter of the same name.
@pytest.fixture
def kin():
    return MecanumKinematics.from_params(RobotParams.load())


def test_ik_then_fk_returns_original_velocity(kin):
    rng = np.random.RandomState(0)
    for _ in range(100):
        u = rng.uniform(-1, 1, 3)
        np.testing.assert_allclose(kin.forward(kin.inverse(u)), u, atol=1e-12)


def test_pure_forward_spins_all_wheels_equally(kin):
    w = kin.inverse([0.5, 0.0, 0.0])
    np.testing.assert_allclose(w, 0.5 / kin.r)


def test_strafe_left_wheel_pattern(kin):
    fl, fr, bl, br = kin.inverse([0.0, 0.5, 0.0])
    assert fl < 0 and br < 0 and fr > 0 and bl > 0     # diagonal pairs
    assert np.isclose(fl, br) and np.isclose(fr, bl)


def test_rotate_ccw_left_back_right_forward(kin):
    fl, fr, bl, br = kin.inverse([0.0, 0.0, 1.0])
    assert fl < 0 and bl < 0 and fr > 0 and br > 0


def test_scale_to_limit_keeps_direction():
    w = np.array([20.0, 10.0, -5.0, 0.0])
    s = scale_to_limit(w, 10.0)
    assert np.max(np.abs(s)) == pytest.approx(10.0)
    np.testing.assert_allclose(s / s[0], w / w[0])       # ratios unchanged
    np.testing.assert_allclose(scale_to_limit([1.0, 2, 3, 4], 10.0), [1, 2, 3, 4])


def test_step_moves_in_world_frame():
    # Facing +y (theta = 90 deg), driving body-forward should move along world +y.
    x_next = step([0.0, 0.0, np.pi / 2], [1.0, 0.0, 0.0], 0.1)
    np.testing.assert_allclose(x_next, [0.0, 0.1, np.pi / 2], atol=1e-12)


def test_wrap_to_pi_range():
    a = np.linspace(-20, 20, 10001)
    w = wrap_to_pi(a)
    assert np.all(w > -np.pi) and np.all(w <= np.pi)
    np.testing.assert_allclose(np.cos(w), np.cos(a), atol=1e-9)   # same direction
    assert wrap_to_pi(np.pi) == pytest.approx(np.pi)
    assert wrap_to_pi(-np.pi) == pytest.approx(np.pi)


def test_unwrap_near_crosses_pi_smoothly():
    assert unwrap_near(-3.1, 3.1) == pytest.approx(2 * np.pi - 3.1)
    assert unwrap_near(0.1, 4 * np.pi) == pytest.approx(4 * np.pi + 0.1)
