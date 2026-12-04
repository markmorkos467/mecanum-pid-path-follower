"""Tests for estimation/estimator.py: dead reckoning during OptiTrack dropouts."""
import numpy as np
import pytest

from estimation.estimator import Estimator
from interfaces import PoseMeasurement


def _started(dt=0.02):
    est = Estimator(dt)
    est.update(PoseMeasurement(0.0, 0.0, 0.0, t=0.0), np.zeros(3))
    return est


def test_dropout_uses_encoder_velocity_when_given():
    est = _started()
    cmd = np.array([0.3, 0.0, 0.0])        # commanded 0.3 m/s ...
    meas = np.array([0.2, 0.0, 0.0])       # ... but the encoders say 0.2 m/s
    for _ in range(10):                    # 0.2 s with no frames
        e = est.update(None, cmd, meas)
    assert e.x[0] == pytest.approx(0.2 * 0.2, abs=1e-6)
    assert e.stale_time == pytest.approx(0.2)
    assert not e.fresh


def test_dropout_falls_back_to_command_without_encoders():
    est = _started()
    cmd = np.array([0.3, 0.0, 0.0])
    for _ in range(10):
        e = est.update(None, cmd)
    assert e.x[0] == pytest.approx(0.3 * 0.2, abs=1e-6)
