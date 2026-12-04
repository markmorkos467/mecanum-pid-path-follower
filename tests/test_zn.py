"""Tests for tuning/zn.py: oscillation analysis, the gain table, and the Ku search."""
import math

import numpy as np
import pytest

from tuning.zn import find_ku, oscillation, zn_table


def _wave(ratio, period=1.0, amp=0.04, noise=0.0005, offset=0.01, seed=0):
    """A decaying (ratio < 1) / growing (> 1) oscillation: each half-swing is `ratio` times
    the previous one."""
    t = np.arange(0, 10, 0.02)
    lam = math.log(ratio) / (period / 2)
    rng = np.random.RandomState(seed)
    return t, amp * np.exp(lam * t) * np.cos(2 * math.pi * t / period) + offset + noise * rng.randn(len(t))


@pytest.mark.parametrize("ratio", [0.8, 0.95, 1.0, 1.05, 1.2])
def test_oscillation_measures_growth_and_period(ratio):
    t, e = _wave(ratio, period=0.7)
    o = oscillation(t, e, max_swing=1.0)
    assert o["growth"] == pytest.approx(ratio, abs=0.03)
    assert o["period"] == pytest.approx(0.7, abs=0.05)


def test_growth_into_saturation_is_flagged():
    t, e = _wave(1.3)
    e = np.clip(e, -0.08, 0.08)                   # the output limit flattens the swings
    o = oscillation(t, e, max_swing=0.12)
    assert o["capped"]


def test_zn_classic_pid_row():
    row = {r["rule"]: r for r in zn_table(10.0, 0.5)}["ZN PID"]
    assert row["kp"] == pytest.approx(6.0)             # 0.6 Ku
    assert row["ki"] == pytest.approx(6.0 / 0.25)      # Ti = Tu / 2
    assert row["kd"] == pytest.approx(6.0 * 0.0625)    # Td = Tu / 8


def test_find_ku_bisects_to_the_crossing():
    ku_true = 12.3
    ku, tu, tries = find_ku(lambda kp: (kp / ku_true, 0.6, None), 4.0, 30.0, tol=0.01)
    assert ku == pytest.approx(ku_true, rel=0.01)
    assert tu == pytest.approx(0.6)
