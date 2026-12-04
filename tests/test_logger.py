"""Tests for utils/logger.py: the run's tag ends up in the log file name."""
import os

from utils.logger import RunLogger, load_run, tag_for_filename


def test_tag_for_filename():
    assert tag_for_filename("tangent kp2/fast") == "tangent-kp2-fast"
    assert tag_for_filename("kp2.5") == "kp2.5"
    assert tag_for_filename("  ") == ""
    assert tag_for_filename(None) == ""
    assert len(tag_for_filename("x" * 100)) == 40


def test_save_puts_tag_at_end_of_name(tmp_path):
    log = RunLogger()
    log.log(t=0.0, x=1.0)
    npz = log.save(prefix="sim", meta={"tag": "tangent kp2"}, directory=tmp_path, tag="tangent kp2")
    name = os.path.basename(npz)
    assert name.startswith("sim_") and name.endswith("_tangent-kp2.npz")
    assert os.path.exists(npz.replace(".npz", ".csv"))
    _, meta = load_run(npz)
    assert meta["tag"] == "tangent kp2"          # the tag exactly as typed stays in the log


def test_save_without_tag(tmp_path):
    log = RunLogger()
    log.log(t=0.0)
    name = os.path.basename(log.save(prefix="real", directory=tmp_path))
    assert len(name) == len("real_20261123_133605.npz")
