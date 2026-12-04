"""Tests for path_plots.run_label: the automatic run description."""
from path_plots import run_label


def _meta(entry_offset=0.0, tag=""):
    return {"configs": {"pid": {"kp": 8.5, "ki": 6, "kd": 1}, "path": {"entry": {"offset": entry_offset}}},
            "path": {"name": "circle", "speed": 0.5}, "tag": tag}


def test_label_has_path_gains_and_speed():
    assert run_label(_meta()) == "circle  PID kp 8.5 ki 6 kd 1  0.5 m/s"


def test_label_shows_a_step_start_and_the_tag():
    label = run_label(_meta(entry_offset=0.04, tag="zn"))
    assert "start +4 cm beside" in label and label.endswith("[zn]")
