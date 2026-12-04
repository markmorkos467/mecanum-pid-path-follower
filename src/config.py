"""Loads the YAML files in config/ and converts them into the units the code uses.

Keeping every tunable number in config/*.yaml instead of in the code means you can
retune the controller or move to a different robot without editing Python, and
`git diff` shows exactly which settings changed between runs.
"""
import os
import socket
from pathlib import Path

import yaml

# This file is <repo>/src/config.py, so going up 2 levels
# (config.py -> src -> repo) gives the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Can be pointed elsewhere with an environment variable, e.g. to try a different set of configs.
CONFIG_DIR = Path(os.environ.get("ROBOT_CONFIG_DIR", str(REPO_ROOT / "config")))

# Run logs go here (git-ignored: data files don't belong in the repo).
LOG_DIR = REPO_ROOT / "logs"

INCH = 0.0254  # meters per inch


def load_yaml(name):
    """Read config/<name>.yaml and return its contents as a dict.

    safe_load (rather than load) only builds plain data (numbers, strings, lists,
    dicts), never arbitrary Python objects, so a bad YAML file can't run code.
    """
    path = CONFIG_DIR / (name + ".yaml")
    with open(str(path)) as f:
        return yaml.safe_load(f) or {}


class RobotParams(object):
    """Robot geometry and limits in SI units (meters, rad/s), built from robot.yaml.

    Attributes:
        wheel_radius     r  (m)
        lx               half the wheelbase: robot center to front axle (m)
        ly               half the track: robot center to the center line of a wheel (m)
        wheel_speed_max  largest wheel speed the controller may command (rad/s)
    """

    def __init__(self, cfg):
        self.wheel_radius = float(cfg["wheel_radius_in"]) * INCH
        self.lx = float(cfg["wheelbase_in"]) * INCH / 2.0
        # The measurement was outer edge to outer edge. Subtracting one wheel width
        # gives wheel center to wheel center (half a width on each side).
        track_center_in = float(cfg["track_outer_in"]) - float(cfg["wheel_width_in"])
        self.ly = track_center_in * INCH / 2.0
        self.wheel_speed_max = float(cfg["wheel_speed_max_rad_s"])

    @classmethod
    def load(cls):
        return cls(load_yaml("robot"))

    def __repr__(self):
        return ("RobotParams(r={:.4f} m, lx={:.4f} m, ly={:.4f} m, w_max={} rad/s)"
                .format(self.wheel_radius, self.lx, self.ly, self.wheel_speed_max))


# ---------------------------------------------------------------------------
# Machine-specific settings (IP addresses, serial port)
# ---------------------------------------------------------------------------

def detect_local_ip(target_ip):
    """Return this computer's IP address on the network that can reach target_ip.

    "Connecting" a UDP socket sends no packets. It only makes the operating
    system pick the network interface (Wi-Fi, Ethernet, ...) it would use to reach
    target_ip, and we read that interface's address back.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((target_ip, 1))
        return s.getsockname()[0]
    finally:
        s.close()


def load_machine_config():
    """Return a dict with mocap_server_ip, mocap_client_ip, and the motor-driver ports and baud.

    Priority (highest wins): environment variable > config/machine.local.yaml > config/machine.yaml.
    Environment variable names are the keys in UPPERCASE, e.g. ROBOCLAW_FRONT_PORT.
    """
    cfg = load_yaml("machine")

    local_path = CONFIG_DIR / "machine.local.yaml"
    if local_path.exists():
        with open(str(local_path)) as f:
            cfg.update(yaml.safe_load(f) or {})

    for key in list(cfg):
        env_value = os.environ.get(key.upper())
        if env_value is not None:
            cfg[key] = env_value

    if not cfg.get("mocap_client_ip"):
        cfg["mocap_client_ip"] = detect_local_ip(cfg["mocap_server_ip"])
    # Environment variables arrive as text, so turn every baud setting back into a number.
    for key in cfg:
        if key.endswith("_baud"):
            cfg[key] = int(cfg[key])
    return cfg


def apply_overrides(configs, items, default_section="pid"):
    """Apply command-line settings like "kp=3" or "path.speed=0.3" to loaded configs.

    configs: {"pid": {...}, "path": {...}, ...}. Each item is "a.b.c=value"; if "a" isn't a
    config name, default_section is assumed ("kp=3" means pid.kp).
    The value is parsed as YAML, so 3 -> int, 0.5 -> float, true -> bool, [1, 2] -> list.
    Returns {"pid.kp": 3, ...}: what was changed, to save in the run log.
    """
    changed = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError("--set needs key=value, got %r" % item)
        key, value = item.split("=", 1)
        parts = key.strip().split(".")
        if parts[0] not in configs:
            parts = [default_section] + parts
        node = configs[parts[0]]
        for p in parts[1:-1]:
            if p not in node or not isinstance(node[p], dict):
                raise KeyError("no setting %s in config/%s.yaml" % (key, parts[0]))
            node = node[p]
        if parts[-1] not in node:
            raise KeyError("no setting %s in config/%s.yaml" % (".".join(parts[1:]), parts[0]))
        node[parts[-1]] = yaml.safe_load(value)
        changed[".".join(parts)] = node[parts[-1]]
    return changed
