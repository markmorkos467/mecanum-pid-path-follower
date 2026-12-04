"""Keyboard teleoperation: turn key presses into a body velocity command [vx, vy, omega].

The idea: each key means a direction in the body frame (W = forward, A = slide left,
Q = turn CCW, ...). Holding a key drives that way; letting go stops. The command then
goes through the same path the controller uses: inverse kinematics -> wheel speeds ->
the RoboClaws. Nothing here needs OptiTrack, so this is "open loop": the robot does what the
wheels do, and nobody checks where it actually went.

Two problems a terminal creates, and how this file handles them:

1. No key-release events. Over SSH the program only receives characters. Holding a key
   gives one character, a pause (the keyboard's auto-repeat delay), then a stream of
   repeats. KeyHold treats a key as "held" until a deadline: long after the first press
   (to bridge the pause), short once repeats arrive (so the robot stops soon after release).
   This is a dead-man switch: no keys, no motion.
2. Only one key at a time. A terminal repeats only the LAST key held, so W+A together
   doesn't give a diagonal (the web page's Drive panel can: it sees every held key).

The command is also rate-limited (rate_limit) so the motors ramp instead of jumping.
"""
import numpy as np

# key -> unit direction in the body frame [vx, vy, omega]. +y = left, +omega = CCW.
KEY_DIRECTIONS = {
    "w": (1.0, 0.0, 0.0),    # forward
    "s": (-1.0, 0.0, 0.0),   # backward
    "a": (0.0, 1.0, 0.0),    # slide left
    "d": (0.0, -1.0, 0.0),   # slide right
    "q": (0.0, 0.0, 1.0),    # turn left (CCW)
    "e": (0.0, 0.0, -1.0),   # turn right (CW)
}

SCALE_MIN, SCALE_MAX, SCALE_STEP = 0.3, 1.5, 0.1

HELP = ("W/S forward/back   A/D slide left/right   Q/E turn left/right\n"
        "space = stop now   +/- = speed   x or Ctrl+C = quit")


class KeyHold(object):
    """Which direction key counts as held right now (or None), from key-press times only."""

    def __init__(self, hold_first, hold_repeat):
        self.hold_first = float(hold_first)
        self.hold_repeat = float(hold_repeat)
        self.key = None
        self.deadline = 0.0

    def press(self, key, now):
        # The same key arriving before its deadline is the terminal's auto-repeat, so the
        # user is still holding it: from now on a short gap means "released".
        repeating = key == self.key and now < self.deadline
        self.key = key
        self.deadline = now + (self.hold_repeat if repeating else self.hold_first)

    def release(self):
        self.key = None
        self.deadline = 0.0

    def current(self, now):
        if self.key is not None and now >= self.deadline:
            self.key = None
        return self.key


def rate_limit(u_prev, u_target, accel_max, dt):
    """Move from u_prev toward u_target, changing each part by at most accel_max * dt."""
    step = np.asarray(accel_max, dtype=float) * dt
    u_prev = np.asarray(u_prev, dtype=float)
    return u_prev + np.clip(np.asarray(u_target, dtype=float) - u_prev, -step, step)


class Teleop(object):
    """Keys in, body velocity out. Call handle_key() for each character, step() every period."""

    def __init__(self, speeds, accel_max, hold_first, hold_repeat):
        self.speeds = np.asarray(speeds, dtype=float)   # [vx, vy, omega] at scale 1.0
        self.accel_max = np.asarray(accel_max, dtype=float)
        self.hold = KeyHold(hold_first, hold_repeat)
        self.scale = 1.0
        self.u = np.zeros(3)          # the rate-limited command actually being sent
        self.quit = False

    @classmethod
    def from_config(cls, cfg):
        return cls([cfg["speed_vx"], cfg["speed_vy"], cfg["speed_omega"]], cfg["accel_max"],
                   cfg["hold_first_s"], cfg["hold_repeat_s"])

    def handle_key(self, ch, now):
        ch = ch.lower()
        if ch in KEY_DIRECTIONS:
            self.hold.press(ch, now)
        elif ch == " ":
            self.stop()
        elif ch in ("+", "="):        # '=' is the same key as '+' without Shift
            self.scale = min(SCALE_MAX, round(self.scale + SCALE_STEP, 2))
        elif ch in ("-", "_"):
            self.scale = max(SCALE_MIN, round(self.scale - SCALE_STEP, 2))
        elif ch in ("x", "\x03", "\x04"):   # x, Ctrl+C, Ctrl+D
            self.stop()
            self.quit = True

    def stop(self):
        """Emergency stop: zero the command at once, skipping the ramp."""
        self.hold.release()
        self.u = np.zeros(3)

    def target(self, now):
        key = self.hold.current(now)
        if key is None:
            return np.zeros(3)
        return self.scale * self.speeds * np.array(KEY_DIRECTIONS[key])

    def step(self, now, dt):
        """Return the body velocity [vx, vy, omega] to send this period."""
        self.u = rate_limit(self.u, self.target(now), self.accel_max, dt)
        return self.u
