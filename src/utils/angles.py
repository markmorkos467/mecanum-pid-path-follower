"""Angle helpers.

Angles are tricky because +179 deg and -179 deg are only 2 deg apart, but plain
subtraction says 358 deg. Getting this wrong makes the controller suddenly spin
the robot a full turn the other way. Two tools prevent that:

  wrap_to_pi   : squeeze any angle into (-pi, pi]. Use it on DIFFERENCES between
                 angles (errors) so the error is always the short way around.
  unwrap_near  : shift an angle by whole turns (2*pi) so it lands closest to a
                 reference angle. Used to turn OptiTrack's wrapped heading into a
                 continuous heading that never jumps.
"""
import numpy as np

TWO_PI = 2.0 * np.pi


def wrap_to_pi(angle):
    """Map an angle (or array of angles) in radians into the range (-pi, pi].

    How it works: np.mod(pi - angle, 2*pi) lands in [0, 2*pi), so pi minus it lands
    in (-pi, pi]. Written this way, +pi stays +pi and -pi becomes +pi, so the
    result is never -pi.
    """
    return np.pi - np.mod(np.pi - angle, TWO_PI)


def unwrap_near(angle, reference):
    """Return angle + k*2*pi (for whole number k) that is closest to reference.

    Example: unwrap_near(-3.1, 3.1) = 3.18 (just past +pi), not -3.1,
    because the robot only turned 0.08 rad, not almost a full circle.
    """
    return reference + wrap_to_pi(angle - reference)
