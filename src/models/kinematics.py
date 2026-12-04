"""Mecanum-wheel kinematics and the simple motion model used for dead reckoning.

The equations follow Lynch and Park, "Modern Robotics", Section 13.2. The forward kinematics
use the Moore-Penrose pseudo-inverse; dead reckoning uses forward Euler integration.

Frames and sign conventions (used everywhere in this project):
  World frame, fixed to the floor (OptiTrack, after the axis mapping in sensing/):
      x, y in meters. theta = robot heading in radians, counter-clockwise (CCW) positive.
      theta = 0 means the robot's front points along world +x.
  Body frame, attached to the robot:
      +x = forward, +y = left, +omega = turning CCW when seen from above.

  State   x = [x, y, theta]    (world frame)
  Input   u = [vx, vy, omega]  (body frame; m/s, m/s, rad/s)
  Wheels  w = [fl, fr, bl, br] (rad/s; positive = that wheel pushes the robot forward)
"""
import numpy as np

WHEEL_NAMES = ("fl", "fr", "bl", "br")  # front-left, front-right, back-left, back-right


def ik_matrix(r, lx, ly):
    """Build the 4x3 inverse-kinematics (IK) matrix J, so that  w = J @ u.

    r  : wheel radius (m)
    lx : half the wheelbase (robot center to front axle, m)
    ly : half the track width (robot center to a wheel's center line, m)

    Each row says how much one wheel must spin for each body velocity:
      - vx (forward)  all four wheels spin forward equally.
      - vy (left)     the 45-degree rollers turn wheel spin into sideways motion.
                      Diagonal pairs work together: fl & br spin backward, fr & bl forward.
      - omega (CCW)   left wheels spin backward and right wheels forward. The amount grows
                      with the lever arm (lx + ly) from the robot's center to the wheels.
    Dividing by r converts ground speed (m/s) into wheel spin (rad/s): v = r * w.

    Check on a new robot: command only vy > 0 (it should slide LEFT without turning), then
    only omega > 0 (it should spin CCW in place). If either is wrong, a motor is wired
    backwards or the rollers are mounted the other way. Fix that with the per-wheel direction
    (roboclaw.yaml invert, or the RoboClaw's reverse settings), not by editing this matrix.
    """
    L = lx + ly
    return (1.0 / r) * np.array([
        #  vx    vy     omega
        [1.0, -1.0, -L],   # fl
        [1.0,  1.0,  L],   # fr
        [1.0,  1.0, -L],   # bl
        [1.0, -1.0,  L],   # br
    ])


class MecanumKinematics(object):
    """Converts between body velocities u and wheel speeds w."""

    def __init__(self, r, lx, ly):
        self.r, self.lx, self.ly = r, lx, ly
        self.J = ik_matrix(r, lx, ly)
        # Forward kinematics (wheel speeds -> body velocity) needs to "undo" J. J is
        # 4x3 (4 wheels, only 3 ways to move), so it has no ordinary inverse. The
        # pseudo-inverse finds the body velocity that best explains the 4 wheel speeds
        # (least squares). If the wheels disagree, e.g. one slips, it averages the error out.
        # Here it works out to  vx = r/4 * (fl + fr + bl + br)  and so on.
        self.J_pinv = np.linalg.pinv(self.J)

    @classmethod
    def from_params(cls, robot):
        """Build from a config.RobotParams."""
        return cls(robot.wheel_radius, robot.lx, robot.ly)

    def inverse(self, u):
        """Body velocity [vx, vy, omega] -> wheel speeds [fl, fr, bl, br] (rad/s)."""
        return self.J.dot(np.asarray(u, dtype=float))

    def forward(self, w):
        """Wheel speeds [fl, fr, bl, br] (rad/s) -> body velocity [vx, vy, omega]."""
        return self.J_pinv.dot(np.asarray(w, dtype=float))


def scale_to_limit(w, w_max):
    """If any wheel speed exceeds w_max, scale ALL four down by the same factor.

    Clipping only the wheel that is too fast would change the RATIO between wheels,
    which changes the direction the robot moves. Scaling all of them keeps the direction
    and just slows the robot down.
    """
    w = np.asarray(w, dtype=float)
    peak = np.max(np.abs(w))
    if peak > w_max:
        return w * (w_max / peak)
    return w


def body_to_world(theta, v_body):
    """Rotate a body-frame velocity [vx, vy, omega] into the world frame [x_dot, y_dot, theta_dot].

    Uses the 2D rotation matrix  R(theta) = [[cos, -sin], [sin, cos]].
    omega is the same in both frames (rotation about the vertical axis).
    """
    c, s = np.cos(theta), np.sin(theta)
    vx, vy, om = v_body
    return np.array([c * vx - s * vy, s * vx + c * vy, om])


def step(x, u, dt):
    """Discrete-time model: predict the state dt seconds later,  x_next = x + dt * R(theta) @ u.

    This is "forward Euler": it assumes the velocity is constant over dt. That's accurate
    enough at dt = 0.02 s. Used for dead reckoning (estimation/estimator.py).
    """
    return np.asarray(x, dtype=float) + dt * body_to_world(x[2], np.asarray(u, dtype=float))
