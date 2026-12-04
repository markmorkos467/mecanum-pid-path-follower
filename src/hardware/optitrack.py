"""Robot pose from OptiTrack (motion capture), as a PoseSource.

Motive (the OptiTrack software on the mocap PC) tracks the reflective markers on the
robot as one "rigid body" and streams its position and orientation over the network
with the NatNet protocol, about 120 times a second. NatNetClient (from OptiTrack's SDK,
added to sensing/, see sensing/README.md) receives the stream on a background thread and
calls our callback for every frame. read() hands the newest frame to the control loop.

Two conversions happen here:
  1. Orientation arrives as a quaternion (4 numbers that describe any 3D rotation).
     The robot only turns about the vertical axis, so we only need yaw:
         yaw = atan2(2(w z + x y), 1 - 2(y^2 + z^2))
  2. Motive's floor axes are rotated relative to our world frame, so position AND
     heading are rotated by the same angle (config/mocap.yaml: frame_rotation_deg).
     Rotating only the position would leave the heading off by that angle, and the
     controller would then drive sideways when it means forward.

Lost tracking: when Motive loses the rigid body (markers hidden, or the body breaks
apart), it KEEPS streaming frames, repeating the last pose. Those frames look fresh, so
a controller would drive blind. Two checks stop that, and in both cases read() simply
gets no new pose, so the control loop's stale-data stop takes over:
  - frames Motive marks as not tracked (the NatNet "tracking valid" flag) are ignored;
  - a pose repeated EXACTLY for FROZEN_FRAMES frames in a row is treated as frozen.
    Real measurements always jitter by a fraction of a millimeter, so identical
    numbers mean nothing is being measured.

The robot's center of rotation should be where the rigid body's pivot point is.
In Motive you can move the pivot to the robot's center, between the four wheels.
"""
import math
import os
import socket
import sys
import time
from contextlib import contextmanager

from config import REPO_ROOT, load_yaml
from interfaces import PoseMeasurement, PoseSource

FROZEN_FRAMES = 12   # 0.1 s at 120 Hz


@contextmanager
def _quiet():
    """Hide the NatNet SDK's own prints while it starts up."""
    devnull = open(os.devnull, "w")
    old = sys.stdout
    sys.stdout = devnull
    try:
        yield
    finally:
        sys.stdout = old
        devnull.close()


def quat_to_yaw(qx, qy, qz, qw):
    """Rotation about the vertical (z) axis, in radians."""
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def to_world(x, y, yaw, rotation_rad, yaw_offset_rad):
    """Rotate a Motive floor position and heading into the world frame."""
    c, s = math.cos(rotation_rad), math.sin(rotation_rad)
    return c * x - s * y, s * x + c * y, yaw + rotation_rad + yaw_offset_rad


class OptiTrackPoseSource(PoseSource):

    def __init__(self, server_ip, client_ip, rigid_body_id=None, frame_rotation_deg=90.0,
                 yaw_offset_deg=0.0, use_multicast=True):
        sys.path.insert(0, str(REPO_ROOT / "sensing"))   # NatNetClient.py lives there
        try:
            from NatNetClient import NatNetClient
        except ImportError:
            raise RuntimeError("OptiTrack's NatNetClient.py is missing from sensing/: "
                               "see sensing/README.md")

        self.rigid_body_id = rigid_body_id
        self.rotation = math.radians(frame_rotation_deg)
        self.yaw_offset = math.radians(yaw_offset_deg)
        self.latest = None     # replaced (never modified) by the callback, so reading it is thread-safe
        self.frames = 0        # frames for our rigid body, valid or not
        self.rejected = 0      # frames ignored as untracked or frozen
        self._last_raw = None
        self._repeats = 0
        self._last_arrival = None   # monotonic time the last frame for our body arrived
        self._max_gap = 0.0         # longest time between two arrivals since stats() last ran

        self.client = NatNetClient()
        self.client.set_server_address(server_ip)
        self.client.set_client_address(client_ip)
        # Multicast vs unicast: see use_multicast in config/mocap.yaml. Motive's "Transmission
        # Type" must match, or no frames arrive.
        self.client.set_use_multicast(bool(use_multicast))
        self.client.set_print_level(0)
        # This listener (added by sensing/apply_patch.py) also passes Motive's tracking-valid flag.
        self.client.rigid_body_valid_listener = self._on_rigid_body
        # Request NatNet version 4.4 (the version Motive streams).
        self.client._NatNetClient__nat_net_requested_version = [4, 4, 0, 0]
        self.client._NatNetClient__nat_net_stream_version_server = [4, 4, 0, 0]
        with _quiet():
            ok = self.client.run("d")
        if not ok:
            raise RuntimeError("Could not start the NatNet client (server %s, client %s)"
                               % (server_ip, client_ip))

    @classmethod
    def from_config(cls, machine):
        cfg = load_yaml("mocap")
        return cls(machine["mocap_server_ip"], machine["mocap_client_ip"],
                   cfg.get("rigid_body_id"), float(cfg.get("frame_rotation_deg", 0.0)),
                   float(cfg.get("yaw_offset_deg", 0.0)), bool(cfg.get("use_multicast", True)))

    def _on_rigid_body(self, rb_id, position, rotation, tracking_valid=True):
        # Runs on the NatNet thread for every rigid body in every frame.
        if self.rigid_body_id is None:
            self.rigid_body_id = rb_id       # lock on to the first body we see
        if rb_id != self.rigid_body_id:
            return
        self.frames += 1
        now = time.monotonic()
        if self._last_arrival is not None:
            self._max_gap = max(self._max_gap, now - self._last_arrival)
        self._last_arrival = now
        raw = (tuple(position), tuple(rotation))
        self._repeats = self._repeats + 1 if raw == self._last_raw else 0
        self._last_raw = raw
        if not tracking_valid or self._repeats >= FROZEN_FRAMES:
            self.rejected += 1
            return                           # no new pose: the loop's stale check will stop the robot
        x, y, theta = to_world(position[0], position[1], quat_to_yaw(*rotation),
                               self.rotation, self.yaw_offset)
        # time.monotonic never jumps (unlike the wall clock), so time differences are safe.
        self.latest = PoseMeasurement(x, y, theta, time.monotonic())

    def read(self):
        return self.latest

    def stats(self):
        """Stream health for the web page's live view (telemetry.py). Counters only grow;
        the page turns them into a rate by comparing two packets. The gap is the longest wait
        between frames since the last call, then resets: Wi-Fi tends to deliver frames in
        clumps, and one long gap matters more than the average rate (the loop stops after
        the stale-pose limit in safety.yaml)."""
        now = time.monotonic()
        gap = self._max_gap
        if self._last_arrival is not None:
            gap = max(gap, now - self._last_arrival)   # still waiting counts as a gap too
        self._max_gap = 0.0
        latest = self.latest
        return {"fr": self.frames, "rej": self.rejected, "gap": round(1000.0 * gap, 1),
                "age": round(1000.0 * (now - latest.t), 1) if latest else None}

    def close(self):
        # NatNetClient.shutdown() closes its sockets and then waits for its threads. On Linux,
        # closing a socket does NOT wake a thread blocked reading it, so with no frames
        # arriving that wait never ends. socket.shutdown() does wake it.
        c = self.client
        c.stop_threads = True
        for sock in (c.data_socket, c.command_socket):
            if sock is None:
                continue
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass        # UDP sockets report "not connected" here, but readers still wake up
            sock.close()
        for thread in (c.data_thread, c.command_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=3.0)
