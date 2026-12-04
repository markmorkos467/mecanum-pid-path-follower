#!/usr/bin/env python3
"""Add the tracking-valid callback this project needs to OptiTrack's NatNetClient.py.

The stock NatNetClient calls `rigid_body_listener(id, pos, rot)` BEFORE it reads the rigid
body's tracking-valid flag, so a listener can't tell a tracked frame from one where Motive lost
the body (it then repeats the last pose). This adds `rigid_body_valid_listener(id, pos, rot,
tracking_valid)`, called right after the flag is read (NatNet 3+). hardware/optitrack.py uses
it to reject untracked frames instead of driving on a frozen pose.

Usage (after copying the SDK's Python files into this folder, see README.md):
    python sensing/apply_patch.py
Safe to run twice: it does nothing if the change is already there.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TARGET = HERE / "NatNetClient.py"

INIT_ANCHOR = "self.rigid_body_listener = None"
INIT_ADD = ("self.rigid_body_valid_listener = None   # (id, pos, rot, tracking_valid), "
            "called after the tracking-valid flag is read")
CALL_ANCHOR = "rigid_body.tracking_valid = False"
CALL_ADD = ["if self.rigid_body_valid_listener is not None:",
            "    self.rigid_body_valid_listener(new_id, pos, rot, tracking_valid)"]


def main():
    if not TARGET.exists():
        sys.exit("NatNetClient.py not found in %s: copy the NatNet SDK's Python files here first." % HERE)
    raw = TARGET.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")      # keep the SDK file's byte-order mark, if any
    lines = raw.decode("utf-8-sig").split("\n")
    if any("rigid_body_valid_listener" in ln for ln in lines):
        print("NatNetClient.py already has rigid_body_valid_listener: nothing to do.")
        return
    out, did_init, did_call = [], False, False
    i = 0
    while i < len(lines):
        ln = lines[i]
        out.append(ln)
        if not did_init and ln.strip() == INIT_ANCHOR:
            indent = ln[:len(ln) - len(ln.lstrip())]
            out.append(indent + INIT_ADD)
            did_init = True
        elif did_init and not did_call and ln.strip() == CALL_ANCHOR:
            # The anchor sits in the else branch of `if tracking_valid:`; add the call after
            # that if/else block, at the indentation of the `if`.
            indent = ln[:len(ln) - len(ln.lstrip())]
            outer = indent[:-4] if len(indent) >= 4 else ""
            out.extend(outer + c for c in CALL_ADD)
            did_call = True
        i += 1
    if not (did_init and did_call):
        sys.exit("Could not find the expected lines in NatNetClient.py (SDK version changed?). "
                 "Add the two pieces by hand: see README.md.")
    TARGET.write_text("\n".join(out), encoding="utf-8-sig" if bom else "utf-8")
    print("Patched %s: added rigid_body_valid_listener." % TARGET)


if __name__ == "__main__":
    main()
