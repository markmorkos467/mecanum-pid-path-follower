# sensing/: OptiTrack NatNet SDK (not included)

`src/hardware/optitrack.py` receives the robot's pose from Motive with the Python client from
OptiTrack's **NatNet SDK** (version 4.x). NaturalPoint's license does not allow
redistributing it here, so add it yourself:

1. Download the NatNet SDK from OptiTrack (optitrack.com, Developer Tools > NatNet SDK).
2. Copy these three files from its `Samples/PythonClient/` folder into this folder:
   `NatNetClient.py`, `MoCapData.py`, `DataDescriptions.py`.
3. Add the tracking-valid callback this project uses:

   ```bash
   python sensing/apply_patch.py
   ```

What the patch does: the stock client calls `rigid_body_listener(id, pos, rot)` before it reads
the rigid body's *tracking valid* flag, so a listener can't tell when Motive has lost the robot
(it keeps streaming the last pose). The patch adds one attribute in `NatNetClient.__init__`,

```python
self.rigid_body_valid_listener = None
```

and, in the rigid-body unpacking right after the `tracking_valid` flag is read, one call:

```python
if self.rigid_body_valid_listener is not None:
    self.rigid_body_valid_listener(new_id, pos, rot, tracking_valid)
```

If the script can't find its anchor lines (a different SDK version), add those two pieces by
hand. The simulator and all tests run without the SDK; only real-robot runs and the web page's
live pose need it.
