# Virtual gripper camera (MuJoCo)

Add the camera on a local copy of the SO-101 MJCF. Do not commit the XML or meshes.

1. Clone [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) and work in `Simulation/SO101/`.
2. Edit `so101_new_calib_camera.xml`, the wrist-camera arm we build (joint zero is mid-range). Leave `so101_old_calib.xml` alone; its zero is the fully extended pose.
3. Inside `<body name="wrist_camera">` (the camera mesh) or `<body name="gripper">`, add a fixed camera so it moves with the gripper:

```xml
<camera name="gripper_cam" mode="fixed" pos="..." xyaxes="..."/>
```

`pos` and `xyaxes` are in the frame of the body you put it in. Seed them from the `wrist_camera` body (or the `gripperframe` site), then aim the optical axis out of the gripper until the view matches the wrist. `mode="fixed"` keeps the camera locked to that body.

A MuJoCo camera looks along its own **−z** axis with +y up (OpenGL). OpenCV pinhole math assumes +z forward, +y down, so the camera-to-gripper transform needs a π rotation about camera x. Intrinsics come from `fovy` (degrees): f_y = (H/2) / tan(fovy/2).

4. From the talos root, run `mjpython -m sim.view` (macOS) or `python -m sim.view`. It loads your edited file inside the lit scene. Select `gripper_cam` in the Rendering panel. `pytest -q` then passes `test_gripper_camera_if_present`.
5. Upstream `so101_new_calib_camera.xml` only has the wrist-camera mesh and mount. It does not define a MuJoCo `<camera>`. The homework is the virtual camera element.

LeRobot's gripper command is often a 0–100 linear opening. The URDF and MJCF gripper joint is still revolute.
