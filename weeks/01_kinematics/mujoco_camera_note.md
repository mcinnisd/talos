# Virtual gripper camera (MuJoCo)

Add the camera on a local copy of the SO-101 MJCF. Do not commit the XML or meshes.

1. Clone [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) and work in `Simulation/SO101/`.
2. Start from `so101_new_calib.xml` (joint zero is mid-range). `scene.xml` already includes that file. Leave `so101_old_calib.xml` alone; its zero is the fully extended pose.
3. Inside `<body name="gripper">`, next to the `gripperframe` site, add a fixed camera so it moves with the gripper:

```xml
<camera name="gripper_cam" mode="fixed" pos="..." xyaxes="..."/>
```

`pos` and `xyaxes` are in the gripper body frame. Seed them from the `gripperframe` site, then aim the optical axis out of the gripper until the view matches the wrist. `mode="fixed"` keeps the camera locked to that body.

4. Open `scene.xml` in the MuJoCo viewer and select `gripper_cam`.
5. Upstream `so101_new_calib_camera.xml` adds a wrist-camera mesh and mount. It does not define a MuJoCo `<camera>`. The homework is the virtual camera element.

LeRobot's gripper command is often a 0–100 linear opening. The URDF and MJCF gripper joint is still revolute.
