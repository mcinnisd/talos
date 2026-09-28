# Setup: simulation, testing, hardware

## 1. Software

Everything for sim is pip-installable. No separate MuJoCo download, no ROS, no GPU.

| Tool | What it's for | Install |
| --- | --- | --- |
| Python 3.12 (3.11+ works) | Everything | python.org / pyenv / Homebrew (`brew install python@3.12`) |
| git | Cloning SO-ARM100 models | system |
| **MuJoCo** (`mujoco`) | Physics sim + viewer: contact, actuators, cameras | `requirements.txt` |
| **Pinocchio** (`pin`) | Analytic model: FK, Jacobians, M(q), C(q,q̇), g(q) | `requirements.txt` |
| numpy / scipy | Math | `requirements.txt` |
| pytest | Sim smoke tests | `requirements.txt` |
| QP solver (`qpsolvers[osqp]` or `cvxpy`) | Week 05 CBF QP | add when you get there |
| LeRobot (`pip install 'lerobot[feetech]'`) | Talking to real STS3215 servos, calibration, teleop | Week 10; separate venv, it pulls in torch |
| Slicer (Bambu Studio / PrusaSlicer / OrcaSlicer) | Only if you print the parts yourself | vendor site |

Why this pair and not Gazebo / Isaac Sim: the practicum is controls (OSIC, null-space, CBF, momentum observer). Those need M(q), J(q), g(q) in closed form, which Pinocchio gives. MuJoCo is the plant you test those controllers against. Isaac needs an NVIDIA GPU; Gazebo needs ROS. Neither adds anything for these weeks.

### One-shot setup

```bash
bash scripts/setup_sim.sh
```

That clones [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) next to `talos/` (pinned commit, override with `SO101_REF=main`), creates `.venv`, installs `requirements.txt`, and runs the smoke tests. It uses `python3.12` if it's on your PATH (`PYTHON=... ` to override). It prints the `export` lines to add to your shell.

Viewer:

```bash
mjpython -m sim.view          # macOS: wrist-camera arm in the lit scene (python -m sim.view elsewhere)
mjpython -m sim.view --bare   # upstream arm without the camera
```

## 2. Testing

Test in layers. Each layer catches a different kind of mistake.

1. **Model cross-check** (`pytest -q`, runs in CI). MuJoCo's MJCF and Pinocchio's URDF are parsed independently. The tests assert they agree on joint layout and limits, gripper pose (≤0.1 mm), and gravity torques, and that the built-in position actuators hold a pose. If this passes, either model is a trustworthy oracle.
2. **Your math vs the oracle** (per week). Your hand-derived FK / Jacobian / g(q) vs Pinocchio at many random q, not just q = 0. Useful checks:
   - Jacobian vs finite differences of FK.
   - g(q) you compute should hold the arm still in MuJoCo under pure torque control.
   - With damping and friction zeroed, total energy should stay flat when the arm swings freely.
3. **Closed loop in MuJoCo.** Run your controller against the sim plant and log tracking error, torques, constraint margins. Watch it in the viewer.
4. **Sim → real** (week 10+). Same controller code, swap the plant for LeRobot's `so101_follower`. Log both and diff.

### Model gotchas found while setting this up

- **Frame mismatch.** URDF `gripper_frame_link` equals the MJCF `gripperframe` site rotated +90° about its y axis. The positions match. Don't mix the two orientations. The constant is `R_SITE_TO_FRAME` in `tests/test_so101_models.py`.
- **Actuators are position servos.** The MJCF uses `<position>` actuators (like the real STS3215). OSIC, null-space and CBF torque controllers need torque in: use a local MJCF copy with `<motor>` actuators, or write `qfrc_applied`. The real STS3215 has no true torque mode either, so plan now how torque controllers will map to hardware.
- **Torque limit.** The sim clamps actuator force at ±3.35 N·m. A 7.4 V STS3215 stalls around 1.6 N·m (16.5 kg·cm). A 12 V one stalls around 2.9 N·m (30 kg·cm). The sim is optimistic for either motor, so lower `forcerange` to match what you buy.
- **Wrist camera changes the dynamics.** `so101_new_calib_camera.{xml,urdf}` add the Hex-Nut wrist mount plus a 32×32 UVC camera (35 g). At a typical pose that raises the gravity torque on shoulder_lift by about 20%. That's why **the camera arm is the default everywhere** (`sim/so101.py`, `sim.view`, `SO101_URDF`). Gripper kinematics are identical to the bare arm, so FK and Jacobian answers don't change. The smoke tests run on both variants.
- **Upstream camera model has no `<camera>` element.** It is only the camera mesh. The virtual MuJoCo camera is your week 01 homework. Add it to your local `so101_new_calib_camera.xml`, inside the `wrist_camera` body or the `gripper` body. `sim.view` picks up the edit. `test_gripper_camera_if_present` passes once it exists on the gripper chain.
- **Gripper units.** LeRobot sends 0–100 (closed → open). The models use a revolute joint in radians.

## 3. Hardware (SO-ARM 101)

Authoritative sources are upstream. Read these first:

- BOM + vendor links: [SO-ARM100 README → Sourcing Parts](https://github.com/TheRobotStudio/SO-ARM100#sourcing-parts)
- Kits (US: PartaBot, ForgeMotion Labs, Seeed, WowRobo): [README → Kits](https://github.com/TheRobotStudio/SO-ARM100#kits)
- Print files: `SO-ARM100/STL/SO101/` (already on disk after `setup_sim.sh`)
  - Single-plate files for each printer: `Follower/{Ender,Prusa,BambuLabA1mini}_Follower_SO101.stl`, same pattern for `Leader/`
  - Individual parts: `Individual/` (skip `SO101 Assembly.stl`; pick **one** mounting plate: WaveShare or Seeed)
  - Fit gauges: `STL/Gauges/`. Print one before the full arm.
- No printer: [3DPRINT.md](https://github.com/TheRobotStudio/SO-ARM100/blob/main/3DPRINT.md) (Craftcloud3d for US/EU, PCBWay)
- Assembly + LeRobot setup: [huggingface.co/docs/lerobot/so101](https://huggingface.co/docs/lerobot/so101)

**Wrist camera (buy + print this with the arm).** Get the **Hex-Nut 32×32 UVC wrist mount**, because it is exactly what the sim's camera model is.

- Print: `SO-ARM100/Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module/stl/SO-ARM101_camera_wrist_mount.stl`. Upstream suggests 40% infill, tree supports, as oriented.
- Buy: a 32×32 mm USB (UVC) camera module, 720p/30 fps minimum. Upstream links an innomaker module. Also get 2× M3×8 screws and 2× M3 hex nuts. The 4× M2 screws come with the servos.
- Install guide: that folder's `README.md`.

**Scene camera (buy this too).** A fixed USB webcam that watches the workspace from above and in front. π₀ takes a scene image plus a wrist image, and the scene view shows where objects are before they're in the wrist camera's view. The sim models it as `scene_cam` in `sim/tabletop.py`.

- Buy: any UVC USB webcam, 720p/30 fps minimum, fixed focus preferred (autofocus hunting hurts learned policies). A wide field of view (≥ 70°) makes it easier to see the whole workspace.
- Mount it rigidly (clamp or small tripod). Once you record demonstrations, it must not move, because the policy learns that exact viewpoint.

Upstream arm print settings: PLA+, 0.4 mm nozzle @ 0.2 mm layers, 15–20% infill, supports on except slopes steeper than 45°, no supports inside horizontal screw holes.

Decisions to make before ordering:

- **Follower + leader.** The leader is for teleop and demonstration data, which the π₀ fine-tune on the real arm needs, so get both (~$230 in parts, before printing). Controls weeks alone would need just the follower (~$122).
- **7.4 V or 12 V follower motors?** 12 V has about twice the torque. That helps the week 13 contact task. It needs a 12 V 5 A+ supply instead of 5 V. The leader is always 7.4 V.
- **Kit vs DIY.** Hardware bring-up is week 10 (due Nov 30). Order by late October for shipping slack, since you travel Oct 23 – Nov 8.

Current prices, stock and lead times move weekly. `docs/cowork_hardware_brief.md` is a research brief to hand to Cowork.
