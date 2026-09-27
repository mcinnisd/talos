# Week 01 — Kinematics & Frames

Due Sun Sep 27, 2026 PT.

## What to submit

Engineering evidence in this folder:

- A run of `fk_check.py` that loads local `so101_new_calib_camera.urdf` (gripper FK is identical to `so101_new_calib.urdf`) through Pinocchio and checks `gripper_frame_link` at ≥3 non-trivial joint configurations against your own PoE FK and the MuJoCo `gripperframe` site, and exits non-zero above 1 mm / 0.1°.
- Proof a virtual MuJoCo `<camera>` sits on the gripper (`mujoco_camera_note.md` is the method). Keep the edited MJCF out of git.
- A Python 3.11+ venv from `requirements.txt` (`mujoco`, Pinocchio, `numpy`, `scipy`).

Theory answers, standup, and the grade stay in Notion: [Week 01 — Kinematics & Frames](https://app.notion.com/p/3e45fa76266c81259055f4f1884f8375).

## Models

```bash
git clone https://github.com/TheRobotStudio/SO-ARM100.git
export SO101_URDF="$PWD/SO-ARM100/Simulation/SO101/so101_new_calib_camera.urdf"
python fk_check.py
```

URDF path: [Simulation/SO101](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101). It is not vendored here.
