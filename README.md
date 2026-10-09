# talos

π Controls practicum (Talos): 15 weeks of autonomous manipulation and controls on an **SO-ARM 101** arm through LeRobot. Sep 22, 2026 – Jan 10, 2027. Travel Oct 23 – Nov 8 (study only). Tanzania Dec 22 – Jan 8 (laptop only).

## Stack

SO-ARM 101 follower, 6-DOF, LeRobot `so101_follower` / `so101_leader`. Simulation models live in [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) under [`Simulation/SO101`](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101). Use `so101_new_calib_camera` (joint zero is mid-range, Hex-Nut wrist camera mounted; this is the arm we build). End-effector frame: `gripper_frame_link`.

Clone that repo beside this one. Do not commit URDFs, meshes, or MJCF copies.

```bash
git clone https://github.com/TheRobotStudio/SO-ARM100.git
export SO101_URDF="$PWD/SO-ARM100/Simulation/SO101/so101_new_calib_camera.urdf"
```

## Setup

```bash
bash scripts/setup_sim.sh   # clones SO-ARM100 beside talos, builds .venv (Python 3.12), runs sim smoke tests
pytest -q                   # MuJoCo vs Pinocchio cross-check, bare arm + wrist-camera arm
```

Software, testing strategy, model gotchas, printing and parts: [docs/setup.md](docs/setup.md). Parts research brief for Cowork: [docs/cowork_hardware_brief.md](docs/cowork_hardware_brief.md). Portfolio project (latency-robust VLA control): [docs/latency_robust_control.md](docs/latency_robust_control.md).

## Weeks

- [Week 01 — Kinematics & Frames](weeks/01_kinematics/) (due Sun Sep 27 PT)
- [Week 02 — Dynamics & Gravity](weeks/02_dynamics/) (due Sun Oct 4 PT)
- [Week 03 — Null-Space](weeks/03_null_space/) (due Sun Oct 11 PT)
- [Week 04 — OSIC](weeks/04_osic/) (due Sun Oct 18 PT)
- [Week 05 — CBF QP](weeks/05_cbf_qp/) (code Oct 19–22, due Sun Nov 8 PT)
- [Week 06 — Travel Study](weeks/06_travel_study/) (Oct 23–Nov 8 PT, study only, due Sun Nov 8 PT)
- [Week 07 — Travel Study](weeks/07_travel_study/) (Oct 23–Nov 8 PT, study only, due Sun Nov 8 PT)
- [Week 08 — Momentum Observer](weeks/08_momentum_observer/) (due Sun Nov 15 PT)
- [Week 09 — Telemetry Sentinel](weeks/09_telemetry_sentinel/) (due Sun Nov 22 PT)
- [Week 10 — Hardware Bring-Up](weeks/10_hardware_bringup/) (due Sun Nov 29 PT)
- [Week 11 — Visual Servoing](weeks/11_visual_servoing/) (due Sun Dec 6 PT)
- [Week 12 — Voice + Safety](weeks/12_voice_safety/) (due Sun Dec 13 PT)
- [Week 13 — Contact Task](weeks/13_contact_task/) (due Sun Dec 20 PT)
- [Week 14 — Portfolio](weeks/14_portfolio/) (due Sun Dec 20 PT, with Week 13)
- [Week 15 — Interview Prep](weeks/15_interview_prep/) (due Sun Jan 10 PT, laptop only)

## Standup

Due Sunday, end of day PT.

1. What shipped (code / sim / hardware)?
2. Where did telemetry or sim diverge from math?
3. Blocker for next milestone?

Private homework, theory writeups, and grades live in Notion: [π Controls Practicum (Talos)](https://app.notion.com/p/3e45fa76266c81838bffdfb3098023b3).
