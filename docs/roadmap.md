# Roadmap after hardware bring-up (2026-10-10)

The arm is up two months early: follower `talos` + leader `minos` calibrated on the Pi,
wrist + scene cameras streaming, teleop at 30 Hz. No real episodes yet. Sim side: v2
(70/100) and the v2g grasp-fix fine-tune (83/100, failed grasps 20 → 10; 2026-10-10).
Mirrored in Notion: π Controls Practicum (Talos) → Roadmap after hardware bring-up
(https://app.notion.com/p/3f55fa76266c8131a664c2e15cb08360).

Hard constraint: travel Oct 23 – Nov 8 (study only). Anything that needs the arm should
land before Oct 22, so the travel weeks can be spent on training runs and reading.

Concepts in **bold** have an entry in [learning_thread.md](learning_thread.md).

## Phase 1: make sim and real agree (Oct 10–14)

1. Done: v2g 83/100 vs v2 70/100 on the same 100 layouts; **recovery data
   (DART + offsets)** halved failed grasps. v2g/1999 is the warm-start base.
2. **Joint convention check**: replay a recorded sim trajectory through
   `robot/real_arm.py` (MockFollower first, then the real follower slowly) and compare
   joint angles, signs, gripper map. Update the gripper map from the real readings
   (follower shut at raw 1975, calibrated min 1940).
3. **Camera calibration** (`scripts/calibrate_cameras.py`): intrinsics for both cameras,
   wrist-camera **hand-eye** calibration, and the scene camera's pose in the base frame,
   from a printed ChArUco board seen at 15–20 arm poses. Same math as Week 11.
4. Record 5–10 practice episodes with `lerobot-record` to learn the workflow
   (reset time, re-record, dataset layout). Throw them away.

## Phase 2: first real dataset + matched sim (Oct 15–22)

1. Sim v3: scene camera moved to the measured real pose, with **domain randomization**
   (camera ±3 cm / ±3°, lighting, table texture), objects modelled on the blocks
   actually bought. Record ~1000 episodes locally, convert + norm stats on Modal.
2. Real: 40–50 **episodes** of "pick up the <colour> <shape>" with varied positions,
   fixed lighting. Back up to the Modal Volume and the Pi.
3. Train the two main arms of [sim_real_mixing.md](sim_real_mixing.md): **warm start**
   (W) and **warm start + mixed batches** (WM). ~$10 total.
4. Real eval protocol: 20 taped layouts × prompts, scored like the sim eval.

## Phase 3: travel (Oct 23 – Nov 8, no arm)

- Evaluate W vs WM from the recorded real eval runs; write up the comparison.
- **DAgger** in sim: roll out v2g, let the scripted expert label the states it visits,
  retrain. Compare against DART-only on the same eval set.
- Study: Weeks 6–7 reading, plus the learning-thread entries you flag.

## Phase 4: controls meets learning (Nov 9 – Dec 20, Weeks 8–14)

- Latency-robust executor on the real arm (portfolio project): remote π₀.₅ chunks,
  local 100 Hz `ChunkExecutor`, success vs latency per mode.
- Week 8 **momentum observer** → grasp detection from servo current/position on the real
  gripper (did it actually pick?), feeding a retry reflex.
- Week 9 telemetry sentinel → safe stop on stale actions / dropped replies.
- Week 11 visual servoing → precise final alignment (the fix for peg insertion).
- Task ladder: cubes → shape-stacker pieces into bowls by colour → full sort → pegs (stretch).

## Follow-on ideas (after the portfolio is in shape)

- **Gaussian splat real2sim**: reconstruct the desk from wrist-camera sweeps (arm poses
  known from FK, so camera poses are known) and render sim training images with the real
  background. Visual only; physics still comes from MuJoCo.
- Distil π₀.₅ into a small local policy (SmolVLA / ACT) that runs on the Pi.
