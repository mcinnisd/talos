# Handoff: Talos hardware bring-up (2026-10-08)

## State
- `main` at `0a5311c`: PRs #1–8 merged, none open. 47 tests pass.
- `.venv` has `lerobot` 0.6.1 + Feetech SDK. CLI tools work: `lerobot-find-port`, `lerobot-setup-motors`, `lerobot-calibrate`, `lerobot-teleoperate`, `lerobot-find-cameras`.
- Sim pipeline (scripted expert → π₀.₅ LoRA on Modal → closed-loop eval): 70/100 on the v2 eval set. The v2g grasp-fix dataset is converted but not trained. The Oct 1 credit reset has passed, so the ~$6 warm-start run (command in TASKS.md) is unblocked, subject to the $30/month cap.
- `sim/chunk_executor.py` (async executor) works on the v1 world only; porting it to the v2 world is an open item in TASKS.md.

## Uncommitted work
- `robot/real_arm.py`: adapter between sim units (radians, MuJoCo joint order) and LeRobot (`use_degrees=True`: degrees for the five arm joints, 0–100 for the gripper, keys `<joint>.pos`). Rate limit per call, joint-limit clamping, `MockFollower` for dry runs.
- `tests/test_real_arm.py`: 5 tests pass. `test_arm_command_clamped_to_limits` has a leftover loop ending in `or True` that asserts nothing; clean it up.
- **Gripper map is a guess** (sim 100° ≈ 100 %). Confirm by reading the real jaw open and closed after calibration.

## User's side, in order
1. Assemble the follower, and the leader (records teleop demos). Note the motor voltage (7.4 V or 12 V) and the controller board.
2. Follow the [LeRobot SO-101 docs](https://huggingface.co/docs/lerobot/so101):
   - `lerobot-find-port`, once with the arm unplugged and once plugged in
   - `lerobot-setup-motors`, one motor at a time, gripper first (follower, then leader)
   - `lerobot-calibrate` (follower, then leader)
   - a small teleop test
3. Report errors and port names.
4. Add the wrist camera and the fixed scene camera, then `lerobot-find-cameras`.

## Claude's side, once the arm is up
- Fix the gripper mapping from real readings.
- Runner: camera images + state → policy → `ChunkExecutor` at 100 Hz → `RealArm.command`.
- Run the sim policy on the real arm with no real data first, then fix whatever breaks.
- Collect teleop data; fine-tune on RunPod (A40).
- Fill in `weeks/10_hardware_bringup/README.md` (due Sun Nov 29 PT) as steps complete.

## Constraints
- `AGENTS.md` rules apply; keep `TASKS.md` as the checklist.
- Settled: SO-ARM 101; weeks due Sunday PT; Tanzania Dec 22 – Jan 8; arm build window.
- Build first, papers second. Stay under $30/month on Modal unless approved. Nothing outside the repo without asking.
