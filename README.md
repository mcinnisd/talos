# Talos

Talos is my 15-week controls practicum on a physical SO-ARM 101. The arm is a 6-DOF follower driven through LeRobot (`so101_follower`), with a leader arm for teleoperation. Simulation is MuJoCo. Pinocchio supplies the analytic model (forward kinematics, Jacobians, dynamics) that the weekly controls exercises check against. The measured work is a sim-to-real evaluation of π₀.₅, fine-tuned with LoRA, on one task: put a wooden block in a bowl. A wrist camera rides on the gripper, and a second camera is fixed over the desk. Both are calibrated into the sim. The practicum runs through 10 January 2027 and is still in progress.

## Results

I trained three policies from the same π₀.₅ base, with the same LoRA setup, and stopped each at step 8,000. The training data is the only difference.

| Model | Training data |
| --- | --- |
| SIM | 1,000 scripted MuJoCo demonstrations (950 for training, 50 held out for validation loss) |
| REAL | 100 usable real teleop demonstrations |
| SIM+REAL | both, mixed 70% real / 30% sim in each batch |

Sim success is one pass over a frozen set of 100 layouts (`docs/test_set/sim_eval_v5.json`), starting from the rest pose the sim data used. Placed means the target block ended in the bowl.

| Model | Placed / 100 | Grasped / 100 |
| --- | --- | --- |
| SIM | 77 | 82 |
| SIM+REAL | 34 | 36 |
| REAL | 0 | 0 |

Grasped means the target rose at least 2 cm (placed, plus a lift that missed the bowl). REAL's 100 episodes are all misses. The same frozen set at the earlier checkpoints, still from rest: SIM placed 7, 44, 49, then 77, and SIM+REAL placed 7, 11, 17, then 34, at steps 2,000, 4,000, 6,000, and 8,000. REAL stayed at 0. Per-episode files are `docs/results/v5_{sim,simreal,real}_<step>_sim.json`. A later rerun of SIM at step 8,000, in the same container as the policy, also scored 77/100, and 84 of 100 layouts matched the first run. The policy draws a new action chunk on every call, so a layout can flip between identical runs.

On the real arm, 17 November 2026, I scored the first 10 of 20 planned layouts. SIM+REAL placed 3/10. SIM, REAL at step 8,000, and REAL at step 2,000 placed 0/10. The Wilson 95% interval on 3/10 is about 11–60%, so this number is preliminary. The session also left the pre-registered protocol: every trial started with the wrist rolled about 90° from the training rest pose, the blocks sat about 9 cm off the layout cards, and all ten layouts ran under the lamp. Write-up: `docs/results/real_test_2026-11-17.md`.

### Start pose, then a targeted sim-data fix

The rolled wrist accounts for SIM's miss on the arm that day. In sim, on the same 10 layouts and the nominal camera, SIM at step 8,000 placed 8/10 from the rest pose and 1/10 from the recorded real start poses. SIM+REAL split the same way (6/10 from rest, 0/10 from those starts). Read the real-arm 3/10 as a robustness data point. A clean sim-to-real score still needs the rerun from rest, with the blocks on the marks. Write-up: `docs/results/real_to_sim_step1.md` and section 2 of `docs/results/modal_dec_push_2026-11.md`.

v5_wide is a 2,000-step fine-tune of SIM on extra sim demonstrations whose starts cover that rolled wrist (300 wide-start episodes mixed 1:1 with 300 rest-start episodes). On the frozen 100 layouts, paired against SIM step 8,000:

| Start | SIM placed | v5_wide placed | exact McNemar p |
| --- | --- | --- | --- |
| Rest | 77 | 74 | 0.65 |
| 17 November real starts | 14 | 27 | 0.024 |
| Random wide starts, seed 7 | 35 | 53 | 0.003 |

The 17 November starts are the fair comparison. The wide-start row is drawn from the distribution v5_wide trained on, so it is the easier of the two disturbed-start tests. Rest-start placement did not move by a measurable amount (p = 0.65). From the real starts, misses fell from 59 to 37 and failed grasps rose from 14 to 25: the arm reaches the block more often, and the grasp is the next error. v5_wide has not been scored on the real arm. Each cell is one pass of a stochastic policy. Write-up and files: `docs/results/modal_dec_push_2026-11.md`.

## Layout

- `sim/` — MuJoCo scene, scripted expert, recorder, closed-loop eval, async action-chunk executor
- `robot/` — real-arm adapter, teleop recorder, policy runner
- `cloud/` — Modal and RunPod training, and sim eval in the same container as the policy
- `scripts/` — camera calibration, real-test scoring, start-pose rollouts
- `docs/results/` — the numbers above, plus the learning-curve files
- `docs/test_set/` — frozen sim layouts and the real test sheet, both fixed before the v5 training runs
- `docs/experiment_plan.md` — the pre-registered comparison
- `weeks/` — the 15-week outline. Week 01 has a forward-kinematics check. The later weeks are still briefs.
- `tests/` — model cross-checks and sim tests. CI runs them (`.github/workflows/sim.yml`).

Checkpoints and recorded episodes stay on the training machine. The SO-ARM100 URDF and meshes come from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), cloned beside this repo, and are not vendored here.

## Running the sim and the evals

```bash
bash scripts/setup_sim.sh
```

That clones SO-ARM100, builds `.venv`, and runs `pytest`. It prints the `SO101_URDF` export. Use `so101_new_calib_camera.urdf`: joint zero is mid-range, and the model includes the Hex-Nut wrist camera.

Scripted expert on the frozen sim set (no policy server; the file is the v3 place world):

```bash
python -m sim.eval_policy expert --v2 --layouts docs/test_set/sim_eval_v5.json
```

A trained checkpoint is served from Modal or RunPod. Weights are outside this repo. Point the eval at the printed `wss://` URL:

```bash
python -m sim.eval_policy "$POLICY_URL" --v2 \
  --layouts docs/test_set/sim_eval_v5.json --execute 5 \
  --out docs/results/my_run.json
```

`--start-pose docs/test_set/real_starts_20261117.json` uses the 17 November wrist poses. `--start-pose wide:7` draws the wide-start distribution from the v5_wide comparison. The 100-layout learning curves ran in-container via `cloud/train_modal.py` (`sim_eval`), which keeps rendering next to the policy. Training steps are in `cloud/runpod/README.md`. Hardware, cameras, and model gotchas are in `docs/setup.md`.

## Status

In progress through 10 January 2027. The tables above are the results so far. Still open: a full 20-layout real run from the rest pose with the blocks on the layout marks, and any real-arm measurement of v5_wide. The latency executor in `sim/chunk_executor.py` is implemented and unit-tested. The success-versus-latency sweep against these policies is still open.

## License

MIT. See [LICENSE](LICENSE).
