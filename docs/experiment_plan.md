# Experiment: sim, sim + real, or real data for a VLA on a $200 arm?

Written 2026-10-10 as the pre-registered plan for the paper. Fix everything here *before*
training; anything changed later gets a dated note in the Changes section.

## Question

With a fixed budget of compute and a low-cost SO-101 arm, which training data gives the best
real-world pick success for a fine-tuned π₀.₅: scripted sim demonstrations, human teleop
demonstrations, or both?

Hypotheses:
- H1 SIM-only transfers to the real arm, but worse than any model trained with real data
  (sim-to-real gap: rendering, physics, calibration error).
- H2 SIM+REAL beats REAL-only on the real arm, most on positions/colours/phrasings that the
  real data covers thinly (sim supplies breadth, real supplies grounding).
- H3 REAL-only does worst in sim; SIM+REAL keeps most of SIM's sim performance (no forgetting).

## Conditions (the only thing that changes is the training data)

| Model | Training data | Init |
|---|---|---|
| SIM | v3 sim expert episodes (~1000) | π₀.₅ base |
| SIM+REAL | v3 sim + real teleop, fixed per-batch ratio 70 % real / 30 % sim | π₀.₅ base |
| REAL | real teleop episodes (~100) | π₀.₅ base |

Held fixed across all three: π₀.₅ base checkpoint, LoRA config, batch size 32, learning-rate
schedule, 4000 steps with checkpoints every 1000, action horizon 10 at 10 Hz, image size 224,
joint convention (sim radians; real converted with `robot/real_arm.py` offsets), prompt
templates, and the checkpoint-selection rule (below).

## Data

**Sim v3** (`sim.record --v2 --world v3`): `PickWorld("v3")` with the calibrated real cameras
(scene camera pose + fov from `docs/calibration/cameras_run1_2026-10-10.json`, wrist camera from
hand-eye), ±3 cm / ±3° scene-camera jitter, lighting jitter, objects modelled on the real wooden
block set (sizes from measurement, ± randomisation), spawned only inside the scene camera's view
and the arm's reach. Scripted expert with DART noise (σ ~ U(0, 0.04) rad) and near-grasp offsets
(≤ 2 cm) with corrections. ~1000 successful episodes.

**Real** (`~/record.sh` on the Pi, lerobot-record at 30 fps): ~100 episodes of
"pick up the <colour> <shape>"-style prompts: ~80 normal, ~20 deliberate recoveries (off
approach or missed grasp, then fixed). Block positions on a grid over the visible reachable
area, colours and shapes balanced, prompt wording varied, lighting kept consistent, cameras
untouched. Converted to the sim format: frames centre-cropped 640×480 → 480×480 → 224,
joints through the calibration offsets, 30 → 10 Hz.

**Held out**: 20 real test layouts (block arrangement + prompt), taped and photographed before
any training, never recorded. Sim test set: 100 layouts, seeds 1000+, every 4th with a held-out
phrasing (as in the v2 evals).

## Variables (reviewed 2026-10-11)

**Independent variable:** the training data (SIM / SIM+REAL / REAL). Nothing else differs between models.

**Controlled (identical for all three):** π₀.₅ base weights; LoRA config; batch 32; LR schedule; 4000 steps,
checkpoints every 1000; action horizon 10 at 10 Hz; delta actions for the arm, absolute gripper; 224 px images;
camera roles (scene → base slot, wrist → left-wrist slot); joint units (sim radians; real via
`robot/real_arm.py` offsets); prompt templates and object vocabulary; checkpoint-selection rule; evaluation
protocol and test layouts.

**Dependent (measured):** success rate in sim (100 layouts) and real (20 layouts); failure types (miss,
failed_grasp, drop, missed_bowl, wrong_object); success by lighting condition; learning curves per checkpoint.

**Matched between sim and real** (so SIM transfers and SIM+REAL mixes cleanly):
| Item | Sim v3 | Real | Status |
|---|---|---|---|
| Scene camera pose + fov | calibrated (run1), ±3 cm/±3° jitter | taped in place | done; don't move the camera |
| Wrist camera mount + fov | hand-eye calibration | — | done; real frames undistorted in conversion (sim is pinhole) |
| Image crop | square render, vertical fov 37.1° | 640×480 centre-cropped to 480×480 → 224 | converter |
| Arm colour | black, cream camera mount | black PLA | done |
| Table | grey-brown, cool→warm tint per episode | walnut desk | done (no grain in sim) |
| Lighting | intensity + colour temperature randomised | ~3 deliberate conditions | done |
| Bowl | Ø 6.25 in, 2 in tall, 1.5 in deep | David's bowl | wall thickness + colour still needed |
| Blocks | cube, brick, lying cylinder ("log"), roof triangle; red/blue/green/yellow; listed sizes ±4 % | wooden building-block set | done (arch, half-round, plank excluded) |
| Prompts / vocabulary | colours red/blue/green/yellow; nouns cube/block/square, brick/rectangle/long block, cylinder/log/round block, triangle/roof/triangle block | same | done |
| Start pose | HOME ± 0.15 rad | must start each episode at the same pose | define after recalibration |
| Joint angles | radians | LeRobot degrees + offsets | re-derive after recalibration |
| Gripper | radians | 0–100 % | map from real open/closed readings after recalibration |

**Known differences we accept (and report):** sim expert speed (~11 s/episode) vs human teleop (~20–30 s);
scripted top-down grasps vs human grasps; sim keeps only successful expert episodes; sim desk has no wood grain
or clutter; sim physics (contacts, servo dynamics) is approximate; scene-camera pan offset unobservable (±5°).

**Test layouts:** generated once from a fixed random seed *before any training*, without looking at the data or
results, then never changed. Taping/photographing can wait until test time; the only rule before then is not
to record those exact layouts.

## Evaluation

- Sim: `sim.eval_policy --v2 --world v3 --episodes 100 --seed 1000`, success = target lifted
  4 cm with the others still down; failure types miss / failed_grasp / drop / wrong_object.
- Real: the 20 test layouts, same order for every model, one attempt each, 90 policy steps max
  (9 s at 10 Hz). Success = target lifted clear of the table and held 2 s. Failure types as in
  sim, scored by David from the recorded video. Also log: time to grasp, interventions (if a
  run must be stopped for safety it counts as a failure).
- Checkpoint selection: the best of 1000/2000/3000/4000 by **sim** success for SIM and SIM+REAL,
  and by a separate 10-layout real validation set for REAL (it can't be selected in sim fairly).
  Report every checkpoint's numbers too (learning curves).
- Statistics: report success with Wilson 95 % intervals; n = 20 real is ±~20 points, so the
  real comparison is about large effects; if two models land within ~15 points, run 20 more
  layouts for those two.

## Budget and schedule

Training costs ~$3.3 per 1000 steps on an L40S (v2g: 2000 steps = $6.61), so ~$13 per model;
converting v3 sim data ~$2; each eval serve <$1. October has ~$23 left (as of 2026-10-10), so:

- Oct: record v3 sim (Mac, free) → convert → train SIM (4000 steps).
- Oct 11–22: real data (~100 episodes) + the 20 test layouts; real-arm runner; zero-shot SIM on
  the real arm (serve only).
- Nov 1 (credit reset, during travel): train SIM+REAL and REAL.
- Nov 9+: real evals of all three; sim evals; write-up.

Follow-ups (not in the main comparison): sim DAgger round on SIM; real HG-DAgger (leader
takeover in the runner); teleop perturbations ("real DART"); Gaussian-splat backgrounds.

## Paper outline (LaTeX)

1. Introduction: low-cost arms, VLAs, the sim-vs-real data question.
2. Setup: SO-101 + Pi 4, cameras, calibration (intrinsics, hand-eye, joint offsets), latency.
3. Data: sim v3 world and expert (DART, offsets), real teleop protocol.
4. Training: π₀.₅ LoRA, conditions, mixing ratio.
5. Results: sim and real success, failure types, learning curves.
6. Discussion: what transferred, what didn't, cost per point of success.
7. Appendix: calibration numbers, prompt templates, every checkpoint.

## Changes

- 2026-10-10 (before any training): task changed from pick-and-lift to **pick-and-place into a bowl**
  (David's handmade bowl, modelled from measurements for collision plus an iPhone scan for looks).
  Prompts "put the <colour> <shape> in the bowl"; success = target block resting inside the bowl,
  other blocks still on the table; bowl position randomised per episode (sim) / moved between
  episodes (real). Expert gains a carry-and-release phase. Steps (4000) and everything else unchanged.
- 2026-10-11: real data uses **deliberately varied lighting**: ~3 conditions (bright daylight, dim/evening
  daylight, lamp with blinds closed), ~1/3 of episodes each, every colour/shape/position/bowl spot covered
  within each condition; condition logged per session. The 20 real test layouts use the same split (~7 each),
  and results are also reported by lighting condition. Avoid very dark scenes, hard arm shadows, glare and
  very warm bulbs.
- 2026-10-11: blocks = David's wooden building-block set; the experiment uses 4 shapes (cube 1 1/8 in; brick
  2 3/8 × 1 1/8 × 1 1/8 in; cylinder Ø 1 1/8 × 2 3/8 in lying on its side; roof triangle 1 5/8 in base,
  1 1/8 in sides and depth) × 4 colours (red, blue, green, yellow). Lying cylinders get rolling friction
  (condim 6). Expert place success 88/100 (triangle 31/32, brick 23/25, cube 18/20, cylinder 16/23); kept sim
  data therefore under-represents cylinders slightly. v3 sim arm recoloured black with a cream camera mount,
  table grey-brown, light colour temperature randomised. Real test set frozen: seed 7000,
  docs/test_set/real_test_layouts.{md,json}, generated before any training.
- 2026-10-11 (review before the final sim recording): the cylinder is dropped; the experiment uses cube, brick,
  triangle × red/blue/green/yellow (expert 57/60). Real test set regenerated without cylinders (still seed 7000,
  before any training). Fixes from the sim review: (1) layouts where the arm's start pose touches a block are
  redrawn (a block was being shoved at reset); (2) v3 images are rendered at 448 px and area-downsampled to 224,
  matching real 480 px frames shrunk to 224; (3) the real recorder now issues spatial prompts ("the one on your
  left") with the same 35/35/30 colour / colour+shape / spatial mix as the sim, so REAL sees every prompt type the
  test set uses. A pre-review sim recording (1000 eps) was set aside unused (sim_runs/v3_place_prereview).
- 2026-10-13 (before any v5 model trains; v5 design doc: https://claude.ai/code/artifact/d72d86df-b530-4207-b6f2-b5efdcb5bcab).
  The 2026-10-12 SIM run on the pre-fix recording is a **practice run**, not the SIM model (28/91 sim on the
  old world at step 3999). Decisions frozen by David:
  1. Prompts: colour 40 % / colour + shape 30 % / position 30 %; position only when the target beats the
     runner-up by 4 cm; shape never alone. Evals report success and wrong-object rate per prompt type; drop
     position prompts before the final runs if they pollute.
  2. ~15 % of sim episodes are retries (deliberate failed grasp, reopen, re-approach).
  3. DART noise kept through the descent; near-grasp offsets up to 3 cm.
  4. Expert phase durations vary ±25 %, slower final descent and close (episodes no longer all 10.8 s).
  5. Start pose = the real arm's rest pose after recalibration, ±0.15 rad.
  6. Steps: more than 4000, same for all three models, chosen from a held-out validation-loss curve; full
     training-loss log saved to the volume.
  7. Compute: the three final models train on RunPod (A40, ~$20 total); Modal credits for evals. Only after
     the sim is finalized, validated and the real demos are recorded.
  8. Each model reported at its final step; 1000-step checkpoints as learning curves.
  Sim fixes already in (branch v3-place): tapered bowl with glaze, everything in the scene camera and not
  under the arm, expert reach over the bowl, grip friction 0.5 / 1 N·m / stiff jaw contact, light
  direction, disjoint record/eval RNG streams, per-episode layout + git SHA.
- 2026-10-19 (before any v5 model trains): v5 sim aligned to David's first real episodes (real_lamp1, later
  excluded from training): scene camera from calibration run2 in the desk frame, turned to match the real
  centre crop; folded real rest pose (3.2, -104, 85.9, 65.5, -3.4 deg), sim lift limit -105 deg; real-like
  pacing (normal episodes 15-19 s); 20 % recovery episodes that start 2-6 cm off target and correct over
  3.5-8 s, 10 % honest regrasp retries (replaces decision 2's 15 % retries); gripper opens 18 deg past the
  block, squeezes 4 deg; higher release; retreat ends ~14 cm up; layout rings blocks 12-31 cm, bowl 17-32 cm,
  -0.9..1.5 rad within desk limits, clear of the resting jaws, fully in the (jittered) scene view. Real cards
  and the regenerated real test set use the same rules. Sim eval limit 30 s. Approved by David from the
  48-episode sample.
- 2026-10-20: all three models train on RunPod A40s (L40S sold out) with the 10k-step LR schedule and **stop
  at step 8000** (David, for budget; REAL's validation loss bottomed near step 1500 and drifts up slightly after,
  so more steps mostly help the sim-data models). Checkpoints at 2k/4k/6k/8k. Reported at step 8000. SIM and
  SIM+REAL restarted at 14:38 UTC after an out-of-RAM crash at their step-1000 checkpoint.
- 2026-11-16 (David approved, before any scored real-arm run; review: https://claude.ai/artifact/6wsHfxkHc9fthDfht26Usa).
  **Real test protocol changed**; the 20 frozen layouts are unchanged. (1) Interleaved: each layout is set up once and
  every model runs on it before the next layout, blocks put back on the same outlines between models, in a random
  order per layout (`robot/run_policy.py` with several URLs; the seed is saved in run.json). Before: one full run per
  model, so each model saw a separately rebuilt layout, at a different time and light. (2) Blind: the screen shows
  "model A / B / ..."; the label goes only to results.jsonl. (3) Stage scores instead of placed / grasped / neither:
  never reached the target, reached, lifted, over the bowl but ended outside, placed; plus lifted a wrong block and
  wrong block in the bowl. "Placed" and "grasped" keep their old meanings (grasped = lifted or better). (4) A fourth
  policy, REAL at step 2000, runs beside the three at step 8000: REAL's validation loss was lowest near step 1500, so
  step 8000 alone would report it past its best. The step-8000 numbers stay the primary comparison. (5) Each trial
  saves the raw scene frame at its start and end. (6) Analysis (`scripts/score_real_test.py`): Wilson 95 % intervals
  per model and exact paired sign tests per layout; a second attempt per layout for any two models within 15 points
  (as planned on 2026-10-10 with "20 more layouts").
- 2026-11-17 (after the first scored real session; results: docs/results/real_test_2026-11-17.md). Runner changes
  for the rerun, no change to layouts, models or scoring: (1) every fold-back goes to one fixed rest pose (REST_SIM =
  the sim's V5_REST) along a retract → swing → settle path, instead of to the previous trial's start (the start pose
  drifted ~25 deg over the session and the jaw tips dragged on the table); (2) a trial starts only with every arm
  joint within 8 deg of rest (`f` folds there); (3) a camera dropout ends the trial unscored and reruns it with the
  same model instead of ending the run. The 2026-11-17 session (layouts 1–10, all under the lamp, wrist rolled ~90 deg
  at every start, scene camera moved since the demos) is kept as a separate robustness result, not merged with the
  rerun.
