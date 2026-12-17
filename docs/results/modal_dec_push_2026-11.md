# Modal push before Dec 1: sim learning curves, start-pose rollouts, start-pose fine-tune (2026-11-29)

No arm. Paid for with the rest of November's Modal credit (cap: $30 for the month). Branch
`claude/project-thread-o5of5p` (from `v3-place`; PR #11 was still open and is not in it).

## Headline

- **Start-pose fine-tune helps significantly from disturbed starts, at no measurable cost from rest.** v5_wide
  (v5_sim step 8000 + 2000 steps on 300 wide-start + 300 rest-start sim episodes), on the frozen 100 layouts, paired
  with SIM step 8000 on identical layouts and starts (section 4): from the **2026-11-17 real start poses 27 vs 14
  placed** (exact McNemar p = 0.024), from **random wide starts 53 vs 35** (p = 0.003), from **rest 74 vs 77**
  (p = 0.65). The rolled start is still far from solved: 27 % vs 74–77 % from rest.
- **Sim learning curves** (frozen 100 layouts, from rest): SIM 7 → 44 → 49 → 77 placed at steps 2000 → 8000,
  SIM+REAL 7 → 11 → 17 → 34, REAL 0 throughout. Neither sim-trained model had plateaued at 8000.
- **SIMREAL is broken by the rolled-wrist start as SIM was**: 6/10 from rest vs 0/10 from the 2026-11-17 start
  poses in the sim (SIM: 8/10 vs 1/10).

## 1. Sim learning curves

Frozen eval set `docs/test_set/sim_eval_v5.json` (100 layouts, place task, start at rest), one pass, `--execute 5`,
300 steps = 30 s per episode. Files: `docs/results/v5_<model>_<step>_sim.json` (same format as the 8000 ones,
plus stages, the layout file's checksum and a summary).

| model | step | placed /100 | grasped /100 | wrong object | other failures |
|---|---|---|---|---|---|
| SIM | 2000 | 7 | 15 | 18 | failed_grasp 25, miss 42, missed_bowl 8, wrong_object 18 |
| SIM | 4000 | 44 | 46 | 10 | failed_grasp 23, miss 21, missed_bowl 2, wrong_object 10 |
| SIM | 6000 | 49 | 49 | 12 | failed_grasp 12, miss 27, wrong_object 12 |
| SIM | 8000 | 77 | 82 | 8 | failed_grasp 6, miss 4, missed_bowl 5, wrong_object 8 |
| SIM+REAL | 2000 | 7 | 13 | 6 | failed_grasp 29, miss 52, missed_bowl 6, wrong_object 6 |
| SIM+REAL | 4000 | 11 | 16 | 10 | failed_grasp 36, miss 38, missed_bowl 5, wrong_object 10 |
| SIM+REAL | 6000 | 17 | 22 | 7 | failed_grasp 13, miss 58, missed_bowl 5, wrong_object 7 |
| SIM+REAL | 8000 | 34 | 36 | 9 | failed_grasp 14, miss 41, missed_bowl 2, wrong_object 9 |
| REAL | 2000 | 0 | 0 | 0 | miss 100 |
| REAL | 4000 | 0 | 0 | 0 | miss 100 |
| REAL | 8000 | 0 | 0 | 0 | miss 100 |
| v5_wide (SIM + start-pose fine-tune) | 8000 + 2000 | 74 | 74 | 5 | failed_grasp 12, miss 9, wrong_object 5 |

Grasped = the target rose ≥ 2 cm (placed + `missed_bowl`), from each row's `failure`, so the October 8000 files
(which predate stages) count the same way. The 8000 rows are the October Mac runs. REAL 6000 was skipped (0/100 at
2000 and 4000; rule set beforehand).

**Check that the Modal eval matches the Mac.** The 2000–6000 rows ran on Modal (below), the 8000 rows on the Mac in
October. SIM step 8000 rerun on Modal: **77/100, the same as on the Mac**; 84 of 100 layouts had the same outcome
(the policy samples its actions, so some layouts flip between runs anyway). Kept in the volume, not in the repo.

**How the eval ran.** Running the clients on the Mac (8 GB M1) took ~2 min per episode with four clients at once (it
swapped); ~7 h per round. `cloud/train_modal.py::sim_eval` instead serves the checkpoint and runs
`sim/eval_policy.py` in the same L4 container: MuJoCo 3.14.0 in its own venv (numpy 2; openpi pins numpy < 2),
EGL rendering, six chunks of the frozen set in parallel against the local server (~190 ms per policy call).
About 15 min and $0.45 per 100-layout eval.

    modal run cloud/train_modal.py::sim_eval_main --exp-name v5_sim --dataset v5simsh --step 4000 \
        --out ~/talos_runs/dec_push/v5_sim_4000_sim.json     # writes <out>.parts.json; merged into docs/results

## 2. Start pose: rest vs the 2026-11-17 starts (step 8000)

`scripts/sim_rollouts.py`, layouts 1–10 of the real test rebuilt in the sim (nominal camera), 200 steps = 20 s, one
episode per layout and start. "Real" = each layout's first scored start pose of
`~/talos_runs/20261117-201521_SIM+SIMREAL+REAL+REAL2K` (wrist_roll −83…−110 deg). Files: `docs/results/rollouts/`.

| model | from rest | from real starts | failures from real starts |
|---|---|---|---|
| SIM | 8/10 | 1/10 | miss 8, failed_grasp 1 |
| SIMREAL | 6/10 | 0/10 | miss 9, failed_grasp 1 |
| v5_wide (section 3) | 9/10 | 3/10 (layouts 1, 3, 9) | failed_grasp 4, miss 3 |

SIMREAL finishes what docs/results/real_to_sim_step1.md left open: it is as start-pose-fragile as SIM. Its 3/10 on
the real arm on 11-17 (layouts 3, 8, 9) came despite this; from rest it places 6/10 in the sim on these layouts.

## 3. Start-pose robustness fine-tune (v5_wide)

The "refine the sim" change from real_to_sim_step1.md: give the sim data disturbed starts.

**Data.** `sim/record.py --start-noise wide` (sim/pickworld.py `WIDE_START_DEG`): wrist_roll uniform −120…+30 deg
(absolute), and offsets from V5_REST of pan ±15, lift −2…+15, elbow ±6, wrist_flex −12…+8 deg (v5: ±3 deg on all).
That covers every 2026-11-17 start (pan 0…−12, lift −91…−104, flex 55–66, roll −83…−110). Everything else as the v5
recording (`sim_runs/v5_place/meta.json`: noise 0.04, offset 0.01, pace 0.25, retry 0.1, recovery 0.2), seed 6.
Recovery episodes (20 %) start near the block as in v5, so ~80 % of the new episodes start rolled. The scripted
expert un-rolls the wrist on the way and still succeeds: 300 kept of 372 tries (v5: 1000 of 1446). Recorded on 30
Modal CPU containers with OSMesa (`cloud/train_modal.py::record_main`); renders checked by eye against Mac ones.

    modal run cloud/train_modal.py::record_main --out raw/v5_place_wide --workers 30 --per-worker 10

Mixed 1:1 with 300 original v5 rest-start episodes (75 from each recording worker of `sim_runs/v5_place`, uploaded as
`episode_rest_*.npz` into the same raw folder), converted in 16 shards (600 episodes, 85,400 frames):
dataset `v5wide` in cloud/so101_policy.py. Normalised with v5simsh's norm stats (those of the model it starts from;
the wide starts' wrist roll −120 deg is only just below that set's q01 of −93 deg).

    modal run --detach cloud/train_modal.py::convert --raw raw/v5_place_wide --dataset v5wide --shards 16

**Training.** LoRA as before, warm start from v5_sim step 8000, 2000 steps, batch 32, L40S, validation on v5sim_val:

    modal run --detach cloud/train_modal.py::train --exp-name v5_wide --dataset v5wide --init-from v5_sim/8000 \
        --steps 2000 --val-dataset v5sim_val --val-interval 500

4.4 s/step, 2.4 h, $6.78. Training loss 0.0105 → 0.0063; validation loss (v5sim_val, rest starts) 0.042 (step 0,
i.e. v5_sim 8000) → 0.039 / 0.037 / 0.035 / 0.036 at 500 / 1000 / 1500 / 1999. Only step 1999 is kept (openpi keeps
the latest plus multiples of 2000): `checkpoints/pi05_so101_sim_lora/v5_wide/1999`, serve with
`--exp-name v5_wide --dataset v5wide --step 1999`.

**Results.**

| model | frozen 100, from rest: placed / grasped | layouts 1–10 from rest | layouts 1–10 from 11-17 starts |
|---|---|---|---|
| SIM (v5_sim 8000) | 77 / 82 | 8/10 | 1/10 |
| v5_wide (v5_sim 8000 + 2000 wide) | 74 / 74 | 9/10 | 3/10 |

Files: `docs/results/v5_wide_1999_sim.json`, `docs/results/rollouts/rollouts_WIDE.json`. From the rolled starts
v5_wide's failures moved from misses (SIM: 8 of 9) towards grasps that fail (4 failed grasps, 3 misses): it now
gets to the block more often. Rest-start skill held within the eval's noise.

What next, if this is pursued: more wide data or a higher wide share (the mix was 1:1, 2000 steps), training on
wide starts from scratch alongside v5 rather than as a short fine-tune, and fixing the failed grasps that now follow
the rolled-start approaches (section 4). On the arm the runner already starts from rest, which
sidesteps the problem; this matters for robustness, not for the next real test.

## 4. Significance test: v5_wide vs SIM from disturbed starts (2026-12-01, December credit)

Frozen 100 layouts with the arm's start overridden after the layout is set (`sim/eval_policy.py --start-pose`,
objects untouched, jaws at rest), identical for both models; one pass each, on Modal (`sim_eval`).

- **Real starts**: `--start-pose docs/test_set/real_starts_20261117.json`, the first scored start pose of each of the
  10 layouts of the 2026-11-17 run; layout i gets real start (i mod 10) + 1 (wrist_roll −83…−110 deg).
- **Wide starts**: `--start-pose wide:7`, a draw from WIDE_START_DEG (the v5_wide training distribution) seeded by
  [7, layout id]. Note this is the distribution v5_wide was trained on, so it flatters v5_wide; the real starts are
  the fairer test.

| start | SIM 8000 placed / grasped | v5_wide placed / grasped | placed by only SIM / only v5_wide | exact McNemar p (placed) | p (grasped) |
|---|---|---|---|---|---|
| rest (sections 1, 3) | 77 / 82 | 74 / 74 | 11 / 8 | 0.65 | – |
| 2026-11-17 real starts | 14 / 19 | **27 / 30** | 8 / 21 | **0.024** | 0.080 |
| wide (seed 7) | 35 / 37 | **53 / 54** | 8 / 26 | **0.003** | 0.005 |

Failures from the real starts: SIM miss 59, failed_grasp 14, wrong_object 8, missed_bowl 5; v5_wide miss 37,
failed_grasp 25, wrong_object 8, missed_bowl 3. As in the 10-layout rollouts, v5_wide reaches the block much more
often from a rolled wrist (misses 59 → 37) but many of those approaches end in a failed grasp. Files:
`docs/results/v5_{sim_8000,wide_1999}_{realstart,widestart}_sim.json`. Exact McNemar = two-sided binomial test on
the discordant layouts. Cost: $2.30 (four L4 evals) on December credit; an earlier attempt on 2026-11-30 was
cancelled twice mid-run (client disconnect, then an unexplained cancel) and cost ~$2 of November credit + $0.26 of
December's, with no results.

## Spend (November Modal compute)

| item | cost |
|---|---|
| Before 2026-11-29 | $8.17 ($7.75 to Nov 24, ~$0.42 after) |
| Step 1, first try with Mac clients (abandoned: too slow) | $0.65 |
| Step 1, Modal smoke + 10 frozen-set evals (incl. the SIM 8000 check) | $4.59 |
| Step 2, SIMREAL rollouts (server for the Mac client) | $0.23 |
| Step 3b, recording on 30 CPUs + conversion | $0.99 |
| Step 3c, fine-tune (L40S, 2000 steps) | $6.78 |
| Step 3d, frozen-set eval + rollouts | $0.62 |
| 2026-11-30 significance-test attempt (cancelled, no results) | ~$1.74 |
| **November total** | **$23.63** of the $30 cap (all credits; billed $0) |
| December: section 4 ($2.30) + cancelled attempt ($0.26) | $2.56 |

From `modal billing report`, attributed by app id. Storage is covered by the free allowance. Every app was stopped
at the end (`modal app list`: none running).

## Not done / caveats

- One pass per eval; the policy samples, so ±5 placed is within noise (same checkpoint: 84/100 layouts agree).
- The 8000 rows ran on the Mac (OpenGL), the rest on Modal (EGL; wide episodes recorded with OSMesa). The SIM 8000
  rerun on Modal matched (77/77), so the curves are comparable.
- The v5 sim set on the Modal volume as a LeRobot dataset is only the 50-episode smoke set; the full 1000-episode
  sharded set the v5 models trained on lives elsewhere (RunPod). The 300 rest episodes in v5wide were uploaded from
  `sim_runs/v5_place` for this.
- Rollouts: 10 layouts, one episode each per start; real start = the first scored trial's pose per layout.
- Intermediate v5_wide checkpoints (1000) were not kept, so there is no v5_wide learning curve.
