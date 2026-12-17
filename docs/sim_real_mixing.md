# Sim + real: warm start vs mixed batches

> **Revised 2026-10-10 (current plan):** all three models start from the π₀.₅ base — SIM (v3 sim only),
> SIM+REAL (fixed ~70/30 real/sim per batch), REAL (teleop only) — 4000 steps each (ckpts every 1000), evaluated in sim and on
> the real arm. Warm-starting from v2g was dropped because its weights learned the old cameras and objects.
> The arms table below is the original idea, kept for reference. The comparison that was actually run is docs/experiment_plan.md.

Planned 2026-10-09, before any real data exists. Question: with ~50 real teleop
episodes and 1,000+ sim episodes, what is the best way to use both for π₀.₅ on
the real SO-101?

## Why mix at all

- Sim data is cheap and wide: every colour, shape, position and phrasing, with
  perfect labels. It teaches *what* to do and the rough motion of a pick.
- Real data is expensive and narrow, but it is the only source of real pixels
  (camera colour, lighting, blur), servo backlash, real friction and the desk.
- Sim only: strong in sim, confused by real images and dynamics (sim-to-real gap).
  Real only (50 episodes): overfits to the demo positions.
- The two only help each other if they look alike to the model: same camera
  roles (scene + wrist), same joint convention and units, same 10 Hz action
  rate, same task phrasing, similar objects (2–3.6 cm red/blue/green/yellow/purple
  cubes, bricks, cylinders, as in `sim/pickworld.py`).

## Arms

All arms train with the same recipe (LoRA, batch 32) and are evaluated at
steps 1000 and 2000 (`keep_period=1000`).

| Arm | Init | Training data | What it answers |
|---|---|---|---|
| S0 | v2g (sim) | none | zero-shot floor: how far does sim alone get on the real arm? |
| R | π₀.₅ base | real only | baseline without sim |
| W | v2g (sim) | real only | **warm start**: does sim pre-training make real data go further? |
| M | π₀.₅ base | sim + real mixed per batch | **mixed batches** (co-training) from scratch |
| WM | v2g (sim) | sim + real mixed per batch | both; the expected winner |

Mixing ratio for M / WM: start with ~70 % real, 30 % sim per batch. openpi reads
one LeRobot dataset, so build a merged dataset (real episodes oversampled to hit
the ratio) rather than changing the loader. If WM wins, sweep 50 / 70 / 90 % real.

## Metrics

- Real success rate on a fixed set of 20 taped layouts × prompts (same set for
  every arm), split by colour and failure type (miss / failed_grasp / drop /
  wrong_object, as in `sim/eval_policy.py`).
- Sim success on the v2 eval set (100 layouts, seed 1000) to measure forgetting:
  W should lose some sim skill, WM should keep it.
- Noise: n = 20 real trials is about ±20 points, so only large gaps count; rerun
  the top two arms with n = 40 before concluding anything.

## Prerequisites

1. v2g sim fine-tune (launched 2026-10-09,
   `--init-from v2/3999 --steps 2000`); eval vs v2 step 3999 (70/100).
2. Joint convention check: replay a sim trajectory on the real arm through
   `robot/real_arm.py` and compare angles (signs, offsets, gripper map).
3. Real data: 40–50 episodes of "pick up the <colour> <shape>" with the wrist +
   scene cameras, block positions varied, lighting fixed. Record at 30 fps;
   subsample to 10 Hz and 224² in the convert step.
4. Convert step for real LeRobot recordings (degrees → sim radians, camera keys →
   sim slots) so real and sim share one format.

## Budget

Each arm is roughly 1–2.3 h on an L40S (~$3–6 at ~4 s/step). Within the
$30/month Modal credit, run W and WM first (the main comparison), then R and M
next month if the gap is interesting. S0 costs only a serve.

## Data retention

Nothing is deleted: Modal Volume `talos-data` keeps raw/, lerobot/, assets/ and
every 1000-step checkpoint. Real recordings live on the Pi
(`~/.cache/huggingface/lerobot/`) and get copied to the Volume before training.
