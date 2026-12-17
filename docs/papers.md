# Paper queue (project-driven)

Papers that came up while building. Each entry says what we saw in our own
runs that makes it worth reading. The course reading track (π₀, π₀.₅, ACT,
OpenVLA, Diffusion Policy, Octo, …) is kept with the course notes, outside this
repo. This list is the repo-side companion. Titles and authors are from memory; check them
before citing.

## Executing action chunks

**Why:** on the v1 sim pick policy (π₀.₅ LoRA, 10-step chunks), replanning
every 3 actions scored 7/30 (23%) against 17/30 (57%) replanning every 5, on
the same 30 layouts (2026-09-28). More frequent replanning made it worse. The
likely cause: each call samples a fresh trajectory from the flow model, so
switching chunks often makes consecutive motions inconsistent.

- **ACT**: Zhao, Kumar, Levine, Finn, *Learning Fine-Grained Bimanual
  Manipulation with Low-Cost Hardware* (RSS 2023). Action chunking plus
  *temporal ensembling*: average the overlapping predictions from successive
  chunks instead of switching between them.
- **Real-time chunking**: Black, Galliker, Levine (Physical Intelligence),
  *Real-Time Execution of Action Chunking Flow Policies* (2025). Keeps the next
  chunk consistent with what's already executing while inference runs, for
  flow-matching policies like π₀. Directly relevant to our chunk-switching
  result and to the ~0.45 s network round trip.

**Tried in talos (2026-09-28):** `sim/eval_policy.py --ensemble 0.01` on the v2
policy (step 3999), first 50 eval layouts: 36/50 vs 35/50 replanning every 5
steps; 15 of 50 layouts flipped between the two runs either way. No measurable
gain for 5× the queries at this policy's error level. Real-time chunking
(consistency with the chunk already executing) is still worth reading for the
real robot, where the ~0.4 s round trip matters.

## Recovering from mistakes (covariate shift)

**Why:** v1 failures swung the arm far off the demonstrated path, the classic
compounding-error pattern. v2 adds DART noise to the expert demos.

- **DAgger**: Ross, Gordon, Bagnell, *A Reduction of Imitation Learning and
  Structured Prediction to No-Regret Online Learning* (AISTATS 2011).
- **DART**: Laskey, Lee, Fox, Dragan, Goldberg, *DART: Noise Injection for
  Robust Imitation Learning* (CoRL 2017).

## Fine-tuning

- **LoRA**: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*
  (2021). openpi puts rank-16 adapters on Gemma 2B's attention and
  feed-forward layers and rank-32 on the 300M action expert; the vision
  encoder and state/action projections train fully.
