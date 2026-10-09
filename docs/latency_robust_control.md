# Latency-robust VLA control: remote brain, local reflexes

**One-line pitch:** a π₀.₅ policy running on a remote GPU decides *what* to do;
a fast controller on the robot side decides *how* to move, so the SO-101 stays
smooth and safe through 0.2–0.8 s of network delay, dropped replies and failed
grasps.

Decided 2026-10-08. This is the portfolio project for Weeks 8–14: it ties the
learning stack (π₀.₅ on Modal) to the controls weeks (momentum observer,
telemetry sentinel, hardware bring-up) with one measurable claim.

## Problem

The current loop (`sim/eval_policy.py --mode sync`) freezes the simulator while
the policy answers. Hardware can't do that. Measured Mac → Modal L4 round trip
is median 439 ms, p90 554 ms (TASKS.md, 2026-09-27): four to five policy steps
of motion. A reply computed from an observation at `t_obs` lands at
`t_obs + d`, when the arm is already somewhere else, so:

- **naive** execution (replay the chunk from its first action) re-does motion
  that already happened: lag, backtracking, oscillation;
- **switching** to the time-aligned part of the new chunk jumps wherever the
  old and new chunks disagree. π₀ samples a fresh trajectory from a flow model
  every call, so they always disagree a little. We already saw this hurt in
  sync mode: replanning every 3 steps scored 23% vs 57% every 5 (docs/papers.md);
- **stalls**: a slow or lost reply leaves the arm with nothing to do.

## Architecture

```
 remote GPU (Modal / RunPod)                 robot side (laptop, later Pi)
 ┌─────────────────────────┐   obs @ ~2 Hz   ┌──────────────────────────────────┐
 │ π₀.₅ LoRA policy server │ <────────────── │ request scheduler                │
 │ chunk: 10 × 6 @ 10 Hz   │ ──────────────> │ ChunkExecutor  (100 Hz)          │
 └─────────────────────────┘  + t_obs stamp  │  time-align · blend · rate-limit │
                                             │  stale hold                      │
                                             ├──────────────────────────────────┤
                                             │ reflex layer (Weeks 8–9)         │
                                             │  grasp monitor (servo load /     │
                                             │  momentum residual) → retry,     │
                                             │  re-query, safe stop             │
                                             └──────────────┬───────────────────┘
                                                            │ joint targets
                                                       STS3215 servos
```

Every request is stamped with the observation time; every reply is placed on
that timeline, not on the arrival time. That one decision removes the lag; the
blending and ensembling remove the jumps.

## What's built (this branch)

`sim/chunk_executor.py`

- `LatencyModel`: lognormal delay through (median, p90), optional drop rate.
  Defaults are the measured Modal numbers.
- `SimulatedLink`: wraps any policy; replies arrive after a sampled *sim-time*
  delay; lost replies time out (1.5 s); optional pipelining
  (`max_in_flight`), out-of-order replies discarded.
- `request_period()`: the latency budget (below) as a scheduler.
- `ChunkExecutor`: modes `naive`, `aligned`, `blend` (crossfade, default
  0.2 s, including from rest to the first chunk), `ensemble` (ACT temporal
  ensembling); linear interpolation between 10 Hz knots at the control rate;
  optional per-joint rate limit `vmax`; counts stale (holding) time.
- `smoothness()`: largest single-tick command step and RMS jerk of measured
  joints.

`sim/eval_policy.py`

- `--mode {sync,naive,aligned,blend,ensemble}`, `--latency-ms`,
  `--latency-p90-ms`, `--drop-prob`, `--control-hz`, `--blend-s`, `--vmax`,
  `--max-in-flight`, `--adaptive`.
  `sync` is unchanged.
- `expert` in place of a URL runs the scripted expert as an oracle policy, so
  the executor can be tested with no GPU. The oracle is open-loop and perfect:
  it isolates execution effects (smoothness, stalls) but can't show closed-loop
  failures, which need the real policy.

`tests/test_chunk_executor.py`: exact checks against a known reference
trajectory: zero-latency tracking, naive lag vs aligned, blend removing
switch jumps, latency budget (one in flight starves, pipelining doesn't),
out-of-order replies, stale hold, rate limit, latency distribution.

## First results: oracle policy, sim (2026-10-08)

Scripted expert as the policy, 10 episodes per cell, seeds 1000+, 10-step
chunks at 10 Hz, 100 Hz control, request every 0.5 s. Medians per episode.
Success is near 100% everywhere because the oracle is open-loop; read the
other columns. "stale" = time holding because every chunk had run out.
"jump" = largest single-tick command change (rad).

| latency (median) | naive stale / jump / jerk | aligned | blend |
|---|---|---|---|
| 0 ms | 0.00 / 0.025 / 983 | 0.00 / 0.014 / 446 | 0.00 / 0.014 / 440 |
| 200 ms | 0.00 / 0.025 / 718 | 0.00 / 0.021 / 862 | 0.00 / 0.014 / 472 |
| 439 ms | 0.00 / 0.026 / 998 | 0.17 / 0.124 / 1588 | 0.17 / 0.029 / 1174 |
| 800 ms | 0.03 / 0.027 / 1038 (10/10) | 3.59 / 0.732 / 2515 (8/10) | 3.74 / 0.055 / 1767 (9/10) |

Ensemble matched aligned exactly: the oracle's overlapping chunks agree, so
averaging changes nothing. It needs the real (stochastic) policy to matter.

**Finding: the latency budget.** With one request in flight, a chunk that
covers H·dt = 1 s and arrives d late leaves 1 − d seconds of plan, and the next
reply is another d away. At 800 ms aligned/blend spent ~3.6 s per episode
frozen. Naive hides this by replaying stale motion, which looks fine with an
open-loop oracle and will not with a closed-loop policy. Fix
(`--max-in-flight 8 --adaptive`): pipeline requests and shorten the request
period so period + d + margin ≤ H·dt, which needs ⌈d / period⌉ requests in
flight:

| pipelined + adaptive | stale | jump | jerk | requests / ep |
|---|---|---|---|---|
| blend, 439 ms | 0.01 s | 0.028 | 1155 | 14 |
| blend, 800 ms | 0.28 s (from 3.74) | 0.082 | 1910 | 47 (10/10) |
| aligned, 439 ms | 0.02 s | 0.157 | 1977 | 14 |

At 800 ms that's ~8 requests/s; π₀.₅ on one L4 serves ~4–5/s, so beyond
~500 ms the real fix is a longer horizon (more actions per chunk), not more
requests. That's a concrete design rule for the write-up: **d + T_request <
H·dt − margin, and request rate ≤ server throughput.**

Reproduce: `python -m sim.eval_policy expert --episodes 10 --mode blend
--latency-ms 800 --latency-p90-ms 1010 [--max-in-flight 8 --adaptive]`.

## Experiments

All on the same held-out layouts (seeds 1000+), v1 then v2 checkpoints.

| # | Sweep | Modes | Metric |
|---|---|---|---|
| E1 | latency median 0 / 200 / 439 / 800 ms (p90 scaled ×1.26) | naive, aligned, blend, ensemble, plus sync as the no-latency ceiling | success, rms jerk, max command step, stale time |
| E2 | drop rate 0 / 10 / 30 % at 439 ms | blend, ensemble | success, stale time, time to completion |
| E3 | blend length 0.05–0.5 s; ensemble m 0.01–0.5 | blend, ensemble | jerk vs success trade-off |
| E4 | disturbances: cube nudged mid-reach, cube pulled from the closed gripper | blend ± reflex layer | recovery rate, time to recover |
| E5 | hardware replay of E1 at 0 / 439 ms and E4 (Week 10+) | best two modes | same metrics, servo load traces |

**The headline plot:** success rate vs median latency, one line per mode. The
claim to earn: blend/ensemble stay within a few points of sync out to ~0.5 s
while naive collapses. Second plot: jerk vs latency.

Report n and the binomial interval; at n = 30 a difference under ~18 points is
noise (TASKS.md). Use n = 100 for the final numbers.

## Recovery layer (next, Weeks 8–9)

1. **Grasp monitor.** Sim: gripper actuator force and (command − angle) gap
   at stall. Hardware: STS3215 present load / current registers (still
   unverified, TASKS.md "Open"), or the Week 8 momentum-observer residual.
   States: open, closing, holding, empty-closed, slipped.
2. **Reactions.** empty-closed after a close → open, back off, re-query the
   policy with the same prompt; slipped while lifting → stop, re-query;
   stale > 1 s → hold, then slow retreat to a safe pose.
3. **Telemetry sentinel (Week 9).** Per-request latency, drops, stale time,
   command steps, servo temperature/load; trip to safe stop on thresholds.

## Milestones

| Week | Deliverable |
|---|---|
| now–Oct 22 | E1 with the v1 policy (oracle done, above); E2; longer-horizon chunks |
| Oct 23–Nov 8 (travel) | read ACT §temporal ensembling, real-time chunking; write up E1 |
| W8 (Nov 15) | grasp monitor in sim from actuator force / momentum residual; E4 in sim |
| W9 (Nov 22) | telemetry sentinel, safe-stop policy |
| W10 (Nov 29) | executor on the real follower via LeRobot at 100 Hz; E5 at 0 ms |
| W11–13 | E5 with real latency and disturbances; contact task |
| W14 (Dec 20) | portfolio: plots, 2-minute video (side-by-side naive vs blend at 450 ms), write-up |

## Out of scope (decided)

- Running a VLA on a Raspberry Pi 4 (far too little compute for control rates).
- One-shot sim-to-real.
- Retraining the policy for latency (real-time chunking's inpainting). Note it
  as the natural next step and as related work.

## Related work

- ACT, temporal ensembling: Zhao, Kumar, Levine, Finn, RSS 2023.
- Real-Time Execution of Action Chunking Flow Policies: Black, Galliker,
  Levine (Physical Intelligence), 2025.
- DART / DAgger for recovery data: docs/papers.md.

Titles from memory; check before citing.
