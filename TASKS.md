# TASKS — Audit D (Talos / π practicum)

Settled: arm = SO-ARM 101. Every week due **Sunday PT** (Week 1 → Sun Sep 27). Week 5 → Sun Nov 8. Week 15 → Sun Jan 10 or Jan 17 (open). Tanzania Dec 22 – Jan 8.

## Pass 1 — repo (done 2026-09-24)
- [x] AGENTS.md set up; all tracked files read; upstream SO101 names checked
- [x] Found F1–F14

## Pass 2 — Notion + full practicum (done 2026-09-25)
- [x] Notion connected
- [x] Hub, Overview, Hand-off Spec & Roadmap, Readings, CS 326 map, π₀ note template
- [x] Week 01 page + Assignment + Study Pack (the brief's two Week 1 links = week page + its Assignment child, so no duplicate page)
- [x] Weeks 02–15 pages (all one-liners except W6, W7 which have reading deliverables)
- [x] Build parent page ("Tasks: Todoist only"), Iolaus search
- [x] Theory homework and scaffold correctness review
- [x] Roadmap feasibility against SO-101 hardware
- [x] Accountability loop
- [x] Found N1–N16 + top 5 (see chat)

## Pass 3 — fixes (2026-09-25)
- [x] Notion dates → all Sundays (W2–5, W6–7, W10–15, hub, roadmap table + target line, Assignment)
- [x] W14 merged into W13 (both due Dec 20); W15 due Jan 10, laptop-only
- [x] Job-search items removed from W14/W15 + roadmap (→ Athena)
- [x] Dead charter path removed from the roadmap
- [x] Arm build window added to W10 + roadmap
- [x] Study Pack Scaffold 2 (spatial vs hybrid J; E(φ) claim) and Scaffold 3 (MuJoCo −z camera, fovy intrinsics)
- [x] Assignment Q2 clarified; Eng 2 now names references + tolerance; stretch Jacobian check
- [x] Readings: travel-window rule for a 4; W6–7 / W15 due dates
- [x] Repo READMEs dates; Week 1 README pass criteria; mujoco_camera_note convention
- [x] N5: separate sim/hardware rubric tracks added to the Roadmap rubric (2026-09-25)
- [ ] N3 Weeks database for Grok Bot (not done; suggested)

## Week 01 — Kinematics & Frames (closed 2026-09-27)
- [x] Rebase onto PR #2 merge; conflicts resolved; fk_check.py restored
- [x] Eng 2 FK three ways — verified in scratch only (PoE vs pin ~1e-13 mm, MuJoCo vs pin ~0.002 mm); not in fk_check.py
- [x] Eng 4 gripper_cam in local so101_new_calib_camera.xml (pos 0 0 0.027); pytest 14 passed
- [x] Theory — live concept review instead of written answers (user's call); status note on the Notion Week 01 page
- [x] Eng 3 Jacobian — pin LOCAL_WORLD_ALIGNED vs FD of PoE, max err ~4e-10 (scratch only)
- [x] Assignment page filled as reference notes (labelled Claude-drafted): Q1–Q3, evidence, extra notes, standup
- Not done by choice: fk_check.py still the skeleton (checks live in scratch, results in Notion)

## Open / unconfirmed
- [ ] Todoist: are practicum dues in Todoist? (no Todoist access)
- [ ] Iolaus escalation mechanism (Ops page only mentions "Iolaus/Metis stack notes")
- [ ] STS3215 control modes and current-sense resolution (N5): check against the Feetech datasheet
- [ ] Is the SO-101 already assembled? Is a wrist camera on hand?
- [x] fk_check.py actually runs (needs `pin` + SO-ARM100 clone) — exit 0 with the camera URDF (2026-09-27)
- [x] URDF vs MJCF gripper-frame orientation (F10) — R_pin⊤·R_mj = Ry(−90°), constant; URDF z / MJCF x out of the jaws (2026-09-27)
- [ ] User decisions: Weeks 14–15 vs Tanzania; job-search items in W14–15; charter file

## Eye-in-hand camera in sim (started 2026-09-27; prep for W11 visual servoing)
- [x] `so101.scene_spec()` so scenes can be edited before compiling
- [x] `sim/camera.py`: gripper_cam intrinsics (fovy), OpenCV-convention pose, project / back-project, RGB/depth/segmentation renders, mocap target
- [x] Tests: projected target centre vs segmentation centroid; depth back-projection of floor pixels lands on z = 0
- [x] CI can render headless (osmesa) or tests skip cleanly — workflow edited; unverified until first push
- [x] Concept check with user: MJ→CV flip, fovy→K, depth / monocular ray (2026-09-27)

## π₀ / openpi compute (started 2026-09-27)
- [x] Great Lakes ruled out (U-M account/VPN no longer works; ARC terms are academic-only)
- [x] Plan: Modal Starter ($30/mo free) for setup + example inference; RunPod A40 48 GB for LoRA fine-tune and the policy server
- [x] Modal account created; `modal` CLI in .venv
- [x] `modal setup` — workspace mcinnisdw (2026-09-27)
- [x] Modal: pi05_libero served on an L4 and queried from the Mac (2026-09-27, `cloud/openpi_modal.py`, `cloud/query_policy.py`)
  - In: scene + wrist image 224×224×3 uint8, state (8,), prompt. Out: actions (10, 7) — 10-step chunk, 7 dims.
  - Cold start: checkpoint download 166 s (now cached in Volume `openpi-cache`), load 47 s, first call 40 s (JIT).
  - Warm: server infer ~200–240 ms; Mac round trip median 439 ms, p90 554 ms (~236 ms network + ~300 KB images per call).
  - Model internals: 3 camera slots (base, left wrist, right wrist), state/actions padded to 32, π₀ trains on delta actions.
- [ ] Decide action spec for SO-101 data: gripper units (LeRobot 0–100 vs radians), joint order, cameras (wrist + fixed scene)
- [ ] Rehearse LoRA fine-tune on a public SO-101 LeRobot dataset (RunPod)
- [ ] Teleop data collection (needs the arm)

## Voice-driven π₀.₅ pick demo in sim (started 2026-09-27)
Goal: say "pick up the red cube" → Whisper → prompt → fine-tuned π₀.₅ drives the simulated SO-101.
- [x] Hardware list: fixed USB scene camera added; leader arm now required (docs/setup.md, Cowork brief)
- [x] Scene `sim/tabletop.py`: 3 coloured 2.5 cm cubes, `scene_cam`, randomised resets
- [x] Grasp physics: fixed jaw's convex hull + soft default contacts made the jaws squeeze through cubes; fixed with stiffer cube solref, elliptic cones + noslip, and a gentle close target (GRIPPER_GRASP = 0.1)
- [x] DLS IK `sim/ik.py`; scripted expert `sim/expert.py` (privileged cube pose → IK waypoints → min-jerk): 29/30 random layouts
- [x] Recorder `sim/record.py`: 300 episodes (312 tries), 56 steps @ 10 Hz, 224² scene + wrist images, absolute joint targets; uploaded to Volume `talos-data`
- [x] Tests `tests/test_tabletop.py` (26 passing total)
- [x] Convert to LeRobot on Modal (`cloud/train_modal.py::convert`): 300 episodes, 16,800 frames
- [x] Norm stats (arm actions are deltas: std 0.09–0.33 rad; gripper absolute)
- [x] Smoke test: 60 steps, loss 0.112 → 0.086; 4.2 s/step on L40S at batch 32 (GPU-bound; 8 workers didn't help)
- [ ] Fine-tune v1: 3000 steps, detached on Modal (~3.5 h, ~$7 of the free $30); checkpoints at 1000/2000/2999
- [x] Eval plumbing checked against the smoke checkpoint: sim ↔ Modal ↔ policy works, ~370 ms per chunk, 0/2 as expected
- [ ] Closed-loop eval of v1 — success rate by colour, wrong-cube rate (30 held-out layouts, seeds 1000+)
  - step 1000: 4/30 (13%) — red 2/9, blue 0/15, green 2/6, wrong cube 0
  - step 2000: 18/30 (60%) — red 5/9, blue 9/15, green 4/6, wrong cube 1
  - (steps 1000 and 2000 were deleted after eval: keep_period=None kept only the latest; now keep_period=1000)
  - execute sweep (step 2999, same 30 layouts): --execute 3 → 7/30 (23%), --execute 5 → 17/30 (57%)
  - step 3000 (2999): 15/30 (50%) — red 5/9, blue 7/15, green 3/6, wrong cube 0. Same as step 2000 within noise (±18 points at n=30)
- [x] Voice: `sim/voice.py` (faster-whisper base.en, local) + `sim/voice_demo.py` (viewer + mic); Whisper checked offline
- [x] Mic + Whisper checked live: "Pick up the red cube." -> "pick up the red cube" (2026-09-27)
- [ ] Later: noise injection in expert demos (recovery data) if eval shows compounding errors; domain randomisation before sim→real

## Ideas from concept review (2026-09-27)
- [ ] Recovery data if eval shows drift: DART (noise on executed expert actions, clean expert labels) or DAgger (expert relabels policy-visited states)
- [ ] Object diversity: vary cube sizes/shapes in sim so the gripper command isn't tied to one width
- [ ] Grip-force signal in state: gripper actuator force in sim; on hardware STS3215 load/current (unverified — check Feetech register map), or command−position gap at stall
- [ ] Language probe: eval with prompts outside the training templates ("the cube on the left")

## v2 robust pick run (decided 2026-09-28: all of 1–6; left/right in the robot's frame, +y = left)
- [~] 1. DART recovery data: noise on executed arm targets, clean labels; expert re-plans each phase from the object's current pose (sim/expert2.py written; success rate too low)
- [ ] 2. 1000 episodes; wider start poses and placements
- [x] 3. Language: 16 train + 4 held-out phrasings; colour / colour+shape / spatial prompts (robot frame) in sim/pickworld.py
- [~] 4. Objects: cubes, rectangular blocks, cylinders; 2.0–3.6 cm grasp width; 5 colours; grip target from object width (world done; expert only 63–73% — see handoff)
- [x] 5. Visuals: wood-coloured table, per-episode light and scene-camera jitter (sim/pickworld.py; scene cam raised to (0.46, 0, 0.50): 2/600 objects start hidden)
- [ ] 6. Eval: 100 episodes, broken down by prompt type / shape / size / failure type (miss, failed grasp, drop, wrong object)
- [ ] Record, convert, norm stats, train (keep every 1000 steps), eval v1 vs v2 on the same v2 eval set

## Latency-robust control (started 2026-10-08) — docs/latency_robust_control.md
Portfolio project for W8–14: remote π₀.₅ brain, local 100 Hz executor + reflex layer; headline plot = success vs latency per mode.
- [x] `sim/chunk_executor.py`: LatencyModel, SimulatedLink (pipelining, drops, timeout), ChunkExecutor (naive / aligned / blend / ensemble, rate limit, stale hold), request_period, smoothness
- [x] `sim/eval_policy.py`: async modes + `expert` oracle policy; sync unchanged
- [x] `tests/test_chunk_executor.py` (14 tests)
- [x] E1 with the oracle, n=10: one-in-flight starves at 800 ms (3.6 s stale); pipelined + adaptive → 0.28 s. Blend keeps max command step ≤ 0.08 rad vs 0.73 aligned
- [ ] E1 with v1 policy at 0 / 200 / 439 / 800 ms, all modes, n=30 then 100 (needs `serve`)
- [ ] E2 drop rate 0 / 10 / 30 %; E3 blend length / ensemble m sweep
- [ ] Longer action horizon (openpi `action_horizon` > 10) so latency budget holds past ~0.5 s at ≤ 5 req/s
- [ ] W8: grasp monitor (sim actuator force / command−angle gap / momentum residual) → retry / re-query; E4 disturbances
- [ ] W9: telemetry sentinel (latency, drops, stale, command steps) → safe stop
- [ ] W10+: executor on the real follower via LeRobot at 100 Hz; E5

## HANDOFF (2026-09-28) — start here in a new session
State:
- PR #4 (openpi-modal) and PR #5 (sim-pick-place) are open, stacked: merge #4 then #5.
- v1 π₀.₅ LoRA policy: Modal Volume `talos-data`, checkpoints/pi05_so101_sim_lora/v1/2999 (steps 1000/2000 were deleted by keep_period=None; now keep_period=1000). ~50–60% success on 30 held-out layouts, near-perfect colour following, no spatial-language understanding.
- Serve + demo: `modal run cloud/train_modal.py::serve --exp-name v1 --minutes 20`, then `.venv/bin/mjpython -m sim.voice_demo <wss url> [--raw]`. Ctrl-C the serve to stop it; `modal app list` / `modal app stop -y <id>` if a remote app lingers.
- Branch `v2-robust-pick` holds the unfinished v2 work (this handoff, sim/pickworld.py, sim/expert2.py, docs/papers.md).

Problem being worked: the v2 expert (sim/expert2.py) lifts the target only 63–73% of the time over 60 episodes (v1 expert: 97%); target ≥ 85–90%.
- Already fixed: 40% "no feasible grasp", caused by the palm hitting tall objects; now grasps near the top (MAX_TOP_ABOVE_SITE = 0.013).
- By shape (noise 0): cube 18/24, cylinder 11/19, block 8/17, so blocks are worst. Suspects: (a) `_grasp` picks the least-wrist-roll direction, which may close across a block's LONG side (half-width up to ~1.9× narrow); prefer the narrowest feasible width. (b) Large objects near the 3.6 cm limit: check OPEN_MARGIN / 1.6 rad cap gives enough jaw clearance on approach. (c) Grasping near the top of tall objects may slip (only ~13 mm of contact). (d) Cylinders: 8 closing directions all the same width; check the contact sweep and fixed-jaw clearance for round faces.
- Diagnostic ready: `.venv/bin/python scripts/expert2_failures.py` classifies each failure as never_touched / touched_not_lifted / dropped / other_moved and prints target shape, size (mm), final gripper angle and max rise.

Next steps, in order:
1. Run the failure classifier; fix expert2 until ≥ 85–90% at noise 0 and with DART noise (σ ~ U(0, 0.04) rad). Measure per shape and size.
2. Add the v2 path to sim/record.py (`--v2`: PickWorld + PickExpert; record the CLEAN label as the action and execute label + noise; extra keys category/target/target_half/noise). The earlier edit attempt did NOT land.
3. v2 eval in sim/eval_policy.py: PickWorld resets, 100 episodes, about 25% held-out phrasings, breakdown by prompt category / shape / size bin, and failure type (miss / failed grasp / drop / wrong object). Evaluate v1 and v2 on the same set.
4. Record 1000 v2 episodes (~1 h local, ~2 GB; data/ is gitignored), `modal volume put talos-data data/sim_pick_v2 raw/sim_pick_v2`, convert (the `convert` raw path is a parameter; so101_policy.REPO_ID must change for v2, e.g. talos/so101_sim_pick_v2), norm_stats, train 3000–4000 steps detached (~$8–10; about $11 of the $30/month Modal credit used so far).
5. Try temporal ensembling of overlapping chunks at eval (docs/papers.md, ACT / real-time chunking).

Gotchas learned:
- Modal: keep entry scripts self-contained (importing local packages stalled the upload); `modal run` doesn't print a function's return value; killing the local `modal run` may leave the remote app running.
- openpi: keeps only the latest checkpoint unless keep_period is set; the websocket server blocks during the ~40 s first-call compile (client pings disabled; demo warms up first).
- MuJoCo grasping: soft default contacts let jaws squeeze through light objects (fixed with stiffer solref, elliptic cones + noslip); the fixed jaw's convex hull bulges ~7 mm into the jaw gap; a position-servo gripper's squeeze ∝ (command − actual angle); `mj_kinematics` doesn't update cameras (use `mj_forward`).
- Priorities (user): build the project first, papers second, theory inline via short quizzes; homework is flexible.
