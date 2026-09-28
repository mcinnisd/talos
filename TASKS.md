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

## After π₀.₅ is done: comparisons and cheaper inference (user, 2026-09-28)
Training cost can go up; inference cost should come down (local or cheap remote use).
- [ ] Compare FLUX 3 Action (Black Forest Labs, open weights, FLUX Kommunity License v1.0) against π₀.₅ on the v2 sim eval. It has an SO-101 checkpoint (`black-forest-labs/flux-3-action-so101`, ~200 teleop episodes) and a LeRobot policy class. It's a "world action model": a 7B diffusion transformer that predicts future video latents with the actions, plus a frozen Qwen3-VL-4B text encoder, so it is heavier to serve than π₀.₅ (~3B), not lighter. Check the license terms before any non-personal use
- [ ] Cheaper inference options to measure: a small VLA (e.g. SmolVLA, ~0.45B, built around SO-100/101 data); distill π₀.₅ into a small student with sim rollouts; ACT / Diffusion Policy trained straight from sim expert data (small, but no language unless added); quantisation; a local GPU
- [ ] Raspberry Pi 4 (4 GB): not realistic for a VLA. π₀.₅'s weights alone are ~6 GB in bf16, and CPU inference would take far too long. Realistic role: arm controller + camera streamer, with the policy on a GPU machine or cloud. For on-robot inference, look at a Jetson Orin-class board with a small policy

## Later: only once the real-arm demo works well (user, 2026-09-28)
Order: diverse sim fine-tune → try it on the real arm with no real data → fix whatever reality needs → then these.
- [ ] Spoken feedback: say the parsed command back ("going to pick up the blue cube") with macOS `say` or a local speech engine
- [ ] "There's no blue cube": π₀.₅ only outputs actions and will grab something anyway, so check the scene image with a vision-language model before sending the command. Eval probe: episodes where the requested colour is absent
- [ ] Expressive gestures (Disney-style): keyframed wave / nod / shrug with anticipation, easing and overshoot; then language-conditioned demos ("wave at me") co-trained with pick data; handshake last (hand tracking, gentle force limits, safety)

## v2 robust pick run (decided 2026-09-28: all of 1–6; left/right in the robot's frame, +y = left)
- [x] 1. DART recovery data: noise on executed arm targets, clean labels; expert re-plans each phase from the object's current pose; noise fades out over the descent (2026-09-28)
- [x] 2. 1000 episodes; wider start poses and placements (2026-09-28: data/sim_pick_v2, 1000 kept of 1081 tries, 1.4 GB; colour 350 / colour+shape 362 / spatial 288; cube 339 / block 359 / cylinder 302; 603 distinct prompts; σ mean 0.019)
- [x] 3. Language: 16 train + 4 held-out phrasings; colour / colour+shape / spatial prompts (robot frame) in sim/pickworld.py
- [x] 4. Objects: cubes, rectangular blocks, cylinders; 2.0–3.6 cm grasp width; 5 colours; grip target from object width (2026-09-28)
  - Expert v2 on 200 fresh layouts (seed 11): 96% at noise 0, 94% with DART σ ~ U(0, 0.04); cube 62/63, block 68/70, cylinder 59–61/67; every width bin ≥ 93%
  - Fixes: (a) fixed-jaw collision split into finger + housing hulls (the single hull put a 22° wedge in the jaw gap); (b) close SQUEEZE past the pinch angle (object flush against the fixed finger), not past first contact; (c) narrowest side first; (d) straight-down approach from the highest reachable point (the 8 cm pregrasp was unreachable in 49/60 layouts: wrist_flex limit) with IK per step for descend and lift; (e) pinch 12 mm below the object's top, tips ≥ 10 mm site height; (f) DART noise fades out over the descent (84% → 94% with noise)
- [x] 5. Visuals: wood-coloured table, per-episode light and scene-camera jitter (sim/pickworld.py; scene cam raised to (0.46, 0, 0.50): 2/600 objects start hidden)
  - Table texture changed from speckled grain to a two-tone wood checker (2026-09-28): the speckle made frames ~4× larger (5.2 → 1.5 MB per episode)
- [~] 6. Eval: 100 episodes, broken down by prompt type / shape / size / failure type (miss, failed grasp, drop, wrong object)
  - `sim/eval_policy.py --v2` written and checked with a scripted-expert stand-in for the server (success / miss / wrong_object scored right); every 4th episode uses a held-out phrasing; `--out` saves JSON; `--ensemble K` = ACT temporal ensembling. Not yet run against a real policy
- [ ] Record, convert, norm stats, train (keep every 1000 steps), eval v1 vs v2 on the same v2 eval set
  - Converted on Modal: lerobot/talos/so101_sim_pick_v2, 1000 episodes, 56,000 frames, 603 tasks (~70 min on 8 CPUs). Norm stats: arm action deltas std 0.11–0.32 rad, gripper −0.10…0.82 (absolute), wrist-roll state ±1.5 rad
  - Training v2 launched 2026-09-28 11:30 PDT: `train --exp-name v2 --dataset v2 --steps 4000`, ~3.9 s/step on L40S → done ~15:50; checkpoints 1000/2000/3000/3999 kept. Loss 0.096 (step 0) → 0.062 (step 100)
  - Upper bound: the privileged scripted expert through the same eval code: 98/100 (1 no feasible grasp, 1 drop)
  - v1 (step 2999) on the v2 set (100 layouts, seed 1000, --execute 5): 8/100. colour 4/35, colour+shape 4/37, spatial 0/28; held-out phrasings 0/25; failures: miss 62, failed_grasp 29, wrong_object 1 (data/eval/v1_on_v2_seed1000.json)

## HANDOFF (2026-09-28, session 2) — start here in a new session
State:
- PRs #4–#6 are merged. This session's work is on branch `v2-expert-fix`.
- v1 π₀.₅ LoRA policy: Modal Volume `talos-data`, checkpoints/pi05_so101_sim_lora/v1/2999. ~50–60% on 30 held-out v1 layouts, near-perfect colour following, no spatial-language understanding.
- v2 expert fixed: 96% at noise 0, 94% with DART noise on 200 fresh layouts (details under item 4 above).
- v2 data: `data/sim_pick_v2`, 1000 episodes from `python -m sim.record --v2 --episodes 1000 --workers 4 --seed 0` (~1.5 GB, ~35 min on 4 workers).
- Serve + demo: `modal run cloud/train_modal.py::serve --exp-name v1 --minutes 20`, then `.venv/bin/mjpython -m sim.voice_demo <wss url> [--raw]`. v2 checkpoints need `--dataset v2` on serve (it picks the norm stats; serve refuses a mismatch).

Next steps, in order:
1. [done 2026-09-28; training running, see item above] Upload + convert + norm stats + train on Modal:
   `modal volume put talos-data data/sim_pick_v2 raw/sim_pick_v2`
   `modal run --detach cloud/train_modal.py::convert --raw raw/sim_pick_v2 --dataset v2`
   `modal run --detach cloud/train_modal.py::norm_stats --exp-name v2 --dataset v2`
   `modal run --detach cloud/train_modal.py::train --exp-name v2 --dataset v2 --steps 4000` (~4.7 h on L40S, ~$9.5)
2. Eval v1 and v2 on the same v2 set (100 layouts, seed 1000; every 4th with a held-out phrasing):
   `.venv/bin/python -m sim.eval_policy <wss url> --v2 --episodes 100 --out data/eval/<name>.json`
   Run it while nothing else is loading the Mac: with 4 recorders running it slowed to ~35 s/episode (~8 s when idle).
3. Temporal ensembling: same command with `--ensemble 0.01` (queries every step, so ~5× the serve time).

Gotchas learned:
- Modal: keep entry scripts self-contained (importing local packages stalled the upload); `modal run` doesn't print a function's return value; killing the local `modal run` may leave the remote app running (`modal app list`, `modal app stop -y <id>`). Spend so far: `modal billing report --for "this month" --json`.
- openpi: keeps only the latest checkpoint unless keep_period is set; the websocket server blocks during the ~40 s first-call compile (client pings disabled; demo warms up first).
- MuJoCo grasping: soft default contacts let jaws squeeze through light objects (fixed with stiffer solref, elliptic cones + noslip); `mj_kinematics` doesn't update cameras (use `mj_forward`).
- The gripper servo (kp 998, forcerange ±3.35 N·m) saturates past ~3 mrad of error, so squeeze force is either ~0 (jaw at its command) or maximal. Closing further past the pinch doesn't add force; it keeps pushing when the object shifts (cylinders squeezed out at SQUEEZE 0.3).
- MuJoCo collides meshes as convex hulls. The gripper body's hull (fixed finger + servo housing) fills the jaw gap with a 22° wedge; v2 splits it into finger + housing (pickworld._split_fixed_jaw). v1 (tabletop.py) still uses the single hull.
- SO-101 wrist_flex limit (±1.66 rad): a gripper-vertical pose 8 cm above most grasps is unreachable, and DLS IK seeded at the grasp gets stuck at the limit. Trace vertical lines with warm-started IK instead.
- Priorities (user): build the project first, papers second, theory inline via short quizzes; homework is flexible.
