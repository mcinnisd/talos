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

## Grasp fix: warm-started fine-tune on grasp-focused data (decided 2026-09-28; user: stay under $30/month, so train after the Oct 1 credit reset)
Why: the step-2000 policy targets the right object but misses the grasp by ~1 cm, and the v2 data has no examples of correcting that. The DART noise fades out before the jaws close.
- [x] Expert: approach gap 5 → 10 mm (expert 94% → 96% with noise, same 200 layouts); near-grasp offsets (`PickExpert(offset=…)`: the executed descent ends up to 2 cm off, sideways and/or high; a "correct" phase moves it to the grasp pose while the label holds the grasp pose; then close). Expert with offset 0.02 + DART 0.04: 95% (0.012: 96%)
- [x] Record `data/sim_pick_v2g`: `python -m sim.record --v2 --episodes 1000 --workers 4 --seed 1 --noise 0.04 --offset 0.02 --out data/sim_pick_v2g` — 1000 kept of 1063 tries, 62 steps each, 1.5 GB (2026-09-28)
- [x] Upload, convert (`--dataset v2g`), norm stats — lerobot/talos/so101_sim_pick_v2g: 1000 episodes, 62,000 frames, 580 tasks; norm stats close to v2's (2026-09-28)
- [ ] After Oct 1: `modal run --detach cloud/train_modal.py::train --exp-name v2g --dataset v2g --steps 2000 --init-from v2/3999` (~$6), then serve with `--exp-name v2g --dataset v2g` and eval on the same 100 layouts (v2 step 3999: 70/100)

## v3 proposals (from the step-2000 diagnosis; needs a new recording + training run, so after the Oct 1 Modal credit reset or with the user's OK to spend)
- [ ] Scene camera with an oblique / side view so gripper-vs-object height is visible (π₀.₅ has a third, unused image slot); pick a placement the real USB camera can copy
- [ ] Softer lighting: fill/ambient light so the gripper's shadow doesn't hide the object in the wrist view; keep per-episode light jitter
- [ ] Narrower range of grasp heights (the wider approach gap is done, see Grasp fix above)
- [ ] Longer training / more data if the 4000-step eval is still improving over 2000

## After π₀.₅ is done: comparisons and cheaper inference (user, 2026-09-28)
Training cost can go up; inference cost should come down (local or cheap remote use).
- [ ] Compare FLUX 3 Action (Black Forest Labs, open weights, FLUX Kommunity License v1.0) against π₀.₅ on the v2 sim eval. It has an SO-101 checkpoint (`black-forest-labs/flux-3-action-so101`, ~200 teleop episodes) and a LeRobot policy class. It's a "world action model": a 7B diffusion transformer that predicts future video latents with the actions, plus a frozen Qwen3-VL-4B text encoder, so it is heavier to serve than π₀.₅ (~3B), not lighter. Check the license terms before any non-personal use
- [ ] Cheaper inference options to measure: a small VLA (e.g. SmolVLA, ~0.45B, built around SO-100/101 data); distill π₀.₅ into a small student with sim rollouts; ACT / Diffusion Policy trained straight from sim expert data (small, but no language unless added); quantisation; a local GPU
- [ ] Raspberry Pi 4 (4 GB): not realistic for a VLA. π₀.₅'s weights alone are ~6 GB in bf16, and CPU inference would take far too long. Realistic role: arm controller + camera streamer, with the policy on a GPU machine or cloud. For on-robot inference, look at a Jetson Orin-class board with a small policy

## Later: only once the real-arm demo works well (user, 2026-09-28)
Order: diverse sim fine-tune → try it on the real arm with no real data → fix whatever reality needs → then these.
- [x] Spoken feedback in the sim demo (2026-09-28, user asked for it early): `sim.voice_demo --v2` says "Picking up the red cylinder." and then the outcome ("Got the …", "I couldn't get a grip on the …", "Oops, I dropped the …") with macOS `say`
- [~] "There's no blue cube": the sim demo answers from the simulator's object list ("I don't see a blue one. I see …"), a sim-only shortcut. On the real arm this needs a vision-language model checking the camera before the command goes to π₀.₅. Eval probe still to do: episodes where the requested colour is absent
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
- [x] 6. Eval: 100 episodes, broken down by prompt type / shape / size / failure type (miss, failed grasp, drop, wrong object)
  - `sim/eval_policy.py --v2` written and checked with a scripted-expert stand-in for the server (success / miss / wrong_object scored right); every 4th episode uses a held-out phrasing; `--out` saves JSON; `--ensemble K` = ACT temporal ensembling. Not yet run against a real policy
- [x] Record, convert, norm stats, train (keep every 1000 steps), eval v1 vs v2 on the same v2 eval set (2026-09-28: v1 8/100, v2 70/100, expert 98/100)
  - Converted on Modal: lerobot/talos/so101_sim_pick_v2, 1000 episodes, 56,000 frames, 603 tasks (~70 min on 8 CPUs). Norm stats: arm action deltas std 0.11–0.32 rad, gripper −0.10…0.82 (absolute), wrist-roll state ±1.5 rad
  - Training v2 launched 2026-09-28 11:30 PDT: `train --exp-name v2 --dataset v2 --steps 4000`, ~3.9 s/step on L40S → done ~15:50; checkpoints 1000/2000/3000/3999 kept. Loss 0.096 (step 0) → 0.062 (step 100)
  - Upper bound: the privileged scripted expert through the same eval code: 98/100 (1 no feasible grasp, 1 drop)
  - v2 step 2000 on the same set: 17/100. colour 5/35, colour+shape 6/37, spatial 6/28 (v1: 0/28); held-out phrasings 6/25 (v1: 0/25); failures: failed_grasp 65, miss 10, drop 6, wrong_object 2 (data/eval/v2_2000_on_v2_seed1000.json)
    - Diagnosis (traces of eps 0, 1, 5 against the expert on the same layouts): it reaches the right object but positions ~1 cm off. Too close horizontally, so the fixed fingertip lands on the object's top and the descent stalls 13–15 mm high (eps 0, 5); or it stops descending early (ep 1: site 23 mm vs 10 mm) and pinches only the top few mm
    - Likely causes: the grasp point shifts with object width and height, which must be judged from pixels; the scene camera looks steeply down from 0.5 m (objects ~8–10 px, arm occludes them, height nearly invisible); one overhead light shadows the object in the wrist view
  - v2 step 3000: 57/100. colour 21/35, colour+shape 21/37, spatial 15/28; held-out phrasings 17/25 (trained phrasings 40/75); block 20/35, cube 15/30, cylinder 22/35; width 20–25 mm 13/28, 25–30 23/34, 30–36 21/38; failures: failed_grasp 24, miss 12, wrong_object 4, drop 3 (data/eval/v2_3000_on_v2_seed1000.json). More training fixed much of the step-2000 precision problem
  - v2 step 3999 (final): 70/100. colour 27/35, colour+shape 26/37, spatial 17/28; held-out phrasings 15/25 (trained 55/75); block 25/35, cube 21/30, cylinder 24/35; width 20–25 mm 16/28, 25–30 28/34, 30–36 26/38; failures: failed_grasp 20, wrong_object 4, drop 4, miss 2 (data/eval/v2_3999_on_v2_seed1000.json). Curve: 17 → 57 → 70 at steps 2000 / 3000 / 3999, still rising
  - Temporal ensembling (`--ensemble 0.01`) on the first 50 layouts: 36/50 vs 35/50 with `--execute 5`. Paired: 28 both, 7 only execute-5, 8 only ensemble, 7 neither, so no measurable gain at 5× the queries. 15 of 50 layouts flip between runs, so single evals carry ~±9 points at n = 100
  - Training was accidentally stopped at ~step 2300 (my `modal app stop` filter also matched the detached training app) and resumed from the step-2000 checkpoint with `--resume` at 14:05 (app ap-RUafMc49U4LfFgc7qKF6lK), ~4.2 s/step → done ~16:25. Loss 0.0066 at step 2000
  - v1 (step 2999) on the v2 set (100 layouts, seed 1000, --execute 5): 8/100. colour 4/35, colour+shape 4/37, spatial 0/28; held-out phrasings 0/25; failures: miss 62, failed_grasp 29, wrong_object 1 (data/eval/v1_on_v2_seed1000.json)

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
- [ ] Port `run_episode_async` to the v2 world (`PickWorld`) and a v2 policy: it still targets the v1 tabletop + `ExpertOracle` (found in merge, 2026-10-08)

## HANDOFF (2026-09-28, session 2, end of day) — start here in a new session
State:
- PR #7 (branch `v2-expert-fix`): v2 expert fix, v2 recorder/eval, dataset-aware Modal pipeline; follow-up commit adds the grasp-fix data path (near-grasp offsets, 10 mm gap, `--init-from` warm start).
- Results on the v2 eval set (100 layouts, seed 1000): scripted expert 98, v1 8, v2 step 2000 17, step 3000 57, **step 3999 70**. Checkpoints: Modal Volume `talos-data`, checkpoints/pi05_so101_sim_lora/v2/{1000,2000,3000,3999}.
- Grasp-fix data ready on Modal: `lerobot/talos/so101_sim_pick_v2g` (1000 episodes, with norm stats). Not trained yet: the user wants to stay under the $30/month Modal credit, and September is at ~$27.
- Serve + demo: `modal run cloud/train_modal.py::serve --exp-name v2 --dataset v2 --step 3999 --minutes 20`, then `.venv/bin/mjpython -m sim.voice_demo <wss url> [--raw]`.

Demo (v2 policy in the viewer, voice in, spoken replies). ~$0.80/h of L4 while the server runs:
- Terminal 1: `source .venv/bin/activate && modal run cloud/train_modal.py::serve --exp-name v2 --dataset v2 --step 3999 --minutes 45` → wait for `POLICY_URL wss://…` (~2 min)
- Terminal 2: `.venv/bin/mjpython -m sim.voice_demo <POLICY_URL> --v2`; first call compiles ~40 s. Enter = speak for 3 s, or type a command; r = new scene, u = retry the same scene, q = quit. Hands-free: add `--auto 10`. Options: `--canonical` (send "pick up the <colour> <shape>"), `--voice Samantha`, `--quiet`.
- Stop: Ctrl-C terminal 1; if the app lingers, `modal app stop -y <the ap-… ID printed in terminal 1>`.

Next steps, in order:
1. On/after Oct 1 (credit reset): `modal run --detach cloud/train_modal.py::train --exp-name v2g --dataset v2g --steps 2000 --init-from v2/3999` (~2.3 h, ~$6).
2. Eval it: serve `--exp-name v2g --dataset v2g`, then `.venv/bin/python -m sim.eval_policy <url> --v2 --episodes 100 --out data/eval/v2g_on_v2_seed1000.json`. Compare with v2 step 3999 (70/100) per failure type; failed_grasp (20) is the one the grasp data targets.
3. Stop each serve by the exact app ID in its own output ("View run at …/ap-…").
4. If grasping still limits: v3 proposals below (oblique scene camera, softer lighting). Then sim→real prep.

Gotchas learned:
- Modal: keep entry scripts self-contained (importing local packages stalled the upload); `modal run` doesn't print a function's return value; killing the local `modal run` may leave the remote app running (`modal app list`, `modal app stop -y <id>`). Spend so far: `modal billing report --for "this month" --json`.
- Stop Modal apps only by the exact ID printed in that run's own output. `modal app list` prints "(detached)" on a separate table row, so a grep filter on "ephemeral" also matched the training app and stopped it. Resume with `train ... --resume` (restores train_state from the last checkpoint).
- Converting 1000 episodes to LeRobot takes ~70 min on 8 CPUs (writes ~120k PNGs to the Volume); norm stats ~5 min.
- openpi: keeps only the latest checkpoint unless keep_period is set; the websocket server blocks during the ~40 s first-call compile (client pings disabled; demo warms up first).
- MuJoCo grasping: soft default contacts let jaws squeeze through light objects (fixed with stiffer solref, elliptic cones + noslip); `mj_kinematics` doesn't update cameras (use `mj_forward`).
- The gripper servo (kp 998, forcerange ±3.35 N·m) saturates past ~3 mrad of error, so squeeze force is either ~0 (jaw at its command) or maximal. Closing further past the pinch doesn't add force; it keeps pushing when the object shifts (cylinders squeezed out at SQUEEZE 0.3).
- MuJoCo collides meshes as convex hulls. The gripper body's hull (fixed finger + servo housing) fills the jaw gap with a 22° wedge; v2 splits it into finger + housing (pickworld._split_fixed_jaw). v1 (tabletop.py) still uses the single hull.
- SO-101 wrist_flex limit (±1.66 rad): a gripper-vertical pose 8 cm above most grasps is unreachable, and DLS IK seeded at the grasp gets stuck at the limit. Trace vertical lines with warm-started IK instead.
- Eval noise: π₀.₅ samples a fresh action chunk each call, and ~30% of layouts flip between identical runs. Treat differences under ~10 points at n = 100 as noise.
- Priorities (user): build the project first, papers second, theory inline via short quizzes; homework is flexible. Stay under $30/month on Modal unless the user OKs more.

## Hardware bring-up (started 2026-10-09) — docs/handoff_hardware.md
- [x] `robot/real_arm.py` adapter (sim radians ↔ LeRobot degrees / 0–100 gripper), rate limit, clamping, `MockFollower`
- [x] `tests/test_real_arm.py`: no-op `or True` assertion in the clamp test replaced with a real limits check; 5 pass (2026-10-09)
- [ ] Commit `robot/`, `tests/test_real_arm.py`, `docs/handoff_hardware.md` (still untracked)
- [x] User: assemble follower + leader; note motor voltage (7.4 V / 12 V) and controller board (2026-10-09: follower 12 V, leader 5 V supply, two 1a86 USB serial boards)
- [x] User: `lerobot-find-port` (unplugged, then plugged), `lerobot-setup-motors` (gripper first; follower, then leader), `lerobot-calibrate`, short teleop test; report ports + errors
- [x] User: wrist camera + fixed scene camera, `lerobot-find-cameras`
- [ ] Gripper map from real readings (jaw closed / open after calibration); currently a guess (sim 100° ≈ 100 %). Calibration side done (below); `robot/real_arm.py` map still to update
- [x] Runner: cameras + state → policy → `ChunkExecutor` (30 Hz on the Pi) → `RealArm.command`: `robot/run_policy.py` (2026-10-20, see the real-arm runner item below)
- [ ] Sim policy on the real arm with no real data; fix what breaks
- [ ] Teleop data collection; fine-tune on RunPod (A40)
- [ ] Fill `weeks/10_hardware_bringup/README.md` (due Sun Nov 29 PT) as steps complete
- [x] Pi "talos" (Pi 4, Debian 13, Python 3.13): `~/lerobot-venv` (lerobot 0.6.1, torch 2.11.0+cpu, rerun-sdk 0.38.1), `~/teleop.sh [--cams] [--mac]`, `~/cams.sh`, logs in `~/teleop-logs/` (2026-10-09)
- [x] Calibrated: follower `talos` (6× ST-3215-C018, 12 V), leader `minos` (C044/C001/C044/C046×3, 5 V); wrist cam Innomaker, scene cam generic UVC webcam, both 640×480 MJPG 30 fps; teleop loop holds 30 Hz with both cameras
- [x] Gripper calibration from real readings: follower jaw shut at raw 1975 → calibrated min 1940 (slight over-close for pinch force); leader closed min 1935
- [x] `~/talos` cloned on the Pi from a git bundle of main (untracked `robot/` not included; no GitHub key on the Pi yet)

## Sim + real comparison (planned 2026-10-09) — docs/sim_real_mixing.md
- [ ] v2g grasp-fix fine-tune: launched 2026-10-09 22:53 PT, app `ap-l9Pqfxds1ZX5PUAM8cMGWN`, `train --exp-name v2g --dataset v2g --steps 2000 --init-from v2/3999` (step 0 loss 0.0123 → 0.0049 at 1950). Checkpoints v2g/1000, v2g/1999
- [x] Eval v2g step 1999 on the v2 eval set (100 layouts, seed 1000), 2026-10-10: **83/100** (v2 step 3999: 70). failed_grasp 20 → 10, drop 4 → 2, wrong_object 4, miss 1; colour 31/35, colour+shape 31/37, spatial 21/28; held-out phrasings 21/25. Results: docs/results/v2g_1999_on_v2_seed1000.json. Warm-start base for real data = v2g/1999
- [ ] Buy blocks: 2.5 cm matte cubes in red/blue/green (+yellow/purple), a few bricks and cylinders
- [ ] Joint convention check (sim trajectory replayed on the real arm)
- [x] `scripts/calibrate_cameras.py` (board / capture on the Pi / solve on the Mac): ChArUco intrinsics for both cameras, wrist hand-eye on the `gripper` body, scene camera in the base frame + pickworld pos/lookat/fovy; tests/test_calibrate_cameras.py (synthetic board + FK hand-eye), 56 tests pass. Board: docs/calibration/charuco_5x7_35mm.png. Copied to the Pi's ~/talos/scripts (2026-10-10)
- [x] Calibration run1 (2026-10-10): 66 arm poses (45 with the board in the wrist view) + 45 scene-only views; `solve --fit-joint-offsets --square-mm 35`. Wrist intrinsics rms 0.95 px (fx 581), scene rms 0.30 px (fx 710, fovy 37°). **Joint offsets (real LeRobot deg + offset = sim): shoulder_lift −108.6, elbow_flex +89.1, wrist_flex −0.2** (follower was calibrated with its "middle" pose at the folded rest); wrist reprojection 4.5 px; board spread 56 mm → 7.1 mm with offsets. Wrist cam 26 mm / 7.6° from the sim's gripper_cam. Scene cam pos (0.243, 0.107, 0.721), lookat (0.241, 0.185, 0), fovy 37 (sim v2: (0.46, 0, 0.50) → (0.2, 0, 0), 55). Pan offset unobservable (assumed 0, shoulder_pan calibration mid is ~5° off). Results: docs/calibration/cameras_run1_2026-10-10.json; captures in calib_runs/ (untracked)
- [x] Joint offsets in `robot/real_arm.py` (`JOINT_OFFSETS_DEG`, sim = radians(LeRobot deg + offset)); new test: folded rest maps near the sim stops (2026-10-10)
- [x] Sim v3 cameras: `PickWorld("v3")` uses the calibrated scene camera (pos + full quat, fovy 37.1) and wrist camera (hand-eye pose, fovy 44.4), ±3 cm / ±3° scene jitter, objects spawn only inside the scene view; `sim.record --v2 --world v3`, `sim.eval_policy --v2 --world v3`. Real frames must be centre-cropped 640x480 → 480x480 → 224 to match. 57 tests pass
- [x] Place task (2026-10-10): `PickWorld("v3", "place")` adds a static bowl (base disc + 24 wall boxes; David's bowl: Ø 6.25 in, 2 in tall, 1.5 in deep; wall 8 mm assumed), moved per episode inside the scene view and reach; objects kept clear of it; place prompts (12 train + 4 held-out); `world.success()` = target resting in the bowl, others out. `PlaceExpert` (sim/expert2.py): grasp + lift, then carry/lower/release/retreat with a tilting gripper above the bowl (a vertical gripper can't reach >9 cm), DART on carry/lower. Expert 51/60 (85 %) on seeds [3, 0..59] with the real bowl, after: bowl ≥ 19 cm from the base (shoulder hit it), objects ≥ 6 cm from the rim (open jaws hit the wall), and redrawing layouts where the arm's start pose touches the bowl. v2/v3-lift reset keeps the original RNG order (v2 eval layouts verified identical). `sim.record --v2 --world v3 --task place` (~11 s episodes), `sim.eval_policy --task place` (150 steps, failure type missed_bowl). v3 spawn angle widened to (-0.6, 1.3) rad for the real camera's view. 59 tests pass
- [x] Blocks modelled (2026-10-11): cube, brick, lying cylinder, roof triangle × red/blue/green/yellow (expert 88/100). Real test layouts frozen (seed 7000, docs/test_set/). v3 looks: black arm, grey-brown table, light tint
- [ ] (old) Measured blocks (shape-stacker: each shape's width/length/thickness/hole, colours, ruler photo) and bowl (rim outer/inner Ø, base Ø, height, depth, weight) from the user → replace placeholders; optional bowl scan (Scaniverse/Polycam OBJ) for visuals
- [x] Sim review 2026-10-11 (start-pose/block contact redraw, 448→224 rendering, spatial prompts in record_real, cylinder dropped); 61 tests pass
- [x] Recorded 1000 v3 place episodes (final, 1000 from 1093 tries, sim_runs/v3_place, seed 0; Spotlight excluded via .metadata_never_index — it had throttled recording 25x). Uploaded to talos-data raw/sim_place_v3
- [ ] SIM pipeline running on Modal (2026-10-12 00:54 PDT, app ap-JyswBuFPxajGb7RZHepZMm): `pipeline --raw raw/sim_place_v3 --dataset v3sim --exp-name sim --steps 4000` = convert → norm_stats → train (from base). Then eval: serve --exp-name sim --dataset v3sim, `sim.eval_policy --v2 --world v3 --task place --episodes 100`
- [x] `sim/watch_place.py`: live viewer (expert or --policy), --video, --replay of recorded episodes → `modal volume put talos-data sim_runs/v3_place raw/sim_place_v3` → convert --dataset v3sim → norm_stats → train --exp-name sim --dataset v3sim --steps 4000 (from base)
- [x] Real-arm runner (Pi: cameras + state → Modal policy → RealArm), MockFollower dry run first (2026-10-20): `robot/run_policy.py` runs on the Pi: convert_real image pipeline, state in sim units, policy queries on a background thread, sync mode (= the sim eval: hold while thinking, play 5 of 10) or blend; 30 s limit counts played steps (300, as in the sim place eval) with a 2.5x wall cap; 30 deg chunk/command jump → freeze; space / Enter / q / Ctrl+C (torque stays on unless at rest); score keys; fold back to the start pose; per-trial mp4 + npz + results.jsonl. `robot/layout_overlay.py`: layout outlines on the live undistorted scene view (MJPEG, http://talos.local:8090), also shown by the runner between trials. tests/test_run_policy.py (13, incl. a websocket round trip). Pi dry run with real cameras + MockFollower + mock policy: loop 30.0 Hz, 0 overruns, video 10 fps, round trip 0.43 s
- [x] Pi venv: `msgpack` + `websockets` installed (David OK'd 2026-10-21)
- [x] First real-arm runs, REAL step 8000 (2026-10-21, David at the arm, informal): layouts 1-3, several tries; David saw a place after 3 tries, one first-try place, one wrong object placed. Sync mode, round trip ~535-625 ms, loop 30 Hz. The guard froze one bad first chunk (elbow 145 deg / lift +122 deg away from rest). Videos + logs: Pi ~/talos_runs, copied to the Mac ~/talos_runs. Not a scored test-set run
- [ ] Scored test-set runs of SIM / SIMREAL / REAL on all 20 layouts (after Nov 8)
- [x] Shoulder_lift servo replaced (2026-10-13): new STS3215 set to ID 2; both arms recalibrated (zero = mid-range now, not folded rest); backups *.pre-servo-swap. Gripper closed limits: follower 2000 (46 ticks past shut 2046), leader 2046 (shut = 0 %); backups *.pre-gripfix. Step cap 5 → 10 → 15 deg in ~/teleop.sh (backup teleop.sh.bak-step5) and record_real.py
- [x] ChArUco run2 (2026-10-13): 36 poses (24 wrist), solved with run1_scene intrinsics: offsets lift -0.3, elbow -7.5, wrist_flex -3.5; wrist reproj 3.9 px, spread 8.0 mm / 2.75 deg; scene cam pos (0.315, 0.059, 0.715) lookat (0.287, 0.088, 0) (≈ run1 rotated ~20° about base z = the pan zero shift; cam pos also ~5 cm off radially, unconfirmed). Results calib_runs/run2/cameras.json. Capture stopped by a wrist-cam USB drop
- [x] shoulder_pan offset -14.8 (2026-10-13): desk edge in the scene camera at real pan +14.8; David's by-eye check with the folded arm along the edge read +21.4 (7° apart; camera value used). Real pan + rotates toward -y (pan axis -z). Sim frame = desk frame (+x along the front edge). JOINT_OFFSETS_DEG = [-14.8, -0.3, -7.5, -3.5, 0] in robot/real_arm.py (Mac + Pi); tests updated, 63 pass, fk_check exit 0
- [x] docs/calibration/cameras_run2_2026-10-13.json: run2 + desk_frame block (scene cam rotated +14.8° about the pan axis (0.039, 0)): pos (0.2909, 0.1274, 0.7147), MuJoCo quat wxyz (-0.0037, 0.0243, -0.015, 0.9996), lookat (0.256, 0.149, 0); quat convention checked against run1's V3_SCENE_CAM_QUAT
- [ ] Sim v3 cameras (sim thread): V3_SCENE_CAM_* → run2 desk-frame values; wrist hand-eye from run2 (36 mm / 8.7° from the sim gripper_cam vs run1 26 mm); not applied
- [ ] Wrist camera USB drops (dmesg 21:17, 22:09, 22:11 on 2026-10-13): cable strain / plug
- [ ] v5 sim start pose from the recalibrated arm (after run2)
- [x] record_real.py (+ --root for dry runs) copied to the Pi's ~/talos/robot (2026-10-13)
- [x] record_real.py RECOVERY card: start recording ~2 cm off the target, record only the correction, no deliberate misses (2026-10-13; Mac + Pi). docs/experiment_plan.md line 41 still says "off approach or missed grasp, then fixed"
- [x] record_real.py dry run (2026-10-13, ~/datasets/dryrun, AV1): 2 episodes, 38.2 s / 21.1 s, follower lag 4 frames (133 ms), leader ≤4.7 deg/frame (cap never hit), images fine, 0 jump freezes logged
- [x] record_real.py: gripper uncapped (per-joint max_relative_target, arm 15), space clears a jump freeze + prints which joints are off, H.264 veryfast (AV1 took ~7x longer on the Pi 4; verified encode + decode). ~/teleop.sh: gripper uncapped too (backup teleop.sh.bak-step15)
- [x] Desk bounds in record_real.py cards (2026-10-13, Mac + Pi): front edge 6.5 cm right of the base, hutch clutter ~31 cm left (scene frame through calib run2 + David's photos); blocks left -2.5..26, bowl left 2.4..21.6; test_cards_stay_on_the_desk. Card frame = along the desk's front edge
- [x] Desk edge vs pan zero: it was the pan offset (base is square to the edge), see above
- [x] Frozen test set regenerated for the desk (David OK'd 2026-10-13): same seed 7000 stream, draws outside the desk limits or failing the sim's fit skipped (16), 20 layouts: 7 colour / 6 colour+shape / 7 spatial, 5 held-out phrasings, lighting 7/7/6. Old set kept as docs/test_set/real_test_layouts_v1_pre_desk.*
- [ ] Sim spawn region (sim thread): same limits proposed — blocks y ∈ [-0.025, 0.26] m, bowl y ∈ [0.024, 0.216] m (not applied)
- [x] Session real_lamp1 reviewed (2026-10-18): 10 eps (6 normal / 4 recovery), 13.4-18.7 s, no camera drops, lag 4 frames; docs/results/real_lamp1_review.md (per-episode table + sim alignment list). FK release points verified on the bowl in the scene images
- [x] Cards + test-set sheet now show cm from the turning base's centre (pan axis, 3.9 cm ahead of the base-frame origin) to object centres; real_lamp1's bowls landed ~9 cm further out than drawn (blocks ~4.5 cm). JSON/logs keep the sim frame
- [x] record_real.py: exact recovery share per folder (recovery_schedule tops the folder up to --recovery-frac); resume of an H.264 dataset verified on the Pi
- [x] Sign convention verified (2026-10-19): run2 refit 3.9 px as-is vs 43-50 px with lift / elbow / wrist_flex flipped; sim wrist renders at real first-frame poses match the real downward view (docs/results/wrist_cam_rest_check.png). The rest pose I relayed on 10-13 (wflex 10.4) was stale; real episode starts are wflex 61-68, lift -104 (4° past the sim limit)
- [x] Episodes 10-19 reviewed (2026-10-18): 10 saved, 0 recovery (folder 4/20), 0 freezes, 12.7-17.4 s; squeeze 1-3 % (better), open 26-39 %; blocks within ~2-5 cm of cards, bowl still ~9 cm out (measured to the near rim); ep19: black box gone, spare blocks still in view on the hutch edge
- [x] record_real.py: streaming encoding (synthetic Pi test: loop 29.4 Hz vs 21.4 Hz with PNGs; save 1.3 s vs 26.5 s; discard + resume verified); logs wall_s per episode and prints the achieved Hz. A background-save thread was tried first and dropped as unnecessary
- [ ] Confirm the real loop rate from the next session's wall_s; episodes 0-19 may have run at ~21 Hz while labelled 30 fps (time-compressed ~1.4x): check before conversion
- [x] Card sampler = v5 sim layout rules (rings 12-31 / 17-32 cm, angle -0.9..1.5 rad, desk limits, clear of the resting jaws, footprint in the unjittered run2 scene view); numpy mirror pinned to sim/pickworld.py by tests (point-by-point view + rest-gripper checks)
- [x] real_arm.py LIMITS: shoulder_lift lower limit -105 deg (= V5_LIFT_MIN, the real rest stop); test
- [x] Frozen test set regenerated with the v5 rules (David OK'd 2026-10-19): sim v3/v5 reset + the card checks against the real *unjittered* scene view (the sim's jittered camera let 16/20 draws hang partly outside the real view), prompt mix fixed 8 colour / 6 colour+shape / 6 position, 5 held-out, lighting 7/7/6; 72 draws skipped. Previous set kept as docs/test_set/real_test_layouts_v2_desk_v3rules.*
- [x] record_real.py CATEGORY_P → 0.4/0.3/0.3 (= v5 sim mix; was 0.35/0.35/0.3)
- [x] David scraps real_lamp1 (20), realep1 (1), real_lamp2 (1) as training data (kept on the Pi, not deleted); new v5 recordings go to fresh folders
- [x] v5 sessions reviewed (2026-10-19): real_v5_lamp1 / lamp2 / daylight1, 60 eps, 0 freezes, loop 26.9-29.1 Hz; blocks in the bowl in every visible last frame; squeeze median ~2.4 → 3.6 → 4.2 %; bowls now ~2-3 cm from the card, blocks still ~+4-6 cm forward. Recovery: 6 of 12 recovery cards done (lamp1 0, 13; lamp2 5, 8, 14; daylight1 17); the other 6 started from rest = normal episodes (no clipping needed). Logs got recovery_done (backups *.bak-20261019)
- [x] record_real.py: warns on a recovery card if Enter is pressed with the arm still at rest (second Enter overrides); banner '!!! RECOVERY !!!'
- [x] Real v5 data complete (2026-10-19): 100 usable episodes / 20 real recoveries (evening1 ep 21 added as the 20th) across real_v5_lamp1, lamp2, daylight1, daylight2 (ep 4 excluded), evening1 (ep 0 excluded); loop 26.9-29.8 Hz; video frames = data frames. Manifest: docs/results/real_v5_manifest.json (use / exclude / recovery_done per session)
- [x] Recording slowdown 2026-10-19 (~14 Hz while recording): streaming encoder stalls → LeRobot waits 0.1 s/camera then drops frames. record_real now uses H.264 ultrafast + encoder_queue_maxsize 450, discards any episode with dropped video frames, prints per-stage loop timing. Speed test 29.7 Hz, video frames = data frames (291)
- [x] real_v5_daylight2: 20 eps at 29.5-29.9 Hz; ep 4 excluded in the session log ("exclude": true; a scene reset recorded by mistake). Converter must skip excluded episodes and use recovery_done where present
- [x] GripperMap measured (2026-10-20, David by hand with gripper_watch: shut 2043, cube 2287, brick 2281, triangle 2276, open 3532 ticks): sim jaw angle = servo angle (shut→pinch real 21.4° vs sim 22.3°); pct = 42.32·rad + 10.24 (pinch 18.2 % ↔ 0.188 rad; shut 2.8 % ↔ -0.176). robot/real_arm.py defaults now = scripts/convert_real.py GRIPPER; tests pin both
- [ ] Real demo pace (21-38 s) vs sim expert (~11 s): decide after ~10 practice episodes whether to slow the sim (v5 pacing is frozen; David's call)
- [ ] Scene cam USB also drops (1-1.1, 22:16 on 10-13; again 20:56-21:00 on 10-18, dry run 4). Diagnosis 2026-10-18: no under-voltage (throttled=0x0); both cams + both servo boards are on the Pi 4's internal USB2 hub (bus 1; the USB3 bus is empty: USB2 devices land on bus 1 from any port), error -71 on re-enumeration = signal/connector/EMI, not power or bandwidth
- [x] record_real.py survives a camera drop (2026-10-18, Mac + Pi): follower holds, the episode in progress is discarded, cameras reopen when /dev comes back (≤120 s), same card again; non-camera errors still stop. Unit test + real reconnect cycle on the Pi (4.7 s). Startup: connect_robot waits ≤60 s for both /dev nodes and retries camera opens 5× (then configure()). 11 tests pass. 10-18 21:03 two-camera 60 s stream after the plug swap: 0 failed reads, no new disconnects (wrist 20 fps, front 17 fps real; both set to 30). 21:04 startup failure was my own camera test holding /dev/video*
- [ ] `~/record.sh` on the Pi (lerobot-record, same ports/cameras/IDs as teleop.sh)
- Plan (2026-10-10, revised with the user): three fine-tunes, ALL from the π₀.₅ base (no v2g warm start: its weights carry the old cameras/objects), 4000 steps each, ckpts every 1000 (best ckpt per model by the same rule), identical settings: SIM (v3 sim expert data, DART + grasp offsets), SIM+REAL (v3 sim + teleop, fixed per-batch ratio ~70 % real / 30 % sim by oversampling real), REAL (teleop only; trains on the Nov 1 credit reset). Evaluate each in sim (100 layouts, --world v3) and real (20 taped layouts × prompts, fixed before training, never recorded). Real data: ~100 episodes (~80 normal + ~20 deliberate recovery demos), positions on a grid over the visible reachable area, colours balanced, phrasing varied. Follow-ups: sim DAgger round on SIM; real HG-DAgger (leader takeover in the runner); optional teleop perturbations ("real DART") in record.sh
- [ ] Record 40–50 real episodes of "pick up the <colour> <shape>"
- [ ] Arms S0 / W / WM first, then R / M (warm start vs mixed batches)

## Scored real test (2026-11-17) — docs/results/real_test_2026-11-17.md

- [x] Layouts 1–10 run interleaved + blind (40 scored trials): SIMREAL placed 3/10 (reached 8/10), REAL 0/10 (reached 2), REAL2K 0/10 (reached 3), SIM 0/10 (canned swing, ignores the scene). Only SIMREAL > SIM is significant (p = 0.04)
- [x] Off-plan conditions found: wrist_roll −83..−110 deg at every start and drifting; objects ~9 cm off their cards (the scene camera did NOT move: corrected 11-24); lamp on all 10 layouts; jaw tips dragging on fold-back
- [x] Runner: GuardedCamera — camera dropouts no longer end the run; the trial is redone unscored (d1d2778). Real reconnect on the Pi ~6 s
- [x] Runner: fold-back to fixed REST_SIM via retract → swing → settle (sim FK on the 47 end poses: ≥12 mm clearance after the retract, median 105 mm); start refused unless every arm joint is within 8 deg of rest (`f` = fold to rest); tests; deployed to the Pi + real-camera dry run
- [x] Remote access: Tailscale (userspace, no root) on the Pi as a user service; Mac app; `ssh talos-remote` from any network
- [ ] When back: check wrist_roll calibration (physical neutral should read ~0 deg); strain-relieve or replace the wrist camera cable; place objects on the live-view outlines
- [ ] Rerun layouts 1–20 (decide per-layout lighting vs lamp-only first); add any new model as a 5th entry in the same run
- [x] Real→sim step 1 (docs/results/real_to_sim_step1.md): in sim, SIM places 8/10 test layouts from rest vs 1/10 from the Nov 17 start poses — the rolled wrist broke it; scene camera unmoved; objects ~9 cm forward of cards on both dates; image swaps move every model ~2x its noise; early-targeting can't be read before ~3 s (expert too)
- [ ] Finish SIMREAL sim rollouts rest vs real start (~$0.30, cut off 11-24)
- [ ] Sim data: start-pose variety well beyond ±3 deg (wrist roll especially) for the next sim/hybrid training run

## Modal push before Dec 1 (2026-11-29; docs/results/modal_dec_push_2026-11.md)
- [x] Step 0: November spend checked ($7.75 → $21.89 at the end, cap $30)
- [x] Step 1: sim learning curves 2000/4000/6000 (REAL 6000 skipped by rule); evals moved onto Modal (sim_eval)
- [x] Step 2: SIMREAL rest vs 11-17 starts (6/10 vs 0/10)
- [x] Step 3: wide start-pose recording, v5_wide fine-tune, evals (74/100 rest; 9/10 vs 3/10 rollouts)
- [x] Frozen-set evals from real and wide starts (eval_policy --start-pose): v5_wide 27 vs SIM 14 (p 0.024), 53 vs 35 (p 0.003)
