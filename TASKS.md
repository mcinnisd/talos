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
- [ ] Closed-loop eval of v1 — success rate by colour, wrong-cube rate
- [x] Voice: `sim/voice.py` (faster-whisper base.en, local) + `sim/voice_demo.py` (viewer + mic); Whisper checked offline
- [x] Mic + Whisper checked live: "Pick up the red cube." -> "pick up the red cube" (2026-09-27)
- [ ] Later: noise injection in expert demos (recovery data) if eval shows compounding errors; domain randomisation before sim→real
