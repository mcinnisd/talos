# Real→sim step 1: why the policies failed on 2026-11-17 (no arm, 2026-11-18 / 11-24)

Inputs: the scored run `~/talos_runs/20261117-201521_SIM+SIMREAL+REAL+REAL2K` (docs/results/real_test_2026-11-17.md)
and the informal 2026-10-21 REAL tries. Outputs in `~/talos_runs/real_sim/` (Mac, not in the repo). Modal cost for
all of it: about $1.40 (November total $7.75).

## Headline

**The start pose, not the images, is what broke SIM.** In the sim, on the same 10 test layouts with the nominal
camera, SIM at step 8000 places **8/10 from the rest pose it trained on and 1/10 from the 2026-11-17 start poses**
(wrist_roll −83…−110 deg; everything else as on the real arm). Failures from the real starts: 8 misses, 1 failed grasp.
(`scripts/sim_rollouts.py`, 200 steps = 20 s per episode, one episode per layout and start.)

So the Nov 17 result for SIM (0/10, the same canned swing on every layout) is explained by the rolled wrist without
needing any visual sim-to-real gap; how big the visual gap is stays open until the clean rerun from rest.

## Other findings

1. **The scene camera did not move.** The tape marker on the desk sits within ~2 px (of 224) at the same place on
   10-21 and 11-17, and fitting the sim camera to the real arm's silhouette (`scripts/fit_scene_camera.py`) leaves the
   calibrated camera unchanged on the 10-21 footage (IoU 0.434 → 0.437). On 11-17 the fit suggests a ~3 deg roll
   (IoU 0.295 → 0.341), more than the marker allows (≤ ~1.5 deg); read it as mask noise from the rolled wrist.
   This corrects real_test_2026-11-17.md, which said the camera had moved.
2. **The objects were not where the cards put them**, on both dates (`scripts/placement_offset.py`): blocks a median
   **+8.9 cm forward and −3 to −4 cm left** of the card (10-21: +8.8 / −2.5 cm, n = 8; 11-17: +8.9 / −3.7 cm, n = 29);
   the bowl +3 to +5 cm forward. The live-view outlines (robot/layout_overlay.py) draw where the sim does and the arm
   fit confirms that camera, so the outlines are right and the objects were set down away from them, consistently
   further from the robot. The October demos showed the same bias ("blocks ~4–6 cm forward"). Likely cause: distances
   taken from the front of the base rather than the turning centre (the sheet says the centre), and the bowl to its
   near rim. Consequences: the sim's version of a test layout is not the real one, and the real training data sits
   further forward than the sim data.
3. **Image swaps** (`scripts/real_sim_pairs.py` + `scripts/swap_test.py`: 120 early moments rebuilt in the sim, scene
   and wrist images swapped real ↔ sim): every model's chunk changes by about twice its own sampling noise when the
   images change (SIM 5–7 vs 3.6 deg, SIMREAL 5–8 vs 2.7, REAL 2.3–2.6 vs 1.5). For SIMREAL the scene camera matters
   more than the wrist camera.
4. **"Does it head for the right block" can't be read in the first 2 s.** Even the sim's own scripted expert points
   at the target only 44–60 % of the time 0.5–2 s in (chance 33 %), 83 % at 3 s, 94 % at 5 s. So SIM's ~40 % on early
   moments (real or sim images, wrist corrected or not, 10-21 moments too) says nothing; on later pre-contact moments
   along the real trajectories it is also ~40 %, but those trajectories had already left the training distribution.

## Not finished

- SIMREAL's sim rollouts (rest vs real start) were cut off when the session ended; REAL's were never run (REAL is 0/100
  in the sim anyway).

## Next

- Rerun the real test from rest (runner now enforces it) with objects placed on the live-view outlines; the gap between
  that and the sim's 8/10 for SIM is then the visual gap, measured cleanly.
- Add start-pose variety (wrist roll and the others, well beyond ±3 deg) to the sim data, so a model trained on sim
  survives a disturbed start: the first concrete "refine the sim" change from the loop.
- Optional ($0.30): finish SIMREAL's rollouts (`scripts/sim_rollouts.py`).
