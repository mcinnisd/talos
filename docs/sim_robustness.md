# What makes the v3 sim data robust

Status as of 2026-10-12. "In the data" means it is in the 1000-episode recording from 2026-10-11/12;
"pending" means it is in the review-fix list and goes into the re-record.

## 1. Learning to recover: DART and near-grasp offsets (in the data)
- **DART noise.** Each episode draws a noise level σ between 0 and 0.04 rad. The arm *executes* the expert's
  command plus smooth (correlated) joint noise, but the dataset stores the *clean* command. So the policy sees
  itself slightly off course and learns the action that brings it back. Without this, a cloned policy only ever
  sees perfect states and its small errors snowball (compounding error).
- **Near-grasp offsets.** Up to 2 cm: the descent ends a little off the block (sideways and/or high), then a
  short "correct" phase moves to the true grasp pose while the label stays on target. Teaches the last-centimetre
  fix that a real policy needs most.
- **Random start pose.** Each joint starts up to ±0.15 rad from home, so the first chunk isn't memorised.

## 2. Looking like the real scene (in the data)
- **Cameras from calibration.** Scene camera pose and 37.1° FOV from the ChArUco run; wrist camera mount from
  hand-eye calibration. The square sim image matches the centre crop of the real 640×480 frame.
- **Camera jitter.** ±3 cm and up to 3° per episode, covering calibration error and the camera getting bumped.
- **Lighting.** Brightness, ambient level and colour temperature (cool daylight → warm lamp) per episode, with
  the table tint shifted to match; light position moved ±30 cm.
- **Rendering like a camera.** Rendered at 448 px and area-averaged to 224 px, like real frames are downscaled.
- **Real colours.** Black arm with the cream camera mount, grey-brown table, the bowl's three glazes (new).

## 3. Variety in the task (in the data)
- **Objects.** 3 of 12 blocks per scene (cube / brick / roof × red / blue / green / yellow), sizes ±4 %, random
  positions and yaw, spaced apart and clear of the bowl.
- **Bowl.** Random position each episode; now also random rotation so the glaze faces any way (new).
- **Language.** 548 distinct phrasings across colour ("the red one"), colour + shape ("the blue roof") and
  spatial ("the one on your left") prompts. Some phrasings are held out for the sim eval only.

## 4. Fixed today (2026-10-12, go into the re-record)
- Tapered bowl shape from your measurements; glaze inside and out.
- Every part of every block and the whole bowl inside the scene camera (was: centre point only).
- No block or bowl hidden under the arm at the start.

## 5. Pending before the re-record
- **Grip realism (not done yet).** Block friction is 1.2–1.5, about 2–3× real wood; gripper force is far above
  the real arm's torque cap; jaws sink 4–7 mm into blocks. Too-easy grasps would teach a policy that real
  blocks then slip out of.
- **Expert far-left grasp.** It fails more often far out on the robot's left, so that area is under-represented.
- **Light direction and shadows.** The main light always points straight down; vary its direction.
- **Real start pose.** Use the real arm's rest pose once it's recalibrated.
- **Seeds.** Make recording and eval layouts provably different, and save each episode's layout and git SHA.
- **Spatial prompts.** Require a clear margin so "the one on your left" is never a coin flip.

## Known gaps we accept (and report)
The expert moves faster than a human (10.8 s vs 20–30 s) and always grasps top-down; only successful
episodes are kept; no wood grain or clutter; approximate contact physics. Real data (SIM+REAL) is what closes
these.
