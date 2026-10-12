# Learning thread

A running notebook of concepts that come up while building Talos. Each entry: the idea,
why it matters on this arm, where it lives in the code, and a question to check yourself.
Add a `Q:` line under any entry you want to go deeper on, and we'll expand it there.

Started 2026-10-10. Newest entries at the bottom. Mirrored in Notion: π Controls Practicum (Talos) → Learning Thread
(https://app.notion.com/p/3f55fa76266c8198b4fec753f74cd32e). Keep both in sync.

---

## 1. Episode, demonstration, dataset

One episode = one demonstration from a start state to a reset, e.g. a single "pick up the
red cube". A dataset is a set of episodes, each a time series of (camera images, joint
state, action) at a fixed rate. LeRobot records 30 fps; our sim records 10 Hz and the
policy acts at 10 Hz, so real data gets subsampled.

- Here: `lerobot-record` on the Pi; `sim/record.py` in sim.
- Check: why does varying the block position between episodes matter more than
  recording more episodes in the same position?

## 2. Leader–follower teleoperation and calibration

The leader is a passive arm you move; the follower copies its joint positions every loop
step. Calibration maps each servo's raw 0–4095 encoder count to a shared convention:
`homing_offset` puts zero at mid-range, `range_min/max` are the limits seen during
calibration. With `use_degrees=True` the five arm joints are in degrees about mid-range
(so leader and follower agree even if their ranges differ); the gripper is 0–100 % of its
range, which is why moving `range_min` changed how far the follower closes.

- Here: `~/.cache/huggingface/lerobot/calibration/` on the Pi; `robot/real_arm.py`.
- Check: why would a 0–100 % normalisation make the follower stop short if the leader
  never reaches its own recorded minimum?

## 3. Behaviour cloning and compounding error (covariate shift)

Training a policy to copy expert actions is supervised learning, but at test time the
policy's own small mistakes take it to states the expert never visited. There it has no
data, makes bigger mistakes, and drifts further: errors compound over the episode. This
is the core weakness of imitation learning and the reason DART and DAgger exist.

- Check: an expert that never makes mistakes produces "perfect" demos. Why is that data
  worse for training than slightly noisy demos?

## 4. DART vs DAgger

Both fix compounding error by putting off-distribution states into the training data
*with correct labels*. They differ in who causes the drift and when the labelling happens.

- **DART** (Disturbances for Augmenting Robot Trajectories): while *recording*, add noise
  to what the expert executes, but store the expert's clean action as the label. The data
  then contains slightly-off states paired with "here's how to get back". One pass,
  no trained policy needed. Our v2/v2g recorder does this (`--noise`), and v2g adds
  near-grasp offsets: the descent ends 1–2 cm off and the label shows the correction.
- **DAgger** (Dataset Aggregation): *train* a policy, *run it*, record the states it
  actually visits, ask the expert what it should have done there, add those labelled
  states to the dataset, retrain, repeat. The drift comes from the learner's real
  mistakes, so it targets exactly the states the policy gets wrong. Needs an expert that
  can label any state on demand: easy in sim (scripted expert), hard on hardware (a human
  would have to correct live).
- Both give corrective labels; neither adds noise "without telling it how to recover".
  DART guesses what mistakes will look like (noise); DAgger measures them.
- Check: why is DAgger usually better than DART for a fixed data budget, and why is it
  still harder to run on the real arm?

## 5. Action chunking and open-loop execution

π₀.₅ predicts a chunk of future actions (10 steps here) per call. Executing several of them
without looking again is smoother and cheaper than replanning every step, but the arm is
blind for that stretch, so small errors grow. Fewer executed steps = more reactive but
more calls and more chunk-to-chunk jitter (our sweep: execute 3 → 23 %, 5 → 57 %).
Temporal ensembling (ACT) averages overlapping chunks instead.

- Here: `sim/eval_policy.py --execute`, `--ensemble`; `sim/chunk_executor.py`.
- Check: how does recovery data (entry 4) interact with chunk length?

## 6. Sim-to-real gap and domain randomization

A policy trained in sim sees rendered images and idealised physics. Real cameras differ in
colour, blur, noise and viewpoint; real servos have backlash and friction. Two levers:
make sim match reality (system identification: measure camera pose, object sizes, servo
gains) and randomise what you can't match (camera pose jitter, lighting, textures) so the
policy learns to ignore it. Our scene camera is a viewpoint mismatch: the sim one looks
back at the arm from 46 cm in front, the real one looks down from the shelf.

- Check: which parts of what v2 learned survive a different scene-camera viewpoint, and
  which don't?

## 7. Warm start vs mixed batches (co-training)

Warm start: initialise from a model already fine-tuned on sim, then train on real. Fast to
adapt, but it can forget sim skills (catastrophic forgetting). Mixed batches: every batch
mixes sim and real samples at a fixed ratio, so both keep shaping the model. Usually
better generalisation, costs more steps. Plan: [sim_real_mixing.md](sim_real_mixing.md).

- Check: if real-only fine-tuning makes sim success drop from 70 to 20, what does that
  tell you, and which arm would you expect to avoid it?

## 8. VLAs, π₀.₅, flow matching, LoRA

A vision-language-action model is a vision-language model whose output head produces
robot actions. π₀.₅ generates an action chunk with flow matching: start from noise and
integrate a learned velocity field to an action sequence (that's why two calls on the same
image give slightly different chunks). LoRA fine-tunes small low-rank adapter matrices
instead of all weights, which is why our runs fit on one GPU.

- Check: why does sampling a fresh chunk each call make naive chunk switching jumpy?

## 9. Camera intrinsics, extrinsics, PnP and hand-eye calibration

Intrinsics (focal length, image centre, lens distortion) map camera-frame 3D points to
pixels. Extrinsics (rotation + translation) place the camera in the world. Perspective-n-Point
(PnP) recovers a camera's pose relative to an object from known 3D points on it and their
pixel locations, e.g. the corners of a printed ChArUco board. Hand-eye calibration (AX = XB)
finds a camera rigidly mounted on the gripper: as the arm moves, forward kinematics gives the
gripper pose and PnP gives the board pose in the camera, and the unknown camera-to-gripper
transform is the one that keeps the board fixed in the world. Once the board's pose in the
base frame is known, the scene camera's pose follows from its own PnP.

- Here: `sim/camera.py` (pinhole model, OpenCV vs MuJoCo conventions); `scripts/calibrate_cameras.py`.
- Check: how many non-collinear points does PnP need, and why does hand-eye calibration need
  rotations about at least two different axes?

## 10. Evaluation statistics

Success rate from n trials is a binomial estimate with standard error √(p(1−p)/n).
At n = 100 and p = 0.7 that is ±4.6 points (95 % ≈ ±9); at n = 20 it is about ±20. π₀.₅'s
sampling also makes runs non-deterministic (~30 % of layouts flip between identical runs).

- Check: v2 scored 70/100 and v2g 83/100. Is that difference real? What would you need to be sure?

## 11. Gaussian splatting for real2sim

A Gaussian splat represents a scene as millions of small coloured 3D Gaussians fit to
photos with known camera poses; it renders photo-realistic novel views quickly. With the
wrist camera, the camera poses come from forward kinematics, so a sweep of the arm can
reconstruct the desk. Uses: render sim training images with the real background and
lighting (closing the visual gap), or check camera calibration. It gives appearance, not
physics, so grasping still runs in MuJoCo.

- Check: why does a fixed arm base make the reconstruction easier?
