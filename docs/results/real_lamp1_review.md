# Real teleop session real_lamp1 — review (2026-10-18)

10 episodes, lamp lighting, `~/datasets/real_lamp1` (H.264, 30 fps loop). 6 normal, 4 recovery.
Joint angles mapped to sim units with `robot/real_arm.py` offsets (pan -14.8, lift -0.3, elbow -7.5,
wrist_flex -3.5); heights and positions from MuJoCo FK of the `gripperframe` site. Phases split on the
leader gripper command (largest close = grasp, next open = release).

## Health
- All 10 saved; no camera drops; 1 jump freeze (ep1). Follower lag a constant 4 frames (133 ms).
- Effective camera rate (non-duplicate frames): scene ~22 fps, wrist ~25 fps (lamp light; set to 30).
- Max joint motion 9 deg per 0.1 s (lift/elbow), typically 4-8.
- Every FK release point lands on the bowl in the scene image (overlay check), so FK + calibration agree.

## Card positions vs reality
FK grasp points sit ~4.5 cm and releases ~9 cm further forward than the cards; "left" agrees within ~3 cm
(ep7 off). Cause: the cards were in the base frame, whose origin is 3.9 cm behind the turning base's centre
(where David measured from), and the bowl was measured partly toward its near rim. Real bowl centres were
26-38 cm from the base this session, beyond the sim's 19-27 cm bowl ring. Fixed for later sessions: cards and
the test-set sheet now show cm from the turning centre to object centres.

## Per-episode
| ep | type | target | T s | approach s | transport s | retreat s | jaw open % | jaw on block % | squeeze % | grasp z cm | carry max z | release z | retreat max z | tilt grasp/release deg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | rec | green cube | 15.6 | 5.0 | 4.7 | 4.2 | 25 | 18.0 | 1.0 | 2.2 | 11.4 | 4.4 | 14.6 | 3/4 |
| 1 | rec | blue cube | 13.4 | 3.5 | 5.9 | 1.4 | 32 | 15.1 | 1.7 | 2.7 | 11.0 | 4.7 | 14.3 | 4/6 |
| 2 | normal | red brick | 14.8 | 7.5 | 4.3 | 1.4 | 33 | 17.7 | 1.1 | 1.5 | 11.3 | 4.4 | 13.0 | 10/6 |
| 3 | normal | green triangle | 16.1 | 7.9 | 5.1 | 1.5 | 26 | 12.6 | 2.2 | 1.7 | 13.3 | 3.7 | 14.6 | 11/10 |
| 4 | normal | yellow triangle | 18.7 | 10.5 | 5.3 | 1.5 | 23 | 10.8 | 2.3 | 1.9 | 13.2 | 4.2 | 12.3 | 20/2 |
| 5 | normal | yellow cube | 14.5 | 7.2 | 3.9 | 1.8 | 25 | 14.1 | 1.0 | 2.3 | 13.5 | 4.6 | 15.3 | 4/4 |
| 6 | rec | yellow brick | 15.0 | 5.3 | 6.6 | 1.3 | 32 | 16.6 | 1.0 | 2.1 | 10.2 | 5.7 | 12.6 | 2/6 |
| 7 | normal | green cube | 16.7 | 6.7 | 5.6 | 1.6 | 32 | 12.3 | 2.0 | 2.3 | 14.2 | 6.9 | 15.8 | 16/37 |
| 8 | normal | red triangle | 16.3 | 9.0 | 4.3 | 1.5 | 25 | 17.3 | 1.1 | 1.8 | 13.0 | 5.3 | 13.8 | 10/11 |
| 9 | rec | red brick | 17.6 | 8.2 | 6.5 | 1.5 | 30 | 17.7 | 1.1 | 2.2 | 11.1 | 8.1 | 14.8 | 3/37 |

Approach = first motion to grasp (reach + descend + close); transport = grasp to release (lift, carry,
lower); retreat = release to standstill. Idle at start 0.6-1.9 s, at end 0.5-1.2 s. Gripper % is LeRobot
0-100 (0 % = raw 2000, 100 % = raw 3541, so 1 % ≈ 1.36 servo deg); "squeeze" = jaw state minus leader
command while holding. Wrist roll moved 16-89 deg per episode (aligning to the block).

Recovery starts (gripper relative to its final grasp): 1.7 / 3.8 / 3.9 / 6.3 cm sideways, +4.8 / +1.8 /
-0.2 / -0.4 cm up; the correction to the grasp took 3.5-8.2 s; jaws already open (19-32 %) at the start.

## Sim (v5) alignment, real vs current expert
- Start pose: normal episodes start at the folded rest, jaws closed (2-3 %). Measured first frames (sim deg):
  ep2 (5.1, -104.0, 85.2, 66.5, -3.8), ep3 (2.0, -104.0, 84.5, 68.0, -5.0), ep5 (4.8, -104.0, 85.1, 66.5, -0.2),
  ep7 (0.9, -104.0, 88.8, 60.8, -4.6): wrist_flex 61-68, lift 4 deg past the sim's -100 deg limit (the real
  hard stop). Correction (2026-10-19): the (0.8, -100.7, 89.7, 10.4, 0) relayed earlier came from a 10-13 reading
  with the wrist resting flat; it is not the episode start pose. Sim HOME is (0, -90, 90, 45.8, 0).
  Recovery episodes start open beside the block.
- Joint sign convention checked (2026-10-19): ChArUco run2 refit gives 3.9 px as-is vs 48.5 (wrist_flex
  flipped), 49.6 (elbow), 50.0 (lift), 43.5 (lift+elbow); sim wrist-camera renders at the real first-frame poses
  look down at the desk like the real frames (site z ~4 cm); see wrist_cam_rest_check.png. real_arm.py unchanged.
- Approach is ~2x slower than the expert: 6.7-10.5 s (mean 8.1) vs ~4.2 s (reach 2 + descend 1.4 + close 0.8).
  Transport (3.9-5.6 s, mean 4.75) and retreat (~1.5 s) already match (sim ~5 s and 1.6 s).
- Recovery correction: real 3.5-8.2 s from 2-6 cm off (sim CORRECT_TIME 0.6 s, offsets ≤ 3 cm).
- Carry height roughly matches: max site z 10-14 cm (normal mean 13.1, all 12.2) vs the expert's lift of
  LIFT_HEIGHT 10 cm above a ~2 cm grasp. Retreat rises a bit higher: 12-16 cm (mean ~14.2) vs back to carry height.
- Release: site z 3.7-8.1 cm (normal mean ~4.8): dropped from a little higher than DROP_HEIGHT 1.2 cm.
- Tilt from vertical: grasp 2-20 deg (mean ~8), release mostly 2-11, twice 37.
- Gripper: opens only ~8-20 % (≈ 11-27 deg, mean ~18 deg) past the block width vs OPEN_MARGIN 25.8 deg;
  squeeze only 1-2.3 % (≈ 1.4-3 deg) vs SQUEEZE 8.6 deg; release opens to 21-44 %.
  The sim-radian ↔ % map (GripperMap) was still unverified at this review; the map used later is in `robot/real_arm.py`.
- Layout distribution: real bowls this session sat 26-38 cm out, outside the sim ring (19-27 cm), because
  of the card offset above; later sessions should land on the cards. The sim spawn region should get the desk
  limits (blocks left -2.5..26, bowl left 2.4..21.6 cm) so the real and sim distributions match.
