"""Bridge between the sim policy interface and a real SO-101 follower (LeRobot).

The policy was trained in sim on radians in MuJoCo joint order
(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper).
LeRobot's SO101Follower (use_degrees=True) speaks degrees for the five arm
joints and 0-100 for the gripper, keyed "<joint>.pos". LeRobot's zero is the middle
of the range swept during `lerobot-calibrate`, not the sim's zero, so
sim = radians(LeRobot degrees + JOINT_OFFSETS_DEG). Arm offsets come from the camera
calibration's reprojection fit (scripts/calibrate_cameras.py --fit-joint-offsets,
run2 2026-10-13, after the shoulder_lift servo swap and recalibration). shoulder_pan is
unobservable there: its offset puts sim pan 0 along David's desk front edge, measured in
the scene camera (by-eye check with the arm along the edge read 21.4 deg, i.e. -21.4).
The sim frame is therefore the desk frame; docs/calibration/cameras_run2_2026-10-13.json
has the scene camera in it. wrist_roll is assumed 0. Recalibrating the follower changes these.

UNVERIFIED until the arm is calibrated: the gripper. Sim radians
(-0.175..1.745) are mapped as pct = degrees(q), i.e. sim -10..100 deg onto
LeRobot 0..100 (so sim values below 0 clamp to 0). Compare a closed and an open
jaw on the real arm and set GripperMap accordingly.

Safety: every command is clamped to the sim joint limits and to
`max_step_rad` per call relative to the last measured position.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# MuJoCo ranges (rad) from sim/tabletop.py's model; arm joints only, gripper handled by GripperMap.
# shoulder_lift's lower limit is the real hard stop at the folded rest (-105 deg), as in the v5 sim (V5_LIFT_MIN).
LIMITS = np.array([[-1.92, 1.92], [np.radians(-105.0), 1.745], [-1.69, 1.69], [-1.658, 1.658], [-2.744, 2.841]])
GRIPPER_STEP_FACTOR = 5  # the jaw may move this much faster than arm joints per call
# sim angle = LeRobot degrees + offset (arm joints, MuJoCo order). See module docstring.
JOINT_OFFSETS_DEG = np.array([-14.8, -0.3, -7.5, -3.5, 0.0])


@dataclass
class GripperMap:
    """Linear map between sim gripper radians and LeRobot 0-100."""

    # Checked on the arm 2026-10-20: 1 % = 1.354 servo deg; jaws touching a 28.6 mm block (~18.2 %) = sim pinch
    # 0.188 rad; shut on nothing (2.8 %) -> -0.176 rad, the sim's closed limit. Same map as scripts/convert_real.py.
    pct_per_rad: float = float(1 / np.radians(1.354))
    pct_at_zero: float = 10.24

    def to_pct(self, q: float) -> float:
        return float(np.clip(self.pct_at_zero + self.pct_per_rad * q, 0.0, 100.0))

    def to_rad(self, pct: float) -> float:
        return (pct - self.pct_at_zero) / self.pct_per_rad


def state_to_sim(obs: dict, grip: GripperMap = GripperMap()) -> np.ndarray:
    """LeRobot observation dict -> (6,) float32 in sim units."""
    q = np.empty(6, np.float32)
    for i, j in enumerate(JOINTS[:5]):
        q[i] = np.radians(obs[f"{j}.pos"] + JOINT_OFFSETS_DEG[i])
    q[5] = grip.to_rad(obs["gripper.pos"])
    return q


def action_to_robot(q, grip: GripperMap = GripperMap()) -> dict:
    """(6,) sim-unit target -> LeRobot action dict (arm clamped to limits)."""
    q = np.asarray(q, float)
    arm = np.clip(q[:5], LIMITS[:, 0], LIMITS[:, 1])
    act = {f"{j}.pos": float(np.degrees(a) - o) for j, a, o in zip(JOINTS[:5], arm, JOINT_OFFSETS_DEG)}
    act["gripper.pos"] = grip.to_pct(q[5])
    return act


class RealArm:
    """Sim-unit view of a follower: `state()` and `command(q)`. `robot` is a LeRobot SO101Follower or a mock."""

    def __init__(self, robot, grip: GripperMap | None = None, max_step_rad: float = 0.15):
        self.robot, self.grip, self.max_step = robot, grip or GripperMap(), max_step_rad
        self.obs: dict = {}

    def state(self) -> np.ndarray:
        self.obs = self.robot.get_observation()
        return state_to_sim(self.obs, self.grip)

    def command(self, q) -> np.ndarray:
        """Send a target, limited to `max_step_rad` per joint from the measured state. Returns what was sent."""
        q = np.asarray(q, float)
        q_now = self.state()
        step = np.array([self.max_step] * 5 + [self.max_step * GRIPPER_STEP_FACTOR])
        sent = q_now + np.clip(q - q_now, -step, step)
        self.robot.send_action(action_to_robot(sent, self.grip))
        return sent


class MockFollower:
    """First-order lag stand-in for SO101Follower, in LeRobot units, for tests and dry runs."""

    def __init__(self, start_deg=(0, 0, 0, 0, 0), gripper=0.0, alpha=0.5):
        self.pos = {f"{j}.pos": float(v) for j, v in zip(JOINTS[:5], start_deg)}
        self.pos["gripper.pos"] = float(gripper)
        self.alpha, self.sent = alpha, []

    def get_observation(self) -> dict:
        return dict(self.pos)

    def send_action(self, action: dict) -> dict:
        self.sent.append(dict(action))
        for k, v in action.items():
            self.pos[k] += self.alpha * (v - self.pos[k])
        return action
