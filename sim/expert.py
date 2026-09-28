"""Scripted pick expert: the demonstrator whose episodes π₀ learns to imitate.

It doesn't "see" or "understand" anything. It cheats: the simulator tells it
exactly where the target cube is and how it's rotated (privileged state). From
that it computes where the gripper must be, solves IK for joint angles, and
plays a fixed choreography:

    above the cube (open) -> down around it -> close -> lift

The policy we train gets none of that privileged state, only the two camera
images, the joint angles and the prompt ("pick up the red cube"). Imitating the
expert forces it to learn, from pixels, where the cube is and how to reach it.

Grasp geometry (in the gripperframe site's axes: x points out of the jaws, the
moving jaw closes along +z toward the fixed jaw at z ~ 0):
- approach straight down: site x = world -z;
- close across a cube face: site z = one of the cube's 4 horizontal face normals,
  whichever needs the least wrist roll;
- hold the cube centre GRASP_DEPTH deeper than the site and FIXED_JAW_CLEARANCE
  off the fixed jaw, so its convex hull clears the cube and the floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from sim import ik
from sim import tabletop as T

# Found by sweeping jaw/cube/floor distances with mj_geomDistance.
GRASP_DEPTH = 0.004  # cube centre sits this far along -x_site (toward the tip) of the site
FIXED_JAW_CLEARANCE = 0.012  # extra gap between the fixed jaw and the cube face on approach
PREGRASP_HEIGHT = 0.08
LIFT_HEIGHT = 0.10

# (phase, duration in s); timing is the only thing the expert "decides".
PHASES = (("reach", 2.0), ("descend", 1.0), ("close", 0.6), ("lift", 1.5), ("hold", 0.5))


@dataclass
class Waypoint:
    phase: str
    q: np.ndarray  # (6,) arm joints + gripper, radians
    duration: float


def grasp_frame(yaw_face: float) -> np.ndarray:
    """Site orientation for a straight-down grasp closing along the face normal at yaw_face."""
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([np.cos(yaw_face), np.sin(yaw_face), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def site_target(center: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Site position that puts the cube centre at (-GRASP_DEPTH, 0, half + clearance) in site axes."""
    return center - R @ np.array([-GRASP_DEPTH, 0.0, T.CUBE_HALF + FIXED_JAW_CLEARANCE])


def plan(model, data, color: str) -> list[Waypoint]:
    """Joint-space waypoints to pick the `color` cube from the current state."""
    center, yaw = T.cube_pose(model, data, color)
    q_now = data.qpos[:5].copy()

    # Try all 4 faces; keep the one whose grasp needs the least wrist roll.
    best = None
    for k in range(4):
        R = grasp_frame(yaw + k * np.pi / 2)
        q_grasp, pos_err, rot_err = ik.solve(model, data, site_target(center, R), R, q_now)
        cost = abs(q_grasp[4]) + 100 * (pos_err > 1e-3 or rot_err > 1e-2)
        if best is None or cost < best[0]:
            best = (cost, R, q_grasp)
    _, R, q_grasp = best

    p_grasp = site_target(center, R)
    q_pre, *_ = ik.solve(model, data, p_grasp + [0, 0, PREGRASP_HEIGHT], R, q_grasp)
    q_lift, *_ = ik.solve(model, data, p_grasp + [0, 0, LIFT_HEIGHT], R, q_grasp)

    arm = {"reach": q_pre, "descend": q_grasp, "close": q_grasp, "lift": q_lift, "hold": q_lift}
    grip = {"reach": T.GRIPPER_OPEN, "descend": T.GRIPPER_OPEN, "close": T.GRIPPER_GRASP,
            "lift": T.GRIPPER_GRASP, "hold": T.GRIPPER_GRASP}
    return [Waypoint(name, np.r_[arm[name], grip[name]], dur) for name, dur in PHASES]


def min_jerk(s: float) -> float:
    """Smooth 0->1 profile with zero velocity and acceleration at both ends."""
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def actions(waypoints: list[Waypoint], q_start: np.ndarray, fps: float):
    """Yield (phase, 6-D joint-position target) at `fps`, min-jerk between waypoints."""
    q0 = np.asarray(q_start, float).copy()
    for wp in waypoints:
        n = max(1, int(round(wp.duration * fps)))
        for k in range(1, n + 1):
            yield wp.phase, q0 + min_jerk(k / n) * (wp.q - q0)
        q0 = wp.q


def lifted(model, data, color: str, height: float = 0.05) -> bool:
    """Success: target cube at least `height` above the table, other cubes still down."""
    others_down = all(T.cube_pose(model, data, c)[0][2] < 2 * T.CUBE_HALF for c in T.COLORS if c != color)
    return T.cube_pose(model, data, color)[0][2] > height and others_down
