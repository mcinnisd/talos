"""Damped least-squares IK for the SO-101 grasp site (MuJoCo `gripperframe`).

One iteration, with e the 6-D pose error (position; orientation as a rotation
vector, both in world axes) and J the 6x5 site Jacobian over the arm joints:

    dq = J^T (J J^T + lambda^2 I)^-1 e

The damping lambda keeps steps bounded near singularities, where plain J^+ would
blow up. The arm has 5 joints for 6 pose numbers, so a pose is only reachable if
its approach axis lies in the arm's vertical plane; a straight-down approach at
any yaw is always reachable (pan + wrist roll set azimuth and yaw; lift, elbow,
wrist_flex set reach, height, pitch).
"""

from __future__ import annotations

import mujoco
import numpy as np

SITE = "gripperframe"
ARM = slice(0, 5)  # shoulder_pan .. wrist_roll; qpos[5] is the gripper


def site_pose(model, data, site: str = SITE):
    sid = model.site(site).id
    return data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3).copy()


def rotation_error(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector (world axes) taking R to R_target: log(R_target R^T)."""
    q_err, q_t, q = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q_t, R_target.ravel())
    mujoco.mju_mat2Quat(q, R.ravel())
    mujoco.mju_negQuat(q, q)
    mujoco.mju_mulQuat(q_err, q_t, q)
    w = np.zeros(3)
    mujoco.mju_quat2Vel(w, q_err, 1.0)
    return w


def iterate(
    model,
    data,
    p_target: np.ndarray,
    R_target: np.ndarray,
    q_init: np.ndarray,
    iters: int = 200,
    damping: float = 0.05,
    rot_weight: float = 0.3,
    tol: float = 1e-4,
):
    """Yield (q_arm, position error m, rotation error rad) after every DLS iteration.

    Works on a scratch MjData so the caller's state is untouched. rot_weight
    trades metres against radians in the least-squares objective. Stops early
    once both errors are below tolerance. sim.watch_expert --show-ik animates this.
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qpos[ARM] = q_init
    sid = model.site(SITE).id
    lo, hi = model.jnt_range[ARM, 0], model.jnt_range[ARM, 1]
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    W = np.diag([1, 1, 1, rot_weight, rot_weight, rot_weight])

    for _ in range(iters):
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        p, R = site_pose(model, scratch)
        e = np.concatenate([p_target - p, rotation_error(R_target, R)])
        yield scratch.qpos[ARM].copy(), float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 10 * tol:
            return
        mujoco.mj_jacSite(model, scratch, jacp, jacr, sid)  # J(q): 6x5 over the arm joints
        J = W @ np.vstack([jacp, jacr])[:, ARM]
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), W @ e)
        scratch.qpos[ARM] = np.clip(scratch.qpos[ARM] + dq, lo, hi)


def solve(model, data, p_target, R_target, q_init, **kwargs):
    """Arm joint angles (5,) placing the grasp site at (p_target, R_target).

    Returns (q_arm, position error m, rotation error rad) of the final iterate.
    """
    for q, pos_err, rot_err in iterate(model, data, p_target, R_target, q_init, **kwargs):
        pass
    return q, pos_err, rot_err
