"""v2 scripted pick expert: any object in PickWorld, re-planning, and DART noise.

Differences from sim/expert.py (v1):
- Object-aware grasp: the closing axis comes from the object's graspable
  directions (4 faces of a box, 8 directions around a cylinder), and the
  gripper commands come from its width: sweep the jaw angle at the grasp pose
  to find where the moving jaw first touches the object, open well past that,
  close ~0.2 rad beyond it (a position servo's squeeze grows with that gap).
- Re-plans at every phase boundary from the object's *current* pose, so a
  bumped object doesn't leave the expert chasing a stale plan.
- DART (Laskey et al., 2017): the arm *executes* label + smooth noise, but the
  recorded action is the clean label. The data then shows how to steer back to
  the plan from states slightly off it, which is what a learned policy needs
  once its own errors push it off the demonstrated path.

    ex = PickExpert(world, rng, noise=0.03)
    for phase, label, executed in ex.run(episode, fps=10): ...
"""

from __future__ import annotations

import mujoco
import numpy as np

from sim import ik
from sim.expert import GRASP_DEPTH, min_jerk
from sim.pickworld import Episode, Obj, PickWorld

FIXED_JAW_CLEARANCE = 0.012
PREGRASP_HEIGHT = 0.08
LIFT_HEIGHT = 0.10
SQUEEZE = 0.2  # rad past first contact
OPEN_MARGIN = 0.45  # rad beyond first contact when opening
PHASES = (("reach", 2.0), ("descend", 1.0), ("close", 0.6), ("lift", 1.5), ("hold", 0.5))
NOISY_PHASES = ("reach", "descend", "lift")  # keep the close itself clean
MAX_TOP_ABOVE_SITE = 0.013  # tall objects: grasp near the top so the palm clears them


def grasp_frame(yaw: float) -> np.ndarray:
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def grasp_point(center: np.ndarray, obj: Obj) -> np.ndarray:
    """Point to grasp: the object's centre, raised for tall objects so their top stays out of the palm."""
    top = center[2] + obj.half_height
    return np.array([center[0], center[1], max(center[2], top - MAX_TOP_ABOVE_SITE)])


def site_target(center: np.ndarray, R: np.ndarray, half_width: float) -> np.ndarray:
    return center - R @ np.array([-GRASP_DEPTH, 0.0, half_width + FIXED_JAW_CLEARANCE])


class PickExpert:
    def __init__(self, world: PickWorld, rng, noise: float = 0.0, noise_corr: float = 0.8):
        self.w, self.rng = world, rng
        self.noise, self.corr = noise, noise_corr
        m = world.model
        jaw_body = m.body("moving_jaw_so101_v1").id
        self.jaw_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == jaw_body and m.geom_contype[g]]
        grip_body = m.body("gripper").id
        self.fixed_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == grip_body and m.geom_contype[g]]
        self.scratch = mujoco.MjData(m)
        self._fr = np.zeros(6)

    def _dist(self, geoms, obj_geom) -> float:
        return min(mujoco.mj_geomDistance(self.w.model, self.scratch, g, obj_geom, 0.3, self._fr) for g in geoms)

    def _grasp(self, obj: Obj, q_seed: np.ndarray):
        """Best (R, q_arm, first-contact gripper angle) over the object's graspable directions."""
        m = self.w.model
        center, yaw = self.w.object_pose(obj)
        center = grasp_point(center, obj)
        best = None
        for offset, half_w in obj.closing_half_widths():
            R = grasp_frame(yaw + offset)
            q, pos_err, rot_err = ik.solve(m, self.w.data, site_target(center, R, half_w), R, q_seed)
            if pos_err > 1e-3 or rot_err > 1e-2:
                continue
            self.scratch.qpos[:] = self.w.data.qpos
            self.scratch.qpos[:5] = q
            self.scratch.qpos[5] = 1.5
            mujoco.mj_kinematics(m, self.scratch)
            if self._dist(self.fixed_geoms, obj.geom) < 0.002:  # fixed jaw must clear the object
                continue
            contact = None
            for g in np.linspace(1.5, -0.17, 84):
                self.scratch.qpos[5] = g
                mujoco.mj_kinematics(m, self.scratch)
                if self._dist(self.jaw_geoms, obj.geom) < 0:
                    contact = g
                    break
            if contact is None:
                continue
            cost = abs(q[4])  # least wrist roll
            if best is None or cost < best[0]:
                best = (cost, R, q, contact)
        if best is None:
            raise RuntimeError(f"no feasible grasp for {obj.name}")
        return best[1:]

    def run(self, ep: Episode, fps: float):
        """Yield (phase, label (6,), executed (6,)) per control step. The caller steps physics."""
        R, q_grasp, contact = self._grasp(ep.target, self.w.data.qpos[:5].copy())
        grip_open = min(contact + OPEN_MARGIN, 1.6)
        grip_close = max(contact - SQUEEZE, -0.17)
        label = self.w.data.ctrl[:6].copy()
        n = np.zeros(5)
        sigma = self.noise

        for phase, duration in PHASES:
            # Re-plan from the object's current pose at each boundary.
            center = grasp_point(self.w.object_pose(ep.target)[0], ep.target)
            half_w = _half_for(ep.target, R, self.w)
            if phase == "reach":
                p = site_target(center, R, half_w) + [0, 0, PREGRASP_HEIGHT]
                goal_arm, *_ = ik.solve(self.w.model, self.w.data, p, R, q_grasp)
                grip = grip_open
            elif phase == "descend":
                goal_arm, *_ = ik.solve(self.w.model, self.w.data, site_target(center, R, half_w), R, q_grasp)
                grip = grip_open
            elif phase == "close":
                goal_arm, grip = label[:5].copy(), grip_close
            elif phase == "lift":
                p_now, _ = ik.site_pose(self.w.model, _kin(self.w, label))
                goal_arm, *_ = ik.solve(self.w.model, self.w.data, p_now + [0, 0, LIFT_HEIGHT], R, label[:5])
                grip = grip_close
            else:  # hold
                goal_arm, grip = label[:5].copy(), grip_close

            start, goal = label.copy(), np.r_[goal_arm, grip]
            steps = max(1, int(round(duration * fps)))
            for k in range(1, steps + 1):
                label = start + min_jerk(k / steps) * (goal - start)
                if sigma > 0 and phase in NOISY_PHASES:
                    n = self.corr * n + np.sqrt(1 - self.corr**2) * sigma * self.rng.normal(size=5)
                else:
                    n *= self.corr
                executed = label.copy()
                executed[:5] += n
                yield phase, label.copy(), executed


def _kin(world: PickWorld, q6: np.ndarray) -> mujoco.MjData:
    d = mujoco.MjData(world.model)
    d.qpos[:] = world.data.qpos
    d.qpos[:6] = q6
    mujoco.mj_kinematics(world.model, d)
    return d


def _half_for(obj: Obj, R: np.ndarray, world: PickWorld) -> float:
    """Object half-width along the grasp frame's closing axis (site z)."""
    _, yaw = world.object_pose(obj)
    z = R[:, 2]
    return min((h for off, h in obj.closing_half_widths()
                if abs(np.cos(yaw + off) * z[0] + np.sin(yaw + off) * z[1]) > 0.9), default=obj.closing_half_widths()[0][1])
