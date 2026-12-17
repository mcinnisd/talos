"""v2 scripted pick expert: any object in PickWorld, re-planning, and DART noise.

Differences from sim/expert.py (v1):
- Object-aware grasp: the closing axis comes from the object's graspable
  directions (4 faces of a box, 8 directions around a cylinder), narrowest
  first, and the gripper commands come from its width. Sweeping the jaw angle
  at the grasp pose finds where the moving jaw first touches the object (open
  well past that); sweeping again with the object pushed flush against the
  fixed finger finds where the jaws pinch it (close SQUEEZE past that). The
  moving jaw slides the object across that approach gap before it pinches, so
  closing relative to first contact left no squeeze at all.
- Straight-down approach and lift along vertical lines, IK at every control
  step. The wrist_flex limit makes the pose 8 cm above most grasps unreachable
  with the gripper vertical, so the approach starts at the highest point the arm
  can reach on that line (4-8 cm; it must clear the object's top). Joint-space
  interpolation from a compromise pose curved the fingers into the object.
- Re-plans at every phase boundary from the object's *current* pose, so a
  bumped object doesn't leave the expert chasing a stale plan.
- DART (Laskey et al., 2017): the arm *executes* label + smooth noise, but the
  recorded action is the clean label. The data then shows how to steer back to
  the plan from states slightly off it, which is what a learned policy needs
  once its own errors push it off the demonstrated path.
- Near-grasp offsets (offset > 0): joint noise fades out before the jaws close,
  so it never shows the ~1 cm errors a policy makes right at the grasp. With an
  offset the executed descent ends off target (sideways and/or high), then a
  "correct" phase moves it to the grasp pose while the label stays on the grasp
  pose, and only then do the jaws close.

    ex = PickExpert(world, rng, noise=0.03)
    for phase, label, executed in ex.run(episode, fps=10): ...
"""

from __future__ import annotations

import mujoco
import numpy as np

from sim import ik
from sim.expert import GRASP_DEPTH, min_jerk
from sim.pickworld import Episode, Obj, PickWorld

# Gap between the object and the fixed fingertip on approach. 10 mm costs the expert nothing (96% vs 94% at
# 5 mm with DART noise) and lets a policy be 10 mm off toward the object before the fingertip lands on it.
# The v2 recording (data/sim_pick_v2) used 5 mm.
FIXED_JAW_CLEARANCE = 0.010
SITE_MIN_HEIGHT = 0.010  # the jaw tips reach ~8 mm below the grasp site; keep them off the table
TOP_ABOVE_SITE = 0.012  # grasp height: the object's top this far above the site
FINGERTIP_BELOW_SITE = 0.0065  # the fixed fingertip's reach below the grasp site
APPROACH_MAX = 0.08  # straight-down approach starts at most this far above the grasp...
APPROACH_TOP_CLEARANCE = 0.008  # ...and must start with the fingertips this far above the object's top
LINE_STEP = 0.005  # IK step when tracing the approach line
LIFT_HEIGHT = 0.10
# Past the pinch angle. The gripper servo saturates at 3.35 N m beyond ~3 mrad of error, so this
# only has to survive the object shifting in the grip, not set the force.
SQUEEZE = 0.15
OPEN_MARGIN = 0.45  # rad beyond first contact when opening
GRIP_OPEN_MAX = 1.6
PHASES = (("reach", 2.0), ("descend", 1.0), ("close", 0.6), ("lift", 1.5), ("hold", 0.5))
CORRECT_TIME = 0.6  # s, only with offset > 0: from the perturbed descent end to the grasp pose
NOISY_PHASES = ("reach", "descend", "descend_miss", "realign", "lift")  # the close itself stays clean
# v5 (David, 2026-10-13). Pacing: each phase lasts its base time x U(1 - pace, 1 + pace), and the final descent and
# close are slower (more frames where precision matters). Descent noise tapers to this floor instead of zero.
# Retries: the descent ends beside the block, the jaws close on nothing, then reopen, rise and grasp properly. Labels
# are honest throughout (what the arm did), as in real teleop, so the action sequence has no jumps.
# Real teleop (real_lamp1, 2026-10-18): first motion to closed grasp takes 6.7-10.5 s (mean 8.1), ~2x the v3 expert;
# transport and retreat already match. Idle 0.6-1.9 s before moving and 0.5-1.2 s after the retreat.
# The v5 real set (real_v5_lamp1/2, 2026-10-19, 40 episodes) is quicker: 8-17.5 s, ~12 s mean, so the approach is
# slowed less than the real_lamp1 numbers suggested.
SLOW_PHASES = {"reach": 1.4, "descend": 1.6, "close": 1.3}
IDLE_START, IDLE_END = (0.3, 1.2), (0.3, 1.0)
# Real recoveries start 1.7-6.3 cm sideways (up to ~5 cm high) with the jaws open, and take 3.5-8.2 s to correct.
RECOVERY_SIDE, RECOVERY_UP, RECOVERY_TIME = (0.02, 0.06), (0.0, 0.045), (3.5, 8.0)
# Real gripper: opens ~18 deg past the block (sim 26), squeezes a few deg past contact (sim 8.6; David now squeezes
# harder than the 1.4-3 deg seen); releases higher than the v3 drop; retreat rises to ~14 cm and stops there.
V5_OPEN_MARGIN, V5_SQUEEZE = np.radians(18.0), np.radians(4.0)
V5_DROP_HEIGHT = (0.012, 0.04)
V5_RETREAT_Z = (0.125, 0.155)
DESCEND_NOISE_FLOOR = 0.35
RETRY_PHASES = (("descend_miss", 1.2), ("close_miss", 0.6), ("reopen", 0.6), ("realign", 1.6))
RETRY_RISE = 0.03  # m the gripper rises after the empty close
RETRY_MISS = (0.015, 0.03)  # m beyond the block's edge the missed descent ends


def grasp_frame(yaw: float) -> np.ndarray:
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def grasp_point(center: np.ndarray, obj: Obj) -> np.ndarray:
    """Point that site_target puts GRASP_DEPTH above the site: pinch near the object's top, tips off the table."""
    site_z = max(center[2] + obj.half_height - TOP_ABOVE_SITE, SITE_MIN_HEIGHT)
    return np.array([center[0], center[1], site_z + GRASP_DEPTH])


def site_target(center: np.ndarray, R: np.ndarray, half_width: float) -> np.ndarray:
    return center - R @ np.array([-GRASP_DEPTH, 0.0, half_width + FIXED_JAW_CLEARANCE])


class PickExpert:
    def __init__(self, world: PickWorld, rng, noise: float = 0.0, noise_corr: float = 0.8, offset: float = 0.0,
                 pace: float = 0.0, retry: bool = False, recover: bool = False):
        self.w, self.rng = world, rng
        self.noise, self.corr = noise, noise_corr
        self.offset = offset  # max near-grasp error (m) the executed descent ends with; 0 = none
        self.pace = pace  # v5: phase-duration jitter (0.25 = +-25 %) plus slower descent/close; 0 = v2/v3 timing
        self.retry = retry  # v5: this episode misses its first grasp on purpose and recovers
        self.recover = recover  # v5: the descent ends 2-6 cm off and a slow (3.5-8 s) correction follows
        self.open_margin = V5_OPEN_MARGIN if pace else OPEN_MARGIN
        self.squeeze = V5_SQUEEZE if pace else SQUEEZE
        m = world.model
        jaw_body = m.body("moving_jaw_so101_v1").id
        self.jaw_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == jaw_body and m.geom_contype[g]]
        grip_body = m.body("gripper").id
        self.fixed_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == grip_body and m.geom_contype[g]]
        self.scratch = mujoco.MjData(m)
        self._fr = np.zeros(6)

    def _dist(self, geoms, obj_geom) -> float:
        return min(mujoco.mj_geomDistance(self.w.model, self.scratch, g, obj_geom, 0.3, self._fr) for g in geoms)

    def _first_contact(self, q_arm: np.ndarray, obj: Obj, shift=np.zeros(3), check_fixed: bool = True):
        """Largest gripper angle at which the moving jaw touches `obj` (moved by `shift`), closing from open.

        None if the fixed jaw or housing is within 2 mm of the object, or if the jaw touches it even fully open.
        """
        m, s = self.w.model, self.scratch
        s.qpos[:] = self.w.data.qpos
        s.qpos[:5] = q_arm
        s.qpos[obj.qadr: obj.qadr + 3] += shift
        s.qpos[5] = GRIP_OPEN_MAX
        mujoco.mj_kinematics(m, s)
        if check_fixed and self._dist(self.fixed_geoms, obj.geom) < 0.002:
            return None
        if self._dist(self.jaw_geoms, obj.geom) < 0:
            return None
        for g in np.linspace(GRIP_OPEN_MAX, -0.17, 90)[1:]:
            s.qpos[5] = g
            mujoco.mj_kinematics(m, s)
            if self._dist(self.jaw_geoms, obj.geom) < 0:
                return float(g)
        return None

    def _grasp(self, obj: Obj, q_seed: np.ndarray):
        """Grasp over the object's closing directions: narrowest first, then least wrist roll.

        Returns (R, q_arm, approach height, first-contact angle, pinch angle).
        """
        m = self.w.model
        center, yaw = self.w.object_pose(obj)
        top = center[2] + obj.half_height
        center = grasp_point(center, obj)
        candidates = []
        for offset, half_w in obj.closing_half_widths():
            R = grasp_frame(yaw + offset)
            p = site_target(center, R, half_w)
            q, pos_err, rot_err = ik.solve(m, self.w.data, p, R, q_seed)
            if pos_err < 1e-3 and rot_err < 1e-2:
                candidates.append(((round(half_w * 1000), abs(q[4])), R, p, q))
        for _, R, p, q in sorted(candidates, key=lambda c: c[0]):
            h, _ = self._trace_up(p, R, q, APPROACH_MAX)
            if p[2] + h - FINGERTIP_BELOW_SITE < top + APPROACH_TOP_CLEARANCE:
                continue
            first = self._first_contact(q, obj)
            # Pinch: the moving jaw pushes the object across the approach gap onto the fixed finger.
            pinch = self._first_contact(q, obj, shift=-FIXED_JAW_CLEARANCE * R[:, 2], check_fixed=False)
            if first is not None and pinch is not None:
                return R, q, h, first, pinch
        raise RuntimeError(f"no feasible grasp for {obj.name}")

    def _trace_up(self, p: np.ndarray, R: np.ndarray, q: np.ndarray, height: float):
        """Follow the vertical line up from site pose (p, R) at joints q, warm-starting IK.

        Returns (height reached, joints there): `height`, or less where the arm can't keep R.
        """
        h = 0.0
        while h < height - 1e-9:
            h_next = min(h + LINE_STEP, height)
            q_next, pos_err, rot_err = ik.solve(self.w.model, self.w.data, p + [0, 0, h_next], R, q, iters=100)
            if pos_err > 1e-3 or rot_err > 1e-2:
                break
            h, q = h_next, q_next
        return h, q

    def _line(self, p0: np.ndarray, p1: np.ndarray, R: np.ndarray, q: np.ndarray, steps: int) -> list[np.ndarray]:
        """Arm targets moving the site along the straight line p0 -> p1 with min-jerk timing."""
        out = []
        for k in range(1, steps + 1):
            q, *_ = ik.solve(self.w.model, self.w.data, p0 + min_jerk(k / steps) * (p1 - p0), R, q, iters=100)
            out.append(q)
        return out

    def _draw_offset(self, obj: Obj, R: np.ndarray, p_grasp: np.ndarray) -> np.ndarray:
        """Where the perturbed descent ends, relative to the grasp pose: up to `offset` sideways, up to `offset` high.

        An error toward the object bigger than the approach gap would put the fixed fingertip on the
        object, so those also stop high enough to keep the fingertip above its top.
        """
        a = self.rng.uniform(-np.pi, np.pi)
        if self.recover:
            off = self.rng.uniform(*RECOVERY_SIDE) * np.array([np.cos(a), np.sin(a), 0.0])
            off[2] = self.rng.uniform(*RECOVERY_UP)
        else:
            off = self.rng.uniform(0, self.offset) * np.array([np.cos(a), np.sin(a), 0.0])
            off[2] = self.rng.uniform(0, self.offset)
        if off @ R[:, 2] > FIXED_JAW_CLEARANCE - 0.001:
            top = self.w.object_pose(obj)[0][2] + obj.half_height
            off[2] = max(off[2], top + 0.003 + FINGERTIP_BELOW_SITE - p_grasp[2])
        return off

    def _duration(self, phase: str, base: float) -> float:
        if not self.pace or phase in ("idle", "correct", "recover", "idle_end"):
            return base
        return base * SLOW_PHASES.get(phase, 1.0) * self.rng.uniform(1 - self.pace, 1 + self.pace)

    def _miss_offset(self, obj: Obj, R: np.ndarray) -> np.ndarray | None:
        """Sideways offset (m) that puts the open jaws clear beside the block, along the grasp frame's y axis
        (across the closing direction), or None if no side is clear of other objects and the bowl."""
        center, yaw = self.w.object_pose(obj)
        side = R[:, 1] * np.array([1, 1, 0])
        side /= np.linalg.norm(side)
        reach = max(abs(np.cos(yaw) * side[0] + np.sin(yaw) * side[1]) * obj.half[0],
                    abs(-np.sin(yaw) * side[0] + np.cos(yaw) * side[1]) * obj.half[1])
        for sign in self.rng.permutation([-1, 1]):
            off = sign * side * (reach + 0.02 + self.rng.uniform(*RETRY_MISS))
            xy = center[:2] + off[:2]
            others = [o for o in self.w.objects.values() if o is not obj and self.w.object_pose(o)[0][2] < 0.5]
            if all(np.linalg.norm(xy - self.w.object_pose(o)[0][:2]) > 0.06 for o in others):
                return off
        return None

    def _recovery_start(self, ep: Episode, R, q_grasp, grip_open):
        """Put the arm 2-6 cm off the grasp pose (jaws open, touching nothing) before the episode starts.

        Returns (offset, arm joints) or None if no clear offset pose was found (the episode then runs normally)."""
        m, d = self.w.model, self.w.data
        center = grasp_point(self.w.object_pose(ep.target)[0], ep.target)
        p_grasp = site_target(center, R, _half_for(ep.target, R, self.w))
        arm_bodies = {m.geom_bodyid[g] for g in self.jaw_geoms + self.fixed_geoms}
        q_rest = d.qpos[:6].copy()
        for _ in range(10):
            off = self._draw_offset(ep.target, R, p_grasp)
            q, pos_err, rot_err = ik.solve(m, d, p_grasp + off, R, q_grasp, iters=200)
            if pos_err > 1e-3 or rot_err > 1e-2:
                continue
            d.qpos[:5], d.qpos[5] = q, grip_open
            mujoco.mj_forward(m, d)
            if not any(m.geom_bodyid[c.geom1] in arm_bodies or m.geom_bodyid[c.geom2] in arm_bodies
                       for c in d.contact[: d.ncon]):
                d.ctrl[:6] = d.qpos[:6]
                return off, q
        d.qpos[:6] = q_rest
        mujoco.mj_forward(m, d)
        return None

    def _near_bowl(self, qs, ep: Episode, margin: float = 0.01) -> bool:
        """Does the gripper come within `margin` of the bowl's collision shape anywhere along joints qs?"""
        if ep.bowl_xy is None:
            return False
        from sim.pickworld import BOWL

        m, s = self.w.model, self.scratch
        if not hasattr(self, "_bowl_geoms"):
            bowl = m.body("bowl").id
            self._bowl_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bowl and m.geom_contype[g]]
        s.qpos[:] = self.w.data.qpos
        for q in qs:
            s.qpos[:5] = q
            mujoco.mj_kinematics(m, s)
            for g in self.jaw_geoms + self.fixed_geoms:
                p = s.geom_xpos[g]
                if (np.linalg.norm(p[:2] - ep.bowl_xy) > BOWL["outer_radius"] + m.geom_rbound[g] + margin
                        or p[2] > BOWL["height"] + m.geom_rbound[g] + margin):
                    continue  # bounding sphere clear of the bowl: skip the exact check
                if any(mujoco.mj_geomDistance(m, s, g, b, margin, self._fr) < margin for b in self._bowl_geoms):
                    return True
        return False

    def _reach(self, q0, q_top, p_grasp, R, ep: Episode, steps: int) -> list[np.ndarray]:
        """Joint-space min-jerk to the approach pose. If that sweeps the gripper through the bowl, go up and over:
        rise straight up from the start, cross high to above the target, then down to the approach pose."""
        direct = [q0 + min_jerk(k / steps) * (q_top - q0) for k in range(1, steps + 1)]
        if not self._near_bowl(direct, ep):
            return direct
        from sim.pickworld import BOWL

        m, d = self.w.model, self.w.data
        z_safe = BOWL["height"] + 0.09
        p0, R0 = ik.site_pose(m, _kin(self.w, np.r_[q0, d.qpos[5]]))
        q_up, err_up, _ = ik.solve(m, d, np.r_[p0[:2], max(p0[2], z_safe)], R0, q0, iters=200)
        # Above the target as high as the arm can keep the gripper pointing down (far out it can't reach z_safe).
        _, q_over = self._trace_up(p_grasp, R, q_top, max(z_safe - p_grasp[2], 0.0))
        if err_up > 5e-3:
            raise RuntimeError("no reach path clear of the bowl")
        n1, n2 = steps // 4, steps // 2
        path = [q0 + min_jerk(k / n1) * (q_up - q0) for k in range(1, n1 + 1)]
        path += [q_up + min_jerk(k / (n2 - n1)) * (q_over - q_up) for k in range(1, n2 - n1 + 1)]
        path += [q_over + min_jerk(k / (steps - n2)) * (q_top - q_over) for k in range(1, steps - n2 + 1)]
        if self._near_bowl(path[n1:], ep):  # the straight rise may start near the bowl; the rest must clear it
            raise RuntimeError("no reach path clear of the bowl")
        return path

    def _site_xy(self, q) -> np.ndarray:
        d = _kin(self.w, np.r_[q, self.w.data.qpos[5]])
        return ik.site_pose(self.w.model, d)[0][:2]

    def run(self, ep: Episode, fps: float):
        """Yield (phase, label (6,), executed (6,)) per control step. The caller steps physics."""
        R, q_grasp, approach, first, pinch = self._grasp(ep.target, self.w.data.qpos[:5].copy())
        grip_open = min(first + self.open_margin, GRIP_OPEN_MAX)
        grip_close = max(pinch - self.squeeze, -0.17)
        # v5 recovery episodes start like the real ones: already near the block but 2-6 cm off, jaws open.
        rec = self._recovery_start(ep, R, q_grasp, grip_open) if self.recover and self.pace else None
        self.recovery_started = rec is not None
        label = self.w.data.ctrl[:6].copy()
        n = np.zeros(5)
        sigma = self.noise
        phases = list(PHASES)
        miss = self._miss_offset(ep.target, R) if self.retry else None
        if rec is not None:
            off, q_off = rec
            phases = [("idle", self.rng.uniform(0.3, 1.0)), ("recover", self.rng.uniform(*RECOVERY_TIME)),
                      ("close", 0.6), ("lift", 1.5), ("hold", 0.5)]
        elif miss is not None:  # the descend after the retry phases is the proper one
            phases[1:1] = list(RETRY_PHASES)
        elif self.offset > 0 or self.recover:
            t = self.rng.uniform(*RECOVERY_TIME) if self.recover else CORRECT_TIME
            phases.insert([ph for ph, _ in phases].index("descend") + 1, ("correct", t))
        if self.pace and rec is None:
            phases.insert(0, ("idle", self.rng.uniform(*IDLE_START)))
        self.retried = miss is not None

        for phase, duration in phases:
            # Re-plan from the object's current pose at each boundary.
            center = grasp_point(self.w.object_pose(ep.target)[0], ep.target)
            p_grasp = site_target(center, R, _half_for(ep.target, R, self.w))
            start = label.copy()
            steps = max(1, int(round(self._duration(phase, duration) * fps)))
            arm_exec = None  # executed arm targets before joint noise, where they differ from the labels
            if phase == "reach":
                q_grasp, *_ = ik.solve(self.w.model, self.w.data, p_grasp, R, q_grasp)
                _, q_top = self._trace_up(p_grasp, R, q_grasp, approach)
                arm = self._reach(start[:5], q_top, p_grasp, R, ep, steps)
                grip = grip_open
            elif phase in ("descend", "lift"):
                p0, _ = ik.site_pose(self.w.model, _kin(self.w, start))
                p1 = p_grasp if phase == "descend" else p0 + [0, 0, LIFT_HEIGHT]
                arm = self._line(p0, p1, R, start[:5], steps)
                grip = grip_open if phase == "descend" else grip_close
                if phase == "descend" and (self.offset > 0 or self.recover) and not self.retried:
                    off = self._draw_offset(ep.target, R, p_grasp)
                    arm_exec = self._line(p0, p_grasp + off, R, start[:5], steps)
            elif phase == "descend_miss":  # an honest miss, labelled as done (like a real teleop regrasp): the
                p0, _ = ik.site_pose(self.w.model, _kin(self.w, start))  # descent ends beside the block
                arm = self._line(p0, p_grasp + miss, R, start[:5], steps)
                grip = grip_open
            elif phase == "close_miss":  # the jaws close on nothing beside the block
                arm = [start[:5]] * steps
                grip = grip_close
            elif phase in ("reopen", "realign"):  # honest recovery from where the arm really is: labels = executed
                p0, _ = ik.site_pose(self.w.model, _kin(self.w, start))
                p1 = p0 + [0, 0, RETRY_RISE] if phase == "reopen" else p_grasp + [0, 0, RETRY_RISE]
                arm = self._line(p0, p1, R, start[:5], steps)
                grip = grip_open
            elif phase == "recover":  # slow honest correction, as a person does it: sideways first, then down
                p_mid = np.r_[p_grasp[:2], p_grasp[2] + off[2]]
                side = self._line(p_grasp + off, p_mid, R, q_off, steps // 2)
                arm = side + self._line(p_mid, p_grasp, R, side[-1], steps - steps // 2)
                grip = grip_open
            elif phase == "correct":  # labels hold the grasp pose; the arm gets there sideways first, then down
                p_mid = np.r_[p_grasp[:2], p_grasp[2] + off[2]]
                side = self._line(p_grasp + off, p_mid, R, q_off, steps // 2)
                arm_exec = side + self._line(p_mid, p_grasp, R, side[-1], steps - steps // 2)
                arm, grip = [start[:5]] * steps, grip_open
            elif phase == "idle":  # before the first move: everything still, as in the real episodes
                arm, grip = [start[:5]] * steps, start[5]
            else:  # close, hold: arm still
                arm = [start[:5]] * steps
                grip = grip_close

            for k in range(1, steps + 1):
                label = np.r_[arm[k - 1], start[5] + min_jerk(k / steps) * (grip - start[5])]
                if sigma > 0 and phase in NOISY_PHASES:
                    # Taper the noise over the descent so the jaws close near where planned (v5: not to zero).
                    floor = DESCEND_NOISE_FLOOR if self.pace else 0.0
                    scale = max(1 - k / steps, floor) if phase == "descend" else 1.0
                    n = self.corr * n + np.sqrt(1 - self.corr**2) * scale * sigma * self.rng.normal(size=5)
                else:
                    n *= self.corr
                executed = label.copy()
                if arm_exec is not None:
                    executed[:5] = arm_exec[k - 1]
                executed[:5] += n
                yield phase, label.copy(), executed
            if phase == "descend" and arm_exec is not None:
                q_off = arm_exec[-1]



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


# ----- place into the bowl (v3 "place" task) -----

PLACE_PHASES = (("carry", 2.0), ("lower", 1.0), ("release", 0.6), ("retreat", 1.0))
NOISY_PLACE_PHASES = ("carry", "lower")  # lower tapers to zero like descend
RIM_CLEARANCE = 0.02  # object bottom this far above the rim while carrying
DROP_HEIGHT = 0.012  # object bottom this far above the bowl floor at release
RELEASE_GRIP = 1.0  # rad, open enough to let any object go
PLACE_ROT_WEIGHT = 0.005  # above the bowl the gripper may tilt (a vertical gripper can't reach 10+ cm up)
PLACE_POS_TOL = 0.004


class PlaceExpert(PickExpert):
    """PickExpert's grasp and lift, then carry over the bowl, lower, open, and back off.

    Above the bowl only the position is held tightly: the wrist_flex limit keeps a vertical gripper
    below ~9 cm, so the carry lets the gripper tilt (10-30 deg) to clear the rim.
    """

    def _soft_line(self, p0, p1, R, q, steps):
        out = []
        for k in range(1, steps + 1):
            q, pos_err, _ = ik.solve(self.w.model, self.w.data, p0 + min_jerk(k / steps) * (p1 - p0), R, q,
                                     iters=150, rot_weight=PLACE_ROT_WEIGHT)
            if pos_err > PLACE_POS_TOL:
                raise RuntimeError(f"bowl unreachable ({1000 * pos_err:.0f} mm off)")
            out.append(q)
        return out

    def run(self, ep: Episode, fps: float):
        label = None
        R = None
        for phase, label, executed in super().run(ep, fps):
            yield phase, label, executed
        if ep.bowl_xy is None:
            return
        from sim.pickworld import BOWL

        obj = ep.target
        site, R = ik.site_pose(self.w.model, _kin(self.w, label))
        bottom = self.w.object_pose(obj)[0][2] - obj.half_height
        below = site[2] - bottom  # object bottom sits this far below the site while held
        z_carry = max(site[2], BOWL["height"] + RIM_CLEARANCE + below)
        drop = self.rng.uniform(*V5_DROP_HEIGHT) if self.pace else DROP_HEIGHT
        z_release = BOWL["base"] + drop + below
        p_above = np.r_[ep.bowl_xy, z_carry]
        p_release = np.r_[ep.bowl_xy, z_release]
        p_retreat = np.r_[ep.bowl_xy, self.rng.uniform(*V5_RETREAT_Z)] if self.pace else p_above
        targets = {"carry": (site, p_above), "lower": (p_above, p_release), "retreat": (p_release, p_retreat)}
        n = np.zeros(5)
        place_phases = list(PLACE_PHASES)
        if self.pace:
            place_phases.append(("idle_end", self.rng.uniform(*IDLE_END)))
        for phase, duration in place_phases:
            start = label.copy()
            steps = max(1, int(round(self._duration(phase, duration) * fps)))
            if phase in targets:
                arm = self._soft_line(*targets[phase], R, start[:5], steps)
            else:
                arm = [start[:5]] * steps
            grip = RELEASE_GRIP if phase in ("release", "retreat", "idle_end") else start[5]
            for k in range(1, steps + 1):
                label = np.r_[arm[k - 1], start[5] + min_jerk(k / steps) * (grip - start[5])]
                if self.noise > 0 and phase in NOISY_PLACE_PHASES:
                    scale = 1 - k / steps if phase == "lower" else 1.0
                    n = self.corr * n + np.sqrt(1 - self.corr**2) * scale * self.noise * self.rng.normal(size=5)
                else:
                    n *= self.corr
                executed = label.copy()
                executed[:5] += n
                yield phase, label.copy(), executed
