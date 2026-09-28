"""Tabletop pick scene: SO-101 with wrist + scene cameras and coloured cubes on the floor.

The arm base sits on the floor (z = 0), so the floor is the table. Cubes are
free bodies placed in front of the arm. `scene_cam` is the fixed workspace
camera; `gripper_cam` is the wrist camera from sim/camera.py.

    model = tabletop.load()
    data = mujoco.MjData(model)
    tabletop.reset(model, data, np.random.default_rng(0))
"""

from __future__ import annotations

import mujoco
import numpy as np

from sim import camera

COLORS = {
    "red": (0.85, 0.15, 0.15, 1),
    "blue": (0.15, 0.3, 0.85, 1),
    "green": (0.15, 0.7, 0.25, 1),
}
CUBE_HALF = 0.0125  # 2.5 cm cubes
CUBE_MASS = 0.02  # kg
SCENE_CAM = "scene_cam"

# Contact settings that let the position-controlled gripper hold a cube. With
# MuJoCo's defaults (solref 0.02) a 20 g cube is so compliant that the jaws
# squeeze straight through it. Stiffer cube contacts, elliptic friction cones
# and a few noslip iterations fix that.
CUBE_SOLREF = (0.004, 1.0)  # time constant must stay >= 2 * timestep
CUBE_SOLIMP = (0.95, 0.99, 0.001)
NOSLIP_ITERATIONS = 3

# Gripper commands (rad). Closing only just past the cube width sets a gentle
# squeeze: a position servo's force grows with (command - actual angle), and a
# full close (-0.17) crushes through the cube even with stiff contacts.
GRIPPER_OPEN = 0.7
GRIPPER_GRASP = 0.1

# Where cubes may spawn: annulus in front of the arm (base at the origin, +x forward).
SPAWN_RADIUS = (0.16, 0.28)
SPAWN_ANGLE = (-0.6, 0.6)  # rad either side of +x
MIN_SPACING = 0.06

# Arm rest pose: gripper up and back, out of the scene camera's view of the cubes.
HOME = np.array([0.0, -1.57, 1.57, 0.8, 0.0, 0.0])

# Scene camera: in front of the arm, above, looking back and down at the workspace.
SCENE_CAM_POS = (0.48, 0.0, 0.36)
SCENE_CAM_LOOKAT = (0.2, 0.0, 0.0)


def cube_name(color: str) -> str:
    return f"cube_{color}"


def _lookat_xyaxes(pos, target, up=(0, 0, 1)):
    """MuJoCo camera xyaxes looking from pos at target (camera looks along its -z)."""
    fwd = np.asarray(target, float) - np.asarray(pos, float)
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    return np.concatenate([x, y])


def scene_spec():
    spec = camera.scene_spec(target_radius=None)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = NOSLIP_ITERATIONS
    spec.worldbody.add_camera(
        name=SCENE_CAM,
        pos=SCENE_CAM_POS,
        xyaxes=_lookat_xyaxes(SCENE_CAM_POS, SCENE_CAM_LOOKAT),
        fovy=55,
    )
    for color, rgba in COLORS.items():
        body = spec.worldbody.add_body(name=cube_name(color), pos=[0.2, 0, CUBE_HALF])
        body.add_freejoint(name=cube_name(color))
        body.add_geom(
            name=cube_name(color),
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF] * 3,
            rgba=rgba,
            mass=CUBE_MASS,
            friction=[1.5, 0.01, 0.001],
            condim=4,
            solref=CUBE_SOLREF,
            solimp=[*CUBE_SOLIMP, 0.5, 2],
        )
    return spec


def load() -> mujoco.MjModel:
    return scene_spec().compile()


def cube_qpos_adr(model, color: str) -> int:
    return model.jnt_qposadr[model.joint(cube_name(color)).id]


def cube_pose(model, data, color: str):
    """(position (3,), yaw about z) of a cube."""
    b = model.body(cube_name(color)).id
    R = data.xmat[b].reshape(3, 3)
    return data.xpos[b].copy(), float(np.arctan2(R[1, 0], R[0, 0]))


def reset(model, data, rng: np.random.Generator, arm_noise: float = 0.05) -> dict:
    """Arm near HOME, cubes at random non-overlapping spots with random yaw.

    Returns {color: (x, y, yaw)} of the placements.
    """
    mujoco.mj_resetData(model, data)
    q = HOME + rng.uniform(-arm_noise, arm_noise, size=6)
    q[5] = HOME[5]
    data.qpos[:6] = q
    data.ctrl[:6] = q

    placed = {}
    for color in COLORS:
        for _ in range(100):
            r = rng.uniform(*SPAWN_RADIUS)
            a = rng.uniform(*SPAWN_ANGLE)
            xy = np.array([r * np.cos(a), r * np.sin(a)])
            if all(np.linalg.norm(xy - np.array(p[:2])) > MIN_SPACING for p in placed.values()):
                break
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        adr = cube_qpos_adr(model, color)
        data.qpos[adr : adr + 3] = [xy[0], xy[1], CUBE_HALF]
        data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        placed[color] = (xy[0], xy[1], yaw)
    mujoco.mj_forward(model, data)
    return placed
