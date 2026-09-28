"""v2 pick world: varied objects, a wood table, visual jitter, and varied prompts.

The model holds a fixed pool of objects: every (colour, shape) pair, 5 x 3 = 15
free bodies. Each episode picks 3 with distinct colours, resizes them in place
(geom size, bounding volumes, mass), scatters them in front of the arm, and
parks the rest far out of view. Resizing the compiled model avoids recompiling
per episode.

Frames: robot base at the origin, +x forward, +y to the ROBOT's left, z up.
"Left"/"right" in prompts always mean the robot's left/right (+y / -y).

    world = PickWorld()
    ep = world.reset(rng)            # -> Episode(objects, target, prompt, category)
    world.object_pose(ep.target)     # privileged pose, for the expert only
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from sim import camera
from sim.tabletop import (
    CUBE_SOLREF,
    CUBE_SOLIMP,
    NOSLIP_ITERATIONS,
    SCENE_CAM,
    _lookat_xyaxes,
)

COLORS = {
    "red": (0.85, 0.15, 0.15, 1),
    "blue": (0.15, 0.35, 0.9, 1),
    "green": (0.15, 0.7, 0.25, 1),
    "yellow": (0.95, 0.8, 0.1, 1),
    "purple": (0.55, 0.2, 0.75, 1),
}
SHAPES = ("cube", "block", "cylinder")
NOUNS = {"cube": ("cube", "block"), "block": ("block", "brick"), "cylinder": ("cylinder", "can")}

GRASP_WIDTH = (0.020, 0.036)  # object width across the jaws (m)
DENSITY = 600.0  # kg/m^3, light wood/plastic
SPAWN_RADIUS = (0.15, 0.29)
SPAWN_ANGLE = (-0.7, 0.7)
MIN_SPACING = 0.075
PARK = np.array([3.0, 3.0])  # unused objects rest here, far out of every camera
HOME = np.array([0.0, -1.57, 1.57, 0.8, 0.0, 0.0])
FIXED_JAW_MESH = "wrist_roll_follower_so101_v1"
FINGER_CUT = -0.059  # along the grasp site's x: the fixed finger lies beyond this, the gripper housing behind it
# Steeper than v1 so the arm's rest pose doesn't hide objects near the base.
V2_SCENE_CAM_POS = (0.46, 0.0, 0.50)
V2_SCENE_CAM_LOOKAT = (0.2, 0.0, 0.0)

# Prompt templates. "{obj}" is filled with a description of the target.
TRAIN_TEMPLATES = (
    "pick up the {obj}", "grab the {obj}", "lift the {obj}", "get the {obj}",
    "pick the {obj} up", "please pick up the {obj}", "can you grab the {obj}",
    "could you lift the {obj}", "take the {obj}", "grab the {obj} for me",
    "go pick up the {obj}", "i want the {obj}", "lift up the {obj}", "get me the {obj}",
    "pick up the {obj} please", "can you get the {obj}",
)
HELDOUT_TEMPLATES = (  # eval only: phrasings the policy never saw
    "would you mind picking up the {obj}", "fetch the {obj}", "raise the {obj}",
    "hand me the {obj}",
)
SPATIAL = {  # phrase -> how to choose the target among the scene's objects
    "on your left": lambda xy: int(np.argmax(xy[:, 1])),
    "on your right": lambda xy: int(np.argmin(xy[:, 1])),
    "in the middle": lambda xy: int(np.argsort(xy[:, 1])[1]),
    "closest to you": lambda xy: int(np.argmin(np.linalg.norm(xy, axis=1))),
    "farthest from you": lambda xy: int(np.argmax(np.linalg.norm(xy, axis=1))),
}


@dataclass
class Obj:
    color: str
    shape: str
    body: int
    geom: int
    qadr: int
    half: np.ndarray  # geom half-extents: box (sx, sy, sz); cylinder (r, h, 0)

    @property
    def name(self) -> str:
        return f"{self.color}_{self.shape}"

    @property
    def half_height(self) -> float:
        return float(self.half[1] if self.shape == "cylinder" else self.half[2])

    def closing_half_widths(self) -> list[tuple[float, float]]:
        """(yaw offset of the closing axis, half-width along it) for each graspable direction."""
        if self.shape == "cylinder":
            return [(k * np.pi / 4, float(self.half[0])) for k in range(8)]
        sx, sy = float(self.half[0]), float(self.half[1])
        return [(0.0, sx), (np.pi / 2, sy), (np.pi, sx), (-np.pi / 2, sy)]


@dataclass
class Episode:
    objects: list[Obj]
    target: Obj
    prompt: str
    category: str  # "color", "color_shape", or "spatial"
    heldout_phrasing: bool


def _split_fixed_jaw(spec) -> None:
    """Collide the fixed jaw as two convex pieces, finger and housing, instead of one hull.

    MuJoCo collides a mesh as its convex hull. The gripper body's mesh is the fixed
    finger plus the housing around the gripper servo, so its hull fills the jaw gap
    with a wedge sloping ~22 deg from the fingertip up to the housing. Objects met
    that wedge at their top edge: it knocked them on the way down and pinched them
    by an edge, so they slipped out on lift. The real finger's inner face slopes
    ~6 deg. Cutting the mesh at the finger root gives two hulls close to the real part.
    """
    m = spec.compile()
    mesh = m.mesh(FIXED_JAW_MESH).id
    g = next(i for i in range(m.ngeom) if m.geom_dataid[i] == mesh and m.geom_contype[i])
    verts = m.mesh_vert[m.mesh_vertadr[mesh]: m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
    site = m.site("gripperframe").id
    assert m.site_bodyid[site] == m.geom_bodyid[g]
    Rg, Rs = np.zeros(9), np.zeros(9)
    mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
    mujoco.mju_quat2Mat(Rs, m.site_quat[site])
    x_site = (verts @ Rg.reshape(3, 3).T + m.geom_pos[g] - m.site_pos[site]) @ Rs.reshape(3, 3)[:, 0]

    body = spec.body("gripper")
    old = next(x for x in body.geoms if x.meshname == FIXED_JAW_MESH and x.contype)
    old.contype = old.conaffinity = 0
    for name, part in (("fixed_finger", verts[x_site > FINGER_CUT]), ("gripper_housing", verts[x_site <= FINGER_CUT])):
        spec.add_mesh(name=name, uservert=part.ravel().tolist())
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=m.geom_pos[g],
                      quat=m.geom_quat[g], group=3, contype=1, conaffinity=1, condim=old.condim,
                      friction=old.friction, solref=old.solref, solimp=old.solimp)


def _describe(obj: Obj, rng, with_shape: bool) -> str:
    if with_shape:
        return f"{obj.color} {rng.choice(NOUNS[obj.shape])}"
    return f"{obj.color} {rng.choice(('one', 'object', 'thing', *NOUNS[obj.shape]))}"


class PickWorld:
    def __init__(self):
        self.model = self._build().compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.objects: dict[str, Obj] = {}
        for color in COLORS:
            for shape in SHAPES:
                body = m.body(f"{color}_{shape}").id
                geom = m.geom(f"{color}_{shape}").id
                qadr = m.jnt_qposadr[m.body_jntadr[body]]
                self.objects[f"{color}_{shape}"] = Obj(color, shape, body, geom, qadr, m.geom_size[geom].copy())
        self._cam = m.camera(SCENE_CAM).id
        self._cam_pos0 = m.cam_pos[self._cam].copy()
        self._cam_quat0 = m.cam_quat[self._cam].copy()
        self._light_diffuse0 = m.light_diffuse.copy()
        self._light_pos0 = m.light_pos.copy()

    @staticmethod
    def _build():
        spec = camera.scene_spec(target_radius=None)
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.noslip_iterations = NOSLIP_ITERATIONS
        spec.worldbody.add_camera(name=SCENE_CAM, pos=V2_SCENE_CAM_POS,
                                  xyaxes=_lookat_xyaxes(V2_SCENE_CAM_POS, V2_SCENE_CAM_LOOKAT), fovy=55)
        # Wood-coloured table in place of the blue checkerboard floor: two close wood tones in large squares,
        # so the wrist camera still sees edges. Speckled wood grain made every frame ~4x larger to store.
        spec.add_texture(name="wood", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.58, 0.42, 0.26], rgb2=[0.53, 0.38, 0.23], width=512, height=512)
        wood = spec.add_material(name="wood", texrepeat=[8, 8], reflectance=0.05)
        wood.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "wood"
        spec.geom("floor").material = "wood"
        for color, rgba in COLORS.items():
            for i, shape in enumerate(SHAPES):
                name = f"{color}_{shape}"
                body = spec.worldbody.add_body(name=name, pos=[*(PARK + [0.1 * i, 0.1 * list(COLORS).index(color)]), 0.05])
                body.add_freejoint(name=name)
                gtype = mujoco.mjtGeom.mjGEOM_CYLINDER if shape == "cylinder" else mujoco.mjtGeom.mjGEOM_BOX
                size = [0.0125, 0.0125, 0] if shape == "cylinder" else [0.0125] * 3
                body.add_geom(name=name, type=gtype, size=size, rgba=rgba, mass=0.02, friction=[1.5, 0.01, 0.001],
                              condim=4, solref=CUBE_SOLREF, solimp=[*CUBE_SOLIMP, 0.5, 2])
        _split_fixed_jaw(spec)
        return spec

    # ----- per-episode randomisation -----

    def _resize(self, obj: Obj, half: np.ndarray) -> None:
        m, g, b = self.model, obj.geom, obj.body
        m.geom_size[g] = half
        if obj.shape == "cylinder":
            r, h = half[0], half[1]
            m.geom_rbound[g] = np.hypot(r, h)
            m.geom_aabb[g] = [0, 0, 0, r, r, h]
            mass = DENSITY * np.pi * r**2 * 2 * h
            inertia = [mass * (3 * r**2 + 4 * h**2) / 12] * 2 + [mass * r**2 / 2]
        else:
            m.geom_rbound[g] = np.linalg.norm(half)
            m.geom_aabb[g] = [0, 0, 0, *half]
            mass = DENSITY * 8 * np.prod(half)
            sx, sy, sz = 2 * half
            inertia = [mass * (sy**2 + sz**2) / 12, mass * (sx**2 + sz**2) / 12, mass * (sx**2 + sy**2) / 12]
        m.body_mass[b] = mass
        m.body_inertia[b] = inertia
        obj.half = np.asarray(half, float).copy()

    def _random_half(self, shape: str, rng) -> np.ndarray:
        w = rng.uniform(*GRASP_WIDTH) / 2  # half-width across the jaws
        if shape == "cube":
            return np.array([w, w, w])
        if shape == "block":  # longer footprint; grasped across the narrow side
            return np.array([w, w * rng.uniform(1.4, 1.9), w * rng.uniform(0.8, 1.3)])
        return np.array([w, w * rng.uniform(0.9, 1.6), 0.0])  # cylinder: radius, half-height

    def _jitter_visuals(self, rng) -> None:
        m = self.model
        m.cam_pos[self._cam] = self._cam_pos0 + rng.uniform(-0.015, 0.015, 3)
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, rng.normal(size=3) / np.sqrt(3), np.radians(rng.uniform(0, 2.0)))
        mujoco.mju_mulQuat(m.cam_quat[self._cam], q, self._cam_quat0)
        m.light_diffuse[:] = self._light_diffuse0 * rng.uniform(0.7, 1.2)
        m.light_pos[:] = self._light_pos0 + rng.uniform(-0.3, 0.3, self._light_pos0.shape)

    def reset(self, rng, n_objects: int = 3, heldout: bool = False, arm_noise: float = 0.15,
              category: str | None = None) -> Episode:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self._jitter_visuals(rng)

        colors = rng.choice(list(COLORS), size=n_objects, replace=False)
        chosen = [self.objects[f"{c}_{rng.choice(SHAPES)}"] for c in colors]
        for k, obj in enumerate(self.objects.values()):  # park everything first, invisible
            d.qpos[obj.qadr: obj.qadr + 7] = [*(PARK + [0.1 * (k % 5), 0.1 * (k // 5)]), 0.05, 1, 0, 0, 0]
            m.geom_rgba[obj.geom, 3] = 0.0

        placed = []
        for obj in chosen:
            m.geom_rgba[obj.geom, 3] = 1.0
            self._resize(obj, self._random_half(obj.shape, rng))
            for _ in range(200):
                r, a = rng.uniform(*SPAWN_RADIUS), rng.uniform(*SPAWN_ANGLE)
                xy = np.array([r * np.cos(a), r * np.sin(a)])
                if all(np.linalg.norm(xy - p) > MIN_SPACING for p in placed):
                    break
            placed.append(xy)
            yaw = rng.uniform(-np.pi, np.pi)
            d.qpos[obj.qadr: obj.qadr + 7] = [xy[0], xy[1], obj.half_height, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

        q = HOME + rng.uniform(-arm_noise, arm_noise, 6)
        q[5] = HOME[5]
        d.qpos[:6] = q
        d.ctrl[:6] = q
        mujoco.mj_forward(m, d)
        for _ in range(50):  # let objects settle
            mujoco.mj_step(m, d)
        d.ctrl[:6] = d.qpos[:6]

        category = category or str(rng.choice(["color", "color_shape", "spatial"], p=[0.35, 0.35, 0.3]))
        templates = HELDOUT_TEMPLATES if heldout else TRAIN_TEMPLATES
        template = str(rng.choice(templates))
        if category == "spatial":
            phrase = str(rng.choice(list(SPATIAL)))
            xy = np.array([self.object_pose(o)[0][:2] for o in chosen])
            target = chosen[SPATIAL[phrase](xy)]
            noun = str(rng.choice(("object", "one", "thing")))
            prompt = template.format(obj=f"{noun} {phrase}")
        else:
            target = chosen[int(rng.integers(n_objects))]
            prompt = template.format(obj=_describe(target, rng, with_shape=category == "color_shape"))
        return Episode(chosen, target, prompt, category, heldout)

    # ----- state queries -----

    def object_pose(self, obj: Obj):
        """(position (3,), yaw about z) — privileged; only the expert and the scorer use it."""
        R = self.data.xmat[obj.body].reshape(3, 3)
        return self.data.xpos[obj.body].copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    def lifted(self, ep: Episode, height: float = 0.04) -> bool:
        """Target raised `height` above its resting height, every other object still down."""
        z = self.object_pose(ep.target)[0][2]
        others_down = all(self.object_pose(o)[0][2] < o.half_height + 0.01 for o in ep.objects if o is not ep.target)
        return z > ep.target.half_height + height and others_down
