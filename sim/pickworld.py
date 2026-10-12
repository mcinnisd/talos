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

# v3: David's wooden building-block set (Amazon listing dimensions, 2026-10-11). Four colours; three shapes whose
# grasp width is 1 1/8 in (28.6 mm). The cylinder (rolls; expert 16/23), arch, half-round and thin plank are left
# out of this experiment; "log" stays defined in V3_HALF / V3_NOUNS for later tasks.
V3_COLORS = {
    "red": (0.86, 0.13, 0.12, 1),
    "blue": (0.13, 0.52, 0.86, 1),
    "green": (0.16, 0.62, 0.26, 1),
    "yellow": (0.98, 0.84, 0.10, 1),
}
V3_SHAPES = ("cube", "brick", "triangle")  # "log" (lying cylinder) modelled but left out of the experiment (2026-10-11)
INCH = 0.0254
V3_HALF = {  # nominal box half-extents (x along the length, y across the jaws, z up), m
    "cube": np.array([1.125, 1.125, 1.125]) * INCH / 2,
    "brick": np.array([2.375, 1.125, 1.125]) * INCH / 2,
    "log": np.array([2.375, 1.125, 1.125]) * INCH / 2,  # cylinder lying on its side, axis along x
    "triangle": np.array([1.625, 1.125, 0.78]) * INCH / 2,  # roof prism: 1 5/8 base, 1 1/8 sides, 1 1/8 deep
}
V3_SIZE_JITTER = 0.04  # +-4 %: the real blocks are uniform; a little variation for robustness
V3_NOUNS = {"cube": ("cube", "block", "square"), "brick": ("brick", "rectangle", "long block"),
            "log": ("cylinder", "log", "round block"), "triangle": ("triangle", "roof", "triangle block")}

GRASP_WIDTH = (0.020, 0.036)  # object width across the jaws (m)
DENSITY = 600.0  # kg/m^3, light wood/plastic
SPAWN_RADIUS = (0.15, 0.29)
SPAWN_ANGLE = (-0.7, 0.7)
V3_SPAWN_ANGLE = (-0.6, 1.3)  # the real scene camera looks toward the robot's left (+y); the view clips the right
MIN_SPACING = 0.075
PARK = np.array([3.0, 3.0])  # unused objects rest here, far out of every camera
HOME = np.array([0.0, -1.57, 1.57, 0.8, 0.0, 0.0])
FIXED_JAW_MESH = "wrist_roll_follower_so101_v1"
FINGER_CUT = -0.059  # along the grasp site's x: the fixed finger lies beyond this, the gripper housing behind it
# Steeper than v1 so the arm's rest pose doesn't hide objects near the base.
V2_SCENE_CAM_POS = (0.46, 0.0, 0.50)
V2_SCENE_CAM_LOOKAT = (0.2, 0.0, 0.0)
# v3: the real cameras, from scripts/calibrate_cameras.py run1 (docs/calibration/cameras_run1_2026-10-10.json).
# Real 640x480 frames are centre-cropped to 480x480 before resizing to 224, so the square sim render
# uses the real vertical field of view.
V3_SCENE_CAM_POS = (0.2428, 0.1071, 0.7208)
V3_SCENE_CAM_QUAT = (-0.0504, -0.0018, -0.0541, 0.9973)  # full rotation incl. roll; a look-at would flip the image
V3_SCENE_CAM_LOOKAT = (0.241, 0.185, 0.0)  # where its optical axis meets the table (for reference)
V3_SCENE_CAM_FOVY = 37.1
V3_WRIST_CAM_POS = (-0.0076, -0.0037, 0.0021)  # in the wrist_camera body, from the hand-eye calibration
V3_WRIST_CAM_QUAT = (0.0278, 0.9978, -0.0263, -0.0541)
V3_WRIST_CAM_FOVY = 44.4
# v3 looks: the real arm is black PLA with a cream wrist-camera mount; the real desk is dark walnut, which the
# scene camera sees as grey-brown (0.42, 0.43, 0.40) in daylight and warmer under a lamp. Sampled from the
# scene camera 2026-10-11. Per episode the table tint and the light colour/intensity are randomised to cover
# the deliberately varied real lighting.
V3_ARM_RGBA = (0.09, 0.10, 0.11, 1)
V3_CAM_MOUNT_RGBA = (0.88, 0.85, 0.76, 1)
V3_TABLE_RGB = ((0.34, 0.33, 0.30), (0.31, 0.30, 0.27))  # two close tones (the real desk has no checker)
# One "colour temperature" draw per episode, interpolating cool daylight -> warm lamp, applied to the table
# tint and the light colour together (independent channels gave pink and green tables).
V3_COOL, V3_WARM = np.array([0.95, 1.0, 1.04]), np.array([1.12, 0.98, 0.82])
V3_LIGHT = {"intensity": (0.45, 0.8), "ambient": (0.0, 0.08)}
V3_CAM_JITTER = (0.03, 3.0)  # scene camera: +-3 cm per axis, up to 3 deg; covers calibration error
V3_VISIBLE_MARGIN = 0.1  # objects spawn only where the scene camera sees them, this far inside the square crop

# Bowl for the place task (v3): David's handmade bowl, measured 2026-10-10: 6.25 in across, 2 in tall,
# 1.5 in deep inside (so a ~0.5 in base). Wall thickness not measured yet (8 mm assumed). Collision is a base
# disc plus a ring of wall boxes, because MuJoCo collides a mesh as its convex hull (a solid lump, not a bowl).
BOWL = {"outer_radius": 0.0794, "height": 0.0508, "wall": 0.008, "base": 0.0127, "segments": 24,
        "rgba": (0.05, 0.05, 0.06, 1)}
# Glaze (David's photos, 2026-10-11): outside and rim glossy black; inside split by two roughly parallel
# diagonal lines into glossy black (~1/3), speckled light blue (~1/4) and matte off-white (the rest), with the
# rim white on the white side. Coordinate u runs across the split lines, in units of the inner radius.
BOWL_GLAZE = {  # name: (rgb, specular, shininess, speckle), u range
    "black": ((0.05, 0.05, 0.06), 0.9, 0.9, 0.0, (-1.0, -0.3)),
    "blue": ((0.58, 0.65, 0.77), 0.5, 0.6, 0.15, (-0.3, 0.1)),
    "white": ((0.80, 0.79, 0.74), 0.1, 0.1, 0.03, (0.1, 1.0)),
}
BOWL_SPAWN_RADIUS = (0.19, 0.27)  # bowl centre from the base: clear of the shoulder, reachable from above
BOWL_CLEARANCE = 0.06  # rim-to-object gap at spawn: the open jaws hit the wall below ~5 cm
BOWL_PARK = np.array([3.0, -3.0, 0.0])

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
PLACE_TRAIN_TEMPLATES = (
    "put the {obj} in the bowl", "place the {obj} in the bowl", "drop the {obj} in the bowl",
    "move the {obj} into the bowl", "put the {obj} into the bowl", "pick up the {obj} and put it in the bowl",
    "can you put the {obj} in the bowl", "please put the {obj} in the bowl", "the {obj} goes in the bowl",
    "place the {obj} into the bowl please", "get the {obj} into the bowl", "toss the {obj} in the bowl",
)
PLACE_HELDOUT_TEMPLATES = (
    "would you mind putting the {obj} in the bowl", "drop the {obj} into the dish", "stash the {obj} in the bowl",
    "load the {obj} into the bowl",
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
        if self.shape in ("log", "triangle"):  # v3: only across the 1 1/8 in depth
            return [(np.pi / 2, float(self.half[1])), (-np.pi / 2, float(self.half[1]))]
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
    task: str = "lift"  # "lift" or "place" (into the bowl)
    bowl_xy: np.ndarray | None = None


def _glaze(u: float) -> str:
    u = float(np.clip(u, -1.0, 1.0))
    return next(k for k, g in BOWL_GLAZE.items() if g[4][0] <= u <= g[4][1] + 1e-9)


def _add_bowl(spec) -> None:
    """Static bowl body (moved per episode via model.body_pos): base disc + ring of wall boxes for collision, all
    glossy black like the outside, plus thin visual-only overlays that paint the inside with the three glazes."""
    b = BOWL
    body = spec.worldbody.add_body(name="bowl", pos=BOWL_PARK.tolist())
    for name, (rgb, specular, shininess, speckle, _) in BOWL_GLAZE.items():
        mat = spec.add_material(name=f"glaze_{name}", specular=specular, shininess=shininess,
                                reflectance=0.1 if name == "black" else 0.0)
        if speckle:  # fine dark specks, as on the real glaze
            spec.add_texture(name=f"glaze_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D,
                             builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, mark=mujoco.mjtMark.mjMARK_RANDOM,
                             random=speckle, rgb1=list(rgb), rgb2=list(rgb),
                             markrgb=[0.25, 0.25, 0.28], width=256, height=256)
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"glaze_{name}"
            mat.texrepeat = [2, 2]
        else:
            mat.rgba = [*rgb, 1]
    black = "glaze_black"
    paint = dict(contype=0, conaffinity=0, mass=0, density=0)
    r_mid = b["outer_radius"] - b["wall"] / 2
    r_in = b["outer_radius"] - b["wall"]
    body.add_geom(name="bowl_base", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[b["outer_radius"], b["base"] / 2, 0],
                  pos=[0, 0, b["base"] / 2], material=black, friction=[1.0, 0.01, 0.001])
    # Inside floor: 3 mm strips across u, each as long as the chord through the middle of the wall, so their ends
    # hide inside the wall. Tops sit 0.2 mm above the collision floor.
    strip = 0.003
    for i, u0 in enumerate(np.arange(-r_mid, r_mid, strip)):
        uc = min(u0 + strip / 2, r_mid - 1e-4)
        half_len = np.sqrt(max(r_mid**2 - uc**2, 0.0))
        if half_len < 1e-3:
            continue
        body.add_geom(name=f"bowl_floor{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[strip / 2 * 1.02, half_len, 0.0004],
                      pos=[uc, 0, b["base"] - 0.0002], material=f"glaze_{_glaze(uc / r_in)}", **paint)
    n = b["segments"]
    seg_half = np.pi * b["outer_radius"] / n * 1.05  # slight overlap so blocks can't slip between segments
    for k in range(n):
        a = 2 * np.pi * k / n
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, [0, 0, 1], a)
        c, s_ = np.cos(a), np.sin(a)
        body.add_geom(name=f"bowl_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[b["wall"] / 2, seg_half, b["height"] / 2],
                      pos=[r_mid * c, r_mid * s_, b["height"] / 2], quat=q.tolist(),
                      material=black, friction=[1.0, 0.01, 0.001])
        glaze = _glaze(c)
        inner_half = np.pi * r_in / n * 1.05
        body.add_geom(name=f"bowl_inner{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[0.0004, inner_half, (b["height"] - b["base"]) / 2 - 0.001],
                      pos=[(r_in - 0.0003) * c, (r_in - 0.0003) * s_, (b["height"] + b["base"]) / 2 - 0.001],
                      quat=q.tolist(), material=f"glaze_{glaze}", **paint)
        if glaze == "white":  # the rim is white on the white side
            body.add_geom(name=f"bowl_rim{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[b["wall"] / 2, seg_half, 0.0004], pos=[r_mid * c, r_mid * s_, b["height"] + 0.0002],
                          quat=q.tolist(), material="glaze_white", **paint)


def _add_v3_objects(spec) -> None:
    """The wooden blocks, one free body per (colour, shape), parked out of view until an episode uses them."""
    hx, hy, hz = V3_HALF["triangle"]
    # Roof prism: triangular cross-section in x-z (base 2hx, apex height 2hz), extruded 2hy along y; centred so the
    # body origin sits at mid-height like the boxes (qpos z = half_height puts it on the table).
    verts = [[x, y, z] for y in (-hy, hy) for x, z in ((-hx, -hz), (hx, -hz), (0.0, hz))]
    spec.add_mesh(name="v3_triangle", uservert=np.ravel(verts).tolist())
    q_log = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q_log, [0, 1, 0], np.pi / 2)  # cylinder axis z -> x
    for ci, (color, rgba) in enumerate(V3_COLORS.items()):
        for i, shape in enumerate(V3_SHAPES):
            name = f"{color}_{shape}"
            body = spec.worldbody.add_body(name=name, pos=[*(PARK + [0.1 * i, 0.1 * ci]), 0.05])
            body.add_freejoint(name=name)
            h = V3_HALF[shape]
            common = dict(name=name, rgba=rgba, friction=[1.2, 0.01, 0.001], condim=4,
                          solref=CUBE_SOLREF, solimp=[*CUBE_SOLIMP, 0.5, 2])
            if shape == "log":  # rolling friction (condim 6): a pinched cylinder otherwise rolls out of the jaws
                common.update(condim=6, friction=[1.5, 0.02, 0.004])  # (17/30 -> 20/30 expert places, logs only)
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[h[1], h[0], 0], quat=q_log.tolist(), **common)
            elif shape == "triangle":
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="v3_triangle", **common)
            else:
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=h.tolist(), **common)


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


def _describe(obj: Obj, rng, with_shape: bool, nouns: dict = NOUNS) -> str:
    if with_shape:
        return f"{obj.color} {rng.choice(nouns[obj.shape])}"
    return f"{obj.color} {rng.choice(('one', 'object', 'thing', *nouns[obj.shape]))}"


class PickWorld:
    """version "v2": the original sim cameras. "v3": the real cameras (calibrated pose, fov) with more jitter,
    and objects spawned only inside the scene camera's view."""

    def __init__(self, version: str = "v2", task: str = "lift"):
        assert version in ("v2", "v3"), version
        assert task in ("lift", "place"), task
        self.version, self.task = version, task
        self.colors, self.shapes = (V3_COLORS, V3_SHAPES) if version == "v3" else (COLORS, SHAPES)
        self.nouns = V3_NOUNS if version == "v3" else NOUNS
        self.model = self._build(version, bowl=task == "place").compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.objects: dict[str, Obj] = {}
        for color in self.colors:
            for shape in self.shapes:
                body = m.body(f"{color}_{shape}").id
                geom = m.geom(f"{color}_{shape}").id
                qadr = m.jnt_qposadr[m.body_jntadr[body]]
                half = V3_HALF[shape].copy() if version == "v3" else m.geom_size[geom].copy()
                self.objects[f"{color}_{shape}"] = Obj(color, shape, body, geom, qadr, half)
        self._cam = m.camera(SCENE_CAM).id
        self._cam_pos0 = m.cam_pos[self._cam].copy()
        self._cam_quat0 = m.cam_quat[self._cam].copy()
        self._bowl = m.body("bowl").id if task == "place" else None
        self._light_diffuse0 = m.light_diffuse.copy()
        self._wood = m.material("wood").id
        self._wood_rgba0 = m.mat_rgba[self._wood].copy()
        self._light_pos0 = m.light_pos.copy()

    @staticmethod
    def _build(version: str = "v2", bowl: bool = False):
        spec = camera.scene_spec(target_radius=None)
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.noslip_iterations = NOSLIP_ITERATIONS
        if version == "v3":
            spec.worldbody.add_camera(name=SCENE_CAM, pos=V3_SCENE_CAM_POS, quat=V3_SCENE_CAM_QUAT,
                                      fovy=V3_SCENE_CAM_FOVY)
            wrist = spec.camera(camera.CAMERA)
            wrist.pos, wrist.quat, wrist.fovy = V3_WRIST_CAM_POS, V3_WRIST_CAM_QUAT, V3_WRIST_CAM_FOVY
        else:
            spec.worldbody.add_camera(name=SCENE_CAM, pos=V2_SCENE_CAM_POS,
                                      xyaxes=_lookat_xyaxes(V2_SCENE_CAM_POS, V2_SCENE_CAM_LOOKAT), fovy=55)
        # Wood-coloured table in place of the blue checkerboard floor: two close wood tones in large squares,
        # so the wrist camera still sees edges. Speckled wood grain made every frame ~4x larger to store.
        rgb1, rgb2 = V3_TABLE_RGB if version == "v3" else ((0.58, 0.42, 0.26), (0.53, 0.38, 0.23))
        spec.add_texture(name="wood", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=list(rgb1), rgb2=list(rgb2), width=512, height=512)
        wood = spec.add_material(name="wood", texrepeat=[8, 8], reflectance=0.05)
        wood.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "wood"
        spec.geom("floor").material = "wood"
        if version == "v3":
            _add_v3_objects(spec)
        for color, rgba in (COLORS.items() if version != "v3" else ()):
            for i, shape in enumerate(SHAPES):
                name = f"{color}_{shape}"
                body = spec.worldbody.add_body(name=name, pos=[*(PARK + [0.1 * i, 0.1 * list(COLORS).index(color)]), 0.05])
                body.add_freejoint(name=name)
                gtype = mujoco.mjtGeom.mjGEOM_CYLINDER if shape == "cylinder" else mujoco.mjtGeom.mjGEOM_BOX
                size = [0.0125, 0.0125, 0] if shape == "cylinder" else [0.0125] * 3
                body.add_geom(name=name, type=gtype, size=size, rgba=rgba, mass=0.02, friction=[1.5, 0.01, 0.001],
                              condim=4, solref=CUBE_SOLREF, solimp=[*CUBE_SOLIMP, 0.5, 2])
        if version == "v3":  # the real arm's colours instead of the upstream yellow
            for mat in spec.materials:
                if mat.name.startswith("wrist_camera"):
                    mat.rgba = V3_CAM_MOUNT_RGBA
                elif mat.name.endswith("_material"):
                    mat.rgba = V3_ARM_RGBA
        if bowl:
            _add_bowl(spec)
        _split_fixed_jaw(spec)
        return spec

    # ----- per-episode randomisation -----

    def _resize(self, obj: Obj, half: np.ndarray) -> None:
        if self.version == "v3":
            return self._resize_v3(obj, half)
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

    def _resize_v3(self, obj: Obj, half: np.ndarray) -> None:
        """v3 objects: `half` is the box half-extent triple (x length, y across, z up) for every shape."""
        m, g, b = self.model, obj.geom, obj.body
        hx, hy, hz = half
        if obj.shape == "log":  # cylinder geom along its own z, rotated to lie along x
            m.geom_size[g] = [hy, hx, 0]
            m.geom_rbound[g] = np.hypot(hy, hx)
            m.geom_aabb[g] = [0, 0, 0, hy, hy, hx]
            mass = DENSITY * np.pi * hy**2 * 2 * hx
            inertia = [mass * hy**2 / 2] + [mass * (3 * hy**2 + 4 * hx**2) / 12] * 2
        elif obj.shape == "triangle":  # fixed mesh: no resizing, nominal size only
            mass = DENSITY * 0.5 * (2 * hx) * (2 * hz) * (2 * hy)
            inertia = [mass * (4 * hy**2 + 4 * hz**2) / 12, mass * (4 * hx**2 + 4 * hz**2) / 12,
                       mass * (4 * hx**2 + 4 * hy**2) / 12]
            half = V3_HALF["triangle"]
        else:
            m.geom_size[g] = half
            m.geom_rbound[g] = np.linalg.norm(half)
            m.geom_aabb[g] = [0, 0, 0, *half]
            mass = DENSITY * 8 * np.prod(half)
            sx, sy, sz = 2 * np.asarray(half)
            inertia = [mass * (sy**2 + sz**2) / 12, mass * (sx**2 + sz**2) / 12, mass * (sx**2 + sy**2) / 12]
        m.body_mass[b] = mass
        m.body_inertia[b] = inertia
        obj.half = np.asarray(half, float).copy()

    def _random_half(self, shape: str, rng) -> np.ndarray:
        if self.version == "v3":
            if shape == "triangle":
                return V3_HALF[shape].copy()
            if shape == "cube":
                return V3_HALF[shape] * rng.uniform(1 - V3_SIZE_JITTER, 1 + V3_SIZE_JITTER)
            return V3_HALF[shape] * rng.uniform(1 - V3_SIZE_JITTER, 1 + V3_SIZE_JITTER, 3)
        w = rng.uniform(*GRASP_WIDTH) / 2  # half-width across the jaws
        if shape == "cube":
            return np.array([w, w, w])
        if shape == "block":  # longer footprint; grasped across the narrow side
            return np.array([w, w * rng.uniform(1.4, 1.9), w * rng.uniform(0.8, 1.3)])
        return np.array([w, w * rng.uniform(0.9, 1.6), 0.0])  # cylinder: radius, half-height

    def _jitter_visuals(self, rng) -> None:
        m = self.model
        dpos, ddeg = V3_CAM_JITTER if self.version == "v3" else (0.015, 2.0)
        m.cam_pos[self._cam] = self._cam_pos0 + rng.uniform(-dpos, dpos, 3)
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, rng.normal(size=3) / np.sqrt(3), np.radians(rng.uniform(0, ddeg)))
        mujoco.mju_mulQuat(m.cam_quat[self._cam], q, self._cam_quat0)
        if self.version == "v3":
            L = V3_LIGHT
            tint = V3_COOL + rng.uniform() * (V3_WARM - V3_COOL)
            m.light_diffuse[:] = self._light_diffuse0 * rng.uniform(*L["intensity"]) * tint
            m.light_ambient[:] = rng.uniform(*L["ambient"])
            m.mat_rgba[self._wood, :3] = self._wood_rgba0[:3] * tint * rng.uniform(0.9, 1.1)
        else:
            m.light_diffuse[:] = self._light_diffuse0 * rng.uniform(0.7, 1.2)
        m.light_pos[:] = self._light_pos0 + rng.uniform(-0.3, 0.3, self._light_pos0.shape)

    def reset(self, rng, n_objects: int = 3, heldout: bool = False, arm_noise: float = 0.15,
              category: str | None = None) -> Episode:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self._jitter_visuals(rng)

        colors = rng.choice(list(self.colors), size=n_objects, replace=False)
        chosen = [self.objects[f"{c}_{rng.choice(self.shapes)}"] for c in colors]
        for k, obj in enumerate(self.objects.values()):  # park everything first, invisible
            d.qpos[obj.qadr: obj.qadr + 7] = [*(PARK + [0.1 * (k % 5), 0.1 * (k // 5)]), 0.05, 1, 0, 0, 0]
            m.geom_rgba[obj.geom, 3] = 0.0

        if self._bowl is None:  # v2 / v3 lift: the original v2 RNG order, so v2 eval layouts (seed 1000+) stay put
            placed = []
            angles = V3_SPAWN_ANGLE if self.version == "v3" else SPAWN_ANGLE
            for obj in chosen:
                m.geom_rgba[obj.geom, 3] = 1.0
                self._resize(obj, self._random_half(obj.shape, rng))
                for _ in range(200):
                    r, a = rng.uniform(*SPAWN_RADIUS), rng.uniform(*angles)
                    xy = np.array([r * np.cos(a), r * np.sin(a)])
                    if all(np.linalg.norm(xy - p) > MIN_SPACING for p in placed) and self.in_scene_view(xy):
                        break
                placed.append(xy)
                yaw = rng.uniform(-np.pi, np.pi)
                d.qpos[obj.qadr: obj.qadr + 7] = [xy[0], xy[1], obj.half_height, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            q = HOME + rng.uniform(-arm_noise, arm_noise, 6)
            q[5] = HOME[5]
            bowl_xy = None
        else:  # place: redraw the whole layout until it fits and nothing starts touching the bowl
            for obj in chosen:
                m.geom_rgba[obj.geom, 3] = 1.0
                self._resize(obj, self._random_half(obj.shape, rng))
            q = HOME + rng.uniform(-arm_noise, arm_noise, 6)
            q[5] = HOME[5]
            for _ in range(100):
                layout = self._layout(chosen, rng)
                if layout is None:
                    continue
                bowl_xy, positions = layout
                m.body_pos[self._bowl] = [*bowl_xy, 0.0]
                for obj, xy in zip(chosen, positions):
                    yaw = rng.uniform(-np.pi, np.pi)
                    d.qpos[obj.qadr: obj.qadr + 7] = [xy[0], xy[1], obj.half_height, np.cos(yaw / 2), 0, 0,
                                                      np.sin(yaw / 2)]
                d.qpos[:6] = q
                if not self._bowl_touched():
                    break
            else:
                raise RuntimeError("could not fit the bowl and objects in view")
        d.qpos[:6] = q
        d.ctrl[:6] = q
        mujoco.mj_forward(m, d)
        for _ in range(50):  # let objects settle
            mujoco.mj_step(m, d)
        d.ctrl[:6] = d.qpos[:6]

        category = category or str(rng.choice(["color", "color_shape", "spatial"], p=[0.35, 0.35, 0.3]))
        if self.task == "place":
            templates = PLACE_HELDOUT_TEMPLATES if heldout else PLACE_TRAIN_TEMPLATES
        else:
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
            prompt = template.format(obj=_describe(target, rng, with_shape=category == "color_shape", nouns=self.nouns))
        if self._bowl is not None:  # glaze faces any way; drawn last so the layout and prompt streams are unchanged
            yaw = rng.uniform(-np.pi, np.pi)
            m.body_quat[self._bowl] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            mujoco.mj_forward(m, d)
        return Episode(chosen, target, prompt, category, heldout, self.task, bowl_xy)

    def _bowl_touched(self) -> bool:
        """Start-pose clash: anything but the floor touching the bowl, or the arm touching an object."""
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        floor = m.geom("floor").id
        objects = {o.body for o in self.objects.values()}
        for c in d.contact[: d.ncon]:
            if floor in (c.geom1, c.geom2):
                continue
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 == self._bowl) != (b2 == self._bowl):
                return True
            if (b1 in objects) != (b2 in objects) and self._bowl not in (b1, b2):  # arm on an object
                return True
        return False

    def _layout(self, chosen, rng, tries: int = 60):
        """(bowl xy or None, [object xy]) with every object in view, spaced, and clear of the bowl; None if stuck."""
        angles = V3_SPAWN_ANGLE if self.version == "v3" else SPAWN_ANGLE
        bowl_xy = None
        if self._bowl is not None:
            r, a = rng.uniform(*BOWL_SPAWN_RADIUS), rng.uniform(*angles)
            bowl_xy = np.array([r * np.cos(a), r * np.sin(a)])
            if not self.in_scene_view(bowl_xy, margin=V3_VISIBLE_MARGIN + 0.05):
                return None
        placed = []
        for obj in chosen:
            for _ in range(tries):
                r, a = rng.uniform(*SPAWN_RADIUS), rng.uniform(*angles)
                xy = np.array([r * np.cos(a), r * np.sin(a)])
                clear = bowl_xy is None or (np.linalg.norm(xy - bowl_xy)
                                            > BOWL["outer_radius"] + BOWL_CLEARANCE + np.linalg.norm(obj.half[:2]))
                if clear and self.in_scene_view(xy) and all(np.linalg.norm(xy - p) > MIN_SPACING for p in placed):
                    placed.append(xy)
                    break
            else:
                return None
        return bowl_xy, placed

    def in_scene_view(self, xy, margin: float = V3_VISIBLE_MARGIN) -> bool:
        """v3: is table point xy inside the nominal scene camera's square view (with `margin`)? v2: always."""
        if self.version != "v3":
            return True
        m = self.model
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self._cam_quat0)
        p = R.reshape(3, 3).T @ (np.array([xy[0], xy[1], 0.0]) - self._cam_pos0)  # camera frame, looks down -z
        if p[2] >= 0:
            return False
        half = np.tan(np.radians(m.cam_fovy[self._cam]) / 2) * (1 - margin)
        return abs(p[0] / -p[2]) < half and abs(p[1] / -p[2]) < half

    # ----- state queries -----

    def object_pose(self, obj: Obj):
        """(position (3,), yaw about z) — privileged; only the expert and the scorer use it."""
        R = self.data.xmat[obj.body].reshape(3, 3)
        return self.data.xpos[obj.body].copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    def in_bowl(self, ep: Episode) -> bool:
        """Target resting inside the bowl (centre within the inner radius, below the rim), others still out."""
        if ep.bowl_xy is None:
            return False
        inner = BOWL["outer_radius"] - BOWL["wall"]

        def inside(o):
            p = self.object_pose(o)[0]
            return np.linalg.norm(p[:2] - ep.bowl_xy) < inner - 0.005 and p[2] < BOWL["height"]

        others_out = all(not inside(o) and self.object_pose(o)[0][2] < o.half_height + 0.01
                         for o in ep.objects if o is not ep.target)
        return inside(ep.target) and others_out

    def success(self, ep: Episode) -> bool:
        return self.in_bowl(ep) if ep.task == "place" else self.lifted(ep)

    def lifted(self, ep: Episode, height: float = 0.04) -> bool:
        """Target raised `height` above its resting height, every other object still down."""
        z = self.object_pose(ep.target)[0][2]
        others_down = all(self.object_pose(o)[0][2] < o.half_height + 0.01 for o in ep.objects if o is not ep.target)
        return z > ep.target.half_height + height and others_down
