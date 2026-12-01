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
# Grip realism (review 2026-10-11). MuJoCo uses the larger friction of a contact pair, so blocks, jaws, table and
# bowl all get ~0.5 (wood on PLA / wood / glaze is ~0.3-0.6; it was 1.2-1.5, so grasps were too forgiving).
# The real gripper servo (STS3215, 7.4 V, ~1.9 N m stall) runs with LeRobot's 50 % torque limit, so ~1 N m
# (upstream model: 3.35 N m). Jaw contacts use the blocks' stiff solref so the jaws don't sink 4-7 mm in.
V3_FRICTION = 0.5
# v3 RNG streams: recording draws layouts from [RECORD_STREAM, seed, worker, try], evals from
# [EVAL_STREAM, seed, episode, retry], so no recorded layout can ever be an eval layout, whatever the seeds.
RECORD_STREAM, EVAL_STREAM = 7001, 7002
V3_GRIP_TORQUE = 1.0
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
# v5: the real arm's folded rest pose, jaws closed: mean of real_lamp1 first frames (eps 2/3/5/7, sim degrees:
# pan 0.9-5.1, lift -104 (the real hard stop), elbow 84.5-88.8, wrist_flex 60.8-68.0, roll -5.0..-0.2).
# The wrist camera looks steeply down at the desk from ~4 cm up. Real episodes all start here, so start noise is small.
V5_REST = np.radians([3.2, -104.0, 85.9, 65.5, -3.4, 2.5])
V5_LIFT_MIN = np.radians(-105.0)  # sim shoulder_lift limit widened from -100 deg to reach the real rest stop
V5_REST_NOISE = 0.05  # rad per arm joint
# "wide" start (PickWorld.start_noise = "wide", sim/record.py --start-noise wide): a disturbed start like the
# 2026-11-17 real trials (wrist_roll -83..-110 deg, pan 0..-12, lift -91..-104, flex 55-66;
# docs/results/real_to_sim_step1.md). Offsets from V5_REST in degrees, except wrist_roll, which is drawn absolute.
WIDE_START_DEG = {"pan": (-15.0, 15.0), "lift": (-2.0, 15.0), "elbow": (-6.0, 6.0), "flex": (-12.0, 8.0),
                  "roll_abs": (-120.0, 30.0)}
# v5 layout limits from David's desk (real_lamp1): the front edge to the robot's right and the hutch to its left.
V5_BLOCK_Y = (-0.025, 0.26)
V5_BOWL_Y = (0.024, 0.216)
# v5 spawn rings (place task). With the run2 camera, the desk limits and the resting gripper inside the workspace,
# the v3 rings (blocks 15-29 cm, bowl 19-27 cm, -0.6..1.3 rad) fit a full layout in under 5 % of draws; the view,
# desk and rest-gripper checks now do the bounding, and the rings only cap reach.
V5_BLOCK_RADIUS, V5_BOWL_RADIUS, V5_SPAWN_ANGLE = (0.12, 0.31), (0.17, 0.32), (-0.9, 1.5)
FIXED_JAW_MESH = "wrist_roll_follower_so101_v1"
FINGER_CUT = -0.059  # along the grasp site's x: the fixed finger lies beyond this, the gripper housing behind it
# Steeper than v1 so the arm's rest pose doesn't hide objects near the base.
V2_SCENE_CAM_POS = (0.46, 0.0, 0.50)
V2_SCENE_CAM_LOOKAT = (0.2, 0.0, 0.0)
# v3: the real cameras. Scene camera from calibration run2 (docs/calibration/cameras_run2_2026-10-13.json, after the
# servo swap), in its desk frame: the frame robot/real_arm.py maps real joints into (pan offset -14.8 deg puts sim
# pan 0 along David's desk front edge). Run1 (base frame, 2026-10-10) was (0.2428, 0.1071, 0.7208),
# (-0.0504, -0.0018, -0.0541, 0.9973). Real 640x480 frames are centre-cropped to 480x480 before resizing to 224,
# so the square sim render uses the real vertical field of view.
V3_SCENE_CAM_POS = (0.2909, 0.1274, 0.7147)
V3_SCENE_CAM_QUAT = (-0.0037, 0.0243, -0.0150, 0.9996)  # full rotation incl. roll; a look-at would flip the image
V3_SCENE_CAM_LOOKAT = (0.256, 0.149, 0.0)  # where its optical axis meets the table (for reference)
V3_SCENE_CAM_FOVY = 37.1
V3_WRIST_CAM_POS = (-0.0076, -0.0037, 0.0021)  # in the wrist_camera body, from the hand-eye calibration
V3_WRIST_CAM_QUAT = (0.0278, 0.9978, -0.0263, -0.0541)
V3_WRIST_CAM_FOVY = 44.4
# Intrinsics (fx, fy, cx, cy at 640x480) from the same calibration. The real optical centre is not the image centre,
# so a centre crop of a real frame looks a few degrees off the optical axis (scene: 53 px right, 16 px up of
# 480). The sim cameras are turned by that much so a sim render matches the real centre crop.
V3_SCENE_K = (710.2, 714.7, 372.9, 223.9)
V3_WRIST_K = (580.6, 587.9, 356.0, 278.2)


def _crop_centre_quat(quat, K, size=(640, 480)) -> list[float]:
    """Camera quat turned so its optical axis points where the real camera's image centre looks."""
    fx, fy, cx, cy = K
    d = np.array([(size[0] / 2 - cx) / fx, -(size[1] / 2 - cy) / fy, -1.0])  # OpenCV (x right, y down) -> MuJoCo
    d /= np.linalg.norm(d)
    axis = np.cross([0.0, 0.0, -1.0], d)
    turn = np.zeros(4)
    mujoco.mju_axisAngle2Quat(turn, axis / np.linalg.norm(axis), float(np.arccos(-d[2])))
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(quat, float), turn)
    return out.tolist()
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
V3_LIGHT = {"intensity": (0.45, 0.8), "ambient": (0.0, 0.08), "elevation_deg": (40, 90), "headlight": (0.25, 0.6)}
V3_CAM_JITTER = (0.03, 3.0)  # scene camera: +-3 cm per axis, up to 3 deg; covers calibration error
V3_VISIBLE_MARGIN = 0.04  # every part of each object and the bowl spawns at least this far inside the square crop

# Bowl for the place task (v3): David's handmade bowl, 2026-10-10/12: 6.25 in across, 2 in tall outside, 1.5 in
# deep inside (so a ~0.5 in base), a thin rounded rim, a curved outside tapering to a small foot, and a gentle
# taper inside down to the centre. MuJoCo collides a mesh as its convex hull (a solid lump), so the visual is a
# revolved mesh and the collision is rings of thin plates that follow the same inside and outside profiles.
BOWL = {"outer_radius": 0.0794, "height": 0.0508, "wall": 0.006, "base": 0.0127, "foot_radius": 0.038,
        "segments": 24}


def bowl_inner_z(r):
    """Inside surface height at radius r: lowest (the base) at the centre, rising gently to just under the rim."""
    r_in = BOWL["outer_radius"] - BOWL["wall"]
    return BOWL["base"] + (BOWL["height"] - 0.002 - BOWL["base"]) * (np.asarray(r) / r_in) ** 2


def bowl_outer_z(r):
    """Outside surface height at radius r, from the foot up to just under the rim."""
    R, rf = BOWL["outer_radius"], BOWL["foot_radius"]
    return (BOWL["height"] - 0.003) * np.clip((np.asarray(r) - rf) / (R - rf), 0, 1) ** 1.4


# Glaze (David's photos, 2026-10-11), inside and out: split by two roughly parallel diagonal lines into glossy
# black (~1/3), speckled light blue (~1/4) and matte off-white (the rest). Coordinate u runs across the split
# lines, in units of the inner radius.
BOWL_GLAZE = {  # name: (rgb, specular, shininess, speckle, u range)
    "black": ((0.05, 0.05, 0.06), 0.9, 0.9, 0.0, (-1.0, -0.3)),
    "blue": ((0.58, 0.65, 0.77), 0.5, 0.6, 0.15, (-0.3, 0.1)),
    "white": ((0.80, 0.79, 0.74), 0.1, 0.1, 0.03, (0.1, 1.0)),
}
BOWL_SPAWN_RADIUS = (0.19, 0.27)  # bowl centre from the base: clear of the shoulder, reachable from above
BOWL_MAX_HIDDEN = 0.25  # fraction of the bowl the arm's start pose may cover in the scene camera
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
SPATIAL_MARGIN = 0.04  # m: the target must beat the runner-up by this much, so a spatial prompt is never a coin flip


def spatial_gap(phrase: str, xy: np.ndarray) -> float:
    """How clearly `phrase` picks its object: the gap (m) between it and the nearest competitor."""
    v = np.sort(xy[:, 1] if phrase in ("on your left", "on your right", "in the middle")
                else np.linalg.norm(xy, axis=1))
    if phrase in ("on your left", "farthest from you"):
        return float(v[-1] - v[-2])
    if phrase in ("on your right", "closest to you"):
        return float(v[1] - v[0])
    return float(min(v[1] - v[0], v[2] - v[1]))  # in the middle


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


def _bowl_profile() -> list[tuple[float, float]]:
    """(r, z) outline of the bowl's cross-section: underside, outside, rounded rim, inside down to the centre."""
    R, H, rf, w = BOWL["outer_radius"], BOWL["height"], BOWL["foot_radius"], BOWL["wall"]
    r_in = R - w
    pts = [(0.0, 0.0), (rf, 0.0)]
    pts += [(r, float(bowl_outer_z(r))) for r in np.linspace(rf, R, 14)[1:]]
    pts += [(R - w / 2 + w / 2 * np.cos(t), H - w / 2 + w / 2 * np.sin(t)) for t in np.linspace(0.3, np.pi, 7)]
    pts += [(r, float(bowl_inner_z(r))) for r in np.linspace(r_in, 0, 16)[1:]]
    return pts


def _add_bowl(spec) -> None:
    """Static bowl body (moved and turned per episode): a revolved visual mesh split into the three glazes, plus
    invisible collision plates along the inside, rim and outside."""
    b = BOWL
    body = spec.worldbody.add_body(name="bowl", pos=BOWL_PARK.tolist())
    for name, (rgb, specular, shininess, speckle, _) in BOWL_GLAZE.items():
        mat = spec.add_material(name=f"glaze_{name}", specular=specular, shininess=shininess,
                                reflectance=0.1 if name == "black" else 0.0, rgba=[*rgb, 1])
    # Visual: revolve the profile; each triangle takes the glaze of where it sits across the split lines (the
    # pattern runs over the outside too). One mesh per glaze, no collision.
    prof = _bowl_profile()
    n_ang = 180
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    ring = np.array([[(r * np.cos(t), r * np.sin(t), z) for t in ang] for r, z in prof])
    faces = {k: [] for k in BOWL_GLAZE}
    for i in range(len(prof) - 1):
        for j in range(n_ang):
            j2 = (j + 1) % n_ang
            for tri in (((i, j), (i + 1, j2), (i, j2)), ((i, j), (i + 1, j), (i + 1, j2))):
                p = [ring[v] for v in tri]
                if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 1e-10:  # collapsed at the centre
                    continue
                u = np.mean([q[0] for q in p]) / (b["outer_radius"] - b["wall"])
                faces[_glaze(u)].append(tri)
    for name, fl in faces.items():
        index = {}
        for tri in fl:
            for v in tri:
                index.setdefault(v, len(index))
        verts = np.array([ring[v] for v in index])
        front = [[index[v] for v in tri] for tri in fl]
        back = [[f[0] + len(verts), f[2] + len(verts), f[1] + len(verts)] for f in front]  # both sides drawn
        mesh = spec.add_mesh(name=f"bowl_{name}", uservert=np.vstack([verts, verts]).ravel().tolist(),
                             userface=np.ravel(front + back).tolist())
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        body.add_geom(name=f"bowl_vis_{name}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"bowl_{name}",
                      material=f"glaze_{name}", contype=0, conaffinity=0, group=1, mass=0, density=0)
    # Collision: rings of 4 mm plates whose free face lies on the profile chords (invisible).
    n, t = b["segments"], 0.004
    hide = dict(rgba=[0, 0, 0, 0], friction=[0.4, 0.005, 0.0001], group=3)  # glossy glaze
    r_in = b["outer_radius"] - b["wall"]
    body.add_geom(name="bowl_base", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.016, b["base"] / 2, 0],
                  pos=[0, 0, b["base"] / 2], **hide)
    inner = [(r0, r1, bowl_inner_z, 1) for r0, r1 in zip((0.015, 0.03, 0.045, 0.058), (0.03, 0.045, 0.058, r_in))]
    outer = [(r0, r1, bowl_outer_z, -1) for r0, r1 in zip((b["foot_radius"], 0.055, 0.068),
                                                         (0.055, 0.068, b["outer_radius"]))]
    rim = [(r_in, b["outer_radius"], lambda r: b["height"] + 0 * np.asarray(r), 1)]
    k = 0
    for r0, r1, zf, side in inner + rim + outer:
        z0, z1 = float(zf(r0)), float(zf(r1))
        dr, dz = r1 - r0, z1 - z0
        length = np.hypot(dr, dz)
        nrm = np.array([-dz, dr]) / length * side  # free side: up into the cavity (inside, rim) or down-out (outside)
        mid = np.array([(r0 + r1) / 2, (z0 + z1) / 2]) - nrm * t / 2
        tilt = np.zeros(4)
        mujoco.mju_axisAngle2Quat(tilt, [0, 1, 0], -np.arctan2(dz, dr))
        for s_ in range(n):
            a = 2 * np.pi * s_ / n
            yaw, q = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(yaw, [0, 0, 1], a)
            mujoco.mju_mulQuat(q, yaw, tilt)
            body.add_geom(name=f"bowl_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[length / 2 * 1.08, np.pi * r1 / n * 1.1, t / 2],
                          pos=[mid[0] * np.cos(a), mid[0] * np.sin(a), mid[1]], quat=q.tolist(), **hide)
            k += 1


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
            common = dict(name=name, rgba=rgba, friction=[V3_FRICTION, 0.01, 0.001], condim=4,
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

    def __init__(self, version: str = "v2", task: str = "lift", params=None):
        """params: a sim/params file (name, path or loaded dict) whose physics replace the compiled defaults;
        None = the constants in this file (identical to params "v5" for the v3 place world)."""
        assert version in ("v2", "v3"), version
        assert task in ("lift", "place"), task
        self.version, self.task = version, task
        self.density = DENSITY
        self.params = None
        self.start_noise = "rest"  # "wide": WIDE_START_DEG start poses (v3 place only)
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
        self._seg = None  # small segmentation renderer for the start-pose occlusion check (made on first use)
        self._light_diffuse0 = m.light_diffuse.copy()
        self._wood = m.material("wood").id
        self._wood_rgba0 = m.mat_rgba[self._wood].copy()
        self._light_pos0 = m.light_pos.copy()
        if params is not None:
            from sim import sim_params

            self.params = params if isinstance(params, dict) else sim_params.load(params)
            sim_params.apply(self, self.params["physics"])

    @staticmethod
    def _build(version: str = "v2", bowl: bool = False):
        spec = camera.scene_spec(target_radius=None)
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.noslip_iterations = NOSLIP_ITERATIONS
        if version == "v3":
            spec.worldbody.add_camera(name=SCENE_CAM, pos=V3_SCENE_CAM_POS,
                                      quat=_crop_centre_quat(V3_SCENE_CAM_QUAT, V3_SCENE_K), fovy=V3_SCENE_CAM_FOVY)
            wrist = spec.camera(camera.CAMERA)
            wrist.pos, wrist.fovy = V3_WRIST_CAM_POS, V3_WRIST_CAM_FOVY
            wrist.quat = _crop_centre_quat(V3_WRIST_CAM_QUAT, V3_WRIST_K)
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
        if version == "v3":
            lift = spec.joint("shoulder_lift")
            lift.range = [min(lift.range[0], V5_LIFT_MIN), lift.range[1]]
        if version == "v3":  # a dim room instead of the blue sky gradient (the wrist camera sees it when raised)
            for tex in spec.textures:
                if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                    tex.rgb1, tex.rgb2 = [0.55, 0.52, 0.48], [0.18, 0.17, 0.16]
        if version == "v3":  # the real arm's colours instead of the upstream yellow
            for mat in spec.materials:
                if mat.name.startswith("wrist_camera"):
                    mat.rgba = V3_CAM_MOUNT_RGBA
                elif mat.name.endswith("_material"):
                    mat.rgba = V3_ARM_RGBA
        if bowl:
            _add_bowl(spec)
        _split_fixed_jaw(spec)
        if version == "v3":
            spec.geom("floor").friction = [V3_FRICTION, 0.005, 0.0001]
            for body in ("gripper", "moving_jaw_so101_v1"):
                for g in spec.body(body).geoms:
                    if g.contype:
                        g.friction = [V3_FRICTION, 0.005, 0.0001]
                        g.solref, g.solimp = list(CUBE_SOLREF), [*CUBE_SOLIMP, 0.5, 2]
            spec.actuator("gripper").forcerange = [-V3_GRIP_TORQUE, V3_GRIP_TORQUE]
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
            mass = self.density * np.pi * r**2 * 2 * h
            inertia = [mass * (3 * r**2 + 4 * h**2) / 12] * 2 + [mass * r**2 / 2]
        else:
            m.geom_rbound[g] = np.linalg.norm(half)
            m.geom_aabb[g] = [0, 0, 0, *half]
            mass = self.density * 8 * np.prod(half)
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
            mass = self.density * np.pi * hy**2 * 2 * hx
            inertia = [mass * hy**2 / 2] + [mass * (3 * hy**2 + 4 * hx**2) / 12] * 2
        elif obj.shape == "triangle":  # fixed mesh: no resizing, nominal size only
            mass = self.density * 0.5 * (2 * hx) * (2 * hz) * (2 * hy)
            inertia = [mass * (4 * hy**2 + 4 * hz**2) / 12, mass * (4 * hx**2 + 4 * hz**2) / 12,
                       mass * (4 * hx**2 + 4 * hy**2) / 12]
            half = V3_HALF["triangle"]
        else:
            m.geom_size[g] = half
            m.geom_rbound[g] = np.linalg.norm(half)
            m.geom_aabb[g] = [0, 0, 0, *half]
            mass = self.density * 8 * np.prod(half)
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
            # Main light from a random side, 40-90 deg up (window, lamp, ceiling), so shadows fall any way; the
            # camera-fixed headlight (no real counterpart) varies as a weaker fill.
            el, az = np.radians(rng.uniform(*L["elevation_deg"])), rng.uniform(-np.pi, np.pi)
            m.light_dir[0] = [-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el)]
            m.vis.headlight.diffuse[:] = rng.uniform(*L["headlight"])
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
                    if all(np.linalg.norm(xy - p) > MIN_SPACING for p in placed) and self.footprint_in_view(
                            xy, np.linalg.norm(obj.half[:2]), 2 * obj.half_height):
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
            q = self._start_pose(rng, arm_noise)
            for attempt in range(200):
                if attempt and attempt % 20 == 0:  # some jitters / arm poses leave too little clear view: redraw
                    self._jitter_visuals(rng)
                    q = self._start_pose(rng, arm_noise)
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
                if not self._bowl_touched() and not self._arm_hides(bowl_xy, chosen, positions):
                    break
            else:
                raise RuntimeError("could not fit the bowl and objects in view")
        d.qpos[:6] = q
        d.ctrl[:6] = q
        mujoco.mj_forward(m, d)
        for _ in range(50):  # let objects settle
            mujoco.mj_step(m, d)
        d.ctrl[:6] = d.qpos[:6]

        mix = [0.4, 0.3, 0.3] if self.version == "v3" else [0.35, 0.35, 0.3]  # v3/v5: decided 2026-10-13
        category = category or str(rng.choice(["color", "color_shape", "spatial"], p=mix))
        if self.task == "place":
            templates = PLACE_HELDOUT_TEMPLATES if heldout else PLACE_TRAIN_TEMPLATES
        else:
            templates = HELDOUT_TEMPLATES if heldout else TRAIN_TEMPLATES
        template = str(rng.choice(templates))
        if category == "spatial":
            xy = np.array([self.object_pose(o)[0][:2] for o in chosen])
            clear = [p for p in SPATIAL if self.version != "v3" or spatial_gap(p, xy) >= SPATIAL_MARGIN]
            if not clear:  # no unambiguous spatial description of this layout: describe by colour instead
                category = "color"
        if category == "spatial":
            phrase = str(rng.choice(clear))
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

    def _clear_of_rest_gripper(self, xy, radius: float, gap: float = 0.03) -> bool:
        """v3: the folded rest pose leaves the gripper ~4 cm above the desk inside the workspace; keep objects out
        from under it (they would touch it or hide beneath it in the scene camera)."""
        if self.version != "v3":
            return True
        if not hasattr(self, "_rest_gripper_xy"):
            d = mujoco.MjData(self.model)
            d.qpos[:6] = V5_REST
            mujoco.mj_kinematics(self.model, d)
            self._rest_gripper_xy = d.site_xpos[self.model.site("gripperframe").id][:2].copy()  # the jaw tips
            self._rest_gripper_r = 0.04
        return np.linalg.norm(np.asarray(xy) - self._rest_gripper_xy) > self._rest_gripper_r + radius + gap

    def _start_pose(self, rng, arm_noise: float) -> np.ndarray:
        """Place task: v3 starts from the real arm's folded rest pose (small noise), older worlds near HOME."""
        if self.version == "v3" and self.start_noise == "wide":
            W = WIDE_START_DEG
            q = V5_REST.copy()
            q[:4] += np.radians([rng.uniform(*W[k]) for k in ("pan", "lift", "elbow", "flex")])
            q[4] = np.radians(rng.uniform(*W["roll_abs"]))
            lo, hi = self.model.jnt_range[:5, 0], self.model.jnt_range[:5, 1]
            q[:5] = np.clip(q[:5], lo + 0.01, hi - 0.01)
            return q
        if self.version == "v3":
            q = V5_REST.copy()
            q[:5] += rng.uniform(-V5_REST_NOISE, V5_REST_NOISE, 5)
            lo, hi = self.model.jnt_range[:5, 0], self.model.jnt_range[:5, 1]
            q[:5] = np.clip(q[:5], lo + 0.01, hi - 0.01)
            return q
        q = HOME + rng.uniform(-arm_noise, arm_noise, 6)
        q[5] = HOME[5]
        return q

    def snapshot(self, ep: Episode) -> dict:
        """The episode's starting layout, for the record: bowl, objects, camera jitter, light, arm start pose."""
        m, d = self.model, self.data
        return {"bowl_xy": np.asarray(ep.bowl_xy if ep.bowl_xy is not None else [np.nan, np.nan], np.float32),
                "bowl_quat": m.body_quat[self._bowl].astype(np.float32) if self._bowl is not None else np.zeros(4, np.float32),
                "objects": np.array([o.name for o in ep.objects]),
                "object_qpos": np.stack([d.qpos[o.qadr: o.qadr + 7] for o in ep.objects]).astype(np.float32),
                "cam_pos": m.cam_pos[self._cam].astype(np.float32), "cam_quat": m.cam_quat[self._cam].astype(np.float32),
                "light_dir": m.light_dir[0].astype(np.float32), "start_qpos": d.qpos[:6].astype(np.float32)}

    def _arm_hides(self, bowl_xy, chosen, positions, size: int = 128) -> bool:
        """Does the arm, in its start pose, cover any part of the bowl or a block in the scene camera?"""
        m, d = self.model, self.data
        if self._seg is None:
            self._seg = mujoco.Renderer(m, size, size)
            self._seg.enable_segmentation_rendering()
            scenery = {0, self._bowl, *(o.body for o in self.objects.values())}
            self._arm_geom = np.array([m.geom_bodyid[g] not in scenery for g in range(m.ngeom)])
        mujoco.mj_forward(m, d)
        self._seg.update_scene(d, camera=SCENE_CAM)
        ids = self._seg.render()[..., 0]
        arm = (ids >= 0) & self._arm_geom[np.clip(ids, 0, m.ngeom - 1)]
        arm = arm | np.roll(arm, 1, 0) | np.roll(arm, -1, 0) | np.roll(arm, 1, 1) | np.roll(arm, -1, 1)  # 1 px pad
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.cam_quat[self._cam])
        f = size / 2 / np.tan(np.radians(m.cam_fovy[self._cam]) / 2)
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        # Blocks must be fully clear of the arm. The bowl may be partly under the resting gripper (the real rest pose
        # hovers over the near bowl positions), but no more than BOWL_MAX_HIDDEN of it.
        items = [(bowl_xy, BOWL["outer_radius"], BOWL["height"], BOWL_MAX_HIDDEN)]
        items += [(xy, np.linalg.norm(o.half[:2]), 2 * o.half_height, 0.0) for o, xy in zip(chosen, positions)]
        for xy, rad, h, allowed in items:
            hidden = total = 0
            for z in (0.0, h):
                for r in (rad, rad / 2):
                    for t in a:
                        pt = R.reshape(3, 3).T @ (np.array([xy[0] + r * np.cos(t), xy[1] + r * np.sin(t), z])
                                                  - m.cam_pos[self._cam])
                        u, v = int(size / 2 + f * pt[0] / -pt[2]), int(size / 2 - f * pt[1] / -pt[2])
                        total += 1
                        hidden += bool(0 <= u < size and 0 <= v < size and arm[v, u])
            if hidden > allowed * total:
                return True
        return False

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

    def _layout(self, chosen, rng, tries: int = 200):
        """(bowl xy or None, [object xy]) with every object in view, spaced, and clear of the bowl; None if stuck."""
        angles = V5_SPAWN_ANGLE if self.version == "v3" else SPAWN_ANGLE
        bowl_ring = V5_BOWL_RADIUS if self.version == "v3" else BOWL_SPAWN_RADIUS
        block_ring = V5_BLOCK_RADIUS if self.version == "v3" else SPAWN_RADIUS
        bowl_xy = None
        if self._bowl is not None:
            for _ in range(tries):  # the whole bowl must be in view (and on David's desk, v3)
                r, a = rng.uniform(*bowl_ring), rng.uniform(*angles)
                bowl_xy = np.array([r * np.cos(a), r * np.sin(a)])
                on_desk = self.version != "v3" or V5_BOWL_Y[0] <= bowl_xy[1] <= V5_BOWL_Y[1]
                on_desk = on_desk and self._clear_of_rest_gripper(bowl_xy, BOWL["outer_radius"])
                if on_desk and self.footprint_in_view(bowl_xy, BOWL["outer_radius"], BOWL["height"]):
                    break
            else:
                return None
        placed = []
        for obj in chosen:
            for _ in range(tries):
                r, a = rng.uniform(*block_ring), rng.uniform(*angles)
                xy = np.array([r * np.cos(a), r * np.sin(a)])
                clear = bowl_xy is None or (np.linalg.norm(xy - bowl_xy)
                                            > BOWL["outer_radius"] + BOWL_CLEARANCE + np.linalg.norm(obj.half[:2]))
                on_desk = self.version != "v3" or V5_BLOCK_Y[0] <= xy[1] <= V5_BLOCK_Y[1]
                on_desk = on_desk and self._clear_of_rest_gripper(xy, np.linalg.norm(obj.half[:2]))
                if clear and on_desk and self.footprint_in_view(xy, np.linalg.norm(obj.half[:2]),
                                                                2 * obj.half_height) and all(np.linalg.norm(xy - p) > MIN_SPACING for p in placed):
                    placed.append(xy)
                    break
            else:
                return None
        return bowl_xy, placed

    def in_scene_view(self, xy, margin: float = V3_VISIBLE_MARGIN, z: float = 0.0) -> bool:
        """v3: is point (xy, z) inside the scene camera's current (jittered) square view, `margin` of the half-width
        in from the edge? v2: always."""
        if self.version != "v3":
            return True
        m = self.model
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.cam_quat[self._cam])
        p = R.reshape(3, 3).T @ (np.array([xy[0], xy[1], z]) - m.cam_pos[self._cam])  # camera frame, looks down -z
        if p[2] >= 0:
            return False
        half = np.tan(np.radians(m.cam_fovy[self._cam]) / 2) * (1 - margin)
        return abs(p[0] / -p[2]) < half and abs(p[1] / -p[2]) < half

    def footprint_in_view(self, xy, radius: float, height: float, margin: float = V3_VISIBLE_MARGIN) -> bool:
        """Is the whole of an upright cylinder (centre xy, `radius`, `height`) in the current scene view? Checks its
        bottom and top circles, so a block at any yaw, or the bowl rim, can't hang off the edge of the image."""
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        ring = np.asarray(xy)[None] + radius * np.stack([np.cos(a), np.sin(a)], 1)
        return all(self.in_scene_view(p, margin, z) for z in (0.0, height) for p in ring)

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
