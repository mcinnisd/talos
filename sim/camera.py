"""Eye-in-hand camera: gripper_cam intrinsics, pose, projection, and renders.

MuJoCo cameras look down their own -z with +y up (OpenGL). This module returns
the OpenCV convention instead (+z forward, +y down, pixel origin top-left),
because real-camera code and the visual servoing literature use it:

    R_world_cv = R_world_mj @ diag(1, -1, -1)      # pi rotation about camera x
    fy = (H/2) / tan(fovy/2),  fx = fy,  (cx, cy) = (W/2, H/2)

Pixel (row i, col j) covers u in [j, j+1), v in [i, i+1), so its centre is
(j + 0.5, i + 0.5).
"""

from __future__ import annotations

import mujoco
import numpy as np

from sim import so101

CAMERA = "gripper_cam"
TARGET = "target"

# Fallback for checkouts whose local MJCF has no gripper_cam yet (e.g. CI).
# Matches the week 01 answer: just past the housing face, looking along +z.
DEFAULT_CAM_POS = (0.0, 0.0, 0.027)
DEFAULT_CAM_QUAT = (0.0, 1.0, 0.0, 0.0)  # xyaxes="1 0 0 0 -1 0"
DEFAULT_CAM_FOVY = 55.0

MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


def scene_spec(target_radius: float | None = 0.01):
    """Wrist-camera scene with gripper_cam, plus a red mocap sphere named `target`."""
    spec = so101.scene_spec(camera=True)
    if not any(c.name == CAMERA for c in spec.cameras):
        spec.body(so101.CAMERA_BODY).add_camera(
            name=CAMERA, pos=DEFAULT_CAM_POS, quat=DEFAULT_CAM_QUAT, fovy=DEFAULT_CAM_FOVY
        )
    if target_radius:
        body = spec.worldbody.add_body(name=TARGET, mocap=True, pos=[0.3, 0.0, 0.05])
        body.add_geom(
            name=TARGET,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[target_radius, 0, 0],
            rgba=[0.9, 0.1, 0.1, 1],
            contype=0,
            conaffinity=0,
        )
    return spec


def load(target_radius: float | None = 0.01) -> mujoco.MjModel:
    return scene_spec(target_radius).compile()


def intrinsics(model: mujoco.MjModel, width: int, height: int, camera: str = CAMERA) -> np.ndarray:
    """3x3 pinhole K. MuJoCo's fovy is vertical; pixels are square."""
    fovy = np.deg2rad(model.cam_fovy[model.camera(camera).id])
    f = (height / 2) / np.tan(fovy / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def pose(model: mujoco.MjModel, data: mujoco.MjData, camera: str = CAMERA):
    """(R, t): world-from-camera in the OpenCV convention. Needs mj_forward (or mj_camlight)."""
    cam = model.camera(camera).id
    return data.cam_xmat[cam].reshape(3, 3) @ MJ_TO_CV, data.cam_xpos[cam].copy()


def project(K: np.ndarray, R: np.ndarray, t: np.ndarray, points: np.ndarray):
    """World points (N, 3) -> pixels (N, 2) and depth along the optical axis (N,)."""
    p_cam = (np.atleast_2d(points) - t) @ R  # R.T @ (p - t), row-wise
    z = p_cam[:, 2]
    uv = (p_cam @ K.T)[:, :2] / z[:, None]
    return uv, z


def backproject(K: np.ndarray, R: np.ndarray, t: np.ndarray, uv: np.ndarray, depth: np.ndarray):
    """Pixels (N, 2) with optical-axis depth (N,) -> world points (N, 3)."""
    uv1 = np.column_stack([np.atleast_2d(uv), np.ones(len(np.atleast_1d(depth)))])
    p_cam = (uv1 @ np.linalg.inv(K).T) * np.asarray(depth)[:, None]
    return p_cam @ R.T + t


class GripperCamera:
    """Offscreen renders from gripper_cam, with K matched to the image size."""

    def __init__(self, model: mujoco.MjModel, width: int = 640, height: int = 480):
        self.model = model
        self.width, self.height = width, height
        self.K = intrinsics(model, width, height)
        self._renderer = mujoco.Renderer(model, height, width)

    def pose(self, data: mujoco.MjData):
        return pose(self.model, data)

    def rgb(self, data: mujoco.MjData) -> np.ndarray:
        self._renderer.update_scene(data, camera=CAMERA)
        return self._renderer.render()

    def depth(self, data: mujoco.MjData) -> np.ndarray:
        """Metric depth along the optical axis, (H, W) float."""
        self._renderer.enable_depth_rendering()
        try:
            self._renderer.update_scene(data, camera=CAMERA)
            return self._renderer.render()
        finally:
            self._renderer.disable_depth_rendering()

    def geom_ids(self, data: mujoco.MjData) -> np.ndarray:
        """(H, W) geom id per pixel, -1 where no geom was hit."""
        self._renderer.enable_segmentation_rendering()
        try:
            self._renderer.update_scene(data, camera=CAMERA)
            seg = self._renderer.render()
        finally:
            self._renderer.disable_segmentation_rendering()
        ids = seg[..., 0].copy()
        ids[seg[..., 1] != mujoco.mjtObj.mjOBJ_GEOM] = -1
        return ids

    def close(self) -> None:
        self._renderer.close()
