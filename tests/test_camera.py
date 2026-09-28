"""Eye-in-hand camera: the pinhole model in sim/camera.py must agree with MuJoCo's renders.

Projection is checked against the segmentation mask of a target sphere, and
depth back-projection against the floor plane (z = 0). Run: pytest -q
"""

import mujoco
import numpy as np
import pytest

from sim import camera as C
from sim import so101

# Camera looking out, high enough that targets 12-18 cm ahead stay above the floor.
POSES = [
    np.zeros(6),
    np.array([-0.5, -0.8, 0.6, 0.3, -1.0, 0.0]),
    np.array([0.8, -1.0, 1.0, 0.0, 1.2, 0.2]),
]
# Camera looking down at the floor.
FLOOR_POSES = [
    np.array([0.3, -0.6, 0.8, 0.9, 0.4, 0.3]),
    np.array([-0.5, 0.2, 0.4, 1.2, -1.0, 0.0]),
]
# Target centres in the OpenCV camera frame (m). Kept in the upper half of the
# image, where the gripper jaws can't occlude them.
OFFSETS = [(0.0, 0.0, 0.15), (0.03, -0.02, 0.12), (-0.03, -0.015, 0.18)]


@pytest.fixture(scope="module")
def rig():
    try:
        so101.model_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    model = C.load()
    try:
        cam = C.GripperCamera(model)
    except Exception as exc:  # no OpenGL context (headless without MUJOCO_GL)
        pytest.skip(f"offscreen rendering unavailable: {exc}")
    yield model, mujoco.MjData(model), cam
    cam.close()


def test_intrinsics_from_fovy(rig):
    model, _, cam = rig
    fovy = np.deg2rad(model.cam_fovy[model.camera(C.CAMERA).id])
    # The top image edge is fovy/2 above the optical axis.
    assert np.isclose(cam.K[1, 1] * np.tan(fovy / 2), cam.height / 2)
    assert np.allclose(cam.K[:2, 2], [cam.width / 2, cam.height / 2])


def test_pose_is_opencv_convention(rig):
    """Camera +z (forward) and gripper_cam's MuJoCo -z are the same world direction."""
    model, data, cam = rig
    data.qpos[:] = POSES[1]
    mujoco.mj_forward(model, data)
    R, t = cam.pose(data)
    R_mj = data.cam_xmat[model.camera(C.CAMERA).id].reshape(3, 3)
    assert np.allclose(R[:, 2], -R_mj[:, 2])
    assert np.allclose(R[:, 1], -R_mj[:, 1])
    assert np.isclose(np.linalg.det(R), 1.0)


@pytest.mark.parametrize("q", POSES)
def test_projection_matches_render(rig, q):
    model, data, cam = rig
    target = model.geom(C.TARGET).id
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    R, t = cam.pose(data)
    for offset in OFFSETS:
        data.mocap_pos[0] = R @ np.array(offset) + t
        mujoco.mj_forward(model, data)
        rows, cols = np.nonzero(cam.geom_ids(data) == target)
        assert len(rows) > 200, f"target barely visible at offset {offset}"
        centroid = np.array([cols.mean(), rows.mean()]) + 0.5
        uv, z = C.project(cam.K, R, t, data.mocap_pos[0])
        assert np.isclose(z[0], offset[2])
        # Off-axis spheres image as ellipses whose centroid shifts ~1 px outward.
        assert np.linalg.norm(uv[0] - centroid) < 1.5, (uv[0], centroid)


@pytest.mark.parametrize("q", FLOOR_POSES)
def test_depth_backprojects_floor_to_z0(rig, q):
    model, data, cam = rig
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    rows, cols = np.nonzero(cam.geom_ids(data) == model.geom("floor").id)
    assert len(rows) > 1000, "floor not in view at this pose"
    depth = cam.depth(data)[rows, cols]
    R, t = cam.pose(data)
    world = C.backproject(cam.K, R, t, np.column_stack([cols, rows]) + 0.5, depth)
    assert np.abs(world[:, 2]).max() < 1e-3


def test_project_backproject_roundtrip(rig):
    model, data, cam = rig
    data.qpos[:] = POSES[2]
    mujoco.mj_forward(model, data)
    R, t = cam.pose(data)
    pts = R @ np.array([[0.02, 0.01, 0.1], [-0.05, 0.04, 0.3]]).T + t[:, None]
    uv, z = C.project(cam.K, R, t, pts.T)
    assert np.allclose(C.backproject(cam.K, R, t, uv, z), pts.T)
