"""Sim smoke tests: MuJoCo MJCF and Pinocchio URDF must describe the same arm.

These are two independently parsed models of SO-101. If they agree on
kinematics and gravity, either one is a trustworthy reference for checking
your own math in later weeks. Run: pytest -q
"""

import mujoco
import numpy as np
import pinocchio as pin
import pytest

from sim import so101

# URDF gripper_frame_link = MJCF gripperframe site rotated +90 deg about its y.
# Found by comparing the two models; keep it in mind when mixing frames.
R_SITE_TO_FRAME = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


def random_configs(pm, n=100, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(pm.lowerPositionLimit, pm.upperPositionLimit, size=(n, pm.nq))


def test_models_are_so101(models):
    """Guard against loading the SO-100 files that sit beside SO101 upstream."""
    mj, pm = models
    meshes = [mj.mesh(i).name for i in range(mj.nmesh)]
    assert any("so101" in m for m in meshes), meshes
    assert pm.name.startswith("so101"), pm.name


def test_joint_layout_matches(models):
    mj, pm = models
    assert mj.nq == pm.nq == len(so101.ARM_JOINTS)
    assert tuple(mj.joint(i).name for i in range(mj.njnt)) == so101.ARM_JOINTS
    assert tuple(pm.names[1:]) == so101.ARM_JOINTS
    assert np.allclose(mj.jnt_range[:, 0], pm.lowerPositionLimit, atol=1e-5)
    assert np.allclose(mj.jnt_range[:, 1], pm.upperPositionLimit, atol=1e-5)


def test_forward_kinematics_agree(models):
    mj, pm = models
    md, pd = mujoco.MjData(mj), pm.createData()
    site = mj.site(so101.EE_SITE).id
    frame = pm.getFrameId(so101.EE_FRAME)

    for q in random_configs(pm):
        md.qpos[:] = q
        mujoco.mj_kinematics(mj, md)
        pin.framesForwardKinematics(pm, pd, q)

        pos_err = np.linalg.norm(md.site_xpos[site] - pd.oMf[frame].translation)
        assert pos_err < 1e-4, f"EE position differs by {pos_err:.2e} m at q={q}"

        R_site = md.site_xmat[site].reshape(3, 3)
        R_frame = pd.oMf[frame].rotation
        assert np.allclose(R_site @ R_SITE_TO_FRAME, R_frame, atol=1e-3)


def test_gravity_torques_agree(models):
    mj, pm = models
    md, pd = mujoco.MjData(mj), pm.createData()
    for q in random_configs(pm, n=20, seed=1):
        md.qpos[:] = q
        md.qvel[:] = 0
        mujoco.mj_forward(mj, md)
        g = pin.computeGeneralizedGravity(pm, pd, q)
        assert np.allclose(md.qfrc_bias, g, atol=1e-4)


def test_position_hold_is_stable(models):
    """Built-in position actuators should settle on a target without blowing up."""
    mj, pm = models
    md = mujoco.MjData(mj)
    target = np.array([0.3, -0.5, 0.7, 0.2, -1.0, 0.4])
    md.ctrl[:] = target
    for _ in range(int(3.0 / mj.opt.timestep)):
        mujoco.mj_step(mj, md)
    assert np.all(np.isfinite(md.qpos))
    assert np.max(np.abs(md.qpos - target)) < 5e-3
    assert np.max(np.abs(md.qvel)) < 1e-3


def test_camera_mount_pose_agrees():
    """URDF wrist_camera_link and MJCF wrist_camera body are the same pose."""
    try:
        mj = so101.load_scene(camera=True)
        pm = pin.buildModelFromUrdf(str(so101.urdf_path(camera=True)))
    except (FileNotFoundError, ValueError) as exc:
        pytest.skip(str(exc))
    md, pd = mujoco.MjData(mj), pm.createData()
    body = mj.body(so101.CAMERA_BODY).id
    frame = pm.getFrameId(so101.CAMERA_FRAME)
    for q in random_configs(pm, n=50, seed=2):
        md.qpos[:] = q
        mujoco.mj_kinematics(mj, md)
        pin.framesForwardKinematics(pm, pd, q)
        assert np.linalg.norm(md.xpos[body] - pd.oMf[frame].translation) < 1e-4
        assert np.allclose(md.xmat[body].reshape(3, 3), pd.oMf[frame].rotation, atol=1e-3)


def test_gripper_camera_if_present(scene_model):
    """Week 01: passes once your local scene defines the virtual gripper camera."""
    mj = scene_model
    names = [mj.camera(i).name for i in range(mj.ncam)]
    if "gripper_cam" not in names:
        pytest.skip("gripper_cam not in local MJCF yet (see weeks/01_kinematics/mujoco_camera_note.md)")
    # Must ride on the gripper or a child of it (e.g. the wrist_camera body).
    body = mj.cam_bodyid[mj.camera("gripper_cam").id]
    chain = []
    while body != 0:
        chain.append(mj.body(body).name)
        body = mj.body_parentid[body]
    assert "gripper" in chain, f"gripper_cam is attached to {chain[0]}, not the gripper"


def test_camera_scene_has_lights_and_floor(models):
    mj, _ = models
    assert mj.nlight >= 1
    assert mj.geom("floor").id >= 0
