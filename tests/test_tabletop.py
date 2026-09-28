"""Tabletop pick scene, IK, scripted expert, and recorder. Run: pytest -q"""

import mujoco
import numpy as np
import pytest

from sim import expert, ik, so101
from sim import tabletop as T


@pytest.fixture(scope="module")
def scene():
    try:
        so101.model_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    model = T.load()
    return model, mujoco.MjData(model)


def test_reset_places_cubes_apart(scene):
    model, data = scene
    placed = T.reset(model, data, np.random.default_rng(0))
    xy = np.array([p[:2] for p in placed.values()])
    gaps = [np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1 :]]
    assert min(gaps) > T.MIN_SPACING
    for color in T.COLORS:
        assert abs(T.cube_pose(model, data, color)[0][2] - T.CUBE_HALF) < 1e-3


def test_ik_reaches_straight_down_grasp(scene):
    model, data = scene
    T.reset(model, data, np.random.default_rng(1))
    center, yaw = T.cube_pose(model, data, "red")
    R = expert.grasp_frame(yaw)
    q, pos_err, rot_err = ik.solve(model, data, expert.site_target(center, R), R, data.qpos[:5])
    assert pos_err < 1e-3 and rot_err < 1e-2


def test_expert_picks_requested_cube(scene):
    model, data = scene
    fps = 10
    substeps = int(round(1 / (fps * model.opt.timestep)))
    rng = np.random.default_rng(5)
    wins = 0
    for _ in range(10):
        T.reset(model, data, rng)
        color = str(rng.choice(list(T.COLORS)))
        for _, target in expert.actions(expert.plan(model, data, color), data.ctrl[:6], fps):
            data.ctrl[:6] = target
            for _ in range(substeps):
                mujoco.mj_step(model, data)
        wins += expert.lifted(model, data, color)
    assert wins >= 8, f"expert lifted the cube in only {wins}/10 episodes"


def test_record_episode_shapes(scene):
    from sim import record

    model, data = scene
    try:
        renderer = mujoco.Renderer(model, 64, 64)
    except Exception as exc:
        pytest.skip(f"offscreen rendering unavailable: {exc}")
    ep = None
    rng = np.random.default_rng(2)
    for _ in range(3):
        ep = record.record_episode(model, data, renderer, rng)
        if ep is not None:
            break
    renderer.close()
    assert ep is not None
    n = len(ep["state"])
    assert ep["image"].shape == (n, 64, 64, 3) and ep["image"].dtype == np.uint8
    assert ep["wrist_image"].shape == (n, 64, 64, 3)
    assert ep["state"].shape == ep["actions"].shape == (n, 6)
    assert any(c in str(ep["task"]) for c in T.COLORS)
