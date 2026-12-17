"""v2 pick world, expert, and recorder. Run: pytest -q"""

import mujoco
import numpy as np
import pytest

from sim import so101
from sim.pickworld import HELDOUT_TEMPLATES, SPATIAL, PickWorld


@pytest.fixture(scope="module")
def world():
    try:
        so101.model_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    return PickWorld()


def test_fixed_jaw_collides_as_finger_and_housing(world):
    m = world.model
    old = [g for g in range(m.ngeom) if m.geom_dataid[g] == m.mesh("wrist_roll_follower_so101_v1").id]
    assert all(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 for g in old)
    for name in ("fixed_finger", "gripper_housing"):
        g = m.geom(name).id
        assert m.geom_contype[g] and m.geom_conaffinity[g] and m.geom_bodyid[g] == m.body("gripper").id


def test_prompts_name_the_target(world):
    for seed in range(20):
        ep = world.reset(np.random.default_rng(seed), heldout=seed % 2 == 1)
        if ep.category == "spatial":
            phrase = next(p for p in SPATIAL if p in ep.prompt)
            xy = np.array([world.object_pose(o)[0][:2] for o in ep.objects])
            assert ep.objects[SPATIAL[phrase](xy)] is ep.target
        else:
            assert ep.target.color in ep.prompt
        if ep.heldout_phrasing:
            assert any(ep.prompt.startswith(t.split("{obj}")[0]) for t in HELDOUT_TEMPLATES)


def test_expert2_lifts_target_with_dart_noise(world):
    from sim.expert2 import PickExpert

    substeps = int(round(1 / (10 * world.model.opt.timestep)))
    wins = 0
    for i in range(10):
        ep = world.reset(np.random.default_rng([5, i]))
        rng = np.random.default_rng([5, i, 1])
        for _, _, executed in PickExpert(world, rng, noise=0.04).run(ep, fps=10):
            world.data.ctrl[:6] = executed
            for _ in range(substeps):
                mujoco.mj_step(world.model, world.data)
        wins += world.lifted(ep)
    assert wins >= 8, f"v2 expert lifted the target in only {wins}/10 episodes"


def test_expert2_corrects_near_grasp_offsets(world):
    from sim.expert2 import PickExpert

    substeps = int(round(1 / (10 * world.model.opt.timestep)))
    wins = 0
    for i in range(6):
        ep = world.reset(np.random.default_rng([6, i]))
        phases = set()
        for phase, _, executed in PickExpert(world, np.random.default_rng([6, i, 1]), offset=0.02).run(ep, fps=10):
            phases.add(phase)
            world.data.ctrl[:6] = executed
            for _ in range(substeps):
                mujoco.mj_step(world.model, world.data)
        assert "correct" in phases
        wins += world.lifted(ep)
    assert wins >= 5, f"v2 expert with 2 cm offsets lifted the target in only {wins}/6 episodes"


def test_record_episode_v2(world):
    from sim import record

    try:
        renderer = mujoco.Renderer(world.model, 64, 64)
    except Exception as exc:
        pytest.skip(f"offscreen rendering unavailable: {exc}")
    ep = None
    for i in range(3):
        ep = record.record_episode_v2(world, renderer, np.random.default_rng([2, i]), noise=0.04)
        if ep is not None:
            break
    renderer.close()
    assert ep is not None
    n = len(ep["state"])
    assert ep["image"].shape == ep["wrist_image"].shape == (n, 64, 64, 3)
    assert ep["state"].shape == ep["actions"].shape == (n, 6)
    assert str(ep["category"]) in ("color", "color_shape", "spatial")
    assert str(ep["target"]).split("_")[1] in ("cube", "block", "cylinder")
    assert 0 <= float(ep["noise"]) <= 0.04


class _ExpertPolicy:
    """Stands in for the policy server: returns the scripted expert's next labels as an action chunk."""

    def __init__(self, labels, execute):
        self.labels, self.execute, self.last = labels, execute, None

    def infer(self, obs):
        if self.labels is None:  # never moves: the arm holds its current joint angles
            return {"actions": np.repeat(obs["observation/state"][None], 10, 0)}
        chunk = []
        for _ in range(self.execute):
            self.last = next(self.labels, (None, self.last))[1]
            chunk.append(self.last)
        return {"actions": np.array(chunk + chunk[-1:] * (10 - len(chunk)))}


def test_eval_v2_scores_success_and_miss(world):
    from sim.eval_policy import run_episode_v2
    from sim.expert2 import PickExpert

    try:
        renderer = mujoco.Renderer(world.model, 64, 64)
    except Exception as exc:
        pytest.skip(f"offscreen rendering unavailable: {exc}")
    ep = world.reset(np.random.default_rng([1000, 1]))
    labels = ((phase, label) for phase, label, _ in PickExpert(world, np.random.default_rng(0)).run(ep, fps=10))
    r = run_episode_v2(_ExpertPolicy(labels, execute=5), world, renderer, ep)
    assert r["success"] and r["failure"] is None
    ep = world.reset(np.random.default_rng([1000, 4]))
    r = run_episode_v2(_ExpertPolicy(None, execute=5), world, renderer, ep)
    renderer.close()
    assert not r["success"] and r["failure"] == "miss" and r["steps"] == 90


def test_voice_demo_resolves_commands(world):
    from sim.voice_demo import _left_to_right, _resolve

    scene = world.reset(np.random.default_rng(3))
    present = scene.objects[0]
    assert _resolve(world, scene, f"pick up the {present.color} one")[0] is present
    assert _resolve(world, scene, "grab the thing on the left")[0] is _left_to_right(world, scene.objects)[0]
    target, reply = _resolve(world, scene, "pick up the orange cube")
    assert target is None and reply.startswith("I don't see an orange one")
    assert _resolve(world, scene, "hmm")[0] is None


@pytest.fixture(scope="module")
def place_world():
    try:
        so101.model_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    return PickWorld("v3", "place")


def test_v3_place_layout_keeps_objects_out_of_the_bowl_and_in_view(place_world):
    from sim.pickworld import BOWL

    fitted = 0
    for i in range(30):
        try:
            ep = place_world.reset(np.random.default_rng([21, i]))
        except RuntimeError:  # a few % of draws can't fit everything in view and clear of the arm; callers skip
            continue
        fitted += 1
        assert ep.task == "place" and ("bowl" in ep.prompt or "dish" in ep.prompt)
        for o in ep.objects:
            xy = place_world.object_pose(o)[0][:2]
            assert np.linalg.norm(xy - ep.bowl_xy) > BOWL["outer_radius"]
            # every part in the (jittered) view; spawned 4 % inside, settling may drift a few mm
            assert place_world.footprint_in_view(xy, np.linalg.norm(o.half[:2]), 2 * o.half_height, margin=0.0)
        assert place_world.footprint_in_view(ep.bowl_xy, BOWL["outer_radius"], BOWL["height"], margin=0.0)
        assert not place_world.in_bowl(ep)
    assert fitted >= 27


def test_place_expert_puts_target_in_bowl(place_world):
    from sim.expert2 import PlaceExpert

    w = place_world
    m, d = w.model, w.data
    substeps = int(round(1 / (10 * m.opt.timestep)))
    ok = 0
    for i in range(6):
        rng = np.random.default_rng([3, i])
        ep = w.reset(rng)
        try:
            for _, _, executed in PlaceExpert(w, rng, noise=0.02, offset=0.02).run(ep, fps=10):
                d.ctrl[:6] = executed
                for _ in range(substeps):
                    mujoco.mj_step(m, d)
        except RuntimeError:
            continue
        for _ in range(substeps * 10):
            mujoco.mj_step(m, d)
        ok += w.success(ep)
    assert ok >= 4  # the expert places ~85 % of layouts (34/40 on seeds [3, 0..39])


def test_place_expert_retry_misses_then_places(place_world):
    from sim.expert2 import PlaceExpert
    from sim.pickworld import RECORD_STREAM
    from sim.record import FPS

    w = place_world
    m, d = w.model, w.data
    substeps = int(round(1 / (FPS * m.opt.timestep)))
    for i in range(10):
        rng = np.random.default_rng([RECORD_STREAM, 5, 0, i])
        try:
            ep = w.reset(rng)
        except RuntimeError:
            continue
        ex = PlaceExpert(w, rng, pace=0.25, retry=True)
        z0, phases = w.object_pose(ep.target)[0][2], []
        for phase, _, executed in ex.run(ep, FPS):
            if phase == "reopen" and phases[-1] == "close_miss":  # the first close grabbed nothing
                assert w.object_pose(ep.target)[0][2] < z0 + 0.002
            phases.append(phase)
            d.ctrl[:6] = executed
            for _ in range(substeps):
                mujoco.mj_step(m, d)
        if ex.retried:
            assert "close_miss" in phases and phases.index("close_miss") < phases.index("close")
            for _ in range(substeps * 10):
                mujoco.mj_step(m, d)
            assert w.success(ep)
            return
    raise AssertionError("no retry episode in 10 layouts")


def test_place_expert_recovery_starts_off_target_and_places(place_world):
    """v5 recovery episodes begin like the real ones: arm near the block, 2-6 cm off, jaws open."""
    from sim.expert2 import PlaceExpert
    from sim.pickworld import RECORD_STREAM
    from sim.record import FPS

    w = place_world
    m, d = w.model, w.data
    substeps = int(round(1 / (FPS * m.opt.timestep)))
    for i in range(10):
        rng = np.random.default_rng([RECORD_STREAM, 6, 0, i])
        try:
            ep = w.reset(rng)
        except RuntimeError:
            continue
        ex = PlaceExpert(w, rng, pace=0.25, recover=True)
        first = True
        for phase, _, executed in ex.run(ep, FPS):
            if first and ex.recovery_started:
                site = d.site_xpos[m.site("gripperframe").id]
                assert np.linalg.norm(site[:2] - w.object_pose(ep.target)[0][:2]) < 0.10
                assert phase == "idle"
            first = False
            d.ctrl[:6] = executed
            for _ in range(substeps):
                mujoco.mj_step(m, d)
        if ex.recovery_started:
            for _ in range(substeps * 10):
                mujoco.mj_step(m, d)
            assert w.success(ep)
            return
    raise AssertionError("no recovery start in 10 layouts")


def test_wide_start_noise_draws_rolled_wrist_starts(place_world):
    """start_noise="wide" (sim/record.py --start-noise wide) covers the 2026-11-17 rolled-wrist starts; the default
    stays at V5_REST +- V5_REST_NOISE, so v5 recordings and the frozen eval set are unchanged."""
    from sim.pickworld import V5_REST, V5_REST_NOISE, WIDE_START_DEG

    rng = np.random.default_rng(0)
    rest = np.array([place_world._start_pose(rng, 0.15) for _ in range(200)])
    assert np.all(np.abs(rest[:, :5] - V5_REST[:5]) <= V5_REST_NOISE + 1e-9)
    place_world.start_noise = "wide"
    try:
        wide = np.degrees([place_world._start_pose(rng, 0.15) for _ in range(500)])
    finally:
        place_world.start_noise = "rest"
    lo, hi = WIDE_START_DEG["roll_abs"]
    assert lo <= wide[:, 4].min() < -100 and 0 < wide[:, 4].max() <= hi
    assert np.all(wide[:, 5] == np.degrees(V5_REST[5]))  # jaws as at rest
    assert np.abs(wide[:, 0] - np.degrees(V5_REST[0])).max() > 10  # pan well beyond the rest noise
