"""Frozen sim eval layouts and the eval's pass / stage bookkeeping. Run: pytest -q"""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim import eval_set, so101

FROZEN = Path(__file__).resolve().parent.parent / "docs/test_set/sim_eval_v5.json"


@pytest.fixture(scope="module")
def world():
    try:
        so101.model_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    from sim.pickworld import PickWorld

    try:
        return PickWorld("v3", "place")
    except Exception as exc:  # noqa: BLE001 - no GL on this machine
        pytest.skip(str(exc))


def _render(world):
    from sim import tabletop as T
    from sim.record import make_renderer, render

    r = make_renderer(world)
    try:
        return render(r, world.data, T.SCENE_CAM).copy()
    finally:
        r.close()


def test_restore_reproduces_reset_exactly(world):
    try:
        ep, _ = eval_set.draw(world, 1000, 1)
    except Exception as exc:  # noqa: BLE001 - the layout check renders
        pytest.skip(str(exc))
    layout = json.loads(json.dumps(eval_set.freeze(world, ep)))  # through JSON, as on disk
    qpos, image = world.data.qpos.copy(), _render(world)
    for _ in range(20):
        mujoco.mj_step(world.model, world.data)
    later = world.data.qpos.copy()

    eval_set.draw(world, 1000, 2)  # disturb every model field reset touches
    back = eval_set.restore(world, layout)
    assert np.array_equal(world.data.qpos, qpos)
    assert (back.prompt, back.target.name, [o.name for o in back.objects]) == (
        ep.prompt, ep.target.name, [o.name for o in ep.objects])
    assert np.allclose(back.bowl_xy, ep.bowl_xy)
    assert np.abs(_render(world).astype(int) - image.astype(int)).max() <= 1
    for _ in range(20):
        mujoco.mj_step(world.model, world.data)
    assert np.allclose(world.data.qpos, later, atol=1e-9)  # the physics continues the same way


def test_frozen_v5_set_is_intact_and_matches_october_results(world):
    doc = eval_set.load(FROZEN)
    assert len(doc["layouts"]) == 100 and doc["seed"] == 1000 and (doc["world"], doc["task"]) == ("v3", "place")
    rows = json.loads((FROZEN.parent.parent / "results/v5_sim_8000_sim.json").read_text())["results"]
    assert [(x["prompt"], x["target"]) for x in doc["layouts"]] == [(r["prompt"], r["target"]) for r in rows]
    for layout in doc["layouts"][:5]:
        ep = eval_set.restore(world, layout)
        assert not world.success(ep)
        assert sum(world.model.geom_rgba[o.geom, 3] for o in world.objects.values()) == len(ep.objects)


def test_load_refuses_an_edited_file(tmp_path):
    doc = json.loads(FROZEN.read_text())
    doc["layouts"][0]["prompt"] = "something else"
    p = tmp_path / "x.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="sha256"):
        eval_set.load(p)


def test_wrong_model_is_refused(world):
    layout = dict(eval_set.load(FROZEN)["layouts"][0])
    layout["state"] = layout["state"][:-1]
    with pytest.raises(ValueError, match="different model"):
        eval_set.restore(world, layout)


def test_stage_and_trace_for_a_policy_that_holds_still(world):
    from sim.eval_policy import run_episode_v2
    from sim.record import make_renderer

    ep = eval_set.restore(world, eval_set.load(FROZEN)["layouts"][0])
    hold = world.data.qpos[:6].copy()

    class Hold:
        def infer(self, obs):
            return {"actions": np.tile(hold, (10, 1))}

    renderer = make_renderer(world)
    trace = {}
    r = run_episode_v2(Hold(), world, renderer, ep, max_steps=15, execute=5, trace=trace)
    renderer.close()
    assert (r["stage"], r["success"], r["failure"], r["wrong_object"]) == ("neither", False, "miss", False)
    assert trace["state"].shape == trace["action"].shape == (15, 6) and trace["target_pos"].shape == (15, 3)
    assert trace["query"].tolist() == [i % 5 == 0 for i in range(15)]


def test_summarize_passes_counts_layout_consistency():
    from sim.eval_policy import summarize_passes, wilson

    def row(layout, p, stage):
        return {"layout": layout, "pass": p, "success": stage == "placed", "stage": stage, "wrong_object": False}

    rows = [row(0, 0, "placed"), row(0, 1, "placed"), row(1, 0, "placed"), row(1, 1, "grasped"),
            row(2, 0, "neither"), row(2, 1, "reached")]
    s = summarize_passes(rows)
    assert s["placed_per_pass"] == [2, 1] and s["episodes_per_pass"] == 3
    assert (s["layouts_always"], s["layouts_mixed"], s["layouts_never"]) == (1, 1, 1)
    assert s["reached_stage"] == {"reached": 5, "grasped": 4, "over_bowl": 3, "placed": 3}
    lo, hi = wilson(77, 100)
    assert 0.67 < lo < 0.69 and 0.84 < hi < 0.85
