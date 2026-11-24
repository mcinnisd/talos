"""Sim physics parameter files. Run: pytest -q"""

import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim import sim_params, so101


@pytest.fixture(scope="module")
def worlds():
    try:
        so101.model_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    from sim.pickworld import PickWorld

    try:
        return PickWorld("v3", "place"), PickWorld("v3", "place", params="v5")
    except Exception as exc:  # noqa: BLE001 - no GL on this machine
        pytest.skip(str(exc))


def _arrays(m):
    out = {}
    for k in dir(m):
        if k.startswith("_"):
            continue
        try:
            v = getattr(m, k)
        except Exception:  # noqa: BLE001, S112 - some fields need a compiled option
            continue
        if isinstance(v, np.ndarray) and v.dtype.kind in "fi":
            out[k] = v
    return out


def test_v5_file_is_the_world_the_code_builds(worlds):
    default, v5 = worlds
    assert sim_params.describe(default) == sim_params.load("v5")["physics"]
    a, b = _arrays(default.model), _arrays(v5.model)
    assert [k for k in a if not np.array_equal(a[k], b[k])] == []
    assert v5.params["name"] == "v5" and len(v5.params["sha256"]) == 64


def test_v5_file_gives_the_same_motion(worlds):
    from sim import eval_set
    FROZEN = Path(__file__).resolve().parent.parent / "docs" / "test_set" / "sim_eval_v5.json"  # = test_eval_set.FROZEN

    layout = eval_set.load(FROZEN)["layouts"][3]
    ends = []
    for w in worlds:
        eval_set.restore(w, layout)
        w.data.ctrl[:6] = w.data.qpos[:6] + [0.3, 0.4, -0.3, 0.2, 0.1, 0.5]
        for _ in range(300):
            mujoco.mj_step(w.model, w.data)
        ends.append(w.data.qpos.copy())
    assert np.array_equal(ends[0], ends[1])


def test_a_changed_file_changes_the_world(worlds):
    from sim.pickworld import PickWorld

    doc = copy.deepcopy(sim_params.load("v5"))
    phys = doc["physics"]
    phys["joints"]["elbow_flex"].update(kp=400.0, damping=1.5, torque_limit=2.0)
    phys["contact"]["jaws"]["friction"][0] = 0.8
    phys["object_density"] = 450.0
    w = PickWorld("v3", "place", params=doc)
    got = sim_params.describe(w)
    assert got == phys
    m = w.model
    a = m.actuator("elbow_flex").id
    assert m.actuator_biasprm[a, 1] == -400.0 and list(m.actuator_forcerange[a]) == [-2.0, 2.0]
    assert sim_params.describe(worlds[0])["joints"]["elbow_flex"]["kp"] != 400.0  # other worlds untouched
    obj = w.objects["red_cube"]
    w._resize(obj, obj.half)
    assert np.isclose(m.body_mass[obj.body], 450.0 * 8 * np.prod(obj.half))


def test_unknown_keys_are_refused(worlds):
    for bad in ({"gravity": 1}, {"joints": {"elbow_flex": {"stiffness": 1}}}, {"contact": {"floor": {"mu": 1}}}):
        with pytest.raises(KeyError):
            sim_params.apply(worlds[1], bad)
