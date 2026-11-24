"""Sim physics as a named parameter file instead of constants scattered through the code.

    python -m sim.sim_params show                      # the values the v5 world compiles to
    python -m sim.sim_params diff v5 v6                # what a tuned file changes

sim/params/v5.json is a dump of the world every v5 number was measured in: arm actuator gains and joint
damping (still the upstream SO-101 defaults), gripper torque limit, contact friction and stiffness, object
density. PickWorld(version, task, params="v5") is the same world as before (tests/test_sim_params.py holds it
to that, value for value). Tuning sim to the real arm (v6) means writing a new file, not editing pickworld.py:
every dataset and every eval result can then name the physics it ran in.

Only numbers the simulator integrates live here. Cameras, lighting, layout rules and the expert's behaviour
stay where they are.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

DIR = Path(__file__).resolve().parent / "params"
JAW_BODIES = ("gripper", "moving_jaw_so101_v1")


def _groups(m) -> dict[str, list[int]]:
    """Colliding geoms by role: floor, jaws, bowl, objects (free bodies)."""
    out = {"floor": [m.geom("floor").id], "jaws": [], "bowl": [], "objects": []}
    jaws = {m.body(b).id for b in JAW_BODIES}
    bowl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bowl")
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if not m.geom_contype[g]:
            continue
        if b in jaws:
            out["jaws"].append(g)
        elif b == bowl:
            out["bowl"].append(g)
        elif m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
            out["objects"].append(g)
    return out


def _one(a) -> list:
    rows = np.unique(np.asarray(a, float).reshape(len(a), -1), axis=0)
    if len(rows) != 1:
        raise ValueError(f"geoms of one group differ: {rows.tolist()}")
    return [float(x) for x in rows[0]]


def describe(world) -> dict:
    """The physics numbers of a compiled PickWorld, in the layout of a params file."""
    m = world.model
    joints = {}
    for a in range(m.nu):
        j = m.actuator_trnid[a, 0]
        dof = m.jnt_dofadr[j]
        joints[m.joint(j).name] = {
            "kp": float(m.actuator_gainprm[a, 0]), "kv": float(-m.actuator_biasprm[a, 2]),
            "torque_limit": float(m.actuator_forcerange[a, 1]), "damping": float(m.dof_damping[dof]),
            "armature": float(m.dof_armature[dof]), "frictionloss": float(m.dof_frictionloss[dof])}
    contact = {}
    for name, geoms in _groups(m).items():
        if geoms:
            contact[name] = {"friction": _one(m.geom_friction[geoms]), "solref": _one(m.geom_solref[geoms]),
                             "solimp": _one(m.geom_solimp[geoms])}
    return {"timestep": float(m.opt.timestep), "noslip_iterations": int(m.opt.noslip_iterations),
            "impratio": float(m.opt.impratio), "object_density": float(world.density),
            "joints": joints, "contact": contact}


def apply(world, params: dict) -> None:
    """Write a params file's `physics` into a compiled PickWorld. Unknown keys are an error, not ignored."""
    m = world.model
    p = dict(params)
    m.opt.timestep = p.pop("timestep", m.opt.timestep)
    m.opt.noslip_iterations = p.pop("noslip_iterations", m.opt.noslip_iterations)
    m.opt.impratio = p.pop("impratio", m.opt.impratio)
    world.density = float(p.pop("object_density", world.density))
    for name, vals in p.pop("joints", {}).items():
        vals = dict(vals)
        j = m.joint(name).id
        a = next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == j)
        dof = m.jnt_dofadr[j]
        if "kp" in vals:
            kp = vals.pop("kp")
            m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1] = kp, -kp
        if "kv" in vals:
            m.actuator_biasprm[a, 2] = -vals.pop("kv")
        if "torque_limit" in vals:
            t = vals.pop("torque_limit")
            m.actuator_forcerange[a] = [-t, t]
        for key, arr in (("damping", m.dof_damping), ("armature", m.dof_armature),
                         ("frictionloss", m.dof_frictionloss)):
            if key in vals:
                arr[dof] = vals.pop(key)
        if vals:
            raise KeyError(f"joint {name}: unknown keys {sorted(vals)}")
    groups = _groups(m)
    for name, vals in p.pop("contact", {}).items():
        vals = dict(vals)
        geoms = groups[name]
        for key, arr in (("friction", m.geom_friction), ("solref", m.geom_solref), ("solimp", m.geom_solimp)):
            if key in vals:
                arr[geoms] = vals.pop(key)
        if vals:
            raise KeyError(f"contact {name}: unknown keys {sorted(vals)}")
    if p:
        raise KeyError(f"unknown physics keys {sorted(p)}")
    mujoco.mj_setConst(m, world.data)  # armature etc. feed derived constants


def load(name_or_path) -> dict:
    """A params file by name (sim/params/<name>.json) or path. Returns {"name", "notes", "physics", "sha256"}."""
    path = Path(name_or_path)
    if not path.suffix:
        path = DIR / f"{name_or_path}.json"
    doc = json.loads(path.read_text())
    doc["sha256"] = hashlib.sha256(json.dumps(doc["physics"], sort_keys=True).encode()).hexdigest()
    return doc


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[prefix + k] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="the physics a world compiles to")
    s.add_argument("--params", default=None)
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    args = parser.parse_args()
    if args.cmd == "show":
        from sim.pickworld import PickWorld

        print(json.dumps(describe(PickWorld("v3", "place", params=args.params)), indent=1))
        return
    a, b = flat(load(args.a)["physics"]), flat(load(args.b)["physics"])
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            print(f"{k}: {a.get(k)} -> {b.get(k)}")


if __name__ == "__main__":
    main()
