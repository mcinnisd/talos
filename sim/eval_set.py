"""Frozen sim eval layouts: the test set as a file instead of a seed.

    python -m sim.eval_set build --out docs/test_set/sim_eval_v5.json            # 100 layouts, seed 1000
    python -m sim.eval_set check docs/test_set/sim_eval_v5.json                  # checksum + restore every layout
    python -m sim.eval_set check docs/test_set/sim_eval_v5.json --against docs/results/v5_sim_8000_sim.json

Until now the eval set was "whatever world.reset draws from seed (EVAL_STREAM, 1000, i)". That silently changes
whenever sim/pickworld.py changes a draw (a new jitter, a retuned bound), and the layout rejection test renders an
image, so it can also differ between machines. A frozen file stores each layout's full simulator state after
reset (the integration state plus every model field reset touches), so any later code, on any machine, starts
every policy from the same scenes, and old numbers stay comparable with new ones.

A file carries the generator's identity (world, task, stream, seed) and a sha256 over its layouts; eval results
record that checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sim.pickworld import DENSITY, EVAL_STREAM, Episode, PickWorld

FORMAT = 1
_STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def _r(a) -> list:
    return np.asarray(a, float).tolist()  # full precision: sizes and the bowl pose feed the physics


def freeze(world: PickWorld, ep: Episode) -> dict:
    """Everything needed to put `world` back exactly where reset left it for `ep`. JSON-serialisable."""
    m, d = world.model, world.data
    k = world.density / DENSITY  # exactly 1.0 (a no-op) at the default density
    state = np.zeros(mujoco.mj_stateSize(m, _STATE))
    mujoco.mj_getState(m, d, state, _STATE)
    out = {
        "prompt": ep.prompt, "category": ep.category, "heldout_phrasing": bool(ep.heldout_phrasing), "task": ep.task,
        "target": ep.target.name, "objects": [o.name for o in ep.objects],
        "half": {o.name: _r(o.half) for o in world.objects.values()},  # parked ones too: they keep old sizes
        # a never-resized object still has its compiled mass, which _resize would not reproduce
        # stored at the default density, so restore() can apply whatever density the evaluating world uses
        "mass": {o.name: [float(m.body_mass[o.body]) / k, *_r(m.body_inertia[o.body] / k)]
                 for o in world.objects.values()},
        "state": state.tolist(),  # full precision: the physics must restart bit for bit
        "cam_pos": _r(m.cam_pos[world._cam]), "cam_quat": _r(m.cam_quat[world._cam]),
        "light_diffuse": _r(m.light_diffuse), "light_ambient": _r(m.light_ambient), "light_dir": _r(m.light_dir),
        "light_pos": _r(m.light_pos), "headlight_diffuse": _r(m.vis.headlight.diffuse),
        "wood_rgba": _r(m.mat_rgba[world._wood]),
    }
    if world._bowl is not None:
        out["bowl_xy"] = _r(ep.bowl_xy)
        out["bowl_quat"] = _r(m.body_quat[world._bowl])
    return out


def restore(world: PickWorld, layout: dict) -> Episode:
    """Put `world` into a frozen layout and return its Episode. No random draws, no rendering."""
    m, d = world.model, world.data
    mujoco.mj_resetData(m, d)
    for obj in world.objects.values():
        m.geom_rgba[obj.geom, 3] = 0.0
    chosen = [world.objects[name] for name in layout["objects"]]
    scale = world.density / DENSITY  # masses were frozen at the default density; a params file may change it
    for obj in world.objects.values():
        world._resize(obj, np.asarray(layout["half"][obj.name], float))
        mass = layout["mass"][obj.name]
        m.body_mass[obj.body] = mass[0] * scale if scale != 1.0 else mass[0]
        m.body_inertia[obj.body] = np.asarray(mass[1:], float) * scale
    for obj in chosen:
        m.geom_rgba[obj.geom, 3] = 1.0
    m.cam_pos[world._cam] = layout["cam_pos"]
    m.cam_quat[world._cam] = layout["cam_quat"]
    m.light_diffuse[:] = np.asarray(layout["light_diffuse"]).reshape(m.light_diffuse.shape)
    m.light_ambient[:] = np.asarray(layout["light_ambient"]).reshape(m.light_ambient.shape)
    m.light_dir[:] = np.asarray(layout["light_dir"]).reshape(m.light_dir.shape)
    m.light_pos[:] = np.asarray(layout["light_pos"]).reshape(m.light_pos.shape)
    m.vis.headlight.diffuse[:] = layout["headlight_diffuse"]
    m.mat_rgba[world._wood] = layout["wood_rgba"]
    bowl_xy = None
    if world._bowl is not None:
        bowl_xy = np.asarray(layout["bowl_xy"], float)
        m.body_pos[world._bowl] = [*bowl_xy, 0.0]
        m.body_quat[world._bowl] = layout["bowl_quat"]
    state = np.asarray(layout["state"], float)
    if state.size != mujoco.mj_stateSize(m, _STATE):
        raise ValueError(f"layout state has {state.size} numbers, this world needs {mujoco.mj_stateSize(m, _STATE)}: "
                         "the file was frozen from a different model")
    mujoco.mj_setState(m, d, state, _STATE)
    mujoco.mj_forward(m, d)
    target = world.objects[layout["target"]]
    return Episode(chosen, target, layout["prompt"], layout["category"], layout["heldout_phrasing"], layout["task"],
                   bowl_xy)


def checksum(layouts: list[dict]) -> str:
    return hashlib.sha256(json.dumps(layouts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def draw(world: PickWorld, seed: int, i: int) -> tuple[Episode, int]:
    """Eval layout i exactly as sim/eval_policy.py always drew it. Returns (episode, retry used)."""
    if world.version != "v3":
        return world.reset(np.random.default_rng([seed, i]), heldout=i % 4 == 0), 0
    for retry in range(10):  # own RNG stream (never a recording layout); retry the rare layout that can't fit
        try:
            return world.reset(np.random.default_rng([EVAL_STREAM, seed, i, retry]), heldout=i % 4 == 0), retry
        except RuntimeError:
            continue
    raise RuntimeError(f"eval layout {i} never fit")


def build(world_version: str = "v3", task: str = "place", seed: int = 1000, episodes: int = 100,
          name: str = "sim_eval_v5") -> dict:
    world = PickWorld(world_version, task)
    layouts = []
    for i in range(episodes):
        ep, retry = draw(world, seed, i)
        layouts.append({"id": i, "rng": [EVAL_STREAM, seed, i, retry] if world_version == "v3" else [seed, i],
                        **freeze(world, ep)})
    return {"format": FORMAT, "name": name, "world": world_version, "task": task, "seed": seed,
            "mujoco": mujoco.__version__, "sha256": checksum(layouts), "layouts": layouts}


def load(path: Path) -> dict:
    """Read a frozen set; refuses a file whose layouts no longer match its checksum."""
    doc = json.loads(Path(path).read_text())
    if doc.get("format") != FORMAT:
        raise ValueError(f"{path}: format {doc.get('format')}, expected {FORMAT}")
    if checksum(doc["layouts"]) != doc["sha256"]:
        raise ValueError(f"{path}: layouts do not match the stored sha256 (edited by hand?)")
    return doc


def save(doc: dict, path: Path) -> None:
    head = {k: v for k, v in doc.items() if k != "layouts"}
    lines = ",\n".join("  " + json.dumps(x, sort_keys=True, separators=(",", ":")) for x in doc["layouts"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(head, indent=1)[:-2] + ',\n "layouts": [\n' + lines + "\n ]\n}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--world", choices=("v2", "v3"), default="v3")
    b.add_argument("--task", choices=("lift", "place"), default="place")
    b.add_argument("--seed", type=int, default=1000)
    b.add_argument("--episodes", type=int, default=100)
    b.add_argument("--name", default="sim_eval_v5")
    c = sub.add_parser("check")
    c.add_argument("path", type=Path)
    c.add_argument("--against", type=Path, default=None,
                   help="an eval results JSON: every layout's prompt and target must match it, in order")
    c.add_argument("--redraw", action="store_true", help="also redraw from the seeds and compare (slow; "
                   "differs if pickworld's draws or this machine's renderer changed)")
    args = parser.parse_args()

    if args.cmd == "build":
        if args.out.exists():
            parser.error(f"{args.out} exists: a frozen set is never overwritten, pick a new name")
        doc = build(args.world, args.task, args.seed, args.episodes, args.name)
        save(doc, args.out)
        load(args.out)
        print(f"{len(doc['layouts'])} layouts -> {args.out}  sha256 {doc['sha256'][:12]}")
        return

    doc = load(args.path)
    world = PickWorld(doc["world"], doc["task"])
    for layout in doc["layouts"]:
        ep = restore(world, layout)
        assert ep.target in ep.objects and not world.success(ep), layout["id"]
    print(f"{args.path}: {len(doc['layouts'])} layouts restore, sha256 {doc['sha256'][:12]} ok")
    if args.against:
        rows = json.loads(args.against.read_text())["results"]
        diff = [layout["id"] for layout, r in zip(doc["layouts"], rows)
                if (layout["prompt"], layout["target"]) != (r["prompt"], r["target"])]
        print(f"  against {args.against}: {len(rows)} rows, {len(diff)} differ {diff[:10]}")
    if args.redraw:
        fresh = build(doc["world"], doc["task"], doc["seed"], len(doc["layouts"]), doc["name"])
        same = sum(a == b for a, b in zip(fresh["layouts"], doc["layouts"]))
        print(f"  redraw from seeds: {same}/{len(doc['layouts'])} identical")


if __name__ == "__main__":
    main()
