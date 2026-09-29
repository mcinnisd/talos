"""Closed-loop evaluation: MuJoCo plays the robot, a remote π policy drives it.

    python -m sim.eval_policy wss://... --episodes 30
    python -m sim.eval_policy wss://... --prompt "pick up the blue cube" --save-frames out/
    python -m sim.eval_policy wss://... --v2 --episodes 100 --out results/v1_on_v2.json

Each control tick (10 Hz, as recorded) renders the scene + wrist cameras,
sends them with the joint state and prompt, and gets back a chunk of
ACTION_HORIZON joint targets. The first `--execute` of them are played open-loop
before asking again: executing fewer means more replanning (more reactive,
more requests); more means smoother but slower to correct.

--ensemble K (v2) queries every step and executes ACT's temporal ensemble
instead: the weighted mean of every overlapping chunk's prediction for the
current step, weight exp(-K * i) with i = 0 for the oldest prediction.

--v2 evaluates on sim/pickworld.py scenes: layout i comes from seed (--seed, i),
so every policy sees the same set, and every 4th episode uses a held-out
phrasing. Failures are classified as miss (the gripper never touched the
target), failed_grasp (touched, never rose 2 cm), drop (rose 2 cm, not held
at the end) or wrong_object (another object was lifted).
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from sim import expert
from sim import tabletop as T
from sim.pickworld import PickWorld
from sim.policy_client import PolicyClient
from sim.record import FPS, IMAGE_SIZE


def observe(model, data, renderer, prompt: str) -> tuple[dict, np.ndarray, np.ndarray]:
    imgs = []
    for cam in (T.SCENE_CAM, "gripper_cam"):
        renderer.update_scene(data, camera=cam)
        imgs.append(renderer.render().copy())
    obs = {
        "observation/image": imgs[0],
        "observation/wrist_image": imgs[1],
        "observation/state": data.qpos[:6].astype(np.float32),
        "prompt": prompt,
    }
    return obs, imgs[0], imgs[1]


def run_episode(client, model, data, renderer, rng, color=None, prompt=None, max_steps=90, execute=5,
                frames_dir: Path | None = None) -> dict:
    T.reset(model, data, rng)
    color = color or str(rng.choice(list(T.COLORS)))
    prompt = prompt or f"pick up the {color} cube"
    substeps = int(round(1 / (FPS * model.opt.timestep)))
    step, latencies, lifted_for = 0, [], 0
    while step < max_steps:
        obs, scene, wrist = observe(model, data, renderer, prompt)
        t0 = time.perf_counter()
        chunk = np.asarray(client.infer(obs)["actions"])
        latencies.append(time.perf_counter() - t0)
        for target in chunk[:execute]:
            if frames_dir is not None:
                np.save(frames_dir / f"{step:04d}.npy", np.concatenate([scene, wrist], 1))
            data.ctrl[:6] = target
            for _ in range(substeps):
                mujoco.mj_step(model, data)
            step += 1
            lifted_for = lifted_for + 1 if expert.lifted(model, data, color) else 0
        if lifted_for >= 10:  # held up for 1 s
            break
    wrong = [c for c in T.COLORS if c != color and T.cube_pose(model, data, c)[0][2] > 0.05]
    return {"color": color, "prompt": prompt, "success": lifted_for >= 10, "wrong_cube": wrong,
            "steps": step, "latency_ms": 1000 * float(np.median(latencies))}


def run_episode_v2(client, world: PickWorld, renderer, ep, max_steps=90, execute=5,
                   frames_dir: Path | None = None, ensemble: float | None = None, on_step=None) -> dict:
    """One closed-loop episode on an already reset PickWorld. on_step() runs after every control step."""
    m, d = world.model, world.data
    grip = {g for g in range(m.ngeom) if m.geom_contype[g]
            and m.geom_bodyid[g] in (m.body("gripper").id, m.body("moving_jaw_so101_v1").id)}
    target, z0 = ep.target, world.object_pose(ep.target)[0][2]
    substeps = int(round(1 / (FPS * m.opt.timestep)))
    step, latencies, lifted_for, touched, zmax, wrong = 0, [], 0, False, z0, False
    predictions = collections.defaultdict(list)  # step -> actions predicted for it, oldest first
    while step < max_steps and lifted_for < 10:  # success: held up for 1 s
        obs, scene, wrist = observe(m, d, renderer, ep.prompt)
        t0 = time.perf_counter()
        chunk = np.asarray(client.infer(obs)["actions"])
        latencies.append(time.perf_counter() - t0)
        if ensemble is not None:
            for j, a in enumerate(chunk):
                predictions[step + j].append(a)
            preds = np.array(predictions.pop(step))
            weights = np.exp(-ensemble * np.arange(len(preds)))
            chunk = [weights @ preds / weights.sum()]
        for action in chunk[: 1 if ensemble is not None else execute]:
            if frames_dir is not None:
                np.save(frames_dir / f"{step:04d}.npy", np.concatenate([scene, wrist], 1))
            d.ctrl[:6] = action
            for _ in range(substeps):
                mujoco.mj_step(m, d)
                touched = touched or any(target.geom in (c.geom1, c.geom2) and (c.geom1 in grip or c.geom2 in grip)
                                         for c in d.contact[: d.ncon])
            step += 1
            if on_step is not None:
                on_step()
            zmax = max(zmax, world.object_pose(target)[0][2])
            wrong = wrong or any(world.object_pose(o)[0][2] > o.half_height + 0.04 for o in ep.objects if o is not target)
            lifted_for = lifted_for + 1 if world.lifted(ep) else 0
            if lifted_for >= 10:
                break
    success = lifted_for >= 10
    failure = (None if success else "wrong_object" if wrong else "miss" if not touched
               else "failed_grasp" if zmax - z0 < 0.02 else "drop")
    width = 2000 * float(target.half[0])  # mm across the jaws
    return {"prompt": ep.prompt, "category": ep.category, "heldout_phrasing": ep.heldout_phrasing,
            "target": target.name, "shape": target.shape, "width_mm": round(width, 1),
            "width_bin": "20-25" if width < 25 else "25-30" if width < 30 else "30-36",
            "success": success, "failure": failure, "steps": step,
            "latency_ms": 1000 * float(np.median(latencies))}


def summarize_v2(results: list[dict]) -> None:
    ok = sum(r["success"] for r in results)
    print(f"\nsuccess {ok}/{len(results)} = {100 * ok / len(results):.0f}%")
    for key in ("category", "heldout_phrasing", "shape", "width_bin"):
        groups = collections.defaultdict(list)
        for r in results:
            groups[r[key]].append(r["success"])
        print(f"  by {key}: " + ", ".join(f"{k}: {sum(v)}/{len(v)}" for k, v in sorted(groups.items(), key=str)))
    print("  failures:", dict(collections.Counter(r["failure"] for r in results if r["failure"])))


def main_v2(args) -> None:
    world = PickWorld()
    renderer = mujoco.Renderer(world.model, IMAGE_SIZE, IMAGE_SIZE)
    client = PolicyClient(args.url)
    print("server:", client.metadata)
    results = []
    for i in range(args.episodes):
        ep = world.reset(np.random.default_rng([args.seed, i]), heldout=i % 4 == 0)
        frames = None
        if args.save_frames:
            frames = args.save_frames / f"ep{i:03d}"
            frames.mkdir(parents=True, exist_ok=True)
        r = run_episode_v2(client, world, renderer, ep, execute=args.execute, frames_dir=frames, ensemble=args.ensemble)
        results.append(r)
        print(f"ep {i:3d} {r['prompt']!r:44} {r['target']:16} success={r['success']!s:5} "
              f"{r['failure'] or '':12} steps={r['steps']} latency={r['latency_ms']:.0f} ms", flush=True)
    summarize_v2(results)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"server": str(client.metadata), "seed": args.seed, "execute": args.execute,
                                        "ensemble": args.ensemble, "results": results}, indent=1))
        print(f"results -> {args.out}")
    client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1000, help="held out from recording seeds")
    parser.add_argument("--prompt", default=None, help="fixed prompt; its colour is inferred for scoring")
    parser.add_argument("--execute", type=int, default=5)
    parser.add_argument("--save-frames", type=Path, default=None)
    parser.add_argument("--v2", action="store_true", help="PickWorld eval set (varied objects and prompts)")
    parser.add_argument("--out", type=Path, default=None, help="v2: write per-episode results as JSON")
    parser.add_argument("--ensemble", type=float, default=None, help="v2: temporal-ensemble decay K (ACT uses 0.01)")
    args = parser.parse_args()
    if args.v2:
        main_v2(args)
        return

    color = next((c for c in T.COLORS if args.prompt and c in args.prompt.lower()), None)
    model = T.load()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, IMAGE_SIZE, IMAGE_SIZE)
    client = PolicyClient(args.url)
    print("server:", client.metadata)
    rng = np.random.default_rng(args.seed)

    results = []
    for i in range(args.episodes):
        frames = None
        if args.save_frames:
            frames = args.save_frames / f"ep{i:03d}"
            frames.mkdir(parents=True, exist_ok=True)
        r = run_episode(client, model, data, renderer, rng, color=color, prompt=args.prompt,
                        execute=args.execute, frames_dir=frames)
        results.append(r)
        print(f"ep {i:3d} {r['prompt']!r:32} success={r['success']!s:5} wrong={r['wrong_cube']} "
              f"steps={r['steps']} latency={r['latency_ms']:.0f} ms", flush=True)

    ok = sum(r["success"] for r in results)
    print(f"\nsuccess {ok}/{len(results)} = {100 * ok / len(results):.0f}%")
    for c in T.COLORS:
        rs = [r for r in results if r["color"] == c]
        if rs:
            print(f"  {c:5}: {sum(r['success'] for r in rs)}/{len(rs)}")
    print(f"  wrong cube lifted: {sum(bool(r['wrong_cube']) for r in results)}")
    client.close()


if __name__ == "__main__":
    main()
