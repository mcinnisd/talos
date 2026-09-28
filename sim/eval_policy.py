"""Closed-loop evaluation: MuJoCo plays the robot, a remote π policy drives it.

    python -m sim.eval_policy wss://... --episodes 30
    python -m sim.eval_policy wss://... --prompt "pick up the blue cube" --save-frames out/

Each control tick (10 Hz, as recorded) renders the scene + wrist cameras,
sends them with the joint state and prompt, and gets back a chunk of
ACTION_HORIZON joint targets. The first `--execute` of them are played open-loop
before asking again: executing fewer means more replanning (more reactive,
more requests); more means smoother but slower to correct.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from sim import expert
from sim import tabletop as T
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1000, help="held out from recording seeds")
    parser.add_argument("--prompt", default=None, help="fixed prompt; its colour is inferred for scoring")
    parser.add_argument("--execute", type=int, default=5)
    parser.add_argument("--save-frames", type=Path, default=None)
    args = parser.parse_args()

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
