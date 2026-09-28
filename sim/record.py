"""Record scripted-expert pick episodes for π₀ fine-tuning.

    python -m sim.record --episodes 300 --out data/sim_pick

One compressed .npz per successful episode, using the keys openpi's LIBERO
pipeline expects, so cloud/convert_to_lerobot.py can write them straight into a
LeRobot dataset (converted remotely, inside the openpi image, so the LeRobot
version matches the one openpi trains with):

    image        (T, 224, 224, 3) uint8   scene_cam
    wrist_image  (T, 224, 224, 3) uint8   gripper_cam
    state        (T, 6) float32           joint angles at observation time (rad)
    actions      (T, 6) float32           joint-position targets sent that step (rad, absolute)
    task         str                      e.g. "pick up the red cube"

Actions are absolute targets, like LeRobot's SO-101 leader data; the training
config converts arm joints to deltas and keeps the gripper absolute.
Failed expert episodes are dropped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from sim import expert
from sim import tabletop as T

FPS = 10
IMAGE_SIZE = 224
PROMPTS = (
    "pick up the {c} cube",
    "grab the {c} cube",
    "pick up the {c} block",
    "lift the {c} one",
)


def record_episode(model, data, renderer, rng) -> dict | None:
    T.reset(model, data, rng)
    color = str(rng.choice(list(T.COLORS)))
    task = str(rng.choice(PROMPTS)).format(c=color)
    substeps = int(round(1 / (FPS * model.opt.timestep)))

    frames = {"image": [], "wrist_image": [], "state": [], "actions": []}
    for _, target in expert.actions(expert.plan(model, data, color), data.ctrl[:6], FPS):
        for key, cam in (("image", T.SCENE_CAM), ("wrist_image", "gripper_cam")):
            renderer.update_scene(data, camera=cam)
            frames[key].append(renderer.render().copy())
        frames["state"].append(data.qpos[:6].astype(np.float32))
        frames["actions"].append(target.astype(np.float32))
        data.ctrl[:6] = target
        for _ in range(substeps):
            mujoco.mj_step(model, data)

    if not expert.lifted(model, data, color):
        return None
    out = {k: np.stack(v) for k, v in frames.items()}
    out["task"] = np.array(task)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300, help="successful episodes to keep")
    parser.add_argument("--out", type=Path, default=Path("data/sim_pick"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    model = T.load()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, IMAGE_SIZE, IMAGE_SIZE)
    rng = np.random.default_rng(args.seed)

    kept = tried = 0
    while kept < args.episodes:
        tried += 1
        ep = record_episode(model, data, renderer, rng)
        if ep is None:
            continue
        np.savez_compressed(args.out / f"episode_{kept:05d}.npz", **ep)
        kept += 1
        if kept % 25 == 0:
            print(f"{kept}/{args.episodes} kept ({tried} tried)", flush=True)

    meta = {"fps": FPS, "image_size": IMAGE_SIZE, "episodes": kept, "tried": tried, "seed": args.seed,
            "state": "joint angles (rad): shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper",
            "actions": "absolute joint-position targets (rad), same order"}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {kept} episodes from {tried} tries -> {args.out}")


if __name__ == "__main__":
    main()
