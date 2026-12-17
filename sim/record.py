"""Record scripted-expert pick episodes for π₀ fine-tuning.

    python -m sim.record --episodes 300 --out data/sim_pick                  # v1: 3 cubes
    python -m sim.record --v2 --episodes 1000 --workers 4 --out data/sim_pick_v2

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

v2 (--v2) records sim/pickworld.py scenes with the sim/expert2.py expert. Each
episode draws a DART noise level sigma ~ U(0, --noise): the arm executes the
expert's label plus noise, and `actions` stores the clean label, so the data
shows how to get back on the plan. Extra keys: category ("color",
"color_shape", "spatial"), target (e.g. "red_cylinder"), target_half (geom
half-sizes, m), noise (sigma, rad).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from sim import expert
from sim import tabletop as T
from sim import expert2
from sim.expert2 import PickExpert, PlaceExpert
from sim.pickworld import RECORD_STREAM, PickWorld

FPS = 10
V3_RENDER_SCALE = 2  # v3: render 448 px and area-downsample to 224, like real 480 px frames shrunk to 224
IMAGE_SIZE = 224


def make_renderer(world) -> mujoco.Renderer:
    scale = V3_RENDER_SCALE if getattr(world, "version", "v2") == "v3" else 1
    return mujoco.Renderer(world.model, IMAGE_SIZE * scale, IMAGE_SIZE * scale)


def render(renderer, data, cam: str) -> np.ndarray:
    """One RGB frame at IMAGE_SIZE; larger renders are area-averaged down (anti-aliased like a real camera)."""
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    if img.shape[0] > IMAGE_SIZE:
        import cv2

        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return img.copy()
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


def _git_sha() -> str:
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "sim"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def record_episode_v2(world: PickWorld, renderer, rng, noise: float, offset: float = 0.0, pace: float = 0.0,
                      retry: float = 0.0, recovery: float = 0.0) -> dict | None:
    try:
        ep = world.reset(rng)
    except RuntimeError:  # layout didn't fit
        return None
    layout = world.snapshot(ep)
    Expert = PlaceExpert if ep.task == "place" else PickExpert
    sigma = float(rng.uniform(0, noise))
    kind = rng.uniform()  # v5 episode type: retry (empty close + regrasp), recovery (off-target + slow fix), normal
    want_retry = kind < retry
    want_recover = retry <= kind < retry + recovery
    m, d = world.model, world.data
    substeps = int(round(1 / (FPS * m.opt.timestep)))
    frames = {"image": [], "wrist_image": [], "state": [], "actions": []}
    try:
        expert = Expert(world, rng, noise=sigma, offset=offset, pace=pace, retry=want_retry, recover=want_recover)
        for _, label, executed in expert.run(ep, FPS):
            for key, cam in (("image", T.SCENE_CAM), ("wrist_image", "gripper_cam")):
                frames[key].append(render(renderer, d, cam))
            frames["state"].append(d.qpos[:6].astype(np.float32))
            frames["actions"].append(label.astype(np.float32))
            d.ctrl[:6] = executed
            for _ in range(substeps):
                mujoco.mj_step(m, d)
    except RuntimeError:  # no feasible grasp, or the bowl out of reach, for this layout
        return None
    if ep.task == "place":  # let the released object settle before judging (not recorded)
        for _ in range(substeps * 10):
            mujoco.mj_step(m, d)
    if not world.success(ep):
        return None
    out = {k: np.stack(v) for k, v in frames.items()}
    out.update({f"layout_{k}": v for k, v in layout.items()})
    out.update(task=np.array(ep.prompt), category=np.array(ep.category), target=np.array(ep.target.name),
               target_half=ep.target.half.astype(np.float32), noise=np.float32(sigma),
               retried=np.bool_(getattr(expert, "retried", False)), recovery=np.bool_(getattr(expert, "recovery_started", False)))
    return out


def record_v2(out: Path, episodes: int, seed: int, noise: float, worker: int = 0,
              offset: float = 0.0, world_version: str = "v2", task: str = "lift", pace: float = 0.0,
              retry: float = 0.0, recovery: float = 0.0, start_noise: str = "rest") -> tuple[int, int]:
    """Record `episodes` successful v2 episodes into `out`. Returns (kept, tried).

    Each try gets its own RNG stream (seed, worker, try), so any episode can be regenerated.
    """
    world = PickWorld(world_version, task)
    world.start_noise = start_noise
    renderer = make_renderer(world)
    kept = tried = 0
    while kept < episodes:
        ids = [seed, worker, tried] if world_version != "v3" else [RECORD_STREAM, seed, worker, tried]
        ep = record_episode_v2(world, renderer, np.random.default_rng(ids), noise, offset, pace, retry, recovery)
        if ep is not None:
            ep["rng_ids"] = np.array(ids)
        tried += 1
        if ep is None:
            continue
        np.savez_compressed(out / f"episode_w{worker}_{kept:05d}.npz", **ep)
        kept += 1
        if kept % 25 == 0:
            print(f"worker {worker}: {kept}/{episodes} kept ({tried} tried)", flush=True)
    renderer.close()
    return kept, tried


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300, help="successful episodes to keep")
    parser.add_argument("--out", type=Path, default=Path("data/sim_pick"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--v2", action="store_true", help="PickWorld scenes and the v2 expert with DART noise")
    parser.add_argument("--noise", type=float, default=0.04, help="v2: max DART sigma (rad), drawn per episode")
    parser.add_argument("--workers", type=int, default=1, help="v2: parallel recording processes")
    parser.add_argument("--offset", type=float, default=0.0, help="v2: max near-grasp offset (m), see PickExpert")
    parser.add_argument("--pace", type=float, default=0.0, help="v5: phase-duration jitter (0.25 = +-25 %%) and slower "
                        "descent/close; 0 = fixed v2/v3 timing")
    parser.add_argument("--retry", type=float, default=0.0, help="v5: fraction of episodes that miss the first grasp "
                        "on purpose and regrasp (0.10)")
    parser.add_argument("--recovery", type=float, default=0.0, help="v5: fraction of episodes whose descent ends "
                        "2-6 cm off and is corrected slowly, like the real recovery episodes (0.20)")
    parser.add_argument("--world", choices=("v2", "v3"), default="v2",
                        help="with --v2: PickWorld cameras; v3 = the calibrated real cameras")
    parser.add_argument("--task", choices=("lift", "place"), default="lift", help="with --v2: place = into the bowl")
    parser.add_argument("--start-noise", choices=("rest", "wide"), default="rest",
                        help="v3 place: rest = V5_REST +-3 deg (v5); wide = sim/pickworld.py WIDE_START_DEG "
                             "(wrist_roll -120..+30 deg and larger offsets on the other joints)")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.v2:
        counts = [args.episodes // args.workers + (w < args.episodes % args.workers) for w in range(args.workers)]
        jobs = [(args.out, n, args.seed, args.noise, w, args.offset, args.world, args.task, args.pace, args.retry, args.recovery,
                 args.start_noise) for w, n in enumerate(counts)]
        if args.workers > 1:
            import multiprocessing

            with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
                results = pool.starmap(record_v2, jobs)
        else:
            results = [record_v2(*jobs[0])]
        kept, tried = (sum(r[i] for r in results) for i in (0, 1))
        meta = {"fps": FPS, "image_size": IMAGE_SIZE, "episodes": kept, "tried": tried, "seed": args.seed,
                "world": f"sim/pickworld.py ({args.world})", "task": args.task,
                "render_scale": V3_RENDER_SCALE if args.world == "v3" else 1, "expert": "sim/expert2.py", "noise_max": args.noise,
                "offset_max": args.offset, "pace": args.pace, "retry_fraction": args.retry, "recovery_fraction": args.recovery, "start_noise": args.start_noise, "git_sha": _git_sha(),
                "rng": "v3: episode stream [RECORD_STREAM, seed, worker, try] (stored per episode as rng_ids)", "fixed_jaw_clearance": expert2.FIXED_JAW_CLEARANCE,
                "state": "joint angles (rad): shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper",
                "actions": "clean expert joint-position targets (rad, absolute), same order; executed = actions + "
                           "DART noise on the arm joints"}
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"done: {kept} episodes from {tried} tries -> {args.out}")
        return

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
