"""Watch the v3 place task (real cameras, wooden blocks, the bowl): the scripted expert or a trained policy.

    .venv/bin/mjpython -m sim.watch_place                     # live viewer, scripted expert, new layout each episode
    .venv/bin/mjpython -m sim.watch_place --policy wss://...  # live viewer, a served policy drives the arm
    .venv/bin/python -m sim.watch_place --video watch.mp4     # no viewer: scene + wrist camera side by side, 6 episodes
    .venv/bin/python -m sim.watch_place --replay sim_runs/v3_place --video recorded.mp4   # what the policy trains on

Viewer keys (MuJoCo's own, plus ours): space = skip to the next episode, P = pause/resume, [ / ] = cycle cameras
(free view, scene_cam = the real scene camera, gripper_cam = the wrist camera), double-click = select a body.
The terminal prints each prompt, the expert's phases, and success. --eval --seed 1000 shows the sim eval layouts;
--record --seed S --noise 0.04 shows what `sim.record --seed S` will record (worker 0), DART noise included.
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np

from sim.expert2 import PlaceExpert
from sim.pickworld import EVAL_STREAM, RECORD_STREAM, SCENE_CAM, PickWorld
from sim.record import FPS, make_renderer, render


def _layout_ids(args, i: int) -> list[int]:
    """RNG ids for layout i: the recorder's (worker 0, try i), the eval's (episode i), or a plain stream."""
    if args.record:
        return [RECORD_STREAM, args.seed, 0, i]
    if args.eval:
        return [EVAL_STREAM, args.seed, i, 0]
    return [args.seed, i]


def expert_actions(world, ep, rng, noise, pace=0.25, retry=0.10, recovery=0.20):
    kind = rng.uniform()  # same split as sim.record: retry, recovery (starts off target), normal
    expert = PlaceExpert(world, rng, noise=noise, offset=0.01 if noise else 0.0, pace=pace, retry=kind < retry,
                         recover=retry <= kind < retry + recovery)
    for phase, label, executed in expert.run(ep, FPS):
        yield phase, executed


def policy_actions(world, ep, client, renderer, execute=5, max_steps=150):
    from sim.eval_policy import observe

    step = 0
    while step < max_steps:
        obs, _, _ = observe(world.model, world.data, renderer, ep.prompt)
        for a in np.asarray(client.infer(obs)["actions"])[:execute]:
            yield "policy", a
            step += 1


def run_viewer(args):
    import mujoco.viewer

    world = PickWorld("v3", "place")
    m, d = world.model, world.data
    substeps = int(round(1 / (FPS * m.opt.timestep)))
    client = renderer = None
    if args.policy:
        from sim.policy_client import PolicyClient

        client, renderer = PolicyClient(args.policy), make_renderer(world)
    state = {"skip": False, "pause": False}

    def on_key(key):
        if key == 32:  # space
            state["skip"] = True
        elif key == ord("P"):
            state["pause"] = not state["pause"]

    wins = total = 0
    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
        i = 0
        while viewer.is_running():
            rng = np.random.default_rng(_layout_ids(args, i))
            ep = world.reset(rng)
            i += 1
            print(f"\n[{i}] \"{ep.prompt}\"  target {ep.target.name}")
            viewer.sync()
            time.sleep(0.8)
            acts = (policy_actions(world, ep, client, renderer) if client
                    else expert_actions(world, ep, rng, args.noise, args.pace, args.retry, args.recovery))
            phase_now, held = None, 0
            try:
                for phase, a in acts:
                    while state["pause"] and viewer.is_running():
                        time.sleep(0.05)
                    if state["skip"] or not viewer.is_running():
                        break
                    if phase != phase_now and not client:
                        print(f"   {phase}")
                        phase_now = phase
                    t0 = time.perf_counter()
                    d.ctrl[:6] = a
                    for _ in range(substeps):
                        mujoco.mj_step(m, d)
                    viewer.sync()
                    held = held + 1 if world.success(ep) else 0
                    if client and held >= 10:
                        break
                    time.sleep(max(0.0, args.slow / FPS - (time.perf_counter() - t0)))
            except RuntimeError as e:
                print(f"   expert gave up: {e}")
            for _ in range(substeps * 10):  # let it settle, then score
                mujoco.mj_step(m, d)
            viewer.sync()
            if not state["skip"]:
                total += 1
                wins += world.success(ep)
                print(f"   {'SUCCESS' if world.success(ep) else 'failed'}   ({wins}/{total})")
            state["skip"] = False
            time.sleep(1.2)


def frame(world, renderer):
    """Scene camera | wrist camera, each at the policy's 224 px."""
    return np.hstack([render(renderer, world.data, SCENE_CAM), render(renderer, world.data, "gripper_cam")])


def write_video(frames, path, fps):
    h, w, _ = frames[0].shape
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", str(path)],
                            stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"wrote {path} ({len(frames)} frames)")


def run_video(args):
    frames = []
    if args.replay:  # the recorded training episodes themselves, exactly as stored
        files = sorted(glob.glob(str(Path(args.replay) / "*.npz")))[: args.episodes]
        for f in files:
            e = np.load(f)
            print(f"{Path(f).name}: \"{e['task']}\"")
            frames += [np.hstack([a, b]) for a, b in zip(e["image"], e["wrist_image"])]
            frames += [frames[-1]] * 5
        return write_video(frames, args.video, FPS)
    world = PickWorld("v3", "place")
    m, d = world.model, world.data
    renderer = make_renderer(world)
    substeps = int(round(1 / (FPS * m.opt.timestep)))
    client = None
    if args.policy:
        from sim.policy_client import PolicyClient

        client = PolicyClient(args.policy)
    for i in range(args.episodes):
        rng = np.random.default_rng(_layout_ids(args, i))
        ep = world.reset(rng)
        acts = policy_actions(world, ep, client, renderer) if client else expert_actions(world, ep, rng, args.noise, args.pace, args.retry, args.recovery)
        try:
            held = 0
            for _, a in acts:
                d.ctrl[:6] = a
                for _ in range(substeps):
                    mujoco.mj_step(m, d)
                frames.append(frame(world, renderer))
                held = held + 1 if world.success(ep) else 0
                if client and held >= 10:
                    break
        except RuntimeError:
            pass
        for _ in range(substeps * 10):
            mujoco.mj_step(m, d)
        print(f"[{i + 1}] \"{ep.prompt}\": {'SUCCESS' if world.success(ep) else 'failed'}")
        frames += [frame(world, renderer)] * 8
    write_video(frames, args.video, FPS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=None, help="served policy wss://... (default: the scripted expert)")
    ap.add_argument("--seed", type=int, default=0, help="layout seed (with --eval, 1000 = the sim eval layouts)")
    ap.add_argument("--eval", action="store_true", help="draw layouts from the eval RNG stream (as sim.eval_policy)")
    ap.add_argument("--record", action="store_true",
                    help="the layouts sim.record makes with this --seed (worker 0's tries, in order)")
    ap.add_argument("--noise", type=float, default=0.0, help="expert DART noise, as in recording (0.04 max)")
    ap.add_argument("--pace", type=float, default=0.25, help="expert phase-duration jitter, as recorded (v5)")
    ap.add_argument("--retry", type=float, default=0.10, help="fraction of episodes with a deliberate miss + regrasp")
    ap.add_argument("--recovery", type=float, default=0.20, help="fraction of episodes that start off target (real-style)")
    ap.add_argument("--slow", type=float, default=1.0, help="playback slowdown (2 = half speed)")
    ap.add_argument("--video", type=Path, default=None, help="render to an mp4 instead of opening the viewer")
    ap.add_argument("--episodes", type=int, default=6, help="with --video")
    ap.add_argument("--replay", default=None, help="with --video: a recording dir of .npz episodes to play back")
    args = ap.parse_args()
    if args.video:
        run_video(args)
    else:
        run_viewer(args)


if __name__ == "__main__":
    main()
