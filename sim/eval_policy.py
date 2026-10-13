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

That default (`--mode sync`) freezes the sim while the policy thinks, which a
real arm can't do. The async modes keep the arm moving: replies arrive after a
simulated round trip (`--latency-ms`, `--latency-p90-ms`, `--drop-prob`) and
sim/chunk_executor.py merges them at `--control-hz`:

    python -m sim.eval_policy wss://... --mode blend --latency-ms 439 --latency-p90-ms 554
    python -m sim.eval_policy expert --mode naive --latency-ms 400   # no GPU: scripted
                                                                     # expert as an oracle policy

See docs/latency_robust_control.md for the experiment plan.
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
from sim.pickworld import EVAL_STREAM, PickWorld
from sim.chunk_executor import MODES, ChunkExecutor, LatencyModel, SimulatedLink, request_period, smoothness
from sim.policy_client import PolicyClient
from sim.record import FPS, IMAGE_SIZE, make_renderer, render

ACTION_HORIZON = 10


class ExpertOracle:
    """The scripted expert behind the policy interface, for testing execution without a GPU.

    Plans once per episode (detected by sim time going backwards) from privileged
    cube poses, then answers each request with the next ACTION_HORIZON steps of
    that plan at the current sim time. A perfect, open-loop "policy": any
    failure under latency is the executor's fault, not the model's.
    """

    metadata = {"policy": "scripted expert oracle"}

    def __init__(self, model, data, horizon: int = ACTION_HORIZON):
        self.model, self.data, self.horizon = model, data, horizon
        self._traj = None
        self._t_last = np.inf

    def infer(self, obs: dict) -> dict:
        if self._traj is None or self.data.time < self._t_last:
            color = next(c for c in T.COLORS if c in obs["prompt"].lower())
            wps = expert.plan(self.model, self.data, color)
            self._traj = np.stack([q for _, q in expert.actions(wps, self.data.ctrl[:6], FPS)])
        self._t_last = self.data.time
        i = int(round(self.data.time * FPS))
        idx = np.clip(np.arange(i, i + self.horizon), 0, len(self._traj) - 1)
        return {"actions": self._traj[idx]}

    def close(self) -> None:
        pass


def observe(model, data, renderer, prompt: str) -> tuple[dict, np.ndarray, np.ndarray]:
    imgs = [render(renderer, data, cam) for cam in (T.SCENE_CAM, "gripper_cam")]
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
            lifted_for = lifted_for + 1 if world.success(ep) else 0
            if lifted_for >= 10:
                break
    success = lifted_for >= 10
    failure = (None if success else "wrong_object" if wrong else "miss" if not touched
               else "failed_grasp" if zmax - z0 < 0.02 else "missed_bowl" if ep.task == "place" else "drop")
    width = 2000 * min(h for _, h in target.closing_half_widths())  # mm across the jaws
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
    wrong = collections.defaultdict(list)
    for r in results:
        wrong[r["category"]].append(r["failure"] == "wrong_object")
    print("  wrong object by category: " + ", ".join(f"{k}: {sum(v)}/{len(v)}" for k, v in sorted(wrong.items())))


def main_v2(args) -> None:
    world = PickWorld(args.world, args.task)
    renderer = make_renderer(world)
    client = PolicyClient(args.url)
    print("server:", client.metadata)
    results = []
    for i in range(args.episodes):
        if args.world == "v3":  # own RNG stream (never a recording layout); retry the rare layout that can't fit
            ep = None
            for retry in range(10):
                try:
                    ep = world.reset(np.random.default_rng([EVAL_STREAM, args.seed, i, retry]), heldout=i % 4 == 0)
                    break
                except RuntimeError:
                    continue
            if ep is None:
                raise RuntimeError(f"eval layout {i} never fit")
        else:
            ep = world.reset(np.random.default_rng([args.seed, i]), heldout=i % 4 == 0)
        frames = None
        if args.save_frames:
            frames = args.save_frames / f"ep{i:03d}"
            frames.mkdir(parents=True, exist_ok=True)
        r = run_episode_v2(client, world, renderer, ep, execute=args.execute, frames_dir=frames, ensemble=args.ensemble,
                           max_steps=250 if ep.task == "place" else 90)  # place: 25 s (v5: room for a retry)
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


def run_episode_async(client, model, data, renderer, rng, mode: str, latency: LatencyModel,
                      color=None, prompt=None, max_steps=90, replan_every=5, control_hz=100,
                      blend_s=0.2, vmax=None, max_in_flight=1, adaptive=False) -> dict:
    """Like run_episode, but the arm keeps moving while the policy answers.

    Every control tick (control_hz) the executor produces a command; a new request
    goes out every `replan_every` policy steps, if fewer than `max_in_flight` are
    pending. `adaptive` shortens that period to fit the latency budget
    (chunk_executor.request_period) using the observed p90 delay. Replies
    arrive after a delay sampled from `latency`.
    """
    T.reset(model, data, rng)
    color = color or str(rng.choice(list(T.COLORS)))
    prompt = prompt or f"pick up the {color} cube"
    dt = model.opt.timestep
    n_sub = max(1, int(round(1 / (control_hz * dt))))
    dt_ctrl = n_sub * dt
    ticks_per_step = int(round(1 / (FPS * dt_ctrl)))

    link = SimulatedLink(lambda obs: np.asarray(client.infer(obs)["actions"])[:, :6], latency,
                         max_in_flight=max_in_flight)
    horizon_s = ACTION_HORIZON / FPS
    ex = ChunkExecutor(data.ctrl[:6], 1 / FPS, mode, blend_s=blend_s, vmax=vmax)
    t_last_req, lifted_for, cmds, qs = -np.inf, 0, [], []
    for tick in range(max_steps * ticks_per_step):
        t = data.time
        reply = link.poll(t)
        if reply is not None:
            ex.on_chunk(*reply)
        period = replan_every / FPS
        if adaptive:
            period = request_period(period, horizon_s, link.delay_estimate(), 1 / FPS)
        if not link.busy and t - t_last_req >= period - 1e-9:
            obs, _, _ = observe(model, data, renderer, prompt)
            link.submit(obs, t, ex.cmd)
            t_last_req = t
        data.ctrl[:6] = ex.step(t + dt_ctrl, dt_ctrl)
        for _ in range(n_sub):
            mujoco.mj_step(model, data)
        cmds.append(data.ctrl[:6].copy())
        qs.append(data.qpos[:6].copy())
        if (tick + 1) % ticks_per_step == 0:
            lifted_for = lifted_for + 1 if expert.lifted(model, data, color) else 0
            if lifted_for >= 10:
                break
    wrong = [c for c in T.COLORS if c != color and T.cube_pose(model, data, c)[0][2] > 0.05]
    return {"color": color, "prompt": prompt, "success": lifted_for >= 10, "wrong_cube": wrong,
            "steps": (tick + 1) // ticks_per_step,
            "latency_ms": 1000 * float(np.median(link.delays)) if link.delays else float("nan"),
            "stale_s": ex.stale_time, "dropped": link.dropped, "requests": link.sent,
            **smoothness(np.array(cmds), np.array(qs), dt_ctrl)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="policy server wss://... or 'expert' for the scripted oracle")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1000, help="held out from recording seeds")
    parser.add_argument("--prompt", default=None, help="fixed prompt; its colour is inferred for scoring")
    parser.add_argument("--execute", type=int, default=5)
    parser.add_argument("--save-frames", type=Path, default=None)
    parser.add_argument("--v2", action="store_true", help="PickWorld eval set (varied objects and prompts)")
    parser.add_argument("--out", type=Path, default=None, help="v2: write per-episode results as JSON")
    parser.add_argument("--world", choices=("v2", "v3"), default="v2", help="v2: PickWorld cameras (v3 = real cameras)")
    parser.add_argument("--task", choices=("lift", "place"), default="lift", help="v2: place = into the bowl")
    parser.add_argument("--ensemble", type=float, default=None, help="v2: temporal-ensemble decay K (ACT uses 0.01)")
    parser.add_argument("--mode", choices=("sync", *MODES), default="sync",
                        help="sync = sim freezes during inference (old behaviour); others run async")
    parser.add_argument("--latency-ms", type=float, default=439.0, help="median simulated round trip (async)")
    parser.add_argument("--latency-p90-ms", type=float, default=554.0, help="p90 round trip; 0 = fixed delay")
    parser.add_argument("--drop-prob", type=float, default=0.0, help="fraction of requests lost (async)")
    parser.add_argument("--control-hz", type=float, default=100.0)
    parser.add_argument("--blend-s", type=float, default=0.2, help="crossfade length for --mode blend")
    parser.add_argument("--vmax", type=float, default=None, help="command rate limit, rad/s per joint")
    parser.add_argument("--max-in-flight", type=int, default=1, help="pipelined requests (async)")
    parser.add_argument("--adaptive", action="store_true",
                        help="shorten the request period to fit the latency budget (async)")
    args = parser.parse_args()
    if args.mode != "sync" and args.save_frames:
        parser.error("--save-frames is only supported with --mode sync")
    if args.v2 and args.mode != "sync":
        parser.error("--mode other than sync is not ported to --v2 yet")
    if args.v2:
        main_v2(args)
        return

    color = next((c for c in T.COLORS if args.prompt and c in args.prompt.lower()), None)
    model = T.load()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, IMAGE_SIZE, IMAGE_SIZE)
    client = ExpertOracle(model, data) if args.url == "expert" else PolicyClient(args.url)
    print("server:", client.metadata)
    rng = np.random.default_rng(args.seed)
    latency = LatencyModel(args.latency_ms, args.latency_p90_ms or None, args.drop_prob,
                           np.random.default_rng(args.seed + 1))

    results = []
    for i in range(args.episodes):
        frames = None
        if args.save_frames:
            frames = args.save_frames / f"ep{i:03d}"
            frames.mkdir(parents=True, exist_ok=True)
        if args.mode == "sync":
            r = run_episode(client, model, data, renderer, rng, color=color, prompt=args.prompt,
                            execute=args.execute, frames_dir=frames)
        else:
            r = run_episode_async(client, model, data, renderer, rng, args.mode, latency, color=color,
                                  prompt=args.prompt, replan_every=args.execute, control_hz=args.control_hz,
                                  blend_s=args.blend_s, vmax=args.vmax, max_in_flight=args.max_in_flight,
                                  adaptive=args.adaptive)
        results.append(r)
        extra = "" if args.mode == "sync" else (
            f" stale={r['stale_s']:.2f}s jump={r['max_step_rad']:.3f} jerk={r['rms_jerk']:.0f}")
        print(f"ep {i:3d} {r['prompt']!r:32} success={r['success']!s:5} wrong={r['wrong_cube']} "
              f"steps={r['steps']} latency={r['latency_ms']:.0f} ms{extra}", flush=True)

    ok = sum(r["success"] for r in results)
    print(f"\nsuccess {ok}/{len(results)} = {100 * ok / len(results):.0f}%")
    for c in T.COLORS:
        rs = [r for r in results if r["color"] == c]
        if rs:
            print(f"  {c:5}: {sum(r['success'] for r in rs)}/{len(rs)}")
    print(f"  wrong cube lifted: {sum(bool(r['wrong_cube']) for r in results)}")
    if args.mode != "sync":
        def med(k):
            return float(np.median([r[k] for r in results]))
        print(f"  mode {args.mode}: median stale {med('stale_s'):.2f} s, max command step "
              f"{med('max_step_rad'):.3f} rad, rms jerk {med('rms_jerk'):.0f} rad/s^3, "
              f"dropped {sum(r['dropped'] for r in results)}, requests/ep {med('requests'):.0f}")
    client.close()


if __name__ == "__main__":
    main()
