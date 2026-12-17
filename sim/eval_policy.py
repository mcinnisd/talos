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

--layouts FILE (with --v2) runs a frozen eval set (sim/eval_set.py) instead of drawing layouts from the seed:
the same scenes on any machine and after any later change to pickworld's draws. --passes N runs the whole set
N times (the policy samples its actions, so passes differ; the spread between passes is the eval's own noise).
--telemetry DIR saves each episode's joint states, commands and target path as npz. Every row carries a stage
(neither < reached < grasped < over_bowl < placed), the same ladder the real test is scored on.

    python -m sim.eval_policy wss://... --v2 --layouts docs/test_set/sim_eval_v5.json --passes 3 \
        --out docs/results/x.json --telemetry runs/x
    python -m sim.eval_policy expert --v2 --layouts docs/test_set/sim_eval_v5.json   # scripted expert = the ceiling
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from sim import eval_set, expert
from sim import tabletop as T
from sim.chunk_executor import (
    MODES,
    ChunkExecutor,
    LatencyModel,
    SimulatedLink,
    request_period,
    smoothness,
)
from sim.pickworld import BOWL, PickWorld
from sim.policy_client import PolicyClient
from sim.record import FPS, IMAGE_SIZE, make_renderer, render

ACTION_HORIZON = 10
STAGES = ("neither", "reached", "grasped", "over_bowl", "placed")  # as robot/run_policy.py STAGE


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
                   frames_dir: Path | None = None, ensemble: float | None = None, on_step=None,
                   trace: dict | None = None) -> dict:
    """One closed-loop episode on an already reset PickWorld. on_step() runs after every control step.

    `trace`, if given, is filled with per-step arrays: state (joints before the step), action (the command),
    target_pos, and query (1 where a new chunk was requested).
    """
    m, d = world.model, world.data
    grip = {g for g in range(m.ngeom) if m.geom_contype[g]
            and m.geom_bodyid[g] in (m.body("gripper").id, m.body("moving_jaw_so101_v1").id)}
    target, z0 = ep.target, world.object_pose(ep.target)[0][2]
    substeps = int(round(1 / (FPS * m.opt.timestep)))
    step, latencies, lifted_for, touched, zmax, wrong, over = 0, [], 0, False, z0, False, False
    log = collections.defaultdict(list)
    inner = BOWL["outer_radius"] - BOWL["wall"]
    predictions = collections.defaultdict(list)  # step -> actions predicted for it, oldest first
    while step < max_steps and lifted_for < 10:  # success: held up for 1 s
        obs, scene, wrist = observe(m, d, renderer, ep.prompt)
        t0 = time.perf_counter()
        chunk = np.asarray(client.infer(obs)["actions"])
        latencies.append(time.perf_counter() - t0)
        n_queries = len(latencies)
        if ensemble is not None:
            for j, a in enumerate(chunk):
                predictions[step + j].append(a)
            preds = np.array(predictions.pop(step))
            weights = np.exp(-ensemble * np.arange(len(preds)))
            chunk = [weights @ preds / weights.sum()]
        for action in chunk[: 1 if ensemble is not None else execute]:
            if frames_dir is not None:
                np.save(frames_dir / f"{step:04d}.npy", np.concatenate([scene, wrist], 1))
            if trace is not None:
                log["state"].append(d.qpos[:6].copy())
                log["action"].append(np.asarray(action, float)[:6].copy())
                log["query"].append(len(log["query"]) == 0 or n_queries != log["_q"][-1])
                log["_q"].append(n_queries)
            d.ctrl[:6] = action
            for _ in range(substeps):
                mujoco.mj_step(m, d)
                touched = touched or any(target.geom in (c.geom1, c.geom2) and (c.geom1 in grip or c.geom2 in grip)
                                         for c in d.contact[: d.ncon])
            step += 1
            if on_step is not None:
                on_step()
            pos = world.object_pose(target)[0]
            zmax = max(zmax, pos[2])
            if trace is not None:
                log["target_pos"].append(pos)
            over = over or (ep.bowl_xy is not None and pos[2] - z0 >= 0.02
                            and np.linalg.norm(pos[:2] - ep.bowl_xy) < inner)
            wrong = wrong or any(world.object_pose(o)[0][2] > o.half_height + 0.04 for o in ep.objects if o is not target)
            lifted_for = lifted_for + 1 if world.success(ep) else 0
            if lifted_for >= 10:
                break
    success = lifted_for >= 10
    failure = (None if success else "wrong_object" if wrong else "miss" if not touched
               else "failed_grasp" if zmax - z0 < 0.02 else "missed_bowl" if ep.task == "place" else "drop")
    stage = ("placed" if success and ep.task == "place" else "over_bowl" if over
             else "grasped" if zmax - z0 >= 0.02 else "reached" if touched else "neither")
    if trace is not None:
        log.pop("_q", None)
        trace.update({k: np.asarray(v) for k, v in log.items()})
    width = 2000 * min(h for _, h in target.closing_half_widths())  # mm across the jaws
    return {"prompt": ep.prompt, "category": ep.category, "heldout_phrasing": ep.heldout_phrasing,
            "target": target.name, "shape": target.shape, "width_mm": round(width, 1),
            "width_bin": "20-25" if width < 25 else "25-30" if width < 30 else "30-36",
            "success": success, "failure": failure, "stage": stage, "wrong_object": bool(wrong), "steps": step,
            "latency_ms": 1000 * float(np.median(latencies))}


class ExpertPolicyV2:
    """The scripted PickWorld expert behind the policy interface: the ceiling for a layout set.

    Plans when a new episode starts (begin()), then hands out its commands one step at a time. It reads
    privileged state, so use it with --execute 1 semantics: main_v2 forces execute=1 for it.
    """

    metadata = {"policy": "scripted expert (sim/expert2.py), noise 0"}

    def __init__(self, world: PickWorld, pace: float = 0.25, seed: int = 0):
        self.world, self.pace, self.seed = world, pace, seed
        self._gen = self._last = None

    def begin(self, ep, index: int) -> None:
        from sim.expert2 import PickExpert, PlaceExpert

        cls = PlaceExpert if ep.task == "place" else PickExpert
        # Seeded by the layout id, so a split or resumed run replays the same plan. A layout the planner refuses
        # ("no feasible grasp", deterministic) is one the recorder would have redrawn: the expert then holds still.
        self._gen = cls(self.world, np.random.default_rng([self.seed, index]), noise=0.0, pace=self.pace).run(ep, FPS)
        self._last = self.world.data.ctrl[:6].copy()

    def infer(self, obs: dict) -> dict:
        try:
            _, _, self._last = next(self._gen)
        except (StopIteration, RuntimeError):  # plan finished, or no feasible grasp: hold
            pass
        return {"actions": np.asarray(self._last)[None]}

    def close(self) -> None:
        pass


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def summarize_passes(results: list[dict]) -> dict:
    """Per-pass counts, the pooled rate, per-layout consistency and the stage ladder."""
    passes = sorted({r.get("pass", 0) for r in results})
    per_pass = [sum(r["success"] for r in results if r.get("pass", 0) == p) for p in passes]
    n = sum(1 for r in results if r.get("pass", 0) == passes[0])
    by_layout = collections.defaultdict(list)
    for r in results:
        by_layout[r.get("layout", id(r))].append(r["success"])
    lo, hi = wilson(sum(per_pass), len(results))
    reached = {s: sum(STAGES.index(r["stage"]) >= i for r in results) for i, s in enumerate(STAGES) if i}
    out = {"episodes_per_pass": n, "passes": len(passes), "placed_per_pass": per_pass,
           "rate": sum(per_pass) / len(results), "wilson95_pooled": [lo, hi],
           "layouts_always": sum(all(v) for v in by_layout.values()),
           "layouts_never": sum(not any(v) for v in by_layout.values()),
           "layouts_mixed": sum(any(v) and not all(v) for v in by_layout.values()),
           "reached_stage": reached, "wrong_object": sum(r["wrong_object"] for r in results)}
    print(f"\npasses: {per_pass} of {n}; pooled {100 * out['rate']:.1f}% (95% {100 * lo:.0f}-{100 * hi:.0f}, "
          "treats passes as independent)")
    print(f"  layouts: {out['layouts_always']} always, {out['layouts_mixed']} mixed, {out['layouts_never']} never")
    print("  got at least as far as: " + ", ".join(f"{k} {v}" for k, v in reached.items())
          + f"; wrong object lifted {out['wrong_object']}")
    return out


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


def set_start_pose(world: PickWorld, spec: str, layout_id: int):
    """Override the arm's start after the layout is set (objects stay put). spec: "rest" (no change), "wide:SEED"
    (sim/pickworld.py WIDE_START_DEG, drawn from [SEED, layout_id], so identical for every model), or a JSON file
    with {"starts": {"1": q, ..., "10": q}} (rad; layout i gets start (i mod N) + 1, e.g. the 2026-11-17 real starts
    in docs/test_set/real_starts_20261117.json). The gripper stays at V5_REST's. Returns the start used, or None."""
    from sim.pickworld import V5_REST

    if spec == "rest":
        return None
    if spec.startswith("wide:"):
        old = world.start_noise
        world.start_noise = "wide"
        try:
            q = world._start_pose(np.random.default_rng([int(spec[5:]), layout_id]), 0.15)
        finally:
            world.start_noise = old
    else:
        starts = json.loads(Path(spec).read_text())["starts"]
        keys = sorted(starts, key=int)
        q = np.array(starts[keys[layout_id % len(keys)]], float)
    q = q.copy()
    q[5] = V5_REST[5]
    m, d = world.model, world.data
    d.qpos[:6] = q
    d.qvel[:] = 0
    d.ctrl[:6] = q
    mujoco.mj_forward(m, d)
    return q


def main_v2(args) -> None:
    frozen = eval_set.load(args.layouts) if args.layouts else None
    if frozen:
        args.world, args.task = frozen["world"], frozen["task"]
    world = PickWorld(args.world, args.task, params=args.params)
    renderer = make_renderer(world)
    is_expert = args.url == "expert"
    client = ExpertPolicyV2(world) if is_expert else PolicyClient(args.url)
    print("server:", client.metadata)
    layouts = frozen["layouts"][args.skip: args.skip + args.episodes] if frozen else None
    n = len(layouts) if frozen else args.episodes
    if args.telemetry:
        args.telemetry.mkdir(parents=True, exist_ok=True)
    results = []
    for p in range(args.passes):
        for i in range(n):
            ep = eval_set.restore(world, layouts[i]) if frozen else eval_set.draw(world, args.seed, i)[0]
            lid = layouts[i]["id"] if frozen else i  # the layout's own id, also under --skip
            start_q = set_start_pose(world, args.start_pose, lid)
            if is_expert:
                client.begin(ep, lid)
            frames = None
            if args.save_frames:
                frames = args.save_frames / (f"ep{lid:03d}" if args.passes == 1 else f"pass{p}_ep{lid:03d}")
                frames.mkdir(parents=True, exist_ok=True)
            trace = {} if args.telemetry else None
            limit = 300 if ep.task == "place" else 90  # place: 30 s, the real limit
            r = run_episode_v2(client, world, renderer, ep, execute=1 if is_expert else args.execute,
                               frames_dir=frames, ensemble=args.ensemble, trace=trace,
                               max_steps=limit)
            r.update(layout=lid, **{"pass": p})
            if start_q is not None:
                r["start_q_deg"] = np.round(np.degrees(start_q), 2).tolist()
            results.append(r)
            if trace is not None:
                np.savez_compressed(args.telemetry / f"pass{p}_layout{r['layout']:03d}.npz", prompt=r["prompt"],
                                    target=r["target"], stage=r["stage"], success=r["success"], **trace)
            print(f"pass {p} ep {i:3d} {r['prompt']!r:44} {r['target']:16} success={r['success']!s:5} "
                  f"{r['stage']:9} {r['failure'] or '':12} steps={r['steps']} latency={r['latency_ms']:.0f} ms",
                  flush=True)
        summarize_v2([r for r in results if r["pass"] == p])
    summary = summarize_passes(results)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "server": str(client.metadata), "seed": frozen["seed"] if frozen else args.seed,
            "layouts": {"file": str(args.layouts), "name": frozen["name"], "sha256": frozen["sha256"]} if frozen else None,
            "sim_params": {"name": world.params["name"], "sha256": world.params["sha256"]} if world.params else None,
            "execute": args.execute, "ensemble": args.ensemble, "passes": args.passes, "start_pose": args.start_pose,
            "summary": summary,
            "results": results}, indent=1))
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
    parser.add_argument("--episodes", type=int, default=None, help="default 30; with --layouts, the whole file")
    parser.add_argument("--seed", type=int, default=1000, help="held out from recording seeds")
    parser.add_argument("--prompt", default=None, help="fixed prompt; its colour is inferred for scoring")
    parser.add_argument("--execute", type=int, default=5)
    parser.add_argument("--save-frames", type=Path, default=None)
    parser.add_argument("--v2", action="store_true", help="PickWorld eval set (varied objects and prompts)")
    parser.add_argument("--out", type=Path, default=None, help="v2: write per-episode results as JSON")
    parser.add_argument("--layouts", type=Path, default=None,
                        help="v2: frozen eval set from sim/eval_set.py (sets --world and --task; --episodes = first N)")
    parser.add_argument("--params", default=None, help="v2: sim physics file (sim/params/<name>.json or a path); "
                        "default = the constants in pickworld.py, which equal v5")
    parser.add_argument("--skip", type=int, default=0, help="v2 --layouts: start at this layout (to split or resume a set)")
    parser.add_argument("--start-pose", default="rest", help="v2: rest | wide:SEED | starts JSON file (see "
                        "set_start_pose)")
    parser.add_argument("--passes", type=int, default=1, help="v2: run the whole set this many times")
    parser.add_argument("--telemetry", type=Path, default=None, help="v2: folder for per-episode npz traces")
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
    if args.layouts and not args.v2:
        parser.error("--layouts needs --v2")
    if args.episodes is None:
        args.episodes = 10**9 if args.layouts else 30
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
