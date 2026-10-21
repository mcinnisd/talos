"""Run a served π₀.₅ policy on the real SO-101, one frozen test layout at a time. Runs on the Pi.

Each control tick (30 Hz) reads the follower and both cameras, and sends the executor's command through
RealArm.command (joint limits, per-call step cap) to the follower. Policy queries go out on a background thread,
so the loop (and the keys) never block on the network. A query sends the same observation the models trained on:
scene ("front") and wrist frames undistorted with the run2 intrinsics, centre 480x480 crop, area-resized to 224
(scripts/convert_real.py), and the follower state in sim radians (robot/real_arm.py), with the layout's prompt.
The reply is a chunk of 10 absolute joint targets at 10 Hz in sim radians.

  --mode sync (default) does what sim/eval_policy.py scored: hold still while the policy thinks, then play the
      first --execute (5) targets of the chunk, then ask again. The 30 s limit counts played policy steps (300,
      as in the sim place eval), not the time spent waiting for replies; wall time is capped at 2.5x.
  --mode blend keeps moving while it waits (sim/chunk_executor.py: chunks aligned to when the frame was taken,
      crossfaded over 0.2 s); a query goes out every --execute steps. Not what the sim evals used.

Safety: a chunk whose arm targets step more than 30 deg in one 10 Hz step (from the current command, or between
its own steps) freezes the arm; so does a 30 deg jump in the per-tick command. Frozen = hold the measured pose,
discard what the policy is computing. space = freeze / unfreeze (unfreeze asks the policy afresh), Enter = end the
trial now, q = end the trial and quit, Ctrl+C = stop at once (the arm keeps holding with torque on unless it is
at rest). Commands are also rate limited (--vmax) and LeRobot caps each step at 15 deg.

Between trials the arm holds still while you score, then folds back to the pose it started from (space freezes
that move too). The scene view with the next layout's outlines is at http://talos.local:8090 (as in
robot/layout_overlay.py). Per trial: <out>/layout_NN.mp4 (scene | wrist, 10 Hz), layout_NN.npz (joint log, chunks,
and the 224 images each query sent) and a line in <out>/results.jsonl.

    # dry run, no servos moving: MockFollower + a fake policy, real cameras
    ~/lerobot-venv/bin/python ~/talos/robot/run_policy.py mock --dry-run --layouts 1-3
    # dry run against the served model (arm still mocked: checks images, latency, chunks)
    ~/lerobot-venv/bin/python ~/talos/robot/run_policy.py wss://...modal.host --dry-run --label SIM --layouts 1
    # the real test
    ~/lerobot-venv/bin/python ~/talos/robot/run_policy.py wss://...modal.host --label SIM --layouts 1-20
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot.layout_overlay import (CALIB, PORT, MjpegServer, SceneCamera, card_lines, draw_layout,  # noqa: E402
                                  load_layouts)
from robot.real_arm import GripperMap, MockFollower, RealArm, action_to_robot, state_to_sim  # noqa: E402
from robot.record_real import CAMS, FOLLOWER, MAX_STEP, Keys, at_rest, connect_robot  # noqa: E402
from scripts.convert_real import image_fn  # noqa: E402
from sim.chunk_executor import ChunkExecutor  # noqa: E402

POLICY_HZ, HORIZON = 10, 10
CONTROL_HZ = 30
JUMP_RAD = np.radians(30.0)
TIME_LIMIT_S = 30.0
REST_SIM = np.radians([3.2, -104.0, 85.9, 65.5, -3.4, 2.5])  # = sim/pickworld.py V5_REST (the real folded rest)
FOLD_SPEED = 0.5  # rad/s per joint when folding back between trials
SCORES = {"p": "placed", "g": "grasped", "n": "neither"}


# --------------------------------------------------------------------------- robot side


class TickRobot:
    """Reads the robot once per tick; RealArm sees that reading instead of reading motors and cameras again."""

    def __init__(self, robot):
        self.robot, self.obs = robot, {}

    def refresh(self) -> dict:
        self.obs = self.robot.get_observation()
        return self.obs

    def get_observation(self) -> dict:
        return self.obs

    def send_action(self, action: dict) -> dict:
        return self.robot.send_action(action)


class DryRobot:
    """MockFollower (servos untouched) plus cameras: real ones opened directly, or grey frames."""

    def __init__(self, cams: dict | None):
        self.arm = MockFollower(alpha=0.3)
        self.arm.pos.update(action_to_robot(REST_SIM))
        self.cameras = cams or {}

    def connect(self) -> None:
        for cam in self.cameras.values():
            cam.connect()

    def get_observation(self) -> dict:
        obs = self.arm.get_observation()
        for name in ("front", "wrist"):
            cam = self.cameras.get(name)
            obs[name] = cam.read_latest() if cam is not None else np.full((480, 640, 3), 128, np.uint8)
        return obs

    def send_action(self, action: dict) -> dict:
        return self.arm.send_action(action)

    def disconnect(self) -> None:
        for cam in self.cameras.values():
            cam.disconnect()


def opencv_cams():
    from lerobot.cameras.opencv import OpenCVCameraConfig

    return {n: OpenCVCameraConfig(index_or_path=p, width=640, height=480, fps=30, fourcc="MJPG", warmup_s=5)
            for n, p in CAMS.items()}


# --------------------------------------------------------------------------- policy side


class MockPolicy:
    """Stand-in server: the arm sways its pan joint around the state it was given. `jump_at` = reply index that
    jumps 40 deg (exercises the guard)."""

    metadata = {"policy": "mock"}

    def __init__(self, latency_s: float = 0.4, jump_at: int | None = None):
        self.latency_s, self.jump_at, self.n = latency_s, jump_at, 0

    def infer(self, obs: dict) -> dict:
        assert obs["observation/image"].shape == (224, 224, 3) and obs["observation/wrist_image"].shape == (224, 224, 3)
        time.sleep(self.latency_s)
        q = np.asarray(obs["observation/state"], float)
        chunk = np.repeat(q[None], HORIZON, 0)
        chunk[:, 0] += 0.15 * np.sin(np.arange(1, HORIZON + 1) * 0.3 + self.n)
        if self.n == self.jump_at:
            chunk[:, 1] += np.radians(40)
        self.n += 1
        return {"actions": chunk}

    def close(self) -> None:
        pass


@dataclass
class Reply:
    gen: int
    t_obs: float
    t_arrive: float
    actions: np.ndarray
    q_start: np.ndarray
    obs: dict
    error: str | None = None


class PolicyWorker:
    """One request at a time on a background thread, which also turns the raw reading into the observation
    (`prepare`: undistort + crop + resize, ~25 ms on the Pi), so the control loop never waits on either.
    `gen` tags requests so replies from before a freeze are dropped."""

    def __init__(self, client, clock, prepare):
        self.client, self.clock, self.prepare = client, clock, prepare
        self._req: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._reply: Reply | None = None
        self.busy = False
        self.latencies: list[float] = []
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, raw: dict, t_obs: float, q_start: np.ndarray, gen: int) -> None:
        assert not self.busy
        self.busy = True
        self._req.put((dict(raw), t_obs, np.asarray(q_start, float).copy(), gen))

    def poll(self) -> Reply | None:
        with self._lock:
            r, self._reply = self._reply, None
        return r

    def _run(self) -> None:
        while True:
            raw, t_obs, q_start, gen = self._req.get()
            t_sent, obs = self.clock(), {}
            try:
                obs = self.prepare(raw)
                actions = np.asarray(self.client.infer(obs)["actions"], float)[:, :6]
                err = None
            except Exception as e:  # noqa: BLE001 - reported in the loop, which freezes
                actions, err = np.zeros((0, 6)), f"{e.__class__.__name__}: {e}"
            t = self.clock()
            self.latencies.append(t - t_sent)
            with self._lock:
                self._reply = Reply(gen, t_obs, t, actions, q_start, obs, err)
            self.busy = False


class FrameSink:
    """Video file + live view on a background thread at whatever rate it keeps up with (frames are dropped, never
    queued, so the control loop doesn't wait: writing + encoding is ~40 ms a frame on the Pi)."""

    def __init__(self, view: MjpegServer | None, scene_cam: SceneCamera | None):
        self.view, self.scene_cam = view, scene_cam
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._writer, self.written = None, 0
        threading.Thread(target=self._run, daemon=True).start()

    def put(self, obs: dict, L: dict | None, status: str, video: Path | None = None) -> None:
        if "front" not in obs:
            return
        try:
            self._q.put_nowait((obs["front"], obs.get("wrist"), L, status, video))
        except queue.Full:
            pass

    def close_video(self) -> None:
        self._q.join()
        if self._writer is not None:
            self._writer.release()
        self._writer = None

    def _run(self) -> None:
        import cv2

        while True:
            front, wrist, L, status, video = self._q.get()
            try:
                if video is not None and wrist is not None:
                    frame = cv2.cvtColor(np.concatenate([front, wrist], 1), cv2.COLOR_RGB2BGR)
                    if self._writer is None:
                        self._writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), POLICY_HZ,
                                                       frame.shape[1::-1])
                    self._writer.write(frame)
                    self.written += 1
                if self.view is not None:
                    img = self.scene_cam.undistort(cv2.cvtColor(front, cv2.COLOR_RGB2BGR))
                    self.view.publish(draw_layout(img, self.scene_cam, L, status))
            finally:
                self._q.task_done()


def chunk_jump(actions: np.ndarray, q_from: np.ndarray, limit: float = JUMP_RAD) -> str | None:
    """Describe the first arm joint that steps more than `limit` in one policy step, starting from q_from."""
    seq = np.vstack([np.asarray(q_from, float)[None, :5], np.asarray(actions, float)[:, :5]])
    d = np.abs(np.diff(seq, axis=0))
    if d.max() <= limit:
        return None
    i, j = np.unravel_index(int(d.argmax()), d.shape)
    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
    return f"{names[j]} steps {np.degrees(d[i, j]):.0f} deg at chunk step {i}"


def make_obs(raw: dict, prompt: str, scene_fn, wrist_fn, grip: GripperMap) -> dict:
    """Follower reading + camera frames -> the observation dict the models trained on (sim/eval_policy.py observe)."""
    return {"observation/image": scene_fn(raw["front"]), "observation/wrist_image": wrist_fn(raw["wrist"]),
            "observation/state": state_to_sim(raw, grip), "prompt": prompt}


# --------------------------------------------------------------------------- one trial


class Runner:
    def __init__(self, robot, client, args, keys, view: MjpegServer | None = None, scene_cam: SceneCamera | None = None):
        cal = json.loads(Path(args.calib).read_text())
        self.scene_fn = image_fn(cal["scene"]["K"], cal["scene"]["dist"])
        self.wrist_fn = image_fn(cal["wrist"]["K"], cal["wrist"]["dist"])
        self.tick = TickRobot(robot)
        self.arm = RealArm(self.tick, max_step_rad=args.max_step)
        self.client, self.args, self.keys, self.view, self.scene_cam = client, args, keys, view, scene_cam
        self.t0 = time.perf_counter()
        self.worker = PolicyWorker(client, self.clock, lambda raw: make_obs(raw, raw["prompt"], self.scene_fn,
                                                                             self.wrist_fn, self.arm.grip))
        self.sink = FrameSink(view, scene_cam)
        vmax = np.full(6, args.vmax)
        vmax[5] *= 5
        self.vmax = vmax
        self.quit = False

    def clock(self) -> float:
        return time.perf_counter() - self.t0

    def hold(self) -> None:
        """Command the measured pose (stops the servos where they are)."""
        self.arm.command(self.arm.state())

    def show(self, L: dict | None, status: str) -> None:
        self.sink.put(self.tick.obs, L, status)

    def warm_up(self, prompt: str) -> float:
        """One query with the arm still (the server JIT-compiles on its first call). Returns the round trip in s."""
        self.tick.refresh()
        t = self.clock()
        self.worker.submit({**self.tick.obs, "prompt": prompt}, t, self.arm.state(), -1)
        while (r := self.worker.poll()) is None:
            time.sleep(0.05)
        if r.error:
            raise RuntimeError(f"policy server: {r.error}")
        return r.t_arrive - t

    def trial(self, prompt: str, L: dict | None, video_path: Path | None = None) -> dict:
        a = self.args
        dt_ctrl, dt_pol = 1 / CONTROL_HZ, 1 / POLICY_HZ
        sync = a.mode == "sync"
        self.tick.refresh()
        q_start = self.arm.state().copy()
        t_start = self.clock()
        ex = ChunkExecutor(q_start, dt_pol, "naive" if sync else a.mode, vmax=self.vmax)
        gen, frozen, auto_freezes, hand_freezes, next_req = 0, False, [], 0, 0.0
        log = {k: [] for k in ("t", "state", "cmd", "sent", "frozen")}
        queries = {k: [] for k in ("t_obs", "t_arrive", "actions", "image", "wrist_image")}
        next_frame, end, overruns, frames0 = 0.0, "time limit", 0, self.sink.written
        steps_done, chunk_end, max_steps = 0, 0.0, int(round(a.time_limit * POLICY_HZ))
        deadline = time.perf_counter()
        prev_cmd = ex.cmd.copy()
        lat0 = len(self.worker.latencies)

        def freeze(why: str | None) -> None:
            nonlocal frozen, gen
            frozen, gen = True, gen + 1
            self.hold()
            if why:
                auto_freezes.append(why)
                print(f"\n!! FROZEN: {why}. space = resume (asks the policy afresh), Enter = end trial", flush=True)

        try:
            while True:
                k = self.keys.get()
                if k == "q":
                    end, self.quit = "quit", True
                    break
                if k in ("\n", "\r"):
                    end = "stopped by hand"
                    break
                self.tick.refresh()
                t = self.clock() - t_start
                if k == " ":
                    if frozen:
                        frozen = False
                        q = self.arm.state()
                        ex = ChunkExecutor(q, dt_pol, "naive" if sync else a.mode, vmax=self.vmax)
                        prev_cmd, next_req = ex.cmd.copy(), t
                        print("   resumed", flush=True)
                    else:
                        hand_freezes += 1
                        freeze(None)
                        print("\n   FROZEN by hand (space = resume, Enter = end trial)", flush=True)
                if (t >= chunk_end and steps_done >= max_steps) if sync else t >= a.time_limit:
                    break
                if t >= 2.5 * a.time_limit:
                    end = "wall-time cap"
                    break
                r = self.worker.poll()
                if r is not None and r.error:
                    freeze(f"policy error {r.error}")
                elif r is not None and r.gen == gen and not frozen:
                    acts = r.actions[: a.execute] if sync else r.actions
                    t_obs = r.t_obs - t_start
                    t_arr = r.t_arrive - t_start
                    q_from = ex.cmd if sync else r.q_start
                    why = chunk_jump(acts, q_from)
                    queries["t_obs"].append(t_obs)
                    queries["t_arrive"].append(t_arr)
                    queries["actions"].append(r.actions)
                    queries["image"].append(r.obs["observation/image"])
                    queries["wrist_image"].append(r.obs["observation/wrist_image"])
                    if why:
                        freeze(f"policy chunk: {why}")
                    else:
                        if sync:
                            acts = acts[: max_steps - steps_done]
                            steps_done += len(acts)
                            next_req = chunk_end = t_arr + len(acts) * dt_pol
                        ex.on_chunk(t_obs, acts, r.q_start, t_arr)
                if not frozen and not self.worker.busy and t >= next_req and not (sync and steps_done >= max_steps):
                    self.worker.submit({**self.tick.obs, "prompt": prompt}, self.clock(), ex.cmd, gen)
                    next_req = np.inf if sync else t + a.execute * dt_pol
                sent = None
                if not frozen:
                    cmd = ex.step(t, dt_ctrl)
                    if np.abs(cmd[:5] - prev_cmd[:5]).max() > JUMP_RAD:
                        freeze(f"command jumped {np.degrees(np.abs(cmd[:5] - prev_cmd[:5]).max()):.0f} deg in one tick")
                    else:
                        sent = self.arm.command(cmd)
                        prev_cmd = cmd
                log["t"].append(t)
                log["state"].append(self.arm.state())
                log["cmd"].append(ex.cmd.copy())
                log["sent"].append(sent if sent is not None else np.full(6, np.nan))
                log["frozen"].append(frozen)
                if t >= next_frame:  # 10 Hz: video + live view
                    next_frame += dt_pol
                    self.sink.put(self.tick.obs, None, f"{'FROZEN' if frozen else 'RUN'} {t:4.1f} s   {prompt}",
                                  video_path)
                deadline += dt_ctrl  # fixed schedule, so sleep overshoot doesn't add up
                spare = deadline - time.perf_counter()
                if spare < 0:
                    overruns += 1
                    deadline = time.perf_counter()
                time.sleep(max(0.0, spare))
        finally:
            self.sink.close_video()
        self.hold()
        lat = np.array(self.worker.latencies[lat0:]) if len(self.worker.latencies) > lat0 else np.array([np.nan])
        dur = self.clock() - t_start
        return {"end": end, "duration_s": round(dur, 2), "motion_s": round(steps_done / POLICY_HZ if sync else dur, 2),
                "queries": len(queries["t_arrive"]),
                "latency_ms_median": round(1000 * float(np.median(lat)), 1),
                "latency_ms_p90": round(1000 * float(np.percentile(lat, 90)), 1),
                "auto_freezes": auto_freezes, "hand_freezes": hand_freezes,
                "loop_hz": round(len(log["t"]) / max(dur, 1e-6), 1), "tick_overruns": int(overruns),
                "video_fps": round((self.sink.written - frames0) / max(dur, 1e-6), 1),
                "q_start": q_start.tolist(), "_log": log, "_queries": queries}

    def fold_back(self, q_goal: np.ndarray) -> bool:
        """Move slowly to q_goal (the trial's start pose). space pauses, q abandons. True if it got there."""
        self.tick.refresh()
        cmd = self.arm.state().copy()
        paused, t_end = False, time.perf_counter() + 20
        while time.perf_counter() < t_end:
            t_tick = time.perf_counter()
            k = self.keys.get()
            if k == "q":
                self.hold()
                return False
            if k == " ":
                paused = not paused
                print("   paused (space = continue)" if paused else "   continuing", flush=True)
                if paused:
                    self.tick.refresh()
                    self.hold()
                else:
                    cmd = self.arm.state().copy()
            self.tick.refresh()
            if not paused:
                cmd = cmd + np.clip(q_goal - cmd, -FOLD_SPEED / CONTROL_HZ, FOLD_SPEED / CONTROL_HZ)
                self.arm.command(cmd)
                if np.abs(self.arm.state()[:5] - q_goal[:5]).max() < np.radians(3):
                    return True
            self.show(None, "folding back")
            time.sleep(max(0.0, 1 / CONTROL_HZ - (time.perf_counter() - t_tick)))
        return False

    def idle(self, L: dict | None, status: str) -> str:
        """Hold still and keep the live view going until a key arrives; returns it."""
        while (k := self.keys.get()) is None:
            self.tick.refresh()
            self.show(L, status)
            time.sleep(1 / CONTROL_HZ)
        return k


# --------------------------------------------------------------------------- main


def parse_layouts(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def save_trial(out: Path, name: str, result: dict) -> None:
    log, q = result.pop("_log"), result.pop("_queries")
    arrays = {f"log_{k}": np.asarray(v) for k, v in log.items()}
    arrays.update({f"query_{k}": np.asarray(v) for k, v in q.items() if v})
    np.savez_compressed(out / f"{name}.npz", **arrays)
    with (out / "results.jsonl").open("a") as f:
        f.write(json.dumps(result) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="policy server ws(s)://... (the POLICY_URL serve prints), or 'mock'")
    ap.add_argument("--label", default="", help="model under test, e.g. SIM / SIMREAL / REAL (goes in the logs)")
    ap.add_argument("--layouts", default="1-20", help="frozen test layouts to run, e.g. 1-20 or 3,7")
    ap.add_argument("--prompt", default=None, help="free prompt instead of the test layouts")
    ap.add_argument("--dry-run", action="store_true", help="MockFollower instead of the follower: no servo moves")
    ap.add_argument("--fake-cams", action="store_true", help="grey frames instead of the cameras (dry run only)")
    ap.add_argument("--mode", choices=("sync", "blend"), default="sync")
    ap.add_argument("--execute", type=int, default=5, help="chunk steps played per query (sync) / query period (blend)")
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT_S,
                    help="s of motion (sync: played policy steps / 10 Hz, as in the sim eval; blend: wall time)")
    ap.add_argument("--vmax", type=float, default=1.5, help="arm command rate limit, rad/s (gripper 5x)")
    ap.add_argument("--max-step", type=float, default=0.15, help="RealArm cap per command from the measured pose, rad")
    ap.add_argument("--mock-jump-at", type=int, default=None, help="mock policy: this reply jumps 40 deg")
    ap.add_argument("--calib", type=Path, default=CALIB)
    ap.add_argument("--out", type=Path, default=Path.home() / "talos_runs")
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    if args.fake_cams and not args.dry_run:
        ap.error("--fake-cams needs --dry-run")

    layouts = load_layouts()
    if args.prompt:
        trials = [(None, args.prompt)]
    else:
        trials = [(layouts[i], layouts[i]["prompt"]) for i in parse_layouts(args.layouts)]
    run_name = time.strftime("%Y%m%d-%H%M%S") + (f"_{args.label}" if args.label else "")
    run_name += "_dry" if args.dry_run else ""
    out = args.out.expanduser() / run_name
    out.mkdir(parents=True, exist_ok=True)

    if args.url == "mock":
        client = MockPolicy(jump_at=args.mock_jump_at)
    else:
        from sim.policy_client import PolicyClient

        client = PolicyClient(args.url)
    print("server:", client.metadata, flush=True)

    if args.dry_run:
        cams = None
        if not args.fake_cams:
            from lerobot.cameras.opencv import OpenCVCamera

            cams = {n: OpenCVCamera(c) for n, c in opencv_cams().items()}
        robot = DryRobot(cams)
        robot.connect()
    else:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER, id="talos", cameras=opencv_cams(),
                                                 max_relative_target=MAX_STEP, use_degrees=True))
        connect_robot(robot)
    view, scene_cam = MjpegServer(args.port), SceneCamera(args.calib)
    print(f"view: http://talos.local:{args.port}/   results: {out}", flush=True)
    header = {"run": run_name, "label": args.label, "url": args.url, "server": str(client.metadata),
              "dry_run": args.dry_run, "mode": args.mode, "execute": args.execute, "time_limit_s": args.time_limit,
              "vmax": args.vmax, "max_step": args.max_step}
    (out / "run.json").write_text(json.dumps(header, indent=1))

    runner = None
    try:
        with Keys() as keys:
            runner = Runner(robot, client, args, keys, view, scene_cam)
            print("warming up the policy (first call compiles)...", flush=True)
            print(f"   round trip {runner.warm_up(trials[0][1]):.1f} s", flush=True)
            i = 0
            while i < len(trials) and not runner.quit:
                L, prompt = trials[i]
                name = f"layout_{L['id']:02d}" if L else f"prompt_{i:02d}"
                print("\n" + ("\n".join(card_lines(L)) if L else f'prompt: "{prompt}"'))
                print("   set it up with the arm at rest (outlines in the view), then Enter = run, s = skip, q = quit",
                      flush=True)
                k = runner.idle(L, "set up, then Enter")
                if k == "q":
                    break
                if k == "s":
                    i += 1
                    continue
                if k not in ("\n", "\r"):
                    continue
                print(f"   running ({args.time_limit:.0f} s limit). space = freeze, Enter = end, q = quit", flush=True)
                res = runner.trial(prompt, L, out / f"{name}.mp4")
                print(f"   ended: {res['end']} after {res['duration_s']:.1f} s ({res['motion_s']:.1f} s of motion); "
                      f"{res['queries']} queries, round trip median {res['latency_ms_median']:.0f} ms; "
                      f"loop {res['loop_hz']} Hz, video {res['video_fps']} fps; "
                      f"freezes: {len(res['auto_freezes'])} auto, {res['hand_freezes']} by hand", flush=True)
                k = None
                if not runner.quit:
                    print("   score: p = grasped + placed, g = grasped only, n = neither, Enter = later from the video, "
                          "r = redo this layout, q = quit", flush=True)
                    k = runner.idle(L, "score: p / g / n / Enter")
                runner.quit = runner.quit or k == "q"
                redo = k == "r"
                res.update({**{x: header[x] for x in ("run", "label", "mode", "execute")}, "trial": name,
                            "layout": L["id"] if L else None, "prompt": prompt, "score": SCORES.get(k),
                            "redo": redo, "time": time.time()})
                if redo:  # keep the discarded attempt's files under another name
                    video = out / f"{name}.mp4"
                    name = res["trial"] = f"{name}_redo{int(time.time())}"
                    if video.exists():
                        video.rename(out / f"{name}.mp4")
                save_trial(out, name, res)
                if runner.quit:
                    break
                print("   holding. Enter = fold back to the start pose (space pauses it, q = quit and leave it here)",
                      flush=True)
                while (k := runner.idle(L, "Enter = fold back")) not in ("\n", "\r", "q"):
                    pass
                if k == "q":
                    break
                if not runner.fold_back(np.asarray(res["q_start"])):
                    print("   did not reach the start pose (stopped, or blocked for 20 s): quitting with the arm holding",
                          flush=True)
                    break
                if not redo:
                    i += 1
    except KeyboardInterrupt:
        print("\nCtrl+C: stopping", flush=True)
    finally:
        try:
            if runner is not None:
                runner.tick.refresh()
                runner.hold()
                if not args.dry_run and not at_rest(runner.tick.obs):
                    robot.config.disable_torque_on_disconnect = False
                    print("arm is not at rest: torque left ON so it holds. Support it before cutting power "
                          "(or run again and fold back).", flush=True)
        finally:
            robot.disconnect()
            view.close()
            client.close()
            print(f"results: {out}", flush=True)


if __name__ == "__main__":
    main()
