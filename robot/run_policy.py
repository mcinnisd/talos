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
    # the real test, one model
    ~/lerobot-venv/bin/python ~/talos/robot/run_policy.py wss://...modal.host --label SIM --layouts 1-20
    # the scored comparison: several models, interleaved and blind (experiment plan, Changes 2026-11-17)
    ~/lerobot-venv/bin/python ~/talos/robot/run_policy.py wss://a wss://b wss://c wss://d \
        --labels SIM,SIMREAL,REAL,REAL2K --layouts 1-20

With several URLs every layout is set up once and each model runs on it before the next layout, in a random order
per layout (--seed, saved in run.json). The terminal and the live view only say "model A / B / ...": which model
that is goes to results.jsonl, not the screen, so the score is given blind (--no-blind prints the labels).
Between models the blocks go back on the same outlines. Each trial also saves the raw scene frame at the start and
the end (<trial>_start.png / _end.png): the record of where the blocks really were. Score keys follow the task's
stages: n = never reached the target, r = reached it (touched / jaws around it) but no lift, g = lifted it,
o = got it over the bowl but it ended outside, p = placed (target resting in the bowl, other blocks still on the
desk); w = lifted a wrong block, x = put a wrong block in the bowl. --resume <run dir> continues a run that
stopped part-way (same --labels, fresh URLs): finished trials are skipped and the order is the same.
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
# A trial starts only with every arm joint this close to REST_SIM (the sim starts within +-3 deg of it). On 2026-11-17
# every trial started with wrist_roll at -83..-110 deg and the start pose drifted all session, because each fold-back
# aimed at the previous trial's start and stopped 3 deg short.
REST_TOL = np.radians(8.0)
# Fold-back path, one group of joints at a time: (1) shoulder_lift back to rest while wrist_flex curls to rest,
# (2) elbow_flex folds, (3) base and wrist roll swing to rest, the arm already folded. The first version (retract
# lift/elbow by a fixed amount, swing, then fold lift and elbow together) could let the forearm sweep down through the
# table when the elbow finished before the lift (review of PR #10). Sim FK over 159 random table-touching end poses
# within 15-40 cm reach: the old path went below the table on 29, this one on none; on the 2026-11-17 end pose it
# keeps 33 mm. The straight path before both swung the base with the jaws at the table (they dragged on 2026-11-17).
# The folded shoulder rests on its hard stop, which on the real arm may read a few degrees off REST_SIM's -104 (11-17's
# first start read -100): at the last waypoint the shoulder gets a wider tolerance, and a fold that has stopped moving
# with every joint within REST_TOL counts as arrived instead of pushing for 30 s.
FOLD_DONE_TOL = np.radians([3.0, 6.0, 3.0, 3.0, 3.0])
FOLD_STALL_S, FOLD_STALL_RAD = 1.0, np.radians(0.3)
JOINT_LO = np.radians([-110.0, -104.0, -96.0, -95.0, -157.0, -10.0])  # sim joint ranges (lift: the folded stop)
JOINT_HI = np.radians([110.0, 100.0, 96.0, 95.0, 162.0, 100.0])
SCORES = {"p": "placed", "o": "over_bowl", "g": "grasped", "r": "reached", "n": "neither",
          "w": "wrong_grasped", "x": "wrong_placed"}
STAGE = {"neither": 0, "reached": 1, "grasped": 2, "over_bowl": 3, "placed": 4}  # wrong-block scores have no stage
SCORE_HELP = ("n = never reached the target, r = reached it, g = lifted it, o = over the bowl but ended outside, "
              "p = placed; w = lifted a wrong block, x = wrong block in the bowl")


# --------------------------------------------------------------------------- robot side


class TickRobot:
    """Reads the robot once per tick; RealArm sees that reading instead of reading motors and cameras again."""

    def __init__(self, robot):
        self.robot, self.obs = robot, {}
        self.read_s = self.write_s = float("nan")  # last get_observation (servo bus read + latest camera frames)
        self.writes = 0  # and last send_action (servo bus write); for the per-tick timing log

    def refresh(self) -> dict:
        t = time.perf_counter()
        self.obs = self.robot.get_observation()
        self.read_s = time.perf_counter() - t
        return self.obs

    def get_observation(self) -> dict:
        return self.obs

    def send_action(self, action: dict) -> dict:
        t = time.perf_counter()
        out = self.robot.send_action(action)
        self.write_s, self.writes = time.perf_counter() - t, self.writes + 1
        return out


class GuardedCamera:
    """A LeRobot camera whose dropouts never reach the control loop.

    The wrist camera's cable is loose: its stream stalls or the USB device vanishes and comes back. A bare
    OpenCVCamera then raises from read_latest (frame >500 ms old, or its read thread died), which ended the whole
    run, and its is_connected goes False, which makes the follower refuse every send_action, so the arm could not even
    be held or folded back. Here read_latest returns the last good frame and marks the camera down (`ok` False), a
    background thread waits a moment for the stream to recover by itself and otherwise reconnects it every 2 s
    (the /dev/v4l/by-id path is stable across replugs), and is_connected always says True: the runner checks `ok`.
    """

    def __init__(self, cam, name: str, retry_s: float = 2.0, settle_s: float = 1.0):
        self.cam, self.name, self.retry_s, self.settle_s = cam, name, retry_s, settle_s
        self.last = None
        self.down_since: float | None = None
        self.drops, self.error = 0, ""
        self._fixing = False
        self._lock = threading.Lock()

    def __getattr__(self, k):  # config, use_rgb, ... of the wrapped camera
        return getattr(self.__dict__["cam"], k)

    @property
    def is_connected(self) -> bool:
        return True

    @property
    def ok(self) -> bool:
        return self.down_since is None

    def down_for(self) -> float:
        return 0.0 if self.down_since is None else time.perf_counter() - self.down_since

    def connect(self, *a, **kw) -> None:
        self.cam.connect(*a, **kw)

    def disconnect(self) -> None:
        try:
            self.cam.disconnect()
        except Exception:  # noqa: BLE001 - already gone
            pass

    def read_latest(self, *a, **kw):
        if self._fixing:  # the repair thread owns the capture: never touch it from the control loop meanwhile
            return self.last if self.last is not None else np.full((480, 640, 3), 128, np.uint8)
        try:
            frame = self.cam.read_latest(*a, **kw)
        except Exception as e:  # noqa: BLE001 - stale frame, dead read thread, device gone
            with self._lock:
                if self.down_since is None:
                    self.down_since, self.drops, self.error = time.perf_counter(), self.drops + 1, str(e)[:160]
                    print(f"\n!! {self.name} camera dropped ({self.error}): reconnecting...", flush=True)
                if not self._fixing:
                    self._fixing = True
                    threading.Thread(target=self._fix, daemon=True).start()
            if self.last is None:
                return np.full((480, 640, 3), 128, np.uint8)
            return self.last
        self.last = frame
        if self.down_since is not None and not self._fixing:
            print(f"\n   {self.name} camera back after {self.down_for():.1f} s", flush=True)
            self.down_since = None
        return frame

    def _fix(self) -> None:
        try:
            time.sleep(self.settle_s)
            while True:
                try:
                    self.cam.read_latest()
                    return  # the stream recovered by itself
                except Exception:  # noqa: BLE001
                    pass
                self.disconnect()
                try:
                    path = getattr(getattr(self.cam, "config", None), "index_or_path", None)
                    if isinstance(path, (str, Path)) and not Path(path).exists():
                        raise ConnectionError(f"{path} not on USB (yet)")
                    if hasattr(self.cam, "_cleanup_resources"):
                        self.cam._cleanup_resources()  # a failed connect can leave a half-open capture / read thread
                    self.cam.connect()
                    self.cam.read_latest()
                    return
                except Exception as e:  # noqa: BLE001 - unplugged or still enumerating: try again
                    self.error = str(e)[:160]
                    self.disconnect()
                    time.sleep(self.retry_s)
        finally:
            self._fixing = False


def guard_cameras(robot) -> list[GuardedCamera]:
    """Wrap robot.cameras in place; returns the guards."""
    robot.cameras = {n: c if isinstance(c, GuardedCamera) else GuardedCamera(c, n) for n, c in robot.cameras.items()}
    return list(robot.cameras.values())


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


class ReconnectingPolicy:
    """PolicyClient that reconnects once when the socket has gone away. In an interleaved run a model's connection
    sits idle for minutes while the others take their turns, and a tunnel may drop it meanwhile."""

    def __init__(self, url: str, connect=None):
        if connect is None:
            from sim.policy_client import PolicyClient as connect
        self.url, self._connect = url, connect
        self._client = connect(url)
        self.metadata = self._client.metadata
        self.reconnects = 0

    def infer(self, obs: dict) -> dict:
        try:
            return self._client.infer(obs)
        except RuntimeError:  # the server answered with a traceback: a real error, not a lost connection
            raise
        except Exception:  # noqa: BLE001 - closed socket, timeout, reset
            try:
                self._client.close()
            except Exception:  # noqa: BLE001
                pass
            self._client = self._connect(self.url)
            self.reconnects += 1
            return self._client.infer(obs)

    def close(self) -> None:
        self._client.close()


def schedule(layout_ids: list[int], n_models: int, attempts: int = 1, seed: int = 0) -> list[dict]:
    """Trial order for an interleaved run: layout by layout, and within a layout (and attempt) every model once, in an
    order drawn from (seed, layout id, attempt). `slot` is the position in that order (0 = "model A"): it is what
    the screen shows, and it says nothing about which model is running."""
    out = []
    for lid in layout_ids:
        for att in range(attempts):
            order = np.random.default_rng([int(seed), int(lid), att]).permutation(n_models)
            out += [{"layout": int(lid), "attempt": att, "slot": slot, "model": int(m)} for slot, m in enumerate(order)]
    return out


def scrub(text: str, urls: list[str]) -> str:
    """Error text without the server URLs (a URL can name the model, which would unblind the run)."""
    for u in urls:
        text = text.replace(u, "<server>").replace(u.split("://")[-1], "<server>")
    return text


def finished_trials(out: Path) -> set[tuple]:
    """(layout, label, attempt) of every trial in <out>/results.jsonl that ran and was not redone. A trial saved
    without a score (Enter = score later from the video, or q at the score prompt) counts too: rerunning it would
    overwrite the recording its row points at."""
    done, path = set(), out / "results.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if not r.get("redo") and r.get("layout") is not None:
                done.add((r["layout"], r.get("label", ""), r.get("attempt", 0)))
    return done


def save_frame(path: Path, obs: dict) -> None:
    """The raw scene frame (640x480, as the camera gave it) as a PNG: the record of the layout as it really was."""
    if "front" in obs:
        import cv2

        cv2.imwrite(str(path), cv2.cvtColor(np.asarray(obs["front"]), cv2.COLOR_RGB2BGR))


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


def off_rest(q: np.ndarray) -> str | None:
    """Which arm joint is furthest from REST_SIM, if any is beyond REST_TOL."""
    d = np.asarray(q, float)[:5] - REST_SIM[:5]
    j = int(np.abs(d).argmax())
    if abs(d[j]) <= REST_TOL:
        return None
    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
    return f"{names[j]} is {np.degrees(d[j]):+.0f} deg from rest"


def fold_waypoints(q_end: np.ndarray) -> list[np.ndarray]:
    """From wherever a trial ended to REST_SIM, one joint group at a time (see the fold-back comment at the top)."""
    q_end = np.asarray(q_end, float)
    if off_rest(q_end) is None:
        return [REST_SIM.copy()]
    w1 = q_end.copy()
    w1[[1, 3]] = REST_SIM[[1, 3]]  # lift back to rest, wrist curls up
    w2 = w1.copy()
    w2[2] = REST_SIM[2]  # elbow folds: the arm is now folded, only base / roll / gripper still off
    return [w1, w2, REST_SIM.copy()]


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
        self.urls: list[str] = []  # scrubbed out of printed errors (blind runs)
        self.cams = [c for c in getattr(robot, "cameras", {}).values() if isinstance(c, GuardedCamera)]
        self.gen = 0  # request tag; every warm-up and trial gets fresh ones, so a late reply is never mistaken

    def _next_gen(self) -> int:
        self.gen += 1
        return self.gen

    def settle(self, timeout: float = 150.0) -> None:  # covers a reconnect (60 s open) plus a first-call compile
        """Wait for any request still in flight (a trial ended mid-query), then drop its reply."""
        t_end = time.perf_counter() + timeout
        while self.worker.busy and time.perf_counter() < t_end:
            time.sleep(0.05)
        if self.worker.busy:
            raise RuntimeError("the previous policy query never returned")
        self.worker.poll()

    def cams_down(self) -> list[str]:
        """Names of the cameras that are dropped / reconnecting right now."""
        return [c.name for c in self.cams if not c.ok]

    def clock(self) -> float:
        return time.perf_counter() - self.t0

    def use(self, client) -> None:
        """Route the next queries to `client` (interleaved runs switch model between trials, never inside one)."""
        self.settle()
        self.client = self.worker.client = client

    def hold(self) -> None:
        """Command the measured pose (stops the servos where they are)."""
        self.arm.command(self.arm.state())

    def show(self, L: dict | None, status: str) -> None:
        self.sink.put(self.tick.obs, L, status)

    def warm_up(self, prompt: str) -> float:
        """One query with the arm still (the server JIT-compiles on its first call). Returns the round trip in s."""
        self.settle()
        self.tick.refresh()
        t, g = self.clock(), self._next_gen()
        self.worker.submit({**self.tick.obs, "prompt": prompt}, t, self.arm.state(), g)
        while (r := self.worker.poll()) is None or r.gen != g:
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
        self.settle()
        gen, frozen, auto_freezes, hand_freezes, next_req = self._next_gen(), False, [], 0, 0.0
        # per tick: wall time when the tick began, ms spent reading (bus + cams) and writing (bus) the follower
        log = {k: [] for k in ("t", "state", "cmd", "sent", "frozen", "t_wall", "read_ms", "write_ms")}
        queries = {k: [] for k in ("t_obs", "t_arrive", "actions", "image", "wrist_image")}
        next_frame, end, overruns, frames0 = 0.0, "time limit", 0, self.sink.written
        steps_done, chunk_end, max_steps = 0, 0.0, int(round(a.time_limit * POLICY_HZ))
        deadline = time.perf_counter()
        prev_cmd = ex.cmd.copy()
        lat0 = len(self.worker.latencies)

        def freeze(why: str | None) -> None:
            nonlocal frozen, gen
            frozen, gen = True, self._next_gen()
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
                t_wall = self.clock() - t_start
                self.tick.refresh()
                read_ms = 1000 * self.tick.read_s
                t = self.clock() - t_start
                if self.cams_down():  # the policy would be looking at a frozen picture: stop, arm holds
                    end = "camera dropped"
                    break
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
                if r is not None and r.gen != gen:
                    pass  # from before a freeze: dropped
                elif r is not None and r.error:
                    freeze(f"policy error {scrub(r.error, self.urls)}")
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
                sent, writes0 = None, self.tick.writes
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
                log["t_wall"].append(t_wall)
                log["read_ms"].append(read_ms)
                log["write_ms"].append(1000 * self.tick.write_s if self.tick.writes > writes0 else np.nan)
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
                **tick_timing(log),
                "video_fps": round((self.sink.written - frames0) / max(dur, 1e-6), 1),
                "q_start": q_start.tolist(), "_log": log, "_queries": queries}

    def fold_to_rest(self, timeout_s: float = 30.0) -> bool:
        """Move slowly to REST_SIM along fold_waypoints. space pauses, q abandons. True if it got there."""
        self.tick.refresh()
        path = fold_waypoints(self.arm.state())
        cmd = self.arm.state().copy()
        paused, t_end, i = False, time.perf_counter() + timeout_s, 0
        recent: list[tuple[float, np.ndarray]] = []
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
                goal = path[i]
                cmd = cmd + np.clip(goal - cmd, -FOLD_SPEED / CONTROL_HZ, FOLD_SPEED / CONTROL_HZ)
                self.arm.command(cmd)
                last = i == len(path) - 1
                q = self.arm.state()
                err = np.abs(q[:5] - goal[:5])
                now = time.perf_counter()
                recent = [(t, x) for t, x in recent if now - t <= FOLD_STALL_S] + [(now, q[:5].copy())]
                still = now - recent[0][0] >= 0.9 * FOLD_STALL_S and np.ptp([x for _, x in recent], 0).max() < FOLD_STALL_RAD
                if last:
                    if (err < FOLD_DONE_TOL).all() or (still and off_rest(q) is None):
                        self.hold()
                        return True
                elif err.max() < np.radians(6) or (still and err.max() < REST_TOL):  # the lift waypoint is the hard stop
                    i += 1
                    cmd = q.copy()
                    recent = []
            self.show(None, "folding back to rest")
            time.sleep(max(0.0, 1 / CONTROL_HZ - (time.perf_counter() - t_tick)))
        return False

    def idle(self, L: dict | None, status: str) -> str:
        """Hold still and keep the live view going until a key arrives; returns it."""
        while (k := self.keys.get()) is None:
            self.tick.refresh()
            down = self.cams_down()
            self.show(L, status if not down else f"{status}   [{', '.join(down)} camera reconnecting]")
            time.sleep(1 / CONTROL_HZ)
        return k


# --------------------------------------------------------------------------- main


def parse_layouts(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def tick_timing(log: dict) -> dict:
    """Control-loop timing summary for results.jsonl: tick period jitter and servo bus read / write times (ms)."""
    def q(x, p):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return round(float(np.percentile(x, p)), 2) if x.size else None
    period = 1000 * np.diff(np.asarray(log["t_wall"], float))
    return {"tick_ms_median": q(period, 50), "tick_ms_p99": q(period, 99),
            "tick_ms_std": round(float(np.std(period)), 2) if period.size else None,
            "read_ms_median": q(log["read_ms"], 50), "read_ms_p99": q(log["read_ms"], 99),
            "write_ms_median": q(log["write_ms"], 50), "write_ms_p99": q(log["write_ms"], 99)}


def save_trial(out: Path, name: str, result: dict) -> None:
    log, q = result.pop("_log"), result.pop("_queries")
    arrays = {f"log_{k}": np.asarray(v) for k, v in log.items()}
    arrays.update({f"query_{k}": np.asarray(v) for k, v in q.items() if v})
    np.savez_compressed(out / f"{name}.npz", **arrays)
    with (out / "results.jsonl").open("a") as f:
        f.write(json.dumps(result) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="+", help="policy server ws(s)://... (the POLICY_URL serve prints), or 'mock'; "
                    "several = an interleaved comparison (every model on each layout, random order)")
    ap.add_argument("--label", default="", help="model under test, e.g. SIM / SIMREAL / REAL (goes in the logs)")
    ap.add_argument("--labels", default="", help="with several URLs: their labels in the same order, comma separated")
    ap.add_argument("--attempts", type=int, default=1, help="attempts per model on each layout")
    ap.add_argument("--seed", type=int, default=None, help="order of the models per layout (default: from the clock)")
    ap.add_argument("--no-blind", action="store_true", help="several URLs: show which model is running")
    ap.add_argument("--resume", type=Path, default=None, help="run folder to continue (skips its finished trials)")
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
    urls = args.url
    labels = [x.strip() for x in args.labels.split(",") if x.strip()] or ([args.label] if len(urls) == 1 else [])
    if len(labels) != len(urls) or len(set(labels)) != len(labels):
        ap.error(f"{len(urls)} URLs need {len(urls)} different --labels (got {labels})")
    multi = len(urls) > 1
    blind = multi and not args.no_blind
    if multi and args.prompt:
        ap.error("--prompt runs one model")

    old = json.loads((args.resume.expanduser() / "run.json").read_text()) if args.resume else None
    if old is not None and sorted(old.get("labels", [])) != sorted(labels):
        ap.error(f"--resume: that run had labels {old.get('labels')}")
    seed = old["seed"] if old is not None else args.seed if args.seed is not None else int(time.time()) % 100000
    if old is not None:  # the order was drawn over the models as that run listed them
        urls = [urls[labels.index(x)] for x in old["labels"]]
        labels = list(old["labels"])
    layouts = load_layouts()
    if args.prompt:
        trials = [{"L": None, "prompt": args.prompt, "model": 0, "slot": 0, "attempt": 0}]
    else:
        trials = [{**t, "L": layouts[t["layout"]], "prompt": layouts[t["layout"]]["prompt"]}
                  for t in schedule(parse_layouts(args.layouts), len(urls), args.attempts, seed)]
    if old is not None:
        out, run_name = args.resume.expanduser(), old["run"]
        done = finished_trials(out)
        trials = [t for t in trials if (t.get("layout"), labels[t["model"]], t["attempt"]) not in done]
        print(f"resuming {run_name}: {len(done)} trials already scored, {len(trials)} to go", flush=True)
    else:
        run_name = time.strftime("%Y%m%d-%H%M%S") + ("_" + "+".join(labels) if any(labels) else "")
        run_name += "_dry" if args.dry_run else ""
        out = args.out.expanduser() / run_name
    out.mkdir(parents=True, exist_ok=True)
    if not trials:
        print("nothing left to run")
        return

    clients = [MockPolicy(jump_at=args.mock_jump_at) if u == "mock" else ReconnectingPolicy(u) for u in urls]
    client = clients[0]
    for c in (clients if not blind else []):
        print("server:", c.metadata, flush=True)

    if args.dry_run:
        cams = None
        if not args.fake_cams:
            from lerobot.cameras.opencv import OpenCVCamera

            cams = {n: OpenCVCamera(c) for n, c in opencv_cams().items()}
        robot = DryRobot(cams)
        robot.connect()
        guard_cameras(robot)
    else:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER, id="talos", cameras=opencv_cams(),
                                                 max_relative_target=MAX_STEP, use_degrees=True))
        connect_robot(robot)
        guard_cameras(robot)  # after connect: a guard always reports connected
    view, scene_cam = MjpegServer(args.port), SceneCamera(args.calib)
    print(f"view: http://talos.local:{args.port}/   results: {out}", flush=True)
    header = {"run": run_name, "label": labels[0] if not multi else "", "labels": labels, "url": urls,
              "server": [str(c.metadata) for c in clients], "seed": seed, "blind": blind, "attempts": args.attempts,
              "dry_run": args.dry_run, "mode": args.mode, "execute": args.execute, "time_limit_s": args.time_limit,
              "vmax": args.vmax, "max_step": args.max_step}
    (out / ("run.json" if old is None else f"run_resumed_{int(time.time())}.json")).write_text(
        json.dumps(header, indent=1))

    runner = None
    try:
        with Keys() as keys:
            runner = Runner(robot, client, args, keys, view, scene_cam)
            runner.urls = [u for u in urls if u != "mock"]
            print(f"warming up {len(clients)} polic{'ies' if multi else 'y'} (first call compiles)...", flush=True)
            for c in clients:
                runner.use(c)
                print(f"   round trip {runner.warm_up(trials[0]['prompt']):.1f} s", flush=True)
            i = 0
            while i < len(trials) and not runner.quit:
                T = trials[i]
                L, prompt, label = T["L"], T["prompt"], labels[T["model"]]
                who = f"model {chr(65 + T['slot'])}" if blind else label
                name = f"layout_{L['id']:02d}" if L else f"prompt_{i:02d}"
                if multi:
                    name += f"_{chr(65 + T['slot'])}" + (f"_try{T['attempt'] + 1}" if args.attempts > 1 else "")
                print("\n" + ("\n".join(card_lines(L)) if L else f'prompt: "{prompt}"'))
                if multi:
                    print(f"   trial {i + 1} of {len(trials)}: {who} ({T['slot'] + 1} of {len(clients)} on this layout"
                          + (f", attempt {T['attempt'] + 1}" if args.attempts > 1 else "") + ")", flush=True)
                print("   set it up with the arm at rest (outlines in the view), then Enter = run, f = fold to rest, "
                      "s = skip, q = quit" if T["slot"] == 0 and T["attempt"] == 0 else
                      "   put the blocks back on the same outlines, then Enter = run, f = fold to rest, s = skip, q = quit",
                      flush=True)
                k = runner.idle(L, f"{who}: set up, then Enter" if multi else "set up, then Enter")
                if k == "q":
                    break
                if k == "s":
                    i += 1
                    continue
                if k == "f":
                    print("   folding to rest...", flush=True)
                    print("   at rest" if runner.fold_to_rest() else
                          "   did not reach rest (stopped, or blocked for 30 s)", flush=True)
                    continue
                if k not in ("\n", "\r"):
                    continue
                runner.tick.refresh()
                if why := off_rest(runner.arm.state()):
                    print(f"   not at rest ({why}): f = fold to rest first. If it is folded and still says this, "
                          "the joint's calibration has shifted", flush=True)
                    continue
                if down := runner.cams_down():
                    print(f"   {', '.join(down)} camera still reconnecting (check its cable); Enter again once the "
                          "message says it is back", flush=True)
                    continue
                try:
                    runner.use(clients[T["model"]])
                except RuntimeError as e:  # the previous model's last query never came back
                    print(f"   {str(e)[:200]}. Enter = try again, s = skip, q = quit", flush=True)
                    continue
                if multi:  # the connection may have sat idle through the other models' turns: wake it with the arm still
                    try:
                        runner.warm_up(prompt)
                    except RuntimeError as e:
                        print(f"   {who} did not answer ({scrub(str(e), urls)[:200]}). Enter = try again, s = skip, "
                              "q = quit",
                              flush=True)
                        continue
                runner.tick.refresh()
                save_frame(out / f"{name}_start.png", runner.tick.obs)
                print(f"   running ({args.time_limit:.0f} s limit). space = freeze, Enter = end, q = quit", flush=True)
                res = runner.trial(prompt, L, out / f"{name}.mp4")
                runner.tick.refresh()
                save_frame(out / f"{name}_end.png", runner.tick.obs)
                print(f"   ended: {res['end']} after {res['duration_s']:.1f} s ({res['motion_s']:.1f} s of motion); "
                      f"{res['queries']} queries, round trip median {res['latency_ms_median']:.0f} ms; "
                      f"loop {res['loop_hz']} Hz, video {res['video_fps']} fps; "
                      f"freezes: {len(res['auto_freezes'])} auto, {res['hand_freezes']} by hand", flush=True)
                k = None
                if res["end"] == "camera dropped":
                    print("   camera dropped mid-trial: this trial is not scored and will be run again (same model). "
                          "The arm is holding.", flush=True)
                    k = "d"
                elif not runner.quit:
                    print(f"   score: {SCORE_HELP};\n   Enter = later from the video, d = redo this trial (same model), "
                          "q = quit", flush=True)
                    while (k := runner.idle(L, "score: n r g o p / w x")) not in (*SCORES, "\n", "\r", "d", "q"):
                        pass
                runner.quit = runner.quit or k == "q"
                redo = k == "d"
                score = SCORES.get(k)
                res.update({**{x: header[x] for x in ("run", "mode", "execute")}, "label": label, "trial": name,
                            "layout": L["id"] if L else None, "prompt": prompt, "score": score,
                            "stage": STAGE.get(score), "slot": T["slot"], "attempt": T["attempt"], "blind": blind,
                            "redo": redo, "time": time.time()})
                if redo:  # keep the discarded attempt's files under another name
                    old_name, name = name, f"{name}_redo{int(time.time())}"
                    res["trial"] = name
                    for ext in (".mp4", "_start.png", "_end.png"):
                        if (out / f"{old_name}{ext}").exists():
                            (out / f"{old_name}{ext}").rename(out / f"{name}{ext}")
                save_trial(out, name, res)
                if runner.quit:
                    break
                print("   holding. Enter = fold back to rest (space pauses it, q = quit and leave it here)",
                      flush=True)
                while (k := runner.idle(L, "Enter = fold back")) not in ("\n", "\r", "q"):
                    pass
                if k == "q":
                    break
                if not runner.fold_to_rest():
                    print("   did not reach rest (stopped, or blocked for 30 s): quitting with the arm holding",
                          flush=True)
                    break
                if not redo:
                    i += 1
    except KeyboardInterrupt:
        print("\nCtrl+C: stopping", flush=True)
    finally:
        try:
            if runner is not None:
                try:
                    runner.tick.refresh()
                    runner.hold()
                    extended = not at_rest(runner.tick.obs)
                except Exception as e:  # noqa: BLE001 - can't read the arm: assume it is out
                    print(f"could not read the arm at exit ({e})", flush=True)
                    extended = True
                if not args.dry_run and extended:
                    robot.config.disable_torque_on_disconnect = False
                    print("arm is not at rest: torque left ON so it holds. Support it before cutting power "
                          "(or run again and fold back).", flush=True)
        finally:
            robot.disconnect()
            view.close()
            for c in clients:
                c.close()
            print(f"results: {out}", flush=True)


if __name__ == "__main__":
    main()
