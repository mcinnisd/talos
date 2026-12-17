"""Record real teleop episodes for the sim-vs-real experiment (docs/experiment_plan.md). Runs on the Pi.

Each episode shows a card: the prompt to follow, roughly where to put three blocks and the bowl (cm from the
follower's base, forward / left), and whether it's a normal or a recovery episode (recording starts
~2 cm off the target, so only the correction is recorded). You set up the
scene, press Enter, do the task with the leader, press Enter again. A jump guard freezes the follower if a
leader joint reading jumps (the calibration wrap that whipped the arm), and space freezes it by hand.

    ~/lerobot-venv/bin/python ~/talos/robot/record_real.py --lighting lamp
    ~/lerobot-venv/bin/python ~/talos/robot/record_real.py --lighting daylight --episodes 20

Keys while running: Enter = start / stop an episode, r = redo (discard the one just stopped), space = freeze /
unfreeze (also clears a jump freeze), q = quit (the current episode is discarded). Data: ~/datasets/so101_place_v3_real (LeRobot format,
30 fps); a per-episode log with the card, lighting and freezes goes to talos_sessions.jsonl beside it.
"""

from __future__ import annotations

import argparse
import json
import select
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np

# Kept in sync with sim/pickworld.py (V3_COLORS, V3_NOUNS, PLACE_TRAIN_TEMPLATES, spawn ranges);
# tests/test_record_real.py checks they match. sim/ imports MuJoCo, which the Pi doesn't need.
COLORS = ("red", "blue", "green", "yellow")
NOUNS = {"cube": ("cube", "block", "square"), "brick": ("brick", "rectangle", "long block"),
         "triangle": ("triangle", "roof", "triangle block")}  # = sim V3_NOUNS for the V3_SHAPES in use
PLACE_TRAIN_TEMPLATES = (
    "put the {obj} in the bowl", "place the {obj} in the bowl", "drop the {obj} in the bowl",
    "move the {obj} into the bowl", "put the {obj} into the bowl", "pick up the {obj} and put it in the bowl",
    "can you put the {obj} in the bowl", "please put the {obj} in the bowl", "the {obj} goes in the bowl",
    "place the {obj} into the bowl please", "get the {obj} into the bowl", "toss the {obj} in the bowl",
)
SPATIAL = {  # phrase -> target index from block positions (cm, forward/left); robot's left = +y, as in the sim
    "on your left": lambda xy: int(np.argmax(xy[:, 1])),
    "on your right": lambda xy: int(np.argmin(xy[:, 1])),
    "in the middle": lambda xy: int(np.argsort(xy[:, 1])[1]),
    "closest to you": lambda xy: int(np.argmin(np.linalg.norm(xy, axis=1))),
    "farthest from you": lambda xy: int(np.argmax(np.linalg.norm(xy, axis=1))),
}
CATEGORY_P = {"color": 0.4, "color_shape": 0.3, "spatial": 0.3}  # = the v5 sim mix (PickWorld.reset, v3)
# v5 layout rules = sim/pickworld.py (V5_BLOCK_RADIUS, V5_BOWL_RADIUS, V5_SPAWN_ANGLE, _clear_of_rest_gripper,
# footprint_in_view with the unjittered run2 scene camera); tests/test_record_real.py pins every number to the sim.
SPAWN_RADIUS_CM, SPAWN_ANGLE = (12, 31), (-0.9, 1.5)
BOWL_RADIUS_CM = (17, 32)
BOWL_OUTER_CM, BOWL_CLEAR_CM, MIN_SPACING_CM = 7.94, 6.0, 7.5
BOWL_HEIGHT_CM = 5.08
HALF_CM = {"cube": (1.43, 1.43, 1.43), "brick": (3.02, 1.43, 1.43), "triangle": (2.06, 1.43, 0.99)}  # sim V3_HALF
REST_GRIPPER_XY_CM, REST_GRIPPER_R_CM, REST_GAP_CM = (18.16, -0.75), 4.0, 3.0  # jaw tips at the folded rest
SCENE_CAM_POS = np.array([0.2909, 0.1274, 0.7147])  # m, sim frame; rotation columns = camera x, y, z axes
SCENE_CAM_R = np.array([[-0.999655, 0.006407, -0.025479], [-0.005055, -0.998594, -0.052769],
                        [-0.025781, -0.052622, 0.998282]])
SCENE_FOVY_DEG, VISIBLE_MARGIN = 37.1, 0.04
# David's desk (2026-10-13; scene-camera frame projected through calib run2 + his photos): the base is clamped at
# the front-left corner, forward runs along the desk's front edge. Front edge 6.5 cm to the robot's right,
# hutch clutter ~31 cm to its left. Card-only limits (the sim's spawn region is not changed here).
# Cards store positions in the sim/base frame, whose origin is 3.9 cm behind the shoulder_pan axis (the visible
# centre of the turning base). They are *shown* from that turning centre, to object centres: session real_lamp1
# (2026-10-18) measured from there, so its bowls landed ~9 cm and blocks ~4.5 cm further forward than drawn.
PAN_AXIS_FWD_CM = 3.9
TABLE_LEFT_CM = (-6.5, 31.0)  # (front edge, hutch) as "left" coordinates
BLOCK_LEFT_CM = (TABLE_LEFT_CM[0] + 4.0, TABLE_LEFT_CM[1] - 5.0)  # a rotated brick reaches ~2.7 cm from its centre
BOWL_LEFT_CM = (TABLE_LEFT_CM[0] + BOWL_OUTER_CM + 1.0, TABLE_LEFT_CM[1] - BOWL_OUTER_CM - 1.5)

FOLLOWER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E112449-if00"
LEADER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E115068-if00"
CAMS = {"wrist": "/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-WDR_SN0001-video-index0",
        "front": "/dev/v4l/by-id/usb-WCM_USB_WEB_CAM-video-index0"}
REPO_ID = "talos/so101_place_v3_real"
ROOT = Path.home() / "datasets" / "so101_place_v3_real"
FPS = 30
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JUMP_DEG = 30.0  # a leader reading moving this much in one 33 ms step is a wrap/glitch, not a hand
RESUME_DEG = 10.0  # unfreeze once the leader is back within this of the follower
MAX_STEP_DEG = 15.0  # LeRobot's per-step cap on follower motion (5 lagged; whips were the old calibration wrap)
MAX_STEP = {**dict.fromkeys(ARM, MAX_STEP_DEG), "gripper": 100.0}  # gripper (0-100) uncapped


def in_scene_view(xy_cm, z_cm: float = 0.0, margin: float = VISIBLE_MARGIN) -> bool:
    """Is the point inside the scene camera's square (centre-cropped) view? Same test as PickWorld.in_scene_view."""
    p = SCENE_CAM_R.T @ (np.array([xy_cm[0], xy_cm[1], z_cm]) / 100 - SCENE_CAM_POS)
    if p[2] >= 0:
        return False
    half = np.tan(np.radians(SCENE_FOVY_DEG) / 2) * (1 - margin)
    return abs(p[0] / -p[2]) < half and abs(p[1] / -p[2]) < half


def footprint_in_view(xy_cm, radius_cm: float, height_cm: float) -> bool:
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.asarray(xy_cm)[None] + radius_cm * np.stack([np.cos(a), np.sin(a)], 1)
    return all(in_scene_view(q, z) for z in (0.0, height_cm) for q in ring)


def clear_of_rest_gripper(xy_cm, radius_cm: float) -> bool:
    return np.linalg.norm(np.asarray(xy_cm) - REST_GRIPPER_XY_CM) > REST_GRIPPER_R_CM + radius_cm + REST_GAP_CM


def bowl_fits(xy_cm) -> bool:
    return (BOWL_LEFT_CM[0] <= xy_cm[1] <= BOWL_LEFT_CM[1] and clear_of_rest_gripper(xy_cm, BOWL_OUTER_CM)
            and footprint_in_view(xy_cm, BOWL_OUTER_CM, BOWL_HEIGHT_CM))


def block_fits(xy_cm, shape: str, bowl_cm, others_cm=()) -> bool:
    hx, hy, hz = HALF_CM[shape]
    r = float(np.hypot(hx, hy))
    return (BLOCK_LEFT_CM[0] <= xy_cm[1] <= BLOCK_LEFT_CM[1] and clear_of_rest_gripper(xy_cm, r)
            and np.linalg.norm(np.asarray(xy_cm) - bowl_cm) > BOWL_OUTER_CM + BOWL_CLEAR_CM + r
            and footprint_in_view(xy_cm, r, 2 * hz)
            and all(np.linalg.norm(np.asarray(xy_cm) - o) > MIN_SPACING_CM for o in others_cm))


def draw_card(rng, recovery: bool) -> dict:
    """A random scene in the same region the sim uses: bowl first, three blocks of distinct colours."""
    def polar(rr, aa):
        r, a = rng.uniform(*rr), rng.uniform(*aa)
        return np.array([r * np.cos(a), r * np.sin(a)])

    blocks = []
    while len(blocks) < 3:  # redraw the whole layout if a block finds no room on the desk
        while not bowl_fits(bowl := polar(BOWL_RADIUS_CM, SPAWN_ANGLE)):
            pass
        colors = rng.choice(COLORS, size=3, replace=False)
        blocks = []
        for c in colors:
            shape = str(rng.choice(list(NOUNS)))
            for _ in range(500):
                xy = polar(SPAWN_RADIUS_CM, SPAWN_ANGLE)
                if block_fits(xy, shape, bowl, [b["xy"] for b in blocks]):
                    blocks.append({"color": str(c), "shape": shape, "xy": xy, "yaw": int(rng.integers(0, 180))})
                    break
            else:
                break
    category = str(rng.choice(list(CATEGORY_P), p=list(CATEGORY_P.values())))
    template = str(rng.choice(PLACE_TRAIN_TEMPLATES))
    if category == "spatial":
        phrase = str(rng.choice(list(SPATIAL)))
        target = blocks[SPATIAL[phrase](np.array([b["xy"] for b in blocks]))]
        prompt = template.format(obj=f"{rng.choice(('object', 'one', 'thing'))} {phrase}")
    else:
        target = blocks[int(rng.integers(3))]
        nouns = NOUNS[target["shape"]] if category == "color_shape" else ("one", "object", "thing", *NOUNS[target["shape"]])
        prompt = template.format(obj=f"{target['color']} {rng.choice(nouns)}")
    return {"prompt": prompt, "category": category, "recovery": recovery, "bowl_cm": np.round(bowl, 1).tolist(),
            "blocks": [{"block": f"{b['color']} {NOUNS[b['shape']][0]}", "cm": np.round(b["xy"], 1).tolist(),
                        "yaw": b["yaw"], "target": b is target} for b in blocks]}


def show_card(i: int, card: dict, lighting: str) -> None:
    f0 = PAN_AXIS_FWD_CM
    print(f"\n=== episode {i}  [{lighting}]{'  !!! RECOVERY !!!' if card['recovery'] else ''}"
          "   (cm from the centre of the turning base to each object's CENTRE)")
    print(f"  bowl CENTRE: {card['bowl_cm'][0] - f0:.0f} cm forward, {card['bowl_cm'][1]:.0f} cm left")
    for b in card["blocks"]:
        print(f"  {b['block']:16s} {b['cm'][0] - f0:4.0f} fwd {b['cm'][1]:4.0f} left  turned {b['yaw']:3d} deg"
              + ("   <- target" if b["target"] else ""))
    print(f'  SAY / DO: "{card["prompt"]}"')
    if card["recovery"]:
        print("  RECOVERY: before pressing Enter, drive the gripper to just beside the target (~2 cm off, slightly high\n"
              "  or to one side). Press Enter, then correct onto the block and finish normally. No deliberate misses or\n"
              "  drops while recording.")
        print("  Set it up (roughly is fine), place the gripper as above, then Enter to record.")
    else:
        print("  Set it up (roughly is fine), put the leader in its start pose, then Enter to record.")


def camera_dropped(robot) -> str | None:
    """Name of a camera that has fallen off USB (its /dev path is gone or it can't read), else None."""
    for name, cam in robot.cameras.items():
        if not Path(cam.config.index_or_path).exists():
            return name
        try:
            cam.read_latest()
        except Exception:
            return name
    return None


def reconnect_cameras(robot, wait_s: float = 120.0) -> None:
    """Close every camera, wait for each /dev path to come back, reopen. Raises if one stays gone."""
    for cam in robot.cameras.values():
        try:
            cam.disconnect()
        except Exception:
            cam._cleanup_resources()
    t_end = time.time() + wait_s
    for name, cam in robot.cameras.items():
        while True:
            try:
                if Path(cam.config.index_or_path).exists():
                    cam._cleanup_resources()  # a failed connect can leave a half-open capture / read thread
                    cam.connect()
                    break
            except Exception as e:
                print(f"   {name}: {e.__class__.__name__}, retrying...", flush=True)
            if time.time() > t_end:
                raise RuntimeError(f"camera {name} did not come back within {wait_s:.0f} s")
            time.sleep(2)


def connect_robot(robot, wait_s: float = 60.0, tries: int = 5) -> None:
    """robot.connect(), tolerating cameras that are still enumerating or briefly busy at startup."""
    t_end = time.time() + wait_s
    for name, cam in robot.cameras.items():
        while not Path(cam.config.index_or_path).exists():
            if time.time() > t_end:
                raise RuntimeError(f"camera {name} ({cam.config.index_or_path}) not found after {wait_s:.0f} s")
            print(f"   waiting for camera {name} to appear...", flush=True)
            time.sleep(2)
    try:
        robot.connect()
        return
    except ConnectionError as e:
        if not robot.bus.is_connected:
            raise  # the servo bus failed, not a camera
        print(f"   camera failed to open ({e.__class__.__name__}); retrying", flush=True)
    for attempt in range(tries):  # bus is up; connect() stopped at the cameras, before configure()
        time.sleep(2)
        try:
            for cam in robot.cameras.values():
                if not cam.is_connected:
                    cam._cleanup_resources()
                    cam.connect()
            robot.configure()
            return
        except ConnectionError as e:
            print(f"   retry {attempt + 1}/{tries}: {e}", flush=True)
    raise RuntimeError("cameras would not open; check `fuser /dev/video*` and the USB plugs")


ENCODER_QUEUE = 450  # frames per camera (~15 s at 30 fps, ~0.4 GB each at 640x480)


def dropped_video_frames(ds) -> int:
    """Video frames LeRobot's streaming encoder dropped in the current episode (its queue was full)."""
    enc = getattr(getattr(ds, "writer", None), "_streaming_encoder", None)
    return int(sum(getattr(enc, "_dropped_frames", {}).values())) if enc is not None else 0


def at_rest(obs: dict) -> bool:
    """Follower still folded at its rest pose (shoulder_lift reads ~-104 deg there; it is above ~-60 when reaching)."""
    return obs["shoulder_lift.pos"] < -90.0


def recovery_schedule(rng, episodes: int, frac: float, done: int = 0, done_recovery: int = 0) -> list[bool]:
    """Exactly enough recovery cards this session to bring the dataset to `frac` overall, shuffled."""
    k = int(np.clip(round(frac * (done + episodes)) - done_recovery, 0, episodes))
    plan = [True] * k + [False] * (episodes - k)
    rng.shuffle(plan)
    return plan


class Keys:
    """Non-blocking single-key reads from the terminal."""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def get(self) -> str | None:
        return sys.stdin.read(1) if select.select([sys.stdin], [], [], 0)[0] else None


class Guard:
    """Freeze the follower on a leader jump or by hand; resume when the leader is back near the follower."""

    def __init__(self):
        self.prev, self.auto, self.manual, self.events = None, False, False, 0

    def check(self, act: dict, obs: dict) -> bool:
        if self.prev is not None and any(abs(act[f"{j}.pos"] - self.prev[f"{j}.pos"]) > JUMP_DEG for j in ARM):
            if not self.auto:
                self.events += 1
                print(f"\n!! leader reading jumped >{JUMP_DEG:.0f} deg: follower FROZEN. Move the leader back to "
                      "match the follower, or press space to resume.", flush=True)
            self.auto = True
        if self.auto and time.time() - getattr(self, "_shown", 0) > 1:  # say which joints are off
            self._shown = time.time()
            off = {j: act[f"{j}.pos"] - obs[f"{j}.pos"] for j in ARM if abs(act[f"{j}.pos"] - obs[f"{j}.pos"]) >= RESUME_DEG}
            print("   leader vs follower: " + ", ".join(f"{j} {d:+.0f}" for j, d in off.items()), flush=True)
        if self.auto and all(abs(act[f"{j}.pos"] - obs[f"{j}.pos"]) < RESUME_DEG for j in ARM):
            self.auto = False
            print("\n   resumed.", flush=True)
        self.prev = act
        return self.auto or self.manual


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lighting", required=True, help="label for this session, e.g. daylight, evening, lamp")
    ap.add_argument("--episodes", type=int, default=10, help="episodes to record this session")
    ap.add_argument("--recovery-frac", type=float, default=0.2, help="share of deliberate-recovery episodes")
    ap.add_argument("--seed", type=int, default=None, help="card RNG seed (default: time)")
    ap.add_argument("--root", type=Path, default=ROOT, help="dataset dir (e.g. ~/datasets/dryrun for a test run)")
    args = ap.parse_args()
    root = args.root.expanduser()

    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts, hw_to_dataset_features

    # H.264 ultrafast (SVT-AV1 was ~7x slower than veryfast on the Pi 4; veryfast fell behind on dim, noisy evening
    # frames on 2026-10-19 and LeRobot then stalls each loop 0.1 s per camera and drops the frame). A ~15 s queue per
    # camera absorbs bursts; any episode that still drops a video frame is discarded below.
    ENCODER = RGBEncoderConfig(vcodec="h264", preset="ultrafast", crf=23)
    cams = {n: OpenCVCameraConfig(index_or_path=p, width=640, height=480, fps=30, fourcc="MJPG", warmup_s=5)
            for n, p in CAMS.items()}
    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER, id="talos", cameras=cams,
                                             max_relative_target=MAX_STEP, use_degrees=True))
    leader = SO101Leader(SO101LeaderConfig(port=LEADER, id="minos", use_degrees=True))
    connect_robot(robot)
    leader.connect()

    features = combine_feature_dicts(hw_to_dataset_features(robot.action_features, "action"),
                                     hw_to_dataset_features(robot.observation_features, "observation"))
    if root.exists():
        # Streaming encoding: frames go straight into the video encoder while recording (no PNGs), so the loop
        # holds ~30 Hz and saving takes ~1 s. With PNGs the Pi 4 loop sagged to ~21 Hz and saves took 25-60 s.
        ds = LeRobotDataset.resume(REPO_ID, root=root, image_writer_threads=8, streaming_encoding=True,
                                   encoder_queue_maxsize=ENCODER_QUEUE, rgb_encoder=ENCODER)
    else:
        ds = LeRobotDataset.create(REPO_ID, fps=FPS, features=features, root=root, robot_type="so101_follower",
                                   use_videos=True, image_writer_threads=8, streaming_encoding=True,
                                   encoder_queue_maxsize=ENCODER_QUEUE,
                                   rgb_encoder=ENCODER)
    log = root.parent / f"{root.name}_talos_sessions.jsonl"
    rng = np.random.default_rng(args.seed if args.seed is not None else int(time.time()))
    past = [json.loads(line) for line in log.open()] if log.exists() else []
    plan = recovery_schedule(rng, args.episodes, args.recovery_frac, len(past), sum(r["recovery"] for r in past))
    print(f"this session: {sum(plan)} recovery of {args.episodes} cards (dataset so far: "
          f"{sum(r['recovery'] for r in past)} of {len(past)})", flush=True)
    guard = Guard()
    saved, drops = 0, 0
    try:
        with Keys() as keys:
            card = None
            while saved < args.episodes:
                if card is None:
                    card = draw_card(rng, recovery=plan[saved])
                show_card(ds.num_episodes, card, args.lighting)
                recording, frames, freezes0, rest_warned = False, 0, guard.events, False
                while True:  # teleop runs the whole time; frames are kept only while recording
                    t0 = time.perf_counter()
                    k = keys.get()
                    if k == "q":
                        raise KeyboardInterrupt
                    if k == " ":
                        if guard.auto:  # space also clears a jump freeze; the follower then catches up at MAX_STEP
                            guard.auto, guard.manual = False, False
                        else:
                            guard.manual = not guard.manual
                        print("\n   follower FROZEN (space to resume)" if guard.manual else "\n   resumed", flush=True)
                    t_a = time.perf_counter()
                    try:
                        obs = robot.get_observation()
                    except Exception:
                        cam = camera_dropped(robot)
                        if cam is None:
                            raise  # not a camera: a servo/bus problem, stop as before
                        print(f"\n!! camera '{cam}' dropped off USB. Follower holding still"
                              + ("; this episode is discarded" if recording else "") + ". Reconnecting...", flush=True)
                        if recording:
                            ds.clear_episode_buffer()
                            recording, frames = False, 0
                        reconnect_cameras(robot)
                        guard.prev = None
                        print("   cameras back. Same card: set it up again, then Enter to record.", flush=True)
                        drops += 1
                        continue
                    t_b = time.perf_counter()
                    act = leader.get_action()
                    t_c = time.perf_counter()
                    if not guard.check(act, obs):
                        robot.send_action(act)
                    t_d = time.perf_counter()
                    if k in ("\n", "\r"):
                        if not recording and card["recovery"] and at_rest(obs) and not rest_warned:
                            rest_warned = True  # 6 of 12 recovery cards (2026-10-19) were recorded from rest by mistake
                            print("   !! RECOVERY card but the arm is at rest: first drive the gripper to ~2 cm beside the "
                                  "target, then Enter. (Enter again now to record from rest anyway.)", flush=True)
                        elif not recording:
                            recording, t_rec, prof = True, time.perf_counter(), np.zeros(4)
                            print("   recording... (Enter to stop)", flush=True)
                        else:
                            break
                    if recording:
                        ds.add_frame({**build_dataset_frame(features, obs, "observation"),
                                      **build_dataset_frame(features, act, "action"), "task": card["prompt"]})
                        frames += 1
                        prof += np.array([t_b - t_a, t_c - t_b, t_d - t_c, time.perf_counter() - t_d])
                    time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))
                wall = time.perf_counter() - t_rec
                if frames:
                    ms = 1000 * prof / frames
                    print(f"   loop time per frame: follower+cameras {ms[0]:.0f} ms, leader {ms[1]:.0f} ms, "
                          f"send {ms[2]:.0f} ms, save frame {ms[3]:.0f} ms (budget 33 ms at 30 Hz)", flush=True)
                dropped = dropped_video_frames(ds)
                if dropped:
                    ds.clear_episode_buffer()
                    print(f"   !! {dropped} video frame(s) dropped (encoder fell behind, {frames / wall:.1f} Hz): episode "
                          "discarded so video and joints stay in sync. Same card again.", flush=True)
                    continue
                print(f"   stopped: {frames} frames in {wall:.1f} s ({frames / wall:.1f} Hz). Enter = save, r = redo",
                      flush=True)
                while (k := keys.get()) not in ("\n", "\r", "r", "q"):
                    time.sleep(0.02)
                if k == "q":
                    ds.clear_episode_buffer()
                    raise KeyboardInterrupt
                if k == "r":
                    ds.clear_episode_buffer()
                    print("   discarded; same card again.", flush=True)
                    continue
                ds.save_episode()
                saved += 1
                rec = {"episode": ds.num_episodes - 1, "time": time.time(), "lighting": args.lighting,
                       "frames": frames, "wall_s": round(wall, 2), "freezes": guard.events - freezes0, **card}
                with log.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"   saved episode {rec['episode']} ({saved}/{args.episodes} this session)", flush=True)
                card = None
    except KeyboardInterrupt:
        print("\nstopping", flush=True)
    finally:
        ds.finalize()
        leader.disconnect()
        robot.disconnect()
        print(f"{saved} episodes saved this session; dataset: {root}"
              + (f"; camera drops recovered: {drops}" if drops else ""))


if __name__ == "__main__":
    main()
