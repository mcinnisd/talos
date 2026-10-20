"""Real teleop episodes (LeRobot 0.6.1, 30 fps) -> training episodes in sim units, same npz layout as sim/record.py.

Runs where the datasets and LeRobot are (the Pi):

    ~/lerobot-venv/bin/python ~/talos/scripts/convert_real.py ~/datasets/real_v5_lamp1 ~/datasets/real_v5_lamp2 \
        ~/datasets/real_v5_daylight1 ~/datasets/real_v5_daylight2 ~/datasets/real_v5_evening1 \
        --calib ~/talos/docs/calibration/cameras_run2_2026-10-13.json --out ~/datasets/real_v5_npz

Per episode (episodes whose session log says "exclude" are skipped):
- 10 Hz: frames resampled by time (each folder's real loop rate = frames / wall_s from the session log).
- Images: undistorted with the run2 intrinsics, centre 480x480 crop of 640x480, area-resized to 224 (the sim
  cameras are turned to match this crop; see sim/pickworld.py _crop_centre_quat).
- state / actions: arm joints -> sim radians with robot/real_arm.py JOINT_OFFSETS_DEG; gripper % -> sim radians with
  GRIPPER (fitted 2026-10-20, below). actions = the leader's commands, absolute, like the sim labels.
- task = the spoken prompt; plus category, lighting, recovery (= the log's recovery_done) and the source.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot.real_arm import JOINT_OFFSETS_DEG, GripperMap  # noqa: E402

FPS_OUT = 10
SIZE = 224
# Gripper % <-> sim radians, checked on the arm 2026-10-20 (follower ticks, calibration 2000-3541 = 135.4 deg):
# slope 1 % = 1.354 servo deg; jaws touching a 28.6 mm block on both sides (cube 18.6 %, brick 18.2 %, triangle 17.9 %)
# = the sim pinch angle for the same blocks (0.188 rad). Check: shut on nothing (2.8 %) -> -0.176 rad, the sim's
# closed limit (-0.175). Fully open (99.4 %) is past the sim's 1.745 rad open limit.
GRIPPER = GripperMap(pct_per_rad=float(1 / np.radians(1.354)), pct_at_zero=10.24)


def to_sim(v: np.ndarray) -> np.ndarray:
    out = np.empty(6, np.float32)
    out[:5] = np.radians(v[:5] + JOINT_OFFSETS_DEG)
    out[5] = GRIPPER.to_rad(float(v[5]))
    return out


def image_fn(K, dist):
    import cv2

    K, dist = np.asarray(K, float), np.asarray(dist, float)
    maps = cv2.initUndistortRectifyMap(K, dist, None, K, (640, 480), cv2.CV_16SC2)

    def f(img: np.ndarray) -> np.ndarray:  # HxWx3 uint8 RGB, 640x480
        img = cv2.remap(img, *maps, cv2.INTER_LINEAR)
        img = img[:, 80:560]  # centre 480x480
        return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    return f


def to_uint8(t) -> np.ndarray:
    a = t.numpy() if hasattr(t, "numpy") else np.asarray(t)
    if a.ndim == 3 and a.shape[0] == 3:  # CHW float [0, 1]
        a = np.transpose(a, (1, 2, 0))
    if a.dtype != np.uint8:
        a = np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return a


def convert(root: Path, out: Path, scene, wrist, limit: int | None = None, manifest: dict | None = None) -> tuple[int, int]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    log = {}
    log_path = root.with_name(root.name + "_talos_sessions.jsonl")
    for line in log_path.read_text().splitlines():
        rec = json.loads(line)
        log[rec["episode"]] = rec
    ds = LeRobotDataset(f"talos/{root.name}", root=root)
    ep_col = np.asarray(ds.hf_dataset["episode_index"])
    kept = skipped = 0
    for ep in range(ds.num_episodes if limit is None else min(limit, ds.num_episodes)):
        rec = dict(log.get(ep, {}))
        if manifest is not None:  # the reviewed manifest decides: use list, recovery_done, lighting
            if ep not in manifest["use"]:
                skipped += 1
                continue
            rec["recovery_done"] = ep in manifest["recovery_done"]
            rec["lighting"] = manifest["lighting"]
        elif rec.get("exclude"):
            skipped += 1
            continue
        idx = np.flatnonzero(ep_col == ep)
        n = len(idx)
        true_fps = n / rec["wall_s"] if rec.get("wall_s") else ds.fps
        picks = idx[np.unique(np.round(np.arange(0, n / true_fps, 1 / FPS_OUT) * true_fps).astype(int).clip(0, n - 1))]
        frames = {"image": [], "wrist_image": [], "state": [], "actions": []}
        for i in picks:
            item = ds[int(i)]
            frames["image"].append(scene(to_uint8(item["observation.images.front"])))
            frames["wrist_image"].append(wrist(to_uint8(item["observation.images.wrist"])))
            frames["state"].append(to_sim(np.asarray(item["observation.state"], float)))
            frames["actions"].append(to_sim(np.asarray(item["action"], float)))
        np.savez_compressed(
            out / f"episode_{root.name}_{ep:03d}.npz",
            **{k: np.stack(v) for k, v in frames.items()},
            task=np.array(rec.get("prompt") or item["task"]), category=np.array(rec.get("category", "")),
            lighting=np.array(rec.get("lighting", "")), recovery=np.bool_(rec.get("recovery_done", False)),
            source=np.array(f"{root.name}/{ep}"), true_fps=np.float32(true_fps))
        kept += 1
        print(f"{root.name} ep {ep}: {len(picks)} frames at 10 Hz ({true_fps:.1f} Hz source)", flush=True)
    return kept, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N episodes per dataset (for a quick check)")
    ap.add_argument("--manifest", type=Path, default=None, help="docs/results/real_v5_manifest.json (reviewed use list)")
    a = ap.parse_args()
    cal = json.loads(a.calib.read_text())
    scene, wrist = image_fn(cal["scene"]["K"], cal["scene"]["dist"]), image_fn(cal["wrist"]["K"], cal["wrist"]["dist"])
    a.out.mkdir(parents=True, exist_ok=True)
    sessions = json.loads(a.manifest.read_text())["sessions"] if a.manifest else None
    total = [0, 0]
    for root in a.datasets:
        if root.name in ("real_lamp1", "realep1", "real_lamp2", "speedtest") or root.name.startswith("dryrun"):
            raise SystemExit(f"{root.name} is excluded from training")
        if sessions is not None and root.name not in sessions:
            raise SystemExit(f"{root.name} is not in the manifest")
        k, s = convert(root, a.out, scene, wrist, a.limit, sessions[root.name] if sessions else None)
        total[0] += k
        total[1] += s
    print(f"done: {total[0]} episodes -> {a.out} ({total[1]} excluded)")


if __name__ == "__main__":
    main()
