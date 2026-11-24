"""Re-fit the sim scene camera to a real run's footage, from the arm alone (no board, no hardware).

Each policy query of a run (robot/run_policy.py npz) holds the 224 px scene image the policy saw and, in the joint log,
the arm's pose at that moment. Real arm mask: pixels that are dark and differ from the trial's median frame (the
median over a trial is the static desk, bowl and blocks, since the arm keeps moving). Sim arm mask: segmentation render
of the moving arm links at the logged pose through the sim's v3 scene camera. A small pose change of that camera
(position, then rotation) is searched to maximise the mean IoU of the two masks.

    .venv/bin/python scripts/fit_scene_camera.py ~/talos_runs/20261117-201521_SIM+SIMREAL+REAL+REAL2K

Prints the IoU at the nominal camera and at the fit, and the fitted offset (mm, deg).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.pickworld import PickWorld  # noqa: E402
from sim.tabletop import SCENE_CAM  # noqa: E402

MOVING = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1", "wrist_camera",
          "wrist_camera_mount")


def real_masks(run: Path, per_trial: int, dark: int = 70, diff: int = 40):
    frames, states = [], []
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines() if x.strip()]
    for r in rows:
        f = run / f"{r['trial']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if "query_image" not in z:  # the trial ended before the first policy reply
            continue
        imgs = z["query_image"].astype(np.int16)
        if len(imgs) < 6:
            continue
        bg = np.median(imgs, 0)
        idx = np.linspace(0, len(imgs) - 1, min(per_trial, len(imgs))).astype(int)
        for i in idx:
            img = imgs[i]
            m = (img.max(-1) < dark) & (np.abs(img - bg).max(-1) > diff)
            if m.sum() < 150:  # the arm barely moved from its median place: no information
                continue
            t = int(np.argmin(np.abs(z["log_t"] - z["query_t_obs"][i])))
            frames.append(m)
            states.append(z["log_state"][t])
    return np.array(frames), np.array(states)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--per-trial", type=int, default=6)
    args = ap.parse_args()

    masks, states = real_masks(args.run, args.per_trial)
    print(f"{len(masks)} frames with the arm visibly away from its median place")
    w = PickWorld("v3", "place")
    m, d = w.model, mujoco.MjData(w.model)
    cam = m.camera(SCENE_CAM).id
    pos0, quat0 = m.cam_pos[cam].copy(), m.cam_quat[cam].copy()
    moving = {m.body(n).id for n in MOVING if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}
    arm_geom = np.array([m.geom_bodyid[g] in moving for g in range(m.ngeom)])
    for o in w.objects.values():  # objects parked out of view anyway; hide them
        m.geom_rgba[o.geom, 3] = 0
    r = mujoco.Renderer(m, 224, 224)
    r.enable_segmentation_rendering()

    def sim_masks(x):
        m.cam_pos[cam] = pos0 + x[:3]
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array([1.0, 0, 0]), x[3])
        q2 = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q2, np.array([0, 1.0, 0]), x[4])
        q3 = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q3, np.array([0, 0, 1.0]), x[5])
        qa, qb = np.zeros(4), np.zeros(4)
        mujoco.mju_mulQuat(qa, q2, q)
        mujoco.mju_mulQuat(qb, q3, qa)
        mujoco.mju_mulQuat(m.cam_quat[cam], quat0, qb)  # rotation in the camera's own frame
        out = []
        for s in states:
            d.qpos[:6] = s
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=SCENE_CAM)
            ids = r.render()[..., 0]
            out.append((ids >= 0) & arm_geom[np.clip(ids, 0, m.ngeom - 1)])
        return np.array(out)

    def iou(x):
        s = sim_masks(x)
        inter = (s & masks).sum((1, 2))
        union = (s | masks).sum((1, 2))
        return float(np.mean(inter / np.maximum(union, 1)))

    x = np.zeros(6)
    base = iou(x)
    print(f"nominal camera: mean IoU {base:.3f}")
    best = base
    for step_p, step_r in ((0.02, np.radians(2)), (0.01, np.radians(1)), (0.004, np.radians(0.4))):
        improved = True
        while improved:
            improved = False
            for k in range(6):
                for sgn in (1, -1):
                    y = x.copy()
                    y[k] += sgn * (step_p if k < 3 else step_r)
                    v = iou(y)
                    if v > best + 1e-4:
                        x, best, improved = y, v, True
        print(f"  step {1000 * step_p:.0f} mm / {np.degrees(step_r):.1f} deg: IoU {best:.3f}  "
              f"offset pos {np.round(1000 * x[:3], 1)} mm, rot {np.round(np.degrees(x[3:]), 2)} deg", flush=True)
    print(f"fit: IoU {base:.3f} -> {best:.3f}; camera position offset {np.round(1000 * x[:3], 1)} mm (world x, y, z), "
          f"rotation {np.round(np.degrees(x[3:]), 2)} deg about the camera's x, y, z")
    np.save(args.run / "scene_cam_fit.npy", x)


if __name__ == "__main__":
    main()
