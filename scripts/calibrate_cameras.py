"""Calibrate the wrist and scene cameras against the real SO-101, using a printed ChArUco board.

What it finds:
  * intrinsics (K, distortion) for both cameras,
  * the wrist camera's pose on the gripper body (hand-eye calibration, AX = XB),
  * the scene camera's pose in the arm's base frame (the sim's world frame),
  and prints the scene camera in the form sim/pickworld.py uses (pos, lookat, fovy).

Steps (board on the desk, in view of the scene camera, never moved during `capture`):

  1. Make and print the board at 100 % scale, then measure one square with a ruler:
       python scripts/calibrate_cameras.py board --out charuco.png
  2. On the Pi, with the follower powered and teleop NOT running. Torque is switched off, so
     move the follower by hand; press Enter at each pose, q to finish. Aim for 15-20 poses
     with the board filling a good part of the wrist view, tilted different ways (rotate the
     wrist, change the approach angle): hand-eye needs rotation about several axes.
       ~/lerobot-venv/bin/python ~/talos/scripts/calibrate_cameras.py capture --out ~/calib/run1
  3. Still on the Pi, for the scene camera's intrinsics: move the board around in front of it
     (tilted, near/far, corners of the image), Enter at each of ~15 views. The arm isn't read.
       ~/lerobot-venv/bin/python ~/talos/scripts/calibrate_cameras.py capture --scene-only --out ~/calib/run1_scene
  4. On the Mac (needs MuJoCo for forward kinematics):
       scp -r talos:calib/run1 talos:calib/run1_scene data/calib/
       .venv/bin/python scripts/calibrate_cameras.py solve data/calib/run1 \
           --scene-intrinsics data/calib/run1_scene --square-mm <measured>
     Writes data/calib/run1/cameras.json.

Joint angles: LeRobot degrees (use_degrees=True) are converted straight to sim radians, the
"new_calib" convention assumed by robot/real_arm.py. A large hand-eye residual or a spread
in the board's base-frame position is the first sign that this assumption is wrong.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Board: 5 x 7 squares on US letter / A4. Square size is re-measured after printing (--square-mm).
SQUARES_X, SQUARES_Y = 5, 7
SQUARE_MM, MARKER_MM = 35.0, 26.0
DICT = cv2.aruco.DICT_5X5_100
MIN_CORNERS = 8  # per image; fewer than this and PnP is too weak to use

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HAND_BODY = "gripper"  # the wrist camera is bolted to this body (wrist_camera_mount is its child)

PI_FOLLOWER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E112449-if00"
PI_CAMS = {
    "wrist": "/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-WDR_SN0001-video-index0",
    "scene": "/dev/v4l/by-id/usb-WCM_USB_WEB_CAM-video-index0",
}


# ---------- board ----------

def make_board(square_mm: float = SQUARE_MM, marker_mm: float = MARKER_MM) -> cv2.aruco.CharucoBoard:
    ratio = marker_mm / SQUARE_MM
    dictionary = cv2.aruco.getPredefinedDictionary(DICT)
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), square_mm / 1000, square_mm * ratio / 1000, dictionary)


def detect(board: cv2.aruco.CharucoBoard, image: np.ndarray):
    """(object points (N,3) m, image points (N,2) px) of the ChArUco corners found, or None."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    obj, img = board.matchImagePoints(corners, ids)
    return obj.reshape(-1, 3).astype(np.float64), img.reshape(-1, 2).astype(np.float64)


def cmd_board(args) -> None:
    board = make_board()
    dpi = 300
    px_per_mm = dpi / 25.4
    w, h = int(SQUARES_X * SQUARE_MM * px_per_mm), int(SQUARES_Y * SQUARE_MM * px_per_mm)
    margin = int(10 * px_per_mm)
    # marginSize=0 trips an assertion in OpenCV 4.13, so draw the white margin as part of the board image.
    img = board.generateImage((w + 2 * margin, h + 2 * margin), marginSize=margin)
    cv2.imwrite(str(args.out), img)
    print(f"wrote {args.out}: {SQUARES_X}x{SQUARES_Y} squares of {SQUARE_MM} mm at {dpi} dpi "
          f"({w / px_per_mm:.0f} x {h / px_per_mm:.0f} mm + 10 mm margin). Print at 100 % / 'actual size', "
          "then measure a square and pass --square-mm to solve.")


# ---------- capture (Pi) ----------

def open_cameras(names):
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    cams = {}
    for n in names:
        cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=PI_CAMS[n], width=640, height=480, fps=30,
                                              fourcc="MJPG", warmup_s=5))
        cam.connect()
        cams[n] = cam
        print(f"[calib] {n} camera connected")
    return cams


def open_follower_readonly():
    """The follower's motor bus with its saved calibration, torque OFF. Nothing is ever commanded."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(port=PI_FOLLOWER, id="talos", use_degrees=True))
    robot.bus.connect()
    robot.bus.disable_torque()
    return robot  # keep the robot alive: Robot.__del__ disconnects its bus


def cmd_capture(args) -> None:
    out: Path = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    board = make_board()
    names = ["scene"] if args.scene_only else ["wrist", "scene"]
    robot = None if args.scene_only else open_follower_readonly()
    bus = robot.bus if robot else None
    cams = open_cameras(names)
    meta = {"board": {"squares": [SQUARES_X, SQUARES_Y], "square_mm": SQUARE_MM, "marker_mm": MARKER_MM,
                      "dict": "DICT_5X5_100"}, "cameras": {n: PI_CAMS[n] for n in names}, "poses": []}
    print("[calib] Torque is off." if bus else "[calib] Scene-only: move the board around in front of the scene camera.")
    print("[calib] Enter = capture, q + Enter = finish.")
    i = 0
    try:
        while True:
            if input(f"[calib] pose {i}: ").strip().lower() == "q":
                break
            time.sleep(0.3)  # let the arm/board settle and the cameras catch up
            row = {"i": i, "t": time.time(), "images": {}, "corners": {}}
            if bus:
                pos = bus.sync_read("Present_Position")
                row["joints_deg"] = {j: float(pos[j]) for j in ARM_JOINTS}
            for n, cam in cams.items():
                frame = cam.async_read(timeout_ms=2000)  # RGB
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                name = f"{i:03d}_{n}.png"
                cv2.imwrite(str(out / name), bgr)
                det = detect(board, bgr)
                row["images"][n] = name
                row["corners"][n] = 0 if det is None else len(det[0])
            meta["poses"].append(row)
            (out / "capture.json").write_text(json.dumps(meta, indent=1))
            counts = "  ".join(f"{n}: {c} corners" for n, c in row["corners"].items())
            weak = [n for n, c in row["corners"].items() if c == 0]
            print(f"[calib]   saved. {counts}" + (f"   (board not found in {', '.join(weak)})" if weak else ""))
            i += 1
    finally:
        for cam in cams.values():
            cam.disconnect()
        if bus:
            bus.disconnect(disable_torque=True)
    print(f"[calib] {i} poses in {out}")


# ---------- math ----------

def to_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return to_T(R.T, -R.T @ t)


def mean_pose(Ts: list[np.ndarray]) -> np.ndarray:
    """Average of rigid transforms: mean translation, rotation projected back onto SO(3)."""
    U, _, Vt = np.linalg.svd(sum(T[:3, :3] for T in Ts))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return to_T(R, np.mean([T[:3, 3] for T in Ts], axis=0))


def pose_spread(Ts: list[np.ndarray], ref: np.ndarray) -> tuple[float, float]:
    """RMS translation (mm) and rotation (deg) of `Ts` about `ref`."""
    dt = [np.linalg.norm(T[:3, 3] - ref[:3, 3]) * 1000 for T in Ts]
    dr = [np.degrees(np.arccos(np.clip((np.trace(ref[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))) for T in Ts]
    return float(np.sqrt(np.mean(np.square(dt)))), float(np.sqrt(np.mean(np.square(dr))))


def hand_eye(T_base_hand: list[np.ndarray], T_cam_target: list[np.ndarray], method=cv2.CALIB_HAND_EYE_PARK):
    """Eye-in-hand: camera pose on the hand body (T_hand_cam) from motions of a static target."""
    R, t = cv2.calibrateHandEye(
        [T[:3, :3] for T in T_base_hand], [T[:3, 3] for T in T_base_hand],
        [T[:3, :3] for T in T_cam_target], [T[:3, 3] for T in T_cam_target], method=method,
    )
    return to_T(R, t)


def solve_chain(T_base_hand, T_wrist_target, T_scene_target):
    """Hand-eye, then the board in the base frame, then the scene camera in the base frame."""
    T_hand_wrist = hand_eye(T_base_hand, T_wrist_target)
    targets = [Tbh @ T_hand_wrist @ Tct for Tbh, Tct in zip(T_base_hand, T_wrist_target)]
    T_base_target = mean_pose(targets)
    out = {"T_hand_wrist": T_hand_wrist, "T_base_target": T_base_target,
           "target_spread_mm_deg": pose_spread(targets, T_base_target)}
    if T_scene_target:
        T_scene_t = mean_pose(T_scene_target)
        out["T_base_scene"] = T_base_target @ inv(T_scene_t)
        out["scene_view_spread_mm_deg"] = pose_spread(T_scene_target, T_scene_t)
    return out


def intrinsics(obj_pts, img_pts, size):
    rms, K, dist, _, _ = cv2.calibrateCamera(
        [o.astype(np.float32) for o in obj_pts], [i.astype(np.float32) for i in img_pts], size, None, None)
    return float(rms), K, dist.ravel()


def pnp(obj, img, K, dist) -> np.ndarray:
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    return to_T(cv2.Rodrigues(rvec)[0], tvec)


def lookat_on_table(T_base_cam: np.ndarray, table_z: float = 0.0) -> np.ndarray:
    """Where the optical axis (OpenCV +z) meets the table plane."""
    o, z = T_base_cam[:3, 3], T_base_cam[:3, 2]
    s = (table_z - o[2]) / z[2] if abs(z[2]) > 1e-6 else 1.0
    return o + s * z


# ---------- forward kinematics (Mac, MuJoCo) ----------

class Kinematics:
    def __init__(self):
        import mujoco

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from sim import so101

        self.mj = mujoco
        self.m = so101.scene_spec(camera=True).compile()
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(j).qposadr[0] for j in ARM_JOINTS[:5]]

    def T_base_hand(self, q_rad) -> np.ndarray:
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q_rad[:5]
        self.mj.mj_forward(self.m, self.d)
        b = self.d.body(HAND_BODY)
        return to_T(b.xmat.reshape(3, 3), b.xpos)

    def sim_wrist_cam(self) -> np.ndarray | None:
        """The sim's gripper_cam on the hand body, OpenCV axes, for comparison."""
        if self.m.ncam == 0:
            return None
        self.mj.mj_forward(self.m, self.d)
        c = self.m.camera(0).id
        b = self.d.body(HAND_BODY)
        T_world_cam = to_T(self.d.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]), self.d.cam_xpos[c])
        return inv(to_T(b.xmat.reshape(3, 3), b.xpos)) @ T_world_cam


# ---------- joint offsets (Mac) ----------

# Physical starting guess (deg, real reading + offset = sim angle) for a follower calibrated with its
# "middle" pose held at the folded rest: there LeRobot reads shoulder_lift ~0 / elbow_flex ~0, while the
# sim's folded rest sits at its joint stops (~-100 / ~+95 deg). Fitted 2026-10-10: -108.6 / +89.1 / -0.2.
OFFSET_GUESS_DEG = {"shoulder_lift": -100.0, "elbow_flex": 95.0, "wrist_flex": 0.0}


def fit_joint_offsets(kin, Q_deg, objs, imgs, K, dist, X0):
    """Reprojection fit of shoulder_lift / elbow_flex / wrist_flex offsets, hand-eye X and the board pose.

    shoulder_pan and wrist_roll offsets are left at 0: with only the wrist camera seeing a static board,
    a pan offset is indistinguishable from rotating the board about the base z axis, and a roll offset
    from rotating X about the camera's roll axis.
    """
    from scipy.optimize import least_squares

    names = list(OFFSET_GUESS_DEG)
    idx = [ARM_JOINTS.index(n) for n in names]
    T_from = lambda v: to_T(cv2.Rodrigues(np.asarray(v[:3], float))[0], v[3:6])
    vec = lambda T: np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]

    def unpack(x):
        off = np.zeros(5)
        off[idx] = x[:3]
        return off, T_from(x[3:9]), T_from(x[9:15])

    def residuals(x):
        off, X, B = unpack(x)
        out = []
        for q, o, im in zip(Q_deg, objs, imgs):
            T = inv(kin.T_base_hand(np.radians(q) + off) @ X) @ B
            if T[2, 3] <= 0.01:
                out.append(np.full(2 * len(o), 50.0))
                continue
            pr, _ = cv2.projectPoints(o, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, dist)
            out.append(np.clip((pr.reshape(-1, 2) - im).ravel(), -200, 200))
        return np.concatenate(out)

    off0 = np.radians([OFFSET_GUESS_DEG[n] for n in names])
    # Board start: chain the first view through the guessed offsets and the starting X.
    q_off = np.zeros(5)
    q_off[idx] = off0
    B0 = kin.T_base_hand(np.radians(Q_deg[0]) + q_off) @ X0 @ pnp(objs[0], imgs[0], K, dist)
    sol = least_squares(residuals, np.r_[off0, vec(X0), vec(B0)], loss="huber", f_scale=3.0)
    off, X, B = unpack(sol.x)
    rmse = float(np.sqrt(np.mean(residuals(sol.x) ** 2)))
    return {n: float(np.degrees(off[i])) for n, i in zip(names, idx)}, X, B, rmse


# ---------- solve (Mac) ----------

def load_detections(run: Path, board, cams):
    meta = json.loads((run / "capture.json").read_text())
    rows = []
    for p in meta["poses"]:
        dets = {n: detect(board, cv2.imread(str(run / p["images"][n]))) for n in cams if n in p["images"]}
        rows.append((p, dets))
    return rows


def cmd_solve(args) -> None:
    run: Path = args.run
    board = make_board(args.square_mm, args.square_mm * MARKER_MM / SQUARE_MM)
    size = (640, 480)
    rows = load_detections(run, board, ("wrist", "scene"))
    usable = [(p, d) for p, d in rows if d.get("wrist") is not None]
    print(f"{len(rows)} poses, {len(usable)} with the board in the wrist view")
    if len(usable) < 6:
        sys.exit("Need at least 6 (better 15+) poses with the board in the wrist camera.")

    rms_w, K_w, dist_w = intrinsics([d["wrist"][0] for _, d in usable], [d["wrist"][1] for _, d in usable], size)
    scene_src = load_detections(args.scene_intrinsics, board, ("scene",)) if args.scene_intrinsics else rows
    scene_views = [d["scene"] for _, d in scene_src if d.get("scene") is not None]
    if len(scene_views) < 3:
        sys.exit("Not enough scene-camera views of the board for intrinsics (run capture --scene-only).")
    rms_s, K_s, dist_s = intrinsics([v[0] for v in scene_views], [v[1] for v in scene_views], size)
    print(f"intrinsics: wrist rms {rms_w:.2f} px, fx {K_w[0, 0]:.0f};  scene rms {rms_s:.2f} px, fx {K_s[0, 0]:.0f}"
          f" ({len(scene_views)} views)")

    kin = Kinematics()
    Q = np.array([[p["joints_deg"][j] for j in ARM_JOINTS[:5]] for p, _ in usable])
    offsets = {}
    if args.fit_joint_offsets:
        sim_X = kin.sim_wrist_cam()
        offsets, X, B, rmse = fit_joint_offsets(kin, Q, [d["wrist"][0] for _, d in usable],
                                                [d["wrist"][1] for _, d in usable], K_w, dist_w,
                                                sim_X if sim_X is not None else np.eye(4))
        print("joint offsets (deg, real + offset = sim): "
              + ", ".join(f"{k} {v:+.1f}" for k, v in offsets.items()) + f"; wrist reprojection rmse {rmse:.1f} px")
    off = np.zeros(5)
    for k, v in offsets.items():
        off[ARM_JOINTS.index(k)] = np.radians(v)
    T_base_hand = [kin.T_base_hand(np.radians(q) + off) for q in Q]
    T_wrist_target = [pnp(*d["wrist"], K_w, dist_w) for _, d in usable]
    # Scene views where the arm hides part of the board are noisier; keep the mostly-complete ones.
    T_scene_target = [pnp(*d["scene"], K_s, dist_s) for _, d in rows
                      if d.get("scene") is not None and len(d["scene"][0]) >= 18]
    res = solve_chain(T_base_hand, T_wrist_target, T_scene_target)
    if args.fit_joint_offsets:  # the joint fit's X and board are the better estimates
        res["T_hand_wrist"], res["T_base_target"] = X, B
        res["T_base_scene"] = B @ inv(mean_pose(T_scene_target))
        targets = [Tbh @ X @ Tct for Tbh, Tct in zip(T_base_hand, T_wrist_target)]
        res["target_spread_mm_deg"] = pose_spread(targets, B)

    tm, td = res["target_spread_mm_deg"]
    print(f"hand-eye: board position spread across poses {tm:.1f} mm / {td:.2f} deg "
          "(a few mm is good; tens of mm means bad poses, wrong --square-mm, or a joint-convention mismatch)")
    sim_cam = kin.sim_wrist_cam()
    report = {
        "board_square_mm": args.square_mm, "poses_used": len(usable),
        "wrist": {"K": K_w.tolist(), "dist": dist_w.tolist(), "rms_px": rms_w,
                  "T_hand_cam": res["T_hand_wrist"].tolist(), "hand_body": HAND_BODY},
        "scene": {"K": K_s.tolist(), "dist": dist_s.tolist(), "rms_px": rms_s},
        "T_base_board": res["T_base_target"].tolist(),
        "board_spread_mm_deg": [tm, td],
        "joint_offsets_deg": offsets,
    }
    if sim_cam is not None:
        dm, dd = pose_spread([res["T_hand_wrist"]], sim_cam)
        report["wrist"]["vs_sim_gripper_cam_mm_deg"] = [dm, dd]
        print(f"wrist camera vs the sim's gripper_cam: {dm:.1f} mm, {dd:.1f} deg apart")
    if "T_base_scene" in res:
        T = res["T_base_scene"]
        look = lookat_on_table(T)
        fovy = float(np.degrees(2 * np.arctan(size[1] / 2 / K_s[1, 1])))
        report["scene"].update({"T_base_cam": T.tolist(), "pos": T[:3, 3].tolist(), "lookat": look.tolist(),
                                "fovy_deg": fovy, "view_spread_mm_deg": list(res["scene_view_spread_mm_deg"])})
        print(f"scene camera: pos {np.round(T[:3, 3], 3).tolist()} m, looking at {np.round(look, 3).tolist()}, "
              f"fovy {fovy:.0f} deg  (sim v2 has pos (0.46, 0, 0.50), lookat (0.2, 0, 0), fovy 55)")
    out = run / "cameras.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board", help="write a printable ChArUco board")
    b.add_argument("--out", type=Path, default=Path("charuco.png"))
    c = sub.add_parser("capture", help="(Pi) record board images + follower joint angles")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--scene-only", action="store_true", help="scene camera only, for its intrinsics")
    s = sub.add_parser("solve", help="(Mac) intrinsics, hand-eye, scene camera pose")
    s.add_argument("run", type=Path)
    s.add_argument("--scene-intrinsics", type=Path, default=None, help="a --scene-only capture dir")
    s.add_argument("--square-mm", type=float, default=SQUARE_MM, help="measured printed square size")
    s.add_argument("--fit-joint-offsets", action="store_true",
                   help="also fit shoulder_lift / elbow_flex / wrist_flex offsets between LeRobot degrees and sim angles")
    args = ap.parse_args()
    {"board": cmd_board, "capture": cmd_capture, "solve": cmd_solve}[args.cmd](args)


if __name__ == "__main__":
    main()
