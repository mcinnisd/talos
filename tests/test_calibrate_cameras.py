"""Camera calibration math (scripts/calibrate_cameras.py) on synthetic data with known answers.

1. A rendered ChArUco board, warped by a known camera pose, is detected and PnP recovers the pose.
2. Hand-eye + chaining recovers the wrist camera on the gripper and the scene camera in the base
   frame from real forward kinematics, with a little measurement noise. Run: pytest -q
"""

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "calibrate_cameras", Path(__file__).resolve().parent.parent / "scripts" / "calibrate_cameras.py")
CC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CC)

K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
NO_DIST = np.zeros(5)


def rot(axis, deg):
    return cv2.Rodrigues(np.radians(deg) * np.asarray(axis, float))[0]


def angle_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def test_board_detect_and_pnp():
    board = CC.make_board()
    px_per_sq = 100  # 80 trips an OpenCV 4.13 assertion in generateImage
    margin = 20  # marginSize=0 trips an assertion in OpenCV 4.13
    img = board.generateImage((CC.SQUARES_X * px_per_sq + 2 * margin, CC.SQUARES_Y * px_per_sq + 2 * margin),
                              marginSize=margin)
    m_per_px = CC.SQUARE_MM / 1000 / px_per_sq
    # Camera 40 cm above the board, tilted 20 deg, board roughly centred.
    T_cam_board = CC.to_T(rot([1, 0, 0], 20) @ rot([0, 0, 1], 10), [-0.08, -0.11, 0.40])
    # Homography from board-image pixels to camera pixels: K [r1 r2 t] S.
    R, t = T_cam_board[:3, :3], T_cam_board[:3, 3]
    S = np.array([[m_per_px, 0, -margin * m_per_px], [0, m_per_px, -margin * m_per_px], [0, 0, 1.0]])
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ S
    view = cv2.warpPerspective(img, H, (640, 480), borderValue=255)
    det = CC.detect(board, view)
    assert det is not None and len(det[0]) >= 20
    T = CC.pnp(*det, K, NO_DIST)
    assert np.linalg.norm(T[:3, 3] - t) < 0.003  # 3 mm
    assert angle_deg(T[:3, :3], R) < 0.5


@pytest.mark.parametrize("noise", [0.0, 1.0])
def test_hand_eye_chain_recovers_cameras(noise):
    kin = CC.Kinematics()
    rng = np.random.default_rng(0)
    # Ground truth: wrist camera ~ where the sim puts it (a few cm off the gripper body, tilted),
    # board flat on the table 25 cm ahead, scene camera up and in front looking back down.
    X = CC.to_T(rot([0.3, 1, 0.2], 160), [0.01, -0.06, 0.03])
    T_base_board = CC.to_T(rot([0, 0, 1], 90), [0.22, -0.05, 0.0])
    T_base_scene = CC.to_T(rot([1, 0, 0], 180) @ rot([1, 0, 0], -35), [0.35, 0.0, 0.45])

    T_base_hand, T_wrist_board = [], []
    for _ in range(18):
        q = rng.uniform([-1.0, -1.2, -0.5, -1.2, -2.5], [1.0, 0.6, 1.4, 1.2, 2.5])
        Tbh = kin.T_base_hand(q)
        Tct = CC.inv(Tbh @ X) @ T_base_board
        # "noise" ~ 1 mm / 0.1 deg of PnP error per view
        Tct = CC.to_T(rot(rng.normal(size=3), 0.1 * noise) @ Tct[:3, :3], Tct[:3, 3] + rng.normal(0, 0.001 * noise, 3))
        T_base_hand.append(Tbh)
        T_wrist_board.append(Tct)
    T_scene_board = [CC.inv(T_base_scene) @ T_base_board] * 5

    res = CC.solve_chain(T_base_hand, T_wrist_board, T_scene_board)
    tol_mm = 1 + 4 * noise
    assert np.linalg.norm(res["T_hand_wrist"][:3, 3] - X[:3, 3]) * 1000 < tol_mm
    assert angle_deg(res["T_hand_wrist"][:3, :3], X[:3, :3]) < 0.2 + 0.5 * noise
    assert np.linalg.norm(res["T_base_scene"][:3, 3] - T_base_scene[:3, 3]) * 1000 < tol_mm
    assert res["target_spread_mm_deg"][0] < tol_mm


def test_lookat_on_table():
    # Camera 50 cm up at x = 0.46 looking straight down: optical axis hits the table under it.
    T = CC.to_T(rot([1, 0, 0], 180), [0.46, 0.0, 0.5])
    assert np.allclose(CC.lookat_on_table(T), [0.46, 0.0, 0.0], atol=1e-9)
