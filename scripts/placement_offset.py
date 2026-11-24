"""Where the real bowl and blocks sat versus the sim's drawing of the same test card, in the 224 px policy images.

Colour blobs (blocks) and the bowl's bright interior are found in the real and the sim scene image of each layout's
first query (scripts/real_sim_pairs.py output); prints per-object and median offsets in pixels, and in cm on the desk
using the sim camera (pixels -> desk plane z = 0 through the v3 scene camera, nominal pose).

    .venv/bin/python scripts/placement_offset.py ~/talos_runs/real_sim/pairs_20261117.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robot.layout_overlay import load_layouts  # noqa: E402
from sim.pickworld import PickWorld  # noqa: E402
from sim.tabletop import SCENE_CAM  # noqa: E402

HUE = {"red": [(0, 10), (165, 180)], "green": [(40, 85)], "blue": [(95, 130)], "yellow": [(18, 35)]}


def blobs(img: np.ndarray) -> dict:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    out = {}
    for c, ranges in HUE.items():
        m = np.zeros(img.shape[:2], np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, (lo, 90, 70), (hi, 255, 255))
        m[:40, 150:] = 0  # the gripper corner
        m[150:, :110] = 0  # the tape marker and desk edge
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        big = [(st[k, 4], cen[k]) for k in range(1, n) if st[k, 4] >= 12]
        if big:
            out[c] = max(big, key=lambda t: t[0])[1]
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, wht = cv2.threshold(g, 200, 255, cv2.THRESH_BINARY)
    n, _, st, cen = cv2.connectedComponentsWithStats(wht)
    if n > 1:
        out["bowl"] = cen[1 + int(np.argmax(st[1:, 4]))]
    return out


def pixel_to_desk(uv: np.ndarray, m, d, cam: int, size: int = 224) -> np.ndarray:
    """Ray through pixel uv from the scene camera, intersected with the desk plane z = 0 (sim frame, metres)."""
    R = d.cam_xmat[cam].reshape(3, 3)
    f = size / 2 / np.tan(np.radians(m.cam_fovy[cam]) / 2)
    ray = R @ np.array([(uv[0] - size / 2) / f, -(uv[1] - size / 2) / f, -1.0])
    p0 = d.cam_xpos[cam]
    return (p0 + ray * (-p0[2] / ray[2]))[:2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", type=Path)
    ap.add_argument("--max-px", type=float, default=110, help="ignore matches further apart (colour mix-ups)")
    args = ap.parse_args()
    z = np.load(args.pairs)
    cards = load_layouts()
    w = PickWorld("v3", "place")
    m, d = w.model, mujoco.MjData(w.model)
    cam = m.camera(SCENE_CAM).id
    mujoco.mj_forward(m, d)
    rows, seen = [], set()
    for i in range(len(z["layout"])):
        L = int(z["layout"][i])
        if z["query"][i] != 0 or L in seen:
            continue
        seen.add(L)
        r, s = blobs(z["real_image"][i]), blobs(z["sim_image"][i])
        colours = {b["block"].split()[0] for b in cards[L]["blocks"]}
        for k in sorted(set(r) & set(s)):
            if k != "bowl" and k not in colours:
                continue
            dpx = r[k] - s[k]
            if np.linalg.norm(dpx) > args.max_px:
                continue
            dcm = 100 * (pixel_to_desk(r[k], m, d, cam) - pixel_to_desk(s[k], m, d, cam))
            rows.append((L, k, dpx, dcm))
            print(f"layout {L:2d} {k:7s} real - sim: ({dpx[0]:+6.1f}, {dpx[1]:+6.1f}) px = "
                  f"{dcm[0]:+5.1f} cm forward, {dcm[1]:+5.1f} cm left")
    for name, sel in (("blocks", lambda k: k != "bowl"), ("bowl", lambda k: k == "bowl")):
        px = np.array([p for _, k, p, _ in rows if sel(k)])
        cm = np.array([c for _, k, _, c in rows if sel(k)])
        if len(px):
            print(f"{name:6s} (n={len(px)}): median {np.linalg.norm(px, axis=1).__array__().__abs__().__array__().mean() if False else np.median(np.linalg.norm(px, axis=1)):.1f} px "
                  f"away; median offset {np.median(cm[:, 0]):+.1f} cm forward, {np.median(cm[:, 1]):+.1f} cm left "
                  f"(per-object spread sd {cm[:, 0].std():.1f} / {cm[:, 1].std():.1f} cm)")


if __name__ == "__main__":
    main()
