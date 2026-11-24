"""Real→sim step 1, part 2: which input breaks a policy on the real arm? Swap real and sim images per moment.

Takes the pairs from scripts/real_sim_pairs.py and asks a served policy for an action chunk on five versions of each
moment: scene × wrist ∈ {real, sim}², plus real/real a second time (pi0.5 samples its chunk from noise, so this is the
noise floor). Same joint state and prompt in all five. Writes the chunks; `--analyze` summarises one or more models:

  * change vs real/real and vs sim/sim (mean |Δ| of the arm joints over the chunk, deg), against the repeat's noise
  * layout dependence: spread of the chunk across layouts at query 0 (a policy that ignores the scene has ~none)
  * target: does the jaw end the chunk pointing at the target block rather than the other two (chance 33%)

    .venv/bin/python scripts/swap_test.py run PAIRS.npz wss://... --label SIM --out ~/talos_runs/real_sim/swap_SIM.npz
    .venv/bin/python scripts/swap_test.py analyze PAIRS.npz ~/talos_runs/real_sim/swap_*.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

COMBOS = ("real_real", "real_sim", "sim_real", "sim_sim", "real_real_again")  # scene_wrist


def obs_for(z, i: int, combo: str) -> dict:
    scene, wrist = combo.split("_")[:2]
    return {"observation/image": z[f"{scene}_image"][i], "observation/wrist_image": z[f"{wrist}_wrist"][i],
            "observation/state": z["state"][i].astype(np.float32), "prompt": str(z["prompt"][i])}


def run(args) -> None:
    z = np.load(args.pairs)
    if args.url == "mock":
        from robot.run_policy import MockPolicy
        client = MockPolicy(latency_s=0.0)
    else:
        from sim.policy_client import PolicyClient
        client = PolicyClient(args.url)
    n = len(z["state"])
    acts = np.full((n, len(COMBOS), 10, 6), np.nan, np.float32)  # combos not asked stay NaN
    ask = args.combos.split(",")
    for i in range(n):
        for c, combo in enumerate(COMBOS):
            if combo not in ask:
                continue
            acts[i, c] = np.asarray(client.infer(obs_for(z, i, combo))["actions"], float)[:10, :6]
        if i % 20 == 0:
            print(f"{i}/{n}", flush=True)
    np.savez_compressed(args.out, actions=acts, label=args.label, combos=np.array(COMBOS))
    print("->", args.out)


def jaw_xy(qs: np.ndarray, kin) -> np.ndarray:
    import mujoco
    m, d = kin
    out = []
    for q in qs:
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        out.append(d.site_xpos[m.site("gripperframe").id][:2].copy())
    return np.array(out)


PAN_AXIS = np.array([0.039, 0.0])  # the turning base's centre in the sim frame (robot/layout_overlay PAN_AXIS_FWD_CM)


def bearing(p: np.ndarray) -> np.ndarray:
    return np.arctan2(p[..., 1] - PAN_AXIS[1], p[..., 0] - PAN_AXIS[0])


def picks_target(start: np.ndarray, end: np.ndarray, blocks: list, target: list[int]) -> np.ndarray:
    """Per moment: does the jaw end the chunk pointing (bearing from the base) closest to the target block of the
    three? NaN when the jaw moved under 1 cm. Chance = 1/3. Uses the card positions, so it understates real images
    (the real blocks sat ~50 px from the card's place in the 2026-11-17 images)."""
    out = np.full(len(start), np.nan)
    for i, (s, e) in enumerate(zip(start, end)):
        if np.linalg.norm(e - s) < 0.01:
            continue
        err = [abs((bearing(e) - bearing(b) + np.pi) % (2 * np.pi) - np.pi) for b in blocks[i]]
        out[i] = float(int(np.argmin(err)) == target[i])
    return out


def analyze(args) -> None:
    import mujoco

    from robot.layout_overlay import load_layouts
    from sim.pickworld import PickWorld

    z = np.load(args.pairs)
    cards = load_layouts()
    w = PickWorld("v3", "place")
    kin = (w.model, mujoco.MjData(w.model))
    state, lay, q0 = z["state"], z["layout"], z["query"] == 0
    blocks = [[np.array([b["forward_cm"], b["left_cm"]]) / 100 for b in cards[int(L)]["blocks"]] for L in lay]
    target = [[b["target"] for b in cards[int(L)]["blocks"]].index(True) for L in lay]
    start = jaw_xy(state, kin)
    for f in args.swaps:
        s = np.load(f)
        a, label = s["actions"], str(s["label"])
        rel = np.degrees(a[..., :5] - state[:, None, None, :5])  # chunk relative to the current pose
        print(f"\n== {label} on {args.pairs.name}  ({len(a)} moments)")
        print(f"  noise floor (real/real asked twice): {np.abs(rel[:, 0] - rel[:, 4]).mean():.2f} deg")
        for c, combo in enumerate(COMBOS[:4]):
            d_rr = np.abs(rel[:, c] - rel[:, 0]).mean()
            d_ss = np.abs(rel[:, c] - rel[:, 3]).mean()
            spread = rel[q0, c, -1].std(0).mean()  # across layouts, chunk end, mean over joints
            pick = picks_target(start, jaw_xy(a[:, c, -1], kin), blocks, target)
            sc, wr = combo.split("_")
            print(f"  scene={sc:4s} wrist={wr:4s}  vs real/real {d_rr:5.2f}  vs sim/sim {d_ss:5.2f} deg   "
                  f"layout spread {spread:5.2f} deg   turns to the target block {100 * np.nanmean(pick):3.0f}% "
                  f"(n={int(np.sum(~np.isnan(pick)))}, chance 33%)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("pairs", type=Path)
    r.add_argument("url")
    r.add_argument("--label", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--combos", default=",".join(COMBOS), help="subset of " + ",".join(COMBOS))
    a = sub.add_parser("analyze")
    a.add_argument("pairs", type=Path)
    a.add_argument("swaps", type=Path, nargs="+")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else analyze(args)


if __name__ == "__main__":
    main()
