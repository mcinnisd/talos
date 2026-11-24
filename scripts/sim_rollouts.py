"""Closed-loop sim rollouts of a served policy on the frozen real test layouts, from a chosen start pose.

Separates "the start pose" from "the images": the same layouts in the sim (nominal camera), started either from the
rest pose the sim trains on or from the real trials' start poses of a run (on 2026-11-17: wrist rolled ~90 deg).

    .venv/bin/python scripts/sim_rollouts.py wss://... --label SIM --layouts 1-10 \
        --real-starts ~/talos_runs/20261117-201521_SIM+SIMREAL+REAL+REAL2K --out ~/talos_runs/real_sim/rollouts_SIM.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robot.run_policy import parse_layouts  # noqa: E402
from scripts.real_sim_pairs import frozen_episodes, set_layout  # noqa: E402
from sim.eval_policy import run_episode_v2  # noqa: E402
from sim.pickworld import V5_REST, PickWorld  # noqa: E402
from sim.record import make_renderer  # noqa: E402


def real_starts(run: Path) -> dict[int, np.ndarray]:
    """First scored trial's start pose per layout."""
    out = {}
    for line in (run / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if (r.get("layout") is not None and r["layout"] not in out and "q_start" in r and not r.get("redo")
                and r.get("score") is not None):
            out[r["layout"]] = np.array(r["q_start"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--label", required=True)
    ap.add_argument("--layouts", default="1-10")
    ap.add_argument("--real-starts", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.url == "mock":
        from robot.run_policy import MockPolicy
        client = MockPolicy(latency_s=0.0)
    else:
        from sim.policy_client import PolicyClient
        client = PolicyClient(args.url)
    w = PickWorld("v3", "place")
    keys, starts, renderer = frozen_episodes(w), real_starts(args.real_starts), make_renderer(w)
    results = []
    for L in parse_layouts(args.layouts):
        for start_name in ("rest", "real"):
            ep = set_layout(w, keys[L])
            q = V5_REST.copy() if start_name == "rest" else starts[L].copy()
            q[5] = V5_REST[5] if start_name == "rest" else q[5]
            w.data.qpos[:6] = q
            w.data.qvel[:] = 0
            w.data.ctrl[:6] = q
            mujoco.mj_forward(w.model, w.data)
            r = run_episode_v2(client, w, renderer, ep, max_steps=args.max_steps)
            r = {k: v for k, v in r.items() if isinstance(v, (bool, int, float, str, type(None)))}
            r.update(layout=L, start=start_name, label=args.label, wrist_roll_deg=float(np.degrees(q[4])))
            results.append(r)
            print(f"layout {L:2d} start={start_name:4s} success={r.get('success')} failure={r.get('failure')} "
                  f"steps={r.get('steps')}", flush=True)
    args.out.write_text(json.dumps(results, indent=1))
    for s in ("rest", "real"):
        ok = [r["success"] for r in results if r["start"] == s]
        print(f"{args.label} from {s}: {sum(ok)}/{len(ok)} placed")


if __name__ == "__main__":
    main()
