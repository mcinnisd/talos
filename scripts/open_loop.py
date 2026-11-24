"""Open-loop action error: how close a policy's predicted chunks come to held-out demonstrations, sim or real.

    .venv/bin/python scripts/open_loop.py wss://... --label REAL sim_runs/v5_place_val data_real/real_v5_val \
        --every 10 --out docs/results/open_loop_REAL_8000.json

Each episode file (the npz layout sim/record.py and scripts/convert_real.py both write: image, wrist_image, state,
actions, task) is replayed frame by frame without moving anything: at every --every-th frame the policy gets that
frame's two images, joint state and prompt, and its chunk is compared with the demonstration's next actions.

Reported per source folder, in degrees (gripper separately):
- policy: mean |predicted - demonstrated| over the arm joints, by chunk step (1 = the next 0.1 s, ...).
- hold: the same error for "stay where you are" (the current state repeated), the floor any useful policy must beat.
- move: the demonstration's own motion over the same steps, for scale.

Why: a closed-loop sim eval mixes the policy's skill with the sim's fidelity. This table needs no simulator, so
REAL's 0/100 in sim can be split into "REAL can't act on sim frames" (large error on sim episodes, small on real
ones) versus "the sim's dynamics or timing differ" (small error on both). Costs one server for a few minutes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ARM = slice(0, 5)


def episodes(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        out += sorted(p.glob("episode*.npz")) if p.is_dir() else [p]
    return out


def score_episode(client, path: Path, every: int = 10, horizon: int = 10, prompt: str | None = None) -> dict:
    """Per query: |error| (deg) per chunk step and joint for the policy, holding still, and the demo's own motion."""
    ep = np.load(path)
    state, actions = ep["state"].astype(float), ep["actions"].astype(float)
    task = prompt or str(ep["task"])
    n = len(actions)
    pol, hold, move = [], [], []
    for t in range(0, n - 1, every):
        k = min(horizon, n - t)
        obs = {"observation/image": ep["image"][t], "observation/wrist_image": ep["wrist_image"][t],
               "observation/state": state[t].astype(np.float32), "prompt": task}
        pred = np.asarray(client.infer(obs)["actions"], float)[:k, :6]
        demo = actions[t: t + k]
        pad = horizon - len(pred)
        pol.append(np.pad(np.degrees(np.abs(pred - demo)), ((0, pad), (0, 0)), constant_values=np.nan))
        hold.append(np.pad(np.degrees(np.abs(state[t] - demo)), ((0, pad), (0, 0)), constant_values=np.nan))
        move.append(np.pad(np.degrees(np.abs(demo - demo[0])), ((0, pad), (0, 0)), constant_values=np.nan))
    return {"file": str(path), "task": task, "queries": len(pol),
            "policy": np.stack(pol), "hold": np.stack(hold), "move": np.stack(move)}


def summarise(rows: list[dict]) -> dict:
    """Mean over every query of every episode: arm joints (mean over the 5) and gripper, per chunk step."""
    out = {"episodes": len(rows), "queries": int(sum(r["queries"] for r in rows))}
    for key in ("policy", "hold", "move"):
        a = np.concatenate([r[key] for r in rows])  # (queries, horizon, 6)
        out[key] = {"arm_deg_by_step": np.round(np.nanmean(a[:, :, ARM], axis=(0, 2)), 2).tolist(),
                    "gripper_deg_by_step": np.round(np.nanmean(a[:, :, 5], axis=0), 2).tolist(),
                    "arm_deg_by_joint": np.round(np.nanmean(a[:, :, ARM], axis=(0, 1)), 2).tolist(),
                    "arm_deg_mean": round(float(np.nanmean(a[:, :, ARM])), 2)}
    out["policy_beats_hold"] = round(float(np.mean(
        np.nanmean(np.concatenate([r["policy"] for r in rows])[:, :, ARM], axis=(1, 2))
        < np.nanmean(np.concatenate([r["hold"] for r in rows])[:, :, ARM], axis=(1, 2)))), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url", help="policy server wss://..., or 'mock' (holds still) to test the script")
    ap.add_argument("sources", type=Path, nargs="+", help="episode folders (episode*.npz) or files")
    ap.add_argument("--label", default="", help="model name for the report")
    ap.add_argument("--every", type=int, default=10, help="query every Nth frame (10 = once a second)")
    ap.add_argument("--horizon", type=int, default=10, help="chunk steps compared")
    ap.add_argument("--max-episodes", type=int, default=None, help="per source")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    if a.url == "mock":
        class Hold:
            metadata = "mock: holds still"

            def infer(self, obs):
                return {"actions": np.tile(obs["observation/state"], (10, 1))}

            def close(self):
                pass

        client = Hold()
    else:
        from sim.policy_client import PolicyClient

        client = PolicyClient(a.url)
    report = {"label": a.label, "url": a.url, "server": str(getattr(client, "metadata", "")), "every": a.every,
              "horizon": a.horizon, "sources": {}}
    for src in a.sources:
        files = episodes([src])[: a.max_episodes]
        rows = []
        for f in files:
            rows.append(score_episode(client, f, a.every, a.horizon))
            print(f"{f.name}: {rows[-1]['queries']} queries, arm error "
                  f"{np.nanmean(rows[-1]['policy'][:, :, ARM]):.2f} deg (hold {np.nanmean(rows[-1]['hold'][:, :, ARM]):.2f})",
                  flush=True)
        s = summarise(rows)
        report["sources"][str(src)] = s
        print(f"\n{src}: {s['episodes']} episodes, {s['queries']} queries\n"
              f"  arm error by step (deg)  policy {s['policy']['arm_deg_by_step']}\n"
              f"                           hold   {s['hold']['arm_deg_by_step']}\n"
              f"                           move   {s['move']['arm_deg_by_step']}\n"
              f"  policy beats holding still on {100 * s['policy_beats_hold']:.0f}% of queries", flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1))
        print(f"-> {a.out}")
    client.close()


if __name__ == "__main__":
    main()
