"""Summarise a real-arm comparison run (robot/run_policy.py with several models): one table per model, then paired
comparisons on the layouts both models ran.

    python scripts/score_real_test.py ~/talos_runs/20261117-193000_SIM+SIMREAL+REAL+REAL2K [more run folders]

Reads results.jsonl (redone trials and trials without a score are left out). Rates come with Wilson 95 % intervals.
"placed" = score placed; "grasped" = the target was lifted (grasped, over_bowl or placed); "reached" = it at least got
to the target. Wrong-block trials count as failures at every stage and are listed separately. Pairs are compared
per layout with an exact sign test (McNemar) on placed and on the stage reached, so a model is only called better
when it wins on the same layouts, not on easier ones.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

STAGE = {"neither": 0, "reached": 1, "grasped": 2, "over_bowl": 3, "placed": 4}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact p for `wins` vs `losses` among the pairs that differ (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(runs: list[Path]) -> list[dict]:
    rows = []
    for run in runs:
        for line in (run / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("redo") or not r.get("score") or r.get("layout") is None:
                continue
            r["stage"] = STAGE.get(r["score"], -1)  # wrong block: below every stage
            r["_folder"] = str(run)  # stands in for the run name on rows that lack one
            rows.append(r)
    # one row per (run, layout, model, attempt): a trial scored twice (e.g. later from the video) counts once, last wins
    last = {(r.get("run") or r["_folder"], r["layout"], r.get("label", ""), r.get("attempt", 0)): r for r in rows}
    return list(last.values())


def summarise(rows: list[dict]) -> dict:
    by = collections.defaultdict(list)
    for r in rows:
        by[r.get("label", "")].append(r)
    out = {}
    for label, rs in by.items():
        n = len(rs)
        counts = {"placed": sum(r["stage"] >= 4 for r in rs), "grasped": sum(r["stage"] >= 2 for r in rs),
                  "reached": sum(r["stage"] >= 1 for r in rs), "wrong_block": sum(r["stage"] < 0 for r in rs)}
        out[label] = {"n": n, **{k: {"k": v, "rate": v / n, "ci": wilson(v, n)} for k, v in counts.items()},
                      "froze": sum(bool(r.get("auto_freezes")) for r in rs),
                      "scores": dict(collections.Counter(r["score"] for r in rs))}
    return out


def paired(rows: list[dict]) -> list[dict]:
    """Every pair of models on the (run, layout, attempt) cells both ran (trials of different runs never share a cell)."""
    cell = collections.defaultdict(dict)
    for r in rows:
        cell[(r.get("run") or r.get("_folder", ""), r["layout"], r.get("attempt", 0))][r.get("label", "")] = r["stage"]
    labels = sorted({r.get("label", "") for r in rows})
    out = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            both = [(c[a], c[b]) for c in cell.values() if a in c and b in c]
            pw, pl = sum(x >= 4 > y for x, y in both), sum(y >= 4 > x for x, y in both)
            sw, sl = sum(x > y for x, y in both), sum(y > x for x, y in both)
            out.append({"a": a, "b": b, "n": len(both), "placed_only_a": pw, "placed_only_b": pl,
                        "p_placed": sign_test(pw, pl), "further_a": sw, "further_b": sl, "p_stage": sign_test(sw, sl)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None, help="also write the summary here")
    a = ap.parse_args()
    rows = load([r.expanduser() for r in a.runs])
    if not rows:
        raise SystemExit("no scored trials")
    summary, pairs = summarise(rows), paired(rows)
    print(f"{'model':10} {'n':>3}  {'placed':>18}  {'grasped':>18}  {'reached':>18}  wrong  froze")
    for label, s in sorted(summary.items()):
        cols = "  ".join(f"{s[k]['k']:2d} = {100 * s[k]['rate']:3.0f}% ({100 * s[k]['ci'][0]:.0f}-{100 * s[k]['ci'][1]:.0f})"
                         for k in ("placed", "grasped", "reached"))
        print(f"{label:10} {s['n']:3d}  {cols}  {s['wrong_block']['k']:5d}  {s['froze']:5d}")
    print("\npaired, same layouts (exact sign test; p under 0.05 is a real difference at this sample size):")
    for p in pairs:
        print(f"  {p['a']} vs {p['b']} on {p['n']}: placed only {p['a']} {p['placed_only_a']}, only {p['b']} "
              f"{p['placed_only_b']} (p = {p['p_placed']:.2f}); got further {p['a']} {p['further_a']}, {p['b']} "
              f"{p['further_b']} (p = {p['p_stage']:.2f})")
    if a.json:
        a.json.write_text(json.dumps({"runs": [str(r) for r in a.runs], "models": summary, "pairs": pairs}, indent=1))


if __name__ == "__main__":
    main()
