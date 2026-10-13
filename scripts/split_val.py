"""Move a held-out validation slice out of a sim recording (every Nth episode), before upload.

    .venv/bin/python scripts/split_val.py sim_runs/v5_place --every 20    # 1000 -> 950 train + 50 val

The val episodes go to <recording>_val/ with the same meta.json. They are only ever used for validation loss.
"""

import argparse
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", type=Path)
    ap.add_argument("--every", type=int, default=20)
    a = ap.parse_args()
    val = a.recording.with_name(a.recording.name + "_val")
    val.mkdir(exist_ok=True)
    files = sorted(a.recording.glob("episode_*.npz"))
    moved = [f for i, f in enumerate(files) if i % a.every == a.every - 1]
    for f in moved:
        shutil.move(str(f), val / f.name)
    if (a.recording / "meta.json").exists():
        shutil.copy(a.recording / "meta.json", val / "meta.json")
    print(f"{len(files) - len(moved)} train episodes stay in {a.recording}, {len(moved)} moved to {val}")


if __name__ == "__main__":
    main()
