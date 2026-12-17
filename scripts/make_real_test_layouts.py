"""Generate the frozen real-arm test set for docs/experiment_plan.md (run once, before any training).

Layouts come from PickWorld("v3", "place") with a fixed seed, so they follow the same rules as the sim data
(in the scene camera's view, reachable, clear of the bowl) but are never recorded for training.
Positions are in cm from the follower's base: forward (+x) and left (+y, the robot's left).

    .venv/bin/python scripts/make_real_test_layouts.py   # writes docs/test_set/real_test_layouts.{json,md}
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robot.record_real import (BLOCK_LEFT_CM, BOWL_LEFT_CM, PAN_AXIS_FWD_CM, bowl_fits,  # noqa: E402
                               block_fits)  # the card checks: desk, rest gripper, *unjittered* real view
from sim.pickworld import V3_NOUNS, PickWorld  # noqa: E402

SEED = 7000  # sim eval uses 1000+, sim recording 0-99; this stream is reserved for the real test set
N = 20
LIGHTING = ("bright daylight", "dim / evening daylight", "lamp, blinds closed")
OUT = Path(__file__).resolve().parent.parent / "docs" / "test_set"


def main() -> None:
    w = PickWorld("v3", "place")
    # prompt mix fixed at the v5 40/30/30: 8 colour, 6 colour+shape, 6 position, in a seeded shuffled order
    cats = ["color"] * 8 + ["color_shape"] * 6 + ["spatial"] * 6
    np.random.default_rng(SEED).shuffle(cats)
    layouts, k, skipped = [], -1, 0
    while len(layouts) < N:  # draws that don't fit the desk are skipped (2026-10-13)
        k += 1
        i = len(layouts)
        try:
            ep = w.reset(np.random.default_rng([SEED, k]), heldout=i % 4 == 0, category=cats[i])
        except RuntimeError:  # the sim's own "could not fit in view"; skip the draw
            skipped += 1
            continue
        bowl = 100 * np.asarray(ep.bowl_xy)
        xy = [100 * w.object_pose(o)[0][:2] for o in ep.objects]
        # the sim checks the view of its jittered camera; the real test set must fit the real (nominal) one
        if not (bowl_fits(bowl) and all(block_fits(p, o.shape, bowl, [q for q in xy[:j] if np.linalg.norm(p - q) > 7.3])
                                        for j, (p, o) in enumerate(zip(xy, ep.objects)))):
            skipped += 1
            continue
        objs = []
        for o in ep.objects:
            p, yaw = w.object_pose(o)
            objs.append({"block": f"{o.color} {V3_NOUNS[o.shape][0]}", "forward_cm": round(100 * p[0], 1),
                         "left_cm": round(100 * p[1], 1), "yaw_deg": int(round(np.degrees(yaw))) % 180,
                         "target": o is ep.target})
        layouts.append({"id": i + 1, "prompt": ep.prompt, "category": ep.category,
                        "heldout_phrasing": ep.heldout_phrasing, "lighting": LIGHTING[i % 3],
                        "bowl": {"forward_cm": round(100 * ep.bowl_xy[0], 1), "left_cm": round(100 * ep.bowl_xy[1], 1)},
                        "blocks": objs})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "real_test_layouts.json").write_text(json.dumps({"seed": SEED, "desk_left_cm": {"blocks": BLOCK_LEFT_CM,
                                                       "bowl": BOWL_LEFT_CM}, "skipped_draws": skipped,
                                                       "layouts": layouts}, indent=1))
    lines = ["# Real-arm test layouts (frozen)", "",
             f"Generated once from seed {SEED} with `scripts/make_real_test_layouts.py`, before any training; "
             f"regenerated 2026-10-19 with the v5 layout rules (desk, rest gripper, the real unjittered run2 view; draws with blocks outside left {BLOCK_LEFT_CM[0]}..."
             f"{BLOCK_LEFT_CM[1]} cm or the bowl outside {BOWL_LEFT_CM[0]:.1f}...{BOWL_LEFT_CM[1]:.1f} cm skipped: {skipped}; "
             "earlier sets kept as real_test_layouts_v1_pre_desk.* and real_test_layouts_v2_desk_v3rules.*). "
             "Never record these exact setups for training. Positions are cm from the centre of the follower's "
             "turning base to each object's centre: forward, and left (the robot's left; negative = its right). "
             "The JSON keeps the sim/base frame (forward there = shown + 3.9 cm). Yaw: the block's long side angle, 0 = pointing "
             "forward. Say the prompt exactly as written.", ""]
    for L in layouts:
        f0 = PAN_AXIS_FWD_CM  # shown from the turning base's centre (the JSON keeps the sim/base frame)
        lines += [f"## {L['id']}. \"{L['prompt']}\"  ({L['lighting']})", "",
                  f"- bowl centre: {L['bowl']['forward_cm'] - f0:.1f} fwd, {L['bowl']['left_cm']} left"]
        for b in L["blocks"]:
            lines.append(f"- {b['block']}: {b['forward_cm'] - f0:.1f} fwd, {b['left_cm']} left, yaw {b['yaw_deg']}°"
                         + ("  ← target" if b["target"] else ""))
        lines.append("")
    (OUT / "real_test_layouts.md").write_text("\n".join(lines))
    print(f"wrote {OUT}/real_test_layouts.{{json,md}}")


if __name__ == "__main__":
    main()
