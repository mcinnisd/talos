"""Run the v2 expert on random PickWorld layouts and classify its failures.

    .venv/bin/python scripts/expert2_failures.py --episodes 150 --seed 42 --noise 0.04

Prints success by shape and failure kinds: never_touched (the moving jaw never
touched the target), touched_not_lifted, dropped (rose > 2 cm, then fell),
other_moved (a non-target object ended up raised), no_grasp (planner found
none). With --noise, each episode draws DART noise sigma ~ U(0, noise) rad.
"""

import argparse
import collections
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.expert2 import PickExpert  # noqa: E402
from sim.pickworld import PickWorld  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=60)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--noise", type=float, default=0.0, help="max DART sigma (rad)")
parser.add_argument("--offset", type=float, default=0.0, help="max near-grasp offset (m), see PickExpert")
parser.add_argument("--show", type=int, default=10, help="failures to list")
parser.add_argument("--only", type=str, default="", help="comma-separated episode indices to run")
args = parser.parse_args()
only = {int(i) for i in args.only.split(",") if i}

w = PickWorld()
fps = 10
sub = int(round(1 / (fps * w.model.opt.timestep)))
kinds = collections.Counter()
by_shape = collections.defaultdict(lambda: [0, 0])
by_width = collections.defaultdict(lambda: [0, 0])
rows = []
for i in range(args.episodes):
    if only and i not in only:
        continue
    # Separate streams per episode: the same layouts at every noise level, and any episode replays alone.
    ep = w.reset(np.random.default_rng([args.seed, i]))
    noise_rng = np.random.default_rng([args.seed, i, 1])
    sigma = float(noise_rng.uniform(0, args.noise)) if args.noise > 0 else 0.0
    ex = PickExpert(w, noise_rng, noise=sigma, offset=args.offset)
    z0 = w.object_pose(ep.target)[0][2]
    zmax, touched = z0, False
    try:
        for phase, label, executed in ex.run(ep, fps):
            w.data.ctrl[:6] = executed
            for _ in range(sub):
                mujoco.mj_step(w.model, w.data)
            zmax = max(zmax, w.object_pose(ep.target)[0][2])
            for c in w.data.contact[: w.data.ncon]:
                if ep.target.geom in (c.geom1, c.geom2) and (c.geom1 in ex.jaw_geoms or c.geom2 in ex.jaw_geoms):
                    touched = True
    except RuntimeError:
        k = "no_grasp"
    else:
        other_up = any(w.object_pose(o)[0][2] > o.half_height + 0.01 for o in ep.objects if o is not ep.target)
        if w.lifted(ep):
            k = "ok"
        elif other_up:
            k = "other_moved"
        elif not touched:
            k = "never_touched"
        elif zmax - z0 > 0.02:
            k = "dropped"
        else:
            k = "touched_not_lifted"
    kinds[k] += 1
    by_shape[ep.target.shape][0] += k == "ok"
    by_shape[ep.target.shape][1] += 1
    width = 2000 * ep.target.half[0]  # mm across the jaws (narrow side / diameter)
    wbin = "20-25" if width < 25 else "25-30" if width < 30 else "30-36"
    by_width[wbin][0] += k == "ok"
    by_width[wbin][1] += 1
    if k != "ok" and len(rows) < args.show:
        rows.append((i, k, ep.target.shape, np.round(2000 * ep.target.half, 0).tolist(), round(sigma, 3),
                     round(float(w.data.qpos[5]), 2), round(float(zmax - z0) * 1000)))

ok, total = kinds["ok"], sum(kinds.values())
print(f"success {ok}/{total} = {100 * ok / total:.0f}%  noise<={args.noise}")
print("by shape:", {s: f"{a}/{b}" for s, (a, b) in sorted(by_shape.items())})
print("by grasp width (mm):", {s: f"{a}/{b}" for s, (a, b) in sorted(by_width.items())})
print("kinds:", dict(kinds))
print("(episode, kind, shape, size mm, sigma, final gripper rad, max rise mm)")
for r in rows:
    print(r)
