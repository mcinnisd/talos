import collections
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from sim.expert2 import PickExpert  # noqa: E402
from sim.pickworld import PickWorld  # noqa: E402

w = PickWorld()
rng = np.random.default_rng(42)
fps = 10
sub = int(round(1 / (fps * w.model.opt.timestep)))
kinds = collections.Counter()
rows = []
for i in range(60):
    ep = w.reset(rng)
    ex = PickExpert(w, rng, noise=0.0)
    z0 = w.object_pose(ep.target)[0][2]
    zmax, touched = z0, False
    for phase, label, executed in ex.run(ep, fps):
        w.data.ctrl[:6] = executed
        for _ in range(sub):
            mujoco.mj_step(w.model, w.data)
        zmax = max(zmax, w.object_pose(ep.target)[0][2])
        for c in w.data.contact[: w.data.ncon]:
            if ep.target.geom in (c.geom1, c.geom2) and (c.geom1 in ex.jaw_geoms or c.geom2 in ex.jaw_geoms):
                touched = True
    if w.lifted(ep):
        kinds["ok"] += 1
        continue
    other_up = any(w.object_pose(o)[0][2] > o.half_height + 0.01 for o in ep.objects if o is not ep.target)
    if other_up:
        k = "other_moved"
    elif not touched:
        k = "never_touched"
    elif zmax - z0 > 0.02:
        k = "dropped"
    else:
        k = "touched_not_lifted"
    kinds[k] += 1
    if len(rows) < 10:
        rows.append((i, k, ep.target.shape, np.round(2000 * ep.target.half, 0).tolist(),
                     round(float(w.data.qpos[5]), 2), round(float(zmax - z0) * 1000)))
print(kinds)
for r in rows:
    print(r)
