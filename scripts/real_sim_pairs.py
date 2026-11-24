"""Real→sim step 1: rebuild moments of a real-arm run in the sim, for swap tests on the policies.

For every scored trial of a run (robot/run_policy.py output) and its first few policy queries, this renders the sim's
scene and wrist images of the same frozen test layout (re-drawn from scripts/make_real_test_layouts.py's seed, so the
blocks, bowl and prompt are exactly the card's) with the arm at the real joint state of that query. Early queries only,
before the arm reaches the blocks, so the static sim layout still matches the real desk. The sim camera sits at its
nominal (unjittered) calibrated pose; lighting is the episode's own sim draw.

    .venv/bin/python scripts/real_sim_pairs.py ~/talos_runs/20261117-201521_SIM+SIMREAL+REAL+REAL2K \
        --queries 3 --out data/real_sim_pairs_20261117.npz

Output npz: real_image / real_wrist / sim_image / sim_wrist (N, 224, 224, 3) uint8, state (N, 6) sim radians,
prompt (N,), layout (N,), label (N,) = the model that ran the trial, query (N,) = index in the trial,
real_actions (N, 10, 6) = what that model answered on the real images.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robot.layout_overlay import load_layouts  # noqa: E402
from robot.record_real import block_fits, bowl_fits  # noqa: E402
from sim.camera import CAMERA as WRIST_CAM  # noqa: E402
from sim.pickworld import V5_REST, PickWorld  # noqa: E402
from sim.record import make_renderer, render  # noqa: E402
from sim.tabletop import SCENE_CAM  # noqa: E402

SEED, N_LAYOUTS = 7000, 20  # = scripts/make_real_test_layouts.py


def frozen_episodes(w: PickWorld) -> dict[int, tuple]:
    """Re-run the test-set generator's draws; returns {layout id: (rng key k, category, heldout)}."""
    cats = ["color"] * 8 + ["color_shape"] * 6 + ["spatial"] * 6
    np.random.default_rng(SEED).shuffle(cats)
    out, k = {}, -1
    while len(out) < N_LAYOUTS:
        k += 1
        i = len(out)
        try:
            ep = w.reset(np.random.default_rng([SEED, k]), heldout=i % 4 == 0, category=cats[i])
        except RuntimeError:
            continue
        bowl = 100 * np.asarray(ep.bowl_xy)
        xy = [100 * w.object_pose(o)[0][:2] for o in ep.objects]
        if not (bowl_fits(bowl) and all(block_fits(p, o.shape, bowl, [q for q in xy[:j] if np.linalg.norm(p - q) > 7.3])
                                        for j, (p, o) in enumerate(zip(xy, ep.objects)))):
            continue
        out[i + 1] = (k, cats[i], i % 4 == 0)
    return out


def set_layout(w: PickWorld, key) -> object:
    k, cat, held = key
    ep = w.reset(np.random.default_rng([SEED, k]), heldout=held, category=cat)
    m = w.model
    m.cam_pos[w._cam], m.cam_quat[w._cam] = w._cam_pos0, w._cam_quat0  # nominal camera, as calibrated
    return ep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--queries", type=int, default=3, help="first N queries of each trial")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--precontact-cm", type=float, default=None,
                    help="keep every query (up to --queries) whose jaw tips are at least this far from every card block, "
                         "instead of only the first few: later moments while the static sim layout still holds")
    ap.add_argument("--all-trials", action="store_true", help="also unscored and redone trials (an informal run)")
    ap.add_argument("--rest-roll", action="store_true",
                    help="set wrist_roll in the state (and the sim render) to the rest value: separates the start pose "
                         "from the images (the real images keep their real roll)")
    args = ap.parse_args()

    w = PickWorld("v3", "place")
    keys = frozen_episodes(w)
    cards = load_layouts()
    renderer = make_renderer(w)
    rows = [json.loads(x) for x in (args.run / "results.jsonl").read_text().splitlines() if x.strip()]
    out = {k: [] for k in ("real_image", "real_wrist", "sim_image", "sim_wrist", "state", "prompt", "layout", "label",
                           "query", "real_actions")}
    for r in rows:
        if r.get("layout") is None or (not args.all_trials and (r.get("redo") or r.get("score") is None)):
            continue
        lid = r["layout"]
        ep = set_layout(w, keys[lid])
        assert ep.prompt == cards[lid]["prompt"], (lid, ep.prompt, cards[lid]["prompt"])  # the same layout as the card
        z = np.load(args.run / f"{r['trial']}.npz")
        if "query_t_obs" not in z.files:  # a trial with no policy reply
            continue
        t_log, s_log = z["log_t"], z["log_state"]
        blocks = np.array([[b["forward_cm"], b["left_cm"]] for b in cards[lid]["blocks"]]) / 100
        if "query_t_obs" not in z:  # the trial ended before the first policy reply
            continue
        for qi in range(min(args.queries, len(z["query_t_obs"]))):
            state = s_log[int(np.argmin(np.abs(t_log - z["query_t_obs"][qi])))].copy()
            if args.precontact_cm is not None:
                w.data.qpos[:6] = state
                mujoco.mj_kinematics(w.model, w.data)
                jaw = w.data.site_xpos[w.model.site("gripperframe").id][:2]
                if np.linalg.norm(blocks - jaw, axis=1).min() < args.precontact_cm / 100:
                    break  # from here on the arm may have touched the real blocks
            if args.rest_roll:
                state[4] = V5_REST[4]
            w.data.qpos[:6] = state
            mujoco.mj_forward(w.model, w.data)
            out["sim_image"].append(render(renderer, w.data, SCENE_CAM))
            out["sim_wrist"].append(render(renderer, w.data, WRIST_CAM))
            out["real_image"].append(z["query_image"][qi])
            out["real_wrist"].append(z["query_wrist_image"][qi])
            out["state"].append(state.astype(np.float32))
            out["prompt"].append(r["prompt"])
            out["layout"].append(lid)
            out["label"].append(r["label"])
            out["query"].append(qi)
            out["real_actions"].append(z["query_actions"][qi][:10, :6].astype(np.float32))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{k: np.asarray(v) for k, v in out.items()})
    print(f"{len(out['state'])} pairs from {len({(l, q) for l, q in zip(out['layout'], out['label'])})} trials -> {args.out}")


if __name__ == "__main__":
    main()
