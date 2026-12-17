"""scripts/open_loop.py on synthetic episodes. Run: pytest -q"""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("open_loop", Path(__file__).resolve().parent.parent / "scripts/open_loop.py")
OL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OL)


def _episode(path, n=30):
    t = np.linspace(0, 1, n)[:, None]
    actions = np.radians(np.hstack([20 * t] * 5 + [5 * t])).astype(np.float32)  # every joint ramps 20 deg
    state = np.vstack([actions[:1], actions[:-1]])  # the arm follows one step behind
    img = np.zeros((n, 8, 8, 3), np.uint8)
    np.savez(path, image=img, wrist_image=img, state=state, actions=actions, task=np.array("put the red cube in the bowl"))


class Oracle:
    """Replays the demonstration exactly: zero error."""

    def __init__(self, path):
        self.a, self.s = np.load(path)["actions"], np.load(path)["state"]

    def infer(self, obs):
        t = int(np.argmin(np.abs(self.s - obs["observation/state"]).sum(1)))
        return {"actions": self.a[t: t + 10]}


class Hold:
    def infer(self, obs):
        return {"actions": np.tile(obs["observation/state"], (10, 1))}


def test_oracle_is_exact_and_hold_matches_the_hold_baseline(tmp_path):
    f = tmp_path / "episode_00000.npz"
    _episode(f)
    perfect = OL.summarise([OL.score_episode(Oracle(f), f, every=5)])
    assert perfect["policy"]["arm_deg_mean"] == 0.0 and perfect["hold"]["arm_deg_mean"] > 0
    assert perfect["policy_beats_hold"] == 1.0
    still = OL.summarise([OL.score_episode(Hold(), f, every=5)])
    assert still["policy"] == still["hold"] and still["policy_beats_hold"] == 0.0
    by_step = still["hold"]["arm_deg_by_step"]
    assert by_step == sorted(by_step) and len(by_step) == 10  # holding still falls further behind each step
    assert np.isclose(still["move"]["arm_deg_by_step"][1], 20 / 29, atol=0.01)


def test_short_tail_chunks_are_padded_not_dropped(tmp_path):
    f = tmp_path / "episode_00000.npz"
    _episode(f, n=13)
    r = OL.score_episode(Hold(), f, every=5)
    assert r["queries"] == 3 and r["policy"].shape == (3, 10, 6)
    assert np.isnan(r["policy"][2, 3:]).all() and not np.isnan(r["policy"][2, :3]).any()
