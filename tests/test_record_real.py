"""robot/record_real.py duplicates the sim's vocabulary and spawn ranges (the Pi has no MuJoCo); keep them equal."""

import numpy as np

from robot import record_real as R
from sim import pickworld as P


def test_vocabulary_and_ranges_match_the_sim():
    assert tuple(R.COLORS) == tuple(P.V3_COLORS)
    assert R.NOUNS == {k: P.V3_NOUNS[k] for k in P.V3_SHAPES}
    assert R.PLACE_TRAIN_TEMPLATES == P.PLACE_TRAIN_TEMPLATES
    assert list(R.SPATIAL) == list(P.SPATIAL)
    xy = np.array([[20.0, 5.0], [15.0, -3.0], [25.0, 12.0]])
    assert all(R.SPATIAL[k](xy) == P.SPATIAL[k](xy / 100) for k in R.SPATIAL)
    assert np.allclose(np.array(R.SPAWN_RADIUS_CM) / 100, P.SPAWN_RADIUS)
    assert np.allclose(R.SPAWN_ANGLE, P.V3_SPAWN_ANGLE)
    assert np.allclose(np.array(R.BOWL_RADIUS_CM) / 100, P.BOWL_SPAWN_RADIUS)
    assert abs(R.BOWL_OUTER_CM / 100 - P.BOWL["outer_radius"]) < 1e-3
    assert abs(R.BOWL_CLEAR_CM / 100 - P.BOWL_CLEARANCE) < 1e-6


def test_cards_are_valid_scenes():
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = R.draw_card(rng, recovery=False)
        assert sum(b["target"] for b in c["blocks"]) == 1
        target = next(b for b in c["blocks"] if b["target"])
        assert "bowl" in c["prompt"]
        if c["category"] == "spatial":
            assert any(phrase in c["prompt"] for phrase in R.SPATIAL)
        else:
            assert target["block"].split()[0] in c["prompt"]
        bowl = np.array(c["bowl_cm"])
        for b in c["blocks"]:
            assert np.linalg.norm(np.array(b["cm"]) - bowl) > R.BOWL_OUTER_CM + R.BOWL_CLEAR_CM
