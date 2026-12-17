import numpy as np

from scripts.convert_real import GRIPPER, to_sim


def test_real_rest_pose_maps_to_sim_rest():
    # real_lamp1 ep2 first frame (LeRobot deg, gripper %) -> the sim values the Real episodes thread reported
    q = to_sim(np.array([19.9, -103.7, 92.7, 70.0, -3.8, 3.0]))
    assert np.allclose(np.degrees(q[:5]), [5.1, -104.0, 85.2, 66.5, -3.8], atol=0.05)
    assert abs(q[5] - (-0.175)) < 0.01  # jaws shut (2.8-3 %) = the sim's closed limit


def test_gripper_map_matches_sim_pinch_on_29mm_blocks():
    assert abs(GRIPPER.to_rad(18.2) - 0.188) < 0.005  # jaws touching a 28.6 mm block (measured) <-> sim pinch
    assert abs(GRIPPER.to_pct(GRIPPER.to_rad(40.0)) - 40.0) < 1e-6
