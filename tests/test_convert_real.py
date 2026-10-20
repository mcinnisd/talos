import numpy as np

from scripts.convert_real import GRIPPER, to_sim


def test_real_rest_pose_maps_to_sim_rest():
    # real_lamp1 ep2 first frame (LeRobot deg, gripper %) -> the sim values the Real episodes thread reported
    q = to_sim(np.array([19.9, -103.7, 92.7, 70.0, -3.8, 3.0]))
    assert np.allclose(np.degrees(q[:5]), [5.1, -104.0, 85.2, 66.5, -3.8], atol=0.05)
    assert -0.1 < q[5] < -0.03  # jaws shut


def test_gripper_map_matches_sim_pinch_on_29mm_blocks():
    assert abs(GRIPPER.to_rad(13.75) - 0.188) < 0.01  # cube/triangle held at ~12-17 % <-> sim pinch 0.188 rad
    assert abs(GRIPPER.to_pct(GRIPPER.to_rad(40.0)) - 40.0) < 1e-6
