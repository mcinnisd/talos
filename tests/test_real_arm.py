import numpy as np

from robot.real_arm import (JOINT_OFFSETS_DEG, LIMITS, GripperMap, MockFollower, RealArm, action_to_robot,
                             state_to_sim)


def test_roundtrip_state_action():
    q = np.array([0.3, -0.5, 1.0, -0.2, 0.7, 0.8])
    back = state_to_sim(action_to_robot(q))
    assert np.allclose(back, q, atol=1e-6)


def test_arm_command_clamped_to_limits():
    act = action_to_robot(np.array([9, -9, 9, -9, 9, 0.0]))
    q = state_to_sim(act)[:5]
    assert np.all(q >= LIMITS[:, 0] - 1e-6) and np.all(q <= LIMITS[:, 1] + 1e-6)  # state is float32
    assert np.isclose(q[0], LIMITS[0, 1])
    assert np.isclose(q[1], LIMITS[1, 0])


def test_joint_offsets_map_folded_rest_to_sim_stops():
    # The follower reads ~0 deg for shoulder_lift / elbow_flex at its folded rest (its calibration pose);
    # in the sim that pose sits near the joint stops (-1.745 / +1.69 rad).
    q = state_to_sim({"shoulder_pan.pos": 0, "shoulder_lift.pos": 0, "elbow_flex.pos": 0, "wrist_flex.pos": 0,
                      "wrist_roll.pos": 0, "gripper.pos": 0})
    assert abs(q[1] - LIMITS[1, 0]) < np.radians(15) and abs(q[2] - LIMITS[2, 1]) < np.radians(15)
    assert np.allclose(np.degrees(q[:5]), JOINT_OFFSETS_DEG)


def test_gripper_map_clamps_to_0_100():
    g = GripperMap()
    assert g.to_pct(-0.175) == 0.0 and g.to_pct(5.0) == 100.0


def test_command_is_rate_limited():
    arm = RealArm(MockFollower(), max_step_rad=0.1)
    sent = arm.command(np.array([1.0, 0, 0, 0, 0, 0]))
    assert np.isclose(sent[0], 0.1)
    assert np.isclose(np.radians(arm.robot.sent[-1]["shoulder_pan.pos"]), 0.1)


def test_converges_to_target_with_repeated_commands():
    arm = RealArm(MockFollower(), max_step_rad=0.2)
    target = np.array([0.5, -0.4, 0.6, 0.3, 0.0, 0.6])
    for _ in range(60):
        arm.command(target)
    assert np.allclose(arm.state(), target, atol=0.02)
