import numpy as np

from robot.real_arm import (JOINTS, JOINT_OFFSETS_DEG, LIMITS, GripperMap, MockFollower, RealArm, action_to_robot,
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
    # Folded rest as the recalibrated follower reads it (2026-10-13): shoulder_lift ~-100, elbow_flex ~+97 deg;
    # in the sim that pose sits near the joint stops (-1.745 / +1.69 rad).
    q = state_to_sim({"shoulder_pan.pos": 15.6, "shoulder_lift.pos": -100.4, "elbow_flex.pos": 97.2,
                      "wrist_flex.pos": 13.9, "wrist_roll.pos": 0, "gripper.pos": 0})
    assert abs(q[1] - LIMITS[1, 0]) < np.radians(15) and abs(q[2] - LIMITS[2, 1]) < np.radians(15)
    zero = state_to_sim(dict.fromkeys([f"{j}.pos" for j in JOINTS], 0.0))
    assert np.allclose(np.degrees(zero[:5]), JOINT_OFFSETS_DEG)


def test_gripper_map_clamps_to_0_100():
    g = GripperMap()
    assert g.to_pct(-0.5) == 0.0 and g.to_pct(5.0) == 100.0


def test_gripper_map_matches_the_arm_check():
    g = GripperMap()
    assert abs(g.to_rad(2.8) - (-0.175)) < 0.01  # shut on nothing -> sim closed limit
    assert abs(g.to_rad(18.2) - 0.188) < 0.01  # jaws touching a 28.6 mm block -> sim pinch


def test_command_is_rate_limited():
    arm = RealArm(MockFollower(start_deg=-JOINT_OFFSETS_DEG), max_step_rad=0.1)  # starts at sim zero
    sent = arm.command(np.array([1.0, 0, 0, 0, 0, 0]))
    assert np.isclose(sent[0], 0.1)
    assert np.isclose(np.radians(arm.robot.sent[-1]["shoulder_pan.pos"] + JOINT_OFFSETS_DEG[0]), 0.1)


def test_converges_to_target_with_repeated_commands():
    arm = RealArm(MockFollower(), max_step_rad=0.2)
    target = np.array([0.5, -0.4, 0.6, 0.3, 0.0, 0.6])
    for _ in range(60):
        arm.command(target)
    assert np.allclose(arm.state(), target, atol=0.02)


def test_lift_limit_matches_the_v5_sim():
    from sim import pickworld as P

    assert np.isclose(LIMITS[1, 0], P.V5_LIFT_MIN)
    rest = state_to_sim({"shoulder_pan.pos": 19.9, "shoulder_lift.pos": -103.7, "elbow_flex.pos": 92.7,
                         "wrist_flex.pos": 70.0, "wrist_roll.pos": -3.8, "gripper.pos": 2.0})
    sent = action_to_robot(rest)
    assert abs(sent["shoulder_lift.pos"] - (-103.7)) < 1e-3  # a command at the real rest isn't clipped
