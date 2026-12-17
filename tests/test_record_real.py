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
    assert np.allclose(np.array(R.SPAWN_RADIUS_CM) / 100, P.V5_BLOCK_RADIUS)
    assert np.allclose(R.SPAWN_ANGLE, P.V5_SPAWN_ANGLE)
    assert np.allclose(np.array(R.BOWL_RADIUS_CM) / 100, P.V5_BOWL_RADIUS)
    assert np.allclose(np.array(R.BLOCK_LEFT_CM) / 100, P.V5_BLOCK_Y)
    assert np.allclose(np.array(R.BOWL_LEFT_CM) / 100, P.V5_BOWL_Y, atol=1e-3)
    assert abs(R.BOWL_OUTER_CM / 100 - P.BOWL["outer_radius"]) < 1e-4
    assert abs(R.BOWL_HEIGHT_CM / 100 - P.BOWL["height"]) < 1e-4
    assert abs(R.BOWL_CLEAR_CM / 100 - P.BOWL_CLEARANCE) < 1e-6
    assert abs(R.MIN_SPACING_CM / 100 - P.MIN_SPACING) < 1e-6
    assert abs(R.VISIBLE_MARGIN - P.V3_VISIBLE_MARGIN) < 1e-9
    assert all(np.allclose(np.array(R.HALF_CM[k]) / 100, P.V3_HALF[k], atol=1e-4) for k in R.HALF_CM)


def test_layout_checks_match_the_sim():
    import mujoco

    w = P.PickWorld("v3", "place")
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, w._cam_quat0)
    assert np.allclose(R.SCENE_CAM_POS, w._cam_pos0, atol=1e-4)
    assert np.allclose(R.SCENE_CAM_R, Rm.reshape(3, 3), atol=1e-5)
    assert abs(R.SCENE_FOVY_DEG - w.model.cam_fovy[w._cam]) < 1e-6
    w._clear_of_rest_gripper(np.zeros(2), 0.0)  # computes the rest jaw position
    assert np.allclose(np.array(R.REST_GRIPPER_XY_CM) / 100, w._rest_gripper_xy, atol=1e-4)
    assert abs(R.REST_GRIPPER_R_CM / 100 - w._rest_gripper_r) < 1e-9
    # the unjittered sim camera's view checks agree point by point
    w.model.cam_pos[w._cam], w.model.cam_quat[w._cam] = w._cam_pos0, w._cam_quat0
    rng = np.random.default_rng(0)
    for xy in rng.uniform([-5, -15], [45, 40], (300, 2)):
        assert R.in_scene_view(xy) == w.in_scene_view(xy / 100)
        assert R.clear_of_rest_gripper(xy, 3.0) == w._clear_of_rest_gripper(xy / 100, 0.03)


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


def test_cards_stay_on_the_desk():
    rng = np.random.default_rng(1)
    for _ in range(500):
        c = R.draw_card(rng, recovery=False)
        tol = 0.05  # cards are rounded to 0.1 cm
        assert R.BOWL_LEFT_CM[0] - tol <= c["bowl_cm"][1] <= R.BOWL_LEFT_CM[1] + tol
        for b in c["blocks"]:
            assert R.BLOCK_LEFT_CM[0] - tol <= b["cm"][1] <= R.BLOCK_LEFT_CM[1] + tol


class _Cam:
    def __init__(self, path, fail_reads=0, fail_connects=0):
        self.config = type("C", (), {"index_or_path": str(path)})()
        self.fail_reads, self.fail_connects, self.connects = fail_reads, fail_connects, 0

    def read_latest(self):
        if self.fail_reads:
            raise RuntimeError("read failed")
        return np.zeros((2, 2, 3))

    def disconnect(self):
        raise RuntimeError("already gone")

    def _cleanup_resources(self):
        pass

    def connect(self):
        if self.fail_connects:
            self.fail_connects -= 1
            raise ConnectionError("not yet")
        self.connects += 1
        self.fail_reads = 0


def test_camera_drop_is_detected_and_reconnected(tmp_path, monkeypatch):
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    (tmp_path / "front").touch()
    (tmp_path / "wrist").touch()
    robot = type("Rb", (), {})()
    robot.cameras = {"wrist": _Cam(tmp_path / "wrist"), "front": _Cam(tmp_path / "front", fail_reads=1, fail_connects=2)}
    assert R.camera_dropped(robot) == "front"
    robot.cameras["wrist"].config.index_or_path = str(tmp_path / "missing")
    assert R.camera_dropped(robot) == "wrist"
    robot.cameras["wrist"].config.index_or_path = str(tmp_path / "wrist")
    R.reconnect_cameras(robot)
    assert robot.cameras["front"].connects == 1 and robot.cameras["wrist"].connects == 1
    assert R.camera_dropped(robot) is None


def test_startup_retries_a_camera_that_fails_to_open(tmp_path, monkeypatch):
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    (tmp_path / "front").touch()
    (tmp_path / "wrist").touch()

    class Cam(_Cam):
        is_connected = property(lambda self: self.connects > 0)

    class Bus:
        is_connected = False

    class Robot:
        def __init__(self):
            self.bus, self.configured = Bus(), False
            self.cameras = {"wrist": Cam(tmp_path / "wrist", fail_connects=2), "front": Cam(tmp_path / "front")}

        def connect(self):
            self.bus.is_connected = True
            for c in self.cameras.values():
                c.connect()
            self.configure()

        def configure(self):
            self.configured = True

    robot = Robot()
    R.connect_robot(robot)
    assert robot.configured and all(c.connects == 1 for c in robot.cameras.values())


def test_recovery_schedule_tops_up_to_the_target_fraction():
    rng = np.random.default_rng(0)
    assert sum(R.recovery_schedule(rng, 10, 0.2)) == 2
    assert sum(R.recovery_schedule(rng, 10, 0.2, done=10, done_recovery=4)) == 0  # 4/20 already
    assert sum(R.recovery_schedule(rng, 20, 0.2, done=10, done_recovery=1)) == 5  # 6/30



def test_at_rest_detects_the_folded_pose():
    assert R.at_rest({"shoulder_lift.pos": -103.7})
    assert not R.at_rest({"shoulder_lift.pos": -40.0})


def test_dropped_video_frames_reads_the_streaming_encoder():
    enc = type("E", (), {"_dropped_frames": {"front": 2, "wrist": 1}})()
    ds = type("D", (), {"writer": type("W", (), {"_streaming_encoder": enc})()})()
    assert R.dropped_video_frames(ds) == 3
    assert R.dropped_video_frames(type("D", (), {"writer": None})()) == 0
