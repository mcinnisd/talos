"""robot/run_policy.py and robot/layout_overlay.py offline: MockFollower, grey frames, a mock policy over a real websocket."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from robot import run_policy as R
from robot.layout_overlay import SceneCamera, draw_layout, footprints, load_layouts


class FakeKeys:
    """Scripted key presses: {seconds after creation: key}."""

    def __init__(self, script=None):
        self.script, self.t0 = sorted((script or {}).items()), time.perf_counter()

    def get(self):
        if self.script and time.perf_counter() - self.t0 >= self.script[0][0]:
            return self.script.pop(0)[1]
        return None


def make_runner(client, keys=None, **kw):
    args = SimpleNamespace(calib=R.CALIB, max_step=0.15, vmax=1.5, mode="sync", execute=5, time_limit=1.5)
    args.__dict__.update(kw)
    robot = R.DryRobot(None)
    return R.Runner(robot, client, args, keys or FakeKeys()), robot


def test_chunk_jump():
    q = np.zeros(6)
    smooth = np.cumsum(np.full((10, 6), np.radians(5)), 0)
    assert R.chunk_jump(smooth, q) is None
    first = smooth.copy()
    first[:, 1] += np.radians(31)  # the very first step leaves the current command by >30 deg
    assert "shoulder_lift" in R.chunk_jump(first, q) and "step 0" in R.chunk_jump(first, q)
    mid = smooth.copy()
    mid[6:, 2] += np.radians(40)
    assert "elbow_flex" in R.chunk_jump(mid, q) and "step 6" in R.chunk_jump(mid, q)
    grip = smooth.copy()
    grip[:, 5] += 1.5  # the gripper is not guarded (it opens and shuts fast by design)
    assert R.chunk_jump(grip, q) is None


def test_parse_layouts():
    assert R.parse_layouts("1-3,7") == [1, 2, 3, 7]
    assert R.parse_layouts("20") == [20]


def test_dry_trial_follows_the_mock_policy():
    runner, robot = make_runner(R.MockPolicy(latency_s=0.05))
    res = runner.trial("put the red cube in the bowl", None)
    log, q = res["_log"], res["_queries"]
    assert res["end"] == "time limit" and not res["auto_freezes"]
    assert res["queries"] >= 2 and len(q["image"]) >= 2
    assert q["image"][0].shape == (224, 224, 3) and q["image"][0].dtype == np.uint8
    sent = np.array(log["sent"])
    assert not np.isnan(sent).any()
    pan = np.array(log["state"])[:, 0]
    assert np.ptp(pan) > 0.01  # the mock sways the pan joint; the MockFollower followed
    assert np.abs(np.diff(np.array(log["cmd"])[:, :5], axis=0)).max() <= 1.5 / R.CONTROL_HZ + 1e-9  # vmax held
    assert len(robot.arm.sent) == len(log["t"]) + 1  # + the hold at the end


def test_sync_mode_holds_while_the_policy_thinks():
    runner, _ = make_runner(R.MockPolicy(latency_s=0.3), time_limit=2.0)
    res = runner.trial("put the red cube in the bowl", None)
    t, cmd = np.array(res["_log"]["t"]), np.array(res["_log"]["cmd"])
    q = res["_queries"]
    # between a chunk's last executed step and the next reply, the command does not move
    for t_arr, t_next in zip(q["t_arrive"][:-1], q["t_arrive"][1:]):
        idle = (t > t_arr + 0.5 + 0.05) & (t < t_next - 0.01)
        if idle.sum() > 1:
            assert np.ptp(cmd[idle], axis=0).max() < 1e-9


def test_sync_limit_counts_motion_not_waiting():
    runner, _ = make_runner(R.MockPolicy(latency_s=0.3), time_limit=1.0)
    res = runner.trial("x", None)
    assert res["end"] == "time limit" and res["motion_s"] == 1.0 and res["queries"] == 2
    assert res["duration_s"] > 1.5  # 2 x 0.3 s thinking on top


def test_blend_mode_runs():
    runner, _ = make_runner(R.MockPolicy(latency_s=0.2), mode="blend")
    res = runner.trial("put the red cube in the bowl", None)
    assert res["queries"] >= 3 and not res["auto_freezes"]


def test_jump_freezes_and_stops_commanding():
    runner, robot = make_runner(R.MockPolicy(latency_s=0.05, jump_at=1))
    res = runner.trial("put the red cube in the bowl", None)
    assert len(res["auto_freezes"]) == 1 and "shoulder_lift" in res["auto_freezes"][0]
    frozen = np.array(res["_log"]["frozen"])
    assert frozen[-1] and np.isnan(np.array(res["_log"]["sent"])[frozen]).all()
    assert res["queries"] == 2  # nothing more asked while frozen


def test_space_freezes_and_resumes_and_enter_ends():
    runner, _ = make_runner(R.MockPolicy(latency_s=0.05), FakeKeys({0.3: " ", 0.8: " ", 1.2: "\n"}), time_limit=5)
    res = runner.trial("put the red cube in the bowl", None)
    frozen, t = np.array(res["_log"]["frozen"]), np.array(res["_log"]["t"])
    assert res["hand_freezes"] == 1 and res["end"] == "stopped by hand" and res["duration_s"] < 2
    assert frozen[(t > 0.4) & (t < 0.7)].all() and not frozen[t > 0.9].any()


def test_policy_error_freezes():
    class Broken(R.MockPolicy):
        def infer(self, obs):
            raise RuntimeError("server gone")

    runner, _ = make_runner(Broken())
    res = runner.trial("x", None)
    assert res["auto_freezes"] and "server gone" in res["auto_freezes"][0]


def test_fold_back_reaches_the_start_pose():
    runner, robot = make_runner(R.MockPolicy(latency_s=0.05))
    runner.tick.refresh()
    q0 = runner.arm.state().copy()
    robot.arm.pos["shoulder_pan.pos"] += 10.0
    assert runner.fold_back(q0)
    assert abs(runner.arm.state()[0] - q0[0]) < np.radians(3)


def test_over_a_websocket_like_openpi(tmp_path):
    """The observation survives sim/policy_client.py's msgpack framing; the reply drives the trial."""
    pytest.importorskip("websockets")
    from websockets.sync.server import serve

    from sim.policy_client import PolicyClient, _packb, _unpackb

    seen, policy = [], R.MockPolicy(latency_s=0.05)

    def handler(ws):
        ws.send(_packb({"server": "fake openpi"}))
        for msg in ws:
            obs = _unpackb(msg)
            seen.append(obs)
            ws.send(_packb(policy.infer(obs)))

    with serve(handler, "127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = PolicyClient(f"ws://127.0.0.1:{server.socket.getsockname()[1]}")
        runner, _ = make_runner(client)
        res = runner.trial("drop the blue thing in the bowl", None)
        client.close()
        server.shutdown()
    assert res["queries"] >= 2 and not res["auto_freezes"]
    o = seen[0]
    assert set(o) == {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
    assert o["observation/state"].dtype == np.float32 and o["observation/state"].shape == (6,)
    assert o["prompt"] == "drop the blue thing in the bowl"
    assert np.allclose(o["observation/state"], R.REST_SIM, atol=0.02)  # the dry arm starts at the sim's rest pose


def test_save_trial(tmp_path):
    runner, _ = make_runner(R.MockPolicy(latency_s=0.05), time_limit=0.8)
    res = runner.trial("x", None)
    R.save_trial(tmp_path, "layout_01", res)
    z = np.load(tmp_path / "layout_01.npz")
    assert z["query_image"].shape[1:] == (224, 224, 3) and len(z["log_t"]) == len(z["log_state"])
    assert (tmp_path / "results.jsonl").read_text().count("\n") == 1


def test_overlay_projection():
    cam = SceneCamera()
    lookat = [0.256, 0.149, 0.0]  # docs/calibration run2 desk_frame scene_lookat: the optical axis hits it
    assert np.allclose(cam.project(lookat)[0], cam.K[:2, 2], atol=1.0)
    for L in load_layouts().values():
        for _, _, _, pts in footprints(L):
            uv = cam.project(pts)
            assert (uv[:, 0] > 80).all() and (uv[:, 0] < 560).all() and (uv[:, 1] > 0).all() and (uv[:, 1] < 480).all()
    img = draw_layout(np.zeros((480, 640, 3), np.uint8), cam, load_layouts()[1])
    assert img.any()
