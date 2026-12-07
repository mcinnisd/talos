"""robot/run_policy.py and robot/layout_overlay.py offline: MockFollower, grey frames, a mock policy over a real websocket."""

import json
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


def test_fold_back_returns_to_rest_not_to_a_drifted_start():
    runner, robot = make_runner(R.MockPolicy(latency_s=0.05))
    robot.arm.pos["shoulder_pan.pos"] += 10.0  # a start pose that drifted off rest
    assert runner.fold_to_rest()
    assert abs(runner.arm.state()[0] - R.REST_SIM[0]) < np.radians(3)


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
    assert len(z["log_t_wall"]) == len(z["log_read_ms"]) == len(z["log_write_ms"]) == len(z["log_t"])
    assert np.isfinite(z["log_read_ms"]).all() and np.isfinite(z["log_write_ms"]).any()
    row = json.loads((tmp_path / "results.jsonl").read_text())
    assert 20 < row["tick_ms_median"] < 50 and row["read_ms_median"] >= 0 and row["write_ms_p99"] is not None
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


def test_schedule_runs_every_model_once_per_layout_in_a_seeded_order():
    s = R.schedule([3, 7, 9, 12], n_models=4, attempts=2, seed=5)
    assert len(s) == 4 * 4 * 2
    assert [t["layout"] for t in s] == [x for lid in (3, 7, 9, 12) for x in [lid] * 8]  # layout by layout
    for lid in (3, 7, 9, 12):
        for att in (0, 1):
            block = [t for t in s if t["layout"] == lid and t["attempt"] == att]
            assert sorted(t["model"] for t in block) == [0, 1, 2, 3] and [t["slot"] for t in block] == [0, 1, 2, 3]
    assert s == R.schedule([3, 7, 9, 12], 4, 2, seed=5)  # same seed, same order (a resumed run relies on it)
    orders = {tuple(t["model"] for t in s if t["layout"] == lid and t["attempt"] == 0) for lid in (3, 7, 9, 12)}
    assert len(orders) > 1  # the order changes from layout to layout: the slot letter doesn't name a model
    assert R.schedule([3, 7], 4, 1, seed=5) == [t for t in R.schedule([3, 7, 9], 4, 1, seed=5) if t["layout"] != 9]


def test_finished_trials_skips_redone_keeps_unscored(tmp_path):
    rows = [{"layout": 1, "label": "SIM", "attempt": 0, "score": "placed", "redo": False},
            {"layout": 1, "label": "REAL", "attempt": 0, "score": None, "redo": False},  # to be scored from video
            {"layout": 2, "label": "SIM", "attempt": 0, "score": "grasped", "redo": True},
            {"layout": 2, "label": "SIM", "attempt": 1, "score": "wrong_placed", "redo": False}]
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert R.finished_trials(tmp_path) == {(1, "SIM", 0), (1, "REAL", 0), (2, "SIM", 1)}
    assert R.finished_trials(tmp_path / "nowhere") == set()


def test_reconnecting_policy_reconnects_once_and_passes_server_errors_on():
    made = []

    class Flaky:
        metadata = {"m": 1}

        def __init__(self, url):
            self.dead = len(made) == 0  # the first connection has gone away
            made.append(self)

        def infer(self, obs):
            if self.dead:
                raise ConnectionError("closed")
            if obs.get("bad"):
                raise RuntimeError("policy server error: traceback")
            return {"actions": np.zeros((10, 6))}

        def close(self):
            pass

    p = R.ReconnectingPolicy("ws://x", connect=Flaky)
    assert p.infer({})["actions"].shape == (10, 6) and p.reconnects == 1 and len(made) == 2
    with pytest.raises(RuntimeError):
        p.infer({"bad": True})
    assert len(made) == 2  # a server-side error is not a reason to reconnect


def test_stage_scores_are_ordered_and_wrong_block_has_no_stage():
    assert [R.STAGE[R.SCORES[k]] for k in "nrgop"] == [0, 1, 2, 3, 4]
    assert R.STAGE.get(R.SCORES["w"]) is None and R.STAGE.get(R.SCORES["x"]) is None


def test_score_real_test_summary_and_pairs(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("score", "scripts/score_real_test.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    rows = []
    for lid in range(1, 11):  # A places on every layout, B only on the first two; one redo and one unscored row
        rows.append({"layout": lid, "label": "A", "attempt": 0, "score": "placed", "redo": False})
        rows.append({"layout": lid, "label": "B", "attempt": 0, "score": "placed" if lid <= 2 else "wrong_placed",
                     "redo": False})
    rows += [{"layout": 1, "label": "B", "attempt": 0, "score": "neither", "redo": True},
             {"layout": 2, "label": "B", "attempt": 0, "score": None, "redo": False}]
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    loaded = S.load([tmp_path])
    s = S.summarise(loaded)
    assert s["A"]["placed"]["k"] == 10 and s["B"]["n"] == 10 and s["B"]["placed"]["k"] == 2
    assert s["B"]["wrong_block"]["k"] == 8 and s["B"]["reached"]["k"] == 2  # a wrong block is below every stage
    (p,) = S.paired(loaded)
    assert (p["placed_only_a"], p["placed_only_b"], p["n"]) == (8, 0, 10) and p["p_placed"] < 0.01
    second = tmp_path / "second"  # a second run folder over the same layouts: its cells must not overwrite the first's
    second.mkdir()
    (second / "results.jsonl").write_text("\n".join(json.dumps({**r, "run": "second"}) for r in rows) + "\n")
    (p,) = S.paired(S.load([tmp_path, second]))
    assert (p["placed_only_a"], p["n"]) == (16, 20)
    lo, hi = S.wilson(77, 100)
    assert abs(lo - 0.68) < 0.01 and abs(hi - 0.84) < 0.01
    assert S.sign_test(0, 0) == 1.0 and S.sign_test(5, 5) == 1.0


def test_a_late_reply_from_the_previous_model_is_never_taken_as_the_next_ones():
    """A trial ended mid-query leaves that model's reply behind; the next warm-up must wait for its own answer."""
    import threading

    gate = threading.Event()

    class Slow(R.MockPolicy):
        def infer(self, obs):
            gate.wait(2)
            return {"actions": np.full((10, 6), 7.0)}

    r, _ = make_runner(Slow())
    r.tick.refresh()
    r.worker.submit({**r.tick.obs, "prompt": "x"}, r.clock(), r.arm.state(), r._next_gen())  # in flight
    threading.Timer(0.2, gate.set).start()
    seen = []

    class Next(R.MockPolicy):
        def infer(self, obs):
            seen.append(True)
            return super().infer(obs)

    r.use(Next())  # waits for the stale query and drops it
    assert r.worker.poll() is None and not r.worker.busy
    r.warm_up("x")
    assert seen == [True]


class FlakyCam:
    """Stands in for OpenCVCamera: read_latest raises while `broken`; connect() fails `connect_failures` times."""

    def __init__(self, connect_failures=0):
        self.broken, self.connect_failures, self.connects, self.disconnects = False, connect_failures, 0, 0
        self.use_rgb = True

    @property
    def is_connected(self):
        return not self.broken

    def connect(self, *a, **kw):
        self.connects += 1
        if self.connect_failures > 0:
            self.connect_failures -= 1
            raise ConnectionError("not there yet")
        self.broken = False

    def disconnect(self):
        self.disconnects += 1

    def read_latest(self, *a, **kw):
        if self.broken:
            raise TimeoutError("latest frame is too old")
        return np.full((480, 640, 3), 7, np.uint8)


def wait_for(cond, timeout=5.0):
    t_end = time.time() + timeout
    while time.time() < t_end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_guarded_camera_returns_last_frame_and_reconnects():
    cam = FlakyCam(connect_failures=2)
    g = R.GuardedCamera(cam, "wrist", retry_s=0.05, settle_s=0.05)
    assert g.read_latest()[0, 0, 0] == 7 and g.ok and g.is_connected and g.use_rgb
    cam.broken = True
    assert g.read_latest()[0, 0, 0] == 7  # the last good frame, no exception
    assert not g.ok and g.is_connected and g.drops == 1  # still "connected": the follower keeps taking commands
    assert wait_for(lambda: cam.connects == 3 and not g._fixing)  # two failed connects, then success
    g.read_latest()
    assert g.ok and g.drops == 1


def test_guarded_camera_that_recovers_by_itself_is_not_reconnected():
    cam = FlakyCam()
    g = R.GuardedCamera(cam, "front", retry_s=0.05, settle_s=0.2)
    g.read_latest()
    cam.broken = True
    g.read_latest()
    cam.broken = False  # stream comes back within the settle time
    assert wait_for(lambda: not g._fixing)
    g.read_latest()
    assert g.ok and cam.connects == 0 and cam.disconnects == 0


def test_camera_drop_ends_the_trial_and_holds_the_arm():
    cams = {"front": FlakyCam(), "wrist": FlakyCam()}
    robot = R.DryRobot(cams)
    robot.connect()
    cams["wrist"].connect_failures = 1000  # unplugged from here on
    R.guard_cameras(robot)
    robot.cameras["wrist"].retry_s = robot.cameras["wrist"].settle_s = 0.05
    args = SimpleNamespace(calib=R.CALIB, max_step=0.15, vmax=1.5, mode="sync", execute=5, time_limit=3.0)
    runner = R.Runner(robot, R.MockPolicy(latency_s=0.05), args, FakeKeys())
    threading.Timer(0.8, lambda: setattr(cams["wrist"], "broken", True)).start()
    res = runner.trial("x", None)
    assert res["end"] == "camera dropped" and res["duration_s"] < 2.0
    assert runner.cams_down() == ["wrist"]
    sent_before = len(robot.arm.sent)
    runner.hold()  # the follower still takes commands with the camera down
    assert len(robot.arm.sent) == sent_before + 1
    cams["wrist"].connect_failures = 0  # plugged back in
    assert wait_for(lambda: (robot.get_observation() is not None) and not runner.cams_down())


def test_off_rest_and_fold_waypoints():
    assert R.off_rest(R.REST_SIM) is None
    twisted = R.REST_SIM.copy()
    twisted[4] = np.radians(-85)  # the 2026-11-17 start pose
    assert "wrist_roll" in R.off_rest(twisted)
    assert len(R.fold_waypoints(R.REST_SIM + np.radians(2))) == 1  # already at rest: straight there
    reach = np.radians([-20.0, -9.0, -1.0, 54.0, -88.0, 38.0])  # a real trial's end pose
    w1, w2, w3 = R.fold_waypoints(reach)
    # 1: lift back + wrist up, nothing else moves
    assert np.allclose(w1[[1, 3]], R.REST_SIM[[1, 3]]) and np.allclose(w1[[0, 2, 4, 5]], reach[[0, 2, 4, 5]])
    # 2: then the elbow folds; base and roll still where the trial left them
    assert np.allclose(w2[1:4], R.REST_SIM[1:4]) and np.allclose(w2[[0, 4, 5]], reach[[0, 4, 5]])
    assert np.allclose(w3, R.REST_SIM)  # 3: swing base / roll with the arm folded
    for w in (w1, w2, w3):
        assert (w >= R.JOINT_LO).all() and (w <= R.JOINT_HI).all()


def test_fold_to_rest_from_a_trial_end_and_from_a_twisted_wrist():
    from robot.real_arm import action_to_robot

    runner, robot = make_runner(R.MockPolicy(latency_s=0.05), time_limit=1.0)
    runner.trial("x", None)
    robot.arm.pos.update(action_to_robot(np.radians([-20.0, -9.0, -1.0, 54.0, -88.0, 38.0])))
    assert runner.fold_to_rest()
    runner.tick.refresh()
    assert R.off_rest(runner.arm.state()) is None
    assert np.abs(runner.arm.state()[:5] - R.REST_SIM[:5]).max() < np.radians(3)
    twisted = R.REST_SIM.copy()
    twisted[4] = np.radians(-85)
    robot.arm.pos.update(action_to_robot(twisted))
    assert runner.fold_to_rest()
    runner.tick.refresh()
    assert R.off_rest(runner.arm.state()) is None


def test_a_late_reply_from_the_last_trial_never_drives_the_next():
    """A request still out when a trial ends (Enter mid-think) must not become the next trial's first chunk."""
    runner, robot = make_runner(R.MockPolicy(latency_s=0.4), mode="blend", time_limit=2.0)
    runner.keys = FakeKeys({0.6: "\n"})  # ends trial 1 while its second request is in flight
    runner.trial("x", None)
    runner.keys = FakeKeys()
    res = runner.trial("x", None)
    assert min(res["_queries"]["t_obs"]) >= 0  # every chunk used in trial 2 was asked for during trial 2


def test_fold_counts_a_shoulder_resting_short_of_rest_as_arrived():
    """The real folded shoulder may stop a few degrees short of REST_SIM on its hard stop: no 30 s push."""
    from robot.real_arm import action_to_robot

    runner, robot = make_runner(R.MockPolicy(latency_s=0.05))
    stop = R.REST_SIM.copy()
    stop[1] += np.radians(5)  # the arm can't go further than this

    real_send = robot.arm.send_action

    def blocked(action):
        floor = action_to_robot(stop)["shoulder_lift.pos"]
        action = dict(action)
        lo, hi = sorted((floor, action["shoulder_lift.pos"]))
        action["shoulder_lift.pos"] = floor if action_to_robot(R.REST_SIM)["shoulder_lift.pos"] < floor else lo
        return real_send(action)

    robot.arm.send_action = blocked
    robot.arm.pos.update(action_to_robot(stop))
    t0 = time.perf_counter()
    assert runner.fold_to_rest(timeout_s=10)
    assert time.perf_counter() - t0 < 5


def test_scrub_hides_server_urls():
    url = "wss://ta-01-real-model-8000.w.modal.host"
    assert "real-model" not in R.scrub(f"ConnectionClosed: {url} went away", [url])


def test_resume_with_a_prompt_trial_does_not_need_a_layout(tmp_path):
    (tmp_path / "results.jsonl").write_text('{"layout": null, "label": "SIM", "attempt": 0, "score": "p"}\n')
    done = R.finished_trials(tmp_path)
    trial = {"L": None, "prompt": "pick", "model": 0, "slot": 0, "attempt": 0}
    assert (trial.get("layout"), "SIM", trial["attempt"]) not in done
