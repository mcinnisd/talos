"""Async chunk execution under latency (sim/chunk_executor.py). Run: pytest -q

Pure NumPy: a known reference trajectory plays the role of the policy, so each
mode's behaviour under delay can be checked exactly, without MuJoCo or a GPU.
"""

import numpy as np
import pytest

from sim.chunk_executor import ChunkExecutor, LatencyModel, SimulatedLink, request_period, smoothness

DT = 0.1  # policy step (10 Hz)
DT_CTRL = 0.01  # control tick (100 Hz)
H = 10


def ref(t):
    """Reference joint trajectory (2 joints): smooth, non-trivial."""
    t = np.asarray(t, float)
    return np.stack([np.sin(t), 0.5 * np.cos(2 * t)], axis=-1)


def oracle_chunk(t_obs):
    return ref(t_obs + DT * (np.arange(H) + 1))


def run(mode, delay, T_end=4.0, replan=0.5, max_in_flight=1, adaptive=False, **kw):
    """Drive an executor with oracle chunks arriving `delay` s after each request."""
    ex = ChunkExecutor(ref(0.0), DT, mode, **kw)
    link = SimulatedLink(lambda obs: oracle_chunk(obs["t"]), LatencyModel(delay * 1000, None),
                         max_in_flight=max_in_flight)
    ts, cmds, last_req = [], [], -np.inf
    n = int(round(T_end / DT_CTRL))
    for k in range(n):
        t = k * DT_CTRL
        reply = link.poll(t)
        if reply is not None:
            ex.on_chunk(*reply)
        period = request_period(replan, H * DT, link.delay_estimate(), DT) if adaptive else replan
        if not link.busy and t - last_req >= period - 1e-9:
            link.submit({"t": t}, t, ex.cmd)
            last_req = t
        ts.append(t + DT_CTRL)
        cmds.append(ex.step(t + DT_CTRL, DT_CTRL))
    return np.array(ts), np.array(cmds), ex


def tracking_err(ts, cmds, t_from=1.0):
    m = ts >= t_from
    return float(np.abs(cmds[m] - ref(ts[m])).max())


def test_latency_model_fixed_and_lognormal():
    assert LatencyModel(400, None).sample() == pytest.approx(0.4)
    lm = LatencyModel(439, 554, rng=np.random.default_rng(0))
    d = np.array([lm.sample() for _ in range(20000)])
    assert np.median(d) == pytest.approx(0.439, rel=0.02)
    assert np.percentile(d, 90) == pytest.approx(0.554, rel=0.03)


def test_link_delivers_after_delay_and_times_out_drops():
    link = SimulatedLink(lambda obs: np.zeros((H, 2)), LatencyModel(300, None), timeout_s=1.0)
    link.submit({}, 0.0, np.zeros(2))
    assert link.poll(0.29) is None and link.busy
    t_obs, actions, q_start, t_arr = link.poll(0.30)
    assert t_obs == 0.0 and t_arr == pytest.approx(0.3) and not link.busy

    lost = SimulatedLink(lambda obs: np.zeros((H, 2)), LatencyModel(300, None, drop_prob=1.0))
    lost.submit({}, 0.0, np.zeros(2))
    assert lost.poll(1.0) is None and lost.busy
    assert lost.poll(1.5) is None and not lost.busy and lost.dropped == 1


@pytest.mark.parametrize("mode", ["naive", "aligned", "blend", "ensemble"])
def test_zero_latency_tracks_reference(mode):
    ts, cmds, _ = run(mode, delay=0.0)
    assert tracking_err(ts, cmds) < 0.02  # only linear-interpolation error between 10 Hz knots


def test_naive_lags_by_the_latency_aligned_does_not():
    delay = 0.4
    ts, naive, _ = run("naive", delay)
    _, aligned, _ = run("aligned", delay)
    # naive replays each chunk from its start, so it trails the reference by ~delay
    assert tracking_err(ts, naive) > 0.15
    assert tracking_err(ts, aligned) < 0.02


def test_blend_removes_switch_jumps_from_disagreeing_chunks():
    """Each new chunk is offset from the previous one (a policy that resamples a
    slightly different trajectory each call). Aligned switching jumps; blending doesn't."""
    calls = {"n": 0}

    def jittery(obs):
        calls["n"] += 1
        return oracle_chunk(obs["t"]) + 0.05 * (-1) ** calls["n"]

    def run_jittery(mode):
        ex = ChunkExecutor(ref(0.0), DT, mode, blend_s=0.2)
        link = SimulatedLink(jittery, LatencyModel(300, None))
        cmds, last = [], -np.inf
        for k in range(400):
            t = k * DT_CTRL
            r = link.poll(t)
            if r is not None:
                ex.on_chunk(*r)
            if not link.busy and t - last >= 0.5 - 1e-9:
                link.submit({"t": t}, t, ex.cmd)
                last = t
            cmds.append(ex.step(t + DT_CTRL, DT_CTRL))
        return np.abs(np.diff(np.array(cmds), axis=0)).max()

    jump_aligned = run_jittery("aligned")
    jump_blend = run_jittery("blend")
    assert jump_aligned > 0.08  # ~2 x 0.05 offset flip
    assert jump_blend < 0.4 * jump_aligned


def test_latency_budget_one_in_flight_starves_pipelining_does_not():
    """d = 0.8 s, H*dt = 1 s: one request in flight leaves ~0.6 s of every cycle with no plan.

    The budget needs period <= H*dt - d - margin = 0.1 s AND enough requests in
    flight to keep that period: ceil(d / period) = 8.
    """
    *_, ex1 = run("blend", 0.8)
    *_, ex2 = run("blend", 0.8, max_in_flight=4, adaptive=True)  # not enough in flight
    *_, ex3 = run("blend", 0.8, max_in_flight=10, adaptive=True)
    assert ex1.stale_time > 1.0
    assert ex2.stale_time > 0.5
    assert ex3.stale_time < 0.05


def test_request_period_fits_budget():
    assert request_period(0.5, 1.0, 0.2, 0.1) == pytest.approx(0.5)  # plenty of slack
    assert request_period(0.5, 1.0, 0.8, 0.1) == pytest.approx(0.1)  # shortened to one step
    assert request_period(0.5, 1.0, 0.6, 0.1) == pytest.approx(0.3)


def test_out_of_order_reply_is_ignored():
    ex = ChunkExecutor(np.zeros(2), DT, "aligned")
    ex.on_chunk(0.5, np.ones((H, 2)), np.zeros(2), 0.9)
    ex.on_chunk(0.2, -np.ones((H, 2)), np.zeros(2), 1.0)  # older observation, landed later
    assert ex.n_chunks == 1 and ex.chunks[-1].t0 == 0.5


def test_stale_hold_when_replies_stop():
    ex = ChunkExecutor(np.zeros(2), DT, "blend")
    ex.on_chunk(0.0, oracle_chunk(0.0), ref(0.0), 0.0)
    for k in range(1, 201):  # 2 s, chunk covers 1 s
        cmd = ex.step(k * DT_CTRL, DT_CTRL)
    np.testing.assert_allclose(cmd, oracle_chunk(0.0)[-1])
    assert ex.stale_time == pytest.approx(1.0, abs=0.02)


def test_rate_limit_caps_command_speed():
    ex = ChunkExecutor(np.zeros(2), DT, "aligned", vmax=1.0)
    ex.on_chunk(0.0, np.ones((H, 2)) * 5.0, np.zeros(2), 0.0)
    cmds = np.array([ex.step(k * DT_CTRL, DT_CTRL) for k in range(1, 101)])
    assert np.abs(np.diff(cmds, axis=0)).max() <= 1.0 * DT_CTRL + 1e-12


def test_smoothness_metrics():
    t = np.arange(0, 2, DT_CTRL)
    smooth = ref(t)
    stepped = smooth.copy()
    stepped[100:] += 0.1
    a, b = smoothness(smooth, smooth, DT_CTRL, joints=slice(0, 2)), smoothness(stepped, stepped, DT_CTRL,
                                                                              joints=slice(0, 2))
    assert b["max_step_rad"] > 0.1 > a["max_step_rad"]
    assert b["rms_jerk"] > 10 * a["rms_jerk"]
