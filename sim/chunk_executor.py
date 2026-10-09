"""Asynchronous execution of action chunks under network latency.

A remote VLA (π₀.₅ on a GPU) returns a chunk of H joint targets at the policy
rate (10 Hz) roughly 0.2–0.6 s after it was asked. On hardware the arm does not
freeze while it waits, so by the time a chunk arrives the first part of it
describes the past. This module is the robot-side layer that turns late,
overlapping chunks into one smooth, high-rate command stream:

    LatencyModel   — samples a round-trip delay (or a drop) in *sim time*
    SimulatedLink  — wraps any policy; answers arrive after the sampled delay
    request_period — latency budget: how often to ask so chunks never run out
    ChunkExecutor  — merges arriving chunks into a command at the control rate

Executor modes (what happens when a chunk computed from an observation at
t_obs arrives at t_arrive > t_obs):

    naive     pretend it was computed now: replay it from its first action.
              Robot re-executes motion it already did (backtracking, lag).
    aligned   index the chunk by real time and switch to it immediately.
              No lag, but the command can jump where old and new chunks disagree.
    blend     aligned, plus a crossfade from the old chunk to the new one over
              `blend_s` seconds. Continuous command.
    ensemble  ACT-style temporal ensembling: every chunk that covers time t
              votes, older predictions weighted exp(-m * rank).

All modes hold the last target when every chunk has run out (stale time is
counted) and can rate-limit the command to `vmax` rad/s per joint.

Time convention: action j of a chunk is the target to reach at
t_obs + (j + 1) * dt; between knots the command is linearly interpolated from
the command at t_obs (`q_start`).

Related: ACT temporal ensembling (Zhao et al. 2023); real-time chunking
(Black et al. 2025). See docs/latency_robust_control.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MODES = ("naive", "aligned", "blend", "ensemble")


# --------------------------------------------------------------------------- latency


@dataclass
class LatencyModel:
    """Round-trip delay in seconds: lognormal through (median, p90), or fixed if p90 is None.

    Default numbers are the measured Mac -> Modal L4 round trip (TASKS.md,
    2026-09-27): median 439 ms, p90 554 ms.
    """

    median_ms: float = 439.0
    p90_ms: float | None = 554.0
    drop_prob: float = 0.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def sample(self) -> float | None:
        """Delay in s, or None if this request is lost."""
        if self.drop_prob and self.rng.random() < self.drop_prob:
            return None
        if self.median_ms <= 0:
            return 0.0
        if self.p90_ms is None or self.p90_ms <= self.median_ms:
            return self.median_ms / 1000
        sigma = np.log(self.p90_ms / self.median_ms) / 1.2815515655446004  # z_0.9
        return float(self.median_ms * np.exp(sigma * self.rng.standard_normal())) / 1000


@dataclass
class _InFlight:
    t_sent: float
    t_arrive: float | None  # None = dropped
    actions: np.ndarray
    q_start: np.ndarray


class SimulatedLink:
    """Requests in flight (up to `max_in_flight`); replies land after a sampled sim-time delay.

    `policy(obs) -> (H, D) actions` is called immediately on submit (the sim is
    paused meanwhile, so wall-clock inference time doesn't matter); only the
    sampled delay decides when the executor sees the answer. A dropped request
    is abandoned after `timeout_s`. With more than one in flight, replies can
    land out of order; the executor ignores any older than the newest it used.
    """

    def __init__(self, policy, latency: LatencyModel, timeout_s: float = 1.5, max_in_flight: int = 1):
        self.policy = policy
        self.latency = latency
        self.timeout_s = timeout_s
        self.max_in_flight = max_in_flight
        self._pending: list[_InFlight] = []
        self.sent = self.dropped = 0
        self.delays: list[float] = []

    @property
    def busy(self) -> bool:
        """True when no further request may be sent."""
        return len(self._pending) >= self.max_in_flight

    @property
    def in_flight(self) -> int:
        return len(self._pending)

    def submit(self, obs: dict, t_now: float, q_start: np.ndarray) -> None:
        assert not self.busy, f"at most {self.max_in_flight} request(s) in flight"
        actions = np.asarray(self.policy(obs), dtype=float)
        delay = self.latency.sample()
        self.sent += 1
        t_arrive = None if delay is None else t_now + delay
        self._pending.append(_InFlight(t_now, t_arrive, actions, np.asarray(q_start, float).copy()))

    def poll(self, t_now: float):
        """Return the newest landed reply as (t_obs, actions, q_start, t_arrive), else None.

        Landed replies older than the newest one are discarded (stale by construction).
        """
        landed, keep = [], []
        for p in self._pending:
            if p.t_arrive is None:
                if t_now - p.t_sent >= self.timeout_s:
                    self.dropped += 1
                else:
                    keep.append(p)
            elif t_now + 1e-9 >= p.t_arrive:
                landed.append(p)
                self.delays.append(p.t_arrive - p.t_sent)
            else:
                keep.append(p)
        self._pending = keep
        if not landed:
            return None
        p = max(landed, key=lambda r: r.t_sent)
        return p.t_sent, p.actions, p.q_start, p.t_arrive

    def delay_estimate(self, q: float = 90) -> float:
        """Percentile of observed delays (s); the model's median before any reply."""
        if self.delays:
            return float(np.percentile(self.delays[-20:], q))
        return self.latency.median_ms / 1000


def request_period(nominal_s: float, horizon_s: float, delay_s: float, dt: float, margin_s: float = 0.1) -> float:
    """Latency budget: a reply must land before the previous chunk runs out.

    With pipelined requests, chunks land every `period` and each covers
    `horizon_s - delay` of future, so the arm never starves if
    period + delay + margin <= horizon. Returns the nominal period, shortened
    (down to one policy step) when the measured delay demands it.

    Keeping that period also needs ceil(delay / period) requests in flight, and
    a server that can answer that often (π₀.₅ on an L4 takes ~0.22 s, so about
    4–5 requests/s). Past that, only a longer horizon helps.
    """
    return float(np.clip(horizon_s - delay_s - margin_s, dt, nominal_s))


# --------------------------------------------------------------------------- chunks


@dataclass
class Chunk:
    t0: float  # time the chunk's timeline starts (observation time, or arrival for naive)
    dt: float
    actions: np.ndarray  # (H, D)
    q_start: np.ndarray  # (D,) command at t0
    t_valid: float  # earliest time this chunk may drive the command (its arrival)

    @property
    def end(self) -> float:
        return self.t0 + self.dt * len(self.actions)

    def sample(self, t: float) -> np.ndarray:
        """Piecewise-linear through (t0, q_start), (t0 + dt, a0), ...; holds the last action after end."""
        s = (t - self.t0) / self.dt
        if s <= 0:
            return self.q_start.copy()
        H = len(self.actions)
        if s >= H:
            return self.actions[-1].copy()
        j = int(np.floor(s))
        a = self.q_start if j == 0 else self.actions[j - 1]
        b = self.actions[j]
        f = s - j
        return (1 - f) * a + f * b


class ChunkExecutor:
    def __init__(self, q0, dt_policy: float, mode: str = "blend", blend_s: float = 0.2,
                 ensemble_m: float = 0.1, vmax: float | np.ndarray | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.dt = dt_policy
        self.blend_s = blend_s
        self.ensemble_m = ensemble_m
        self.vmax = vmax
        self.cmd = np.asarray(q0, float).copy()
        self.chunks: list[Chunk] = []  # newest last
        self._fade_from: Chunk | None = None
        self._fade_t0 = 0.0
        self.stale_time = 0.0
        self.n_chunks = 0
        self._t_obs_latest = -np.inf

    # ---- inputs

    def on_chunk(self, t_obs: float, actions, q_start, t_arrive: float) -> None:
        actions = np.asarray(actions, float)
        if t_obs <= self._t_obs_latest:  # out-of-order reply: we already act on newer information
            return
        self._t_obs_latest = t_obs
        self.n_chunks += 1
        if self.mode == "naive":
            new = Chunk(t_arrive, self.dt, actions, self.cmd.copy(), t_arrive)
        else:
            new = Chunk(t_obs, self.dt, actions, np.asarray(q_start, float), t_arrive)
        if self.mode == "blend":
            # Fade from what we were doing: the previous chunk, or (first chunk) holding still.
            hold = Chunk(t_arrive, self.dt, self.cmd[None].copy(), self.cmd.copy(), t_arrive)
            self._fade_from = self.chunks[-1] if self.chunks else hold
            self._fade_t0 = t_arrive
        if self.mode == "ensemble":
            self.chunks = [c for c in self.chunks if c.end > t_arrive] + [new]
        else:
            self.chunks = [new]

    # ---- output

    def target(self, t: float) -> np.ndarray:
        """Unfiltered target at time t (before rate limiting)."""
        if not self.chunks:
            return self.cmd.copy()
        if self.mode == "ensemble":
            live = [c for c in self.chunks if c.t_valid <= t <= c.end]
            if not live:
                return self.chunks[-1].sample(t)
            w = np.exp(-self.ensemble_m * np.arange(len(live)))  # oldest first, highest weight (ACT)
            return np.tensordot(w / w.sum(), np.stack([c.sample(t) for c in live]), axes=1)
        q = self.chunks[-1].sample(t)
        if self._fade_from is not None:
            a = (t - self._fade_t0) / self.blend_s if self.blend_s > 0 else 1.0
            if a >= 1:
                self._fade_from = None
            else:
                a = max(a, 0.0)
                q = (1 - a) * self._fade_from.sample(t) + a * q
        return q

    def step(self, t: float, dt_ctrl: float) -> np.ndarray:
        """Advance to time t and return the command to send this control tick."""
        if self.chunks and t > max(c.end for c in self.chunks):
            self.stale_time += dt_ctrl
        raw = self.target(t)
        if self.vmax is not None:
            lim = np.broadcast_to(np.asarray(self.vmax, float), raw.shape) * dt_ctrl
            raw = self.cmd + np.clip(raw - self.cmd, -lim, lim)
        self.cmd = raw
        return self.cmd.copy()

    def horizon_left(self, t: float) -> float:
        """Seconds of planned motion left after t (0 when stale)."""
        return max(0.0, max((c.end for c in self.chunks), default=t) - t)


# --------------------------------------------------------------------------- metrics


def smoothness(cmds: np.ndarray, qs: np.ndarray, dt: float, joints=slice(0, 5)) -> dict:
    """Command jumps and measured jerk, arm joints only (gripper excluded by default).

    max_step_rad: largest single-tick change in any commanded joint (a jump detector).
    rms_jerk:     RMS third finite difference of measured joint angles (rad/s^3).
    """
    c = np.asarray(cmds)[:, joints]
    q = np.asarray(qs)[:, joints]
    out = {"max_step_rad": float(np.abs(np.diff(c, axis=0)).max()) if len(c) > 1 else 0.0}
    if len(q) > 3:
        jerk = np.diff(q, n=3, axis=0) / dt**3
        out["rms_jerk"] = float(np.sqrt(np.mean(jerk**2)))
    else:
        out["rms_jerk"] = 0.0
    return out
