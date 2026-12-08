"""Ablation of kalman_oscillator: identical model and constants, but the filter warms up on 10 s
of history at the trough instead of 3 s. Question: is the 3 s warm-up leaving accuracy on the
table (state not converged when the first decision is made)? Tuned parameter: target phase (rad).
No learning; constants copied unchanged from kalman_oscillator.py.
"""
import numpy as np
from interface import Estimator

F_SLOW, F_FAST, A_SLOW, A_FAST = 0.9, 11.0, 0.995, 0.97
Q_SLOW, Q_FAST, R_OBS = 0.02, 0.01, 0.3


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(f, fs, a):
    w = 2 * np.pi * f / fs
    return a * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


class Kalman10(Estimator):
    name = "kalman_10s"
    author = "ablation (10 s warm-up)"
    history_s = 10.0

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def start(self, waves, p, ctx):
        F = np.zeros((4, 4)); F[:2, :2] = rot(F_SLOW, ctx.fs, A_SLOW); F[2:, 2:] = rot(F_FAST, ctx.fs, A_FAST)
        self.F, self.Q = F, np.diag([Q_SLOW, Q_SLOW, Q_FAST, Q_FAST])
        self.H = np.array([1.0, 0, 1.0, 0])
        self.Lrot = np.linalg.matrix_power(rot(F_SLOW, ctx.fs, 1.0), ctx.latency)
        return {"thr": 0.5 * np.abs(waves.depth), "scale": np.abs(waves.depth),
                "flank": np.zeros(waves.k, bool), "x": None, "P": None, "mu": None}

    def _update(self, x, P, y):
        x = x @ self.F.T
        P = self.F[None] @ P @ self.F.T[None] + self.Q[None]
        Ph = P @ self.H
        S = Ph @ self.H + R_OBS
        K = Ph / S[:, None]
        x = x + K * (y - x @ self.H)[:, None]
        P = P - K[:, :, None] * Ph[:, None, :]
        return x, P

    def step(self, obs, state, p):
        k = obs.raw.shape[0]
        if state["x"] is None:
            r = obs.raw
            state["mu"] = r[:, -300:].mean(1)
            y = (r - state["mu"][:, None]) / state["scale"][:, None]
            x = np.zeros((k, 4)); P = np.tile(np.eye(4), (k, 1, 1))
            for t in range(y.shape[1]):
                x, P = self._update(x, P, y[:, t])
        else:
            y = (obs.raw[:, -1] - state["mu"]) / state["scale"]
            x, P = self._update(state["x"], state["P"], y)
        state["x"], state["P"] = x, P
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(k, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            z = x[i, :2] @ self.Lrot.T
            d = wrap(np.arctan2(z[:, 1], z[:, 0]) - p)
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = Kalman10()
