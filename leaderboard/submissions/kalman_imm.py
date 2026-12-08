"""Borrowed from radar tracking of manoeuvring targets: an Interacting Multiple Model (IMM)
filter (Blom & Bar-Shalom 1988). Slow waves vary in period from wave to wave (0.5-2 Hz), so a
single Kalman oscillator tuned to 0.9 Hz is wrong for fast or slow waves. Here a bank of five
kalman_oscillator models (slow centre frequency 0.6, 0.75, 0.9, 1.1, 1.35 Hz; the same 11 Hz
fast oscillator and noise constants) run in parallel; every sample the models are mixed with a
Markov switching prior (stay 0.95) and re-weighted by their innovation likelihood. The play-time
phase is the probability-weighted average of each model's slow state rotated forward by the
latency at that model's own frequency. Same flank skeleton as kalman_oscillator.
Tuned parameter: target phase (rad). No learning; constants fixed before scoring.
"""
import numpy as np
from interface import Estimator

F_BANK = np.array([0.6, 0.75, 0.9, 1.1, 1.35])
F_FAST, A_SLOW, A_FAST = 11.0, 0.995, 0.97
Q_SLOW, Q_FAST, R_OBS = 0.02, 0.01, 0.3
STAY = 0.95


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(f, fs, a):
    w = 2 * np.pi * f / fs
    return a * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


class KalmanIMM(Estimator):
    name = "kalman_imm"
    author = "interdisciplinary (radar IMM tracking)"
    history_s = 3.0

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def start(self, waves, p, ctx):
        M = F_BANK.size
        F = np.zeros((M, 4, 4))
        for m, f in enumerate(F_BANK):
            F[m, :2, :2] = rot(f, ctx.fs, A_SLOW); F[m, 2:, 2:] = rot(F_FAST, ctx.fs, A_FAST)
        self.F = F
        self.Q = np.diag([Q_SLOW, Q_SLOW, Q_FAST, Q_FAST])
        self.H = np.array([1.0, 0, 1.0, 0])
        self.Lrot = np.stack([np.linalg.matrix_power(rot(f, ctx.fs, 1.0), ctx.latency) for f in F_BANK])
        self.T = np.full((M, M), (1 - STAY) / (M - 1)); np.fill_diagonal(self.T, STAY)
        return {"thr": 0.5 * np.abs(waves.depth), "scale": np.abs(waves.depth),
                "flank": np.zeros(waves.k, bool), "x": None, "P": None, "w": None, "mu": None}

    def _update(self, x, P, w, y):
        # x (k,M,4), P (k,M,4,4), w (k,M)
        cbar = w @ self.T                                   # (k,M) predicted model prob
        mix = (w[:, :, None] * self.T[None]) / (cbar[:, None, :] + 1e-300)   # (k,i,j)
        x0 = np.einsum('kij,kia->kja', mix, x)
        dx = x[:, :, None, :] - x0[:, None, :, :]           # (k,i,j,4)
        P0 = np.einsum('kij,kiab->kjab', mix, P) + np.einsum('kij,kija,kijb->kjab', mix, dx, dx)
        x = np.einsum('mab,kmb->kma', self.F, x0)
        P = np.einsum('mab,kmbc,mdc->kmad', self.F, P0, self.F) + self.Q
        Ph = P @ self.H                                     # (k,M,4)
        S = Ph @ self.H + R_OBS                             # (k,M)
        v = y[:, None] - x @ self.H                         # (k,M)
        K = Ph / S[..., None]
        x = x + K * v[..., None]
        P = P - K[..., :, None] * Ph[..., None, :]
        ll = -0.5 * (np.log(S) + v ** 2 / S)
        ll -= ll.max(1, keepdims=True)
        w = cbar * np.exp(ll)
        w /= w.sum(1, keepdims=True)
        return x, P, w

    def step(self, obs, state, p):
        k = obs.raw.shape[0]
        M = F_BANK.size
        if state["x"] is None:
            r = obs.raw
            state["mu"] = r.mean(1)
            y = (r - state["mu"][:, None]) / state["scale"][:, None]
            x = np.zeros((k, M, 4)); P = np.tile(np.eye(4), (k, M, 1, 1)); w = np.full((k, M), 1.0 / M)
            for t in range(y.shape[1]):
                x, P, w = self._update(x, P, w, y[:, t])
        else:
            y = (obs.raw[:, -1] - state["mu"]) / state["scale"]
            x, P, w = self._update(state["x"], state["P"], state["w"], y)
        state["x"], state["P"], state["w"] = x, P, w
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(k, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            z = np.einsum('mab,kmb->kma', self.Lrot, x[i, :, :2])      # (n,M,2)
            u = z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-12)
            c = (w[i, :, None] * u).sum(1)
            d = wrap(np.arctan2(c[:, 1], c[:, 0]) - p)
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = KalmanIMM()
