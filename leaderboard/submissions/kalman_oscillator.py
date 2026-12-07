"""Borrowed from GPS receivers / control: track the slow wave as a noisy rotating oscillator with a
Kalman filter (state-space phase estimation; Matsuda & Komaki 2017, Wodeyar et al. 2021 SSPE),
then rotate the state forward by the latency to predict the phase when the sound PLAYS.

Model on raw EEG (demeaned, scaled by trough depth), two oscillators: a slow one (F_SLOW Hz) and
a sigma/alpha one (F_FAST Hz) that soaks up spindles; observation = sum of their real parts +
white noise. Each oscillator: x_t = a R(2 pi f / fs) x_{t-1} + w, w ~ N(0, q I).
The filter runs over the 3 s of history at the trough, then one sample per step.
Same skeleton as the hybrid: the rising flank decides WHICH waves; click when the predicted
play-time phase enters [target, target + 90 deg). Tuned parameter: target phase (rad).
No learning; constants fixed once, before scoring.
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


class KalmanOsc(Estimator):
    name = "kalman_oscillator"
    author = "interdisciplinary (GPS phase tracking)"
    history_s = 3.0

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def _setup(self, fs):
        F = np.zeros((4, 4))
        F[:2, :2] = rot(F_SLOW, fs, A_SLOW)
        F[2:, 2:] = rot(F_FAST, fs, A_FAST)
        self.F = F
        self.Q = np.diag([Q_SLOW, Q_SLOW, Q_FAST, Q_FAST])
        self.H = np.array([1.0, 0, 1.0, 0])
        self.fs = fs

    def _update(self, x, P, y):
        # x (k,4), P (k,4,4), y (k,)
        x = x @ self.F.T
        P = self.F[None] @ P @ self.F.T[None] + self.Q[None]
        Ph = P @ self.H                      # (k,4)
        S = Ph @ self.H + R_OBS              # (k,)
        K = Ph / S[:, None]
        x = x + K * (y - x @ self.H)[:, None]
        P = P - K[:, :, None] * Ph[:, None, :]
        return x, P

    def start(self, waves, p, ctx):
        self._setup(ctx.fs)
        k = waves.k
        self.Lrot = np.linalg.matrix_power(rot(F_SLOW, ctx.fs, 1.0), ctx.latency)
        return {"thr": 0.5 * np.abs(waves.depth), "scale": np.abs(waves.depth),
                "flank": np.zeros(k, bool), "x": None, "P": None, "mu": None}

    def step(self, obs, state, p):
        k = obs.raw.shape[0]
        if state["x"] is None:               # j == 0: run over the whole history window
            r = obs.raw
            state["mu"] = r.mean(1)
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
            z = x[i, :2] @ self.Lrot.T       # slow oscillator rotated to play time
            ph = np.arctan2(z[:, 1], z[:, 0])
            d = wrap(ph - p)
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = KalmanOsc()
