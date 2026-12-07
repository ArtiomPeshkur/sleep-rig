"""Waveform-shape model: slow waves are not sine waves (steep down-state, slower rise), so the
kalman_oscillator state model adds a third rotating oscillator at the 2nd harmonic (2 x 0.9 Hz)
next to the 0.9 Hz and 11 Hz ones (harmonic state-space models are used for asymmetric rhythms
in Matsuda & Komaki 2017 and for engine/rotor signals in vibration analysis). The play-time
phase is the angle of the summed complex state (fundamental + harmonic), each rotated forward by
the latency at its own frequency, because the ground truth (0.5-2 Hz Hilbert phase) contains the
harmonic too. Same flank skeleton. Tuned parameter: target phase (rad). Harmonic noise and
damping chosen once (Q 0.01, a 0.99) before scoring; other constants copied unchanged.
"""
import numpy as np
from interface import Estimator

F_SLOW, F_FAST, A_SLOW, A_FAST = 0.9, 11.0, 0.995, 0.97
Q_SLOW, Q_FAST, R_OBS = 0.02, 0.01, 0.3
A_HARM, Q_HARM = 0.99, 0.01


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(f, fs, a):
    w = 2 * np.pi * f / fs
    return a * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


class KalmanHarmonic(Estimator):
    name = "kalman_harmonic"
    author = "interdisciplinary (harmonic state-space)"
    history_s = 3.0

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def start(self, waves, p, ctx):
        fs = ctx.fs
        F = np.zeros((6, 6))
        F[:2, :2] = rot(F_SLOW, fs, A_SLOW); F[2:4, 2:4] = rot(2 * F_SLOW, fs, A_HARM)
        F[4:, 4:] = rot(F_FAST, fs, A_FAST)
        self.F, self.Q = F, np.diag([Q_SLOW, Q_SLOW, Q_HARM, Q_HARM, Q_FAST, Q_FAST])
        self.H = np.array([1.0, 0, 1.0, 0, 1.0, 0])
        self.L1 = np.linalg.matrix_power(rot(F_SLOW, fs, 1.0), ctx.latency)
        self.L2 = np.linalg.matrix_power(rot(2 * F_SLOW, fs, 1.0), ctx.latency)
        return {"thr": 0.5 * np.abs(waves.depth), "scale": np.abs(waves.depth),
                "flank": np.zeros(waves.k, bool), "x": None, "P": None, "mu": None}

    def _update(self, x, P, y):
        x = x @ self.F.T
        P = self.F[None] @ P @ self.F.T[None] + self.Q[None]
        Ph = P @ self.H
        K = Ph / (Ph @ self.H + R_OBS)[:, None]
        x = x + K * (y - x @ self.H)[:, None]
        P = P - K[:, :, None] * Ph[:, None, :]
        return x, P

    def step(self, obs, state, p):
        k = obs.raw.shape[0]
        if state["x"] is None:
            r = obs.raw
            state["mu"] = r.mean(1)
            y = (r - state["mu"][:, None]) / state["scale"][:, None]
            x = np.zeros((k, 6)); P = np.tile(np.eye(6), (k, 1, 1))
            for t in range(y.shape[1]):
                x, P = self._update(x, P, y[:, t])
        else:
            x, P = self._update(state["x"], state["P"], (obs.raw[:, -1] - state["mu"]) / state["scale"])
        state["x"], state["P"] = x, P
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(k, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            z = x[i, :2] @ self.L1.T + x[i, 2:4] @ self.L2.T
            d = wrap(np.arctan2(z[:, 1], z[:, 0]) - p)
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = KalmanHarmonic()
