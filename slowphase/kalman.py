"""Kalman oscillator phase tracker (GPS-carrier-style; Matsuda & Komaki 2017, Wodeyar et al.
2021 SSPE). Port of leaderboard/submissions/kalman_oscillator.py with identical constants.

Raw EEG (demeaned over the 3 s before the trough, scaled by trough depth) = real part of a slow
(0.9 Hz) + a fast (11 Hz, soaks up spindles/alpha) damped rotating oscillator + white noise.
The slow oscillator's state is rotated forward by the latency to give the phase at play time.
No learned weights. 77.7% within +-45 deg at 55 ms, all 153 Sleep-EDF nights, held-out people.
"""
import numpy as np

F_SLOW, F_FAST, A_SLOW, A_FAST = 0.9, 11.0, 0.995, 0.97
Q_SLOW, Q_FAST, R_OBS = 0.02, 0.01, 0.3
HISTORY_S = 3.0


def _rot(f, fs, a):
    w = 2 * np.pi * f / fs
    return a * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


class KalmanOscillator:
    def __init__(self, fs: float, latency_samples: int):
        F = np.zeros((4, 4))
        F[:2, :2] = _rot(F_SLOW, fs, A_SLOW)
        F[2:, 2:] = _rot(F_FAST, fs, A_FAST)
        self.F, self.Q = F, np.diag([Q_SLOW, Q_SLOW, Q_FAST, Q_FAST])
        self.H = np.array([1.0, 0, 1.0, 0])
        self.Lrot = np.linalg.matrix_power(_rot(F_SLOW, fs, 1.0), latency_samples)
        self.history = int(round(HISTORY_S * fs))

    def _update(self, x, P, y):
        x = x @ self.F.T
        P = self.F[None] @ P @ self.F.T[None] + self.Q[None]
        Ph = P @ self.H
        S = Ph @ self.H + R_OBS
        K = Ph / S[:, None]
        x = x + K * (y - x @ self.H)[:, None]
        P = P - K[:, :, None] * Ph[:, None, :]
        return x, P

    def start(self, history_raw: np.ndarray, depth: float) -> dict:
        """history_raw: the last HISTORY_S of raw EEG ending at the trough sample."""
        r = np.asarray(history_raw, float)[None, :]
        mu, scale = r.mean(1), np.abs(np.array([depth]))
        y = (r - mu[:, None]) / scale[:, None]
        x, P = np.zeros((1, 4)), np.eye(4)[None]
        for t in range(y.shape[1]):
            x, P = self._update(x, P, y[:, t])
        return {"x": x, "P": P, "mu": mu, "scale": scale}

    def update(self, st: dict, raw_sample: float) -> None:
        y = (np.array([raw_sample]) - st["mu"]) / st["scale"]
        st["x"], st["P"] = self._update(st["x"], st["P"], y)

    def phase_at_play(self, st: dict) -> float:
        z = st["x"][0, :2] @ self.Lrot.T
        return float(np.arctan2(z[1], z[0]))
