"""Ridge phase model: predicts the true slow-wave phase at play time (now + latency).

Port of leaderboard/submissions/ridge_forecast.py (identical features), weights fit on
Sleep-EDF Fpz-Cz at 100 Hz by scripts/train_ridge.py. Pure numpy.
"""
import os
import numpy as np
from .echt import ECHT

DEFAULT = os.path.join(os.path.dirname(__file__), "models", "ridge_sleepedf_fpzcz_100hz_55ms.npz")


class RidgeModel:
    def __init__(self, path: str = DEFAULT):
        z = np.load(path)
        self.mu, self.sd, self.w, self.y0 = z["mu"], z["sd"], z["w"], z["y0"]
        self.fs = float(z["fs"])
        self.latency_samples = int(z["latency_samples"])
        self.n_bp, self.n_raw, self.rise = int(z["n_bp"]), int(z["n_raw"]), float(z["rise"])
        self.echt = ECHT(self.fs, int(z["echt_win"]))
        self.history = max(self.n_bp, self.n_raw, self.echt.n)

    def features(self, raw, bp, depth, j):
        """raw, bp: (k, >= history) windows ending now; depth: (k,) trough uV; j: samples since trough."""
        s = np.abs(depth)[:, None]
        b = bp[:, -self.n_bp:] / s
        r = raw[:, -self.n_raw:]
        r = (r - r.mean(1, keepdims=True)) / s
        ph = self.echt.phase(raw[:, -self.echt.n:])
        return np.column_stack([b, r[:, ::2], np.cos(ph), np.sin(ph),
                                np.broadcast_to(np.asarray(j, float), depth.shape) / 100.0,
                                np.log(s[:, 0])])

    def phase_at_play(self, raw, bp, depth, j):
        Z = (self.features(raw, bp, depth, j) - self.mu) / self.sd
        c = Z @ self.w + self.y0
        return np.arctan2(c[:, 1], c[:, 0])
