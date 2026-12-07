"""Reference: ecHT alone, 1.0 s window (src/score.py "echt100"). Click when the phase enters
[target, target + 90 deg), not before 3 samples after the trough. Tuned: target phase (rad)."""
import numpy as np
from interface import Estimator
from slowphase import ECHT


class EchtOnly(Estimator):
    name = "echt_1s"
    author = "reference (v0)"
    history_s = 1.0

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def start(self, waves, p, ctx):
        self.echt = ECHT(ctx.fs, int(round(self.history_s * ctx.fs)))
        return {}

    def step(self, obs, state, p):
        out = np.full(obs.active.size, -1)
        if obs.j < 3:
            return out
        i = np.nonzero(obs.active)[0]
        d = (self.echt.phase(obs.raw[i]) - p + np.pi) % (2 * np.pi) - np.pi
        out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = EchtOnly()
