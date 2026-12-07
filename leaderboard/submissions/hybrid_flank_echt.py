"""Reference: v0.1 default, rising flank + ecHT (src/score.py "hyb_cross_100", slowphase).
The rising flank decides WHICH waves; from the flank on, click as soon as the endpoint-corrected
Hilbert phase of the last 1.0 s of raw EEG enters [target, target + 90 deg).
Tuned parameter: target phase (rad)."""
import numpy as np
from interface import Estimator
from slowphase import ECHT


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Hybrid(Estimator):
    name = "hybrid_flank_echt"
    author = "reference (v0.1)"
    history_s = 1.0

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def start(self, waves, p, ctx):
        self.echt = ECHT(ctx.fs, int(round(self.history_s * ctx.fs)))
        return {"thr": 0.5 * np.abs(waves.depth), "flank": np.zeros(waves.k, bool)}

    def step(self, obs, state, p):
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(obs.active.size, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            d = wrap(self.echt.phase(obs.raw[i]) - p)
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = Hybrid()
