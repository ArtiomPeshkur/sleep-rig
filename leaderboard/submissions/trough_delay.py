"""Reference: click a fixed delay after the armed trough (src/score.py "fixed"). Simplest
possible submission; a good template. Tuned parameter: delay in seconds."""
import numpy as np
from interface import Estimator


class TroughDelay(Estimator):
    name = "trough_delay"
    author = "reference (v0)"
    history_s = 0.01

    def param_grid(self, ctx):
        return np.arange(max(ctx.latency / ctx.fs, 0.1), 1.0, 0.01)

    def step(self, obs, state, p):
        # decide at the trough (j = 0), schedule the sound p seconds later
        return np.full(obs.active.size, int(round(p * obs.ctx.fs)) if obs.j == 0 else -1)


ESTIMATOR = TroughDelay()
