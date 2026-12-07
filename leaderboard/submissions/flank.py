"""Reference: rising-flank trigger (src/score.py method "flank").
Click when the causal 0.5-2 Hz signal climbs back to 0.5 x |trough depth|, play after a delay.
Tuned parameter: the delay in seconds (>= latency)."""
import numpy as np
from interface import Estimator


class Flank(Estimator):
    name = "flank"
    author = "reference (v0)"
    history_s = 0.01                       # needs only the current band-passed sample

    def param_grid(self, ctx):
        return np.arange(ctx.latency / ctx.fs, 0.5, 0.01)

    def start(self, waves, p, ctx):
        return {"thr": 0.5 * np.abs(waves.depth), "delay": int(round(p * ctx.fs))}

    def step(self, obs, state, p):
        up = obs.bp[:, -1] >= state["thr"]
        return np.where(up, state["delay"], -1)


ESTIMATOR = Flank()
