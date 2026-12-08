"""Variant of ext_causal_phase_chen with the author's own trigger rule
(causal_cecHT/pseudo_trigger.py, reimplemented, not copied): fire on the first sample after the
trough at which the estimated phase makes a forward step (wrapped delta > 0) that crosses the
target, i.e. 0 <= wrap(target - prev) < delta. No amplitude/flank gate, no latency compensation
(the author sets all compensation terms to zero); refractory is moot (one click per armed wave).
Same estimator (8 s, f0 0.8 Hz calibrated, Butterworth-2 0.5-1.25 Hz, n_fft = N, at 100 Hz).
Tuned parameter: target phase (rad). Licence/provenance: see ext_causal_phase_chen.py.
"""
import numpy as np
from interface import Estimator
from submissions.ext_causal_phase_chen import CausalPhaseChen, wrap


class CausalPhaseChenCrossing(CausalPhaseChen):
    name = "ext_causal_phase_chen_crossing"

    def start(self, waves, p, ctx):
        self._setup(ctx)
        return {"prev": None}

    def step(self, obs, state, p):
        z = obs.raw @ self.k2
        ph = np.arctan2(z[:, 1], z[:, 0])
        out = np.full(ph.size, -1)
        if state["prev"] is not None:
            delta = wrap(ph - state["prev"])
            dt = wrap(p - state["prev"])
            out[(delta > 0) & (dt >= 0) & (dt < delta)] = 0
        state["prev"] = ph
        return out


ESTIMATOR = CausalPhaseChenCrossing()
