"""External, learned variant: McIntosh & Sajda 2020 (J Neural Eng 17:034002), py_eegepe arch
'net_sgd_000' / 'reg_sta_000' (github.com/jrmxn/py_eegepe, MIT licence, Copyright (c) 2018
James McIntosh; full licence text in ext_eegepe_mcintosh.py). Ported from met_reg.py /
met_net_arch.py / met_shared.py: a single linear layer (no intercept, no hidden units) maps the
last N_IN samples of the first-differenced, std-normalised EEG ('diff' pre-processing) to
(cos, sin) of the offline ground-truth phase, fitted by ordinary least squares (as
sklearn LinearRegression(fit_intercept=False) in met_reg.train). The repo's hardware-delay
option (ix_shift_input < 0: predict phase L samples after the last input) is used with L =
latency, so the output is the phase when the sound plays. The repo's GRU / gated-MLP networks
(TensorFlow) are not ported.
Slow-wave adaptation: N_IN = 250 samples kept (0.5 s at the repo's 500 Hz = 5 alpha cycles ->
2.5 s at 100 Hz = ~3 slow-wave cycles). The repo normalises by the std of the whole recording;
here by the std of the differenced signal over the 3 s history window (causal). Training rows
(fit, training subjects only): every 2nd step j = 0..149 after each armed trough, no flank
condition (the repo trains on every sample of the epochs). Normal equations accumulated in
float64 per night.
Decision: same skeleton as the hybrid (rising flank picks the waves; click when the predicted
play-time phase enters [target, target + 90 deg)). Tuned parameter: target phase (rad).
Constants fixed before scoring.
"""
import numpy as np
from interface import Estimator

N_IN = 250
STRIDE = 2


def design(raw):
    """(k, n>=N_IN+1) raw -> (k, N_IN) diff-preprocessed, normalised inputs."""
    d = np.diff(raw, axis=1)
    s = d.std(1, keepdims=True) + 1e-9
    return d[:, -N_IN:] / s


class EegepeLinear(Estimator):
    name = "ext_eegepe_mcintosh_v2"
    author = "external: McIntosh & Sajda 2020 (net_sgd_000 linear), ported"
    history_s = 3.0
    trainable = True

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def fit(self, train, ctx):
        L, H = ctx.latency, ctx.horizon
        n = int(round(self.history_s * ctx.fs))
        A = np.zeros((N_IN, N_IN)); B = np.zeros((N_IN, 2))
        for t in train:
            for j in range(0, H, STRIDE):
                c = t.nh - 1 + j
                X = design(t.raw[:, c - n + 1:c + 1])
                ph = t.truth[:, j + L]
                Y = np.column_stack([np.cos(ph), np.sin(ph)])
                A += X.T @ X; B += X.T @ Y
        self.w = np.linalg.lstsq(A, B, rcond=None)[0]

    def start(self, waves, p, ctx):
        return {"thr": 0.5 * np.abs(waves.depth), "flank": np.zeros(waves.k, bool)}

    def step(self, obs, state, p):
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(obs.active.size, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            c = design(obs.raw[i]) @ self.w
            d = (np.arctan2(c[:, 1], c[:, 0]) - p + np.pi) % (2 * np.pi) - np.pi
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = EegepeLinear()
