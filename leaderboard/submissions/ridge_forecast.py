"""ML baseline: ridge-regression phase forecaster, trained per split on training subjects only.

Same decision skeleton as the hybrid reference, with the ecHT phase replaced by a learned one:
the rising flank (causal 0.5-2 Hz signal back up to 0.5 x |trough depth|) decides WHICH waves;
from the flank on, at every sample a ridge model predicts the ground-truth phase at the moment
the sound would PLAY (now + latency), as (cos, sin). Click as soon as the predicted phase enters
[target, target + 90 deg). Tuned parameter: target phase (rad).

Features at each step (all causal): last 0.6 s of the causal band-passed signal and last 1.0 s
of raw EEG (every 2nd sample, demeaned), both divided by |trough depth|; ecHT phase (cos, sin)
of the last 1.0 s; time since the trough; log|depth|. Training rows: every 2nd sample from the
flank up to 0.8 s after it, on training-subject nights, labelled with the offline ground truth.
Pure numpy closed-form ridge (no sklearn/torch); features standardised on the training rows.

(A first version regressed time-to-peak at the flank sample; it scored 53.5% at 55 ms because
time-to-next-peak is bimodal when the flank comes late. Phase targets avoid that wrap.)
"""
import numpy as np
from interface import Estimator
from slowphase import ECHT

N_BP, N_RAW, ALPHA, RISE, SPAN, STRIDE = 60, 100, 30.0, 0.5, 80, 2


def features(raw, bp, depth, j, echt):
    s = np.abs(depth)[:, None]
    b = bp[:, -N_BP:] / s
    r = raw[:, -N_RAW:]
    r = (r - r.mean(1, keepdims=True)) / s
    ph = echt.phase(raw[:, -echt.n:])
    return np.column_stack([b, r[:, ::2], np.cos(ph), np.sin(ph),
                            np.broadcast_to(np.asarray(j, float), depth.shape) / 100.0,
                            np.log(s[:, 0])])


class RidgePhase(Estimator):
    name = "ridge_forecast"
    author = "ML baseline"
    history_s = 1.0
    trainable = True

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def fit(self, train, ctx):
        self.echt = ECHT(ctx.fs, 100)
        n = int(round(self.history_s * ctx.fs))
        L, H = ctx.latency, ctx.horizon
        X, Y = [], []
        for t in train:
            nh = t.nh
            seg = t.bp[:, nh - 1: nh - 1 + H]
            ok = seg >= RISE * np.abs(t.depth)[:, None]
            f = np.where(ok.any(1), ok.argmax(1), -1)
            for off in range(0, SPAN, STRIDE):
                i = np.nonzero((f >= 0) & (f + off < H))[0]
                j = f[i] + off
                cols = (nh - 1 + j)[:, None] + np.arange(-n + 1, 1)[None, :]
                X.append(features(t.raw[i[:, None], cols], t.bp[i[:, None], cols], t.depth[i], j,
                                  self.echt))
                ph = t.truth[i, j + L]
                Y.append(np.column_stack([np.cos(ph), np.sin(ph)]))
        X, Y = np.vstack(X), np.vstack(Y)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.y0 = Y.mean(0)
        self.w = np.linalg.solve(Z.T @ Z + ALPHA * np.eye(Z.shape[1]), Z.T @ (Y - self.y0))

    def predict_phase(self, raw, bp, depth, j):
        Z = (features(raw, bp, depth, j, self.echt) - self.mu) / self.sd
        c = Z @ self.w + self.y0
        return np.arctan2(c[:, 1], c[:, 0])

    def start(self, waves, p, ctx):
        return {"thr": RISE * np.abs(waves.depth), "depth": waves.depth,
                "flank": np.zeros(waves.k, bool)}

    def step(self, obs, state, p):
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(obs.active.size, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            ph = self.predict_phase(obs.raw[i], obs.bp[i], state["depth"][i], obs.j)
            d = (ph - p + np.pi) % (2 * np.pi) - np.pi
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0      # predicted phase is AT PLAY time
        return out


ESTIMATOR = RidgePhase()
