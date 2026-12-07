"""Grey-box (physics + ML), as in hybrid modelling in process control: the kalman_oscillator
state is used as features for the ridge_forecast regressor, so the ridge learns the Kalman
tracker's systematic errors (e.g. phase lag on fast or skewed waves) instead of learning phase
from scratch.

Per sample from the rising flank: features = ridge_forecast's features (last 0.6 s causal band
pass, last 1.0 s raw every 2nd sample, ecHT phase, time since trough, log depth) + the Kalman
tracker's play-time slow phase (cos, sin), slow amplitude, fast (sigma) state, and slow-state
variance. Target = ground-truth phase at play time (cos, sin). Closed-form ridge, refit per
split on training subjects only. Click when the predicted phase enters [target, target+90).
Tuned parameter: target phase (rad). Constants (copied from the two parents) fixed before scoring.
"""
import numpy as np
from interface import Estimator
from slowphase import ECHT

F_SLOW, F_FAST, A_SLOW, A_FAST = 0.9, 11.0, 0.995, 0.97
Q_SLOW, Q_FAST, R_OBS = 0.02, 0.01, 0.3
N_BP, N_RAW, ALPHA, RISE, SPAN, STRIDE, N_KF = 60, 100, 30.0, 0.5, 80, 2, 300


def rot(f, fs, a):
    w = 2 * np.pi * f / fs
    return a * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


class KF:
    def __init__(self, fs, L):
        F = np.zeros((4, 4)); F[:2, :2] = rot(F_SLOW, fs, A_SLOW); F[2:, 2:] = rot(F_FAST, fs, A_FAST)
        self.F, self.Q = F, np.diag([Q_SLOW, Q_SLOW, Q_FAST, Q_FAST])
        self.H = np.array([1.0, 0, 1.0, 0])
        self.Lrot = np.linalg.matrix_power(rot(F_SLOW, fs, 1.0), L)

    def update(self, x, P, y):
        x = x @ self.F.T
        P = self.F[None] @ P @ self.F.T[None] + self.Q[None]
        Ph = P @ self.H
        K = Ph / (Ph @ self.H + R_OBS)[:, None]
        x = x + K * (y - x @ self.H)[:, None]
        P = P - K[:, :, None] * Ph[:, None, :]
        return x, P

    def warm(self, y):
        k = y.shape[0]
        x = np.zeros((k, 4)); P = np.tile(np.eye(4), (k, 1, 1))
        for t in range(y.shape[1]):
            x, P = self.update(x, P, y[:, t])
        return x, P

    def feats(self, x, P):
        z = x[:, :2] @ self.Lrot.T
        a = np.linalg.norm(z, axis=1) + 1e-9
        return np.column_stack([z[:, 0] / a, z[:, 1] / a, a, x[:, 2], x[:, 3], P[:, 0, 0]])


def base_features(raw, bp, depth, j, echt):
    s = np.abs(depth)[:, None]
    b = bp[:, -N_BP:] / s
    r = raw[:, -N_RAW:]
    r = (r - r.mean(1, keepdims=True)) / s
    ph = echt.phase(raw[:, -echt.n:])
    return np.column_stack([b, r[:, ::2], np.cos(ph), np.sin(ph),
                            np.broadcast_to(np.asarray(j, float), depth.shape) / 100.0,
                            np.log(s[:, 0])])


class KalmanRidge(Estimator):
    name = "kalman_ridge"
    author = "interdisciplinary (grey-box: Kalman + ridge)"
    history_s = 3.0
    trainable = True

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def fit(self, train, ctx):
        self.echt = ECHT(ctx.fs, 100)
        kf = KF(ctx.fs, ctx.latency)
        n = 100
        L, H = ctx.latency, ctx.horizon
        X, Y = [], []
        for t in train:
            nh = t.nh
            sc = np.abs(t.depth)
            hist = t.raw[:, nh - N_KF: nh]
            mu = hist.mean(1)
            x, P = kf.warm((hist - mu[:, None]) / sc[:, None])
            kfe = [kf.feats(x, P)]
            for j in range(1, H):
                x, P = kf.update(x, P, (t.raw[:, nh - 1 + j] - mu) / sc)
                kfe.append(kf.feats(x, P))
            kfe = np.stack(kfe, 1)                      # (k,H,6)
            seg = t.bp[:, nh - 1: nh - 1 + H]
            ok = seg >= RISE * sc[:, None]
            f = np.where(ok.any(1), ok.argmax(1), -1)
            for off in range(0, SPAN, STRIDE):
                i = np.nonzero((f >= 0) & (f + off < H))[0]
                j = f[i] + off
                cols = (nh - 1 + j)[:, None] + np.arange(-n + 1, 1)[None, :]
                X.append(np.column_stack([
                    base_features(t.raw[i[:, None], cols], t.bp[i[:, None], cols], t.depth[i], j, self.echt),
                    kfe[i, j]]))
                ph = t.truth[i, j + L]
                Y.append(np.column_stack([np.cos(ph), np.sin(ph)]))
        X, Y = np.vstack(X), np.vstack(Y)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.y0 = Y.mean(0)
        self.w = np.linalg.solve(Z.T @ Z + ALPHA * np.eye(Z.shape[1]), Z.T @ (Y - self.y0))

    def start(self, waves, p, ctx):
        self.kf = KF(ctx.fs, ctx.latency)
        return {"thr": RISE * np.abs(waves.depth), "scale": np.abs(waves.depth), "depth": waves.depth,
                "flank": np.zeros(waves.k, bool), "x": None, "P": None, "mu": None}

    def step(self, obs, state, p):
        if state["x"] is None:
            r = obs.raw
            state["mu"] = r.mean(1)
            x, P = self.kf.warm((r - state["mu"][:, None]) / state["scale"][:, None])
        else:
            x, P = self.kf.update(state["x"], state["P"], (obs.raw[:, -1] - state["mu"]) / state["scale"])
        state["x"], state["P"] = x, P
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(obs.active.size, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            X = np.column_stack([base_features(obs.raw[i, -100:], obs.bp[i, -100:], state["depth"][i],
                                               obs.j, self.echt), self.kf.feats(x[i], P[i])])
            c = ((X - self.mu) / self.sd) @ self.w + self.y0
            d = (np.arctan2(c[:, 1], c[:, 0]) - p + np.pi) % (2 * np.pi) - np.pi
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = KalmanRidge()
