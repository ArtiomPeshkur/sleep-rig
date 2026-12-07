"""Per-moment adaptation: kalman_oscillator with its slow-oscillator frequency set per wave from
that sleeper's own recent EEG, instead of a fixed 0.9 Hz for everyone. At the trough, the 10 s of
history is Hann-windowed and the 0.5-2 Hz spectral peak (zero-padded FFT, 0.05 Hz bins, clipped
to 0.6-1.4 Hz) becomes the slow frequency for this wave's filter and its latency rotation. The
filter then warms up on the last 3 s, exactly like kalman_oscillator, so the only change is the
frequency. (Analogous to a GPS receiver's frequency-lock loop feeding the phase tracker.)
Tuned parameter: target phase (rad). No learning; constants fixed before scoring.
"""
import numpy as np
from interface import Estimator

F_FAST, A_SLOW, A_FAST = 11.0, 0.995, 0.97
Q_SLOW, Q_FAST, R_OBS = 0.02, 0.01, 0.3
F_LO, F_HI, NFFT, N_KF = 0.6, 1.4, 2000, 300


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_k(f, fs, a):
    w = 2 * np.pi * f / fs
    c, s = np.cos(w), np.sin(w)
    return a * np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)   # (k,2,2)


class KalmanLocalFreq(Estimator):
    name = "kalman_local_freq"
    author = "interdisciplinary (FLL-aided Kalman)"
    history_s = 10.0

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def start(self, waves, p, ctx):
        self.fs = ctx.fs
        self.L = ctx.latency
        self.Q = np.diag([Q_SLOW, Q_SLOW, Q_FAST, Q_FAST])
        self.H = np.array([1.0, 0, 1.0, 0])
        return {"thr": 0.5 * np.abs(waves.depth), "scale": np.abs(waves.depth),
                "flank": np.zeros(waves.k, bool), "x": None, "P": None, "mu": None}

    def _update(self, F, x, P, y):
        x = np.einsum('kab,kb->ka', F, x)
        P = F @ P @ np.swapaxes(F, 1, 2) + self.Q[None]
        Ph = P @ self.H
        K = Ph / (Ph @ self.H + R_OBS)[:, None]
        x = x + K * (y - x @ self.H)[:, None]
        P = P - K[:, :, None] * Ph[:, None, :]
        return x, P

    def step(self, obs, state, p):
        k = obs.raw.shape[0]
        if state["x"] is None:
            r = obs.raw - obs.raw.mean(1, keepdims=True)
            spec = np.abs(np.fft.rfft(r * np.hanning(r.shape[1])[None], NFFT, axis=1))
            fr = np.fft.rfftfreq(NFFT, 1 / self.fs)
            band = (fr >= 0.5) & (fr <= 2.0)
            f = np.clip(fr[band][spec[:, band].argmax(1)], F_LO, F_HI)
            state["f"] = f
            F = np.zeros((k, 4, 4))
            F[:, :2, :2] = rot_k(f, self.fs, A_SLOW)
            F[:, 2:, 2:] = rot_k(np.full(k, F_FAST), self.fs, A_FAST)
            state["F"] = F
            R1 = rot_k(f * self.L, self.fs, 1.0)           # rotation by L samples at f
            state["Lrot"] = R1
            h = obs.raw[:, -N_KF:]
            state["mu"] = h.mean(1)
            y = (h - state["mu"][:, None]) / state["scale"][:, None]
            x = np.zeros((k, 4)); P = np.tile(np.eye(4), (k, 1, 1))
            for t in range(y.shape[1]):
                x, P = self._update(F, x, P, y[:, t])
        else:
            y = (obs.raw[:, -1] - state["mu"]) / state["scale"]
            x, P = self._update(state["F"], state["x"], state["P"], y)
        state["x"], state["P"] = x, P
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(k, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            z = np.einsum('kab,kb->ka', state["Lrot"][i], x[i, :2])
            d = wrap(np.arctan2(z[:, 1], z[:, 0]) - p)
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = KalmanLocalFreq()
