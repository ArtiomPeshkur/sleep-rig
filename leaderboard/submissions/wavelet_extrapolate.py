"""TWave-STYLE baseline (not TWave itself): complex Morlet wavelet phase + forward extrapolation.

Our reading of the idea in Li, Wong & Ibrahim 2025 (J Neurosci Methods 423:110543): convolve a
2 s buffer with complex Morlet wavelets over the slow-oscillation band, then predict forward.
Their code (github.com/gmilab/ptas_benchmarks) has no licence and is patent pending, so this is
written from the general description only; treat it as a wavelet+extrapolation baseline, not a
reproduction of TWave's numbers.

At each step: for f in 0.5..2.0 Hz (0.1 Hz steps), a 2-cycle complex Morlet wavelet is fully
supported only up to D_f = 2 SD before "now", so take its coefficient there (no edge effect);
pick the f with the largest |coefficient|; extrapolate phase(now - D_f) + 2*pi*f*(D_f + L) to the
moment the sound plays. Same flank skeleton as the hybrid. Tuned: target phase (rad).
Constants (cycles=2, support=2 SD, band, step) fixed once before scoring.
"""
import numpy as np
from interface import Estimator

FREQS = np.round(np.arange(0.5, 2.01, 0.1), 2)
CYCLES, SUPPORT_SD = 2.0, 2.0


class WaveletExtrapolate(Estimator):
    name = "wavelet_extrapolate"
    author = "TWave-style baseline (literature)"
    history_s = 2.0

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def start(self, waves, p, ctx):
        fs = ctx.fs
        self.lat = ctx.latency
        self.fs = fs
        n = int(round(self.history_s * fs))
        self.W, self.D = [], []
        for f in FREQS:
            sd = CYCLES / (2 * np.pi * f)
            D = int(round(SUPPORT_SD * sd * fs))
            t = (np.arange(n) - (n - 1 - D)) / fs          # wavelet centred D samples before now
            w = np.exp(2j * np.pi * f * t) * np.exp(-t ** 2 / (2 * sd ** 2))
            w[np.abs(t) > SUPPORT_SD * sd] = 0
            self.W.append(np.conj(w) / np.abs(w).sum())
            self.D.append(D)
        self.W, self.D = np.array(self.W), np.array(self.D)
        return {"thr": 0.5 * np.abs(waves.depth), "flank": np.zeros(waves.k, bool)}

    def step(self, obs, state, p):
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(obs.active.size, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if not i.size:
            return out
        r = obs.raw[i] - obs.raw[i].mean(1, keepdims=True)
        C = r @ self.W.T                                    # (k, nf) coefficient at now - D_f
        b = np.argmax(np.abs(C), 1)
        ph = np.angle(C[np.arange(len(i)), b])
        ph = ph + 2 * np.pi * FREQS[b] * (self.D[b] + self.lat) / self.fs
        d = (ph - p + np.pi) % (2 * np.pi) - np.pi
        out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = WaveletExtrapolate()
