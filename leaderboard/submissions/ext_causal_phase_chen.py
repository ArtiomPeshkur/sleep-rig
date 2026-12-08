"""External method: streaming calibrated ecHT for closed-loop sleep stimulation, Mei Chen,
github.com/MeiJinyuChen/causal_eeg_phase_tracking (2026; BrainCo internship project).

LICENCE / PROVENANCE. The repo's LICENSE is BSD 3-Clause, "Copyright (c) 2026, Mei Chen".
Its streaming core imports a byte-identical vendored copy of Osmers' cecHT `phase.py`, whose
licence adds a no-profit / no-military clause to BSD-3 (see ext_cecht_osmers.py). To keep this
file under one clean licence NO upstream code is copied: the kernel below is our own
reimplementation (same maths as the core's "precomputed endpoint kernel": impulse response of
analytic multiplier x Butterworth band-pass, read backwards from the endpoint, times the
cecHT calibration gain conj(G+)/(|G+|^2+|G-|^2) for a cosine at f0).

PARAMETERS: the author's frozen development/deployment configuration (contract
`causal_cecht_phase_contract.json`, `PhaseTracking_cecHT_wrapper.py`): 8 s window, f0 = 0.8 Hz,
calibrate=True, Butterworth order 2, band 0.5-1.25 Hz, n_fft = N. Their pipeline resamples
100 -> 250 Hz (33-tap FIR, 8-sample group delay that their evaluation subtracts); here the same
8 s / 0.8 Hz / 0.5-1.25 Hz design runs at the native 100 Hz (N = n_fft = 800) with no resampler.

TRIGGER (this file): the hybrid's flank skeleton (rising flank picks the waves; click when the
phase extrapolated to play time by 2 pi f0 L / fs enters [target, target + 90 deg)).
The author's own rule (positive crossing of the target, no amplitude gate) is the separate entry
ext_causal_phase_chen_crossing. Tuned parameter: target phase (rad). Nothing tuned on scores.
"""
import numpy as np
from scipy.signal import butter, sosfreqz
from interface import Estimator

F0, BAND, ORDER, WINDOW_S = 0.8, (0.5, 1.25), 2, 8.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def cecht_kernel(fs, n, f0, lo, hi, order, n_fft, calibrate=True):
    """Complex kernel k (n,) with endpoint analytic value = k @ window (window ends now)."""
    f = np.fft.fftfreq(n_fft, 1 / fs)
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    _, H = sosfreqz(sos, worN=f, fs=fs)
    a = np.zeros(n_fft)
    a[0] = 1
    a[1:(n_fft + 1) // 2] = 2
    if n_fft % 2 == 0:
        a[n_fft // 2] = 1
    g = np.fft.ifft(a * H)
    k = g[(n - 1 - np.arange(n)) % n_fft]
    if calibrate:
        t = np.arange(n)
        w0 = 2 * np.pi * f0 / fs
        ref = np.exp(-1j * w0 * (n - 1))
        gp = (k @ (0.5 * np.exp(1j * w0 * t))) * ref
        gm = (k @ (0.5 * np.exp(-1j * w0 * t))) * ref
        k = k * (np.conj(gp) / (abs(gp) ** 2 + abs(gm) ** 2))
    return k


class CausalPhaseChen(Estimator):
    name = "ext_causal_phase_chen"
    author = "Mei Chen (causal_eeg_phase_tracking), reimplemented"
    history_s = WINDOW_S

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def _setup(self, ctx):
        n = int(round(WINDOW_S * ctx.fs))
        k = cecht_kernel(ctx.fs, n, F0, BAND[0], BAND[1], ORDER, n)
        self.k2 = np.stack([k.real, k.imag], 1)   # real GEMM: raw @ k2 = (Re, Im)
        self.adv = 2 * np.pi * F0 * ctx.latency / ctx.fs

    def start(self, waves, p, ctx):
        self._setup(ctx)
        return {"thr": 0.5 * np.abs(waves.depth), "flank": np.zeros(waves.k, bool)}

    def step(self, obs, state, p):
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(obs.active.size, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            z = obs.raw[i] @ self.k2
            d = wrap(np.arctan2(z[:, 1], z[:, 0]) + self.adv - p)
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = CausalPhaseChen()
