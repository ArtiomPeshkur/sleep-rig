"""External method: calibrated endpoint-corrected Hilbert transform (cecHT), Osmers & Kolossa,
"Optimal Calibration of the Endpoint-corrected Hilbert Transform", arXiv 2601.13962 (2026);
code at github.com/eikeosmers/cecHT.

LICENCE / PROVENANCE. The upstream LICENSE is BSD-3-Clause (Copyright (c) 2019, nbara;
Copyright (c) 2026, eikeosmers) with an added clause: "This Permission does not include the right
to deal in/with the Software for the purpose of financial profit or any military applications."
That field-of-use restriction makes it not a plain permissive licence, so NO upstream code is
copied here. This file is our own reimplementation of the method as described in the upstream
README/docstrings (ecHT = FFT of the window, analytic multiplier, causal band-pass frequency
response applied in the frequency domain, inverse FFT, take the last sample; calibration = one
complex gain C = conj(G+) / (|G+|^2 + |G-|^2), where G+ / G- are the endpoint responses to the
positive / negative frequency halves of a unit cosine at f0, referenced to the ideal analytic
endpoint). We compute the endpoint as one precomputed complex FIR kernel (same maths) and derive
G+ / G- in the time domain from that kernel rather than via the upstream Dirichlet-kernel sums.

PARAMETERS (fixed before scoring; the upstream repo gives no slow-oscillation settings, its EEG
experiment is wake alpha). We keep its EEG design rule `params_from_f0` (band = f0 +- 0.25 f0,
Butterworth order 1, n_fft = next_fast_len(N), calibrate=True) with f0 = 0.9 Hz (centre of
the benchmark's slow-wave band, same value as kalman_oscillator; not tuned) -> band 0.675-1.125 Hz.
Its window rule is 0.512 s for ~10 Hz alpha (~5.1 cycles); we keep the number of cycles:
N = round(0.512 * 10 / 0.9 * fs) = 569 samples (5.69 s). Raw EEG, not demeaned (as upstream).

TRIGGER. Upstream specifies none (estimator paper), so the hybrid's skeleton: the rising flank
picks the waves; from then on click when the cecHT phase, extrapolated to play time by
2 pi f0 L / fs, enters [target, target + 90 deg). Tuned parameter: target phase (rad).
Note: the calibration gain is a constant complex factor, so its phase correction is a constant
offset that the tuned target absorbs; in this harness calibrated and uncalibrated ecHT with the
same window/band score the same (up to the 5 deg grid).
"""
import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import butter, sosfreqz
from interface import Estimator

F0, BW_FACTOR, ORDER = 0.9, 0.5, 1
N_CYCLES = 0.512 * 10.0          # upstream EEG window (0.512 s) in cycles of ~10 Hz alpha


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def cecht_kernel(fs, n, f0, lo, hi, order, n_fft, calibrate=True):
    """Complex kernel k (n,) with endpoint analytic value = k @ window (window ends now)."""
    f = np.fft.fftfreq(n_fft, 1 / fs)
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    _, H = sosfreqz(sos, worN=f, fs=fs)
    a = np.zeros(n_fft)                      # analytic-signal multiplier
    a[0] = 1
    a[1:(n_fft + 1) // 2] = 2
    if n_fft % 2 == 0:
        a[n_fft // 2] = 1
    g = np.fft.ifft(a * H)                   # impulse response of the whole operator
    k = g[(n - 1 - np.arange(n)) % n_fft]    # endpoint of circular conv of zero-padded window
    if calibrate:
        t = np.arange(n)
        w0 = 2 * np.pi * f0 / fs
        ref = np.exp(-1j * w0 * (n - 1))     # ideal analytic endpoint of cos(w0 t) is e^{i w0 (n-1)}
        gp = (k @ (0.5 * np.exp(1j * w0 * t))) * ref
        gm = (k @ (0.5 * np.exp(-1j * w0 * t))) * ref
        k = k * (np.conj(gp) / (abs(gp) ** 2 + abs(gm) ** 2))
    return k


class CecHTOsmers(Estimator):
    name = "ext_cecht_osmers"
    author = "Osmers & Kolossa (TU Berlin), reimplemented"
    history_s = round(N_CYCLES / F0, 2)      # 5.69 s

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 30, 5))

    def start(self, waves, p, ctx):
        n = int(round(self.history_s * ctx.fs))
        bw = BW_FACTOR * F0
        k = cecht_kernel(ctx.fs, n, F0, F0 - bw / 2, F0 + bw / 2, ORDER, next_fast_len(n))
        self.k2 = np.stack([k.real, k.imag], 1)
        self.adv = 2 * np.pi * F0 * ctx.latency / ctx.fs
        return {"thr": 0.5 * np.abs(waves.depth), "flank": np.zeros(waves.k, bool)}

    def step(self, obs, state, p):
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(obs.active.size, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            z = obs.raw[i] @ self.k2               # real GEMM, (m, 2) = (Re, Im)
            ph = np.arctan2(z[:, 1], z[:, 0]) + self.adv
            d = wrap(ph - p)
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = CecHTOsmers()
