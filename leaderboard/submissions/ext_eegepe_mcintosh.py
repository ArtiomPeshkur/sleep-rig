"""External: McIntosh & Sajda 2020, J Neural Eng 17:034002, "Estimation of phase in EEG rhythms
for real-time applications" (doi:10.1088/1741-2552/ab8683; arXiv:1910.08784).
Code: github.com/jrmxn/py_eegepe (MIT licence, commit 8432a23), FIR method 'fir_gen'
(py_eegepe/met/met_fir.py: firwin_to_model, predict; core.py: arch 'fir_gen'). This file is a
numpy port of that method, adapted from alpha (8-12 Hz) to slow waves (0.5-2 Hz). Adapted
portions:

    MIT License
    Copyright (c) 2018 James McIntosh
    Permission is hereby granted, free of charge, to any person obtaining a copy of this software
    and associated documentation files (the "Software"), to deal in the Software without
    restriction, including without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:
    The above copyright notice and this permission notice shall be included in all copies or
    substantial portions of the Software.
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
    BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
    NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
    DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Method (met_fir.predict): causal FIR band-pass (scipy firwin, linear phase, group delay
gd = (N-1)/2), Hilbert transform of the filtered epoch, take the phase EDGE_FUDGE samples before
the end (Hilbert edge), and push it forward by (gd + EDGE_FUDGE) samples at the instantaneous
frequency estimated as the median of diff(unwrap(phase)). Compensation 'trial_wise' (frequency
from each wave's own window; the repo's default 'f_alpha_from_phase' takes the median across all
TEST epochs, which would use other and future waves, so it is not causal here). We add the
latency L to the forward push, so the phase is the one at the moment the sound plays.
Slow-wave constants (alpha original -> here): 'fir_gen' = 112/512 s of taps over 8-12 Hz
(~2.2 cycles of 10 Hz) -> 175 taps (1.75 s, ~2.2 cycles of 1.25 Hz) over 0.5-2 Hz;
EDGE_FUDGE 10 ms (0.1 cycle) -> 8 samples (0.1 cycle at 1.25 Hz); Hilbert over the last 3.0 s
of filter output (epochs in the repo are the inter-event spans); 'subsmooth' pre-processing
(subtract a 2 s moving average) dropped, since it would cut the 0.5 Hz content and the FIR
already removes DC. Decision: same skeleton as the hybrid (rising flank picks the waves; click
when the predicted play-time phase enters [target, target + 90 deg)).
Tuned parameter: target phase (rad), full-circle grid. No learning; constants fixed before scoring.
"""
import numpy as np
from scipy.signal import firwin, fftconvolve, hilbert
from interface import Estimator

BAND = (0.5, 2.0)
NTAP = 175
EDGE_FUDGE = 8
NHIL = 300


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class EegepeFIR(Estimator):
    name = "ext_eegepe_mcintosh"
    author = "external: McIntosh & Sajda 2020 (fir_gen), ported"
    history_s = 4.75          # NHIL + NTAP - 1 samples

    def param_grid(self, ctx):
        return np.deg2rad(np.arange(-180, 180, 5))     # full circle: FIR phase bias unknown a priori

    def start(self, waves, p, ctx):
        self.b = firwin(NTAP, BAND, pass_zero=False, fs=ctx.fs)
        self.gd = (NTAP - 1) // 2
        return {"thr": 0.5 * np.abs(waves.depth), "flank": np.zeros(waves.k, bool)}

    def phase_at_play(self, raw, fs, L):
        x = raw[:, -(NHIL + NTAP - 1):]
        x = x - x.mean(1, keepdims=True)
        y = fftconvolve(x, self.b[None, :], mode="valid", axes=1)        # causal FIR output
        ph = np.angle(hilbert(y, axis=1))
        w = np.median(np.diff(np.unwrap(ph, axis=1), axis=1), axis=1)    # rad / sample
        return ph[:, -1 - EDGE_FUDGE] + (self.gd + EDGE_FUDGE + L) * w

    def step(self, obs, state, p):
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(obs.active.size, -1)
        i = np.nonzero(state["flank"] & obs.active)[0]
        if i.size:
            ph = self.phase_at_play(obs.raw[i], obs.ctx.fs, obs.ctx.latency)
            d = wrap(ph - p)
            out[i[(d >= 0) & (d < np.pi / 2)]] = 0
        return out


ESTIMATOR = EegepeFIR()
