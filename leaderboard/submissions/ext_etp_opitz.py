"""External: Educated Temporal Prediction (ETP), Shirinpour et al. 2020, J Neural Eng 17:046005,
"Experimental evaluation of methods for real-time EEG phase-specific transcranial magnetic
stimulation" (doi:10.1088/1741-2552/ab9dba). Code: github.com/OpitzLab/CL-phase (MATLAB, MIT
licence, commit 3b7f7f6), files ETP/ETP_AutoCorrect_edge.m, ETP/Closed_Loop_ETP.m,
ETP/mypeakseek.m. This file is a numpy port of that logic, adapted from alpha (8-13 Hz,
1 kHz) to slow waves (0.5-2 Hz, 100 Hz). Adapted portions:

    MIT License
    Copyright (c) 2019 OpitzLab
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
(mypeakseek.m itself is (c) 2010 Peter O'Connor, modified by S. Shirinpour; only its rule
"local maxima, drop the smaller of two peaks closer than minpeakdist" is reimplemented here.)

Method (as in the repo):
  train  (fit, training subjects only): zero-phase FIR band-pass of each training wave's 11.5 s
         raw segment; peaks with min distance fs/(f_hi+3); inter-peak intervals longer than a
         cut-off set to NaN; fullCycle = round(geometric mean IPI). Then ETP_AutoCorrect_edge:
         bias += -1/+1 sample while |mean true phase at predicted peak| keeps shrinking, the
         prediction tested on training waves (chunk ending at trough + {0,10,20,30} samples) and
         scored with the offline ground-truth phase.
  online (step): last WIN s of raw, one-pass FFT brickwall band-pass, drop the last EDGE samples,
         last peak + fullCycle + bias = predicted next peak. Trigger rule of Closed_Loop_ETP.m:
         fire when |nextTarget - now - delay| <= tolerance (1 sample), delay = latency L.
Slow-wave constants (alpha original -> here): band 8-13 -> 0.5-2 Hz; window 0.5 s (5 alpha
cycles) -> 4 s; EDGE = round(fs/(mean band*3)) = 27 samples (same formula); IPI cut-off
fs/6.7 (= 0.84 x the band's lowest frequency) -> fs/(0.84*0.5) = 238 samples; training FIR
'twopass' -> scipy firwin(201) + filtfilt; brickwall 'onepass' -> rfft bin zeroing.
Tuned parameter: an extra offset (samples) added to the predicted peak time; grid -10..10 step 2
(the repo's bias autocorrection already centres it; the harness then picks by hit rate).
ext_etp_opitz: any wave may fire (ETP has its own trigger rule).
ext_etp_opitz_v2 (separate file) adds the hybrid's rising-flank gate.
Constants fixed before scoring. Approximation: the peak finder only resolves the minpeakdist
conflict for the last peak (one pass), not the full iterative deletion.
"""
import numpy as np
from scipy.signal import firwin, filtfilt
from interface import Estimator

BAND = (0.5, 2.0)
WIN_S = 4.0
EDGE = 27
IPI_MAX = 238
TOL = 1
EVAL_J = (0, 10, 20, 30)


def brickwall(x, fs, band=BAND):
    n = x.shape[-1]
    X = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(n, 1 / fs)
    X[..., (f < band[0]) | (f > band[1])] = 0
    return np.fft.irfft(X, n, axis=-1)


def last_peak(x, mind):
    """(k, n) -> index of the last peak per row (mypeakseek rule, last peak only); -1 if none."""
    m = np.zeros(x.shape, bool)
    m[:, 1:-1] = (x[:, 1:-1] >= x[:, :-2]) & (x[:, 1:-1] >= x[:, 2:])
    n = x.shape[1]
    idx = np.where(m, np.arange(n)[None, :], -1)
    p1 = idx.max(1)
    # a larger peak within mind samples before p1 wins (smaller of the pair is deleted)
    rows = np.arange(x.shape[0])
    near = m & (np.arange(n)[None, :] < p1[:, None]) & (np.arange(n)[None, :] >= (p1 - mind)[:, None])
    vals = np.where(near, x, -np.inf)
    j2 = vals.argmax(1)
    better = near.any(1) & (vals[rows, j2] > x[rows, np.maximum(p1, 0)])
    return np.where(better, j2, p1)


def peaks_all(x, mind):
    """Full mypeakseek on one 1-D signal (training only)."""
    locs = np.nonzero((x[1:-1] >= x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    while True:
        dl = np.diff(locs) < mind
        if not dl.any():
            return locs
        a = np.nonzero(dl)[0]
        drop = np.where(x[locs[a]] <= x[locs[a + 1]], a, a + 1)
        locs = np.delete(locs, np.unique(drop))


class ETP(Estimator):
    name = "ext_etp_opitz"
    author = "external: Shirinpour/Opitz 2020 (ETP), ported"
    history_s = WIN_S
    trainable = True
    gate = False

    def param_grid(self, ctx):
        return np.arange(-10, 11, 2)

    def fit(self, train, ctx):
        fs = ctx.fs
        b = firwin(201, BAND, pass_zero=False, fs=fs)
        ipi = []
        for t in train:
            y = filtfilt(b, 1, t.raw, axis=1)[:, 200:-200]
            for r in y:
                ipi.append(np.diff(peaks_all(r, fs / (BAND[1] + 3))))
        ipi = np.concatenate(ipi).astype(float)
        ipi[ipi > IPI_MAX] = np.nan
        self.base = int(round(np.exp(np.nanmean(np.log(ipi)))))
        n = int(round(WIN_S * fs))
        mind = fs / (BAND[1] + 1)
        tgt, tr = [], []
        for t in train:
            for j in EVAL_J:
                c = t.nh - 1 + j
                ch = brickwall(t.raw[:, c - n + 1:c + 1], fs)[:, :-EDGE]
                lp = last_peak(ch, mind)
                ok = lp >= 0
                tgt.append(np.where(ok, lp - (n - 1) + j, -10 ** 6))   # peak time rel. trough
                tr.append(t.truth)
        def phases(bias):
            out = []
            for g, T in zip(tgt, tr):
                s = g + self.base + bias
                ok = (s >= 0) & (s < T.shape[1])
                out.append(T[np.nonzero(ok)[0], s[ok]])
            e = np.concatenate(out)
            return np.angle(np.exp(1j * e).mean())
        bias, best, err = 0, 0, np.inf
        for _ in range(200):                       # ETP_AutoCorrect_edge search
            m = phases(bias)
            if abs(m) < err:
                err, best = abs(m), bias
            else:
                break
            bias += 1 if m < 0 else -1
        self.full = self.base + best

    def start(self, waves, p, ctx):
        return {"thr": 0.5 * np.abs(waves.depth), "flank": np.zeros(waves.k, bool)}

    def step(self, obs, state, p):
        fs, L = obs.ctx.fs, obs.ctx.latency
        state["flank"] |= obs.bp[:, -1] >= state["thr"]
        out = np.full(obs.active.size, -1)
        ok = obs.active & (state["flank"] if self.gate else True)
        i = np.nonzero(ok)[0]
        if i.size:
            n = obs.raw.shape[1]
            ch = brickwall(obs.raw[i], fs)[:, :-EDGE]
            lp = last_peak(ch, fs / (BAND[1] + 1))
            ahead = lp - (n - 1) + self.full + p       # samples from now to predicted peak
            fire = (lp >= 0) & (np.abs(ahead - L) <= TOL)
            out[i[fire]] = np.maximum(ahead[fire], 0)
        return out


ESTIMATOR = ETP()
