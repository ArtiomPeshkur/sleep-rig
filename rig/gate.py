"""Sleep gates: callables y_100hz -> bool per sample, causal.

OracleGate replays an expert hypnogram (benchmark only). HeuristicGate is a crude causal
stand-in for a NREM detector, for the first live nights; see rig/README.md for its replay
numbers. It is NOT a validated sleep stager.
"""
from collections import deque

import numpy as np
from scipy import signal


class OracleGate:
    def __init__(self, stage):
        self.on = (np.asarray(stage) == 2) | (np.asarray(stage) == 3)
        self.i = 0

    def __call__(self, y):
        g = self.on[self.i:self.i + y.size]
        if g.size < y.size:
            g = np.concatenate([g, np.zeros(y.size - g.size, bool)])
        self.i += y.size
        return g


class HeuristicGate:
    """On when, over the last `win_s`:
      - slow (0.5-2 Hz) RMS >= k_slow x its value during the first `settle_min` (awake baseline),
      - fast (16-30 Hz, muscle/arousal) RMS <= k_fast x baseline,
      - no sample beyond +-art_uv in the last 2 s (movement / electrode pop),
    and at least settle_min minutes have passed. Re-evaluated once per second.
    """

    def __init__(self, fs: float = 100.0, settle_min: float = 15.0, win_s: float = 30.0,
                 k_slow: float = 1.6, k_fast: float = 1.0, art_uv: float = 400.0):
        self.fs = fs
        self.sos_s = signal.butter(2, (0.5, 2.0), btype="band", fs=fs, output="sos")
        self.sos_f = signal.butter(2, (16.0, 30.0), btype="band", fs=fs, output="sos")
        self.zs = np.zeros((self.sos_s.shape[0], 2))
        self.zf = np.zeros((self.sos_f.shape[0], 2))
        self.k_slow, self.k_fast, self.art = k_slow, k_fast, art_uv
        self.settle = int(settle_min * 60 * fs)
        self.sec = int(fs)
        nwin = int(win_s)
        self.ps, self.pf = deque(maxlen=nwin), deque(maxlen=nwin)   # per-second mean power
        self.peak = deque(maxlen=2)                                 # per-second max |y|
        self.base_s, self.base_f = [], []
        self.acc_s = self.acc_f = 0.0
        self.acc_pk = 0.0
        self.k = 0
        self.n = 0
        self.state = False

    def __call__(self, y):
        y = np.asarray(y, float)
        s, self.zs = signal.sosfilt(self.sos_s, y, zi=self.zs)
        f, self.zf = signal.sosfilt(self.sos_f, y, zi=self.zf)
        out = np.empty(y.size, bool)
        for i in range(y.size):
            self.acc_s += s[i] * s[i]
            self.acc_f += f[i] * f[i]
            self.acc_pk = max(self.acc_pk, abs(y[i]))
            self.k += 1
            self.n += 1
            if self.k == self.sec:
                self._second()
            out[i] = self.state
        return out

    def _second(self):
        ps, pf = self.acc_s / self.k, self.acc_f / self.k
        self.ps.append(ps)
        self.pf.append(pf)
        self.peak.append(self.acc_pk)
        self.acc_s = self.acc_f = self.acc_pk = 0.0
        self.k = 0
        if self.n <= self.settle:
            self.base_s.append(ps)
            self.base_f.append(pf)
            self.state = False
            return
        bs, bf = np.median(self.base_s), np.median(self.base_f)
        rs, rf = np.sqrt(np.mean(self.ps) / bs), np.sqrt(np.mean(self.pf) / bf)
        self.state = bool(rs >= self.k_slow and rf <= self.k_fast and max(self.peak) < self.art)
