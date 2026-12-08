"""Causal streaming resampler: device rate (Athena: 256 Hz) -> 100 Hz.

A 2nd-order Butterworth low-pass (state carried across pushes) followed by linear interpolation
onto the output grid. Output sample m sits at device time m / fs_out. The low-pass delays the
slow-wave band by `delay_s` (phase delay at 1 Hz, ~5 ms at 40 Hz cutoff); the pipeline treats
that as part of the latency budget.
"""
import numpy as np
from scipy import signal


class StreamResampler:
    def __init__(self, fs_in: float, fs_out: float = 100.0, cutoff_hz: float | None = None,
                 order: int = 2):
        self.fs_in, self.fs_out = float(fs_in), float(fs_out)
        self.passthrough = abs(self.fs_in - self.fs_out) < 1e-9
        self.n_in = 0      # input samples consumed
        self.n_out = 0     # output samples produced
        self.prev = None   # last filtered input sample (value)
        if self.passthrough:
            self.sos, self.delay_s = None, 0.0
            return
        fc = cutoff_hz or 0.4 * min(self.fs_in, self.fs_out)
        self.sos = signal.butter(order, fc, btype="low", fs=self.fs_in, output="sos")
        self.zi = None
        w, h = signal.sosfreqz(self.sos, worN=[1.0], fs=self.fs_in)
        self.delay_s = float(-np.angle(h[0]) / (2 * np.pi * 1.0))  # phase delay at 1 Hz

    def push(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        if x.size == 0:
            return x
        if self.passthrough:
            self.n_in += x.size
            self.n_out += x.size
            return x.copy()
        if self.zi is None:  # start the filter settled at the first value (no step transient)
            self.zi = signal.sosfilt_zi(self.sos) * x[0]
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        # positions (in input-sample units) of the output grid points we can now produce
        last = self.n_in + y.size - 1
        r = self.fs_in / self.fs_out
        m_hi = int(np.floor(last / r + 1e-9))
        if m_hi < self.n_out:
            self._keep(y)
            return np.empty(0)
        m = np.arange(self.n_out, m_hi + 1)
        pos = m * r
        # values at integer input indices n_in-1 (prev) .. last
        base = self.n_in - 1
        vals = np.concatenate(([self.prev if self.prev is not None else y[0]], y))
        k = pos - base
        i0 = np.clip(np.floor(k).astype(int), 0, vals.size - 1)
        i1 = np.clip(i0 + 1, 0, vals.size - 1)
        frac = k - np.floor(k)
        out = vals[i0] * (1 - frac) + vals[i1] * frac
        self.n_out = m_hi + 1
        self._keep(y)
        return out

    def _keep(self, y):
        self.prev = float(y[-1])
        self.n_in += y.size
