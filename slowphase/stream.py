"""Streaming targeter: push samples as they arrive, get click decisions back.

Pipeline (all causal):
  1. causal 0.5-2 Hz Butterworth, filter state carried across pushes
  2. arm on a trough deeper than the `pct` percentile of all earlier negative half-waves
     tonight (adaptive per person), inside the sleep gate, with a refractory period
  3. wait for the rising flank (signal back up to `rise` x |trough depth|)
  4. from the flank on, ecHT phase of the raw signal each sample; click as soon as the
     phase enters [target, target + 90 deg). The sound plays `latency_s` later, so
     `target` sits before the peak by about the latency (tuned offline: -45 deg at 55 ms).
"""
import bisect
from dataclasses import dataclass

import numpy as np
from scipy import signal

from .echt import ECHT


@dataclass
class Click:
    decision_idx: int  # sample index (since start) of the last sample used for the decision
    play_idx: int      # sample index at which the sound should be heard
    trough_idx: int
    depth_uv: float


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class PhaseTargeter:
    def __init__(self, fs: float, target_deg: float = -45.0, latency_s: float = 0.055,
                 window_s: float = 1.0, pct: float = 5.0, rise: float = 0.5,
                 horizon_s: float = 1.5, refractory_s: float = 2.5, min_history: int = 200,
                 band=(0.5, 2.0)):
        self.fs = fs
        self.target = np.deg2rad(target_deg)
        self.lat = int(round(latency_s * fs))
        self.echt = ECHT(fs, int(round(window_s * fs)), band)
        self.sos = signal.butter(2, band, btype="band", fs=fs, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2))
        self.pct, self.rise, self.min_hist = pct, rise, min_history
        self.H = int(horizon_s * fs)
        self.refr = refractory_s * fs
        self.buf = np.zeros(self.echt.n)  # last n raw samples
        self.n = 0                         # samples seen
        self.prev = 0.0
        self.in_neg = False
        self.cur_min, self.cur_i, self.cur_gate = 0.0, 0, False
        self.armed_hw = False
        self.depths: list[float] = []
        self.thr = -np.inf
        self.last_arm = -10 ** 12
        self.pending = None  # (trough_idx, depth, flank_seen)

    def push(self, x, gate_on=True) -> list[Click]:
        """x: new raw samples (uV). gate_on: bool or per-sample bools (e.g. NREM detector)."""
        x = np.asarray(x, float)
        g = np.broadcast_to(np.asarray(gate_on, bool), x.shape)
        xc, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        out = []
        for v_raw, v, on in zip(x, xc, g):
            i = self.n
            self.buf[:-1] = self.buf[1:]
            self.buf[-1] = v_raw
            c = self._step(i, v, bool(on))
            if c is not None:
                out.append(c)
            self.n += 1
            self.prev = v
        return out

    def _step(self, i, v, on):
        click = None
        # pending wave: wait for flank, then ecHT crossing
        if self.pending is not None:
            t0, depth, flank = self.pending
            j = i - t0
            if j >= self.H:
                self.pending = None
            else:
                if not flank and v >= self.rise * abs(depth):
                    flank = True
                if flank and i >= self.echt.n:
                    d = _wrap(self.echt.phase(self.buf) - self.target)
                    if 0 <= d < np.pi / 2:
                        click = Click(i, i + self.lat, t0, depth)
                        self.pending = None
                if self.pending is not None:
                    self.pending = (t0, depth, flank)
        # half-wave bookkeeping + arming (mirrors src/extract.py:arm_waves)
        if i >= 1:
            if not self.in_neg and v < 0 <= self.prev:
                self.in_neg, self.cur_min, self.cur_i, self.armed_hw = True, v, i, False
                self.cur_gate = on
            if self.in_neg:
                if v < self.cur_min:
                    self.cur_min, self.cur_i, self.cur_gate = v, i, on
                if (not self.armed_hw and on and len(self.depths) >= self.min_hist
                        and v > self.prev and self.cur_min <= self.thr and i - self.last_arm > self.refr):
                    self.pending = (i, self.cur_min, False)
                    self.last_arm = i
                    self.armed_hw = True
                if v >= 0:
                    self.in_neg = False
                    if self.cur_gate:
                        bisect.insort(self.depths, self.cur_min)
            if len(self.depths) >= self.min_hist:
                self.thr = self.depths[int(len(self.depths) * self.pct / 100)]
        return click
