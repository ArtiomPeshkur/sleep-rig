"""Streaming targeter: push samples as they arrive, get click decisions back.

Pipeline (all causal):
  1. causal 0.5-2 Hz Butterworth, filter state carried across pushes
  2. arm on a trough deeper than the `pct` percentile of all earlier negative half-waves
     tonight (adaptive per person), inside the sleep gate, with a refractory period
  3. wait for the rising flank (signal back up to `rise` x |trough depth|)
  4. from the flank on, every sample, estimate the phase and click as soon as it enters
     [target, target + 90 deg); the sound plays `latency_s` later.
       timer="kalman" (default): Kalman-tracked slow oscillator rotated forward by the latency
         (slowphase/kalman.py; 77.7% at 55 ms, all 153 Sleep-EDF nights, held-out people;
         no learned weights, any latency). target -30 deg.
       timer="ridge": a ridge model predicts the true phase AT PLAY TIME
         (slowphase/ridge.py; 67.3% within +-45 deg at 55 ms, all 153 Sleep-EDF nights,
         held-out people). Shipped weights: 100 Hz, Fpz-Cz, 55 ms. target -10 deg.
       timer="echt": ecHT phase of the raw signal NOW (57.3%). target -45 deg at 55 ms.
"""
import bisect
from dataclasses import dataclass

import numpy as np
from scipy import signal

from .echt import ECHT
from .ridge import RidgeModel
from .kalman import KalmanOscillator


@dataclass
class Click:
    decision_idx: int  # sample index (since start) of the last sample used for the decision
    play_idx: int      # sample index at which the sound should be heard
    trough_idx: int
    depth_uv: float


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class PhaseTargeter:
    def __init__(self, fs: float, target_deg: float | None = None, latency_s: float = 0.055,
                 window_s: float = 1.0, pct: float = 5.0, rise: float = 0.5,
                 horizon_s: float = 1.5, refractory_s: float = 2.5, min_history: int = 200,
                 band=(0.5, 2.0), timer: str = "kalman", model: str | None = None):
        self.fs = fs
        self.timer = timer
        self.lat = int(round(latency_s * fs))
        self.echt = ECHT(fs, int(round(window_s * fs)), band)
        if timer == "ridge":
            self.model = RidgeModel(model) if model else RidgeModel()
            if abs(self.model.fs - fs) > 1e-6:
                raise ValueError(f"ridge weights are for {self.model.fs:g} Hz; resample to it or refit "
                                 "(scripts/train_ridge.py)")
            if self.model.latency_samples != self.lat:
                raise ValueError(f"ridge weights are for {1000 * self.model.latency_samples / fs:g} ms latency; "
                                 "refit for yours (scripts/train_ridge.py) or use timer='echt'")
            self.target = np.deg2rad(-10.0 if target_deg is None else target_deg)
            nbuf = max(self.echt.n, self.model.history)
        elif timer == "kalman":
            if abs(fs - 100.0) > 1e-6:
                import warnings
                warnings.warn("Kalman constants were validated at 100 Hz only")
            self.kal = KalmanOscillator(fs, self.lat)
            self.target = np.deg2rad(-30.0 if target_deg is None else target_deg)
            nbuf = max(self.echt.n, self.kal.history)
        elif timer == "echt":
            self.target = np.deg2rad(-45.0 if target_deg is None else target_deg)
            nbuf = self.echt.n
        else:
            raise ValueError("timer must be 'kalman', 'ridge' or 'echt'")
        self.sos = signal.butter(2, band, btype="band", fs=fs, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2))
        self.pct, self.rise, self.min_hist = pct, rise, min_history
        self.H = int(horizon_s * fs)
        self.refr = refractory_s * fs
        self.buf = np.zeros(nbuf)   # last raw samples
        self.bbuf = np.zeros(nbuf)  # last causal band-passed samples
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
            self.bbuf[:-1] = self.bbuf[1:]
            self.bbuf[-1] = v
            c = self._step(i, v, bool(on))
            if c is not None:
                out.append(c)
            self.n += 1
            self.prev = v
        return out

    def _step(self, i, v, on):
        click = None
        # pending wave: wait for the flank, then the phase crossing
        if self.pending is not None:
            t0, depth, flank = self.pending
            j = i - t0
            if j >= self.H:
                self.pending = None
            else:
                if self.timer == "kalman":
                    self.kal.update(self.kst, self.buf[-1])
                if not flank and v >= self.rise * abs(depth):
                    flank = True
                if flank and i >= self.buf.size:
                    if self.timer == "kalman":
                        ph = self.kal.phase_at_play(self.kst)
                    elif self.timer == "ridge":
                        ph = self.model.phase_at_play(self.buf[None, :], self.bbuf[None, :],
                                                      np.array([depth]), j)[0]
                    else:
                        ph = self.echt.phase(self.buf[-self.echt.n:])
                    d = _wrap(ph - self.target)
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
                    if self.timer == "kalman":
                        self.kst = self.kal.start(self.buf[-self.kal.history:], self.cur_min)
                    self.armed_hw = True
                if v >= 0:
                    self.in_neg = False
                    if self.cur_gate:
                        bisect.insort(self.depths, self.cur_min)
            if len(self.depths) >= self.min_hist:
                self.thr = self.depths[int(len(self.depths) * self.pct / 100)]
        return click
