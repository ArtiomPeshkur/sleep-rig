"""Map device sample index -> host time (time.perf_counter seconds).

Packets arrive with a variable delay >= d_min. The lower envelope of
(arrival_time - sample_time) over 10 s bins is fitted with a line over the last ~10 min, which
tracks crystal drift between the band and the laptop (50 ppm = 1.4 s over 8 h). The envelope
sits d_min above the true acquisition time; d_min (fastest radio transport) cannot be seen from
arrival times alone and comes from the tap test (`python -m rig tap-test`). Until it is
measured it defaults to 0, which makes every click late by the true d_min (~10-20 ms on BLE is
my guess, not a measurement; 15 ms = 5 deg at 1 Hz).
"""
from collections import deque
import numpy as np


class SampleClock:
    def __init__(self, fs: float, d_min_s: float = 0.0, bin_s: float = 10.0, window_bins: int = 60):
        self.fs, self.d_min, self.bin_s = float(fs), float(d_min_s), bin_s
        self.bins: deque = deque(maxlen=window_bins)  # (bin index, min offset)
        self.cur_bin, self.cur_min = None, np.inf
        self.a, self.b = None, 0.0   # host = t_dev + a + b * t_dev - d_min

    def update(self, last_idx: int, arrival_t: float) -> None:
        """last_idx: index of the newest sample in the packet; arrival_t: host time it was read."""
        t_dev = last_idx / self.fs
        off = arrival_t - t_dev
        b = int(t_dev // self.bin_s)
        if self.cur_bin is None:
            self.cur_bin = b
        if b != self.cur_bin:
            self.bins.append((self.cur_bin, self.cur_min))
            self.cur_bin, self.cur_min = b, np.inf
            self._fit()
        self.cur_min = min(self.cur_min, off)
        if not self.bins:
            self.a, self.b = self.cur_min, 0.0

    def _fit(self):
        if len(self.bins) < 3:
            self.a, self.b = min(m for _, m in self.bins), 0.0
            return
        t = (np.array([k for k, _ in self.bins]) + 0.5) * self.bin_s
        m = np.array([v for _, v in self.bins])
        self.b, self.a = np.polyfit(t, m, 1)

    def host_time(self, t_dev: float) -> float:
        return t_dev + self.a + self.b * t_dev - self.d_min
