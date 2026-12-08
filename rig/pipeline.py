"""Source-agnostic core: derived EEG packets in, scheduled clicks out.

Latency model. slowphase decides on 100 Hz sample i and says "play at sample i + budget".
Here that becomes a host time: host_time(device time of sample i + budget - resampler delay).
The player plays at that time, or as soon as it can if the pipeline (Bluetooth packet +
radio delay, polling, compute, audio buffer) already took longer; late_s logs by how much.

Replay finding (rig/README.md): keep the budget near the fastest real latency (55 ms) and let
slow packets play late. Padding the budget so nothing is late (100 ms) cost ~8 points on two
Sleep-EDF nights, because the Kalman forecast degrades faster with horizon than late jitter
hurts.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from slowphase import PhaseTargeter
from .resample import StreamResampler
from .clock import SampleClock

# Muse channels are each referenced to Fpz. Fpz minus mastoid (the classic CLAS montage) is
# therefore -(TP9 + TP10) / 2. Unverified on a worn Athena: TP9/TP10 contact during sleep, and
# whether the frontal slow wave survives the Fpz reference, are the first things to check.
DERIVATIONS = {
    "fpz-m": lambda ch: -(ch["TP9"] + ch["TP10"]) / 2,
    "fpz-tp9": lambda ch: -ch["TP9"],
    "fpz-tp10": lambda ch: -ch["TP10"],
    "af-mean": lambda ch: (ch["AF7"] + ch["AF8"]) / 2,  # AF minus Fpz: short bipolar, small slow waves
    "raw": lambda ch: ch["EEG"],                          # single-channel replay
}


@dataclass
class ClickEvent:
    decision_idx: int        # 100 Hz sample the decision used
    play_idx: int            # 100 Hz sample the sound should land on
    depth_uv: float
    t_dev_play: float        # device-clock seconds the sound should land on (delay-corrected)
    t_host_play: float       # host time (perf_counter) to play at
    t_host_decided: float = np.nan   # host time the decision was available
    t_host_dac: float = np.nan       # host time the player says the sound left the DAC
    late_s: float = np.nan           # > 0: played this much after t_host_play
    second: bool = False             # second click of a two-click block
    extra: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, fs_in: float, budget_s: float = 0.055, timer: str = "kalman",
                 target_deg: float | None = None, d_min_s: float = 0.0,
                 second_click_s: float | None = None, fs_out: float = 100.0):
        self.rs = StreamResampler(fs_in, fs_out)
        self.fs_out = fs_out
        self.budget_s = budget_s
        self.pt = PhaseTargeter(fs_out, target_deg=target_deg, latency_s=budget_s, timer=timer)
        self.clock = SampleClock(fs_in, d_min_s)
        self.n_in = 0
        self.second = second_click_s
        self.compute_s: list[float] = []

    def push(self, x, arrival_t: float, gate=True) -> list[ClickEvent]:
        """x: derived EEG samples (uV) at fs_in, oldest first. arrival_t: host time the packet
        was read. gate: bool, or a callable(y_100hz) -> bool array (causal sleep gate)."""
        t0 = time.perf_counter()
        x = np.asarray(x, float)
        if x.size == 0:
            return []
        self.clock.update(self.n_in + x.size - 1, arrival_t)
        self.n_in += x.size
        y = self.rs.push(x)
        if y.size == 0:
            return []
        g = gate(y) if callable(gate) else gate
        out = []
        for c in self.pt.push(y, g):
            t_dev = c.play_idx / self.fs_out - self.rs.delay_s
            ev = ClickEvent(c.decision_idx, c.play_idx, c.depth_uv, t_dev, self.clock.host_time(t_dev))
            out.append(ev)
            if self.second:
                t2 = t_dev + self.second
                out.append(ClickEvent(c.decision_idx, c.play_idx + int(round(self.second * self.fs_out)),
                                      c.depth_uv, t2, self.clock.host_time(t2), second=True))
        dt = time.perf_counter() - t0
        self.compute_s.append(dt)
        for ev in out:  # live: arrival_t is perf_counter at read; replay: simulated arrival
            ev.t_host_decided = arrival_t + dt
        return out
