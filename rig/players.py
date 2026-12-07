"""Click players. NullPlayer logs (replay, sham). SoundDevicePlayer plays on a real output.

The click: 50 ms pink-noise burst with 5 ms ramps (Ngo et al. 2013 used 50 ms pink noise).
Loudness in dB SPL depends on the earphones and the OS volume; nothing here measures it.
Start quiet (default -30 dBFS peak) and set it so the click is just clearly audible awake.
"""
import threading
import time

import numpy as np


def pink_click(sr: int, dur_s: float = 0.05, ramp_s: float = 0.005, dbfs: float = -30.0,
               seed: int = 0) -> np.ndarray:
    n = int(round(dur_s * sr))
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    r = int(round(ramp_s * sr))
    env = np.ones(n)
    env[:r] = np.sin(np.linspace(0, np.pi / 2, r)) ** 2
    env[-r:] = env[:r][::-1]
    x *= env
    return (x / np.abs(x).max() * 10 ** (dbfs / 20)).astype(np.float32)


class NullPlayer:
    """Plays nothing. Models a fixed audio-output latency: the sound leaves at
    max(requested time, decision time + audio_latency_s)."""

    def __init__(self, audio_latency_s: float = 0.0):
        self.audio = audio_latency_s

    def schedule(self, ev):
        earliest = ev.t_host_decided + self.audio
        ev.t_host_dac = max(ev.t_host_play, earliest)
        ev.late_s = ev.t_host_dac - ev.t_host_play
        return ev

    def close(self):
        pass


class SoundDevicePlayer:
    """Always-open output stream; a click is written into the buffer whose DAC time covers its
    scheduled host time. Uses PortAudio's own outputBufferDacTime, so the reported output
    latency is PortAudio's estimate; `extra_latency_s` (from `rig audio-test`) corrects it.
    gain=0.0 is a sham: identical stream, timing and bookkeeping, all-zero waveform.
    UNTESTED on artiom's laptop. Needs `pip install sounddevice` (Windows wheel bundles PortAudio).
    """

    def __init__(self, device=None, sr: int = 48000, blocksize: int = 64, dbfs: float = -30.0,
                 extra_latency_s: float = 0.0, latency="low", gain: float = 1.0):
        import sounddevice as sd
        self.sd, self.sr = sd, sr
        self.click = pink_click(sr, dbfs=dbfs) * np.float32(gain)  # gain 0 = sham: same path, zeros
        self.extra = extra_latency_s
        self.pending: list = []      # [ev, start_frame_offset_written]
        self.active: list = []       # (click array, next index)
        self.lock = threading.Lock()
        self.stream = sd.OutputStream(samplerate=sr, blocksize=blocksize, channels=2, dtype="float32",
                                      latency=latency, device=device, callback=self._cb)
        self.stream.start()
        self.reported_latency_s = float(self.stream.latency)

    def _cb(self, out, frames, tinfo, status):
        out.fill(0)
        now_pc = time.perf_counter()
        dac_pc = now_pc + (tinfo.outputBufferDacTime - tinfo.currentTime) + self.extra
        with self.lock:
            keep = []
            for ev in self.pending:
                k = int(round((ev.t_host_play - dac_pc) * self.sr))
                if k < frames:
                    k = max(k, 0)
                    ev.t_host_dac = dac_pc + k / self.sr
                    ev.late_s = ev.t_host_dac - ev.t_host_play
                    self.active.append([k, 0])
                else:
                    keep.append(ev)
            self.pending = keep
            still = []
            for a in self.active:
                k, j = a
                n = min(frames - k, self.click.size - j)
                out[k:k + n, 0] += self.click[j:j + n]
                out[k:k + n, 1] += self.click[j:j + n]
                j += n
                if j < self.click.size:
                    still.append([0, j])
            self.active = still

    def schedule(self, ev):
        with self.lock:
            self.pending.append(ev)
        return ev

    def close(self):
        time.sleep(0.2)
        self.stream.stop()
        self.stream.close()
