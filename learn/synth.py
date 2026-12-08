"""Fake sleep EEG where the TRUE slow-wave phase is known exactly (shared by all sessions).

Real EEG never tells you its true phase; the paper has to *define* one (filtfilt + Hilbert).
Here we build the signal from a phase we chose, so we can grade every method, including the
paper's own answer key, against the real thing. No downloads needed.
"""
import numpy as np

FS = 100.0  # Hz, same as Sleep-EDF Fpz-Cz


def slow_wave_night(seconds=600, fs=FS, f_mean=0.9, f_wander=0.2, noise=1.0,
                    spindles=True, bursty=False, seed=0):
    """Returns (t, eeg, true_phase, true_freq).

    - slow wave: cos(phase), frequency wobbles slowly around f_mean (SD f_wander, kept 0.5-1.5 Hz)
    - amplitude wanders smoothly between ~0.5 and ~1.5, or, with bursty=True, is drawn fresh
      for every cycle (mostly small waves, a few big ones), which is closer to real N2/N3
    - spindles: 0.5-1 s bursts at 12-14 Hz on ~1 in 4 up-states
    - noise: pink-ish (1/f) noise, `noise` = its SD relative to a unit slow wave
    true_phase: 0 = peak (up-state), +-pi = trough, same convention as the paper.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    # frequency: slow random wobble around f_mean (smoothed noise, ~10 s time scale, SD f_wander)
    wob = np.convolve(rng.standard_normal(n), np.hanning(int(10 * fs)), mode="same")
    freq = np.clip(f_mean + f_wander * wob / wob.std(), 0.5, 1.5)
    phase = np.cumsum(2 * np.pi * freq / fs)
    if bursty:   # one amplitude per trough-to-trough cycle, lognormal, lightly smoothed
        cyc = np.floor((phase + np.pi) / (2 * np.pi)).astype(int)
        a = np.exp(rng.normal(-1.0, 0.9, cyc.max() + 1))
        k = np.hanning(15)
        amp = np.convolve(a[cyc], k / k.sum(), mode="same")
    else:
        amp = 1.0 + 0.5 * np.sin(2 * np.pi * t / 47.0 + rng.uniform(0, 2 * np.pi))
    eeg = amp * np.cos(phase)
    if spindles:
        peaks = np.nonzero(np.diff(np.floor(phase / (2 * np.pi))) > 0)[0]
        for p in peaks[rng.random(peaks.size) < 0.25]:
            L = int(rng.uniform(0.5, 1.0) * fs)
            if p + L < n:
                tt = np.arange(L) / fs
                env = np.hanning(L) * 0.3
                eeg[p:p + L] += env * np.sin(2 * np.pi * rng.uniform(12, 14) * tt)
    # pink-ish noise: white noise shaped by 1/sqrt(f) in the frequency domain
    w = rng.standard_normal(n)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / fs)
    W[1:] /= np.sqrt(f[1:])
    W[0] = 0
    pink = np.fft.irfft(W, n)
    eeg = eeg + noise * pink / pink.std()
    true_phase = (phase + np.pi) % (2 * np.pi) - np.pi
    if bursty:
        return t, eeg, true_phase, freq, amp
    return t, eeg, true_phase, freq


def wrap(a):
    """Wrap angles (rad) to [-pi, pi). Use this every time you subtract two phases."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
