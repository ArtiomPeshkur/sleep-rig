# %% [markdown]
# Session 3 (part 2): race your Kalman tracker against ecHT at 55 ms, then break it.
# Do learn/exercise_kalman.py FIRST (part 1); this file imports your track() from it.
#   python learn/s3_kalman_vs_window.py          check: python -m pytest -q learn/test_s3_kalman_vs_window.py

# %%
import os, sys
import numpy as np
from synth import slow_wave_night, wrap, FS
from exercise_kalman import track, phase_ahead

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slowphase.echt import ECHT

L = 0.055          # seconds between "decide now" and "sound reaches the ear"
LS = int(round(L * FS))


def echt_play_phase(x, f_assumed=0.9, n_win=100):
    """Window method: ecHT phase at the last sample of each 1 s window ending at sample i,
    then extrapolate forward by L at f_assumed. Returns predicted play-time phase for every i
    (first n_win-1 samples are nan)."""
    ec = ECHT(FS, n_win)
    out = np.full(len(x), np.nan)
    idx = np.arange(n_win - 1, len(x))
    W = x[idx[:, None] - n_win + 1 + np.arange(n_win)[None, :]]
    # TODO 1: now = ec.phase(W) ; out[idx] = phase_ahead(now, f_assumed, L) ; return out
    raise NotImplementedError


def kalman_play_phase(x, f_model=0.9):
    """Your Kalman tracker (from exercise_kalman.py) + rotate forward by L."""
    # TODO 2: est = track(x / x.std(), FS, f_hz=f_model) ; return phase_ahead(est, f_model, L)
    raise NotImplementedError


def score(pred, true, mask=None):
    """% of samples whose predicted play-time phase is within 45 deg of the TRUE phase
    L seconds later. pred[i] is a guess about true[i + LS]. mask (optional, bool, same length
    as true): only score samples where mask[i + LS] is True (e.g. only big waves)."""
    p, t = pred[:-LS], true[LS:]
    ok = ~np.isnan(p)
    ok[: int(5 * FS)] = False                             # let everything warm up for 5 s
    if mask is not None:
        ok &= mask[LS:]
    return 100 * float(np.mean(np.abs(wrap(p[ok] - t[ok])) <= np.pi / 4))


# %%
if __name__ == "__main__":
    print("Race at 55 ms (fake EEG, true phase known). Write the numbers in your notes.")
    _, x, true, _ = slow_wave_night(seconds=1200, seed=1)
    print(f"A. steady sine-like waves:   Kalman {score(kalman_play_phase(x), true):.1f}%   "
          f"ecHT+extrapolate {score(echt_play_phase(x), true):.1f}%")
    _, x, true, _, amp = slow_wave_night(seconds=1200, seed=1, bursty=True, noise=0.6)
    big = amp > np.percentile(amp, 80)
    k, e = kalman_play_phase(x), echt_play_phase(x)
    print(f"B. bursty waves, all samples: Kalman {score(k, true):.1f}%   ecHT {score(e, true):.1f}%")
    print(f"C. bursty waves, BIG waves only (what the benchmark arms on): "
          f"Kalman {score(k, true, big):.1f}%   ecHT {score(e, true, big):.1f}%")
    _, x, true, _ = slow_wave_night(seconds=1200, f_mean=0.65, seed=1)
    print(f"D. slower waves (0.65 Hz), model still 0.9 Hz: Kalman {score(kalman_play_phase(x), true):.1f}%"
          f"   ecHT {score(echt_play_phase(x), true):.1f}%")
    print(f"E. same night, Kalman model set to 0.65 Hz:     Kalman "
          f"{score(kalman_play_phase(x, f_model=0.65), true):.1f}%")
