# %% [markdown]
# Session 2: why filters fail at the edge of the window ("now").  Read learn/s2_window_edge.md.
# Fill in the TODOs, then:  python learn/s2_window_edge.py        (makes learn/out/s2.png)
#                    check: python -m pytest -q learn/test_s2_window_edge.py
# This is the "direct test" that the preprint's Section 5.1 says has not been run yet,
# done here on fake EEG where the true phase is known.

# %%
import os, sys
import numpy as np
from scipy import signal
from synth import slow_wave_night, wrap, FS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slowphase.echt import ECHT          # the repo's endpoint-corrected Hilbert transform

SOS = signal.butter(2, (0.5, 2.0), btype="band", fs=FS, output="sos")


def phase_inside_window(win):
    """Pretend the window is all the data that exists: demean, zero-phase band-pass,
    Hilbert, and return the phase at EVERY position of the window (array, len(win))."""
    # TODO 1: w = win - win.mean(); y = signal.sosfiltfilt(SOS, w)
    #         return np.angle(signal.hilbert(y))
    raise NotImplementedError


def error_by_position(x, true, n_win=200, step=37, start=1000):
    """Slide a window of n_win samples along x. For each window, compare phase_inside_window
    with the true phase at every position. Returns an array (n_windows, n_win) of WRAPPED
    errors in radians. Column -1 is the last sample = "now"."""
    starts = np.arange(start, len(x) - n_win, step)
    E = np.empty((len(starts), n_win))
    for i, s in enumerate(starts):
        # TODO 2: E[i] = wrap( phase_inside_window(x[s:s+n_win]) - true[s:s+n_win] )
        raise NotImplementedError
    return E


def echt_error_at_end(x, true, n_win=100, step=37, start=1000):
    """Same sliding windows, but only the last sample, using the repo's ecHT. Returns errors."""
    ec = ECHT(FS, n_win)
    starts = np.arange(start, len(x) - n_win, step)
    W = x[starts[:, None] + np.arange(n_win)[None, :]]
    return wrap(ec.phase(W) - true[starts + n_win - 1])


def bias_and_spread(err):
    """err: 1-D array of phase errors (rad).
    Returns (bias_deg, within45_raw, within45_after_removing_bias).
    bias = CIRCULAR mean of the errors (angle of mean of exp(1j*err)), not np.mean(err)."""
    # TODO 3: z = np.exp(1j * err).mean(); bias = np.angle(z)
    #         raw = mean(|err| <= pi/4); fixed = mean(|wrap(err - bias)| <= pi/4)
    #         return float(np.degrees(bias)), float(raw), float(fixed)
    raise NotImplementedError


# %%
if __name__ == "__main__":
    _, x, true, _ = slow_wave_night(seconds=1800)
    E = error_by_position(x, true)
    hit = np.mean(np.abs(E) <= np.pi / 4, axis=0)
    print(f"plain Hilbert inside a 2 s window: start {hit[0]:.0%}, middle {hit[100]:.0%}, "
          f"0.3 s before the end {hit[-30]:.0%}, LAST SAMPLE {hit[-1]:.0%}")
    b, raw, fixed = bias_and_spread(E[:, -1])
    print(f"  last sample: bias {b:+.0f} deg, within 45 {raw:.0%}, after removing bias {fixed:.0%}")
    e = echt_error_at_end(x, true)
    b, raw, fixed = bias_and_spread(e)
    print(f"ecHT (1 s) at the last sample: bias {b:+.0f} deg, within 45 {raw:.0%}, "
          f"after removing bias {fixed:.0%}")

    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(os.path.dirname(__file__), "out"), exist_ok=True)
    pos = (np.arange(E.shape[1]) - E.shape[1] + 1) / FS
    plt.figure(figsize=(8, 4))
    plt.plot(pos, 100 * hit, label="plain Hilbert, 2 s window")
    plt.axhline(100 * np.mean(np.abs(e) <= np.pi / 4), color="C1", ls="--", label="ecHT 1 s, last sample")
    plt.axhline(25, color="grey", ls=":", label="chance")
    plt.xlabel("position in window (s, 0 = now)"); plt.ylabel("% within 45 deg of true phase")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "out", "s2.png"), dpi=120)
    print("figure: learn/out/s2.png")
