# %% [markdown]
# Session 1: signals, filters and Hilbert phase.  Read learn/s1_signals.md first.
# Fill in the TODOs, then run:   python learn/s1_signals.py      (makes learn/out/s1.png)
#                        check:  python -m pytest -q learn/test_s1_signals.py
# Each "# %%" line is a cell: VS Code / Jupyter can run this file like a notebook.

# %%
import os
import numpy as np
from scipy import signal
from synth import slow_wave_night, wrap, FS

BAND = (0.5, 2.0)   # the paper's slow-wave band


def bandpass_sos(fs=FS, band=BAND, order=2):
    """The paper's filter: 2nd-order Butterworth band-pass, as second-order sections."""
    return signal.butter(order, band, btype="band", fs=fs, output="sos")


# %%
def offline_phase(x, fs=FS):
    """The paper's ANSWER KEY (Section 3.1): zero-phase band-pass, then Hilbert, then angle.
    Uses the whole recording, including the future. 0 = peak, +-pi = trough."""
    # TODO 1: sos = bandpass_sos(fs); y = signal.sosfiltfilt(sos, x)
    #         return np.angle(signal.hilbert(y))
    raise NotImplementedError


def causal_phase(x, fs=FS):
    """What a naive device could do: filter FORWARD ONLY (signal.sosfilt), then Hilbert.
    (Hilbert of the whole array still cheats on the future; Session 2 removes that cheat.)"""
    # TODO 2: same as offline_phase but with signal.sosfilt instead of sosfiltfilt
    raise NotImplementedError


def filter_phase_shift_deg(f_hz, fs=FS):
    """How many degrees the forward-only filter shifts a pure sine at f_hz.
    Positive = the filtered wave is AHEAD of the real one."""
    # TODO 3: _, h = signal.sosfreqz(bandpass_sos(fs), worN=[f_hz], fs=fs)
    #         return float(np.degrees(np.angle(h[0])))
    raise NotImplementedError


def within45(est, true):
    """Fraction of samples whose phase error is within +-45 deg. ALWAYS wrap the difference."""
    return float(np.mean(np.abs(wrap(est - true)) <= np.pi / 4))


# %%
if __name__ == "__main__":
    t, x, true, freq = slow_wave_night(seconds=600)
    off, cau = offline_phase(x), causal_phase(x)
    print(f"answer key (filtfilt+Hilbert) vs TRUE phase: {within45(off, true):.1%} within 45 deg")
    print(f"forward-only filter + Hilbert vs TRUE phase: {within45(cau, true):.1%} within 45 deg")
    for f in (0.6, 0.9, 1.0, 1.3):
        print(f"forward-only filter shifts a {f} Hz wave by {filter_phase_shift_deg(f):+6.1f} deg")

    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(os.path.dirname(__file__), "out"), exist_ok=True)
    s = slice(int(100 * FS), int(110 * FS))
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(t[s], x[s], lw=0.8); ax[0].set_ylabel("fake EEG")
    ax[1].plot(t[s], signal.sosfiltfilt(bandpass_sos(), x)[s], label="filtfilt (zero phase)")
    ax[1].plot(t[s], signal.sosfilt(bandpass_sos(), x)[s], label="sosfilt (forward only)")
    ax[1].legend(loc="upper right"); ax[1].set_ylabel("0.5-2 Hz")
    ax[2].plot(t[s], np.degrees(true[s]), "k", label="true")
    ax[2].plot(t[s], np.degrees(off[s]), label="answer key")
    ax[2].plot(t[s], np.degrees(cau[s]), label="forward only")
    ax[2].set_ylabel("phase (deg)"); ax[2].legend(loc="upper right"); ax[2].set_xlabel("s")
    fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(__file__), "out", "s1.png"), dpi=120)
    print("figure: learn/out/s1.png")
