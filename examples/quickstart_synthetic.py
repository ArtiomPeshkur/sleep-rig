"""slowphase in 30 lines, no download: stream fake sleep EEG whose true phase is known and
check where the clicks land.

    python examples/quickstart_synthetic.py

Real EEG has no known "true" phase; the benchmark defines one offline (see the README). Here the
signal is built from a phase we chose, so every click can be graded exactly.
"""
import numpy as np
from slowphase import PhaseTargeter


def fake_sleep_eeg(seconds=600, fs=100.0, seed=0):
    """~0.9 Hz slow waves (frequency and amplitude drift) + 1/f noise. Returns eeg (uV), phase.
    phase 0 = up-state (positive peak), +-pi = trough."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    wob = np.convolve(rng.standard_normal(n), np.hanning(int(10 * fs)), mode="same")
    freq = np.clip(0.9 + 0.15 * wob / wob.std(), 0.5, 1.5)
    phase = np.cumsum(2 * np.pi * freq / fs)
    cycle = np.floor((phase + np.pi) / (2 * np.pi)).astype(int)
    amp = np.exp(rng.normal(-1.0, 0.9, cycle.max() + 1))[cycle]      # big and small waves
    noise = np.fft.rfft(rng.standard_normal(n))
    noise[1:] /= np.sqrt(np.fft.rfftfreq(n, 1 / fs)[1:])
    noise[0] = 0
    noise = np.fft.irfft(noise, n)
    eeg = 60.0 * (amp * np.cos(phase) + 0.4 * noise / noise.std())
    return eeg, (phase + np.pi) % (2 * np.pi) - np.pi


def main(seconds=600, seed=0):
    fs = 100.0
    eeg, true_phase = fake_sleep_eeg(seconds, fs, seed)
    # Default timer: Kalman oscillator tracker. Arming defaults (pct=5, min_history=200) wait for
    # 200 half-waves and then pick the deepest 5%, which suits a full night; this short demo arms
    # on the deepest 20% after 50 half-waves so it clicks often enough to grade.
    pt = PhaseTargeter(fs, latency_s=0.055, pct=20, min_history=50)
    clicks = []
    for a in range(0, eeg.size, 12):                 # 12-sample packets, as from a BLE headband
        clicks += pt.push(eeg[a:a + 12], gate_on=True)   # gate_on: your NREM detector goes here
    played = np.array([c.play_idx for c in clicks if c.play_idx < eeg.size], dtype=int)
    err = np.degrees(true_phase[played])            # phase when the sound actually plays
    hit = np.mean(np.abs(err) <= 45) * 100
    print(f"{played.size} clicks in {seconds / 60:.0f} min; {hit:.1f}% within ±45° of the up-state "
          f"(chance 25%); median error {np.median(err):+.0f}°")
    return played.size, hit


if __name__ == "__main__":
    main()
