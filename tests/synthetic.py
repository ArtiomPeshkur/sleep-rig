"""A synthetic Sleep-EDF-shaped night, so the streaming == offline checks run with no download.

Writes the same three files the real pipeline writes for one night:
  cache/<name>.npz       x (uV, float32), fs, stage   (what src/data.py caches from the EDF)
  waves/<name>_waves.npz src/extract.py output        (used by tests/test_equivalence.py)
  lb/<name>.npz          leaderboard/prepare.py output (used by the ridge and Kalman tests)
and builds them with the benchmark's own code, so only the input signal is fake.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "SYN0001"
FS = 100.0


def make_signal(minutes=40, seed=0):
    """Wake 5 min, N2/N3 for most of the night, REM 5 min. Bursty ~0.9 Hz slow waves (+spindles,
    1/f noise) during N2/N3, low-amplitude noise elsewhere. Returns x (uV, float32), stage (int8)."""
    sys.path.insert(0, os.path.join(ROOT, "learn"))
    from synth import slow_wave_night
    n = int(minutes * 60 * FS)
    _, eeg, _, _, _ = slow_wave_night(seconds=minutes * 60, fs=FS, noise=0.4, bursty=True, seed=seed)
    stage = np.full(n, 2, np.int8)
    w, r = int(5 * 60 * FS), int(5 * 60 * FS)
    stage[:w] = 0
    stage[n - r:] = 5
    stage[int(15 * 60 * FS):int(25 * 60 * FS)] = 3
    rng = np.random.default_rng(seed + 1)
    x = 60.0 * eeg
    x[:w] = 15.0 * rng.standard_normal(w)
    x[n - r:] = 15.0 * rng.standard_normal(r)
    return x.astype(np.float32), stage


def build(work, minutes=40, seed=0):
    """Create cache/, waves/, lb/ under `work` for one synthetic night. Returns their paths."""
    for s in ("cache", "waves", "lb"):
        os.makedirs(os.path.join(work, s), exist_ok=True)
    x, stage = make_signal(minutes, seed)
    np.savez_compressed(os.path.join(work, "cache", NAME + ".npz"), x=x, fs=FS, stage=stage)
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.insert(0, os.path.join(ROOT, "leaderboard"))
    import prepare
    # data.load_night reads the cache first, so the EDF paths are never opened
    fake_psg = os.path.join(work, NAME + "0-PSG.edf")
    lb = prepare.segments(NAME, fake_psg, fake_psg, work)
    return dict(night=os.path.join(work, "cache", NAME + ".npz"),
                waves=os.path.join(work, "waves", NAME + "_waves.npz"), lb=lb)
