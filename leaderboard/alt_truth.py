"""Robustness check: rescore with a DIFFERENT ground-truth phase definition.

The benchmark truth is a 0.5-2 Hz zero-phase 2nd-order Butterworth + Hilbert over the whole night.
A model built around a ~1 Hz oscillator could be favoured by that definition. This writes a copy of
the leaderboard data whose `truth` is recomputed from the whole night with a different band, then run.py can score it unchanged:

    python -I leaderboard/alt_truth.py WORK/lb WORK_ALT/lb WORK/cache [lo hi]      # default 0.3-4 Hz
    python -I leaderboard/run.py WORK_ALT/lb --only kalman_oscillator,ridge_forecast,hybrid_flank_echt
"""
import glob, os, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

src, dst, cache = sys.argv[1:4]
lo, hi = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0.3, 4.0)
os.makedirs(dst, exist_ok=True)
for f in sorted(glob.glob(os.path.join(src, "SC4*.npz"))):
    d = dict(np.load(f))
    night = np.load(os.path.join(cache, os.path.basename(f)))   # whole-night signal (data.py cache)
    x, fs = night["x"].astype(np.float64), float(night["fs"])
    sos = butter(2, [lo, hi], btype="band", fs=fs, output="sos")
    ph = np.angle(hilbert(sosfiltfilt(sos, x)))
    T = d["truth"].shape[1]
    idx = np.clip(d["tr"][:, None] + np.arange(T)[None, :], 0, x.size - 1)
    d["truth"] = ph[idx].astype(d["truth"].dtype)
    np.savez(os.path.join(dst, os.path.basename(f)), **d)
print("done", lo, hi)
