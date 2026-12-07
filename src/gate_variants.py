"""How much does the oracle (expert hypnogram) stage gate flatter the scores?

Rebuilds the leaderboard data for subjects in RAW_DIR with a different arming gate, everything
else unchanged (same arming rule, truth, segments), by wrapping data.load_night:
  sleep : arm in any scored sleep stage (N1, N2, N3, REM), i.e. a perfect sleep/wake detector
          but no NREM detector
  none  : arm everywhere, including wake and unscored/movement epochs
Then score with leaderboard/run.py as usual.
    python -I src/gate_variants.py RAW_DIR CACHE_DIR WORK_DIR {sleep|none}
"""
import os, sys
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "leaderboard")]
import numpy as np
import data, prepare

raw, cache, work, mode = sys.argv[1:5]
_orig = data.load_night


def load_night(psg, hyp, cache_dir):
    x, fs, st = _orig(psg, hyp, cache)
    st = st.copy()
    if mode == "sleep":
        st[np.isin(st, [1, 5])] = 2
    else:
        st[:] = 2
    return x, fs, st


data.load_night = load_night


def job(a):
    return prepare.segments(*a)


if __name__ == "__main__":
    for s in ("waves", "lb"):
        os.makedirs(os.path.join(work, s), exist_ok=True)
    nights = data.find_nights(raw)
    with Pool(os.cpu_count()) as pool:
        pool.map(job, [(n, p, h, work) for n, p, h in nights], chunksize=1)
    print("done", mode)
