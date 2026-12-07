"""Build the leaderboard's per-wave data from Sleep-EDF (subjects 0-9).

Reuses src/extract.py unchanged (same arming, same ground truth), runs nights in parallel, then
cuts per-wave causal segments so run.py never has to hold whole nights in memory.

    python -I leaderboard/prepare.py RAW_DIR WORK_DIR
      RAW_DIR  : folder with SC4*-PSG.edf / *-Hypnogram.edf (scripts/download_sleepedf.sh)
      WORK_DIR : writes WORK_DIR/cache (per-night signals), WORK_DIR/waves (src/extract.py
                 output, used for the reproduction check), WORK_DIR/lb (leaderboard segments)
"""
import os, sys
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import data, extract, estimators as E  # noqa: E402  (read-only reuse of the benchmark code)

MAX_HIST_S = 10.0      # longest causal history a submission may ask for
HORIZON = extract.HORIZON
EXTRA = 40             # truth kept past the horizon (max latency 400 ms), as in extract.py


def segments(name, psg, hyp, work):
    out = os.path.join(work, "lb", name + ".npz")
    if os.path.exists(out):
        return out
    wp = extract.extract(name, psg, hyp, os.path.join(work, "cache"), os.path.join(work, "waves"))
    w = np.load(wp)
    x, fs, stage = data.load_night(psg, hyp, os.path.join(work, "cache"))
    x = x.astype(np.float64)
    xc = E.causal_bp(x, fs)
    tr = w["tr"]
    NH, H = int(MAX_HIST_S * fs), int(HORIZON * fs)
    idx = tr[:, None] + np.arange(-NH + 1, H)[None, :]       # history ... trough ... horizon end
    idx = np.clip(idx, 0, x.size - 1)
    np.savez_compressed(out, tr=tr, dep=w["dep"], raw=x[idx].astype(np.float32),
                        bp=xc[idx], truth=w["truth"],
                        flank=w["flank"], nrem_h=w["nrem_h"], fs=fs, nh=NH, h=H)
    return out


def _job(a):
    p = segments(*a)
    d = np.load(p)
    print(a[0], "waves", d["tr"].size, flush=True)
    return p


if __name__ == "__main__":
    raw, work = sys.argv[1:3]
    for s in ("cache", "waves", "lb"):
        os.makedirs(os.path.join(work, s), exist_ok=True)
    nights = data.find_nights(raw)
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as pool:
        pool.map(_job, [(n, p, h, work) for n, p, h in nights], chunksize=1)
