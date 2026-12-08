"""Arming-threshold sweep: does the Kalman lead depend on the trough rule selecting bursty,
large waves? Rebuilds the leaderboard data for subjects 0-9 (oracle N2/N3 gate, as v0) with the
adaptive trough threshold at percentile PCT of earlier negative half-wave minima:
  p5 (v0 default), p15, p30, p50, and 'all' (PCT 99.99 = any NREM trough, no depth threshold;
  2.5 s refractory kept so waves do not overlap). Everything else as src/extract.py.

    python -I robustness/arming_prepare.py WORK      -> WORK/lb_arm_<v>/SC4*.npz
"""
import glob, os, sys
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import extract, estimators as E  # noqa: E402

NH, EXTRA = 1000, 40
VARIANTS = {"p5": 5, "p15": 15, "p30": 30, "p50": 50, "all": 99.99}


def build(args):
    nm, work = args
    d = np.load(os.path.join(work, "cache", nm + ".npz"))
    x, fs, st = d["x"].astype(np.float64), float(d["fs"]), d["stage"]
    truth = E.truth_phase(x, fs)
    xc = E.causal_bp(x, fs)
    H = int(extract.HORIZON * fs)
    nrem_h = np.isin(st, (2, 3)).sum() / fs / 3600
    out = {}
    for v, pct in VARIANTS.items():
        extract.PCT = pct                     # module global read by extract.arm_waves
        tr, dep = extract.arm_waves(xc, st, fs)
        tr = tr.astype(int); dep = np.asarray(dep, float)
        keep = (tr + H + EXTRA < x.size) & (tr - NH + 1 >= 0)
        tr, dep = tr[keep], dep[keep]
        idx = tr[:, None] + np.arange(-NH + 1, H)[None, :]
        tidx = tr[:, None] + np.arange(H + EXTRA)[None, :]
        seg = xc[tr[:, None] + np.arange(H)[None, :]]
        ok = seg >= 0.5 * np.abs(dep)[:, None]
        flank = np.where(ok.any(1), ok.argmax(1), -1)
        np.savez_compressed(os.path.join(work, f"lb_arm_{v}", nm + ".npz"), tr=tr, dep=dep,
                            raw=x[idx].astype(np.float32), bp=xc[idx], truth=truth[tidx],
                            flank=flank, nrem_h=nrem_h, fs=fs, nh=NH, h=H)
        out[v] = (int(tr.size), float(np.median(dep)))
    return nm, out


if __name__ == "__main__":
    work = sys.argv[1]
    names = sorted(os.path.basename(f)[:7] for f in glob.glob(os.path.join(work, "cache", "SC40*.npz")))
    for v in VARIANTS:
        os.makedirs(os.path.join(work, f"lb_arm_{v}"), exist_ok=True)
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as pool:
        res = dict(pool.map(build, [(n, work) for n in names], chunksize=1))
    for v in VARIANTS:
        print(v, "waves", sum(r[v][0] for r in res.values()),
              "median trough depth %.1f uV" % np.median([r[v][1] for r in res.values()]))
