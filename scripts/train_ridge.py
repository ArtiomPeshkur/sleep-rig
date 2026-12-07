"""Fit the slowphase ridge phase model on prepared leaderboard nights and save it as .npz.

    python -I scripts/train_ridge.py WORK/lb slowphase/models/ridge_sleepedf_fpzcz_100hz_55ms.npz --latency 55

Same model and features as leaderboard/submissions/ridge_forecast.py (fit on ALL given nights).
The latency is baked into the labels (true phase at decision + latency), so refit for yours.
"""
import argparse, glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "leaderboard"))
sys.path.insert(0, os.path.join(HERE, "..", "leaderboard", "submissions"))
sys.path.insert(0, os.path.join(HERE, ".."))
from interface import Context, TrainWave  # noqa: E402
import ridge_forecast as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("lb_dir"); ap.add_argument("out")
ap.add_argument("--latency", type=float, default=55.0)
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.lb_dir, "*.npz")))
fs = float(np.load(files[0])["fs"])
H = int(np.load(files[0])["h"])
ctx = Context(fs=fs, latency=int(round(a.latency / 1000 * fs)), horizon=H)
est = R.RidgePhase()
est.echt = R.ECHT(fs, 100)


def rows(f):
    """Same rows/labels as RidgePhase.fit, one night at a time (whole-set stacking needs >15 GB)."""
    d = np.load(f)
    t = TrainWave(depth=d["dep"], raw=d["raw"].astype(np.float64), bp=d["bp"], truth=d["truth"],
                  nh=int(d["nh"]), fs=fs)
    n, L = int(round(est.history_s * fs)), ctx.latency
    nh = t.nh
    seg = t.bp[:, nh - 1: nh - 1 + H]
    ok = seg >= R.RISE * np.abs(t.depth)[:, None]
    fl = np.where(ok.any(1), ok.argmax(1), -1)
    X, Y = [], []
    for off in range(0, R.SPAN, R.STRIDE):
        i = np.nonzero((fl >= 0) & (fl + off < H))[0]
        j = fl[i] + off
        cols = (nh - 1 + j)[:, None] + np.arange(-n + 1, 1)[None, :]
        X.append(R.features(t.raw[i[:, None], cols], t.bp[i[:, None], cols], t.depth[i], j, est.echt))
        ph = t.truth[i, j + L]
        Y.append(np.column_stack([np.cos(ph), np.sin(ph)]))
    return np.vstack(X), np.vstack(Y)


# pass 1: means / SDs (population SD, as in RidgePhase.fit)
N, sx, sxx, sy = 0, 0.0, 0.0, 0.0
for f in files:
    X, Y = rows(f)
    N += len(X); sx = sx + X.sum(0); sxx = sxx + (X ** 2).sum(0); sy = sy + Y.sum(0)
mu = sx / N
sd = np.sqrt(np.maximum(sxx / N - mu ** 2, 0)) + 1e-9
y0 = sy / N
# pass 2: normal equations
G, b = 0.0, 0.0
for f in files:
    X, Y = rows(f)
    Z = (X - mu) / sd
    G = G + Z.T @ Z; b = b + Z.T @ (Y - y0)
est.mu, est.sd, est.y0 = mu, sd, y0
est.w = np.linalg.solve(G + R.ALPHA * np.eye(G.shape[0]), b)
print("rows", N)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez(a.out, mu=est.mu, sd=est.sd, w=est.w, y0=est.y0, fs=fs, latency_samples=ctx.latency,
         n_bp=R.N_BP, n_raw=R.N_RAW, rise=R.RISE, echt_win=100, alpha=R.ALPHA,
         nights=np.array([os.path.basename(f)[:7] for f in files]))
print(f"fit on {len(files)} nights, saved {a.out}")
