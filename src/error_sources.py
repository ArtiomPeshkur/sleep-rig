"""Where does the Kalman tracker's remaining ~21% miss rate come from? (subjects in LB_DIR)

1. Truth ambiguity. The benchmark truth is one choice (0.5-2 Hz, 2nd-order zero-phase
   Butterworth + Hilbert). For each armed wave that the rising flank arms, an ORACLE clicks
   exactly when the benchmark truth crosses the peak (phase 0); we then ask what phase that same
   moment has under other reasonable truths. If equally defensible truths disagree with each
   other on X% of waves, no causal method can score much above ~(100 - X)% on either.
2. Kalman misses broken down by trough depth (quartile within night), stage (N2 vs N3), wave
   period (benchmark-truth trough-to-peak time), early vs late.

Kalman target is fixed at -30 deg (the value every all-ages split chose) so no tuning is needed.

    python -I src/error_sources.py LB_DIR CACHE_DIR
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "leaderboard"), os.path.join(ROOT, "leaderboard", "submissions"), ROOT]
import run
from interface import Context, Waves, Obs
import kalman_oscillator as KO

lb, cache = sys.argv[1:3]
run.load_nights(lb)
NAMES = sorted(run.NIGHTS)
H = int(run.NIGHTS[NAMES[0]]["h"]); L = 6
ctx = Context(fs=100.0, latency=L, horizon=H)
TGT = np.deg2rad(-30.0)
TRUTHS = {"0.5-2 Hz o2 (benchmark)": (0.5, 2.0, 2), "0.5-2 Hz o4": (0.5, 2.0, 4),
          "0.3-4 Hz o2": (0.3, 4.0, 2), "0.16-1.25 Hz o2 (SO band)": (0.16, 1.25, 2),
          "0.5-4 Hz o2 (Luna SO)": (0.5, 4.0, 2)}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


rows, orc = [], []
for nm in NAMES:
    d = run.NIGHTS[nm]
    est = KO.ESTIMATOR
    play = run.simulate(est, d, TGT, ctx)
    c = np.load(os.path.join(cache, nm + ".npz"))
    x, fs, stage = c["x"].astype(np.float64), float(c["fs"]), c["stage"]
    ph = {}
    for k_, (lo, hi, o) in TRUTHS.items():
        sos = butter(o, [lo, hi], btype="band", fs=fs, output="sos")
        ph[k_] = np.angle(hilbert(sosfiltfilt(sos, x)))
    tr = d["tr"]; T = d["truth"]
    # oracle click: first sample after the flank (bp >= 0.5|depth|) where benchmark truth crosses 0
    nh = int(d["nh"]); seg = d["bp"][:, nh - 1: nh - 1 + H]
    ok = seg >= 0.5 * np.abs(d["dep"])[:, None]
    fl = np.where(ok.any(1), ok.argmax(1), -1)
    for i in np.nonzero(fl >= 0)[0]:
        t = T[i, fl[i]:]
        cr = np.nonzero((t[:-1] < 0) & (t[1:] >= 0))[0]
        if cr.size:
            s = tr[i] + fl[i] + cr[0] + 1
            orc.append({k_: ph[k_][s] for k_ in TRUTHS})
    # Kalman click errors with descriptors
    v = (play >= 0) & (play < T.shape[1])
    i = np.nonzero(v)[0]
    e = T[i, play[v]]
    pk = np.array([np.argmax((T[w, :-1] < 0) & (T[w, 1:] >= 0)) + 1 for w in i])   # trough->peak samples
    dq = pd.qcut(-d["dep"], 4, labels=False)[i]
    st = stage[tr[i]]
    for w, ee, p_, q, s_, pl in zip(i, e, pk, dq, st, play[v]):
        rows.append(dict(night=nm, err=ee, depth_q=int(q), stage="N3" if s_ == 3 else "N2",
                         period_s=2 * p_ / 100.0, alt={k_: ph[k_][tr[w] + pl] for k_ in TRUTHS}))
    print(nm, flush=True)

O = pd.DataFrame(orc)
print("\n## Oracle clicks at the benchmark peak: % within ±45° under each truth")
for k_ in TRUTHS:
    print(f"{k_}: {100 * np.mean(np.abs(O[k_]) <= np.pi / 4):.1f}%  (mean {np.degrees(np.angle(np.exp(1j * O[k_]).mean())):+.0f} deg)")
D = pd.DataFrame(rows)
D["hit"] = np.abs(D.err) <= np.pi / 4
print("\n## Kalman (-30 deg target) clicks scored under each truth")
for k_ in TRUTHS:
    a = np.array([r[k_] for r in D.alt])
    print(f"{k_}: {100 * np.mean(np.abs(a) <= np.pi / 4):.1f}%")
print(f"\nKalman misses: {100 * (~D.hit).mean():.1f}% of clicks; early (err < -45) {100 * (D.err < -np.pi / 4).mean():.1f}%, late (> +45) {100 * (D.err > np.pi / 4).mean():.1f}%")
D["period_bin"] = pd.cut(D.period_s, [0, 0.8, 1.0, 1.25, 1.6, 10])
for col in ["depth_q", "stage", "period_bin"]:
    g = D.groupby(col, observed=True).agg(hit=("hit", "mean"), n=("hit", "size"))
    g["hit"] = (100 * g.hit).round(1); g["share"] = (100 * g.n / len(D)).round(1)
    print(f"\n### by {col}\n{g.to_string()}")
out = os.path.join(ROOT, "results", "error_sources_s0-9.csv")
D.drop(columns="alt").assign(**{k_: [r[k_] for r in D.alt] for k_ in TRUTHS}).to_csv(out, index=False, float_format="%.4f")
O.to_csv(out.replace(".csv", "_oracle.csv"), index=False, float_format="%.4f")
