"""Two questions about the Kalman tracker a reviewer will ask, on subjects 0-9, 20 splits, 55 ms.

1. Latency jitter. Real Bluetooth EEG + audio does not have a fixed 55 ms delay. The estimator
   still assumes 55 ms; the sound actually plays at click + 55 ms + e, e ~ N(0, sd), rounded to
   samples, clipped so it never plays before the click. Target tuned on training subjects under
   the same jitter (you can measure your jitter SD, not each packet's). sd = 0, 10, 20, 40 ms.
   Same for the hybrid and the rising flank (non-trainable, so fast).
2. Confidence gating ("predict which waves are worth clicking"). At each Kalman click, the
   play-time slow-oscillator amplitude |z| and the slow-state variance P00 are free confidence
   signals. Causal rule as in ridge_confidence.py: keep a click if its value is >= (or <= for
   variance) the running median of earlier clicks that night; all kept for the first 50.
   Compared with trough depth and a coin flip at the same dose.

    python -I src/kalman_jitter_gate.py LB_DIR
"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "leaderboard"), os.path.join(ROOT, "leaderboard", "submissions"), ROOT]
import run
from interface import Context, Waves, Obs
import kalman_oscillator as KO
import hybrid_flank_echt as HY
import flank as FL

run.load_nights(sys.argv[1])
NAMES = sorted(run.NIGHTS)
H = int(run.NIGHTS[NAMES[0]]["h"]); L = 6
ctx = Context(fs=100.0, latency=L, horizon=H)
SDS = [0, 10, 20, 40]


def sim(est, d, p, record=False):
    """run.simulate, plus (for Kalman) amplitude and variance at the click."""
    k = d["tr"].size; nh = int(d["nh"]); n = int(round(est.history_s * 100))
    st = est.start(Waves(depth=d["dep"].copy(), k=k), p, ctx)
    play = np.full(k, -1); amp = np.full(k, np.nan); var = np.full(k, np.nan)
    active = np.ones(k, bool)
    for j in range(H):
        if not active.any():
            break
        wr = d["raw"][:, nh + j - n:nh + j].astype(np.float64); wb = d["bp"][:, nh + j - n:nh + j].copy()
        dec = np.asarray(est.step(Obs(j=j, raw=wr, bp=wb, active=active.copy(), ctx=ctx), st, p))
        fire = active & (dec >= 0)
        play[fire] = j + np.maximum(dec[fire], L)
        if record:
            z = st["x"][fire, :2] @ est.Lrot.T
            amp[fire] = np.hypot(z[:, 0], z[:, 1]); var[fire] = st["P"][fire, 0, 0]
        active &= ~fire
    return play, amp, var


def errs(names, plays, sd, seed):
    rng = np.random.default_rng(seed)
    out = []
    for nm in names:
        c = plays[nm].copy(); T = run.NIGHTS[nm]["truth"]
        if sd:
            jit = np.round(rng.normal(0, sd / 10.0, c.size)).astype(int)
            c = np.where(c >= 0, np.maximum(c + jit, c - L), c)
        ok = (c >= 0) & (c < T.shape[1])
        out.append(T[np.nonzero(ok)[0], c[ok]])
    e = np.concatenate(out)
    return 100 * np.mean(np.abs(e) <= np.pi / 4)


def running_keep(v, warm=50, low=False):
    keep = np.ones(len(v), bool)
    for t in range(warm, len(v)):
        m = np.median(v[:t]); keep[t] = v[t] <= m if low else v[t] >= m
    return keep


sp = run.splits()[55]
rows = []
ests = {"kalman_oscillator": KO.ESTIMATOR, "hybrid_flank_echt": HY.ESTIMATOR, "flank": FL.ESTIMATOR}
cache = {}
for name, est in ests.items():
    grid = list(est.param_grid(ctx))
    cache[name] = {nm: [sim(est, run.NIGHTS[nm], p, record=(name == "kalman_oscillator")) for p in grid]
                   for nm in NAMES}
    print("simulated", name, flush=True)
    for sd in SDS:
        for s, (tr, te) in enumerate(sp):
            sc = [errs(tr, {n: cache[name][n][i][0] for n in tr}, sd, 1000 + s) for i in range(len(grid))]
            ib = int(np.argmax(sc))
            rows.append(dict(analysis="jitter", method=name, sd_ms=sd, split=s,
                             hit=errs(te, {n: cache[name][n][ib][0] for n in te}, sd, 2000 + s)))

# gating, Kalman, target tuned per split without gating
grid = list(KO.ESTIMATOR.param_grid(ctx))
for s, (tr, te) in enumerate(sp):
    sc = [errs(tr, {n: cache["kalman_oscillator"][n][i][0] for n in tr}, 0, 0) for i in range(len(grid))]
    ib = int(np.argmax(sc))
    acc = {}
    for n in te:
        d = run.NIGHTS[n]; play, amp, var = cache["kalman_oscillator"][n][ib]
        T = d["truth"]; ok = (play >= 0) & (play < T.shape[1])
        e = T[np.nonzero(ok)[0], play[ok]]
        sel = {"all": np.ones(e.size, bool), "amplitude": running_keep(amp[ok]),
               "variance": running_keep(var[ok], low=True), "depth": running_keep(-d["dep"][ok]),
               "random": np.random.default_rng(s * 100 + int(n[3:5])).random(e.size) < 0.5}
        for k_, m in sel.items():
            a = acc.setdefault(k_, [0, 0, 0.0])
            a[0] += int((np.abs(e[m]) <= np.pi / 4).sum()); a[1] += int(m.sum()); a[2] += float(d["nrem_h"])
    for k_, (h, c, hr) in acc.items():
        rows.append(dict(analysis="gate", method=k_, split=s, hit=100 * h / c, clicks_h=c / hr, on_target_h=h / hr))

df = pd.DataFrame(rows)
out = os.path.join(ROOT, "results", "kalman_jitter_gate.csv")
df.to_csv(out, index=False, float_format="%.3f")
j = df[df.analysis == "jitter"].groupby(["method", "sd_ms"]).hit.agg(["mean", "std"]).round(1)
print(j.to_string())
g = df[df.analysis == "gate"].groupby("method")[["hit", "clicks_h", "on_target_h"]].mean().round(1)
print(g.to_string())
