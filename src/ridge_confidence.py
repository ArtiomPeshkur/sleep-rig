"""Forecast-confidence wave selection (idea from ensemble weather forecasting / conformal
prediction: only act when the forecast is confident).

The ridge model outputs (cos, sin) of the phase at play time; the vector length |c| is a free
confidence (short = the model is unsure). Causal selection: keep a click if its |c| is >= the
running median of earlier clicks' |c| that night (all kept for the first 50). Compared at the
same dose with the same rule on trough depth and with a coin flip.
Target phase fixed at -10 deg (the value every all-ages split chose).

    python -I src/ridge_confidence.py LB_DIR [max_subject] [splits]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "leaderboard"), os.path.join(ROOT, "leaderboard", "submissions"), ROOT]
import run
from interface import Context, Waves, Obs
import ridge_forecast as R

lb = sys.argv[1]; maxs = int(sys.argv[2]) if len(sys.argv) > 2 else 19; nsp = int(sys.argv[3]) if len(sys.argv) > 3 else 5
run.load_nights(lb)
for k in [k for k in run.NIGHTS if int(k[3:5]) > maxs]:
    del run.NIGHTS[k]
NAMES = sorted(run.NIGHTS)
H = int(run.NIGHTS[NAMES[0]]["h"]); ctx = Context(fs=100.0, latency=6, horizon=H)
TARGET = np.deg2rad(-10.0)


def sim_conf(est, d):
    k = d["tr"].size; nh = int(d["nh"]); n = 100
    st = est.start(Waves(depth=d["dep"].copy(), k=k), TARGET, ctx)
    play = np.full(k, -1); conf = np.full(k, np.nan); active = np.ones(k, bool)
    for j in range(H):
        if not active.any():
            break
        wr = d["raw"][:, nh + j - n:nh + j].astype(np.float64); wb = d["bp"][:, nh + j - n:nh + j]
        st["flank"] |= wb[:, -1] >= st["thr"]
        i = np.nonzero(st["flank"] & active)[0]
        if not i.size:
            continue
        Z = (R.features(wr[i], wb[i], st["depth"][i], j, est.echt) - est.mu) / est.sd
        c = Z @ est.w + est.y0
        ph = np.arctan2(c[:, 1], c[:, 0])
        dd = (ph - TARGET + np.pi) % (2 * np.pi) - np.pi
        f = i[(dd >= 0) & (dd < np.pi / 2)]
        play[f] = j + ctx.latency; conf[f] = np.hypot(c[:, 0], c[:, 1])[(dd >= 0) & (dd < np.pi / 2)]
        active[f] = False
    return play, conf


def running_keep(v, warm=50):
    keep = np.ones(len(v), bool)
    for t in range(warm, len(v)):
        keep[t] = v[t] >= np.median(v[:t])
    return keep


rng = np.random.default_rng(0)
subj = sorted({n[3:5] for n in NAMES})
rows = []
for s in range(nsp):
    perm = rng.permutation(subj); tr_s = set(perm[:len(perm) // 2])
    tr = [n for n in NAMES if n[3:5] in tr_s]; te = [n for n in NAMES if n[3:5] not in tr_s]
    est = R.RidgePhase(); est.fit(run.train_set(tr), ctx)
    acc = {}
    for n in te:
        d = run.NIGHTS[n]
        play, conf = sim_conf(est, d)
        T = d["truth"]; ok = (play >= 0) & (play < T.shape[1])
        idx = np.nonzero(ok)[0]
        e = T[idx, play[ok]]; cf = conf[ok]; dep = -d["dep"][ok]
        sel = {"all": np.ones(e.size, bool), "confidence": running_keep(cf), "depth": running_keep(dep),
               "random": np.random.default_rng(s * 100 + int(n[3:5])).random(e.size) < 0.5}
        for k_, m in sel.items():
            a = acc.setdefault(k_, [0, 0, 0.0])
            a[0] += int((np.abs(e[m]) <= np.pi / 4).sum()); a[1] += int(m.sum()); a[2] += float(d["nrem_h"])
    for k_, (h, c, hr) in acc.items():
        rows.append(dict(split=s, select=k_, hit=100 * h / c, clicks_h=c / hr, on_target_h=h / hr))
    print("split", s, flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.environ.get("OUT", "/tmp/ridge_conf.csv"), index=False)
print(df.groupby("select").agg(hit=("hit", "mean"), sd=("hit", "std"), dose=("clicks_h", "mean"), ot=("on_target_h", "mean")).round(1))
pv = df.pivot(index="split", columns="select", values="hit")
d = pv["confidence"] - pv["depth"]; print("confidence - depth:", round(d.mean(), 2), round(d.std(), 2), int((d > 0).sum()), "/", len(d))
