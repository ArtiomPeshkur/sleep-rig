import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
waves, cache = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], waves]
import score as S
import edm

L = 6
names = sorted(S.W)
tabs = {n: edm.wave_table(n, cache, waves) for n in names}


def predict(n, lib_names, mode, k=16):
    t = tabs[n]
    Vl = np.concatenate([tabs[m]["V"] for m in lib_names]); yl = np.concatenate([tabs[m]["peak"] for m in lib_names])
    g = ~np.isnan(yl); Vl, yl = Vl[g], yl[g]
    p = edm.simplex(t["V"], Vl, yl, k)
    if mode == "night":
        y = t["peak"]
        for i in range(len(p)):
            past = np.nonzero(~np.isnan(y[:i]))[0]
            # only waves whose peak (and so hindsight) was already in the past: all earlier waves qualify
            if past.size >= 50:
                p[i] = edm.simplex(t["V"][i:i + 1], t["V"][past], y[past], k)[0]
    return p


def score_night(n, p, b):
    t = tabs[n]
    c = t["f"] + np.maximum(np.round(p + b), L).astype(int)
    ok = c < t["T"].shape[1]
    e = t["T"][np.nonzero(ok)[0], c[ok]]
    return e


rng = np.random.default_rng(0)
rows = []
for s in range(20):
    perm = rng.permutation(S.SUBJ)
    tr = [n for n in names if n[3:5] in set(perm[:5])]
    te = [n for n in names if n[3:5] in set(perm[5:])]
    for mode in ("train", "night"):
        # tune bias on train nights (library = the other train nights for 'train')
        ptr = {n: predict(n, [m for m in tr if m != n], mode) for n in tr}
        bs = np.arange(-20, 21, 2)
        hit = [np.mean(np.abs(np.concatenate([score_night(n, ptr[n], b) for n in tr])) <= np.pi / 4) for b in bs]
        b = bs[int(np.argmax(hit))]
        e = np.concatenate([score_night(n, predict(n, tr, mode), b) for n in te])
        hrs = sum(tabs[n]["nrem_h"] for n in te); arms = sum(tabs[n]["n_arm"] for n in te)
        h = np.abs(e) <= np.pi / 4
        rows.append(dict(split=s, method=f"edm_{mode}", hit=100 * h.mean(), on_target_h=h.sum() / hrs, fired=100 * e.size / arms))
    for m in ("flank", "hyb_cross_100"):
        g = S.grid(m, L)
        pb = g[int(np.argmax([S.evaluate(tr, m, p, L)["hit"] for p in g]))]
        r = S.evaluate(te, m, pb, L)
        rows.append(dict(split=s, method=m, hit=r["hit"], on_target_h=r["on_target_h"], fired=r["fired"]))
    print(s, flush=True)
df = pd.DataFrame(rows); df.to_csv("/home/user/run_all/edm.csv", index=False)
print(df.groupby("method").agg(hit=("hit", "mean"), sd=("hit", "std"), ot=("on_target_h", "mean"), fired=("fired", "mean")).round(1))
pv = df.pivot(index="split", columns="method", values="hit")
for m in ("edm_train", "edm_night"):
    d = pv[m] - pv["hyb_cross_100"]; print(m, "vs hybrid", round(d.mean(), 2), round(d.std(), 2), int((d > 0).sum()))
