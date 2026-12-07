"""LIGO-style template matching used to SELECT waves (not to time them).

Each armed wave's match score = best normalised correlation, over a bank of 25 stretched
copies of the training subjects' mean slow wave, from 0.4 s before the trough to the flank.
Causal selection: keep a wave if its score is >= the running median of earlier waves that
night (keep all for the first 50). Compared at equal dose with the same rule on trough depth
and on a coin flip. Timing for every arm: the hybrid (flank + ecHT crossing).
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
waves, cache, xls, out = sys.argv[1:5]
sys.argv = [sys.argv[0], waves]
import score as S
import template_bank as TB

L = 6
ages = pd.read_excel(xls); AGE = {int(r.subject): int(r.age) for r in ages.itertuples()}
BIN = lambda a: "<=60" if a <= 60 else "61+"
names = sorted(S.W)
tabs = {n: TB.night_segments(n, cache, waves) for n in names}


def match_scores(tab, B):
    seg, f = tab["seg"], tab["f"]
    r = np.empty(len(f))
    for i in range(len(f)):
        n = TB.PRE + f[i] + 1
        x = seg[i, :n] - seg[i, :n].mean()
        Bk = B[:, :n] - B[:, :n].mean(1, keepdims=True)
        r[i] = np.max((Bk @ x) / (np.linalg.norm(Bk, axis=1) * np.linalg.norm(x) + 1e-9))
    return r


def running_keep(v, warm=50):
    keep = np.ones(len(v), bool)
    for i in range(warm, len(v)):
        keep[i] = v[i] >= np.median(v[:i])
    return keep


rng = np.random.default_rng(0)
subj = sorted({n[3:5] for n in names})
rows = []
for s in range(int(os.environ.get("SPLITS", "10"))):
    perm = rng.permutation(subj); half = len(perm) // 2
    tr = [n for n in names if n[3:5] in set(perm[:half])]
    te = [n for n in names if n[3:5] in set(perm[half:])]
    tmpl, _ = TB.build_template([tabs[n] for n in tr]); B = TB.bank(tmpl)
    g = S.grid("hyb_cross_100", L)
    pb = g[int(np.argmax([S.evaluate(tr, "hyb_cross_100", p, L)["hit"] for p in g]))]
    acc = {}
    for n in te:
        d = S.W[n]
        c = S.clicks(d, "hyb_cross_100", pb, L)
        ok = (d["flank"] >= 0) & (d["tr"] - TB.PRE - 1 > 0)  # same rows as tabs[n]
        cc = c[ok]
        T = d["truth"][ok]
        fired = (cc >= 0) & (cc < T.shape[1])
        err = np.full(len(cc), np.nan)
        err[fired] = T[np.nonzero(fired)[0], cc[fired]]
        r = match_scores(tabs[n], B)
        dep = -d["dep"][ok]
        sel = {"all": np.ones(len(cc), bool), "template": running_keep(r), "depth": running_keep(dep),
               "random": np.random.default_rng(s * 1000 + int(n[3:5])).random(len(cc)) < 0.5}
        grp = BIN(AGE[int(n[3:5])])
        for k, m in sel.items():
            e = err[m & fired]
            for G in ("all", grp):
                a = acc.setdefault((G, k), [0, 0, 0.0])
                a[0] += np.sum(np.abs(e) <= np.pi / 4); a[1] += e.size
        for G in ("all", grp):
            for k in sel:
                acc[(G, k)][2] += tabs[n]["nrem_h"]
    for (G, k), (h, nc, hrs) in acc.items():
        rows.append(dict(split=s, group=G, select=k, hit=100 * h / nc, clicks_h=nc / hrs, on_target_h=h / hrs))
    print(s, flush=True)
df = pd.DataFrame(rows); df.to_csv(out, index=False)
print(df.groupby(["group", "select"]).agg(hit=("hit", "mean"), sd=("hit", "std"), dose=("clicks_h", "mean"),
                                          ot=("on_target_h", "mean")).round(1).to_string())
pv = df.pivot_table(index=["group", "split"], columns="select", values="hit")
d = pv["template"] - pv["depth"]
print("template - depth:", d.groupby(level=0).agg(["mean", "std", lambda x: int((x > 0).sum())]).round(2).to_string())
