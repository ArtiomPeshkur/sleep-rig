import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
waves, cache, xls, out = sys.argv[1:5]
sys.argv = [sys.argv[0], waves]
import score as S
import template_bank as TB

L = 6
ages = pd.read_excel(xls); AGE = {int(r.subject): int(r.age) for r in ages.itertuples()}
BIN = lambda a: "<=40" if a <= 40 else "41-60" if a <= 60 else "61-80" if a <= 80 else "81+"
names = sorted(S.W)
tabs = {n: TB.night_segments(n, cache, waves) for n in names}
print("loaded", flush=True)


def errs(tab, pred, b):
    c = np.maximum(np.round(pred + b), tab["f"] + L).astype(int)
    ok = c < tab["T"].shape[1]
    return tab["T"][np.nonzero(ok)[0], c[ok]]


def summ(ns, preds, b):
    e = [errs(tabs[n], preds[n], b) for n in ns]
    e = np.concatenate(e); h = np.abs(e) <= np.pi / 4
    return 100 * h.mean(), h.sum() / sum(tabs[n]["nrem_h"] for n in ns)


rng = np.random.default_rng(0)
subj = sorted({n[3:5] for n in names})
rows = []
for s in range(int(os.environ.get("SPLITS", "10"))):
    perm = rng.permutation(subj); half = len(perm) // 2
    tr = [n for n in names if n[3:5] in set(perm[:half])]
    te = [n for n in names if n[3:5] in set(perm[half:])]
    tmpl, tpk = TB.build_template([tabs[n] for n in tr]); B = TB.bank(tmpl)
    ptr = {n: TB.predict(tabs[n], B, tpk) for n in tr}
    bs = np.arange(-30, 31, 2)
    b = bs[int(np.argmax([summ(tr, ptr, b)[0] for b in bs]))]
    pte = {n: TB.predict(tabs[n], B, tpk) for n in te}
    g = S.grid("hyb_cross_100", L)
    pb = g[int(np.argmax([S.evaluate(tr, "hyb_cross_100", p, L)["hit"] for p in g]))]
    for grp in ["all", "<=40", "41-60", "61-80", "81+"]:
        ns = te if grp == "all" else [n for n in te if BIN(AGE[int(n[3:5])]) == grp]
        if not ns:
            continue
        h, ot = summ(ns, pte, b)
        rows.append(dict(split=s, group=grp, method="template_bank", hit=h, on_target_h=ot))
        r = S.evaluate(ns, "hyb_cross_100", pb, L)
        rows.append(dict(split=s, group=grp, method="hyb_cross_100", hit=r["hit"], on_target_h=r["on_target_h"]))
    print(s, flush=True)
df = pd.DataFrame(rows); df.to_csv(out, index=False)
print(df.groupby(["group", "method"]).agg(hit=("hit", "mean"), sd=("hit", "std"), ot=("on_target_h", "mean")).round(1).to_string())
