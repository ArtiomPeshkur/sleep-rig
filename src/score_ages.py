"""All-ages run: tune on train subjects, score held-out subjects, break down by age."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], sys.argv[1]] + sys.argv[2:]
import score as S

ages = pd.read_excel(sys.argv[2])
AGE = {(int(r.subject)): int(r.age) for r in ages.itertuples()}
BIN = lambda a: "<=40" if a <= 40 else "41-60" if a <= 60 else "61-80" if a <= 80 else "81+"
methods = os.environ.get("METHODS", "fixed,flank,echt100,hyb_cross_100,hyb_sched_150").split(",")
L = int(os.environ.get("LAT_MS", "55")) * S.FS // 1000
subj = sorted({n[3:5] for n in S.W})
rng = np.random.default_rng(0)
rows = []
for s in range(int(os.environ.get("SPLITS", "10"))):
    perm = rng.permutation(subj)
    half = len(perm) // 2
    tr = [n for n in S.W if n[3:5] in set(perm[:half])]
    te = [n for n in S.W if n[3:5] in set(perm[half:])]
    for m in methods:
        g = S.grid(m, L)
        pb = g[int(np.argmax([S.evaluate(tr, m, p, L)["hit"] for p in g]))]
        r = S.evaluate(te, m, pb, L); r.update(method=m, split=s, group="all", param=float(pb)); rows.append(r)
        for b in ["<=40", "41-60", "61-80", "81+"]:
            nb = [n for n in te if BIN(AGE[int(n[3:5])]) == b]
            if nb:
                r = S.evaluate(nb, m, pb, L); r.update(method=m, split=s, group=b, param=float(pb)); rows.append(r)
df = pd.DataFrame(rows); df.to_csv(sys.argv[3], index=False)
print(df.groupby(["group", "method"]).agg(hit=("hit", "mean"), sd=("hit", "std"), fired=("fired", "mean"),
      ot=("on_target_h", "mean")).round(1).to_string())
