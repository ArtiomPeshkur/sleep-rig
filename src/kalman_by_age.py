"""Kalman tracker (target -30 deg, the value all 10 all-ages splits chose) by age band, 55 ms.
    python -I src/kalman_by_age.py LB_DIR SC-subjects.xls OUT.csv"""
import os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "leaderboard"), os.path.join(ROOT, "leaderboard", "submissions")]
import run
from interface import Context
import kalman_oscillator as K
import hybrid_flank_echt as HY

run.load_nights(sys.argv[1])
ctx = Context(fs=100.0, latency=6, horizon=int(next(iter(run.NIGHTS.values()))["h"]))


def job(n):
    d = run.NIGHTS[n]; out = {}
    for name, est, p in (("kalman", K.ESTIMATOR, np.deg2rad(-30.0)), ("hybrid", HY.ESTIMATOR, np.deg2rad(-40.0))):
        play = run.simulate(est, d, p, ctx)
        T = d["truth"]; ok = (play >= 0) & (play < T.shape[1])
        e = T[np.nonzero(ok)[0], play[ok]]
        out[name] = (int((np.abs(e) <= np.pi / 4).sum()), int(e.size), play.size)
    return n, out, float(d["nrem_h"])


if __name__ == "__main__":
    ages = pd.read_excel(sys.argv[2]); AGE = {int(r.subject): int(r.age) for r in ages.itertuples()}
    with Pool(4) as pool:
        res = pool.map(job, sorted(run.NIGHTS), chunksize=1)
    rows = []
    for n, out, h in res:
        for m, (hit, clk, arm) in out.items():
            rows.append(dict(night=n, age=AGE[int(n[3:5])], method=m, hits=hit, clicks=clk, armed=arm, nrem_h=h))
    df = pd.DataFrame(rows); df.to_csv(sys.argv[3], index=False)
    df["band"] = pd.cut(df.age, [0, 40, 60, 80, 120], labels=["<=40", "41-60", "61-80", "81+"])
    g = df.groupby(["band", "method"], observed=True)[["hits", "clicks", "armed", "nrem_h"]].sum()
    g["pct"] = 100 * g.hits / g.clicks; g["on_target_h"] = g.hits / g.nrem_h; g["clicked"] = 100 * g.clicks / g.armed
    print(g[["pct", "on_target_h", "clicked"]].round(1).to_string())
