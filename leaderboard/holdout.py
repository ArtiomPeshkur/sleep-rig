"""Untouched-subject check: train + tune on Sleep-EDF subjects 0-9, score once on subjects 10-19.

Subjects 10-19 were never used while designing any submission, so this is the clean test of
whether a gain on the 0-9 split benchmark is real or tuned to it.

    python -I leaderboard/holdout.py WORK_A/lb WORK_B/lb [--latency 55] [--only a,b]
"""
import argparse, glob, os, sys
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run  # noqa: E402
from interface import Context  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lb_train"); ap.add_argument("lb_test")
    ap.add_argument("--latency", type=int, default=55)
    ap.add_argument("--only", default="")
    ap.add_argument("--nproc", type=int, default=os.cpu_count())
    a = ap.parse_args()
    run.load_nights(a.lb_train); tr_n = sorted(run.NIGHTS)
    run.load_nights(a.lb_test); te_n = sorted(set(run.NIGHTS) - set(tr_n))
    subs = run.load_submissions(set(a.only.split(",")) if a.only else None)
    L = int(round(a.latency / 1000 * run.FS))
    ctx = Context(fs=run.FS, latency=L, horizon=int(run.NIGHTS[tr_n[0]]["h"]))
    res = {}
    with Pool(a.nproc) as pool:
        for name, est in subs.items():
            grid = list(est.param_grid(ctx))
            if est.trainable:
                est.fit(run.train_set(tr_n), ctx)
            c = dict(pool.map(run._sim_job, [(est, n, grid, ctx) for n in tr_n], chunksize=1))
            ib = int(np.argmax([run.evaluate(tr_n, {n: c[n][i] for n in tr_n})["hit"]
                                for i in range(len(grid))]))
            c = dict(pool.map(run._sim_job, [(est, n, [grid[ib]], ctx) for n in te_n], chunksize=1))
            plays = {n: c[n][0] for n in te_n}
            r = run.evaluate(te_n, plays)
            subj = sorted({n[3:5] for n in te_n})
            per = {s: run.evaluate([n for n in te_n if n[3:5] == s], plays)["hit"] for s in subj}
            res[name] = (r, per)
            print(f"{name}: {r['hit']:.1f}% within ±45°, clicked {r['fired']:.0f}%, "
                  f"on-target/h {r['on_target_h']:.0f}, mean err {r['mean_err']:.0f}°", flush=True)
    if "hybrid_flank_echt" in res:
        ref = res["hybrid_flank_echt"][1]
        rng = np.random.default_rng(0)
        for name, (r, per) in res.items():
            if name == "hybrid_flank_echt":
                continue
            d = np.array([per[s] - ref[s] for s in ref])
            bs = [rng.choice(d, d.size).mean() for _ in range(5000)]
            print(f"{name} - hybrid per subject: {d.mean():+.1f} pts, 95% bootstrap CI "
                  f"[{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}], "
                  f"better in {(d > 0).sum()}/{d.size} subjects")


if __name__ == "__main__":
    main()
