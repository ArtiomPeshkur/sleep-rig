"""Accuracy vs end-to-end latency (and latency jitter) for every leaderboard submission.

Reuses leaderboard/run.py unchanged (same arming, truth, metric). Two differences, both stated:
  * the SAME subject splits are used at every latency (the 55 ms split draw of run.py), so points
    on one curve are paired across latencies;
  * optional jitter: the estimator plans with the NOMINAL latency L, but each sound actually plays
    at  decision + max(d, L) + e,  e drawn per wave (fixed seed per night), clipped so it never
    plays before the decision sample. The estimator never sees e.

    python -I robustness/latency_sweep.py WORK/lb --latency 0,20,40,55,80,100,120,150 \
        --only kalman_oscillator,hybrid_flank_echt --nsplit 10 --jitter none --out robustness/x.csv
    --jitter gauss:20   (SD 20 ms)   |  uniform:50  (0..50 ms, minus its mean 25 ms: zero-mean)
"""
import argparse, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LB = os.path.join(os.path.dirname(HERE), "leaderboard")
sys.path.insert(0, LB)
import run  # noqa: E402
from interface import Context  # noqa: E402

JIT = ("none", 0.0)


def jitter_for(nm, k, L):
    kind, v = JIT
    if kind == "none":
        return np.zeros(k, int)
    rng = np.random.default_rng(zlib.crc32(nm.encode()))
    if kind == "gauss":
        e = rng.normal(0, v, k)
    else:                                   # uniform 0..v, zero-mean
        e = rng.uniform(0, v, k) - v / 2
    e = np.round(e / 1000 * run.FS).astype(int)
    return np.maximum(e, -L)


def _sim(args):
    est, nm, grid, ctx = args
    out = []
    for p in grid:
        play = run.simulate(est, run.NIGHTS[nm], p, ctx)
        j = jitter_for(nm, play.size, ctx.latency)
        out.append(np.where(play >= 0, play + j, -1))
    return nm, out


def score(name, est, Lms, sp, pool):
    L = int(round(Lms / 1000 * run.FS))
    H = int(run.NIGHTS[next(iter(run.NIGHTS))]["h"])
    ctx = Context(fs=run.FS, latency=L, horizon=H)
    grid = list(est.param_grid(ctx))
    rows = []
    if not est.trainable:
        cache = dict(pool.map(_sim, [(est, nm, grid, ctx) for nm in run.NIGHTS], chunksize=1))
    for s, (tr_n, te_n) in enumerate(sp):
        if est.trainable:
            est.fit(run.train_set(tr_n), ctx)
            cache = dict(pool.map(_sim, [(est, nm, grid, ctx) for nm in tr_n], chunksize=1))
        sc = [run.evaluate(tr_n, {n: cache[n][i] for n in tr_n})["hit"] for i in range(len(grid))]
        ib = int(np.argmax(sc))
        if est.trainable:
            cache.update(pool.map(_sim, [(est, nm, [grid[ib]], ctx) for nm in te_n]))
            r = run.evaluate(te_n, {n: cache[n][0] for n in te_n})
        else:
            r = run.evaluate(te_n, {n: cache[n][ib] for n in te_n})
        p = grid[ib]
        r.update(submission=name, latency_ms=Lms, split=s, jitter=f"{JIT[0]}:{JIT[1]:g}",
                 param=float(p) if np.ndim(p) == 0 else str(p))
        rows.append(r)
    return rows


def main():
    global JIT
    ap = argparse.ArgumentParser()
    ap.add_argument("lb_dir")
    ap.add_argument("--latency", default="0,20,40,55,80,100,120,150")
    ap.add_argument("--only", default="")
    ap.add_argument("--nsplit", type=int, default=10)
    ap.add_argument("--jitter", default="none")
    ap.add_argument("--nproc", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.jitter != "none":
        k, v = a.jitter.split(":")
        JIT = (k, float(v))
    run.load_nights(a.lb_dir)
    run.NSPLIT = a.nsplit
    sp = run.splits()[55]
    subs = run.load_submissions(set(a.only.split(",")) if a.only else None)
    rows = []
    with Pool(a.nproc) as pool:
        for name, est in subs.items():
            for Lms in [int(v) for v in a.latency.split(",")]:
                t = time.time()
                rows += score(name, est, Lms, sp, pool)
                g = pd.DataFrame(rows[-len(sp):])
                print(f"{name:22s} {Lms:4d} ms  jitter {a.jitter:12s} {g.hit.mean():5.1f} ± "
                      f"{g.hit.std():.1f}  clicked {g.fired.mean():4.0f}%  ({time.time()-t:.0f} s)",
                      flush=True)
                pd.DataFrame(rows).to_csv(a.out, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
