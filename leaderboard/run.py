"""Score every submission in leaderboard/submissions/ on the v0 benchmark.

Same data, arming, ground truth, splits (numpy default_rng(0), 20 random 5/5 subject splits per
latency, drawn in the order 0, 55, 100 ms as in src/score.py) and metric as src/score.py.

    python -I leaderboard/run.py WORK_DIR/lb [--latency 55] [--only a,b] [--nproc 4]

Writes leaderboard/results.csv (one row per submission x latency) and
leaderboard/results_splits.csv (one row per submission x latency x split); prints a markdown table.
"""
import argparse, glob, importlib.util, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)            # submissions may `from slowphase import ECHT`
from interface import Context, Waves, Obs, TrainWave  # noqa: E402

FS = 100
LATENCIES_MS = (0, 55, 100)         # split draw order of src/score.py
NSPLIT = 20
REFERENCE = "hybrid_flank_echt"     # "better than reference in n/20 splits" column
MAX_HIST_S = 10.0
SUSPICIOUS = ("np.load", "open(", "sedf", "npz", "/data", "pickle", "glob")

NIGHTS = {}


def load_nights(lb_dir):
    for f in sorted(glob.glob(os.path.join(lb_dir, "SC4*.npz"))):
        d = dict(np.load(f))
        NIGHTS[os.path.basename(f)[:7]] = d


def load_submissions(only=None):
    subs = {}
    for f in sorted(glob.glob(os.path.join(HERE, "submissions", "*.py"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if name.startswith("_") or (only and name not in only):
            continue
        src = open(f).read()
        bad = [s for s in SUSPICIOUS if s in src]
        if bad:
            print(f"WARNING {name}: source mentions {bad}; submissions must not read data "
                  "themselves (maintainers review this by hand)", file=sys.stderr)
        modname = "lb_sub_" + name
        spec = importlib.util.spec_from_file_location(modname, f)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
        est = mod.ESTIMATOR
        assert 0 < est.history_s <= MAX_HIST_S, f"{name}: history_s must be in (0, {MAX_HIST_S}]"
        subs[name] = est
    return subs


def simulate(est, d, p, ctx):
    """Run one estimator causally over one night's armed waves. Returns the PLAY offset after the
    trough per wave (samples), -1 = no click. Windows are fresh read-only copies ending now."""
    k = d["tr"].size
    nh, H = int(d["nh"]), ctx.horizon
    n = int(round(est.history_s * ctx.fs))
    raw, bp = d["raw"], d["bp"]
    state = est.start(Waves(depth=d["dep"].copy(), k=k), p, ctx)
    play = np.full(k, -1)
    active = np.ones(k, bool)
    for j in range(H):
        if not active.any():
            break
        a, b = nh + j - n, nh + j          # columns of samples trough+j-n+1 .. trough+j
        wr = raw[:, a:b].astype(np.float64)
        wb = bp[:, a:b].copy()
        wr.flags.writeable = False
        wb.flags.writeable = False
        dec = np.asarray(est.step(Obs(j=j, raw=wr, bp=wb, active=active.copy(), ctx=ctx), state, p))
        if dec.shape != (k,):
            raise ValueError(f"{est.name}: step must return shape ({k},), got {dec.shape}")
        fire = active & (dec >= 0)
        play[fire] = j + np.maximum(np.round(dec[fire]).astype(int), ctx.latency)
        active &= ~fire
    return play


def evaluate(names, plays):
    """Identical to src/score.py:evaluate given each wave's click (play) offset."""
    err, n_arm, hrs = [], 0, 0.0
    for nm in names:
        c, T = plays[nm], NIGHTS[nm]["truth"]
        ok = (c >= 0) & (c < T.shape[1])
        err.append(T[np.nonzero(ok)[0], c[ok]])
        n_arm += c.size
        hrs += float(NIGHTS[nm]["nrem_h"])
    e = np.concatenate(err)
    z = np.exp(1j * e).mean()
    hit = np.abs(e) <= np.pi / 4
    return dict(hit=hit.mean() * 100, fired=e.size / n_arm * 100, on_target_h=hit.sum() / hrs,
                mean_err=np.degrees(np.angle(z)), R=abs(z))


def _sim_job(args):
    est, nm, grid, ctx = args
    return nm, [simulate(est, NIGHTS[nm], p, ctx) for p in grid]


def train_set(names):
    return [TrainWave(depth=NIGHTS[n]["dep"], raw=NIGHTS[n]["raw"].astype(np.float64),
                      bp=NIGHTS[n]["bp"], truth=NIGHTS[n]["truth"], nh=int(NIGHTS[n]["nh"]),
                      fs=FS) for n in names]


def splits():
    rng = np.random.default_rng(0)
    subj = sorted({k[3:5] for k in NIGHTS})
    out = {}
    for Lms in LATENCIES_MS:
        out[Lms] = []
        for _ in range(NSPLIT):
            perm = rng.permutation(subj)
            tr_s = set(perm[:len(perm) // 2])   # 5/5 for subjects 0-9
            out[Lms].append(([n for n in NIGHTS if n[3:5] in tr_s],
                             [n for n in NIGHTS if n[3:5] not in tr_s]))
    return out


def score_one(name, est, Lms, sp, pool):
    L = int(round(Lms / 1000 * FS))
    H = int(NIGHTS[next(iter(NIGHTS))]["h"])
    ctx = Context(fs=FS, latency=L, horizon=H)
    grid = list(est.param_grid(ctx))
    rows = []
    if not est.trainable:   # clicks depend only on (night, p): simulate once, reuse for all splits
        cache = dict(pool.map(_sim_job, [(est, nm, grid, ctx) for nm in NIGHTS], chunksize=1))
    for s, (tr_n, te_n) in enumerate(sp):
        if est.trainable:
            est.fit(train_set(tr_n), ctx)
            cache = dict(pool.map(_sim_job, [(est, nm, grid, ctx) for nm in tr_n], chunksize=1))
        sc = [evaluate(tr_n, {n: cache[n][i] for n in tr_n})["hit"] for i in range(len(grid))]
        ib = int(np.argmax(sc))
        if est.trainable:
            cache.update(pool.map(_sim_job, [(est, nm, [grid[ib]], ctx) for nm in te_n]))
            r = evaluate(te_n, {n: cache[n][0] for n in te_n})
        else:
            r = evaluate(te_n, {n: cache[n][ib] for n in te_n})
        p = grid[ib]
        r.update(submission=name, latency_ms=Lms, split=s,
                 param=float(p) if np.ndim(p) == 0 else str(p))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lb_dir")
    ap.add_argument("--latency", default="55", help="comma list of 0,55,100")
    ap.add_argument("--only", default="", help="comma list of submission names")
    ap.add_argument("--nproc", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=os.path.join(HERE, "results.csv"))
    ap.add_argument("--nsplit", type=int, default=20, help="10 for the all-ages run")
    ap.add_argument("--expect-nights", type=int, default=20, help="0 = any (all-ages run)")
    a = ap.parse_args()
    load_nights(a.lb_dir)
    globals()["NSPLIT"] = a.nsplit
    if a.expect_nights:
        assert len(NIGHTS) == a.expect_nights, f"expected {a.expect_nights} nights, found {len(NIGHTS)}"
    subs = load_submissions(set(a.only.split(",")) if a.only else None)
    sp = splits()
    rows, runtime = [], {}
    with Pool(a.nproc) as pool:
        for Lms in [int(v) for v in a.latency.split(",")]:
            for name, est in subs.items():
                t = time.time()
                rows += score_one(name, est, Lms, sp[Lms], pool)
                runtime[(name, Lms)] = time.time() - t
                print(f"  scored {name} @ {Lms} ms in {runtime[(name, Lms)]:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out.replace(".csv", "_splits.csv"), index=False)
    summ = []
    for (name, Lms), g in df.groupby(["submission", "latency_ms"]):
        g = g.sort_values("split")
        ref = df[(df.submission == REFERENCE) & (df.latency_ms == Lms)].sort_values("split")
        better = int((g.hit.values > ref.hit.values).sum()) if len(ref) == len(g) else -1
        diff = g.hit.values - ref.hit.values if len(ref) == len(g) else np.full(len(g), np.nan)
        summ.append(dict(submission=name, author=subs[name].author, latency_ms=Lms,
                         hit=g.hit.mean(), hit_sd=g.hit.std(), vs_ref=diff.mean(),
                         vs_ref_sd=diff.std(ddof=1), better_than_ref=better,
                         fired=g.fired.mean(), on_target_h=g.on_target_h.mean(),
                         mean_err=g.mean_err.mean(), R=g.R.mean(),
                         param_median=g.param.median() if g.param.dtype.kind == "f" else "",
                         runtime_s=runtime[(name, Lms)]))
    S = pd.DataFrame(summ).sort_values(["latency_ms", "hit"], ascending=[True, False])
    S.to_csv(a.out, index=False, float_format="%.3f")
    for Lms, g in S.groupby("latency_ms"):
        print(f"\n### {Lms} ms latency, held-out subjects, {NSPLIT} splits\n")
        print(f"| rank | submission | author | % within ±45° (SD) | vs {REFERENCE} (SD) "
              "| better in | clicked | on-target/h | mean err | R |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for i, r in enumerate(g.itertuples(), 1):
            if r.submission == REFERENCE:
                print(f"| {i} | {r.submission} | {r.author} | **{r.hit:.1f}** ({r.hit_sd:.1f}) | "
                      f"reference | - | {r.fired:.0f}% | {r.on_target_h:.0f} | {r.mean_err:.0f}° "
                      f"| {r.R:.2f} |")
                continue
            print(f"| {i} | {r.submission} | {r.author} | **{r.hit:.1f}** ({r.hit_sd:.1f}) | "
                  f"{r.vs_ref:+.1f} ({r.vs_ref_sd:.1f}) | {r.better_than_ref}/{NSPLIT} | "
                  f"{r.fired:.0f}% | {r.on_target_h:.0f} | {r.mean_err:.0f}° | {r.R:.2f} |")


if __name__ == "__main__":
    main()
