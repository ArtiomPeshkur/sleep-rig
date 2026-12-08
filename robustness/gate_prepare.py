"""Replace the ORACLE sleep-stage gate (expert hypnogram N2/N3) with a causal EEG-only gate.

Gate: logistic regression on 7 causal features of Fpz-Cz, each the log mean power over the
LAST 30 s in one band (0.5-2, 2-4, 4-8, 8-12, 12-16, 16-30 Hz) plus log broadband power,
updated every sample; trained on Sleep-EDF subjects 0-9 only (all their nights), applied to
subjects 10-82 (never seen by the gate). Posterior > THR -> treat as N2/N3.

Recording window: from 30 min before the first scored sleep epoch to 30 min after the last one
(the person puts the band on at bedtime; Sleep-EDF cassettes run ~20 h incl. the day).

Writes, for each gate variant, a leaderboard-format folder WORK/lb_gate_<v>/ with the same
arming rule (adaptive p5 trough, 2.5 s refractory) but the gate's stage, plus 'st' = the true
scored stage at each armed trough. Variants: p50, p80 (posterior thresholds), none (no gate).

    python -I robustness/gate_prepare.py WORK            (needs WORK/cache from prepare.py)
"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import extract, estimators as E  # noqa: E402

BANDS = [(0.5, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 30)]
WIN_S, PAD_S = 30.0, 1800.0
NH, EXTRA = 1000, 40
VARIANTS = {"p50": 0.5, "p80": 0.8, "none": None}


def features(x, fs):
    n = int(WIN_S * fs)
    cols = []
    for lo, hi in BANDS + [(0.5, 30)]:
        sos = signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        p = signal.sosfilt(sos, x) ** 2
        c = np.concatenate([[0.0], np.cumsum(p)])
        m = (c[n:] - c[:-n]) / n                       # mean over samples t-n+1..t
        m = np.concatenate([np.full(n - 1, m[0]), m])
        cols.append(np.log10(m + 1e-3))
    F = np.column_stack(cols)
    F[:, :6] -= F[:, 6:7]                                 # relative band power + total
    return F


def window(stage, fs):
    sl = np.nonzero(np.isin(stage, (1, 2, 3, 5)))[0]
    a = max(0, sl[0] - int(PAD_S * fs)); b = min(stage.size, sl[-1] + int(PAD_S * fs))
    return a, b


def load(nm, work):
    d = np.load(os.path.join(work, "cache", nm + ".npz"))
    x, fs, st = d["x"].astype(np.float64), float(d["fs"]), d["stage"]
    a, b = window(st, fs)
    return x[a:b], fs, st[a:b]


def fit_logreg(X, y, l2=1e-3, it=30):
    mu, sd = X.mean(0), X.std(0)
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    for _ in range(it):                                   # Newton / IRLS
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + l2 * w
        Hm = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(w))
        w -= np.linalg.solve(Hm, g)
    return dict(w=w.tolist(), mu=mu.tolist(), sd=sd.tolist())


def posterior(F, m):
    Z = np.column_stack([np.ones(len(F)), (F - np.array(m["mu"])) / np.array(m["sd"])])
    return 1 / (1 + np.exp(-Z @ np.array(m["w"])))


def train(work, names):
    X, y = [], []
    for nm in names:
        x, fs, st = load(nm, work)
        F = features(x, fs)[::int(fs)]                    # 1 row per second
        s = st[::int(fs)]
        k = s >= 0
        X.append(F[k]); y.append(np.isin(s[k], (2, 3)).astype(float))
    return fit_logreg(np.concatenate(X), np.concatenate(y))


def build(args):
    nm, work, model = args
    x, fs, st = load(nm, work)
    post = posterior(features(x, fs), model)
    truth = E.truth_phase(x, fs)
    xc = E.causal_bp(x, fs)
    H = int(extract.HORIZON * fs)
    true_nrem_h = np.isin(st, (2, 3)).sum() / fs / 3600
    stats = {}
    for v, thr in VARIANTS.items():
        gate = np.full(x.size, 2, np.int8) if thr is None else np.where(post > thr, 2, 0).astype(np.int8)
        tr, dep = extract.arm_waves(xc, gate, fs)
        tr = tr.astype(int); dep = np.asarray(dep, float)
        keep = (tr + H + EXTRA < x.size) & (tr - NH + 1 >= 0)
        tr, dep = tr[keep], dep[keep]
        idx = tr[:, None] + np.arange(-NH + 1, H)[None, :]
        tidx = tr[:, None] + np.arange(H + EXTRA)[None, :]
        seg = xc[tr[:, None] + np.arange(H)[None, :]]
        ok = seg >= 0.5 * np.abs(dep)[:, None]
        flank = np.where(ok.any(1), ok.argmax(1), -1)
        out = os.path.join(work, f"lb_gate_{v}", nm + ".npz")
        np.savez_compressed(out, tr=tr, dep=dep, raw=x[idx].astype(np.float32), bp=xc[idx],
                            truth=truth[tidx], flank=flank, nrem_h=true_nrem_h, fs=fs, nh=NH,
                            h=H, st=st[tr])
        tn = np.isin(st, (2, 3)); g = gate == 2; sc = st >= 0
        stats[v] = dict(waves=int(tr.size), sens=float((g & tn).sum() / max(tn.sum(), 1)),
                        prec=float((g & tn).sum() / max((g & sc).sum(), 1)),
                        st_counts={int(s): int((st[tr] == s).sum()) for s in (-1, 0, 1, 2, 3, 5)})
    return nm, stats


if __name__ == "__main__":
    work = sys.argv[1]
    names = sorted(os.path.basename(f)[:7] for f in glob.glob(os.path.join(work, "cache", "SC4*.npz")))
    tr_names = [n for n in names if int(n[3:5]) < 10]
    te_names = [n for n in names if int(n[3:5]) >= 10]
    mp = os.path.join(work, "gate_model.json")
    if not os.path.exists(mp):
        json.dump(train(work, tr_names), open(mp, "w"))
    model = json.load(open(mp))
    for v in VARIANTS:
        os.makedirs(os.path.join(work, f"lb_gate_{v}"), exist_ok=True)
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as pool:
        res = dict(pool.map(build, [(n, work, model) for n in te_names], chunksize=1))
    json.dump(res, open(os.path.join(work, "gate_stats.json"), "w"))
    for v in VARIANTS:
        w = sum(r[v]["waves"] for r in res.values())
        sc = {s: sum(r[v]["st_counts"][s] for r in res.values()) for s in (-1, 0, 1, 2, 3, 5)}
        print(v, "waves", w, "sens %.3f prec %.3f" % (np.mean([r[v]["sens"] for r in res.values()]),
              np.mean([r[v]["prec"] for r in res.values()])),
              "armed in W %.1f%% N1 %.1f%% N2 %.1f%% N3 %.1f%% R %.1f%% unscored %.1f%%" % tuple(
              100 * sc[s] / w for s in (0, 1, 2, 3, 5, -1)), flush=True)
