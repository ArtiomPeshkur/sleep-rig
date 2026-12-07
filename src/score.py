"""Tune each method's one parameter on train subjects, score held-out subjects."""
import glob, os, sys, json
import numpy as np

W = {}
for f in sorted(glob.glob(sys.argv[1] + "/*_waves.npz")):
    W[os.path.basename(f)[:7]] = dict(np.load(f))
FS = 100
SUBJ = sorted({k[3:5] for k in W})
WRAP = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def clicks(d, method, p, L):
    """Return click offset (samples after trough) per wave, -1 = no click."""
    k = d["tr"].size
    if method == "fixed":
        return np.full(k, int(round(p * FS)))
    if method == "flank":
        f = d["flank"]
        return np.where(f >= 0, f + int(round(p * FS)), -1)
    if method in ("pll", "echt100", "echt150", "echt200"):
        ph = d[method]
        hit = (WRAP(ph - p) >= 0) & (WRAP(ph - p) < np.pi / 2)
        hit[:, :3] = False  # need >=3 samples past trough (filter settling of decision)
        j = np.where(hit.any(1), hit.argmax(1), -1)
        return np.where(j >= 0, j + L, -1)
    if method in ("ar_tr", "ar_fl"):
        base = np.zeros(k) if method == "ar_tr" else d["flank"].astype(float)
        pk = d[method]
        c = base + np.maximum(np.round((pk + p) * FS), L)
        c = np.where(np.isnan(pk) | (base < 0), -1, c)
        return c.astype(int)
    raise ValueError(method)


def grid(method, L):
    Ls = L / FS
    if method == "fixed":
        return np.arange(max(Ls, 0.1), 1.0, 0.01)
    if method == "flank":
        return np.arange(Ls, 0.5, 0.01)
    if method.startswith(("pll", "echt")):
        return np.deg2rad(np.arange(-180, 30, 5))
    return np.arange(-0.25, 0.25, 0.01)


def evaluate(names, method, p, L):
    err, n_arm, hrs = [], 0, 0.0
    for n in names:
        d = W[n]
        c = clicks(d, method, p, L)
        T = d["truth"]
        ok = (c >= 0) & (c < T.shape[1])
        err.append(T[np.nonzero(ok)[0], c[ok]])
        n_arm += c.size; hrs += float(d["nrem_h"])
    e = np.concatenate(err)
    z = np.exp(1j * e).mean()
    hit = np.abs(e) <= np.pi / 4
    return dict(hit=hit.mean() * 100, fired=e.size / n_arm * 100, on_target_h=hit.sum() / hrs,
                clicks_h=e.size / hrs, mean_err=np.degrees(np.angle(z)), R=abs(z),
                abs_err_med=np.degrees(np.median(np.abs(e))))


METHODS = ["fixed", "flank", "pll", "echt100", "echt150", "echt200", "ar_tr", "ar_fl"]

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    nsplit = 20
    rows = []
    for Lms in (0, 55, 100):
        L = int(round(Lms / 1000 * FS))
        for s in range(nsplit):
            perm = rng.permutation(SUBJ)
            tr_s, te_s = set(perm[:5]), set(perm[5:])
            tr_n = [n for n in W if n[3:5] in tr_s]
            te_n = [n for n in W if n[3:5] in te_s]
            for m in METHODS:
                g = grid(m, L)
                sc = [evaluate(tr_n, m, p, L)["hit"] for p in g]
                pbest = g[int(np.argmax(sc))]
                r = evaluate(te_n, m, pbest, L)
                r.update(method=m, latency_ms=Lms, split=s, param=float(pbest))
                rows.append(r)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(sys.argv[2], index=False)
    agg = df.groupby(["latency_ms", "method"]).agg(
        hit=("hit", "mean"), hit_sd=("hit", "std"), fired=("fired", "mean"),
        on_target_h=("on_target_h", "mean"), mean_err=("mean_err", "mean"),
        R=("R", "mean"), med_abs=("abs_err_med", "mean"), param=("param", "median"))
    print(agg.round(2).to_string())
