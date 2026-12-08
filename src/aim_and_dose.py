"""Two follow-ups for the Kalman tracker (kalman_oscillator constants, 55 ms, flank skeleton).

1. Aim anywhere: can the tracker hit targets other than the peak equally well (needed if clicks
   are aimed at each person's spindle-coupling phase)? For goal phase phi, the aim parameter p
   is tuned on even-numbered subjects and scored on odd ones (and vice versa, averaged):
   % of clicks within +-45 deg of phi.
2. Dose curve of amplitude gating: aim -30 deg (all-ages choice); keep a click only if its
   play-time slow-oscillator amplitude >= the running q-quantile of earlier clicks that night
   (first 50 kept). q = 0 keeps everything. No tuning, so pooled over all nights.
NO_FLANK=1 in the environment drops the rising-flank gate (the tracker may click from the trough on).
    python -I src/aim_and_dose.py LB_DIR OUT_PREFIX
"""
import glob, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

F_SLOW, F_FAST, A_SLOW, A_FAST, Q_SLOW, Q_FAST, R_OBS = 0.9, 11.0, 0.995, 0.97, 0.02, 0.01, 0.3
FS, L, NKF = 100.0, 6, 300
PGRID = np.deg2rad(np.arange(-180, 180, 5))
PHIS = [-150, -120, -90, -60, -30, 0, 30, 60]
QS = [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def rot(f, a):
    w = 2 * np.pi * f / FS
    return a * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def night(path):
    d = np.load(path)
    nh, H = int(d["nh"]), int(d["h"])
    raw, bp, dep, T = d["raw"].astype(np.float64), d["bp"], d["dep"], d["truth"]
    k = dep.size; sc = np.abs(dep)
    flank = np.maximum.accumulate(bp[:, nh - 1:nh - 1 + H] >= 0.5 * sc[:, None], axis=1)
    if os.environ.get("NO_FLANK"):          # arm right at the trough instead of the rising flank
        flank = np.ones_like(flank)
    F = np.zeros((4, 4)); F[:2, :2] = rot(F_SLOW, A_SLOW); F[2:, 2:] = rot(F_FAST, A_FAST)
    Q = np.diag([Q_SLOW, Q_SLOW, Q_FAST, Q_FAST]); Hm = np.array([1.0, 0, 1.0, 0])
    Lr = np.linalg.matrix_power(rot(F_SLOW, 1.0), L)
    mu = raw[:, nh - NKF:nh].mean(1)
    y = (raw[:, nh - NKF:nh - 1 + H] - mu[:, None]) / sc[:, None]
    x = np.zeros((k, 4)); P = np.tile(np.eye(4), (k, 1, 1))
    PH = np.empty((k, H)); AM = np.empty((k, H))
    for t in range(y.shape[1]):
        x = x @ F.T; P = F[None] @ P @ F.T[None] + Q[None]
        Ph = P @ Hm; K = Ph / (Ph @ Hm + R_OBS)[:, None]
        x = x + K * (y[:, t] - x @ Hm)[:, None]; P = P - K[:, :, None] * Ph[:, None, :]
        j = t - (NKF - 1)
        if j >= 0:
            z = x[:, :2] @ Lr.T
            PH[:, j] = np.arctan2(z[:, 1], z[:, 0]); AM[:, j] = np.hypot(z[:, 0], z[:, 1])
    res = {}
    for pi, p in enumerate(PGRID):
        dd = wrap(PH - p)
        c = flank & (dd >= 0) & (dd < np.pi / 2)
        has = c.any(1); jj = c.argmax(1)
        i = np.nonzero(has)[0]
        res[pi] = (T[i, jj[has] + L], AM[i, jj[has]])
    return os.path.basename(path)[:7], res, float(d["nrem_h"])


def running_keep(v, q, warm=50):
    if q == 0:
        return np.ones(v.size, bool)
    keep = np.ones(v.size, bool)
    for t in range(warm, v.size):
        keep[t] = v[t] >= np.quantile(v[:t], q)
    return keep


if __name__ == "__main__":
    lb, pre = sys.argv[1:3]
    with Pool(os.cpu_count()) as pool:
        R = pool.map(night, sorted(glob.glob(os.path.join(lb, "SC4*.npz"))))
    rows = []
    for phi in PHIS:
        ph = np.radians(phi)
        for tr_par in (0, 1):
            tr = [r for r in R if int(r[0][3:5]) % 2 == tr_par]; te = [r for r in R if int(r[0][3:5]) % 2 != tr_par]
            sc = [np.mean(np.abs(wrap(np.concatenate([r[1][pi][0] for r in tr]) - ph)) <= np.pi / 4) for pi in range(len(PGRID))]
            pb = int(np.argmax(sc))
            e = np.concatenate([r[1][pb][0] for r in te])
            rows.append(dict(phi=phi, train_parity=tr_par, aim=np.degrees(PGRID[pb]),
                             hit=100 * np.mean(np.abs(wrap(e - ph)) <= np.pi / 4)))
    A = pd.DataFrame(rows); A.to_csv(pre + "_aim.csv", index=False, float_format="%.2f")
    print(A.groupby("phi").hit.mean().round(1).to_string())
    p30 = int(np.argmin(np.abs(PGRID - np.radians(-30))))
    rows = []
    hrs = sum(r[2] for r in R)
    for q in QS:
        h = n = 0
        per = []
        for nm, res, nh_ in R:
            e, a = res[p30]
            m = running_keep(a, q)
            hit = np.abs(e[m]) <= np.pi / 4
            h += hit.sum(); n += m.sum(); per.append(100 * hit.mean())
        rows.append(dict(q=q, hit=100 * h / n, night_sd=np.std(per), clicks_h=n / hrs, on_target_h=h / hrs))
    Dz = pd.DataFrame(rows); Dz.to_csv(pre + "_dose.csv", index=False, float_format="%.2f")
    print(Dz.round(1).to_string())
