"""Per-person calibration of the Kalman tracker: tune on one night, test on the other.

Question: does a sleeper's own night 1 pick a better click target (and slow-oscillator
frequency) for their night 2 than the population value? If yes, a headband should run a
calibration night; if no, the shipped constants are enough.

For every night, the kalman_oscillator play-time phase trajectory is computed for slow
frequencies F in FGRID (all other constants unchanged; same 3 s warm-up, flank skeleton, 55 ms),
then clicks/hits are tabulated for every target in TGRID. Three policies, scored on the test
night of each person with two nights (both directions, night1->2 and 2->1, averaged):
  population : F = 0.9 Hz, target tuned on all OTHER people's nights (leave-one-person-out)
  person_tgt : F = 0.9 Hz, target tuned on the person's other night
  person_F_tgt: F and target both tuned on the person's other night
    python -I src/person_calib.py LB_DIR OUT_CSV
"""
import glob, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

FGRID = [0.7, 0.8, 0.9, 1.0, 1.1]
TGRID = np.deg2rad(np.arange(-120, 35, 5))
F_FAST, A_SLOW, A_FAST, Q_SLOW, Q_FAST, R_OBS = 11.0, 0.995, 0.97, 0.02, 0.01, 0.3
FS, L, NKF = 100.0, 6, 300


def rot(f, a):
    w = 2 * np.pi * f / FS
    return a * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def table(path):
    d = np.load(path)
    nh, H = int(d["nh"]), int(d["h"])
    raw, bp, dep, T = d["raw"].astype(np.float64), d["bp"], d["dep"], d["truth"]
    k = dep.size; sc = np.abs(dep)
    flank = np.maximum.accumulate(bp[:, nh - 1:nh - 1 + H] >= 0.5 * sc[:, None], axis=1)
    out = np.zeros((len(FGRID), len(TGRID), 2))
    for fi, f in enumerate(FGRID):
        F = np.zeros((4, 4)); F[:2, :2] = rot(f, A_SLOW); F[2:, 2:] = rot(F_FAST, A_FAST)
        Q = np.diag([Q_SLOW, Q_SLOW, Q_FAST, Q_FAST]); Hm = np.array([1.0, 0, 1.0, 0])
        Lr = np.linalg.matrix_power(rot(f, 1.0), L)
        mu = raw[:, nh - NKF:nh].mean(1)
        y = (raw[:, nh - NKF:nh - 1 + H] - mu[:, None]) / sc[:, None]
        x = np.zeros((k, 4)); P = np.tile(np.eye(4), (k, 1, 1))
        PH = np.empty((k, H))
        for t in range(y.shape[1]):
            x = x @ F.T; P = F[None] @ P @ F.T[None] + Q[None]
            Ph = P @ Hm; K = Ph / (Ph @ Hm + R_OBS)[:, None]
            x = x + K * (y[:, t] - x @ Hm)[:, None]; P = P - K[:, :, None] * Ph[:, None, :]
            j = t - (NKF - 1)
            if j >= 0:
                z = x[:, :2] @ Lr.T
                PH[:, j] = np.arctan2(z[:, 1], z[:, 0])
        for ti, p in enumerate(TGRID):
            dd = wrap(PH - p)
            c = flank & (dd >= 0) & (dd < np.pi / 2)
            has = c.any(1); jj = c.argmax(1)
            play = jj[has] + L
            e = T[np.nonzero(has)[0], play]
            out[fi, ti] = [(np.abs(e) <= np.pi / 4).sum(), has.sum()]
    return os.path.basename(path)[:7], out


if __name__ == "__main__":
    lb, out_csv = sys.argv[1:3]
    with Pool(os.cpu_count()) as pool:
        tabs = dict(pool.map(table, sorted(glob.glob(os.path.join(lb, "SC4*.npz")))))
    np.savez_compressed(out_csv.replace(".csv", "_tables.npz"), names=list(tabs), tab=np.stack(list(tabs.values())))
    subj = {}
    for n in tabs:
        subj.setdefault(n[3:5], []).append(n)
    f9 = FGRID.index(0.9)
    rows = []
    for s, ns in subj.items():
        if len(ns) < 2:
            continue
        others = sum(tabs[n] for t, m in subj.items() if t != s for n in m)
        pop_t = np.argmax(others[f9, :, 0] / others[f9, :, 1])
        for a, b in [(ns[0], ns[1]), (ns[1], ns[0])]:
            tr, te = tabs[a], tabs[b]
            hr = tr[:, :, 0] / np.maximum(tr[:, :, 1], 1)
            pt = np.argmax(hr[f9]); pf, pt2 = np.unravel_index(np.argmax(hr), hr.shape)
            r = lambda fi, ti: 100 * te[fi, ti, 0] / te[fi, ti, 1]
            rows.append(dict(subject=s, test=b, population=r(f9, pop_t), person_tgt=r(f9, pt),
                             person_F_tgt=r(pf, pt2), pop_target=np.degrees(TGRID[pop_t]),
                             person_target=np.degrees(TGRID[pt]), person_F=FGRID[pf],
                             oracle_same_night=100 * np.max(te[:, :, 0] / np.maximum(te[:, :, 1], 1))))
    D = pd.DataFrame(rows); D.to_csv(out_csv, index=False, float_format="%.3f")
    P = D.groupby("subject")[["population", "person_tgt", "person_F_tgt", "oracle_same_night"]].mean()
    print(f"{len(P)} people with 2 nights")
    print(P.mean().round(2).to_string())
    for c in ["person_tgt", "person_F_tgt"]:
        x = P[c] - P.population
        print(f"{c} - population: {x.mean():+.2f} (SD {x.std(ddof=1):.2f}, SE {x.std(ddof=1)/np.sqrt(len(x)):.2f}), better {int((x > 0).sum())}/{len(x)}")
    print("person target SD across people (deg):", round(D.groupby('subject').person_target.mean().std(), 1))
    print("person F counts:", D.person_F.value_counts().to_dict())
