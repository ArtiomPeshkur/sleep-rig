"""Is a person's slow-oscillation (SO) / spindle coupling phase stable from night to night?

This decides whether "click at each person's own spindle-coupling phase" is a real option: a
per-person target is only useful if night 1 predicts night 2 better than the population mean.
Own implementation (Luna is GPL and stays out of this MIT repo), Fpz-Cz, N2+N3 (expert hypnogram):
  SO   : 0.16-1.25 Hz zero-phase filter; negative-to-positive... standard Staresina 2015 style:
         consecutive positive-to-negative zero crossings 0.8-2 s apart; keep events whose
         trough-to-peak amplitude is in the night's top 25%.
  spindle: 11-16 Hz zero-phase filter, Hilbert envelope smoothed 200 ms; > 75th percentile
         of N2/N3 envelope for 0.5-3 s; spindle time = envelope maximum.
  coupling: for spindles whose maximum falls inside an SO event, the SO phase at that moment.
Phase convention = the benchmark's: 0 deg = SO positive peak, +-180 = trough, negative = rising.
(Note: the SO phase here comes from the 0.16-1.25 Hz band, not the 0.5-2 Hz benchmark truth.)
Per night: circular-mean preferred phase, mean vector length (MVL), number of coupled spindles.
    python -I src/coupling_stability.py CACHE_DIR OUT_CSV
"""
import glob, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert


def night(path):
    c = np.load(path)
    x, fs, st = c["x"].astype(np.float64), float(c["fs"]), c["stage"]
    nrem = (st == 2) | (st == 3)
    so = sosfiltfilt(butter(2, [0.16, 1.25], "band", fs=fs, output="sos"), x)
    ph = np.angle(hilbert(so))
    sg = sosfiltfilt(butter(4, [11, 16], "band", fs=fs, output="sos"), x)
    env = np.abs(hilbert(sg))
    w = int(0.2 * fs); env = np.convolve(env, np.ones(w) / w, "same")
    # SO events
    zc = np.nonzero((so[:-1] > 0) & (so[1:] <= 0))[0]
    ev = []
    for a, b in zip(zc[:-1], zc[1:]):
        if 0.8 * fs <= b - a <= 2 * fs and nrem[a] and nrem[b]:
            seg = so[a:b]; ev.append((a, b, seg.max() - seg.min()))
    if len(ev) < 50:
        return None
    ev = np.array(ev); ev = ev[ev[:, 2] >= np.percentile(ev[:, 2], 75)]
    # spindles
    thr = np.percentile(env[nrem], 75)
    above = (env > thr) & nrem
    d = np.diff(above.astype(int)); on = np.nonzero(d == 1)[0] + 1; off = np.nonzero(d == -1)[0] + 1
    if off.size and on.size and off[0] < on[0]:
        off = off[1:]
    n = min(on.size, off.size); on, off = on[:n], off[:n]
    dur = (off - on) / fs; ok = (dur >= 0.5) & (dur <= 3)
    peaks = np.array([o + np.argmax(env[o:f]) for o, f in zip(on[ok], off[ok])])
    # coupled spindles: peak inside an SO event
    starts, ends = ev[:, 0].astype(int), ev[:, 1].astype(int)
    k = np.searchsorted(starts, peaks, side="right") - 1
    inside = (k >= 0) & (peaks < ends[np.maximum(k, 0)])
    phs = ph[peaks[inside]]
    if phs.size < 20:
        return None
    z = np.exp(1j * phs).mean()
    nm = os.path.basename(path)[:7]
    return dict(night=nm, subject=nm[3:5], n_so=len(ev), n_spindle=int(ok.sum()), n_coupled=int(phs.size),
                pref_deg=float(np.degrees(np.angle(z))), mvl=float(abs(z)))


def circ_diff(a, b):
    return (np.asarray(a) - np.asarray(b) + 180) % 360 - 180


if __name__ == "__main__":
    cache, out = sys.argv[1:3]
    with Pool(os.cpu_count()) as pool:
        R = [r for r in pool.map(night, sorted(glob.glob(os.path.join(cache, "SC4*.npz")))) if r]
    D = pd.DataFrame(R); D.to_csv(out, index=False, float_format="%.3f")
    z = np.exp(1j * np.radians(D.pref_deg)).mean()
    print(f"{len(D)} nights; preferred phase across nights: mean {np.degrees(np.angle(z)):+.0f} deg, "
          f"resultant {abs(z):.2f}, circ SD {np.degrees(np.sqrt(-2*np.log(abs(z)))):.0f} deg; MVL median {D.mvl.median():.2f}")
    pairs = [g.sort_values("night") for _, g in D.groupby("subject") if len(g) == 2]
    a = np.array([g.pref_deg.iloc[0] for g in pairs]); b = np.array([g.pref_deg.iloc[1] for g in pairs])
    within = np.abs(circ_diff(a, b))
    # between-person: |night-2 phase of person i - night-1 phase of person j|, i != j
    between = np.abs(circ_diff(b[:, None], a[None, :]))[~np.eye(len(a), dtype=bool)]
    mu = np.degrees(np.angle(np.exp(1j * np.radians(np.r_[a, b])).mean()))
    pop = np.abs(circ_diff(b, mu))
    # circular correlation (Fisher & Lee / Jammalamadaka)
    ra, rb = np.radians(a), np.radians(b)
    ma, mb = np.angle(np.exp(1j * ra).mean()), np.angle(np.exp(1j * rb).mean())
    rc = np.sum(np.sin(ra - ma) * np.sin(rb - mb)) / np.sqrt(np.sum(np.sin(ra - ma) ** 2) * np.sum(np.sin(rb - mb) ** 2))
    rng = np.random.default_rng(0)
    null = []
    for _ in range(5000):
        p = rng.permutation(len(rb)); rbp = rb[p]; mbp = mb
        null.append(np.sum(np.sin(ra - ma) * np.sin(rbp - mbp)) / np.sqrt(np.sum(np.sin(ra - ma) ** 2) * np.sum(np.sin(rbp - mbp) ** 2)))
    pval = (np.sum(np.array(null) >= rc) + 1) / 5001
    print(f"{len(a)} people with 2 nights")
    print(f"|night2 - own night1|: median {np.median(within):.1f} deg; |night2 - population mean|: median {np.median(pop):.1f}; "
          f"|night2 - other person's night1|: median {np.median(between):.1f}")
    print(f"own night 1 closer than population mean for {int((within < pop).sum())}/{len(a)} people")
    print(f"circular correlation night1 vs night2 r = {rc:.2f}, permutation p = {pval:.4f}")
    ma_ = np.array([g.mvl.iloc[0] for g in pairs]); mb_ = np.array([g.mvl.iloc[1] for g in pairs])
    print(f"coupling strength (MVL) night1 vs night2 Pearson r = {np.corrcoef(ma_, mb_)[0,1]:.2f}")
