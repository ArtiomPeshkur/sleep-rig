"""Ecology-inspired timing: Sugihara-style simplex projection (analog forecasting).

At each rising-flank trigger, embed the last `emb_s` of the causal slow-wave signal
(decimated, scaled by trough depth). Find the E+1 nearest past waves in a library and
forecast the time to the up-state as the exp-distance-weighted mean of their *hindsight*
peak times. Hindsight is legal in real time for the library: those waves are in the past,
so their true phase can be computed with a zero-phase filter on history.

Libraries: 'night' = earlier waves of the same night only (online, personal);
           'train' = waves of the training subjects.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import estimators as E

FS = 100


def wave_table(name, cache, waves, emb_s=0.6, dec=4):
    d = np.load(os.path.join(waves, name + "_waves.npz"))
    c = np.load(os.path.join(cache, name + ".npz"))
    xc = E.causal_bp(c["x"].astype(float), FS)
    tr, f, dep = d["tr"], d["flank"], d["dep"]
    ok = f >= 0
    t = tr[ok] + f[ok]
    n = int(emb_s * FS)
    V = xc[t[:, None] - n + 1 + np.arange(0, n, dec)[None, :]] / np.abs(dep[ok])[:, None]
    # hindsight: first sample at/after the flank where true phase crosses 0 (the peak)
    T = d["truth"][ok]
    fo = f[ok]
    peak = np.full(ok.sum(), np.nan)
    for i in range(len(fo)):
        seg = T[i, fo[i]:]
        cr = np.nonzero((seg[:-1] < 0) & (seg[1:] >= 0))[0]
        if cr.size:
            peak[i] = cr[0]
    return dict(V=V, peak=peak, idx=np.nonzero(ok)[0], f=fo, T=T, nrem_h=float(d["nrem_h"]), n_arm=len(tr))


def simplex(Vq, Vl, yl, k):
    d = np.sqrt(((Vq[:, None, :] - Vl[None, :, :]) ** 2).sum(-1))
    nn = np.argsort(d, 1)[:, :k]
    dn = np.take_along_axis(d, nn, 1)
    w = np.exp(-dn / np.maximum(dn[:, :1], 1e-9))
    return (w * yl[nn]).sum(1) / w.sum(1)
