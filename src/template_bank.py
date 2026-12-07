"""Gravitational-wave-style template bank for slow-wave timing.

LIGO finds faint chirps by sliding a bank of waveform templates over noisy data and keeping
the best-matching one. Here: one mean slow-wave template (causal 0.5-2 Hz signal, aligned at
the trough, scaled by depth) learned from training subjects, a bank of time-stretched copies
(x0.6 to x1.8), and at each rising-flank trigger the stretch that best matches the wave so far
(normalised correlation over trough-0.4 s .. now). The click is scheduled at the matched
template's hindsight peak time, stretched by the same factor, plus a tuned bias.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E

FS = 100
PRE = 40  # samples before trough used in the match
STRETCH = np.linspace(0.6, 1.8, 25)


def night_segments(name, cache, waves):
    d = np.load(os.path.join(waves, name + "_waves.npz"))
    c = np.load(os.path.join(cache, name + ".npz"))
    xc = E.causal_bp(c["x"].astype(float), FS)
    tr, f, dep = d["tr"], d["flank"], d["dep"]
    ok = (f >= 0) & (tr - PRE - 1 > 0)
    seg = xc[tr[ok][:, None] - PRE + np.arange(PRE + 150)[None, :]] / np.abs(dep[ok])[:, None]
    T = d["truth"][ok]
    peak = np.full(ok.sum(), np.nan)
    fo = f[ok]
    for i in range(len(fo)):
        s = T[i, fo[i]:]
        cr = np.nonzero((s[:-1] < 0) & (s[1:] >= 0))[0]
        if cr.size:
            peak[i] = fo[i] + cr[0]  # samples after trough
    return dict(seg=seg, f=fo, T=T, peak=peak, nrem_h=float(d["nrem_h"]), n_arm=len(tr))


def build_template(tabs):
    S = np.concatenate([t["seg"] for t in tabs])
    P = np.concatenate([t["peak"] for t in tabs])
    return S.mean(0), float(np.nanmedian(P))


def bank(tmpl):
    """Template sampled at stretched times: bank[k, j] = tmpl(trough + (j-PRE)/s_k)."""
    t = np.arange(len(tmpl)) - PRE
    return np.stack([np.interp(t / s, t, tmpl) for s in STRETCH])


def predict(tab, B, tpk):
    """Predicted true-peak offset (samples after trough) for each wave."""
    seg, f = tab["seg"], tab["f"]
    out = np.empty(len(f))
    for i in range(len(f)):
        n = PRE + f[i] + 1  # samples seen: trough-PRE .. flank
        x = seg[i, :n] - seg[i, :n].mean()
        Bk = B[:, :n] - B[:, :n].mean(1, keepdims=True)
        r = (Bk @ x) / (np.linalg.norm(Bk, axis=1) * np.linalg.norm(x) + 1e-9)
        out[i] = STRETCH[int(np.argmax(r))] * tpk
    return out
