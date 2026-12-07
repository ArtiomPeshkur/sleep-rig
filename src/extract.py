"""Per night: detect armed slow waves causally (oracle N2/N3 gate + adaptive p5 trough
threshold), and store each method's causal phase trajectory after the trough."""
import bisect, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import data, estimators as E

HORIZON = 1.5     # s after trough during which a click may be scheduled
REFRACT = 2.5     # s between armed waves (Ngo two-click block)
PCT = 5           # adaptive threshold: deepest 5% of negative half-waves so far tonight
MIN_HIST = 200


def arm_waves(xc, stage, fs):
    """Trough detection on the causal band-passed signal. Returns trough sample idx and depth."""
    nrem = (stage == 2) | (stage == 3)
    depths = []          # sorted list of negative half-wave minima (uV, negative)
    troughs, dep = [], []
    in_neg, cur_min, cur_i = False, 0.0, 0
    last = -10 ** 9
    armed_this_halfwave = False
    for i in range(1, xc.size):
        v = xc[i]
        if not in_neg and v < 0 <= xc[i - 1]:
            in_neg, cur_min, cur_i, armed_this_halfwave = True, v, i, False
        if in_neg:
            if v < cur_min:
                cur_min, cur_i = v, i
            # trigger: first rising sample once below threshold
            if (not armed_this_halfwave and nrem[i] and len(depths) >= MIN_HIST
                    and v > xc[i - 1] and cur_min <= thr and i - last > REFRACT * fs):
                troughs.append(i); dep.append(cur_min); last = i
                armed_this_halfwave = True
            if v >= 0:
                in_neg = False
                if nrem[cur_i]:
                    bisect.insort(depths, cur_min)
        if len(depths) >= MIN_HIST:
            thr = depths[int(len(depths) * PCT / 100)]
        else:
            thr = -np.inf
    return np.array(troughs), np.array(dep)


def extract(name, psg, hyp, cache, out):
    op = os.path.join(out, name + "_waves.npz")
    if os.path.exists(op):
        return op
    x, fs, stage = data.load_night(psg, hyp, cache)
    x = x.astype(np.float64)
    truth = E.truth_phase(x, fs)
    xc = E.causal_bp(x, fs)
    tr, dep = arm_waves(xc, stage, fs)
    H = int(HORIZON * fs)
    keep = tr + H + 1 < x.size
    tr, dep = tr[keep], dep[keep]
    idx = tr[:, None] + np.arange(H)[None, :]            # (k, H) sample indices after trough
    ph_pll = E.pll(xc, fs)[idx]
    echt = {}
    for nw in (100, 150, 200):
        ec = E.ECHT(fs, nw)
        P = np.empty(idx.shape)
        for j in range(H):
            ends = tr + j
            W = x[ends[:, None] - nw + 1 + np.arange(nw)[None, :]]
            P[:, j] = ec.phase_windows(W)
        echt[nw] = P
    # rising flank r=0.5 trigger time (samples after trough), -1 if never within horizon
    seg = xc[idx]
    ok = seg >= 0.5 * np.abs(dep)[:, None]
    flank = np.where(ok.any(1), ok.argmax(1), -1)
    # AR forecast evaluated at trough and at flank
    ar_tr = np.array([E.ar_next_peak(x[t - 200 + 1: t + 1], fs) for t in tr])
    ar_fl = np.array([E.ar_next_peak(x[t + f - 200 + 1: t + f + 1], fs) if f >= 0 else np.nan
                      for t, f in zip(tr, flank)])
    nrem_h = ((stage == 2) | (stage == 3)).sum() / fs / 3600
    # truth phase from trough up to horizon + max latency
    tidx = tr[:, None] + np.arange(H + 40)[None, :]
    np.savez_compressed(op, tr=tr, dep=dep, truth=truth[np.minimum(tidx, x.size - 1)],
                        pll=ph_pll, echt100=echt[100], echt150=echt[150], echt200=echt[200],
                        seg=seg, flank=flank, ar_tr=ar_tr, ar_fl=ar_fl, fs=fs, nrem_h=nrem_h)
    return op


if __name__ == "__main__":
    raw, cache, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    for name, p, h in data.find_nights(raw):
        op = extract(name, p, h, cache, out)
        d = np.load(op)
        print(name, "waves", d["tr"].size, "N2N3 h %.2f" % d["nrem_h"], "per h %.1f" % (d["tr"].size / d["nrem_h"]), flush=True)
