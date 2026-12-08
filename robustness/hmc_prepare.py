"""Forehead-like montage test on a second public dataset: HMC sleep staging (PhysioNet,
Haaglanden Medisch Centrum, 256 Hz, AASM scored; channels F4-M1, C4-M1, E1-M2, E2-M2 ...).

Derivations (all resampled to 100 Hz so the leaderboard harness runs unchanged):
  F4M1  F4-M1                       lab frontal reference channel
  E2M2  E2-M2                       an electrode at the lateral forehead/outer canthus vs mastoid:
                                    the closest public analogue of Muse AF8-TP10 (re-referenced)
  F4E2  (F4-M1) - (E2-M2) = F4-E2 (+ M2-M1)   short frontal bipolar pair ~6-8 cm apart, eye
                                    contaminated: the closest analogue of Muse AF8-Fpz (native)
These are approximations of a Muse montage, not Muse data. Arming uses the derivation itself
(the device only sees its own channel) and the expert N2/N3 gate, inside lights-off..lights-on.
Two truths per derivation: own channel (self-consistency) and F4-M1 (does the click land on the
lab-channel up-state?).  Writes WORK/hmc_<deriv>_<own|ref>/SC4ss1H.npz.

    python -I robustness/hmc_prepare.py HMC_DIR WORK
"""
import glob, os, sys
from multiprocessing import Pool
import numpy as np
import mne
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import extract, estimators as E  # noqa: E402

FS, NH, EXTRA = 100.0, 1000, 40
STAGE = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3,
         "Sleep stage R": 5}


def load(edf, txt):
    r = mne.io.read_raw_edf(edf, include=["EEG F4-M1", "EOG E2-M2", "EEG C4-M1"], preload=True,
                            verbose="ERROR")
    fs0 = r.info["sfreq"]; assert fs0 == 256
    X = {c: resample_poly(r.get_data(picks=[c])[0] * 1e6, 25, 64) for c in r.ch_names}
    n = X["EEG F4-M1"].size
    st = np.full(n, -1, np.int8); a, b = 0, n
    for line in open(txt).read().splitlines()[1:]:
        p = [s.strip() for s in line.split(",")]
        if len(p) < 5:
            continue
        on, dur, desc = float(p[2]), float(p[3]), p[4]
        if desc in STAGE:
            st[int(on * FS):min(int((on + dur) * FS), n)] = STAGE[desc]
        elif desc == "Lights off":
            a = int(on * FS)
        elif desc == "Lights on":
            b = int(on * FS)
    der = {"F4M1": X["EEG F4-M1"], "E2M2": X["EOG E2-M2"], "F4E2": X["EEG F4-M1"] - X["EOG E2-M2"]}
    return {k: v[a:b] for k, v in der.items()}, st[a:b]


def build(args):
    edf, work = args
    sid = int(os.path.basename(edf)[2:5]) - 1
    nm = f"SC4{sid:02d}1H"
    der, st = load(edf, edf.replace(".edf", "_sleepscoring.txt"))
    ref_truth = E.truth_phase(der["F4M1"], FS)
    H = int(extract.HORIZON * FS)
    out = {}
    for k, x in der.items():
        xc = E.causal_bp(x, FS)
        tr, dep = extract.arm_waves(xc, st, FS)
        tr = tr.astype(int)
        if tr.size < 50:                      # too few armed waves to score: report, skip
            out[k] = dict(waves=int(tr.size), skipped=True)
            continue
        keep = (tr + H + EXTRA < x.size) & (tr - NH + 1 >= 0)
        tr, dep = tr[keep], dep[keep]
        idx = tr[:, None] + np.arange(-NH + 1, H)[None, :]
        tidx = tr[:, None] + np.arange(H + EXTRA)[None, :]
        seg = xc[tr[:, None] + np.arange(H)[None, :]]
        ok = seg >= 0.5 * np.abs(dep)[:, None]
        flank = np.where(ok.any(1), ok.argmax(1), -1)
        nrem_h = np.isin(st, (2, 3)).sum() / FS / 3600
        for tname, T in (("own", E.truth_phase(x, FS)), ("ref", ref_truth)):
            np.savez_compressed(os.path.join(work, f"hmc_{k}_{tname}", nm + ".npz"), tr=tr,
                                dep=dep, raw=x[idx].astype(np.float32), bp=xc[idx],
                                truth=T[tidx], flank=flank, nrem_h=nrem_h, fs=FS, nh=NH, h=H)
        # amplitude / agreement diagnostics, N2/N3 only
        m = np.isin(st, (2, 3))
        bp = E.causal_bp(x, FS)
        out[k] = dict(waves=int(tr.size), sd_n23=float(bp[m].std()),
                      plv_ref=float(np.abs(np.exp(1j * (E.truth_phase(x, FS)[m] - ref_truth[m])).mean())),
                      mean_lag_deg=float(np.degrees(np.angle(np.exp(1j * (E.truth_phase(x, FS)[m] - ref_truth[m])).mean()))))
    return nm, out


if __name__ == "__main__":
    hmc, work = sys.argv[1:3]
    for k in ("F4M1", "E2M2", "F4E2"):
        for t in ("own", "ref"):
            os.makedirs(os.path.join(work, f"hmc_{k}_{t}"), exist_ok=True)
    edfs = sorted(f for f in glob.glob(os.path.join(hmc, "SN*.edf")) if "scoring" not in f)
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as pool:
        res = dict(pool.map(build, [(e, work) for e in edfs], chunksize=1))
    import json
    json.dump(res, open(os.path.join(work, "hmc_stats.json"), "w"), indent=1)
    for k in ("F4M1", "E2M2", "F4E2"):
        ok = [r[k] for r in res.values() if not r[k].get("skipped")]
        print(k, "nights", len(ok), "skipped", [n for n, r in res.items() if r[k].get("skipped")])
        res_k = {i: {k: v} for i, v in enumerate(ok)}
        print(k, "waves", sum(r[k]["waves"] for r in res_k.values()),
              "median N2/N3 0.5-2 Hz SD %.1f uV" % np.median([r[k]["sd_n23"] for r in res_k.values()]),
              "median PLV vs F4-M1 truth %.2f" % np.median([r[k]["plv_ref"] for r in res_k.values()]),
              "median lag %.0f deg" % np.median([r[k]["mean_lag_deg"] for r in res_k.values()]))
