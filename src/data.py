"""Load Sleep-EDF cassette nights: Fpz-Cz in microvolts + per-sample sleep stage."""
import glob, os
import numpy as np
import mne

STAGE = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
         "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 5}


def find_nights(raw_dir):
    out = []
    for psg in sorted(glob.glob(os.path.join(raw_dir, "SC4*0-PSG.edf"))):
        base = os.path.basename(psg)[:7]  # SC4ssN
        hyp = glob.glob(os.path.join(raw_dir, base[:6] + "*-Hypnogram.edf"))
        if hyp:
            out.append((base, psg, hyp[0]))
    return out


def load_night(psg, hyp, cache_dir):
    name = os.path.basename(psg)[:7]
    cp = os.path.join(cache_dir, name + ".npz")
    if os.path.exists(cp):
        d = np.load(cp)
        return d["x"], float(d["fs"]), d["stage"]
    raw = mne.io.read_raw_edf(psg, include=["EEG Fpz-Cz"], preload=True, verbose="ERROR")
    fs = raw.info["sfreq"]
    x = raw.get_data()[0] * 1e6
    ann = mne.read_annotations(hyp)
    stage = np.full(x.size, -1, np.int8)  # -1 = unscored / movement
    for on, dur, desc in zip(ann.onset, ann.duration, ann.description):
        if desc in STAGE:
            a, b = int(round(on * fs)), int(round((on + dur) * fs))
            stage[a:min(b, x.size)] = STAGE[desc]
    np.savez_compressed(cp, x=x.astype(np.float32), fs=fs, stage=stage)
    return x.astype(np.float32), fs, stage
