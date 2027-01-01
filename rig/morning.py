"""Morning report for a record-only night: python -m rig morning [stem]

Reads <stem>.bin/.json (and <stem>_2, _3 ... if the recorder was restarted), never writes to them.
Prints, all measured from the file:
  - hours recorded vs hours the recorder ran, dropouts (gaps >= 5 s), reconnects
  - per channel: % of time at the +/-725 uV limit, % of 30 s epochs with usable signal
  - hour by hour: % of usable epochs (when the band slipped or the battery ran out)
and, only if YASA is installed, a sleep-stage guess from the Fpz-mastoid derivation. YASA was
trained on central electrodes (C4-M1), not the forehead, so the stages are labelled a guess.
Writes <stem>_morning.txt (and <stem>_hypnogram.csv with YASA) next to the recording.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CH = ["TP9", "AF7", "AF8", "TP10"]
RAIL_UV = 725.0
EPOCH_S = 30


def load(stem: str):
    """(fs, {column: array}) for a whole recording; (None, {}) if empty or missing."""
    try:
        with open(stem + ".json") as f:
            h = json.load(f)
        a = np.fromfile(stem + ".bin", dtype=np.float64)
    except (OSError, ValueError):
        return None, {}
    k = len(h["columns"])
    a = a[: a.size // k * k].reshape(-1, k)
    if not len(a):
        return None, {}
    return h["fs"], {c: a[:, i] for i, c in enumerate(h["columns"])}


def parts(stem: str) -> list:
    """The stem plus the restarts night.py writes as <stem>_2, <stem>_3 ..."""
    extra = [s[:-5] for s in glob.glob(glob.escape(stem) + "_*.json") if re.fullmatch(r"_\d+", s[len(stem):-5])]
    return [stem] + sorted(extra, key=lambda s: int(s.rsplit("_", 1)[1]))


def latest_stem() -> str:
    js = [j for j in glob.glob(os.path.join(ROOT, "runs", "*.json"))
          if not re.search(r"(_summary|_\d+)\.json$", j) and os.path.exists(j[:-5] + ".bin")]
    if not js:
        sys.exit("No recording found in runs/.")
    return max(js, key=os.path.getmtime)[:-5]


def epoch_ok(x: dict, fs: float) -> dict:
    """{channel: bool array per 30 s epoch}: no sample at the limit, not flat, not noisy."""
    sos, n = butter(2, [0.5, 40], "band", fs=fs, output="sos"), int(EPOCH_S * fs)
    ne = len(x[CH[0]]) // n
    out = {}
    for c in CH:
        v = np.asarray(x[c][: ne * n], float)
        rail = (np.abs(v) >= RAIL_UV).reshape(ne, n).any(1)
        y = sosfiltfilt(sos, v - np.median(v)).reshape(ne, n)
        sd = 1.4826 * np.median(np.abs(y - np.median(y, 1, keepdims=True)), 1)
        out[c] = ~rail & (sd >= 0.5) & (sd <= 60)
    return out


def stage(x: dict, fs: float, stem: str):
    """YASA stages on Fpz-M (= -(TP9+TP10)/2, the band is referenced to Fpz); None without YASA."""
    try:
        import mne
        import yasa
    except ImportError:
        return None
    sig = -(np.asarray(x["TP9"], float) + np.asarray(x["TP10"], float)) / 2 * 1e-6
    raw = mne.io.RawArray(sig[None], mne.create_info(["Fpz-M"], fs, "eeg"), verbose=False)
    hyp = yasa.SleepStaging(raw, eeg_name="Fpz-M").predict()
    hyp = np.asarray(hyp.hypno if hasattr(hyp, "hypno") else hyp).astype(str)
    np.savetxt(stem + "_hypnogram.csv", hyp, fmt="%s", header="stage per 30 s epoch (YASA on Fpz-M, a guess)")
    return hyp


def report(stem: str) -> list:
    L = [f"Morning report: {os.path.basename(stem)}", ""]
    total_rec, total_span, all_x, fs = 0.0, 0.0, [], None
    for s in parts(stem):
        fs_s, x = load(s)
        if not x:
            L.append(f"{os.path.basename(s)}: nothing recorded")
            continue
        fs = fs_s
        t = x["arrival_t"]
        d = np.diff(t)
        gaps, span, rec = d[d >= 5], max(t[-1] - t[0], 1e-9), len(t) / fs
        total_rec, total_span = total_rec + rec, total_span + span
        L.append(f"{os.path.basename(s)}: {rec / 3600:.2f} h of samples over {span / 3600:.2f} h "
                 f"({min(100 * rec / span, 100):.1f}%), {gaps.size} dropouts ({gaps.sum() / 60:.1f} min)")
        try:
            with open(s + "_summary.json") as f:
                L.append(f"  reconnects: {json.load(f).get('reconnects', '?')}")
        except (OSError, ValueError):
            pass
        all_x.append(x)
    if not all_x:
        return L + ["", "Verdict: nothing was recorded."]
    x = {c: np.concatenate([p[c] for p in all_x]) for c in all_x[0]}
    ok = epoch_ok(x, fs)
    ne = len(next(iter(ok.values())))
    L += ["", f"Total: {total_rec / 3600:.2f} h of samples, {ne} epochs of 30 s", "",
          "Channel  at limit  usable epochs"]
    for c in CH:
        L.append(f"{c:<8} {100 * np.mean(np.abs(x[c]) >= RAIL_UV):6.2f}%  {100 * ok[c].mean():6.1f}%")
    both = ok["TP9"] & ok["TP10"]  # what the Fpz-M derivation needs
    L += ["", f"Usable for Fpz-M (TP9 and TP10 both good): {100 * both.mean():.1f}%", "", "Hour by hour (Fpz-M usable):"]
    per_h = 3600 // EPOCH_S
    for i in range(0, ne, per_h):
        L.append(f"  hour {i // per_h + 1}: {100 * both[i:i + per_h].mean():5.1f}%")
    hyp = stage(x, fs, stem)
    L.append("")
    if hyp is None:
        L.append("Sleep stages: not computed (YASA is not installed in this Python).")
    else:
        L.append("Sleep stages (GUESS: YASA on the forehead, it was trained on C4-M1):")
        for s_ in ["W", "N1", "N2", "N3", "R"]:
            L.append(f"  {s_:<3} {np.sum(hyp == s_) * EPOCH_S / 60:6.0f} min")
    v = "CLEAN" if both.mean() >= 0.8 and total_rec >= 4 * 3600 else "NOT CLEAN"
    L += ["", f"Verdict: {v} (rule: >= 4 h of samples and >= 80% of epochs usable on TP9+TP10)"]
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rig morning", description="report on a recorded night")
    ap.add_argument("stem", nargs="?", help="runs/<name> without extension; default: newest in runs/")
    a = ap.parse_args(argv)
    stem = a.stem[:-5] if a.stem and a.stem.endswith(".json") else (a.stem or latest_stem())
    lines = report(stem)
    text = "\n".join(lines)
    print(text)
    with open(stem + "_morning.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
