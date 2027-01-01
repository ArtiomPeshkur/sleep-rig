"""Morning report for a record-only night: python -m rig morning [stem]

Reads <stem>.bin/.json (and <stem>_2, _3 ... if the recorder was restarted), never writes to them.
Prints, all measured from the file:
  - hours recorded vs hours the recorder ran, dropouts (gaps >= 5 s), reconnects
  - per channel: % of time at the +/-725 uV limit, % of 30 s epochs with usable signal
  - clock hour by clock hour: % of usable epochs (when the band slipped or the battery ran out)
and, only if YASA is installed, a sleep-stage guess from the Fpz-mastoid derivation. YASA was
trained on central electrodes (C4-M1), not the forehead, so the stages are labelled a guess.
Writes <stem>_morning.txt (and <stem>_hypnogram.csv with YASA) next to the recording.

Clock: arrival_t is time.perf_counter(), not wall time. The recorder's header stores a wall/perf
pair ("clock"); older recordings have none, so their clock is anchored on the .bin modification
time (= when the last sample was written). Tonight's 2027-01-01 night is such an older recording.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CH = ["TP9", "AF7", "AF8", "TP10"]
RAIL_UV = 720.0        # same as night.py; the Athena clips at +/-725
EPOCH_S = 30
GAP_S = 5.0          # a dropout: no samples for this long
MIN_STAGE_S = 600    # YASA only on contiguous stretches this long
NAMES = {"WAKE": "W", "W": "W", "REM": "R", "R": "R", "N1": "N1", "N2": "N2", "N3": "N3"}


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


def segments(wall: np.ndarray, fs: float) -> list:
    """[(i0, i1)] sample ranges with no gap >= GAP_S inside."""
    cut = np.flatnonzero(np.diff(wall) >= GAP_S) + 1
    edges = np.r_[0, cut, len(wall)]
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def epoch_ok(x: dict, fs: float, i0: int, i1: int) -> dict:
    """{channel: bool per 30 s epoch} in samples i0..i1: no sample at the limit, not flat, not noisy."""
    n = int(EPOCH_S * fs)
    ne = (i1 - i0) // n
    if ne == 0:
        return {c: np.zeros(0, bool) for c in CH}
    sos, out = butter(2, [0.5, 40], "band", fs=fs, output="sos"), {}
    for c in CH:
        v = np.asarray(x[c][i0: i0 + ne * n], float)
        rail = (np.abs(v) >= RAIL_UV).reshape(ne, n).any(1)
        y = sosfiltfilt(sos, v - np.median(v)).reshape(ne, n)
        sd = 1.4826 * np.median(np.abs(y - np.median(y, 1, keepdims=True)), 1)
        out[c] = ~rail & (sd >= 0.5) & (sd <= 60)
    return out


def stage_segment(x: dict, fs: float, i0: int, i1: int):
    """YASA stages on Fpz-M (= -(TP9+TP10)/2; the band is referenced to Fpz); None without YASA."""
    try:
        import mne
        import yasa
    except ImportError:
        return None
    sig = -(np.asarray(x["TP9"][i0:i1], float) + np.asarray(x["TP10"][i0:i1], float)) / 2 * 1e-6
    raw = mne.io.RawArray(sig[None], mne.create_info(["Fpz-M"], fs, "eeg"), verbose=False)
    hyp = yasa.SleepStaging(raw, eeg_name="Fpz-M").predict()
    st = np.asarray(hyp.hypno if hasattr(hyp, "hypno") else hyp).astype(str)
    return np.array([NAMES.get(v.upper(), v) for v in st])  # YASA 0.7+: WAKE/REM


def have_yasa() -> bool:
    try:
        import mne  # noqa: F401
        import yasa  # noqa: F401
        return True
    except ImportError:
        return False


def to_wall(stem: str, t: np.ndarray) -> np.ndarray:
    """arrival_t (perf_counter) -> wall clock: the header's wall/perf pair if the recorder wrote
    one, else the .bin modification time as the time of the last sample (wrong after a copy
    that does not keep mtimes)."""
    try:
        with open(stem + ".json") as f:
            c = json.load(f)["clock"]
        return c["wall"] + (t - c["perf"])
    except (OSError, ValueError, KeyError, TypeError):
        return os.path.getmtime(stem + ".bin") - (t[-1] - t)


def hhmm(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


def report(stem: str) -> list:
    L = [f"Morning report: {os.path.basename(stem)}", ""]
    total_rec = 0.0
    ep_t, ep_ok, hyp_rows, fs = [], {c: [] for c in CH}, [], None
    staged, yasa_ok = False, have_yasa()
    for s in parts(stem):
        fs_s, x = load(s)
        if not x:
            L.append(f"{os.path.basename(s)}: nothing recorded")
            continue
        fs = fs_s
        t = x["arrival_t"]
        wall = to_wall(s, t)
        d = np.diff(t)
        gaps, span, rec = d[d >= GAP_S], max(t[-1] - t[0], 1e-9), len(t) / fs
        total_rec += rec
        L.append(f"{os.path.basename(s)}: {hhmm(wall[0])}-{hhmm(wall[-1])}, {rec / 3600:.2f} h of samples over "
                 f"{span / 3600:.2f} h ({min(100 * rec / span, 100):.1f}%), {gaps.size} dropouts ({gaps.sum() / 60:.1f} min)")
        try:
            with open(s + "_summary.json") as f:
                L.append(f"  reconnects: {json.load(f).get('reconnects', '?')}")
        except (OSError, ValueError):
            pass
        n = int(EPOCH_S * fs)
        prev_end = None
        for i0, i1 in segments(wall, fs):
            if prev_end is not None:  # the gap before this segment, in 30 s steps
                for g in np.arange(prev_end, wall[i0] - 1e-6, EPOCH_S):
                    hyp_rows.append((g, "gap"))
            ok = epoch_ok(x, fs, i0, i1)
            ne = len(ok[CH[0]])
            et = wall[i0] + np.arange(ne) * EPOCH_S
            ep_t.append(et)
            for c in CH:
                ep_ok[c].append(ok[c])
            hyp = stage_segment(x, fs, i0, i0 + ne * n) if yasa_ok and ne * EPOCH_S >= MIN_STAGE_S else None
            if hyp is not None:
                staged = True
                hyp_rows += list(zip(et, hyp[:ne]))
            else:
                hyp_rows += [(e, "unstaged") for e in et]
            prev_end = et[-1] + EPOCH_S if ne else wall[i1 - 1]  # end of the last whole epoch
    if fs is None:
        return L + ["", "Verdict: nothing was recorded."]
    ep_t = np.concatenate(ep_t)
    ok = {c: np.concatenate(ep_ok[c]) for c in CH}
    ne = ep_t.size
    if ne == 0:
        return L + ["", f"Total: {total_rec:.0f} s of samples", "Verdict: NOT CLEAN: under 30 s"]
    L += ["", f"Total: {total_rec / 3600:.2f} h of samples, {ne} epochs of 30 s", "",
          "Channel  at limit  usable epochs"]
    lim = rail_fraction(stem)
    for c in CH:
        L.append(f"{c:<8} {100 * lim[c]:6.2f}%  {100 * ok[c].mean():6.1f}%")
    both = ok["TP9"] & ok["TP10"]  # what the Fpz-M derivation needs
    L += ["", f"Usable for Fpz-M (TP9 and TP10 both good): {100 * both.mean():.1f}%", "",
          "By clock hour (recorded epochs, Fpz-M usable):"]
    hour = np.floor(ep_t / 3600) * 3600
    for h in np.unique(hour):
        m = hour == h
        L.append(f"  {hhmm(h)}-{hhmm(h + 3600)}: {m.sum() * EPOCH_S / 60:3.0f} min recorded, "
                 f"{100 * both[m].mean():5.1f}% usable")
    L.append("")
    if not yasa_ok:
        L.append("Sleep stages: not computed (YASA is not installed in this Python).")
    elif not staged:
        L.append(f"Sleep stages: not computed (no stretch without dropouts of {MIN_STAGE_S // 60} min or more).")
    else:
        hyp_rows.sort()
        with open(stem + "_hypnogram.csv", "w", encoding="utf-8") as f:
            f.write("# stage per 30 s epoch, YASA on Fpz-M (a GUESS); gap = no samples; unstaged = stretch < 10 min\n")
            f.write("clock,stage\n")
            for tt, st in hyp_rows:
                f.write(f"{time.strftime('%H:%M:%S', time.localtime(tt))},{st}\n")
        st = np.array([r[1] for r in hyp_rows])
        L.append("Sleep stages (GUESS: YASA on the forehead, it was trained on C4-M1):")
        for s_ in ["W", "N1", "N2", "N3", "R", "unstaged", "gap"]:
            L.append(f"  {s_:<8} {np.sum(st == s_) * EPOCH_S / 60:6.0f} min")
    v = "CLEAN" if both.mean() >= 0.8 and total_rec >= 4 * 3600 else "NOT CLEAN"
    L += ["", f"Verdict: {v} (rule: >= 4 h of samples and >= 80% of epochs usable on TP9+TP10)"]
    return L


def rail_fraction(stem: str) -> dict:
    """{channel: fraction of all samples at the +/-725 uV limit}, over every part."""
    hit, tot = {c: 0 for c in CH}, 0
    for s in parts(stem):
        _, x = load(s)
        if not x:
            continue
        tot += len(x[CH[0]])
        for c in CH:
            hit[c] += int(np.sum(np.abs(x[c]) >= RAIL_UV))
    return {c: hit[c] / max(tot, 1) for c in CH}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rig morning", description="report on a recorded night")
    ap.add_argument("stem", nargs="?", help="runs/<name> without extension; default: newest in runs/")
    a = ap.parse_args(argv)
    stem = a.stem[:-5] if a.stem and a.stem.endswith(".json") else (a.stem or latest_stem())
    text = "\n".join(report(stem))
    print(text)
    with open(stem + "_morning.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
