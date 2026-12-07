"""Blind outcome table -> lock -> unblind. The order is enforced:

  compute   per-session outcomes from the night files (no arm involved)
  lock      SHA-256 of outcomes.csv + morning.csv + sessions.csv -> lock.json
            (commit and push lock.json, or post the hash on OSF, BEFORE unblinding)
  unblind   refuses unless the three files still match lock.json; reveals arms, checks
            the allocation commitment, runs the preregistered tests, writes results.md
"""
import csv, datetime as dt, hashlib, json, os
import numpy as np

from . import outcomes as O, stats as S
from .allocation import SealedAllocation
from .blind import read_sessions
from .morning import read as read_morning

LOCKED = ["outcomes.csv", "morning.csv", "sessions.csv"]
PRIMARY = "p1_evoked_rel_log10"
SECONDARY = ["evoked_swp_abs_log10", "s1_nrem_swa_log10", "s2_sw_per_h", "whoop_deep_h", "whoop_eff_pct", "quality", "kss"]


# ---------------- loading the live pipeline's files ------------------------------------------
def _resample_to_100(x, fs):
    from scipy import signal
    from fractions import Fraction
    fr = Fraction(100, int(round(fs))).limit_denominator(1000)
    return signal.resample_poly(x, fr.numerator, fr.denominator)


def load_night(run_dir, stem, channel="AF7"):
    """Returns (x_uV_100Hz, gate_bool_100Hz, first_click_play_idx_100Hz).

    Fallback format (tests, simulations): <stem>.npz with x (100 Hz, uV), gate, play_idx.
    Live format (rig/ on branch claude/project-thread-3bm25b): <stem>.bin/.json read with
    rig.sources.read_recording, <stem>_gate.csv (t_dev_s, gate per second), <stem>_clicks.csv
    (play_idx at 100 Hz, optional 'second' column). channel: a name, or 'A-B' for A minus B.
    VERIFY against the merged rig API before night 1; this adapter was written from its spec."""
    npz = os.path.join(run_dir, stem + ".npz")
    if os.path.exists(npz):
        d = np.load(npz)
        return d["x"].astype(float), d["gate"].astype(bool), d["play_idx"].astype(int)
    from rig.sources import read_recording  # noqa: live pipeline package
    rec = read_recording(os.path.join(run_dir, stem))
    data, names, fs = rec["data"], list(rec["channels"]), float(rec.get("fs", 256.0))
    idx = data[:, 1].astype(int)
    def col(n):
        v = np.full(idx.max() + 1, np.nan)
        v[idx] = data[:, 2 + names.index(n)]
        ok = np.isfinite(v)
        v[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), v[ok])
        return v, ok
    if "-" in channel:
        a, b = channel.split("-")
        (va, oa), (vb, ob) = col(a), col(b)
        raw, have = va - vb, oa & ob
    else:
        raw, have = col(channel)
    x = _resample_to_100(raw, fs)
    have100 = _resample_to_100(have.astype(float), fs) > 0.99
    gate = np.zeros(x.size, bool)
    with open(os.path.join(run_dir, stem + "_gate.csv"), newline="") as f:
        for r in csv.DictReader(f):
            a = int(float(r["t_dev_s"]) * 100)
            gate[a:a + 100] = r["gate"] in ("1", "True", "true")
    gate &= have100
    play = []
    with open(os.path.join(run_dir, stem + "_clicks.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if str(r.get("second", "False")).lower() in ("1", "true"):
                continue
            play.append(int(float(r["play_idx"])))
    return x, gate, np.array(play, int)


# ---------------- calibration (adaptation nights, before session 1) --------------------------
def calibrate(trial_dir, run_dir, stems, channel="AF7", pct=20.0):
    """Fix the slow-wave amplitude threshold for S2 from adaptation nights, before randomized
    session 1. Writes calibration.json; refuses if any randomized session already exists."""
    trial_dir = os.path.expanduser(trial_dir)
    os.makedirs(trial_dir, exist_ok=True)
    if read_sessions(trial_dir):
        raise RuntimeError("randomized sessions already started; calibration must come first")
    tr = []
    for s in stems:
        x, gate, _ = load_night(run_dir, s, channel)
        t, _ = O.troughs(x, gate)
        tr.append(t)
    thr = float(np.percentile(np.concatenate(tr), pct))
    cal = {"thr_uv": thr, "pct": pct, "channel": channel, "adaptation_stems": list(stems),
           "written_local": dt.datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(trial_dir, "calibration.json"), "w") as f:
        json.dump(cal, f, indent=1)
    return cal


def _wake_date(started_local: str) -> str:
    return (dt.datetime.fromisoformat(started_local) + dt.timedelta(hours=10)).date().isoformat()


def compute(trial_dir, run_dir, vault_dir=None):
    """Blind per-session outcome table -> <trial_dir>/outcomes.csv."""
    trial_dir = os.path.expanduser(trial_dir)
    cal = json.load(open(os.path.join(trial_dir, "calibration.json")))
    morning = {int(r["session"]): r for r in read_morning(trial_dir)}
    rows = []
    for s in read_sessions(trial_dir):
        n = int(s["session"])
        row = {"session": n, "stem": s["stem"], "wake_date": _wake_date(s["started_local"])}
        try:
            x, gate, play = load_night(run_dir, s["stem"], cal["channel"])
            o = O.night(x, gate, play, cal["thr_uv"])
            o["valid"] = int(O.valid(o))
        except FileNotFoundError:
            o = {"valid": 0}
        row.update(o)
        if vault_dir:
            row.update(O.whoop_night(vault_dir, row["wake_date"]))
        m = morning.get(n, {})
        for k in ("quality", "refreshed", "kss"):
            row[k] = float(m[k]) if m.get(k, "") != "" else np.nan
        rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("session", "stem", "wake_date", "valid"), k))
    with open(os.path.join(trial_dir, "outcomes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, restval="")
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------- lock / unblind ---------------------------------------------------------------
def _hashes(trial_dir):
    out = {}
    for name in LOCKED:
        p = os.path.join(trial_dir, name)
        out[name] = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    return out


def lock(trial_dir):
    trial_dir = os.path.expanduser(trial_dir)
    p = os.path.join(trial_dir, "lock.json")
    if os.path.exists(p):
        raise FileExistsError("already locked")
    d = {"locked_local": dt.datetime.now().isoformat(timespec="seconds"), "sha256": _hashes(trial_dir)}
    json.dump(d, open(p, "w"), indent=1)
    return d


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def unblind(trial_dir, alloc: SealedAllocation, n_perm=20000):
    trial_dir = os.path.expanduser(trial_dir)
    lk = json.load(open(os.path.join(trial_dir, "lock.json")))
    if lk["sha256"] != _hashes(trial_dir):
        raise RuntimeError("outcomes/morning/sessions changed after lock; unblinding refused")
    arms_all, salt = alloc.reveal("I have locked the outcomes")
    from .allocation import commitment
    assert commitment(arms_all, salt) == alloc.commitment
    rows = list(csv.DictReader(open(os.path.join(trial_dir, "outcomes.csv"))))
    morning = {int(r["session"]): r for r in read_morning(trial_dir)}
    arms = [arms_all[int(r["session"]) - 1] for r in rows]
    valid = np.array([r.get("valid") == "1" for r in rows])
    res = []
    for k in [PRIMARY] + SECONDARY:
        y = np.array([_f(r.get(k)) for r in rows])
        if k.startswith(("p1", "evoked", "s1", "s2")):
            y[~valid] = np.nan   # EEG outcomes need a valid night; Whoop/ratings do not
        d, p = S.randomization_test(y, arms, alloc.block, n_perm)
        lo, hi = S.diff_ci(y, arms)
        nst = int(np.sum(np.isfinite(y) & (np.array(arms) == "STIM")))
        nsh = int(np.sum(np.isfinite(y) & (np.array(arms) == "SHAM")))
        res.append({"outcome": k, "n_stim": nst, "n_sham": nsh, "diff": d, "ci_lo": lo, "ci_hi": hi,
                    "g": S.hedges_g(y, arms), "p": p})
    padj = S.holm([r["p"] for r in res[1:]])
    for r, q in zip(res[1:], padj):
        r["p_holm"] = float(q)
    res[0]["p_holm"] = res[0]["p"]
    guesses = [morning.get(int(r["session"]), {}).get("guess", "dk") for r in rows]
    bi = S.bang_index(guesses, arms)
    with open(os.path.join(trial_dir, "unblinded.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "arm", "guess"])
        for r, a, g in zip(rows, arms, guesses):
            w.writerow([r["session"], a, g])
    lines = [f"# Blinded CLAS n-of-1: results (unblinded {dt.datetime.now().isoformat(timespec='seconds')})",
             "", f"Allocation commitment verified: {alloc.commitment}", "",
             "| outcome | n STIM | n SHAM | STIM-SHAM | 95% CI (Welch) | Hedges g | p (randomization) | p Holm |",
             "|---|---|---|---|---|---|---|---|"]
    for r in res:
        lines.append(f"| {r['outcome']} | {r['n_stim']} | {r['n_sham']} | {r['diff']:.3f} | "
                     f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | {r['g']:.2f} | {r['p']:.4f} | {r['p_holm']:.4f} |")
    pr = res[0]["diff"]
    lines += ["", f"P1 as a ratio: STIM post-event slow-wave power (relative to the night's NREM SWA) = {100 * (10 ** pr - 1):+.1f}% vs SHAM.",
              "", f"Bang blinding index: STIM {bi['STIM']:+.2f}, SHAM {bi['SHAM']:+.2f} "
              "(0 = chance; above ~0.2 on STIM means the clicks were noticed).", ""]
    open(os.path.join(trial_dir, "results.md"), "w").write("\n".join(lines))
    return res, bi
