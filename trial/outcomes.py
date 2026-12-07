"""Per-night outcomes, computed blind (no arm anywhere in this file).

All signals at FS = 100 Hz (the live pipeline's targeting rate); play_idx are 100 Hz indices.
Primary (P1) and secondaries are defined in docs/trial/preregistration.md; keep them in sync.
"""
import csv, os
import numpy as np
from scipy import signal

FS = 100.0
SW_BAND = (0.5, 4.0)        # slow-wave activity band
SO_BAND = (0.5, 2.0)        # truth-phase band (same as the slowphase benchmark)
P1_WIN = (0.5, 2.0)         # s after play: post-event window for P1
ART_WIN = (-1.0, 3.0)       # s around play checked for artifacts
ART_UV = 500.0              # |0.3-30 Hz signal| above this in ART_WIN drops the event
EPOCH_S = 30.0


def _bp(x, band, fs=FS, order=2):
    sos = signal.butter(order, band, btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def clean_events(x, play_idx, fs=FS, art_uv=ART_UV):
    """Drop events too close to the edges or with artifact amplitude around them."""
    play_idx = np.asarray(play_idx, int)
    a, b = int(ART_WIN[0] * fs), int(ART_WIN[1] * fs)
    ok = (play_idx + a >= 0) & (play_idx + b < x.size)
    p = play_idx[ok]
    broad = np.abs(_bp(x, (0.3, 30.0), fs))
    w = p[:, None] + np.arange(a, b)[None, :]
    good = broad[w].max(1) <= art_uv if p.size else np.zeros(0, bool)
    return p[good]


def evoked_swp(x, play_idx, fs=FS):
    """P1: log10 mean slow-wave (0.5-4 Hz) power, uV^2, in 0.5-2.0 s after each event."""
    p = clean_events(x, play_idx, fs)
    if p.size == 0:
        return np.nan, 0
    sw = _bp(x, SW_BAND, fs)
    w = p[:, None] + np.arange(int(P1_WIN[0] * fs), int(P1_WIN[1] * fs))[None, :]
    return float(np.log10(np.mean(sw[w] ** 2))), int(p.size)


def gate_epochs(x, gate, fs=FS, art_uv=ART_UV):
    """Indices of 30 s epochs fully inside the gate and free of artifact."""
    n = int(EPOCH_S * fs)
    k = x.size // n
    g = np.asarray(gate[: k * n], bool).reshape(k, n).all(1)
    broad = np.abs(_bp(x, (0.3, 30.0), fs))[: k * n].reshape(k, n).max(1)
    return np.flatnonzero(g & (broad <= art_uv)), n


def nrem_swa(x, gate, fs=FS):
    """S1: log10 mean slow-wave power over clean gate-on 30 s epochs (whole night)."""
    ep, n = gate_epochs(x, gate, fs)
    if ep.size == 0:
        return np.nan, 0.0
    sw = _bp(x, SW_BAND, fs)[: (x.size // n) * n].reshape(-1, n)[ep]
    return float(np.log10(np.mean(sw ** 2))), ep.size * EPOCH_S / 3600


def troughs(x, gate, fs=FS):
    """Negative half-wave minima of the zero-phase 0.5-2 Hz signal inside clean gate-on epochs."""
    ep, n = gate_epochs(x, gate, fs)
    so = _bp(x, SO_BAND, fs)
    mask = np.zeros(x.size, bool)
    for e in ep:
        mask[e * n:(e + 1) * n] = True
    down = np.flatnonzero((so[1:] < 0) & (so[:-1] >= 0)) + 1
    up = np.flatnonzero((so[1:] >= 0) & (so[:-1] < 0)) + 1
    out = []
    for d in down:
        j = np.searchsorted(up, d)
        if j < up.size:
            u = up[j]
            dur = (u - d) / fs
            if 0.25 <= dur <= 1.0 and mask[d:u].all():   # half-wave of a 0.5-2 Hz wave
                out.append(so[d:u].min())
    return np.array(out), ep.size * EPOCH_S / 3600


def sw_density(x, gate, thr_uv, fs=FS):
    """S2: slow waves per gate-on hour with trough <= thr_uv (thr fixed from adaptation nights)."""
    t, h = troughs(x, gate, fs)
    return (float((t <= thr_uv).sum() / h) if h > 0 else np.nan), h


def phase_accuracy(x, play_idx, fs=FS):
    """Manipulation check: % of events whose offline 0.5-2 Hz Hilbert phase at play time is
    within +-45 deg of the up-state peak (0 deg). Same truth as the Sleep-EDF benchmark."""
    p = clean_events(x, play_idx, fs)
    if p.size == 0:
        return np.nan
    ph = np.angle(signal.hilbert(_bp(x, SO_BAND, fs)))[p]
    return float(100 * np.mean(np.abs(ph) <= np.pi / 4))


def evoked_waveform(x, play_idx, fs=FS, pre=1.0, post=3.0):
    """Mean 0.5-4 Hz waveform around events (for the unblinded STIM vs SHAM figure)."""
    p = clean_events(x, play_idx, fs)
    sw = _bp(x, SW_BAND, fs)
    t = np.arange(-int(pre * fs), int(post * fs))
    p = p[(p + t[0] >= 0) & (p + t[-1] < x.size)]
    return t / fs, (sw[p[:, None] + t[None, :]].mean(0) if p.size else np.full(t.size, np.nan))


def night(x, gate, play_idx, thr_uv, fs=FS) -> dict:
    """All EEG outcomes for one night. x: uV at 100 Hz, gate: per-sample bool, play_idx: first
    clicks (or sham events) at 100 Hz.

    P1 = post-event slow-wave power relative to the same night's gate-on slow-wave power
    (log10 ratio). Normalizing within the night removes electrode-contact / amplitude
    differences between nights, which on Sleep-EDF cut the between-night SD 5x (0.198 -> 0.038
    log10). Post-event windows are ~5% of gate-on time, so a real click effect barely moves
    the denominator (slightly conservative)."""
    post, n_ev = evoked_swp(x, play_idx, fs)
    s1, gate_h = nrem_swa(x, gate, fs)
    s2, _ = sw_density(x, gate, thr_uv, fs)
    return {"p1_evoked_rel_log10": post - s1, "evoked_swp_abs_log10": post,
            "s1_nrem_swa_log10": s1, "s2_sw_per_h": s2,
            "phase_acc_pct": phase_accuracy(x, play_idx, fs), "n_events_clean": n_ev,
            "n_events_logged": int(len(play_idx)), "gate_clean_h": gate_h}


# ---- validity (preregistered) ------------------------------------------------------------
MIN_GATE_H = 1.0
MIN_EVENTS = 100


def valid(o: dict) -> bool:
    return (o["gate_clean_h"] >= MIN_GATE_H and o["n_events_clean"] >= MIN_EVENTS
            and np.isfinite(o["p1_evoked_rel_log10"]))


# ---- Whoop (secondary S3/S4), from the vault notes the laptop puller writes ---------------
def whoop_night(vault_dir, wake_date: str) -> dict:
    """Parse '07 Health/Whoop/<wake_date>.md' (wake-date naming). Missing -> NaNs."""
    p = os.path.join(vault_dir, "07 Health", "Whoop", f"{wake_date}.md")
    out = {"whoop_deep_h": np.nan, "whoop_asleep_h": np.nan, "whoop_eff_pct": np.nan,
           "whoop_disturbances": np.nan}
    if not os.path.exists(p):
        return out
    import re
    s = open(p, encoding="utf-8").read()
    for key, pat in [("whoop_deep_h", r"deep \(SWS\): ([0-9.]+)"), ("whoop_asleep_h", r"\nasleep: ([0-9.]+)"),
                     ("whoop_eff_pct", r"efficiency: ([0-9.]+)"), ("whoop_disturbances", r"disturbances: ([0-9]+)")]:
        m = re.search(pat, s)
        if m:
            out[key] = float(m.group(1))
    return out


def write_table(rows: list[dict], path: str):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
