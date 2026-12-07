"""Replay a Sleep-EDF night through the full live path and score it.

Path: Fpz-Cz 100 Hz -> upsample to 256 Hz (stand-in for the band) -> 12-sample packets with
simulated BLE delay -> StreamResampler back to 100 Hz -> gate -> PhaseTargeter -> scheduler ->
NullPlayer (fixed audio latency). Score = offline true phase (filtfilt 0.5-2 Hz + Hilbert, the
benchmark's truth) at the moment the sound leaves the player. Also scores the bare benchmark
path (PhaseTargeter at 100 Hz, oracle gate, ideal fixed latency) on the same crop for reference.
"""
import argparse
import time

import numpy as np
from scipy import signal

from slowphase import PhaseTargeter
from .gate import OracleGate, HeuristicGate
from .pipeline import Pipeline
from .players import NullPlayer
from .sources import ReplaySource, load_sleepedf_night, crop_to_sleep


def truth_phase(x, fs):
    sos = signal.butter(2, (0.5, 2.0), btype="band", fs=fs, output="sos")
    return np.angle(signal.hilbert(signal.sosfiltfilt(sos, x)))


def score(play_t, truth, fs, stage):
    """play_t: seconds from crop start. Returns dict."""
    idx = np.round(np.asarray(play_t) * fs).astype(int)
    idx = idx[(idx >= 0) & (idx < truth.size)]
    ph = truth[idx]
    hit = np.abs(ph) <= np.pi / 4
    nrem_h = (((stage == 2) | (stage == 3)).sum() / fs / 3600)
    in_nrem = np.isin(stage[idx], (2, 3))
    return {"clicks": int(idx.size), "hit_pct": 100 * hit.mean() if idx.size else np.nan,
            "on_target_per_h_nrem": hit.sum() / nrem_h, "pct_in_n2n3": 100 * in_nrem.mean() if idx.size else np.nan,
            "mean_err_deg": float(np.rad2deg(np.angle(np.mean(np.exp(1j * ph))))) if idx.size else np.nan}


def bench_path(x, fs, stage, latency_s=0.055):
    pt = PhaseTargeter(fs, latency_s=latency_s)
    g = (stage == 2) | (stage == 3)
    play = []
    for a in range(0, x.size, 12):
        play += [c.play_idx / fs for c in pt.push(x[a:a + 12], g[a:a + 12])]
    return play


def live_path(x, fs, stage, budget_s=0.1, gate="oracle", packet=12, d_min_s=0.015, jitter_s=0.010,
              audio_s=0.020, clock_dmin_s=None, fs_dev=256.0, seed=0):
    src = ReplaySource(x, fs, fs_dev=fs_dev, packet=packet, d_min_s=d_min_s, jitter_mean_s=jitter_s, seed=seed)
    pipe = Pipeline(fs_dev, budget_s=budget_s, d_min_s=d_min_s if clock_dmin_s is None else clock_dmin_s)
    g = OracleGate(stage) if gate == "oracle" else HeuristicGate(fs) if gate == "heuristic" else True
    player = NullPlayer(audio_s)
    evs = []
    for ch, arr in src:
        for ev in pipe.push(ch["EEG"], arr, g):
            evs.append(player.schedule(ev))
    return evs, pipe


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rig replay")
    ap.add_argument("night", help="Sleep-EDF night, e.g. SC4001E")
    ap.add_argument("--raw", default="data/sedf")
    ap.add_argument("--budget", type=float, nargs="+", default=[0.055, 0.08, 0.1, 0.15])
    ap.add_argument("--gate", default="oracle", choices=["oracle", "heuristic", "none"])
    ap.add_argument("--packet", type=int, default=12)
    ap.add_argument("--dmin", type=float, default=0.015)
    ap.add_argument("--jitter", type=float, default=0.010)
    ap.add_argument("--audio", type=float, default=0.020)
    a = ap.parse_args(argv)
    x, fs, st = load_sleepedf_night(a.night, a.raw)
    lo, hi = crop_to_sleep(st, fs)
    x, st = x[lo:hi], st[lo:hi]
    tr = truth_phase(x, fs)
    r = score(bench_path(x, fs, st), tr, fs, st)
    print(f"{a.night}: {len(x) / fs / 3600:.1f} h crop, N2+N3 {((st == 2) | (st == 3)).sum() / fs / 3600:.1f} h")
    print(f"benchmark path (100 Hz, oracle gate, ideal 55 ms): {r}")
    for b in a.budget:
        t0 = time.time()
        evs, pipe = live_path(x, fs, st, budget_s=b, gate=a.gate, packet=a.packet, d_min_s=a.dmin,
                              jitter_s=a.jitter, audio_s=a.audio)
        play = [e.t_host_dac for e in evs]
        late = np.array([e.late_s for e in evs])
        r = score(play, tr, fs, st)
        r["late_pct"] = 100 * (late > 1e-4).mean() if late.size else np.nan
        r["compute_ms_p99"] = 1e3 * np.percentile(pipe.compute_s, 99)
        print(f"live path budget {b * 1e3:.0f} ms, gate={a.gate}: "
              + ", ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items())
              + f"  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
