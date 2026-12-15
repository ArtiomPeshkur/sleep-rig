"""Live run: band -> pipeline -> clicks, with full logging.

Modes: stim/sham both decide and send every click to `player` (for sham, build the player with
gain=0 so the audio path and timing are identical); nothing written or printed here depends on
which one it is. record = raw data only, no decisions. Every run writes:
  <out>.bin/.json   raw samples of all channels + host arrival time per packet
  <out>_clicks.csv  one row per click: decision/play sample, device and host times, late_s
  <out>_gate.csv     one row per second: device time, gate state
  <out>_summary.json packet sizes and intervals, compute time, late clicks, settings
"""
import csv
import json
import os
import signal as _sig
import time

import numpy as np

from .pipeline import Pipeline, DERIVATIONS
from .players import NullPlayer
from .gate import HeuristicGate
from .sources import Recorder

FIELDS = ["second", "decision_idx", "play_idx", "depth_uv", "t_dev_play", "t_host_play",
          "t_host_decided", "t_host_dac", "late_s", "slack_s"]


def run(source, out: str, mode: str = "sham", deriv: str = "fpz-m", budget_s: float = 0.055,
        gate: str = "heuristic", d_min_s: float = 0.0, minutes: float | None = None,
        player=None, second_click_s: float | None = None, meta: dict | None = None):
    names = [n for n in source.names]
    rec = Recorder(out, names, source.fs, {"decisions": mode != "record", "deriv": deriv, "budget_s": budget_s,
                                           "gate": gate, "d_min_s": d_min_s, **(meta or {})})
    pipe = Pipeline(source.fs, budget_s=budget_s, d_min_s=d_min_s, second_click_s=second_click_s) \
        if mode != "record" else None
    g = HeuristicGate(100.0) if gate == "heuristic" else True
    player = player if player is not None else NullPlayer(0.0)
    gf = open(out + "_gate.csv", "w")
    gf.write("t_dev_s,gate\n")
    n100 = 0
    f = open(out + "_clicks.csv", "w", newline="")
    w = csv.DictWriter(f, FIELDS)
    w.writeheader()
    sizes, arrivals, n_clicks, late = [], [], 0, []
    stop = {"v": False}
    _sig.signal(_sig.SIGINT, lambda *a: stop.__setitem__("v", True))
    t_end = time.perf_counter() + 60 * minutes if minutes else np.inf
    if hasattr(source, "stop_at"):  # lets a stalled source give up reconnecting at the end
        source.stop_at = t_end
    t_print = time.perf_counter()
    try:
        for ch, arr in source:
            rec.write(ch, arr)
            k = len(ch[names[0]])
            sizes.append(k)
            arrivals.append(arr)
            if pipe is not None:
                x = DERIVATIONS[deriv](ch)
                n_before = pipe.rs.n_out
                for ev in pipe.push(x, arr, g):
                    player.schedule(ev)
                    n_clicks += not ev.second
                    late.append(ev)
                for sec in range(n_before // 100 + (n_before % 100 > 0), pipe.rs.n_out // 100 + 1):
                    if sec * 100 >= n_before and sec * 100 < pipe.rs.n_out:
                        gf.write(f"{sec},{int(bool(getattr(g, 'state', True)))}\n")
            # write rows for clicks whose DAC time is now known
            done = [e for e in late if not np.isnan(e.t_host_dac)]
            for e in done:
                w.writerow({k_: getattr(e, k_) for k_ in FIELDS[:-1]} | {"slack_s": e.t_host_play - e.t_host_decided})
            late = [e for e in late if np.isnan(e.t_host_dac)]
            now = time.perf_counter()
            if now - t_print > 30:
                t_print = now
                gs = getattr(g, "state", None)
                print(f"[{time.strftime('%H:%M:%S')}] samples {rec.n}, clicks {n_clicks}, gate {gs}", flush=True)
            if stop["v"] or now > t_end:
                break
    finally:
        rec.close()
        f.close()
        gf.close()
        if hasattr(player, "close"):
            player.close()
        arr = np.array(arrivals)
        summ = {"samples": rec.n, "fs": source.fs, "packets": len(sizes),
                "samples_per_read": {str(int(s)): int(c) for s, c in zip(*np.unique(sizes, return_counts=True))},
                "read_interval_ms_p50_p99": [float(1e3 * np.percentile(np.diff(arr), q)) for q in (50, 99)] if arr.size > 2 else None,
                "effective_fs": float((rec.n - sizes[-1]) / (arr[-1] - arr[0])) if arr.size > 2 else None,
                "clicks": n_clicks}
        if hasattr(source, "reconnects"):
            summ["reconnects"] = source.reconnects
        if pipe is not None and pipe.compute_s:
            summ["compute_ms_p50_p99"] = [float(1e3 * np.percentile(pipe.compute_s, q)) for q in (50, 99)]
        with open(out + "_summary.json", "w") as fo:
            json.dump(summ, fo, indent=1)
        print(json.dumps(summ, indent=1))
    return summ
