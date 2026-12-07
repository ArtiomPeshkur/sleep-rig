"""Minimal live loop with BrainFlow (untested on hardware; Muse S Athena arrives Dec 2026).

    pip install "slowphase[live]"
    python examples/live_brainflow.py --board synthetic

Plays nothing: prints when a click would be issued. Add a wired-audio player before using it
in bed, and measure the real EEG + audio latency first (pass it as --latency).
"""
import argparse, time
import numpy as np
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from slowphase import PhaseTargeter

ap = argparse.ArgumentParser()
ap.add_argument("--board", default="synthetic", choices=["synthetic", "muse_s"])
ap.add_argument("--channel", type=int, default=0, help="index into the board's EEG channels")
ap.add_argument("--latency", type=float, default=0.055, help="s, EEG + audio, measured")
ap.add_argument("--minutes", type=float, default=2)
a = ap.parse_args()

bid = {"synthetic": BoardIds.SYNTHETIC_BOARD, "muse_s": BoardIds.MUSE_S_BOARD}[a.board]
board = BoardShim(bid, BrainFlowInputParams())
fs = BoardShim.get_sampling_rate(bid)
ch = BoardShim.get_eeg_channels(bid)[a.channel]
pt = PhaseTargeter(fs, latency_s=a.latency)
board.prepare_session(); board.start_stream()
t_end = time.time() + 60 * a.minutes
try:
    while time.time() < t_end:
        data = board.get_board_data()
        if data.shape[1]:
            # NOTE: no sleep gate here; pass gate_on from a causal NREM detector in real use
            for c in pt.push(data[ch], gate_on=True):
                print(f"click: decide @ sample {c.decision_idx}, play @ {c.play_idx} (trough {c.depth_uv:.0f} uV)")
        time.sleep(0.02)
finally:
    board.stop_stream(); board.release_session()
