"""python -m rig {live,night,morning,replay,audio-test,tap-test} ... (see rig/README.md)"""
import argparse
import os
import sys
import time


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "replay":
        from .replay import main as rmain
        return rmain(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "morning":
        from .morning import main as mmain
        return sys.exit(mmain(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "night":
        from .night import main as nmain
        return sys.exit(nmain(sys.argv[2:]))
    ap = argparse.ArgumentParser(prog="python -m rig")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live", help="stream the band, decide, click (or sham/record)")
    lv.add_argument("--source", default="athena", choices=["athena", "muse_s", "muse_2", "synthetic", "lsl", "recording"])
    lv.add_argument("--mac", default="")
    lv.add_argument("--preset", default="", help="BrainFlow other_info, e.g. 'preset=p1041;low_latency=true'")
    lv.add_argument("--lsl-name", default="EEG")
    lv.add_argument("--recording", help="stem of a rig recording to replay with its real packet times")
    lv.add_argument("--mode", default="sham", choices=["stim", "sham", "record"])
    lv.add_argument("--deriv", default="fpz-m", help="fpz-m | fpz-tp9 | fpz-tp10 | af-mean | raw")
    lv.add_argument("--budget", type=float, default=0.055, help="s from EEG sample to sound")
    lv.add_argument("--gate", default="heuristic", choices=["heuristic", "none"])
    lv.add_argument("--dmin", type=float, default=0.0, help="s, radio delay from tap-test")
    lv.add_argument("--audio-extra", type=float, default=0.0, help="s, from audio-test")
    lv.add_argument("--audio-device", default=None)
    lv.add_argument("--dbfs", type=float, default=-30.0)
    lv.add_argument("--second-click", type=float, default=None, help="s after the first (Ngo: 1.075)")
    lv.add_argument("--minutes", type=float, default=None)
    lv.add_argument("--out", default=None)
    at = sub.add_parser("audio-test", help="round-trip audio latency through the mic")
    at.add_argument("--device", default=None)
    tt = sub.add_parser("tap-test", help="Bluetooth EEG delay from electrode taps + mic")
    tt.add_argument("--board", default="athena")
    tt.add_argument("--channel", default="TP9")
    tt.add_argument("--seconds", type=int, default=60)
    a = ap.parse_args()

    if a.cmd == "audio-test":
        from .latency import audio_test
        audio_test(a.device)
    elif a.cmd == "tap-test":
        from .latency import tap_test
        tap_test(a.board, a.channel, a.seconds)
    else:
        if a.dbfs > -10:
            sys.exit("--dbfs above -10 refused: start quiet and raise the OS volume instead")
        from .sources import BrainFlowSource, LSLSource, RecordingSource
        if a.source == "lsl":
            src = LSLSource(a.lsl_name)
        elif a.source == "recording":
            src = RecordingSource(a.recording)
        else:
            src = BrainFlowSource(a.source, mac=a.mac, other_info=a.preset)
        deriv = a.deriv if a.source not in ("recording",) or a.deriv != "fpz-m" or "TP9" in src.names else "raw"
        player = None
        if a.mode in ("stim", "sham") and a.source != "recording":
            from .players import SoundDevicePlayer  # sham = same stream, zero waveform
            dev = int(a.audio_device) if a.audio_device and a.audio_device.isdigit() else a.audio_device
            player = SoundDevicePlayer(dev, dbfs=a.dbfs, extra_latency_s=a.audio_extra,
                                       gain=1.0 if a.mode == "stim" else 0.0)
            print(f"audio: PortAudio reported output latency {1e3 * player.reported_latency_s:.1f} ms")
        out = a.out or os.path.join("runs", time.strftime("%Y-%m-%d_%H%M"))
        from .live import run
        run(src, out, mode=a.mode, deriv=deriv, budget_s=a.budget, gate=a.gate, d_min_s=a.dmin,
            minutes=a.minutes, player=player, second_click_s=a.second_click,
            meta={"source": a.source, "audio_extra_s": a.audio_extra, "dbfs": a.dbfs})


if __name__ == "__main__":
    main()
