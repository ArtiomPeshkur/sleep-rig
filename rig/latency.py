"""Latency measurements on the real hardware. Both UNTESTED: written before the band arrived.

audio-test  Plays clicks and records them back through the microphone in one duplex stream
            (earbud held against the laptop mic, or a headphone->mic loopback cable). Prints
            round-trip latency and PortAudio's own reported output/input latencies. The output
            correction for the live scheduler is  measured_roundtrip - reported_in - reported_out
            (passed as --audio-extra); that split assumes PortAudio's input figure is right.

tap-test    Streams the band and records the mic at the same time. Tap the TP9 electrode
            (behind the left ear) firmly with a fingernail ~20 times, ~2 s apart, near the mic.
            Each tap is a sharp spike in the EEG and a click in the mic. d_min = (EEG spike time
            from the arrival-time envelope) - (mic onset time). Pass it as --dmin.
"""
import time

import numpy as np


def _onsets(x, sr, min_gap_s, k=8.0):
    """Sample indices where |x| first exceeds k x median absolute value, at least min_gap apart."""
    a = np.abs(x - np.median(x))
    thr = k * (np.median(a) + 1e-12)
    out, last = [], -10 ** 12
    for i in np.flatnonzero(a > thr):
        if i - last > min_gap_s * sr:
            out.append(i)
            last = i
    return np.array(out, int)


def audio_test(device=None, sr=48000, n=10, gap_s=0.5, dbfs=-12.0):
    import sounddevice as sd
    from .players import pink_click
    click = pink_click(sr, dur_s=0.01, ramp_s=0.001, dbfs=dbfs)
    total = int(sr * (n * gap_s + 1.0))
    out = np.zeros((total, 2), np.float32)
    starts = (np.arange(n) * gap_s * sr + 0.5 * sr).astype(int)
    for s in starts:
        out[s:s + click.size, 0] = click
        out[s:s + click.size, 1] = click
    rec = sd.playrec(out, samplerate=sr, channels=1, device=device, latency="low", blocking=True)[:, 0]
    with sd.Stream(samplerate=sr, channels=(1, 2), device=device, latency="low") as st:
        rep_in, rep_out = st.latency
    got = _onsets(rec, sr, gap_s * 0.6)
    lat = []
    for s in starts:
        nxt = got[got >= s]
        if nxt.size and nxt[0] - s < 0.4 * sr:
            lat.append((nxt[0] - s) / sr)
    lat = np.array(lat)
    print(f"detected {lat.size}/{n} clicks")
    if lat.size:
        rt = float(np.median(lat))
        print(f"round trip median {1e3 * rt:.1f} ms (min {1e3 * lat.min():.1f}, max {1e3 * lat.max():.1f})")
        print(f"PortAudio reported: output {1e3 * rep_out:.1f} ms, input {1e3 * rep_in:.1f} ms")
        print(f"suggested --audio-extra {rt - rep_in - rep_out:+.4f}  (assumes the input figure is right)")
    return lat


def tap_test(board="athena", channel="TP9", seconds=60, mic_device=None, sr=48000, **bf_kwargs):
    import sounddevice as sd
    from .sources import BrainFlowSource
    from .clock import SampleClock
    blocks = []

    def cb(indata, frames, tinfo, status):
        t_adc = time.perf_counter() - (tinfo.currentTime - tinfo.inputBufferAdcTime)
        blocks.append((t_adc, indata[:, 0].copy()))

    src = BrainFlowSource(board, **bf_kwargs)
    clock = SampleClock(src.fs, 0.0)
    eeg, n = [], 0
    print(f"tap {channel} ~every 2 s for {seconds} s ...")
    with sd.InputStream(samplerate=sr, channels=1, device=mic_device, latency="low", callback=cb):
        t_end = time.perf_counter() + seconds
        for ch, arr in src:
            x = ch[channel]
            clock.update(n + x.size - 1, arr)
            eeg.append(x)
            n += x.size
            if arr > t_end:
                break
    x = np.concatenate(eeg)
    mic_t0 = blocks[0][0]
    mic = np.concatenate([b for _, b in blocks])
    m_on = _onsets(mic, sr, 1.0) / sr + mic_t0     # assumes contiguous blocks (no overruns)
    e_on = np.array([clock.host_time(i / src.fs) for i in _onsets(np.diff(x, prepend=x[0]), src.fs, 1.0)])
    d = []
    for t in m_on:
        j = np.argmin(np.abs(e_on - t)) if e_on.size else None
        if j is not None and abs(e_on[j] - t) < 0.3:
            d.append(e_on[j] - t)
    d = np.array(d)
    print(f"taps matched: {d.size} (mic {m_on.size}, eeg {e_on.size})")
    if d.size:
        print(f"d_min estimate (median) {1e3 * np.median(d):.1f} ms, IQR "
              f"{1e3 * np.percentile(d, 25):.1f}..{1e3 * np.percentile(d, 75):.1f} ms -> --dmin {np.median(d):.4f}")
    return d
