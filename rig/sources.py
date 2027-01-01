"""EEG sources. Each yields (channels: dict[name -> np.ndarray uV], arrival_t: host seconds).

- BrainFlowSource: native BLE, no LSL hop. BrainFlow >= 5.24 has BoardIds.MUSE_S_ATHENA_BOARD
  (256 Hz EEG, TP9/AF7/AF8/TP10, Windows 10 build 19041+ per BrainFlow's docs). Default
  BrainFlow options: preset p1041, low_latency=true. Checked here: the board exists in the
  5.24 wheel and reports 256 Hz and those channel names. Checked on a real Athena
  (artiom's laptop, Windows 11, 2026-12-09/14): connects with a lowercase MAC, ~259 samples/s
  effective, reads of 2-6 samples most often, EEG at plausible amplitude once the sensors
  touch skin. NOT checked: units against a reference amplifier, dropout rate over a full night.
- LSLSource: anything on Lab Streaming Layer, e.g. OpenMuse (`OpenMuse stream`, stream name
  contains "EEG"). Note `pip install openmuse` on PyPI is an unrelated AI-agent package; the
  EEG tool installs from GitHub (DominiqueMakowski/OpenMuse). Extra hop, unverified units.
- ReplaySource: a Sleep-EDF night (or a rig recording) fed through the same path, with
  simulated Bluetooth packets and delay, optionally in real time.
"""
import json
import os
import sys
import time

import numpy as np


class BrainFlowSource:
    BOARDS = {"athena": "MUSE_S_ATHENA_BOARD", "muse_s": "MUSE_S_BOARD", "muse_2": "MUSE_2_BOARD",
              "synthetic": "SYNTHETIC_BOARD"}

    def __init__(self, board: str = "athena", mac: str = "", serial: str = "", other_info: str = "",
                 poll_s: float = 0.004, timeout_s: int = 15, stall_s: float = 20.0,
                 retry_s: float = 10.0):
        from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds, BrainFlowPresets
        self.BoardShim, self.Presets = BoardShim, BrainFlowPresets
        self.bid = getattr(BoardIds, self.BOARDS[board])
        p = BrainFlowInputParams()
        # BrainFlow's BLE scan reports addresses in lowercase and compares case-sensitively:
        # on Windows an uppercase MAC never matched the Athena (2026-12-09).
        p.mac_address, p.serial_number, p.other_info, p.timeout = mac.strip().lower(), serial, other_info, timeout_s
        self.board = BoardShim(self.bid, p)
        # A connected Athena can stop sending (low battery, BLE drop) without any error;
        # after stall_s with no samples the session is released and reopened, every retry_s,
        # until data flows again or stop_at (perf_counter seconds; live.run sets it) passes.
        self.stall_s, self.retry_s = stall_s, retry_s
        self.stop_at = float("inf")
        self.reconnects = 0
        self.fs = BoardShim.get_sampling_rate(self.bid)
        self.rows = BoardShim.get_eeg_channels(self.bid)
        names = BoardShim.get_eeg_names(self.bid) if board != "synthetic" else []
        self.names = names if len(names) == len(self.rows) else ["TP9", "AF7", "AF8", "TP10"] + [
            f"E{i}" for i in range(4, len(self.rows))]
        self.ts_row = BoardShim.get_timestamp_channel(self.bid)
        self.poll = poll_s
        self.has_aux = board in ("athena", "muse_s", "muse_2")

    def _open(self):
        self.board.prepare_session()
        self.board.start_stream(450000)

    def _close(self):
        for f in (self.board.stop_stream, self.board.release_session):
            try:
                f()
            except Exception:
                pass

    def _reopen(self) -> bool:
        """Release and reconnect until data can flow again; False if stop_at passed first."""
        self._close()
        while time.perf_counter() < self.stop_at:
            self.reconnects += 1
            print(f"[{time.strftime('%H:%M:%S')}] no data for {self.stall_s:.0f} s, "
                  f"reconnect #{self.reconnects}", file=sys.stderr, flush=True)
            try:
                self._open()
                return True
            except Exception as e:
                print(f"  reconnect failed: {e}", file=sys.stderr, flush=True)
                self._close()
                time.sleep(self.retry_s)
        return False

    def __iter__(self):
        self._open()
        last_data = time.perf_counter()
        try:
            while True:
                d = self.board.get_board_data()
                t = time.perf_counter()
                if not d.shape[1]:
                    if t > self.stop_at:
                        return
                    if t - last_data > self.stall_s:
                        if not self._reopen():
                            return
                        last_data = time.perf_counter()
                        continue
                    time.sleep(self.poll)
                    continue
                last_data = t
                if d.shape[1]:
                    ch = {n: d[r] for n, r in zip(self.names, self.rows)}
                    ch["_bf_ts"] = d[self.ts_row]
                    if self.has_aux:
                        try:
                            a = self.board.get_board_data(preset=self.Presets.AUXILIARY_PRESET)
                            if a.shape[1]:
                                ch["_aux"] = a
                        except Exception:
                            pass
                    yield ch, t
        finally:
            self._close()


class LSLSource:
    def __init__(self, name_contains: str = "EEG", timeout_s: float = 10.0, poll_s: float = 0.004):
        from mne_lsl.lsl import resolve_streams, StreamInlet
        infos = [s for s in resolve_streams(timeout=timeout_s) if name_contains in s.name]
        if not infos:
            raise RuntimeError(f"no LSL stream whose name contains {name_contains!r}")
        self.inlet = StreamInlet(infos[0], processing_flags="all")
        self.inlet.open_stream()
        sinfo = self.inlet.get_sinfo()
        self.fs = sinfo.sfreq
        self.names = sinfo.get_channel_names() or [f"E{i}" for i in range(sinfo.n_channels)]
        self.poll = poll_s

    def __iter__(self):
        while True:
            data, ts = self.inlet.pull_chunk(timeout=0.0)
            t = time.perf_counter()
            if len(ts):
                data = np.asarray(data)
                ch = {n: data[:, i] for i, n in enumerate(self.names)}
                ch["_lsl_ts"] = np.asarray(ts)
                yield ch, t
            else:
                time.sleep(self.poll)


def load_sleepedf_night(name: str, raw_dir: str, cache_dir: str = "cache"):
    """(x uV, fs, stage) for e.g. 'SC4001E', via the benchmark's own loader."""
    import glob
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    import data
    os.makedirs(cache_dir, exist_ok=True)
    cp = os.path.join(cache_dir, name + ".npz")
    if os.path.exists(cp):
        d = np.load(cp)
        return d["x"].astype(float), float(d["fs"]), d["stage"]
    psg = glob.glob(os.path.join(raw_dir, name + "*-PSG.edf"))[0]
    hyp = glob.glob(os.path.join(raw_dir, name[:6] + "*-Hypnogram.edf"))[0]
    x, fs, st = data.load_night(psg, hyp, cache_dir)
    return x.astype(float), fs, st


def crop_to_sleep(stage, fs, pad_min: float = 30.0):
    """Sleep-EDF cassette nights include ~20 h of day; keep lights-out-ish: from pad before the
    first sleep epoch to pad after the last."""
    s = np.flatnonzero(np.isin(stage, (1, 2, 3, 5)))
    p = int(pad_min * 60 * fs)
    return max(s[0] - p, 0), min(s[-1] + p, stage.size)


class ReplaySource:
    """Feeds a recorded single channel through simulated Bluetooth packets.

    x is upsampled from fs_rec to fs_dev (Athena: 256 Hz) offline (zero-phase; it only stands in
    for what the band would have sampled). Packet k carries `packet` samples and arrives at
    (device time of its last sample) + d_min + Exp(jitter_mean). Arrival times are a simulated
    host clock = device clock; set realtime=True to also wait for them (e.g. to drive real audio).
    Packet size and delay numbers are assumptions until measured on the band.
    """

    def __init__(self, x, fs_rec: float, fs_dev: float = 256.0, packet: int = 12, d_min_s: float = 0.015,
                 jitter_mean_s: float = 0.010, realtime: bool = False, seed: int = 0):
        from scipy.signal import resample_poly
        from fractions import Fraction
        fr = Fraction(fs_dev / fs_rec).limit_denominator(1000)
        self.x = resample_poly(np.asarray(x, float), fr.numerator, fr.denominator) if fr != 1 else np.asarray(x, float)
        self.fs = fs_dev
        self.packet, self.dmin, self.jit, self.rt = packet, d_min_s, jitter_mean_s, realtime
        self.rng = np.random.default_rng(seed)
        self.names = ["EEG"]

    def __iter__(self):
        t_start = time.perf_counter()
        last_arr = -np.inf
        for a in range(0, self.x.size - self.packet + 1, self.packet):
            t_dev = (a + self.packet - 1) / self.fs
            arr = max(t_dev + self.dmin + self.rng.exponential(self.jit) if self.jit else t_dev + self.dmin,
                      last_arr)  # BLE delivers in order
            last_arr = arr
            if self.rt:
                w = t_start + arr - time.perf_counter()
                if w > 0:
                    time.sleep(w)
                arr_host = time.perf_counter() - t_start
            else:
                arr_host = arr
            yield {"EEG": self.x[a:a + self.packet]}, arr_host


class Recorder:
    """Append-only raw log: <stem>.bin = float64 rows [arrival_t, sample_idx, ch...],
    <stem>.json = header. Readable mid-night (crash-safe up to the last flush)."""

    def __init__(self, stem: str, names, fs: float, meta: dict):
        os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
        self.names = list(names)
        with open(stem + ".json", "w") as f:
            # wall/perf pair: arrival_t is perf_counter, this maps it to the wall clock
            clock = {"wall": time.time(), "perf": time.perf_counter()}
            json.dump({"columns": ["arrival_t", "idx"] + self.names, "fs": fs, "clock": clock, **meta}, f, indent=1)
        self.f = open(stem + ".bin", "ab")
        self.n = 0
        self.last_flush = time.perf_counter()

    def write(self, ch: dict, arrival_t: float):
        k = len(ch[self.names[0]])
        rows = np.empty((k, 2 + len(self.names)))
        rows[:, 0] = arrival_t
        rows[:, 1] = self.n + np.arange(k)
        for j, n in enumerate(self.names):
            rows[:, 2 + j] = ch[n]
        self.f.write(rows.tobytes())
        self.n += k
        if time.perf_counter() - self.last_flush > 5:
            self.f.flush()
            self.last_flush = time.perf_counter()

    def close(self):
        self.f.close()


def read_recording(stem: str):
    with open(stem + ".json") as f:
        h = json.load(f)
    a = np.fromfile(stem + ".bin").reshape(-1, len(h["columns"]))
    return h, a


def load_recording(stem: str) -> dict:
    """Dict form: data = rows [arrival_t, sample_idx, ch...], channels, fs, header."""
    h, a = read_recording(stem)
    return {"data": a, "channels": h["columns"][2:], "fs": h["fs"], "header": h}


class RecordingSource:
    """Replays a rig recording with its real packet arrival times (re-run a night offline)."""

    def __init__(self, stem: str):
        self.h, self.a = read_recording(stem)
        self.fs = self.h["fs"]
        self.names = self.h["columns"][2:]

    def __iter__(self):
        arr = self.a[:, 0]
        cut = np.flatnonzero(np.diff(arr) != 0) + 1
        for seg in np.split(np.arange(arr.size), cut):
            yield {n: self.a[seg, 2 + j] for j, n in enumerate(self.names)}, float(arr[seg[-1]])
