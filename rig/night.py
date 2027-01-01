"""One-click record-only night: `python -m rig night`, or double-click start-night.cmd.

Runs `python -m rig live --mode record` (raw data only: no decisions, no sound) in a child
process, and in this window:
  - keeps searching until the band is found, and restarts the recorder if it ever dies
  - checks contact on all 4 sensors and looks for blinks, then says CLEAN or NOT CLEAN
  - keeps Windows from idle-sleeping while it runs (no power setting is changed)
  - records until Ctrl+C (or --hours), then prints how the night went
The recorder writes only to its files, so a frozen or crashed window cannot stop the recording.
"""
import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CH = ("TP9", "AF7", "AF8", "TP10")
WHERE = {"TP9": "behind LEFT ear", "AF7": "LEFT forehead", "AF8": "RIGHT forehead", "TP10": "behind RIGHT ear"}
RAIL_UV = 720.0        # the Athena clips at +/-725
CHECK_S = 20           # seconds of signal behind each verdict
MIN_BLINKS = 6         # of the 10 asked for, inside CHECK_S
TIPS = ("band on and awake? Muse app closed on the phone? Bluetooth on here? "
        "Blinking red light = charge the band.")


# ---- signal checks -------------------------------------------------------------------------
def contact_problems(x: dict, fs: float) -> dict:
    """{channel: what is wrong} for uV arrays; empty = good contact everywhere."""
    sos, out = butter(2, [0.5, 40], "band", fs=fs, output="sos"), {}
    for n in CH:
        v = np.asarray(x[n], float)
        rail = float(np.mean(np.abs(v) >= RAIL_UV))
        y = sosfiltfilt(sos, v - np.median(v))
        sd = 1.4826 * float(np.median(np.abs(y)))  # robust: blinks do not count as noise
        if rail > 0.01:
            out[n] = f"at the limit {100 * rail:.0f}% of the time"
        elif sd < 0.5:
            out[n] = "flat, no signal"
        elif sd > 60:
            out[n] = f"too noisy ({sd:.0f} uV)"
    return out


def count_blinks(x: dict, fs: float) -> int:
    """Channels are referenced to Fpz, so a blink pushes AF7/AF8 up and TP9/TP10 (more) down.
    Two nights so far: TP -80..-130 uV on both; AF +30..50 uV on one, only +2..13 on the other,
    so the forehead only has to move the right way."""
    sos = butter(2, [0.7, 10], "band", fs=fs, output="sos")
    y = {n: sosfiltfilt(sos, np.asarray(x[n], float) - np.median(x[n])) for n in CH}
    front, back = (y["AF7"] + y["AF8"]) / 2, (y["TP9"] + y["TP10"]) / 2
    pk, _ = find_peaks(front - back, height=(60, 500), distance=int(0.35 * fs))
    return int(np.sum((front[pk] > 0) & (y["TP9"][pk] < -25) & (y["TP10"][pk] < -25)))


# ---- reading the recording while it is written ---------------------------------------------
def tail(stem: str, seconds: float):
    """(samples so far, fs, {channel: last `seconds` of uV}); (0, None, {}) before any data."""
    try:
        with open(stem + ".json") as f:
            h = json.load(f)
        w = 8 * len(h["columns"])
        n = os.path.getsize(stem + ".bin") // w
        if not n:
            return 0, None, {}
        k = min(n, int(seconds * h["fs"]))
        with open(stem + ".bin", "rb") as f:
            f.seek((n - k) * w)
            a = np.frombuffer(f.read(k * w)).reshape(-1, len(h["columns"]))
    except (OSError, ValueError):
        return 0, None, {}
    return n, h["fs"], {c: a[:, i] for i, c in enumerate(h["columns"])}


def night_summary(stems) -> list:
    lines = []
    for s in stems:
        n, fs, x = tail(s, 1e9)
        if n < 2:
            continue
        t = x["arrival_t"]
        d = np.diff(t)
        g, span = d[d >= 5], max(t[-1] - t[0], 1e-9)
        lines.append(f"{os.path.basename(s)}: {n / fs / 3600:.2f} h recorded over {span / 3600:.2f} h "
                     f"({min(100 * n / fs / span, 100):.1f}%), {g.size} dropouts ({g.sum() / 60:.1f} min)")
        lines.append("  at the +/-725 limit: " + ", ".join(
            f"{c} {100 * np.mean(np.abs(x[c]) >= RAIL_UV):.2f}%" for c in CH if c in x))
    return lines or ["Nothing was recorded."]


# ---- Windows -------------------------------------------------------------------------------
def keep_awake(on: bool) -> bool:
    """Ask Windows not to idle-sleep while this process lives. The screen may still turn off."""
    if os.name != "nt":
        return False
    f = ctypes.windll.kernel32.SetThreadExecutionState
    f.argtypes, f.restype = [ctypes.c_uint], ctypes.c_uint
    return bool(f(0x80000001 if on else 0x80000000))  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def on_charger() -> bool:
    if os.name != "nt":
        return True
    s = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    return s[0] != 0  # 0 = on battery, 1 = charger, 255 = unknown


def only_one() -> bool:
    """False if another night recorder is already running."""
    if os.name != "nt":
        return True
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.restype = ctypes.c_void_p
    only_one.handle = k.CreateMutexW(None, False, "sleep-rig-night")
    return ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS


# ---- the window ----------------------------------------------------------------------------
def say(msg: str = ""):
    print(f"\r{msg:<78}", flush=True)


def status(msg: str):
    print(f"\r{msg:<78}", end="", flush=True)


def box(msg: str, good: bool, *more):
    c = "\033[30;42m" if good else "\033[97;41m"
    say()
    for s in ("", msg, ""):
        print(f"{c}{s:^78}\033[0m", flush=True)
    for m in more:
        say(m)
    say()


def clock() -> str:
    return time.strftime("%H:%M")


class Night:
    def __init__(self, a):
        self.a, self.t0 = a, time.monotonic()
        self.base = a.out or os.path.join(ROOT, "runs", time.strftime("%Y-%m-%d_%H%M%S"))
        self.stems, self.child = [], None

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def start(self):
        """(Re)start the recorder. A new file only if the last one already holds data."""
        if not self.stems or tail(self.stems[-1], 1)[0]:
            k = len(self.stems) + 1
            self.stems.append(self.base + (f"_{k}" if k > 1 else ""))
        left = max(self.a.hours * 60 - self.elapsed() / 60, 0.1)
        cmd = [sys.executable, "-u", "-m", "rig", "live", "--mode", "record", "--source", self.a.source,
               "--preset", self.a.preset, "--mac", self.a.mac, "--minutes", f"{left:.2f}", "--out", self.stems[-1]]
        os.makedirs(os.path.dirname(self.stems[-1]) or ".", exist_ok=True)
        with open(self.stems[-1] + ".log", "a") as log:
            self.child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL)

    def log(self) -> str:
        try:
            with open(self.stems[-1] + ".log", errors="ignore") as f:
                return f.read()
        except OSError:
            return ""

    def stop(self):
        """Ctrl+C reaches the recorder too and it closes its files; force it only if it hangs."""
        if self.child and self.child.poll() is None:
            try:
                self.child.wait(15)
            except subprocess.TimeoutExpired:
                self.child.terminate()
                self.child.wait(10)

    def run(self) -> int:
        found = clean = gave_up = False
        n_last, t_data, t_say, t_check, asked, plug = 0, None, -1e9, 0.0, False, None
        self.start()
        while True:
            time.sleep(1)
            now = self.elapsed()
            rc = self.child.poll()
            if not found and now > 60 * self.a.give_up and not tail(self.stems[-1], 1)[0]:
                if rc is None:
                    self.child.terminate()
                box("BAND NOT FOUND", False, "Go to sleep without it.", "Next time: " + TIPS)
                return 1
            if rc is not None:
                if rc == 0 or now > self.a.hours * 3600:
                    return 0
                if found:
                    say(f"{clock()} recorder stopped by itself, starting it again")
                    time.sleep(5)
                self.start()
                n_last = 0
            if on_charger() != plug:
                plug = on_charger()
                say("Charger: connected" if plug else
                    "Charger: NOT CONNECTED. Plug this computer in or Windows may sleep.")
            n, fs, x = tail(self.stems[-1], CHECK_S)
            if n != n_last:
                n_last, t_data = n, now
            if not found:
                if n:
                    found = True
                    say(f"{clock()} Band found. Recording.")
                elif now - t_say > 30:
                    t_say = now
                    if now > 30 and "Connected to" in self.log():
                        say("Connected, but the band sends no data. Low battery? Charge it.")
                    else:
                        say(f"{clock()} Looking for the band... " + (TIPS if now > 30 else ""))
                continue
            if clean or gave_up:
                rec = sum(tail(s, 0.01)[0] for s in self.stems) / (fs or 256) / 3600
                quiet = now - t_data
                status(f"{clock()}  recording, {int(rec)}:{int(rec * 60) % 60:02d} h saved"
                       + (f", band silent for {quiet:.0f} s, reconnecting" if quiet > 25 else "")
                       + ("" if clean else "  (signal was not clean)"))
            if clean:
                continue
            if fs is None or n < 10 * fs or now - t_check < 2:
                continue
            t_check = now
            if not asked:
                asked, t_say = True, now
                say("BLINK HARD 10 TIMES NOW, about once a second.")
            bad, blinks = contact_problems(x, fs), count_blinks(x, fs)
            if now - t_data > 15:
                bad = {"band": "no data arriving"}
            if not bad and blinks >= MIN_BLINKS:
                clean = True
                box("CLEAN - GO TO SLEEP", True, f"All 4 sensors good, {blinks} blinks seen.",
                    "" if on_charger() else "BUT PLUG THIS COMPUTER IN FIRST.",
                    "Leave the lid open and this window open. The screen may turn off.",
                    "In the morning: press Ctrl+C in this window to stop.")
            elif not gave_up and now > 60 * self.a.give_up:
                gave_up = True
                box("NOT CLEAN", False, "Go to sleep without it. It is still recording; Ctrl+C stops it.")
            elif not gave_up and now - t_say > 10:
                t_say = now
                if bad:
                    say("NOT CLEAN yet: " + "; ".join(f"{c} ({WHERE.get(c, '')}) {m}" for c, m in bad.items()))
                    say("  Move hair away, dampen the sensor, press it on the skin.")
                else:
                    say(f"Contact is good on all 4. Blinks seen: {blinks}. Blink hard 10 times.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rig night", description="record-only night, no sound")
    ap.add_argument("--hours", type=float, default=12.0, help="stop by itself after this long")
    ap.add_argument("--give-up", type=float, default=15.0, help="minutes to get a clean signal")
    ap.add_argument("--source", default="athena", choices=["athena", "synthetic"])
    ap.add_argument("--preset", default="preset=p21", help="p21 = EEG only, longest battery life")
    ap.add_argument("--mac", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pause", action="store_true", help="wait for Enter at the end")
    a = ap.parse_args(argv)
    os.system("")  # turns on colours in the old Windows console
    if os.name == "nt":  # some launchers start programs deaf to Ctrl+C; undo that here and for the recorder
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    rc, night = 1, Night(a)
    if not only_one():
        say("A night recorder is already running in another window.")
    else:
        say("SLEEP RECORDER (record only, no sound)")
        say("Close the Muse app, put the band on (damp sensors, bare skin), lid open.")
        say("Windows will be kept awake." if keep_awake(True) else "WARNING: could not keep Windows awake.")
        try:
            rc = night.run()
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            say("Stopping...")
            rc = 0
        night.stop()
        keep_awake(False)
        say()
        for s in night_summary(night.stems):
            say(s)
        say("Files: " + os.path.dirname(night.base))
    if a.pause:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            input("Press Enter to close.")
        except (EOFError, KeyboardInterrupt):
            pass
    return rc
