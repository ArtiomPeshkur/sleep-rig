"""Glue between the live pipeline (rig/) and the sealed allocation.

    alloc = SealedAllocation("~/sleep-trial/allocation.sealed.json")
    s = open_session("~/sleep-trial", alloc)                      # next session number
    player = BlindedPlayer(lambda gain: SoundDevicePlayer(dev, sr, dbfs, lat, gain=gain), alloc, s.number)
    rig.live.run(..., player=player, stem=s.stem)                 # same call every night

The player is built with gain 1 (STIM) or 0 (SHAM). Everything else (targeting, scheduling,
the open audio stream, the files written, the console) is identical, so nothing outside the
sealed file differs by arm. Do not add arm-dependent prints or logs here.
"""
import csv, datetime as dt, os
from dataclasses import dataclass

from .allocation import SealedAllocation

FIELDS = ["session", "started_local", "stem", "status", "note"]


@dataclass
class Session:
    number: int
    stem: str
    trial_dir: str


def _registry(trial_dir):
    return os.path.join(os.path.expanduser(trial_dir), "sessions.csv")


def read_sessions(trial_dir) -> list[dict]:
    p = _registry(trial_dir)
    if not os.path.exists(p):
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def open_session(trial_dir, alloc: SealedAllocation, note: str = "") -> Session:
    """Register the next session. Arms are tied to session numbers, not dates: skipping a night
    (alcohol, exam, travel) is decided before the arm is known and costs nothing."""
    trial_dir = os.path.expanduser(trial_dir)
    os.makedirs(trial_dir, exist_ok=True)
    rows = read_sessions(trial_dir)
    n = len(rows) + 1
    if n > alloc.n_sessions:
        raise IndexError(f"allocation has {alloc.n_sessions} sessions; all used")
    alloc._gain(n)  # fail now (bad key, tampered file) rather than at the first click
    stem = f"S{n:03d}"
    new = not os.path.exists(_registry(trial_dir))
    with open(_registry(trial_dir), "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({"session": n, "started_local": dt.datetime.now().isoformat(timespec="seconds"),
                    "stem": stem, "status": "started", "note": note})
    return Session(n, stem, trial_dir)


class BlindedPlayer:
    """Duck-typed player: schedule(ev) / close(), forwarding to a player built with the sealed gain.

    factory: callable(gain: float) -> player with schedule(ev) and close(). The live pipeline's
    SoundDevicePlayer(gain=0.0) writes an all-zero waveform of the same length through the same
    stream, so device timing and late_s bookkeeping are the same on both arms.
    """

    def __init__(self, factory, alloc: SealedAllocation, session: int):
        self.__p = factory(gain=alloc._gain(session))

    def schedule(self, ev):
        return self.__p.schedule(ev)

    def close(self):
        c = getattr(self.__p, "close", None)
        return c() if c else None

    def __getattr__(self, name):
        if name.startswith("_BlindedPlayer") or "gain" in name.lower():
            raise AttributeError(name)
        return getattr(self.__p, name)

    def __repr__(self):
        return "BlindedPlayer(<sealed>)"
