"""The leaderboard estimator interface.

A submission is one file, leaderboard/submissions/<name>.py, that defines
`ESTIMATOR = <instance of a Estimator subclass>`.

How the harness drives it (per night, per parameter value p):

    state = est.start(waves, p, ctx)                # once per night; per-wave info only
    for j in range(H):                              # j = samples since the armed trough
        obs = Obs(...)                              # windows END at trough + j (no future)
        d = est.step(obs, state, p)                 # (k,) ints: -1 = wait, >= 0 = click now
        # wave i clicks at the first j where d[i] >= 0; the sound PLAYS at
        #   trough + j + max(d[i], L)     (L = latency in samples; you cannot beat it)
        # after a wave clicks (or j reaches H) it is done; its d is ignored from then on

Causality is enforced by construction: `obs.raw` / `obs.bp` are fresh read-only copies of the
last `history_s` seconds ending at the current sample. Samples after the current one are never
in memory that the submission is handed. Do not read the data files yourself.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Context:
    fs: float           # sampling rate (100 Hz)
    latency: int        # end-to-end latency L in samples (55 ms -> 6 at 100 Hz)
    horizon: int        # H: decisions allowed for j = 0 .. H-1 after the trough (1.5 s)


@dataclass
class Waves:
    """What is known at arming time (the trough sample itself), one entry per armed wave."""
    depth: np.ndarray   # (k,) trough depth of the causal 0.5-2 Hz signal, uV (negative)
    k: int


@dataclass
class Obs:
    """Everything a submission may look at for decision step j."""
    j: int              # samples since the trough (0 = the trough-confirming sample)
    raw: np.ndarray     # (k, n) raw Fpz-Cz uV, the last n = history_s*fs samples ending NOW
    bp: np.ndarray      # (k, n) causal 2nd-order Butterworth 0.5-2 Hz of the whole night so far
    active: np.ndarray  # (k,) bool, waves not yet clicked / expired (you may ignore it)
    ctx: Context


@dataclass
class TrainWave:
    """Training-subjects data handed to fit(). Labels may use the future (offline truth); this is
    allowed because these subjects are never scored in this split."""
    depth: np.ndarray   # (k,)
    raw: np.ndarray     # (k, NH + H): raw uV from trough-NH+1 to trough+H-1
    bp: np.ndarray      # (k, NH + H): causal band-pass, same span
    truth: np.ndarray   # (k, H + 40): ground-truth phase at trough+0 .. trough+H+39 (0 = peak)
    nh: int             # column of the trough in raw/bp is nh-1
    fs: float


class Estimator:
    """Base class. Override `param_grid` and `step`; optionally `start`, `fit`."""
    name = "unnamed"
    author = ""
    history_s = 1.0     # seconds of causal history in each window (max 10)
    trainable = False   # set True if fit() learns something per split

    def param_grid(self, ctx: Context):
        """The values of your ONE tunable parameter. The harness picks the best on training
        subjects (hit rate) and scores that value on held-out subjects."""
        return [0.0]

    def fit(self, train: list, ctx: Context):
        """Optional. `train` is a list of TrainWave (one per training night). Called once per
        split before tuning; must only learn from what it is given."""

    def start(self, waves: Waves, p, ctx: Context):
        """Return any per-night state object (e.g. arrays of length k). Called per p."""
        return {}

    def step(self, obs: Obs, state, p) -> np.ndarray:
        """Return (k,) int array: -1 = do not click yet, d >= 0 = click now and schedule the
        sound d samples from now (it is clamped up to the latency L)."""
        raise NotImplementedError
