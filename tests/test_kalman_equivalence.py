"""Streaming Kalman timer must reproduce the leaderboard harness's kalman_oscillator clicks."""
import os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from slowphase import PhaseTargeter

NIGHT = os.environ.get("SLOWPHASE_TEST_NIGHT", os.path.join(ROOT, "cache", "SC4001E.npz"))
LB = os.environ.get("SLOWPHASE_TEST_LB", os.path.join(ROOT, "lb", "SC4001E.npz"))
SUB = os.path.join(ROOT, "leaderboard", "submissions", "kalman_oscillator.py")


def _check(night, lb):
    sys.path.insert(0, os.path.join(ROOT, "leaderboard"))
    sys.path.insert(0, os.path.join(ROOT, "leaderboard", "submissions"))
    import run
    from interface import Context
    import kalman_oscillator as K
    d = dict(np.load(lb))
    ctx = Context(fs=100.0, latency=6, horizon=int(d["h"]))
    play = run.simulate(K.ESTIMATOR, d, np.deg2rad(-30.0), ctx)
    offline = sorted((d["tr"][play >= 0] + play[play >= 0]).tolist())
    n = np.load(night)
    x, stage = n["x"], n["stage"]
    gate = (stage == 2) | (stage == 3)
    pt = PhaseTargeter(100.0)  # default timer = kalman, 55 ms
    stream = []
    for a in range(0, x.size, 12):
        stream += [c.play_idx for c in pt.push(x[a:a + 12], gate[a:a + 12])]
    lim = x.size - 200
    stream = [s for s in stream if s < lim]
    offline = [s for s in offline if s < lim]
    assert len(offline) > 20
    assert stream == offline


@pytest.mark.skipif(not (os.path.exists(NIGHT) and os.path.exists(LB) and os.path.exists(SUB)),
                    reason="needs a prepared night and the leaderboard submission")
def test_stream_matches_leaderboard():
    _check(NIGHT, LB)


def test_stream_matches_leaderboard_synthetic(synthetic_night):
    """Same check on a synthetic night, so it runs in CI without the Sleep-EDF download."""
    _check(synthetic_night["night"], synthetic_night["lb"])
