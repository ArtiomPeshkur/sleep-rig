"""Streaming ridge timer must reproduce the leaderboard harness's clicks for the same weights."""
import os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from slowphase import PhaseTargeter
from slowphase.ridge import RidgeModel, DEFAULT

NIGHT = os.environ.get("SLOWPHASE_TEST_NIGHT", os.path.join(ROOT, "cache", "SC4001E.npz"))
LB = os.environ.get("SLOWPHASE_TEST_LB", os.path.join(ROOT, "lb", "SC4001E.npz"))


def test_weights_shipped():
    m = RidgeModel()
    assert m.fs == 100 and m.latency_samples == 6 and m.w.shape[1] == 2


def _check(night, lb):
    sys.path.insert(0, os.path.join(ROOT, "leaderboard"))
    sys.path.insert(0, os.path.join(ROOT, "leaderboard", "submissions"))
    import run  # leaderboard harness
    from interface import Context
    import ridge_forecast as R
    z = np.load(DEFAULT)
    est = R.RidgePhase()
    est.mu, est.sd, est.w, est.y0 = z["mu"], z["sd"], z["w"], z["y0"]
    from slowphase import ECHT
    est.echt = ECHT(100.0, 100)
    d = dict(np.load(lb))
    ctx = Context(fs=100.0, latency=6, horizon=int(d["h"]))
    target = np.deg2rad(-10.0)
    play = run.simulate(est, d, target, ctx)
    offline = sorted((d["tr"][play >= 0] + play[play >= 0]).tolist())

    n = np.load(night)
    x, stage = n["x"], n["stage"]
    gate = (stage == 2) | (stage == 3)
    pt = PhaseTargeter(100.0, timer="ridge")  # 55 ms
    stream = []
    for a in range(0, x.size, 12):
        stream += [c.play_idx for c in pt.push(x[a:a + 12], gate[a:a + 12])]
    stream = [s for s in stream if s < x.size - 200]
    offline = [s for s in offline if s < x.size - 200]
    assert len(offline) > 20
    assert stream == offline


@pytest.mark.skipif(not (os.path.exists(NIGHT) and os.path.exists(LB)),
                    reason="needs a prepared night")
def test_stream_matches_leaderboard():
    _check(NIGHT, LB)


def test_stream_matches_leaderboard_synthetic(synthetic_night):
    """Same check on a synthetic night, so it runs in CI without the Sleep-EDF download."""
    _check(synthetic_night["night"], synthetic_night["lb"])
