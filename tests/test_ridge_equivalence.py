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


@pytest.mark.skipif(not (os.path.exists(NIGHT) and os.path.exists(LB)), reason="needs a prepared night")
def test_stream_matches_leaderboard():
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
    d = dict(np.load(LB))
    ctx = Context(fs=100.0, latency=6, horizon=int(d["h"]))
    target = np.deg2rad(-10.0)
    play = run.simulate(est, d, target, ctx)
    offline = sorted((d["tr"][play >= 0] + play[play >= 0]).tolist())

    n = np.load(NIGHT)
    x, stage = n["x"], n["stage"]
    gate = (stage == 2) | (stage == 3)
    pt = PhaseTargeter(100.0)  # default: ridge, 55 ms
    stream = []
    for a in range(0, x.size, 12):
        stream += [c.play_idx for c in pt.push(x[a:a + 12], gate[a:a + 12])]
    stream = [s for s in stream if s < x.size - 200]
    offline = [s for s in offline if s < x.size - 200]
    assert stream == offline
