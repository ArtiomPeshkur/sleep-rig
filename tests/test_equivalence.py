"""Streaming PhaseTargeter must give exactly the offline benchmark's clicks (hyb_cross_100)."""
import os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from slowphase import PhaseTargeter

NIGHT = os.environ.get("SLOWPHASE_TEST_NIGHT", os.path.join(ROOT, "cache", "SC4001E.npz"))
WAVES = os.environ.get("SLOWPHASE_TEST_WAVES", os.path.join(ROOT, "waves", "SC4001E_waves.npz"))


def _check(night, waves):
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import score  # noqa: E402  (loads waves dir from argv; we call clicks() directly)
    d = np.load(night)
    x, fs, stage = d["x"].astype(np.float64), float(d["fs"]), d["stage"]
    w = dict(np.load(waves))
    target = np.deg2rad(-45.0)
    L = 6
    off = score.clicks(w, "hyb_cross_100", target, L)
    offline = sorted((w["tr"][off >= 0] + off[off >= 0]).tolist())
    gate = (stage == 2) | (stage == 3)
    pt = PhaseTargeter(fs, target_deg=-45.0, latency_s=L / fs, timer="echt")
    stream = []
    for a in range(0, x.size, 12):  # Muse-like 12-sample packets
        stream += [c.play_idx for c in pt.push(x[a:a + 12], gate[a:a + 12])]
    # waves too close to the end are dropped offline
    stream = [s for s in stream if s < x.size - 200]
    offline = [s for s in offline if s < x.size - 200]
    assert len(offline) > 20
    assert stream == offline


@pytest.mark.skipif(not (os.path.exists(NIGHT) and os.path.exists(WAVES)), reason="needs a cached night")
def test_stream_matches_offline():
    _check(NIGHT, WAVES)


def test_stream_matches_offline_synthetic(synthetic_night):
    """Same check on a synthetic night, so it runs in CI without the Sleep-EDF download."""
    _check(synthetic_night["night"], synthetic_night["waves"])


def test_synthetic_hits_peak():
    fs = 100.0
    t = np.arange(0, 1800, 1 / fs)
    rng = np.random.default_rng(0)
    f = 0.9 + 0.1 * np.sin(2 * np.pi * t / 300)
    x = -80 * np.cos(2 * np.pi * np.cumsum(f) / fs) + 10 * rng.standard_normal(t.size)
    pt = PhaseTargeter(fs, latency_s=0.0, target_deg=0.0, pct=20, min_history=50, timer="echt")
    clicks = pt.push(x)
    assert len(clicks) > 50
    phase = np.angle(np.exp(1j * 2 * np.pi * np.cumsum(f) / fs) * -1)  # phase of -cos -> peak at 0
    err = np.rad2deg(np.abs(np.angle(np.exp(1j * phase[[c.play_idx for c in clicks]]))))
    assert np.mean(err <= 45) > 0.8
