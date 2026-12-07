"""rig/ (live path) tests that need no hardware and no downloaded data."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from slowphase import PhaseTargeter
from rig import StreamResampler, SampleClock, Pipeline, NullPlayer
from rig.sources import ReplaySource, Recorder, RecordingSource
from rig.gate import HeuristicGate


def _slow_eeg(fs, minutes, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(minutes * 60 * fs)) / fs
    f = 0.85 + 0.15 * np.sin(2 * np.pi * t / 37)
    ph = 2 * np.pi * np.cumsum(f) / fs
    amp = 40 + 30 * (np.sin(2 * np.pi * t / 23) > 0)
    return amp * np.cos(ph) + 15 * rng.standard_normal(t.size)


def test_resampler_chunking_and_delay():
    fs_in = 256.0
    t = np.arange(int(60 * fs_in)) / fs_in
    x = np.sin(2 * np.pi * 1.0 * t)
    one = StreamResampler(fs_in).push(x)
    rs = StreamResampler(fs_in)
    rng = np.random.default_rng(1)
    parts, a = [], 0
    while a < x.size:
        k = int(rng.integers(1, 30))
        parts.append(rs.push(x[a:a + k]))
        a += k
    many = np.concatenate(parts)
    assert np.allclose(one, many)
    m = np.arange(one.size) / 100.0
    ref = np.sin(2 * np.pi * (m - rs.delay_s))
    assert np.max(np.abs(one[500:] - ref[500:])) < 2e-3
    assert 0.002 < rs.delay_s < 0.01


def test_clock_tracks_drift_and_jitter():
    fs, ppm, dmin = 256.0, 50e-6, 0.015
    ck = SampleClock(fs, d_min_s=dmin)
    rng = np.random.default_rng(0)
    for last in range(11, int(fs * 3600), 12):
        t_true = last / fs * (1 + ppm) + 5.0          # host time the sample was taken
        ck.update(last, t_true + dmin + rng.exponential(0.01))
    t_dev = 3590.0
    err = ck.host_time(t_dev) - (t_dev * (1 + ppm) + 5.0)
    assert abs(err) < 0.003


def test_pipeline_passthrough_equals_slowphase():
    fs = 100.0
    x = _slow_eeg(fs, 25)
    pt = PhaseTargeter(fs, latency_s=0.06)
    direct = []
    for a in range(0, x.size, 12):
        direct += [c.play_idx for c in pt.push(x[a:a + 12], True)]
    pipe = Pipeline(fs, budget_s=0.06)
    via = []
    for a in range(0, x.size, 12):
        via += [e.play_idx for e in pipe.push(x[a:a + 12], (a + 11) / fs, True)]
    assert len(direct) > 30 and via == direct


def test_replay_schedules_on_time_with_enough_budget():
    x = _slow_eeg(100.0, 25)
    src = ReplaySource(x, 100.0, packet=12, d_min_s=0.015, jitter_mean_s=0.005)
    pipe = Pipeline(256.0, budget_s=0.15, d_min_s=0.015)
    pl = NullPlayer(0.02)
    evs = [pl.schedule(e) for ch, arr in src for e in pipe.push(ch["EEG"], arr, True)]
    assert len(evs) > 30
    late = np.array([e.late_s for e in evs])
    assert (late > 1e-4).mean() < 0.05
    # sound lands at decision sample + budget (device time), within clock error
    err = np.array([e.t_host_dac - (e.play_idx / 100.0 - pipe.rs.delay_s) for e in evs if e.late_s <= 1e-4])
    assert np.median(np.abs(err)) < 0.01


def test_recording_roundtrip(tmp_path):
    stem = str(tmp_path / "night")
    r = Recorder(stem, ["TP9", "TP10"], 256.0, {})
    for k in range(5):
        r.write({"TP9": np.arange(12) + 12 * k, "TP10": -np.arange(12)}, 1.0 + 0.05 * k)
    r.close()
    chunks = list(RecordingSource(stem))
    assert len(chunks) == 5 and chunks[2][1] == pytest.approx(1.1)
    assert np.allclose(chunks[3][0]["TP9"], np.arange(36, 48))
    from rig.sources import load_recording
    d = load_recording(stem)
    assert d["channels"] == ["TP9", "TP10"] and d["fs"] == 256.0 and d["data"].shape == (60, 4)


def test_heuristic_gate_runs():
    g = HeuristicGate(100.0, settle_min=1.0)
    out = np.concatenate([g(c) for c in np.array_split(_slow_eeg(100.0, 3), 400)])
    assert out.dtype == bool and not out[:6000].any()


def test_brainflow_synthetic_smoke(tmp_path):
    pytest.importorskip("brainflow")
    from rig.sources import BrainFlowSource
    from rig.live import run
    src = BrainFlowSource("synthetic")
    s = run(src, str(tmp_path / "syn"), mode="sham", deriv="fpz-m", gate="none", minutes=0.05)
    assert s["samples"] > 0.5 * 3 * src.fs
    assert os.path.exists(str(tmp_path / "syn_clicks.csv"))
