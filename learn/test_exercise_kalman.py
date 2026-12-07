import numpy as np
import pytest
from exercise_kalman import rotation, track, phase_ahead


def test_rotation_is_a_rotation():
    R = rotation(1.0, 100.0)
    assert np.allclose(R @ R.T, np.eye(2))
    assert np.isclose(np.arctan2(R[1, 0], R[0, 0]), 2 * np.pi / 100)


def test_tracks_noisy_wave():
    fs = 100.0
    t = np.arange(0, 60, 1 / fs)
    true = 2 * np.pi * 0.9 * t
    y = np.cos(true) + 0.5 * np.random.default_rng(0).standard_normal(t.size)
    est = track(y, fs, f_hz=0.9)
    err = np.angle(np.exp(1j * (est - true)))[500:]           # skip the first 5 s
    assert np.mean(np.abs(err) <= np.pi / 4) > 0.9
    ahead = phase_ahead(est, 0.9, 0.055)
    err2 = np.angle(np.exp(1j * (ahead[500:-6] - true[506:])))  # 55 ms ~ 5.5 samples
    assert np.mean(np.abs(err2) <= np.pi / 4) > 0.85
