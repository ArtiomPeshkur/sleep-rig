"""rig/night.py checks on made-up signals: no band, no recording needed."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rig.night import CH, MIN_BLINKS, contact_problems, count_blinks, night_summary, tail

FS = 256


def _eeg(seconds=20, blinks=0, seed=0):
    """Quiet awake EEG; blinks push AF7/AF8 a little up and TP9/TP10 well down (Fpz reference)."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * FS) / FS
    x = {c: 6 * rng.standard_normal(t.size) for c in CH}
    for b in range(blinks):
        g = np.exp(-((t - 2 - 1.2 * b) / 0.08) ** 2)
        for c in CH:
            x[c] += g * (30 if c.startswith("AF") else -120)
    return x


def test_good_contact_and_blinks():
    x = _eeg(blinks=10)
    assert contact_problems(x, FS) == {}
    assert MIN_BLINKS <= count_blinks(x, FS) <= 11


def test_no_blinks_is_not_clean():
    assert count_blinks(_eeg(), FS) == 0


def test_bad_sensors_are_named():
    x = _eeg(blinks=10)
    x["TP9"] = np.where(np.arange(x["TP9"].size) % 10 < 3, 725.0, x["TP9"])
    x["AF8"] = np.zeros_like(x["AF8"])
    bad = contact_problems(x, FS)
    assert set(bad) == {"TP9", "AF8"} and "limit" in bad["TP9"] and "flat" in bad["AF8"]


def test_one_sided_jolt_is_not_a_blink():
    x = _eeg()
    x["TP9"][FS * 5:FS * 5 + 60] -= 300
    assert count_blinks(x, FS) == 0


def test_tail_and_summary_read_a_file_that_is_still_growing(tmp_path):
    stem = str(tmp_path / "n")
    assert tail(stem, 5) == (0, None, {})
    json.dump({"columns": ["arrival_t", "idx", *CH], "fs": FS}, open(stem + ".json", "w"))
    n = 60 * FS
    a = np.zeros((n, 6))
    a[:, 0] = np.arange(n) / FS + np.where(np.arange(n) > n // 2, 30, 0)   # one 30 s dropout
    a[:, 1] = np.arange(n)
    with open(stem + ".bin", "wb") as f:
        f.write(a.tobytes() + b"\0" * 20)                                  # half-written last row
    got, fs, x = tail(stem, 5)
    assert (got, fs, x["TP9"].size) == (n, FS, 5 * FS)
    assert "1 dropouts (0.5 min)" in night_summary([stem])[0]
    assert night_summary([str(tmp_path / "none")]) == ["Nothing was recorded."]
