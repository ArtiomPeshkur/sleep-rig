"""rig morning on a synthetic recording written in the rig's own .bin/.json format."""
import json

import numpy as np

from rig import morning

FS = 256
COLS = ["arrival_t", "idx", "TP9", "AF7", "AF8", "TP10"]


def write(stem, seconds, gap_at=None, gap_s=0.0, rail=None, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    if gap_at is not None:
        t[int(gap_at * FS):] += gap_s  # a dropout: arrival time jumps, no samples
    a = np.zeros((n, len(COLS)))
    a[:, 0], a[:, 1] = t, np.arange(n)
    a[:, 2:] = rng.normal(0, 15, (n, 4))  # ~15 uV: usable
    if rail is not None:
        a[int(rail[0] * FS):int(rail[1] * FS), 2:] = 725.0  # saturated stretch
    a.tofile(stem + ".bin")
    with open(stem + ".json", "w") as f:
        json.dump({"columns": COLS, "fs": FS}, f)


def test_hours_dropouts_usable(tmp_path):
    stem = str(tmp_path / "night")
    # 1 h of samples, a 60 s dropout at 30 min, 15 min saturated (from 40 to 55 min)
    write(stem, 3600, gap_at=1800, gap_s=60, rail=(2400, 3300))
    text = "\n".join(morning.report(stem))
    assert "1.00 h of samples over 1.02 h" in text
    assert "1 dropouts (1.0 min)" in text
    assert "Usable for Fpz-M (TP9 and TP10 both good): 75.0%" in text
    assert "Verdict: NOT CLEAN" in text  # under 4 h


def test_restart_parts_are_joined(tmp_path):
    stem = str(tmp_path / "night")
    write(stem, 3 * 3600, seed=1)
    write(stem + "_2", 2 * 3600, seed=2)
    text = "\n".join(morning.report(stem))
    assert "night_2:" in text
    assert "Total: 5.00 h of samples" in text
    assert "Verdict: CLEAN" in text


def test_empty_recording(tmp_path):
    stem = str(tmp_path / "night")
    open(stem + ".bin", "wb").close()
    with open(stem + ".json", "w") as f:
        json.dump({"columns": COLS, "fs": FS}, f)
    assert morning.report(stem)[-1] == "Verdict: nothing was recorded."
