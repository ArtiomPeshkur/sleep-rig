"""rig morning on synthetic recordings written in the rig's own .bin/.json format."""
import json
import os
import time

import numpy as np

from rig import morning

FS = 256
morning.have_yasa = lambda: False  # tests never depend on YASA being installed; one test fakes it
COLS = ["arrival_t", "idx", "TP9", "AF7", "AF8", "TP10"]


def write(stem, seconds, gap_at=None, gap_s=0.0, rail=None, seed=0, end=None):
    """`seconds` of samples; a dropout of `gap_s` after `gap_at` s of samples; `end` = wall time
    of the last sample (the .bin mtime, which morning.py anchors the clock on)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = 1000.0 + np.arange(n) / FS  # perf_counter-like, not wall time
    if gap_at is not None:
        t[int(gap_at * FS):] += gap_s
    a = np.zeros((n, len(COLS)))
    a[:, 0], a[:, 1] = t, np.arange(n)
    a[:, 2:] = rng.normal(0, 15, (n, 4))  # ~15 uV: usable
    if rail is not None:
        a[int(rail[0] * FS):int(rail[1] * FS), 2:] = 725.0  # saturated stretch
    a.tofile(stem + ".bin")
    with open(stem + ".json", "w") as f:
        json.dump({"columns": COLS, "fs": FS}, f)
    if end is not None:
        os.utime(stem + ".bin", (end, end))


def local(h, m=0):
    """Wall time of today's h:m local."""
    return time.mktime(time.localtime()[:3] + (h, m, 0, 0, 0, -1))


def test_hours_dropouts_usable(tmp_path):
    stem = str(tmp_path / "night")
    # 1 h of samples, a 60 s dropout at 30 min, 15 min saturated (from 40 to 55 min of samples)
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


def test_gap_lands_on_right_clock_hour(tmp_path):
    # 01:00-02:00 recorded, 20 min dropout, then 02:20-03:20 recorded but saturated.
    stem = str(tmp_path / "night")
    write(stem, 7200, gap_at=3600, gap_s=1200, rail=(3600, 7200), end=local(3, 20))
    text = "\n".join(morning.report(stem))
    assert "01:00-02:00:  60 min recorded, 100.0% usable" in text
    assert "02:00-03:00:  40 min recorded,   0.0% usable" in text
    assert "03:00-04:00:  20 min recorded,   0.0% usable" in text
    assert "night: 01:00-03:20" in text


def test_header_clock_wins_over_mtime(tmp_path):
    stem = str(tmp_path / "night")
    write(stem, 600, end=local(9, 0))  # mtime says the night ended 09:00
    with open(stem + ".json") as f:
        h = json.load(f)
    h["clock"] = {"wall": local(1, 0), "perf": 1000.0}  # header says it started 01:00
    with open(stem + ".json", "w") as f:
        json.dump(h, f)
    assert "night: 01:00-01:09" in "\n".join(morning.report(stem))


def test_empty_recording(tmp_path):
    stem = str(tmp_path / "night")
    open(stem + ".bin", "wb").close()
    with open(stem + ".json", "w") as f:
        json.dump({"columns": COLS, "fs": FS}, f)
    assert morning.report(stem)[-1] == "Verdict: nothing was recorded."


def test_under_30_s(tmp_path):
    import warnings
    stem = str(tmp_path / "night")
    write(stem, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no nan / empty-mean warnings
        lines = morning.report(stem)
    assert lines[-1] == "Verdict: NOT CLEAN: under 30 s"


def test_staging_split_at_gaps(tmp_path, monkeypatch=None):
    """Stages are computed per stretch and gaps are marked, so stages stay on the clock.
    YASA is faked: each stretch is staged 'N2' and its length is recorded."""
    seen = []

    def fake(x, fs, i0, i1):
        seen.append((i1 - i0) / fs)
        return morning.np.array(["N2"] * int((i1 - i0) / fs // 30))

    old = morning.stage_segment, morning.have_yasa
    morning.stage_segment, morning.have_yasa = fake, lambda: True
    try:
        stem = str(tmp_path / "night")
        # 01:00-02:00, 20 min gap, 02:20-02:25 (5 min: too short to stage)
        write(stem, 3900, gap_at=3600, gap_s=1200, end=local(2, 25))
        text = "\n".join(morning.report(stem))
    finally:
        morning.stage_segment, morning.have_yasa = old
    assert seen == [3600.0]  # only the 1 h stretch went to YASA, not the glued 65 min
    rows = open(stem + "_hypnogram.csv").read().splitlines()[2:]
    assert rows[0] == "01:00:00,N2" and rows[119] == "01:59:30,N2"
    assert rows[120].endswith(",gap") and rows[120].startswith("02:00")
    assert rows[-1].endswith(",unstaged")
    assert sum(r.endswith(",gap") for r in rows) == 40
    assert any(l.split()[:3] == ["N2", "60", "min"] for l in text.splitlines())


def test_yasa_labels_are_mapped():
    assert [morning.NAMES[v] for v in ["WAKE", "REM", "N1", "N2", "N3"]] == ["W", "R", "N1", "N2", "N3"]
