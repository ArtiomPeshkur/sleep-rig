"""Blinded trial tooling: allocation, blinding, lock-before-unblind, analysis on simulated nights."""
import csv, json, os, random
import numpy as np
import pytest

from trial import allocation as A, stats as S
from trial.blind import BlindedPlayer, open_session, read_sessions
from trial import analysis, morning


def _alloc(tmp_path, blocks=6):
    p, k = str(tmp_path / "allocation.sealed.json"), str(tmp_path / "k" / "allocation.key")
    com = A.generate(p, blocks, 4, k)
    return A.SealedAllocation(p, k), com


def test_blocks_balanced():
    arms = A.permuted_blocks(50, 4, rng=random.Random(3))
    for b in range(50):
        assert sorted(arms[4 * b:4 * b + 4]) == ["SHAM", "SHAM", "STIM", "STIM"]


def test_sealed_roundtrip_commitment_and_tamper(tmp_path):
    al, com = _alloc(tmp_path)
    raw = open(al.path).read()
    assert "STIM" not in raw and "SHAM" not in raw
    arms, salt = al.reveal("I have locked the outcomes")
    assert A.commitment(arms, salt) == com and len(arms) == 24
    assert [al._gain(i + 1) for i in range(24)] == [1.0 if a == "STIM" else 0.0 for a in arms]
    with pytest.raises(PermissionError):
        al.reveal()
    with pytest.raises(FileExistsError):
        A.generate(al.path, 6, 4, al.key_path)
    m = json.load(open(al.path))
    c = bytearray.fromhex(m["ciphertext"]); c[5] ^= 1
    m["ciphertext"] = c.hex()
    json.dump(m, open(al.path, "w"))
    with pytest.raises(ValueError):
        al._gain(1)


class FakePlayer:
    def __init__(self, gain):
        self.gain, self.calls, self.closed = gain, [], False

    def schedule(self, ev):
        self.calls.append(ev)

    def close(self):
        self.closed = True


def test_blinded_player_forwards_and_hides_gain(tmp_path):
    al, _ = _alloc(tmp_path)
    arms, _ = al.reveal("I have locked the outcomes")
    made = []
    for s in (1, 2, 3, 4):
        bp = BlindedPlayer(lambda gain: made.append(FakePlayer(gain)) or made[-1], al, s)
        bp.schedule("ev"); bp.close()
        assert "gain" not in repr(bp) and "STIM" not in repr(bp)
        with pytest.raises(AttributeError):
            bp.gain
    assert [p.gain for p in made] == [1.0 if a == "STIM" else 0.0 for a in arms[:4]]
    assert all(p.calls == ["ev"] and p.closed for p in made)


def test_randomization_test_null_and_effect():
    r = random.Random(0)
    rng = np.random.default_rng(0)
    ps = []
    for k in range(60):
        arms = A.permuted_blocks(8, 4, rng=r)
        ps.append(S.randomization_test(rng.normal(size=32), arms, 4, 500, seed=k)[1])
    assert np.mean(np.array(ps) < 0.05) <= 0.15  # ~5% false positives (60 draws)
    arms = A.permuted_blocks(8, 4, rng=r)
    y = rng.normal(size=32) + 1.5 * np.array([a == "STIM" for a in arms])
    d, p = S.randomization_test(y, arms, 4, 2000)
    assert d > 0.5 and p < 0.01


def test_bang_index():
    arms = ["STIM"] * 4 + ["SHAM"] * 4
    bi = S.bang_index(["stim", "stim", "sham", "dk", "sham", "stim", "dk", "dk"], arms)
    assert bi["STIM"] == pytest.approx(0.25) and bi["SHAM"] == pytest.approx(0.0)


def _fake_night(path, stim, rng, hours=2.0, fs=100):
    """Synthetic NREM: 0.9 Hz waves + noise; events at up-states; STIM enlarges the waves after each event."""
    n = int(hours * 3600 * fs)
    t = np.arange(n) / fs
    amp = 40 + 10 * rng.standard_normal(n // fs + 1).repeat(fs)[:n]
    x = amp * np.cos(2 * np.pi * 0.9 * t + 0.3 * np.cumsum(rng.standard_normal(n)) / fs ** 0.5) + 8 * rng.standard_normal(n)
    peaks = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > 30)) + 1
    play, last = [], -10 ** 9
    for p in peaks:
        if p - last > 250 and 200 < p < n - 400:
            play.append(p); last = p
    play = np.array(play)
    if stim:
        for p in play:
            x[p + 50:p + 200] *= 1.3   # larger slow waves after each click
    np.savez(path, x=x.astype(np.float32), gate=np.ones(n, bool), play_idx=play)


def test_end_to_end_lock_then_unblind(tmp_path):
    trial_dir, runs = tmp_path / "t", tmp_path / "runs"
    os.makedirs(runs)
    al, _ = _alloc(tmp_path, blocks=4)
    rng = np.random.default_rng(1)
    for s in ("A01", "A02"):
        _fake_night(runs / f"{s}.npz", False, rng, hours=1.2)
    cal = analysis.calibrate(trial_dir, runs, ["A01", "A02"], "AF7")
    assert cal["thr_uv"] < 0
    arms, _ = al.reveal("I have locked the outcomes")
    for i in range(12):
        s = open_session(trial_dir, al)
        _fake_night(runs / f"{s.stem}.npz", arms[s.number - 1] == "STIM", rng, hours=1.2)
        morning.record(trial_dir, s.number, {"quality": 6, "refreshed": 5, "kss": 4, "heard": "n",
                       "woke_by_sound": "n", "guess": "dk", "confidence": 50, "alcohol": 0,
                       "late_caffeine": "n", "headache": "n", "looked_first": "n", "note": ""})
    rows = analysis.compute(trial_dir, runs)
    assert all(r["valid"] == 1 for r in rows)
    assert "arm" not in open(trial_dir / "outcomes.csv").read().lower().split("\n")[0]
    with pytest.raises(FileNotFoundError):
        analysis.unblind(trial_dir, al)          # no lock yet
    analysis.lock(trial_dir)
    orig = (trial_dir / "morning.csv").read_bytes()
    with open(trial_dir / "morning.csv", "a") as f:
        f.write("99,x\n")                        # edit after lock
    with pytest.raises(RuntimeError):
        analysis.unblind(trial_dir, al)
    (trial_dir / "morning.csv").write_bytes(orig)
    res, bi = analysis.unblind(trial_dir, al, n_perm=2000)
    p1 = res[0]
    assert p1["outcome"] == analysis.PRIMARY and p1["diff"] > 0 and p1["p"] < 0.05
    assert bi["STIM"] == 0 and bi["SHAM"] == 0
    assert (trial_dir / "results.md").exists()
