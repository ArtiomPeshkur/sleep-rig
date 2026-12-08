import numpy as np
from synth import slow_wave_night
from s3_kalman_vs_window import kalman_play_phase, echt_play_phase, score


def test_both_methods_beat_chance():
    _, x, true, _ = slow_wave_night(seconds=600, seed=1)
    assert score(kalman_play_phase(x), true) > 45
    assert score(echt_play_phase(x), true) > 45


def test_kalman_wins_on_big_bursty_waves():
    _, x, true, _, amp = slow_wave_night(seconds=1200, seed=1, bursty=True, noise=0.6)
    big = amp > np.percentile(amp, 80)
    assert score(kalman_play_phase(x), true, big) > score(echt_play_phase(x), true, big)
