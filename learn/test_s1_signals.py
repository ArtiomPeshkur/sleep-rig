import numpy as np
from synth import slow_wave_night
from s1_signals import offline_phase, causal_phase, filter_phase_shift_deg, within45


def test_answer_key_is_close_to_truth():
    _, x, true, _ = slow_wave_night(seconds=300)
    assert within45(offline_phase(x), true) > 0.85


def test_forward_only_is_worse():
    _, x, true, _ = slow_wave_night(seconds=300)
    assert within45(causal_phase(x), true) < within45(offline_phase(x), true) - 0.05


def test_phase_shift_depends_on_frequency():
    assert abs(filter_phase_shift_deg(1.0)) < 1          # centre of the band: no shift
    assert filter_phase_shift_deg(0.6) > 45              # slow waves come out early
    assert filter_phase_shift_deg(1.3) < -20             # fast ones come out late
