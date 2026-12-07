import numpy as np
from synth import slow_wave_night
from s2_window_edge import error_by_position, bias_and_spread, echt_error_at_end


def test_edge_is_worst():
    _, x, true, _ = slow_wave_night(seconds=600)
    E = error_by_position(x, true)
    hit = np.mean(np.abs(E) <= np.pi / 4, axis=0)
    assert hit[-1] < hit[100] - 0.3          # the edge is much worse than the middle


def test_circular_bias():
    err = np.radians(np.array([170.0, -170.0]))     # both near 180: circular mean is 180, not 0
    b, raw, fixed = bias_and_spread(err)
    assert abs(abs(b) - 180) < 1e-6 and raw == 0 and fixed == 1


def test_removing_bias_barely_helps_echt():
    _, x, true, _ = slow_wave_night(seconds=600)
    b, raw, fixed = bias_and_spread(echt_error_at_end(x, true))
    assert fixed - raw < 0.1                  # spread, not bias, limits the window method
