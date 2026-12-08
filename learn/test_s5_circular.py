import numpy as np
from s5_circular import (circ_mean_deg, resultant_length, circ_sd_deg,
                         within45_from_mean_sd, sd_for_within45)


def test_circular_mean_wraps():
    assert abs(circ_mean_deg([350, 10])) < 1e-9
    assert abs(abs(circ_mean_deg([170, -170])) - 180) < 1e-9


def test_R_limits():
    assert abs(resultant_length([30, 30, 30]) - 1) < 1e-12
    assert resultant_length([0, 90, 180, 270]) < 1e-12


def test_circ_sd_recovers_sigma():
    a = np.random.default_rng(0).normal(0, 40, 200_000)        # degrees
    assert abs(circ_sd_deg(a) - 40) < 1


def test_paper_conversions():
    assert abs(within45_from_mean_sd(0, 52) - 0.613) < 0.01
    assert abs(sd_for_within45(0.777) - 36.9) < 1
    assert within45_from_mean_sd(45, 52) < 0.5            # a 45 deg mean offset costs a lot
