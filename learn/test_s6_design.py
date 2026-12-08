import numpy as np
from s6_design import blinded_schedule, permutation_p, power_n_of_1


def test_schedule_is_balanced_per_block():
    s = blinded_schedule(20, block=4, seed=1)
    assert len(s) == 20
    for i in range(0, 20, 4):
        assert s[i:i + 4].count("STIM") == 2


def test_schedule_is_random():
    assert blinded_schedule(20, seed=1) != blinded_schedule(20, seed=2)


def test_permutation_p():
    assert permutation_p([10, 11, 12, 13, 14], [0, 1, 2, 3, 4]) < 0.02
    assert permutation_p([1, 2, 3], [1, 2, 3]) > 0.5


def test_power_grows_with_nights():
    assert power_n_of_1(10, 15, 20, n_sim=200) > power_n_of_1(10, 15, 5, n_sim=200)
