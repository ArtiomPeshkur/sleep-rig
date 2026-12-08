import numpy as np
from s4_scoring import make_people, score, fixed_delay_clicks, tune_then_test, bootstrap_ci


def test_random_clicks_are_at_chance():
    people = make_people(n=3, seconds=900)
    rng = np.random.default_rng(0)
    rand = lambda p, _: rng.integers(0, len(p["true"]), 3000)
    assert abs(score(people, rand, None)["hit"] - 25) < 3


def test_tuning_on_train_does_not_beat_tuning_on_test():
    people = make_people(n=6, seconds=900)
    grid = np.arange(0.06, 0.8, 0.02)
    _, r = tune_then_test(people[:3], people[3:], fixed_delay_clicks, grid)
    cheat = max(score(people[3:], fixed_delay_clicks, g)["hit"] for g in grid)
    assert r["hit"] <= cheat + 1e-9


def test_bootstrap_ci_contains_mean():
    lo, hi = bootstrap_ci([50, 60, 70, 55, 65])
    assert lo < 60 < hi and hi - lo < 20
