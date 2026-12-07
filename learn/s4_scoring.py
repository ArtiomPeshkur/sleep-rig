# %% [markdown]
# Session 4: how the benchmark scores a method, and three ways a score can lie.
# Read learn/s4_scoring.md first. Fill in the TODOs, then:
#   python learn/s4_scoring.py          check: python -m pytest -q learn/test_s4_scoring.py
# A tiny version of src/score.py on 10 fake "people", so it runs in seconds.

# %%
import numpy as np
from scipy import signal
from synth import slow_wave_night, wrap, FS

SOS = signal.butter(2, (0.5, 2.0), btype="band", fs=FS, output="sos")
L = 6               # 55 ms at 100 Hz, in samples


def make_people(n=10, seconds=1800, seed=0):
    """n fake people, one night each. Each person has their own slow-wave speed."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        _, x, true, _, _ = slow_wave_night(seconds=seconds, bursty=True, noise=0.6,
                                           f_mean=rng.uniform(0.7, 1.1), seed=100 + i)
        xc = signal.sosfilt(SOS, x)                          # causal (forward-only) filter
        out.append(dict(x=x, xc=xc, true=true, hours=seconds / 3600, troughs=arm(xc)))
    return out


def arm(xc, refractory_s=2.5):
    """Candidate waves: first rising sample after the causal signal dips below a threshold,
    at least 2.5 s apart. (Simplified: the threshold uses the whole night, so it peeks at
    the future. The real harness, src/extract.py, uses only earlier waves.)"""
    thr = -1.5 * xc.std()
    i = np.nonzero((xc[1:-1] < thr) & (xc[2:] > xc[1:-1]) & (xc[:-2] >= xc[1:-1]))[0] + 1
    keep, last = [], -10 ** 9
    for t in i:
        if t - last > refractory_s * FS:
            keep.append(t); last = t
    return np.array(keep)


def fixed_delay_clicks(p, delay_s):
    """Method 1 (trough + fixed delay): play at trough + delay. Returns play-time sample idx."""
    c = p["troughs"] + int(round(delay_s * FS))
    return c[c < len(p["true"])]


def steady_only_clicks(p, delay_s, keep_frac=0.3):
    """Method 2 (cherry-picker): same rule, but only on waves whose previous cycle length was
    close to this person's typical one (the 30% most "regular" waves). A fixed delay fits
    those waves better, so the hit rate goes up. Watch what happens to clicks per hour."""
    xc, tr = p["xc"], p["troughs"]
    mins = np.nonzero((xc[1:-1] < xc[:-2]) & (xc[1:-1] <= xc[2:]) & (xc[1:-1] < 0))[0] + 1
    j = np.searchsorted(mins, tr)                     # mins[j] == tr, mins[j-1] = the one before
    prev = np.where(j > 0, tr - mins[np.maximum(j - 1, 0)], 10 ** 6)
    dev = np.abs(prev - np.median(prev[prev < 3 * FS]))
    c = tr[dev <= np.quantile(dev, keep_frac)] + int(round(delay_s * FS))
    return c[c < len(p["true"])]


# %%
def score(people, click_fn, param):
    """Pool clicks over people. Returns dict(hit=% within +-45 deg of the PEAK (phase 0) at
    play time, on_target_h=hits per hour, clicks=n). Same definition as the paper's 3.4."""
    hits, n, hours = 0, 0, 0.0
    for p in people:
        c = click_fn(p, param)
        # TODO 1: ph = p["true"][c] ; hits += number with |ph| <= pi/4 ; n += len(c)
        raise NotImplementedError
        hours += p["hours"]
    return dict(hit=100 * hits / max(n, 1), on_target_h=hits / hours, clicks=n)


def tune_then_test(train, test, click_fn, grid):
    """Pick the param with the best hit rate on TRAIN people only, then score TEST people
    with it. Returns (best_param, test_result_dict)."""
    # TODO 2: scores = [score(train, click_fn, g)["hit"] for g in grid]
    #         best = grid[argmax(scores)] ; return best, score(test, click_fn, best)
    raise NotImplementedError


def bootstrap_ci(per_person, n_boot=2000, seed=0):
    """95% CI of the mean of per-person numbers, resampling PEOPLE with replacement."""
    rng = np.random.default_rng(seed)
    v = np.asarray(per_person, float)
    # TODO 3: means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    #         return np.percentile(means, [2.5, 97.5])
    raise NotImplementedError


# %%
if __name__ == "__main__":
    people = make_people()
    grid = np.arange(0.06, 0.8, 0.01)
    train, test = people[:5], people[5:]

    best, r = tune_then_test(train, test, fixed_delay_clicks, grid)
    print(f"1. trough + {best:.2f} s, tuned on train, scored on test: {r['hit']:.1f}% "
          f"({r['on_target_h']:.0f} on-target clicks/h)")
    cheat = max(score(test, fixed_delay_clicks, g)["hit"] for g in grid)
    print(f"2. same method tuned ON THE TEST people (not allowed): {cheat:.1f}%  <- optimistic")

    rng = np.random.default_rng(1)
    rand = lambda p, _: np.sort(rng.integers(0, len(p["true"]), len(p["troughs"])))
    print(f"3. clicks at random times: {score(test, rand, None)['hit']:.1f}%  (chance = 90/360 = 25%)")

    best2, r2 = tune_then_test(train, test, steady_only_clicks, grid)
    print(f"4. cherry-picker (most regular 30% of waves): {r2['hit']:.1f}% "
          f"but {r2['on_target_h']:.0f} on-target clicks/h vs {r['on_target_h']:.0f}")

    # 5. split-to-split SD vs a bootstrap over people
    splits = []
    for s in range(20):
        perm = np.random.default_rng(s).permutation(10)
        tr, te = [people[i] for i in perm[:5]], [people[i] for i in perm[5:]]
        splits.append(tune_then_test(tr, te, fixed_delay_clicks, grid)[1]["hit"])
    per_person = [score([p], fixed_delay_clicks, best)["hit"] for p in test]
    lo, hi = bootstrap_ci(per_person)
    print(f"5. 20 overlapping splits: {np.mean(splits):.1f} +- {np.std(splits):.1f} (SD)   "
          f"bootstrap over 5 test people: 95% CI [{lo:.1f}, {hi:.1f}]")
