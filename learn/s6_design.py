# %% [markdown]
# Session 6: designing the first real experiment (STIM vs SHAM).  Read learn/s6_design.md.
#   python learn/s6_design.py          check: python -m pytest -q learn/test_s6_design.py
# Numbers below (effect sizes, night-to-night SD) are PLACEHOLDERS to play with, not
# literature values. Replace them with numbers from papers you have opened.

# %%
import numpy as np


def blinded_schedule(n_nights=20, block=4, seed=None):
    """Random STIM/SHAM order, balanced inside every block of `block` nights (so a bad week
    cannot be all SHAM). Returns a list like ['SHAM','STIM','STIM','SHAM', ...].
    Someone else (or a sealed file you never open) should hold the seed."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_nights // block):
        # TODO 1: b = ['STIM'] * (block // 2) + ['SHAM'] * (block // 2) ; shuffle b ; out += b
        raise NotImplementedError
    return out


def permutation_p(stim, sham, n_perm=10_000, seed=0):
    """Two-sided permutation test on the difference of means, shuffling NIGHT labels.
    Works for one person (N-of-1) because the unit is the night."""
    rng = np.random.default_rng(seed)
    stim, sham = np.asarray(stim, float), np.asarray(sham, float)
    obs = stim.mean() - sham.mean()
    pool = np.concatenate([stim, sham])
    count = 0
    for _ in range(n_perm):
        # TODO 2: shuffle pool ; d = pool[:len(stim)].mean() - pool[len(stim):].mean()
        #         count += abs(d) >= abs(obs)
        raise NotImplementedError
    return (count + 1) / (n_perm + 1)


def power_n_of_1(effect, night_sd, n_each, n_sim=400, seed=0):
    """Chance that an N-of-1 study with n_each STIM and n_each SHAM nights detects a true
    effect (same units as night_sd) at p < 0.05. Simulate, test, count."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_sim):
        # TODO 3: sham = rng.normal(0, night_sd, n_each) ; stim = rng.normal(effect, night_sd, n_each)
        #         hits += permutation_p(stim, sham, n_perm=500, seed=...) < 0.05
        raise NotImplementedError
    return hits / n_sim


# %%
if __name__ == "__main__":
    print("one blinded schedule:", " ".join(s[:2] for s in blinded_schedule(20, seed=7)))
    # PLACEHOLDER numbers: outcome = slow-wave power change (%), night-to-night SD 15 %
    for eff in (5, 10, 15):
        for n in (5, 10, 20):
            print(f"effect {eff:>2}%, night SD 15%, {n:>2} STIM + {n:>2} SHAM nights: "
                  f"power {power_n_of_1(eff, 15, n):.0%}")
