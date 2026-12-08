# %% [markdown]
# Session 5: statistics on a circle.  Read learn/s5_circular.md first.
#   python learn/s5_circular.py          check: python -m pytest -q learn/test_s5_circular.py
# Goal: be able to check (and defend) the preprint's Section 5.3 conversion between
# "mean +- SD in degrees" (how live studies report) and "% within +-45 deg" (how we report).

# %%
import numpy as np
from synth import wrap


def circ_mean_deg(a_deg):
    """Circular mean: average the unit vectors, take the angle. Degrees in, degrees out."""
    # TODO 1: z = np.exp(1j * np.radians(a_deg)).mean() ; return float(np.degrees(np.angle(z)))
    raise NotImplementedError


def resultant_length(a_deg):
    """R = length of the average unit vector. 1 = all clicks at the same phase, 0 = no preference."""
    # TODO 2: return float(np.abs(np.exp(1j * np.radians(a_deg)).mean()))
    raise NotImplementedError


def circ_sd_deg(a_deg):
    """Circular standard deviation sqrt(-2 ln R), in degrees. For a wrapped normal it equals
    the sigma you put in. (Some papers instead report 'angular deviation' sqrt(2(1-R)).)"""
    return float(np.degrees(np.sqrt(-2 * np.log(resultant_length(a_deg)))))


def angular_deviation_deg(a_deg):
    return float(np.degrees(np.sqrt(2 * (1 - resultant_length(a_deg)))))


def within45_from_mean_sd(mean_deg, sd_deg, n=400_000, seed=0):
    """If click errors were wrapped-normal with this mean and SD (both relative to the PEAK),
    what fraction would land within +-45 deg of the peak? Monte Carlo."""
    rng = np.random.default_rng(seed)
    # TODO 3: e = wrap(np.radians(rng.normal(mean_deg, sd_deg, n)))
    #         return float(np.mean(np.abs(e) <= np.pi / 4))
    raise NotImplementedError


def sd_for_within45(frac, lo=5.0, hi=120.0):
    """Inverse of the above at mean 0: which SD gives this fraction within +-45? (bisection)"""
    for _ in range(40):
        mid = (lo + hi) / 2
        if within45_from_mean_sd(0, mid, n=200_000) > frac:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def rayleigh_p(a_deg):
    """Rayleigh test: are these angles clustered at all (vs uniform)? Approximate p-value."""
    n = len(a_deg)
    Z = n * resultant_length(a_deg) ** 2
    return float(np.exp(np.sqrt(1 + 4 * n + 4 * (n * n - Z * n)) - (1 + 2 * n)))   # Zar 1999


# %%
if __name__ == "__main__":
    a = np.array([350.0, 10.0])
    print(f"np.mean([350, 10]) = {np.mean(a):.0f}   circular mean = {circ_mean_deg(a):.0f}")
    rng = np.random.default_rng(0)
    clicks = np.degrees(wrap(np.radians(rng.normal(-20, 50, 500))))
    print(f"500 fake clicks, wrapped normal mean -20, SD 50: circ mean {circ_mean_deg(clicks):.1f}, "
          f"circ SD {circ_sd_deg(clicks):.1f}, angular deviation {angular_deviation_deg(clicks):.1f}, "
          f"R {resultant_length(clicks):.2f}, Rayleigh p {rayleigh_p(clicks):.1e}")
    print("\nPreprint Section 5.3, checked:")
    print(f"  SD 52, mean 0  -> {within45_from_mean_sd(0, 52):.1%} within 45 (paper says ~60%)")
    print(f"  77.7% within 45 -> SD {sd_for_within45(0.777):.1f} deg (paper says ~37)")
    for name, m, s in (("Dreem 2018", 45, 52), ("Ferster 2019", 44.6, 46.8), ("M-CLNS 2025", 5.9, 52.8)):
        print(f"  {name:12s} mean {m:5.1f} SD {s:4.1f}: ignoring the mean {within45_from_mean_sd(0, s):.1%},"
              f" WITH the mean {within45_from_mean_sd(m, s):.1%}")
    print("  -> Is each study's mean measured from the peak, or from its own target? Check before posting.")
