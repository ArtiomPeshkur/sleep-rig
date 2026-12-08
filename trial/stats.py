"""Randomization test that follows the actual design (permuted blocks), effect sizes, and the
Bang blinding index. Pure functions; no file access."""
import numpy as np


def _stat(y, stim):
    m = np.isfinite(y)
    a, b = y[m & stim], y[m & ~stim]
    if a.size == 0 or b.size == 0:
        return np.nan
    return a.mean() - b.mean()


def randomization_test(y, arms, block=4, n_perm=20000, seed=0):
    """Two-sided p for mean(STIM) - mean(SHAM) under the permuted-block design.

    y: outcome per session in session order (NaN = invalid night, excluded but its label is
    still re-randomized). arms: 'STIM'/'SHAM' per session, same order. Each Monte Carlo draw
    re-randomizes every block exactly as allocation.permuted_blocks would, then keeps the
    positions that were used (handles a partly used last block)."""
    y = np.asarray(y, float)
    stim = np.asarray([a == "STIM" for a in arms])
    t_obs = _stat(y, stim)
    rng = np.random.default_rng(seed)
    n = y.size
    nb = -(-n // block)
    base = np.array([True] * (block // 2) + [False] * (block // 2))
    hits = 0
    T = np.empty(n_perm)
    for k in range(n_perm):
        s = np.concatenate([rng.permutation(base) for _ in range(nb)])[:n]
        T[k] = _stat(y, s)
    ok = np.isfinite(T)
    hits = np.sum(np.abs(T[ok]) >= abs(t_obs) - 1e-12)
    return float(t_obs), float((1 + hits) / (1 + ok.sum()))


def hedges_g(y, arms):
    y = np.asarray(y, float)
    stim = np.asarray([a == "STIM" for a in arms])
    m = np.isfinite(y)
    a, b = y[m & stim], y[m & ~stim]
    if a.size < 2 or b.size < 2:
        return np.nan
    sp = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    j = 1 - 3 / (4 * (a.size + b.size) - 9)
    return float(j * (a.mean() - b.mean()) / sp) if sp > 0 else np.nan


def diff_ci(y, arms, level=0.95):
    """Welch CI for mean(STIM) - mean(SHAM). Descriptive; the p-value comes from the
    randomization test."""
    from scipy import stats
    y = np.asarray(y, float)
    stim = np.asarray([a == "STIM" for a in arms])
    m = np.isfinite(y)
    a, b = y[m & stim], y[m & ~stim]
    if a.size < 2 or b.size < 2:
        return np.nan, np.nan
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = np.sqrt(va + vb)
    if se == 0:
        return float(a.mean() - b.mean()), float(a.mean() - b.mean())
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    h = stats.t.ppf(0.5 + level / 2, df) * se
    d = a.mean() - b.mean()
    return float(d - h), float(d + h)


def bang_index(guesses, arms):
    """Bang blinding index per arm: (correct - incorrect) / all guesses incl. don't-know.
    0 = guessing at chance, 1 = every night identified, -1 = every night wrong."""
    out = {}
    for arm, right in (("STIM", "stim"), ("SHAM", "sham")):
        g = [x for x, a in zip(guesses, arms) if a == arm]
        if not g:
            out[arm] = np.nan
            continue
        c = sum(x == right for x in g)
        w = sum(x in ("stim", "sham") and x != right for x in g)
        out[arm] = (c - w) / len(g)
    return out


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (p.size - r) * p[i])
        adj[i] = min(1.0, run)
    return adj
