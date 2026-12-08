"""Sample-size estimate for the blinded trial.

Night-to-night noise for the EEG outcomes comes from Sleep-EDF (sham-like: slowphase events
with no sound; 2 consecutive nights per person -> within-person between-night SD). Noise for
Whoop deep sleep comes from artiom's own Whoop nights in the vault. Effects are scenarios,
not literature values. Re-run on the adaptation nights before session 1 (Muse dry electrodes
are noisier than Sleep-EDF's wet Fpz-Cz; this is a lower bound on noise).

    python -m trial.power --sedf data/sedf --cache cache --vault ../artiom-vault --out results/trial_power.md
"""
import argparse, glob, os, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sedf_night(args):
    name, psg, hyp, cache = args
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import data
    from slowphase import PhaseTargeter
    from trial import outcomes as O
    x, fs, stage = data.load_night(psg, hyp, cache)
    assert abs(fs - 100) < 1e-6
    x = x.astype(float)
    gate = (stage == 2) | (stage == 3)
    pt = PhaseTargeter(100.0)  # default kalman, 55 ms
    play = []
    for a in range(0, x.size, 12):
        play += [c.play_idx for c in pt.push(x[a:a + 12], gate[a:a + 12])]
    play = np.array([p for p in play if p < x.size])
    t, _ = O.troughs(x, gate)
    return name, x, gate, play, t


def within_sd(vals: dict):
    """vals: {subject: [night1, night2]} -> within-person between-night SD (pairs)."""
    d = np.array([v[1] - v[0] for v in vals.values() if len(v) == 2 and np.all(np.isfinite(v))])
    return float(np.sqrt(np.mean(d ** 2) / 2)), d.size


def power_t(delta, sd, n_total, alpha=0.05):
    """Two-sided two-sample t power, n_total split evenly (randomization test ~ same power)."""
    n = n_total / 2
    df = n_total - 2
    nc = delta / (sd * np.sqrt(2 / n))
    tc = stats.t.ppf(1 - alpha / 2, df)
    return float(1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def n_for(delta, sd, target=0.8, block=4, max_n=400):
    for n in range(block, max_n + 1, block):
        if power_t(delta, sd, n) >= target:
            return n
    return None


def sim_check(delta, sd, n_total, n_sim=300, n_perm=1000, seed=1):
    """Monte Carlo power of the actual randomization test (sanity check on power_t)."""
    from trial.allocation import permuted_blocks
    from trial.stats import randomization_test
    import random
    rng = np.random.default_rng(seed)
    r = random.Random(seed)
    hit = 0
    for k in range(n_sim):
        arms = permuted_blocks(n_total // 4, 4, rng=r)
        y = rng.normal(0, sd, n_total) + delta * np.array([a == "STIM" for a in arms])
        _, p = randomization_test(y, arms, 4, n_perm, seed=k)
        hit += p < 0.05
    return hit / n_sim


def whoop_deep(vault):
    import re
    v = []
    for p in sorted(glob.glob(os.path.join(vault, "07 Health", "Whoop", "20*.md"))):
        m = re.search(r"deep \(SWS\): ([0-9.]+)", open(p, encoding="utf-8").read())
        if m:
            v.append((os.path.basename(p)[:10], float(m.group(1))))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sedf", default=os.path.join(ROOT, "data", "sedf"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--vault", default=None)
    ap.add_argument("--subjects", default="SC40")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "trial_power.md"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.insert(0, ROOT)
    import data
    from trial import outcomes as O
    os.makedirs(a.cache, exist_ok=True)
    nights = [(n, p, h, a.cache) for n, p, h in data.find_nights(a.sedf) if n.startswith(a.subjects)]
    from multiprocessing import Pool
    with Pool(min(a.jobs, len(nights))) as pool:
        res = pool.map(sedf_night, nights)
    thr = float(np.percentile(np.concatenate([r[4] for r in res]), 20))  # pooled, like calibrate()
    per = {"p1_evoked_rel_log10": {}, "evoked_swp_abs_log10": {}, "s1_nrem_swa_log10": {}, "s2_sw_per_h": {}}
    rows = []
    for name, x, gate, play, _ in res:
        o = O.night(x, gate, play, thr)
        rows.append((name, o))
        for k in per:
            per[k].setdefault(name[3:5], []).append(o[k])
    L = ["# Trial power estimate", "",
         f"Sleep-EDF nights: {len(rows)} ({a.subjects}*), Fpz-Cz, oracle N2/N3 gate, slowphase v0.3 "
         "default (Kalman, 55 ms) events with no sound = what a SHAM night looks like.", "",
         "| night | events (clean) | gate h | P1 log10 ratio | S1 log10 uV^2 | S2 waves/h | phase acc % |",
         "|---|---|---|---|---|---|---|"]
    for name, o in rows:
        L.append(f"| {name} | {o['n_events_clean']} | {o['gate_clean_h']:.2f} | {o['p1_evoked_rel_log10']:.3f} | "
                 f"{o['s1_nrem_swa_log10']:.3f} | {o['s2_sw_per_h']:.0f} | {o['phase_acc_pct']:.1f} |")
    L += ["", "## Within-person, between-night SD (consecutive night pairs)", "",
          "| outcome | SD | pairs |", "|---|---|---|"]
    sds = {}
    for k, v in per.items():
        sd, n = within_sd(v)
        sds[k] = sd
        L.append(f"| {k} | {sd:.4f} | {n} |")
    L += ["", "## Nights needed (total randomized, blocks of 4, 80% power, two-sided alpha .05)", "",
          "Effects are scenarios, not literature values. All EEG outcomes are log10 power: +5% = 0.021, +10% = 0.041, +20% = 0.079, +30% = 0.114.", "",
          "| outcome | scenario | delta | SD | nights | power at 24 | power at 32 | power at 48 |",
          "|---|---|---|---|---|---|---|---|"]
    scen = {"p1_evoked_rel_log10": [("+5%", np.log10(1.05)), ("+10%", np.log10(1.1)), ("+20%", np.log10(1.2))],
            "evoked_swp_abs_log10": [("+10%", np.log10(1.1)), ("+20%", np.log10(1.2)), ("+30%", np.log10(1.3))],
            "s1_nrem_swa_log10": [("+5%", np.log10(1.05)), ("+10%", np.log10(1.1))]}
    for k, sc in scen.items():
        for lab, d in sc:
            n = n_for(d, sds[k])
            L.append(f"| {k} | {lab} | {d:.3f} | {sds[k]:.3f} | {n} | {power_t(d, sds[k], 24):.2f} | "
                     f"{power_t(d, sds[k], 32):.2f} | {power_t(d, sds[k], 48):.2f} |")
    if a.vault:
        w = whoop_deep(a.vault)
        v = np.array([x for _, x in w])
        dates = [d for d, _ in w]
        v_ex = np.array([x for d, x in w if d != "2026-12-01"])
        L += ["", f"## Whoop deep sleep (artiom, {len(v)} nights {dates[0]}..{dates[-1]})", "",
              f"mean {v.mean():.2f} h, SD {v.std(ddof=1):.2f} h; without 2026-12-01 (food poisoning, 2.95 h asleep): "
              f"mean {v_ex.mean():.2f} h, SD {v_ex.std(ddof=1):.2f} h", "",
              "| scenario | delta h | nights (SD all) | nights (SD w/o 12-01) | power at 32 |", "|---|---|---|---|---|"]
        for mins in (5, 10, 20, 30):
            d = mins / 60
            L.append(f"| +{mins} min | {d:.3f} | {n_for(d, v.std(ddof=1))} | {n_for(d, v_ex.std(ddof=1))} | "
                     f"{power_t(d, v_ex.std(ddof=1), 32):.2f} |")
    d = np.log10(1.1)
    L += ["", f"Check: Monte Carlo power of the actual block randomization test, P1 +10%, 16 nights: "
          f"{sim_check(d, sds['p1_evoked_rel_log10'], 16):.2f} vs t approximation "
          f"{power_t(d, sds['p1_evoked_rel_log10'], 16):.2f}.", ""]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
