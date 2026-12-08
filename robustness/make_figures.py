"""Figures + summary table from robustness/results/*.csv (no rerun).  python robustness/make_figures.py"""
import glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b0b0b0", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
LABEL = {"kalman_oscillator": "Kalman oscillator", "ext_eegepe_mcintosh_v2": "McIntosh linear",
         "ridge_forecast": "Ridge forecaster", "hybrid_flank_echt": "Flank + ecHT hybrid",
         "flank": "Rising flank", "echt_1s": "ecHT 1 s", "wavelet_extrapolate": "TWave-style",
         "trough_delay": "Trough + delay"}
STYLE = {"kalman_oscillator": (BLUE, "-", 2.2), "ext_eegepe_mcintosh_v2": (BLUE, "--", 1.4),
         "ridge_forecast": (BLUE, ":", 1.4), "hybrid_flank_echt": (ORANGE, "-", 1.6)}


def summ(files):
    d = pd.concat([pd.read_csv(f) for f in files])
    return d.groupby(["submission", "latency_ms"]).agg(hit=("hit", "mean"), sd=("hit", "std"),
                                                       n=("hit", "size"), clicked=("fired", "mean"),
                                                       on_h=("on_target_h", "mean")).reset_index()


# Fig A: latency
lat = summ(glob.glob(os.path.join(R, "latency_s0-9*.csv"))).drop_duplicates(["submission", "latency_ms"])
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for m, g in lat.groupby("submission"):
    if len(g) < 4:
        continue
    c, ls, lw = STYLE.get(m, (GREY, "-", 1.0))
    mk = {"flank": "s", "echt_1s": "^", "trough_delay": "x"}.get(m, "o")
    ax.plot(g.latency_ms, g.hit, color=c, ls=ls, lw=lw, marker=mk, ms=3.5, label=LABEL.get(m, m))
ax.axhline(25, color=GREY, lw=0.6, ls=":"); ax.text(140, 26, "chance", fontsize=7, color=INK2)
ax.set_xlabel("end-to-end latency (ms)"); ax.set_ylabel("% clicks within ±45° of the up-state peak")
ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
ax.set_ylim(20, 90); ax.set_xlim(-5, 155); ax.set_title("Accuracy vs latency, Sleep-EDF subjects 0-9, held-out subjects",
                                   fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_latency.png"), dpi=200)
lat.to_csv(os.path.join(R, "summary_latency.csv"), index=False, float_format="%.2f")

rows = []
for kind, pat in (("arming", "arming_*.csv"), ("gate", "gate_*.csv"), ("hmc", "hmc_*.csv")):
    for f in sorted(glob.glob(os.path.join(R, pat))):
        v = os.path.basename(f)[len(kind) + 1:-4]
        s = summ([f]); s.insert(0, "variant", v); s.insert(0, "test", kind)
        rows.append(s)
if rows:
    S = pd.concat(rows)
    S.to_csv(os.path.join(R, "summary_tests.csv"), index=False, float_format="%.2f")
    print(S.pivot_table(index=["test", "variant"], columns="submission", values="hit").round(1).to_string())
print(lat.pivot_table(index="latency_ms", columns="submission", values="hit").round(1).to_string())

# paired Kalman - other, same splits
P = []
for f in sorted(glob.glob(os.path.join(R, "*.csv"))):
    b = os.path.basename(f)
    if b.startswith("summary"):
        continue
    d = pd.read_csv(f)
    for Lms, g in d.groupby("latency_ms"):
        k = g[g.submission == "kalman_oscillator"].sort_values("split")
        if k.empty:
            continue
        for m, o in g.groupby("submission"):
            o = o.sort_values("split")
            if m == "kalman_oscillator" or len(o) != len(k):
                continue
            dd = k.hit.values - o.hit.values
            P.append(dict(file=b[:-4], latency_ms=Lms, vs=m, kalman=k.hit.mean(), other=o.hit.mean(),
                          diff=dd.mean(), diff_sd=dd.std(ddof=1), kalman_better=int((dd > 0).sum()),
                          n=len(dd), kalman_on_h=k.on_target_h.mean(), other_on_h=o.on_target_h.mean()))
P = pd.DataFrame(P)
P.to_csv(os.path.join(R, "summary_paired.csv"), index=False, float_format="%.2f")
print(P[P.latency_ms == 55].round(1).to_string(index=False))
