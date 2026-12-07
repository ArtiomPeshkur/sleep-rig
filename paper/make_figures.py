"""Draw the preprint figures from paper/numbers.csv and results/kalman_by_age_55ms.csv.
Numbers are copied from the repo's result files (see the `source` column); this script does
not rerun the benchmark.  Run:  python paper/make_figures.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b0b0b0", "#191919", "#666666"
FAM = {"state-space": BLUE, "learned play-time": BLUE}   # model of the future phase
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

n = pd.read_csv(os.path.join(HERE, "numbers.csv"))
LABEL = {"kalman_oscillator": "Kalman oscillator (SSPE-style)",
         "mcintosh_linear": "Linear play-time map (McIntosh & Sajda)",
         "ridge_forecast": "Ridge play-time forecaster",
         "hybrid_flank_echt": "Flank + ecHT hybrid",
         "cecht_osmers": "Calibrated ecHT (Osmers)",
         "flank": "Rising-flank threshold + delay",
         "wavelet_extrapolate": "Wavelet + extrapolation (TWave-style)",
         "chen_streaming_cecht": "Streaming cecHT (Chen)",
         "echt_1s": "ecHT, 1 s window",
         "mcintosh_fir_hilbert": "FIR + Hilbert + delay push (py_eegepe)",
         "etp_opitz_flank": "ETP + flank gate",
         "etp_opitz": "ETP as published",
         "trough_delay": "Trough + fixed delay (Ngo-style)"}

# Fig 1: all methods, 55 ms, subjects 0-9
d = n[(n.set == "s0-9") & (n.truth_band == "0.5-2") & (n.latency_ms == 55)].sort_values("hit_pct")
fig, ax = plt.subplots(figsize=(6.2, 4.2))
cols = [FAM.get(f, GREY) for f in d.family]
ax.barh([LABEL[m] for m in d.method], d.hit_pct, color=cols, height=0.6,
        xerr=d.hit_sd.fillna(0), error_kw=dict(ecolor=INK2, lw=0.8, capsize=0))
for y, (v, sd) in enumerate(zip(d.hit_pct, d.hit_sd.fillna(0))):
    ax.text(v + sd + 1.2, y, f"{v:.1f}", va="center", color=INK, fontsize=8)
ax.axvline(25, color=INK2, lw=0.8, ls=":")
ax.text(25.5, -0.9, "chance 25%", color=INK2, fontsize=7)
ax.set_xlim(0, 95)
ax.set_xlabel("% of clicks within ±45° of the up-state\n(55 ms latency, held-out subjects 0-9, 20 splits, ±SD)")
fig.suptitle("Blue: methods that model the phase at play time. Grey: window-based or threshold rules.",
             fontsize=8, x=0.02, ha="left", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_methods_55ms.png"), dpi=200); plt.close(fig)

# Fig 2: latency, methods with 0/55/100 ms
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for m, c in [("kalman_oscillator", BLUE), ("ridge_forecast", "#84b9f3"),
             ("hybrid_flank_echt", ORANGE), ("flank", GREY)]:
    e = n[(n.method == m) & (n.set == "s0-9") & (n.truth_band == "0.5-2")].sort_values("latency_ms")
    ax.plot(e.latency_ms, e.hit_pct, color=c, lw=2, marker="o", ms=5)
    dy = {"hybrid_flank_echt": 1.2, "flank": -1.2}.get(m, 0)
    ax.text(103, e.hit_pct.iloc[-1] + dy, LABEL[m].split(" (")[0], va="center", fontsize=7, color=INK)
ax.set_xticks([0, 55, 100]); ax.set_xlim(-5, 175); ax.set_ylim(40, 90)
ax.set_xlabel("end-to-end latency (ms)"); ax.set_ylabel("% within ±45°")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_latency.png"), dpi=200); plt.close(fig)

# Fig 3: two ground-truth definitions
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ms = ["kalman_oscillator", "ridge_forecast", "hybrid_flank_echt", "flank"]
for i, band in enumerate(["0.5-2", "0.3-4"]):
    e = n[(n.set == "s0-9") & (n.truth_band == band) & (n.latency_ms == 55)].set_index("method").loc[ms]
    ax.bar([k + (i - 0.5) * 0.38 for k in range(4)], e.hit_pct, width=0.36,
           color=[BLUE, ORANGE][i], label=f"truth {band} Hz")
    for k, v in enumerate(e.hit_pct):
        ax.text(k + (i - 0.5) * 0.38, v + 1, f"{v:.0f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(["Kalman", "Ridge", "Hybrid", "Flank"])
ax.set_ylabel("% within ±45° (55 ms)"); ax.set_ylim(0, 90); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_two_truths.png"), dpi=200); plt.close(fig)

# Fig 4: by age (pooled clicks, fixed targets; results/kalman_by_age_55ms.csv)
a = pd.read_csv(os.path.join(HERE, "..", "results", "kalman_by_age_55ms.csv"))
a["band"] = pd.cut(a.age, [0, 40, 60, 80, 200], labels=["≤40", "41-60", "61-80", "81+"])
g = a.groupby(["band", "method"], observed=True)[["hits", "clicks"]].sum()
g = (100 * g.hits / g.clicks).unstack()
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for m, c, lab in [("kalman", BLUE, "Kalman"), ("hybrid", ORANGE, "Hybrid")]:
    ax.plot(range(4), g[m], color=c, lw=2, marker="o", ms=5)
    ax.text(3.1, g[m].iloc[-1], lab, va="center", fontsize=8, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(g.index); ax.set_xlim(-0.3, 3.7); ax.set_ylim(40, 90)
ax.set_xlabel("age band (years)"); ax.set_ylabel("% within ±45° (55 ms)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_age.png"), dpi=200); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
