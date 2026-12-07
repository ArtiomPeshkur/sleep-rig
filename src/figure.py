import sys, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
sys.argv = [sys.argv[0], sys.argv[1]] + sys.argv[2:]
import score as S

df = pd.read_csv(sys.argv[2])
out = sys.argv[3]
LABEL = {"fixed": "Trough + fixed delay", "flank": "Rising flank (r=0.5) + delay",
         "pll": "Phase-locked loop", "echt100": "ecHT, 1.0 s window", "echt150": "ecHT, 1.5 s window",
         "echt200": "ecHT, 2.0 s window", "ar_tr": "AR forecast at trough", "ar_fl": "AR forecast at flank"}
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
COL = {0: "#257de0", 55: "#f47230", 100: "#00b894"}
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID})

g = df.groupby(["latency_ms", "method"]).agg(hit=("hit", "mean"), sd=("hit", "std"),
                                             ot=("on_target_h", "mean"), ot_sd=("on_target_h", "std"))
order = g.loc[55].sort_values("hit").index.tolist()
y = np.arange(len(order))
fig = plt.figure(figsize=(14, 6))
ax = fig.add_axes([0.16, 0.2, 0.33, 0.66])
for k, (L, off) in enumerate([(0, -0.22), (55, 0), (100, 0.22)]):
    v = g.loc[L].loc[order]
    ax.errorbar(v.hit, y + off, xerr=v.sd, fmt="o", ms=6, color=COL[L], ecolor=COL[L],
                elinewidth=1.2, capsize=0, label=f"{L} ms latency", zorder=3)
ax.axvline(25, color=TXT2, lw=1, ls=":"); ax.text(25.5, len(order) - 0.45, "chance 25%", color=TXT2, fontsize=8)
ax.axvline(61.8, color=TXT2, lw=1, ls="--")
ax.text(62.3, len(order) - 0.45, "closed-loop-sleep\nheadline 61.8%*", color=TXT2, fontsize=8, va="top")
ax.set_yticks(y); ax.set_yticklabels([LABEL[m] for m in order])
ax.set_xlabel("Clicks within ±45° of the up-state peak (%)")
ax.set_xlim(20, 72); ax.set_ylim(-0.6, len(order) - 0.2)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=8)
ax.set_title("A. Hit rate on held-out people (mean ± SD, 20 splits)", loc="left", fontsize=10, pad=24)

# B: polar histograms at 55 ms, split-0-style: tune on all, here use median params on all nights
d55 = df[df.latency_ms == 55].groupby("method").param.median()
for i, m in enumerate(["flank", "echt100"]):
    axp = fig.add_axes([0.575 + i * 0.235, 0.22, 0.17, 0.56], projection="polar")
    e = []
    for n, d in S.W.items():
        c = S.clicks(d, m, d55[m], 6)
        ok = (c >= 0) & (c < d["truth"].shape[1])
        e.append(d["truth"][np.nonzero(ok)[0], c[ok]])
    e = np.concatenate(e)
    bins = np.linspace(-np.pi, np.pi, 37)
    h, _ = np.histogram(e, bins)
    cols = ["#257de0" if abs(c) <= np.pi / 4 + 1e-9 else "#b6d5f8" for c in (bins[:-1] + bins[1:]) / 2]
    axp.bar((bins[:-1] + bins[1:]) / 2, h, width=2 * np.pi / 36 * 0.9, color=cols, edgecolor="white", lw=0.5)
    z = np.exp(1j * e).mean()
    axp.annotate("", xy=(np.angle(z), abs(z) * h.max()), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.5))
    axp.set_theta_zero_location("N"); axp.set_theta_direction(-1)
    axp.set_yticklabels([]); axp.grid(color=GRID)
    axp.set_xticks(np.deg2rad([0, 90, 180, 270]))
    axp.set_xticklabels(["0° peak", "90°", "±180°\ntrough", "-90°\nrising"], fontsize=8)
    axp.set_title(f"{LABEL[m]}\n{np.mean(np.abs(e) <= np.pi/4)*100:.1f}% within ±45°, n={e.size:,}",
                  fontsize=9, pad=14)
fig.text(0.56, 0.92, "B. True phase at click, 55 ms latency (all 20 nights, median tuned parameter)",
         fontsize=10)
fig.text(0.01, 0.015, "Sleep-EDF Cassette, Fpz-Cz, 10 people aged 25-34, 20 nights. Truth = zero-phase 0.5-2 Hz Butterworth + Hilbert. "
         "Hypnogram N2/N3 gate (oracle), adaptive deepest-5% trough arming.\n"
         "*Headline from github.com/Taran-Douley/closed-loop-sleep: 153 nights, all ages, learned causal gate, ridge timing model. Not the same conditions; not a head-to-head.",
         fontsize=7.5, color=TXT2)
fig.savefig(out, dpi=200)
print("saved", out)
