"""Arming sweep table with paired Kalman differences (same split index).  python robustness/arming_table.py"""
import os
import pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
M = ["kalman_oscillator", "ext_eegepe_mcintosh_v2", "ridge_forecast", "hybrid_flank_echt", "echt_1s"]
rows = []
for v, lab in [("p5", "p5 (default)"), ("p15", "p15"), ("p30", "p30"), ("p50", "p50"), ("all", "none")]:
    fs = [os.path.join(R, f"arming_{v}{s}.csv") for s in ("", "_fast", "_learned")]
    d = pd.concat([pd.read_csv(f) for f in fs if os.path.exists(f)])
    k = d[d.submission == M[0]].set_index("split").hit
    r = {"threshold": lab}
    for m in M:
        g = d[d.submission == m].set_index("split").hit
        r[m] = round(g.mean(), 1)
        if m != M[0]:
            dd = k.loc[g.index] - g
            r["kalman_minus_" + m] = f"{dd.mean():+.1f} ({(dd > 0).sum()}/{len(dd)})"
    r["clicked_kalman"] = round(d[d.submission == M[0]].fired.mean(), 0)
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(os.path.join(R, "summary_arming.csv"), index=False)
print(T.to_string(index=False))
