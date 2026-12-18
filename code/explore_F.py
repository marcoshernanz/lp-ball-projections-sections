"""Exploration: margin of the Haagerup-type function F_p(s) over the target min(c2, g)."""
import sys, math, json
import numpy as np
from fastphi import Grid, F, targets, moment

qs = [1.005, 1.02, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.32, 1.333, 4/3, 1.334, 1.34, 1.36, 1.4, 1.45, 1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 1.98]
ss = np.concatenate([np.linspace(1, 2, 21), np.linspace(2.02, 4, 34), np.geomspace(4.2, 1e4, 60)])
out = []
for q in qs:
    p = q / (q - 1)
    g = Grid(p, T=200.0, h=0.002)
    c2, gg = targets(p)
    cs = min(c2, gg)
    vals = np.array([F(g, s) for s in ss])
    m = vals - cs
    sig = math.sqrt(moment(p, 2)); k4 = moment(p, 4) - 3 * moment(p, 2) ** 2
    asym = -k4 / (12 * math.sqrt(2 * math.pi) * sig ** 3)
    big = ss >= 2
    i2 = np.argmin(np.abs(ss - 2.0))
    slope2 = (F(g, 2.001) - F(g, 2.0)) / 0.001
    rec = dict(q=q, p=p, c2=c2, g=gg, minF_s_ge2=float(m[big].min()), argmin=float(ss[big][np.argmin(m[big])]),
               minF_s_1_2=float(m[ss <= 2].min()), arg12=float(ss[ss <= 2][np.argmin(m[ss <= 2])]),
               slope_at_2=slope2, s_times_gap_at_1e4=float(1e4 * (vals[-1] - gg)), asym_const=asym)
    out.append(rec)
    print(f"q={q:.4f} c2-g={c2-gg:+.5f} min(s>=2)={rec['minF_s_ge2']:+.2e}@{rec['argmin']:.3g}  min(1<=s<=2)={rec['minF_s_1_2']:+.4f}@{rec['arg12']:.2f}  F'(2)={slope2:.4f}  s*(F-g)@1e4={rec['s_times_gap_at_1e4']:.4f} asym={asym:.4f}", flush=True)
json.dump(out, open('../results/explore_F.json', 'w'), indent=1)
