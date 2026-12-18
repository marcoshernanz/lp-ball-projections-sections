"""Exploration: margin of H_p(a,b) and of the large-coefficient bound over the target."""
import sys, math, json
import numpy as np
from scipy import special, integrate
from fastphi import Grid, H, targets, moment

def region3(p, a, cs):
    """E max(a|X|, sqrt(1-a^2) cs)."""
    beta = math.sqrt(max(1 - a * a, 0)) * cs
    tail = lambda u: special.gammaincc(1 - 1 / p, u ** p)
    v, _ = integrate.quad(tail, beta / a, 50, limit=200, epsabs=1e-13)
    return beta + a * v

qs = [1.03, 1.1, 1.2, 1.3, 4/3, 1.4, 1.5, 1.6, 1.7]
A = np.concatenate([1/math.sqrt(2) + np.array([1e-4, 1e-3, 3e-3, 0.01, 0.02, 0.04]), np.linspace(0.76, 0.99, 24), [0.995, 0.999]])
fr = np.array([1.0, 0.995, 0.98, 0.95, 0.9, 0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0.01])
res = []
for q in qs:
    p = q / (q - 1)
    g = Grid(p, T=200.0, h=0.002, npan=1200)
    c2, gg = targets(p); cs = min(c2, gg)
    rows = []
    for a in A:
        sig = math.sqrt(1 - a * a)
        hv = np.array([H(g, a, f * sig) for f in fr]) - cs
        r3 = region3(p, a, cs) - cs
        rows.append((a, hv.min(), fr[np.argmin(hv)], r3))
    # A0: first a where H margin negative ; A1: first a from which region3 positive onwards
    Hneg = [r[0] for r in rows if r[1] < 0]
    R3pos = [r[0] for r in rows if r[3] > 0]
    print(f"q={q:.4f}: first a with H<target: {Hneg[0] if Hneg else None}; region3 >0 from a={min(R3pos) if R3pos else None}")
    for r in rows:
        print(f"   a={r[0]:.5f} minH-cs={r[1]:+.5f} (b/sig={r[2]})  R3-cs={r[3]:+.5f}")
    res.append(dict(q=q, rows=[list(map(float, r)) for r in rows]))
json.dump(res, open('../results/explore_H.json', 'w'), indent=1)
