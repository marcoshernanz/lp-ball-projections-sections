"""Exploration (floating point): how far the section argument reaches with Barthe's bound.

For p > 2 and eta = 1/2 - 1/p: the normalized volumes N(d_n) of the diagonal sections for n = 3..8, the smallest
x* such that Barthe's bound exp(eta phi(x)), phi(x) = h(x) + 1 - x >= H(a) for max a_j^2 = x, is below min_n N(d_n),
the tangent margin (l_3 - G)/eta on [1, 2] and s^3 G''/eta on [2, 50] (G = Ball's function, explore_sec.py).

Usage: python code/explore_barthe.py p [p ...]
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from scipy import integrate, special  # noqa: E402
from explore_sec import psit_grid, G_of  # noqa: E402


def phi(x):  # bound for H(a) when max a_j^2 = x
    return -(1 - x) * math.log(1 - x) + (1 - x) if x < 1 else 0.0

for p in [float(a) for a in sys.argv[1:]]:
    eta = 0.5 - 1 / p
    al = 1 / p
    m2 = special.gamma(3 * al) / special.gamma(al)
    f0 = math.sqrt(m2) / (2 * special.gamma(1 + al))
    vs, ps = psit_grid(p)
    neg = ps < 0
    G = lambda s: G_of(vs, ps, s)
    Nd = {}
    for n in range(3, 9):
        dn = 2 * math.sqrt(n) * integrate.simpson(np.where(neg, np.abs(ps) ** n, 0.0), x=vs)
        Nd[n] = (G(n) - dn) / (math.pi * f0)
    nmin = min(Nd.values())
    # smallest x* with Barthe below the diagonal minimum
    xs = np.linspace(0.3, 0.999, 700)
    ok = [x for x in xs if math.exp(eta * phi(x)) < nmin]
    xstar = ok[0] if ok else float("nan")
    hs = 1e-3
    G3 = G(3.0); dG3 = (G(3 + hs) - G(3 - hs)) / (2 * hs)
    tm = [(s, (G3 + dG3 * (s - 3) - G(s)) / eta) for s in np.linspace(1, 2, 21)]
    conc = [(s, s ** 3 * (G(s + hs) - 2 * G(s) + G(s - hs)) / hs ** 2 / eta) for s in [2, 2.2, 2.5, 3, 3.5, 4, 5, 7, 10, 20, 50]]
    print(f"p = {p}: eta = {eta:.4f}; N(d_n) n=3..8: " + " ".join(f"{v:.5f}" for v in Nd.values())
          + f"; first order 1+eta H(d_3) = {1 + eta * 2 * math.log(1.5):.5f}")
    print(f"  Barthe below min N(d_n) for max a_j^2 >= x* = {xstar:.3f} (s* = {1 / xstar:.3f})")
    print("  tangent (l_3 - G)/eta: " + " ".join(f"{s:.2f}:{m:+.4f}" for s, m in tm))
    print("  s^3 G''/eta: " + " ".join(f"{s}:{m:+.3f}" for s, m in conc), flush=True)
