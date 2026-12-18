"""Exploration (floating point): the minimal hyperplane projections of B_q^4.

N_q(a) = Gamma(1/q) E|a.X| as in explore_n3.py. For each q the script reports N_q at (e_1+e_2)/sqrt2 (which is
2^{1/2-1/q}), at d_3 = (1,1,1,0)/sqrt3 and at d_4 = (1,1,1,1)/2, scans the fundamental domain
a_1 >= ... >= a_4 >= 0 on a grid in x = (a_1^2, ..., a_4^2), and prints the grid minimum, the local minima of the grid
(points not exceeded by their grid neighbours), and the smallest gap N_q(a) - T_4(q), T_4 = min(N(e12), N(d_4)),
at distance >= r (in x) from e12 and d_4.
With "cross", it locates the zero of N_q(d_4) - 2^{1/2-1/q} by bisection.

Usage: python code/explore_n4.py q1 q2 ...     python code/explore_n4.py cross q_lo q_hi
"""
import itertools
import math
import sys

import numpy as np
from scipy import integrate, interpolate, special

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fastphi import Grid  # noqa: E402


class NQ:
    def __init__(self, q):
        self.q = q
        p = q / (q - 1)
        G = Grid(p, T=200.0, h=0.002)
        self.t = G.t
        self.spl = interpolate.CubicSpline(G.t, G.v)
        self.m2 = math.exp(special.gammaln(1 - 1 / p + 2 / p) - special.gammaln(1 - 1 / p))

    def __call__(self, x):
        t = self.t
        prod = np.ones_like(t)
        for xj in x:
            if xj > 0:
                prod *= self.spl(math.sqrt(xj) * t)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = (1 - prod) / t ** 2
        y[0] = 0.5 * self.m2 * sum(x)
        return math.gamma(1 / self.q) * 2 / math.pi * (integrate.simpson(y, x=t) + 1 / t[-1])


def simplex(m):
    pts = []
    for k in itertools.product(range(m + 1), repeat=3):
        k2, k3, k4 = k
        if k2 >= k3 >= k4 and m - k2 - k3 - k4 >= k2:
            pts.append((m - k2 - k3 - k4, k2, k3, k4))
    return pts


def scan(q, m=24):
    N = NQ(q)
    c2 = 2 ** (0.5 - 1 / q)
    xe, x3, x4 = (0.5, 0.5, 0, 0), (1 / 3, 1 / 3, 1 / 3, 0), (0.25,) * 4
    n3, n4 = N(x3), N(x4)
    T = min(c2, n4)
    K = simplex(m)
    V = {k: N(tuple(c / m for c in k)) for k in K}
    best = min(V, key=V.get)
    loc = []
    for k, v in V.items():
        nb = []
        for i in range(4):
            for j in range(4):
                if i != j:
                    kk = list(k)
                    kk[i] += 1
                    kk[j] -= 1
                    kk = tuple(kk)
                    if kk in V:
                        nb.append(V[kk])
        if all(v <= w for w in nb):
            loc.append(k)
    print(f"q = {q}: e12 {c2:.6f}, d3 {n3:.6f}, d4 {n4:.6f} (d4 - e12 = {n4 - c2:+.2e}, d3 - T = {n3 - T:+.2e});"
          f" grid min {V[best]:.6f} at {np.round(np.array(best) / m, 3)}", flush=True)
    print("   local minima: " + ", ".join(f"{np.round(np.array(k) / m, 3)}:{V[k] - T:+.2e}" for k in loc))
    X = np.array(K, dtype=float) / m
    gap = np.array([V[k] for k in K]) - T
    dist = np.minimum(np.linalg.norm(X - np.array(xe), axis=1), np.linalg.norm(X - np.array(x4), axis=1))
    for rad in (0.05, 0.1, 0.2, 0.3):
        sel = dist >= rad - 1e-9
        j = np.argmin(np.where(sel, gap, np.inf))
        print(f"   min gap at distance >= {rad} from e12 and d4: {gap[j]:+.3e} at x = {np.round(X[j], 3)}")


def cross(lo, hi):
    f = lambda q: NQ(q)((0.25,) * 4) - 2 ** (0.5 - 1 / q)
    flo, fhi = f(lo), f(hi)
    assert flo > 0 > fhi
    for _ in range(30):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    print(f"N_q(d_4) = 2^(1/2-1/q) at q = {lo:.7f}")


if __name__ == "__main__":
    if sys.argv[1] == "cross":
        cross(float(sys.argv[2]), float(sys.argv[3]))
    else:
        for s in sys.argv[1:]:
            scan(float(s))
