"""Exploration (floating point): the landscape of the central sections of B_p^4.

With the characteristic function phi of the density e^{-|x|^p}/(2 Gamma(1 + 1/p)) (explore_secn.phi_table),
    V_p(a)/vol(B_p^3) = 2 Gamma(1 + 1/p) (1/pi) int_0^oo prod_j phi(a_j t) dt     (|a| = 1).
The fundamental domain a_1 >= ... >= a_4 >= 0 is parametrized by x = (a_2, a_3, a_4)/a_1 in the simplex
{1 >= b >= c >= e >= 0}. For each p we evaluate V_p on a grid of the simplex and report the largest value relative to
max(V_p(d), V_p(e_12)) away from d = (1, 1, 1) and e_12 = (1, 0, 0), the discrete local maxima, and the values at the
other symmetric points (1, 1, 0) (the direction (1, 1, 1, 0)), (0, 0, 0) (e_1) and (1, 1/2, 1/2) etc.
Usage: explore_sec4.py [grid]   (grid = number of steps per unit, default 20)
"""
import math
import sys

import numpy as np
from scipy import special

from explore_secn import phi_table


def section_values(p, pts, table, T=60.0, nt=12001):
    """V_p(a)/vol(B_p^3) at the points x of pts (rows (b, c, e)), a = (1, b, c, e)/|.|"""
    ts = np.linspace(0, T, nt)
    w = np.full(nt, 2.0)
    w[1::2] = 4.0
    w[0] = w[-1] = 1.0
    w *= (ts[1] - ts[0]) / 3                                   # Simpson weights
    out = np.empty(len(pts))
    for i, x in enumerate(pts):
        a = np.array([1.0, *x])
        a /= np.linalg.norm(a)
        prod = np.ones(nt)
        for aj in a:
            if aj > 0:
                prod *= table(aj * ts)
        out[i] = prod @ w
    return 2 * special.gamma(1 + 1 / p) / math.pi * out


def landscape(p, m):
    table = phi_table(p, 61.0, 0.01)
    grid = [(i / m, j / m, k / m) for i in range(m + 1) for j in range(i + 1) for k in range(j + 1)]
    idx = {g: n for n, g in enumerate(grid)}
    vals = section_values(p, np.array(grid), table)
    vd, ve = vals[idx[(1.0, 1.0, 1.0)]], vals[idx[(1.0, 0.0, 0.0)]]
    top = max(vd, ve)
    rel = vals / top
    far = [n for n, g in enumerate(grid)
           if math.dist(g, (1, 1, 1)) > 0.2 and math.dist(g, (1, 0, 0)) > 0.2]
    nfar = max(far, key=lambda n: rel[n])
    # discrete local maxima in the simplex (neighbours at distance one grid step, inside the simplex)
    loc = []
    for n, (i, j, k) in enumerate(grid):
        ii, jj, kk = round(i * m), round(j * m), round(k * m)
        better = True
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    g = ((ii + di) / m, (jj + dj) / m, (kk + dk) / m)
                    if g in idx and g != (i, j, k) and vals[idx[g]] > vals[n]:
                        better = False
        if better:
            loc.append((grid[n], rel[n]))
    sym = {s: rel[idx[s]] for s in ((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.5, 0.5, 0.5), (1.0, 0.5, 0.5))}
    return vd, ve, grid[nfar], rel[nfar], loc, sym


if __name__ == "__main__":
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for p in (2.5, 3, 4, 5, 6, 7, 7.5, 7.6567, 8, 9, 10, 12, 15, 20, 26.3):
        vd, ve, gfar, rfar, loc, sym = landscape(p, m)
        locs = ", ".join(f"({g[0]:.2f},{g[1]:.2f},{g[2]:.2f}): {r:.6f}" for g, r in loc)
        print(f"p={p:7.4f}  V(d)/V(e12) - 1 = {vd / ve - 1:+.6f}  far max {rfar:.6f} at {gfar}  "
              f"e1 {sym[(0.0, 0.0, 0.0)]:.4f} (1,1,1,0) {sym[(1.0, 1.0, 0.0)]:.6f}  local maxima: {locs}", flush=True)
