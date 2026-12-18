"""Exploration (floating point): the extremal hyperplane projections and sections in dimension 3.

Projections of B_q^3 (1 < q < 2): N_q(a) = Gamma(1/q) E|a.X|, X with density c_p |x|^{p-2} e^{-|x|^p}, p = q/(q-1),
computed as (2/pi) int_0^inf (1 - prod_j phi(a_j t)) t^{-2} dt. Sections of B_r^3 (r > 2):
Nt_r(a) = vol(B_r^3 cap a^perp)/vol(B_r^2) = (2 Gamma(1 + 1/r)/pi) int_0^inf prod_j gam(a_j t) dt, gam the
characteristic function of the density e^{-|x|^r}/(2 Gamma(1 + 1/r)).

For each exponent the script scans the fundamental domain a_1 >= a_2 >= a_3 >= 0 of the sphere on a grid in
x = (a_1^2, a_2^2, a_3^2), reports the extremal value and where it is attained, the values at the diagonal d and at
(e_1+e_2)/sqrt 2, and the local extrema of the grid (points not exceeded by their 8 grid neighbours in (x_2, x_3);
only a rough indication: the curve (y, y, 1 - 2y) leaves a grid point in a direction that is not among them).

Usage: python code/explore_n3.py proj q1 q2 ...   or   python code/explore_n3.py sec r1 r2 ...
"""
import math
import sys

import numpy as np
from scipy import integrate, interpolate, special

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fastphi import Grid  # noqa: E402


def gam_grid(r, T=400.0, h=0.004):
    W = 40.0 ** (1 / r)
    ts = np.arange(0.0, T + h / 2, h)
    out = np.empty_like(ts)
    g = special.gamma(1 + 1 / r)
    for i, t in enumerate(ts):
        if t == 0:
            val, _ = integrate.quad(lambda x: math.exp(-x ** r), 0, W)
        else:
            val, _ = integrate.quad(lambda x: math.exp(-x ** r), 0, W, weight="cos", wvar=t, limit=400)
        out[i] = val / g
    return ts, out


def simplex_points(m):
    """x = (x1, x2, x3) with x1 >= x2 >= x3 >= 0, x1 + x2 + x3 = 1, on a grid of step 1/m in (x2, x3)."""
    pts = []
    for k3 in range(0, m + 1):
        for k2 in range(k3, m + 1):
            x3, x2 = k3 / m, k2 / m
            x1 = 1 - x2 - x3
            if x1 >= x2 - 1e-12:
                pts.append((x1, x2, x3))
    return np.array(pts)


def proj_values(q, X):
    p = q / (q - 1)
    G = Grid(p, T=200.0, h=0.002)
    t = G.t
    spl = interpolate.CubicSpline(G.t, G.v)      # linear interpolation errors would be amplified by t^-2 near 0
    out = np.empty(len(X))
    for i, x in enumerate(X):
        a = np.sqrt(x)
        prod = np.ones_like(t)
        for aj in a:
            if aj > 0:
                prod *= spl(aj * t)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = (1 - prod) / t ** 2
        m2 = math.exp(special.gammaln(1 - 1 / p + 2 / p) - special.gammaln(1 - 1 / p))
        y[0] = 0.5 * m2
        val = 2 / math.pi * (integrate.simpson(y, x=t) + 1 / t[-1])
        out[i] = math.gamma(1 / q) * val
    return out


def sec_values(r, X, tab):
    ts, gv = tab
    spl = interpolate.CubicSpline(ts, gv)        # linear interpolation creates spurious local maxima
    out = np.empty(len(X))
    for i, x in enumerate(X):
        a = np.sqrt(x)
        T = ts[-1] * a[0] / 1.0
        tt = ts[ts <= ts[-1]]
        prod = np.ones_like(tt)
        for aj in a:
            if aj > 0:
                prod *= spl(aj * tt)
        out[i] = 2 * special.gamma(1 + 1 / r) / math.pi * integrate.simpson(prod, x=tt)
    return out


def local_extrema(X, V, m, kind):
    idx = {tuple(np.round(x * m).astype(int)): i for i, x in enumerate(X)}
    res = []
    for i, x in enumerate(X):
        k = np.round(x * m).astype(int)
        nb = []
        for d2 in (-1, 0, 1):
            for d3 in (-1, 0, 1):
                if d2 == d3 == 0:
                    continue
                kk = (k[0] - d2 - d3, k[1] + d2, k[2] + d3)
                if kk in idx:
                    nb.append(V[idx[kk]])
        if kind == "min" and all(V[i] <= v for v in nb):
            res.append(i)
        if kind == "max" and all(V[i] >= v for v in nb):
            res.append(i)
    return res


def main():
    mode = sys.argv[1]
    exps = [float(s) for s in sys.argv[2:]]
    m = 48
    X = simplex_points(m)
    xd = np.array([1 / 3] * 3)
    xe = np.array([0.5, 0.5, 0.0])
    X = np.vstack([X, xd, xe])
    for e in exps:
        if mode == "proj":
            V = proj_values(e, X)
            kind = "min"
        else:
            V = sec_values(e, X, gam_grid(e))
            kind = "max"
        vd, ve = V[-2], V[-1]
        target = min(vd, ve) if kind == "min" else max(vd, ve)
        Vg, Xg = V[:-2], X[:-2]
        best = Vg.argmin() if kind == "min" else Vg.argmax()
        loc = local_extrema(Xg, Vg, m, kind)
        print(f"{mode} {e}: diag {vd:.6f}, e12 {ve:.6f} (diag - e12 = {vd - ve:+.2e}); grid {kind} {Vg[best]:.6f} at "
              f"x = {np.round(Xg[best], 4)}; local {kind}s: " +
              ", ".join(f"{np.round(Xg[i], 3)}:{Vg[i]:.6f}" for i in loc), flush=True)
        # the margin away from the two candidates
        dist = np.minimum(np.linalg.norm(Xg - xd, axis=1), np.linalg.norm(Xg - xe, axis=1))
        gap = (Vg - target) if kind == "min" else (target - Vg)
        for rad in (0.05, 0.1, 0.2):
            sel = dist >= rad
            j = np.argmin(np.where(sel, gap, np.inf))
            print(f"    min gap at distance >= {rad} from the candidates: {gap[j]:+.3e} at x = {np.round(Xg[j], 3)}")


if __name__ == "__main__":
    main()
