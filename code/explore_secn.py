"""Exploration (floating point): the crossing p'(n) of the diagonal section and Ball's section of B_p^n.

With xi_j i.i.d. of density e^{-|x|^p}/(2 Gamma(1 + 1/p)) and characteristic function phi,
    vol(B_p^n ∩ a^perp)/vol(B_p^{n-1}) = 2 Gamma(1 + 1/p) (1/pi) int_0^oo prod_j phi(a_j t) dt,
which is 2^{1/2 - 1/p} for Ball's hyperplane and, at the diagonal, 2 Gamma(1 + 1/p)/pi int_0^oo phi(t/sqrt n)^n dt.
phi is tabulated on a grid by composite Gauss-Legendre quadrature and interpolated; the crossing is found by
bisection. Prints p'(n) for several n; p'(n) -> p_0 = 26.265... (Oleszkiewicz) as n -> oo.
"""
import math

import numpy as np
from scipy import integrate, interpolate, special


GL_X, GL_W = np.polynomial.legendre.leggauss(16)


def phi_table(p, vmax, h, panels=3000):
    """phi(v) = 2c int_0^X cos(v x) e^{-x^p} dx, X = 40^{1/p} (e^{-x^p} < 5e-18 beyond), by composite
    Gauss-Legendre (e^{-x^p} is nearly a step at x = 1 for large p, which defeats adaptive Fourier quadrature)"""
    vs = np.arange(0, vmax + h, h)
    c = 1 / (2 * special.gamma(1 + 1 / p))
    X = 40 ** (1 / p)
    edges = np.linspace(0, X, panels + 1)
    xs = ((edges[1:] - edges[:-1])[:, None] * (GL_X[None, :] + 1) / 2 + edges[:-1, None]).ravel()
    ws = ((edges[1:] - edges[:-1])[:, None] / 2 * GL_W[None, :]).ravel() * np.exp(-xs ** p)
    vals = np.concatenate([np.cos(np.outer(vs[i:i + 500], xs)) @ ws for i in range(0, len(vs), 500)])
    return interpolate.CubicSpline(vs, 2 * c * vals)


def ratio(p, n, table):
    """normalized diagonal section / normalized Ball section, minus 1"""
    vmax = table.x[-1]
    T = vmax * math.sqrt(n)
    ts = np.linspace(0, T, 400001)
    vals = table(ts / math.sqrt(n)) ** n
    I = integrate.simpson(vals, x=ts)
    diag = 2 * special.gamma(1 + 1 / p) / math.pi * I
    return diag / 2 ** (0.5 - 1 / p) - 1


def crossing(n, lo, hi):
    tabs = {}

    def f(p):
        if p not in tabs:
            tabs[p] = phi_table(p, 60.0, 0.01)
        return ratio(p, n, tabs[p])
    flo, fhi = f(lo), f(hi)
    assert flo > 0 > fhi, (n, lo, hi, flo, fhi)
    for _ in range(18):
        m = (lo + hi) / 2
        if f(m) > 0:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


if __name__ == "__main__":
    prev = 4.0
    for n in (3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100):
        pc = crossing(n, prev, 26.4)
        print(f"n={n:4d}  p'(n) ~ {pc:.4f}   n (p_0 - p'(n)) ~ {n * (26.265 - pc):.2f}", flush=True)
        prev = max(2.6, pc - 0.5)
