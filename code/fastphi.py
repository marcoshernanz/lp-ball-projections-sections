"""Fast vectorised floating-point evaluation of phi_p(t) = E cos(tX) for exploration.

X has density c_p |x|^{p-2} exp(-|x|^p). Substituting x = y^m regularises the factor x^{p-2}
at the origin; the integral over y in [0, L] is done with composite Gauss-Legendre.
"""
import math
import numpy as np
from scipy import special


def _nodes(L, npan, order=20):
    xg, wg = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0, L, npan + 1)
    a, b = edges[:-1, None], edges[1:, None]
    y = (0.5 * (b - a) * xg[None, :] + 0.5 * (a + b)).ravel()
    w = (0.5 * (b - a) * wg[None, :]).ravel()
    return y, w


class Phi:
    def __init__(self, p, m=3, npan=400, order=20, xmax=None):
        self.p = p
        if xmax is None:
            xmax = (45.0) ** (1.0 / p)  # exp(-x^p) < 1e-19 beyond
        L = xmax ** (1.0 / m)
        y, w = _nodes(L, npan, order)
        x = y ** m
        dens = p / math.gamma(1 - 1 / p) * x ** (p - 2) * np.exp(-x ** p) * m * y ** (m - 1)
        self.x = x
        self.wd = w * dens  # weights including density, integral over (0, inf) of density = 1/2 ... times 2? see below
        # density on R is c_p|x|^{p-2}e^{-|x|^p} with c_p = p/(2 Gamma(1-1/p)); E cos(tX) = 2 int_0^inf cos(tx) c_p ... = (p/Gamma(1-1/p)) int_0^inf
        self.mass = self.wd.sum()

    def __call__(self, t, chunk=2000):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.empty_like(t)
        for i in range(0, t.size, chunk):
            tt = t[i:i + chunk]
            out[i:i + chunk] = np.cos(np.outer(tt, self.x)) @ self.wd
        return out

    def deriv(self, t, k):
        """k-th derivative in t."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        ph = [np.cos, lambda z: -np.sin(z), lambda z: -np.cos(z), np.sin][k % 4]
        return ph(np.outer(t, self.x)) @ (self.wd * self.x ** k)


def moment(p, r):
    return math.exp(special.gammaln(1 - 1 / p + r / p) - special.gammaln(1 - 1 / p))


def targets(p):
    q = p / (p - 1)
    c2 = 2 ** (0.5 - 1 / q) / math.gamma(1 / q)
    g = math.sqrt(2 / math.pi) * math.sqrt(moment(p, 2))
    return c2, g


class Grid:
    """phi tabulated on a uniform grid [0, T] (step h) for trapezoid/Simpson integrals."""

    def __init__(self, p, T=200.0, h=0.002, **kw):
        self.p = p
        self.T = T
        self.h = h
        self.t = np.arange(0, T + h / 2, h)
        self.ph = Phi(p, **kw)
        self.v = self.ph(self.t)

    def interp(self, u):
        return np.interp(u, self.t, self.v, right=0.0)


def simpson(y, h):
    n = y.size
    if n % 2 == 0:
        # drop last point with trapezoid
        return simpson(y[:-1], h) + 0.5 * h * (y[-2] + y[-1])
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def F(grid, s):
    """F_p(s) = (2/(pi sqrt s)) int_0^inf (1-|phi(u)|^s)/u^2 du (tail beyond T approximated by 1/T)."""
    u = grid.t
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (1 - np.abs(grid.v) ** s) / u ** 2
    y[0] = 0.5 * s * moment(grid.p, 2)
    return 2 / (math.pi * math.sqrt(s)) * (simpson(y, grid.h) + 1 / grid.T)


def H(grid, a, b):
    """H_p(a,b) = (2/pi) int_0^inf (1 - |phi(at)| |phi(bt)|^{(1-a^2)/b^2})/t^2 dt."""
    e = (1 - a * a) / (b * b)
    Tm = grid.T / a
    h = grid.h / a
    t = np.arange(0, Tm + h / 2, h)
    pa = np.abs(grid.v[: t.size])  # phi(a t) on the same grid index
    pb = np.abs(grid.interp(b * t)) ** e
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (1 - pa * pb) / t ** 2
    y[0] = 0.5 * moment(grid.p, 2) * (a * a + e * b * b)
    return 2 / math.pi * (simpson(y, h) + 1 / Tm)


def E2(p, a, b):
    """E|aX1+bX2| = ||(a,b)||_p / Gamma(1/q) (explicit)."""
    q = p / (p - 1)
    return (abs(a) ** p + abs(b) ** p) ** (1 / p) / math.gamma(1 / q)
