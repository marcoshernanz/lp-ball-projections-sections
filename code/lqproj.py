"""Floating-point tools for hyperplane projections of l_q^n balls, 1 < q < 2.

Barthe-Naor: vol(Proj_{a^perp} B_q^n) / vol(B_q^{n-1}) = Gamma(1/q) * E|sum_j a_j X_j|,
where X_j are i.i.d. with density proportional to |x|^{p-2} exp(-|x|^p), p = q/(q-1).

Throughout, p denotes the conjugate exponent of q (p in (2, inf) for q in (1, 2)).
The density is
    f_p(x) = c_p |x|^{p-2} exp(-|x|^p),   c_p = p / (2 Gamma(1 - 1/p)),
|X|^p ~ Gamma(1 - 1/p), and E|X|^r = Gamma(1 - 1/p + r/p) / Gamma(1 - 1/p).
The characteristic function is
    phi_p(t) = (p / Gamma(1 - 1/p)) int_0^inf cos(t x) x^{p-2} exp(-x^p) dx.
"""
import math
import numpy as np
from scipy import integrate, special


def conj(q):
    return q / (q - 1.0)


def moment(p, r):
    """E|X|^r."""
    return math.exp(special.gammaln(1 - 1 / p + r / p) - special.gammaln(1 - 1 / p))


def phi(p, t):
    """Characteristic function E cos(tX), floating point."""
    t = abs(float(t))
    c = p / math.gamma(1 - 1 / p)
    f = lambda x: x ** (p - 2) * math.exp(-x ** p)
    if t < 1e-12:
        return 1.0
    if t < 30:
        # finite interval suffices: exp(-x^p) negligible beyond x = 6
        val, _ = integrate.quad(lambda x: math.cos(t * x) * f(x), 0, 7, limit=400, epsabs=1e-14, epsrel=1e-13)
    else:
        val, _ = integrate.quad(f, 0, 7, weight="cos", wvar=t, limit=800, epsabs=1e-14)
    return c * val


def phi_series(p, t, kmax=200):
    """Power series of phi (entire for p > 1); fine for moderate t."""
    s = 0.0
    lg0 = special.gammaln(1 - 1 / p)
    for k in range(kmax):
        lt = 2 * k * math.log(abs(t)) if t != 0 else (0.0 if k == 0 else -np.inf)
        term = math.exp(lt + special.gammaln((2 * k + p - 1) / p) - lg0 - special.gammaln(2 * k + 1))
        s += (-1) ** k * term
        if k > 5 and term < 1e-18:
            break
    return s


class PhiTable:
    """Tabulated phi_p on [0, T] with a cubic interpolant, plus a power-law tail model."""

    def __init__(self, p, T=200.0, h=0.005):
        self.p = p
        self.T = T
        self.ts = np.arange(0, T + h, h)
        self.vals = np.array([phi(p, t) for t in self.ts])
        from scipy.interpolate import CubicSpline
        self.spline = CubicSpline(self.ts, self.vals)

    def __call__(self, t):
        t = np.abs(np.asarray(t, dtype=float))
        out = np.where(t <= self.T, self.spline(np.minimum(t, self.T)), 0.0)
        return out


def gauss_value(p):
    """lim_n E|(X_1+...+X_n)/sqrt n| = sqrt(2/pi) ||X||_2."""
    return math.sqrt(2 / math.pi) * math.sqrt(moment(p, 2))


def E_abs_sum(p, a, table=None, T=None):
    """E|sum a_j X_j| via the Fourier formula E|S| = (2/pi) int_0^inf (1 - prod phi(a_j t)) / t^2 dt."""
    a = np.asarray(a, dtype=float)
    a = a[np.abs(a) > 0]
    if table is None:
        table = PhiTable(p)
    amin = np.min(np.abs(a))
    Tmax = table.T / np.max(np.abs(a))
    def integrand(t):
        if t == 0:
            return 0.5 * moment(p, 2) * np.sum(a ** 2)
        prod = np.prod(table(a * t))
        return (1 - prod) / t ** 2
    # split integration
    pts = np.linspace(0, Tmax, 2000)
    val = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        v, _ = integrate.quad(integrand, lo, hi, limit=50, epsabs=1e-13)
        val += v
    # tail beyond Tmax: (1 - prod)/t^2 with prod tiny -> approx 1/Tmax
    val += 1.0 / Tmax
    return 2 / math.pi * val


def haagerup_F(p, s, table=None):
    """F_p(s) = (2/(pi sqrt s)) int_0^inf (1 - |phi(u)|^s)/u^2 du; F(2) = E|X1+X2|/sqrt2."""
    if table is None:
        table = PhiTable(p)
    def integrand(u):
        if u == 0:
            return 0.5 * s * moment(p, 2)
        return (1 - abs(float(table(u))) ** s) / u ** 2
    pts = np.concatenate([np.linspace(0, 10, 400), np.linspace(10, table.T, 800)[1:]])
    val = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        v, _ = integrate.quad(integrand, lo, hi, limit=50, epsabs=1e-13)
        val += v
    val += 1.0 / table.T
    return 2 / (math.pi * math.sqrt(s)) * val
