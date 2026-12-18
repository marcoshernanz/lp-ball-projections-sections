"""Exploration (floating point): the first-order formula at r = 2 for projections and sections of B_r^n.

For a unit vector a, both normalized volumes
    P(a, r) = vol(Proj_{a^perp} B_r^n) / vol(B_r^{n-1}) = Gamma(1/r) E|sum a_j X_j|,  X = eps U^{r-1},
    S(a, r) = vol(B_r^n cap a^perp) / vol(B_r^{n-1})   = f_{<a,xi>}(0) / f_{xi_1}(0),  xi = eps U,
where U > 0 has density e^{-u^r} / Gamma(1 + 1/r), should equal 1 + (r - 2) H(a) / 4 + O((r - 2)^2), with
H(a) = -sum (1 - a_j^2) log(1 - a_j^2). We compute 4 dP/dr and 4 dS/dr at r = 2 by central differences and
compare them with H(a). Both volumes are computed from characteristic functions:
    E|V| = (2/pi) int_0^inf (1 - phi_V(t)) / t^2 dt,    f_V(0) = (1/pi) int_0^inf phi_V(t) dt.
Usage: explore_first.py [output file]
"""
import math
import sys

import numpy as np


def gauss_nodes(L, npan, order=30, m=2):
    """Composite Gauss-Legendre nodes on [0, L^(1/m)] mapped by x = y^m, which clusters the nodes at 0."""
    xg, wg = np.polynomial.legendre.leggauss(order)
    e = np.linspace(0, L ** (1 / m), npan + 1)
    a, b = e[:-1, None], e[1:, None]
    y = (0.5 * (b - a) * xg + 0.5 * (a + b)).ravel()
    w = (0.5 * (b - a) * wg).ravel()
    return y ** m, w * m * y ** (m - 1)


def char_fn(r, power):
    """t -> E cos(t U^power), U with density e^{-u^r} / Gamma(1 + 1/r)."""
    u, w = gauss_nodes(60.0 ** (1 / r), 300)
    wd = w * np.exp(-u ** r) / math.gamma(1 + 1 / r)
    x = u ** power

    def phi(t):
        # in blocks of 1000 values of t, to keep the matrix of cosines small
        return np.concatenate([np.cos(np.outer(t[i:i + 1000], x)) @ wd for i in range(0, len(t), 1000)])
    return phi


def line_nodes(T, nt, order=30):
    xg, wg = np.polynomial.legendre.leggauss(order)
    e = np.linspace(0, T, nt + 1)
    a, b = e[:-1, None], e[1:, None]
    return (0.5 * (b - a) * xg + 0.5 * (a + b)).ravel(), (0.5 * (b - a) * wg).ravel()


def product(phi, a, t):
    prod = np.ones_like(t)
    for aj in a:
        if aj != 0:
            prod *= phi(aj * t)
    return prod


def proj(a, r, T=200.0):
    """Gamma(1/r) E|sum a_j X_j|; the tail beyond T contributes 1/T - O(T^-3)."""
    phi = char_fn(r, r - 1)
    t, w = line_nodes(T, 800)
    t, w = t[t > 1e-9], w[t > 1e-9]
    val = ((1 - product(phi, a, t)) / t ** 2) @ w + 1 / T
    return math.gamma(1 / r) * 2 / math.pi * val


def sect(a, r, T=200.0):
    """f_{<a,xi>}(0) / f_{xi_1}(0), with f_{xi_1}(0) = 1 / (2 Gamma(1 + 1/r))."""
    phi = char_fn(r, 1)
    t, w = line_nodes(T, 2000)
    return (product(phi, a, t) @ w) / math.pi * 2 * math.gamma(1 + 1 / r)


def H(a):
    return -sum((1 - x * x) * math.log(1 - x * x) for x in a if x * x < 1)


if __name__ == "__main__":
    vectors = [
        ("e1", [1.0, 0.0, 0.0]),
        ("(e1+e2)/sqrt2", [2 ** -0.5, 2 ** -0.5, 0.0]),
        ("(0.8, 0.6, 0)", [0.8, 0.6, 0.0]),
        ("(0.7, 0.5, 0.51)", [0.7, 0.5, math.sqrt(1 - 0.49 - 0.25)]),
        ("d_3", [3 ** -0.5] * 3),
        ("d_5", [5 ** -0.5] * 5),
    ]
    lines = ["vector               H(a)      4dP/dr(h=.02) 4dP/dr(h=.01) 4dS/dr(h=.02) 4dS/dr(h=.01)  P(a,2)    S(a,2)"]
    for name, a in vectors:
        row = [f"{name:<20s} {H(a):.6f}"]
        for f in (proj, sect):
            for h in (0.02, 0.01):
                row.append(f"{4 * (f(a, 2 + h) - f(a, 2 - h)) / (2 * h):13.6f}")
        row.append(f"{proj(a, 2.0):.7f} {sect(a, 2.0):.7f}")
        lines.append(" ".join(row))
        print(lines[-1], flush=True)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            f.write("\n".join(lines) + "\n")
