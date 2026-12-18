"""Independent check of the Taylor models of rig/s4.c (s4 test): I(x; p) and grad I(x; p) by direct double-precision
quadrature, at several exponents p in P, compared with sum a_m eps^m (allowed error: the radii, rho |eps|^5, and 1e-11
for the double-precision quadrature).

    I(x) = int_0^oo phi(s) phi(bs) phi(cs) phi(es) ds,   phi^{(k)}(v) = (1/Gamma(1+1/p)) int_0^oo x^k cos(vx + k pi/2) e^{-x^p} dx

usage: validate_s4.py p_lo p_hi b c e   (rationals)"""
import json
import math
import subprocess
import sys
from fractions import Fraction

import numpy as np
from scipy import special
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig"))
import provenance  # noqa: E402

GX, GW = np.polynomial.legendre.leggauss(16)


def phi_k(p, k, v):
    """phi^{(k)}(v) for an array v, composite Gauss-Legendre on [0, X], X = 45^{1/p}"""
    X = 45 ** (1 / p)
    edges = np.linspace(0, X, 4001)
    xs = ((edges[1:] - edges[:-1])[:, None] * (GX[None, :] + 1) / 2 + edges[:-1, None]).ravel()
    ws = ((edges[1:] - edges[:-1])[:, None] / 2 * GW[None, :]).ravel() * np.exp(-xs ** p) * xs ** k
    ws /= special.gamma(1 + 1 / p)
    out = np.empty(len(v))
    for i in range(0, len(v), 256):
        out[i:i + 256] = np.cos(np.outer(v[i:i + 256], xs) + k * math.pi / 2) @ ws
    return out


def direct(p, x, smax):
    edges = np.arange(0, smax + 0.25, 0.25)
    ss = ((edges[1:] - edges[:-1])[:, None] * (GX[None, :] + 1) / 2 + edges[:-1, None]).ravel()
    ws = ((edges[1:] - edges[:-1])[:, None] / 2 * GW[None, :]).ravel()
    f0 = phi_k(p, 0, ss)
    F = [[phi_k(p, k, xi * ss) for k in (0, 1)] for xi in x]
    I = (f0 * F[0][0] * F[1][0] * F[2][0]) @ ws
    g = []
    for i in range(3):
        prod = f0 * ss
        for j in range(3):
            prod = prod * F[j][1 if j == i else 0]
        g.append(prod @ ws)
    return [I] + g


def main():
    print(provenance.header(drivers=[os.path.abspath(__file__)], programs=["s4"]), flush=True)
    plo, phi = Fraction(sys.argv[1]), Fraction(sys.argv[2])
    x = [Fraction(a) for a in sys.argv[3:6]]
    out = subprocess.run(["./rig/s4", "test", sys.argv[1], sys.argv[2]] + sys.argv[3:6], capture_output=True,
                         text=True)
    out = provenance.check(out, "s4 test").stdout
    rec = json.loads(out)
    pm = (plo + phi) / 2
    h = (phi - plo) / 2
    worst = 0
    for t in (-1, -0.6, -0.2, 0, 0.3, 0.7, 1):
        p = float(pm + h * Fraction(t))
        eps = p - float(pm)
        vals = direct(p, [float(a) for a in x], 400 if p < 6 else 900)
        for name, v in zip(("I", "gb", "gc", "ge"), vals):
            coef = [(float(s), r) for s, r in rec[name][:5]]
            rho = rec[name][5]
            model = sum(c * eps ** m for m, (c, r) in enumerate(coef))
            allowed = sum(r * abs(eps) ** m for m, (c, r) in enumerate(coef)) + rho * abs(eps) ** 5 + 1e-11
            ratio = abs(model - v) / allowed
            worst = max(worst, ratio)
            if ratio > 0.2:
                print(f"p={p:.6f} {name}: model {model:.12f} direct {v:.12f} diff {model - v:.2e} allowed {allowed:.2e}")
    print(f"S = {rec['S']}, worst |model - direct| / allowed = {worst:.3f}")
    assert worst <= 1


if __name__ == "__main__":
    main()
