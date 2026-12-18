"""Independent check of the tables of rig/phis.c.

Runs rig/phistest on an interval of exponents [plo, phi] and compares, at a few points v and derivative orders k,
the Taylor model sum_{m <= 4} T_m (p - p_m)^m of phi^{(k)}(v; p) with the value of phi^{(k)}(v; p) computed directly
by mpmath quadrature,
    phi^{(k)}(v; p) = int_0^oo x^k cos(v x + k pi / 2) e^{-x^p} dx / Gamma(1 + 1/p),
at seven exponents p in [plo, phi]. The difference must be at most C5[k] |p - p_m|^5 plus the radii (it is reported
relative to that bound) and, at p = p_m, at most the radius of T_0.

usage: validate_phis.py plo phi U
"""
import subprocess
import sys
from fractions import Fraction

import mpmath as mp

mp.mp.dps = 40
plo, phi, U = sys.argv[1], sys.argv[2], sys.argv[3]
out = subprocess.run(["./rig/phistest", plo, phi, U], capture_output=True, text=True, check=True).stdout
lines = out.splitlines()
print(lines[0])
C5 = [float(x) for x in lines[2].split("=")[1].split()]
pm = (Fraction(plo) + Fraction(phi)) / 2
h = (Fraction(phi) - Fraction(plo)) / 2


def phik(v, k, p):
    p = mp.mpf(p)
    R = (mp.mpf(80)) ** (1 / p) + 1
    n = max(40, int(v * R))
    pts = [R * i / n for i in range(n + 1)]
    f = lambda x: x ** k * mp.cos(v * x + k * mp.pi / 2) * mp.exp(-x ** p)
    return mp.quad(f, pts) / mp.gamma(1 + 1 / p)


worst = 0.0
for line in lines[3:]:
    f = line.split()
    v, k = mp.mpf(f[0]), int(f[1])
    T = [mp.mpf(f[2 + 2 * m]) for m in range(5)]
    rad = [float(f[3 + 2 * m]) for m in range(5)]
    for j in range(-3, 4):
        eps = h * j / 3
        e = mp.mpf(eps.numerator) / eps.denominator
        p = mp.mpf(pm.numerator) / pm.denominator + e
        model = sum(T[m] * e ** m for m in range(5))
        direct = phik(v, k, p)
        allowed = C5[k] * abs(float(eps)) ** 5 + sum(rad[m] * abs(float(eps)) ** m for m in range(5)) + 1e-25
        r = float(abs(model - direct)) / allowed
        if r > 0.1:
            print(f"  v={float(v)} k={k} eps={float(eps):+.4f} diff={float(abs(model - direct)):.3e} allowed={allowed:.3e}")
        worst = max(worst, r)
        if r > 1:
            print("FAIL", float(v), k, float(eps), float(model), float(direct), allowed)
    print(f"v={float(v):8.4f} k={k} ok")
print(f"worst |model - direct| / allowed = {worst:.3g}")
assert worst <= 1
