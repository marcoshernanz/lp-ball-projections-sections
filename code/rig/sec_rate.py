"""Sections of B_p^n for large n: the constant of the rate at which the diagonal and Ball's sections cross near p_0.

With alpha = 1/p, Z~ of variance one and density proportional to e^{-|z|^p} (paper, eq:Nsfourier), the normalized
diagonal section tends to g~(alpha) = 1/(sqrt(2 pi) f_Z~(0)) = 2 Gamma(1 + alpha) sqrt(Gamma(alpha)/(2 pi Gamma(3 alpha)))
with first-order correction g~ gamma_4/(8 n), gamma_4 = E Z~^4 - 3 = Gamma(5 alpha) Gamma(alpha)/Gamma(3 alpha)^2 - 3,
and Ball's normalized section is 2^{1/2 - alpha}. With Delta(p) = g~(1/p) - 2^{1/2 - 1/p}, whose only zero in
(2, oo) is p_0 (Oleszkiewicz; Brazitikos-Eskenazis, equation (4)), the crossing of the two sections in dimension n
is at p_0 - L_s/n + o(1/n) with
    L_s = g~(p_0) |gamma_4(p_0)| / (8 |Delta'(p_0)|),
    Delta'(p) = -(1/p^2) [g~ (Psi(1 + alpha) + (Psi(alpha) - 3 Psi(3 alpha))/2) + log 2 * 2^{1/2 - alpha}].
We enclose p_0 by bisection (Delta(lo) > 0 > Delta(hi)) and evaluate gamma_4, Delta' and L_s on the enclosure.
Usage: sec_rate.py [log]  — writes one JSON line.
"""
import json
import math
import sys
from fractions import Fraction

from flint import arb, ctx

import provenance

ctx.prec = 128
LOG2 = arb(2).log()


def A(v):
    v = Fraction(v)
    return arb(v.numerator) / v.denominator


def gt(al):
    return 2 * (1 + al).gamma() * (al.gamma() / (2 * arb.pi() * (3 * al).gamma())).sqrt()


def delta(p):
    al = 1 / p
    return gt(al) - arb(2) ** (arb(1) / 2 - al)


def gamma4(p):
    al = 1 / p
    return (5 * al).gamma() * al.gamma() / (3 * al).gamma() ** 2 - 3


def delta_p(p):
    al = 1 / p
    dlog = (1 + al).digamma() + (al.digamma() - 3 * (3 * al).digamma()) / 2
    return -(gt(al) * dlog + LOG2 * arb(2) ** (arb(1) / 2 - al)) / (p * p)


def main():
    head = provenance.header()
    print(head, flush=True)
    lo, hi = Fraction(26), Fraction(27)
    if not (delta(A(lo)) > 0 > delta(A(hi))):
        raise RuntimeError("no sign change")
    while hi - lo > Fraction(1, 10 ** 15):
        m = (lo + hi) / 2
        v = delta(A(m))
        if v > 0:
            lo = m
        elif v < 0:
            hi = m
        else:
            raise RuntimeError("Delta(m) not separated from 0")
    P = arb(A((lo + hi) / 2), A((hi - lo) / 2))
    g4, dp, g = gamma4(P), delta_p(P), gt(1 / P)
    if not (g4 < 0 and dp < 0):
        raise RuntimeError("signs")
    L = g * abs(g4) / (8 * abs(dp))
    lo_d = lambda x: math.nextafter(float(x.lower()), -math.inf)       # the ends of the balls, rounded outward
    hi_d = lambda x: math.nextafter(float(x.upper()), math.inf)
    rec = {"p0_lo": str(lo), "p0_hi": str(hi), "p0": float(P.mid()), "gamma4": [lo_d(g4), hi_d(g4)],
           "Delta_p": [lo_d(dp), hi_d(dp)], "g": float(g.mid()),
           "L_lo": lo_d(L), "L_hi": hi_d(L), "provenance": head}
    line = json.dumps(rec)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            f.write(line + "\n")
    print(f"p_0 in [{float(lo):.15f}, {float(hi):.15f}], gamma_4(p_0) = {g4}, Delta'(p_0) = {dp}, L_s = {L}")


if __name__ == "__main__":
    main()
