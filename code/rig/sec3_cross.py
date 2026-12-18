"""Sections of B_p^3: the crossing of the diagonal section and Ball's section.

D(p) = vol_2(B_p^3 ∩ d^perp) - vol_2(B_p^3 ∩ e12^perp) = sqrt 3 Area_p(1, 1) - sqrt 2 Area_p(1, 0) (sec3.py).
On an interval P = [p_lo, p_hi] with midpoint p_m and h = (p_hi - p_lo)/2, Taylor's formula gives
    |D(p) - D(p_m)| <= h |D'(p_m)| + (h^2/2) sup_P |D''|    (p in P),
with point values at p_m and the supremum from an enclosure with p in P. We certify
  * D > 0 on [5/2, J_lo] and D < 0 on [J_hi, 26.3] by chains of such intervals (bisection where needed);
  * D' < 0 on J = [J_lo, J_hi] (D'(p) in D'(p_m) +- h sup_P |D''|), so D has exactly one zero p_0(3) in J;
  * D(p_flat) > 0 > D(p_sharp) for a bracket [p_flat, p_sharp] of p_0(3) inside J.
Also: p_0 < 26.3 for the threshold p_0 of Brazitikos and Eskenazis, the only zero in (2, oo) of
g(p) = 2^{1 - 2/p} - (6/pi) Gamma(1 + 1/p)^3/Gamma(1 + 3/p) (g(4) < 0 < g(26.3) below), and for p >= 26.3 the
diagonal section is smaller than Ball's: by Meyer-Pajor the normalized volume vol_2(B_p^3 ∩ d^perp)/vol_2(B_p^2) is
at most its value 3 sqrt 3/4 at p = infinity (the regular hexagon), while that of e12 is 2^{1/2 - 1/p}.

Usage: sec3_cross.py [log]  — writes one JSON line.
"""
import json
import sys
import time
from fractions import Fraction

from flint import arb

import sec3
from sec3 import area_data, code_hash, require

S2, S3 = arb(2).sqrt(), arb(3).sqrt()
P_LO, P_HI = Fraction(5, 2), Fraction(263, 10)


def A(v):
    v = Fraction(v)
    return arb(v.numerator) / v.denominator


def Dvals(p, kinds):
    d = area_data(1, 1, p, kinds)
    e = area_data(1, 0, p, kinds)
    return {k: S3 * d[k] - S2 * e[k] for k in kinds}


def D_interval(lo, hi):
    """enclosure of D on [lo, hi] by Taylor in p"""
    pm, h = A((lo + hi) / 2), A((hi - lo) / 2)
    m = Dvals(pm, ("phi", "dp"))
    P = arb(pm, h)
    q = Dvals(P, ("dpp",))
    rad = h * abs(m["dp"]) + h * h / 2 * abs(q["dpp"])
    return m["phi"] + arb(0, rad.upper())


def Dp_interval(lo, hi):
    pm, h = A((lo + hi) / 2), A((hi - lo) / 2)
    m = Dvals(pm, ("dp",))
    q = Dvals(arb(pm, h), ("dpp",))
    return m["dp"] + arb(0, (h * abs(q["dpp"])).upper())


def chain(lo, hi, sign, minw=Fraction(1, 2 ** 30)):
    """cover [lo, hi] by intervals on which sign * D > 0; returns list of (lo, hi, min sign*D)"""
    out, stack = [], [(lo, hi)]
    while stack:
        a, b = stack.pop()
        v = D_interval(a, b) * sign
        if v > 0:
            out.append((a, b, float(v.lower())))
            continue
        if b - a < minw:
            raise RuntimeError(f"chain fails at [{a}, {b}]: {v}")
        m = (a + b) / 2
        stack += [(m, b), (a, m)]
    return sorted(out)


def main():
    t0 = time.time()
    head = sec3.header()
    print(head, flush=True)
    # the zero, by bisection on point values
    lo, hi = Fraction(499, 100), Fraction(5)
    require(Dvals(A(lo), ("phi",))["phi"] > 0 and Dvals(A(hi), ("phi",))["phi"] < 0)
    while hi - lo > Fraction(1, 10 ** 10):
        m = (lo + hi) / 2
        v = Dvals(A(m), ("phi",))["phi"]
        if v > 0:
            lo = m
        elif v < 0:
            hi = m
        else:
            raise RuntimeError("D(m) not separated from 0")
    p_flat = Fraction(int(lo * 10 ** 10), 10 ** 10)
    p_sharp = p_flat + Fraction(1, 10 ** 10)
    Df, Ds = Dvals(A(p_flat), ("phi",))["phi"], Dvals(A(p_sharp), ("phi",))["phi"]
    require(Df > 0 > Ds)
    # J: an interval of width 1/1000 around the zero, with D' < 0 on it
    J_lo = Fraction(int(p_flat * 1000), 1000)
    J_hi = J_lo + Fraction(1, 1000)
    pieces, stack = [], [(J_lo, J_hi)]
    while stack:
        a, b = stack.pop()
        v = Dp_interval(a, b)
        if v < 0:
            pieces.append((str(a), str(b), float(v.upper())))
            continue
        require(b - a > Fraction(1, 10 ** 8), (a, b, v))
        m = (a + b) / 2
        stack += [(m, b), (a, m)]
    pos = chain(P_LO, J_lo, 1)
    neg = chain(J_hi, P_HI, -1)
    # Brazitikos-Eskenazis: g(p) = 2^{1 - 2/p} - (6/pi) Gamma(1 + 1/p)^3 / Gamma(1 + 3/p) is < 0 at 4 and > 0 at 26.3,
    # so its only zero p_0 in (2, oo) lies in (4, 26.3)
    def gBE(p):
        return (2 * arb(2) ** (-2 / p)) - 6 / arb.pi() * (1 + 1 / p).gamma() ** 3 / (1 + 3 / p).gamma()
    g4 = gBE(arb(4))
    p = A(P_HI)
    g = gBE(p)
    # p >= 26.3: 2^{1/2 - 1/p} >= 2^{1/2 - 1/26.3} > 3 sqrt 3 / 4
    mp = arb(2) ** (arb(1) / 2 - 1 / p) - 3 * S3 / 4
    rec = {"code": code_hash(), "p_flat": str(p_flat), "p_sharp": str(p_sharp), "D_flat": float(Df.lower()), "D_sharp": float(Ds.upper()),
           "J": [str(J_lo), str(J_hi)], "Dp_pieces": len(pieces), "Dp_max": max(x[2] for x in pieces),
           "pos": [[str(a), str(b), m] for a, b, m in pos], "neg": [[str(a), str(b), m] for a, b, m in neg],
           "pos_min": min(x[2] for x in pos), "neg_min": min(x[2] for x in neg),
           "BE_g": float(g.lower()), "BE_g4": float(g4.upper()), "BE_ok": bool(g > 0 and g4 < 0), "MP_margin": float(mp.lower()), "MP_ok": bool(mp > 0),
           "time": round(time.time() - t0, 1)}
    rec["ok"] = rec["BE_ok"] and rec["MP_ok"]
    rec["provenance"] = head
    line = json.dumps(rec)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            f.write(line + "\n")
    print(f"p_0(3) in [{p_flat}, {p_sharp}] = [{float(p_flat):.10f}, {float(p_sharp):.10f}]; D' < 0 on J = "
          f"[{J_lo}, {J_hi}] ({len(pieces)} pieces, max {rec['Dp_max']:.3g}); chains: {len(pos)} positive "
          f"(min {rec['pos_min']:.3g}), {len(neg)} negative (min {rec['neg_min']:.3g}); B-E g(26.3) = "
          f"{rec['BE_g']:.3g}, g(4) = {rec['BE_g4']:.3g}; Meyer-Pajor margin {rec['MP_margin']:.3g}; {rec['time']} s")


if __name__ == "__main__":
    main()
