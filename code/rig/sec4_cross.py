"""Sections of B_p^4: the crossing of the diagonal section and Ball's section.

E(p) = J(d) - J(e12) = 2 I(d) - sqrt2 I(e12) has the sign of vol_3(B_p^4 ∩ d^perp) - vol_3(B_p^4 ∩ e12^perp) (rig/s4.c,
Taylor models in p). With s4 cross (E and a bound for E' on 16 pieces of an interval, E at given points) we certify
  * E > 0 on [5/2, J_lo] and E < 0 on [J_hi, 26.3], by chains of intervals (bisection where needed);
  * E' < 0 on J = [J_lo, J_hi], so E has exactly one zero p'(4) in J (the bound for E' includes that for the
    derivative of the parts of the integrals beyond S, "dtail");
  * E(p_flat) > 0 > E(p_sharp) for a bracket [p_flat, p_sharp] of width 1e-10 inside J.
For p >= 26.3, the threshold p_0 of Brazitikos and Eskenazis (the zero of g(p) = 2^{1 - 2/p} - (6/pi) Gamma(1 + 1/p)^3
/ Gamma(1 + 3/p)) is below 26.3 (sec3_cross.py), and the diagonal section is smaller than Ball's: by Meyer-Pajor
vol_3(B_p^4 ∩ d^perp)/vol_3(B_p^3) is at most its limit 4/3 as p -> oo (the section of [-1, 1]^4 by d^perp has volume
8 * 4/3, by Ball's formula with int (sin u/u)^4 du = 2 pi/3), while that of e12 is 2^{1/2 - 1/p}.
The values printed by s4 are balls "[m +/- r]" that contain the true values; they are compared exactly here.

Usage: sec4_cross.py [log]  — writes one JSON line.
"""
import json
import sys
import time
from decimal import Decimal
from fractions import Fraction

from flint import arb

import sec4
from sec4 import code_hash, require

P_LO, P_HI = Fraction(5, 2), Fraction(263, 10)
GLN = 32          # Gauss-Legendre nodes per cell: quadrature errors far below the values used


def ball(s):
    """(lo, hi) as Fractions from an arb string '[m +/- r]', '[+/- r]' or 'm' (exact)"""
    s = s.strip()
    if s.startswith("["):
        body = s[1:-1]
        m, r = body.split("+/-") if "+/-" in body else (body, "0")
        m = Fraction(Decimal(m.strip())) if m.strip() else Fraction(0)
        r = Fraction(Decimal(r.strip()))
        return m - r, m + r
    v = Fraction(Decimal(s))
    return v, v


def cross(lo, hi, points=()):
    r = sec4.run("cross", lo, hi, 0, GLN, *points)
    require(r["status"] == 0, f"s4 cross {lo} {hi}: exit status {r['status']}")
    require(len(r["pieces"]) == 16, f"s4 cross {lo} {hi}: {len(r['pieces'])} pieces, not 16")
    return r


def chain(lo, hi, sign, minw=Fraction(1, 2 ** 24)):
    """cover [lo, hi] by intervals on all 16 pieces of which sign * E > 0; returns (lo, hi, min sign*E)"""
    out, stack = [], [(lo, hi)]
    while stack:
        a, b = stack.pop()
        r = cross(a, b)
        vals = [ball(v)[0] if sign > 0 else -ball(v)[1] for v, _ in r["pieces"]]
        if min(vals) > 0:
            out.append((a, b, float(min(vals))))
            continue
        require(b - a > minw, f"chain fails at [{a}, {b}]")
        m = (a + b) / 2
        stack += [(m, b), (a, m)]
    return sorted(out)


def initial(lo, hi, step):
    out, p = [], lo
    while p < hi:
        q = min(p + step(p), hi)
        out.append((p, q))
        p = q
    return out


def main():
    t0 = time.time()
    sec4.build()
    head = sec4.header()
    print(head, flush=True)
    # J: width 1/1000 around the zero, located from the Taylor model on [7.65, 7.66]
    r = cross(Fraction(765, 100), Fraction(766, 100))
    a = [float(Decimal(m)) for m, _ in r["E"][:5]]
    eps = 0.0
    for _ in range(50):
        f = sum(c * eps ** k for k, c in enumerate(a))
        df = sum(k * c * eps ** (k - 1) for k, c in enumerate(a) if k)
        eps -= f / df
    p0 = Fraction(7655, 1000) + Fraction(eps).limit_denominator(10 ** 15)
    J_lo = Fraction(int(p0 * 1000), 1000)
    J_hi = J_lo + Fraction(1, 1000)
    p_flat = Fraction(int(p0 * 10 ** 10), 10 ** 10)
    p_sharp = p_flat + Fraction(1, 10 ** 10)
    rj = cross(J_lo, J_hi, (p_flat, p_sharp))
    dmax = max(ball(dv)[1] for _, dv in rj["pieces"])
    require(dmax < 0, f"E' on J: {dmax}")
    (q1, v1), (q2, v2) = rj["points"]
    require(Fraction(q1) == p_flat and Fraction(q2) == p_sharp, (q1, q2))     # the values are those of the two points
    E_flat, E_sharp = ball(v1), ball(v2)
    require(E_flat[0] > 0 > E_sharp[1], (v1, v2))
    pos = []
    for a_, b_ in initial(P_LO, J_lo, lambda p: Fraction(1, 4) if p < 4 else Fraction(1, 2)):
        pos += chain(a_, b_, 1)
    neg = []
    for a_, b_ in initial(J_hi, P_HI, lambda p: Fraction(1, 2) if p < 10 else Fraction(2)):
        neg += chain(a_, b_, -1)
    require(pos[0][0] == P_LO and pos[-1][1] == J_lo and all(x[1] == y[0] for x, y in zip(pos, pos[1:])))
    require(neg[0][0] == J_hi and neg[-1][1] == P_HI and all(x[1] == y[0] for x, y in zip(neg, neg[1:])))
    # p >= 26.3: 2^{1/2 - 1/p} >= 2^{1/2 - 1/26.3} > 4/3
    p = arb(263) / 10
    mp = arb(2) ** (arb(1) / 2 - 1 / p) - arb(4) / 3
    rec = {"code": code_hash(), "p_flat": str(p_flat), "p_sharp": str(p_sharp), "E_flat": float(E_flat[0]),
           "E_sharp": float(E_sharp[1]), "J": [str(J_lo), str(J_hi)], "Ep_max": float(dmax), "dtail_J": rj["dtail"],
           "pos": [[str(x), str(y), m] for x, y, m in pos], "neg": [[str(x), str(y), m] for x, y, m in neg],
           "pos_min": min(x[2] for x in pos), "neg_min": min(x[2] for x in neg),
           "MP_margin": float(mp.lower()), "MP_ok": bool(mp > 0), "time": round(time.time() - t0, 1)}
    rec["ok"] = rec["MP_ok"]
    require(rec["ok"], f"Meyer-Pajor margin {rec['MP_margin']}")
    rec["provenance"] = head
    line = json.dumps(rec)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            f.write(line + "\n")
    print(f"p'(4) in [{p_flat}, {p_sharp}] = [{float(p_flat):.10f}, {float(p_sharp):.10f}]; E' <= {dmax:.4g} on J = "
          f"[{J_lo}, {J_hi}] (tail part {rj['dtail']:.2g}); chains: {len(pos)} positive (min {rec['pos_min']:.3g}), {len(neg)} negative "
          f"(min {rec['neg_min']:.3g}); Meyer-Pajor margin {rec['MP_margin']:.3g}; {rec['time']} s")


if __name__ == "__main__":
    main()
