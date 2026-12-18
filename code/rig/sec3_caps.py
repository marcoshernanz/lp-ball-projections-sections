"""Sections of B_p^3: the cap certificate (Busemann's theorem) on boxes of the chart (b, c) = (a_2/a_1, a_3/a_1).

For an exponent interval P = [p_lo, p_hi] with midpoint p_m, a box B with center x_c and half-widths w_b, w_c, and a
reference point x_0 (d: (b, c) = (1, 1), or e12: (1, 0)) with T_p = vol_2(B_p^3 ∩ x_0^perp), we show
    G(x, p) = R_p(x) - S_p(x) > 0   on B x P,   R_p = 1/Area_p,  S_p(x) = sqrt(1 + |x|^2) / T_p,
which says vol_2(B_p^3 ∩ a^perp) < T_p for the unit vectors a of the box. By Busemann, R_p is convex, so
R_p(x) >= R_p(x_c) + grad R_p(x_c).(x - x_c); S_p is convex with Hessian <= I/T_p, so
S_p(x) <= S_p(x_c) + grad S_p(x_c).(x - x_c) + |x - x_c|^2/(2 T_p). Hence, for p in P,
    G(x, p) >= g_0(p) - |g_1^b(p)| w_b - |g_1^c(p)| w_c - (w_b^2 + w_c^2)/(2 T),
with g_0 = R_p(x_c) - S_p(x_c), g_1 = grad(R_p - S_p)(x_c) and T a lower bound for T_p over P; in p, with
h = (p_hi - p_lo)/2, g_0(p) >= g_0(p_m) - h |g_0'(p_m)| - (h^2/2) sup_P |g_0''| and
|g_1(p)| <= |g_1(p_m)| + h sup_P |g_1'| (point values at p_m, suprema from enclosures with p in P).
A box that fails is split in p when the bound without the p-term is positive, and in space otherwise.

run(p_lo, p_hi, dd, de) covers the triangle {1 >= b >= c >= 0} minus U_d = {1 - dd <= c <= b <= 1} and
U_e = [1 - de, 1] x [0, de] (dd = 0 or de = 0: nothing left out).
"""
import time
from fractions import Fraction

from flint import arb

from sec3 import area_data, require

MINW = Fraction(1, 2 ** 12)
MINP = Fraction(1, 2 ** 14)


def A(v):
    v = Fraction(v)
    return arb(v.numerator) / v.denominator


def pball(plo, phi):
    return arb(A((plo + phi) / 2), A((phi - plo) / 2))


_REF = {}


def ref_data(x0, plo, phi):
    """T = vol_2(B_p^3 ∩ x_0^perp) and its p-derivatives: T, T' at p_m; T, T', T'' over P"""
    key = (x0, plo, phi)
    if key not in _REF:
        b, c = x0
        s = (1 + A(b) * A(b) + A(c) * A(c)).sqrt()
        dm = area_data(b, c, A((plo + phi) / 2), ("phi", "dp"))
        dP = area_data(b, c, pball(plo, phi), ("phi", "dp", "dpp"))
        _REF[key] = {"T_m": s * dm["phi"], "Tp_m": s * dm["dp"],
                     "T_P": s * dP["phi"], "Tp_P": s * dP["dp"], "Tpp_P": s * dP["dpp"]}
    return _REF[key]


def box_bound(box, plo, phi):
    """lower bounds of G/R (relative) on box x [plo, phi], with and without the p-terms, for the better reference
    (returned third).
    g_0(p) >= g_0(p_m) - h|g_0'(p_m)| - (h^2/2) sup_P |g_0''| (Taylor in p), |g_1(p)| <= |g_1(p_m)| + h sup_P |g_1'|."""
    b0, b1, c0, c1 = box
    bc, cc = (b0 + b1) / 2, (c0 + c1) / 2
    wb, wc = A((b1 - b0) / 2), A((c1 - c0) / 2)
    pm, P, h = A((plo + phi) / 2), pball(plo, phi), A((phi - plo) / 2)
    m = area_data(bc, cc, pm, ("phi", "db", "dc", "dp"))
    q = area_data(bc, cc, P, ("phi", "dp", "dpp", "db", "dc", "dbp", "dcp"))
    xb, xc = A(bc), A(cc)
    r = (1 + xb * xb + xc * xc).sqrt()
    a, ap = m["phi"], m["dp"]
    R_m = 1 / a
    aP, apP, appP = q["phi"], q["dp"], q["dpp"]
    require(a > 0, (box, plo, phi))
    best, best_nop, ref = None, None, None
    for x0 in ((1, 1), (1, 0)):
        rf = ref_data(x0, plo, phi)
        T, Tp = rf["T_m"], rf["Tp_m"]
        TP, TpP, TppP = rf["T_P"], rf["Tp_P"], rf["Tpp_P"]
        require(T > 0 and TP > 0, (x0, plo, phi))       # T enters as 1/T and in the quadratic term
        g0 = 1 / a - r / T
        g0p = -ap / (a * a) + r * Tp / (T * T)
        g0pp = -appP / (aP * aP) + 2 * apP * apP / (aP * aP * aP) + r * TppP / (TP * TP) - 2 * r * TpP * TpP / (TP * TP * TP)
        g1b = -m["db"] / (a * a) - xb / (r * T)
        g1c = -m["dc"] / (a * a) - xc / (r * T)
        g1bp = -q["dbp"] / (aP * aP) + 2 * q["db"] * apP / (aP * aP * aP) + xb * TpP / (r * TP * TP)
        g1cp = -q["dcp"] / (aP * aP) + 2 * q["dc"] * apP / (aP * aP * aP) + xc * TpP / (r * TP * TP)
        quad = (wb * wb + wc * wc) / (2 * arb(TP.lower()))
        nop = g0 - abs(g1b) * wb - abs(g1c) * wc - quad
        lo = nop - h * abs(g0p) - h * h / 2 * abs(g0pp) - h * (abs(g1bp) * wb + abs(g1cp) * wc)
        lo, nop = (lo / R_m).lower(), (nop / R_m).lower()
        if lo.is_finite() and (best is None or lo > best):
            best, ref = lo, x0
        if nop.is_finite() and (best_nop is None or nop > best_nop):
            best_nop = nop
    return best, best_nop, ref


def excluded(box, dd, de):
    b0, b1, c0, c1 = box
    in_d = dd > 0 and b0 >= 1 - dd and c0 >= 1 - dd          # (b, c) in [1 - dd, 1]^2; its part c <= b is U_d
    in_e = de > 0 and b0 >= 1 - de and c1 <= de
    return in_d or in_e


def run(plo, phi, dd=Fraction(0), de=Fraction(0), record=None):
    """record: if a list, the accepted boxes are appended to it as [b0, b1, c0, c1, p_lo, p_hi, bound, reference]"""
    plo, phi, dd, de = Fraction(plo), Fraction(phi), Fraction(dd), Fraction(de)
    t0 = time.time()
    stack = [((Fraction(0), Fraction(1), Fraction(0), Fraction(1)), plo, phi)]
    nbox = nfail = npsplit = 0
    worst = None
    fails = []
    while stack:
        box, ql, qh = stack.pop()
        b0, b1, c0, c1 = box
        if c0 >= b1:                       # in c >= b: outside the triangle (its diagonal edge is in neighbours)
            continue
        if excluded(box, dd, de):
            continue
        lo, nop, ref = box_bound(box, ql, qh)
        nbox += 1
        if lo is not None and lo > 0:
            worst = lo if worst is None else min(worst, lo)
            if record is not None:
                record.append([str(v) for v in box] + [str(ql), str(qh), float(lo), "d" if ref == (1, 1) else "e"])
            continue
        if nop is not None and nop > 0 and qh - ql > MINP:
            qm = (ql + qh) / 2
            stack += [(box, ql, qm), (box, qm, qh)]
            npsplit += 1
            continue
        if b1 - b0 <= MINW:
            nfail += 1
            fails.append([str(v) for v in box] + [str(ql), str(qh)])
            continue
        bm, cm = (b0 + b1) / 2, (c0 + c1) / 2
        stack += [((b0, bm, c0, cm), ql, qh), ((bm, b1, c0, cm), ql, qh), ((b0, bm, cm, c1), ql, qh),
                  ((bm, b1, cm, c1), ql, qh)]
    return {"boxes": nbox, "psplits": npsplit, "fail": nfail, "worst_rel": float(worst) if worst is not None else None,
            "time": round(time.time() - t0, 1), "fails": fails[:10], "ok": nfail == 0}


if __name__ == "__main__":
    import json
    import sys
    a = sys.argv[1:]
    dd = Fraction(a[2]) if len(a) > 2 else Fraction(0)
    de = Fraction(a[3]) if len(a) > 3 else Fraction(0)
    print(json.dumps(run(a[0], a[1], dd, de)))
