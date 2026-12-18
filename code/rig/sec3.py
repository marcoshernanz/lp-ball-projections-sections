r"""Sections of B_p^3: rigorous enclosures of the section area and its derivatives (ball arithmetic, python-flint).

Chart. For a = (a_1, a_2, a_3) with a_1 >= a_2 >= a_3 >= 0 put b = a_2/a_1, c = a_3/a_1 (so 1 >= b >= c >= 0). The
section B_p^3 ∩ a^perp projects onto the (x_2, x_3)-plane, with area factor a_1/|a|, onto the planar body
    K(b, c) = {(y, z) : |y|^p + |z|^p + |b y + c z|^p <= 1},
so vol_2(B_p^3 ∩ a^perp) = sqrt(1 + b^2 + c^2) * Area(b, c). By Busemann's theorem x -> |x| / vol(K ∩ x^perp) is a
norm on R^3; at x = (1, b, c) it equals 1/Area(b, c), so R(b, c) = 1/Area(b, c) is a convex function on R^2.

Area formula. For a closed curve x(s) winding once around 0, Area = (1/2) \oint (y dz - z dy) / N(y, z)^2, where N
is the gauge of K. We take the polygon V0 = (c/b, -1), V1 = (1, 0), V2 = (0, 1), V3 = -V0 (half a turn) and double:
    Area = sum_k cross_k int_0^1 phi(x_k(s)) ds,   phi = N^{-2} = (|y|^p + |z|^p + |l|^p)^{-2/p},  l = b y + c z,
with x_k(s) = (1 - s) P_k + s Q_k on the edges V0V1, V1V2, V2V3 and cross_k = P_k x Q_k = 1, 1, c/b. The vertices lie
on the lines y = 0, z = 0, l = 0, so on each open edge every one of the three linear forms has a constant sign and
the integrand is analytic there; its only non-analytic points are the ends of the edges. This lets the integrator of
Arb (acb.integral) give rigorous enclosures. The polygon is chosen for the point (b0, c0) at which we evaluate;
derivatives in b, c are taken under the integral with the polygon fixed (the formula holds for every polygon around
0, so this is legitimate).
"""
import functools
from fractions import Fraction

from flint import acb, arb, ctx

import provenance

ctx.prec = 80

FAMILY = ("sec3_sweep.py", "sec3_cross.py", "sec3_cover.py")      # the drivers of the computation
PROGRAMS = ()


def require(cond, msg=""):
    """a check the certificates rely on (unlike assert, it is not removed by python -O)"""
    if not cond:
        raise RuntimeError(f"check failed: {msg}")


@functools.lru_cache(maxsize=None)
def code_hash():
    """the code hash of the files of the dimension-3 sections computation (first 16 hex digits), stored in every
    record: the code hash of provenance.py over the drivers FAMILY, the local modules they import, the C sources of
    PROGRAMS, fpsafe.h and the Makefile"""
    return provenance.code_hash(drivers=FAMILY, programs=PROGRAMS)[:16]


def header():
    """the provenance line of a log of this computation"""
    return provenance.header(drivers=FAMILY, programs=PROGRAMS)


def polygon(b, c):
    """edges (cross, (y0, y1), (z0, z1)) of the polygon adapted to (b, c), exact rationals"""
    b, c = Fraction(b), Fraction(c)
    require(b > 0 and c >= 0)
    V0, V1, V2 = (c / b, Fraction(-1)), (Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))
    V3 = (-V0[0], -V0[1])
    out = []
    for P, Q in ((V0, V1), (V1, V2), (V2, V3)):
        cr = P[0] * Q[1] - P[1] * Q[0]
        if cr != 0:
            out.append((cr, (P[0], Q[0]), (P[1], Q[1])))
    return out


def _forms(b, c, ys, zs):
    """the three linear forms on an edge: values at both ends, as exact rationals"""
    l0, l1 = b * ys[0] + c * zs[0], b * ys[1] + c * zs[1]
    out = []
    for f0, f1 in (ys, zs, (l0, l1)):
        require(f0 * f1 >= 0, (f0, f1))
        if f0 == 0 and f1 == 0:
            out.append(None)
        else:
            out.append(1 if (f0 if f0 != 0 else f1) > 0 else -1)
    return out


def _clip(w):
    """w ∩ [0, oo) (the forms are >= 0 on the closed edge after the sign change)"""
    if w >= 0:
        return w
    hi = w.upper()
    require(hi >= 0)
    return arb(hi / 2, hi / 2)


def _rpow(w, q):
    """w^q for an interval w in [0, oo) and q > 0"""
    if w > 0:
        return w ** q
    if w.upper() == 0:
        return arb(0)
    h = w.upper() ** q
    return arb(h / 2, h / 2)


def _tlogt(w, q):
    """t^q log t for t in the interval w in [0, oo), q >= 1"""
    if w > 0:
        return w ** q * w.log()
    h = w.upper()
    if h == 0:
        return arb(0)
    m = h ** q * abs(h.log())
    if not h < (-1 / q).exp():
        m = arb.max(m, 1 / (q * arb(1).exp()))
    return arb(0, m.upper())


def _tlog2t(w, q):
    """t^q (log t)^2 for t in the interval w in [0, oo), q >= 1"""
    if w > 0:
        lw = w.log()
        return w ** q * lw * lw
    h = w.upper()
    if h == 0:
        return arb(0)
    lh = h.log()
    m = h ** q * lh * lh
    if not h < (-2 / q).exp():                      # t^q log^2 t increases on [0, e^{-2/q}]
        m = arb.max(m, (2 / q) * (2 / q) * (-2 * arb(1)).exp())
    return arb(0, m.upper())


def edge_integrand(b, c, ys, zs, p, kind):
    """the integrand on one edge, as a function (s, analytic) for acb.integral.
    kind: 'phi' (N^{-2}), 'db', 'dc' (its derivatives in b and c), 'dp' (in p). b, c exact; p an arb."""
    bq, cq = Fraction(b), Fraction(c)
    sg = _forms(bq, cq, ys, zs)
    y0, y1, z0, z1 = (arb(Fraction(v).numerator) / Fraction(v).denominator for v in (*ys, *zs))
    B, C = arb(bq.numerator) / bq.denominator, arb(cq.numerator) / cq.denominator
    l0, l1 = B * y0 + C * z0, B * y1 + C * z1
    coef = [(y0, y1 - y0), (z0, z1 - z0), (l0, l1 - l0)]
    p = arb(p)
    e = -2 / p

    def f_real(s):
        """the integrand on the real segment of the ball s (the non-analytic branch of acb.integral): real interval
        arithmetic, with t^q on [0, h] enclosed by [0, h^q] and t^p log t by its maximum modulus"""
        x = s.real
        ws = [None if g is None else _clip(g * (f0 + df * x)) for (f0, df), g in zip(coef, sg)]
        pw = [None if w is None else _rpow(w, p) for w in ws]
        S = sum(v for v in pw if v is not None)
        if not S > 0:
            return acb(arb("nan"))
        phi = S ** e
        if kind == "phi":
            return acb(phi)
        if kind in ("db", "dc"):
            if ws[2] is None:
                return acb(0)
            lw = sg[2] * p * _rpow(ws[2], p - 1)
            v = (y0 + (y1 - y0) * x) if kind == "db" else (z0 + (z1 - z0) * x)
            return acb(e * phi / S * lw * v)
        if kind == "dp":
            t = sum(_tlogt(w, p) for w in ws if w is not None)
            return acb(phi * (2 / p ** 2 * S.log() + e * t / S))
        if kind in ("dbp", "dcp"):
            if ws[2] is None:
                return acb(0)
            t1 = sum(_tlogt(w, p) for w in ws if w is not None) / S
            lp1 = _rpow(ws[2], p - 1)
            lp1log = _tlogt(ws[2], p - 1)
            v = (y0 + (y1 - y0) * x) if kind == "dbp" else (z0 + (z1 - z0) * x)
            # -2 v sgn(l) S^{-2/p-1} (|l|^{p-1} ((2/p^2) log S - (2/p + 1) t1) + |l|^{p-1} log|l|)
            return acb(-2 * v * sg[2] * phi / S * (lp1 * (2 / p ** 2 * S.log() - (2 / p + 1) * t1) + lp1log))
        if kind == "dpp":
            t1 = sum(_tlogt(w, p) for w in ws if w is not None) / S
            t2 = sum(_tlog2t(w, p) for w in ws if w is not None) / S
            L = S.log()
            ps1 = 2 / p ** 2 * L - 2 / p * t1
            ps2 = -4 / p ** 3 * L + 4 / p ** 2 * t1 - 2 / p * (t2 - t1 * t1)
            return acb(phi * (ps2 + ps1 * ps1))
        if kind in ("dbb", "dbc", "dcc"):
            if ws[2] is None:
                return acb(0)
            r = pw[2] / S
            h = 2 * _rpow(ws[2], p - 2) * phi / S * ((p + 2) * r - (p - 1))
            yv, zv = y0 + (y1 - y0) * x, z0 + (z1 - z0) * x
            return acb(h * {"dbb": yv * yv, "dbc": yv * zv, "dcc": zv * zv}[kind])
        raise ValueError(kind)

    def f(s, an):
        if not an:
            return f_real(s)
        ws = []
        for (f0, df), g in zip(coef, sg):
            if g is None:
                ws.append(None)
            else:
                ws.append(g * (f0 + df * s))
        pw = [w.pow(p, analytic=an) if w is not None else None for w in ws]
        S = sum(x for x in pw if x is not None)
        phi = S.pow(e, analytic=an)
        if kind == "phi":
            return phi
        if kind in ("db", "dc"):
            if ws[2] is None:
                return acb(0)
            # Sigma_b = p l |l|^{p-2} y = p sg_l w_l^{p-1} y
            lw = sg[2] * p * ws[2].pow(p - 1, analytic=an)
            v = (y0 + (y1 - y0) * s) if kind == "db" else (z0 + (z1 - z0) * s)
            return e * phi / S * lw * v
        if kind == "dp":
            t = sum(x * w.log(analytic=an) for x, w in zip(pw, ws) if w is not None)
            return phi * (2 / p ** 2 * S.log(analytic=an) + e * t / S)
        if kind in ("dbp", "dcp"):
            if ws[2] is None:
                return acb(0)
            lg = [None if w is None else w.log(analytic=an) for w in ws]
            t1 = sum(x * g for x, g in zip(pw, lg) if g is not None) / S
            lp1 = ws[2].pow(p - 1, analytic=an)
            v = (y0 + (y1 - y0) * s) if kind == "dbp" else (z0 + (z1 - z0) * s)
            return -2 * v * sg[2] * phi / S * lp1 * (2 / p ** 2 * S.log(analytic=an) - (2 / p + 1) * t1 + lg[2])
        if kind == "dpp":
            lg = [None if w is None else w.log(analytic=an) for w in ws]
            t1 = sum(x * g for x, g in zip(pw, lg) if g is not None) / S
            t2 = sum(x * g * g for x, g in zip(pw, lg) if g is not None) / S
            L = S.log(analytic=an)
            ps1 = 2 / p ** 2 * L - 2 / p * t1
            ps2 = -4 / p ** 3 * L + 4 / p ** 2 * t1 - 2 / p * (t2 - t1 * t1)
            return phi * (ps2 + ps1 * ps1)
        if kind in ("dbb", "dbc", "dcc"):
            if ws[2] is None:
                return acb(0)
            # d_ij phi = 2 |l|^{p-2} S^{-2/p-1} ((p + 2)|l|^p/S - (p - 1)) y_i y_j
            h = 2 * ws[2].pow(p - 2, analytic=an) * phi / S * ((p + 2) * pw[2] / S - (p - 1))
            yv, zv = y0 + (y1 - y0) * s, z0 + (z1 - z0) * s
            return h * {"dbb": yv * yv, "dbc": yv * zv, "dcc": zv * zv}[kind]
        raise ValueError(kind)
    return f


def integral(f):
    r = acb.integral(f, 0, 1, rel_tol=arb(2) ** -50)
    require(r.imag.contains(0) or abs(r.imag) < 1e-30)
    return r.real


def area_data(b, c, p, kinds=("phi", "db", "dc")):
    """dict kind -> enclosure of sum_k cross_k int_0^1 (kind integrand) ds at the exact point (b, c)"""
    out = {}
    for k in kinds:
        tot = arb(0)
        for cr, ys, zs in polygon(b, c):
            tot += arb(cr.numerator) / cr.denominator * integral(edge_integrand(b, c, ys, zs, p, k))
        out[k] = tot
    return out


def unit_area(b, c, p):
    """vol_2(B_p^3 ∩ a^perp) for a = (1, b, c)/|(1, b, c)|"""
    b, c = Fraction(b), Fraction(c)
    return (1 + arb(b.numerator) ** 2 / b.denominator ** 2 + arb(c.numerator) ** 2 / c.denominator ** 2).sqrt() * \
        area_data(b, c, p, ("phi",))["phi"]


if __name__ == "__main__":
    import time
    for p in ("2", "4", "5", "26.3"):
        t = time.time()
        d, e = unit_area(1, 1, arb(p)), unit_area(1, 0, arb(p))
        print(p, d, e, f"{time.time() - t:.2f}s")
    t = time.time()
    print(area_data(Fraction(3, 4), Fraction(1, 3), arb(5), ("phi", "db", "dc", "dp")), f"{time.time() - t:.2f}s")
