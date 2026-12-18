"""Sections of B_p^3: the neighborhoods of the two candidates d = (1, 1) and e12 = (1, 0) in the chart (b, c).

With R_p = 1/Area_p and S_p(x) = sqrt(1 + |x|^2)/T_p, T_p = vol_2(B_p^3 ∩ x_0^perp), the function G = R_p - S_p
vanishes at x_0 together with its gradient (x_0 is a critical point of the section function on the sphere, by
symmetry). By Taylor's theorem, for x in a convex set U containing x_0 and r = |x - x_0|,
    G(x) >= (lambda/2) r^2 - (K_3/6) r^3,
where lambda is the smallest eigenvalue of the Hessian of G at x_0 and K_3 bounds |D^3 G[v, v, v]| on U for unit v.
So G > 0 on U \\ {x_0} if every point of U is at distance < 3 lambda/K_3 from x_0. Here U = {1 - delta <= c <= b <= 1}
for d and U = [1 - delta, 1] x [0, delta] for e12 (both convex), at distance at most delta sqrt 2 from x_0.

lambda: the Hessian of Area at x_0 by Arb's integrator (sec3.area_data), with p an interval.
K_3: on boxes of side delta/nb covering U, enclosures over (box, p in P) of Area, its gradient, Hessian and third
derivatives, by Riemann sums with interval arithmetic over N cells of each edge of the polygon adapted to x_0
(legitimate for all (b, c): the area formula holds for every polygon around 0). The derivatives in (b, c) of
phi = S^{-2/p}, S = |y|^p + |z|^p + |l|^p, l = b y + c z, are rank one: with (y_1, y_2) = (y, z) and r = |l|^p/S,
    d_i phi = -2 S^{-2/p-1} l|l|^{p-2} y_i,
    d_ij phi = 2 |l|^{p-2} S^{-2/p-1} ((p + 2) r - (p - 1)) y_i y_j,
    d_ijk phi = sgn(l)|l|^{p-3} S^{-2/p-1} (-2(p+2)(2p+2) r^2 + 6(p+2)(p-1) r - 2(p-1)(p-2)) y_i y_j y_k.
On the cells where l may vanish and p < 3 the factor |l|^{p-3} is unbounded; there we use
|int_cell sgn(l)|l|^{p-3} g| <= sup|g| int_cell |l|^{p-3} ds <= sup|g| |beta|^{p-3} 2 (h/2)^{p-2}/(p-2), with beta
the slope of l in s (l is linear in s on an edge, and the integral is largest when its zero is the midpoint); for
p >= 3, int_cell |l|^{p-3} ds <= h sup_cell |l|^{p-3}, and for a ball of exponents meeting both sides the larger.
Then, along a line x + t v (|v| = 1), with a = Area, (1/a)''' = -a'''/a^2 + 6 a'a''/a^3 - 6 a'^3/a^4, and
f = sqrt(1 + |x + t v|^2) = sqrt((t - t_0)^2 + k^2) with k >= 1, so that
|f'''| = 3 k^2 |t - t_0|/((t - t_0)^2 + k^2)^{5/2} <= (3/2)(4/5)^{5/2} k^{-2} < 2/sqrt 3. Norms of the gradient,
Hessian and third derivative are bounded by Frobenius norms.

Usage: sec3_local.py {d|e} p_lo p_hi delta [cells [nb]]. Prints one JSON line.
"""
import json
import sys
import time
from fractions import Fraction

from flint import arb

from sec3 import polygon, area_data, _clip, _rpow, require


def A(v):
    v = Fraction(v)
    return arb(v.numerator) / v.denominator


def iv(lo, hi):
    lo, hi = A(lo), A(hi)
    return arb((lo + hi) / 2, (hi - lo) / 2)


def up(x):
    return abs(x).upper()


def box_enclosures(x0, box, P, N):
    """over the box and p in P: enclosures of Area, d_b, d_c, d_bb, d_bc, d_cc, d_bbb, d_bbc, d_bcc, d_ccc"""
    B, C = iv(box[0], box[1]), iv(box[2], box[3])
    p = P
    e = -2 / p
    h = A(Fraction(1, N))
    out = [arb(0)] * 10
    for cr, ys, zs in polygon(*x0):
        y0, y1, z0, z1 = (A(v) for v in (*ys, *zs))
        beta = B * (y1 - y0) + C * (z1 - z0)
        acc = [arb(0)] * 10
        for j in range(N):
            s = iv(Fraction(j, N), Fraction(j + 1, N))
            y = y0 + (y1 - y0) * s
            z = z0 + (z1 - z0) * s
            l = B * y + C * z
            wy, wz, wl = _clip(abs(y)), _clip(abs(z)), _clip(abs(l))
            Sy, Sz, Sl = _rpow(wy, p), _rpow(wz, p), _rpow(wl, p)
            S = Sy + Sz + Sl
            phi = S ** e
            base = phi / S                                   # S^{-2/p-1}
            r = Sl / S
            lp2 = _rpow(wl, p - 2)
            g1 = -2 * base * l * lp2
            g2 = 2 * lp2 * base * ((p + 2) * r - (p - 1))
            poly = -2 * (p + 2) * (2 * p + 2) * r * r + 6 * (p + 2) * (p - 1) * r - 2 * (p - 1) * (p - 2)
            mons3 = [y * y * y, y * y * z, y * z * z, z * z * z]
            vals = [phi, g1 * y, g1 * z, g2 * y * y, g2 * y * z, g2 * z * z]
            vals = [v * h for v in vals]
            if l > 0 or l < 0:
                k3 = l.sgn() * wl ** (p - 3) * base * poly
                vals += [k3 * m * h for m in mons3]
            else:
                # int_cell |l|^{p-3} ds is at most the first bound if p <= 3 and the second if p >= 3; for a ball P
                # that meets both sides (the balls of iv() may reach slightly beyond their nominal ends) take the larger
                I = arb(0)
                if not p > 3:
                    bmin = abs(beta).lower()
                    require(bmin > 0)
                    I = arb.max(I, arb(up(arb(bmin) ** (p - 3) * 2 * (h / 2) ** (p - 2) / (p - 2))))
                if not p < 3:
                    I = arb.max(I, arb(up(h * _rpow(wl, p - 3))))
                require(I.is_finite())
                vals += [arb(0, up(base * poly * m * I)) for m in mons3]
            acc = [a + v for a, v in zip(acc, vals)]
        out = [o + A(cr) * a for o, a in zip(out, acc)]
    return out


def k3_box(x0, box, P, T, N):
    Ar, gb, gc, hbb, hbc, hcc, tbbb, tbbc, tbcc, tccc = box_enclosures(x0, box, P, N)
    a_lo = Ar.lower()
    require(a_lo > 0)
    a_lo = arb(a_lo)
    G1 = arb(up(gb * gb + gc * gc)).sqrt()
    G2 = arb(up(hbb * hbb + 2 * hbc * hbc + hcc * hcc)).sqrt()
    G3 = arb(up(tbbb * tbbb + 3 * tbbc * tbbc + 3 * tbcc * tbcc + tccc * tccc)).sqrt()
    KR = G3 / a_lo ** 2 + 6 * G1 * G2 / a_lo ** 3 + 6 * G1 ** 3 / a_lo ** 4
    require(T > 0, T)
    KS = 2 / (arb(3).sqrt() * arb(T.lower()))
    K = up(KR + KS)
    require(K.is_finite(), (box, K))
    return K, [float(up(G1)), float(up(G2)), float(up(G3))]


def hessian_lambda(x0, P):
    """lower bound for the smallest eigenvalue of the Hessian of G = R - S at x_0, for p in P, and T(P)"""
    b, c = x0
    K = ("phi", "db", "dc", "dbb", "dbc", "dcc")
    d = area_data(b, c, P, K)
    Ar, gb, gc, hbb, hbc, hcc = (d[k] for k in K)
    q = 1 + A(b) ** 2 + A(c) ** 2
    T = q.sqrt() * Ar
    a3 = Ar ** 3
    Rbb, Rbc, Rcc = (2 * gb * gb - Ar * hbb) / a3, (2 * gb * gc - Ar * hbc) / a3, (2 * gc * gc - Ar * hcc) / a3
    den = T * q * q.sqrt()
    Sbb, Sbc, Scc = (q - A(b) ** 2) / den, -A(b) * A(c) / den, (q - A(c) ** 2) / den
    Mbb, Mbc, Mcc = Rbb - Sbb, Rbc - Sbc, Rcc - Scc
    dm = (Mbb - Mcc) / 2
    disc = dm * dm + Mbc * Mbc          # (x ** 2 is NaN in python-flint for balls containing 0)
    lam = (Mbb + Mcc) / 2 - arb(up(disc)).sqrt()
    return arb(lam.lower()), T, [float(Mbb.mid()), float(Mbc.mid()), float(Mcc.mid())]


def run(which, plo, phi, delta, N=4096, nb=8):
    plo, phi, delta = Fraction(plo), Fraction(phi), Fraction(delta)
    P = iv(plo, phi)
    x0 = (1, 1) if which == "d" else (1, 0)
    t0 = time.time()
    lam, T, M = hessian_lambda(x0, P)
    w = delta / nb
    K3, worst_box, norms = arb(0), None, None
    for i in range(nb):
        for j in range(nb):
            if which == "d":
                b0, c0 = 1 - delta + i * w, 1 - delta + j * w
                if c0 >= b0 + w:
                    continue
            else:
                b0, c0 = 1 - delta + i * w, j * w
            k, nr = k3_box(x0, (b0, b0 + w, c0, c0 + w), P, T, N)
            if k > K3:
                K3, worst_box, norms = k, [str(b0), str(c0)], nr
    K3 = arb(K3)
    rmax = A(delta) * arb(2).sqrt()
    ok = lam > 0 and rmax < 3 * lam / K3
    return {"x0": which, "p": [str(plo), str(phi)], "delta": str(delta), "cells": N, "nb": nb, "ok": bool(ok),
            "lambda": float(lam), "K3": float(K3), "r_allowed": float((3 * lam / K3).lower()) if lam > 0 else 0,
            "r_needed": float(rmax.upper()), "worst_box": worst_box, "norms": norms, "hess": M,
            "time": round(time.time() - t0, 1)}


def certify(which, plo, phi, deltas=(Fraction(1, 32), Fraction(1, 64), Fraction(1, 128), Fraction(1, 256)),
            N=4096, nb=8, minp=Fraction(1, 10 ** 5)):
    """the largest delta in deltas for which U is certified for all p in [plo, phi]: K_3 over the whole interval,
    lambda on subintervals (split until lambda > K_3 delta sqrt 2 / 3)"""
    plo, phi = Fraction(plo), Fraction(phi)
    x0 = (1, 1) if which == "d" else (1, 0)
    P = iv(plo, phi)
    sq = (1 + A(x0[0]) * A(x0[0]) + A(x0[1]) * A(x0[1])).sqrt()
    T = sq * area_data(x0[0], x0[1], P, ("phi",))["phi"]
    t0 = time.time()
    for delta in deltas:
        w = delta / nb
        K3 = arb(0)
        for i in range(nb):
            for j in range(nb):
                if which == "d":
                    b0, c0 = 1 - delta + i * w, 1 - delta + j * w
                    if c0 >= b0 + w:
                        continue
                else:
                    b0, c0 = 1 - delta + i * w, j * w
                k, _ = k3_box(x0, (b0, b0 + w, c0, c0 + w), P, T, N)
                K3 = arb.max(K3, arb(k))
        need = K3 * A(delta) * arb(2).sqrt() / 3
        pieces, stack, ok = [], [(plo, phi)], True
        while stack:
            a, b = stack.pop()
            lam, _, _ = hessian_lambda(x0, iv(a, b))
            if lam > need:
                pieces.append((str(a), str(b), float(lam)))
                continue
            if b - a < minp:
                ok = False
                break
            m = (a + b) / 2
            stack += [(m, b), (a, m)]
        if ok:
            return {"x0": which, "ok": True, "delta": str(delta), "K3": float(K3.upper()),
                    "lam_min": min(x[2] for x in pieces), "lam_pieces": len(pieces), "time": round(time.time() - t0, 1)}
    return {"x0": which, "ok": False, "time": round(time.time() - t0, 1)}


if __name__ == "__main__":
    a = sys.argv[1:]
    N = int(a[4]) if len(a) > 4 else 4096
    nb = int(a[5]) if len(a) > 5 else 8
    print(json.dumps(run(a[0], a[1], a[2], a[3], N, nb)))
