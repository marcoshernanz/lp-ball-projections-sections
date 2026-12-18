"""Dimension 4: monotonicity of h = N_q(d_4) - 2^{1/2-1/q} near its zero q_0(4) (python-flint).

As crossing.py, with four coordinates: N_q(d_4) = Gamma(alpha) sqrt(m2) M(d_4), M(d_4) = I0/pi,
I0 = int_0^inf (1 - psi^4) dw/w^2, so, as a function of alpha = 1/q,
    h'(alpha) = (Gamma sqrt m2)' M(d_4) + Gamma sqrt(m2) (1/pi) I0'(alpha) + log(2) 2^{1/2-alpha},
    I0'(alpha) = -4 int_0^inf psi^3 dpsi/w^2 dw,     dpsi = d psi/d alpha.
Quadrature, Taylor models and the bounds for dpsi^(j) as in crossing.py, with the contour ray arg z = pi/10
(p is about 3.16 here). On [0, 1/8], int psi^3 g with g = dpsi/w^2 = sum_k c_k' w^{2k-2}: psi^3 = 1 - e with
0 <= e <= 1 - (1 - w^2/2)^3 <= (3/2) w^2, so |int psi^3 g - int g| <= (3/2) U0^2 int |g|. Beyond U = 40,
|G| <= Lam_0(U) C_0^3 w^{-(3p-1)}.

Usage: crossing4.py q_lo q_hi   (exact decimals; prints the enclosures and whether h' > 0 on the box)
"""
import math
import sys
from fractions import Fraction

from flint import arb, arb_series

import crossing
import dball
import dball4
import engine
from dball import TM, Crude, point_data, jmul, mmul, PI, U, U0
from dball4 import tails4, i0_head4
import provenance  # noqa: E402

OMEGA = arb.pi() / 10
engine.set_contour(OMEGA)
dball.OMEGA, dball.SINW = OMEGA, OMEGA.sin()
crossing.OMEGA, crossing.SINW = OMEGA, OMEGA.sin()


def run(qlo, qhi):
    alo = arb(Fraction(qhi).denominator) / Fraction(qhi).numerator
    ahi = arb(Fraction(qlo).denominator) / Fraction(qlo).numerator
    amom = engine.ALPHA_M if engine.AMOM is None else engine.AMOM
    if not (alo >= engine.HALF and ahi <= amom):          # the range for which engine.mom_tail was set up
        raise RuntimeError(f"alpha in [{alo}, {ahi}] is outside [1/2, {amom}]")
    box = engine.ball(alo, ahi)
    ac = arb(box.mid())
    r = arb(box.rad())
    dball.R, dball.DEL, dball.DEL2 = r, arb(0, r), arb(0, r * r)
    cr = Crude(box)
    dc = crossing.DCrude(box, cr)
    I0 = TM(0)
    dI = arb(0)
    err = arb(0)
    for (w, h) in crossing.cells():
        if w - h < U0:
            continue
        T = point_data(w, ac, box, J=2)
        P0 = [T[0], T[1], T[2] * (arb(1) / 2)]
        Wj = [TM(1 / w ** 2), TM(-2 / w ** 3), TM(3 / w ** 4)]
        F0 = jmul(dball.jadd([TM(1), TM(0), TM(0)], dball.jscale(dball4.p4(P0), -1)), Wj)
        I0 = I0 + F0[0] * (2 * h) + F0[2] * (2 * h ** 3 / 3)
        ps = [T[j].rng() for j in range(3)]
        ds = [T[j].b + 2 * T[j].c * dball.DEL for j in range(3)]
        P = [ps[0], ps[1], ps[2] / 2]
        D = [ds[0], ds[1], ds[2] / 2]
        W = [1 / w ** 2, -2 / w ** 3, 3 / w ** 4]
        m3 = lambda x, y: [x[0] * y[0], x[0] * y[1] + x[1] * y[0], x[0] * y[2] + x[1] * y[1] + x[2] * y[0]]
        G = m3(m3(m3(m3(P, P), P), D), W)
        dI += G[0] * (2 * h) + G[2] * (2 * h ** 3 / 3)
        wl = w - h
        Pm = [cr.psi(i, wl) / math.factorial(i) for i in range(5)]
        Dm = [dc.dpsi(i, wl) / math.factorial(i) for i in range(5)]
        Wm = [arb(((i + 1) / wl ** (i + 2)).upper()) for i in range(5)]
        Gm = mmul(mmul(mmul(mmul(Pm, Pm), Pm), Dm), Wm)
        err += h ** 5 / 60 * 24 * Gm[4]
        cm = [cr.psi(j, wl) for j in range(10)]
        Mj = [cm[i] / math.factorial(i) for i in range(5)]
        quart = mmul(mmul(mmul(Mj, Mj), Mj), Mj)
        M0 = mmul([arb(2)] + quart[1:], Wm)
        I0 = I0 + arb(0, (h ** 5 / 60 * 24 * M0[4]).upper())
    # [0, U0]: dpsi/w^2 = sum_k c_k' w^{2k-2}
    cs = engine.mom_coeffs(box, 2)
    g_int = arb(0)
    g_abs = arb(0)
    for k in range(2, engine.KMOM + 1):
        c1 = cs[k][1]
        g_int += c1 * U0 ** (2 * k - 1) / (2 * k - 1)
        g_abs += abs(c1) * U0 ** (2 * k - 1) / (2 * k - 1)
    tl = engine.mom_tail(U0, 0, 1) / U0           # int_0^U0 of the tail of the series of |dpsi/w^2|
    head = g_int + arb(0, (3 * U0 ** 2 / 2 * (g_abs + tl) + tl).upper())
    Uu = arb(U)
    tail = dc.dpsi(0, Uu) * cr.C[0] ** 3 * Uu ** (2 - 3 * cr.p) / (3 * cr.p - 2)
    dI = dI + head + arb(0, (err + abs(tail)).upper())
    I0p = -4 * dI
    t1, t3, t0b = tails4(cr)
    I0 = I0 + i0_head4(cr) + 1 / Uu + arb(0, t0b.upper())
    Md = I0.rng() / PI
    a = arb_series([box, 1], 2)
    gm = (a.lgamma() + ((2 - a).lgamma() - a.lgamma()) / 2).exp()
    g0, g1 = engine.coeffs(gm, 2)
    hp = g1 * Md + g0 / PI * I0p + arb(2).log() * arb(2) ** (arb(1) / 2 - box)
    iv = lambda x: f"[{float(x.lower()):.6f}, {float(x.upper()):.6f}]"
    print(f"q in [{qlo}, {qhi}]: M(d_4) in {iv(Md)}, I0' in {iv(I0p)} (quadrature error of int G <= {float(err.upper()):.3e},"
          f" head in {iv(head)}, tail <= {float(abs(tail).upper()):.3e}), (Gamma sqrt m2)' in {iv(g1)}")
    print(f"h'(alpha) in [{float(hp.lower()):.6f}, {float(hp.upper()):.6f}]  ({'> 0' if hp > 0 else 'not certified'})")
    return hp


if __name__ == "__main__":
    print(provenance.header(), flush=True)
    sys.exit(0 if run(sys.argv[1], sys.argv[2]) > 0 else 2)
