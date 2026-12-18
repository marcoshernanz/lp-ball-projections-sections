"""Dimensions n >= 3: monotonicity of h = N_q(d_n) - 2^{1/2-1/q} on a q-box (python-flint).

crossing5.py with n coordinates: N_q(d_n) = Gamma(alpha) sqrt(m2) M(d_n), M(d_n) = 2 I0/(pi sqrt n),
I0 = int_0^inf (1 - psi^n) dw/w^2, so, as a function of alpha = 1/q,
    h'(alpha) = (Gamma sqrt m2)' M(d_n) + Gamma sqrt(m2) (2/(pi sqrt n)) I0'(alpha) + log(2) 2^{1/2-alpha},
    I0'(alpha) = -n int_0^inf psi^{n-1} dpsi/w^2 dw,     dpsi = d psi/d alpha.
Quadrature, Taylor models and the bounds for dpsi^(j) as in crossing.py. The contour ray is arg z = pi/10 for
p <= 3.46 and pi/12 beyond (Lemma "contour" needs omega < pi/(2p); here p omega <= 1.09). On [0, 1/8],
int psi^{n-1} g with g = dpsi/w^2 = sum_k c_k' w^{2k-2}: psi^{n-1} = 1 - e with 0 <= e <= 1 - (1 - w^2/2)^{n-1}
<= (n-1) w^2/2, so |int psi^{n-1} g - int g| <= ((n-1)/2) U0^2 int |g|. Beyond U = 40, with |psi| <= C_0 w^{1-p}
and |dpsi| <= dpsi(0, U) there, |G| <= dpsi(0, U) C_0^{n-1} w^{(n-1)(1-p)-2} and |psi^n/w^2| <= C_0^n w^{n(1-p)-2}.
The head int_0^U0 (1 - psi^n)/w^2: with e = 1 - psi = w^2 v, (1 - psi^n)/w^2 = sum_k binom(n,k) (-1)^{k+1} w^{2k-2} v^k
is increasing in e on [0, 1], and v lies between 1/2 - m4 w^2/24 and 1/2 - m4 w^2/24 + m6 w^4/720.
Moment series with KMOM = 80 terms (engine.mom_tail's condition for alpha <= 0.741, i.e. q >= 1.3496).

Usage: crossingN.py n q_lo q_hi [scale]   (exact decimals; scale divides the quadrature cells; prints the enclosures and whether h' > 0 on the box, i.e.
       h is strictly decreasing in q there; exit status 0 if so)
"""
import math
import sys
from fractions import Fraction

from flint import arb, arb_series

import crossing
import dball
import engine
from dball import TM, Crude, point_data, jmul, jadd, jscale, mmul, pmul, poly_int, ball, PI, U, U0
import provenance  # noqa: E402

engine.KMOM = 80                   # mom_tail's condition at k = KMOM + 1 needs KMOM >= 67 for alpha up to 0.741
engine.set_moment_range(arb(741) / 1000)


def jpow(x, n):
    out = [TM(1), TM(0), TM(0)]
    for _ in range(n):
        out = jmul(out, x)
    return out


def lpow(x, n, mul):
    out = x
    for _ in range(n - 1):
        out = mul(out, x)
    return out


def m3(x, y):
    return [x[0] * y[0], x[0] * y[1] + x[1] * y[0], x[0] * y[2] + x[1] * y[1] + x[2] * y[0]]


def i0_head(cr, n):
    vals = []
    for hi in (False, True):
        v = [arb(1) / 2, arb(0), -cr.m4 / 24] + ([arb(0), cr.m6 / 720] if hi else [])
        g = [arb(0)] * (6 * n + 8)
        vk = [arb(1)]
        for k in range(1, n + 1):
            vk = pmul(vk, v)
            c = math.comb(n, k) * (-1) ** (k + 1)
            for j, x in enumerate(vk):
                g[j + 2 * k - 2] += c * x
        vals.append(poly_int(g, U0))
    return ball(vals[0].lower(), vals[1].upper())


def cells(scale):
    """the cells of crossing.py with half-widths divided by scale (the quadrature error grows like n^4 h^4)"""
    out = []
    w = arb(0)
    while w < U:
        h = (arb(1) / 64 if w < 4 else (arb(1) / 32 if w < 12 else arb(1) / 8)) / scale
        out.append((w + h, h))
        w = w + 2 * h
    engine.check_tiling([(c - h, c + h) for c, h in out], 0, U, "cells")   # [0, U]; the head [0, U0] ends at a cut
    if not any(c - h == U0 for c, h in out):
        raise RuntimeError("cells: U0 is not a cut")
    return out


def run(n, qlo, qhi, scale=1):
    alo = arb(Fraction(qhi).denominator) / Fraction(qhi).numerator
    ahi = arb(Fraction(qlo).denominator) / Fraction(qlo).numerator
    box = engine.ball(alo, ahi)
    assert ahi <= arb(741) / 1000          # q >= 1.3496 (the moment range)
    pmax = 1 / (1 - ahi)
    om = arb.pi() / 10 if pmax <= arb("3.46") else arb.pi() / 12
    assert pmax * om < arb("1.1")
    engine.set_contour(om)
    dball.OMEGA, dball.SINW = om, om.sin()
    crossing.OMEGA, crossing.SINW = om, om.sin()
    ac = arb(box.mid())
    r = arb(box.rad())
    dball.R, dball.DEL, dball.DEL2 = r, arb(0, r), arb(0, r * r)
    cr = Crude(box)
    dc = crossing.DCrude(box, cr)
    I0 = TM(0)
    dI = arb(0)
    err = arb(0)
    for (w, h) in cells(scale):
        if w - h < U0:
            continue
        T = point_data(w, ac, box, J=2)
        P0 = [T[0], T[1], T[2] * (arb(1) / 2)]
        Wj = [TM(1 / w ** 2), TM(-2 / w ** 3), TM(3 / w ** 4)]
        F0 = jmul(jadd([TM(1), TM(0), TM(0)], jscale(jpow(P0, n), -1)), Wj)
        I0 = I0 + F0[0] * (2 * h) + F0[2] * (2 * h ** 3 / 3)
        ps = [T[j].rng() for j in range(3)]
        ds = [T[j].b + 2 * T[j].c * dball.DEL for j in range(3)]
        P = [ps[0], ps[1], ps[2] / 2]
        D = [ds[0], ds[1], ds[2] / 2]
        W = [1 / w ** 2, -2 / w ** 3, 3 / w ** 4]
        G = m3(m3(lpow(P, n - 1, m3), D), W)
        dI += G[0] * (2 * h) + G[2] * (2 * h ** 3 / 3)
        wl = w - h
        Pm = [cr.psi(i, wl) / math.factorial(i) for i in range(5)]
        Dm = [dc.dpsi(i, wl) / math.factorial(i) for i in range(5)]
        Wm = [arb(((i + 1) / wl ** (i + 2)).upper()) for i in range(5)]
        Gm = mmul(mmul(lpow(Pm, n - 1, mmul), Dm), Wm)
        err += h ** 5 / 60 * 24 * Gm[4]
        cm = [cr.psi(j, wl) for j in range(10)]
        Mj = [cm[i] / math.factorial(i) for i in range(5)]
        pw = lpow(Mj, n, mmul)
        M0 = mmul([arb(2)] + pw[1:], Wm)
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
    head = g_int + arb(0, ((n - 1) * U0 ** 2 / 2 * (g_abs + tl) + tl).upper())
    Uu = arb(U)
    p = cr.p
    e1 = (n - 1) * p - n + 2
    tail = dc.dpsi(0, Uu) * cr.C[0] ** (n - 1) * Uu ** (-e1) / e1
    dI = dI + head + arb(0, (err + abs(tail)).upper())
    I0p = -n * dI
    e0 = n * p - n + 1
    t0b = cr.C[0] ** n * Uu ** (-e0) / e0
    I0 = I0 + i0_head(cr, n) + 1 / Uu + arb(0, abs(t0b).upper())
    Md = I0.rng() * 2 / (PI * arb(n).sqrt())
    a = arb_series([box, 1], 2)
    gm = (a.lgamma() + ((2 - a).lgamma() - a.lgamma()) / 2).exp()
    g0, g1 = engine.coeffs(gm, 2)
    hp = g1 * Md + g0 * 2 / (PI * arb(n).sqrt()) * I0p + arb(2).log() * arb(2) ** (arb(1) / 2 - box)
    iv = lambda x: f"[{float(x.lower()):.6f}, {float(x.upper()):.6f}]"
    print(f"n={n} q in [{qlo}, {qhi}]: M(d_n) in {iv(Md)}, I0' in {iv(I0p)} (quadrature error of int G <= "
          f"{float(err.upper()):.3e}, head in {iv(head)}, tail <= {float(abs(tail).upper()):.3e}), "
          f"(Gamma sqrt m2)' in {iv(g1)}")
    print(f"RESULT n={n} q=[{qlo},{qhi}] h'(alpha) in [{float(hp.lower()):.6f}, {float(hp.upper()):.6f}] "
          f"{'OK' if hp > 0 else 'FAILED'}")
    return hp


if __name__ == "__main__":
    print(provenance.header(), flush=True)
    sc = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    sys.exit(0 if run(int(sys.argv[1]), sys.argv[2], sys.argv[3], sc) > 0 else 2)
