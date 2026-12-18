"""Dimension 3: monotonicity of h = N_q(d) - 2^{1/2-1/q} near its zero q_0(3) (python-flint).

In the normalization of engine.py, N_q(d) = Gamma(alpha) sqrt(m2) M(d), M(d) = (2/(pi sqrt3)) I0,
I0 = int_0^inf (1 - psi^3) dw/w^2, so, as a function of alpha = 1/q,
    h'(alpha) = (Gamma sqrt m2)' M(d) + Gamma sqrt(m2) (2/(pi sqrt3)) I0'(alpha) + log(2) 2^{1/2-alpha},
    I0'(alpha) = -3 int_0^inf psi^2 dpsi/w^2 dw,     dpsi = d psi/d alpha.
On an alpha-box we enclose I0' (for every alpha in the box) by the quadrature of dball.py applied to
G = psi^2 dpsi/w^2: on each cell int G = 2h G(w_i) + (2h^3/3) [G]_2(w_i) + E, with psi^(j)(w_i) and dpsi^(j)(w_i)
(j <= 2) enclosed over the box from the Taylor models of dball.py (dpsi in b + 2 c [-r, r]), and
|E| <= (h^5/60) sup |d^4 G/dw^4| from the crude bounds of dball.Crude for psi^(j) and the following ones for
dpsi^(j) (j <= 4), obtained as in Lemmas "tails" and "far" from |d F/d alpha| <= |F| |gamma_1|,
|gamma_1| <= c0 + p1 |log t| + B t^p (c1 + p1 |log t|), c0 = |(log A)_1| + |p_1| omega, c1 = |(log B)_1| + |p_1| omega:
  * all v: dropping exp(-v t sin omega), with b = B cos(p omega), I(s) = int t^{s-1} e^{-b t^p} dt = Gamma(s/p)/(p b^{s/p})
    and int t^{s-1} |log t| e^{-b t^p} dt <= I(s) (digamma(s/p) - log b)/p + 2/s^2;
  * v >= e/sin(omega): dropping exp(-B t^p cos(p omega)), with lam = v sin(omega), int t^a e^{-lam t} dt =
    Gamma(a+1) lam^{-a-1} and int t^a |log t| e^{-lam t} dt <= lam^{-a-1} (1 + Gamma(a+2) + Gamma(a+1) log lam);
    this bound is nonincreasing in v there.
On [0, 1/8], dpsi/w^2 = sum_{k>=2} c_k' w^{2k-2} (moment series; c_k' the alpha-derivatives of the coefficients,
tail by engine.mom_tail), and psi^2 in [(1 - w^2/2)^2, 1]. Beyond U = 40, |G| <= Lam_0(U) C_0^2 w^{-2p}.
M(d) is enclosed with the same quadrature (I0 as in dball.py).

Usage: crossing.py q_lo q_hi   (exact decimals; prints the enclosures and whether h' > 0 on the box)
"""
import math
import sys
from fractions import Fraction

from flint import arb

import dball
import engine
from dball import TM, Crude, point_data, jmul, madd, mmul, i0_head, PI, S3, OMEGA, SINW, U, U0
import provenance  # noqa: E402

E_CONST = arb(1).exp()


class DCrude:
    """crude bounds for |d psi^(j)/d alpha| on the alpha-box"""

    def __init__(self, box, cr):
        p, logA, logB = (engine.coeffs(s, 2) for s in engine.series_data(box, 2, False))
        self.p = p[0]
        self.A = logA[0].exp()
        self.B = logB[0].exp()
        p1 = abs(p[1])
        self.c0 = abs(logA[1]) + p1 * OMEGA
        self.c1 = abs(logB[1]) + p1 * OMEGA
        self.p1 = p1
        b = self.B * (self.p * OMEGA).cos()
        assert b > 0
        self.K = []
        for j in range(8):
            s, s2 = self.p - 1 + j, 2 * self.p - 1 + j
            I = lambda s: (s / self.p).gamma() / (self.p * b ** (s / self.p))
            L = lambda s: I(s) * ((s / self.p).digamma() - b.log()) / self.p + 2 / (s * s)
            k = self.A * (self.c0 * I(s) + self.p1 * L(s) + self.B * (self.c1 * I(s2) + self.p1 * L(s2)))
            self.K.append(arb(k.upper()))
        self.vfar = E_CONST / SINW

    def far(self, j, v):
        lam = arb(v) * SINW
        a, a2 = self.p - 2 + j, 2 * self.p - 2 + j
        t = lambda a, c: (c * (a + 1).gamma() + self.p1 * (1 + (a + 2).gamma() + (a + 1).gamma() * lam.log())) \
            * lam ** (-a - 1)
        return arb((self.A * (t(a, self.c0) + self.B * t(a2, self.c1))).upper())

    def dpsi(self, j, v):
        """upper bound for |dpsi^(j)(w)| for w >= v"""
        if v >= self.vfar:
            return engine.umin(self.K[j], self.far(j, v))
        return self.K[j]


def cells():
    out = []
    w = arb(0)
    while w < U:
        h = arb(1) / 64 if w < 4 else (arb(1) / 32 if w < 12 else arb(1) / 8)
        out.append((w + h, h))
        w = w + 2 * h
    engine.check_tiling([(c - h, c + h) for c, h in out], 0, U, "cells")   # [0, U]; the head [0, U0] ends at a cut
    if not any(c - h == U0 for c, h in out):
        raise RuntimeError("cells: U0 is not a cut")
    return out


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
    dc = DCrude(box, cr)
    I0 = TM(0)
    dI = arb(0)
    err = arb(0)
    for (w, h) in cells():
        if w - h < U0:
            continue
        T = point_data(w, ac, box, J=2)
        P0 = [T[0], T[1], T[2] * (arb(1) / 2)]
        Wj = [TM(1 / w ** 2), TM(-2 / w ** 3), TM(3 / w ** 4)]
        F0 = jmul(dball.jadd([TM(1), TM(0), TM(0)], dball.jscale(jmul(jmul(P0, P0), P0), -1)), Wj)
        I0 = I0 + F0[0] * (2 * h) + F0[2] * (2 * h ** 3 / 3)
        # G = psi^2 dpsi / w^2 with enclosures over the box
        ps = [T[j].rng() for j in range(3)]
        ds = [T[j].b + 2 * T[j].c * dball.DEL for j in range(3)]
        P = [ps[0], ps[1], ps[2] / 2]
        D = [ds[0], ds[1], ds[2] / 2]
        W = [1 / w ** 2, -2 / w ** 3, 3 / w ** 4]
        m3 = lambda x, y: [x[0] * y[0], x[0] * y[1] + x[1] * y[0], x[0] * y[2] + x[1] * y[1] + x[2] * y[0]]
        G = m3(m3(m3(P, P), D), W)
        dI += G[0] * (2 * h) + G[2] * (2 * h ** 3 / 3)
        wl = w - h
        Pm = [cr.psi(i, wl) / math.factorial(i) for i in range(5)]
        Dm = [dc.dpsi(i, wl) / math.factorial(i) for i in range(5)]
        Wm = [arb(((i + 1) / wl ** (i + 2)).upper()) for i in range(5)]
        Gm = mmul(mmul(mmul(Pm, Pm), Dm), Wm)
        err += h ** 5 / 60 * 24 * Gm[4]
        # for I0 (as in dball.run_box)
        cm = [cr.psi(j, wl) for j in range(10)]
        Mj = [cm[i] / math.factorial(i) for i in range(5)]
        cube = mmul(mmul(Mj, Mj), Mj)
        M0 = mmul([arb(2)] + cube[1:], Wm)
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
    head = g_int + arb(0, (U0 ** 2 * (g_abs + tl) + tl).upper())
    # tail beyond U
    Uu = arb(U)
    tail = dc.dpsi(0, Uu) * cr.C[0] ** 2 * Uu ** (1 - 2 * cr.p) / (2 * cr.p - 1)
    dI = dI + head + arb(0, (err + abs(tail)).upper())
    I0p = -3 * dI
    t1, t3, t0b = cr.tails()
    I0 = I0 + i0_head(cr) + 1 / Uu + arb(0, t0b.upper())
    Md = I0.rng() * (2 / (PI * S3))
    # Gamma(alpha) sqrt(m2) and its derivative over the box
    from flint import arb_series
    a = arb_series([box, 1], 2)
    gm = (a.lgamma() + ((2 - a).lgamma() - a.lgamma()) / 2).exp()
    g0, g1 = engine.coeffs(gm, 2)
    hp = g1 * Md + g0 * (2 / (PI * S3)) * I0p + arb(2).log() * arb(2) ** (arb(1) / 2 - box)
    iv = lambda x: f"[{float(x.lower()):.6f}, {float(x.upper()):.6f}]"
    print(f"q in [{qlo}, {qhi}]: M(d) in {iv(Md)}, I0' in {iv(I0p)} (quadrature error of int G <= {float(err.upper()):.3e},"
          f" head in {iv(head)}, tail <= {float(abs(tail).upper()):.3e}), (Gamma sqrt m2)' in {iv(g1)}")
    print(f"h'(alpha) in [{float(hp.lower()):.6f}, {float(hp.upper()):.6f}]  ({'> 0' if hp > 0 else 'not certified'})")
    return hp


if __name__ == "__main__":
    print(provenance.header(), flush=True)
    sys.exit(0 if run(sys.argv[1], sys.argv[2]) > 0 else 2)
