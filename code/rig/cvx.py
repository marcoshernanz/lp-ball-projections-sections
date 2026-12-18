"""Convexity of Haagerup's function near q = 2 (ball arithmetic, python-flint).

For alpha = 1/q in (1/2, ALPHA_M], ALPHA_M = 10/19 (q in [1.9, 2)), with psi the characteristic function of the
normalized marginal Z and F(s) = (2/(pi sqrt s)) int_0^inf (1 - |psi(u)|^s) du/u^2 (Haagerup's function), we prove

  (a) F''(s) > 0 for every s >= 2.

Q(s) := (pi sqrt s / 2) F''(s) = int_0^inf |psi|^{s-2} [N1/(4s) - N2^2] du/u^2, where, with psi = E + D,
E = exp(-u^2/2), D_j = d^j D/du^j,
  N1 = u psi psi' - u^2 (psi psi'' - psi'^2) = E [u(1 - 2u^2) D1 - u^4 D0 - u^2 D2] + u [D0 D1 - u D0 D2 + u D1^2],
  N2 = psi log|psi| - u psi'/2 = psi log(1 + D0/E) - (u/2)(D1 + u D0)   (psi > 0)
     = [phi(psi) - phi(E)] - u D1/2,  phi(x) = x log|x|.

alpha-boxes [1/2 + eta_a, 1/2 + eta_b] = [alpha_a, alpha_a + Delta] and s-cells [s_c - h_s, s_c + h_s]. The u-axis:
  [0, U_NEAR]         analytic, from the cumulants (|log(psi/E)| <= eta C_r on a complex disc): >= eta * near;
  [U_NEAR, U1)        "Taylor" cells, U1 = U_TMAX; each cell has a kind: +1 if psi > KAPPA * (variation of psi over
                      the box) > 0, -1 if psi < -that, and 0 otherwise (then the integrand is enclosed directly over
                      cell x box x s-cell, phi(psi) by its hull). In the first box (eta_a = 0) every bound must be
                      proportional to eta, and U1 is the first cell of kind != +1;
  [U1, V_FAR)         crude cells, |D_j| <= eta Lambda_j: >= -eta * crude;
  [V_FAR, inf)        the far lemma: >= -eta * far.
On the Taylor cells of kind +-1, with delta = alpha - alpha_a, tau = s - s_c,
  Q_T(alpha, s) >= Q_T(alpha_a, s_c) - h_s |dQ_T/ds (alpha_a, cell)|
                   + delta [dQ_T/dalpha (alpha_a, s_c) - h_s |d^2 Q_T/ds dalpha (alpha_a, cell)|] + delta^2 R,
R a lower bound for (1/2) d^2 Q_T/dalpha^2 over the box and the s-cell; the alpha-coefficients of D_j come at the
point alpha_a (orders 0, 1) and over the box (order 2), each enclosed over the u-cell by a centered form in u.
The total lower bound is linear in delta after delta^2 R >= delta Delta min(R, 0), so it is checked at both ends.
Large s (s >= S0): analytic, in the variable w = u sqrt(s).

Usage: cvx.py [jobs] [boxes: "i j" range or "i,j,k" list]
"""
import json
import math
import os
import sys
import time
from fractions import Fraction
from multiprocessing import get_context

from flint import arb, arb_series

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import provenance  # noqa: E402
from engine import (HALF, ALPHA_M, ETA_M, ball, Ederivs, mom_D, pcoef, far_Lambda, umax, lmin, lmax,  # noqa: E402
                    check_tiling,
                    theta_range, near_zero_Cr, enc, dec, coeffs)

U_NEAR = arb(5) / 32
U_MOM = arb(3) / 2                 # moment series below, contour above
U_TMAX = arb(12)
V_FAR = 400
RHO = arb("0.8")
S0 = 4096
W_LARGE = 10                       # = U_NEAR sqrt(S0)
S_RATIO = arb("1.08")

# eta-boxes: (num, den) pairs for the endpoints
def _boxes():
    """eta-boxes as pairs of exact endpoints (num, den): [0, 1/8192], then ratio 5/4 up to 1/38"""
    out = [((0, 1), (1, 8192))]
    i = 0
    while True:
        a = (5 ** i, 4 ** i * 8192)
        b = (5 ** (i + 1), 4 ** (i + 1) * 8192)
        if b[0] * 38 >= b[1]:
            out.append((a, (1, 38)))
            return out
        out.append((a, b))
        i += 1


BOXES = _boxes()
check_tiling([(Fraction(*a), Fraction(*b)) for a, b in BOXES], Fraction(0), Fraction(10, 19) - Fraction(1, 2),
             "eta-boxes")    # [0, ETA_M], ETA_M = 10/19 - 1/2
KAPPA = 3                          # Taylor cells need |psi| >= KAPPA * (variation of psi over the box)
M_BOX = 3                          # order of the midpoint expansion for alpha-balls in the contour integral


def frac(t):
    return arb(t[0]) / t[1]


def fmt(x, k=4):
    return f"{float(x.mid()):.{k}g}"


# ---------------------------------------------------------------- grids
def ucells():
    """cut points of [U_NEAR, U_TMAX]: width 1/256 up to 1/2, 1/128 up to 3/2, 1/64 up to 6, 1/32 beyond (exact)."""
    cuts = [U_NEAR]
    v = U_NEAR
    while v < U_TMAX:
        w = arb(1) / 256 if v < arb(1) / 2 else (arb(1) / 128 if v < U_MOM else arb(1) / (64 if v < 6 else 32))
        v = v + w
        cuts.append(v)
    return cuts


def crude_cuts():
    cuts = [U_TMAX]
    v = U_TMAX
    while v < V_FAR:
        v = v + (arb(1) / 4 if v < 20 else (arb(1) / 2 if v < 50 else (arb(1) if v < 100 else arb(4))))
        cuts.append(v)
    return cuts


def scells():
    """s-cells covering [2, S0]: (center, half-width), ratio 1.04 below 3 and S_RATIO above."""
    out = []
    a = arb(2)
    while a < S0:
        r = arb("1.04") if a < 3 else S_RATIO
        b = arb(float((a * r).upper()))
        if b > S0:
            b = arb(S0)
        out.append(((a + b) / 2, (b - a) / 2))
        a = b
    check_tiling([(c - h, c + h) for c, h in out], arb(2), arb(S0), "s-cells")
    return out


# ---------------------------------------------------------------- alpha-coefficients of D_j
def Dc(u, al, k, J, jmin=0):
    """list (index j) of the k-th alpha-coefficient of D_j at u (ball or point) for alpha in al (point or ball)."""
    out = [None] * (J + 1)
    if u.upper() <= U_MOM.upper():
        M = mom_D(u, al, k + 1, J)
        for j in range(jmin, J + 1):
            out[j] = M[j][k]
    else:
        Es = Ederivs(u, J) if k == 0 else None
        for j in range(jmin, J + 1):
            c = pcoef(u, al, k, j) if al.rad() == 0 else pcoef_box(u, al, k, j)
            out[j] = c - Es[j] if k == 0 else c
    return out


def pcoef_box(u, box, k, j, M=M_BOX):
    """k-th alpha-coefficient of psi^(j)(u) valid on the alpha-ball box: expansion at the midpoint c,
    f_k(c + d) = sum_{m=k}^{k+M-1} C(m, k) f_m(c) d^{m-k} + C(k+M, k) f_{k+M}(xi) d^M (only the last term is
    evaluated on the ball, where the contour integral overestimates)."""
    c = arb(box.mid())
    d = arb(0, box.rad())
    acc = arb(0)
    dp = arb(1)
    for m in range(k, k + M):
        acc += math.comb(m, k) * pcoef(u, c, m, j) * dp
        dp = dp * d
    return acc + math.comb(k + M, k) * pcoef(u, box, k + M, j) * dp


def centered(a, b, al, k, J=2):
    """enclosures over the cell [a, b] of the k-th alpha-coefficient of D_j, j = 0..J (centered form in u)"""
    uc = (a + b) / 2
    h = arb(((b - a) / 2).upper())
    P = Dc(uc, al, k, J)
    C = Dc(ball(a, b), al, k, J + 1, 1)
    return [P[j] + arb(0, h) * C[j + 1] for j in range(J + 1)]


def cell_job(args):
    """Taylor data of a cell: alpha-coefficients 0, 1 of D_j at alpha_a and 2 over the box (j = 0..2)"""
    a, b, ea, eb = (dec(t) for t in args)
    al_a = HALF + ea
    box = ball(al_a, HALF + eb)
    c0 = [arb(0)] * 3 if ea == 0 else centered(a, b, al_a, 0)
    c1 = centered(a, b, al_a, 1)
    c2 = centered(a, b, box, 2)
    return [enc(x) for x in c0 + c1 + c2]


NSUB_LAM = 4


def lam_job(args):
    """Lambda_j >= sup over alpha in [1/2, ALPHA_M] of |d D_j/d alpha| on the cell (max over NSUB_LAM sub-boxes),
    so that |D_j(u, 1/2 + eta)| <= eta Lambda_j for 0 < eta <= ETA_M."""
    a, b = dec(args[0]), dec(args[1])
    L = [arb(0)] * 3
    for i in range(NSUB_LAM):
        sub = ball(HALF + ETA_M * i / NSUB_LAM, HALF + ETA_M * (i + 1) / NSUB_LAM)
        c1 = centered(a, b, sub, 1)
        L = [umax(L[j], abs(c1[j])) for j in range(3)]
    return [enc(x) for x in L]


# ---------------------------------------------------------------- the integrand
def q_eval(u, E0, D, s, ds=False, sign=1):
    """|psi|^{s-2}[N1/(4s) - N2^2]/u^2 (ds=False) or its s-derivative (ds=True) where psi has the given sign;
    D = (D0, D1, D2) arb or arb_series in alpha. For psi < 0: N2 = psi log|psi| + E u^2/2 - u D1/2."""
    D0, D1, D2 = D
    psi = E0 + D0
    N1 = E0 * (u * (1 - 2 * u * u) * D1 - u ** 4 * D0 - u * u * D2) + u * (D0 * D1 - u * D0 * D2 + u * D1 * D1)
    if sign > 0:
        N2 = psi * (1 + D0 / E0).log() - (u / 2) * (D1 + u * D0)
        lp = psi.log()
    else:
        lp = (-psi).log()
        N2 = psi * lp + E0 * u * u / 2 - u * D1 / 2
    pw = (lp * (s - 2)).exp()
    br = N1 / (4 * s) - N2 * N2
    if not ds:
        return pw * br / (u * u)
    return pw * (lp * br - N1 / (4 * s * s)) / (u * u)


def phi_hull(x):
    """enclosure of phi(t) = t log|t| over the ball x within [-1/e, 1/e] (phi is decreasing there)"""
    lo, hi = arb(x.lower()), arb(x.upper())
    ie = 1 / arb(1).exp()
    assert -ie < lo and hi < ie
    f = lambda t: arb(0) if t == 0 else t * abs(t).log()
    return ball(f(hi).lower(), f(lo).upper())


def q_direct(u, E0, D, s):
    """enclosure of the integrand over a cell, the alpha-box and the s-ball, when the sign of psi is not known"""
    D0, D1, D2 = D
    psi = E0 + D0
    N1 = E0 * (u * (1 - 2 * u * u) * D1 - u ** 4 * D0 - u * u * D2) + u * (D0 * D1 - u * D0 * D2 + u * D1 * D1)
    N2 = phi_hull(psi) + E0 * u * u / 2 - u * D1 / 2
    m = arb(abs(psi).upper())
    assert m < 1
    pw = ball(0, 1) if s.lower() <= 2 else ball(0, (m.log() * (arb(s.lower()) - 2)).exp().upper())
    return pw * (N1 / (4 * s) - N2 * N2) / (u * u)


# ---------------------------------------------------------------- crude cells and far part
def crude_cell(u, w, L, s_lo, eb, with_pw=True):
    """B with |int over the cell of the integrand| <= eta B for eta in (0, eb] (|D_j| <= eta L_j), s >= s_lo >= 2;
    returns (B, sup |psi| on the cell)."""
    L0, L1, L2 = L
    E = Ederivs(u, 0)[0]
    aE = arb(abs(E).upper())
    n1 = aE * (abs(u * (1 - 2 * u * u)) * L1 + u ** 4 * L0 + u * u * L2) + eb * u * (L0 * L1 + u * L0 * L2 + u * L1 * L1)
    d = eb * L0
    if E.lower() > d.upper():
        # |phi(psi) - phi(E)| <= |D0| sup |phi'| on [E - d, 1], |phi'(t)| = |log t + 1| <= |log t| + 1
        lo = arb(E.lower()) - d
        n2 = L0 * (abs(lo.log()) + 1) + u * L1 / 2
        sq = eb * n2 * n2                                  # N2^2 <= eta^2 n2^2 <= eta eb n2^2
    else:
        # psi, E in [-1, 1] with |psi - E| <= d < e^-2 (audit, round 6): |phi(psi) - phi(E)| <= d log(2/d)
        # <= 2 d log(1/d) (same sign: |phi(x) - phi(y)| <= h(|x - y|), h(t) = t log(1/t); opposite signs: concavity
        # of h); with d = eta L0,
        # eta (2 L0 log(1/(eta L0)) + u L1/2)^2 is increasing in eta while eta L0 <= e^{-2}
        assert d < (-arb(2)).exp()
        n2 = 2 * L0 * (-(d.log())) + u * L1 / 2
        sq = eb * n2 * n2
    psi_up = aE + eb * L0
    if with_pw and psi_up.upper() < 1:
        pw = (arb(psi_up.upper()).log() * (s_lo - 2)).exp()
    else:
        pw = arb(1)
    return arb((w * pw * (n1 / (4 * s_lo) + sq) / (u.lower() ** 2)).upper()), arb(psi_up.upper())


def far_part(s_lo, eb):
    """B with |int_{V_FAR}^inf integrand| <= eta B for eta in (0, eb], s >= s_lo >= 2 (|psi| <= D_V there).
    Lambda_j(v) := sup |d psi^(j)/d alpha| <= c_j (log v)/v^{1+j} for v >= V_FAR (engine.far_Lambda, lam = v/2,
    1 + log(v/2) <= 1.08 log v). E(v) < e^{-1250}. |N1| <= eta^2 (c0 c1 + c0 c2 + c1^2)(log v)^2 v^{-2} + (E terms),
    |N2| <= 2 D log(1/D) + v |D1|/2 with D = eta c0 (log v)/v, log(1/D) <= log(1/eta) + kappa + log v,
    kappa = -log(c0 log V); int_V^inf (log v)^k v^{-m} dv = Gamma(k + 1, (m - 1) log V)/(m - 1)^{k + 1}.
    Returns (B, an upper bound for |psi| on [V_FAR, inf))."""
    V = arb(V_FAR)
    c = []
    for j in range(3):
        (U0, U1, W0, W1), LV = far_Lambda(V_FAR, j)
        lam0 = V / 2
        c.append((umax(U0, U1) + (W0 + W1) / lam0 ** 2) * arb("1.08") * 2 ** (1 + j))
    lv = V.log()

    def I(k, m):
        return ((m - 1) * lv).gamma_upper(k + 1) / arb(m - 1) ** (k + 1)
    t1 = eb * (c[0] * c[1] + c[0] * c[2] + c[1] ** 2) * I(2, 4) + arb("1e-400")
    kappa = -(c[0] * lv).log()
    a0 = 2 * c[0] * ((1 / eb).log() + kappa) + c[1] / 2
    a1 = 2 * c[0]
    # monotonicity in eta of eta n2^2 needs log(1/D) >= 2 at v = V, eta = eb
    assert (1 / eb).log() + kappa + lv >= 2 and a0 + a1 * lv > 0
    t2 = eb * (a0 * a0 * I(2, 4) + 2 * a0 * a1 * I(3, 4) + a1 * a1 * I(4, 4))
    D_V = eb * c[0] * lv / V + arb("1e-500")
    assert D_V < (-arb(2)).exp()
    pw = (D_V.log() * (s_lo - 2)).exp()
    return arb((pw * (t1 / (4 * s_lo) + t2)).upper()), arb(D_V.upper())


# ---------------------------------------------------------------- near zero
def near_consts(eb):
    th_lo, th_hi = theta_range(HALF + eb)
    Cr, _ = near_zero_Cr(RHO, HALF + eb)
    tha = umax(abs(th_lo), abs(th_hi))
    return th_lo, tha, Cr


def near_part(s, eb, consts, nsub=200):
    """L with int_0^{U_NEAR} integrand >= eta L for all eta in (0, eb] and s in the ball s. With r = log(psi/E),
    |r| <= eta C_r on |u| <= rho, r = -theta u^4/8 + R, |R| <= eta C_r x^3/(1 - x), x = u^2/rho^2:
      N1/psi^2 = u r' - u^2 r'' >= eta u^4 [th_lo - (8 C_r/rho^4) g1(x)],  g1 = (1 - x)^{-3} - 1,
      |N2|/psi = |r - u r'/2| <= eta u^4 [tha/8 + (C_r u^2/rho^6)((1 - x)^{-2} + (1 - x)^{-1})],
      E^s exp(s eb rlo) <= psi^s <= E^s exp(s eb max(0, rup)), rup = -th_lo u^4/8 + C_r x^3/(1-x), rlo = -tha u^4/8 - ..."""
    th_lo, tha, Cr = consts
    eb = arb(eb)
    L = arb(0)
    r2 = RHO * RHO
    for i in range(nsub):
        a, b = U_NEAR * i / nsub, U_NEAR * (i + 1) / nsub
        u = ball(a, b)
        u2 = u * u
        x = u2 / r2
        g1 = x * (3 - 3 * x + x * x) / (1 - x) ** 3
        pos = u2 * (th_lo - 8 * Cr / r2 ** 2 * g1)                 # (N1/psi^2)/(eta u^2) >= pos
        k2 = 1 / (1 - x) ** 2 + 1 / (1 - x)
        neg = u2 ** 3 * (tha / 8 + Cr * u2 / r2 ** 3 * k2) ** 2    # N2^2/(psi^2 eta^2 u^2) <= neg
        R3 = Cr * x ** 3 / (1 - x)
        rup = -th_lo * u2 * u2 / 8 + R3
        rlo = -(tha * u2 * u2 / 8 + R3)
        Es = (-s * u2 / 2).exp()
        hi = Es * (s * eb * rup).exp() if rup.upper() > 0 else Es
        hi = arb(hi.upper())
        lo = lmax(Es * (s * eb * rlo).exp(), 0)
        ps = ball(lo, hi)
        term = ps * pos / (4 * s) - eb * ps * neg
        L += (b - a) * term
    return arb(L.lower())


def near_large(eb, consts, nsub=400):
    """(P, corr) with s^{5/2} int_0^{U_NEAR} integrand >= eta (P - corr) for all s >= S0, eta in (0, eb]:
    u = w/sqrt(s), sigma = 1/s in [0, 1/S0]; the positive part on w <= W_LARGE (u <= U_NEAR), pos >= 0 on [0, U_NEAR]
    (dropped beyond), and the negative part over all of [0, U_NEAR] with psi^s <= exp(-c s u^2/2)."""
    th_lo, tha, Cr = consts
    eb = arb(eb)
    r2 = RHO * RHO
    sig = ball(0, arb(1) / S0)
    xU = U_NEAR ** 2 / r2
    assert th_lo - 8 * Cr / r2 ** 2 * (xU * (3 - 3 * xU + xU * xU) / (1 - xU) ** 3) > 0
    P = arb(0)
    for i in range(nsub):
        a, b = arb(W_LARGE) * i / nsub, arb(W_LARGE) * (i + 1) / nsub
        w = ball(a, b)
        w2 = w * w
        x = w2 * sig / r2
        g1 = x * (3 - 3 * x + x * x) / (1 - x) ** 3
        posw = w2 * (th_lo - 8 * Cr / r2 ** 2 * g1)               # pos = sigma posw
        y = w2 * sig / 2
        lo1 = (-(w2 / 2) * (1 + y / (2 * (1 - y)))).exp()        # (1 - u^2/2)^s
        lo2 = (-w2 / 2 + eb * (-tha * w2 * w2 * sig / 8 - Cr * w2 ** 3 * sig * sig / r2 ** 3 / (1 - x))).exp()
        lo = lmax(lo1, lo2, 0)
        P += (b - a) * lo * posw / 4
    # negative part: psi^s <= E^s exp(s eb Cr u^6/(rho^6 (1 - x))) <= exp(-c s u^2/2), c = 1 - 2 eb Cr U^4/(rho^6(1-xU))
    cc = 1 - 2 * eb * Cr * U_NEAR ** 4 / (r2 ** 3 * (1 - xU))
    assert cc > 0
    K = (tha / 8 + Cr * U_NEAR ** 2 / r2 ** 3 * (1 / (1 - xU) ** 2 + 1 / (1 - xU))) ** 2
    corr = eb * K * cc ** arb("-3.5") * 15 * (arb.pi() / 2).sqrt() / S0
    return arb(P.lower()), arb(corr.upper())


# ---------------------------------------------------------------- per-box evaluation
G = {}          # data shared with the s-cell workers (fork)


def scell_job(idx):
    sc, hs = G["scells"][idx]
    sb = ball(sc - hs, sc + hs)
    Dl = G["Delta"]
    V = A = R = S = B = Vd = arb(0)
    for (a, b, c0, c1, c2, kind) in G["tcells"]:
        u = ball(a, b)
        w = b - a
        E0 = Ederivs(u, 0)[0]
        Db = [c0[j] + ball(0, Dl) * c1[j] + ball(0, Dl * Dl) * c2[j] for j in range(3)]
        if kind == 0:
            Vd += w * arb(q_direct(u, E0, Db, sb).lower())
            continue
        Da = [arb_series([c0[j], c1[j]], 2) for j in range(3)]
        q = coeffs(q_eval(u, E0, Da, sc, sign=kind), 2)
        qs = coeffs(q_eval(u, E0, Da, sb, ds=True, sign=kind), 2)
        Dbs = [arb_series([Db[j], c1[j] + ball(0, Dl) * 2 * c2[j], c2[j]], 3) for j in range(3)]
        R += w * coeffs(q_eval(u, E0, Dbs, sb, sign=kind), 3)[2]
        V += w * q[0]
        A += w * q[1]
        S += w * qs[0]
        B += w * qs[1]
    eb = G["eb"]
    crude = arb(0)
    for (u, w, L) in G["ccells"]:
        crude += crude_cell(u, w, L, arb(sb.lower()), eb)[0]
    far = far_part(arb(sb.lower()), eb)[0]
    near = near_part(sb, eb, G["near"])
    K = near - crude - far
    V0 = arb(V.lower()) - hs * arb(abs(S).upper()) + Vd
    A0 = arb(A.lower()) - hs * arb(abs(B).upper())
    Rm = lmin(R, 0)
    ea = G["ea"]
    lb_a = V0 + ea * K
    lb_b = V0 + Dl * (A0 + Dl * Rm) + (ea + Dl) * K
    return (idx, enc(lb_a), enc(lb_b), [enc(x) for x in (V, Vd, A, R, S, B, near, crude, far)])


def run_box(ib, pool, lam, log):
    """Taylor data on the cells of [U_NEAR, U_TMAX]; each cell is of kind +1 (psi > 0 at alpha_a and on the box),
    -1 (psi < 0) or 0 (direct enclosure). In the first box (eta_a = 0), where all bounds must be proportional to
    eta, the cells after the first one of kind != +1 are crude cells instead."""
    ea, eb = frac(BOXES[ib][0]), frac(BOXES[ib][1])
    Dl = eb - ea
    t0 = time.time()
    cuts = ucells()
    args = [(enc(cuts[i]), enc(cuts[i + 1]), enc(ea), enc(eb)) for i in range(len(cuts) - 1)]
    data = pool.map(cell_job, args, chunksize=4)
    tcells = []
    U1 = cuts[-1]
    for i, d in enumerate(data):
        a, b = cuts[i], cuts[i + 1]
        x = [dec(t) for t in d]
        c0, c1, c2 = x[0:3], x[3:6], x[6:9]
        E0 = Ederivs(ball(a, b), 0)[0]
        D0box = c0[0] + ball(0, Dl) * c1[0] + ball(0, Dl * Dl) * c2[0]
        pa, pb = E0 + c0[0], E0 + D0box
        var = KAPPA * Dl * arb(abs(c1[0] + ball(0, Dl) * 2 * c2[0]).upper())
        if pa.lower() > 0 and pb.lower() > var and (1 + D0box / E0).lower() > 0:
            kind = 1
        elif pa.upper() < 0 and pb.upper() < -var:
            kind = -1
        else:
            kind = 0
        if ea == 0 and kind != 1:
            U1 = a
            break
        tcells.append((a, b, c0, c1, c2, kind))
    ccells = crude_select(lam, tcells, U1)          # [U1, V_FAR], by the exact cuts
    nk = {k: sum(1 for t in tcells if t[5] == k) for k in (1, 0, -1)}
    first = {k: next((fmt(t[0]) for t in tcells if t[5] == k), "-") for k in (0, -1)}
    log(f"box {ib}: eta in [{fmt(ea)}, {fmt(eb)}]  cells psi>0: {nk[1]}, direct: {nk[0]} (from {first[0]}), "
        f"psi<0: {nk[-1]} (from {first[-1]}), up to {fmt(U1)}; crude cells {len(ccells)}  ({time.time() - t0:.0f}s)")
    consts = near_consts(eb)
    G.update(dict(tcells=tcells, ccells=ccells, eb=eb, ea=ea, Delta=Dl, near=consts, scells=scells()))
    return tcells, ccells, consts


def lam_table(pool):
    cuts = ucells() + crude_cuts()[1:]
    args = [(enc(cuts[i]), enc(cuts[i + 1])) for i in range(len(cuts) - 1)]
    data = pool.map(lam_job, args, chunksize=4)
    return [(ball(cuts[i], cuts[i + 1]), cuts[i + 1] - cuts[i], [dec(t) for t in d]) for i, d in enumerate(data)]


def crude_select(lam, tcells, U1):
    """the cells of the table that lie in [U1, V_FAR] (the crude cells), selected by the exact cuts. Raises unless
    the cuts of the table tile [U_NEAR, V_FAR] exactly, each entry of the table is the ball of its cell with the
    exact width, the Taylor cells tile [U_NEAR, U1] exactly and U1 is a cut of the table. (The ball of a cell is
    wider than the cell, since ball() rounds the radius up, so its ends cannot be used to select cells.)"""
    cuts = ucells() + crude_cuts()[1:]
    if not (all(c.is_exact() for c in cuts) and cuts[0] == U_NEAR and cuts[-1] == V_FAR
            and all(cuts[i] < cuts[i + 1] for i in range(len(cuts) - 1)) and len(lam) == len(cuts) - 1):
        raise RuntimeError("crude_select: the cuts of the table do not tile [U_NEAR, V_FAR]")
    for i, (u, w, L) in enumerate(lam):
        if not (w == cuts[i + 1] - cuts[i] and u.lower() <= cuts[i] and u.upper() >= cuts[i + 1]):
            raise RuntimeError(f"crude_select: entry {i} of the table is not its cell")
    ends = [U_NEAR] + [x for t in tcells for x in (t[0], t[1])] + [U1]
    if not all(ends[2 * k] == ends[2 * k + 1] for k in range(len(ends) // 2)):
        raise RuntimeError("crude_select: the Taylor cells do not tile [U_NEAR, U1]")
    i1 = [i for i, c in enumerate(cuts) if c == U1]
    if len(i1) != 1:
        raise RuntimeError("crude_select: U1 is not a cut of the table")
    return lam[i1[0]:]


def large_s(lam, eb, consts, log):
    """s >= S0: s^{5/2} Q/eta >= P - corr - S0^{5/2} psimax^{S0 - 2} B_abs (s^{5/2} psimax^{s-2} decreasing)."""
    P, corr = near_large(eb, consts)
    Babs = arb(0)
    pmax = arb(0)
    for (u, w, L) in lam:
        b, p = crude_cell(u, w, L, arb(2), eb, with_pw=False)
        Babs += b
        pmax = umax(pmax, p)
    fb, Dv = far_part(arb(2), eb)
    Babs += fb
    pmax = umax(pmax, Dv + arb("1e-500"))
    assert pmax < 1 and arb(5) / (2 * S0) < -pmax.log()
    outer = arb(S0) ** arb("2.5") * (pmax.log() * (S0 - 2)).exp() * Babs
    m = P - corr - outer
    log(f"  s >= {S0}: s^2.5 Q/eta >= {fmt(P)} - {fmt(corr)} - {outer.str(3)} = {fmt(m)}  (sup|psi| on u >= U_NEAR "
        f"<= {fmt(pmax, 6)})")
    return m


def down(x, k=8):
    """a decimal string <= every point of the ball x, with k significant digits"""
    m, e = x.lower().man_exp()
    f = Fraction(int(m)) * Fraction(2) ** int(e)
    if f == 0:
        return "0"
    sh = k - 1 - math.floor(math.log10(abs(f)))
    q = math.floor(f * Fraction(10) ** sh)
    return str(Fraction(q) / Fraction(10) ** sh) if sh <= 0 else f"{q}e-{sh}"


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    cells = {}                     # box -> [[s_lo, s_hi, lower bound of Q/eta on the cell and the box], ...]
    if len(sys.argv) > 2:          # a range "i j" or a list "i,j,k"
        blist = ([int(x) for x in sys.argv[2].split(",")] if "," in sys.argv[2]
                 else list(range(int(sys.argv[2]), int(sys.argv[3]) + 1)))
    else:
        blist = list(range(len(BOXES)))

    def log(msg):
        print(msg, flush=True)
    log(provenance.header())
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "rig", "cvx_a_cells.json")
    if blist == list(range(len(BOXES))) and os.path.exists(out):
        os.remove(out)             # a run of all boxes that fails must not leave the cells of an earlier run
    ctx = get_context("fork")
    t0 = time.time()
    log(f"cvx (a): F'' > 0 on [2, inf) for eta = alpha - 1/2 in boxes {blist} of "
        + ", ".join(f"[{a[0]}/{a[1]}, {b[0]}/{b[1]}]" for a, b in BOXES))
    with ctx.Pool(jobs) as pool:
        lam = lam_table(pool)
    log(f"Lambda table: {len(lam)} cells on [{fmt(U_NEAR)}, {V_FAR}] ({time.time() - t0:.0f}s)")
    fail = False
    for ib in blist:
        with ctx.Pool(jobs) as pool:
            tcells, ccells, consts = run_box(ib, pool, lam, log)
        tb = time.time()
        with ctx.Pool(jobs) as pool:
            res = pool.map(scell_job, range(len(G["scells"])), chunksize=1)
        bmin = None
        ea, eb = G["ea"], G["eb"]
        for (idx, la, lb, parts) in res:
            la, lb = dec(la), dec(lb)
            sc, hs = G["scells"][idx]
            # the bound is linear in eta, so it suffices that it is positive at both ends of the box
            # for ea = 0 the slope lb/eb is used, which needs the bound at eta = 0 to be exactly 0 (it is: every
            # order-0 term vanishes exactly at alpha = 1/2); checked, not assumed
            ok = lb > 0 and (la == 0 if ea == 0 else la > 0)
            m = (lb / eb).lower() if ea == 0 else lmin(la / ea, lb / eb)   # exact
            mm = (m * (sc - hs) ** arb("2.5")).lower()
            cells.setdefault(ib, []).append([float((sc - hs).mid()), float((sc + hs).mid()), down(m)])
            line = (f"  s in [{fmt(sc - hs, 6)}, {fmt(sc + hs, 6)}]: Q/eta >= {fmt(m)}  (s^2.5 Q/eta >= {fmt(mm)})  "
                    f"{'ok' if ok else 'FAIL'}")
            if not ok or idx % 8 == 0:
                log(line + "   [V Vd A R S B near crude far] " + " ".join(fmt(dec(t), 3) for t in parts))
            if bmin is None or mm < bmin:
                bmin = mm
            fail = fail or not ok
        log(f"  box {ib}: min over s in [2, {S0}] of s^2.5 Q/eta >= {fmt(bmin)} ({time.time() - tb:.0f}s)")
        m = large_s(lam, eb, consts, log)
        cells[ib].append([float(S0), "inf", down(m)])
        fail = fail or not m > 0
    full = blist == list(range(len(BOXES)))
    log(f"result: {'FAIL' if fail else 'all boxes certified' if full else 'the boxes of this run certified, not all boxes'}"
        f" ({time.time() - t0:.0f}s)")
    if not fail and full:
        with open(out, "w") as f:
            json.dump({"boxes": [[f"{a[0]}/{a[1]}", f"{b[0]}/{b[1]}"] for a, b in BOXES],
                       "note": "per box, the s-cells [s_lo, s_hi] (floats, labels only) and a lower bound of Q(s)/eta "
                               "valid on the cell for every eta in the box, Q = (pi sqrt(s)/2) F''; the last entry "
                               "[S0, inf, m] is the large-s bound s^2.5 Q/eta >= m for s >= S0",
                       "cells": {str(k): v for k, v in cells.items()}}, f, indent=0)
        log(f"wrote {os.path.normpath(out)}")
        log(provenance.file_line("output", out))
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
