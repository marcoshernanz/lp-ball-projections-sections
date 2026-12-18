"""Dimension 5: the neighbourhood of d_5 = (1,1,1,1,1)/sqrt5, uniformly for alpha = 1/q in boxes (python-flint).

The same argument as dball.py and dball4.py, with five coordinates. For a unit vector u orthogonal to d = d_5 let
a(s) = cos(s) d + sin(s) u and f(s) = M(a(s)), M(a) = (2/pi) int_0^inf (1 - prod_k psi(a_k t)) dt/t^2. Then
    f'(0) = 0,  f''(0) = lam,  f'''(0) = K3 p3(u),  p3(u) = sum_k u_k^3 in [-3/sqrt20, 3/sqrt20],
    f''''(s) = D^4M(a)[a'^4] + 2 D^2M(a)[a', a'] + M(a) >= -|D^4M(a)[a'^4]| + m1/sqrt5,
where, substituting t = sqrt5 w,
    lam = -(2 sqrt5/pi) I1 - (2/(pi sqrt5)) I0,     K3 = -(10/pi) I3,
    I1 = int_0^inf (psi'' psi^4 - psi'^2 psi^3) dw,
    I3 = int_0^inf w (psi''' psi^4 - 3 psi'' psi' psi^3 + 2 psi'^3 psi^2) dw,
    I0 = int_0^inf (1 - psi^5) dw/w^2,     M(d) = 2 I0/(pi sqrt5).
(The maximum of |sum u_k^3| over unit u with sum u_k = 0 is 3/sqrt20, at the permutations of +-(4,-1,-1,-1,-1)/sqrt20:
a stationary point takes at most two values, m times and 5 - m times, and then |p3| = |5 - 2m|/sqrt(5m(5 - m)).)
With |D^4M(a)[v^4]| <= C4 for a within angle s0 of d, for 0 <= s <= s0
    f(s) - f(0) >= s^2 G(s0),   G(s0) = lam/2 - |K3| s0/(4 sqrt5) - (C4 - m1/sqrt5)_+ s0^2/24.
|D^4M(a)[v^4]| <= (2/pi) sum_beta 4!/beta! |v^beta| J_beta over the 70 multi-indices beta in N^5 with |beta| = 4, where
J_beta = int t^2 prod_k Pbar_{beta_k}(abar_k t) dt with the lower bounds for the sorted coordinates of a at angle <= s0
from d (the i-th smallest coordinate of u is >= -sqrt((5-i)/(5i)), and a_(5) >= 1/sqrt5):
    (cos(s0) - sin(s0) sqrt((5-i)/i))/sqrt5  (i = 1, ..., 4),  1/sqrt5.
Grouping beta by type (its decreasing rearrangement: 4, 31, 22, 211, 1111), with J_T the maximum of J_beta over the
type T, the sum is at most C4 pi/2 = sum_T c_T J_T m_T(x), x = |v|, c_T = 1, 4, 6, 12, 24 and m_T the monomial
symmetric sums; see type_bound for the bound of its maximum over x >= 0 with |x| = 1.
Taylor models in alpha, quadrature, majorants and tails as in dball.py (the tails beyond U decay like
w^{-(5p-3)}); on [0, 1/8], (1 - psi^5)/w^2 = 5v - 10w^2 v^2 + 10w^4 v^3 - 5w^6 v^4 + w^8 v^5 with v = (1 - psi)/w^2,
increasing in 1 - psi.

Usage: dball5.py [jobs] [first last]   (boxes [2k/1024, (2k+2)/1024] for 2k = 538, ..., 726, i.e. q in [1.407, 1.904])
Output: one JSON line per box on stdout.
"""
import json
import math
import sys
import time
from multiprocessing import get_context

from flint import arb

import dball
import engine
from dball import TM, Crude, point_data, cells, jmul, jadd, jscale, mmul, madd, poly_int, pmul, ball, PI, U, U0
from dball import envelope_tables, riemann_sums, pos_part
import provenance  # noqa: E402

engine.set_moment_range(arb(728) / 1024)
S0S = [arb(k) / 100 for k in range(22, 3, -1)]
S5 = arb(5).sqrt()
KMAX = 726


def tails5(cr):
    """bounds for |int_U^inf F| (F of I1, I3) and |int_U^inf psi^5/w^2|"""
    C, p, Uu = cr.C, cr.p, arb(U)
    f = Uu ** (4 - 5 * p) / (5 * p - 4)
    t1 = (C[2] * C[0] ** 4 + C[1] ** 2 * C[0] ** 3) * f
    t3 = (C[3] * C[0] ** 4 + 3 * C[2] * C[1] * C[0] ** 3 + 2 * C[1] ** 3 * C[0] ** 2) * f
    t0 = C[0] ** 5 * f
    return [arb(abs(t).upper()) for t in (t1, t3, t0)]


def i0_head5(cr):
    """enclosure of int_0^U0 (1 - psi^5)/w^2 over the box: with e = 1 - psi = w^2 v,
    (1 - psi^5)/w^2 = 5v - 10w^2 v^2 + 10w^4 v^3 - 5w^6 v^4 + w^8 v^5 is increasing in e on [0, 1]"""
    vals = []
    for hi in (False, True):
        v = [arb(1) / 2, arb(0), -cr.m4 / 24] + ([arb(0), cr.m6 / 720] if hi else [])
        v2 = pmul(v, v)
        v3 = pmul(v2, v)
        v4 = pmul(v3, v)
        v5 = pmul(v4, v)
        g = [arb(0)] * (len(v5) + 8)
        for k, c in enumerate(v):
            g[k] += 5 * c
        for k, c in enumerate(v2):
            g[k + 2] -= 10 * c
        for k, c in enumerate(v3):
            g[k + 4] += 10 * c
        for k, c in enumerate(v4):
            g[k + 6] -= 5 * c
        for k, c in enumerate(v5):
            g[k + 8] += c
        vals.append(poly_int(g, U0))
    return ball(vals[0].lower(), vals[1].upper())


def type_bound(J):
    """an upper bound for max sum_T c_T J_T m_T(x) over x >= 0 in R^5 with sum x_k^2 = 1 (J = [J_4, J_31, J_22, J_211,
    J_1111]). For any Jt >= 0, with D_T = (J_T - Jt)_+ we have J_T <= Jt + D_T, and sum_T c_T m_T = (sum x_k)^4 <= 25;
    with y = sqrt(p4), p4 = sum x_k^4 in [1/5, 1]:
        m_4 = y^2,  m_31 = sum x_k^3 (S - x_k) <= sqrt5 y - y^2  (S = sum x_k <= sqrt5, sum x_k^3 <= sqrt(p4)),
        m_22 = (1 - p4)/2,  m_211 = sum_k x_k^2 e2(x without x_k) <= (3/2)(1 - p4)  (e2(z) <= (3/2) |z|^2 for z in R^4),
        m_1111 = e4(x) <= 5 (S/5)^4 <= 1/5  (Maclaurin),
    so the sum is at most f(y) = a y^2 + b y + c with a = D_4 - 4 D_31 - 3 D_22 - 18 D_211, b = 4 sqrt5 D_31,
    c = 25 Jt + 3 D_22 + 18 D_211 + (24/5) D_1111, and max f over [1/sqrt5, 1] is at most c - b^2/(4a) if a < 0 (decided
    in ball arithmetic), else max(f(1/sqrt5), f(1)) with a replaced by an upper bound of max(a, 0). We take the smallest bound over Jt in {0} and the J_T."""
    best = None
    for Jt in [arb(0)] + J:
        D = [pos_part(x - Jt) for x in J]
        a = D[0] - 4 * D[1] - 3 * D[2] - 18 * D[3]
        b = 4 * S5 * D[1]
        c = 25 * Jt + 3 * D[2] + 18 * D[3] + arb(24) / 5 * D[4]
        if a < 0:                         # certainly negative: the value at the vertex bounds f on the whole line
            v = c - b * b / (4 * a)
        else:                             # otherwise f(y) <= a+ y^2 + b y + c with a+ >= max(a, 0), which is convex
            ap, y0 = pos_part(a), 1 / S5
            v = engine.umax(ap * y0 * y0 + b * y0 + c, ap + b + c)
        v = arb(v.upper())
        if best is None or v.upper() < best.upper():
            best = v
    return best


def p5(x):
    x2 = jmul(x, x)
    return jmul(jmul(x2, x2), x)


def omega_for(k2):
    """the angle of the contour ray: pi/8 while p <= 1/(1 - 664/1024) = 2.85 (p pi/8 <= 1.12), pi/10 beyond
    (p <= 3.46 for alpha <= 728/1024, p pi/10 <= 1.09)"""
    return arb.pi() / 8 if k2 + 2 <= 664 else arb.pi() / 10


def run_box(k2):
    t0 = time.time()
    om = omega_for(k2)
    engine.set_contour(om)
    dball.OMEGA, dball.SINW = om, om.sin()
    lo, hi = arb(k2) / 1024, arb(k2 + 2) / 1024
    ac = arb(k2 + 1) / 1024
    dball.R = arb(1) / 1024
    dball.DEL = arb(0, dball.R)
    dball.DEL2 = arb(0, dball.R * dball.R)
    box = ball(lo, hi)
    cr = Crude(box)
    I1, I3, I0 = TM(0), TM(0), TM(0)
    err = [arb(0)] * 3
    env = []
    for (w, h) in cells():
        T = point_data(w, ac, box)
        P = [[T[m], T[m + 1], T[m + 2] * (arb(1) / 2)] for m in range(4)]
        P0, P1, P2, P3 = P
        P00 = jmul(P0, P0)
        P000 = jmul(P00, P0)
        P0000 = jmul(P000, P0)
        F1 = jadd(jmul(P2, P0000), jscale(jmul(jmul(P1, P1), P000), -1))
        G3 = jadd(jmul(P3, P0000), jscale(jmul(jmul(P2, P1), P000), -3), jscale(jmul(jmul(jmul(P1, P1), P1), P00), 2))
        F3 = jmul([TM(w), TM(1), TM(0)], G3)
        quad = lambda F: F[0] * (2 * h) + F[2] * (2 * h ** 3 / 3)
        I1 = I1 + quad(F1)
        I3 = I3 + quad(F3)
        wl, wh = w - h, w + h
        cm = [cr.psi(j, wl) for j in range(10)]
        Mj = [[cm[m + i] / math.factorial(i) for i in range(5)] for m in range(4)]
        M00 = mmul(Mj[0], Mj[0])
        M000 = mmul(M00, Mj[0])
        M0000 = mmul(M000, Mj[0])
        M1 = madd(mmul(Mj[2], M0000), mmul(mmul(Mj[1], Mj[1]), M000))
        G = madd(mmul(Mj[3], M0000), [3 * x for x in mmul(mmul(Mj[2], Mj[1]), M000)],
                 [2 * x for x in mmul(mmul(mmul(Mj[1], Mj[1]), Mj[1]), M00)])
        M3 = mmul([arb(wh.upper()), arb(1), arb(0), arb(0), arb(0)], G)
        fe = lambda Mx: arb(0, (h ** 5 / 60 * 24 * Mx[4]).upper())
        err[0] += fe(M1)
        err[1] += fe(M3)
        if wl >= U0:
            W = [TM(1 / w ** 2), TM(-2 / w ** 3), TM(3 / w ** 4)]
            F0 = jmul(jadd([TM(1), TM(0), TM(0)], jscale(p5(P0), -1)), W)
            I0 = I0 + quad(F0)
            quint = mmul(M0000, Mj[0])
            M0 = mmul([arb(2)] + quint[1:], [arb(((i + 1) / wl ** (i + 2)).upper()) for i in range(5)])
            err[2] += fe(M0)
        e = []
        for j in range(5):
            v = abs(T[j].rng()).upper() + (h * abs(T[j + 1].rng())).upper() + (h * h / 2 * cm[j + 2]).upper()
            e.append(arb(v.upper()))
        env.append((wl, wh, e))
    t1, t3, t0b = tails5(cr)
    I1 = I1 + arb(0, (err[0] + t1).upper())
    I3 = I3 + arb(0, (err[1] + t3).upper())
    I0 = I0 + i0_head5(cr) + 1 / arb(U) + arb(0, (err[2] + t0b).upper())
    lam = I1 * (-2 * S5 / PI) + I0 * (-2 / (PI * S5))
    K3 = I3 * (-10 / PI)
    Md = I0 * (2 / (PI * S5))
    lam_r, K3_r, Md_r = lam.rng(), K3.rng(), Md.rng()
    # nonincreasing envelopes
    cuts, tab = envelope_tables(env, cr)

    betas = [(i, j, k, l, 4 - i - j - k - l) for i in range(5) for j in range(5 - i) for k in range(5 - i - j)
             for l in range(5 - i - j - k)]
    assert len(betas) == 70
    out = {"k2": k2, "alpha": [float(lo.lower()), float(hi.upper())],
           "q": [float((1 / hi).lower()), float((1 / lo).upper())],
           "lam": [float(lam_r.lower()), float(lam_r.upper())], "lam_mid": float(lam.a.mid()),
           "K3": [float(K3_r.lower()), float(K3_r.upper())], "Md": [float(Md_r.lower()), float(Md_r.upper())],
           "m1_lo": float(cr.m1_lo.lower())}
    lam_lo = arb(lam_r.lower())
    K3_hi = arb(abs(K3_r).upper())
    best = None
    if lam_lo > 0:
        for s0 in S0S:
            cs, sn = s0.cos(), s0.sin()
            ab = [(cs - sn * (arb(5 - i) / i).sqrt()) / S5 for i in range(1, 5)] + [1 / S5]
            ab = [arb(x.lower()) for x in ab]
            fl = [math.nextafter(float(x.lower()), -math.inf) for x in ab]
            dt = 1 / 128.0
            tmax = U / fl[0]
            nt = int(math.ceil(tmax / dt))        # where the sum ends (any nt >= 1 gives a valid bound)
            JT = {}
            for b, tot in zip(betas, riemann_sums(cuts, tab, ab, betas, nt)):
                T_ = arb(nt) * dt
                tail = arb(1)
                for kk in range(5):
                    tail *= cr.C[b[kk]] * ab[kk] ** (-(cr.p - 1 + b[kk]))
                tail *= T_ ** (4 - 5 * cr.p) / (5 * cr.p - 4)       # int_T^inf t^2 t^{1-5p} dt
                Jb = arb((tot + arb(abs(tail).upper())).upper())
                t = tuple(sorted((x for x in b if x), reverse=True))
                JT[t] = engine.umax(JT.get(t, arb(0)), Jb)
            J = [JT[(4,)], JT[(3, 1)], JT[(2, 2)], JT[(2, 1, 1)], JT[(1, 1, 1, 1)]]
            C4 = 2 / PI * type_bound(J)
            G = lam_lo / 2 - K3_hi * s0 / (4 * S5) - pos_part(C4 - cr.m1_lo / S5) * s0 ** 2 / 24
            if G > 0:
                best = {"s0": float(s0.mid()), "G": float(G.lower()), "C4": float(C4.upper()), "abar": fl, "nt": nt,
                        "J": [float(x.upper()) for x in J]}
                break
    out["ball"] = best
    out["omega"] = "pi/8" if k2 + 2 <= 664 else "pi/10"
    out["time"] = round(time.time() - t0, 1)
    return out


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ks = list(range(538, KMAX + 1, 2))
    if len(sys.argv) > 3:
        ks = [k for k in ks if int(sys.argv[2]) <= k <= int(sys.argv[3])]
    with get_context("spawn").Pool(jobs) as pool:
        for out in pool.imap(run_box, ks):
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    print(provenance.header(), flush=True)
    main()
