"""Dimension 4: the neighbourhood of d_4 = (1,1,1,1)/2, uniformly for alpha = 1/q in boxes (python-flint).

The same argument as dball.py, with four coordinates. For a unit vector u orthogonal to d = d_4 let
a(s) = cos(s) d + sin(s) u and f(s) = M(a(s)), M(a) = (2/pi) int_0^inf (1 - prod_k psi(a_k t)) dt/t^2. Then
    f'(0) = 0,  f''(0) = lam,  f'''(0) = K3 p3(u),  p3(u) = sum_k u_k^3 in [-1/sqrt3, 1/sqrt3],
    f''''(s) = D^4M(a)[a'^4] + 2 D^2M(a)[a', a'] + M(a) >= -|D^4M(a)[a'^4]| + m1/2,
where, substituting t = 2w,
    lam = -(4/pi) I1 - (1/pi) I0,     K3 = -(8/pi) I3,
    I1 = int_0^inf (psi'' psi^3 - psi'^2 psi^2) dw,
    I3 = int_0^inf w (psi''' psi^3 - 3 psi'' psi' psi^2 + 2 psi'^3 psi) dw,
    I0 = int_0^inf (1 - psi^4) dw/w^2,     M(d) = I0/pi.
(The maximum of |sum u_k^3| over unit u with sum u_k = 0 is 1/sqrt3, at the permutations of +-(3,-1,-1,-1)/sqrt12.)
With |D^4M(a)[v^4]| <= C4 for a within angle s0 of d, for 0 <= s <= s0
    f(s) - f(0) >= s^2 G(s0),   G(s0) = lam/2 - |K3| s0/(6 sqrt3) - (C4 - m1/2)_+ s0^2/24.
C4 = (32/pi) max_beta J_beta (sum_beta 4!/beta! |v^beta| = (sum |v_k|)^4 <= 16), J_beta = int t^2 prod_k
Pbar_{beta_k}(abar_k t) dt over the multi-indices beta in N^4 with |beta| = 4, with the lower bounds for the sorted
coordinates of a at angle <= s0 from d (u_(1) >= -sqrt3/2, u_(2) >= -1/2, u_(3) >= -1/sqrt12, a_(4) >= 1/2):
    cos(s0)/2 - (sqrt3/2) sin(s0),  cos(s0)/2 - sin(s0)/2,  cos(s0)/2 - sin(s0)/sqrt12,  1/2.
Taylor models in alpha, quadrature, majorants and tails as in dball.py (the tails beyond U decay like
w^{-(4p-2)}); on [0, 1/8], (1 - psi^4)/w^2 = 4v - 6w^2 v^2 + 4w^4 v^3 - w^6 v^4 with v = (1 - psi)/w^2, increasing in
1 - psi.

Usage: dball4.py [jobs] [first last]   (boxes [2k/1024, (2k+2)/1024] for 2k = 538, ..., 726, i.e. q in [1.407, 1.904])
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
S3 = arb(3).sqrt()
S12 = arb(12).sqrt()
KMAX = 726


def tails4(cr):
    """bounds for |int_U^inf F| (F of I1, I3) and |int_U^inf psi^4/w^2|"""
    C, p, Uu = cr.C, cr.p, arb(U)
    f = Uu ** (3 - 4 * p) / (4 * p - 3)
    t1 = (C[2] * C[0] ** 3 + C[1] ** 2 * C[0] ** 2) * f
    t3 = (C[3] * C[0] ** 3 + 3 * C[2] * C[1] * C[0] ** 2 + 2 * C[1] ** 3 * C[0]) * f
    t0 = C[0] ** 4 * f
    return [arb(abs(t).upper()) for t in (t1, t3, t0)]


def i0_head4(cr):
    """enclosure of int_0^U0 (1 - psi^4)/w^2 over the box: with e = 1 - psi = w^2 v,
    (1 - psi^4)/w^2 = 4v - 6w^2 v^2 + 4w^4 v^3 - w^6 v^4 is increasing in e on [0, 1]"""
    vals = []
    for hi in (False, True):
        v = [arb(1) / 2, arb(0), -cr.m4 / 24] + ([arb(0), cr.m6 / 720] if hi else [])
        v2 = pmul(v, v)
        v3 = pmul(v2, v)
        v4 = pmul(v3, v)
        g = [arb(0)] * (len(v4) + 6)
        for k, c in enumerate(v):
            g[k] += 4 * c
        for k, c in enumerate(v2):
            g[k + 2] -= 6 * c
        for k, c in enumerate(v3):
            g[k + 4] += 4 * c
        for k, c in enumerate(v4):
            g[k + 6] -= c
        vals.append(poly_int(g, U0))
    return ball(vals[0].lower(), vals[1].upper())


def p4(x):
    return jmul(jmul(x, x), jmul(x, x))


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
        F1 = jadd(jmul(P2, P000), jscale(jmul(jmul(P1, P1), P00), -1))
        G3 = jadd(jmul(P3, P000), jscale(jmul(jmul(P2, P1), P00), -3), jscale(jmul(jmul(jmul(P1, P1), P1), P0), 2))
        F3 = jmul([TM(w), TM(1), TM(0)], G3)
        quad = lambda F: F[0] * (2 * h) + F[2] * (2 * h ** 3 / 3)
        I1 = I1 + quad(F1)
        I3 = I3 + quad(F3)
        wl, wh = w - h, w + h
        cm = [cr.psi(j, wl) for j in range(10)]
        Mj = [[cm[m + i] / math.factorial(i) for i in range(5)] for m in range(4)]
        M00 = mmul(Mj[0], Mj[0])
        M000 = mmul(M00, Mj[0])
        M1 = madd(mmul(Mj[2], M000), mmul(mmul(Mj[1], Mj[1]), M00))
        G = madd(mmul(Mj[3], M000), [3 * x for x in mmul(mmul(Mj[2], Mj[1]), M00)],
                 [2 * x for x in mmul(mmul(mmul(Mj[1], Mj[1]), Mj[1]), Mj[0])])
        M3 = mmul([arb(wh.upper()), arb(1), arb(0), arb(0), arb(0)], G)
        fe = lambda Mx: arb(0, (h ** 5 / 60 * 24 * Mx[4]).upper())
        err[0] += fe(M1)
        err[1] += fe(M3)
        if wl >= U0:
            W = [TM(1 / w ** 2), TM(-2 / w ** 3), TM(3 / w ** 4)]
            F0 = jmul(jadd([TM(1), TM(0), TM(0)], jscale(p4(P0), -1)), W)
            I0 = I0 + quad(F0)
            quart = mmul(M000, Mj[0])
            M0 = mmul([arb(2)] + quart[1:], [arb(((i + 1) / wl ** (i + 2)).upper()) for i in range(5)])
            err[2] += fe(M0)
        e = []
        for j in range(5):
            v = abs(T[j].rng()).upper() + (h * abs(T[j + 1].rng())).upper() + (h * h / 2 * cm[j + 2]).upper()
            e.append(arb(v.upper()))
        env.append((wl, wh, e))
    t1, t3, t0b = tails4(cr)
    I1 = I1 + arb(0, (err[0] + t1).upper())
    I3 = I3 + arb(0, (err[1] + t3).upper())
    I0 = I0 + i0_head4(cr) + 1 / arb(U) + arb(0, (err[2] + t0b).upper())
    lam = I1 * (-4 / PI) + I0 * (-1 / PI)
    K3 = I3 * (-8 / PI)
    Md = I0 * (1 / PI)
    lam_r, K3_r, Md_r = lam.rng(), K3.rng(), Md.rng()
    # nonincreasing envelopes
    cuts, tab = envelope_tables(env, cr)

    betas = [(i, j, k, 4 - i - j - k) for i in range(5) for j in range(5 - i) for k in range(5 - i - j)]
    assert len(betas) == 35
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
            ab = [cs / 2 - sn * S3 / 2, cs / 2 - sn / 2, cs / 2 - sn / S12, arb(1) / 2]
            ab = [arb(x.lower()) for x in ab]
            fl = [math.nextafter(float(x.lower()), -math.inf) for x in ab]
            dt = 1 / 128.0
            tmax = U / fl[0]
            nt = int(math.ceil(tmax / dt))        # where the sum ends (any nt >= 1 gives a valid bound)
            Jmax = arb(0)
            for b, tot in zip(betas, riemann_sums(cuts, tab, ab, betas, nt)):
                T_ = arb(nt) * dt
                tail = arb(1)
                for kk in range(4):
                    tail *= cr.C[b[kk]] * ab[kk] ** (-(cr.p - 1 + b[kk]))
                tail *= T_ ** (3 - 4 * cr.p) / (4 * cr.p - 3)       # int_T^inf t^2 t^{-4p} dt
                Jb = tot + arb(abs(tail).upper())
                Jmax = engine.umax(Jmax, Jb)
            C4 = 32 / PI * Jmax
            G = lam_lo / 2 - K3_hi * s0 / (6 * S3) - pos_part(C4 - cr.m1_lo / 2) * s0 ** 2 / 24
            if G > 0:
                best = {"s0": float(s0.mid()), "G": float(G.lower()), "C4": float(C4.upper()), "abar": fl, "nt": nt}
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
