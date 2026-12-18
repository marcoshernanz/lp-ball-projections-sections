"""Dimension 3: the neighbourhood of d = (1,1,1)/sqrt3, uniformly for alpha = 1/q in boxes (python-flint).

Normalization as in engine.py: psi(u) = E cos(uZ), Z = X/sqrt(m2), and M(a) = E|a_1 Z_1 + a_2 Z_2 + a_3 Z_3|
= N_q(a) / (Gamma(1/q) sqrt(m2)) = (2/pi) int_0^inf (1 - prod_k psi(a_k t)) dt/t^2. For a unit vector u orthogonal
to d let a(s) = cos(s) d + sin(s) u and f(s) = M(a(s)). By symmetry and homogeneity,
    f'(0) = 0,  f''(0) = lam,  f'''(0) = K3 p3(u),  p3(u) = u_1^3 + u_2^3 + u_3^3 in [-1/sqrt6, 1/sqrt6],
    f''''(s) = D^4M(a)[a'^4] + 2 D^2M(a)[a', a'] + M(a) >= -|D^4M(a)[a'^4]| + m1/sqrt3,
with m1 = E|Z| (D^2M >= 0 by convexity, M(a) >= max_k a_k m1 >= m1/sqrt3), where, substituting t = sqrt3 w,
    lam = -(2 sqrt3/pi) I1 - (2/(pi sqrt3)) I0,     K3 = -(6/pi) I3,
    I1 = int_0^inf (psi'' psi^2 - psi'^2 psi) dw,   I3 = int_0^inf w (psi''' psi^2 - 3 psi'' psi' psi + 2 psi'^3) dw,
    I0 = int_0^inf (1 - psi^3) dw/w^2.
With |D^4M(a)[v^4]| <= C4 for a within angle s0 of d, Taylor's formula gives for 0 <= s <= s0
    f(s) - f(0) >= s^2 G(s0),   G(s0) = lam/2 - |K3| s0/(6 sqrt6) - (C4 - m1/sqrt3)_+ s0^2/24,
so G(s0) > 0 for all alpha in a box proves N_q(a) >= N_q(d) on the cap of radius s0 around d.

Taylor models in alpha. On a box [c - r, c + r], every quantity is x(c + delta) = x0 + x1 delta + X2 delta^2 with
x0, x1 enclosures at the point c and X2 an enclosure valid on the box (TM below). For psi^(j)(u) the coefficients
come from the moment series (u <= 3/2) or the contour integral of Lemma "contour" on the ray arg z = pi/8 (u > 3/2);
for X2 on the box, both use the midpoint expansion of engine.py.

Quadrature in w: cells [w_i - h, w_i + h] covering [0, U], U = 40, and
    int_cell F = 2h F(w_i) + (2h^3/3) [F]_2(w_i) + E,  |E| <= (h^5/60) sup_cell |F''''|,
where [F]_2 = F''/2 is computed by Taylor arithmetic in w (psi^(j) up to j = 5 at w_i), and sup |F''''| from the
crude bounds |psi^(j)(w)| <= min(m_j, A Gamma(p-1+j) (w sin(omega))^{-(p-1+j)}) (Lemma "contour" with |e^{...}|<=1,
m_j = E|Z|^j), which also bound the tails beyond U. On [0, 1/8] the integrand of I0 is enclosed with
x^2/2 - x^4/24 <= 1 - cos x <= x^2/2 - x^4/24 + x^6/720.

C4: |D^4M(a)[v^4]| <= (2/pi) sum_beta 4!/beta! |v^beta| int t^2 prod_k Pbar_{beta_k}(abar_k t) dt, where Pbar_j is a
nonincreasing majorant of |psi^(j)| (from the cell data: |psi^(j)(w_i)| + h |psi^(j+1)(w_i)| + (h^2/2) crude, and
the decay bound beyond U), and abar = lower bounds for the sorted coordinates of a at angle <= s0 from d:
cos(s0)/sqrt3 - sin(s0) sqrt(2/3), cos(s0)/sqrt3 - sin(s0)/sqrt6, 1/sqrt3; then the maximum over unit v is bounded
by 9 max_beta J_beta (sum_beta 4!/beta! |v^beta| = (sum |v_k|)^4 <= 9). The integral over [0, nt/128] is bounded by
the sum over the cells [k/128, (k+1)/128] of (int t^2 dt) prod_k Pbar_{beta_k}(abar_k k/128), computed in ball
arithmetic (envelope_tables, riemann_sums; also used by dball4.py and dball5.py); floating point enters only the
choice of nt, the point where the sum ends and the tail bound begins, which is valid for every nt.

Usage: dball.py [jobs] [first last]   (boxes [2k/1024, (2k+2)/1024] for 2k = 538, ..., 660, i.e. q in [1024/662, 1024/538], which contains [1.5469, 1.9033])
Output: one JSON line per box on stdout.
"""
import json
import math
import sys
import time
from multiprocessing import get_context

from flint import arb

import engine
from engine import ball, Ederivs, mom_D, pcoef, umax, umin, check_tiling
import provenance  # noqa: E402

OMEGA = arb.pi() / 8
engine.set_contour(OMEGA)
engine.set_moment_range(arb(662) / 1024)
SINW = OMEGA.sin()
U_MOM = arb(3) / 2
U = 40
U0 = arb(1) / 8
M_BOX = 3
S0S = [arb(k) / 100 for k in range(22, 7, -1)]
PI = arb.pi()
S3 = arb(3).sqrt()
S6 = arb(6).sqrt()

R = None   # box radius; DEL = ball(0, R), DEL2 = ball(0, R^2)
DEL = None
DEL2 = None


class TM:
    """a + b delta + c delta^2, |delta| <= R; a, b enclosures at the centre, c on the box"""
    __slots__ = ("a", "b", "c")

    def __init__(self, a, b=None, c=None):
        self.a = arb(a)
        self.b = arb(0) if b is None else b
        self.c = arb(0) if c is None else c

    def __add__(self, o):
        o = o if isinstance(o, TM) else TM(o)
        return TM(self.a + o.a, self.b + o.b, self.c + o.c)

    __radd__ = __add__

    def __neg__(self):
        return TM(-self.a, -self.b, -self.c)

    def __sub__(self, o):
        return self + (-(o if isinstance(o, TM) else TM(o)))

    def __rsub__(self, o):
        return TM(o) - self

    def __mul__(self, o):
        if not isinstance(o, TM):
            o = arb(o)
            return TM(self.a * o, self.b * o, self.c * o)
        a = self.a * o.a
        b = self.a * o.b + self.b * o.a
        c = self.b * o.b + self.c * (o.a + o.b * DEL + o.c * DEL2) + o.c * (self.a + self.b * DEL)
        return TM(a, b, c)

    __rmul__ = __mul__

    def rng(self):
        return self.a + self.b * DEL + self.c * DEL2


def pos_part(x):
    """an exact upper bound for max(x, 0) on the ball x (the built-in max(arb(0), x) would return 0 for a ball
    that contains 0, since it keeps its first argument unless the comparison is certain)"""
    u = arb(x.upper())
    if not u.is_finite():
        raise RuntimeError("pos_part: the ball is not finite")
    return u if u > 0 else arb(0)


def envelope_tables(env, cr):
    """(cuts, tab): exact numbers cuts[0] = 0 < cuts[1] < ... and exact numbers tab[j][i] with
        Pbar_j(x) := sup_{y >= x} |psi^(j)(y)| <= tab[j][i]   for every x >= cuts[i],   j = 0, ..., 4,
    for every alpha in the box. Up to U the cuts are the left ends of the cells of env (entries (wl, wh, e) with
    |psi^(j)| <= e[j] on [wl, wh]) and tab[j][i] is the largest of e[j] over the cells from i on and the decay bound
    at U; beyond U the cuts are U + m/8 < 200 and tab is the decay bound cr.dec at the cut, which decreases."""
    n = len(env)
    check_tiling([(e[0], e[1]) for e in env], env[0][0], U, "envelope cells")    # the cells tile [0, U]
    cuts = [arb(c[0].upper()) for c in env]
    assert cuts[0] <= 0
    tab = [[None] * n for _ in range(5)]
    for j in range(5):
        run = cr.dec(j, U)
        for i in range(n - 1, -1, -1):
            run = umax(run, env[i][2][j])
            tab[j][i] = arb(run.upper())
    x = arb(U)
    while x < 200:
        cuts.append(x)
        for j in range(5):
            tab[j].append(arb(cr.dec(j, x).upper()))
        x = x + arb(1) / 8
    return cuts, tab


def riemann_sums(cuts, tab, ab, betas, nt):
    """For each multi-index b of betas a ball whose upper end is at least
        S_b = sum_{k < nt} (int_{k/128}^{(k+1)/128} t^2 dt) prod_i Pbar_{b_i}(ab_i k/128),
    with (cuts, tab) from envelope_tables and exact numbers ab_i > 0. Since Pbar_j is nonincreasing, S_b is at least
    int_0^{nt/128} t^2 prod_i Pbar_{b_i}(a_i t) dt for all a_i >= ab_i.
    Ball arithmetic throughout. For each coordinate i and each k, m_i(k) is an index with cuts[m_i(k)] <= ab_i k/128:
    it is advanced only when that comparison of balls is certain, so an undecided comparison keeps a smaller index,
    for which the bound Pbar_{b_i}(ab_i k/128) <= tab[b_i][m_i(k)] holds as well. On a run k1 <= k < k2 on which no
    m_i changes, the product of the table values is constant and the weights add up to (k2^3 - k1^3)/(3 128^3), an
    exact rational."""
    D = len(ab)
    assert all(x > 0 for x in ab) and cuts[0] <= 0 and nt >= 1
    starts, rows = [0], [[0] for _ in range(D)]
    m = [0] * D
    for k in range(1, nt):
        new = False
        for i in range(D):
            x = ab[i] * k / 128
            while m[i] + 1 < len(cuts) and cuts[m[i] + 1] <= x:
                m[i] += 1
                new = True
        if new:
            starts.append(k)
            for i in range(D):
                rows[i].append(m[i])
    ends = starts[1:] + [nt]
    wt = [arb(k2 ** 3 - k1 ** 3) / (3 * 128 ** 3) for k1, k2 in zip(starts, ends)]
    out = []
    for b in betas:
        tot = arb(0)
        cols = [[tab[b[i]][mm] for mm in rows[i]] for i in range(D)]
        for r, w in enumerate(wt):
            for c in cols:
                w = w * c[r]
            tot += w
        out.append(tot)
    return out


def jmul(x, y):
    """product of jets (Taylor coefficients in w of order 0, 1, 2)"""
    return [x[0] * y[0], x[0] * y[1] + x[1] * y[0], x[0] * y[2] + x[1] * y[1] + x[2] * y[0]]


def jadd(*xs):
    return [sum((x[i] for x in xs), TM(0)) for i in range(3)]


def jscale(x, s):
    return [t * s for t in x]


def mmul(x, y):
    """product of majorant jets of length 5 (nonnegative upper bounds of |Taylor coefficients|)"""
    return [sum((x[i] * y[n - i] for i in range(n + 1)), arb(0)) for n in range(5)]


def madd(*xs):
    return [sum((x[i] for x in xs), arb(0)) for i in range(5)]


# ---------------------------------------------------------------- crude bounds on the box
class Crude:
    def __init__(self, box):
        a = box
        lg = a.lgamma()
        m2 = ((2 - a).lgamma() - lg).exp()
        self.p = 1 / (1 - a)
        self.A = arb(((m2.log() * (self.p - 1) / 2 - lg).exp() / (1 - a)).upper())
        self.m = [arb(1)] + [arb(((a + j * (1 - a)).lgamma() - lg - m2.log() * j / 2).exp().upper())
                             for j in range(1, 10)]
        self.m1_lo = arb(((a + (1 - a)).lgamma() - lg - m2.log() / 2).exp().lower())
        self.m4 = ((a + 4 * (1 - a)).lgamma() - lg - 2 * m2.log()).exp()
        self.m6 = ((a + 6 * (1 - a)).lgamma() - lg - 3 * m2.log()).exp()
        self.C = [self.A * (self.p - 1 + j).gamma() / SINW ** (self.p - 1 + j) for j in range(10)]

    def dec(self, j, x):
        """upper bound for |psi^(j)(w)|, w >= x > 0"""
        x = arb(x)
        e = self.p - 1 + j
        return arb((self.C[j] * x ** (-e)).upper())

    def psi(self, j, x):
        if x <= 0:
            return self.m[j]
        return umin(self.m[j], self.dec(j, x))

    def tails(self):
        """bounds for |int_U^inf F| (F of I1, I3) and |int_U^inf psi^3/w^2|"""
        C, p, Uu = self.C, self.p, arb(U)
        f = Uu ** (2 - 3 * p) / (3 * p - 2)
        t1 = (C[2] * C[0] ** 2 + C[1] ** 2 * C[0]) * f
        t3 = (C[3] * C[0] ** 2 + 3 * C[2] * C[1] * C[0] + 2 * C[1] ** 3) * f
        t0 = C[0] ** 3 * f
        return [arb(abs(t).upper()) for t in (t1, t3, t0)]


# ---------------------------------------------------------------- psi data
def pcoef_box(u, box, k, j):
    c = arb(box.mid())
    d = arb(0, box.rad())
    acc = arb(0)
    dp = arb(1)
    for m in range(k, k + M_BOX):
        acc += math.comb(m, k) * pcoef(u, c, m, j) * dp
        dp = dp * d
    return acc + math.comb(k + M_BOX, k) * pcoef(u, box, k + M_BOX, j) * dp


def point_data(u, ac, box, J=5):
    """TMs of psi^(j)(u), j = 0..J"""
    if u <= U_MOM:
        Mp = mom_D(u, ac, 2, J)
        Mb = mom_D(u, box, 3, J)
        E = Ederivs(u, J)
        return [TM(Mp[j][0] + E[j], Mp[j][1], Mb[j][2]) for j in range(J + 1)]
    return [TM(pcoef(u, ac, 0, j), pcoef(u, ac, 1, j), pcoef_box(u, box, 2, j)) for j in range(J + 1)]


def cells():
    out = []
    w = arb(0)
    while w < U:
        h = arb(1) / 128 if w < 4 else (arb(1) / 64 if w < 12 else arb(1) / 16)
        out.append((w + h, h))
        w = w + 2 * h
    check_tiling([(c - h, c + h) for c, h in out], 0, U, "cells")       # [0, U]; the head [0, U0] ends at a cut
    if not any(c - h == U0 for c, h in out):
        raise RuntimeError("cells: U0 is not a cut")
    return out


# ---------------------------------------------------------------- integrals on one box
def poly_int(coefs, x):
    """int_0^x sum c_k u^k du"""
    return sum((c * x ** (k + 1) / (k + 1) for k, c in enumerate(coefs)), arb(0))


def pmul(a, b):
    out = [arb(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def i0_head(cr):
    """enclosure of int_0^U0 (1 - psi^3)/w^2 over the box: with e = 1 - psi = w^2 v, (1 - psi^3)/w^2 = 3v - 3w^2 v^2
    + w^4 v^3 is increasing in e on [0, 1]"""
    vals = []
    for hi in (False, True):
        v = [arb(1) / 2, arb(0), -cr.m4 / 24] + ([arb(0), cr.m6 / 720] if hi else [])
        v2 = pmul(v, v)
        v3 = pmul(v2, v)
        g = [arb(0)] * (len(v3) + 4)
        for k, c in enumerate(v):
            g[k] += 3 * c
        for k, c in enumerate(v2):
            g[k + 2] -= 3 * c
        for k, c in enumerate(v3):
            g[k + 4] += c
        vals.append(poly_int(g, U0))
    return ball(vals[0].lower(), vals[1].upper())


def run_box(k2):
    global R, DEL, DEL2
    t0 = time.time()
    lo, hi = arb(k2) / 1024, arb(k2 + 2) / 1024
    ac = arb(k2 + 1) / 1024
    R = arb(1) / 1024
    DEL = arb(0, R)
    DEL2 = arb(0, R * R)
    box = ball(lo, hi)
    cr = Crude(box)
    I1, I3, I0 = TM(0), TM(0), TM(0)
    err = [arb(0)] * 3
    env = []       # per cell: (lower end, upper end, [envelope of |psi^(j)| on the cell, j = 0..4])
    for (w, h) in cells():
        T = point_data(w, ac, box)
        P = [[T[m], T[m + 1], T[m + 2] * (arb(1) / 2)] for m in range(4)]
        P0, P1, P2, P3 = P
        F1 = jadd(jmul(jmul(P2, P0), P0), jscale(jmul(jmul(P1, P1), P0), -1))
        G3 = jadd(jmul(jmul(P3, P0), P0), jscale(jmul(jmul(P2, P1), P0), -3), jscale(jmul(jmul(P1, P1), P1), 2))
        F3 = jmul([TM(w), TM(1), TM(0)], G3)
        quad = lambda F: F[0] * (2 * h) + F[2] * (2 * h ** 3 / 3)
        I1 = I1 + quad(F1)
        I3 = I3 + quad(F3)
        wl, wh = w - h, w + h
        # crude majorant jets on the cell
        cm = [cr.psi(j, wl) for j in range(10)]
        Mj = [[cm[m + i] / math.factorial(i) for i in range(5)] for m in range(4)]
        M1 = madd(mmul(mmul(Mj[2], Mj[0]), Mj[0]), mmul(mmul(Mj[1], Mj[1]), Mj[0]))
        G = madd(mmul(mmul(Mj[3], Mj[0]), Mj[0]), [3 * x for x in mmul(mmul(Mj[2], Mj[1]), Mj[0])],
                 [2 * x for x in mmul(mmul(Mj[1], Mj[1]), Mj[1])])
        M3 = mmul([arb(wh.upper()), arb(1), arb(0), arb(0), arb(0)], G)
        fe = lambda Mx: arb(0, (h ** 5 / 60 * 24 * Mx[4]).upper())
        err[0] += fe(M1)
        err[1] += fe(M3)
        if wl >= U0:
            W = [TM(1 / w ** 2), TM(-2 / w ** 3), TM(3 / w ** 4)]
            F0 = jmul(jadd([TM(1), TM(0), TM(0)], jscale(jmul(jmul(P0, P0), P0), -1)), W)
            I0 = I0 + quad(F0)
            cube = mmul(mmul(Mj[0], Mj[0]), Mj[0])
            M0 = mmul([arb(2)] + cube[1:], [arb(((i + 1) / wl ** (i + 2)).upper()) for i in range(5)])
            err[2] += fe(M0)
        e = []
        for j in range(5):
            v = abs(T[j].rng()).upper() + (h * abs(T[j + 1].rng())).upper() + (h * h / 2 * cm[j + 2]).upper()
            e.append(arb(v.upper()))
        env.append((wl, wh, e))
    t1, t3, t0b = cr.tails()
    I1 = I1 + arb(0, (err[0] + t1).upper())
    I3 = I3 + arb(0, (err[1] + t3).upper())
    I0 = I0 + i0_head(cr) + 1 / arb(U) + arb(0, (err[2] + t0b).upper())
    lam = I1 * (-2 * S3 / PI) + I0 * (-2 / (PI * S3))
    K3 = I3 * (-6 / PI)
    Md = I0 * (2 / (PI * S3))
    lam_r, K3_r, Md_r = lam.rng(), K3.rng(), Md.rng()
    cuts, tab = envelope_tables(env, cr)
    betas = [(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]
    out = {"k2": k2, "alpha": [float(lo.lower()), float(hi.upper())],
           "q": [float((1 / hi).lower()), float((1 / lo).upper())],
           "lam": [float(lam_r.lower()), float(lam_r.upper())], "lam_mid": float(lam.a.mid()),
           "K3": [float(K3_r.lower()), float(K3_r.upper())], "Md": [float(Md_r.lower()), float(Md_r.upper())],
           "m1_lo": float(cr.m1_lo.lower())}
    lam_lo = arb(lam_r.lower())
    K3_hi = arb(abs(K3_r).upper())
    best = None
    for s0 in S0S:
        cs, sn = s0.cos(), s0.sin()
        ab = [cs / S3 - sn * (arb(2) / 3).sqrt(), cs / S3 - sn / S6, 1 / S3]
        ab = [arb(x.lower()) for x in ab]
        fl = [math.nextafter(float(x.lower()), -math.inf) for x in ab]
        dt = 1 / 128.0
        tmax = U / fl[0]
        nt = int(math.ceil(tmax / dt))        # where the sum ends (any nt >= 1 gives a valid bound)
        Jmax = arb(0)
        for b, tot in zip(betas, riemann_sums(cuts, tab, ab, betas, nt)):
            T_ = arb(nt) * dt
            tail = arb(1)
            for kk in range(3):
                tail *= cr.C[b[kk]] * ab[kk] ** (-(cr.p - 1 + b[kk]))
            tail *= T_ ** (2 - 3 * cr.p) / (3 * cr.p - 2)
            Jb = tot + arb(abs(tail).upper())
            Jmax = umax(Jmax, Jb)
        C4 = 2 / PI * 9 * Jmax
        G = lam_lo / 2 - K3_hi * s0 / (6 * S6) - pos_part(C4 - cr.m1_lo / S3) * s0 ** 2 / 24
        if G > 0:
            best = {"s0": float(s0.mid()), "G": float(G.lower()), "C4": float(C4.upper()), "abar": fl, "nt": nt}
            break
    out["ball"] = best
    out["time"] = round(time.time() - t0, 1)
    return out


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ks = list(range(538, 662, 2))
    if len(sys.argv) > 3:
        ks = [k for k in ks if int(sys.argv[2]) <= k <= int(sys.argv[3])]
    with get_context("spawn").Pool(jobs) as pool:
        for out in pool.imap(run_box, ks):
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    print(provenance.header(), flush=True)
    main()
