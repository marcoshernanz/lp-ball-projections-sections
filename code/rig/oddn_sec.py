"""Odd dimensions for sections: for p in (2, 5/2] and every odd n >= 3 the sections of B_p^n by the hyperplanes
orthogonal to the main diagonals are the only maximal ones (ball arithmetic, python-flint). Uses the results of
cvx_sec.py (part (a), read from results/rig/cvx_sec_cells.json) and tangent_sec.py (part (b)).

Notation of cvx_sec.py: eta = 1/2 - 1/p in (0, ETA_M], psi = E + D the characteristic function of the normalized
section variable, D_j = d^j D/dv^j. For a in S^{n-1} put x = (a_1^2, ..., a_n^2), s_m = 1/x_m,
  Phi(x) = int_0^inf P_x(u) du,   P_x(u) = prod_m psi(sqrt(x_m) u)
(proportional to the volume of the section by a^perp), x_d = (1/n, ..., 1/n) and w = x - x_d (sum w = 0).

Ball's bound. P <= |P| - 2 P_- and |P| <= sum x_m |psi_m|^{s_m} give Phi(x) <= sum_m x_m G(s_m), with equality at
x_d up to the negative part: Phi(x_d) = G(n) - D_n, D_n = 2 sqrt(n) int_{psi < 0} |psi(v)|^n dv. By (a), G increases
on [2, inf), so Phi(x_d) >= G(2) - D_n, and G(2) = pi f(0) 2^eta (Plancherel; f the density of the section variable).
  (o)   max x_m >= 4/5: Barthe's bound Phi(x)/(pi f(0)) <= exp(eta H(a)), H(a) = sum h(x_m) <= h(x_M) + 1 - x_M
        <= PHI_B = h(4/5) + 1/5 = (1 + log 5)/5 < log 2, h(x) = -(1 - x) log(1 - x); so Phi(x_d) - Phi(x) >=
        pi f(0) (2^eta - e^{eta PHI_B}) - D_n >= eta (pi f(0) (log 2 - PHI_B) - D_n/eta) > 0.
Otherwise every s_m > 5/4, and by (a) and (b) G <= l_n (the tangent at n) on [5/4, inf), so sum x_m G(s_m) <= G(n)
- G'(n) (n - N) - T(x), N = #{m: x_m > 0}, T = sum x_m (l_n - G)(s_m), and G'(n) = int_n^inf (-G'') >= c eta/(2 n^2),
c = inf_{t >= 2} t^{7/2} Qt(t)/eta.
  (i)   N < n:  Phi(x_d) - Phi(x) >= G'(n) - D_n.
  (ii)  N = n, max x_m in [1/2, 4/5):  T >= x_m (l_3 - G)(s_m) >= m_b eta / 2 (part (b), on [5/4, 2]).
  (iii) N = n, all x_m <= 1/2:  T >= (c'/2) eta |w|^2 when -t^3 G'' >= c' eta between n and every s_m; c' = c_loc on
        I = [S1, S2] (n = 3, all s_m in I) and c' = c elsewhere (then |w| >= rho0). T > D_n unless |w| < r_n,
        r_n^2 = D_n/((c_loc/2) eta).
  (iv)  |w| <= r_n: Phi(x_d) - Phi(x) >= (lambda_n/2) |w|^2 - (eta c3/6) |w|^3 > 0 if r_n c3 eta < 3 lambda_n. Here
        D^2 Phi(x_d)[w, w] = -(n^{5/2}/4) |w|^2 int psi^{n-2} N1 dv, and int |psi|^{n-2} N1 = 4n (Qt(n) + int
        |psi|^{n-2} N2^2), so lambda_n := (n^{5/2}/4) int psi^{n-2} N1 >= n^{7/2} Qt(n) - (n^{5/2}/2) corr_n,
        corr_n = int_{psi<0} |psi|^{n-2} |N1| dv; c3 bounds |D^3 Phi(z)[w, w, w]| / (eta |w|^3) on the ball.
        For n = 3 and eta >= LAM3_FROM, lambda_3 is also computed directly: at x_d all v_m = v = u/sqrt 3 and
        D^2 P[w, w] = 9 (T2 psi^2 - T1^2 psi) |w|^2 (sum_{m != k} w_m w_k = -|w|^2), so
        lambda_3 = -9 sqrt(3) int_0^inf g dv, g = T2 psi^2 - T1^2 psi (T_k = T_k(D), as T_k(E) = 0), integrated on the
        v-cells of [0, V_L3] by the midpoint rule with the error h^2 sup|g'| per cell (h the half-width), and beyond
        V_L3 with |g| = |B2 psi^2 - B1^2 psi| <= b2 M^2 + b1^2 M (the same function in the B-form).

Third derivative: as in oddn.py (S-form and B-form), with the measure du = sqrt(n) dt (u = sqrt(n) t), so
c3(n, eps) = sqrt(n) int_0^inf min(f_B, f_S) dt. Beyond t = V_FAR the integrand is bounded with the far decay
|d psi^(j)/d eta| <= c_j log v / v^{m_j} (m = 3, 2, 3, 4) for v >= V_TAIL (cvx_sec.far_consts at V_TAIL): every
factor of f_B is then at most kappa_X log v / v, and every term has at least three factors.

Sup data per v-cell (eta in [0, ETA_M]; 40 eta-sub-boxes for the moment series, 64 for the contour up to
v = V_MID and 8 beyond): L_j >= |d/deta D_j|, tau_k >= |d/deta T_k|,
beta_k >= |d/deta B_k^D|, each by a centered form in v; beyond V_FAR the far lemma (engine_sec.far_Lambda).
Usage: oddn_sec.py [jobs]
"""
import json
import math
import os
import sys
import time
from bisect import bisect_left, bisect_right
from fractions import Fraction as F
from multiprocessing import get_context

from flint import arb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Ederivs, umax, umin, lmin, lmax  # noqa: E402
from engine_sec import ETA_M, ball, enc, dec, far_Lambda  # noqa: E402
from cvx_sec import Dc, BOXES, V_FAR, U_MOM, NSUB_LAM, NSUB_LAM_MOM, S0  # noqa: E402
import provenance  # noqa: E402


def subs(ns):
    """the eta-sub-boxes of [0, ETA_M] (wide eta-balls are pessimistic, the moment series very much so)"""
    return [ball(ETA_M * k / ns, ETA_M * (k + 1) / ns) for k in range(ns)]


V_TAIL = 300                       # far decay constants valid for v >= V_TAIL (<= sqrt(1 - eps) V_FAR)
M_B = None                         # part (b): l_3 - G >= M_B eta on [5/4, 2] (read from tangent_sec_b.log)
PHI_B = (1 + arb(5).log()) / 5     # bound for H(a) when some a_j^2 >= 4/5


def read_M_B():
    """the smallest per-box minimum certified in results/rig/tangent_sec_b.log and the smallest cell bound of
    tangent_sec_b_cells.json, the file written by that run (after cells_min checks that its cells cover s in
    [5/4, 2] for every eta), rounded down to 4 decimals; and the '# input' lines"""
    import re
    rig = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "rig")
    txt, inp = provenance.read_input(os.path.join(rig, "tangent_sec_b.log"))
    if "result: all boxes certified" not in txt:
        raise RuntimeError("tangent_sec_b.log: not all boxes certified")
    mins = [F(x) for x in re.findall(r"min over s in \[5/4, 2\] of Qt_b/eta >= ([0-9.e+-]+)", txt)]
    lines = [inp]
    cpath = os.path.join(rig, "tangent_sec_b_cells.json")
    ctxt, inp = provenance.read_input(cpath)
    provenance.check_output(txt, cpath, ctxt)
    J = json.loads(ctxt)
    if len(mins) != len(J["boxes"]):
        raise RuntimeError("tangent_sec_b.log has not one minimum for each box")
    m = min(min(mins), cells_min(J, F(5, 4), F(2)))
    lines.append(inp)
    return arb(math.floor(m * 10 ** 4)) / 10 ** 4, lines


def cells_min(J, s0, s1):
    """the smallest bound m of a tangent cells file J, after checking that its eta-boxes tile the eta-range of
    BOXES and that in every box the certified s-cells tile [s0, s1] (exact fractions)"""
    bx = sorted((F(a), F(b), lab) for lab, a, b in J["boxes"])
    if not (bx and bx[0][0] == F(*BOXES[0][0]) and bx[-1][1] == F(*BOXES[-1][1])
            and all(bx[i][1] == bx[i + 1][0] for i in range(len(bx) - 1))):
        raise RuntimeError("the eta-boxes of the tangent cells file do not tile those of BOXES")
    out = None
    for _, _, lab in bx:
        cl = sorted((F(c[0]), F(c[1]), F(c[2]), c[3]) for c in J["cells"][lab])
        if not (cl[0][0] == s0 and cl[-1][1] == s1 and all(cl[i][1] == cl[i + 1][0] for i in range(len(cl) - 1))
                and all(c[3] is True and c[2] > 0 for c in cl)):
            raise RuntimeError(f"the s-cells of box {lab} of the tangent cells file do not tile [{s0}, {s1}]")
        m = min(c[2] for c in cl)
        out = m if out is None or m < out else out
    return out


N1_EXPL = 15                       # odd n <= N1_EXPL explicitly, larger n by monotonicity in n
EPS3 = [F(1, 20), F(1, 10), F(3, 20), F(1, 5), F(1, 4), F(3, 10)]
EPSN = [F(1, 100), F(1, 50), F(1, 20)]
T1S = [F(2), F(5, 2), F(3)]        # S-form for t <= T1, B-form beyond (n = 3)
I_LOC = (F(12, 5), F(9, 2))        # the local s-range for n = 3
SPLIT = 4                          # each eta-box cut into SPLIT parts for the eta-dependent checks
NSUB_MID, V_MID = 64, 6            # eta-sub-boxes for the contour cells with v <= V_MID
LAM3_FROM = F(1, 16)               # lambda_3 directly for eta >= LAM3_FROM
V_L3 = 6                           # its integral cell by cell on [0, V_L3]


def pif0_lo(nsub=200):
    """lower bound of pi f(0) = pi sqrt(Gamma(3 alpha)/Gamma(alpha)) / (2 Gamma(1 + alpha)) over alpha in [2/5, 1/2]"""
    out = None
    for k in range(nsub):
        al = ball(arb(2) / 5 + arb(k) / (10 * nsub), arb(2) / 5 + arb(k + 1) / (10 * nsub))
        v = arb((arb.pi() * ((3 * al).gamma() / al.gamma()).sqrt() / (2 * (1 + al).gamma())).lower())
        out = v if out is None or v < out else out
    return out


def q2a(f):
    return arb(f.numerator) / f.denominator


def up(x):
    return arb(x.upper())


# X = sum_j p_{X,j}(v) D_j, p as [(power, coefficient)]
POLY = {
    "D0": {0: [(0, F(1))]}, "D1": {1: [(0, F(1))]}, "D2": {2: [(0, F(1))]}, "D3": {3: [(0, F(1))]},
    "T1": {0: [(2, F(1, 2))], 1: [(1, F(1, 2))]},
    "T2": {0: [(4, F(1, 4))], 1: [(3, F(1, 2)), (1, F(-1, 4))], 2: [(2, F(1, 4))]},
    "T3": {0: [(6, F(1, 8))], 1: [(5, F(3, 8)), (3, F(-3, 8)), (1, F(3, 8))], 2: [(4, F(3, 8)), (2, F(-3, 8))],
           3: [(3, F(1, 8))]},
    "B1": {1: [(1, F(1, 2))]},
    "B2": {1: [(1, F(-1, 4))], 2: [(2, F(1, 4))]},
    "B3": {1: [(1, F(3, 8))], 2: [(2, F(-3, 8))], 3: [(3, F(1, 8))]},
}
NAMES = list(POLY)


def combo(X, v, Dv):
    return sum((sum((q2a(c) * v ** p for p, c in terms), arb(0)) * Dv[j] for j, terms in POLY[X].items()), arb(0))


def combo_d(X, v, Dv):
    acc = arb(0)
    for j, terms in POLY[X].items():
        acc += sum((q2a(c) * p * v ** (p - 1) for p, c in terms if p > 0), arb(0)) * Dv[j]
        acc += sum((q2a(c) * v ** p for p, c in terms), arb(0)) * Dv[j + 1]
    return acc


# ---------------------------------------------------------------- per-cell sup data
def vgrid():
    cuts = [F(0), F(1, 16)]
    for w, to in [(F(1, 128), F(3, 2)), (F(1, 64), F(6)), (F(1, 32), F(12)), (F(1, 4), F(20)), (F(1, 2), F(50)),
                  (F(1), F(100)), (F(4), F(V_FAR))]:
        while cuts[-1] < to:
            cuts.append(cuts[-1] + w)
    assert cuts[-1] == V_FAR
    return cuts


def cell_job(args):
    """sup over the cell and alpha in [1/2, ALPHA_M] of |d/dalpha X| for X in NAMES (centered form in v, or the plain
    enclosure when smaller)"""
    a, b = q2a(F(*args[0])), q2a(F(*args[1]))
    c = (a + b) / 2
    h = up((b - a) / 2)
    cu = ball(a, b)
    out = {X: arb(0) for X in NAMES}
    ns = NSUB_LAM_MOM if b.upper() <= U_MOM.lower() else (NSUB_MID if b.upper() <= V_MID else NSUB_LAM)
    for sb in subs(ns):
        P = Dc(c, sb, 1, 3)
        C = Dc(cu, sb, 1, 4)
        for X in NAMES:
            cen = combo(X, c, P) + arb(0, h) * combo_d(X, cu, C)
            out[X] = umax(out[X], umin(abs(cen), abs(combo(X, cu, C))))
    return [enc(out[X]) for X in NAMES]


def far_kappa(Vt):
    """kappa_X with X(v) <= kappa_X log(v)/v for v >= Vt, for X in D0, B1, B2, B3 (bounds of |d/deta X|) and M, b1, b2,
    b3 (bounds of |X| for eta <= ETA_M): |d psi^(j)/d eta| <= c_j log v/v^{m_j}, (m_j) = (3, 2, 3, 4), from the
    far lemma at Vt as in cvx_sec.far_consts; v^p c_j log v/v^{m_j} <= Vt^{p+1-m_j} c_j log v/v (p + 1 <= m_j);
    v (v^2/2)^k e^{-v^2/2}/log v is decreasing for v >= Vt."""
    V = arb(Vt)
    lv = V.log()
    c, m = [], []
    for j in range(4):
        (U0, W0, W1, X0, X1), LV = far_Lambda(Vt, j)
        assert j >= 1 or U0 == 0
        e = j if j >= 1 else 2
        cj = (U0 / lv if j >= 1 else arb(0)) + (W0 / lv + W1) * (2 / V) ** (j + 2 - e) \
            + (X0 / lv + X1) * (2 / V) ** (j + 4 - e)
        c.append(up(cj * arb(2) ** e))
        m.append(1 + e)
    assert m == [3, 2, 3, 4]
    k = {"D0": up(c[0] / V ** 2)}
    for X in ("B1", "B2", "B3"):
        k[X] = up(sum((abs(q2a(cf)) * c[j] * V ** (p + 1 - m[j]) for j, terms in POLY[X].items() for p, cf in terms),
                      arb(0)))
        assert all(p + 1 <= m[j] for j, terms in POLY[X].items() for p, cf in terms)
    Eterm = lambda kk: up(V * (V * V / 2) ** kk * (-V * V / 2).exp() / lv)
    k["M"] = up(Eterm(0) + ETA_M * k["D0"])
    for kk in (1, 2, 3):
        k[f"b{kk}"] = up(Eterm(kk) + ETA_M * k[f"B{kk}"])
    return k, c


class Table:
    """sups over v-ranges of the cell data, E-terms included; beyond V_FAR the far lemma"""

    def __init__(self, cuts, data):
        self.cuts = cuts
        assert cuts[0] == 0 and all(a < b for a, b in zip(cuts, cuts[1:]))
        self.c2 = [F(x) * F(x) for x in cuts]         # exact squares of the cell ends
        self.rows = []
        for i, d in enumerate(data):
            a, b = q2a(cuts[i]), q2a(cuts[i + 1])
            r = dict(zip(NAMES, d))
            cu = ball(a, b)
            r["E"] = up((-a * a / 2).exp())
            r["Elo"] = arb(((-b * b / 2).exp()).lower())
            for k in (1, 2, 3):
                r[f"BE{k}"] = up((cu * cu / 2) ** k * (-cu * cu / 2).exp())
            r["vhi"] = b
            r["vlo"] = a
            r["dE1"] = up(cu * (-cu * cu / 2).exp())                       # |E'|
            r["dE2"] = up(abs(cu * cu - 1) * (-cu * cu / 2).exp())         # |E''|
            r["L0e"] = up(r["D0"] * (b * b / 2).exp())                     # sup L_0 e^{v^2/2}
            self.rows.append(r)
        V = arb(V_FAR)
        Lf = [up(far_Lambda(V_FAR, j)[1]) for j in range(4)]
        far = {f"D{j}": Lf[j] for j in range(4)}
        for X in ("B1", "B2", "B3"):          # v^j Lambda_j(v) decreases for v >= V_FAR: bound by the value at V_FAR
            far[X] = up(sum((abs(q2a(c)) * V ** p * Lf[j] for j, terms in POLY[X].items() for p, c in terms),
                            arb(0)))
        for X in ("T1", "T2", "T3"):
            far[X] = None                   # not used beyond V_FAR
        far["E"] = up((-V * V / 2).exp())
        far["Elo"] = arb(0)
        for k in (1, 2, 3):
            far[f"BE{k}"] = up((V * V / 2) ** k * (-V * V / 2).exp())
        far["dE1"] = up(V * (-V * V / 2).exp())
        far["dE2"] = up((V * V) * (-V * V / 2).exp())
        far["L0e"] = None
        self.far = far

    def sup(self, name, lo2, hi2):
        """sup of the per-cell bound over the cells [c_i, c_{i+1}] that meet [lo, hi], where lo2 = lo^2 and
        hi2 = hi^2 are exact rational numbers (hi2 = None: hi = infinity). The cells are selected exactly:
        c_{i+1}^2 >= lo2 and c_i^2 <= hi2 (cells that only touch the range are included)."""
        i0 = max(0, bisect_left(self.c2, lo2) - 1)
        i1 = len(self.rows) if hi2 is None else bisect_right(self.c2, hi2)
        vals = [self.rows[i][name] for i in range(i0, min(i1, len(self.rows)))]
        if hi2 is None or hi2 >= self.c2[-1]:
            vals.append(self.far[name])
        if any(x is None for x in vals):
            return None
        return umax(*vals) if vals else arb(0)


def derived(tab, lo2, hi2):
    """the sups used in the integrands, over v in [lo, hi]; lo2 = lo^2 and hi2 = hi^2 are exact (hi2 = None: infinity)"""
    s = {X: tab.sup(X, lo2, hi2) for X in NAMES}
    E = tab.sup("E", lo2, hi2)
    s["M"] = umin(1, E + ETA_M * s["D0"])
    s["b0"] = s["M"]
    for k in (1, 2, 3):
        s[f"b{k}"] = tab.sup(f"BE{k}", lo2, hi2) + ETA_M * s[f"B{k}"]
    s["L0e"] = tab.sup("L0e", lo2, hi2)
    return s


# ---------------------------------------------------------------- the third-derivative constant
def wconst(n):
    if n == 3:     # sum|w_i|^3 <= max|w_i| <= sqrt(2/3); |w|_1 <= 2 sqrt(2/3); 6|w1 w2 w3| <= 6/(3 sqrt 6)
        return arb(2).sqrt() / arb(3).sqrt(), 2 * arb(2).sqrt() / arb(3).sqrt(), 2 / arb(6).sqrt()
    return arb(n - 1).sqrt() / arb(n).sqrt(), arb(n).sqrt(), arb(n) ** arb("1.5")


def f_B(n, eps, s, d):
    """sup |d/dalpha D^3 P| (times u^0; B-form) with the differentiated factor taken from d"""
    W3, W21, W111 = wconst(n)
    zf = (n / (1 - q2a(eps))) ** 3
    M = s["M"]

    def Mp(k):
        return M ** max(n - k, 0)
    t1 = W3 * (d["B3"] * Mp(1) + (n - 1) * s["b3"] * d["D0"] * Mp(2))
    t2 = 3 * W21 * ((d["B2"] * s["b1"] + s["b2"] * d["B1"]) * Mp(2) + (n - 2) * s["b2"] * s["b1"] * d["D0"] * Mp(3))
    t3 = W111 * (3 * d["B1"] * s["b1"] ** 2 * Mp(3) + (n - 3) * s["b1"] ** 3 * d["D0"] * Mp(4))
    return zf * (t1 + t2 + t3)


def f_S(n, eps, s, d, t_lo):
    """sup |D^3 P| / eta (S-form) with one T-factor per product taken from d; for n = 3 the product of psi over the two
    other coordinates also <= e^{-(1 - z_i) u^2/2} prod (1 + eta L_0 e^{v^2/2}), u^2 = 3 t^2, 1 - z_i >= (2 - eps)/3"""
    W3, W21, W111 = wconst(n)
    e = q2a(eps)
    zf = (n / (1 - e)) ** 3
    M = s["M"]
    G1 = M ** (n - 1)
    if n == 3 and s["L0e"] is not None:
        tl = q2a(t_lo)
        G1 = umin(G1, (-(2 - e) * tl * tl / 2).exp() * (1 + ETA_M * s["L0e"]) ** 2)
    G2, G3 = M ** (n - 2), M ** max(n - 3, 0)
    return zf * (W3 * d["T3"] * G1 + 3 * ETA_M * W21 * d["T2"] * s["T1"] * G2
                 + ETA_M ** 2 * W111 * d["T1"] * s["T1"] ** 2 * G3)


def tail_t(eps, T):
    """sigma = sqrt(1 - eps), rho = log(sigma T)/(sigma T), and int_T^inf (log(sigma t)/(sigma t))^3 dt
    = Gamma(4, 2 log(sigma T))/(16 sigma)"""
    sg = (1 - q2a(eps)).sqrt()
    X = sg * T
    assert X >= V_TAIL
    return sg, X.log() / X, (2 * X.log()).gamma_upper(4) / (16 * sg)


def c3_bound(n, eps, tab, kap, form="B", T1=None):
    """c3 >= sup |D^3 Phi(z)[w,w,w]| / (eta |w|^3) over nz_m in [1 - eps, 1 + eps], eta in [0, ETA_M]:
    sqrt(n) (sum over t-cells of sup f times the length, + the far tail)"""
    cuts = tab.cuts
    sl2, sh2 = 1 - F(eps), 1 + F(eps)             # v^2 = (n z_m) t^2 lies in [sl2 ta^2, sh2 tb^2]
    total = arb(0)
    for i in range(len(cuts) - 1):
        ta, tb = cuts[i], cuts[i + 1]
        s = derived(tab, sl2 * ta * ta, sh2 * tb * tb)
        use_S = form == "S" and tb <= T1
        f = f_S(n, eps, s, s, ta) if use_S else f_B(n, eps, s, s)
        total += f * q2a(tb - ta)
    # t >= T: v >= sigma T >= V_TAIL, every factor X <= kappa_X log v/v <= kappa_X rho, and each term of f_B is a
    # product of n >= 3 factors, so f_B(t) <= f_B(kappa rho)/rho^3 (log(sigma t)/(sigma t))^3
    sg, rho, It = tail_t(eps, q2a(cuts[-1]))
    kr = {X: kap[X] * rho for X in kap}
    total += f_B(n, eps, kr, kr) / rho ** 3 * It
    return up(arb(n).sqrt() * total)


def c3_unif(n0, eps, tab, kap):
    """K with c3(n) <= K n^6 for every n >= n0: f_B <= (n/(1-eps))^3 n^{3/2} n H, all W's <= n^{3/2}, n - k <= n,
    M^{n-k} <= M^{n0-4}, and c3 = sqrt(n) int f"""
    cuts = tab.cuts
    sl2, sh2 = 1 - F(eps), 1 + F(eps)             # v^2 = (n z_m) t^2 lies in [sl2 ta^2, sh2 tb^2]

    def H(s, d):
        return (d["B3"] + s["b3"] * d["D0"] + 3 * (d["B2"] * s["b1"] + s["b2"] * d["B1"] + s["b2"] * s["b1"] * d["D0"])
                + 3 * d["B1"] * s["b1"] ** 2 + s["b1"] ** 3 * d["D0"]) * s["M"] ** (n0 - 4)
    total = arb(0)
    for i in range(len(cuts) - 1):
        ta, tb = cuts[i], cuts[i + 1]
        s = derived(tab, sl2 * ta * ta, sh2 * tb * tb)
        total += H(s, s) * q2a(tb - ta)
    sg, rho, It = tail_t(eps, q2a(cuts[-1]))
    kr = {X: kap[X] * rho for X in kap}
    assert n0 - 4 + 1 >= 3                       # every term has at least three factors
    total += H(kr, kr) / rho ** 3 * It
    return up((1 - q2a(eps)) ** -3 * total)


# ---------------------------------------------------------------- lambda_3 directly
def lam3_job(args):
    """enclosure of int_0^V_L3 g(v) dv, g = T2 psi^2 - T1^2 psi, for every eta in [ea, eb]: on each v-cell
    g(c) (b - a) +- h^2 sup|g'| (g(v) - g(c) <= |v - c| sup|g'|), g' = T2' psi^2 + 2 T2 psi psi' - 2 T1 T1' psi
    - T1^2 psi'"""
    ea, eb = q2a(F(*args[0])), q2a(F(*args[1]))
    al = ball(ea, eb)
    cuts = [c for c in vgrid() if c <= V_L3]
    if cuts[0] != 0 or cuts[-1] != V_L3:
        raise RuntimeError("lam3_job: V_L3 is not a cut of the v-grid")
    total = arb(0)
    for i in range(len(cuts) - 1):
        a, b = q2a(cuts[i]), q2a(cuts[i + 1])
        c = (a + b) / 2
        h = up((b - a) / 2)
        cu = ball(a, b)
        P = Dc(c, al, 0, 2)
        C = Dc(cu, al, 0, 3, 1)
        Cv = [P[0] + arb(0, h) * C[1]] + C[1:]
        Ec, Eu = Ederivs(c, 1), Ederivs(cu, 1)
        pc = Ec[0] + P[0]
        gc = combo("T2", c, P) * pc ** 2 - combo("T1", c, P) ** 2 * pc
        ps, dps = Eu[0] + Cv[0], Eu[1] + Cv[1]
        T1, T2 = combo("T1", cu, Cv), combo("T2", cu, Cv)
        dg = (combo_d("T2", cu, Cv) * ps ** 2 + 2 * T2 * ps * dps - 2 * T1 * combo_d("T1", cu, Cv) * ps
              - T1 ** 2 * dps)
        total += gc * (b - a) + arb(0, up(h * h * abs(dg)))
    return enc(total)


def lam3_tail(tab, kap):
    """int_{V_L3}^inf |g| <= int (b2 M^2 + b1^2 M) (any eta <= ETA_M), beyond V_FAR with the far decay"""
    cuts = tab.cuts
    if V_L3 not in cuts:                    # lam3_job integrates the cells up to V_L3
        raise RuntimeError("lam3_tail: V_L3 is not a cut of the v-grid")
    total = arb(0)
    for i in range(len(cuts) - 1):
        if cuts[i] >= V_L3:
            s = derived(tab, cuts[i] * cuts[i], cuts[i + 1] * cuts[i + 1])
            total += (s["b2"] * s["M"] ** 2 + s["b1"] ** 2 * s["M"]) * q2a(cuts[i + 1] - cuts[i])
    _, _, It = tail_t(F(0), q2a(cuts[-1]))
    total += (kap["b2"] * kap["M"] ** 2 + kap["b1"] ** 2 * kap["M"]) * It
    return up(total)


# ---------------------------------------------------------------- the eta-dependent quantities
def box_quant(tab, eb, nmax, cfar):
    """for eta <= eb: u_* (psi > 0 on [0, u_*)), and for odd n <= nmax
      Dd[n] >= D_n (direct, |psi| <= (eb L_0 - E)_+ on {psi < 0}),  K[n] with D_n <= eta^n K[n],
      Kc[n] with corr_n <= eta^{n-1} Kc[n]  (on {psi < 0}: |psi| <= eta L_0, E <= eta L_0, so
      |N1| <= |psi| v|psi'| + |psi| v^2 |psi''| + (v psi')^2 <= eta nu,
      nu = L_0 (v^2 E + eb v L_1) + L_0 (v^2 |v^2 - 1| E + eb v^2 L_2) + 2 v^4 E L_0 + 2 eb (v L_1)^2),
    and mu = sup (eb L_0 - E)_+, L0hat = sup L_0 over [u_*, inf). Beyond V_FAR: L_j <= c_j log v/v^{m_j}
    (cfar, m = 3, 2, 3), E-terms < e^{-80000}, and int_V^inf (log v)^k v^{-m} dv = Gamma(k+1, (m-1) log V)/(m-1)^{k+1}."""
    rows = tab.rows
    istar = next(i for i, r in enumerate(rows) if not (r["Elo"] - eb * r["D0"]) > 0)
    ustar = rows[istar]["vlo"]
    Dd = {n: arb(0) for n in range(3, nmax + 1, 2)}
    K = dict(Dd)
    Kc = dict(Dd)
    mu = arb(0)
    L0hat = arb(0)
    for r in rows[istar:]:
        vh, vl = r["vhi"], r["vlo"]
        L0, vL1, v2L2 = r["D0"], vh * r["D1"], vh * vh * r["D2"]
        Ev2 = up(vh * vh * r["E"])
        Ev4 = up(vh * vh * abs(vh * vh - 1) * r["E"]) if vl * vl >= 1 else up(vh * vh * umax(abs(vh * vh - 1),
                                                                                                arb(1)) * r["E"])
        Ev4b = up(vh ** 4 * r["E"])
        a = umax(0, eb * L0 - r["Elo"])
        w = vh - vl
        nu = L0 * (Ev2 + eb * vL1) + L0 * (Ev4 + eb * v2L2) + 2 * Ev4b * L0 + 2 * eb * vL1 ** 2
        mu = umax(mu, a)
        L0hat = umax(L0hat, L0)
        for n in Dd:
            Dd[n] += a ** n * w
            K[n] += L0 ** n * w
            Kc[n] += L0 ** (n - 2) * nu * w
    # [V_FAR, inf), lv = log v. The constants: cfar = (c0, c1, c2) are the c_j of far_kappa(V_FAR), certified there
    # from the far lemma (engine_sec.far_Lambda at V_FAR, as in cvx_sec.far_consts): L_j <= c_j lv/v^{m_j}, m = (3, 2, 3),
    # that is
    #     L0 <= c0 lv/v^3,    v L1 <= c1 lv/v,    v^2 L2 <= c2 lv/v.
    # E = e^{-v^2/2} exactly (the Gaussian term of psi; cf. r["E"] in Table). The terms of nu (docstring above) are of
    # two kinds.
    # (1) The E-terms: L0 v^2 E + L0 v^2 |v^2 - 1| E + 2 v^4 E L0 = L0 E (v^2 + v^2 (v^2 - 1) + 2 v^4) = 3 v^4 L0 E for
    #     v >= 1, so
    #         E-terms <= 4 v^4 L0 E <= 4 v^4 (c0 lv/v^3) e^{-v^2/2} = 4 c0 v lv e^{-v^2/2}.
    # (2) The other terms, eb L0 v L1 + eb L0 v^2 L2 + 2 eb (v L1)^2, are bounded in the loop below by
    #         B(v) = eb [c0 (c1 + c2) lv^2/v^4 + 2 c1^2 lv^2/v^2]   (from the three bounds above),
    #     and B(v) >= 2 eb c1^2 lv^2/v^2, as c0, c1, c2 >= 0.
    # Hence E-terms <= R(v) B(v) with
    #         R(v) = 4 c0 v lv e^{-v^2/2} / (2 eb c1^2 lv^2/v^2) = 2 c0 v^3 e^{-v^2/2} / (eb c1^2 lv).
    # Both kinds are multiplied by the same L0^{n-2} <= (c0 lv/v^3)^{n-2} in Kc[n], so the E-terms are absorbed by the
    # factor 1 + 1e-100 below if R(v) < 1e-100 for every v >= V_FAR. R decreases for v >= 2: log R = const + 3 log v
    # - v^2/2 - log lv has derivative 3/v - v - 1/(v lv) < 0 (3/v - v < 0 for v > sqrt 3, and 1/lv decreases). So
    # R(V_FAR) < 1e-100, checked here, suffices.
    V = arb(V_FAR)
    lV = V.log()
    c0, c1, c2 = cfar

    def I(k, m):
        return ((m - 1) * lV).gamma_upper(k + 1) / arb(m - 1) ** (k + 1)
    if not (V >= 2 and 2 * c0 * V ** 3 * (-(V * V) / 2).exp() / (eb * c1 * c1 * lV) < arb("1e-100")):
        raise RuntimeError("far part: the E-terms are not below 1e-100 times the bound for the other terms")
    aV = eb * c0 * lV / V ** 3
    mu = umax(mu, aV)
    L0hat = umax(L0hat, c0 * lV / V ** 3)
    for n in Dd:
        Dd[n] += (eb * c0) ** n * I(n, 3 * n)
        K[n] += c0 ** n * I(n, 3 * n)
        # L0^{n-2} nu <= c0^{n-2} lv^{n-2} v^{-3(n-2)} eb [c0 (c1 + c2) lv^2 v^{-4} + 2 c1^2 lv^2 v^{-2}]
        Kc[n] += (c0 ** (n - 2) * eb * (c0 * (c1 + c2) * I(n, 3 * n - 2) + 2 * c1 * c1 * I(n, 3 * n - 4))
                  * (1 + arb("1e-100")))
    for n in Dd:
        c = 2 * arb(n).sqrt()
        Dd[n], K[n], Kc[n] = up(c * Dd[n]), up(c * K[n]), up(Kc[n])
    return ustar, Dd, K, Kc, up(mu), up(L0hat)


def load_a():
    """per box of cvx_sec: the cells [s_lo, s_hi, q] with Qt/eta >= q, and the large-s bound"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "rig", "cvx_sec_cells.json")
    txt, inp = provenance.read_input(path)
    print(inp, flush=True)
    ltxt, linp = provenance.read_input(os.path.join(os.path.dirname(path), "cvx_sec.log"))
    print(linp, flush=True)
    if "result: all boxes certified" not in ltxt:
        raise RuntimeError("cvx_sec.log: not all boxes certified")
    provenance.check_output(ltxt, path, txt)       # the cells are those written by the run of that log
    J = json.loads(txt)
    if J["boxes"] != [[f"{a[0]}/{a[1]}", f"{b[0]}/{b[1]}"] for a, b in BOXES]:
        raise RuntimeError("the eta-boxes of the cells file are not BOXES")
    out = []
    for ib in range(len(BOXES)):
        cells = J["cells"][str(ib)]
        # the s-cells (float labels, compared exactly) tile [2, S0], and the last entry is the bound beyond S0
        if not (cells[0][0] == 2 and cells[-2][1] == S0 and cells[-1][:2] == [S0, "inf"]
                and all(cells[i][1] == cells[i + 1][0] and cells[i][0] < cells[i][1] for i in range(len(cells) - 2))):
            raise RuntimeError(f"the s-cells of box {ib} of the cells file do not tile [2, {S0}]")
        large = arb(F(cells[-1][2]).numerator) / F(cells[-1][2]).denominator
        cl = [(F(c[0]), F(c[1]), q2a(F(c[2]))) for c in cells[:-1]]
        out.append((cl, large))
    return out


def s35(x):
    return arb(x.numerator) ** arb("3.5") / arb(x.denominator) ** arb("3.5")


def a_bounds(cl, large, n, I=None):
    """m_n <= n^3.5 Qt(n)/eta, c_glob, c_loc (on I) from the part (a) cells (s-cell endpoints are labels: widened)"""
    tol = F(1, 10 ** 6)
    allm = lmin(*[arb((s35(lo - tol) * q).lower()) if q > 0 else q for lo, hi, q in cl], large)
    cglob = allm
    if n >= 4096:
        mn = large
    else:
        qs = [q for lo, hi, q in cl if lo - tol <= n <= hi + tol]
        mn = arb((s35(F(n)) * lmin(*qs)).lower())
    cloc = cglob
    if I is not None:
        qs = [arb((s35(lo - tol) * q).lower()) if q > 0 else q for lo, hi, q in cl
              if hi + tol >= I[0] and lo - tol <= I[1]]   # as in allm: a bound q <= 0 is kept as it is
        cloc = lmin(*qs)
    return mn, cglob, cloc


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4

    def log(msg):
        print(msg, flush=True)
    t0 = time.time()
    global M_B
    log(provenance.header())
    log("oddn_sec: for p in (2, 5/2] and every odd n >= 3 the diagonal sections are the only maximal ones")
    M_B, lines = read_M_B()
    for line in lines:
        log(line)
    log(f"part (b): l_3 - G >= {M_B.str(6)} eta on [5/4, 2] (tangent_sec_b.log)")
    PF = pif0_lo()
    BAR = PF * (arb(2).log() - PHI_B)
    assert BAR > 0
    log(f"Barthe: pi f(0) >= {PF.str(6)}, log 2 - (1 + log 5)/5 = {(arb(2).log() - PHI_B).str(6)}; "
        f"(o) needs D_n/eta < {BAR.str(6)}")
    cuts = vgrid()
    args = [((cuts[i].numerator, cuts[i].denominator), (cuts[i + 1].numerator, cuts[i + 1].denominator))
            for i in range(len(cuts) - 1)]
    with get_context("fork").Pool(jobs) as pool:
        data = pool.map(cell_job, args, chunksize=4)
    data = [[dec(t) for t in d] for d in data]
    tab = Table(cuts, data)
    kap, _ = far_kappa(V_TAIL)
    _, cfar = far_kappa(V_FAR)
    log(f"cell data: {len(cuts) - 1} v-cells on [0, {V_FAR}] ({time.time() - t0:.0f}s); far decay for v >= {V_TAIL}: "
        + ", ".join(f"kappa_{X} = {kap[X].str(3)}" for X in kap))

    # ---- lambda_3 directly, for the eta-parts with eta >= LAM3_FROM
    parts = [(F(*a0) + (F(*b0) - F(*a0)) * k / SPLIT, F(*a0) + (F(*b0) - F(*a0)) * (k + 1) / SPLIT)
             for a0, b0 in BOXES for k in range(SPLIT)]
    parts = [pt for pt in parts if pt[0] >= LAM3_FROM]
    with get_context("fork").Pool(jobs) as pool:
        ints = pool.map(lam3_job, [((x.numerator, x.denominator), (y.numerator, y.denominator)) for x, y in parts])
    tl3 = lam3_tail(tab, kap)
    lam3 = {}
    for (x, y), t in zip(parts, ints):
        I3 = dec(t) + arb(0, tl3)
        assert I3 < 0
        lam3[(x, y)] = arb((-9 * arb(3).sqrt() * arb(I3.upper()) / q2a(y)).lower())   # <= lambda_3/eta on [x, y]
    log(f"lambda_3 directly on {len(parts)} eta-parts with eta >= {float(LAM3_FROM)} (int beyond v = {V_L3}: "
        f"<= {tl3.str(3)}): lambda_3/eta >= {min(lam3.values()).str(4)} ({time.time() - t0:.0f}s)")

    # ---- third-derivative constants (uniform in alpha)
    c3 = {}
    for e in EPS3:
        cS = umin(*(c3_bound(3, e, tab, kap, "S", T1) for T1 in T1S))
        cB = c3_bound(3, e, tab, kap, "B")
        c3[(3, e)] = umin(cS, cB)
        log(f"  c3(n = 3, eps = {float(e):.3g}) <= {c3[(3, e)].str(4)}   (S-form {cS.str(4)}, B-form {cB.str(4)})")
    for n in range(5, N1_EXPL + 1, 2):
        for e in EPSN:
            c3[(n, e)] = c3_bound(n, e, tab, kap, "B")
        log(f"  c3(n = {n}, eps = " + ", ".join(f"{float(e):.3g}: {c3[(n, e)].str(4)}" for e in EPSN) + ")")
    n0 = N1_EXPL + 2
    EU = EPSN[-1]
    Ku = c3_unif(n0, EU, tab, kap)
    log(f"  c3(n, eps = {float(EU):.3g}) <= {Ku.str(4)} n^6 for every n >= {n0}  ({time.time() - t0:.0f}s)")

    # ---- the checks, per eta-box of cvx_sec cut into SPLIT parts
    abox = load_a()
    fail = False
    worst = {}
    for ib, (a0, b0) in enumerate(BOXES):
        fa, fb = F(*a0), F(*b0)
        cl, large = abox[ib]
        for k in range(SPLIT):
            ea_f, eb_f = fa + (fb - fa) * k / SPLIT, fa + (fb - fa) * (k + 1) / SPLIT
            ea, eb = q2a(ea_f), q2a(eb_f)
            ustar, Dd, K, Kc, mu, L0hat = box_quant(tab, eb, N1_EXPL, cfar[:3])
            fac = ea_f == 0          # eta -> 0: the factorized bounds D_n <= eta^n K_n
            lines = []
            for n in range(3, N1_EXPL + 1, 2):
                I = I_LOC if n == 3 else None
                mn, cg, cloc = a_bounds(cl, large, n, I)
                if fac:
                    Dq = eb ** (n - 1) * K[n]                     # >= D_n / eta for eta <= eb
                    r2 = Dq / (cloc / 2)
                else:
                    Dq = Dd[n] / ea
                    r2 = Dq / (cloc / 2)
                ok1 = cg / (2 * n * n) > Dq                       # (i)
                ok2 = M_B / 2 > Dq and BAR > Dq                   # (ii), (o)
                ok3 = True
                if I is not None:                                 # (iii) outside the local range
                    dl = min(F(1, n) - 1 / I[1], 1 / I[0] - F(1, n))
                    rho0sq = q2a(dl * dl * n / (n - 1))
                    ok3 = cg / 2 * rho0sq > Dq
                r = up(r2.sqrt())
                epsn = up(n * r * (arb(n - 1) / n).sqrt())
                elist = EPS3 if n == 3 else EPSN
                ec = next((e for e in elist if q2a(e) >= epsn), None)
                lam = 3 * (mn - arb(n) ** arb("2.5") / 2 * eb ** (n - 2) * Kc[n])   # <= 3 lambda_n / eta
                lamtxt = ""
                if n == 3 and (ea_f, eb_f) in lam3:
                    lamtxt = f" lambda_3/eta>={(lam / 3).str(3)} (formula), {lam3[(ea_f, eb_f)].str(4)} (direct)"
                    lam = lmax(lam, 3 * lam3[(ea_f, eb_f)])
                ok4 = ec is not None and lam > c3[(n, ec)] * r
                marg = (lam / (c3[(n, ec)] * r)) if ec is not None else arb(0)
                ok = ok1 and ok2 and ok3 and ok4
                fail = fail or not ok
                lines.append(f"n={n}: r={r.str(3)} eps={epsn.str(3)} 3lam/(eta c3 r)={marg.str(3)}" + lamtxt
                             + ("" if ok else f" FAIL({int(ok1)}{int(ok2)}{int(ok3)}{int(ok4)})"))
                if n not in worst or marg < worst[n][0]:
                    worst[n] = (marg, f"{ib}.{k + 1}")
            # n >= n0 by monotonicity in n
            n1 = N1_EXPL
            mg = lmin(*[arb((s35(lo - F(1, 10 ** 6)) * q).lower()) for lo, hi, q in cl], large)
            cg = mg
            if fac:
                rate = eb * L0hat                                 # D_{n+2} <= rate^2 D_n (factorized)
                Dq1 = eb ** (n1 - 1) * K[n1]
            else:
                rate = mu
                Dq1 = Dd[n1] / ea
            Dq0 = Dq1 * rate ** 2 * (arb(n0) / n1).sqrt()          # >= D_{n0}/eta (D_n = 2 sqrt(n) int ...)
            r0 = up((Dq0 / (cg / 2)).sqrt())
            eps0 = up(n0 * r0)
            cr = eb * L0hat
            lam0 = 3 * (mg - arb(n0) ** arb("2.5") / 2 * eb ** (n1 - 2) * Kc[n1] * cr ** (n0 - n1))
            # n^2 D_n, n^{5/2} corr_n and n^6 r_n decrease for n >= n0:
            # D_{n+2} <= mu^2 sqrt((n+2)/n) D_n, corr_{n+2} <= (eta L0hat)^2 corr_n, r_{n+2} <= mu (1+2/n)^{1/4} r_n
            okm = ((1 + arb(2) / n0) ** arb("6.25") * rate < 1 and (1 + arb(2) / n0) ** arb("2.5") * cr * cr < 1
                   and (1 + arb(2) / n0) ** arb("2.5") * rate * rate < 1)
            okt = (okm and cg / (2 * n0 * n0) > Dq0 and M_B / 2 > Dq0 and BAR > Dq0 and eps0 <= q2a(EU)
                   and lam0 > Ku * arb(n0) ** 6 * r0)
            fail = fail or not okt
            log(f"box {ib}.{k + 1}: eta in [{float(ea_f):.6g}, {float(eb_f):.6g}], u_* = {float(ustar.mid()):.4g}, "
                f"sup|psi| on psi<0 <= {mu.str(3)}; " + "; ".join(lines)
                + f"; n >= {n0}: {'ok' if okt else 'FAIL'} (margin {(lam0 / (Ku * arb(n0) ** 6 * r0)).str(3)})")
    log("smallest margins 3 lambda_n/(eta c3 r_n): " + ", ".join(f"n={n}: {v[0].str(3)} (box {v[1]})"
                                                                  for n, v in sorted(worst.items())))
    log(f"result: {'FAIL' if fail else 'every odd n certified'} ({time.time() - t0:.0f}s)")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
