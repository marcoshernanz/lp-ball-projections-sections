"""Odd dimensions: for q in [1.9, 2) and every odd n >= 3 the diagonal projection is the only minimal one (ball
arithmetic, python-flint). Uses the results of cvx.py (part (a), read from results/rig/cvx_a_cells.json) and
tangent.py (part (b)).

Notation of cvx.py: alpha = 1/q in (1/2, ALPHA_M], eta = alpha - 1/2, psi = E + D the characteristic function of the
normalized marginal Z, D_j = d^j D/dv^j. For a in S^{n-1} put x = (a_1^2, ..., a_n^2), s_m = 1/x_m,
  Phi(x) = E|S_a| = (2/pi) int_0^inf (1 - P_x(u)) du/u^2,   P_x(u) = prod_m psi(sqrt(x_m) u),
x_d = (1/n, ..., 1/n) and w = x - x_d (sum w = 0).

Refined Haagerup bound. |P| <= prod |psi_m| <= sum x_m |psi_m|^{s_m} gives 1 - P >= 1 - sum x_m |psi_m|^{s_m} + 2 P_-,
so Phi(x) >= sum_m x_m F(s_m) + N(x), N(x) = (4/pi) int P_x(u)_- du/u^2 >= 0, with equality at x_d:
Phi(x_d) = F(n) + D_n, D_n = (4/(pi sqrt n)) int_{psi < 0} |psi(v)|^n dv/v^2. By (a) and (b), F >= l_n (the tangent
at n) on [1, inf), so sum x_m F(s_m) >= F(n) + |F'(n)| (n - N) + T(x), N = #{m: x_m > 0}, T = sum x_m (F - l_n)(s_m).

  (i)   N < n:  Phi(x) - Phi(x_d) >= |F'(n)| - D_n,  |F'(n)| = int_n^inf F'' >= c eta / (2 n^2),
        c = inf_{t >= 2} t^3 F''(t)/eta = (2/pi) inf s^2.5 Q(s)/eta (part (a)).
  (ii)  N = n, max x_m >= 1/2:  T >= x_m (F - l_3)(s_m) >= m_b eta / 2 (part (b); l_3 >= l_n on (-inf, 3]).
  (iii) N = n, all x_m <= 1/2:  int_n^s (s - t) t^{-3} dt = (s - n)^2/(2 n^2 s) and x_m (s_m - n)^2/(n^2 s_m) = w_m^2,
        so T >= (c'/2) eta |w|^2 when t^3 F'' >= c' eta between n and every s_m. With c' = c_loc on I = [S1, S2]
        (all s_m in I) and c' = c elsewhere (then |w| >= rho0), T > D_n unless |w| < r_n, r_n^2 = D_n/((c_loc/2) eta).
  (iv)  |w| <= r_n: Phi(x) - Phi(x_d) >= (lambda_n/2) |w|^2 - (eta c3/6) |w|^3 > 0 if r_n c3 eta < 3 lambda_n. Here
        D^2 Phi(x_d)[w, w] = (2/pi) |w|^2 (n^1.5/4) int psi^{n-2} N1 dv/v^2 (N1 as in cvx.py), and
        int |psi|^{n-2} N1/v^2 = 4n (Q(n) + int |psi|^{n-2} N2^2/v^2), so
          lambda_n >= (2/pi) [n^2.5 Q(n) - (n^1.5/2) corr_n],  corr_n = int_{psi<0} |psi|^{n-2} |N1| dv/v^2;
        c3 bounds |D^3 Phi(z)[w, w, w]| / (eta |w|^3) on the ball, uniformly in alpha (below).

Third derivative. Along w (sum w = 0) the factor e^{-u^2 sum z/2} is constant, so with R(y) = psi(sqrt y)/E(sqrt y) - 1,
P_z = e^{-u^2/2} prod_m (1 + R(z_m u^2)) and, with S_k(y) = e^{-y/2} R^(k)(y), v_m = sqrt(z_m) u, psi_m = psi(v_m),
  D^3 P[w,w,w] = u^6 [sum_i w_i^3 S_3 prod_{m!=i} psi_m + 3 sum_{i!=k} w_i^2 w_k S_2(y_i) S_1(y_k) prod_{m!=i,k} psi_m
                      + sum_{i,j,k distinct} w_i w_j w_k S_1 S_1 S_1 prod_{others} psi_m],
  u^{2k} S_k(z u^2) = z^{-k} T_k(v),  T_k = sum_i C(k,i) (v^2/2)^{k-i} B_i^D,  B_i^D(v) = v^{2i} (d/dy)^i D(sqrt y)|_{y=v^2}:
  T_1 = v^2 D/2 + v D'/2, T_2 = v^4 D/4 + (v^3/2 - v/4) D' + v^2 D''/4,
  T_3 = v^6 D/8 + (3v^5 - 3v^3 + 3v) D'/8 + (3v^4 - 3v^2) D''/8 + v^3 D'''/8   ("S-form", every factor T_k is O(eta)).
For large u the S-form loses (R grows like e^{y/2}), and there the "B-form" is used: D^3 P[w,w,w] is the sum over
(i, j, k) of w_i w_j w_k prod_m z_m^{-mu_m} B_{mu_m}(v_m) (mu_m = multiplicity of m in (i, j, k), B_k = v^{2k}
(d/dy)^k psi(sqrt y)), which vanishes at alpha = 1/2 for every z (the Gaussian product depends on sum z only), so
|D^3 P| <= eta sup_alpha |d/dalpha D^3 P| (product rule, one factor differentiated). With nz_m in [1 - eps, 1 + eps]
(eps = n r_n sqrt((n-1)/n)), the substitution u = sqrt(n) t gives v_m in [sqrt(1-eps) t, sqrt(1+eps) t].

Sup data per v-cell (alpha in [1/2, ALPHA_M], NSUB alpha-sub-boxes): L_j >= |d/dalpha D_j|, tau_k >= |d/dalpha T_k|,
beta_k >= |d/dalpha B_k^D|, each by a centered form in v; on [0, H_A] series bounds |d/dalpha X(v)| <= A_X v^4 from the
moments; beyond V_FAR the far lemma (engine.far_Lambda). Usage: oddn.py [jobs]
"""
import json
import os
import sys
import time
from bisect import bisect_left, bisect_right
from fractions import Fraction as F
from multiprocessing import get_context

from flint import arb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import HALF, ETA_M, ball, enc, dec, mom_coeffs, mom_tail, KMOM, far_Lambda, umax, umin, lmin  # noqa: E402
from cvx import Dc, BOXES, V_FAR, S0  # noqa: E402
import provenance  # noqa: E402

PI = arb.pi()
TWO_PI = 2 / PI
NSUB = 4
SUBS = [ball(HALF + ETA_M * k / NSUB, HALF + ETA_M * (k + 1) / NSUB) for k in range(NSUB)]
H_A = F(1, 8)                      # the series bounds A_X hold on [0, H_A]
M_B = arb("0.0246")                # part (b): F - l_3 >= M_B eta on [1, 2] (min over the boxes in tangent_b.log)


def check_M_B():
    """M_B is at most every per-box minimum certified in results/rig/tangent_b.log and at most every cell bound of
    tangent_b_cells.json, the file written by that run (after cells_min checks that its cells cover s in [1, 2] for
    every eta); returns the '# input' lines"""
    import re
    rig = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "rig")
    txt, inp = provenance.read_input(os.path.join(rig, "tangent_b.log"))
    if "result: all boxes certified" not in txt:
        raise RuntimeError("tangent_b.log: not all boxes certified")
    mins = [arb(x) for x in re.findall(r"min over s in \[1, 2\] of Q_b/eta >= ([0-9.e+-]+)", txt)]
    lines = [inp]
    cpath = os.path.join(rig, "tangent_b_cells.json")
    ctxt, inp = provenance.read_input(cpath)
    provenance.check_output(txt, cpath, ctxt)
    J = json.loads(ctxt)
    if not (len(mins) == len(J["boxes"]) and all(M_B <= m for m in mins)):
        raise RuntimeError("M_B exceeds a minimum in tangent_b.log, or the log has not one minimum for each box")
    if not F("0.0246") <= cells_min(J, F(1), F(2)):
        raise RuntimeError("M_B exceeds a cell bound in tangent_b_cells.json")
    lines.append(inp)
    return lines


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


def q2a(f):
    return arb(f.numerator) / f.denominator


def up(x):
    return arb(x.upper())


def falling(a, j):
    out = 1
    for i in range(j):
        out *= a - i
    return out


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
SER = ["D0", "T1", "T2", "T3", "B1", "B2", "B3"]       # the O(v^4) quantities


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
    for sb in SUBS:
        P = Dc(c, sb, 1, 3)
        C = Dc(cu, sb, 1, 4)
        for X in NAMES:
            cen = combo(X, c, P) + arb(0, h) * combo_d(X, cu, C)
            out[X] = umax(out[X], umin(abs(cen), abs(combo(X, cu, C))))
    return [enc(out[X]) for X in NAMES]


def series_A(H):
    """A_X with |d/dalpha X(v)| <= A_X v^4 on [0, H] (moment series: d/dalpha D_j = sum_k c_k' (2k)_j v^{2k-j})"""
    H = q2a(H)
    A = {X: arb(0) for X in SER}
    for sb in SUBS:
        cs = mom_coeffs(sb, 2)
        for X in SER:
            acc = arb(0)
            for j, terms in POLY[X].items():
                for (l, cf) in terms:
                    for k in range(2, KMOM + 1):
                        e = l + 2 * k - j
                        assert e >= 4
                        acc += abs(cs[k][1]) * abs(q2a(cf)) * falling(2 * k, j) * H ** (e - 4)
                    acc += abs(q2a(cf)) * H ** l * mom_tail(H, j, 1) / H ** 4
            A[X] = umax(A[X], acc)
    return A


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


def c3_bound(n, eps, tab, A, form="B", T1=None):
    """c3 >= sup |D^3 Phi(z)[w,w,w]| / (eta |w|^3) over nz_m in [1 - eps, 1 + eps], alpha in [1/2, ALPHA_M]"""
    cuts = tab.cuts
    sl2, sh2 = 1 - F(eps), 1 + F(eps)             # v^2 = (n z_m) t^2 lies in [sl2 ta^2, sh2 tb^2]
    total = arb(0)
    for i in range(len(cuts) - 1):
        ta, tb = cuts[i], cuts[i + 1]
        s = derived(tab, sl2 * ta * ta, sh2 * tb * tb)
        use_S = form == "S" and tb <= T1
        if i == 0:
            # [0, 1/16]: v <= sqrt(1+eps)/16 <= H_A, the differentiated factor <= A_X v^4 <= A_X (1+eps)^2 t^4
            assert sh2 * tb * tb <= H_A * H_A
            s0 = derived(tab, F(0), H_A * H_A)
            dA = {X: A[X] * (1 + q2a(eps)) ** 2 for X in SER}
            f = f_S(n, eps, s0, dA, ta) if use_S else f_B(n, eps, s0, dA)
            total += f * q2a(tb) ** 3 / 3
            continue
        f = f_S(n, eps, s, s, ta) if use_S else f_B(n, eps, s, s)
        total += f * (1 / q2a(ta) - 1 / q2a(tb))
    s = derived(tab, sl2 * cuts[-1] * cuts[-1], None)
    total += f_B(n, eps, s, s) / q2a(cuts[-1])
    return up(TWO_PI / arb(n).sqrt() * total)


def c3_unif(n0, eps, tab, A):
    """K with c3(n) <= K n^5 for every n >= n0 (all W's <= n^1.5, n - k <= n, M^{n-k} <= M^{n0-4})"""
    cuts = tab.cuts
    sl2, sh2 = 1 - F(eps), 1 + F(eps)             # v^2 = (n z_m) t^2 lies in [sl2 ta^2, sh2 tb^2]

    def H(s, d):
        return (d["B3"] + s["b3"] * d["D0"] + 3 * (d["B2"] * s["b1"] + s["b2"] * d["B1"] + s["b2"] * s["b1"] * d["D0"])
                + 3 * d["B1"] * s["b1"] ** 2 + s["b1"] ** 3 * d["D0"]) * s["M"] ** (n0 - 4)
    total = arb(0)
    for i in range(len(cuts) - 1):
        ta, tb = cuts[i], cuts[i + 1]
        if i == 0:
            s0 = derived(tab, F(0), H_A * H_A)
            dA = {X: A[X] * (1 + q2a(eps)) ** 2 for X in SER}
            total += H(s0, dA) * q2a(tb) ** 3 / 3
            continue
        s = derived(tab, sl2 * ta * ta, sh2 * tb * tb)
        total += H(s, s) * (1 / q2a(ta) - 1 / q2a(tb))
    s = derived(tab, sl2 * cuts[-1] * cuts[-1], None)
    total += H(s, s) / q2a(cuts[-1])
    return up(TWO_PI * (1 - q2a(eps)) ** -3 * total)


# ---------------------------------------------------------------- the eta-dependent quantities
def box_quant(tab, eb, nmax):
    """for eta <= eb: u_* (psi > 0 on [0, u_*)), and for odd n <= nmax
      Dd[n] >= D_n (direct, |psi| <= (eb L_0 - E)_+ on {psi < 0}),  K[n] with D_n <= eta^n K[n],
      Kc[n] with corr_n <= eta^{n-1} Kc[n]  (on {psi < 0}: |psi| <= eta L_0, E <= eta L_0, so
      |N1| <= |psi| v|psi'| + |psi| v^2 |psi''| + (v psi')^2 <= eta nu,
      nu = L_0 (v^2 E + eb v L_1) + L_0 (v^2 |v^2 - 1| E + eb v^2 L_2) + 2 v^4 E L_0 + 2 eb (v L_1)^2),
    and mu = sup (eb L_0 - E)_+, L0hat = sup L_0 over [u_*, inf)."""
    rows = tab.rows
    istar = next(i for i, r in enumerate(rows) if not (r["Elo"] - eb * r["D0"]) > 0)
    ustar = rows[istar]["vlo"]
    Dd = {n: arb(0) for n in range(3, nmax + 1, 2)}
    K = dict(Dd)
    Kc = dict(Dd)
    mu = arb(0)
    L0hat = arb(0)
    ext = rows[istar:] + [None]
    for r in ext:
        if r is None:                                   # [V_FAR, inf): every factor decreases, int dv/v^2 = 1/V_FAR
            V = arb(V_FAR)
            f = tab.far
            L0, vL1, v2L2 = f["D0"], V * f["D1"], V * V * f["D2"]
            Ev2, Ev4 = f["dE1"] * V, f["dE2"] * V * V      # >= v^2 E, v^2 |v^2 - 1| E at V_FAR (decreasing)
            Ev4b = up(V ** 4 * (-V * V / 2).exp())
            a = eb * L0
            w = 1 / V
        else:
            vh, vl = r["vhi"], r["vlo"]
            L0, vL1, v2L2 = r["D0"], vh * r["D1"], vh * vh * r["D2"]
            Ev2 = up(vh * vh * r["E"])
            Ev4 = up(vh * vh * abs(vh * vh - 1) * r["E"]) if vl * vl >= 1 else up(vh * vh * umax(abs(vh * vh - 1),
                                                                                                    arb(1)) * r["E"])
            Ev4b = up(vh ** 4 * r["E"])
            a = umax(0, eb * L0 - r["Elo"])
            w = 1 / vl - 1 / vh
        nu = L0 * (Ev2 + eb * vL1) + L0 * (Ev4 + eb * v2L2) + 2 * Ev4b * L0 + 2 * eb * vL1 ** 2
        mu = umax(mu, a)
        L0hat = umax(L0hat, L0)
        for n in Dd:
            Dd[n] += a ** n * w
            K[n] += L0 ** n * w
            Kc[n] += L0 ** (n - 2) * nu * w
    for n in Dd:
        c = 4 / (PI * arb(n).sqrt())
        Dd[n], K[n], Kc[n] = up(c * Dd[n]), up(c * K[n]), up(Kc[n])
    return ustar, Dd, K, Kc, up(mu), up(L0hat)


def load_a():
    """per box of cvx: c (inf over [2, inf) of t^3 F''/eta), the cells [s_lo, s_hi, q] with Q/eta >= q"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "rig", "cvx_a_cells.json")
    txt, inp = provenance.read_input(path)
    print(inp, flush=True)
    ltxt, linp = provenance.read_input(os.path.join(os.path.dirname(path), "cvx_a.log"))
    print(linp, flush=True)
    if "result: all boxes certified" not in ltxt:
        raise RuntimeError("cvx_a.log: not all boxes certified")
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


def s25(x):
    return arb(x.numerator) ** arb("2.5") / arb(x.denominator) ** arb("2.5")


def a_bounds(cl, large, n, I=None):
    """m_n <= n^2.5 Q(n)/eta, c_glob, c_loc (on I) from the part (a) cells (s-cell endpoints are labels: widened)"""
    tol = F(1, 10 ** 6)
    allm = lmin(*[up(arb((s25(lo - tol) * q).lower())) if q > 0 else q for lo, hi, q in cl], large)
    cglob = TWO_PI * allm
    if n >= 4096:
        mn = large
    else:
        qs = [q for lo, hi, q in cl if lo - tol <= n <= hi + tol]
        mn = arb((s25(F(n)) * lmin(*qs)).lower())
    cloc = cglob
    if I is not None:
        qs = [arb((s25(lo - tol) * q).lower()) if q > 0 else q for lo, hi, q in cl
              if hi + tol >= I[0] and lo - tol <= I[1]]   # as in allm: a bound q <= 0 is kept as it is
        cloc = TWO_PI * lmin(*qs)
    return mn, cglob, cloc


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4

    def log(msg):
        print(msg, flush=True)
    t0 = time.time()
    log(provenance.header())
    log("oddn: for q in [1.9, 2) and every odd n >= 3 the diagonal projection is the only minimal one")
    for line in check_M_B():
        log(line)
    cuts = vgrid()
    args = [((cuts[i].numerator, cuts[i].denominator), (cuts[i + 1].numerator, cuts[i + 1].denominator))
            for i in range(len(cuts) - 1)]
    with get_context("fork").Pool(jobs) as pool:
        data = pool.map(cell_job, args, chunksize=4)
    data = [[dec(t) for t in d] for d in data]
    tab = Table(cuts, data)
    A = series_A(H_A)
    log(f"cell data: {len(cuts) - 1} v-cells on [0, {V_FAR}] ({time.time() - t0:.0f}s); series bounds on [0, 1/8]: "
        + ", ".join(f"A_{X} = {A[X].str(3)}" for X in SER))

    # ---- third-derivative constants (uniform in alpha)
    c3 = {}
    for e in EPS3:
        cS = umin(*(c3_bound(3, e, tab, A, "S", T1) for T1 in T1S))
        cB = c3_bound(3, e, tab, A, "B")
        c3[(3, e)] = umin(cS, cB)
        log(f"  c3(n = 3, eps = {float(e):.3g}) <= {c3[(3, e)].str(4)}   (S-form {cS.str(4)}, B-form {cB.str(4)})")
    for n in range(5, N1_EXPL + 1, 2):
        for e in EPSN:
            c3[(n, e)] = c3_bound(n, e, tab, A, "B")
        log(f"  c3(n = {n}, eps = " + ", ".join(f"{float(e):.3g}: {c3[(n, e)].str(4)}" for e in EPSN) + ")")
    n0 = N1_EXPL + 2
    EU = EPSN[-1]
    Ku = c3_unif(n0, EU, tab, A)
    log(f"  c3(n, eps = {float(EU):.3g}) <= {Ku.str(4)} n^5 for every n >= {n0}  ({time.time() - t0:.0f}s)")

    # ---- the checks, per eta-box of cvx cut into SPLIT parts
    abox = load_a()
    fail = False
    worst = {}
    for ib, (a0, b0) in enumerate(BOXES):
        fa, fb = F(*a0), F(*b0)
        cl, large = abox[ib]
        for k in range(SPLIT):
            ea_f, eb_f = fa + (fb - fa) * k / SPLIT, fa + (fb - fa) * (k + 1) / SPLIT
            ea, eb = q2a(ea_f), q2a(eb_f)
            ustar, Dd, K, Kc, mu, L0hat = box_quant(tab, eb, N1_EXPL)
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
                ok2 = M_B / 2 > Dq                                # (ii)
                ok3 = True
                if I is not None:                                 # (iii) outside the local range
                    dl = min(F(1, n) - 1 / I[1], 1 / I[0] - F(1, n))
                    rho0sq = q2a(dl * dl * n / (n - 1))
                    ok3 = cg / 2 * rho0sq > Dq
                r = up(r2.sqrt())
                epsn = up(n * r * (arb(n - 1) / n).sqrt())
                elist = EPS3 if n == 3 else EPSN
                ec = next((e for e in elist if q2a(e) >= epsn), None)
                lam = 3 * TWO_PI * (mn - arb(n) ** arb("1.5") / 2 * eb ** (n - 2) * Kc[n])   # 3 lambda_n / eta
                ok4 = ec is not None and lam > c3[(n, ec)] * r
                marg = (lam / (c3[(n, ec)] * r)) if ec is not None else arb(0)
                ok = ok1 and ok2 and ok3 and ok4
                fail = fail or not ok
                lines.append(f"n={n}: r={r.str(3)} eps={epsn.str(3)} 3lam/(eta c3 r)={marg.str(3)}"
                             + ("" if ok else f" FAIL({int(ok1)}{int(ok2)}{int(ok3)}{int(ok4)})"))
                if n not in worst or marg < worst[n][0]:
                    worst[n] = (marg, f"{ib}.{k + 1}")
            # n >= n0 by monotonicity in n
            n1 = N1_EXPL
            mg = lmin(*[up(arb((s25(lo - F(1, 10 ** 6)) * q).lower())) for lo, hi, q in cl], large)
            cg = TWO_PI * mg
            if fac:
                rate = eb * L0hat                                 # D_{n+2} <= rate^2 D_n (factorized)
                Dq1 = eb ** (n1 - 1) * K[n1]
            else:
                rate = mu
                Dq1 = Dd[n1] / ea
            Dq0 = Dq1 * rate ** 2 * (arb(n1) / n0).sqrt()          # >= D_{n0}/eta
            r0 = up((Dq0 / (cg / 2)).sqrt())
            eps0 = up(n0 * r0)
            cr = eb * L0hat
            lam0 = 3 * TWO_PI * (mg - arb(n0) ** arb("1.5") / 2 * eb ** (n1 - 2) * Kc[n1] * cr ** (n0 - n1))
            okm = ((1 + arb(2) / n0) ** arb("4.75") * rate < 1 and (1 + arb(2) / n0) ** arb("1.5") * cr * cr < 1
                   and (1 + arb(2) / n0) ** arb("1.5") * rate * rate < 1)
            okt = (okm and cg / (2 * n0 * n0) > Dq0 and M_B / 2 > Dq0 and eps0 <= q2a(EU)
                   and lam0 > Ku * arb(n0) ** 5 * r0)
            fail = fail or not okt
            log(f"box {ib}.{k + 1}: eta in [{float(ea_f):.6g}, {float(eb_f):.6g}], u_* = {float(ustar.mid()):.4g}, "
                f"sup|psi| on psi<0 <= {mu.str(3)}; " + "; ".join(lines)
                + f"; n >= {n0}: {'ok' if okt else 'FAIL'} (margin {(lam0 / (Ku * arb(n0) ** 5 * r0)).str(3)})")
    log("smallest margins 3 lambda_n/(eta c3 r_n): " + ", ".join(f"n={n}: {v[0].str(3)} (box {v[1]})"
                                                                  for n, v in sorted(worst.items())))
    log(f"result: {'FAIL' if fail else 'every odd n certified'} ({time.time() - t0:.0f}s)")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
