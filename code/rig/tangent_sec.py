"""The tangent condition at s = 3 for Ball's function for sections near p = 2 (ball arithmetic, python-flint).

For p = 1/alpha in (2, 5/2], eta = 1/2 - alpha in (0, ETA_M], ETA_M = 1/10, we prove

  (b) G(s) < G(3) + G'(3)(s - 3) for every s in [S_LO, 2], S_LO = 5/4,

(unit vectors with a coordinate a_j^2 >= 1/S_LO are treated with Barthe's bound in oddn_sec.py), where
G(s) = sqrt(s) int_0^inf |psi(v)|^s dv (Ball's function; psi = characteristic function of the normalized
section variable, engine_sec). G is constant (= sqrt(pi/2)) in the Gaussian case, so with E = exp(-v^2/2)
  Qt_b(s) := G(3) + G'(3)(s - 3) - G(s) = int_0^inf [g_s(|psi|) - g_s(E)] dv,
  g_s(y) = -(K1/s) y^s + (K2/3) y^3 - K3 y^3 log y,  K1 = s^{3/2}, K2 = sqrt(3) (3 + s)/2, K3 = sqrt(3) (3 - s),
using G'(3) = G(3)/6 + sqrt(3) int |psi|^3 log|psi| dv; g_s'(y) = -K1 y^{s-1} + K2 y^2 - K3 y^2 (3 log y + 1).

The scheme is that of tangent.py (cells and Taylor data of cvx_sec, NS s-cells of [S_LO, 2] of width 1/32), with the
measure dv instead of (2/pi) du/u^2:
  [0, U_NEAR]       |g_s(psi) - g_s(E)| <= sup|g_s'| |D0|, |D0| = E |e^r - 1|, |r| <= eta rb (cumulant bound);
  Taylor cells      second-order Taylor model in eta, centered form in s; the eta-coefficients 0 and 1 also by a
                    centered form in v (value at the center of the cell, and the v-derivative over the cell);
  direct cells      (|psi| small on the box) value at eta_a and the Lipschitz bound |d/deta g_s(|psi|)|
                    <= G1(m) |psi_eta|, G1(m) = sup_{[0, m]} |g_s'|;
  crude cells, far  ||psi| - E| <= |D0| <= eta Lambda_0, so |g_s(|psi|) - g_s(E)| <= G1(m) eta Lambda_0.

Usage: tangent_sec.py [jobs] [boxes: "i j" range or "i,j,k" list]

Writes the provenance line first. When every box was run and certified, writes results/rig/tangent_sec_b_cells.json:
per box (label, eta range as exact fractions) every s-cell [s_lo, s_hi] (exact fractions) with a lower bound of Qt_b/eta
on the cell for every eta in the box (a decimal rounded down), and the hash of that file at the end of the output.
"""
import json
import os
import sys
import time
from fractions import Fraction
from multiprocessing import get_context

from flint import arb, arb_series

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import umin, lmin  # noqa: E402
from engine_sec import ball, Ederivs, enc, dec, coeffs  # noqa: E402
from cvx_sec import (U_NEAR, RHO, V_FAR, BOXES, KAPPA, fmt, ucells, lam_table, crude_select, near_consts, Dc,  # noqa: E402
                     centered, far_consts, down)
import provenance  # noqa: E402

SQ3 = arb(3).sqrt()
S_LO = Fraction(5, 4)              # the tangent condition is proved on [S_LO, 2]
NS = 24                            # s-cells of width 1/32 in [S_LO, 2]


def scells_b():
    assert S_LO + Fraction(NS, 32) == 2
    return [(arb(S_LO.numerator) / S_LO.denominator + arb(2 * i + 1) / 64, arb(1) / 64) for i in range(NS)]


# ---------------------------------------------------------------- the integrand
def Ks(s):
    return s * s.sqrt(), SQ3 * (3 + s) / 2, SQ3 * (3 - s)


def gdiff(u, E0, D0, s, ds=False, sign=1):
    """g_s(|psi|) - g_s(E) (or its s-derivative) for psi = E0 + D0 of the given sign; D0 arb or arb_series."""
    u2 = u * u
    Es = (-s * u2 / 2).exp()
    if sign > 0:
        L = (1 + D0 / E0).log()
        eL = (s * L).exp()
        Ps = Es * (eL - 1)                                  # psi^s - E^s
        P3 = 3 * E0 * E0 * D0 + 3 * E0 * D0 * D0 + D0 * D0 * D0
        a = E0 + D0
        P3l = P3 * (-u2 / 2) + a * a * a * L                # psi^3 log psi - E^3 log E
        Psl = Ps * (-u2 / 2) + Es * eL * L                  # psi^s log psi - E^s log E
    else:
        a = -(E0 + D0)
        la = a.log()
        As = (s * la).exp()
        Ps = As - Es
        P3 = a * a * a - E0 * E0 * E0
        P3l = a * a * a * la + E0 * E0 * E0 * u2 / 2
        Psl = As * la + Es * u2 / 2
    if not ds:
        return -s.sqrt() * Ps + SQ3 * (3 + s) * P3 / 6 - SQ3 * (3 - s) * P3l
    return -s.sqrt() * Psl - Ps / (2 * s.sqrt()) + SQ3 * P3 / 6 + SQ3 * P3l


def gdiff_du(u, E0, E1, D0, D1, s, sign=1):
    """d/du of g_s(|psi|) - g_s(E), psi = E0 + D0 of the given sign, with E1 = E', D1 = D' (difference form:
    g_s'(psi) psi' - g_s'(E) E' = [g_s'(psi) - g_s'(E)] E' + g_s'(psi) D1 for psi > 0)."""
    u2 = u * u
    K1, K2, K3 = Ks(s)
    Esm = (-(s - 1) * u2 / 2).exp()                         # E^{s-1}
    if sign > 0:
        L = (1 + D0 / E0).log()
        a = E0 + D0
        Q2 = 2 * E0 * D0 + D0 * D0                          # psi^2 - E^2
        dg = (-K1 * Esm * (((s - 1) * L).exp() - 1) + K2 * Q2
              - K3 * (Q2 * (1 - 3 * u2 / 2) + 3 * a * a * L))
        gpa = -K1 * Esm * ((s - 1) * L).exp() + K2 * a * a - K3 * a * a * (3 * (L - u2 / 2) + 1)
        fp = dg * E1 + gpa * D1
    else:
        a = -(E0 + D0)
        la = a.log()
        gpa = -K1 * ((s - 1) * la).exp() + K2 * a * a - K3 * a * a * (3 * la + 1)
        gpE = -K1 * Esm + K2 * E0 * E0 - K3 * E0 * E0 * (1 - 3 * u2 / 2)
        fp = -gpa * (E1 + D1) - gpE * E1
    return fp


def cell_job_b(args):
    """the Taylor data of cvx_sec.cell_job (eta-coefficients 0, 1 of D_j at eta_a and 2 over the box, j = 0..2, over
    the cell), followed by the coefficients 0, 1 of D at the center of the cell"""
    a, b, ea, eb = (dec(t) for t in args)
    al_a = ea
    box = ball(ea, eb)
    uc = (a + b) / 2
    h = arb(((b - a) / 2).upper())
    cu = ball(a, b)
    out, pc = [], []
    for k in (0, 1):
        if k == 0 and ea == 0:
            out += [arb(0)] * 3
            pc.append(arb(0))
            continue
        P = Dc(uc, al_a, k, 2)
        C = Dc(cu, al_a, k, 3, 1)
        out += [P[j] + arb(0, h) * C[j + 1] for j in range(3)]
        pc.append(P[0])
    out += centered(a, b, box, 2)
    return [enc(x) for x in out + pc]


def g_hull(m, s):
    """enclosure of g_s(a) over a in [0, m], m <= e^{-1/3} (each term monotone there)"""
    assert m < (-arb(1) / 3).exp()
    K1, K2, K3 = Ks(s)
    t1 = ball(-((m.log() * s).exp() * K1 / s).upper(), 0) if m > 0 else arb(0)
    t2 = ball(0, (K2 * m ** 3 / 3).upper())
    t3 = ball(0, (-K3 * m ** 3 * m.log()).upper()) if m > 0 else arb(0)
    return t1 + t2 + t3


def G1(m, s):
    """sup over a in (0, m] of |g_s'(a)|, m <= e^{-5/6}: g_s'(a) = -K1 a^{s-1} + K2 a^2 - K3 a^2 (3 log a + 1),
    each term bounded by its value at m (s >= 1; the s-cells lie in [S_LO, 2], and ball() rounds radii to 30 bits)."""
    m = arb(m.upper())
    assert m < (-arb(5) / 6).exp() and s.lower() > 1 - arb(2) ** -30
    K1, K2, K3 = Ks(s)
    return arb((K1 * (m.log() * (s - 1)).exp() + K2 * m * m + K3 * m * m * (-3 * m.log() - 1)).upper())


def g_value(u, E0, D0, s):
    """enclosure of g_s(|psi|) - g_s(E) on a cell (any sign of psi)"""
    p = E0 + D0
    if p.lower() > 0:
        return gdiff(u, E0, D0, s, sign=1)
    if p.upper() < 0:
        return gdiff(u, E0, D0, s, sign=-1)
    m = arb(abs(p).upper())
    K1, K2, K3 = Ks(s)
    gE = -K1 / s * (-s * u * u / 2).exp() + K2 / 3 * E0 ** 3 + K3 * E0 ** 3 * u * u / 2
    return g_hull(m, s) - gE


# ---------------------------------------------------------------- near zero, crude, far
def near_b(s, eb, consts, nsub=100):
    """L with int_0^{U_NEAR} q_b >= eta L for eta in (0, eb], s in the ball s"""
    th_lo, tha, Cr = consts
    r2 = RHO * RHO
    L = arb(0)
    for i in range(nsub):
        a, b = U_NEAR * i / nsub, U_NEAR * (i + 1) / nsub
        u = ball(a, b)
        u2 = u * u
        x = u2 / r2
        rb = tha * u2 * u2 / 8 + Cr * x ** 3 / (1 - x)      # |r| <= eta rb
        E0 = (-u2 / 2).exp()
        lo = E0 * (-eb * rb).exp()
        hi = E0 * (eb * rb).exp()
        aa = ball(lo.lower(), umin(hi, 1))
        K1, K2, K3 = Ks(s)
        gp = -K1 * (aa.log() * (s - 1)).exp() + K2 * aa * aa - K3 * aa * aa * (3 * aa.log() + 1)
        # |D0| <= E |r| e^{|r|} <= eta E rb e^{eb rb}
        bound = abs(gp) * E0 * rb * (eb * rb).exp()
        L -= (b - a) * arb(bound.upper())
    return L


def crude_b(u, w, L0, s, eb):
    E = Ederivs(u, 0)[0]
    m = arb(abs(E).upper()) + eb * L0
    return arb((w * L0 * G1(m, s)).upper())


def far_b(s, eb):
    """|int_{V_FAR}^inf q_b| <= eta B: Lambda_0(v) <= c0 log v / v^3 (cvx_sec.far_consts), |psi| <= m there, and
    int_V^inf log v/v^3 dv = (2 log V + 1)/(4 V^2)"""
    V = arb(V_FAR)
    c0, m0 = far_consts()[0]
    assert m0 == 3
    m = eb * c0 * V.log() / V ** 3 + arb("1e-500")
    return arb((G1(m, s) * c0 * (2 * V.log() + 1) / (4 * V * V)).upper())


# ---------------------------------------------------------------- per box
G = {}


def scell_job(idx):
    sc, hs = G["scells"][idx]
    sb = ball(sc - hs, sc + hs)
    Dl = G["Delta"]
    V = A = R = S = B = Vd = Ad = arb(0)
    for (a, b, c0, c1, c2, kind, p0, p1) in G["tcells"]:
        u = ball(a, b)
        w = b - a
        E0 = Ederivs(u, 0)[0]
        if kind == 0:
            Vd += w * arb(g_value(u, E0, c0[0], sb).lower())
            pbox = E0 + c0[0] + ball(0, Dl) * c1[0] + ball(0, Dl * Dl) * c2[0]
            psa = arb(abs(c1[0] + ball(0, Dl) * 2 * c2[0]).upper())
            Ad -= w * arb((G1(abs(pbox), sb) * psa).upper())
            continue
        Da = arb_series([c0[0], c1[0]], 2)
        uc = (a + b) / 2
        h = arb(((b - a) / 2).upper())
        q = coeffs(gdiff(uc, Ederivs(uc, 0)[0], arb_series([p0, p1], 2), sc, sign=kind), 2)
        E01 = Ederivs(u, 1)
        qd = coeffs(gdiff_du(u, E01[0], E01[1], Da, arb_series([c0[1], c1[1]], 2), sc, sign=kind), 2)
        q = [q[0] + arb(0, h) * qd[0], q[1] + arb(0, h) * qd[1]]
        qs = coeffs(gdiff(u, E0, Da, sb, ds=True, sign=kind), 2)
        Db = arb_series([c0[0] + ball(0, Dl) * c1[0] + ball(0, Dl * Dl) * c2[0], c1[0] + ball(0, Dl) * 2 * c2[0],
                         c2[0]], 3)
        R += w * coeffs(gdiff(u, E0, Db, sb, sign=kind), 3)[2]
        V += w * q[0]
        A += w * q[1]
        S += w * qs[0]
        B += w * qs[1]
    eb = G["eb"]
    crude = arb(0)
    for (u, w, L) in G["ccells"]:
        crude += crude_b(u, w, L[0], sb, eb)
    far = far_b(sb, eb)
    near = near_b(sb, eb, G["near"])
    K = near - crude - far
    V0 = arb(V.lower()) - hs * arb(abs(S).upper()) + Vd
    A0 = arb(A.lower()) - hs * arb(abs(B).upper()) + Ad
    Rm = lmin(R, 0)
    ea = G["ea"]
    lb_a = V0 + ea * K
    lb_b = V0 + Dl * (A0 + Dl * Rm) + (ea + Dl) * K
    return (idx, enc(lb_a), enc(lb_b), [enc(x) for x in (V, Vd, A, Ad, R, S, B, near, crude, far)])


def sub_boxes(split):
    """the eta-boxes of cvx_sec, box i cut into split.get(i, 1) equal parts; entries (label, eta_a, eta_b), exact"""
    out = []
    for i, (a, b) in enumerate(BOXES):
        fa, fb = Fraction(*a), Fraction(*b)
        m = split.get(i, 1)
        for k in range(m):
            lab = f"{i}" if m == 1 else f"{i}.{k + 1}"
            out.append((lab, fa + (fb - fa) * k / m, fa + (fb - fa) * (k + 1) / m))
    return out


def qarb(f):
    return arb(f.numerator) / f.denominator


def run_box(box, pool, lam, log):
    """cells of kind +1/-1 (Taylor, psi of that sign with |psi| >= KAPPA * variation over the box) or 0 (direct);
    in the first box the cells from the first one of kind != +1 on are crude cells"""
    lab, ea, eb = box[0], qarb(box[1]), qarb(box[2])
    Dl = eb - ea
    t0 = time.time()
    cuts = ucells()
    args = [(enc(cuts[i]), enc(cuts[i + 1]), enc(ea), enc(eb)) for i in range(len(cuts) - 1)]
    data = pool.map(cell_job_b, args, chunksize=4)
    tcells = []
    U1 = cuts[-1]
    for i, d in enumerate(data):
        a, b = cuts[i], cuts[i + 1]
        x = [dec(t) for t in d]
        c0, c1, c2, p0, p1 = x[0:3], x[3:6], x[6:9], x[9], x[10]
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
        tcells.append((a, b, c0, c1, c2, kind, p0, p1))
    ccells = crude_select(lam, tcells, U1)          # [U1, V_FAR], by the exact cuts
    nk = {k: sum(1 for t in tcells if t[5] == k) for k in (1, 0, -1)}
    log(f"box {lab}: eta in [{fmt(ea)}, {fmt(eb)}]  cells psi>0: {nk[1]}, direct: {nk[0]}, psi<0: {nk[-1]}, "
        f"up to {fmt(U1)}; crude cells {len(ccells)}  ({time.time() - t0:.0f}s)")
    G.update(dict(tcells=tcells, ccells=ccells, eb=eb, ea=ea, Delta=Dl, near=near_consts(eb), scells=scells_b()))


SPLIT = {}                         # boxes of cvx_sec cut into equal parts here


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    boxes = sub_boxes(SPLIT)
    if len(sys.argv) > 2:
        want = ([int(x) for x in sys.argv[2].split(",")] if "," in sys.argv[2]
                else list(range(int(sys.argv[2]), int(sys.argv[3]) + 1)))
        boxes = [bx for bx in boxes if int(bx[0].split(".")[0]) in want]

    def log(msg):
        print(msg, flush=True)
    log(provenance.header())
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "rig", "tangent_sec_b_cells.json")
    full = boxes == sub_boxes(SPLIT)
    if full and os.path.exists(out):
        os.remove(out)             # a run of all boxes that fails must not leave the cells of an earlier run
    ctx = get_context("fork")
    t0 = time.time()
    log(f"tangent_sec (b): G(s) < G(3) + G'(3)(s - 3) on [{S_LO}, 2] for eta = 1/2 - alpha in the boxes "
        + ", ".join(f"{lab}: [{a}, {b}]" for lab, a, b in boxes))
    with ctx.Pool(jobs) as pool:
        lam = lam_table(pool)
    log(f"Lambda table: {len(lam)} cells ({time.time() - t0:.0f}s)")
    fail = False
    cells = {}
    for box in boxes:
        with ctx.Pool(jobs) as pool:
            run_box(box, pool, lam, log)
        tb = time.time()
        with ctx.Pool(jobs) as pool:
            res = pool.map(scell_job, range(len(G["scells"])), chunksize=1)
        ea, eb = G["ea"], G["eb"]
        bmin = None
        for (idx, la, lb, parts) in res:
            la, lb = dec(la), dec(lb)
            sc, hs = G["scells"][idx]
            ok = lb > 0 and (la == 0 if ea == 0 else la > 0)
            m = (lb / eb).lower() if ea == 0 else lmin(la / ea, lb / eb)   # exact
            if not ok or idx % 4 == 0:
                log(f"  s in [{fmt(sc - hs, 5)}, {fmt(sc + hs, 5)}]: Qt_b/eta >= {fmt(m)}  {'ok' if ok else 'FAIL'}"
                    "   [V Vd A Ad R S B near crude far] " + " ".join(fmt(dec(t), 3) for t in parts))
            bmin = m if bmin is None or m < bmin else bmin
            fail = fail or not ok
            slo, shi = S_LO + Fraction(idx, 32), S_LO + Fraction(idx + 1, 32)         # the s-cell, exactly
            if not ((sc - hs).contains(arb(slo.numerator) / slo.denominator)
                    and (sc + hs).contains(arb(shi.numerator) / shi.denominator)):
                raise RuntimeError(f"s-cell {idx} is not [{slo}, {shi}]")
            cells.setdefault(box[0], []).append([str(slo), str(shi), down(m), ok])
        log(f"  box {box[0]}: min over s in [{S_LO}, 2] of Qt_b/eta >= {down(bmin, 6)} ({time.time() - tb:.0f}s)")
    log(f"result: {'FAIL' if fail else 'all boxes certified' if full else 'the boxes of this run certified, not all boxes'}"
        f" ({time.time() - t0:.0f}s)")
    if not fail and full:
        with open(out, "w") as f:
            json.dump({"boxes": [[lab, str(a), str(b)] for lab, a, b in boxes],
                       "note": "per box (label, eta_a, eta_b), the s-cells [s_lo, s_hi, m, ok] (exact fractions) with "
                               "Qt_b(s)/eta >= m on the cell for every eta in the box (m a decimal rounded down)",
                       "cells": cells}, f, indent=0)
        log(f"wrote {os.path.normpath(out)}")
        log(provenance.file_line("output", out))
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
