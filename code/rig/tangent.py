"""The tangent condition at s = 3 for Haagerup's function near q = 2 (ball arithmetic, python-flint).

For alpha = 1/q in (1/2, ALPHA_M], ALPHA_M = 10/19 (q in [1.9, 2)), we prove

  (b) F(s) > F(3) + F'(3)(s - 3) for every s in [1, 2],

where F(s) = (2/(pi sqrt s)) int_0^inf (1 - |psi(u)|^s) du/u^2. With E = exp(-u^2/2) (F is constant in the Gaussian
case, F' = 0),
  Q_b(s) := F(s) - F(3) - F'(3)(s - 3) = (2/pi) int_0^inf [g_s(|psi|) - g_s(E)] du/u^2,
  g_s(a) = -a^s/sqrt(s) + (9 - s) a^3/(6 sqrt 3) - (3 - s) a^3 log(a)/sqrt 3,
using F'(3) = -F(3)/6 - (2/(pi sqrt 3)) int |psi|^3 log|psi| du/u^2.

The scheme is that of cvx.py (same alpha-boxes, cells and Taylor data; box 24 cut into SPLIT[24] parts), with
s-cells of [1, 2]:
  [0, U_NEAR]       |g_s(psi) - g_s(E)| <= sup|g_s'| |D0|, |D0| = E |e^r - 1|, |r| <= eta rb (cumulant bound);
  Taylor cells      second-order Taylor model in alpha, centered form in s (psi > 0 or psi < 0 on the box); the
                    alpha-coefficients 0 and 1 also by a centered form in u (value at the center of the cell, and
                    the u-derivative over the cell in difference form, gdiff_du), since the margin is a few
                    hundredths of eta and the plain enclosure of E over a cell loses too much;
  direct cells      (|psi| small on the box) value at alpha_a and the Lipschitz bound |d/dalpha g_s(|psi|)|
                    <= G1(m) |psi_alpha|, G1(m) = sup_{[0, m]} |g_s'|;
  crude cells, far  ||psi| - E| <= |D0| <= eta Lambda_0, so |g_s(|psi|) - g_s(E)| <= G1(m) eta Lambda_0.

Usage: tangent.py [jobs] [boxes: "i j" range or "i,j,k" list]

Writes the provenance line first. When every box was run and certified, writes results/rig/tangent_b_cells.json: per box
(label, eta range as exact fractions) every s-cell [s_lo, s_hi] (exact fractions) with a lower bound of Q_b/eta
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
from engine import HALF, ball, Ederivs, far_Lambda, enc, dec, coeffs, umax, umin, lmin  # noqa: E402
from cvx import (U_NEAR, RHO, V_FAR, BOXES, KAPPA, fmt, ucells, lam_table, crude_select, near_consts, Dc,  # noqa: E402
                 centered, down)
import provenance  # noqa: E402

SQ3 = arb(3).sqrt()
TWO_PI = 2 / arb.pi()
NS = 32                            # s-cells of width 1/NS in [1, 2]


def scells_b():
    return [(1 + (arb(2 * i + 1) / (2 * NS)), arb(1) / (2 * NS)) for i in range(NS)]


# ---------------------------------------------------------------- the integrand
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
        return -Ps / s.sqrt() + (9 - s) * P3 / (6 * SQ3) - (3 - s) * P3l / SQ3
    return -Psl / s.sqrt() + Ps / (2 * s * s.sqrt()) - P3 / (6 * SQ3) + P3l / SQ3


def gdiff_du(u, E0, E1, D0, D1, s, sign=1):
    """d/du of (g_s(|psi|) - g_s(E))/u^2, psi = E0 + D0 of the given sign, with E1 = E', D1 = D' (difference form:
    g_s'(psi) psi' - g_s'(E) E' = [g_s'(psi) - g_s'(E)] E' + g_s'(psi) D1 for psi > 0)."""
    u2 = u * u
    c1 = (9 - s) / (6 * SQ3)
    c2 = (3 - s) / SQ3
    Esm = (-(s - 1) * u2 / 2).exp()                         # E^{s-1}
    if sign > 0:
        L = (1 + D0 / E0).log()
        a = E0 + D0
        Q2 = 2 * E0 * D0 + D0 * D0                          # psi^2 - E^2
        dg = (-s.sqrt() * Esm * (((s - 1) * L).exp() - 1) + 3 * c1 * Q2
              - c2 * (Q2 * (1 - 3 * u2 / 2) + 3 * a * a * L))
        gpa = -s.sqrt() * Esm * ((s - 1) * L).exp() + 3 * c1 * a * a - c2 * a * a * (3 * (L - u2 / 2) + 1)
        fp = dg * E1 + gpa * D1
    else:
        a = -(E0 + D0)
        la = a.log()
        gpa = -s.sqrt() * ((s - 1) * la).exp() + 3 * c1 * a * a - c2 * a * a * (3 * la + 1)
        gpE = -s.sqrt() * Esm + 3 * c1 * E0 * E0 - c2 * E0 * E0 * (1 - 3 * u2 / 2)
        fp = -gpa * (E1 + D1) - gpE * E1
    return fp / u2 - 2 * gdiff(u, E0, D0, s, sign=sign) / (u2 * u)


def cell_job_b(args):
    """the Taylor data of cvx.cell_job (alpha-coefficients 0, 1 of D_j at alpha_a and 2 over the box, j = 0..2, over
    the cell), followed by the coefficients 0, 1 of D at the center of the cell"""
    a, b, ea, eb = (dec(t) for t in args)
    al_a = HALF + ea
    box = ball(al_a, HALF + eb)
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
    t1 = ball(-(m.log() * s).exp().upper() / s.sqrt().lower(), 0) if m > 0 else arb(0)
    t2 = ball(0, ((9 - s) * m ** 3 / (6 * SQ3)).upper())
    t3 = ball(0, (-(3 - s) * m ** 3 * m.log() / SQ3).upper()) if m > 0 else arb(0)
    return t1 + t2 + t3


def G1(m, s):
    """sup over a in (0, m] of |g_s'(a)|, m <= e^{-5/6}: g_s'(a) = -sqrt(s) a^{s-1} + (9-s) a^2/(2 sqrt 3)
    - (3-s) a^2 (3 log a + 1)/sqrt 3, each term bounded by its value at m."""
    m = arb(m.upper())
    assert m < (-arb(5) / 6).exp()
    return arb((s.sqrt() * (m.log() * (s - 1)).exp() + (9 - s) * m * m / (2 * SQ3)
                + (3 - s) * m * m * (-3 * m.log() - 1) / SQ3).upper())


def g_value(u, E0, D0, s):
    """enclosure of g_s(|psi|) - g_s(E) on a cell (any sign of psi)"""
    p = E0 + D0
    if p.lower() > 0:
        return gdiff(u, E0, D0, s, sign=1)
    if p.upper() < 0:
        return gdiff(u, E0, D0, s, sign=-1)
    m = arb(abs(p).upper())
    gE = -(-s * u * u / 2).exp() / s.sqrt() + (9 - s) * E0 ** 3 / (6 * SQ3) + (3 - s) * E0 ** 3 * u * u / (2 * SQ3)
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
        gp = -s.sqrt() * (aa.log() * (s - 1)).exp() + (9 - s) * aa * aa / (2 * SQ3) \
            - (3 - s) * aa * aa * (3 * aa.log() + 1) / SQ3
        # |D0| <= E |r| e^{|r|} <= eta E rb e^{eb rb};  rb/u^2 written without dividing by u
        rbu = tha * u2 / 8 + Cr * u2 * u2 / (r2 ** 3 * (1 - x))
        bound = TWO_PI * abs(gp) * E0 * rbu * (eb * rb).exp()
        L -= (b - a) * arb(bound.upper())
    return L


def crude_b(u, w, L0, s, eb):
    E = Ederivs(u, 0)[0]
    m = arb(abs(E).upper()) + eb * L0
    return arb((w * TWO_PI * L0 * G1(m, s) / u.lower() ** 2).upper())


def far_b(s, eb):
    """|int_{V_FAR}^inf q_b| <= eta B: Lambda_0(v) <= c0 log v / v, int_V^inf log v/v^3 = (2 log V + 1)/(4 V^2)"""
    V = arb(V_FAR)
    (U0, U1, W0, W1), LV = far_Lambda(V_FAR, 0)
    c0 = (umax(U0, U1) + (W0 + W1) / (V / 2) ** 2) * arb("1.08") * 2
    m = eb * c0 * V.log() / V + arb("1e-500")
    return arb((TWO_PI * G1(m, s) * c0 * (2 * V.log() + 1) / (4 * V * V)).upper())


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
            Vd += w * arb((TWO_PI * g_value(u, E0, c0[0], sb) / (u * u)).lower())
            pbox = E0 + c0[0] + ball(0, Dl) * c1[0] + ball(0, Dl * Dl) * c2[0]
            psa = arb(abs(c1[0] + ball(0, Dl) * 2 * c2[0]).upper())
            Ad -= w * arb((TWO_PI * G1(abs(pbox), sb) * psa / u.lower() ** 2).upper())
            continue
        Da = arb_series([c0[0], c1[0]], 2)
        uc = (a + b) / 2
        h = arb(((b - a) / 2).upper())
        q = coeffs(TWO_PI * gdiff(uc, Ederivs(uc, 0)[0], arb_series([p0, p1], 2), sc, sign=kind) / (uc * uc), 2)
        E01 = Ederivs(u, 1)
        qd = coeffs(TWO_PI * gdiff_du(u, E01[0], E01[1], Da, arb_series([c0[1], c1[1]], 2), sc, sign=kind), 2)
        q = [q[0] + arb(0, h) * qd[0], q[1] + arb(0, h) * qd[1]]
        qs = coeffs(TWO_PI * gdiff(u, E0, Da, sb, ds=True, sign=kind) / (u * u), 2)
        Db = arb_series([c0[0] + ball(0, Dl) * c1[0] + ball(0, Dl * Dl) * c2[0], c1[0] + ball(0, Dl) * 2 * c2[0],
                         c2[0]], 3)
        R += w * coeffs(TWO_PI * gdiff(u, E0, Db, sb, sign=kind) / (u * u), 3)[2]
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
    """the eta-boxes of cvx, box i cut into split.get(i, 1) equal parts; entries (label, eta_a, eta_b), exact"""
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


SPLIT = {24: 4}                    # boxes of cvx cut into equal parts here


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
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "rig", "tangent_b_cells.json")
    full = boxes == sub_boxes(SPLIT)
    if full and os.path.exists(out):
        os.remove(out)             # a run of all boxes that fails must not leave the cells of an earlier run
    ctx = get_context("fork")
    t0 = time.time()
    log(f"tangent (b): F(s) > F(3) + F'(3)(s - 3) on [1, 2] for eta = alpha - 1/2 in the boxes "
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
            # for ea = 0 the slope lb/eb is used, which needs the bound at eta = 0 to be exactly 0 (it is: every
            # order-0 term vanishes exactly at alpha = 1/2); checked, not assumed
            ok = lb > 0 and (la == 0 if ea == 0 else la > 0)
            m = (lb / eb).lower() if ea == 0 else lmin(la / ea, lb / eb)   # exact
            if not ok or idx % 4 == 0:
                log(f"  s in [{fmt(sc - hs, 5)}, {fmt(sc + hs, 5)}]: Q_b/eta >= {fmt(m)}  {'ok' if ok else 'FAIL'}"
                    "   [V Vd A Ad R S B near crude far] " + " ".join(fmt(dec(t), 3) for t in parts))
            bmin = m if bmin is None or m < bmin else bmin
            fail = fail or not ok
            slo, shi = 1 + Fraction(idx, NS), 1 + Fraction(idx + 1, NS)         # the s-cell, exactly
            if not ((sc - hs).contains(arb(slo.numerator) / slo.denominator)
                    and (sc + hs).contains(arb(shi.numerator) / shi.denominator)):
                raise RuntimeError(f"s-cell {idx} is not [{slo}, {shi}]")
            cells.setdefault(box[0], []).append([str(slo), str(shi), down(m), ok])
        log(f"  box {box[0]}: min over s in [1, 2] of Q_b/eta >= {down(bmin, 6)} ({time.time() - tb:.0f}s)")
    log(f"result: {'FAIL' if fail else 'all boxes certified' if full else 'the boxes of this run certified, not all boxes'}"
        f" ({time.time() - t0:.0f}s)")
    if not fail and full:
        with open(out, "w") as f:
            json.dump({"boxes": [[lab, str(a), str(b)] for lab, a, b in boxes],
                       "note": "per box (label, eta_a, eta_b), the s-cells [s_lo, s_hi, m, ok] (exact fractions) with "
                               "Q_b(s)/eta >= m on the cell for every eta in the box (m a decimal rounded down)",
                       "cells": cells}, f, indent=0)
        log(f"wrote {os.path.normpath(out)}")
        log(provenance.file_line("output", out))
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
