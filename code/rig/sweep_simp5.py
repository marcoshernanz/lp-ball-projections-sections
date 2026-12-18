"""Dimension 5: cover the rest of the fundamental domain by spherical 4-simplices, for q in [q_start, q_end].

The same as sweep_tet4.py, one dimension up. By symmetry it suffices to consider the spherical simplex
F = {a_1 >= ... >= a_5 >= 0} with vertices e1, m = (e1+e2)/sqrt2, d_3 = (1,1,1,0,0)/sqrt3, d_4 = (1,1,1,1,0)/2 and
d = d_5 = (1,1,1,1,1)/sqrt5. For a q-box [q_-, q_+] = [k/512, (k+1)/512] two zones of F are certified elsewhere:
  * the zone {a_2 >= astar} near m, by ext (results/rig/ext5_1.336_1.9.log, astar of the box k);
  * the cap {angle(a, d) <= s0} around d, by dball5.py (results/rig/dball5.log; s0 the smallest over the
    alpha-boxes meeting [1/q_+, 1/q_-]; no such cap below the range of dball5.py).
The rest is covered by spherical simplices (intersections of S^4 with the cones spanned by five vectors), each
certified on an interval of exponents [q', q''] inside the box. A simplex is skipped if its five vertices lie
(with margin SLACK) in one of the two zones, which are caps.

Vertex bound. For every vector w, N_q(a) >= <y(w), a> for all a, where y(w) is the gradient of N_q at w (n5p
with table range U = 60, command grad; enclosures). For the vertices v_1..v_5 of a simplex and a probability
vector mu put ybar = sum_j mu_j y(v_j); then N_q(a) >= <ybar, a> = sum_i lambda_i <ybar, v_i> >= min_i <ybar, v_i>
for every unit vector a = sum_i lambda_i v_i, lambda >= 0, as sum_i lambda_i >= |a| = 1 when |v_i| <= 1. Vertices
are floats with |v_i| <= 1 + 2^-40 (checked), and the bound is lowered by SLACK |ybar|_1 so that it holds within
angle SLACK of the simplex (this absorbs the rounding of the midpoints). Everything after the enclosures of y is
exact rational arithmetic; mu is chosen in floating point (uniform, else the optimal mixture of the 5x5 matrix game
<y(v_j), v_i>, by the simplex method).

Refinement. A simplex with the interval [q', q''] is accepted if the vertex bound L with the gradients at q' is
>= T(q''), where T(q) = min of the upper ends of the enclosures of 2^{1/2-1/q} and N_q(d) printed by n5p at q
(Barthe-Naor: N_q(a) >= N_{q'}(a) and T_5(q) <= T(q'') for q in [q', q'']). Otherwise, if
[q', q''] has been halved fewer than QMAX times, the smallest value N_{q'}(v_j) = <y(v_j), v_j> at the vertices
exceeds T(q'), and either it is below T(q'') (so that no spatial refinement can succeed on [q', q'']) or the margin
it leaves is small compared with the looseness of the bound and with T(q'') - T(q'), the interval is halved: the
simplex is kept on [q', q_m] and on [q_m, q''], q_m the midpoint, with the gradients at the left ends (these
choices only affect the efficiency). Else it is split in two at the normalized midpoint of its longest edge (the
cones over the two halves cover the cone over the simplex), up to depth MAXDEPTH. Gradients are computed once
per vertex and exponent (with tolerance 2^-40).

Rigour of the floating-point parts. The vertices are doubles; the root vertices span exactly the hyperplanes that
bound F (equal or zero coordinates), and a midpoint unit(v_i + v_j) lies off the plane of v_i, v_j by a few units of
2^-53, so the two halves cover the parent up to a sliver of angular width sqrt5 * 7e-16 < 1.6e-15 (Sections 12 and
13 of the paper); over at most MAXDEPTH levels every point of F is within angle 48 * 1.6e-15 < 7.7e-14 < SLACK of a
leaf. The vertex bound is lowered for this (above); a skipped
leaf has its vertices, with margin SLACK, in a zone: second coordinate of the direction >= astar + SLACK (exact
rational test) or angle to d <= s0 - SLACK (ball arithmetic, sphere.angle_up). The longest edge is chosen in floating
point (efficiency only).

A run of n5p that exits (status 86 after a floating-point exception), closes its output, answers unexpectedly or
does not exit with status 0 makes its box fail (the record gets "error"). The cap radii s0 must come from dball
alpha-boxes that cover [1/q_+, 1/q_-] without a gap, else s0 = 0. Writes the provenance line, the hashes of the ext
and dball logs, and one line per q-box to the log, and exits nonzero if some box is not covered.
Usage: sweep_simp5.py q_start q_end log [jobs]
       sweep_simp5.py dump q_lo q_hi out.json   (one box, also writing every simplex of the cover)
"""
import concurrent.futures as cf
import json
import math
import sys
from fractions import Fraction

import numpy as np
from flint import fmpq

import provenance
import sphere

DIM = 5
MAXDEPTH = 48
QMAX = 5
SLACK = 1e-12
ROOT = "../../results/rig/"
SLACKF = Fraction(SLACK)
NORM2 = (1 + fmpq(1, 2 ** 40)) ** 2


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def angle(u, v):
    """angle between unit vectors, 2 asin(|u - v|/2) (floating point; only to choose the edge to bisect)"""
    return 2 * math.asin(min(1.0, math.sqrt(sum((a - b) ** 2 for a, b in zip(u, v))) / 2))


E1 = (1.0, 0.0, 0.0, 0.0, 0.0)
M12 = unit((1.0, 1.0, 0.0, 0.0, 0.0))
D3 = unit((1.0, 1.0, 1.0, 0.0, 0.0))
D4 = unit((1.0, 1.0, 1.0, 1.0, 0.0))
DX = (1,) * DIM      # the exact direction of d
D = unit((1.0, 1.0, 1.0, 1.0, 1.0))


def exact_double(s):
    """the exact value of the double printed by n5p as s (with %.17g): the decimal s is only the nearest
    17-digit decimal to that double, which float() recovers exactly"""
    try:
        x = float(s)
    except ValueError:
        x = math.nan
    if x != x or f"{x:.17g}" != s:
        raise provenance.ServerError(f"n5p: unexpected number {s}")
    return fq(x)


def fq(x):
    """the exact value of the float x"""
    return fmpq(*x.as_integer_ratio())


SLACKQ = fq(SLACK)


def dec(x):
    """the exact decimal string of a dyadic rational x >= 0 (no trailing zeros)"""
    x = Fraction(x)
    m = x.denominator.bit_length() - 1
    assert x.denominator == 2 ** m
    n = x.numerator * 5 ** m
    s = str(n).rjust(m + 1, "0")
    s = (s[:len(s) - m] + "." + s[len(s) - m:]).rstrip("0").rstrip(".") if m else s
    assert Fraction(s) == x
    return s


def load_zones():
    """astar (exact rationals) of the ext log, the cap radii of the dball log, and the '# input' lines"""
    return sphere.read_zones(ROOT + "ext5_1.336_1.9.log", ROOT + "dball5.log")


def s0_for(qlo, qhi, balls):
    return sphere.cap_radius(balls, qlo, qhi)


def game(M):
    """mu maximizing min_i sum_j mu_j M[j, i] (floating point): the simplex method (Bland's rule) on
    max sum y subject to M' y <= 1, y >= 0, with M' = M - min M + 1 > 0; mu = the normalized shadow prices"""
    n = M.shape[0]
    T = np.zeros((n + 1, 2 * n + 1))
    T[:n, :n] = M - M.min() + 1.0
    T[:n, n:2 * n] = np.eye(n)
    T[:n, -1] = 1.0
    T[n, :n] = -1.0
    basis = list(range(n, 2 * n))
    for _ in range(50):
        cols = [c for c in range(2 * n) if T[n, c] < -1e-12]
        if not cols:
            x = T[n, n:2 * n].clip(min=0)
            return x / x.sum() if x.sum() > 0 else None
        c = cols[0]
        rows = [r for r in range(n) if T[r, c] > 1e-12]
        if not rows:
            return None
        r = min(rows, key=lambda r: (T[r, -1] / T[r, c], basis[r]))
        T[r] /= T[r, c]
        for i in range(n + 1):
            if i != r and T[i, c] != 0:
                T[i] -= T[i, c] * T[r]
        basis[r] = c
    return None


FV = {}


def fvec(v):
    """the exact coordinates of the vertex v (floats >= 0 with |v| <= 1 + 2^-40, checked), cached"""
    if v not in FV:
        f = [fq(x) for x in v]
        if not (all(x >= 0 for x in f) and sum(x * x for x in f) <= NORM2):
            raise RuntimeError(f"vertex {v}: a negative coordinate or norm > 1 + 2^-40")
        FV[v] = f
    return FV[v]


def vertex_bound(V, G, mu):
    """the exact lower bound for N on the simplex V (vertices, floats >= 0) from the gradient enclosures G
    (G[j][k] = (lo, hi) exact rationals for y_k(v_j)) and the weights mu (floats >= 0), or None if it is negative"""
    w = [fmpq(round(max(0.0, float(x)) * 2 ** 20), 2 ** 20) for x in mu]
    s = sum(w)
    if s <= 0:
        return None
    w = [x / s for x in w]
    ylo = [sum(w[j] * G[j][k][0] for j in range(DIM)) for k in range(DIM)]
    yhi = [sum(w[j] * G[j][k][1] for j in range(DIM)) for k in range(DIM)]
    m = min(sum(ylo[k] * fv[k] for k in range(DIM)) for fv in map(fvec, V))
    if m < 0:
        return None
    y1 = sum(max(abs(ylo[k]), abs(yhi[k])) for k in range(DIM))
    return m * (1 - fmpq(1, 2 ** 40)) - SLACKQ * y1


class Expo:
    """n5p at one exponent: the target T(q) and the gradient enclosures (cached per vertex)"""

    def __init__(self, q):
        self.P = provenance.Server(["./n5p", dec(q), "60"])
        try:
            r1, r2 = self.P.ask("diag"), self.P.ask("e12")
            if len(r1) != 3 or r1[0] != "diag" or len(r2) != 3 or r2[0] != "e12":
                raise provenance.ServerError(f"n5p: unexpected answers {r1}, {r2}")
            nd, c2 = exact_double(r1[2]), exact_double(r2[2])
            self.target = min(nd, c2)
            r = self.P.ask("tol 40")
            if r != ["tol", "40"]:
                raise provenance.ServerError(f"n5p: unexpected answer {r} to tol")
        except Exception:
            self.P.kill()
            raise
        self.grads = {}

    def grad(self, v):
        if v not in self.grads:
            r = self.P.ask("grad " + " ".join(repr(x) for x in v))
            if len(r) != 1 + 2 * DIM or r[0] != "grad":
                raise provenance.ServerError(f"n5p: unexpected answer {r} to grad")
            g = [(exact_double(r[1 + 2 * k]), exact_double(r[2 + 2 * k])) for k in range(DIM)]
            self.grads[v] = (g, [(float(r[1 + 2 * k]) + float(r[2 + 2 * k])) / 2 for k in range(DIM)])
        return self.grads[v]


def bound_lp(M, V, G, lb):
    mu = game(M)
    if mu is not None:
        lb2 = vertex_bound(V, G, mu)
        if lb2 is not None and (lb is None or lb2 > lb):
            return lb2
    return lb


def cover(qlo, qhi, astar, s0, rec=None):
    """the cover of F on the box; a failing n5p gives a record with "error" and a nonempty "fails" """
    expos = {}
    try:
        res = cover1(qlo, qhi, astar, s0, rec, expos)
        for E in expos.values():
            E.P.close()
        return res
    except provenance.ServerError as e:
        return {"q": [dec(qlo), dec(qhi)], "astar": float(astar), "s0": float(s0), "error": str(e),
                "fails": [str(e)]}
    finally:
        for E in expos.values():
            E.P.kill()


def cover1(qlo, qhi, astar, s0, rec, expos):
    def ex(q):
        if q not in expos:
            expos[q] = Expo(q)
        return expos[q]

    stack = [((E1, M12, D3, D4, D), 0, 0, qlo, qhi)]
    nsimp = nskip = ntested = nlp = nqsplit = 0
    depth = qdepth = 0
    worst = math.inf
    fails = []
    while stack:
        V, dep, qd, ql, qh = stack.pop()
        zone = all(sphere.in_zone(v, astar + SLACKF) for v in V)
        if zone or (s0 > SLACKF and all(sphere.angle_up(v, DX) <= s0 - SLACKF for v in V)):
            nskip += 1
            if rec is not None:
                rec.append(["zone" if zone else "ball", V, [dec(ql), dec(qh)]])
            continue
        ntested += 1
        E = ex(ql)
        GG = [E.grad(v) for v in V]
        G = [g[0] for g in GG]
        M = np.array([g[1] for g in GG]) @ np.array(V).T      # M[j, i] = <y(v_j), v_i> (floating point)
        lb = vertex_bound(V, G, [1.0] * DIM)
        T = ex(qh).target
        if lb is None or lb < T:
            lb = bound_lp(M, V, G, lb)
            nlp += 1
        if lb is not None and lb >= T:
            nsimp += 1
            depth, qdepth = max(depth, dep), max(qdepth, qd)
            worst = min(worst, float(lb - T))
            if rec is not None:
                rec.append(["simplex", V, [dec(ql), dec(qh)], float(lb - T)])
            continue
        # choice between halving [q', q''] and splitting the simplex (efficiency only), in floating point:
        # nv = min of the values N_{q'}(v_j) = <y(v_j), v_j> at the vertices, ms = nv - T(q'') the margin left for
        # spatial refinement (none if ms <= 0), ell = nv - L the looseness of the bound, delta = T(q'') - T(q');
        # halving gives both halves a margin of about ms + delta/2, for about four new gradients
        nv = float(min(M[j, j] for j in range(DIM)))
        ms, delta = nv - float(T), float(T - E.target)
        ell = nv - float(lb) if lb is not None else math.inf
        if qd < QMAX and nv > float(E.target) and (ms <= 0 or (ell > 2 * ms and delta / 2 > ms)):
            qm = (ql + qh) / 2
            nqsplit += 1
            stack += [(V, dep, qd + 1, ql, qm), (V, dep, qd + 1, qm, qh)]
            continue
        if dep >= MAXDEPTH:
            c = unit(tuple(sum(v[i] for v in V) for i in range(DIM)))
            fails.append((c, [dec(ql), dec(qh)], float(lb - T) if lb is not None else None))
            if len(fails) > 3:
                break
            continue
        # bisect the longest edge (first in the order (0,1), (0,2), ..., (3,4) among equal lengths)
        best, bi, bj = -1.0, 0, 1
        for a in range(DIM):
            for b in range(a + 1, DIM):
                t = angle(V[a], V[b])
                if t > best:
                    best, bi, bj = t, a, b
        m = unit(tuple(V[bi][i] + V[bj][i] for i in range(DIM)))
        V1, V2 = list(V), list(V)
        V1[bi], V2[bj] = m, m
        stack += [(tuple(V1), dep + 1, qd, ql, qh), (tuple(V2), dep + 1, qd, ql, qh)]
    return {"q": [dec(qlo), dec(qhi)], "astar": float(astar), "s0": float(s0), "simplices": nsimp, "skipped": nskip,
            "tested": ntested, "lp": nlp, "qsplit": nqsplit, "exponents": len(expos),
            "grads": sum(len(E.grads) for E in expos.values()), "depth": depth, "qdepth": qdepth, "worst": worst,
            "fails": fails}


def run(k, astar, balls):
    """box [k/512, (k+1)/512]"""
    lo, hi = Fraction(k, 512), Fraction(k + 1, 512)
    res = cover(lo, hi, astar, s0_for(lo, hi, balls))
    res["k"] = k
    return k, [res], not res["fails"]


def dump():
    qlo, qhi, out = Fraction(sys.argv[2]), Fraction(sys.argv[3]), sys.argv[4]
    head = provenance.header(programs=["n5p"])
    astar, balls, inputs = load_zones()
    k = math.floor(qlo * 512)
    if not (Fraction(k, 512) <= qlo and qhi <= Fraction(k + 1, 512)):
        sys.exit("dump: the box must lie in one box [k/512, (k+1)/512]")
    rec = []
    res = cover(qlo, qhi, astar[k], s0_for(qlo, qhi, balls), rec)
    res["k"] = k
    res["simplices_list"] = rec
    res["provenance"] = [head] + inputs
    with open(out, "w") as f:
        json.dump(res, f)
    print(head)
    print("\n".join(inputs))
    print(f"{res.get('simplices')} simplices, {res.get('grads')} gradients at {res.get('exponents')} exponents,"
          f" {res.get('skipped')} skipped, fails {res['fails']}")
    print(provenance.file_line("output", out))
    sys.exit(1 if res["fails"] else 0)


def main():
    if sys.argv[1] == "dump":
        return dump()
    q0, q1, log = Fraction(sys.argv[1]), Fraction(sys.argv[2]), sys.argv[3]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    head = provenance.header(programs=["n5p"])
    astar, balls, inputs = load_zones()
    print(head)
    print("\n".join(inputs), flush=True)
    ks = list(range(math.floor(q0 * 512), math.ceil(q1 * 512)))
    bad = [k for k in ks if k not in astar]
    with provenance.open_log(log, [head] + inputs) as f, cf.ThreadPoolExecutor(jobs) as ex:
        for k, out, ok in ex.map(lambda k: run(k, astar[k], balls), [k for k in ks if k in astar]):
            for o in out:
                f.write(json.dumps(o) + "\n")
            f.flush()
            if not ok:
                bad.append(k)
    print(f"{len(ks)} boxes covering [{dec(Fraction(ks[0], 512))}, {dec(Fraction(ks[-1] + 1, 512))}],"
          f" {len(ks) - len(bad)} covered, {len(bad)} not covered")
    for k in sorted(bad):
        print("FAILED", k, dec(Fraction(k, 512)), dec(Fraction(k + 1, 512)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
