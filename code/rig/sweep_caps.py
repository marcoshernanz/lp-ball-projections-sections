"""Dimension 3: cover the rest of the sphere by caps, for q in [q_start, q_end].

By symmetry it suffices to consider the spherical triangle F = {a_1 >= a_2 >= a_3 >= 0} with vertices e1,
m = (e1+e2)/sqrt2 and d = (1,1,1)/sqrt3. For a q-box [q_-, q_+] = [k/512, (k+1)/512] (or a part of it) two zones
of F are certified elsewhere:
  * the zone {a_2 >= astar} near m, by ext3 (results/rig/ext3_1.34_1.9.log, astar of the box k);
  * the cap {angle(a, d) <= s0} around d, by dball.py (results/rig/dball.log; s0 the smallest over the alpha-boxes
    meeting [1/q_+, 1/q_-]; no such cap below the range of dball.py).
The rest is covered by spherical triangles, recursively split into four, each enclosed in the cap centred at its
normalized centroid c (sent to n3p as the decimal strings repr(c_i), whose exact value n3p reads and normalizes)
with radius rho = an upper bound for the largest angle between c and the vertices, plus SLACK, rounded up to 20
decimals (ball arithmetic, sphere.angle_up; rho < pi/2 is checked). n3p at q_- gives a lower bound for N_{q_-} on
the cap, and the cap is accepted if this is >= T_+ = min of the upper ends of the enclosures of 2^{1/2-1/q_+} and
N_{q_+}(d) printed by n3p at q_+. Since N_q(a) is nondecreasing in q (Barthe-Naor) and so is
T(q) = min(2^{1/2-1/q}, N_q(d)), this gives N_q(a) >= T(q) on the cap for every q in the box. A triangle is
skipped if its three vertices lie, with margin SLACK, in one of the two zones, which are convex: the directions of
the vertices have second coordinate >= astar + SLACK (exact test), or angle <= s0 - SLACK from d (ball arithmetic).
A box that is not covered with triangles of depth <= MAXDEPTH is split in two (at most twice).

The margin SLACK = 1e-12. The vertices are doubles: the root vertices e1, m, d span exactly the planes a_3 = 0,
a_1 = a_2 and a_2 = a_3 that bound F, but a midpoint unit(A + B) lies off the great circle through A and B by a few
units of 2^-53, so the four children of a triangle cover it up to slivers along its edges of angular width < 1e-15.
Over at most MAXDEPTH = 11 levels every point of F is within angle 1.1e-14 < SLACK of a leaf triangle, hence inside
its cap (radius + SLACK) or in the zone it was skipped for (margin SLACK).

A run of n3p that exits (status 86 after a floating-point exception), closes its output or does not exit with status
0 makes its box fail (the record gets "error"; the box is not split). The cap radii s0 must come from dball
alpha-boxes that cover [1/q_+, 1/q_-] without a gap, else s0 = 0. Writes the provenance line, the hashes of the ext3
and dball logs, and one line per q-box to the log, and exits nonzero if some box is not covered.
Usage: sweep_caps.py q_start q_end log [jobs]
       sweep_caps.py dump q_lo q_hi out.json   (one box, also writing every triangle of the cover, for the figure)
"""
import concurrent.futures as cf
import json
import math
import sys
from fractions import Fraction

import provenance
import sphere

MAXDEPTH = 11
SLACK = Fraction(1, 10 ** 12)
ROOT = "../../results/rig/"
DX = (1, 1, 1)      # the exact direction of d


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


E1 = (1.0, 0.0, 0.0)
M12 = unit((1.0, 1.0, 0.0))
D = unit((1.0, 1.0, 1.0))


def dec(x):
    s = f"{float(x):.12f}".rstrip("0")
    if Fraction(s) != Fraction(x):
        raise RuntimeError(f"dec: {x} is not a decimal with 12 places")
    return s


def load_zones():
    """astar (exact rationals) of the ext3 log, the cap radii of the dball log, and the '# input' lines"""
    return sphere.read_zones(ROOT + "ext3_1.34_1.9.log", ROOT + "dball.log")


def s0_for(qlo, qhi, balls):
    return sphere.cap_radius(balls, qlo, qhi)


def number(s, r):
    """the double printed by n3p with %.17g as s (in the answer r)"""
    try:
        x = float(s)
    except ValueError:
        x = math.nan
    if x != x or f"{x:.17g}" != s:
        raise provenance.ServerError(f"n3p: unexpected answer {r}")
    return x


def upper(r, what):
    """the upper end printed by n3p in the answer r = [what, lo, hi], as an exact double"""
    if len(r) != 3 or r[0] != what:
        raise provenance.ServerError(f"n3p: unexpected answer {r} to {what}")
    return number(r[2], r)


def cover(qlo, qhi, astar, s0, rec=None):
    """the cover of F on the box; a failing n3p gives a record with "error" and a nonempty "fails" """
    try:
        return cover1(qlo, qhi, astar, s0, rec)
    except provenance.ServerError as e:
        return {"q": [dec(qlo), dec(qhi)], "astar": float(astar), "s0": float(s0), "error": str(e),
                "fails": [str(e)]}


def cover1(qlo, qhi, astar, s0, rec):
    P = provenance.Server(["./n3p", dec(qhi)])
    try:
        nd = upper(P.ask("diag"), "diag")
        c2 = upper(P.ask("e12"), "e12")
        P.close()
    finally:
        P.kill()
    target = min(nd, c2)
    P = provenance.Server(["./n3p", dec(qlo)])
    try:
        out = triangles(P, astar, s0, target, rec)
        P.close()
    finally:
        P.kill()
    ncaps, nskip, worst, fails = out
    return {"q": [dec(qlo), dec(qhi)], "astar": float(astar), "s0": float(s0), "target": target, "caps": ncaps,
            "skipped": nskip, "worst": worst, "fails": fails}


def triangles(P, astar, s0, target, rec):
    stack = [(E1, M12, D, 0)]
    ncaps = nskip = 0
    worst = math.inf
    fails = []
    while stack:
        A, B, C, dep = stack.pop()
        V = (A, B, C)
        zone = all(sphere.in_zone(v, astar + SLACK) for v in V)
        if zone or (s0 > SLACK and all(sphere.angle_up(v, DX) <= s0 - SLACK for v in V)):
            nskip += 1
            if rec is not None:
                rec.append(["zone" if zone else "ball", V])
            continue
        c = unit(tuple(A[i] + B[i] + C[i] for i in range(3)))
        cs = [repr(x) for x in c]                       # n3p reads the exact decimals cs
        rho = sphere.dec_up(max(sphere.angle_up([Fraction(x) for x in cs], v) for v in V) + SLACK)
        if Fraction(rho) >= sphere.HALF_PI_LOW:
            raise RuntimeError(f"cap radius {rho} >= pi/2")
        r = P.ask(f"cap {cs[0]} {cs[1]} {cs[2]} {rho}")
        if r == ["cap", "nan"]:
            lb = -math.inf
        elif len(r) == 4 and r[0] == "cap":
            lb = number(r[1], r)
        else:
            raise provenance.ServerError(f"n3p: unexpected answer {r} to cap")
        if lb >= target:
            ncaps += 1
            worst = min(worst, lb - target)
            if rec is not None:
                rec.append(["cap", V, lb - target])
            continue
        if dep >= MAXDEPTH:
            fails.append((c, float(rho), lb - target))
            if len(fails) > 3:
                break
            continue
        ab, bc, ca = unit(tuple(A[i] + B[i] for i in range(3))), unit(tuple(B[i] + C[i] for i in range(3))), \
            unit(tuple(C[i] + A[i] for i in range(3)))
        stack += [(A, ab, ca, dep + 1), (ab, B, bc, dep + 1), (ca, bc, C, dep + 1), (ab, bc, ca, dep + 1)]
    return ncaps, nskip, worst, fails


def run(k, astar, balls):
    """box [k/512, (k+1)/512], split in two up to twice if needed"""
    out = []
    todo = [(Fraction(k, 512), Fraction(k + 1, 512), 0)]
    ok = True
    while todo:
        lo, hi, lev = todo.pop(0)
        res = cover(lo, hi, astar, s0_for(lo, hi, balls))
        res["k"] = k
        out.append(res)
        if "error" in res:
            ok = False
        elif res["fails"]:
            if lev < 2:
                mid = (lo + hi) / 2
                todo += [(lo, mid, lev + 1), (mid, hi, lev + 1)]
            else:
                ok = False
    return k, out, ok


def dump():
    qlo, qhi, out = Fraction(sys.argv[2]), Fraction(sys.argv[3]), sys.argv[4]
    head = provenance.header(programs=["n3p"])
    astar, balls, inputs = load_zones()
    k = math.floor(qlo * 512)
    if not (Fraction(k, 512) <= qlo and qhi <= Fraction(k + 1, 512)):
        sys.exit("dump: the box must lie in one box [k/512, (k+1)/512]")
    rec = []
    res = cover(qlo, qhi, astar[k], s0_for(qlo, qhi, balls), rec)
    res["k"] = k
    res["provenance"] = [head] + inputs
    res["triangles"] = rec
    with open(out, "w") as f:
        json.dump(res, f)
    print(head)
    print("\n".join(inputs))
    print(f"{res.get('caps')} caps, {res.get('skipped')} skipped, fails {res['fails']}")
    print(provenance.file_line("output", out))
    sys.exit(1 if res["fails"] else 0)


def main():
    if sys.argv[1] == "dump":
        return dump()
    q0, q1, log = Fraction(sys.argv[1]), Fraction(sys.argv[2]), sys.argv[3]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    head = provenance.header(programs=["n3p"])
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
