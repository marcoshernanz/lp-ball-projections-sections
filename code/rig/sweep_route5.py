"""Dimension 5, exponents above 1.6: the zone max_j a_j <= A, angle(a, d) >= s0, by route5 on a chain of exponents.

At an exponent q' route5 prints Nallow with N_{q'}(a) >= Nallow for every unit a in R^5 with nonnegative
coordinates, max_j a_j <= A and angle(a, d_5) >= s0. If N^+ >= N_{q''}(d_5) (the upper end of the enclosure printed
by `n5p q''`, command diag) satisfies N^+ <= Nallow, then by Barthe-Naor, for every q in [q', q''],
    N_q(a) >= N_{q'}(a) >= Nallow >= N_{q''}(d_5) >= T_5(q'') >= T_5(q).
Starting from the left end of each part of [q_start, q_end], the next exponent q'' is the largest one on the grid
2^-16 Z found (from a slope estimate, shortened until n5p confirms it) with N^+_{q''}(d_5) <= Nallow; q'' is kept
within the q-box of q' and the next one (boxes [k/512, (k+1)/512]), and
    A  = the largest alo of the rII5 log over the boxes meeting [q', q'']  (rII covers a_1 > alo there),
    s0 = the smallest cap radius of the dball5 log over the alpha-intervals meeting [1/q'', 1/q'] (as an exact
         rational not above the radius as a decimal or as a double; 0 if these intervals do not cover).
A run counts only if its exit status is 0 and its output has no FPFLAG_FAILURE (a rejected n5p run aborts the
sweep; a rejected route5 run ends its part, with EXIT=<status> appended to the RESULT line of the step). Writes the
provenance line, the hashes of the rII5 and dball5 logs and one JSON line per step to the log and exits nonzero if
some part is not covered.
Usage: sweep_route5.py k_start k_end rII5_log dball5_log log [parts]   (covers [k_start/512, min(k_end/512, 19/10)])
"""
import concurrent.futures as cf
import json
import math
import subprocess
import sys
import time
from fractions import Fraction

import provenance

DEN = 512
GRID = 2 ** 16
SLOPE = Fraction(1, 4)     # a guess for dN_q(d_5)/dq (about 0.23 on [1.6, 1.9]); every step is checked by n5p
Q_MAX = Fraction(19, 10)   # step (d) of route5 needs q <= 19/10: a chain ends at its first step that reaches 19/10


def exact_double(s):
    """the exact value of a double printed with %.17g"""
    x = float(s)
    assert f"{x:.17g}" == s, s
    return Fraction(x)


def exact_decimal(x):
    """the exact decimal string of a dyadic rational x >= 0"""
    x = Fraction(x)
    m = x.denominator.bit_length() - 1
    assert x.denominator == 2 ** m and x >= 0
    n = x.numerator * 5 ** m
    s = str(n).rjust(m + 1, "0")
    s = (s[:len(s) - m] + "." + s[len(s) - m:]).rstrip("0").rstrip(".") if m else s
    assert Fraction(s) == x
    return s


def diag(q):
    """the enclosure [lo, hi] of N_q(d_5) printed by n5p, as exact rationals"""
    r = provenance.check(subprocess.run(["./n5p", exact_decimal(q)], input="diag\nend\n", capture_output=True,
                                        text=True), f"n5p {exact_decimal(q)} diag")
    line = [l for l in r.stdout.splitlines() if l.startswith("diag")][0]
    return exact_double(line.split()[1]), exact_double(line.split()[2])


def read_rII5(text):
    out = {}
    for line in provenance.data_lines(text):
        if line.startswith("BOX") and line.rstrip().endswith(" OK"):
            f = line.split()
            out[int(f[1])] = [x for x in f if x.startswith("alo=")][0][4:]
    return out


def read_dball5(text):
    """[(alpha_lo, alpha_hi, s0)] with s0 an exact rational not above the radius as a decimal or as a double"""
    out = []
    for line in provenance.data_lines(text):
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        if not d.get("ball"):
            continue
        s0 = d["ball"]["s0"]
        out.append((Fraction(d["alpha"][0]), Fraction(d["alpha"][1]), min(Fraction(repr(s0)), Fraction(s0))))
    return sorted(out)


def cap_radius(balls, qa, qb):
    """the smallest s0 over the alpha-intervals meeting [1/qb, 1/qa], or 0 if they do not cover it"""
    lo, hi = 1 / qb, 1 / qa
    meet = [b for b in balls if b[0] <= hi and b[1] >= lo]
    pos = lo
    for b in meet:
        if b[0] <= pos:
            pos = max(pos, b[1])
    return min(b[2] for b in meet) if meet and pos >= hi else Fraction(0)


def route(q, A, s0):
    r = subprocess.run(["./route5", exact_decimal(q), A, f"{s0.numerator}/{s0.denominator}"], capture_output=True,
                       text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    line = provenance.mark(line[0] if line else "RESULT ERROR", r)
    if provenance.failed(r) or not line.endswith("OK"):
        return None, line
    return exact_double([x for x in line.split() if x.startswith("Nallow=")][0][7:]), line


def part(args):
    qa, qb, alo, balls, log = args
    q = qa
    nlo, _ = diag(q)
    steps, ok = [], True

    def emit(d):
        steps.append(d)
        with open(log, "a") as f:
            f.write(json.dumps(d) + "\n")

    while q < min(qb, Q_MAX):
        t0 = time.time()
        k = math.floor(q * DEN)
        qmax = min(qb, Fraction(k + 2, DEN))
        boxes = [j for j in (k, k + 1) if Fraction(j, DEN) < qmax]
        if any(j not in alo for j in boxes):
            emit({"q": exact_decimal(q), "error": "no rII5 box", "boxes": boxes})
            ok = False
            break
        A = max((alo[j] for j in boxes), key=Fraction)
        s0 = cap_radius(balls, q, qmax)
        nallow, line = route(q, A, s0)
        if nallow is None:
            emit({"q": exact_decimal(q), "A": A, "s0": str(s0), "error": line})
            ok = False
            break
        dq = (nallow - nlo) / SLOPE
        q2, tries = None, 0
        while dq * GRID >= 1 and tries < 8:
            cand = min(qmax, q + Fraction(math.floor(dq * GRID), GRID))
            lo2, hi2 = diag(cand)
            tries += 1
            if hi2 <= nallow:
                q2 = cand
                break
            dq = min(dq, cand - q) * Fraction(3, 5)
        if q2 is None:
            emit({"q": exact_decimal(q), "A": A, "s0": str(s0), "error": "no step", "route": line})
            ok = False
            break
        emit({"q": exact_decimal(q), "q2": exact_decimal(q2), "A": A, "s0": str(s0), "Nallow": str(float(nallow)),
              "Nplus": str(float(hi2)), "margin": float(nallow - hi2), "diag": tries,
              "time": round(time.time() - t0, 1), "route": line})
        q, nlo = q2, lo2
    return qa, qb, steps, ok


def main():
    k0, k1 = int(sys.argv[1]), int(sys.argv[2])
    log = sys.argv[5]
    nparts = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    head = provenance.header(programs=["n5p", "route5"])
    (t1, inp1), (t2, inp2) = provenance.read_input(sys.argv[3]), provenance.read_input(sys.argv[4])
    alo, balls = read_rII5(t1), read_dball5(t2)
    print(head)
    print(inp1)
    print(inp2, flush=True)
    provenance.open_log(log, [head, inp1, inp2]).close()
    cuts = [k0 + (k1 - k0) * i // nparts for i in range(nparts + 1)]
    jobs = [(Fraction(cuts[i], DEN), Fraction(cuts[i + 1], DEN), alo, balls, log) for i in range(nparts)]
    with cf.ThreadPoolExecutor(nparts) as ex:
        res = list(ex.map(part, jobs))
    bad = 0
    nsteps = 0
    for qa, qb, steps, ok in res:
        nsteps += len(steps)
        end = steps[-1].get("q2") if steps else None
        covered = ok and end is not None and Fraction(end) >= min(qb, Q_MAX)
        bad += not covered
        print(f"[{exact_decimal(qa)}, {exact_decimal(qb)}]: {len(steps)} steps, "
              f"{'covered' if covered else 'NOT covered: ' + json.dumps(steps[-1] if steps else {})}")
        if steps:
            print(f"  smallest margin {min(s.get('margin', 1) for s in steps):.3e}")
    qend = min(Fraction(k1, DEN), Q_MAX)
    print(f"{nsteps} route exponents on [{exact_decimal(Fraction(k0, DEN))}, {qend if qend == Q_MAX else exact_decimal(qend)}], "
          f"{nparts - bad} of {nparts} parts covered")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
