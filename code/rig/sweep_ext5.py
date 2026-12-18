"""Dimension 5: run the dimension-free extremiser lemma ext (the zone a_1 >= a_2 >= astar near (e1+e2)/sqrt2) on
the q-boxes [k/512, (k+1)/512] covering [q_start, q_end], with the target of dimension 5.

ext bounds E|sum_{j >= 3} a_j X_j| from below by the main theorem in dimension n - 2 and is valid in every
dimension; with the argument d:<Nd> its target is kappa c2, kappa = min(1, Nd / 2^{1/2-1/q_lo}), which gives
N_q(a) >= min(2^{1/2-1/q}, N_q(d_5)) for every q in the box when Nd >= N_{q_hi}(d_5) (as in ext3.c; N_q(d_5) is
nondecreasing in q by Barthe-Naor). Box endpoints are dyadic, passed to ext and n5p as exact decimal strings (both
read them exactly). For each box we take Nd = the upper end of the enclosure of
N_{q_hi}(d_5) printed by `n5p q_hi` (command diag), and run `ext q_lo q_hi astar nth 4 0 d:Nd` with
astar = 0.62, 0.64, ... and nth = 16, then 64 angles, until a run certifies the box. The smallest such astar is
recorded: the simplices of sweep_simp5.py must cover {a_2 <= astar} on that box.

A run counts only if its exit status is 0, its output has no FPFLAG_FAILURE and the box q=[..] it prints contains
[q_lo, q_hi] (otherwise its RESULT line, if kept, ends with EXIT=<status> or BOX_NOT_CONTAINED); a rejected n5p run
aborts the sweep. Writes the provenance line and one line per box to the log ("BOX k q_lo q_hi Nd astar RESULT ...")
and exits nonzero if some box is not certified.
Usage: sweep_ext5.py q_start q_end log [jobs]
"""
import concurrent.futures as cf
import math
import subprocess
import sys
from fractions import Fraction

import provenance

ASTARS = ["0.62", "0.64", "0.66", "0.67", "0.68", "0.69", "0.70", "0.72", "0.74"]
DEN = 512


def exact_double(s):
    """the exact value of the double printed by n5p as s (with %.17g): the decimal s is only the nearest
    17-digit decimal to that double, which float() recovers exactly"""
    x = float(s)
    assert f"{x:.17g}" == s, s
    return Fraction(x)


def exact_decimal(x):
    """the exact decimal string of a dyadic rational x"""
    x = Fraction(x)
    m = x.denominator.bit_length() - 1
    assert x.denominator == 2 ** m
    sign, n = ("-" if x < 0 else ""), abs(x.numerator) * 5 ** m
    s = str(n).rjust(m + 1, "0")
    s = (s[:len(s) - m] + "." + s[len(s) - m:]).rstrip("0").rstrip(".") if m else s
    assert Fraction(sign + s) == x
    return sign + s


def dec(k):
    """exact decimal string of k / DEN"""
    x = Fraction(k, DEN)
    s = f"{float(x):.12f}".rstrip("0")
    assert Fraction(s) == x
    return s


def diag_hi(q):
    """the upper end of the enclosure of N_q(d_5), as an exact decimal"""
    r = provenance.check(subprocess.run(["./n5p", q], input="diag\nend\n", capture_output=True, text=True),
                         f"n5p {q} diag")
    line = [l for l in r.stdout.splitlines() if l.startswith("diag")][0]
    return exact_decimal(exact_double(line.split()[2]))


def verdict(r, qlo, qhi):
    """(RESULT line, certified): a run counts if it is accepted (exit status 0, no FPFLAG_FAILURE) and the box it
    printed contains [q_lo, q_hi]; the line of a rejected run ends with EXIT=<status> (or BOX_NOT_CONTAINED)"""
    res = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    res = provenance.mark(res[0] if res else "RESULT ERROR", r)
    if provenance.failed(r):
        return res, False
    if not provenance.box_contains(res, Fraction(qlo), Fraction(qhi)):
        return res + " BOX_NOT_CONTAINED", False
    return res, True


def run(k):
    qlo, qhi = dec(k), dec(k + 1)
    nd = diag_hi(qhi)
    tried = []
    for a in ASTARS:
        for nth in ("16", "64"):
            r = subprocess.run(["./ext", qlo, qhi, a, nth, "4", "0", "d:" + nd], capture_output=True, text=True)
            res, good = verdict(r, qlo, qhi)
            tried.append(a + "/" + nth)
            if good:
                return k, f"BOX {k} {qlo} {qhi} Nd={nd} astar={a} tried={','.join(tried)} {res}", True
    return k, f"BOX {k} {qlo} {qhi} Nd={nd} astar=none tried={','.join(tried)} {res}", False


def main():
    q0, q1, log = Fraction(sys.argv[1]), Fraction(sys.argv[2]), sys.argv[3]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    k0, k1 = math.floor(q0 * DEN), math.ceil(q1 * DEN)
    ks = list(range(k0, k1))
    bad = []
    head = provenance.header(programs=["n5p", "ext"])
    print(head, flush=True)
    with provenance.open_log(log, [head]) as f, cf.ThreadPoolExecutor(jobs) as ex:
        for k, line, ok in ex.map(run, ks):
            f.write(line + "\n")
            f.flush()
            if not ok:
                bad.append(k)
    print(f"{len(ks)} boxes covering [{dec(k0)}, {dec(k1)}], {len(ks) - len(bad)} certified, {len(bad)} failed")
    for k in bad:
        print("FAILED", dec(k), dec(k + 1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
