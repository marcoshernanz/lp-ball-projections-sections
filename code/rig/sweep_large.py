"""Large n, vectors with a_1 >= 0.64: on q-boxes [k/512, (k+1)/512] covering [4/3, q_end] (the first box starts at 4/3),
  * rdiag: Nd, an upper bound for N_{q_hi}(d_N0) (N_q(d_n) is nondecreasing in q), rounded up to 12 decimals;
  * ext q_lo q_hi astar ... d:Nd   (the zone a_2 >= astar, target min(c2, Nd/Gamma(1/q)));
  * rII q_lo q_hi astar 0 1e-6 d:Nd 0.64   (a_1 in (0.64, A0], a_2 <= astar, same target),
for the first astar in ASTARS for which both pass (ext with 16, then 64 theta-boxes). The box endpoints are exact
rationals, passed as exact decimals or fractions (4/3), which ext, rII and rdiag read exactly; an ext run counts only
if the box q=[..] it prints contains the box. A run counts only if its exit status is the expected one (rdiag: 0 or 2)
and its output has no FPFLAG_FAILURE. Writes the provenance line and one BOX line per box to the log (in order),
prints a summary, exits nonzero if a box is not covered.
Usage: sweep_large.py q_end N0 log [jobs]
"""
import concurrent.futures as cf
import re
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction

import provenance

ASTARS = ["0.64", "0.66", "0.67", "0.68"]


def fs(x):
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def dstr(x):
    """the exact decimal of a dyadic rational"""
    assert x.denominator & (x.denominator - 1) == 0
    s = f"{float(x):.20f}".rstrip("0")
    assert Fraction(s) == x
    return s


def box(k, lo, hi):
    r = subprocess.run(["./rdiag", fs(lo), fs(hi), N0, N0, "1"], capture_output=True, text=True)
    m = re.search(r"N\(d_n\) in \[\S+, (\S+)\]", r.stdout)
    if not m or provenance.failed(r, (0, 2)):
        return False, f"BOX {k} {fs(lo)} {fs(hi)} rdiag ERROR{provenance.status(r)}"
    # rdiag prints the upper end of its enclosure rounded to nearest with 12 decimals: move it up by 1e-12
    Nd = f"{Decimal(m.group(1)) + Decimal('1e-12'):f}"
    # ext reads its q's exactly (decimals, or a fraction for 4/3) and checks the printed box
    elo = dstr(lo) if lo.denominator & (lo.denominator - 1) == 0 else fs(lo)
    ehi = dstr(hi)
    tried = []
    for a in ASTARS:
        ext = None
        for nth in ("16", "64"):
            r = subprocess.run(["./ext", elo, ehi, a, nth, "4", "0", "d:" + Nd], capture_output=True, text=True)
            tried.append(f"ext{a}/{nth}")
            line = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
            if (not provenance.failed(r) and line and line[0].endswith("OK")
                    and provenance.box_contains(line[0], lo, hi)):
                ext = line[0]
                break
        if ext is None:
            continue
        r = subprocess.run(["./rII", fs(lo), fs(hi), a, "0", "1e-6", "d:" + Nd, "0.64"], capture_output=True, text=True)
        tried.append(f"rII{a}")
        line = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
        if not provenance.failed(r) and line and line[0].endswith("OK"):
            return True, f"BOX {k} {fs(lo)} {fs(hi)} Nd={Nd} astar={a} tried={','.join(tried)} {ext} | {line[0]}"
    return False, f"BOX {k} {fs(lo)} {fs(hi)} Nd={Nd} FAILED tried={','.join(tried)}"


def main():
    global N0
    q1 = Fraction(sys.argv[1])
    N0, log = sys.argv[2], sys.argv[3]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    boxes = []
    lo, k = Fraction(4, 3), 683
    while lo < q1:
        hi = min(Fraction(k, 512), q1)
        boxes.append((k - 1, lo, hi))
        lo, k = hi, k + 1
    if not (boxes and boxes[0][1] == Fraction(4, 3) and boxes[-1][2] == q1
            and all(boxes[i][2] == boxes[i + 1][1] for i in range(len(boxes) - 1))):
        sys.exit("sweep_large: the windows do not tile [4/3, q1]")
    bad = []
    head = provenance.header(programs=["rdiag", "ext", "rII"])
    print(head, flush=True)
    with cf.ThreadPoolExecutor(jobs) as ex, provenance.open_log(log, [head]) as f:
        for (k, lo, hi), (ok, line) in zip(boxes, ex.map(lambda b: box(*b), boxes)):
            f.write(line + "\n")
            f.flush()
            if not ok:
                bad.append(k)
    print(f"{len(boxes)} boxes covering [{fs(boxes[0][1])}, {fs(boxes[-1][2])}], {len(boxes) - len(bad)} covered,"
          f" {len(bad)} not covered")
    for k in bad:
        print("FAILED", k)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
