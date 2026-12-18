"""Run rS on windows covering [4/3, q_end]: windows [k/256, (k+1)/256] (the first one starting at 4/3), halved on
failure down to width 1/2048. A window that passes with a secant margin (secant_worst) below MIN_MARGIN is halved as
well, so that no window is certified with a margin that is small against the error terms of the check (about 2e-5);
at width 1/2048 a run that passes counts whatever its margin. This choice of windows is no part of the proof: every
line of the log is a run of rS that passed. A run counts only if its exit status is 0 and its output has no
FPFLAG_FAILURE. Writes
the provenance line and every RESULT line of a certified window to the log (in order), prints a summary (with the
RESULT lines of the failed pieces, marked EXIT=<status> if the run was rejected) and exits nonzero if part of the
range is left uncovered.
Usage: sweep_rS.py q_end N0 s1 vc log [jobs]
"""
import concurrent.futures as cf
import re
import subprocess
import sys
from fractions import Fraction

import provenance


def fs(x):
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


MIN_MARGIN = 1e-5


def thin(line):
    m = re.search(r" secant_worst=(\S+)", line)
    return not m or not float(m.group(1)) >= MIN_MARGIN


def run(lo, hi):
    """certified pieces [(lo, hi, line)] and failed pieces of [lo, hi]"""
    r = subprocess.run(["./rS", fs(lo), fs(hi), N0, S1, VC], capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    ok = not provenance.failed(r) and bool(line)
    smallest = hi - lo <= Fraction(1, 2048)
    if ok and (smallest or not thin(line[0])):
        return [(lo, hi, line[0])], []
    if smallest:
        return [], [(lo, hi, provenance.mark(line[0] if line else "ERROR", r))]
    m = (lo + hi) / 2
    a, fa = run(lo, m)
    b, fb = run(m, hi)
    return a + b, fa + fb


def main():
    global N0, S1, VC
    q1 = Fraction(sys.argv[1])
    N0, S1, VC, log = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    jobs = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    q = Fraction(4, 3)
    wins = []
    k = 342   # 342/256 > 4/3
    while q < q1:
        hi = min(Fraction(k, 256), q1)
        wins.append((q, hi))
        q = hi
        k += 1
    cert, bad = [], []
    head = provenance.header(programs=["rS"])
    print(head, flush=True)
    with cf.ThreadPoolExecutor(jobs) as ex, provenance.open_log(log, [head]) as f:
        for c, b in ex.map(lambda w: run(*w), wins):
            for lo, hi, line in c:
                f.write(line + "\n")
            f.flush()
            cert += c
            bad += b
    cert.sort()
    contiguous = all(cert[i][1] == cert[i + 1][0] for i in range(len(cert) - 1))
    print(f"{len(wins)} initial windows, {len(cert)} certified windows, {len(bad)} failed, contiguous={contiguous},"
          f" range [{fs(cert[0][0])}, {fs(cert[-1][1])}]")
    for lo, hi, line in bad:
        print("FAILED", fs(lo), fs(hi), line)
    sys.exit(0 if cert and not bad and contiguous and cert[0][0] == Fraction(4, 3) and cert[-1][1] == q1 else 1)


if __name__ == "__main__":
    main()
