"""Run the extremiser lemma (ext) on q-boxes covering [q_start, q_end]; box width min(w_max, 0.5 (q-1)^2).

The range and the box endpoints are exact rationals (Fraction): q_start and q_end as given on the command line, the
widths rounded to multiples of 1e-12 (the width only chooses the boxes). They are passed to ./ext as exact decimal
strings (or as fractions a/b if they are not decimals), which ext reads exactly, so consecutive boxes share their
endpoints exactly; a run counts only if the box q=[..] printed by ext contains the box asked for. A box that fails
with 16 theta-boxes is retried with 64, and then halved (down to width 1e-6). A run with a nonzero exit status or
with FPFLAG_FAILURE in its output is a failed run; its line in the log ends with EXIT=<status>.
Writes the provenance line and every RESULT line to the log; prints a summary and exits nonzero if any part of the
range is left uncovered (the cover is checked as exact rationals).
Usage: sweep_ext.py q_start q_end astar log [jobs] [c2]   (c2: target c2 instead of c*)
"""
import subprocess, sys, concurrent.futures as cf
from fractions import Fraction

import provenance


def qstr(x):
    """the exact decimal string of the rational x, or a/b if x is not a decimal"""
    x = Fraction(x)
    d, m = x.denominator, 0
    while d % 10 == 0 or d % 2 == 0 or d % 5 == 0:
        d //= 2 if d % 2 == 0 else 5
        m += 1
    if d != 1:
        return f"{x.numerator}/{x.denominator}"
    sign, n, e = ("-" if x < 0 else ""), abs(x.numerator), 0
    while (n * 10 ** e) % x.denominator:
        e += 1
    s = str(n * 10 ** e // x.denominator).rjust(e + 1, "0")
    s = (s[:len(s) - e] + "." + s[len(s) - e:]).rstrip("0").rstrip(".") if e else s
    if Fraction(sign + s) != x:
        raise RuntimeError(f"qstr {x}")
    return sign + s


q0, q1, astar = Fraction(sys.argv[1]), Fraction(sys.argv[2]), sys.argv[3]
log = sys.argv[4]
jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
target = ["c2"] if len(sys.argv) > 6 and sys.argv[6] == "c2" else []
boxes = []
q = q0
while q < q1:
    w = min(0.005, 0.5 * (float(q) - 1) ** 2)      # heuristic width, then a multiple of 1e-12
    qn = min(q + Fraction(max(1, round(w * 10 ** 12)), 10 ** 12), q1)
    boxes.append((q, qn))
    q = qn


def run1(b, nth):
    r = subprocess.run(["./ext", qstr(b[0]), qstr(b[1]), astar, str(nth), "4", "0"] + target, capture_output=True,
                       text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    line = provenance.mark(line[0] if line else "RESULT q=[%s,%s] ERROR" % (qstr(b[0]), qstr(b[1])), r)
    ok = not provenance.failed(r)
    if ok and not provenance.box_contains(line, b[0], b[1]):
        line, ok = line + " BOX_NOT_CONTAINED", False
    return line, ok


def run(b):
    """returns (list of log lines, list of certified boxes, list of failed boxes)"""
    lines = []
    for nth in (16, 64):
        line, ok = run1(b, nth)
        lines.append(line + " nth=%d" % nth)
        if ok:
            return lines, [b], []
    if b[1] - b[0] < Fraction(1, 10 ** 6):
        return lines, [], [b]
    m = (b[0] + b[1]) / 2
    out = [run((b[0], m)), run((m, b[1]))]
    return lines + out[0][0] + out[1][0], out[0][1] + out[1][1], out[0][2] + out[1][2]


head = provenance.header(programs=["ext"])
print(head, flush=True)
done, failed = [], []
with provenance.open_log(log, [head]) as f, cf.ThreadPoolExecutor(jobs) as ex:
    for lines, ok, bad in ex.map(run, boxes):
        for l in lines:
            f.write(l + "\n")
        f.flush()
        done += ok
        failed += bad
done.sort()
contiguous = all(done[i][1] == done[i + 1][0] for i in range(len(done) - 1))
print(f"{len(boxes)} initial boxes, {len(done)} certified, {len(failed)} failed, contiguous={contiguous},"
      f" range [{qstr(done[0][0]) if done else '-'}, {qstr(done[-1][1]) if done else '-'}]")
for b in failed:
    print("FAILED", qstr(b[0]), qstr(b[1]))
sys.exit(0 if (done and not failed and contiguous and done[0][0] == q0 and done[-1][1] == q1) else 1)
