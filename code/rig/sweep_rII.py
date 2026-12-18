"""Cover [qa, qb] by Barthe-Naor boxes [q0, q1] on which ./rII succeeds (Region II and III at q0).

a* = 0.64 for boxes inside q <= 1.37 (the extremiser lemma covers a_2 >= 0.64 there), otherwise no cut.
A failed box is halved and retried, down to width 1/20000. Every cell must have margin at least MINMARG. A run with a
nonzero exit status or with FPFLAG_FAILURE in its output is a failed run; its line in the log ends with EXIT=<status>.
The log is appended to, after a provenance line (see provenance.py; a log written by other code is refused unless
--allow-other-code is given). Exits nonzero unless the certified boxes cover [qa, qb] exactly.
Usage: sweep_rII.py qa qb width log [jobs] [--allow-other-code]
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import provenance

FOUR_THIRDS = Fraction(4, 3)
MINMARG = "1e-6"   # every cell must have H - tau >= 1e-6 (the rounding errors are covered in rII.c, see its budget)
EXT_TOP = Fraction("1.37")


def fmt(x):
    if x == FOUR_THIRDS:
        return "4/3"
    s = f"{float(x):.12f}".rstrip("0").rstrip(".")
    assert Fraction(s) == x, (x, s)
    return s


def run(q0, q1):
    astar = "0.64" if q1 <= EXT_TOP else "0"
    p = subprocess.run(["./rII", fmt(q0), fmt(q1), astar, "0", MINMARG], capture_output=True, text=True)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
    line = line[-1] if line else (p.stdout[-300:] + p.stderr[-300:]).replace("\n", " ")
    return (1 if provenance.failed(p) else 0), provenance.mark(line, p)


def main():
    allow = provenance.pop_flag()
    qa, qb = Fraction(sys.argv[1]), Fraction(sys.argv[2])
    w = Fraction(sys.argv[3])
    log = sys.argv[4]
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    cuts = [qa]
    k = 1
    while cuts[-1] < qb:
        nxt = min(qa + k * w, qb)
        k += 1
        for special in (FOUR_THIRDS, EXT_TOP):
            if cuts[-1] < special < nxt:
                cuts.append(special)
        cuts.append(nxt)
    todo = list(zip(cuts[:-1], cuts[1:]))
    done, failed = [], []
    head = provenance.header(programs=["rII"])
    print(head, flush=True)
    with provenance.open_log(log, [head], append=True, allow_other=allow) as f, ThreadPoolExecutor(jobs) as ex:
        while todo:
            res = list(ex.map(lambda ab: (ab, run(*ab)), todo))
            todo = []
            for (a, b), (rc, line) in res:
                f.write(line + "\n")
                f.flush()
                if rc == 0:
                    done.append((a, b))
                elif b - a > Fraction(1, 20000):
                    m = (a + b) / 2
                    if m != FOUR_THIRDS and a < FOUR_THIRDS < b:
                        m = FOUR_THIRDS
                    else:
                        m = Fraction(round(m * 10**6), 10**6)
                    todo += [(a, m), (m, b)]
                else:
                    failed.append((a, b))
    done.sort()
    covered = all(done[i][1] == done[i + 1][0] for i in range(len(done) - 1))
    print(f"{len(done)} boxes ok, {len(failed)} failed, contiguous={covered},"
          f" range [{fmt(done[0][0]) if done else '-'}, {fmt(done[-1][1]) if done else '-'}]")
    for a, b in failed:
        print("FAILED", fmt(a), fmt(b))
    sys.exit(0 if (done and not failed and covered and done[0][0] == qa and done[-1][1] == qb) else 1)


if __name__ == "__main__":
    main()
