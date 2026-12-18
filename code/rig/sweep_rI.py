"""Cover [qa, qb] by windows on which ./rI succeeds (Region I lemma: F_q(s) >= c*(q) for s >= 2).

Endpoints are exact decimals (or 4/3); a failed window is split in two and retried, down to a minimal width. A run
with a nonzero exit status or with FPFLAG_FAILURE in its output is a failed run; its line in the log ends with
EXIT=<status>. The log is appended to, after a provenance line (see provenance.py; a log written by other code is
refused unless --allow-other-code is given). Exits nonzero unless the certified windows cover [qa, qb] exactly.
Usage: sweep_rI.py qa qb width log [jobs] [--allow-other-code]
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import provenance

FOUR_THIRDS = Fraction(4, 3)


def fmt(x):
    if x == FOUR_THIRDS:
        return "4/3"
    # exact decimal (all our breakpoints have denominators 2^a 5^b)
    s = f"{float(x):.12f}".rstrip("0").rstrip(".")
    assert Fraction(s) == x, (x, s)
    return s


def run(q0, q1):
    p = subprocess.run(["./rI", fmt(q0), fmt(q1)], capture_output=True, text=True)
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
        if cuts[-1] < FOUR_THIRDS < nxt:
            cuts.append(FOUR_THIRDS)
        cuts.append(nxt)
    todo = list(zip(cuts[:-1], cuts[1:]))
    done, failed = [], []
    head = provenance.header(programs=["rI"])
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
                elif b - a > Fraction(1, 2000):
                    m = (a + b) / 2
                    m = Fraction(round(m * 10**6), 10**6)
                    todo += [(a, m), (m, b)]
                else:
                    failed.append((a, b))
    done.sort()
    covered = all(done[i][1] == done[i + 1][0] for i in range(len(done) - 1))
    print(f"{len(done)} windows ok, {len(failed)} failed, contiguous={covered},"
          f" range [{fmt(done[0][0]) if done else '-'}, {fmt(done[-1][1]) if done else '-'}]")
    for a, b in failed:
        print("FAILED", fmt(a), fmt(b))
    sys.exit(0 if (done and not failed and covered and done[0][0] == qa and done[-1][1] == qb) else 1)


if __name__ == "__main__":
    main()
