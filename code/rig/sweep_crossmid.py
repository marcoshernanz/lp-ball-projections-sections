"""Dimensions nlo..nhi: the sign of D_n(q) = N_q(d_n) - 2^{1/2-1/q} on [Q_START, 1.6] and its unique zero there.

For each n:
  * the zero is located by bisection on rigorous point values: D_n(q) is enclosed at exact decimals q (rdiag
    encloses N_q(d_n), ball arithmetic 2^{1/2-1/q}); the result is a bracket [qa, qb] (10 decimals) with
    D_n(qa) > 0 > D_n(qb), as narrow as the enclosures allow (down to 1e-10);
  * crossingN.py certifies that D_n is strictly decreasing on the box [qL, qR] = [floor(1000 qa)/1000, + 1/1000]
    (halved if needed);
  * Barthe-Naor chains as in sweep_cross3.py: D_n > 0 on [Q_START, qL] ("pos": N_{q'}(d_n) > 2^{1/2-1/q''} on each
    [q', q'']) and D_n < 0 on [qR, 1.6] ("neg": N_{q''}(d_n) < 2^{1/2-1/q'}).
Q_START = 1.3341 <= 4/3 + 1/(50n) for n <= 25 (below, Theorem threshold(i) and its proof give D_n > 0 on [4/3, Q_START]).
A run of rdiag counts only if its exit status is 0 or 2 and its output has no FPFLAG_FAILURE (otherwise the sweep
aborts); a run of crossingN.py only if its exit status is 0. The log is appended to, after a provenance line (see
provenance.py; a log written by other code is refused unless --allow-other-code is given): one JSON line per n, with
the intervals of the chains ("pos", "neg": [q', q'', margin]). Exits nonzero if some n is not certified.
Usage: sweep_crossmid.py nlo nhi log [workers] [--allow-other-code]
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from fractions import Fraction

import provenance
from sweep_cross3 import c2, exact_double, fmt

Q_START = Fraction("1.3341")
Q_END = Fraction("1.6")
UNIT = Fraction(1, 10 ** 10)


def diag(n, q):
    """enclosure [lo, hi] of N_q(d_n) at the exact decimal q (a string with at most 10 decimals)"""
    qlo = fmt(Fraction(q) - Fraction(1, 100))
    r = subprocess.run(["nice", "-n", "10", "./rdiag", qlo, q, str(n), str(n), "2"], capture_output=True, text=True)
    provenance.check(r, f"rdiag {qlo} {q} {n}", (0, 2))
    line = [l for l in r.stdout.splitlines() if l.startswith(f"diag n={n} ")]
    if not line:
        raise RuntimeError(f"rdiag {qlo} {q} {n}: {r.stderr}")
    f = line[0].split()
    return exact_double(f[2]), exact_double(f[3])


def sign(n, q):
    """+1, -1 or 0 (undecided) for D_n at the exact decimal q, with the enclosure of D_n(q)"""
    (nlo, nhi), (clo, chi) = diag(n, fmt(q)), c2(fmt(q))
    lo, hi = nlo - chi, nhi - clo
    return (1 if lo > 0 else (-1 if hi < 0 else 0)), (lo, hi)


def bracket(n):
    a, b = Fraction("1.34"), Fraction("1.6")
    sa, ea = sign(n, a)
    sb, eb = sign(n, b)
    if not (sa == 1 and sb == -1):
        raise RuntimeError(f"n={n}: the signs of D_n at 1.34 and 1.6 are {sa}, {sb}, not +1, -1")
    while b - a > UNIT:
        m = (a + b) / 2
        m = (m // UNIT) * UNIT
        if m <= a:
            m = a + UNIT
        if m >= b:
            break
        s, e = sign(n, m)
        if s == 0:
            break
        if s > 0:
            a, ea = m, e
        else:
            b, eb = m, e
    return a, b, ea, eb


def chain(n, kind, a, b, boxes):
    """covers [a, b] by intervals on which D_n has the sign of kind; appends [q', q'', margin] to boxes"""
    q, w, nbox, worst = a, Fraction(1, 1000), 0, None
    while q < b:
        w = max(UNIT, min(w, b - q))
        w = (w // UNIT) * UNIT
        qp = q + w
        if kind == "pos":
            margin = diag(n, fmt(q))[0] - c2(fmt(qp))[1]
        else:
            margin = c2(fmt(q))[0] - diag(n, fmt(qp))[1]
        if margin > 0:
            boxes.append([fmt(q), fmt(qp), float(margin)])
            nbox += 1
            worst = margin if worst is None else min(worst, margin)
            q = qp
            w = w * 2
        else:
            if w == UNIT:
                return False, nbox, fmt(q)
            w = w / 4
    return True, nbox, float(worst)


def run_cross(n, q0, q1, scale):
    r = subprocess.run(["nice", "-n", "10", "../../.venv/bin/python", "crossingN.py", str(n), fmt(q0), fmt(q1),
                        str(scale)], capture_output=True, text=True)
    res = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    return r.returncode == 0, (res[-1] if res else r.stderr.strip()[-300:])


def cross_cover(n, q0, q1, scale, depth=0):
    ok, res = run_cross(n, q0, q1, scale)
    if ok or depth >= 3:
        return ok, [res]
    qm = (q0 + q1) / 2
    ok1, r1 = cross_cover(n, q0, qm, scale, depth + 1)
    ok2, r2 = cross_cover(n, qm, q1, scale, depth + 1)
    return ok1 and ok2, r1 + r2


def task(n):
    t = time.time()
    rec = {"n": n}
    a, b, ea, eb = bracket(n)
    rec["bracket"] = [fmt(a), fmt(b)]
    rec["D_a"] = [float(ea[0]), float(ea[1])]
    rec["D_b"] = [float(eb[0]), float(eb[1])]
    qL = Fraction(int(a * 1000), 1000)
    qR = qL + Fraction(1, 1000)
    if not (qL <= a and b <= qR):
        raise RuntimeError(f"n={n}: the bracket [{a}, {b}] is not inside [{qL}, {qR}]")
    rec["box"] = [fmt(qL), fmt(qR)]
    scale = 1 if n <= 8 else (2 if n <= 14 else 4)
    ok_c, rec["cross"] = cross_cover(n, qL, qR, scale)
    rec["pos"], rec["neg"] = [], []
    ok_p, rec["pos_boxes"], rec["pos_worst"] = chain(n, "pos", Q_START, qL, rec["pos"])
    ok_n, rec["neg_boxes"], rec["neg_worst"] = chain(n, "neg", qR, Q_END, rec["neg"])
    for key, lo, hi, ok in (("pos", Q_START, qL, ok_p), ("neg", qR, Q_END, ok_n)):
        ends = [lo] + [Fraction(x) for b in rec[key] for x in b[:2]] + [hi]
        if ok and not all(ends[2 * k] == ends[2 * k + 1] for k in range(len(ends) // 2)):
            raise RuntimeError(f"n={n}: the {key} chain does not tile [{lo}, {hi}]")
    rec["ok"] = ok_c and ok_p and ok_n
    rec["time"] = round(time.time() - t, 1)
    return rec


def main():
    allow = provenance.pop_flag()
    nlo, nhi, log = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    if os.path.exists(log):            # the log is appended to: it must not hold a record for an n of this run
        with open(log) as f:
            old = {json.loads(l)["n"] for l in f if l.startswith("{")} & set(range(nlo, nhi + 1))
        if old:
            sys.exit(f"sweep_crossmid: {log} already holds records for n = {sorted(old)}")
    head = provenance.header(programs=["rdiag"], scripts=["crossingN.py"])
    print(head, flush=True)
    nbad = 0
    with provenance.open_log(log, [head], append=True, allow_other=allow) as f, cf.ProcessPoolExecutor(workers) as ex:
        for rec in ex.map(task, range(nlo, nhi + 1)):
            nbad += not rec["ok"]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"n={rec['n']} q0 in [{rec['bracket'][0]}, {rec['bracket'][1]}] cross={rec['box']} "
                  f"pos={rec['pos_boxes']} neg={rec['neg_boxes']} {'OK' if rec['ok'] else 'FAILED'} {rec['time']}s",
                  flush=True)
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
