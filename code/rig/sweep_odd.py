"""Odd dimensions near q0(n): the (window, n) records that rT leaves uncovered.

For odd n and a q-window W, Conjecture 4 in dimension n on W follows from four certificates (all uniform in q in W,
target min(2^{1/2-1/q}, N_q(d_n)) as in sweep_far.py):
  * rT q0 q1 n n: the Taylor core (P3) on Box(eps_in) and the log-concavity shells (lcc_reach) up to Box(eps),
    eps = lcc_eps, Box(eps) = {x : |n a_j^2 - 1| <= eps for all j}: there E|S(a)| >= E|S(d_n)|;
  * zone big, a_1 > alo with alo^2 <= (1 + eps)/n: ext (a_1 >= a_2 >= astar) and rII with alo, astar, sorted and
    the fixed-dimension criterion with automatic slopes (n:<n>:auto);
  * zone S, all |a_j| <= alo and some |a_k| <= ahi with ahi^2 >= (1 - eps)/n: rII small:<ahi>:<alo> with n:<n>:auto.
A unit vector with max|a_j| <= alo and min|a_j| > ahi lies in Box(eps). The programs use doubles (rT the double
k/100.0 for eps = k/100; rII the doubles of alo, ahi printed in its RESULT lines, rounded outward); box_met checks
exactly that the zones still meet with these doubles, and a record counts as ok only then. The items are the windows [k/512, (k+1)/512]
and odd n for which rT_log has a record with mode null inside the window (the whole window is certified again);
a window where some step fails is halved (down to width 1/2^(9 + MAXDEPTH)) and the halves are certified separately.
A run counts only if its exit status is the expected one (rdiag: 0 or 2) and its output has no FPFLAG_FAILURE; a
rejected rT or rdiag run aborts the sweep, and the RESULT line kept for a rejected ext or rII run ends with
EXIT=<status>. An item counts as covered only if the certified leaves of its halving tree tile its window exactly
(checked as rationals). Writes the provenance line, the hash of the rT log and the records to the log (appended;
resume skips the items already covered; a log written by other code is refused unless --allow-other-code is given);
exits nonzero if an item is not covered.
Usage: sweep_odd.py rT_log log [workers] [k_start k_end] [--allow-other-code]   (only the windows k_start <= k < k_end)
"""
import concurrent.futures as cf
import json
import re
import subprocess
import sys
import time
from fractions import Fraction

import provenance
from sweep_far import dec, nd_bounds, run_ext

ASTARS = ["0.60", "0.62", "0.64", "0.66", "0.68", "0.70", "0.72"]
MAXDEPTH = 5
MIN_EPS = Fraction(1, 5)


def fstr(x):
    return f"{x.numerator}/{x.denominator}"


def d2(x):
    """exact decimal string of a multiple of 1/100"""
    k = x * 100
    assert k.denominator == 1 and k >= 0
    k = int(k)
    return f"{k // 100}.{k % 100:02d}"


def alo_ahi(n, eps):
    """alo = max k/100 with (k/100)^2 <= (1+eps)/n, ahi = min k/100 with (k/100)^2 >= (1-eps)/n (exact)"""
    hi2, lo2 = (1 + eps) / n, (1 - eps) / n
    k = 0
    while Fraction(k + 1, 100) ** 2 <= hi2:
        k += 1
    alo = Fraction(k, 100)
    k = 0
    while Fraction(k, 100) ** 2 < lo2:
        k += 1
    return alo, Fraction(k, 100)


def run_rT(q0, q1, n):
    r = subprocess.run(["nice", "-n", "10", "./rT", fstr(q0), fstr(q1), str(n), str(n)], capture_output=True, text=True)
    provenance.check(r, f"rT {fstr(q0)} {fstr(q1)} {n}")
    recs = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    if len(recs) != 1 or recs[0].get("n") != n:
        raise RuntimeError(f"rT {fstr(q0)} {fstr(q1)} {n}: {len(recs)} records")
    return recs[0]


def run_rII(args):
    r = subprocess.run(["nice", "-n", "10", "./rII"] + args, capture_output=True, text=True)
    res = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    ok = not provenance.failed(r) and bool(res) and res[-1].rstrip().endswith("OK")
    return ok, provenance.mark(res[-1] if res else r.stderr.strip(), r)


def certify(q0, q1, n, depth):
    """list of records covering [q0, q1] for n"""
    t = time.time()
    rec = {"q": [fstr(q0), fstr(q1)], "n": n, "depth": depth}
    out = run_rT(q0, q1, n)
    e100 = out.get("lcc_eps", 0) * 100      # rT prints lcc_eps = k/100 with %.2f
    if abs(e100 - round(e100)) > 1e-6:
        raise RuntimeError(f"rT {fstr(q0)} {fstr(q1)} {n}: lcc_eps {out.get('lcc_eps')} is not a multiple of 1/100")
    eps = Fraction(round(e100), 100)
    rec["lcc_eps"] = str(eps)
    rec["odd_eps_in"] = out.get("odd_eps_in")
    ok = eps >= MIN_EPS
    if ok:
        alo, ahi = alo_ahi(n, eps)
        rec["alo"], rec["ahi"] = str(alo), str(ahi)
        Q0, Q1 = dec(q0), dec(q1)
        nd = nd_bounds(q0, q1, [n])[n]
        rec["Nd"] = nd
        astar = None
        for a in ASTARS:
            e_ok, res = run_ext(q0, q1, a, nd)
            if e_ok:
                astar, rec["ext"] = a, res
                break
        ok = astar is not None
        if ok:
            rec["astar"] = astar
            ok, rec["big"] = run_rII([Q0, Q1, astar, "0", "1e-6", "d:" + nd, d2(alo), f"n:{n}:auto", "sorted"])
        if ok:
            ok, rec["small"] = run_rII([Q0, Q1, "0", "0", "1e-6", "d:" + nd, "0", f"n:{n}:auto",
                                        f"small:{d2(ahi)}:{d2(alo)}"])
        if ok:
            ok = box_met(n, eps, rec["big"], rec["small"])
            if not ok:
                rec["box_gap"] = True
    rec["ok"] = ok
    rec["time"] = round(time.time() - t, 1)
    if ok or depth >= MAXDEPTH:
        return [rec]
    qm = (q0 + q1) / 2
    return [rec] + certify(q0, qm, n, depth + 1) + certify(qm, q1, n, depth + 1)


def box_met(n, eps, big, small):
    """the three zones meet, with the doubles the programs used: rT certifies Box(e) for the double e = fl(eps) (it
    computes eps as k/100.0), rII the zone a_1 > alo and the zone {some |a_k| <= ahi, all <= bmax} for the doubles
    alo, ahi, bmax it prints (%.17g, read back exactly). A unit vector in neither rII zone has max |a_j| <= alo <= bmax
    and min |a_j| > ahi, so it lies in Box(e) if n alo^2 <= 1 + e and n ahi^2 >= 1 - e (exact test)."""
    e = Fraction(float(eps))
    try:
        alo = provenance.printed_value(re.search(r" alo=(\S+)", big).group(1))
        m = re.search(r" ahi=(\S+) bmax=(\S+)", small)
        ahi, bmax = provenance.printed_value(m.group(1)), provenance.printed_value(m.group(2))
    except (AttributeError, ValueError, ZeroDivisionError):
        return False
    return n * alo * alo <= 1 + e and n * ahi * ahi >= 1 - e and bmax >= alo


def task(item):
    (q0, q1), n = item
    return certify(Fraction(q0), Fraction(q1), n, 0)


def main():
    allow = provenance.pop_flag()
    rtlog, log = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    krange = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 10 ** 9)
    rttext, inp = provenance.read_input(rtlog)
    items = []
    for line in provenance.data_lines(rttext):
        c = json.loads(line)
        if c["mode"] is None and c["n"] % 2 == 1:
            k = int(Fraction(c["q"][0]) * 512)
            if not (Fraction(k, 512) <= Fraction(c["q"][0]) and Fraction(c["q"][1]) <= Fraction(k + 1, 512)):
                raise RuntimeError(f"rT record {c['q']} is not inside a window k/512")
            if not krange[0] <= k < krange[1]:
                continue
            items.append(((fstr(Fraction(k, 512)), fstr(Fraction(k + 1, 512))), c["n"]))
    # resume: an item is done when the records written for it (from its "top" record to the next one) cover it
    done, groups = set(), []
    try:
        for line in provenance.data_lines(open(log).read()):
            r = json.loads(line)
            if r.get("top"):
                groups.append([])
            if groups:
                groups[-1].append(r)
    except FileNotFoundError:
        pass
    for g in groups:
        if covered(g):
            done.add((tuple(g[0]["q"]), g[0]["n"]))
    items = sorted({it for it in items if it not in done}, key=lambda it: (it[1], Fraction(it[0][0])))
    nbad = 0
    head = provenance.header(programs=["rT", "rdiag", "ext", "rII"])
    inputs = [inp] + (provenance.rt_inputs() if any(it[1] >= 20 for it in items) else [])
    print("\n".join([head] + inputs), flush=True)
    with provenance.open_log(log, [head] + inputs, append=True, allow_other=allow) as f, \
            cf.ProcessPoolExecutor(workers) as ex:
        for item, recs in zip(items, ex.map(task, items)):
            recs[0]["top"] = True
            for r in recs:
                f.write(json.dumps(r) + "\n")
            f.flush()
            # covered if the leaves of the halving tree are all ok
            leaves = covered(recs)
            nbad += not leaves
            print(f"n={item[1]} q=[{item[0][0]},{item[0][1]}] {'OK' if leaves else 'NOT COVERED'} "
                  f"records={len(recs)} eps={recs[0]['lcc_eps']} time={sum(r['time'] for r in recs):.0f}s", flush=True)
    print(f"done: {len(items)} records, {nbad} not covered")
    sys.exit(1 if nbad else 0)


def covered(recs):
    """the records of one certify() call cover its window: the first is ok, or both halves are covered (the records
    of the halves are those of the exact halves [q0, qm], [qm, q1], for the same n)"""
    def walk(i, lo, hi):
        r = recs[i]
        if (Fraction(r["q"][0]), Fraction(r["q"][1])) != (lo, hi) or r["n"] != recs[0]["n"]:
            return False, i + 1
        if r["ok"]:
            return True, i + 1
        if i + 1 >= len(recs) or recs[i + 1]["depth"] != r["depth"] + 1:
            return False, i + 1
        m = (lo + hi) / 2
        a, j = walk(i + 1, lo, m)
        if j >= len(recs):
            return False, j
        b, k = walk(j, m, hi)
        return a and b, k
    return walk(0, Fraction(recs[0]["q"][0]), Fraction(recs[0]["q"][1]))[0]


if __name__ == "__main__":
    main()
