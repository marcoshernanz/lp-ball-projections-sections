"""Dimensions 6..25: the far zone a_1 > A(n, q) for the q-windows of the rT sweep.

The rT log gives, for each q-window W (a window [k/512, (k+1)/512] or a part of it) and each n, a threshold A(n, W)
such that E|S_q(a)| >= min(c2(q), E|S_q(d_n)|) for every unit a in R^n with max_j |a_j| <= A(n, W) and q in W.
Here we cover the rest, a_1 = max_j |a_j| > A(n, W), with the dimension-free extremiser lemma (ext, zone
a_1 >= a_2 >= astar) and Region II cells (rII, zone a_1 > alo, a_2 <= astar). With Nd(n) an upper bound for
N_{q1}(d_n) (rdiag, q1 the right end of W; N_q(d_n) is nondecreasing in q by Barthe-Naor), both certify
N_q(a) >= min(2^{1/2-1/q}, Nd) for every q in W, which is >= min(2^{1/2-1/q}, N_q(d_n)) = Gamma(1/q) T_n(q).

For each W (with the set S of its n):
  * ext with the target d:max_S Nd and the smallest astar in ASTARS that it certifies;
  * rII with this astar, alo = min_S A(n, W) and the target d:max_S Nd (dimension-free; one run for all of S);
    if that fails, for each n in S: rII with alo = A(n, W) and the target d:Nd(n), dimension-free, then in the
    fixed-dimension form n:<n>:<mu> (with the option sorted) with automatic slopes per a-strip (mu = auto), then for
    mu in MUS.
The window endpoints are passed as exact decimals, which ext, rII and rdiag read exactly; an ext run counts only if
the box q=[..] it prints contains W. A run counts only if its exit status is the expected one (rdiag: 0 or 2) and its
output has no FPFLAG_FAILURE (a rejected rdiag run aborts the sweep; the RESULT line kept for a rejected ext or rII
run ends with EXIT=<status>). The thresholds A(n, W) of the rT log are the doubles ALIST[.] of rT.c printed with
%.2f; rII reads alo as a double below the decimal (arb_set_str, then the double below the lower end), which is
at most the double ALIST[.] nearest to the decimal, so the zone a_1 > alo of rII contains the zone a_1 > A of rT.
Writes the provenance line, the hash of the rT log, and one JSON line per window to the log (appended; resume skips
the windows already certified; a log written by other code is refused unless --allow-other-code is given) and a
summary line per window to stdout; exits nonzero if a window is not certified.
Usage: sweep_far.py rT_log log [workers] [k_start k_end] [--allow-other-code]
"""
import concurrent.futures as cf
import json
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction

import provenance

ASTARS = ["0.60", "0.62", "0.64", "0.66", "0.68", "0.70", "0.72"]
MUS = ["0.0005", "0.001", "0.002", "0.003", "0.005"]


def dec(x):
    """exact decimal string of a dyadic rational"""
    x = Fraction(x)
    m = x.denominator.bit_length() - 1
    assert x.denominator == 2 ** m
    n = x.numerator * 5 ** m
    s = str(n).rjust(m + 1, "0")
    s = (s[:len(s) - m] + "." + s[len(s) - m:]).rstrip("0").rstrip(".") if m else s
    assert Fraction(s) == x
    return s


def qdec(x):
    """decimal string of an endpoint (19/10 is not dyadic)"""
    x = Fraction(x)
    return "1.9" if x == Fraction(19, 10) else dec(x)


def nd_bounds(q0, q1, ns):
    """n -> decimal upper bound for N_{q1}(d_n) (rdiag prints 12 decimals of an enclosure; add 1e-12)"""
    r = subprocess.run(["nice", "-n", "10", "./rdiag", qdec(q0), qdec(q1), str(min(ns)), str(max(ns)), "1"],
                       capture_output=True, text=True)
    provenance.check(r, f"rdiag {qdec(q0)} {qdec(q1)}", (0, 2))
    out = {}
    for line in r.stdout.splitlines():
        f = line.split()
        if len(f) > 3 and f[0].startswith("n=") and f[1] == "N(d_n)":
            n = int(f[0][2:])
            hi = Fraction(f[4].rstrip("]")) + Fraction(1, 10 ** 12)
            out[n] = f"{float(hi):.13f}"
            assert Fraction(out[n]) >= hi
    missing = [n for n in ns if n not in out]
    if missing:
        raise RuntimeError(f"rdiag {qdec(q0)} {qdec(q1)}: no value for {missing}")
    return out


def run_ext(q0, q1, astar, nd):
    r = subprocess.run(["nice", "-n", "10", "./ext", qdec(q0), qdec(q1), astar, "32", "4", "0", "d:" + nd],
                       capture_output=True, text=True)
    res = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    ok = (not provenance.failed(r) and res and res[-1].rstrip().endswith("OK") and " boxes=0 " not in res[-1]
          and provenance.box_contains(res[-1], Fraction(q0), Fraction(q1)))
    return bool(ok), provenance.mark(res[-1] if res else r.stderr.strip(), r)


def run_rII(q0, q1, astar, nd, alo, extra):
    cmd = ["nice", "-n", "10", "./rII", qdec(q0), qdec(q1), astar, "0", "1e-6", "d:" + nd, alo] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    res = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    ok = not provenance.failed(r) and res and res[-1].rstrip().endswith("OK")
    return bool(ok), provenance.mark(res[-1] if res else r.stderr.strip(), r)


def window(item):
    (q0, q1), ns = item
    q0, q1 = Fraction(q0), Fraction(q1)
    rec = {"q": [qdec(q0), qdec(q1)], "n": sorted(ns)}
    nd = nd_bounds(q0, q1, list(ns))
    rec["Nd"] = nd
    ndmax = max(nd.values(), key=Fraction)
    # ext
    astar = None
    for a in ASTARS:
        ok, res = run_ext(q0, q1, a, ndmax)
        if ok:
            astar, rec["ext"] = a, res
            break
    if astar is None:
        rec["ext"] = None
        rec["ok"] = False
        return rec
    rec["astar"] = astar
    # rII, one run for all n
    alo = min(ns.values())
    ok, res = run_rII(q0, q1, astar, ndmax, f"{alo:.2f}", [])
    if ok:
        rec["rII"] = {"all": {"alo": f"{alo:.2f}", "res": res}}
        rec["ok"] = True
        return rec
    rec["rII"] = {}
    allok = True
    for n in sorted(ns):
        a = f"{ns[n]:.2f}"
        ok, res = run_rII(q0, q1, astar, nd[n], a, [])
        if not ok:
            for mu in ["auto"] + MUS:
                ok, res = run_rII(q0, q1, astar, nd[n], a, [f"n:{n}:{mu}", "sorted"])
                if ok:
                    break
        rec["rII"][str(n)] = {"alo": a, "res": res, "ok": ok}
        allok = allok and ok
    rec["ok"] = allok
    return rec


def main():
    allow = provenance.pop_flag()
    rtlog, log = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    krange = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else None
    rttext, inp = provenance.read_input(rtlog)
    wins = defaultdict(dict)
    for line in provenance.data_lines(rttext):
        c = json.loads(line)
        if krange and not (krange[0] <= c["k"] < krange[1]):
            continue
        if c["mode"] is None:
            continue
        wins[(c["q"][0], c["q"][1])][c["n"]] = c["A"]
    # resume: a window is done when a certified record covers each of its n with a threshold alo <= A(n, W)
    done = {}
    try:
        for line in provenance.data_lines(open(log).read()):
            r = json.loads(line)
            if r["ok"]:
                rii = r["rII"]
                done[tuple(r["q"])] = ({n: Fraction(rii["all"]["alo"]) for n in r["n"]} if "all" in rii else
                                       {int(n): Fraction(v["alo"]) for n, v in rii.items()})
    except FileNotFoundError:
        pass

    def covered(q, ns):
        d = done.get((qdec(Fraction(q[0])), qdec(Fraction(q[1]))))
        return d is not None and all(n in d and d[n] <= Fraction(f"{A:.2f}") for n, A in ns.items())

    items = sorted(((q, ns) for q, ns in wins.items() if not covered(q, ns)), key=lambda it: Fraction(it[0][0]))
    nbad = 0
    head = provenance.header(programs=["rdiag", "ext", "rII"])
    print(head)
    print(inp, flush=True)
    with provenance.open_log(log, [head, inp], append=True, allow_other=allow) as f, \
            cf.ProcessPoolExecutor(workers) as ex:
        for rec in ex.map(window, items):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            bad = [] if rec["ok"] else ([n for n, v in rec.get("rII", {}).items() if not v.get("ok", True)] or ["ext"])
            nbad += bool(bad)
            print(f"q=[{rec['q'][0]},{rec['q'][1]}] astar={rec.get('astar')} "
                  f"rII={'all' if 'all' in rec.get('rII', {}) else 'per-n'} {'OK' if rec['ok'] else 'FAILED ' + str(bad)}",
                  flush=True)
    print(f"done: {len(items)} windows, {nbad} not certified")
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
