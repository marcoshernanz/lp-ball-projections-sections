#!/usr/bin/env python3
"""Stage check_mid of run_all.sh: the middle dimensions n = 6..25 on [683/512, 19/10] are covered by the logs of rT,
far and odd read together (review round 6, FIX-3).

rT leaves each (window, n) either with a mode (A or B), and then the far zone of the window is done by far.log, or
open (mode null), and then the gap is done by the halving tree of odd.log, which sweep_odd.py builds for odd n only.
sweep_rT.py, sweep_far.py and sweep_odd.py each check their own part; this checks that no record falls between them:
  (1) for each n the windows of rT tile [683/512, 19/10] exactly; a record of mode A with odd n has A = oddA > 0;
  (2) every window with a record of mode A or B has a certified record of far.log for exactly that window, whose rII
      runs cover each such n with alo <= A (A as rT prints it, two decimals);
  (3) every open record has odd n and lies in a window [k/512, (k+1)/512] whose halving tree in odd.log is covered by
      certified leaves (rdiag big and small OK, lcc_eps >= 1/5).
paper_numbers.py makes the same checks when it takes its numbers from these logs.

Usage: check_mid.py [results_dir]      Exit status 0 only if every check holds.
"""
import json
import math
import os
import sys
from collections import defaultdict
from fractions import Fraction

import provenance

Q_LO, Q_HI = Fraction(683, 512), Fraction(19, 10)


def records(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.startswith("{")]


def odd_leaves(recs):
    """the certified leaves of a halving tree (records in depth-first order), or None if it is not covered"""
    def walk(i):
        r = recs[i]
        if r["ok"]:
            return [r], i + 1
        if i + 1 >= len(recs) or recs[i + 1]["depth"] != r["depth"] + 1:
            return None, i + 1
        a, j = walk(i + 1)
        if j >= len(recs):
            return None, j
        b, k = walk(j)
        return (a + b if a is not None and b is not None else None), k
    return walk(0)[0]


def main():
    rdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                              "..", "..", "results", "rig")
    print(provenance.header(), flush=True)
    bad = []
    rt = records(os.path.join(rdir, "rT.log"))
    # (1)
    for n in range(6, 26):
        bx = sorted((Fraction(c["q"][0]), Fraction(c["q"][1])) for c in rt if c["n"] == n)
        if not (bx and bx[0][0] == Q_LO and bx[-1][1] == Q_HI and all(bx[i][1] == bx[i + 1][0]
                                                                     for i in range(len(bx) - 1))):
            bad.append(f"rT: the windows of n = {n} do not tile [683/512, 19/10]")
    for c in rt:
        if c["mode"] == "A" and c["n"] % 2 and not (c["A"] == c["oddA"] and c["oddA"] > 0):
            bad.append(f"rT: mode A, odd n = {c['n']} on {c['q']} without A = oddA > 0")
    # (2)
    wins = defaultdict(dict)
    for c in rt:
        if c["mode"]:
            wins[(Fraction(c["q"][0]), Fraction(c["q"][1]))][c["n"]] = Fraction(f"{c['A']:.2f}")
    far = {}
    for r in records(os.path.join(rdir, "far.log")):
        if r["ok"]:
            far[(Fraction(r["q"][0]), Fraction(r["q"][1]))] = r
    for w, ns in wins.items():
        r = far.get(w)
        if r is None:
            bad.append(f"far: no certified record for the window [{w[0]}, {w[1]}]")
            continue
        rii = r["rII"]
        alo = ({n: Fraction(rii["all"]["alo"]) for n in r["n"]} if "all" in rii else
               {int(n): Fraction(v["alo"]) for n, v in rii.items()})
        if not all(n in alo and alo[n] <= A for n, A in ns.items()):
            bad.append(f"far: the window [{w[0]}, {w[1]}] does not cover every n of rT with alo <= A")
        if not ("all" in rii or all(v["ok"] and v["res"].rstrip().endswith("OK") for v in rii.values())):
            bad.append(f"far: a run of rII in the window [{w[0]}, {w[1]}] is not certified")
    # (3)
    trees, key = {}, None
    for r in records(os.path.join(rdir, "odd.log")):
        if r.get("top"):
            key = (Fraction(r["q"][0]), Fraction(r["q"][1]), r["n"])
            trees[key] = []
        if key is None:
            bad.append("odd: a record before the first top record")
            continue
        trees[key].append(r)
    nopen, used = 0, set()
    for c in rt:
        if c["mode"] is not None:
            continue
        nopen += 1
        if c["n"] % 2 == 0:
            bad.append(f"rT: open record with even n = {c['n']} on {c['q']} (no stage treats it)")
            continue
        k = math.floor(Fraction(c["q"][0]) * 512)
        if Fraction(c["q"][1]) > Fraction(k + 1, 512):
            bad.append(f"rT: open record on {c['q']} not inside a window k/512")
            continue
        used.add((Fraction(k, 512), Fraction(k + 1, 512), c["n"]))
    for it in sorted(used):
        lv = odd_leaves(trees[it]) if it in trees else None
        if lv is None:
            bad.append(f"odd: the halving tree of [{it[0]}, {it[1]}], n = {it[2]} is not covered")
            continue
        if not all(r["ok"] and r["big"].rstrip().endswith("OK") and r["small"].rstrip().endswith("OK")
                   and Fraction(r["lcc_eps"]) >= Fraction(1, 5) for r in lv):
            bad.append(f"odd: a leaf of [{it[0]}, {it[1]}], n = {it[2]} is not certified")
    for b in bad:
        print(b)
    print(f"check_mid: {len(rt)} records of rT, {sum(len(v) for v in wins.values())} with a mode in {len(wins)} "
          f"windows (far), {nopen} open in {len(used)} windows (odd); {len(bad)} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
