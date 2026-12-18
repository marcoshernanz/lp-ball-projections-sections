"""Sections of B_p^n, n >= 5: one crossing of the diagonal section and Ball's section (rig/cross on [5/2, 26.3]).

For every interval P of the cover of [5/2, 263/10] (the intervals of secn_sweep, split in two where cross fails, down
to width 1/64), cross classifies each n >= 5 on 16 equal pieces of P as '+' (V_n > 1), '-' (V_n < 1) or 'd' (V_n
strictly decreasing), with Taylor models for n < SB and one lemma for all n >= SB. This script checks that every piece of
every n is classified, and that G(oo) < 1 at p = 263/10, so V_n(263/10) <= G(n) < G(oo) < 1 for every n >= 5 (G is
strictly increasing on [5, oo), being strictly concave and bounded there by bg flat). By the argument in cross.c,
V_n - 1 then has exactly one zero p'(n) in (5/2, 263/10), with V_n > 1 before it and V_n < 1 after it.
It also reports, for n < SB, the enclosure of p'(n) given by the pieces: from the end of the last '+' piece to the
start of the first '-' piece. The '+' pieces for n >= SB use that G is nondecreasing on [5, oo) (bg flat).
Usage: cross_sweep.py log [workers] [SB] [--allow-other-code]
"""
import concurrent.futures as cf
import functools
import json
import os
import subprocess
import sys
from fractions import Fraction as Fr

import provenance
from secn import require
from secn_sweep import intervals, P_LO, P_HI, W_MIN

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILY = ("cross_sweep.py",)      # the drivers of the computation
PROGRAMS = ("cross",)
NSUB = 16


@functools.lru_cache(maxsize=None)
def code_hash():
    """the code hash of the files of the computation (first 16 hex digits), stored in every
    record: the code hash of provenance.py over the drivers FAMILY, the local modules they import, the C sources of
    PROGRAMS, fpsafe.h and the Makefile"""
    return provenance.code_hash(drivers=FAMILY, programs=PROGRAMS)[:16]


def header():
    """the provenance line of a log of this computation"""
    return provenance.header(drivers=FAMILY, programs=PROGRAMS)


def task(args):
    (plo, phi), sb = args
    out = subprocess.run([os.path.join(HERE, "cross"), str(plo), str(phi), str(sb), str(NSUB)], capture_output=True,
                         text=True)
    lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
    if provenance.failed(out) or not lines:
        return {"p": [str(plo), str(phi)], "code": code_hash(), "ok": False,
                "error": (out.stderr[-300:] + provenance.status(out)).strip()}
    r = json.loads(lines[-1])
    r["code"] = code_hash()
    r["ok"] = r["bad"] == 0
    return r


def load(log, sb):
    good = {}
    if os.path.exists(log):
        for line in provenance.data_lines(open(log).read()):
            r = json.loads(line)
            if r["ok"] and r.get("code") == code_hash() and r["SB"] == sb:
                good[(Fr(r["p"][0]), Fr(r["p"][1]))] = r
    return good


def chain(good):
    """the ok records covering [P_LO, P_HI] consecutively, or None"""
    out, p = [], P_LO
    while p < P_HI:
        nxt = [iv for iv in good if iv[0] == p]
        if not nxt:
            return None
        iv = min(nxt, key=lambda iv: iv[1])
        out.append(good[iv])
        p = iv[1]
    return out


def analyse(recs, sb):
    """the checks of the docstring; returns the per-n results"""
    require(Fr(recs[0]["p"][0]) == P_LO and Fr(recs[-1]["p"][1]) == P_HI)
    require(recs[-1]["Ginf_at_phi"][1] < 1 - 1e-9, "G(oo) < 1 at 263/10")     # printed with 11 digits
    res = {}
    for n in list(range(5, sb)) + ["large"]:
        cls, ends = "", []
        for r in recs:
            a, b = Fr(r["p"][0]), Fr(r["p"][1])
            c = r["large"]["cls"] if n == "large" else r["small"][str(n)]["cls"]
            require(len(c) == r["nsub"])
            cls += c
            ends += [a + (b - a) * Fr(j, r["nsub"]) for j in range(r["nsub"] + 1)][:-1]
        ends.append(P_HI)
        require(set(cls) <= set("+-d"), f"n = {n}: unclassified pieces")
        require(cls[0] == "+", f"n = {n}: V_n > 1 at 5/2")
        last_plus = max(i for i, ch in enumerate(cls) if ch == "+")
        minus = [i for i, ch in enumerate(cls) if ch == "-"]
        first_minus = min(minus) if minus else len(cls)
        # by the argument of cross.c the zero lies in [end of the last '+', start of the first '-'] (and after any '-'
        # there is no '+': checked here as a consequence)
        require(all(ch != "+" for ch in cls[first_minus:]), f"n = {n}: '+' after '-'")
        res[n] = {"lo": ends[last_plus + 1], "hi": ends[first_minus] if first_minus < len(cls) else P_HI,
                  "d_from": ends[min(i for i, ch in enumerate(cls) if ch == "d")] if "d" in cls else None}
    return res


def main():
    allow = provenance.pop_flag()
    log = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    sb = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    subprocess.run(["make", "-s", "cross"], cwd=HERE, check=True)
    good = load(log, sb)
    todo = [iv for iv in intervals() if iv not in good]
    todo.sort(key=lambda iv: -float(iv[1]))
    head = header()
    print(head, flush=True)
    with provenance.open_log(log, [head], append=True, allow_other=allow) as f, cf.ProcessPoolExecutor(workers) as ex:
        while todo:
            nxt = []
            for iv, rec in zip(todo, ex.map(task, [(iv, sb) for iv in todo])):
                rec["SB"] = sb
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"p=[{rec['p'][0]},{rec['p'][1]}] {'OK' if rec['ok'] else 'FAILED'} "
                      f"{rec.get('error') or ''}{(rec.get('large') or {}).get('cls', '')} t={rec.get('t')}", flush=True)
                if rec["ok"]:
                    good[iv] = rec
                elif iv[1] - iv[0] > W_MIN:
                    m = (iv[0] + iv[1]) / 2
                    nxt += [(iv[0], m), (m, iv[1])]
            todo = nxt
    recs = chain(good)
    require(recs is not None, "the ok records do not cover [5/2, 263/10]")
    res = analyse(recs, sb)
    print(f"code {code_hash()}, SB = {sb}, {len(recs)} intervals: every n >= 5 has exactly one crossing p'(n) in "
          f"(5/2, 263/10)")
    for n in list(range(5, sb)):
        print(f"  n = {n}: p'(n) in [{float(res[n]['lo']):.6f}, {float(res[n]['hi']):.6f}]")
    print(f"  n >= {sb}: p'(n) >= {float(res['large']['lo']):.6f}; the lemma ('d') from p = "
          f"{float(res['large']['d_from']):.6f}")


if __name__ == "__main__":
    main()
