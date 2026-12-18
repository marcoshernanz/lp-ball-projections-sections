"""Sections of B_p^n, n >= 5: the sweep over p in [5/2, 26.3] (secn.certify on each interval).

Intervals of width 1/16 below 3, 1/8 below 4, 1/4 below 16 and 1/2 above; an interval that fails is split in two, down to width 1/64. Writes one
JSON line per certified or failed interval with the hash of the code; when resuming, the ok records made by the same
code are kept. At the end the ok records of the log must cover [5/2, 263/10].
Usage: secn_sweep.py log [workers] [--allow-other-code]
"""
import concurrent.futures as cf
import json
import sys
from fractions import Fraction as Fr

import provenance
import secn
from secn import code_hash, require

P_LO, P_HI, W_MIN = Fr(5, 2), Fr(263, 10), Fr(1, 64)


def intervals():
    out, p = [], P_LO
    while p < P_HI:
        w = Fr(1, 16) if p < 3 else Fr(1, 8) if p < 4 else Fr(1, 4) if p < 16 else Fr(1, 2)
        q = min(p + w, P_HI)
        out.append((p, q))
        p = q
    return out


def task(iv):
    try:
        return secn.certify(*iv)
    except Exception as e:          # a failed check is a failed interval, not a crash of the sweep
        return {"p": [str(iv[0]), str(iv[1])], "code": code_hash(), "ok": False, "why": repr(e)[:300]}


def covered(log):
    good = []
    for line in provenance.data_lines(open(log).read()):
        r = json.loads(line)
        if r["ok"] and r.get("code") == code_hash():
            good.append((Fr(r["p"][0]), Fr(r["p"][1])))
    good.sort()
    p = P_LO
    for a, b in good:
        if a <= p < b:
            p = b
    return p, good


def summary(r):
    if "flat" not in r or r["flat"].get("status") != 0:
        return f"flat failed: {r.get('why') or (r.get('flat') or {}).get('error')}"
    mids = r.get("mid", {})
    w = min((m.get("worst") or 1e9) for m in mids.values()) if mids else None
    bad = [n for n, m in mids.items() if m.get("ok") != 1]
    return (f"A10={r['flat']['A10']:.3g} odd11 U1={r['odd11']['U1']:.3g} U2={r['odd11']['U2']:.3g} "
            f"e12={'ok' if r['zone'][0] != '-1' else 'none'} mid worst={w} bad={bad} "
            f"cls={[c[2] if c else None for c in r['classes'].values()]}")


def main():
    allow = provenance.pop_flag()
    log = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    secn.build()
    todo = intervals()
    require(todo[0][0] == P_LO and todo[-1][1] == P_HI and all(a[1] == b[0] for a, b in zip(todo, todo[1:])))
    try:
        _, good = covered(log)
    except FileNotFoundError:
        good = []
    gs = set(good)
    todo = [iv for iv in todo if iv not in gs and not any(a <= iv[0] and iv[1] <= b for a, b in good)]
    todo.sort(key=lambda iv: -float(iv[1]))          # long runs (large p) first
    nfail = 0
    head = secn.header()
    print(head, flush=True)
    with provenance.open_log(log, [head], append=True, allow_other=allow) as f, cf.ProcessPoolExecutor(workers) as ex:
        while todo:
            nxt = []
            for iv, rec in zip(todo, ex.map(task, todo)):
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"p=[{rec['p'][0]},{rec['p'][1]}] {'OK' if rec['ok'] else 'FAILED'} {summary(rec)}", flush=True)
                if not rec["ok"]:
                    if iv[1] - iv[0] > W_MIN:
                        m = (iv[0] + iv[1]) / 2
                        nxt += [(iv[0], m), (m, iv[1])]
                    else:
                        nfail += 1
            todo = nxt
    p, _ = covered(log)
    print(f"log: certified up to p = {p} (target {P_HI}) with code {code_hash()}; {nfail} intervals failed at the "
          f"smallest width")
    require(p >= P_HI, "the certified intervals do not cover [5/2, 26.3]")


if __name__ == "__main__":
    main()
