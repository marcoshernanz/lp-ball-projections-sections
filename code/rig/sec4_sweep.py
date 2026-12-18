"""Sections of B_p^4: the sweep over p in [5/2, 26.3].

For each interval of exponents P, s4 cover certifies the neighborhoods of d = (1,1,1) and e12 = (1,0,0) in the chart
(the largest radius in 1/32, 1/48, 1/64, 1/96, 1/128 that works; none where the Hessian is not positive definite) and
covers the rest of {1 >= b >= c >= e >= 0} by boxes. A record is ok when the cover is complete; it also gives the sign
of E = J(d) - J(e12) on P when it is the same on all of P. Writes one JSON line per interval with the hash of the
code; when resuming, only the ok records made by the same code are kept.
Usage: sec4_sweep.py log [workers] [--allow-other-code]
"""
import concurrent.futures as cf
import json
import sys
from fractions import Fraction

import provenance
import sec4
from sec4 import code_hash, require


def intervals():
    out, p = [], Fraction(5, 2)
    while p < Fraction(263, 10):
        w = (Fraction(1, 16) if p < 4 else Fraction(1, 8) if p < 6 else Fraction(1, 4) if p < 10
             else Fraction(1, 2) if p < 16 else Fraction(1))
        q = min(p + w, Fraction(263, 10))
        out.append((p, q))
        p = q
    return out


def task(iv):
    plo, phi = iv
    rec = sec4.run("cover", plo, phi)
    rec["code"] = code_hash()
    rec["ok"] = bool(rec["ok"]) and rec["status"] == 0
    return rec


def main():
    allow = provenance.pop_flag()
    log = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    sec4.build()
    ivs = intervals()
    require(ivs[0][0] == Fraction(5, 2) and ivs[-1][1] == Fraction(263, 10))
    require(all(a[1] == b[0] for a, b in zip(ivs, ivs[1:])))
    done = set()
    try:
        for line in provenance.data_lines(open(log).read()):
            r = json.loads(line)
            if r["ok"] and r.get("code") == code_hash():
                done.add(tuple(r["p"]))
    except FileNotFoundError:
        pass
    items = [iv for iv in ivs if (str(iv[0]), str(iv[1])) not in done]
    # longest first (large p: long tables and integrals)
    items.sort(key=lambda iv: -float(iv[1]))
    nbad = 0
    head = sec4.header()
    print(head, flush=True)
    with provenance.open_log(log, [head], append=True, allow_other=allow) as f, cf.ProcessPoolExecutor(workers) as ex:
        for rec in ex.map(task, items):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            nbad += not rec["ok"]
            z = rec["zones"]
            print(f"p=[{rec['p'][0]},{rec['p'][1]}] {'OK' if rec['ok'] else 'FAILED'} E_sign={rec['E_sign']} "
                  f"r_d={z[0]['r0']:.4g} r_e={z[1]['r0']:.4g} boxes={rec['examined']} "
                  f"margin={rec['min_margin']:.2e} time={rec['t']}", flush=True)
    print(f"done: {len(items)} intervals, {nbad} not certified")
    # final pass over the whole log: every interval needs a certified record made by the current code
    good = set()
    for line in provenance.data_lines(open(log).read()):
        r = json.loads(line)
        if r["ok"] and r.get("code") == code_hash():
            good.add(tuple(r["p"]))
    missing = [iv for iv in ivs if (str(iv[0]), str(iv[1])) not in good]
    print(f"log: {len(ivs) - len(missing)} of {len(ivs)} intervals certified with code {code_hash()}"
          + (f"; missing {[(str(a), str(b)) for a, b in missing]}" if missing else ""))
    require(not missing, "some intervals are not certified")


if __name__ == "__main__":
    main()
