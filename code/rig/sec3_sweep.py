"""Sections of B_p^3: the sweep over p in [5/2, 26.3].

For each exponent interval P: the neighborhoods of d (if p_lo < 11/2) and e12 (if p_hi > 19/4) by sec3_local.certify
(Taylor's theorem with a bound for the third derivative), then the rest of the triangle {1 >= b >= c >= 0} by the
caps of sec3_caps.run (Busemann's theorem). A record is ok when all parts are. Writes one JSON line per interval,
with the hash of the code (sec3.code_hash); when resuming, only the ok records made by the same code are kept.
Usage: sec3_sweep.py log [workers] [--allow-other-code]
"""
import concurrent.futures as cf
import json
import sys
from fractions import Fraction

import provenance
import sec3
import sec3_caps
import sec3_local
from sec3 import code_hash

D_MAX, E_MIN = Fraction(11, 2), Fraction(19, 4)


def intervals():
    out, p = [], Fraction(5, 2)
    while p < Fraction(263, 10):
        w = Fraction(1, 8) if p < 8 else Fraction(1, 4) if p < 16 else Fraction(1, 2)
        q = min(p + w, Fraction(263, 10))
        out.append((p, q))
        p = q
    return out


def task(iv):
    plo, phi = iv
    rec = {"p": [str(plo), str(phi)], "code": code_hash()}
    dd = de = Fraction(0)
    ok = True
    if plo < D_MAX:
        r = sec3_local.certify("d", plo, phi)
        rec["local_d"] = r
        ok = ok and r["ok"]
        dd = Fraction(r["delta"]) if r["ok"] else Fraction(0)
    if phi > E_MIN:
        r = sec3_local.certify("e", plo, phi)
        rec["local_e"] = r
        ok = ok and r["ok"]
        de = Fraction(r["delta"]) if r["ok"] else Fraction(0)
    if ok:
        c = sec3_caps.run(plo, phi, dd, de)
        rec["caps"] = c
        ok = c["ok"]
    rec["ok"] = ok
    return rec


def main():
    allow = provenance.pop_flag()
    log = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    done = set()
    try:
        for line in provenance.data_lines(open(log).read()):
            r = json.loads(line)
            if r["ok"] and r.get("code") == code_hash():
                done.add(tuple(r["p"]))
    except FileNotFoundError:
        pass
    items = [iv for iv in intervals() if (str(iv[0]), str(iv[1])) not in done]
    nbad = 0
    head = sec3.header()
    print(head, flush=True)
    with provenance.open_log(log, [head], append=True, allow_other=allow) as f, cf.ProcessPoolExecutor(workers) as ex:
        for rec in ex.map(task, items):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            nbad += not rec["ok"]
            c = rec.get("caps", {})
            print(f"p=[{rec['p'][0]},{rec['p'][1]}] {'OK' if rec['ok'] else 'FAILED'} "
                  f"d={rec.get('local_d', {}).get('delta')} e={rec.get('local_e', {}).get('delta')} "
                  f"boxes={c.get('boxes')} psplits={c.get('psplits')} worst={c.get('worst_rel')} "
                  f"time={c.get('time')}", flush=True)
    print(f"done: {len(items)} intervals, {nbad} not certified")
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
