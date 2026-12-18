"""Dimensions nlo..nhi: rT on the windows [k/512, (k+1)/512] (the last one capped at 19/10).

For each window and each n, rT certifies (see the header of rT.c) one of
    mode B:  E|S_q(a)| >= c2 for unit vectors a with max|a_j| <= A (A = bestB),
    mode A:  E|S_q(a)| >= E|S_q(d_n)| for unit vectors a with max|a_j| <= A (A = bestA; for odd n, A = oddA),
uniformly in q in the window. A window where some n gets neither is halved (down to width 1/4096) and rT is rerun on
the halves for those n only. Each line of the log is one (window, n) record with the fields used later:
mode ("A", "B" or null), A, and the rT values behind them. A run of rT with a nonzero exit status or with
FPFLAG_FAILURE in its output, or that does not print one record for each n asked for, aborts the sweep (the records
of the windows finished before stay in the log). The log is appended to (resume: windows with records for every n are
skipped), after a provenance line (see provenance.py; a log written by other code is refused unless
--allow-other-code is given). At the end the records of the log for the windows and dimensions of the run are checked
to tile each window for each n exactly, and the sweep exits nonzero if not (records with mode null are expected: the
odd gaps are closed by sweep_odd.py).
Usage: sweep_rT.py k_start k_end nlo nhi log [workers] [--allow-other-code]   (windows k_start <= k < k_end)
"""
import concurrent.futures as cf
import json
import subprocess
import sys
import time
from fractions import Fraction

import provenance

DEN = 512
QMAX = Fraction(19, 10)
MAXDEPTH = 3
KEEP = ["cvx", "Fpp_min", "kL", "kR", "Fn", "c2_hi", "sigR_hi", "sigC_hi", "TA", "bestA", "c", "bestB", "delta", "oddA",
        "odd_eps_in", "odd_eps", "odd_c", "odd_P2", "odd_H",
        "lcc_eps", "mA", "tauB", "slackB", "TB"]     # the last five: the decisive margins (mid-code NIT 8), new fields


def fstr(x):
    return f"{x.numerator}/{x.denominator}"


def run(q0, q1, nlo, nhi):
    t = time.time()
    r = subprocess.run(["nice", "-n", "10", "./rT", fstr(q0), fstr(q1), str(nlo), str(nhi)], capture_output=True, text=True)
    provenance.check(r, f"rT {fstr(q0)} {fstr(q1)} {nlo} {nhi}")
    recs = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    if sorted(rec["n"] for rec in recs) != list(range(nlo, nhi + 1)):
        raise RuntimeError(f"rT {fstr(q0)} {fstr(q1)} {nlo} {nhi}: records for n = {[rec['n'] for rec in recs]}")
    return recs, time.time() - t


def verdict(rec):
    n = rec["n"]
    if rec.get("bestB") is not None:
        return "B", rec["bestB"]
    if rec.get("bestA") is not None:
        if n % 2 == 0:
            return "A", rec["bestA"]
        if rec.get("oddA", -1) > 0:
            return "A", rec["oddA"]
    return None, None


def window(q0, q1, nlo, nhi, depth):
    """all records for [q0, q1], halving where needed; returns a list of compact records"""
    recs, dt = run(q0, q1, nlo, nhi)
    out, bad = [], []
    for rec in recs:
        mode, A = verdict(rec)
        if mode is None and depth < MAXDEPTH:
            bad.append(rec["n"])
            continue
        c = {"q": [fstr(q0), fstr(q1)], "n": rec["n"], "mode": mode, "A": A, "depth": depth, "time": round(dt, 1)}
        c.update({k: rec[k] for k in KEEP if k in rec})
        out.append(c)
    if bad:
        qm = (q0 + q1) / 2
        for a, b in [(q0, qm), (qm, q1)]:
            out += [c for c in window(a, b, min(bad), max(bad), depth + 1) if c["n"] in bad]
    return out


def task(k, nlo, nhi):
    q0 = Fraction(k, DEN)
    q1 = min(Fraction(k + 1, DEN), QMAX)
    return k, window(q0, q1, nlo, nhi, 0)


def tiled(recs, k, n):
    """the records of window k for dimension n tile the window exactly"""
    q0, q1 = Fraction(k, DEN), min(Fraction(k + 1, DEN), QMAX)
    iv = sorted((Fraction(c["q"][0]), Fraction(c["q"][1])) for c in recs)
    return bool(iv) and iv[0][0] == q0 and iv[-1][1] == q1 and all(iv[i][1] == iv[i + 1][0] for i in range(len(iv) - 1))


def main():
    allow = provenance.pop_flag()
    k0, k1, nlo, nhi = map(int, sys.argv[1:5])
    log = sys.argv[5]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    # resume: a window k is done when the log has records for every n of the run
    seen = {}
    try:
        for line in provenance.data_lines(open(log).read()):
            r = json.loads(line)
            seen.setdefault(r["k"], set()).add(r["n"])
    except FileNotFoundError:
        pass
    done = {k for k, ns in seen.items() if ns >= set(range(nlo, nhi + 1))}
    ks = [k for k in range(k0, k1) if k not in done]
    nfail = 0
    head = provenance.header(programs=["rT"])
    inputs = provenance.rt_inputs() if nhi >= 20 else []
    print("\n".join([head] + inputs), flush=True)
    with provenance.open_log(log, [head] + inputs, append=True, allow_other=allow) as f, \
            cf.ProcessPoolExecutor(workers) as ex:
        for k, recs in ex.map(task, ks, [nlo] * len(ks), [nhi] * len(ks)):
            for c in sorted(recs, key=lambda c: (c["n"], Fraction(c["q"][0]))):
                c["k"] = k
                f.write(json.dumps(c) + "\n")
                if c["mode"] is None:
                    nfail += 1
            f.flush()
            fails = sorted({c["n"] for c in recs if c["mode"] is None})
            print(f"k={k} records={len(recs)} fails={fails}", flush=True)
    print(f"done: {len(ks)} windows, {nfail} uncovered records")
    allrecs = {}
    for line in provenance.data_lines(open(log).read()):
        c = json.loads(line)
        if k0 <= c["k"] < k1 and nlo <= c["n"] <= nhi:
            allrecs.setdefault((c["k"], c["n"]), []).append(c)
    holes = [(k, n) for k in range(k0, k1) for n in range(nlo, nhi + 1)
             if not tiled(allrecs.get((k, n), []), k, n)]
    unc = sum(c["mode"] is None for rs in allrecs.values() for c in rs)
    print(f"log: windows {k0}..{k1 - 1}, n = {nlo}..{nhi}: {unc} records with mode null, {len(holes)} (window, n) not"
          f" tiled"
          + (f" (first {holes[:5]})" if holes else ""))
    sys.exit(0 if not holes else 1)


if __name__ == "__main__":
    main()
