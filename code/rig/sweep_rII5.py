"""Dimension 5, exponents above 1.6: the zone a_1 > alo, a_2 <= astar with rII in its fixed-dimension form.

For each q-box [k/512, (k+1)/512] of the ext5 sweep we take its Nd (an upper bound for N_{q_hi}(d_5)) and its astar
from the ext5 log and run
    rII q_lo q_hi astar 0 1e-6 d:Nd alo n:5:mu,
which certifies N_q(a) >= min(2^{1/2-1/q}, Nd) >= T_5(q) on the box for every unit a in R^5 with a_1 > alo and
a_2 <= astar. The smallest alo in the list ALOS that rII certifies with one of the slopes MUS is recorded; the
route of route5.c must then cover max_j a_j <= alo on the box. Successive boxes are searched from the previous
answer (a certificate for alo is also one for every larger alo, since the cells are a subset).

A run of rII counts only if its exit status is 0 and its output has no FPFLAG_FAILURE (the RESULT line kept for a
rejected run ends with EXIT=<status>). Every box k_start <= k < k_end must have a certified BOX line in the ext5 log.
Writes the provenance line, the hash of the ext5 log and one line per box to the log ("BOX k q_lo q_hi Nd astar alo
mu tried RESULT ...") and exits nonzero if some box is not certified.
Usage: sweep_rII5.py k_start k_end ext5_log log [chains]   (boxes k_start <= k < k_end)
"""
import concurrent.futures as cf
import subprocess
import sys
from fractions import Fraction

import provenance

ALOS = ["0.62", "0.63", "0.64", "0.65", "0.66", "0.67", "0.68", "0.69", "0.70", "0.71", "0.72", "0.73", "0.74",
        "0.75", "0.76", "0.78", "0.80"]
MUS = ["0.001", "0.002", "0.0005"]
DEN = 512


def dec(k):
    """exact decimal string of k / DEN"""
    x = Fraction(k, DEN)
    s = f"{float(x):.12f}".rstrip("0")
    assert Fraction(s) == x
    return s


def read_ext5(path):
    """(k -> (Nd, astar) from the BOX lines of the ext5 log, '# input' line); every BOX line must be certified"""
    text, inp = provenance.read_input(path)
    out = {}
    for line in provenance.data_lines(text):
        if not line.startswith("BOX"):
            continue
        f = line.split()
        k = int(f[1])
        nd = [x for x in f if x.startswith("Nd=")][0][3:]
        astar = [x for x in f if x.startswith("astar=")][0][6:]
        if not ("RESULT" in line and line.rstrip().endswith(" OK") and astar != "none" and " EXIT=" not in line):
            sys.exit(f"sweep_rII5: a box of the ext5 log is not certified: {line}")
        if k in out:
            sys.exit(f"sweep_rII5: box {k} appears twice in the ext5 log")
        out[k] = (nd, astar)
    return out, inp


def attempt(k, nd, astar, alo, tried):
    """rII on box k with this alo and the slopes MUS in turn; (mu, RESULT line) or (None, last RESULT line)"""
    res = "RESULT ERROR"
    for mu in MUS:
        r = subprocess.run(["./rII", f"{k}/{DEN}", f"{k + 1}/{DEN}", astar, "0", "1e-6", "d:" + nd, alo,
                            f"n:5:{mu}"], capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
        res = provenance.mark(lines[0] if lines else "RESULT ERROR", r)
        tried.append(alo + "/" + mu)
        if not provenance.failed(r) and res.rstrip().endswith("OK"):
            return mu, res
    return None, res


def chain(ks, ext5, guess):
    """the boxes ks in order, each searched from the previous answer"""
    out = []
    for k in ks:
        nd, astar = ext5[k]
        tried, best, i = [], None, ALOS.index(guess)
        mu, res = attempt(k, nd, astar, ALOS[i], tried)
        if mu is not None:
            best = (ALOS[i], mu, res)
            while i > 0:
                mu, res = attempt(k, nd, astar, ALOS[i - 1], tried)
                if mu is None:
                    break
                i -= 1
                best = (ALOS[i], mu, res)
        else:
            while i + 1 < len(ALOS):
                i += 1
                mu, res = attempt(k, nd, astar, ALOS[i], tried)
                if mu is not None:
                    best = (ALOS[i], mu, res)
                    break
        if best:
            guess = best[0]
            out.append((k, f"BOX {k} {dec(k)} {dec(k + 1)} Nd={nd} astar={astar} alo={best[0]} mu={best[1]} "
                           f"tried={','.join(tried)} {best[2]}", True))
        else:
            out.append((k, f"BOX {k} {dec(k)} {dec(k + 1)} Nd={nd} astar={astar} alo=none tried={','.join(tried)} "
                           f"{res}", False))
        print(out[-1][1], flush=True)
    return out


def main():
    k0, k1, log = int(sys.argv[1]), int(sys.argv[2]), sys.argv[4]
    nch = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    head = provenance.header(programs=["rII"])
    ext5, inp = read_ext5(sys.argv[3])
    print(head)
    print(inp, flush=True)
    ks = list(range(k0, k1))
    missing = [k for k in ks if k not in ext5]
    if missing:
        sys.exit(f"sweep_rII5: boxes {missing[:10]} are not in the ext5 log")
    parts = [ks[i * len(ks) // nch:(i + 1) * len(ks) // nch] for i in range(nch)]
    with cf.ThreadPoolExecutor(nch) as ex:
        results = [r for part in ex.map(lambda p: chain(p, ext5, "0.66"), parts) for r in part]
    results.sort()
    with provenance.open_log(log, [head, inp]) as f:
        for _, line, _ in results:
            f.write(line + "\n")
    bad = [k for k, _, ok in results if not ok]
    print(f"{len(ks)} boxes covering [{dec(k0)}, {dec(k1)}], {len(ks) - len(bad)} certified, {len(bad)} failed")
    for k in bad:
        print("FAILED", dec(k), dec(k + 1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
