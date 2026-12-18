"""Dimension 3: the sign of h(q) = N_q(d) - 2^{1/2-1/q}, d = (1,1,1)/sqrt3, by chains of q-boxes.

On a box [q_-, q_+], Barthe-Naor monotonicity of N_q(d) and the monotonicity of 2^{1/2-1/q} give
    h > 0 on the box  if  N_{q_-}(d) > 2^{1/2-1/q_+},      h < 0 on the box  if  N_{q_+}(d) < 2^{1/2-1/q_-}.
N_q(d) is enclosed by n3p (command diag) at exact decimal q, and 2^{1/2-1/q} in ball arithmetic. The chain
"pos" covers [a, b] with boxes of the first kind, the chain "neg" with boxes of the second kind; the widths adapt
to the margin. One line per box is written to the log, after the provenance line; exit status 0 if the whole
interval is covered. A run of n3p with a nonzero exit status or with FPFLAG_FAILURE in its output aborts the sweep.
With "point", the sign of h at single exponents is decided from the same enclosures (the provenance line is printed
first).
Usage: sweep_cross3.py pos|neg a b log     (a, b exact decimals)
       sweep_cross3.py point q1 q2 ...
"""
import subprocess
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from fractions import Fraction

from flint import arb

import provenance

PROG = "n3p"     # the program that encloses N_q(d) (sweep_cross4.py and sweep_cross5.py set n4p, n5p)


def exact_double(s):
    """the exact value of the double printed by n3p/n4p as s (with %.17g): the decimal s is only the nearest
    17-digit decimal to that double, which float() recovers exactly"""
    x = float(s)
    assert f"{x:.17g}" == s, s
    return Fraction(x)


def diag(q):
    r = provenance.check(subprocess.run(["./n3p", q], input="diag\nend\n", capture_output=True, text=True),
                         f"n3p {q} diag")
    line = [l for l in r.stdout.splitlines() if l.startswith("diag")][0].split()
    return exact_double(line[1]), exact_double(line[2])


def exact(x):
    """the exact value of an arb with radius 0, as a fraction"""
    m, e = x.mid().man_exp()
    return Fraction(int(m)) * Fraction(2) ** int(e)


def c2(q):
    """enclosure [lo, hi] of 2^{1/2-1/q} for the exact decimal q"""
    x = Fraction(q)
    v = arb(2) ** (arb(1) / 2 - arb(x.denominator) / x.numerator)
    return exact(v.lower()), exact(v.upper())


def fmt(x):
    s = f"{float(x):.10f}"
    if Fraction(s) != x:
        raise RuntimeError(f"fmt: {x} is not a decimal with 10 places")
    return s


def sig5(x, up):
    """the fraction x with 5 significant digits, rounded up or down"""
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 5, (ROUND_CEILING if up else ROUND_FLOOR)
        d = Decimal(x.numerator) / Decimal(x.denominator)
    return f"{d:+.4e}"


def point(qs):
    print(provenance.header(programs=[PROG]), flush=True)
    ok = True
    for q in qs:
        (nlo, nhi), (clo, chi) = diag(q), c2(q)
        sign = "positive" if nlo > chi else ("negative" if nhi < clo else "undecided")
        ok = ok and sign != "undecided"
        print(f"h({q}) in [{sig5(nlo - chi, False)}, {sig5(nhi - clo, True)}]: {sign}")
    sys.exit(0 if ok else 1)


def main():
    if sys.argv[1] == "point":
        return point(sys.argv[2:])
    kind, a, b, log = sys.argv[1], Fraction(sys.argv[2]), Fraction(sys.argv[3]), sys.argv[4]
    q = a
    w = Fraction(1, 1000)
    unit = Fraction(1, 10 ** 10)
    nbox = 0
    head = provenance.header(programs=[PROG])
    print(head, flush=True)
    with provenance.open_log(log, [head]) as f:
        while q < b:
            w = max(unit, min(w, b - q))
            w = (w // unit) * unit
            qp = q + w
            if kind == "pos":
                N = diag(fmt(q))[0]
                C = c2(fmt(qp))[1]
                margin = N - C
            else:
                N = diag(fmt(qp))[1]
                C = c2(fmt(q))[0]
                margin = C - N
            ok = margin > 0
            f.write(f"{kind} [{fmt(q)}, {fmt(qp)}] N={float(N):.15f} c2={float(C):.15f} margin={float(margin):+.3e} "
                    f"{'OK' if ok else 'retry'}\n")
            f.flush()
            if ok:
                nbox += 1
                q = qp
                w = w * 2
            else:
                if w == unit:
                    print("stuck at", fmt(q))
                    sys.exit(1)
                w = w / 4
    if q != b:
        sys.exit(f"{kind}: the chain ends at {fmt(q)}, not at {fmt(b)}")
    print(f"{kind}: [{fmt(a)}, {fmt(b)}] covered by {nbox} boxes")


if __name__ == "__main__":
    main()
