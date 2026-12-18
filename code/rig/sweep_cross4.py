"""Dimension 4: the sign of h(q) = N_q(d_4) - 2^{1/2-1/q}, d_4 = (1,1,1,1)/2, by chains of q-boxes.

The same as sweep_cross3.py (same commands and output), with N_q(d_4) enclosed by n4p (command diag).
Usage: sweep_cross4.py pos|neg a b log     (a, b exact decimals)
       sweep_cross4.py point q1 q2 ...
"""
import subprocess
from fractions import Fraction

import provenance
import sweep_cross3


def exact_double(s):
    """the exact value of the double printed by n3p/n4p as s (with %.17g): the decimal s is only the nearest
    17-digit decimal to that double, which float() recovers exactly"""
    x = float(s)
    assert f"{x:.17g}" == s, s
    return Fraction(x)


def diag(q):
    r = provenance.check(subprocess.run(["./n4p", q], input="diag\nend\n", capture_output=True, text=True),
                         f"n4p {q} diag")
    line = [l for l in r.stdout.splitlines() if l.startswith("diag")][0].split()
    return exact_double(line[1]), exact_double(line[2])


sweep_cross3.diag = diag
sweep_cross3.PROG = "n4p"

if __name__ == "__main__":
    sweep_cross3.main()
