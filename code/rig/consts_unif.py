"""Constants of the uniform-in-n argument near q = 2 (alpha in [1/2, 10/19], q in [1.9, 2)), as quoted in the paper:
the far bounds |d/dalpha psi^(j)(v)| <= Lambda_{1,j}(v) of engine.far_Lambda for j = 0..3, the range of theta'(alpha)
and the constant C_r with |log(psi/E)| <= eta C_r on the complex disc |u| <= RHO. Every printed number is rounded
outward (upper bounds up, lower bounds down). Usage: consts_unif.py
"""
import os
import sys

from flint import arb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import far_Lambda, theta_range, near_zero_Cr, SINW  # noqa: E402
from cvx import RHO, V_FAR  # noqa: E402
import provenance  # noqa: E402


def up(x, d=4):
    """a decimal string >= every point of the ball x, with d significant digits"""
    from decimal import Decimal, ROUND_CEILING
    u = Decimal(x.upper().str(30, radius=False))
    q = Decimal(1).scaleb(u.adjusted() - d + 1)
    return str(u.quantize(q, rounding=ROUND_CEILING))


def down(x, d=4):
    from decimal import Decimal, ROUND_FLOOR
    lo = Decimal(x.lower().str(30, radius=False))
    q = Decimal(1).scaleb(lo.adjusted() - d + 1)
    return str(lo.quantize(q, rounding=ROUND_FLOOR))


def main():
    print("constants for alpha in [1/2, 10/19]")
    print(f"far lemma: lambda = v sin(omega), sin(omega) = {SINW.str(5)}, valid for v sin(omega) >= 3")
    for j in range(4):
        (U0, U1, W0, W1), LV = far_Lambda(V_FAR, j)
        print(f"far j={j}: U0 <= {up(U0)}, U1 <= {up(U1)}, W0 <= {up(W0)}, W1 <= {up(W1)}; "
              f"Lambda_1j({V_FAR}) <= {up(LV, 3)}")
    lo, hi = theta_range()
    print(f"theta'(alpha) in [{down(lo)}, {up(hi)}]")
    Cr, M = near_zero_Cr(RHO)
    print(f"near zero: rho = {RHO.str(3)}, M <= {up(M)}, C_r <= {up(Cr)}")


if __name__ == "__main__":
    print(provenance.header(), flush=True)
    main()
