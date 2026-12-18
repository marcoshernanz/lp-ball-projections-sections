"""Constants of the section argument near p = 2 (eta = 1/2 - 1/p in [0, 1/10], p in (2, 5/2]), as quoted in the paper:
the far bounds |d/deta psi^(j)(v)| <= Lt_{1,j}(v) of engine_sec.far_Lambda for j = 0..3 and the decay constants c_j
of cvx_sec.far_consts, the range of theta/eta and the constant C_r with |log(psi/E)| <= eta C_r on the complex disc
|u| <= RHO. Every printed number is rounded outward (upper bounds up, lower bounds down). Usage: consts_sec.py
"""
import os
import sys

from flint import arb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine_sec import far_Lambda, theta_range, near_zero_Cr, SINW, ETA_M  # noqa: E402
from cvx_sec import RHO, V_FAR, far_consts  # noqa: E402
from consts_unif import up, down  # noqa: E402
from oddn_sec import far_kappa  # noqa: E402
import provenance  # noqa: E402


def main():
    assert (ETA_M - arb(1) / 10).contains(0) and ETA_M.rad() < 1e-7
    print("constants for eta in [0, 1/10]")
    print(f"far lemma: lambda = v sin(omega), sin(omega) = {SINW.str(5)}, valid for v sin(omega) >= 3")
    for j in range(4):
        (U0, W0, W1, X0, X1), LV = far_Lambda(V_FAR, j)
        print(f"far j={j}: U0 <= {up(U0) if j else 0}, W0 <= {up(W0)}, W1 <= {up(W1)}, X0 <= {up(X0)}, "
              f"X1 <= {up(X1)}; Lt_1j({V_FAR}) <= {up(LV, 3)}")
    _, cs = far_kappa(V_FAR)
    for j, (c, m) in enumerate(zip(cs, (3, 2, 3, 4))):
        if j < 3:
            assert c >= far_consts()[j][0]
        print(f"decay j={j}: sup_eta |d psi^(j)/d eta| <= {up(c)} log(v)/v^{m} for v >= {V_FAR}")
    lo, hi = theta_range()
    print(f"theta/eta in [{down(lo)}, {up(hi)}]")
    Cr, M = near_zero_Cr(RHO)
    print(f"near zero: rho = {RHO.str(3)}, M <= {up(M)}, C_r <= {up(Cr)}")


if __name__ == "__main__":
    print(provenance.header(), flush=True)
    main()
