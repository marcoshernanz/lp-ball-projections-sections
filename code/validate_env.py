"""Independent check of the envelopes of rig/phis.c (s4 env): |phi^{(k)}(v; p)| <= env(k, v) for v' >= v, at several
exponents p in P, by direct double-precision quadrature (the envelope must hold for every v' >= v; we test v' on a grid
of [v, 2v]).
usage: validate_env.py p_lo p_hi"""
import json
import math
import subprocess
import sys
from fractions import Fraction

import numpy as np
from scipy import special
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig"))
import provenance  # noqa: E402

GX, GW = np.polynomial.legendre.leggauss(16)


def phi_k(p, k, v):
    X = 45 ** (1 / p)
    edges = np.linspace(0, X, 6001)
    xs = ((edges[1:] - edges[:-1])[:, None] * (GX[None, :] + 1) / 2 + edges[:-1, None]).ravel()
    ws = ((edges[1:] - edges[:-1])[:, None] / 2 * GW[None, :]).ravel() * np.exp(-xs ** p) * xs ** k
    ws /= special.gamma(1 + 1 / p)
    out = np.empty(len(v))
    for i in range(0, len(v), 256):
        out[i:i + 256] = np.cos(np.outer(v[i:i + 256], xs) + k * math.pi / 2) @ ws
    return out


def main():
    print(provenance.header(drivers=[os.path.abspath(__file__)], programs=["s4"]), flush=True)
    out = provenance.check(subprocess.run(["./rig/s4", "env", sys.argv[1], sys.argv[2]], capture_output=True,
                                          text=True), "s4 env")
    rec = json.loads(out.stdout)
    plo, phi = Fraction(sys.argv[1]), Fraction(sys.argv[2])
    worst = 0
    for t in (0, 0.25, 0.5, 0.75, 1):
        p = float(plo + (phi - plo) * Fraction(t))
        for v, k, e in rec["env"]:
            vv = np.linspace(v, 2 * v, 400)
            val = np.abs(phi_k(p, k, vv)).max()
            if val < 1e-12:
                continue                  # below the accuracy of the double-precision quadrature
            if val / e > worst:
                worst, where = val / e, (p, k, v)
            if val > e:
                print(f"FAIL p={p} k={k} v={v}: |phi| = {val:.3e} > {e:.3e}")
    print(f"eta = {rec['eta']}, W = {rec['W']}, worst |phi^(k)| / envelope = {worst:.3f} at (p, k, v) = {where}")
    assert worst <= 1


if __name__ == "__main__":
    main()
