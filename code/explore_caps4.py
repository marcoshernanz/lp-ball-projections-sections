"""Exploration (floating point): how many caps would a cover of the dimension-4 fundamental domain need?

Mimics code/rig/sweep_caps.py in dimension 4: the spherical tetrahedron {a_1 >= a_2 >= a_3 >= a_4 >= 0} with
vertices e1, e12, d3, d4 is split recursively into 8 (edge midpoints), tetrahedra inside the zone {a_2 >= astar}
or within angle s0 of d4 are skipped, and the others are accepted when the cap bound of Lemma "cap",
cos(rho) N(c) - sin(rho) |y - N(c) c|, at q_- is at least T_4(q_+) = min(2^{1/2-1/q_+}, N_{q_+}(d4)).
Prints the number of caps, the depth histogram and the failures.

Usage: python code/explore_caps4.py q_lo q_hi astar s0 [maxdepth]
"""
import math
import sys
from collections import Counter

import numpy as np
from scipy import integrate, interpolate, special

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fastphi import Grid  # noqa: E402


class Field:
    def __init__(self, q):
        self.q = q
        p = q / (q - 1)
        G = Grid(p, T=200.0, h=0.002)
        self.t = G.t
        self.s = interpolate.CubicSpline(G.t, G.v)
        self.m2 = math.exp(special.gammaln(1 + 1 / p) - special.gammaln(1 - 1 / p))
        self.ds = self.s.derivative()
        self.G = math.gamma(1 / q)

    def value_grad(self, c):
        t = self.t
        f = [self.s(cj * t) for cj in c]
        df = [self.ds(cj * t) for cj in c]
        P = np.prod(f, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = (1 - P) / t ** 2
        g[0] = self.m2 / 2
        N = self.G * 2 / math.pi * (integrate.simpson(g, x=t) + 1 / t[-1])
        y = []
        for j in range(len(c)):
            Pj = df[j] * np.prod([f[k] for k in range(len(c)) if k != j], axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = Pj / t
            g[0] = -self.m2 * c[j]
            y.append(-self.G * 2 / math.pi * integrate.simpson(g, x=t))
        return N, np.array(y)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def ang(u, v):
    return 2 * math.asin(min(1.0, np.linalg.norm(u - v) / 2))


def split(T):
    A, B, C, D = T
    m = lambda x, y: unit(x + y)
    ab, ac, ad, bc, bd, cd = m(A, B), m(A, C), m(A, D), m(B, C), m(B, D), m(C, D)
    return [(A, ab, ac, ad), (ab, B, bc, bd), (ac, bc, C, cd), (ad, bd, cd, D),
            (ab, ac, ad, bd), (ab, ac, bc, bd), (ac, ad, bd, cd), (ac, bc, bd, cd)]


def main():
    qlo, qhi, astar, s0 = (float(x) for x in sys.argv[1:5])
    maxdepth = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    E1, E12, D3, D4 = unit([1, 0, 0, 0]), unit([1, 1, 0, 0]), unit([1, 1, 1, 0]), unit([1, 1, 1, 1])
    Fhi = Field(qhi)
    target = min(2 ** (0.5 - 1 / qhi), Fhi.value_grad(D4)[0])
    F = Field(qlo)
    stack = [((E1, E12, D3, D4), 0)]
    caps, skipped, fails = Counter(), 0, []
    worst = math.inf
    while stack:
        T, dep = stack.pop()
        if all(v[1] >= astar for v in T) or all(ang(v, D4) <= s0 for v in T):
            skipped += 1
            continue
        c = unit(sum(T))
        rho = max(ang(c, v) for v in T)
        N, y = F.value_grad(c)
        lb = math.cos(rho) * N - math.sin(rho) * np.linalg.norm(y - (y @ c) * c)
        if lb >= target:
            caps[dep] += 1
            worst = min(worst, lb - target)
            continue
        if dep >= maxdepth:
            fails.append((np.round(c, 3), lb - target))
            if len(fails) > 5:
                break
            continue
        stack += [(S, dep + 1) for S in split(T)]
    print(f"q in [{qlo}, {qhi}], astar {astar}, s0 {s0}: {sum(caps.values())} caps {dict(sorted(caps.items()))}, "
          f"{skipped} skipped, worst margin {worst:.2e}, fails {fails[:5]}")


if __name__ == "__main__":
    main()
