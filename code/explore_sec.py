"""Exploration (floating point): the section analogue of the uniform argument near p = 2.

For p > 2 let Zt have density proportional to exp(-|z|^p), normalized to variance 1, and psit(v) = E cos(v Zt).
Ball's AM-GM step gives, for a unit vector a with x_j = a_j^2 > 0 and s_j = 1/x_j,
    int_0^inf prod_j psit(a_j v) dv <= sum_j x_j G(s_j),   G(s) = sqrt(s) int_0^inf |psit(v)|^s dv,
with equality at the diagonal for even n. The diagonal sections are then maximal in every even dimension if G is
concave on [2, inf) and G <= l_3 (the tangent of G at 3) on [1, 2]. To first order in eta = 1/2 - 1/p,
G(s) = sqrt(pi/2) (1 + eta (h(s) - 1)), h(s) = (s - 1) log(s / (s - 1)), so s^3 G''/eta -> -sqrt(pi/2) s/(s - 1).
This script measures s^3 G''(s)/eta on [1, 1000] and the tangent margin (l_3 - G)/eta on [1, 2], and the odd-n
defect dt_n = 2 sqrt(n) int_{psit < 0} |psit|^n dv.

Usage: python code/explore_sec.py [p ...]
"""
import math
import sys

import numpy as np
from scipy import integrate, special


def psit_grid(p, V=300.0, h=0.004):
    alpha = 1 / p
    c = math.sqrt(special.gamma(3 * alpha) / special.gamma(alpha))
    W = (40.0) ** (1 / p)                       # exp(-W^p) = e^-40
    vs = np.arange(0.0, V + h / 2, h)
    out = np.empty_like(vs)
    g = special.gamma(1 + alpha)
    for i, v in enumerate(vs):
        w = v / c
        if w == 0:
            val, _ = integrate.quad(lambda t: math.exp(-t ** p), 0, W)
        else:
            val, _ = integrate.quad(lambda t: math.exp(-t ** p), 0, W, weight="cos", wvar=w, limit=400)
        out[i] = val / g
    return vs, out


def G_of(vs, ps, s):
    return math.sqrt(s) * integrate.simpson(np.abs(ps) ** s, x=vs)


def main():
    plist = [float(a) for a in sys.argv[1:]] or [2.05, 2.1, 2.2]
    for p in plist:
        eta = 0.5 - 1 / p
        vs, ps = psit_grid(p)
        neg = ps < 0
        first0 = vs[np.argmax(neg)] if neg.any() else float("nan")
        print(f"p = {p}: eta = {eta:.5f}, first zero of psit near v = {first0:.3f}, min psit = {ps.min():.3e}, "
              f"psit(0) = {ps[0]:.8f}", flush=True)
        hs = 1e-3
        G = lambda s: G_of(vs, ps, s)
        # concavity on [2, 1000]
        rows = []
        for s in [1.2, 1.4, 1.6, 1.8, 2, 2.2, 2.5, 3, 4, 5, 7, 10, 20, 50, 100, 300, 1000]:
            g2 = (G(s + hs) - 2 * G(s) + G(s - hs)) / hs ** 2
            rows.append((s, s ** 3 * g2 / eta, -math.sqrt(math.pi / 2) * s / (s - 1)))
        print("   s     s^3 G''/eta   first order")
        for s, a, b in rows:
            print(f"  {s:7.1f}  {a:+10.4f}  {b:+10.4f}")
        G3 = G(3.0)
        dG3 = (G(3 + hs) - G(3 - hs)) / (2 * hs)
        marg = [(s, (G3 + dG3 * (s - 3) - G(s)) / eta) for s in np.linspace(1, 2, 11)]
        h = lambda s: (s - 1) * math.log(s / (s - 1)) if s > 1 else 0.0
        hp3 = math.log(1.5) - 1 / 3
        print("  tangent margin (l_3 - G)/eta on [1, 2] (first order in brackets):")
        print("   " + "  ".join(f"{s:.1f}:{m:+.4f}[{math.sqrt(math.pi / 2) * (h(3) + hp3 * (s - 3) - h(s)):+.3f}]"
                                 for s, m in marg))
        for n in (3, 5, 7):
            dn = 2 * math.sqrt(n) * integrate.simpson(np.where(neg, np.abs(ps) ** n, 0.0), x=vs)
            print(f"  odd defect n = {n}: {dn:.3e} ({dn / eta:.3e} eta)")
        print(flush=True)


if __name__ == "__main__":
    main()
