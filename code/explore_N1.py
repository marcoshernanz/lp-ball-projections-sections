"""Exploration of the near-extremizer lemma: Y = cos(th) X1 + sin(th) X2, density near 0."""
import math, numpy as np
from scipy import special, integrate
from fastphi import moment, targets

def dens(p):
    c = p / (2 * math.gamma(1 - 1 / p))
    return lambda x: c * np.abs(x) ** (p - 2) * np.exp(-np.abs(x) ** p)

def fY(p, th, ys):
    f = dens(p); c, s = math.cos(th), math.sin(th)
    L = 45 ** (1 / p)
    x = np.linspace(-L, L, 400001)
    out = []
    for y in ys:
        g = f(x) * f((y - c * x) / s) / s
        out.append(integrate.simpson(g, x=x))
    return np.array(out)

def kY(p, th, z):
    """E(z-|Y|)_+ = int_{-z}^{z} (z-|y|) fY(y) dy."""
    ys = np.linspace(0, z, 201)
    fy = fY(p, th, ys)
    return 2 * integrate.simpson((z - ys) * fy, x=ys)

for q in [1.02, 1.05, 1.1, 1.2, 1.3, 4/3, 1.36, 1.4]:
    p = q / (q - 1); c2, g = targets(p); cs = min(c2, g); s2 = moment(p, 2)
    for a0 in [0.1, 0.2, 0.3, 0.45]:
        ms = []
        for th in [math.pi/4, math.pi/4 - 0.02, math.pi/4 - 0.05]:
            ys = np.linspace(0, a0, 31)
            ms.append(fY(p, th, ys).min())
        m = min(ms)
        coef = m * s2 - c2 / 2  # rho ~ 1
        tau2max = a0 ** 2 * coef / (3 * m * s2 ** 2) if coef > 0 else 0
        print(f"q={q:.3f} alpha0={a0}: min fY on [0,a0] over theta range = {m:.4f}; f(0)@pi/4={fY(p,math.pi/4,[0])[0]:.4f}; m*s2 - c2/2 = {coef:+.4f}; tau_max={math.sqrt(max(tau2max,0)):.4f}", flush=True)
