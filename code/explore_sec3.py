"""Exploration (floating point): maximal sections of B_p^3, from the planar formula.

For a unit vector a in R^3 the section B_p^3 ∩ a^perp is a planar convex body; with an orthonormal basis e, f of
a^perp its area is A_p(a) = (1/2) int_0^{2pi} ||cos t e + sin t f||_p^{-2} dt. The coordinates u_i(t) vanish at
two points each, where |u_i|^p is not analytic; between them the integrand is analytic, so we integrate piecewise
with Gauss-Legendre.

Prints, for several p: the values at the diagonal d and at e12 = (e_1 + e_2)/sqrt 2, the eigenvalues of the
spherical Hessian of A_p at both points, the largest value of A_p on a grid of the triangle {a_1 >= a_2 >= a_3 >= 0}
away from d and e12, and the crossing p_0(3) where A_p(d) = A_p(e12).
"""
import numpy as np

GL_X, GL_W = np.polynomial.legendre.leggauss(40)


def frame(a):
    a = np.asarray(a, float)
    a = a / np.linalg.norm(a)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e = t - a.dot(t) * a
    e /= np.linalg.norm(e)
    return a, e, np.cross(a, e)


def area(p, a):
    a, e, f = frame(a)
    # zeros of u_i(t) = e_i cos t + f_i sin t in [0, pi) (the integrand has period pi)
    br = [0.0, np.pi]
    for i in range(3):
        if abs(e[i]) + abs(f[i]) < 1e-15:
            continue
        z = np.arctan2(-e[i], f[i]) % np.pi          # e_i cos z + f_i sin z = 0
        br.append(z)
    br = np.unique(np.round(br, 15))
    tot = 0.0
    for lo, hi in zip(br[:-1], br[1:]):
        if hi - lo < 1e-14:
            continue
        for k in range(4):                           # 4 equal parts of each piece
            l2, h2 = lo + (hi - lo) * k / 4, lo + (hi - lo) * (k + 1) / 4
            t = 0.5 * (h2 - l2) * GL_X + 0.5 * (h2 + l2)
            u = np.outer(np.cos(t), e) + np.outer(np.sin(t), f)
            g = (np.abs(u) ** p).sum(1) ** (-2.0 / p)
            tot += 0.5 * (h2 - l2) * GL_W.dot(g)
    return tot                                       # (1/2) * 2 * int_0^pi


def sph_hessian(p, x0, h=2e-3):
    x0 = np.asarray(x0, float) / np.linalg.norm(x0)
    _, b1, b2 = frame(x0)
    def F(s1, s2):
        v = x0 + s1 * b1 + s2 * b2
        return area(p, v / np.linalg.norm(v))
    f0 = F(0, 0)
    H = np.zeros((2, 2))
    H[0, 0] = (F(h, 0) - 2 * f0 + F(-h, 0)) / h ** 2
    H[1, 1] = (F(0, h) - 2 * f0 + F(0, -h)) / h ** 2
    H[0, 1] = H[1, 0] = (F(h, h) - F(h, -h) - F(-h, h) + F(-h, -h)) / (4 * h ** 2)
    return np.linalg.eigvalsh(H)


def tri_grid(m):
    pts = []
    for i in range(m + 1):
        for j in range(m + 1 - i):
            k = m - i - j
            x = np.array([i, j, k], float) / m       # x = a^2 on the simplex
            if x[0] >= x[1] >= x[2]:
                pts.append(np.sqrt(x))
    return np.array(pts)


def main():
    d = np.ones(3) / np.sqrt(3)
    e12 = np.array([1, 1, 0]) / np.sqrt(2)
    G = tri_grid(96)
    for p in [2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 8, 12, 16, 20, 24, 26.3]:
        Ad, Ae = area(p, d), area(p, e12)
        T = max(Ad, Ae)
        vals = np.array([area(p, a) for a in G])
        dist = np.minimum(np.linalg.norm(G - d, axis=1), np.linalg.norm(G - e12, axis=1))
        out = []
        for r in (0.05, 0.1, 0.2):
            m = dist >= r
            k = np.argmax(vals[m])
            out.append(f"r>={r}: {(T - vals[m][k]) / T:+.2e} at {np.round(G[m][k] ** 2, 3)}")
        print(f"p={p:5.2f} A(d)={Ad:.6f} A(e12)={Ae:.6f} rel diff={(Ad - Ae) / T:+.2e} "
              f"Hd={np.round(sph_hessian(p, d), 4)} He={np.round(sph_hessian(p, e12), 4)}; " + "; ".join(out),
              flush=True)
    lo, hi = 4.9, 5.1
    for _ in range(40):
        mid = (lo + hi) / 2
        if area(mid, d) > area(mid, e12):
            lo = mid
        else:
            hi = mid
    print(f"p_0(3) ~ {lo:.10f}")


if __name__ == "__main__":
    main()
