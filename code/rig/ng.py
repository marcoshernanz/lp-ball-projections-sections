"""Near-Gaussian lemma (ball arithmetic, python-flint): for alpha = 1/q in (1/2, 20/39], i.e. q in [1.95, 2),
and every s >= 1,

    int_0^inf (1 - |psi(v)|^s) / v^2 dv >= sqrt(pi s / 2),                                   (*)

where psi(v) = E cos(v Z) and Z = X / sqrt(E X^2) is the normalised one-dimensional marginal. Since the left side
of (*) times sqrt(m2) sqrt(2/pi) / sqrt(s) is F_q(s) (Haagerup's function) and the right side gives g(q), (*) says
F_q(s) >= g(q) for all s >= 1, hence E|S| >= g(q) for every unit vector a in every dimension.

Notation: eta = alpha - 1/2 in (0, eta0], eta0 = 1/78; E(v) = exp(-v^2/2); x = v^2/2;
theta = 1 - m4/(3 m2^2) and Q(v) = (1 - theta x)_+^{1/theta}. The proof of (*):

 (a) int (1 - Q^s)/v^2 = sqrt(pi s/2) (1 + A), A >= theta/(8s) - theta^2/(128 s^2) (Beta integral; Kershaw).
 (b) Envelope lemma on [0, sqrt2]: |psi| <= Q.
 (c) Taylor in alpha at the Gaussian: psi = E + eta psi1(v) + eta^2 R, |R| <= K(v)/2, psi1 = d psi/d alpha at 1/2,
     K(v) >= sup_alpha |d^2 psi / d alpha^2|. Both from the rotated contour representation
        psi(v; alpha) = Re int_0^inf F(t) dt,  F = e^{i w} exp(i v t e^{i w}) A t^{p-2} e^{i w (p-2)} exp(-B (t e^{i w})^p),
     w = pi/6, p = 1/(1 - alpha), A = m2^{(p-1)/2} / ((1 - alpha) Gamma(alpha)), B = m2^{p/2}; the alpha-derivatives
     are the Taylor coefficients of F in alpha (power series arithmetic), integrated with acb_calc_integrate on
     [t0, T] plus explicit bounds on [0, t0] and [T, inf).
 (d) On cells of [sqrt2, V1]: psi <= Q_+ (one-sided envelope) and psi_- <= eta P(v), P = (-psi1 - E/eta0 + eta0 K/2)_+.
 (e) On [V1, inf): |psi - E| <= eta Lambda1(v) with an explicit Lambda1 = O(log v / v); E - Q_+ <= eta th1 max(x^2, 2x) E.
 (f) For s >= 1 the deficit is at most eta [r^{s-1} I_P + s b^{s-1} I_far], with r = eta0 max P, b = sup_{v>=V1} |psi|,
     and the gain is at least eta sqrt(pi/2) [th1min/(8 sqrt s) - eta0 th1min^2/(128 s^{3/2})]; after multiplying by
     sqrt(s) the gain increases and the deficit decreases in s (r < e^{-1/2}, b < e^{-3/2}), so s = 1 suffices.

Usage: ng.py [V1] [jobs]      (defaults 50, 4)
"""
import math
import json
import os
import sys
from multiprocessing import Pool

from flint import arb, acb, arb_series, acb_series, ctx

import provenance
from engine import umax, lmin

ctx.prec = 64
ctx.cap = 16                       # python-flint cuts every series at ctx.cap terms; see coeffs
A0 = arb(1) / 2
A1 = arb(20) / 39                  # alpha = 1/q, q = 1.95
ETA0 = A1 - A0                     # 1/78
OM = arb.pi() / 6
SINW, COSW = OM.sin(), OM.cos()
EIW = acb(COSW, SINW)
I = acb(0, 1)
T0 = arb("1e-10")
L0 = -T0.log()
T = arb(14)
MA = 8                             # alpha pieces for K
SQ2 = arb(2).sqrt()


def ball(lo, hi):
    return arb((lo + hi) / 2, ((hi - lo) / 2).upper())


def up(x):
    """float >= every point of the arb x"""
    return math.nextafter(float(x.upper()), math.inf)


def dn(x):
    return math.nextafter(float(x.lower()), -math.inf)


# Printed bounds are rounded outward: fup/sup for upper bounds, fdn for lower bounds (arguments are floats that
# are already bounds, e.g. up(x), dn(x)).
def fup(u, k):
    return f"{math.ceil(u * 10**k + abs(u) * 10**k * 1e-12) / 10**k:.{k}f}"


def fdn(l, k):
    return f"{math.floor(l * 10**k - abs(l) * 10**k * 1e-12) / 10**k:.{k}f}"


def sup_e(u, k):
    """u > 0 in scientific notation with k decimals, rounded up"""
    e = math.floor(math.log10(u))
    m = math.ceil(u / 10**e * 10**k * (1 + 1e-12)) / 10**k
    if m >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{k}f}e{e:+03d}"


# ---------------------------------------------------------------- alpha-series data
def series_data(al, N, cplx):
    S = acb_series if cplx else arb_series
    c = acb(al) if cplx else al
    a = S([c, 1], N)
    beta = 1 - a
    p = beta.inv()
    lm2 = ((2 - a).gamma() * a.rgamma()).log()
    logA = (p - 1) * lm2 / 2 + a.rgamma().log() - beta.log()
    logB = p * lm2 / 2
    return p, logA, logB


def coeffs(s, N):
    # python-flint cuts every series at ctx.cap terms without a warning; a request beyond the series raises
    # (the list returned omits trailing coefficients that are exactly zero; only those are filled in)
    if s.prec < N:
        raise RuntimeError(f"coeffs: {N} coefficients requested from a series of {s.prec} terms (ctx.cap = {ctx.cap})")
    c = list(s.coeffs())
    return c + [0 * c[0]] * (N - len(c))


def exp_coef(lams, k):
    """k-th Taylor coefficient of exp(sum_{j>=1} lams[j] e^j) (lams[0] ignored), all lams >= 0"""
    if k == 0:
        return arb(1)
    s = arb_series([0] + list(lams[1:k + 1]), k + 1).exp()
    return coeffs(s, k + 1)[k]


# ---------------------------------------------------------------- contour integral
def integrand(v, data, k):
    p, logA, logB = data

    def f(t, analytic):
        lx = t.log(analytic=analytic) + I * OM
        if not lx.is_finite():
            return lx
        lin = I * v * EIW * t + I * OM
        G = logA + (p - 2) * lx - (logB + p * lx).exp() + lin
        c = coeffs(G.exp(), k + 1)
        return c[k]
    return f


def tail_bound(al, k, lam):
    """bound on int_0^t0 |F_k| + int_T^inf |F_k| (F_k = k-th alpha-Taylor coefficient), for all alpha in the ball al
    and all v with v sin(w) >= lam >= 0"""
    N = k + 1
    p, logA, logB = (coeffs(s, N) for s in series_data(al, N, False))
    pM = p[0].upper()
    # the enclosures are over a ball containing the alpha's of interest, all >= 1/2, so p >= 2 for those
    # (used below as t^{p-2} <= 1 on [0, t0] and t^p >= t^2 on [T, inf)); only upper bounds are taken
    assert pM * OM < arb.pi() / 2
    Amax = logA[0].exp().upper()
    Bmax = logB[0].exp().upper()
    Bmin = logB[0].exp().lower()
    ab = lambda x: abs(x).upper()
    # [0, t0]: |g_j| <= l c_j for l = -log t >= L0;  |F_k| <= Amax l^k C_k
    d = [arb(0)] + [(ab(logB[i]) + ab(p[i]) * OM) / L0 + ab(p[i]) for i in range(1, N)]
    cj = [arb(0)]
    for j in range(1, N):
        delta = Bmax * T0 * T0 * L0 ** j * exp_coef(d, j)
        cj.append((ab(logA[j]) + ab(p[j]) * OM + delta) / L0 + ab(p[j]))
    Ck = exp_coef(cj, k)
    gam = sum(arb(math.factorial(k)) / math.factorial(i) * L0 ** i for i in range(k + 1)) * (-L0).exp()
    head = Amax * Ck * gam
    # [T, inf): |g_j| <= t^{pM + j} G_j; |F_k| <= Amax H_k t^m e^{-lam t} e^{-c t^2}
    e = [arb(0)] + [ab(logB[i]) + ab(p[i]) for i in range(1, N)]
    Gj = [arb(0)] + [ab(logA[j]) + ab(p[j]) + Bmax * exp_coef(e, j) for j in range(1, N)]
    Hk = exp_coef(Gj, k)
    m = pM - 2 + k * (pM + 1)
    c = Bmin * (pM * OM).cos()
    tailint = (c * T * T).gamma_upper((m + 1) / 2) / 2 * c ** (-(m + 1) / 2)
    tail = Amax * Hk * (-lam * T).exp() * tailint
    return (head + tail).upper()


def dpsi(v, al, k):
    """k-th alpha-derivative of psi(v; alpha), enclosing all v in the ball v and alpha in the ball al"""
    d = series_data(al, k + 1, True)
    J = acb.integral(integrand(acb(v), d, k), T0, T, rel_tol=1e-9, abs_tol=1e-11)
    lam = (v.lower() * SINW) if v.lower() > 0 else arb(0)
    err = tail_bound(al, k, lam)
    return (J.real + arb(0, err)) * math.factorial(k)


def Kbound(v):
    best = arb(0)
    for i in range(MA):
        lo, hi = A0 + ETA0 * i / MA, A0 + ETA0 * (i + 1) / MA
        h = (hi - lo) / 2
        d2 = dpsi(v, (lo + hi) / 2, 2)
        d3 = dpsi(v, ball(lo, hi), 3)
        K = abs(d2) + h * abs(d3)
        best = umax(best, K)
    return best


# ---------------------------------------------------------------- theta
def theta_series(al, N):
    a = arb_series([al, 1], N)
    lr = (4 - 3 * a).lgamma() + a.lgamma() - 2 * (2 - a).lgamma()      # log(m4 / m2^2)
    return coeffs(1 - lr.exp() / 3, N)


def theta_bounds(n=64):
    """theta'(alpha) on [1/2, alpha1]: on each piece theta'(c) +- h sup|theta''| (theta'' from the ball series)"""
    lo, hi = None, None
    for i in range(n):
        a, b = A0 + ETA0 * i / n, A0 + ETA0 * (i + 1) / n
        c, h = (a + b) / 2, (b - a) / 2
        d1 = theta_series(c, 2)[1]
        d2 = 2 * theta_series(ball(a, b), 3)[2]
        th1 = d1 + arb(0, (h * abs(d2)).upper())
        lo = lmin(th1) if lo is None else lmin(lo, th1)
        hi = umax(th1) if hi is None else umax(hi, th1)
    th_half = theta_series(A0, 1)[0]
    assert abs(th_half) < arb("1e-15")      # theta(1/2) = 0 exactly (Gamma(5/2)/Gamma(1/2) = 3/4)
    return lo, hi


# ---------------------------------------------------------------- cells
def cell_eval(va, vb, th1max, th0):
    v = ball(va, vb)
    x = v * v / 2
    E = (-x).exp()
    p1 = dpsi(v, A0, 1)
    K = Kbound(v)
    # one-sided envelope psi <= Q_+ for all eta in (0, eta0]
    if (th0 * x).upper() <= arb(1) / 2:
        env = -p1 - th1max * E * x * x / (2 * (1 - th0 * x)) - ETA0 * K / 2
        env2 = arb(1)
    else:
        env = -p1 - th1max * E * x * x - ETA0 * K / 2
        env2 = -p1 - ETA0 * K / 2 - 2 * th1max * x * E
    ok = bool(env > 0) and bool(env2 > 0)
    P = -p1 - E / ETA0 + ETA0 * K / 2
    Pup = max(0.0, up(umax(P)))                   # umax: raises unless P is finite
    return (float(va), float(vb), ok, dn(env), dn(env2), up(abs(p1)), up(K), Pup)


def cell(args):
    """cell [va, vb]; bisected (down to width 2^-12) until the envelope check passes; returns the list of pieces"""
    va, vb = arb(args[0]), arb(args[1])          # exact binary rationals
    th1max, th0 = arb(args[2]), arb(args[3])      # exact (mantissa, exponent) pairs
    out, todo = [], [(va, vb)]
    while todo:
        a, b = todo.pop()
        r = cell_eval(a, b, th1max, th0)
        if r[2] or b - a <= arb(2) ** -12:
            out.append(r)
        else:
            m = (a + b) / 2
            todo += [(a, m), (m, b)]
    return out


def grid(V1):
    """cells (exact binary rationals as strings) covering [sqrt2, V1]"""
    cuts = [arb(181) / 128]                       # < sqrt2; all cut points are exact binary rationals
    v = arb(3) / 2
    while v < V1:
        cuts.append(v)
        w = arb(1) / 32 if v < 8 else (arb(1) / 8 if v < 20 else arb(1) / 2)
        v = v + w
    cuts.append(arb(V1))
    return cuts


# ---------------------------------------------------------------- far tail
def far(V1, th1max):
    al = ball(A0, A1)
    p, logA, logB = (coeffs(s, 2) for s in series_data(al, 2, False))
    pM = p[0].upper()
    Amax, Bmax = logA[0].exp().upper(), logB[0].exp().upper()
    a1, p1, b1 = abs(logA[1]).upper(), abs(p[1]).upper(), abs(logB[1]).upper()
    # int t^a e^{-lam t} = Gamma(a+1) lam^{-a-1};  int t^a |log t| e^{-lam t} <= lam^{-a-1} (J(a) + Gamma(a+1) log lam)
    # a = p - 2 in [0, pM - 2] (<= 1): Gamma(a+1) <= 1, J(a) <= 1 + Gamma(a+2) <= 1 + Gamma(pM)
    # a = 2p - 2 in [2, 2pM - 2]:     Gamma(a+1) <= Gamma(2pM - 1), J(a) <= 1 + Gamma(2pM)
    g0, j0 = arb(1), 1 + arb(pM).gamma()
    g2, j2 = (2 * pM - 1).gamma(), 1 + (2 * pM).gamma()
    # Lambda1 <= (U0 + U1 log lam)/lam + (W0 + W1 log lam)/lam^3   (lam = v sin w >= 1)
    U0 = Amax * ((a1 + p1 * OM) * g0 + p1 * j0)
    U1 = Amax * p1 * g0
    W0 = Amax * Bmax * ((b1 + p1 * OM) * g2 + p1 * j2)
    W1 = Amax * Bmax * p1 * g2
    V = arb(V1)
    lamV = V * SINW
    assert lamV > 3 and U0 >= U1 and W0 >= W1      # then the bound on Lambda1 decreases in v >= V1
    Lam1V = (U0 + U1 * lamV.log()) / lamV + (W0 + W1 * lamV.log()) / lamV ** 3
    # int_V^inf Lambda1/v^2 dv with lam = v/2:  2 int (U0 + U1 log(v/2))/v^3 + 8 int (W0 + W1 log(v/2))/v^5
    lg = (V / 2).log()
    I1 = 2 * (U0 / (2 * V * V) + U1 * (lg / (2 * V * V) + 1 / (4 * V * V)))
    I2 = 8 * (W0 / (4 * V ** 4) + W1 * (lg / (4 * V ** 4) + 1 / (16 * V ** 4)))
    Ith = th1max * (V * V + 2) * (-V * V / 2).exp() / 4
    b = (-V * V / 2).exp() + ETA0 * Lam1V
    return (I1 + I2 + Ith).upper(), b.upper(), Lam1V.upper(), (U0, U1, W0, W1)


# ---------------------------------------------------------------- main
def main():
    print(provenance.header(), flush=True)
    V1 = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    th1min, th1max = theta_bounds()
    th0 = ETA0 * th1max
    print(f"alpha in [1/2, 20/39], eta0 = 1/78; theta' in [{fdn(dn(th1min), 6)}, {fup(up(th1max), 6)}], theta <= {fup(up(th0), 6)}")
    # validation against the closed form at the Gaussian point
    for v in (SQ2, arb(3), arb(6)):
        print(f"  psi1({float(v):.4f}) = {dpsi(v, A0, 1)}")
    cuts = grid(V1)
    exact = lambda x: tuple(int(y) for y in x.mid().man_exp())
    assert all(arb(float(c)) == c for c in cuts)
    args = [(float(cuts[i]), float(cuts[i + 1]), exact(arb(th1max.upper())), exact(arb(th0.upper())))
            for i in range(len(cuts) - 1)]
    assert arb(args[0][2]) >= th1max and arb(args[0][3]) >= th0
    with Pool(jobs) as pool:
        res = [r for lst in pool.map(cell, args, chunksize=4) for r in lst]
    res.sort()
    parsed = [(arb(r[0]), arb(r[1])) for r in res]
    assert all(arb(r[0]) == arb(float(r[0])) for r in res)          # float endpoints are exact
    assert parsed[0][0] <= SQ2 and parsed[-1][1] >= V1
    assert all(parsed[i][1] == parsed[i + 1][0] for i in range(len(parsed) - 1))
    allok = all(r[2] for r in res)
    if not all(math.isfinite(x) for r in res for x in r[3:8]):     # max and min below would drop a NaN
        raise RuntimeError("ng: a cell bound that is not finite")
    IP = arb(0)
    Pmax = 0.0
    for (va, vb), r in zip(parsed, res):
        IP += arb(r[7]) * (1 / va - 1 / vb)
        Pmax = max(Pmax, r[7])
    IP = IP.upper()
    worst = min(res, key=lambda r: min(r[3], r[4]))
    print(f"cells on [sqrt2, {V1}]: {len(res)}, envelope psi <= Q_+ on all: {allok}; worst envelope margin "
          f"{fdn(min(worst[3], worst[4]), 4)} at v in [{worst[0]:.4f}, {worst[1]:.4f}]")
    for r in res[::max(1, len(res) // 25)]:
        print(f"  v=[{r[0]:.4f},{r[1]:.4f}] env>={fdn(min(r[3], r[4]), 4)} |psi1|<={fup(r[5], 4)} K<={fup(r[6], 3)} P<={fup(r[7], 4)}")
    # cell data for the figure of the profile (code/figures/make_figures.py)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "rig", "ng_cells.json")
    with open(out, "w") as f:
        json.dump([{"v0": r[0], "v1": r[1], "env": min(r[3], r[4]), "psi1": r[5], "K": r[6], "P": r[7]} for r in res], f)
    print(provenance.file_line("output", out))
    Ifar, b, Lam1V, U = far(V1, th1max)
    r = ETA0 * arb(Pmax)
    gain = (arb.pi() / 2).sqrt() * (th1min / 8 - ETA0 * th1min ** 2 / 128)
    print(f"I_P <= {fup(up(IP), 5)}, max P <= {fup(Pmax, 4)}, r = eta0 max P <= {fup(up(r), 5)}")
    print(f"far tail (v >= {V1}): Lambda1(V1) <= {fup(up(Lam1V), 4)}, b <= {sup_e(up(b), 3)}, I_far <= {sup_e(up(Ifar), 4)}")
    print(f"s = 1: gain >= {fdn(dn(gain), 5)}, deficit <= {fup(up(IP + Ifar), 5)}")
    ok = (allok and bool(gain > IP + Ifar) and bool(r < arb(-0.5).exp()) and bool(b < arb(-1.5).exp()))
    print("NEAR-GAUSSIAN LEMMA: " + ("OK" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
