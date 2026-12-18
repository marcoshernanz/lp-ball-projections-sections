"""Ball-arithmetic engine for the uniform-in-n results near q = 2 (python-flint).

Notation as in the paper: alpha = 1/q in [1/2, ALPHA_M] with ALPHA_M = 10/19 (q >= 1.9), eta = alpha - 1/2;
Z = X / sqrt(m2) is the normalized one-dimensional marginal, psi(u; alpha) = E cos(u Z), E(u) = exp(-u^2/2) (the
Gaussian case alpha = 1/2) and D = psi - E. Derivatives in u are written D_j = d^j D / du^j.

Two sources for D and its derivatives:
  * the moment series D(u) = sum_{k>=2} (-1)^k (m_{2k}(alpha) - (2k-1)!!) u^{2k} / (2k)!, m_{2k} = E Z^{2k}
    = Gamma(alpha + 2k(1 - alpha)) / (Gamma(alpha) m_2^k), m_2 = Gamma(2 - alpha) / Gamma(alpha) (for small u);
  * the rotated contour of the paper (Lemma "contour"), with the u-derivatives obtained by the factor
    (i t e^{i omega})^j in the integrand (for larger u).
Both give Taylor coefficients in alpha by power-series arithmetic: with alpha a ball, the k-th coefficient encloses
(d/dalpha)^k / k! at every point of the ball.
"""
import math
import sys

from flint import arb, acb, arb_series, acb_series, ctx

if sys.flags.optimize:
    # the programs of the proof state some of their checks as assert statements, which python -O removes
    raise RuntimeError("the programs must not be run with python -O (or PYTHONOPTIMIZE)")

ctx.prec = 64
# python-flint truncates every series to ctx.cap terms without a warning (10 by default). The longest series the
# programs request has 10 terms; the cap is set here, and every request is checked against it (coeffs,
# series_data, mom_coeffs), so that a longer request raises instead of losing its last coefficients.
ctx.cap = 16
HALF = arb(1) / 2
ALPHA_M = arb(10) / 19             # q = 1.9
ETA_M = ALPHA_M - HALF             # 1/38
OM = arb.pi() / 6
SINW, COSW = OM.sin(), OM.cos()
EIW = acb(COSW, SINW)


def set_contour(om):
    """use the ray arg z = om in the contour integral (Lemma "contour" holds for 0 < om < pi/(2p), p = 1/(1-alpha))"""
    global OM, SINW, COSW, EIW
    OM = arb(om)
    SINW, COSW = OM.sin(), OM.cos()
    EIW = acb(COSW, SINW)


AMOM = None                        # None: mom_tail for alpha in [1/2, ALPHA_M]; else for alpha in [1/2, AMOM]


def set_moment_range(amax):
    """make mom_tail valid for alpha in [1/2, amax], amax < 3/4 (see mom_tail for the condition checked)"""
    global AMOM
    AMOM = arb(amax)
    assert AMOM < arb(3) / 4
I = acb(0, 1)
T0 = arb("1e-10")
L0 = -T0.log()
T = arb(14)


def ball(lo, hi):
    lo, hi = arb(lo), arb(hi)
    return arb((lo + hi) / 2, ((hi - lo) / 2).upper())


def finite(x):
    """x as a ball, after checking that it is finite. Python's max and min compare with <, which is False for a NaN
    ball, so a NaN would be dropped (or kept) without notice; every max or min of balls in a bound goes through the
    helpers below, which raise instead."""
    x = x if isinstance(x, arb) else arb(x)
    if not x.is_finite():
        raise RuntimeError(f"a ball that is not finite in a bound: {x}")
    return x


def umax(*xs):
    """an upper bound for every ball of xs: the largest upper end (exact)"""
    return max(arb(finite(x).upper()) for x in xs)


def umin(*xs):
    """an upper bound for the smallest of the balls xs: the smallest upper end (exact)"""
    return min(arb(finite(x).upper()) for x in xs)


def lmin(*xs):
    """a lower bound for every ball of xs: the smallest lower end (exact)"""
    return min(arb(finite(x).lower()) for x in xs)


def lmax(*xs):
    """a lower bound for the largest of the balls xs: the largest lower end (exact)"""
    return max(arb(finite(x).lower()) for x in xs)


def check_tiling(pieces, lo, hi, what):
    """raises unless the intervals pieces = [(a, b), ...] tile [lo, hi] exactly: a_0 = lo, b_i = a_{i+1}, b_last = hi,
    each a_i < b_i. The ends must be exact numbers (int, Fraction, or exact arb) and are compared exactly."""
    def ex(x):
        return x if not isinstance(x, arb) else (x if x.is_exact() else None)
    ends = [lo] + [x for p in pieces for x in (p[0], p[1])] + [hi]
    if not pieces or any(ex(x) is None for x in ends):
        raise RuntimeError(f"{what}: the pieces are not given by exact ends")
    if not (all(ends[2 * k] == ends[2 * k + 1] for k in range(len(ends) // 2))
            and all(p[0] < p[1] for p in pieces)):
        raise RuntimeError(f"{what}: the pieces do not tile [{lo}, {hi}]")


def check_cover(balls, lo, hi, what):
    """raises unless the balls, in order, cover [lo, hi] (balls or numbers): the first lower end <= lo, each upper end
    >= the next lower end, the last upper end >= hi. The ends of balls are exact numbers, compared exactly."""
    lo, hi = finite(lo), finite(hi)
    bs = [finite(b) for b in balls]
    if not (bs and arb(bs[0].lower()) <= arb(lo.lower()) and arb(bs[-1].upper()) >= arb(hi.upper())
            and all(arb(bs[i].upper()) >= arb(bs[i + 1].lower()) for i in range(len(bs) - 1))):
        raise RuntimeError(f"{what}: the boxes do not cover [{lo}, {hi}]")


def hull(*xs):
    return ball(lmin(*xs), umax(*xs))


def up(x):
    return math.nextafter(float(x.upper()), math.inf)


def dn(x):
    return math.nextafter(float(x.lower()), -math.inf)


def coeffs(s, N):
    """the first N coefficients of the series s, which must hold at least N terms (s.prec >= N: a series cut by
    ctx.cap, or computed to a lower order, raises). The list that python-flint returns omits trailing coefficients
    that are exactly zero; only those are filled in."""
    if s.prec < N:
        raise RuntimeError(f"coeffs: {N} coefficients requested from a series of {s.prec} terms (ctx.cap = {ctx.cap})")
    c = list(s.coeffs())
    return c + [0 * c[0]] * (N - len(c))


# ---------------------------------------------------------------- Gaussian
def Ederivs(u, J):
    """E, E', ..., E^(J) at the ball u (E^(j) = (-1)^j He_j(u) E)."""
    E = (-u * u / 2).exp()
    he = [arb(1), u]
    for j in range(2, J + 1):
        he.append(u * he[-1] - (j - 1) * he[-2])
    return [(-1) ** j * he[j] * E for j in range(J + 1)]


# ---------------------------------------------------------------- moment series
KMOM = 40


def shift_combine(Sc, Sb, d, N):
    """Taylor coefficients (length N) valid at every point c + d of a ball, from the coefficients Sc (length K > N)
    at the midpoint c and Sb (length K + 1) over the ball: f_k(c + d) = sum_{m=k}^{K-1} C(m, k) f_m(c) d^{m-k}
    + C(K, k) f_K(xi) d^{K-k}."""
    K = len(Sc)
    if not (N < K and len(Sb) == K + 1):
        raise RuntimeError("shift_combine: needs len(Sc) = K > N and len(Sb) = K + 1")
    out = []
    for k in range(N):
        acc = 0 * Sc[0]
        dp = arb(1)
        for m in range(k, K):
            acc += math.comb(m, k) * Sc[m] * dp
            dp = dp * d
        acc += math.comb(K, k) * Sb[K] * dp
        out.append(acc)
    return out


MSHIFT = 3                         # extra orders in the midpoint expansions


def is_point(al):
    return al.rad() == 0


def mom_coeffs(al, N):
    """for k = 0..KMOM, the alpha-series (length N) of c_k = (-1)^k (m_{2k}(alpha) - (2k-1)!!) / (2k)!,
    the coefficient of u^{2k} in D; al is a point or a ball (for a ball, expanded at its midpoint, which avoids the
    overestimation of evaluating the Gamma function on a ball)."""
    if is_point(al):
        return mom_coeffs_raw(al, N)
    assert N + MSHIFT + 1 <= ctx.cap
    c = arb(al.mid())
    d = arb(0, al.rad())
    Sc, Sb = mom_coeffs_raw(c, N + MSHIFT), mom_coeffs_raw(al, N + MSHIFT + 1)
    return [shift_combine(x, y, d, N) for x, y in zip(Sc, Sb)]


def mom_coeffs_raw(al, N):
    a = arb_series([al, 1], N)
    lga = a.lgamma()
    lm2 = (2 - a).lgamma() - lga
    out = []
    dfact = arb(1)
    for k in range(KMOM + 1):
        if k >= 1:
            dfact *= 2 * k - 1
        m = ((a + 2 * k * (1 - a)).lgamma() - lga - k * lm2).exp()
        c = coeffs(m, N)
        c[0] = c[0] - dfact
        f = arb(math.factorial(2 * k))
        out.append([(-1) ** k * x / f for x in c])
    return out


def mom_tail(u_hi, j, i):
    """bound on sum_{k > KMOM} |i-th alpha-coefficient of c_k| (2k)!/(2k-j)! u^{2k-j} for alpha in [1/2, ALPHA_M].
    Uses m_{2k}/(2k)! <= r^k/k!, r = sqrt(pi)/(4 Gamma(2 - ALPHA_M)) (Gamma(alpha + 2k(1 - alpha)) <= Gamma(k + 1/2),
    Gamma(alpha) <= Gamma(1/2), Gamma(2 - alpha) >= Gamma(2 - ALPHA_M)), |d log m_{2k}/d alpha| <= B1(k),
    |d^2 log m_{2k}/d alpha^2| <= 14 k (trigamma bounds), and a geometric majorant."""
    if AMOM is None:
        r = arb.pi().sqrt() / (4 * (2 - ALPHA_M).gamma())
        c = arb("0.0365")
    else:
        # for alpha in [1/2, AMOM]: Gamma(2 - alpha) >= 0.8856 (the minimum of Gamma on (0, inf) is 0.88560...),
        # |digamma(2 - alpha)| <= c, and the bound 14 k for the second derivative holds because
        # x_k = alpha + 2k(1 - alpha) >= 2k(1 - AMOM): (2k-1)^2 trigamma(x_k) <= 4k^2 (1/x_k + 1/x_k^2)
        # <= 2k/(1 - AMOM) + 1/(1 - AMOM)^2, (k-1) trigamma(alpha) <= 4.94(k-1), k trigamma(2 - alpha)
        # <= k trigamma(2 - AMOM); the sum is at most 14k for every k > KMOM if it is so at k = KMOM + 1 and its
        # slope in k is <= 14 (checked below; for AMOM <= 13/20: 5.72k + 8.2 + 4.94(k - 1) + 1.08k)
        r = arb.pi().sqrt() / (4 * arb("0.8856"))
        c = umax(abs((2 - AMOM).digamma()), arb("0.0365"))
        tri = lambda x: 2 * coeffs(arb_series([x, 1], 3).lgamma(), 3)[2]
        slope = 2 / (1 - AMOM) + arb("4.94") + tri(2 - AMOM)
        k1 = KMOM + 1
        assert AMOM < arb(3) / 4 and tri(HALF) < arb("4.94") and slope <= 14
        assert slope * k1 + 1 / (1 - AMOM) ** 2 - arb("4.94") <= 14 * k1
    assert r < arb("0.501")
    u = arb(u_hi)
    total = arb(0)
    for k in range(KMOM + 1, KMOM + 60):
        B1 = (2 * k - 1) * arb(k + 0.5).log() + arb("1.9636") * (k - 1) + c * k
        B = [arb(2), B1, (B1 * B1 + 14 * k) / 2][i]
        term = B * r ** k / arb(math.factorial(k)) * arb(2 * k) ** j * u ** (2 * k - j)
        total += term
    # the remaining terms decrease faster than geometrically with ratio < 1/2: for k >= k0 = KMOM + 59 the ratio of
    # consecutive terms is (B(k+1)/B(k)) (r u^2/(k+1)) ((k+1)/k)^j, and B(k+1)/B(k) <= ((k+1)/k)^4, because
    # B1(k)/k^2 and 14k/k^4 decrease for k >= 3 (so B(k)/k^4 decreases for each of the three choices of B).
    # The argument holds for every j (the third clause is checked with the j at hand, and (2k)^j >= (2k)!/(2k-j)! for
    # j <= 2k); the programs use j <= 5 (dball.point_data).
    k0 = KMOM + 59
    assert u <= 2 and j <= 5 and r * u * u / (k0 + 1) * (1 + arb(1) / k0) ** (j + 4) < arb(1) / 2
    return (2 * total).upper()


def mom_D(u, al, N, J):
    """alpha-series (length N) of D_j(u), j = 0..J, at the ball u, alpha in the ball (or point) al."""
    cs = mom_coeffs(al, N)
    uh = arb(abs(u).upper())
    out = []
    for j in range(J + 1):
        ser = [arb(0)] * N
        for k in range(2, KMOM + 1):
            if 2 * k < j:
                continue
            fac = arb(math.factorial(2 * k) // math.factorial(2 * k - j)) * u ** (2 * k - j)
            for i in range(N):
                ser[i] += cs[k][i] * fac
        for i in range(N):
            ser[i] += arb(0, mom_tail(uh, j, i))
        out.append(ser)
    return out


# ---------------------------------------------------------------- contour
def series_data(al, N, cplx):
    """alpha-series (length N) of p = 1/(1 - alpha), log A, log B (as in ng.py); for a ball al, expanded at the
    midpoint (see mom_coeffs)."""
    if is_point(al):
        return series_data_raw(al, N, cplx)
    assert N + MSHIFT + 1 <= ctx.cap
    S = acb_series if cplx else arb_series
    c = arb(al.mid())
    d = arb(0, al.rad())
    Sc = [coeffs(x, N + MSHIFT) for x in series_data_raw(c, N + MSHIFT, cplx)]
    Sb = [coeffs(x, N + MSHIFT + 1) for x in series_data_raw(al, N + MSHIFT + 1, cplx)]
    return tuple(S(shift_combine(x, y, d, N), N) for x, y in zip(Sc, Sb))


def series_data_raw(al, N, cplx):
    S = acb_series if cplx else arb_series
    c = acb(al) if cplx else al
    a = S([c, 1], N)
    beta = 1 - a
    p = beta.inv()
    lm2 = ((2 - a).gamma() * a.rgamma()).log()
    logA = (p - 1) * lm2 / 2 + a.rgamma().log() - beta.log()
    logB = p * lm2 / 2
    return p, logA, logB


def exp_coef(lams, k):
    if k == 0:
        return arb(1)
    s = arb_series([0] + list(lams[1:k + 1]), k + 1).exp()
    return coeffs(s, k + 1)[k]


def integrand(v, data, k, j):
    p, logA, logB = data
    fac = (I * EIW) ** j

    def f(t, analytic):
        lx = t.log(analytic=analytic) + I * OM
        if not lx.is_finite():
            return lx
        lin = I * v * EIW * t + I * OM
        G = logA + (p - 2) * lx - (logB + p * lx).exp() + lin
        c = coeffs(G.exp(), k + 1)
        return c[k] * fac * t ** j
    return f


def tail_bound(al, k, j, lam):
    """bound on int_0^t0 + int_T^inf of |k-th alpha-coefficient of F| t^j (as in ng.py, with the extra t^j:
    t^j <= 1 on [0, t0], and the exponent m increased by j on [T, inf))."""
    N = k + 1
    p, logA, logB = (coeffs(s, N) for s in series_data(al, N, False))
    pM = p[0].upper()
    assert pM * OM < arb.pi() / 2
    Amax = logA[0].exp().upper()
    Bmax = logB[0].exp().upper()
    Bmin = logB[0].exp().lower()
    ab = lambda x: abs(x).upper()
    d = [arb(0)] + [(ab(logB[i]) + ab(p[i]) * OM) / L0 + ab(p[i]) for i in range(1, N)]
    cj = [arb(0)]
    for jj in range(1, N):
        delta = Bmax * T0 * T0 * L0 ** jj * exp_coef(d, jj)
        cj.append((ab(logA[jj]) + ab(p[jj]) * OM + delta) / L0 + ab(p[jj]))
    Ck = exp_coef(cj, k)
    gam = sum(arb(math.factorial(k)) / math.factorial(i) * L0 ** i for i in range(k + 1)) * (-L0).exp()
    head = Amax * Ck * gam
    e = [arb(0)] + [ab(logB[i]) + ab(p[i]) for i in range(1, N)]
    Gj = [arb(0)] + [ab(logA[jj]) + ab(p[jj]) + Bmax * exp_coef(e, jj) for jj in range(1, N)]
    Hk = exp_coef(Gj, k)
    m = pM - 2 + k * (pM + 1) + j
    c = Bmin * (pM * OM).cos()
    tailint = (c * T * T).gamma_upper((m + 1) / 2) / 2 * c ** (-(m + 1) / 2)
    tail = Amax * Hk * (-lam * T).exp() * tailint
    return (head + tail).upper()


def pcoef(v, al, k, j):
    """k-th alpha-Taylor coefficient of psi^(j)(v; alpha) (i.e. d^k/dalpha^k / k!), for v in the ball v and alpha
    in the ball al."""
    d = series_data(al, k + 1, True)
    J = acb.integral(integrand(acb(v), d, k, j), T0, T, rel_tol=1e-10, abs_tol=1e-12)
    lam = (v.lower() * SINW) if v.lower() > 0 else arb(0)
    return J.real + arb(0, tail_bound(al, k, j, lam))


def contour_D(u, al, N, J, jmin=0):
    """alpha-series (length N) of D_j(u), j = jmin..J (list indexed by j, None below jmin)."""
    Es = Ederivs(u, J)
    out = [None] * (J + 1)
    for j in range(jmin, J + 1):
        ser = [pcoef(u, al, i, j) for i in range(N)]
        ser[0] = ser[0] - Es[j]
        out[j] = ser
    return out


# ---------------------------------------------------------------- far bound for d/dalpha psi^(j), v >= V
def far_Lambda(V, j, amax=None):
    """Upper bound, valid for v >= V (V sin(omega) >= 3) and alpha in [1/2, amax], of |d/dalpha psi^(j)(v; alpha)|:
    Lambda_{1,j}(v) = (U0 + U1 log lam)/lam^{1+j} + (W0 + W1 log lam)/lam^{3+j}, lam = v sin(omega), as in the
    paper's Lemma "far" with the extra factor t^j. Returns the constants and Lambda at V (decreasing beyond)."""
    amax = ALPHA_M if amax is None else amax
    al = ball(HALF, amax)
    p, logA, logB = (coeffs(s, 2) for s in series_data(al, 2, False))
    pM = p[0].upper()
    Amax, Bmax = logA[0].exp().upper(), logB[0].exp().upper()
    a1, p1, b1 = abs(logA[1]).upper(), abs(p[1]).upper(), abs(logB[1]).upper()
    # exponents a = p - 2 + j in [j, pM - 2 + j] and a = 2p - 2 + j in [2 + j, 2 pM - 2 + j];
    # int t^a e^{-lam t} = Gamma(a+1) lam^{-a-1} <= Gamma(a_max + 1) lam^{-a_min - 1} (lam >= 1, a_max + 1 >= 2 for
    # j >= 1, and <= 1 for j = 0); J(a) <= 1 + Gamma(a + 2)
    if j == 0:
        assert pM <= 3                    # Gamma(a + 1) <= 1 for a + 1 = p - 1 in [1, 2]
        g0, j0 = arb(1), 1 + arb(pM).gamma()
    else:
        g0, j0 = arb(pM - 1 + j).gamma(), 1 + arb(pM + j).gamma()
    g2, j2 = (2 * pM - 1 + j).gamma(), 1 + (2 * pM + j).gamma()
    U0 = Amax * ((a1 + p1 * OM) * g0 + p1 * j0)
    U1 = Amax * p1 * g0
    W0 = Amax * Bmax * ((b1 + p1 * OM) * g2 + p1 * j2)
    W1 = Amax * Bmax * p1 * g2
    lamV = arb(V) * SINW
    assert lamV >= 3 and U0 >= U1 and W0 >= W1
    LV = (U0 + U1 * lamV.log()) / lamV ** (1 + j) + (W0 + W1 * lamV.log()) / lamV ** (3 + j)
    return (U0, U1, W0, W1), LV


# ---------------------------------------------------------------- theta = 1 - m4/3
def theta_range(amax=None, n=64):
    """bounds for theta'(alpha) on [1/2, amax]; theta(1/2) = 0, so theta/eta lies in the returned interval."""
    amax = ALPHA_M if amax is None else amax
    lo, hi = None, None
    for i in range(n):
        a, b = HALF + (amax - HALF) * i / n, HALF + (amax - HALF) * (i + 1) / n
        x = arb_series([ball(a, b), 1], 2)
        lr = (4 - 3 * x).lgamma() + x.lgamma() - 2 * (2 - x).lgamma()
        d1 = coeffs(1 - lr.exp() / 3, 2)[1]
        lo = lmin(d1) if lo is None else lmin(lo, d1)
        hi = umax(d1) if hi is None else umax(hi, d1)
    return arb(lo), arb(hi)


# ---------------------------------------------------------------- near zero: r = log(psi/E) on a complex disc
def near_zero_Cr(rho, amax=None):
    """C_r with |log(psi(u)/E(u))| <= eta C_r for complex |u| <= rho and alpha in [1/2, amax]: from
    |psi - E| <= eta M, M = sum_k sup|m_{2k}'| rho^{2k}/(2k)!, and |E| >= exp(-rho^2/2) on the disc."""
    amax = ALPHA_M if amax is None else amax
    rho = arb(rho)
    nb = max(1, int(math.ceil(float(((amax - HALF) * 256).upper()))))
    M = arb(0)
    for b in range(nb):           # sub-boxes of width <= 1/256 (a wide alpha-ball overestimates the moments)
        cs = mom_coeffs(ball(HALF + (amax - HALF) * b / nb, HALF + (amax - HALF) * (b + 1) / nb), 2)
        Mb = arb(0)
        for k in range(2, KMOM + 1):
            Mb += abs(cs[k][1]) * rho ** (2 * k)
        M = umax(M, Mb)
    M += mom_tail(rho, 0, 1)
    M = arb(M.upper())
    eps0 = (amax - HALF) * M * (rho * rho / 2).exp()
    assert eps0 < arb(1) / 2
    Cr = M * (rho * rho / 2).exp() / (1 - eps0)
    return arb(Cr.upper()), M


# ---------------------------------------------------------------- exact transport of balls between processes
def enc(x):
    """an arb as a tuple of integers (exact: midpoint and radius as mantissa/exponent pairs)"""
    m, e = x.mid().man_exp()
    r, f = x.rad().man_exp()
    return (int(m), int(e), int(r), int(f))


def dec(t):
    m, e, r, f = t
    return arb(m) * arb(2) ** e + arb(0, arb(r) * arb(2) ** f)
