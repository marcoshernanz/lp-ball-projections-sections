"""Ball-arithmetic engine for sections near p = 2 (python-flint): the analogue of engine.py.

For p = 1/alpha in [2, P_M], P_M = 5/2, let Zt = eps Y^alpha / sqrt(mt2) (Y ~ Gamma(alpha), mt2 = E Y^(2 alpha)
= Gamma(3 alpha)/Gamma(alpha)), which has variance 1 and density proportional to exp(-|c z|^p), c = sqrt(mt2).
psit(v) = E cos(v Zt), E(v) = exp(-v^2/2), D = psit - E, D_j = d^j D / dv^j. The parameter is
eta = 1/2 - alpha in [0, ETA_M], ETA_M = 1/10, and all Taylor coefficients below are in eta: the k-th coefficient
encloses (d/deta)^k / k! at every point of the eta-ball.

Two sources for D and its derivatives:
  * the moment series D(v) = sum_{k>=2} (-1)^k (mt_{2k} - (2k-1)!!) v^{2k} / (2k)!,
    mt_{2k} = E Zt^{2k} = Gamma((2k+1) alpha) / (Gamma(alpha) mt2^k)   (for small v);
  * a rotated contour after one integration by parts: |Zt| has density f(x) = A exp(-B x^p) on (0, inf),
    A = c / Gamma(1 + alpha), B = c^p, and for v > 0
        psit^(j)(v) = Re[(i^{j+1}/v) int_0^inf e^{ivx} h_j(x) dx],
        h_j(x) = (j x^{j-1} - p B x^{j+p-1}) A exp(-B x^p)
    (the boundary term i (ix)^j f(x)/v at x = 0 is purely imaginary). The ray is rotated to x = t e^{i omega},
    omega = pi/6, which is allowed since p omega <= 5 pi/12 < pi/2; on the ray |e^{ivx}| = e^{-v t/2}.
"""
import math

from flint import arb, acb, arb_series, acb_series, ctx

from engine import Ederivs, ball, hull, coeffs, shift_combine, enc, dec, umax, lmin, lmax  # noqa: F401

ctx.prec = 64
HALF = arb(1) / 2
ETA_M = arb(1) / 10                # p <= 5/2
ALPHA_LO = HALF - ETA_M            # 2/5
P_M = 1 / ALPHA_LO                 # 5/2
OM = arb.pi() / 6
SINW, COSW = OM.sin(), OM.cos()
EIW = acb(COSW, SINW)
I = acb(0, 1)
T0 = arb("1e-10")
L0 = -T0.log()
T = arb(14)
MSHIFT = 3


def is_point(x):
    return x.rad() == 0


# ---------------------------------------------------------------- moment series
KMOM = 40


def mom_coeffs(eta, N):
    """for k = 0..KMOM, the eta-series (length N) of c_k = (-1)^k (mt_{2k} - (2k-1)!!) / (2k)!; eta a point or a ball
    (for a ball, expanded at its midpoint)."""
    if is_point(eta):
        return mom_coeffs_raw(eta, N)
    assert N + MSHIFT + 1 <= ctx.cap       # the cap is set in engine.py; see coeffs there
    c = arb(eta.mid())
    d = arb(0, eta.rad())
    Sc, Sb = mom_coeffs_raw(c, N + MSHIFT), mom_coeffs_raw(eta, N + MSHIFT + 1)
    return [shift_combine(x, y, d, N) for x, y in zip(Sc, Sb)]


def mom_coeffs_raw(eta, N):
    a = HALF - arb_series([eta, 1], N)
    lga = a.lgamma()
    lm2 = (3 * a).lgamma() - lga
    out = []
    dfact = arb(1)
    for k in range(KMOM + 1):
        if k >= 1:
            dfact *= 2 * k - 1
        m = (((2 * k + 1) * a).lgamma() - lga - k * lm2).exp()
        c = coeffs(m, N)
        c[0] = c[0] - dfact
        f = arb(math.factorial(2 * k))
        out.append([(-1) ** k * x / f for x in c])
    return out


R_CAUCHY = arb(1) / 10


def _gamma_sup_inf(r=R_CAUCHY, n=40):
    """R1 >= sup |Gamma(z)| and R2 <= inf |Gamma(3 z)| over the rectangle Re z in [ALPHA_LO - r, 1/2 + r],
    |Im z| <= r (which contains the discs of radius r about [ALPHA_LO, 1/2])."""
    x0, x1 = ALPHA_LO - r, HALF + r
    R1, R2 = arb(0), None
    for i in range(n):
        for k in range(n):
            xr = ball(x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n)
            yr = ball(-r + 2 * r * k / n, -r + 2 * r * (k + 1) / n)
            z = acb(xr, yr)
            g1 = abs(z.gamma())
            g3 = abs((3 * z).gamma())
            R1 = umax(R1, g1)
            R2 = lmin(g3) if R2 is None else lmin(R2, g3)
    assert R2 > 0
    return R1, R2


_GS = {}


def mom_tail(u_hi, j, i, K1=KMOM + 40):
    """bound on sum_{k > KMOM} |i-th eta-coefficient of c_k| (2k)!/(2k-j)! u^{2k-j} for eta in [0, ETA_M], u <= u_hi.
    Cauchy's estimate on the disc of radius r = R_CAUCHY about alpha: |i-th coefficient of mt_{2k}| <= M_k / r^i with
    M_k = Gamma(0.61 (2k+1)) R1^{k-1} / R2^k, since mt_{2k} = Gamma((2k+1) z) Gamma(z)^{k-1} / Gamma(3z)^k,
    |Gamma(x + iy)| <= Gamma(x), and Gamma is increasing on [2, inf) (0.3 <= Re z < 0.61); for i = 0 add
    (2k-1)!!. The terms k = KMOM+1..K1 are summed; beyond K1 the ratios of consecutive terms of the two parts are at
    most rM(k) = (1.22k + 1.83)^1.22 (R1/R2) u^2 / ((2k+2-j)(2k+1-j)) (log-convexity of Gamma:
    log Gamma(x + 1.22) - log Gamma(x) <= 1.22 log(x + 1.22)) and rD(k) = (2k+1) u^2 / ((2k+2-j)(2k+1-j)), both
    decreasing in k, so the rest is at most (last terms) rho/(1 - rho), rho = max(rM(K1), rD(K1))."""
    if "R" not in _GS:
        _GS["R"] = _gamma_sup_inf()
    R1, R2 = _GS["R"]
    r = R_CAUCHY
    assert HALF + r < arb("0.61") and j <= 4 < 2 * (KMOM + 1)
    u = arb(u_hi)
    total = arb(0)
    for k in range(KMOM + 1, K1 + 1):
        assert arb("0.3") * (2 * k + 1) >= 2
        Mk = (arb("0.61") * (2 * k + 1)).gamma() * R1 ** (k - 1) / R2 ** k
        df = arb(math.factorial(2 * k)) / (arb(2) ** k * math.factorial(k))     # (2k-1)!!
        fac = u ** (2 * k - j) / arb(math.factorial(2 * k - j))
        tM = Mk / r ** i * fac
        tD = (df if i == 0 else arb(0)) * fac
        total += tM + tD
    k = K1
    den = arb((2 * k + 2 - j) * (2 * k + 1 - j))
    rM = (arb("1.22") * (arb("1.22") * k + arb("1.83")).log()).exp() * (R1 / R2) * u * u / den
    rD = (2 * k + 1) * u * u / den
    rho = umax(rM, rD)
    assert rho < arb(1) / 2
    total += (tM + tD) * rho / (1 - rho)
    return arb(total.upper())


def mom_D(u, eta, N, J):
    """eta-series (length N) of D_j(u), j = 0..J, at the ball u, eta in the ball (or point) eta."""
    cs = mom_coeffs(eta, N)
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
def series_data(eta, N, cplx):
    """eta-series (length N) of p = 1/alpha, log A, log B, log p; for a ball, expanded at the midpoint."""
    if is_point(eta):
        return series_data_raw(eta, N, cplx)
    assert N + MSHIFT + 1 <= ctx.cap
    S = acb_series if cplx else arb_series
    c = arb(eta.mid())
    d = arb(0, eta.rad())
    Sc = [coeffs(x, N + MSHIFT) for x in series_data_raw(c, N + MSHIFT, cplx)]
    Sb = [coeffs(x, N + MSHIFT + 1) for x in series_data_raw(eta, N + MSHIFT + 1, cplx)]
    return tuple(S(shift_combine(x, y, d, N), N) for x, y in zip(Sc, Sb))


def series_data_raw(eta, N, cplx):
    S = acb_series if cplx else arb_series
    e = acb(eta) if cplx else eta
    a = HALF - S([e, 1], N)
    p = a.inv()
    lm2 = ((3 * a).gamma() * a.rgamma()).log()
    logc = lm2 / 2
    logA = logc + (1 + a).rgamma().log()
    logB = p * logc
    logp = -a.log()
    return p, logA, logB, logp


def exp_coef(lams, k):
    if k == 0:
        return arb(1)
    s = arb_series([0] + list(lams[1:k + 1]), k + 1).exp()
    return coeffs(s, k + 1)[k]


def pieces(data, j):
    """the pieces of h_j as (sign, L, gamma, gamma varies with eta): h_j = sum sign e^L x^gamma e^{-B x^p}."""
    p, logA, logB, logp = data
    out = []
    if j >= 1:
        out.append((1, logA + arb(j).log(), j - 1, False))
    out.append((-1, logA + logp + logB, p + (j - 1), True))
    return out


def integrand(v, data, k, j):
    p, logA, logB, logp = data
    ps = pieces(data, j)

    def f(t, analytic):
        lx = t.log(analytic=analytic) + I * OM
        if not lx.is_finite():
            return lx
        lin = I * v * EIW * t + I * OM
        tot = 0
        for sg, L, g, _ in ps:
            G = L + g * lx - (logB + p * lx).exp() + lin
            c = coeffs(G.exp(), k + 1)
            tot = tot + sg * c[k]
        return tot
    return f


def tail_bound(eta, k, j, lam):
    """bound on int_0^t0 + int_T^inf of |k-th eta-coefficient of the integrand| (summed over the pieces of h_j):
    for a piece e^L x^gamma e^{-B x^p} with gamma >= 0, as in the paper's tail lemma with log A -> L and the
    exponent p - 2 -> gamma: head e^{L_M} [c]_k Gamma(k + 1, l0), tail e^{L_M} [G]_k e^{-lam T}
    Gamma((m+1)/pl, b T^pl) / (pl b^{(m+1)/pl}), m = gamma_M + k (p_M + 1), b = B_m cos(p_M omega), pl = max(2, p_m)
    (the paper's lemma has pl = 2)."""
    N = k + 1
    data = series_data(eta, N, False)
    p, logA, logB, logp = (coeffs(s, N) for s in data)
    pM = p[0].upper()
    # the head bound uses x^p <= x^2 for x <= t0 < 1, i.e. p >= 2, true for every eta >= 0 (the enclosure of p over
    # an eta-ball may extend below 2; only eta >= 0 in the ball are used)
    assert pM * OM < arb.pi() / 2 and eta.lower() > -arb(2) ** -30   # ball() rounds radii to 30 bits
    Bmax = logB[0].exp().upper()
    Bmin = logB[0].exp().lower()
    ab = lambda x: abs(x).upper()
    total = arb(0)
    for sg, Ls, gs, varies in pieces(data, j):
        L = coeffs(Ls, N)
        g = coeffs(gs, N) if varies else [arb(gs)] + [arb(0)] * (N - 1)
        assert g[0].lower() >= 0
        LM = L[0].exp().upper()
        gM = g[0].upper()
        d = [arb(0)] + [(ab(logB[i]) + ab(p[i]) * OM) / L0 + ab(p[i]) for i in range(1, N)]
        cj = [arb(0)]
        for jj in range(1, N):
            delta = Bmax * T0 * T0 * L0 ** jj * exp_coef(d, jj)
            cj.append((ab(L[jj]) + ab(g[jj]) * OM + delta) / L0 + ab(g[jj]))
        Ck = exp_coef(cj, k)
        gam = sum(arb(math.factorial(k)) / math.factorial(i) * L0 ** i for i in range(k + 1)) * (-L0).exp()
        head = LM * Ck * gam
        e = [arb(0)] + [ab(logB[i]) + ab(p[i]) for i in range(1, N)]
        Gj = [arb(0)] + [ab(L[jj]) + ab(g[jj]) + Bmax * exp_coef(e, jj) for jj in range(1, N)]
        Hk = exp_coef(Gj, k)
        m = gM + k * (pM + 1)
        c = Bmin * (pM * OM).cos()
        # int_T^inf t^m e^{-c t^pl} dt = c^{-(m+1)/pl} Gamma((m+1)/pl, c T^pl)/pl, pl <= p (t^p >= t^pl for t >= 1)
        pl = lmax(2, p[0])
        tailint = (c * T ** pl).gamma_upper((m + 1) / pl) / pl * c ** (-(m + 1) / pl)
        tail = LM * Hk * (-lam * T).exp() * tailint
        total += head + tail
    return arb(total.upper())


def pcoef(v, eta, k, j):
    """k-th eta-Taylor coefficient of psit^(j)(v), for v in the ball v (v > 0) and eta in the ball eta."""
    assert v.lower() > 0
    d = series_data(eta, k + 1, True)
    J = acb.integral(integrand(acb(v), d, k, j), T0, T, rel_tol=1e-10, abs_tol=1e-12)
    lam = v.lower() * SINW
    val = (I ** (j + 1) * J / acb(v)).real
    return val + arb(0, tail_bound(eta, k, j, lam) / arb(v.lower()))


def contour_D(u, eta, N, J, jmin=0):
    Es = Ederivs(u, J)
    out = [None] * (J + 1)
    for j in range(jmin, J + 1):
        ser = [pcoef(u, eta, i, j) for i in range(N)]
        ser[0] = ser[0] - Es[j]
        out[j] = ser
    return out


# ---------------------------------------------------------------- far bound for d/deta psit^(j), v >= V
def far_Lambda(V, j, emax=None):
    """Upper bound, valid for v >= V (lam = v sin(omega) >= 3) and eta in [0, emax], of |d/deta psit^(j)(v)|:
        Lt_{1,j}(v) = (1/v) [U0 / lam^j + (W0 + W1 log lam) / lam^{j+2} + (X0 + X1 log lam) / lam^{j+4}]
    (U0 = 0 for j = 0). From the contour after integration by parts, |d/deta of a piece| <= |piece| |g_1| with
    g_1 = L_1 + gamma_1 log-term - (B z^p)_1, |(B z^p)_1| <= B t^p (|(log B)_1| + |p_1| (|log t| + omega)), and
    int t^a e^{-lam t} = Gamma(a+1) lam^{-a-1}, int t^a |log t| e^{-lam t} <= lam^{-a-1} (J(a) + Gamma(a+1) log lam),
    J(a) <= 1 + Gamma(a + 2) (lam >= 1). Returns the constants and Lt at V (decreasing beyond)."""
    emax = ETA_M if emax is None else emax
    pm, pM = arb(2), 1 / (HALF - arb(emax.upper()))     # p = 1/(1/2 - eta) on [0, emax]
    A = B = a1 = b1 = p1 = lp1 = arb(0)
    nb = 64
    for ib in range(nb):                                # sub-boxes: a wide eta-ball overestimates
        e = ball(emax * ib / nb, emax * (ib + 1) / nb)
        p, logA, logB, logp = (coeffs(s, 2) for s in series_data(e, 2, False))
        A, B = umax(A, logA[0].exp()), umax(B, logB[0].exp())
        a1, b1 = umax(a1, abs(logA[1])), umax(b1, abs(logB[1]))
        p1, lp1 = umax(p1, abs(p[1])), umax(lp1, abs(logp[1]))
    G = lambda a_lo, a_hi: umax(arb(a_lo + 1).gamma(), arb(a_hi + 1).gamma(), 1)   # >= Gamma(a+1) on range
    Jb = lambda a_lo, a_hi: 1 + umax(arb(a_lo + 2).gamma(), arb(a_hi + 2).gamma())   # Gamma convex: max at ends
    U0 = W0 = W1 = X0 = X1 = arb(0)
    if j >= 1:
        # piece 1: j A t^{j-1}; |g_1| <= a1 + B t^p (b1 + p1 (|log t| + omega))
        c = j * A
        U0 += c * a1 * arb(j).gamma()                           # a = j - 1, lam^{-j}
        aL, aH = j - 1 + pm, j - 1 + pM                          # a = j - 1 + p, lam^{-a-1} <= lam^{-j-2}
        W0 += c * B * ((b1 + p1 * OM) * G(aL, aH) + p1 * Jb(aL, aH))
        W1 += c * B * p1 * G(aL, aH)
    # piece 2: p B A t^{j-1+p}; |g_1| <= (a1 + lp1 + b1) + p1 (|log t| + omega) + B t^p (b1 + p1 (|log t| + omega))
    c = pM * B * A
    aL, aH = j - 1 + pm, j - 1 + pM                              # lam^{-a-1} <= lam^{-j-2}
    W0 += c * ((a1 + lp1 + b1 + p1 * OM) * G(aL, aH) + p1 * Jb(aL, aH))
    W1 += c * p1 * G(aL, aH)
    aL, aH = j - 1 + 2 * pm, j - 1 + 2 * pM                      # lam^{-a-1} <= lam^{-j-4}
    X0 += c * B * ((b1 + p1 * OM) * G(aL, aH) + p1 * Jb(aL, aH))
    X1 += c * B * p1 * G(aL, aH)
    lamV = arb(V) * SINW
    assert lamV >= 3 and W0 >= W1 and X0 >= X1
    LV = (U0 / lamV ** j + (W0 + W1 * lamV.log()) / lamV ** (j + 2) + (X0 + X1 * lamV.log()) / lamV ** (j + 4)) / V
    return (U0, W0, W1, X0, X1), LV


# ---------------------------------------------------------------- theta = 1 - mt4/3
def theta_range(emax=None, n=64):
    """bounds for d theta/d eta on [0, emax], theta(eta) = 1 - mt4/3; theta(0) = 0, so theta/eta lies in the
    returned interval."""
    emax = ETA_M if emax is None else emax
    lo, hi = None, None
    for i in range(n):
        e = ball(emax * i / n, emax * (i + 1) / n)
        a = HALF - arb_series([e, 1], 2)
        lr = (5 * a).lgamma() + a.lgamma() - 2 * (3 * a).lgamma()
        d1 = coeffs(1 - lr.exp() / 3, 2)[1]
        lo = lmin(d1) if lo is None else lmin(lo, d1)
        hi = umax(d1) if hi is None else umax(hi, d1)
    return lo, hi


# ---------------------------------------------------------------- near zero
def near_zero_Cr(rho, emax=None):
    """C_r with |log(psit(u)/E(u))| <= eta C_r for complex |u| <= rho and eta in [0, emax]: from
    |psit - E| <= eta M, M = sum_k sup|d mt_{2k}/d eta| rho^{2k}/(2k)!, and |E| >= exp(-rho^2/2) on the disc."""
    emax = ETA_M if emax is None else emax
    rho = arb(rho)
    nb = max(1, int(math.ceil(float((emax * 256).upper()))))
    M = arb(0)
    for b in range(nb):
        cs = mom_coeffs(ball(emax * b / nb, emax * (b + 1) / nb), 2)
        Mb = arb(0)
        for k in range(2, KMOM + 1):
            Mb += abs(cs[k][1]) * rho ** (2 * k)
        M = umax(M, Mb)
    M += mom_tail(rho, 0, 1)
    M = arb(M.upper())
    eps0 = emax * M * (rho * rho / 2).exp()
    assert eps0 < arb(1) / 2
    Cr = M * (rho * rho / 2).exp() / (1 - eps0)
    return arb(Cr.upper()), M


if __name__ == "__main__":
    # consistency checks: moment series vs contour, and against a direct quadrature at a point
    import mpmath
    for e in [arb(0), arb(1) / 20, arb(1) / 10]:
        for v in [arb("1.5"), arb(2)]:
            m = mom_D(v, e, 2, 2)
            c = contour_D(v, e, 2, 2)
            for j in range(3):
                print(f"eta={float(e.mid()):.3f} v={float(v.mid())} j={j}: mom {m[j][0].str(10)} {m[j][1].str(8)}  "
                      f"contour {c[j][0].str(10)} {c[j][1].str(8)}")
    al = 0.45
    pp = 1 / al
    cc = math.sqrt(math.gamma(3 * al) / math.gamma(al))
    A = cc / math.gamma(1 + al)
    v = 3.0
    q = mpmath.quadosc(lambda x: math.cos(v * x) * A * mpmath.exp(-(cc * x) ** pp), [0, mpmath.inf], omega=v)
    print("direct psit(3) at eta = 0.05:", q, " contour:", (contour_D(arb(3), arb(1) / 20, 1, 0)[0][0]
                                                             + Ederivs(arb(3), 0)[0]).str(12))
    for j in range(4):
        print(f"far j={j}:", [x.str(4) for x in far_Lambda(400, j)[0]], far_Lambda(400, j)[1].str(4))
    print("theta/eta in", [x.str(6) for x in theta_range()])
    print("near zero C_r, M:", [x.str(6) for x in near_zero_Cr(arb("0.8"))])
