"""Rigorous checks (ball arithmetic, python-flint) for the end q -> 1.

(1) Region I at q = 1. For a_1 <= 1/sqrt2 and a_2 <= min(a_1, 0.64):
        max(m(a), H(a)) >= T(q1) - 1/sqrt2,   T(q) = 2^{1/2 - 1/q},
    where m(a) = (a_1 + a_2)/2 + max(a_1 - a_2, rho/sqrt2)/2 - 1/sqrt2 (Szarek's induction) and
    H(a) = a_1^2 h(1/a_1^2) + (1 - a_1^2) h(1/a_2^2) <= sum_j a_j^2 h(1/a_j^2) (Haagerup), with
    h(s) = F_1(s) - 1/sqrt2, F_1(s) = (2/sqrt(pi s)) Gamma((s+1)/2)/Gamma(s/2) increasing.
    By Barthe-Naor monotonicity from q = 1 this proves E|S_q(a)| >= c2(q) on that region for q in [1, q1].

(2) Constants of the extremiser-zone lemma for beta = 1 - 1/q in (0, 0.01].

Usage: q1_checks.py [q1]   (default q1 = 1.03)
"""
import math
import sys
from flint import arb, ctx
import provenance  # noqa: E402

ctx.prec = 128
SQ2 = arb(2).sqrt()
PI = arb.pi()


def up(x, k):
    """Upper bound for the ball x, rounded up to k decimals."""
    return f"{math.ceil(float(x.upper()) * 10**k * (1 + 1e-12)) / 10**k:.{k}f}"


def down(x, k):
    """Lower bound for the ball x, rounded down to k decimals."""
    return f"{math.floor(float(x.lower()) * 10**k * (1 - 1e-12)) / 10**k:.{k}f}"


def F1(s):
    return 2 / (PI * s).sqrt() * ((s + 1) / 2).lgamma().exp() / (s / 2).lgamma().exp()


def h(s):
    return F1(s) - 1 / SQ2


def lo(x):
    return x.lower()


def region1(q1):
    tau = (arb(1) / 2 - 1 / arb(q1)) * arb(2).log()
    tau = tau.exp() - 1 / SQ2
    A1 = (1 / SQ2).lower()            # a_1 <= 1/sqrt2
    stack = []
    n = 16
    for i in range(n):
        for j in range(n):
            alo, ahi = A1 * i / n, A1 * (i + 1) / n
            blo, bhi = arb(0.64) * j / n, arb(0.64) * (j + 1) / n
            stack.append((alo, ahi, blo, bhi))
    done = worst_ok = 0
    worst = None
    while stack:
        alo, ahi, blo, bhi = stack.pop()
        if blo > ahi:                  # a_2 <= a_1
            continue
        if bhi > ahi:
            bhi = ahi
        rho2 = 1 - ahi * ahi - bhi * bhi
        rho = rho2.sqrt() if rho2 > 0 else arb(0)
        m = (alo + blo) / 2 + max(lo(alo - bhi), lo(rho / SQ2)) / 2 - 1 / SQ2
        # Haagerup: a_1^2 h(1/a_1^2) >= alo^2 h(1/ahi^2) (h >= 0 on [2, inf)), rest >= (1 - ahi^2) h(1/bhi^2)
        H1 = alo * alo * h(1 / (ahi * ahi)) if alo > 0 else arb(0)
        H2 = (1 - ahi * ahi) * h(1 / (bhi * bhi)) if bhi > 0 else arb(0)     # h >= 0
        Hb = H1 + H2
        best = max(lo(m), lo(Hb))
        marg = best - tau
        if marg > 0:
            done += 1
            if worst is None or marg < worst:
                worst = marg
            continue
        if float(ahi - alo) < 1e-7 and float(bhi - blo) < 1e-7:
            print("FAIL", alo, ahi, blo, bhi, best, tau)
            return False
        am, bm = (alo + ahi) / 2, (blo + bhi) / 2
        stack += [(alo, am, blo, bm), (am, ahi, blo, bm), (alo, am, bm, bhi), (am, ahi, bm, bhi)]
    print(f"Region I at q=1 for q1={q1}: target T(q1)-1/sqrt2 = {float(tau.mid()):.6f}, cells={done}, "
          f"worst margin >= {down(worst, 5)}  OK")
    return True


def zone_constants():
    """Lemma Z, beta in (0, 0.01]: every quantity bounded at the worst end."""
    b = arb("0.01")
    eps = SQ2 * (2 ** b - 1)                       # eps = 2 tau(beta) at beta = 0.01 (increasing in beta)
    c = 2 * SQ2 * eps + eps * eps
    # M = max(d, rho/sqrt2) solves 6M^2 - 2 sqrt2 M + c > 0; in the region a_2 >= 0.64, M <= 0.3008
    disc = 8 - 24 * c
    r1 = (2 * SQ2 - disc.sqrt()) / 12
    r2 = (2 * SQ2 + disc.sqrt()) / 12
    Mreg = ((1 - arb("0.64") ** 2 * 2).sqrt() / SQ2)    # rho/sqrt2 <= this, d <= sqrt(1-0.64^2)-0.64
    dreg = (1 - arb("0.64") ** 2).sqrt() - arb("0.64")
    assert Mreg < r2 and dreg < r2, "region not below the large root"
    Mmax = r1                                       # M < r1
    # M (2 sqrt2 - 6 M) < 2 sqrt2 eps + eps^2  =>  M < (2 sqrt2 eps + eps^2)/(2 sqrt2 - 6 Mmax)
    ln2 = arb(2).log()
    kM = (2 * SQ2 + eps) / (2 * SQ2 - 6 * Mmax) * SQ2 * ln2 * 2 ** b   # M <= kM beta, beta <= 0.01
    d_over_b = kM
    rho_over_b = SQ2 * kM
    sig_lo = (2 - 5 * (kM * b) ** 2).sqrt()         # a_1 + a_2
    x = kM / sig_lo                                 # d/(a_1+a_2) <= x beta
    delta_bar = 2 * x / (1 - (x * b) ** 2)          # log(a1/a2)/beta
    a2_lo = (sig_lo - kM * b) / 2
    r_lo = (1 - (rho_over_b * b) ** 2).sqrt()
    # Lemma Z inequality at beta = 0.01 (the left side scales like 1/beta)
    c2_lo = 1 / (SQ2 * arb("0.99").gamma())         # c2 = 2^{beta-1/2}/Gamma(1-beta) >= 2^{-1/2}/Gamma(0.99)
    c2_hi = 2 ** (b - arb(1) / 2)                   # Gamma(1-beta) >= 1
    a2_hi = 1 / SQ2
    wz = rho_over_b * c2_hi / a2_lo
    xg = delta_bar + wz
    al = arb("0.99")
    beta_fac = (2 * al).gamma() / al.gamma() ** 2   # Gamma(2a)/Gamma(a)^2, checked below to be minimal at 0.99
    g_lo = beta_fac / (2 * (xg / 2).cosh()) ** 2
    Lam = 2                                         # L_1, L_2 <= Lam
    PL = (-(arb(Lam).exp())).exp()                  # P(L > Lam) <= e^{-e^Lam} (alpha <= 1, Gamma(alpha) >= 1)
    fmax = (-al).exp()                              # sup density of L <= alpha^alpha e^{-alpha}/Gamma(alpha) <= e^{-0.99}
    epsM = 2 * PL * fmax
    den = 2 * b * a2_hi * (b * (Lam + delta_bar)).exp()
    lhs = c2_lo * (g_lo - epsM) / den
    rhs = 1 / (1 + r_lo)
    # Gamma(2a)/Gamma(a)^2 is increasing on (0, inf): its log-derivative 2 psi(2a) - 2 psi(a) is positive
    # because psi is increasing. As a check, one ball evaluation over the whole interval [0.99, 1]:
    A = arb.union(arb("0.99"), arb(1))
    ok_mono = bool(2 * (2 * A).digamma() - 2 * A.digamma() > 0)
    # every printed bound is rounded outward
    print(f"zone (beta<=0.01, a_2>=0.64, m<tau): kappa0 = d/beta <= {up(d_over_b, 4)}, rho <= {up(rho_over_b, 4)} beta,"
          f" log(a1/a2) <= {up(delta_bar, 4)} beta, a_2 >= {down(a2_lo, 4)}")
    print(f"Lemma Z at beta = 0.01: lhs >= {down(lhs, 4)}, rhs <= {up(rhs, 4)};"
          f" g >= {down(g_lo, 5)}, eps_L <= {up(epsM * 10**4, 2)}e-04, w_z <= {up(wz, 4)};"
          f" Gamma(2a)/Gamma(a)^2 increasing on [0.99,1]: {ok_mono}")
    return bool(lhs > rhs) and ok_mono


if __name__ == "__main__":
    print(provenance.header(), flush=True)
    q1 = sys.argv[1] if len(sys.argv) > 1 else "1.03"
    ok1 = region1(arb(q1))
    ok2 = zone_constants()
    print("ALL OK" if ok1 and ok2 else "FAILED")
    if not (ok1 and ok2):
        sys.exit(1)
