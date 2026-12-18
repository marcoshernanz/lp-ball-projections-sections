"""The diagonal against (e1+e2) for q in [1.95, 2) (ball arithmetic, python-flint), in every dimension n >= 3.

Claim: for alpha = 1/q in (1/2, 20/39] and every n >= 3,
    Delta_n(alpha) := E|Z_1 + ... + Z_n|/sqrt(n) - E|Z_1 + Z_2|/sqrt(2) < 0,
where Z = X/sqrt(m2) is the normalized variable; equivalently N_q(d_n) < N_q(e_1 + e_2).

Proof checked here (eta = alpha - 1/2 <= eta0 = 1/78):
  * Delta_n(1/2) = 0 and, by the first-order formula at the Gaussian (proved in the paper),
        Delta_n'(1/2) = -sqrt(2/pi) mu_n,   mu_n = -log 2 - (n - 1) log(1 - 1/n) > 0.
  * E|Z_1+Z_2|/sqrt 2 = C(alpha) = 2^{1/2-alpha} / sqrt(Gamma(alpha) Gamma(2-alpha)); |C''| <= M_C on [1/2, alpha1]
    (Taylor series in alpha on the ball).
  * E_n(alpha) := E|sum Z_j|/sqrt n = (2/(pi sqrt n)) int_0^inf (1 - psi(u)^n) u^{-2} du. On [0, V1] (V1 = 50):
        |d^2/dalpha^2 (1 - psi^n)| <= n B^{n-1} K + n (n-1) B^{n-2} L^2,
    with B >= |psi|, K >= |psi_aa|, L >= |psi_a| uniformly in alpha:
      - [0, u1], u1 = 1/2: 0 <= psi <= E <= 1 (envelope lemma), and |psi_a| <= u^4 L0, |psi_aa| <= u^4 K0 from the moment series
        psi(u) = sum_k (-1)^k mu_{2k}(alpha) u^{2k}/(2k)!  (mu_{2k} = m_{2k}/m2^k; mu_0 = mu_2 = 1), terms k <= KS in
        ball arithmetic and the rest bounded by twice the first omitted term (ratio of consecutive bounds <= 1/2);
      - [u1, 181/128]: cells of width 1/32 (the last one shorter); 0 <= psi <= E there (envelope lemma, as
        181/128 < sqrt2), K from the alpha-pieces of ng.Kbound, L = |psi1| + eta0 K;
      - [181/128, V1]: the cells of ng.py (psi <= Q_+ <= E and psi >= -eta P there), B = max(E, eta0 P).
    On [V1, inf): |psi - E| <= eta Lambda1, |psi| <= b (ng.far), so the remainder of the first-order expansion there
    is at most eta (2/(pi sqrt n)) n [b^{n-1} I_far + E(V1)^{n-1} Lambda1(V1)/V1].
  * Hence Delta_n(alpha) <= eta [-sqrt(2/pi) mu_n + F_n] + eta^2 (M_E + M_C)/2, and it suffices that
        sqrt(2/pi) mu_n > F_n + eta0 (M_E + M_C)/2.
  * Every n: the check is done for n = 3..NMAX. For n >= NMAX the gain increases with n (mu_n does), and each
    term of the bounds decreases with n: on [0, u1] the Gaussian integrals are bounded over [0, inf), giving
    multiples of n^{1/2} (n-1)^{-3/2} and n^{1/2} (n-1) (n-2)^{-7/2}; on a cell with bound B the factors are
    n^{1/2} B^{n-1} and n^{1/2} (n-1) B^{n-2}, decreasing for n >= NMAX when log B < -(1/(2 NMAX) + 1/(NMAX - 1));
    F_n is a multiple of n^{1/2} b^{n-1} plus n^{1/2} E(V1)^{n-1}, decreasing since b, E(V1) < e^{-1/2}.

Usage: diag2.py [NMAX] [jobs]   (defaults 30, 4)
"""
import math
import sys
from multiprocessing import Pool

from flint import arb, arb_series

import ng
import provenance  # noqa: E402

A0, A1, ETA0 = ng.A0, ng.A1, ng.ETA0
V1 = 50
U1 = arb(1) / 2
KS = 14


def mu_series(al, k):
    """[mu_{2k}, mu_{2k}', mu_{2k}''/2] at (every point of) the ball al"""
    a = arb_series([al, 1], 3)
    lm = (2 * k - (2 * k - 1) * a).lgamma() + (k - 1) * a.lgamma() - k * (2 - a).lgamma()
    return ng.coeffs(lm.exp(), 3)


def series_bounds():
    """K0 >= sup |psi_aa(u)|/u^4 and L0 >= sup |psi_a(u)|/u^4 over u <= u1, alpha in [1/2, alpha1]"""
    al = ng.ball(A0, A1)
    K0, L0 = arb(0), arb(0)
    for k in range(2, KS + 1):
        c = mu_series(al, k)
        w = U1 ** (2 * k - 4) / arb(math.factorial(2 * k))
        L0 += abs(c[1]) * w
        K0 += 2 * abs(c[2]) * w
    # omitted terms k > KS: mu_{2k} <= Gamma(k+1/2) pi^{(k-1)/2} / 0.8856^k (Gamma(x_k) <= Gamma(k+1/2) with
    # x_k = 2k - (2k-1) alpha in [1.47, k+1/2], Gamma(alpha) <= sqrt(pi), Gamma(2-alpha) >= min Gamma > 0.8856),
    # |(log mu)'| <= l1 = 2k log(k+1) + 2k, |(log mu)''| <= l2 = 10k (digamma bounds, valid for k >= 5), so
    # |mu'| <= mu l1 and |mu''| <= mu (l2 + l1^2); the bounds on consecutive terms have ratio <= 1/2 for k >= 3
    # and u1 = 1/2, so the omitted part is at most twice the first omitted term.
    k = KS + 1
    mub = arb(k + 0.5).gamma() * arb.pi() ** (arb(k - 1) / 2) / arb("0.8856") ** k
    l1 = 2 * k * arb(k + 1).log() + 2 * k
    l2 = arb(10 * k)
    w = U1 ** (2 * k - 4) / arb(math.factorial(2 * k))
    L0 += 2 * mub * l1 * w
    K0 += 2 * mub * (l2 + l1 * l1) * w
    return K0.upper(), L0.upper()


def low_cell(args):
    """cell [va, vb] in [u1, 181/128]: (va, vb, sup E, K, |psi1|)"""
    va, vb = arb(args[0]), arb(args[1])
    v = ng.ball(va, vb)
    p1 = ng.dpsi(v, A0, 1)
    K = ng.Kbound(v)
    return (args[0], args[1], ng.up((-(va * va) / 2).exp()), ng.up(K), ng.up(abs(p1)))


def C_second():
    """sup |C''| over [1/2, alpha1], C = 2^{1/2-alpha} / sqrt(Gamma(alpha) Gamma(2 - alpha))"""
    a = arb_series([ng.ball(A0, A1), 1], 3)
    lC = (arb(1) / 2 - a) * arb(2).log() - (a.lgamma() + (2 - a).lgamma()) / 2
    c = ng.coeffs(lC.exp(), 3)
    return (2 * abs(c[2])).upper()


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    th1min, th1max = ng.theta_bounds()
    th0 = ETA0 * th1max
    K0, L0 = series_bounds()
    MC = C_second()
    # cells on [u1, sqrt2] and [sqrt2, V1]
    lows = []
    v, top = U1, arb(181) / 128                     # 181/128 < sqrt2, where the cells of ng.py start
    while v < top:
        lows.append((float(v), float(min(v + arb(1) / 32, top))))
        v = v + arb(1) / 32
    assert all(arb(a) == arb(float(a)) and arb(c) == arb(float(c)) for a, c in lows) and arb(lows[-1][1]) == top
    cuts = ng.grid(V1)
    exact = lambda x: tuple(int(y) for y in x.mid().man_exp())
    args = [(float(cuts[i]), float(cuts[i + 1]), exact(arb(th1max.upper())), exact(arb(th0.upper())))
            for i in range(len(cuts) - 1)]
    with Pool(jobs) as pool:
        low = pool.map(low_cell, lows)
        high = [r for lst in pool.map(ng.cell, args, chunksize=4) for r in lst]
    high.sort()
    assert all(r[2] for r in high), "envelope check failed on some cell"
    # contiguity: [0, u1] + low cells (up to 181/128) + high cells (from 181/128 to V1)
    assert arb(low[0][0]) == U1 and all(low[i][1] == low[i + 1][0] for i in range(len(low) - 1))
    assert high[0][0] == low[-1][1] and arb(high[-1][1]) >= V1
    assert all(high[i][1] == high[i + 1][0] for i in range(len(high) - 1))
    Ifar, b, Lam1V, _ = ng.far(V1, th1max)
    EV = (-arb(V1) ** 2 / 2).exp()
    # monotonicity in n beyond nmax (see the docstring)
    Bmax = max([arb(r[2]) for r in low] + [max(arb((-(arb(r[0]) ** 2) / 2).exp().upper()), arb((ETA0 * arb(r[7])).upper()))
                                           for r in high])
    mono = bool(nmax >= 13 and Bmax.log() + 1 / arb(2 * nmax) + 1 / arb(nmax - 1) < 0
                and arb(b) < (-arb(1) / 2).exp() and EV < (-arb(1) / 2).exp())
    print(f"alpha in [1/2, 20/39]; series on [0, 1/2]: |psi_aa| <= {ng.fup(K0, 4)} u^4, |psi_a| <= {ng.fup(L0, 4)} u^4")
    print(f"cells: {len(low)} on [1/2, 181/128], {len(high)} on [181/128, {V1}]; sup |C''| <= {ng.fup(MC, 4)}")
    print(f"far tail: b <= {ng.sup_e(b, 3)}, I_far <= {ng.sup_e(Ifar, 4)}, Lambda1({V1}) <= {ng.fup(Lam1V, 4)}")
    print(f"largest cell bound B <= {ng.fup(ng.up(Bmax), 4)}; bounds decreasing in n >= {nmax}: {'yes' if mono else 'NO'}")
    allok = True
    worst = None
    for n in range(3, nmax + 1):
        pre = 2 / (arb.pi() * arb(n).sqrt())
        # [0, u1]: |psi| <= E <= 1, so int_0^u1 u^{2m} E^c du <= min(u1^{2m+1}/(2m+1), Gamma(m+1/2) (2/c)^{m+1/2}/2);
        # the second (Gaussian) form alone is used at n = nmax, for the monotonicity argument
        g1 = arb.pi().sqrt() / 4 * (arb(2) / (n - 1)) ** (arb(3) / 2)
        g3 = 15 * arb.pi().sqrt() / 16 * (arb(2) / (n - 2)) ** (arb(7) / 2)
        if n < nmax:
            g1, g3 = min(g1, U1 ** 3 / 3), min(g3, U1 ** 7 / 7)
        S = n * arb(K0) * g1 + n * (n - 1) * arb(L0) ** 2 * g3
        for (va, vb, Eb, K, p1) in low:
            Lb = arb(p1) + ETA0 * arb(K)
            S += (n * arb(Eb) ** (n - 1) * arb(K) + n * (n - 1) * arb(Eb) ** (n - 2) * Lb ** 2) * (1 / arb(va) - 1 / arb(vb))
        for r in high:
            va, vb = arb(r[0]), arb(r[1])
            Eb = (-(va * va) / 2).exp()
            B = max(arb(Eb.upper()), arb((ETA0 * arb(r[7])).upper()))
            K, p1 = arb(r[6]), arb(r[5])
            Lb = p1 + ETA0 * K
            S += (n * B ** (n - 1) * K + n * (n - 1) * B ** (n - 2) * Lb ** 2) * (1 / va - 1 / vb)
        ME = pre * S
        Fn = pre * n * (arb(b) ** (n - 1) * arb(Ifar) + EV ** (n - 1) * arb(Lam1V) / V1)
        mu = -arb(2).log() - (n - 1) * (1 - arb(1) / n).log()
        gain = (2 / arb.pi()).sqrt() * mu
        loss = Fn + ETA0 * (ME + arb(MC)) / 2
        ok = bool(gain > loss)
        allok &= ok
        marg = gain - loss
        if worst is None or marg.lower() < worst[1]:
            worst = (n, float(marg.lower()))
        print(f"  n={n:2d}: mu_n >= {ng.fdn(ng.dn(mu), 5)}, M_E <= {ng.fup(ng.up(ME), 4)}, F_n <= {ng.sup_e(ng.up(Fn), 2)}, "
              f"gain {ng.fdn(ng.dn(gain), 5)} vs loss {ng.fup(ng.up(loss), 5)} {'OK' if ok else 'FAIL'}")
    allok &= mono
    print(f"DIAGONAL NEAR q=2 (every n >= 3): " + ("OK" if allok else "FAILED") + f"; smallest margin {worst[1]:.5f} at n={worst[0]}")
    return allok


if __name__ == "__main__":
    print(provenance.header(), flush=True)
    sys.exit(0 if main() else 1)
