"""Large n: convexity of F_q on [s1, inf), uniformly for q in a window (python-flint).

Notation as in engine.py: Z = X/sqrt(m2), psi(v) = E cos(vZ) (unit variance), E(v) = exp(-v^2/2), D = psi - E. With
F the function of Haagerup's bound, F_q'' has the sign of
    K(s) = int_0^inf |psi|^s (A/s - B^2) dv/v^2,   A = (v/4)(L' - v L''),  B = L - v L'/2,  L = log|psi|
(K(s) = (pi sqrt(s)/2) F_psi''(s), F_psi = F/sqrt(m2)). On [0, vc], where psi > 0, write psi = E (1 + delta) with
delta = D e^{v^2/2} = sum_{j>=2} d_j y^j, y = v^2 (an entire function; d_j = sum_k c_k / (2^{j-k} (j-k)!), with
c_k = (-1)^k (m_{2k} - (2k-1)!!)/(2k)! the coefficients of D). With P0 = delta/y^2, P1 = delta'/v^3, P2 = delta''/v^2
(polynomials in y), R = L + v^2/2 = log(1 + delta):
    a := A/v^4 = (P1 - P2)/(4(1 + delta)) + y^2 P1^2/(4 (1 + delta)^2),
    b := B/v^4 = P0 l(delta) - P1/(2(1 + delta)),      r := -R/v^4 = -P0 l(delta),   l(x) = log(1 + x)/x.
If a >= a_ > 0, 0 <= r <= rbar and |b| <= bbar on [0, vc], then (psi^s <= E^s since R <= 0, e^{-x} >= 1 - x,
Gaussian moments int_0^inf v^{2m} e^{-s v^2/2} dv = (2m-1)!! sqrt(pi/2) s^{-m-1/2})
    s^{5/2} int_0^vc ... / sqrt(pi/2) >= a_ (1 - 15 rbar/s) - a_ s^{3/2} GT(s)/sqrt(pi/2) - 15 bbar^2/s =: kappa_main(s),
GT(s) = int_vc^inf v^2 e^{-s v^2/2} dv <= (vc/s + 1/(s^2 vc)) e^{-s vc^2/2}. Each term is monotone in s for s >= s1
(s1 vc^2 >= 3), so kappa_main(s) >= kappa_main(s1). The part of K over [vc, inf) is bounded by rS (column cvx_tail,
same units, valid for all s >= s1). Hence s^{5/2} K(s)/sqrt(pi/2) >= kappa := kappa_main(s1) - cvx_tail > 0 for all
s >= s1, i.e. s^3 F_q''(s) >= g(q) kappa (g = sqrt(2 m2/pi)).

Moment-series tail: m_{2k}/(2k)! <= r^k/k! with r = sqrt(pi)/(4 * 0.8856) < 0.5004 for every alpha in [1/2, 1)
(Gamma(alpha + 2k(1 - alpha)) <= Gamma(k + 1/2), Gamma(alpha) <= Gamma(1/2), Gamma(2 - alpha) >= 0.8856), and
(2k-1)!!/(2k)! = 1/(2^k k!), so |c_k| <= 2 (0.5004)^k/k! and |d_j| <= 2 (1.0004)^j/j! for every j (binomial sum);
the coefficients d_j for j <= KMOM are exact (they only involve c_k with k <= KMOM) and the rest is bounded.

Usage: cvxL.py rS_log [jobs]   (one RESULT line per window of the log; prints one JSON line per window and a summary)
"""
import json
import math
import re
import sys
from fractions import Fraction
from multiprocessing import get_context

from flint import arb, ctx

import engine
import provenance
from engine import ball, mom_coeffs, KMOM, umax, lmin

ctx.prec = 96
R0 = arb("1.0004")
SQPI2 = (arb.pi() / 2).sqrt()


def frac(s):
    if "/" in s:
        a, b = s.split("/")
        return Fraction(a) / Fraction(b)
    return Fraction(s)


def coeffs_d(al):
    """d_j, j = 2..KMOM, valid on the alpha-ball al (from the c_k, k <= KMOM, which mom_coeffs encloses on the ball)"""
    cs = mom_coeffs(al, 1)
    c = [cs[k][0] for k in range(KMOM + 1)]
    d = [arb(0)] * (KMOM + 1)
    for j in range(2, KMOM + 1):
        acc = arb(0)
        for k in range(2, j + 1):
            acc += c[k] / (arb(2) ** (j - k) * math.factorial(j - k))
        d[j] = acc
    return d


def tail_bound(y_hi, w):
    """sum_{j > KMOM} 2 R0^j/j! w(j) y_hi^{j-2}, w(j) <= 4 j^2 (the largest weight, of P2)"""
    tot = arb(0)
    for j in range(KMOM + 1, KMOM + 80):
        tot += 2 * R0 ** j / arb(math.factorial(j)) * w(j) * arb(y_hi) ** (j - 2)
    # the remaining terms sum to less than the last one: the ratio of consecutive terms, R0 y_hi w(j + 1)/((j + 1) w(j)),
    # decreases in j for the weights used (1, 2j, 2j(2j - 1), 4j(j - 1)), and it is < 1/2 at the last term
    j0 = KMOM + 79
    assert R0 * arb(y_hi) * w(j0 + 1) / (arb(j0 + 1) * w(j0)) < arb(1) / 2
    return 2 * tot


def ell(x):
    """an enclosure of log(1 + x)/x for x in the ball x, |x| <= 1/2 (decreasing; = 1 at 0)"""
    lo, hi = arb(x.lower()), arb(x.upper())
    assert abs(lo) <= 0.5 and abs(hi) <= 0.5

    def f(t):
        if t == 0:
            return arb(1)
        return (1 + t).log() / t
    # decreasing: [f(hi), f(lo)]
    a, b = f(hi), f(lo)
    return ball(a.lower(), b.upper())


def window(args):
    q0s, q1s, s1, vc, T = args
    q0, q1 = frac(q0s), frac(q1s)
    al = ball(arb(q1.denominator) / q1.numerator, arb(q0.denominator) / q0.numerator)
    d = coeffs_d(al)
    vc = arb(vc)
    yc = vc * vc
    e0 = tail_bound(yc.upper(), lambda j: 1)
    e1 = tail_bound(yc.upper(), lambda j: 2 * j)
    e2 = tail_bound(yc.upper(), lambda j: 2 * j * (2 * j - 1))
    ed = tail_bound(yc.upper(), lambda j: 4 * j * (j - 1))
    NC = 130
    a_min, r_max, r_min, b_max, opd_min = None, None, None, None, None
    for i in range(NC):
        v = ball(vc * i / NC, vc * (i + 1) / NC)
        y = v * v
        P0 = arb(0); P1 = arb(0); P2 = arb(0); Pd = arb(0)
        for j in range(KMOM, 1, -1):
            P0 = P0 * y + d[j]
            P1 = P1 * y + 2 * j * d[j]
            P2 = P2 * y + 2 * j * (2 * j - 1) * d[j]
            Pd = Pd * y - 4 * j * (j - 1) * d[j]
        P0 += arb(0, e0.upper()); P1 += arb(0, e1.upper()); P2 += arb(0, e2.upper()); Pd += arb(0, ed.upper())
        dl = y * y * P0
        opd = 1 + dl
        a = Pd / (4 * opd) + y * y * P1 * P1 / (4 * opd * opd)
        lg = ell(dl)
        r = -P0 * lg
        b = P0 * lg - P1 / (2 * opd)
        a_min = lmin(a) if a_min is None else lmin(a_min, a)
        r_max = umax(r) if r_max is None else umax(r_max, r)
        r_min = lmin(r) if r_min is None else lmin(r_min, r)
        b_max = umax(abs(b)) if b_max is None else umax(b_max, abs(b))
        opd_min = lmin(opd) if opd_min is None else lmin(opd_min, opd)
    a_, rb, bb = arb(a_min), arb(r_max), arb(b_max)
    s = arb(s1)
    assert (s * yc) >= 3
    GT = (vc / s + 1 / (s * s * vc)) * (-s * yc / 2).exp()
    km = a_ * (1 - 15 * rb / s) - a_ * s ** arb(1.5) * GT / SQPI2 - 15 * bb * bb / s
    kappa = km - arb(T)
    ok = a_ > 0 and arb(r_min) >= 0 and arb(opd_min) > 0 and kappa > 0
    lo = lambda x: math.nextafter(float(x.lower()), -math.inf)     # doubles below / above the ball
    hi = lambda x: math.nextafter(float(x.upper()), math.inf)
    return {"q": [q0s, q1s], "a_": lo(a_), "rbar": hi(rb), "bbar": hi(bb),
            "r_min": lo(arb(r_min)), "kappa_main": lo(km), "cvx_tail": T, "kappa": lo(kappa),
            "ok": bool(ok)}


def main():
    log = sys.argv[1]
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    text, inp = provenance.read_input(log)
    print(provenance.header())
    print(inp, flush=True)
    tasks = []
    for line in provenance.data_lines(text):
        if not line.startswith("RESULT"):
            continue
        m = re.match(r"RESULT q=\[(\S+),(\S+)\] N0=(\d+) s1=(\S+) vc=(\S+) secant_worst=\S+ cvx_tail=(\S+) .* (OK|FAILED)$",
                     line.strip())
        if not m or m.group(7) != "OK" or " EXIT=" in line:
            sys.exit(f"cvxL: a RESULT line of {log} is not a certified rS window: {line}")
        if not re.fullmatch(r"[1-9][0-9]{0,5}", m.group(4)):
            sys.exit(f"cvxL: s1 is not an integer below 10^6 (printed exactly by %g): {line}")
        # cvx_tail is printed with 7 significant digits: raised by 1e-6 relative as in largeN.run_window
        T = repr(float(m.group(6)) + abs(float(m.group(6))) * 1e-6)
        tasks.append((m.group(1), m.group(2), float(m.group(4)), m.group(5), T))
    with get_context("fork").Pool(jobs) as pool:
        res = pool.map(window, tasks)
    bad = 0
    for o in res:
        print(json.dumps(o))
        bad += not o["ok"]
    kmin = min(o["kappa"] for o in res)
    kdown = math.floor(kmin * 10 ** 5) / 10 ** 5
    print(f"{len(res)} windows, {len(res) - bad} with kappa > 0, {bad} not; min kappa = {kdown:.5f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
