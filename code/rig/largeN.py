"""Large n: the checks of the theorem for every n >= N0, on the windows of exponents of an rS log.

For each window [q0, q1] of the log (rS: the secant of F_q on [1/0.64^2, s1] and the tail of the convexity bound):
  (A) cvxL.window: s^3 F_q''(s) >= c := g kappa for every s >= s1 (g = sqrt(2 m2/pi), lower bound over the window).
  (D) rD (n = NODD, eps = EPS): delta >= delta_n, mu, Mstar, H; checked, with m_sec = 2 worst/(pi sqrt s1) (the
      secant margin of F in E-units, worst = the minimum of Delta = G - sqrt(s)(a G(N0) + b G(N0 - 1)) from rS):
        (D1) c/(2 NODD^2) > delta;  (D2) m_sec/s1 > delta;  (D3) NODD sqrt(2 delta/c) <= EPS;  (D4) H < c;
        (D5) (1 + 2/NODD)^{3/2} mu^2 < 1  and  (1 + 2/NODD)^{3/2} (NODD + 1)/(NODD - 1) Mstar^2 < 1,
      which make the four inequalities hold for every odd n >= NODD (see the paper).
  (E) for windows with q1 <= QE (the crossing): with psi the characteristic function of Z = X/sqrt(m2),
      k_n(alpha) = E|S(d_n)| - c2 = -(c2 - g) + sqrt(m2) (X_n + delta_n),  X_n = F_psi(n) - sqrt(2/pi), and
        gamma := min over the window of -d/dalpha (c2 - g)  >  C(n) := |d sqrt(m2)/dalpha| (Xbar_n + dbar_n)
                 + sqrt(m2) (sqrt(2/pi) B/n + (6 sqrt(n)/pi) I_n)
      at n = NE, which bounds |d/dalpha (sqrt(m2)(X_n + delta_n))| for every n >= NE (C(n) is nonincreasing in n
      when lam < 0.9, checked). Here, on [0, vc], psi = E (1 + delta) with -1 < delta <= 0 and
      |d delta/d alpha| <= B y^2 (y = v^2), r = -log(1 + delta)/y^2 <= rbar; on [vc, inf), |psi| <= min(lam, D'/v)
      (lam from rS's psimax_tail, D' = D sqrt(m2)) and |d psi/d alpha| <= a0 + a1 v, with
        a0 = 2 sqrt(trigamma(alpha)),  a1 = E[Y^beta |log Y|]/sqrt(m2) + |d log m2/d alpha|/2,
        E[Y^beta |log Y|] <= sqrt(digamma(1)^2 + trigamma(1))/Gamma(alpha)  (Y ~ Gamma(alpha), alpha + beta = 1),
      and I_n = int_vc^inf min(lam, D'/v)^{n-1} (a0 + a1 v) dv/v^2;
        Xbar_n = max(sqrt(2/pi) rbar/n + 2 e^{-n vc^2/2}/(pi sqrt(n) vc), 2 lam^n/(pi sqrt(n) vc)),
        dbar_n = 4 lam^n/(pi sqrt(n) vc).
Tail of the alpha-derivatives of the moment series (j > KMOM): |d d_j/d alpha| <= j (2 log(j + 1/2) + 2.2) 1.0004^j/j!
for alpha in [1/2, 3/4]. Proof: with mu_k = m_{2k}/m2^k = Gamma(alpha + 2k beta) Gamma(alpha)^{k-1}/Gamma(2 - alpha)^k
(beta = 1 - alpha), mu_k/(2k)! <= r^k/k! with r < 0.5004 (docstring of cvxL.py), and
d log mu_k/d alpha = (1 - 2k) digamma(alpha + 2k beta) + (k - 1) digamma(alpha) + k digamma(2 - alpha), where
0 < digamma(alpha + 2k beta) < log(k + 1/2) (k >= 2), |digamma(alpha)| <= 1.9636, |digamma(2 - alpha)| <= 0.2275; so
|d c_k/d alpha| = mu_k |d log mu_k/d alpha|/(2k)! <= k (2 log(k + 1/2) + 2.2) r^k/k!, and the binomial sum
d_j = sum_k c_k/(2^{j-k} (j-k)!) gives the claim, as r + 1/2 < 1.0004.

Usage: largeN.py rS_log out_json [jobs]
"""
import json
import math
import re
import subprocess
import sys
from fractions import Fraction
from multiprocessing import get_context

from flint import arb, arb_series, ctx

import cvxL
import provenance
from engine import ball, mom_coeffs, coeffs, KMOM, dn, up, umax, finite

ctx.prec = 96
NODD, EPS = 27, "0.1"
NE = 26
QE = Fraction(391, 256)          # the crossing windows: q1 <= 391/256 covers [4/3, 4/3 + 32/(15*26 - 216)]
R0 = arb("1.0004")
PI = arb.pi()


def frac(s):
    if "/" in s:
        a, b = s.split("/")
        return Fraction(a) / Fraction(b)
    return Fraction(s)


def alpha_ball(q0, q1):
    return ball(arb(q1.denominator) / q1.numerator, arb(q0.denominator) / q0.numerator)


def dcoeffs(al):
    """d_j and d d_j/d alpha, j = 0..KMOM, valid on the alpha-ball al"""
    cs = mom_coeffs(al, 2)
    d = [arb(0)] * (KMOM + 1)
    dd = [arb(0)] * (KMOM + 1)
    for j in range(2, KMOM + 1):
        a0, a1 = arb(0), arb(0)
        for k in range(2, j + 1):
            f = arb(2) ** (j - k) * math.factorial(j - k)
            a0 += cs[k][0] / f
            a1 += cs[k][1] / f
        d[j], dd[j] = a0, a1
    return d, dd


def B_bound(al, vc):
    """sup over [0, vc] and the window of |sum_{j>=2} d d_j/d alpha y^{j-2}|"""
    _, dd = dcoeffs(al)
    yc = arb(vc) ** 2
    tail = arb(0)
    for j in range(KMOM + 1, KMOM + 60):
        tail += j * (2 * arb(j + 0.5).log() + arb("2.2")) * R0 ** j / arb(math.factorial(j)) \
            * yc.upper() ** (j - 2)
    # the terms j >= KMOM + 60 sum to less than the last one: the ratio of consecutive terms is a product of positive
    # factors that decrease in j, (2 log(j + 3/2) + 2.2)/(2 log(j + 1/2) + 2.2) and R0 yc/j, and it is < 1/2 there
    j0 = KMOM + 59
    assert (2 * arb(j0 + 1.5).log() + arb("2.2")) / (2 * arb(j0 + 0.5).log() + arb("2.2")) * R0 * yc.upper() / j0 \
        < arb(1) / 2
    tail = 2 * tail
    NC = 130
    bmax = arb(0)
    for i in range(NC):
        y = ball(yc * i / NC, yc * (i + 1) / NC)
        P = arb(0)
        for j in range(KMOM, 1, -1):
            P = P * y + dd[j]
        P += arb(0, tail.upper())
        bmax = umax(bmax, abs(P))
    return arb(bmax)


def mvt(fn, al, N=3):
    """value and first derivative of fn (a function of alpha, applied to series) at every point of the ball al: the
    Taylor coefficients at the midpoint plus the radius times bounds over the ball (evaluating the Gamma function on
    a ball directly overestimates a lot)"""
    c, r = arb(al.mid()), arb(al.rad())
    Sc = coeffs(fn(arb_series([c, 1], N)), N)
    Sb = coeffs(fn(arb_series([al, 1], N)), N)
    f0 = Sc[0] + arb(0, (r * abs(Sb[1])).upper())
    f1 = Sc[1] + arb(0, (2 * r * abs(Sb[2])).upper())
    return f0, f1


def closed_forms(al):
    """lower bound of -d(c2 - g)/dalpha, bounds of d sqrt(m2)/dalpha, sqrt(m2), d log m2/dalpha, trigamma, 1/Gamma
    over the alpha-ball al"""
    lm2 = lambda x: (2 - x).lgamma() - x.lgamma()
    c2 = lambda x: ((arb(1) / 2 - x) * arb(2).log() - x.lgamma()).exp()
    sm2 = lambda x: (lm2(x) / 2).exp()
    cmg = lambda x: c2(x) - (2 / PI).sqrt() * sm2(x)
    _, dcg = mvt(cmg, al)
    s0, ds = mvt(sm2, al)
    _, dl = mvt(lm2, al)
    # trigamma is decreasing and 1/Gamma increasing on (0, 1.46): bounds at the ends of the ball
    tri = 2 * coeffs(arb_series([arb(al.lower()), 1], 3).lgamma(), 3)[2]
    rg = 1 / arb(al.upper()).gamma()
    return -dcg, ds, s0, dl, tri, rg


def crossing(q0s, q1s, vc, rbar, lam, Dphi, m2hi):
    q0, q1 = frac(q0s), frac(q1s)
    al = alpha_ball(q0, q1)
    gam, dsm2, sm2, dlm2, tri, rg = closed_forms(al)
    B = B_bound(al, vc)
    vc = arb(vc)
    n = NE
    sqn = arb(n).sqrt()
    lam = arb(lam)
    Dp = arb(Dphi) * arb(m2hi).sqrt()
    a0 = 2 * tri.sqrt()
    eb = (arb(1).digamma() ** 2 + PI ** 2 / 6).sqrt() * rg
    a1 = eb / sm2 + abs(dlm2) / 2
    a0, a1 = arb(a0.upper()), arb(a1.upper())
    V = Dp / lam
    if not (V.upper() <= vc.lower() or V.lower() >= vc.upper()):
        raise RuntimeError("largeN: V and vc overlap")            # W >= vc is needed below
    W = vc if V.upper() <= vc.lower() else arb(V.upper())
    I = lam ** (n - 1) * (a0 * (1 / vc - 1 / W) + a1 * (W / vc).log()) \
        + Dp ** (n - 1) * (a0 / (n * W ** n) + a1 / ((n - 1) * W ** (n - 1)))
    Xbar = max(finite((2 / PI).sqrt() * rbar / n + 2 * (-n * vc * vc / 2).exp() / (PI * sqn * vc)),
               finite(2 * lam ** n / (PI * sqn * vc)), key=lambda z: z.upper())
    dbar = 4 * lam ** n / (PI * sqn * vc)
    C = abs(dsm2) * (Xbar + dbar) + sm2 * ((2 / PI).sqrt() * B / n + 6 * sqn / PI * I)
    ok = bool(gam.lower() > C.upper() and lam < arb("0.9"))
    return {"gamma": dn(gam), "B": up(B), "C": up(C), "ratio": dn(gam / C), "E_ok": ok}


def run_window(task):
    q0s, q1s, s1, vc, T, worst, lam, Dphi, m2lo, m2hi = task
    # rounded printouts of rS: psimax_tail (4 decimals), D (4), m2 (6) are moved outward by one unit; beyond the
    # tables (u >= 40.2) |phi| <= D/u
    Dphi = arb(Dphi) + arb("1e-4")
    lam = max(finite(arb(lam) + arb("1e-4")), finite(Dphi / arb("40.2")), key=lambda z: z.upper())
    m2lo, m2hi = arb(m2lo) - arb("1e-6"), arb(m2hi) + arb("1e-6")
    # Beyond its table (u >= U = 0.2 + 20000 * 0.002 = 40.2) the convexity tail of rS.c bounds the integrand by
    # Psi^{s-2} w with Psi <= D/u and w <= 1, and its monotonicity in s needs Psi <= exp(-5/(2 s1)) there too; rS
    # checks the second condition on the cells of the table only. Both are checked here, in ball arithmetic, from
    # the values rS prints: D is an upper bound of 4 f_max and m2lo a lower bound of m_2 on the window (rS.c: ub(),
    # wbounds), s1 is exact, and above each printed value has been moved outward. With v = sqrt(m_2) u >=
    # sqrt(m2lo) U and h <= e^{-2}:  w = (Psi/v + Psi + 1)/(4 s1) + 2 h(Psi)/v^2 + 1/2  at Psi = D/U, v = sqrt(m2lo) U.
    # U is taken slightly below 40.2, which makes both conditions harder.
    U_lo = arb("40.19")
    Psi_U, v_U = Dphi / U_lo, m2lo.sqrt() * U_lo
    w_U = (Psi_U / v_U + Psi_U + 1) / (4 * arb(s1)) + 2 * (-arb(2)).exp() / (v_U * v_U) + arb(1) / 2
    if not (m2lo > 0 and s1 > 3 and Psi_U <= (-5 / (2 * arb(s1))).exp() and w_U <= 1):
        raise RuntimeError(f"largeN: the tail of rS beyond its table is not justified on [{q0s}, {q1s}]: "
                           f"D/U <= {Psi_U.upper():.4f}, w <= {w_U.upper():.4f}")
    # cvx_tail (printed with 7 significant digits) is an upper bound and secant_worst (4 digits) a lower bound.
    # Rounding to 7 digits moves T by at most 5e-7 |T|; the double computation below (float(T), one product, one
    # sum; four roundings) adds at most 5e-16 |T|, so T + 1e-6 |T| computed in doubles is still above the true value.
    T = repr(float(T) + abs(float(T)) * 1e-6)
    worst = arb(worst) - abs(arb(worst)) * arb("1e-3")
    out = cvxL.window((q0s, q1s, s1, vc, T))
    kappa = arb(out["kappa"])
    g = (2 * arb(m2lo) / PI).sqrt()
    c = g * kappa
    r = subprocess.run(["./rD", q0s, q1s, str(NODD), EPS, vc], capture_output=True, text=True)
    m = re.search(r"delta=(\S+) mu=(\S+) Mstar=(\S+) H=(\S+)", r.stdout)
    if provenance.failed(r) or not m:
        out.update({"D_ok": False, "error": (r.stderr.strip() + provenance.status(r)).strip()})
        return out
    # the printed values are rounded: enlarge them by one unit in the last place (relative 1e-6 suffices)
    delta, mu, Mstar, H = (arb(x) * arb("1.000001") for x in m.groups())
    mu, Mstar = mu + arb("1e-6"), Mstar + arb("1e-6")
    msec = 2 * arb(worst) / (PI * arb(s1).sqrt())
    n = NODD
    D1 = c / (2 * n * n) > delta
    D2 = msec / arb(s1) > delta
    D3 = n * (2 * delta / c).sqrt() <= arb(EPS)
    D4 = H < c
    D5 = (1 + arb(2) / n) ** arb(1.5) * mu * mu < 1 and \
        (1 + arb(2) / n) ** arb(1.5) * arb(n + 1) / (n - 1) * Mstar * Mstar < 1
    out.update({"c": dn(c), "msec": dn(msec), "delta": up(delta), "H": up(H), "mu": up(mu), "Mstar": up(Mstar),
                "D_margin": dn(min(finite(c / (2 * n * n) / delta), finite(msec / arb(s1) / delta), finite(c / H),
                                    key=lambda z: z.lower())),
                "D_ok": bool(D1 and D2 and D3 and D4 and D5)})
    if frac(q1s) <= QE:
        out.update(crossing(q0s, q1s, vc, arb(out["rbar"]), lam, Dphi, m2hi))
    return out


def fdn(x, d):
    """the double x rounded down to d decimals (exactly)"""
    v = math.floor(Fraction(x) * 10 ** d)
    return f"{'-' if v < 0 else ''}{abs(v) // 10 ** d}.{abs(v) % 10 ** d:0{d}d}"


def eup(x, d):
    """the double x > 0 rounded up to d + 1 significant digits, in the format of %.{d}e (exactly)"""
    x = Fraction(x)
    if x <= 0:
        return f"{float(x):.{d}e}"
    e = math.floor(math.log10(float(x)))
    while Fraction(10) ** e > x:
        e -= 1
    while Fraction(10) ** (e + 1) <= x:
        e += 1
    m = math.ceil(x / Fraction(10) ** (e - d))
    if m >= 10 ** (d + 1):
        m, e = m // 10 + (m % 10 != 0), e + 1
    return f"{m // 10 ** d}.{m % 10 ** d:0{d}d}e{'-' if e < 0 else '+'}{abs(e):02d}"


def main():
    log, outp = sys.argv[1], sys.argv[2]
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    text, inp = provenance.read_input(log)
    print(provenance.header(programs=["rD"]))
    print(inp, flush=True)
    tasks = []
    pat = (r"RESULT q=\[(\S+),(\S+)\] N0=(\d+) s1=(\S+) vc=(\S+) secant_worst=(\S+) cvx_tail=(\S+) lam2=\S+ "
           r"psimax_tail=(\S+) m2=\[(\S+),(\S+)\] D=(\S+) (OK|FAILED)$")
    bad_rS = 0
    for line in provenance.data_lines(text):
        if not line.startswith("RESULT"):
            continue
        m = re.match(pat, line.strip())
        if not m or " EXIT=" in line:
            sys.exit(f"largeN: a RESULT line of {log} does not parse as a run of rS: {line}")
        g = m.groups()
        if int(g[2]) != NE or NODD != NE + 1:
            sys.exit(f"largeN: rS was run with N0 = {g[2]}, not {NE}: {line}")
        if not re.fullmatch(r"[1-9][0-9]{0,5}", g[3]):
            # rS prints s1 with %g: an integer below 10^6 is printed exactly, so cvxL uses the s1 of the run
            sys.exit(f"largeN: s1 is not an integer below 10^6: {line}")
        bad_rS += g[11] != "OK"
        tasks.append((g[0], g[1], float(g[3]), g[4], g[6], g[5], g[7], g[10], g[8], g[9]))
    with get_context("fork").Pool(jobs) as pool:
        res = pool.map(run_window, tasks)
    nA = sum(not o["ok"] for o in res)
    nD = sum(not o.get("D_ok", False) for o in res)
    cross = [o for o in res if "E_ok" in o]
    nE = sum(not o["E_ok"] for o in cross)
    with open(outp, "w") as f:
        for o in res:
            f.write(json.dumps(o) + "\n")
    qs = sorted((frac(t[0]), frac(t[1])) for t in tasks)
    contiguous = all(qs[i][1] == qs[i + 1][0] for i in range(len(qs) - 1))
    print(f"{len(res)} windows covering [{qs[0][0]}, {qs[-1][1]}] (contiguous={contiguous}); rS failures {bad_rS};"
          f" convexity failures {nA}; odd-n failures {nD}; crossing windows {len(cross)}, failures {nE}")
    # lower bounds are printed rounded down and upper bounds rounded up (they are quoted, e.g. CL in rT.c)
    print(f"min kappa {fdn(min(o['kappa'] for o in res), 5)}; min c {fdn(min(o['c'] for o in res if 'c' in o), 5)};"
          f" max delta_{NODD} {eup(max(o['delta'] for o in res if 'delta' in o), 3)};"
          f" min odd-n margin {fdn(min(o['D_margin'] for o in res if 'D_margin' in o), 2)};"
          f" min crossing ratio {fdn(min(o['ratio'] for o in cross), 2) if cross else 'nan'}")
    print(provenance.file_line("output", outp))
    full = qs[0][0] == Fraction(4, 3) and qs[-1][1] == Fraction(19, 10)
    if not full:
        print("the windows do not run from 4/3 to 19/10")
    sys.exit(0 if (bad_rS == 0 and nA == 0 and nD == 0 and nE == 0 and contiguous and full) else 1)


if __name__ == "__main__":
    main()
