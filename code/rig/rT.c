/* Haagerup's tangent condition in the dimensions n in [nlo, nhi], uniformly on a window of exponents [q0, q1].
 *
 * Notation as in rS.c: G_q(s) = int_0^inf (1 - |phi_q(u)|^s)/u^2 du, F_q(s) = 2 G_q(s)/(pi sqrt s), alpha = 1/q, and
 *     I_k(s) = int_0^inf |phi_q(u)|^s log^k|phi_q(u)| du/u^2,   G' = -I_1,  G'' = -I_2,  I_k' = I_{k+1},
 * so G is nondecreasing and concave, and |I_k| is nonincreasing in s (I_k has the sign (-1)^k).
 * l_n(s) = F(n) + F'(n)(s - n) is the tangent of F at n. All checks hold for every q in the window at once: a linear
 * combination f = sum_i w_i X_i of integrals X_i = G(s_i) or I_k(s_i) is bounded below on the window by
 *     min(f(alpha_0), f(alpha_1)) - sum_i |w_i| (h^2/8 M_i + e_i),
 * where M_i bounds |d^2/d alpha^2| of the part of X_i over [0, U2] (Lemma dalpha, as in rS.c, with the derivative
 * bounds of g(y) = 1 - y^s or y^s log^k y on [0, Phibar(u)]) and e_i is the width of the enclosure of the part over
 * [U2, inf) (|phi| <= D/u there; y^s |log y|^k <= (k/e)^k y^{s-1}).
 *
 * (1) Convexity. (pi/2) s^{5/2} F''(s) = Q(s) = (3/4) G(s) + s I_1(s) - s^2 I_2(s), with
 *     Q' = I_1/4 - s I_2 - s^2 I_3 and Q'' = -(3/4) I_2 - 3 s I_3 - s^2 I_4. On a cell [s_a, s_b], s_b = s_a + DS,
 *     |Q''| <= Q2 := (3/4)|I_2(s_a)| + 3 s_b |I_3(s_a)| + s_b^2 |I_4(s_a)|, and Q(s_a + h) is at least both
 *     L(h) = Q(s_a) + Q'(s_a) h - Q2 h^2/2 and R(h) = Q(s_b) - Q'(s_b)(DS - h) - Q2 (DS - h)^2/2; both are concave in h,
 *     so on each of 32 subintervals of [0, DS] Q is at least the larger of the two smaller endpoint values. This gives
 *     F'' >= F''_lo on the cell; the cells cover [max(3, nlo - 3), max(nhi + 3, 36)].
 * (2) Mode A (tangent). Let [sLc, sRc] be the largest union of cells around n with F''_lo > 0 (it must contain
 *     [n - eta_n, n + eta_n]); F >= l_n there. The secants S_- through n - 1, n and S_+ through n, n + 1 satisfy
 *     S_- - l_n >= kL (n - s) for s <= n and S_+ - l_n >= kR (s - n) for s >= n, kL = (1/2) min F''_lo on [n - 1, n],
 *     kR likewise on [n, n + 1]. On the grid cells outside [sLc, sRc], F - S_-+ is bounded below with the concavity
 *     of G (the subtracted terms are sqrt(s)(t1 + t3 s), with |second derivative| <= |t1|/(4 s^{3/2}) + 3|t3|/(4 sqrt s)),
 *     which gives a lower bound for F - l_n on each cell. Beyond SMAX >= 20,
 *     F >= g (F is convex and nonincreasing on [20, inf) for q in [4/3, 1.9], prop:large-F(a)) and l_n(s) <=
 *     F(n) + sig_R (s - n), sig_R = F(n+1) - F(n) < 0, so F - l_n >= g - F(n) + |sig_R| (s - n), nondecreasing;
 *     for n >= 20, F >= l_n on [20, inf) by convexity. For each threshold A the program prints mA, a lower bound for
 *     min(F - l_n) over the cells meeting [1/A^2, inf) away from [sLc, sRc] (so F >= l_n on [1/A^2, inf) if mA >= 0).
 *     Then E|S_q(a)| >= Gamma(1/q)^{-1} N_q(d_n) = F(n) for even n and every unit vector a with max|a_j| <= A
 *     (Haagerup's bound E|S(a)| >= sum_j x_j F(s_j), x_j = a_j^2 = 1/s_j, and sum_j x_j l_n(s_j) = F(n) + F'(n)(k - n)).
 * (3) Mode B (no convexity). L_0(s) = F(n) + sig_C (s - n), sig_C = (F(n+1) - F(n-1))/2 < 0. On all grid cells,
 *     F - L_0 is bounded below as in (2), and beyond SMAX, F - L_0 >= g - F(n) + |sig_C| (s - n). For each A the
 *     program prints tauB >= 0 with F >= L_0 - tauB on [1/A^2, inf). Then for unit vectors a with max|a_j| <= A,
 *     E|S_q(a)| >= F(n) - tauB (Haagerup's bound, sum_j a_j^2 s_j = k <= n, sig_C < 0), which is >= c2 when
 *     F(n)_lo - tauB >= c2_hi (printed as slackB).
 * (4) Odd n, mode A with the target E|S(d_n)| = F(n) + delta_n, delta_n = (4/(pi sqrt n)) int_{phi<0} |phi|^n dt/t^2.
 *     Phi(x) = E|S(a)| >= sum_j x_j F(s_j) + (4/(pi sqrt n)) int (P_x)_-(t) dt/t^2, P_x(t) = prod_j phi(sqrt(n x_j) t).
 *     The conditions (P1)-(P4) at the odd-n block below; delta_n and the remainder bounds use tables of
 *     sup|phi|, sup phi, inf phi on cells of width CW in [C0, C0 + NCELL CW] (endpoint values plus the alpha-interpolation
 *     error h^2/8 Lambda_2) and bounds of |v phi'|/2, |v^2 phi'' - v phi'|/4 on the cells from a phi-context for the
 *     whole q-interval of the window.
 * (5) Odd n, direct log-concavity comparison (LCC, lcc_shell / lcc_reach; printed as lcc_eps): with
 *     P_x(u) = prod_j phi(u sqrt(n x_j)), Phi(x) - Phi(x_d) = (2/(pi sqrt n)) int (P_d - P_x) du/u^2 exactly, and on
 *     Box(eps) = {|n x_j - 1| <= eps} every argument lies in V(u) = [u sqrt(1-eps), u sqrt(1+eps)]. With
 *     h(x) = log|phi(u sqrt(n x))|, -h'' = n^2 u^4 K(v), K = (psi1^2 - psi2 phi)/(v^4 phi^2), and
 *     sum_j h(x_j) - n h(1/n) = sum_j Delta(w_j), Delta(w) = h(1/n + w) - h(1/n) - h'(1/n) w (since sum_j w_j = 0).
 *     Per u-cell: POS (phi > 0 on V) P_d - P_x >= P_d (1 - e^{-mu r/2}), mu = n^2 u^4 min_V K; LOBE (phi < 0 on V)
 *     P_d - P_x >= -|P_d| (1 - e^{-G r/2}), G = min(n^2 u^4 max_V K, the secant bound of lobe_secant); GENERAL (V meets
 *     a zero of phi): an explicit bound from the classes of the coordinates; SMALL (V below the tables): P_x <= P_d;
 *     TAIL from |phi(v)| <= D/v. Shells eps_{k-1} < max_j |n x_j - 1| <= eps_k have
 *     r = |w|^2 in (eps_{k-1}^2/(n(n-1)), eps_k^2/n]. They start at the Taylor core (P3) or, when that fails, at a core
 *     shell (0, eps] in which every term is linear in r (GENERAL and TAIL by the Hessian of P_x along the segment
 *     from x_d). The result: Phi(x) >= Phi(x_d) on Box(lcc_eps).
 *
 * Usage: rT q0 q1 nlo nhi [verbose]   (q0 < q1 decimal strings or fractions; 6 <= nlo <= nhi <= 30;
 *        4/3 <= q0 < q1 <= 19/10). Prints one JSON line per n and a RESULT line.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arb_poly.h>
#include <flint/acb_calc.h>
#include <flint/fmpq_vec.h>
#include "integ.h"

#define PREC 128
static int verbose = 0;

/* ------------------------------------------------------------------ utilities */

static void parse_dec(fmpq_t r, const char * s)
{
    const char * sl = strchr(s, '/');
    if (sl)
    {
        fmpq_t a, b; fmpq_init(a); fmpq_init(b);
        char buf[64]; size_t n = (size_t)(sl - s);
        if (n > 63) { fprintf(stderr, "bad number %s\n", s); exit(1); }
        memcpy(buf, s, n); buf[n] = 0;
        parse_dec(a, buf); parse_dec(b, sl + 1);
        if (fmpq_is_zero(b) || strchr(sl + 1, '/')) { fprintf(stderr, "bad number %s\n", s); exit(1); }
        fmpq_div(r, a, b);
        fmpq_clear(a); fmpq_clear(b);
        return;
    }
    /* exact decimal -> rational */
    fmpz_t num, den;
    fmpz_init(num); fmpz_init(den);
    fmpz_one(den);
    int neg = 0, frac = 0;
    int digits = 0;
    for (const char * c = s; *c; c++)
    {
        if (*c == '-' && c == s) neg = 1;
        else if (*c == '.' && !frac) frac = 1;
        else if (*c >= '0' && *c <= '9')
        {
            fmpz_mul_ui(num, num, 10);
            fmpz_add_ui(num, num, *c - '0');
            if (frac) fmpz_mul_ui(den, den, 10);
            digits++;
        }
        else { fprintf(stderr, "bad number %s\n", s); exit(1); }      /* the inputs are read exactly or not at all */
    }
    if (!digits) { fprintf(stderr, "bad number %s\n", s); exit(1); }
    if (neg) fmpz_neg(num, num);
    fmpq_set_fmpz_frac(r, num, den);
    fmpz_clear(num); fmpz_clear(den);
}

static double ub(const arb_t x) { arf_t t; arf_init(t); arb_get_ubound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_CEIL); arf_clear(t); return d; }
static double lb(const arb_t x) { arf_t t; arf_init(t); arb_get_lbound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_FLOOR); arf_clear(t); return d; }

/* Double precision (fpsafe.h): every operation and every elementary function is correctly rounded, with relative error
 * at most u = 2^-53 = 1.11e-16 of its result, and a run in which an operation underflowed or overflowed fails. M_PI is
 * below pi by a relative 3.9e-17 and M_E is the double nearest to e; both count as one rounding. The doubles that
 * enter a certified inequality are directed bounds (the comments say which); the budgets count the roundings.
 *
 * dn(x) <= y <= up(x) for the computed value x of a real number y with |x - y| <= 7.8e-16 |y| (at most 7 roundings of
 * a chain of products and quotients, (1 + u)^7 < 1 + 7.8e-16, or one rounding of a sum or difference of two doubles):
 * fl(1e-15 |x|) >= 0.9999e-15 |x|, and the last operation adds at most u |x| (1 + 1e-15), so dn(x) <= x - 8.8e-16 |x|
 * and up(x) >= x + 8.8e-16 |x|, while |x - y| <= 7.9e-16 |x|. dn(x) and x have the same sign (or are both 0); if
 * |x| < 1e-293 the product 1e-15 |x| underflows and the run fails. */
static double dn(double x) { return x - 1e-15 * fabs(x); }
static double up(double x) { return x + 1e-15 * fabs(x); }

/* Small numbers. Products of factors that may be extremely small could underflow (and then the run fails). A lower
   bound of a number >= 0 that is below FL is replaced by 0, an upper bound below FL by FL; then the products formed
   below (at most four such factors, cell weights >= 1e-6, and factors near 1 or above) stay above 1e-250 or are 0. */
#define FL 1e-60
static double lo_fl(double x) { return x < FL ? 0 : x; }
static double up_fl(double x) { return x < FL ? FL : x; }

/* The boxes and shells have ends eps = k/100 (k an integer, 0 <= k <= 100), passed as the double k/100.0 or 0.01 k,
   which is within a relative 3u of k/100; k is recovered exactly. om_lo(eps) <= 1 - k/100 and op_hi(eps) >= 1 + k/100:
   (100 -+ k)/100 is one rounding, and the factor (1 -+ 1e-15) with its rounding moves it by more than 7e-16. */
static double pct(double eps)
{
    double k = nearbyint(100 * eps);
    if (!(fabs(100 * eps - k) < 1e-6 && k >= 0 && k <= 100)) { fprintf(stderr, "eps %g is not k/100\n", eps); exit(1); }
    return k;
}
static double om_lo(double eps) { return (100 - pct(eps)) / 100 * (1 - 1e-15); }
static double op_hi(double eps) { return (100 + pct(eps)) / 100 * (1 + 1e-15); }

/* ------------------------------------------------------------------ closed forms as alpha-series */

enum { W_C2, W_G, W_M2, W_THETA, W_GMC2 };

/* r[0..2]: Taylor coefficients of the function at alpha + x */
static void wser(arb_ptr r, int which, const arb_t al, slong prec)
{
    arb_ptr x = _arb_vec_init(3), A = _arb_vec_init(3), B = _arb_vec_init(3), C = _arb_vec_init(3);
    arb_ptr rg = _arb_vec_init(3), m2 = _arb_vec_init(3);
    arb_t t; arb_init(t);
    /* 1/Gamma(alpha + x) */
    arb_set(x + 0, al); arb_one(x + 1); arb_zero(x + 2);
    _arb_poly_rgamma_series(rg, x, 2, 3, prec);
    /* m2 = Gamma(2 - alpha - x)/Gamma(alpha + x) */
    arb_set_ui(x + 0, 2); arb_sub(x + 0, x + 0, al, prec); arb_set_si(x + 1, -1);
    _arb_poly_gamma_series(A, x, 2, 3, prec);
    _arb_poly_mullow(m2, A, 3, rg, 3, 3, prec);
    if (which == W_M2) _arb_vec_set(r, m2, 3);
    if (which == W_C2 || which == W_GMC2)
    {
        /* c2 = exp((1/2 - alpha - x) log 2) / Gamma(alpha + x) */
        arb_const_log2(t, prec);
        arb_set_d(x + 0, 0.5); arb_sub(x + 0, x + 0, al, prec); arb_mul(x + 0, x + 0, t, prec);
        arb_neg(x + 1, t);
        _arb_poly_exp_series(A, x, 2, 3, prec);
        _arb_poly_mullow(B, A, 3, rg, 3, 3, prec);
        if (which == W_C2) _arb_vec_set(r, B, 3);
    }
    if (which == W_G || which == W_GMC2)
    {
        arb_const_pi(t, prec);
        _arb_vec_scalar_div(C, m2, 3, t, prec);
        _arb_vec_scalar_mul_2exp_si(C, C, 3, 1);
        _arb_poly_sqrt_series(A, C, 3, 3, prec);
        if (which == W_G) _arb_vec_set(r, A, 3);
        else _arb_vec_sub(r, A, B, 3, prec);
    }
    if (which == W_THETA)
    {
        /* theta = 1 - m4/(3 m2^2), m4 = Gamma(4 - 3 alpha - 3x)/Gamma(alpha + x) */
        arb_set_ui(x + 0, 4); arb_mul_ui(t, al, 3, prec); arb_sub(x + 0, x + 0, t, prec); arb_set_si(x + 1, -3);
        _arb_poly_gamma_series(A, x, 2, 3, prec);
        _arb_poly_mullow(B, A, 3, rg, 3, 3, prec);       /* m4 */
        _arb_poly_mullow(C, m2, 3, m2, 3, 3, prec);
        _arb_vec_scalar_mul_ui(C, C, 3, 3, prec);
        _arb_poly_div_series(A, B, 3, C, 3, 3, prec);
        _arb_vec_neg(r, A, 3);
        arb_add_ui(r + 0, r + 0, 1, prec);
    }
    _arb_vec_clear(x, 3); _arb_vec_clear(A, 3); _arb_vec_clear(B, 3); _arb_vec_clear(C, 3);
    _arb_vec_clear(rg, 3); _arb_vec_clear(m2, 3);
    arb_clear(t);
}

typedef struct
{
    fmpq_t q[2];
    arb_t al[2];       /* exact endpoints alpha_k = 1/q_k */
    arb_t aW;          /* alpha-ball covering the window */
    double h2over8;    /* (a0 - a1)^2 / 8, rounded up */
    int below;         /* window below 4/3: c* = c2; else c* = g */
} window_t;

/* bounds of f over the window: lo = min(f(a0), f(a1)) - h^2/8 sup|f''|, hi likewise */
static void wbounds(double * lo, double * hi, double * fk, double * d2, int which, const window_t * W)
{
    arb_ptr r = _arb_vec_init(3);
    double v[2];
    for (int k = 0; k < 2; k++) { wser(r, which, W->al[k], PREC); v[k] = (k == 0) ? lb(r) : lb(r); if (fk) { fk[2*k] = lb(r); fk[2*k+1] = ub(r); } v[k] = lb(r); }
    double vlo = fmin(v[0], v[1]);
    double vhi = -1e300;
    for (int k = 0; k < 2; k++) { wser(r, which, W->al[k], PREC); vhi = fmax(vhi, ub(r)); }
    wser(r, which, W->aW, PREC);
    arb_t t; arb_init(t);
    arb_abs(t, r + 2); arb_mul_2exp_si(t, t, 1);  /* |f''| = 2 |c_2| */
    double s2 = ub(t);
    if (d2) *d2 = s2;
    /* vlo, vhi, s2 and h2over8 are directed (lb, ub); E >= h^2/8 s2 (two roundings, factor 1 + 1e-12), and the
       difference and the sum are one rounding each (dn, up) */
    double E = W->h2over8 * s2 * (1 + 1e-12);
    *lo = dn(vlo - E);
    *hi = up(vhi + E);
    arb_clear(t);
    _arb_vec_clear(r, 3);
}

/* ------------------------------------------------------------------ Lambda bounds */

typedef struct
{
    double psi1;                       /* trigamma(alpha) upper bound */
    double eb_abslog, eb_log2, eb_logL;        /* r = beta */
    double e2_L, e2_abslog, e2_log2, e2_logL, e2_L2m;  /* r = 2 beta */
    double A1, A2;                     /* Lambda_k(u) <= A_k u^2 */
    double D;                          /* 4 sup f_max */
} lam_t;

static void lam_init(lam_t * L, const arb_t aW)
{
    slong prec = PREC;
    arb_t be, r, m, l, lp, ps0, ps1, t, u, two, x;
    arb_init(be); arb_init(r); arb_init(m); arb_init(l); arb_init(lp); arb_init(ps0); arb_init(ps1);
    arb_init(t); arb_init(u); arb_init(two); arb_init(x);
    arb_set_ui(two, 2);
    arb_sub_ui(be, aW, 1, prec); arb_neg(be, be);
    arb_digamma(ps0, aW, prec);
    arb_hurwitz_zeta(ps1, two, aW, prec);
    L->psi1 = ub(ps1);
    for (int k = 1; k <= 2; k++)
    {
        arb_mul_ui(r, be, k, prec);
        arb_add(x, aW, r, prec);
        arb_gamma(m, x, prec); arb_gamma(t, aW, prec); arb_div(m, m, t, prec);   /* m_r */
        arb_digamma(l, x, prec);
        arb_hurwitz_zeta(lp, two, x, prec);
        /* E Y^r log^2 Y = m (l^2 + lp) */
        arb_t lg2, L2; arb_init(lg2); arb_init(L2);
        arb_sqr(t, l, prec); arb_add(lg2, t, lp, prec);                /* l^2 + lp */
        arb_sub(t, l, ps0, prec); arb_sqr(t, t, prec); arb_add(L2, t, lp, prec);  /* (l - psi0)^2 + lp */
        double sf = 1 + 1e-14;   /* covers double rounding below */
        double Elog2 = ub(m) * ub(lg2) * sf;
        double Eabslog = ub(m) * sqrt(ub(lg2)) * sf;
        double EabsL = ub(m) * sqrt(ub(L2)) * sf;
        double ElogL = ub(m) * sqrt(ub(lg2) * ub(L2)) * sf;
        double EL2m = ub(m) * (ub(L2) + L->psi1) * sf;
        if (k == 1) { L->eb_abslog = Eabslog; L->eb_log2 = Elog2; L->eb_logL = ElogL; }
        else { L->e2_L = EabsL; L->e2_abslog = Eabslog; L->e2_log2 = Elog2; L->e2_logL = ElogL; L->e2_L2m = EL2m; }
        arb_clear(lg2); arb_clear(L2);
    }
    L->A1 = (L->e2_L / 2 + L->e2_abslog) * (1 + 1e-12);
    L->A2 = (2 * L->e2_log2 + 2 * L->e2_logL + L->e2_L2m / 2) * (1 + 1e-12);
    /* f_max = (1/(2 beta Gamma(alpha))) (1-2beta)^{1-2beta} e^{-(1-2beta)} */
    arb_mul_2exp_si(t, be, 1); arb_sub_ui(x, t, 1, prec); arb_neg(x, x);   /* 1 - 2 beta */
    arb_log(t, x, prec); arb_mul(t, t, x, prec); arb_sub(t, t, x, prec); arb_exp(t, t, prec);
    arb_gamma(u, aW, prec); arb_mul(u, u, be, prec); arb_mul_2exp_si(u, u, 1);
    arb_div(t, t, u, prec);
    arb_mul_2exp_si(t, t, 2);
    L->D = ub(t);
    arb_clear(be); arb_clear(r); arb_clear(m); arb_clear(l); arb_clear(lp); arb_clear(ps0); arb_clear(ps1);
    arb_clear(t); arb_clear(u); arb_clear(two); arb_clear(x);
}

/* upper bounds of Lambda_1(u), Lambda_2(u) (sup over the window), nondecreasing in u.
   The constants of lam_init are upper bounds (ub of Arb balls, products and sums of numbers >= 0 with at most 4
   roundings and a factor (1 + 1e-14) or (1 + 1e-12)); here each argument of fmin has at most 4 roundings, the sum one
   more, and the factor (1 + 1e-12) covers them. */
static double Lam1(const lam_t * L, double u)
{
    double a = fmin(u * u / 2 * L->e2_L, 2 * sqrt(L->psi1));
    double b = fmin(u * u * L->e2_abslog, u * L->eb_abslog);
    return (a + b) * (1 + 1e-12);
}
static double Lam2(const lam_t * L, double u)
{
    double a = fmin(2 * u * u * L->e2_log2, u * u * L->e2_log2 + u * L->eb_log2);
    double b = 2 * fmin(u * u * L->e2_logL, u * L->eb_logL);
    double c = fmin(u * u / 2 * L->e2_L2m, 4 * L->psi1);
    return (a + b + c) * (1 + 1e-12);
}

/* sup over the window of |d^2/d alpha^2 int_0^U2 (1 - |phi|^s)/u^2 du| */

static double cell_phi(double a);   /* sup_W |phi| on [a, a + 0.01], from the endpoint data */

/* ------------------------------------------------------------------ derivative bounds of g on [0, Phi] */

/* sup_{0 < y <= Phi} y^m |log y|^j  (0 < Phi <= 1, m > 0, j >= 0), up to a relative error below 4e-14, which the
   factor (1 + 1e-12) of gder covers: pow(Phi, m) is one rounding (pow_up: or 1e-250 if smaller), pow(-log Phi, j) at
   most j + 3 <= 7 with the product, pow(j/(M_E m), j) at most 3j + 1 <= 13 (j <= 4). The peak is at t = -log y = j/m,
   and -log of the computed peak pk is within a relative u (1 + m/j) <= 40u of j/m (m <= 35: s <= 36 where k >= 1);
   so where the branch is decided wrongly, -log Phi is that close to j/m, and there log(y^m |log y|^j) = j log t - m t
   is below its maximum by at most (j/2)(40u)^2 < 1e-28. */
static double Psup(double m, int j, double Phi)
{
    if (Phi <= 0) return 0;
    if (j == 0) return pow_up(Phi, m);
    double pk = exp(-j / m);
    if (Phi <= pk) return pow_up(Phi, m) * pow(-log(Phi), j);
    return pow(j / (M_E * m), j);
}

/* d1 >= sup |g'|, d2 >= sup |g''| over y in [0, Phi]; k = 0: g = 1 - y^s, k >= 1: g = y^s log^k y (s > 2) */
static void gder(double * d1, double * d2, int k, double s, double Phi)
{
    /* upper bounds, given an upper bound Phi of |phi|: d1, d2 are nondecreasing in Phi; s - 1, s - 2 are exact (s is a
       grid point); the relative errors are below 4e-14 for each Psup and 5 roundings for the products and sums, and the
       factor (1 + 1e-12) covers them */
    if (Phi > 1) Phi = 1;
    if (k == 0)
    {
        *d1 = s * pow_up(Phi, s - 1);
        *d2 = s * (s - 1) * pow_up(Phi, s - 2);
    }
    else
    {
        *d1 = s * Psup(s - 1, k, Phi) + k * Psup(s - 1, k - 1, Phi);
        *d2 = s * (s - 1) * Psup(s - 2, k, Phi) + k * (2 * s - 1) * Psup(s - 2, k - 1, Phi)
              + (k >= 2 ? k * (k - 1) * Psup(s - 2, k - 2, Phi) : 0);
    }
    *d1 *= 1 + 1e-12; *d2 *= 1 + 1e-12;
}

/* sup over the window of |d^2/d alpha^2 int_0^U2 g(|phi|)/u^2 du| */
static double Mk_bound(const lam_t * L, int k, double s, double U2)
{
    double du = 0.01, sum = 0, d1, d2;
    /* first cell [0, du]: Lambda_k <= A_k u^2, Phi <= 1 */
    gder(&d1, &d2, k, s, 1.0);
    sum += du * (d2 * L->A1 * L->A1 * du * du + d1 * L->A2);
    /* the cells [a, b], b = fl(a + du) and the next a = fl(a + du) = b, share their ends; their width b - a is du up
       to a relative 30u/du < 4e-13. Each term has at most 7 roundings after gder, the sum of at most 3000 terms >= 0 a
       relative error below 3.4e-13, and the factor (1 + 1e-9) covers all of them. */
    double a;
    for (a = du; a < U2 - 1e-12; a += du)
    {
        double b = a + du;
        double Phi = fmin(1.0, fmin(L->D / a * (1 + 1e-15), cell_phi(a)));   /* upper bounds of |phi| on [a, b] */
        double l1 = Lam1(L, b), l2 = Lam2(L, b);
        gder(&d1, &d2, k, s, Phi);
        sum += du * (d2 * l1 * l1 + d1 * l2) / (a * a);
    }
    if (!(a >= U2)) { fprintf(stderr, "Mk_bound: the cells end below U2\n"); exit(1); }   /* they cover [0, U2] */
    return sum * (1 + 1e-9);
}

/* width of the enclosure of the part over [U2, inf); upper bounds: the rounding of D/U2 (k/M_E) enters with the power
   s <= 60 (k <= 4), a relative 7e-15, and the other operations at most 5 roundings */
static double tail_width(const lam_t * L, int k, double s, double U2)
{
    if (k == 0) return pow_up(L->D / U2, s) / ((s + 1) * U2) * (1 + 1e-12);
    return pow(k / M_E, k) * pow(L->D, s - 1) / (s * pow(U2, s)) * (1 + 1e-12);
}
/* ------------------------------------------------------------------ endpoint data */

#define NCELL 20000
#define CW 0.002      /* cells [0.2 + i CW, 0.2 + (i+1) CW] for sup |phi| */
#define C0 0.2

typedef struct
{
    phi_ctx_t ctx[2];
    double phisup[NCELL];  /* max_k sup_{cell} |phi_{q_k}| + h^2/8 Lambda_2(cell end) */
    double phimin[NCELL];  /* min_k inf_{cell} phi_{q_k} - h^2/8 Lambda_2(cell end) <= phi_q on the cell */
    double phimax[NCELL];  /* max_k sup_{cell} phi_{q_k} + h^2/8 Lambda_2(cell end) >= phi_q on the cell, q in the window */
    double b1[NCELL];      /* >= |v phi'(v)|/2 on the cell, for every q in the window (q-ball context) */
    double b2[NCELL];      /* >= |v^2 phi''(v) - v phi'(v)|/4 on the cell, likewise */
    double nlo[NCELL];     /* <= N(v) = psi_1^2 - psi_2 phi on the cell (psi_1 = v phi'/2, psi_2 = (v^2 phi'' - v phi')/4) */
    double nhi[NCELL];     /* >= N(v) on the cell */
    double klo[NCELL];     /* <= K(v) = N(v)/(v^4 phi^2) on the cell (-1e300 if phi may vanish there) */
    double khi[NCELL];     /* >= K(v) on the cell (1e300 if phi may vanish there) */
} endp_t;

/* x = [a, b] */
static void set_iv(arb_t x, double a, double b, slong prec)
{
    arf_t l, u; arf_init(l); arf_init(u);
    arf_set_d(l, a); arf_set_d(u, b);
    arb_set_interval_arf(x, l, u, prec);
    arf_clear(l); arf_clear(u);
}

static void endp_init(endp_t * E, const window_t * W, const lam_t * L)
{
    for (int k = 0; k < 2; k++)
        phi_ctx_init(E->ctx[k], W->q[k], 60.0, 0.5, 0.4, 24, 128);
    acb_t z, f; acb_init(z); acb_init(f);
    arb_t m; arb_init(m);
    for (int i = 0; i < NCELL; i++)
    {
        /* the cell, widened by a relative 1e-12 so that consecutive cells overlap: the end x = fl(C0 + fl(i CW)) of one
           cell is computed by the same operations as the start of the next, and a = fl(x (1 - 1e-12)) < x < b. The
           index arithmetic elsewhere ((v - C0)/CW, x_i - (C0 + i CW)) errs by less than 1e-11 cells, far below the
           margins it is given (1e-6 cell or one extra cell, and the widening, at least 1e-10 cell). */
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        double mx = 0, px = -1e300, pn = 1e300;
        for (int k = 0; k < 2; k++)
        {
            set_iv(acb_realref(z), a, b, PREC);
            arb_zero(acb_imagref(z));
            if (!phi_eval(f, z, E->ctx[k], PREC)) { mx = 1e9; px = 1e9; pn = -1e9; break; }
            acb_abs(m, f, PREC);
            mx = fmax(mx, ub(m));
            px = fmax(px, ub(acb_realref(f)));
            pn = fmin(pn, lb(acb_realref(f)));
        }
        /* ie >= h^2/8 Lambda_2(b) (two roundings); phisup: one rounding of a sum of numbers >= 0 and one of the factor;
           phimax, phimin: one rounding of the sum or difference, then up, dn */
        double ie = W->h2over8 * Lam2(L, b) * (1 + 1e-12);
        E->phisup[i] = (mx + ie) * (1 + 1e-15);
        E->phimax[i] = px + ie;
        E->phimax[i] += 1e-15 * fabs(E->phimax[i]);
        E->phimin[i] = pn - ie;
        E->phimin[i] -= 1e-15 * fabs(E->phimin[i]);
    }
    /* derivative bounds from a context for the whole q-interval of the window */
    {
        phi_ctx_t cb;
        phi_ctx_init_ball(cb, W->q[0], W->q[1], C0 + NCELL * CW + 5.0, 0.5, 0.4, 24, PREC);
        acb_t f0, f1, f2; acb_init(f0); acb_init(f1); acb_init(f2);
        arb_t v, t1, t2, nn; arb_init(v); arb_init(t1); arb_init(t2); arb_init(nn);
        for (int i = 0; i < NCELL; i++)
        {
            double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
            set_iv(acb_realref(z), a, b, PREC);
            arb_zero(acb_imagref(z));
            set_iv(v, a, b, PREC);
            E->nlo[i] = -1e300; E->nhi[i] = 1e300;
            if (!phi_eval_d(f1, z, 1, cb, PREC) || !phi_eval_d(f2, z, 2, cb, PREC)) { E->b1[i] = E->b2[i] = 1e9; continue; }
            /* b1 = |v phi'|/2, b2 = |v^2 phi'' - v phi'|/4 (real parts; phi', phi'' are real on the real axis) */
            arb_mul(t1, v, acb_realref(f1), PREC);
            arb_mul(t2, v, v, PREC); arb_mul(t2, t2, acb_realref(f2), PREC); arb_sub(t2, t2, t1, PREC);
            /* N = (t1^2 - t2 phi)/4, directly on the cell and in the mean-value form N(m) + (v - m) N'(cell), m the midpoint
               (the direct form loses everything to cancellation at small v: t2 = O(v^4) is a difference of O(v^2) terms) */
            if (phi_eval(f0, z, cb, PREC))
            {
                arb_sqr(nn, t1, PREC); arb_submul(nn, t2, acb_realref(f0), PREC); arb_mul_2exp_si(nn, nn, -2);
                double l1 = lb(nn), h1 = ub(nn);
                acb_t zm, g0, g1, g2, f3; acb_init(zm); acb_init(g0); acb_init(g1); acb_init(g2); acb_init(f3);
                arb_t mv, s1, s2, p1, p1d, p2, p2d, nd, dv;
                arb_init(mv); arb_init(s1); arb_init(s2); arb_init(p1); arb_init(p1d); arb_init(p2); arb_init(p2d); arb_init(nd); arb_init(dv);
                double mid = C0 + (i + 0.5) * CW;
                arb_set_d(mv, mid);
                acb_set_arb(zm, mv);
                if (phi_eval(g0, zm, cb, PREC) && phi_eval_d(g1, zm, 1, cb, PREC) && phi_eval_d(g2, zm, 2, cb, PREC)
                    && phi_eval_d(f3, z, 3, cb, PREC))
                {
                    /* N(m) */
                    arb_mul(s1, mv, acb_realref(g1), PREC);                                   /* m phi'(m) */
                    arb_mul(s2, mv, mv, PREC); arb_mul(s2, s2, acb_realref(g2), PREC); arb_sub(s2, s2, s1, PREC);
                    arb_sqr(p1, s1, PREC); arb_submul(p1, s2, acb_realref(g0), PREC); arb_mul_2exp_si(p1, p1, -2);
                    /* N' on the cell: 2 psi1 psi1' - psi2' phi - psi2 phi' */
                    arb_mul_2exp_si(p2, t1, -1);                                              /* psi1 = t1/2 */
                    arb_mul(p1d, v, acb_realref(f2), PREC); arb_add(p1d, p1d, acb_realref(f1), PREC); arb_mul_2exp_si(p1d, p1d, -1);
                    arb_mul(nd, p2, p1d, PREC); arb_mul_2exp_si(nd, nd, 1);                   /* 2 psi1 psi1' */
                    arb_mul(p2d, v, v, PREC); arb_mul(p2d, p2d, acb_realref(f3), PREC);
                    arb_addmul(p2d, v, acb_realref(f2), PREC); arb_sub(p2d, p2d, acb_realref(f1), PREC);
                    arb_mul_2exp_si(p2d, p2d, -2);                                            /* psi2' */
                    arb_submul(nd, p2d, acb_realref(f0), PREC);
                    arb_mul_2exp_si(p2, t2, -2);                                              /* psi2 = t2/4 */
                    arb_submul(nd, p2, acb_realref(f1), PREC);
                    arb_sub(dv, v, mv, PREC);
                    arb_addmul(p1, dv, nd, PREC);
                    l1 = fmax(l1, lb(p1)); h1 = fmin(h1, ub(p1));
                }
                E->nlo[i] = l1; E->nhi[i] = h1;
                acb_clear(zm); acb_clear(g0); acb_clear(g1); acb_clear(g2); acb_clear(f3);
                arb_clear(mv); arb_clear(s1); arb_clear(s2); arb_clear(p1); arb_clear(p1d); arb_clear(p2); arb_clear(p2d); arb_clear(nd); arb_clear(dv);
            }
            arb_abs(t1, t1); arb_abs(t2, t2);
            E->b1[i] = ub(t1) / 2 * (1 + 1e-15);
            E->b2[i] = ub(t2) / 4 * (1 + 1e-15);
        }
        acb_clear(f0); acb_clear(f1); acb_clear(f2); arb_clear(v); arb_clear(t1); arb_clear(t2); arb_clear(nn);
        phi_ctx_clear(cb);
    }
    /* K = N/(v^4 phi^2) on each cell, with |phi| <= phisup and |phi| >= fm (fm = 0 if phi may vanish on the cell).
       The quotients have at most 8 roundings; the factors (1 -+ 1e-12) move them toward 0 when the bound is lower
       (upper) and nl >= 0 (nh <= 0), and away from 0 otherwise. */
    for (int i = 0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        double fm = E->phimin[i] > 0 ? E->phimin[i] : E->phimax[i] < 0 ? -E->phimax[i] : 0;
        double fs = E->phisup[i];
        double a4 = a * a * a * a, b4 = b * b * b * b;
        double nl = E->nlo[i], nh = E->nhi[i];
        if (nl >= 0) E->klo[i] = nl / (b4 * fs * fs) * (1 - 1e-12);
        else E->klo[i] = fm > 0 && nl > -1e299 ? nl / (a4 * fm * fm) * (1 + 1e-12) : -1e300;
        if (nh <= 0) E->khi[i] = nh / (b4 * fs * fs) * (1 - 1e-12);
        else E->khi[i] = fm > 0 && nh < 1e299 ? nh / (a4 * fm * fm) * (1 + 1e-12) : 1e300;
    }
    acb_clear(z); acb_clear(f); arb_clear(m);
}

static const endp_t * EG = NULL;
static double cell_phi(double a)
{
    if (!EG) return 1.0;
    /* one extra cell on each side absorbs the rounding of the indices */
    int i0 = (int) floor((a - C0) / CW) - 1, i1 = (int) ceil((a + 0.01 - C0) / CW) + 1;
    if (i0 < 0) return 1.0;
    if (i1 > NCELL) return 1.0;
    double mx = 0;
    for (int i = i0; i < i1; i++) mx = fmax(mx, EG->phisup[i]);
    return mx;
}


/* ------------------------------------------------------------------ main */

#define NGMAX 400
#define SMAX 60.0
#define DS 0.25        /* convexity cells */
#define U2 30.0
#define S20 20.0       /* F is convex on [20, inf) with s^3 F'' >= CL for q in [4/3, 1.9] (prop:large-F(a)) */
#define CL 0.01371     /* lower bound for c(q) of prop:large-F(a) (numLargeCmin, results/rig/largeN_summary.txt);
                          check_CL verifies it on the window */

/* CL must be at most the constant c of prop:large-F(a), s^3 F''(s) >= c for s >= s1, for every q in the window, and
   s1 <= S20. The values of c are those of largeN.py, one record per window of exponents in LARGEN_JSON ("c": a lower
   bound rounded down to a double and printed by repr, which reads back as that double; "ok": the checks of cvxL
   passed), and s1 those of the rS log that largeN.py read (RS_LOG). The records whose windows meet [q0, q1] must
   cover [q0, q1], be ok and have s1 <= 20 and CL <= c. The decimal c is read exactly and cd is a double below it;
   the double c of largeN.py is within a relative u of the decimal, so CL <= cd (1 - 1e-15) implies CL <= c. The paths
   are relative to code/rig, where the drivers run rT. */
#define LARGEN_JSON "../../results/rig/largeN_26.json"
#define RS_LOG "../../results/rig/rS_26.log"
#define NREC 4096

/* the text of line after key, up to (not including) the first character of stop; NULL if absent or too long */
static const char * after_key(const char * line, const char * key, const char * stop, char * buf, size_t n)
{
    const char * p = strstr(line, key);
    if (!p) return NULL;
    p += strlen(key);
    size_t k = strcspn(p, stop);
    if (k == 0 || k >= n || !p[k]) return NULL;
    memcpy(buf, p, k); buf[k] = 0;
    return p + k;
}

static void cl_fail(const char * msg) { fprintf(stderr, "check_CL: %s\n", msg); exit(1); }

/* checks the records of one file whose windows [a, b] meet [q0, q1] (c or s1, as above), then that they cover
   [q0, q1] */
static void cl_scan(const char * path, int json, const fmpq_t q0, const fmpq_t q1)
{
    FILE * fp = fopen(path, "r");
    if (!fp) cl_fail(path);
    static char line[1 << 16];
    fmpq * A = _fmpq_vec_init(NREC), * B = _fmpq_vec_init(NREC);
    fmpq_t a, b, v, lim; fmpq_init(a); fmpq_init(b); fmpq_init(v); fmpq_init(lim);
    int m = 0;
    while (fgets(line, sizeof line, fp))
    {
        char sa[64], sb[64], sv[64];
        /* {"q": ["a", "b"], ... (largeN) or RESULT q=[a,b] ... (rS) */
        const char * p = json ? after_key(line, "{\"q\": [\"", "\"", sa, sizeof sa)
                              : after_key(line, "RESULT q=[", ",", sa, sizeof sa);
        if (p) p = json ? after_key(p, "\", \"", "\"", sb, sizeof sb) : after_key(p, ",", "]", sb, sizeof sb);
        if (!p) continue;
        parse_dec(a, sa); parse_dec(b, sb);
        if (fmpq_cmp(a, q1) > 0 || fmpq_cmp(b, q0) < 0) continue;
        if (m >= NREC) cl_fail("too many records");
        fmpq_set(A + m, a); fmpq_set(B + m, b); m++;
        if (json)
        {
            /* "c": a plain decimal (repr of a double >= 1e-4), and "ok": true */
            if (!strstr(line, "\"ok\": true")) cl_fail("record not ok");
            if (!after_key(line, "\"c\": ", ",}", sv, sizeof sv) || strspn(sv, "0123456789.") != strlen(sv))
                cl_fail("no plain decimal c");
            parse_dec(v, sv);
            arb_t t; arb_init(t);
            arb_set_fmpq(t, v, PREC);
            double cd = lb(t);
            arb_clear(t);
            if (!(CL <= cd * (1 - 1e-15))) cl_fail("CL > c");
        }
        else
        {
            if (!after_key(line, " s1=", " ", sv, sizeof sv) || strspn(sv, "0123456789./") != strlen(sv))
                cl_fail("no s1");
            size_t ll = strcspn(line, "\r\n");                     /* the record must end in the verdict OK */
            if (ll < 3 || strncmp(line + ll - 3, " OK", 3)) cl_fail("rS record not OK");
            parse_dec(v, sv);
            fmpq_set_si(lim, (slong) S20, 1);
            if (fmpq_cmp(v, lim) > 0) cl_fail("s1 > 20");
        }
    }
    fclose(fp);
    /* sort by the left ends, then the windows must chain from below q0 to above q1 */
    for (int i = 1; i < m; i++)
        for (int j = i; j > 0 && fmpq_cmp(A + j - 1, A + j) > 0; j--)
        {
            fmpq_swap(A + j - 1, A + j); fmpq_swap(B + j - 1, B + j);
        }
    if (m == 0 || fmpq_cmp(A, q0) > 0) cl_fail("window not covered");
    fmpq_set(v, B);
    for (int i = 1; i < m; i++)
    {
        if (fmpq_cmp(A + i, v) > 0) cl_fail("gap in the records");
        if (fmpq_cmp(B + i, v) > 0) fmpq_set(v, B + i);
    }
    if (fmpq_cmp(v, q1) < 0) cl_fail("window not covered");
    _fmpq_vec_clear(A, NREC); _fmpq_vec_clear(B, NREC);
    fmpq_clear(a); fmpq_clear(b); fmpq_clear(v); fmpq_clear(lim);
}

static void check_CL(const fmpq_t q0, const fmpq_t q1)
{
    cl_scan(LARGEN_JSON, 1, q0, q1);
    cl_scan(RS_LOG, 0, q0, q1);
}
static const double ALIST[] = {0.50, 0.52, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60, 0.61, 0.62, 0.63, 0.64, 0.66, 0.68, 0.70};
#define NA ((int) (sizeof(ALIST) / sizeof(ALIST[0])))

static double SG[NGMAX];      /* the s-grid */
static int NG = 0;
static arb_t GE[2][NGMAX];    /* G at the grid points, at the two endpoints */
static double EG_[NGMAX];     /* interpolation error of G at the grid points */

/* sparse table for range maxima of the capped table values min(1, phisup_i, D/a_i) */
#define LOGN 16
static double *SPT[LOGN];
static void spt_build(const endp_t * E, const lam_t * L)
{
    SPT[0] = malloc(NCELL * sizeof(double));
    for (int i = 0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12);
        SPT[0][i] = fmin(1.0, fmin(E->phisup[i], L->D / a * (1 + 1e-15)));   /* upper bounds of |phi| on the cell */
    }
    for (int k = 1; k < LOGN; k++)
    {
        SPT[k] = malloc(NCELL * sizeof(double));
        for (int i = 0; i < NCELL; i++)
        {
            int j = i + (1 << (k - 1));
            SPT[k][i] = j < NCELL ? fmax(SPT[k - 1][i], SPT[k - 1][j]) : SPT[k - 1][i];
        }
    }
}
/* max over the cells j0 <= j < j1 */
static double spt_max(int j0, int j1)
{
    if (j1 <= j0) return 0;
    int len = j1 - j0, k = 0;
    while ((2 << k) <= len) k++;
    return fmax(SPT[k][j0], SPT[k][j1 - (1 << k)]);
}
/* the same for other cell arrays */
typedef struct { double * T[LOGN]; } spt_t;
static void spt_make(spt_t * S, const double * base)
{
    S->T[0] = malloc(NCELL * sizeof(double));
    memcpy(S->T[0], base, NCELL * sizeof(double));
    for (int k = 1; k < LOGN; k++)
    {
        S->T[k] = malloc(NCELL * sizeof(double));
        for (int i = 0; i < NCELL; i++)
        {
            int j = i + (1 << (k - 1));
            S->T[k][i] = j < NCELL ? fmax(S->T[k - 1][i], S->T[k - 1][j]) : S->T[k - 1][i];
        }
    }
}
static double spt_get(const spt_t * S, int j0, int j1)
{
    int len = j1 - j0, k = 0;
    while ((2 << k) <= len) k++;
    return fmax(S->T[k][j0], S->T[k][j1 - (1 << k)]);
}
static spt_t SPM, SB1, SB2;

/* odd n: delta >= delta_n and H >= H_n(eps), as in rD.c, with phi >= 0 on [0, u0], u0 = (2/m2_hi)^{1/2}
   (lem:envelope: 0 <= phi(u) <= exp(-m2 u^2/2) for u <= (2/m2)^{1/2}).
   Error budget of delta_bound, H_bound, H_new and HE_log (upper bounds; sums of numbers >= 0): the table values are
   upper bounds; the cell of u0 is the first one, as the index errs by less than 1e-11 cell and the cells are widened
   by more (see endp_init); 1/a - 1/b, with a, b <= 40.2 and b - a >= CW, has a relative error below
   2u (40.2/CW + 1) < 5e-12, b - a is exact (Sterbenz); powers of upper bounds use pow_up and are raised to FL; each
   term has besides at most 8 roundings, and the rounding of D/U, D/sl or D/T enters with the power n <= 30; the sums
   of at most 20000 terms add a relative 2.3e-12; the final factors (1 + 1e-9) cover all of these and the roundings
   of the factors in front (4/M_PI is above 4/pi; (n/(1-eps))^2 uses om_lo). */
static double delta_bound(const lam_t * L, int n, double u0)
{
    int i0 = (int) floor((u0 - C0) / CW);
    double dsum = 0;
    for (int i = i0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        dsum += up_fl(pow_up(SPT[0][i], n)) * (1 / a - 1 / b);
    }
    double U = C0 + NCELL * CW;
    dsum += pow(L->D / U, n) / ((n + 1) * U);
    return 4 / (M_PI * sqrt((double) n)) * dsum * (1 + 1e-9);
}
static double H_bound(const lam_t * L, int n, double eps, double u0, double m2_hi)
{
    int i0 = (int) floor((u0 - C0) / CW);
    double U = C0 + NCELL * CW;
    double sl = sqrt(om_lo(eps)) * (1 - 1e-15), su = sqrt(op_hi(eps)) * (1 + 1e-15);
    double hsum = 0, T = 0;
    double k1 = su * su * m2_hi / 4 * (1 + 1e-12), k2 = su * sqrt(m2_hi) / 4 * (1 + 1e-12);
    for (int i = i0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        if (su * b >= U - 2 * CW) { T = a; break; }
        int j0 = (int) floor((sl * a - C0) / CW) - 1, j1 = (int) ceil((su * b - C0) / CW) + 1;
        if (j0 < 0) return INFINITY;
        if (j1 > NCELL) j1 = NCELL;
        double M = spt_max(j0, j1);
        hsum += (b - a) * ((k1 + k2 / a) * up_fl(pow_up(M, n - 1)) + (n - 1) * k1 * up_fl(pow_up(M, n - 2)));
    }
    if (!(T > 1)) return INFINITY;
    double Dp = L->D / sl * (1 + 1e-15);
    if (!(Dp / T < 1)) return INFINITY;
    double K = (k1 + k2 / T) + (n - 1) * k1;
    hsum += K * pow(Dp, n - 2) / ((n - 3) * pow(T, n - 3));
    return 4 / M_PI * pow(n / om_lo(eps), 2) / sqrt((double) n) * hsum * (1 + 1e-9);
}

/* H_n(eps) again, using the derivative bounds b1, b2 of the cells and, where phi < 0 on all of V_t (phimax < 0),
   the log-convexity form: there -P_z(u) = prod_j |phi(v_j)| = exp(sum_j h(z_j)), h(x) = log|phi(sqrt(n x) t)|, and
   D^2 exp(sum h)[w,w] = exp(sum h) ((sum h'_j w_j)^2 + sum h''_j w_j^2) >= -M^n K |w|^2 with
   K = (n/(1-eps))^2 sup_{V_t} (psi_1^2 - psi_2 phi)/phi^2 <= (n/(1-eps))^2 (B1^2 + B2 M)/theta^2, theta = -max phi.
   Elsewhere the bound of H_bound with B1, B2 in place of the crude derivative bounds. */
static double H_new(const lam_t * L, int n, double eps, double u0, double m2_hi, int * ncert)
{
    int i0 = (int) floor((u0 - C0) / CW);
    double U = C0 + NCELL * CW;
    double sl = sqrt(om_lo(eps)) * (1 - 1e-15), su = sqrt(op_hi(eps)) * (1 + 1e-15);
    double hc = 0, hn = 0, T = 0;
    double k1 = su * su * m2_hi / 4 * (1 + 1e-12), k2 = su * sqrt(m2_hi) / 4 * (1 + 1e-12);
    int nc = 0;
    for (int i = i0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        if (su * b >= U - 2 * CW) { T = a; break; }
        int j0 = (int) floor((sl * a - C0) / CW) - 1, j1 = (int) ceil((su * b - C0) / CW) + 1;
        if (j0 < 0) return INFINITY;
        if (j1 > NCELL) j1 = NCELL;
        double M = spt_max(j0, j1), B1 = spt_get(&SB1, j0, j1), B2 = spt_get(&SB2, j0, j1), PM = spt_get(&SPM, j0, j1);
        double wgt = (1 / a - 1 / b) * (1 + 1e-12);
        if (EG->phimin[i] >= 0) continue;   /* t not in U_- = {phi < 0} */
        B1 = up_fl(B1); B2 = up_fl(B2);
        /* valid on every cell */
        double gen = (B2 * up_fl(pow_up(M, n - 1)) + (n - 1) * B1 * B1 * up_fl(pow_up(M, n - 2))) * wgt;
        if (PM < -FL)
        {
            double th = -PM;
            double lg = up_fl(pow_up(M, n)) * (B1 * B1 + B2 * M) / (th * th) * wgt;
            if (lg < gen) { hc += lg; nc++; } else hn += gen;
        }
        else hn += gen;
    }
    if (!(T > 1)) return INFINITY;
    double Dp = L->D / sl * (1 + 1e-15);
    if (!(Dp / T < 1)) return INFINITY;
    double K = (k1 + k2 / T) + (n - 1) * k1;
    hn += K * pow(Dp, n - 2) / ((n - 3) * pow(T, n - 3));
    if (ncert) *ncert = nc;
    return 4 / M_PI * pow(n / om_lo(eps), 2) / sqrt((double) n) * (hc + hn) * (1 + 1e-9);
}

/* pointwise log bound on Box(eps): Hlog and E with
     Phi(x) - Phi(x_d) >= G(x) - E - (|w|^2/2) Hlog.
   (P_x)_- >= 1_{U'} prod_j |phi(v_j)| with U' the t-cells (in U_-) where phi < 0 on all of V_t; there
   prod_j |phi(v_j)| = exp(sum_j h(x_j)) >= |phi(t)|^n exp(-K |w|^2/2) >= |phi(t)|^n (1 - K|w|^2/2) (h as in H_new, with
   h'' >= -K on [1/n, x_j], and sum_j w_j = 0). Cells with K r2/2 > 1 are left out of U' (r2: the smallest |w|^2 of the shell). E bounds the part of
   delta_n = (4/(pi sqrt n)) int_{U_-} |phi|^n dt/t^2 outside U'. */
static void HE_log(const lam_t * L, int n, double eps, double r2, double u0, double * Hl, double * Ee)
{
    int i0 = (int) floor((u0 - C0) / CW);
    double U = C0 + NCELL * CW;
    double sl = sqrt(om_lo(eps)) * (1 - 1e-15), su = sqrt(op_hi(eps)) * (1 + 1e-15);
    double fac = pow(n / om_lo(eps), 2) * (1 + 1e-12);
    double h = 0, e = 0, T = 0;
    *Hl = *Ee = INFINITY;
    for (int i = i0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        if (su * b >= U - 2 * CW) { T = a; break; }
        if (EG->phimin[i] >= 0) continue;   /* not in U_- */
        double ptn = up_fl(pow_up(SPT[0][i], n)) * (1 / a - 1 / b) * (1 + 1e-12);
        int j0 = (int) floor((sl * a - C0) / CW) - 1, j1 = (int) ceil((su * b - C0) / CW) + 1;
        if (j0 < 0) return;
        if (j1 > NCELL) j1 = NCELL;
        double PM = spt_get(&SPM, j0, j1);
        /* the choice of U' (K r2/2 <= 1) is heuristic: the bound holds for any set of cells where phi < 0 on V_t */
        if (PM < -FL)
        {
            double th = -PM, M = spt_max(j0, j1), B1 = up_fl(spt_get(&SB1, j0, j1)), B2 = up_fl(spt_get(&SB2, j0, j1));
            double K = fac * (B1 * B1 + B2 * M) / (th * th) * (1 + 1e-12);
            if (K * r2 / 2 <= 1) { h += ptn * K; continue; }
        }
        e += ptn;
    }
    if (!(T > 1)) return;
    if (!(L->D / T < 1)) return;
    e += pow(L->D / T, n) / ((n + 1) * T) * (1 + 1e-12);
    double cst = 4 / (M_PI * sqrt((double) n)) * (1 + 1e-9);
    *Hl = h * cst; *Ee = e * cst;
}

/* ------------------------------------------------------------------ odd n: direct log-concavity comparison (LCC)

   On Box(eps) = {x : |n x_j - 1| <= eps for all j}, w = x - x_d, r = |w|^2:
     Phi(x) - Phi(x_d) = (2/(pi sqrt n)) int_0^inf (P_d(u) - P_x(u)) du/u^2,  P_x(u) = prod_j phi(u sqrt(n x_j)), P_d = phi^n,
   and every v_j = u sqrt(n x_j) lies in V(u) = [u sqrt(1-eps), u sqrt(1+eps)]. Where phi has no zero on V(u),
   h(x) = log|phi(u sqrt(n x))| has -h''(x) = n^2 u^4 K(v), K = (psi_1^2 - psi_2 phi)/(v^4 phi^2), and since sum_j w_j = 0,
   sum_j h(x_j) - n h(1/n) = (1/2) sum_j h''(xi_j) w_j^2 (Taylor with Lagrange remainder). Hence, per u-cell [ua, ub]:
     POS   (phi > 0 on V):  P_d - P_x >= P_d (1 - exp(-mu r/2)),     mu = n^2 u^4 min_V K;
     LOBE  (phi < 0 on V, n odd):  P_d - P_x = |P_d| (exp(sum h - n h(1/n)) - 1) >= -|P_d| (1 - exp(-K r/2)),  K = n^2 u^4 max_V K;
     SMALL (V reaches below the table, v <= vs): K >= ((m2 - v^2 m4/6)^2 - m4/3)/4 >= 0 (from |sinc z - 1| <= z^2/6 and
           |sin z - z cos z| <= |z|^3/3), so P_x <= P_d;
     GENERAL (V meets a zero of phi): the coordinates fall into the classes pre (phi > 0), zero (cells where phi may vanish,
           |phi| <= Z), post (phi < 0, before the second zero cells) and far (|phi| <= L); |P_x| is at most the product of
           the class bounds, where for pre and post, if N = psi_1^2 - psi_2 phi >= 0 on the class (h concave), Jensen gives
           prod_class |phi(v_j)| <= |phi(u sqrt(n Xbar))|^m (Xbar the mean of the m class values x_j). The masses are
           constrained by sum_j x_j = 1 and the class ranges of x_j. P_x can be positive only if some coordinate is in the
           zero or far class or the post count is even; then P_d - P_x >= P_d - max(P_x, 0) >= P_d,lo - Bplus;
     TAIL  (u >= T): |P_d - P_x| <= 2 (D/(u sqrt(1-eps)))^n.
   A shell eps_{k-1} < max_j |n x_j - 1| <= eps_k has eps_{k-1}^2/(n(n-1)) < r <= eps_k^2/n; on each piece [ra, rb] of a
   geometric subdivision, the POS terms are evaluated at ra if mu >= 0 (at rb if mu < 0) and the LOBE terms at rb if K > 0
   (at ra if K <= 0). */
static spt_t SKLO, SKHI, SNLO, SPMIN;   /* max of -klo, khi, -nlo, -phimin */

/* cells covering [v0, v1] */
static int cidx0(double v) { return (int) floor((v - C0) / CW - 1e-6); }
static int cidx1(double v) { int j = (int) ceil((v - C0) / CW + 1e-6); return j > NCELL ? NCELL : j; }
/* log sup|phi| over [v0, v1] from the capped table (0 = log 1 below the table) */
static double lsup(double v0, double v1)
{
    if (v1 < v0) return -INFINITY;
    int j0 = cidx0(v0), j1 = cidx1(v1);
    if (j0 < 0) return 0.0;
    double m = spt_max(j0, j1);
    return m > 0 ? log(m) * (m < 1 ? 1 - 1e-13 : 1 + 1e-13) : -INFINITY;
}
/* N >= 0 on the cells j0 <= j < j1 */
static int ncc(int j0, int j1)
{
    if (j1 <= j0) return 1;
    if (j0 < 0) return 0;
    return -spt_get(&SNLO, j0, j1) >= 0;
}
static int ZIA, ZIB, ZI2;   /* zero cells: [ZIA, ZIB) first zero, ZI2 start of the second zero cells (or NCELL) */

#define LNM 24
typedef struct { double w, g, k; } lterm_t;

/* LOBE cells, secant form. For u in [ua, ub], h(x) = log|phi(u sqrt(n x))| and Delta(w) = h(1/n + w) - h(1/n) - h'(1/n) w:
   sum_j h(x_j) - n h(1/n) = sum_j Delta(w_j) (sum_j w_j = 0), and -2 Delta(w)/w^2 = (2/w^2) int_0^|w| (|w| - s) k(s) ds
   with k(s) = n^2 u^4 K(v(1/n +- s)) (the sign of w), a weighted average of k on [0, |w|] with weight 2(|w| - s)/w^2.
   With [0, eps/n] cut into NWS pieces I_m (K_m >= sup k^+ on I_m from the cell table of K), for |w| in I_M:
     -2 Delta(w)/w^2 <= sum_{m<M} K_m (2 ds/w^2)(|w| - c_m) + K_M (|w| - s_M)^2/w^2,
   each coefficient bounded by its sup over |w| in I_M ((t - c)/t^2 is largest at t = 2c). Returns G >= -2 Delta(w)/w^2 for
   all 0 < |w| <= eps/n and u in [ua, ub], so that prod_j |phi(v_j)| >= |P_d| exp(-G r/2) on Box(eps). */
#define NWS 16
/* Rounding: W >= eps/n (eps within 3u of k/100; factor 1 + 1e-14), and ds = W/16 is exact; the pieces are
   I_m = [m ds, (m + 1) ds] in exact arithmetic. s0 <= m ds and s1 >= (m + 1) ds by the factors (1 -+ 1e-14), so the
   v-ranges cover the exact ones: for side 1, n s0 and n s1 move by more than 9e-15 n s, which exceeds the rounding of
   n s and of the absolute rounding u n s it causes in 1 -+ n s, and the factors (1 -+ 1e-15) cover the other 4
   roundings. Km >= sup k^+ on I_m (khi is an upper bound of K, f4 >= n^2 u^4). The coefficients are computed from
   c, wa, wb (relative errors u): (t - c)/t^2 and ((wb - wa)/wb)^2 change by a relative at most (2M + 2) u + 2u per
   relative u of t, c, wa or wb (t - c >= ds/2, wb - wa = ds), and with the other roundings each term has a relative
   error below 80u, the sum of 16 terms below 100u; the factor (1 + 1e-12) covers them. (t at the clamped maximizer is
   within a relative u of the exact one; at an interior maximum the error is of second order.) */
static double lobe_secant(int n, double ua, double ub, double eps)
{
    double W = eps / n * (1 + 1e-14), ds = W / NWS, best = 0, f4 = (double) n * n * pow(ub, 4) * (1 + 1e-12);
    for (int side = 0; side < 2; side++)
    {
        double Km[NWS];
        for (int m = 0; m < NWS; m++)
        {
            double s0 = m * ds * (1 - 1e-14), s1 = (m + 1) * ds * (1 + 1e-14);
            double v0, v1;
            if (side == 0) { v0 = ua * sqrt(1 + n * s0) * (1 - 1e-15); v1 = ub * sqrt(1 + n * s1) * (1 + 1e-15); }
            else { v0 = ua * sqrt(fmax(0, 1 - n * s1)) * (1 - 1e-15); v1 = ub * sqrt(1 - n * s0) * (1 + 1e-15); }
            int j0 = cidx0(v0), j1 = cidx1(v1);
            if (j0 < 0) return INFINITY;
            double km = spt_get(&SKHI, j0, j1);
            Km[m] = km > 0 ? km * f4 : 0;
        }
        for (int M = 0; M < NWS; M++)
        {
            double wa = M * ds, wb = (M + 1) * ds;
            double tot = Km[M] * (M == 0 ? 1 : (wb - wa) * (wb - wa) / (wb * wb));
            for (int m = 0; m < M; m++)
            {
                double c = (m + 0.5) * ds, t = fmin(fmax(2 * c, wa), wb);
                tot += Km[m] * 2 * ds * (t - c) / (t * t);
            }
            if (tot > best) best = tot;
        }
    }
    return best * (1 + 1e-12);
}

/* one shell: returns the minimum over the r-pieces of the lower bound of (pi sqrt n/2) (Phi(x) - Phi(x_d))
   Error budget. Each cell gives one term w g (1 - e^{-k r/2}) (POS, LOBE; g, k as in lterm_t) or one constant w ell
   (GENERAL), where w is the cell weight int_ua^ub du/u^2 rounded down (positive terms) or up (negative terms), and g, k
   and ell are directed bounds in the direction that makes the term a lower bound: g, k, ell from upper and lower bounds
   of the tables with a factor (1 -+ 1e-12) covering their at most 6 roundings, and with lo_fl/up_fl against underflow.
   The value of each term is computed with at most 4 further roundings and expm1, whose argument -k r/2 carries one
   rounding: its relative error u changes 1 - e^{-y} by a relative at most u (y >= 0) or (1 + |y|) u (y < 0, and
   |y| <= 709.8, else expm1 overflows and the run fails), so the factors (1 -+ 1e-12) on the terms cover all of this.
   The constants and the terms of one r-piece, at most 25000 (asserted), are added by recursive summation, whose
   error is at most 25000 u/(1 - 25000 u) < 2.8e-12 times the sum of their absolute values (Higham, (4.4)); this sum is
   accumulated too, and 3e-12 times it is subtracted (dn: one more rounding). */
#define NTERM 25000
static double lcc_shell(const lam_t * L, int n, double e0, double eps, double m2_lo, double m2_hi, double m4_hi,
                        double A1, double B1, double A2, lterm_t * pos, lterm_t * lob, int verbose_)
{
    const double DU = CW;
    double sl = sqrt(om_lo(eps)) * (1 - 1e-15), su = sqrt(op_hi(eps)) * (1 + 1e-15);
    double xlo = om_lo(eps) / n * (1 - 1e-15), xhi = op_hi(eps) / n * (1 + 1e-15);
    double U = C0 + NCELL * CW;
    int np = 0, nl = 0, ng = 0;
    double cst = 0, cab = 0, egen = 0, hgen = 0;
    int core = e0 <= 0;
    /* SMALL: u in [0, us], us the first multiple of DU with us sl >= C0 + 2 CW (a choice; us sl >= C0 keeps the
       lookups below in the tables) */
    double us = ceil((C0 + 2 * CW) / sl / DU) * DU;
    {
        /* vs >= us sqrt(1 + eps); t <= m2 - v^2 m4/6 for v <= vs; each test is the sign of one subtraction of directed
           bounds (products of upper bounds with at most 4 roundings and a factor (1 + 1e-15)) */
        double vs = us * su;
        double t = dn(m2_lo - vs * vs * m4_hi / 6 * (1 + 1e-15));
        if (!(t > 0 && t * t / 4 * (1 - 1e-15) - m4_hi / 12 * (1 + 1e-15) > 0
              && 1 - m2_hi * vs * vs / 2 * (1 + 1e-15) > 0))
            return -INFINITY;
    }
    double T = 0;
    for (int c = 0;; c++)
    {
        /* both ends computed by the same operations, so that consecutive cells share their ends */
        double ua = us + c * DU, ub = us + (c + 1) * DU;
        double Vlo = ua * sl, Vhi = ub * su;   /* V(u) for u in [ua, ub] lies in [Vlo, Vhi] (sl, su: 3 roundings) */
        if (Vhi >= U - 2 * CW) { T = ua; break; }
        /* int_ua^ub du/u^2 = (ub - ua)/(ua ub); ub - ua is exact (Sterbenz), then 2 roundings */
        double wq = (ub - ua) / (ua * ub), wlo = wq * (1 - 1e-15), whi = wq * (1 + 1e-15);
        int i0 = cidx0(ua), i1 = cidx1(ub);
        double pmin = -spt_get(&SPMIN, i0, i1), pmax = spt_get(&SPM, i0, i1), psup = spt_max(i0, i1);
        int j0 = cidx0(Vlo), j1 = cidx1(Vhi);
        if (Vhi < A1)
        {   /* POS (phi > 0 on V, which contains [ua, ub]); k <= mu = n^2 u^4 min_V K; k >= 0: a term >= 0, g <= P_d;
               k < 0: a term < 0, g >= P_d */
            double kmin = -spt_get(&SKLO, j0, j1);
            if (kmin >= 0) pos[np++] = (lterm_t){wlo, pmin > 0 ? lo_fl(pow_dn(pmin, n)) * (1 - 1e-12) : 0,
                                                 lo_fl((double) n * n * pow(ua, 4) * kmin * (1 - 1e-12))};
            else pos[np++] = (lterm_t){whi, up_fl(pow_up(pmax, n)) * (1 + 1e-12),
                                       -up_fl(-(double) n * n * pow(ub, 4) * kmin * (1 + 1e-12))};
            continue;
        }
        if (Vlo > B1 && Vhi < A2)
        {   /* LOBE (phi < 0 on V); k >= n^2 u^4 max_V K (or the secant bound); k > 0: a term < 0, g >= |P_d|;
               k <= 0: a term >= 0, g <= |P_d| */
            double kmax = spt_get(&SKHI, j0, j1);
            if (kmax > 0)
                lob[nl++] = (lterm_t){whi, up_fl(pow_up(psup, n)) * (1 + 1e-12),
                                      up_fl(fmin((double) n * n * pow(ub, 4) * kmax * (1 + 1e-12),
                                                 lobe_secant(n, ua, ub, eps)))};
            else lob[nl++] = (lterm_t){wlo, -pmax > 0 ? lo_fl(pow_dn(-pmax, n)) * (1 - 1e-12) : 0,
                                       -lo_fl(-(double) n * n * pow(ua, 4) * kmax * (1 - 1e-12))};
            continue;
        }
        /* GENERAL */
        ng++;
        if (core)
        {   /* |P_x - P_d| <= (r/2) (n/(1-eps))^2 (B2 M^{n-1} + (n-1) B1^2 M^{n-2}), M, B1, B2 sups over V */
            double M = spt_max(j0, j1), b1 = up_fl(spt_get(&SB1, j0, j1)), b2 = up_fl(spt_get(&SB2, j0, j1));
            hgen += whi * (b2 * up_fl(pow_up(M, n - 1)) + (n - 1) * b1 * b1 * up_fl(pow_up(M, n - 2)));
            continue;
        }
        /* the x-ranges [plo, phx], ... contain the exact ones: ua2 <= ua^2 (1 - 7.7e-16) and ub2 >= ub^2 (1 + 7.7e-16),
           which exceeds the 3 roundings of A^2/(n u^2); the pieces pe[i], qe[i] share their ends, and the v-ranges
           of the pieces carry 3 roundings and the factors (1 -+ 1e-15). The mass test mlo <= 1 <= mhi (sums of at most
           8 roundings of numbers <= 1 + eps) has the absolute tolerance 1e-12. best: see below. */
        double ua2 = ua * ua * (1 - 1e-15), ub2 = ub * ub * (1 + 1e-15);
        int hp = Vlo < A1, hz = Vhi >= A1 && Vlo <= B1, hq = Vhi > B1 && Vlo < A2, hf = Vhi >= A2;
        double plo = xlo, phx = fmin(xhi, A1 * A1 / (n * ua2));
        double zlo = fmax(xlo, A1 * A1 / (n * ub2)), zhx = fmin(xhi, B1 * B1 / (n * ua2));
        double qlo = fmax(xlo, B1 * B1 / (n * ub2)), qhx = fmin(xhi, A2 * A2 / (n * ua2));
        double flo = fmax(xlo, A2 * A2 / (n * ub2)), fhx = xhi;
        hp = hp && plo <= phx; hz = hz && zlo <= zhx; hq = hq && qlo <= qhx; hf = hf && flo <= fhx;
        double lz = hz ? lsup(fmax(A1, Vlo), fmin(B1, Vhi)) : 0, lf = hf ? lsup(fmax(A2, Vlo), Vhi) : 0;
        double lp[LNM], lq[LNM], pe[LNM + 1], qe[LNM + 1], lpc = 0, lqc = 0, lpm = -INFINITY, lqm = -INFINITY;
        int pcc = 0, qcc = 0;
        if (hp)
        {
            pcc = ncc(cidx0(Vlo), ZIA);
            lpc = lsup(Vlo, A1);
            for (int i = 0; i <= LNM; i++) pe[i] = plo + (phx - plo) * i / LNM;
            pe[0] = plo; pe[LNM] = phx;
            for (int i = 0; i < LNM; i++)
            {
                double v0 = ua * sqrt(n * pe[i]) * (1 - 1e-15), v1 = fmin(A1, ub * sqrt(n * pe[i + 1]) * (1 + 1e-15));
                lp[i] = lsup(v0, v1);
                lpm = fmax(lpm, lp[i]);
            }
        }
        if (hq)
        {
            qcc = ncc(fmax(ZIB, cidx0(Vlo)), fmin(ZI2, cidx1(Vhi)));
            lqc = lsup(fmax(B1, Vlo), fmin(A2, Vhi));
            for (int i = 0; i <= LNM; i++) qe[i] = qlo + (qhx - qlo) * i / LNM;
            qe[0] = qlo; qe[LNM] = qhx;
            for (int i = 0; i < LNM; i++)
            {
                double v0 = fmax(B1, ua * sqrt(n * qe[i]) * (1 - 1e-15)), v1 = fmin(A2, ub * sqrt(n * qe[i + 1]) * (1 + 1e-15));
                lq[i] = lsup(v0, v1);
                lqm = fmax(lqm, lq[i]);
            }
        }
        double best = -INFINITY;
        const double tol = 1e-12;
        for (int a = 0; a <= (hp ? n : 0); a++)
            for (int cq = 0; cq <= (hq ? n - a : 0); cq++)
                for (int b = 0; b <= (hz ? n - a - cq : 0); b++)
                {
                    int d = n - a - cq - b;
                    if (d > 0 && !hf) continue;
                    if (b + d == 0 && cq % 2) continue;      /* P_x < 0 */
                    double base = (b ? b * lz : 0) + (d ? d * lf : 0);
                    double Rlo = b * zlo + d * flo, Rhi = b * zhx + d * fhx;
                    int pj = a >= 2 && !pcc, qj = cq >= 2 && !qcc;
                    double ub_ = base + (a ? a * (pj ? lpc : lpm) : 0) + (cq ? cq * (qj ? lqc : lqm) : 0);
                    if (!(ub_ > best)) continue;
                    for (int i = 0; i < (a ? LNM : 1); i++)
                        for (int k = 0; k < (cq ? LNM : 1); k++)
                        {
                            double mlo = Rlo + (a ? a * pe[i] : 0) + (cq ? cq * qe[k] : 0);
                            double mhi = Rhi + (a ? a * pe[i + 1] : 0) + (cq ? cq * qe[k + 1] : 0);
                            if (mlo > 1 + tol || mhi < 1 - tol) continue;
                            double val = base + (a ? a * (pj ? lpc : lp[i]) : 0) + (cq ? cq * (qj ? lqc : lq[k]) : 0);
                            if (val > best) best = val;
                        }
                }
        /* pd <= P_d = phi(u)^n (n odd). The lsup values are upper bounds <= 0 (or -inf), and best, a sum of at most 7
           roundings of terms of one sign, has a relative error below 8e-16, so best (1 - 1e-14) is above the exact sum
           and bp >= exp of it. ell = dn(pd - bp) <= pd - bp, and |ell| < FL is replaced by 0 or -FL. */
        double pd = pmin >= 0 ? lo_fl(pow_dn(pmin, n)) * (1 - 1e-12) : -up_fl(pow_up(-pmin, n)) * (1 + 1e-12);
        double bp = best > -INFINITY ? up_fl(exp_up(best * (1 - 1e-14))) * (1 + 1e-12) : 0;
        double ell = dn(pd - bp);
        if (ell > -FL && ell < FL) ell = ell >= 0 ? 0 : -FL;
        double term = ell < 0 ? whi * ell * (1 + 1e-12) : wlo * ell * (1 - 1e-12);
        cst += term; cab += fabs(term);
        if (ell < 0) egen += -term;
    }
    if (np + nl + ng + 1 > NTERM) return -INFINITY;
    /* SMALL contributes >= 0; TAIL */
    if (!(T > 1)) return -INFINITY;
    if (core)
    {   /* r in (0, r1]: every term is linear in r; returns the coefficient of r (lower bound) */
        double Dp = L->D / sl * (1 + 1e-15);
        if (!(Dp / T < 1)) return -INFINITY;
        double k1 = su * su * m2_hi / 4 * (1 + 1e-12), k2 = su * sqrt(m2_hi) / 4 * (1 + 1e-12);
        double tH = ((k1 + k2 / T) + (n - 1) * k1) * pow(Dp, n - 2) / ((n - 3) * pow(T, n - 3)) * (1 + 1e-12);
        double r1 = eps * eps / n * (1 + 1e-12);
        /* coefficients: cp of the POS terms with k >= 0 (lower bound), cn of those with k < 0 and clob of the LOBE
           terms (upper bounds of absolute values); (1 - e^{-y})/y is decreasing and (e^y - 1)/y increasing, evaluated
           at y = k r1/2 (k r1/2 carries one rounding; relative effect at most u, or (1 + |y|) u with |y| <= 709.8) */
        double cl, cp = 0, cn = 0, clob = 0;
        for (int i = 0; i < np; i++)
        {
            double t = pos[i].k * r1 / 2;
            if (pos[i].k >= 0) cp += pos[i].w * pos[i].g * pos[i].k / 2 * (t > 0 ? -expm1(-t) / t : 1) * (1 - 1e-12);
            else cn += pos[i].w * pos[i].g * (-pos[i].k) / 2 * (expm1(-t) / (-t)) * (1 + 1e-12);
        }
        for (int i = 0; i < nl; i++)
            if (lob[i].k > 0) clob += lob[i].w * lob[i].g * lob[i].k / 2 * (1 + 1e-12);
        /* sums of at most NTERM numbers >= 0: relative error below 2.8e-12, covered by (1 -+ 1e-11); the difference:
           the positive part rounded down, the negative part up (3 terms, factor (1 + 1e-15)), one rounding (dn) */
        double hg = pow(n / om_lo(eps), 2) * (hgen * (1 + 1e-11) + tH) / 2 * (1 + 1e-12);
        cl = dn(cp * (1 - 1e-11) - (cn * (1 + 1e-11) + clob * (1 + 1e-11) + hg) * (1 + 1e-15));
        if (verbose_)
            printf("  lcc core eps=%.3f: POS %.4e (neg %.3e) LOBE %.4e GENERAL+TAIL %.4e (tail %.2e) coef %.4e\n",
                   eps, cp, cn, clob, hg, pow(n / om_lo(eps), 2) * tH / 2, cl);
        return cl * (1 - 1e-9) - 1e-300;
    }
    /* upper bound; the rounding of D/sl enters with the power n, a relative 3.4e-15 */
    double tail = 2 * pow(L->D / sl, n) / ((n + 1) * pow(T, n + 1)) * (1 + 1e-12);
    cst -= tail; cab += tail;
    /* r-pieces */
    double r0 = e0 * e0 / (n * (n - 1.0)) * (1 - 1e-12), r1 = eps * eps / n * (1 + 1e-12);
    if (e0 <= 0) return -INFINITY;
    const int NR = 64;
    double fmin_ = INFINITY;
    /* the pieces [ra, rb] cover [r0, r1]: ra of one piece and rb of the previous one come from the same rounded
       value, rb has the factor (1 + 1e-12), and the last rb is above r1 */
    for (int p = 0; p < NR; p++)
    {
        double ra = r0 * pow(r1 / r0, (double) p / NR), rb = r0 * pow(r1 / r0, (double) (p + 1) / NR) * (1 + 1e-12);
        if (p == 0) ra = r0;
        double f = cst, fa = cab;
        for (int i = 0; i < np; i++)
        {
            double r = pos[i].k >= 0 ? ra : rb;
            double t = pos[i].w * pos[i].g * (-expm1(-pos[i].k * r / 2)) * (pos[i].k >= 0 ? 1 - 1e-12 : 1 + 1e-12);
            f += t; fa += fabs(t);
        }
        for (int i = 0; i < nl; i++)
        {
            double t = lob[i].k > 0 ? -lob[i].w * lob[i].g * (-expm1(-lob[i].k * rb / 2)) * (1 + 1e-12)
                                    : lob[i].w * lob[i].g * expm1(-lob[i].k * ra / 2) * (1 - 1e-12);
            f += t; fa += fabs(t);
        }
        f = dn(f - fa * 3e-12);   /* the summation error (see above) */
        fmin_ = fmin(fmin_, f);
    }
    if (verbose_ >= 2)
    {
        double r = r0;
        for (int i = 0; i < np; i++) printf("    POS u=%.3f g=%.3e k=%.3e term=%.3e\n", us + i * DU, pos[i].g, pos[i].k, pos[i].w * pos[i].g * (-expm1(-pos[i].k * r / 2)));
        for (int i = 0; i < nl; i++) printf("    LOB i=%d g=%.3e k=%.3e term=%.3e\n", i, lob[i].g, lob[i].k, -lob[i].w * lob[i].g * (-expm1(-lob[i].k * r / 2)));
    }
    if (verbose_ >= 1)
    {
        double cp = 0, cl = 0, cpn = 0;
        for (int i = 0; i < np; i++) { if (pos[i].k >= 0) cp += pos[i].w * pos[i].g * pos[i].k / 2; else cpn += pos[i].w * pos[i].g * pos[i].k / 2; }
        for (int i = 0; i < nl; i++) cl += lob[i].w * lob[i].g * lob[i].k / 2;
        printf("    linear coefficients: POS %.4e (neg part %.3e) LOBE %.4e; f(r0) = %.4e\n", cp, cpn, cl, cst + (cp + cpn - cl) * r0);
    }
    if (verbose_) printf("  lcc eps=(%.3f, %.3f] pos=%d lobe=%d E_gen=%.3e tail=%.2e min f=%.4e (r in [%.3e, %.3e])\n",
                         e0, eps, np, nl, egen, tail, fmin_, r0, r1);
    return fmin_ * (1 - 1e-9) - 1e-300;
}

/* zero cells: [A1, B1] (first zero), A2 (start of the second zero cells, or the table end) */
static void zero_cells(double u0, double * A1, double * B1, double * A2)
{
    int i = (int) floor((u0 - C0) / CW);
    if (i < 0) i = 0;
    while (i < NCELL && EG->phimin[i] > 0) i++;
    int ia = i;
    while (i < NCELL && EG->phimax[i] >= 0) i++;
    int ib = i;                     /* first cell with phi < 0 */
    while (i < NCELL && EG->phimax[i] < 0) i++;
    int i2 = i;                     /* first cell after the lobe that may have phi >= 0 */
    ZIA = ia; ZIB = ib; ZI2 = i2;
    *A1 = (C0 + ia * CW) * (1 - 1e-12);
    *B1 = (C0 + ib * CW) * (1 + 1e-12);
    *A2 = (C0 + i2 * CW) * (1 - 1e-12);
}

/* LCC shells from eps_in = kin/100 outward, with endpoints k/100; returns the largest certified k/100 */
static double lcc_reach(const lam_t * L, int n, int kin, double u0, double m2_lo, double m2_hi, double m4_hi, int verbose_)
{
    double A1, B1, A2;
    zero_cells(u0, &A1, &B1, &A2);
    /* phi > 0 on [0, A1): below u0 by lem:envelope; the cells from floor((u0 - C0)/CW) to A1 have phimin > 0 */
    if (verbose_) printf("  lcc n=%d zero cells [%.4f, %.4f], second zero from %.4f\n", n, A1, B1, A2);
    int ncap = NCELL + 400;
    lterm_t * pos = malloc(ncap * sizeof(lterm_t)), * lob = malloc(ncap * sizeof(lterm_t));
    int k0 = kin;
    if (kin == 0)
    {   /* no Taylor core: the core shell (0, eps], the largest eps = k/100 (k <= 10) that works */
        for (int k = 10; k >= 1; k--)
            if (lcc_shell(L, n, 0, k / 100.0, m2_lo, m2_hi, m4_hi, A1, B1, A2, pos, lob, verbose_) > 0) { k0 = k; break; }
        if (k0 == 0) { free(pos); free(lob); return 0; }
    }
    while (k0 < 95)
    {
        int k1 = k0 + 5;
        if (5 * k0 / 4 < k1) k1 = 5 * k0 / 4;
        if (k1 > 95) k1 = 95;
        if (k1 <= k0) k1 = k0 + 1;
        double f = lcc_shell(L, n, k0 / 100.0, k1 / 100.0, m2_lo, m2_hi, m4_hi, A1, B1, A2, pos, lob, verbose_);
        if (!(f > 0))
        {
            /* retry with a thinner shell */
            if (k1 > k0 + 1 && lcc_shell(L, n, k0 / 100.0, (k0 + 1) / 100.0, m2_lo, m2_hi, m4_hi, A1, B1, A2, pos, lob, verbose_) > 0)
                k1 = k0 + 1;
            else break;
        }
        k0 = k1;
    }
    free(pos); free(lob);
    return k0 / 100.0;
}

static int eta_of(int n) { return n <= 8 ? 1 : n <= 16 ? 2 : 3; }

/* the grid points are multiples of 1/32 in [2, 60], so the sums and differences of grid points and integers below
   used as coefficients (1 + s - n, n - s, (s - n)/2, s1 - s0 and (s1 - s0)^2/8) are exact */
static void make_grid(void)
{
    double s = 2.0;
    while (s < SMAX - 1e-12)
    {
        SG[NG++] = s;
        s += (s < 3 - 1e-12) ? 0.03125 : (s < 4 - 1e-12) ? 0.0625 : (s < 8 - 1e-12) ? 0.125 : (s < 36 - 1e-12) ? 0.25 : 0.5;
    }
    SG[NG++] = SMAX;
}

static int gidx(double s)
{
    for (int i = 0; i < NG; i++) if (SG[i] == s) return i;
    fprintf(stderr, "grid point %g missing\n", s); exit(1);
}

/* bounds over the window of sum_i w'_i X_i: X[i][k] the values at the endpoints, e[i] their interpolation errors.
   w[i] is the double nearest to (or near) the weight w'_i, with |w_i - w'_i| <= wrel |w'_i| (wrel <= 1e-15; wrel = 0
   for exact weights): sum_i (w_i - w'_i) X_i is at most wrel/(1 - wrel) sum_i |w_i| sup|X_i|, and on the window
   |X_i| <= max_k |X_i(alpha_k)| + e_i. err has at most 7 roundings of sums and products of numbers >= 0 (m <= 3), and
   the factor (1 + 1e-12) covers them and 1/(1 - wrel); the last difference and sum are one rounding each (dn, up). */
#define WREL 1e-15   /* the weights 2/(pi sqrt n), (n - 1)/sqrt n, ... below: at most 5 roundings and M_PI */
static void lin_bounds(double * lo, double * hi, int m, const double * w, arb_srcptr * X0, arb_srcptr * X1,
                       const double * e, double wrel)
{
    arb_t v, t; arb_init(v); arb_init(t);
    double l = 1e300, h = -1e300, err = 0, xs = 0;
    if (m > 3) { fprintf(stderr, "lin_bounds: m > 3\n"); exit(1); }
    for (int k = 0; k < 2; k++)
    {
        arb_zero(v);
        for (int i = 0; i < m; i++)
        {
            arb_set_d(t, w[i]);
            arb_mul(t, t, k == 0 ? X0[i] : X1[i], PREC);
            arb_add(v, v, t, PREC);
        }
        l = fmin(l, lb(v)); h = fmax(h, ub(v));
    }
    for (int i = 0; i < m; i++)
    {
        err += fabs(w[i]) * e[i];
        arb_abs(t, X0[i]); double xa = ub(t);
        arb_abs(t, X1[i]); xa = fmax(xa, ub(t));
        xs += fabs(w[i]) * (xa + e[i]);
    }
    err = (err + wrel * xs) * (1 + 1e-12);
    *lo = dn(l - err); *hi = up(h + err);
    arb_clear(v); arb_clear(t);
}

int main(int argc, char ** argv)
{
    if (argc < 5) { fprintf(stderr, "usage: rT q0 q1 nlo nhi [verbose]\n"); return 1; }
    verbose = argc > 5 ? atoi(argv[5]) : 0;
    int nlo = atoi(argv[3]), nhi = atoi(argv[4]);
    if (nlo < 6 || nhi < nlo || nhi > 30) { fprintf(stderr, "bad n range\n"); return 1; }
    window_t W;
    slong prec = PREC;
    for (int k = 0; k < 2; k++) { fmpq_init(W.q[k]); parse_dec(W.q[k], argv[1 + k]); arb_init(W.al[k]); }
    if (fmpq_cmp(W.q[0], W.q[1]) >= 0) { fprintf(stderr, "need q0 < q1\n"); return 1; }
    {
        fmpq_t lo, hi; fmpq_init(lo); fmpq_init(hi);
        fmpq_set_si(lo, 4, 3); fmpq_set_si(hi, 19, 10);
        if (fmpq_cmp(W.q[0], lo) < 0 || fmpq_cmp(W.q[1], hi) > 0) { fprintf(stderr, "window outside [4/3, 19/10]\n"); return 1; }
        fmpq_clear(lo); fmpq_clear(hi);
    }
    if (nhi >= S20) check_CL(W.q[0], W.q[1]);   /* CL is used only for n >= 20 */
    arb_init(W.aW);
    for (int k = 0; k < 2; k++)
    {
        arb_t t; arb_init(t);
        arb_set_fmpq(t, W.q[k], prec); arb_inv(W.al[k], t, prec);
        arb_clear(t);
    }
    arb_union(W.aW, W.al[0], W.al[1], prec);
    {
        arb_t t; arb_init(t);
        arb_sub(t, W.al[0], W.al[1], prec); arb_sqr(t, t, prec); arb_mul_2exp_si(t, t, -3);
        W.h2over8 = ub(t);
        arb_clear(t);
    }
    W.below = 0;
    lq_G_tol_exp = -50;   /* accuracy only */
    lam_t L; lam_init(&L, W.aW);
    endp_t * E = malloc(sizeof(endp_t));
    endp_init(E, &W, &L);
    EG = E;
    if (!(L.D < U2)) { fprintf(stderr, "D >= U2\n"); return 1; }
    double c2_lo, c2_hi, g_lo, g_hi, m2_lo, m2_hi;
    wbounds(&m2_lo, &m2_hi, NULL, NULL, W_M2, &W);
    spt_build(E, &L);
    spt_make(&SPM, E->phimax); spt_make(&SB1, E->b1); spt_make(&SB2, E->b2);
    /* m4 = E X^4 = Gamma(4 - 3 alpha)/Gamma(alpha), upper bound over the window */
    double m4_hi;
    {
        arb_t t, g; arb_init(t); arb_init(g);
        arb_mul_ui(t, W.aW, 3, prec); arb_sub_ui(t, t, 4, prec); arb_neg(t, t);
        arb_gamma(t, t, prec); arb_gamma(g, W.aW, prec); arb_div(t, t, g, prec);
        m4_hi = ub(t) * (1 + 1e-15);
        arb_clear(t); arb_clear(g);
    }
    /* small v: N/v^4 >= kan(v) = (m2 - v^2 m4/6)^2/4 - m4/12 (psi_1 = -(v^2/2) E X^2 sinc(vX), sinc z >= 1 - z^2/6;
       |psi_2| = (v^4/4) |E X^4 g(vX)| <= v^4 m4/12, g(z) = (sin z - z cos z)/z^3, |g| <= 1/3; |phi| <= 1), decreasing in v
       while m2 - v^2 m4/6 >= 0; and K = N/(v^4 phi^2) >= N/v^4 when N >= 0 and 0 < phi <= 1, where
       phi >= 1 - m2 v^2/2 > 0 is checked. Directed: the products of upper bounds have at most 4 roundings and the
       factor (1 + 1e-15); t is one rounding of a difference (dn); t^2/4 (1 - 1e-15) <= t^2/4; the difference in kan is
       one rounding of a difference of directed doubles, so its sign is exact and the factor (1 - 1e-12) covers its
       rounding when it is positive. */
    for (int i = 0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        if (!(1 - m2_hi * b * b / 2 * (1 + 1e-15) > 0)) break;
        double t = dn(m2_lo - b * b * m4_hi / 6 * (1 + 1e-15));
        if (!(t > 0)) break;
        double kan = (t * t / 4 * (1 - 1e-15) - m4_hi / 12 * (1 + 1e-15)) * (1 - 1e-12);
        if (!(kan > 0)) break;
        E->klo[i] = fmax(E->klo[i], kan);
        E->nlo[i] = fmax(E->nlo[i], kan * a * a * a * a * (1 - 1e-12));
    }
    {
        double * tmp = malloc(NCELL * sizeof(double));
        for (int i = 0; i < NCELL; i++) tmp[i] = -E->klo[i];
        spt_make(&SKLO, tmp);
        for (int i = 0; i < NCELL; i++) tmp[i] = -E->nlo[i];
        spt_make(&SNLO, tmp);
        for (int i = 0; i < NCELL; i++) tmp[i] = -E->phimin[i];
        spt_make(&SPMIN, tmp);
        spt_make(&SKHI, E->khi);
        free(tmp);
    }
    double u0 = sqrt(2 / fp_pos(m2_hi)) * (1 - 1e-12);
    /* the tables of sup |phi| start at C0: the cell indices computed from u0 must not be negative */
    if (!(u0 >= C0 + CW)) { fprintf(stderr, "u0 below the tables\n"); return 1; }
    wbounds(&c2_lo, &c2_hi, NULL, NULL, W_C2, &W);
    wbounds(&g_lo, &g_hi, NULL, NULL, W_G, &W);

    /* ---- G on the grid */
    make_grid();
    arb_t sa; arb_init(sa);
    for (int i = 0; i < NG; i++)
    {
        arb_set_d(sa, SG[i]);
        for (int k = 0; k < 2; k++) { arb_init(GE[k][i]); lq_G(GE[k][i], E->ctx[k], sa, prec); }
        EG_[i] = (W.h2over8 * Mk_bound(&L, 0, SG[i], U2) + tail_width(&L, 0, SG[i], U2)) * (1 + 1e-12);
    }
    /* ---- I_k at the quarter points of [nlo - eta, nhi + eta] */
    double P0 = fmax(3.0, nlo - 3.0), P1 = fmax(nhi + 3.0, 36.0);
    int NP = (int) lround((P1 - P0) / DS) + 1;
    arb_t (*IE)[4][NGMAX] = malloc(2 * sizeof(*IE));
    double EI[4][NGMAX];
    int PG[NGMAX];          /* grid index of each quarter point */
    for (int j = 0; j < NP; j++)
    {
        double s = P0 + j * DS;
        PG[j] = gidx(s);
        arb_set_d(sa, s);
        for (int kk = 0; kk < 4; kk++)
        {
            for (int k = 0; k < 2; k++) { arb_init(IE[k][kk][j]); lq_Ik(IE[k][kk][j], E->ctx[k], sa, kk + 1, prec); }
            EI[kk][j] = (W.h2over8 * Mk_bound(&L, kk + 1, s, U2) + tail_width(&L, kk + 1, s, U2)) * (1 + 1e-12);
        }
    }
    /* ---- Q = (pi/2) s^{5/2} F'' and Q' at the quarter points, then convexity cells [P0 + j DS, P0 + (j+1) DS] */
    double Fpp[NGMAX];
    double QL[NGMAX], QPL[NGMAX], QPH[NGMAX], AI[3][NGMAX];
    for (int j = 0; j < NP; j++)
    {
        double s = P0 + j * DS;
        int g = PG[j];
        double w[3], e[3], Qhi, lo, hi;
        arb_srcptr X0[3], X1[3];
        /* Q = 3/4 G + s I1 - s^2 I2 */
        w[0] = 0.75; X0[0] = GE[0][g]; X1[0] = GE[1][g]; e[0] = EG_[g];
        w[1] = s; X0[1] = IE[0][0][j]; X1[1] = IE[1][0][j]; e[1] = EI[0][j];
        w[2] = -s * s; X0[2] = IE[0][1][j]; X1[2] = IE[1][1][j]; e[2] = EI[1][j];
        lin_bounds(&QL[j], &Qhi, 3, w, X0, X1, e, 0);
        /* Q' = I1/4 - s I2 - s^2 I3 */
        w[0] = 0.25; X0[0] = IE[0][0][j]; X1[0] = IE[1][0][j]; e[0] = EI[0][j];
        w[1] = -s; X0[1] = IE[0][1][j]; X1[1] = IE[1][1][j]; e[1] = EI[1][j];
        w[2] = -s * s; X0[2] = IE[0][2][j]; X1[2] = IE[1][2][j]; e[2] = EI[2][j];
        lin_bounds(&QPL[j], &QPH[j], 3, w, X0, X1, e, 0);
        for (int kk = 1; kk < 4; kk++)
        {
            double w1 = 1; arb_srcptr a0 = IE[0][kk][j], a1 = IE[1][kk][j];
            lin_bounds(&lo, &hi, 1, &w1, &a0, &a1, &EI[kk][j], 0);
            AI[kk - 1][j] = fmax(fabs(lo), fabs(hi));
        }
    }
    for (int j = 0; j + 1 < NP; j++)
    {
        double s = P0 + j * DS, sb = s + DS;
        /* |Q''| = |3/4 I2 + 3 s I3 + s^2 I4| <= Q2 on the cell (|I_k| is nonincreasing in s) */
        double Q2 = (0.75 * AI[0][j] + 3 * sb * AI[1][j] + sb * sb * AI[2][j]) * (1 + 1e-12);
        /* Taylor from both ends: Q(s + h) >= L(h) = Q(s) + Q'(s) h - Q2 h^2/2 and
           Q(s + h) >= R(h) = Q(sb) - Q'(sb) (DS - h) - Q2 (DS - h)^2/2; both are concave in h, so on
           [h_k, h_{k+1}] each is at least its smaller endpoint value */
        double Qc = 1e300;
        const int MSUB = 32;
        for (int k = 0; k < MSUB; k++)
        {
            double h0 = DS * k / MSUB, h1 = DS * (k + 1) / MSUB;
            double L0 = QL[j] + QPL[j] * h0 - Q2 * h0 * h0 / 2, L1 = QL[j] + QPL[j] * h1 - Q2 * h1 * h1 / 2;
            double r0 = DS - h0, r1 = DS - h1;
            double R0 = QL[j + 1] - QPH[j + 1] * r0 - Q2 * r0 * r0 / 2, R1 = QL[j + 1] - QPH[j + 1] * r1 - Q2 * r1 * r1 / 2;
            Qc = fmin(Qc, fmax(fmin(L0, L1), fmin(R0, R1)));
        }
        /* QL, QPL, QPH, Q2 are directed; h0, h1, r0, r1 are exact (multiples of 2^-7), and each of L0, L1, R0, R1 has
           at most 4 roundings in a row, so it errs by at most 4.5e-16 times the slack's sum S of absolute values; min
           and max are exact. The slack 1e-12 S (3 roundings) exceeds this and the rounding u |Qc| of the subtraction;
           so Qc is a lower bound. Fpp: at most 5 roundings and M_PI, covered by the factors (1 -+ 1e-12). */
        Qc -= 1e-12 * (1 + fabs(QL[j]) + fabs(QL[j + 1]) + DS * (fabs(QPL[j]) + fabs(QPH[j + 1])) + DS * DS * Q2);
        Fpp[j] = Qc > 0 ? 2 / M_PI * pow(sb, -2.5) * Qc * (1 - 1e-12) : 2 / M_PI * pow(s, -2.5) * Qc * (1 + 1e-12);
        if (verbose > 1) printf("  cell [%g,%g]: Q >= %.4e (Q(s_a) >= %.4e, Q'(s_a) >= %.3e, Q2 <= %.3e) F'' >= %.4e\n", s, sb, Qc, QL[j], QPL[j], Q2, Fpp[j]);
    }

    /* ---- per n */
    int bestA_all[64], bestB_all[64];
    double oddA_all[64];
    for (int n = nlo; n <= nhi; n++)
    {
        int eta = eta_of(n);
        int gn = gidx(n), gm = gidx(n - 1), gp = gidx(n + 1);
        double rn = 1 / sqrt((double) n), rm = 1 / sqrt((double) n - 1), rp = 1 / sqrt((double) n + 1);
        double w[4], e[4], lo, hi;
        arb_srcptr X0[4], X1[4];
        /* F(n) */
        w[0] = 2 / M_PI * rn; X0[0] = GE[0][gn]; X1[0] = GE[1][gn]; e[0] = EG_[gn];
        /* the weights 2/(pi sqrt n), ... carry at most 4 roundings and that of M_PI (relative 4.9e-16 < WREL),
           which lin_bounds accounts for */
        double Fn_lo, Fn_hi; lin_bounds(&Fn_lo, &Fn_hi, 1, w, X0, X1, e, WREL);
        /* sig_R = F(n+1) - F(n), sig_C = (F(n+1) - F(n-1))/2 */
        w[0] = 2 / M_PI * rp; X0[0] = GE[0][gp]; X1[0] = GE[1][gp]; e[0] = EG_[gp];
        w[1] = -2 / M_PI * rn; X0[1] = GE[0][gn]; X1[1] = GE[1][gn]; e[1] = EG_[gn];
        double sR_lo, sR_hi; lin_bounds(&sR_lo, &sR_hi, 2, w, X0, X1, e, WREL);
        w[0] = 1 / M_PI * rp; w[1] = -1 / M_PI * rm; X0[1] = GE[0][gm]; X1[1] = GE[1][gm]; e[1] = EG_[gm];
        double sC_lo, sC_hi; lin_bounds(&sC_lo, &sC_hi, 2, w, X0, X1, e, WREL);

        /* convexity on [n - eta, n + eta] */
        int j0 = (int) lround((n - eta - P0) / DS), j1 = (int) lround((n + eta - P0) / DS);
        int cvx = 1; double Fmin = 1e300, FminL = 1e300, FminR = 1e300;
        for (int j = j0; j < j1; j++)
        {
            if (!(Fpp[j] > 0)) cvx = 0;
            Fmin = fmin(Fmin, Fpp[j]);
            double s = P0 + j * DS;
            if (s >= n - 1 - 1e-9 && s < n - 1e-9) FminL = fmin(FminL, Fpp[j]);
            if (s >= n - 1e-9 && s < n + 1 - 1e-9) FminR = fmin(FminR, Fpp[j]);
        }
        double kL = cvx ? FminL / 2 * (1 - 1e-12) : 0, kR = cvx ? FminR / 2 * (1 - 1e-12) : 0;
        /* the maximal run of convexity cells around n: F'' > 0 on [sLc, sRc], so F >= l_n there */
        int jn0 = (int) lround((n - P0) / DS), jrr = jn0 - 1, jll = jn0;
        while (jrr + 2 < NP && Fpp[jrr + 1] > 0) jrr++;
        while (jll - 1 >= 0 && Fpp[jll - 1] > 0) jll--;
        double sRc = P0 + (jrr + 1) * DS, sLc = P0 + jll * DS;
        if (!(sLc <= n - eta + 1e-9 && sRc >= n + eta - 1e-9)) cvx = 0;

        /* Delta at the grid points for the three lines (G-units): left secant, right secant, central line */
        double DL[NGMAX], DR[NGMAX], DB[NGMAX];
        arb_t t, u, v, rs; arb_init(t); arb_init(u); arb_init(v); arb_init(rs);
        double eL[NGMAX], eR[NGMAX], eB[NGMAX];
        for (int i = 0; i < NG; i++)
        {
            double s = SG[i];
            double cl[3], cr[3], cb[3];   /* coefficients of G(n), G(n-1)|G(n+1) in the subtracted term (times sqrt s) */
            DL[i] = DR[i] = DB[i] = 1e300;
            for (int k = 0; k < 2; k++)
            {
                arb_set_d(rs, s); arb_sqrt(rs, rs, prec);
                /* left: sqrt(s) [ (1 + s - n)/sqrt(n) G(n) + (n - s)/sqrt(n-1) G(n-1) ] */
                arb_set_ui(t, n); arb_rsqrt(t, t, prec); arb_mul_si(t, t, 1, prec);
                arb_set_d(u, 1 + s - n); arb_mul(u, u, t, prec); arb_mul(u, u, GE[k][gn], prec);
                arb_set_ui(t, n - 1); arb_rsqrt(t, t, prec);
                arb_set_d(v, n - s); arb_mul(v, v, t, prec); arb_mul(v, v, GE[k][gm], prec);
                arb_add(u, u, v, prec); arb_mul(u, u, rs, prec);
                arb_sub(u, GE[k][i], u, prec);
                DL[i] = fmin(DL[i], lb(u));
                /* right: sqrt(s) [ (n + 1 - s)/sqrt(n) G(n) + (s - n)/sqrt(n+1) G(n+1) ] */
                arb_set_ui(t, n); arb_rsqrt(t, t, prec);
                arb_set_d(u, n + 1 - s); arb_mul(u, u, t, prec); arb_mul(u, u, GE[k][gn], prec);
                arb_set_ui(t, n + 1); arb_rsqrt(t, t, prec);
                arb_set_d(v, s - n); arb_mul(v, v, t, prec); arb_mul(v, v, GE[k][gp], prec);
                arb_add(u, u, v, prec); arb_mul(u, u, rs, prec);
                arb_sub(u, GE[k][i], u, prec);
                DR[i] = fmin(DR[i], lb(u));
                /* central: sqrt(s) [ G(n)/sqrt(n) + (s - n)/2 (G(n+1)/sqrt(n+1) - G(n-1)/sqrt(n-1)) ] */
                arb_set_ui(t, n + 1); arb_rsqrt(t, t, prec); arb_mul(v, t, GE[k][gp], prec);
                arb_set_ui(t, n - 1); arb_rsqrt(t, t, prec); arb_mul(t, t, GE[k][gm], prec);
                arb_sub(v, v, t, prec); arb_set_d(t, (s - n) / 2); arb_mul(v, v, t, prec);
                arb_set_ui(t, n); arb_rsqrt(t, t, prec); arb_mul(t, t, GE[k][gn], prec);
                arb_add(v, v, t, prec); arb_mul(v, v, rs, prec);
                arb_sub(v, GE[k][i], v, prec);
                DB[i] = fmin(DB[i], lb(v));
            }
            double sq = sqrt(s);
            cl[0] = fabs(1 + s - n) * rn; cl[1] = fabs(n - s) * rm;
            cr[0] = fabs(n + 1 - s) * rn; cr[1] = fabs(s - n) * rp;
            cb[0] = rn; cb[1] = fabs(s - n) / 2 * rp; cb[2] = fabs(s - n) / 2 * rm;
            eL[i] = (EG_[i] + sq * (cl[0] * EG_[gn] + cl[1] * EG_[gm])) * (1 + 1e-12) + 1e-13 * (1 + fabs(DL[i]));
            eR[i] = (EG_[i] + sq * (cr[0] * EG_[gn] + cr[1] * EG_[gp])) * (1 + 1e-12) + 1e-13 * (1 + fabs(DR[i]));
            eB[i] = (EG_[i] + sq * (cb[0] * EG_[gn] + cb[1] * EG_[gp] + cb[2] * EG_[gm])) * (1 + 1e-12) + 1e-13 * (1 + fabs(DB[i]));
            /* e: upper bounds of the interpolation errors (at most 9 roundings of numbers >= 0, factor 1 + 1e-12, and
               an extra slack); the differences are one rounding each (dn) */
            DL[i] = dn(DL[i] - eL[i]); DR[i] = dn(DR[i] - eR[i]); DB[i] = dn(DB[i] - eB[i]);
        }
        /* |t1|, |t3| of the three subtracted terms sqrt(s)(t1 + t3 s) (upper bounds: fabs and fmax are exact; the
           weights carry at most 3 roundings) */
        double t1L, t3L, t1R, t3R, t1B, t3B;
        w[0] = (1.0 - n) * rn; X0[0] = GE[0][gn]; X1[0] = GE[1][gn]; e[0] = EG_[gn];
        w[1] = n * rm; X0[1] = GE[0][gm]; X1[1] = GE[1][gm]; e[1] = EG_[gm];
        lin_bounds(&lo, &hi, 2, w, X0, X1, e, WREL); t1L = fmax(fabs(lo), fabs(hi));
        w[0] = rn; w[1] = -rm; lin_bounds(&lo, &hi, 2, w, X0, X1, e, WREL); t3L = fmax(fabs(lo), fabs(hi));
        w[0] = (n + 1.0) * rn; X0[1] = GE[0][gp]; X1[1] = GE[1][gp]; e[1] = EG_[gp]; w[1] = -n * rp;
        lin_bounds(&lo, &hi, 2, w, X0, X1, e, WREL); t1R = fmax(fabs(lo), fabs(hi));
        w[0] = -rn; w[1] = rp; lin_bounds(&lo, &hi, 2, w, X0, X1, e, WREL); t3R = fmax(fabs(lo), fabs(hi));
        /* central: t3 = (G(n+1)/sqrt(n+1) - G(n-1)/sqrt(n-1))/2, t1 = G(n)/sqrt(n) - n t3 */
        w[0] = 0.5 * rp; X0[0] = GE[0][gp]; X1[0] = GE[1][gp]; e[0] = EG_[gp];
        w[1] = -0.5 * rm; X0[1] = GE[0][gm]; X1[1] = GE[1][gm]; e[1] = EG_[gm];
        lin_bounds(&lo, &hi, 2, w, X0, X1, e, WREL); t3B = fmax(fabs(lo), fabs(hi));
        w[2] = rn; X0[2] = GE[0][gn]; X1[2] = GE[1][gn]; e[2] = EG_[gn]; w[0] = -n * 0.5 * rp; w[1] = n * 0.5 * rm;
        lin_bounds(&lo, &hi, 3, w, X0, X1, e, WREL); t1B = fmax(fabs(lo), fabs(hi));
        t1L *= 1 + 1e-12; t3L *= 1 + 1e-12; t1R *= 1 + 1e-12; t3R *= 1 + 1e-12; t1B *= 1 + 1e-12; t3B *= 1 + 1e-12;

        /* cell lower bounds in F-units */
        double vL[NGMAX], vR[NGMAX], vB[NGMAX];
        for (int i = 0; i + 1 < NG; i++)
        {
            double s0 = SG[i], s1 = SG[i + 1], d = s1 - s0;
            /* the subtracted terms are upper bounds (d^2/8 exact, 6 roundings, factor 1 + 1e-12), the differences one
               rounding (dn) */
            double c8 = d * d / 8 * (1 + 1e-12);
            double lowL = dn(fmin(DL[i], DL[i + 1]) - c8 * (t1L / (4 * pow(s0, 1.5)) + 3 * t3L / (4 * sqrt(s0))));
            double lowR = dn(fmin(DR[i], DR[i + 1]) - c8 * (t1R / (4 * pow(s0, 1.5)) + 3 * t3R / (4 * sqrt(s0))));
            double lowB = dn(fmin(DB[i], DB[i + 1]) - c8 * (t1B / (4 * pow(s0, 1.5)) + 3 * t3B / (4 * sqrt(s0))));
            /* F - S = 2 Delta/(pi sqrt s): divide by sqrt(s1) if Delta >= 0, by sqrt(s0) otherwise.
               p = 2 low/(pi sqrt s) has 4 roundings and M_PI, k (n - s) at most two, the sum one more: the error is
               at most 8u (|p| + |k (n - s)|); the slack 1e-12 (1 + |p| + |k (n - s)|) covers it and its subtraction. */
            double pL = 2 / M_PI * lowL / sqrt(lowL >= 0 ? s1 : s0), qL = kL * (n - s1);
            double pR = 2 / M_PI * lowR / sqrt(lowR >= 0 ? s1 : s0), qR = kR * (s0 - n);
            vL[i] = pL + qL; vL[i] -= 1e-12 * (1 + fabs(pL) + fabs(qL));
            vR[i] = pR + qR; vR[i] -= 1e-12 * (1 + fabs(pR) + fabs(qR));
            vB[i] = 2 / M_PI * lowB / sqrt(lowB >= 0 ? s1 : s0);
            vB[i] -= 1e-12 * (1 + fabs(vB[i]));
        }
        if (verbose > 2) for (int i = 0; i + 1 < NG; i++) printf("   n=%d cell [%g,%g] vL=%.3e vR=%.3e DL=%.3e DR=%.3e eL=%.3e eR=%.3e\n", n, SG[i], SG[i+1], vL[i], vR[i], DL[i], DR[i], eL[i], eR[i]);
        /* tails beyond SMAX (used only when sR_hi < 0, resp. sC_hi < 0); each operation is one rounding of an
           operation on directed doubles (SMAX - n is exact) */
        double TA = dn(dn(g_lo - Fn_hi) + dn((-sR_hi) * (SMAX - n)));
        double TB = dn(dn(g_lo - Fn_hi) + dn((-sC_hi) * (SMAX - n)));
        int sRneg = sR_hi < 0, sCneg = sC_hi < 0;

        /* n >= 20: F - l_n >= (CL/2)(s - n)^2/(n^2 s) >= 0 on [20, inf) (the argument of lem:large-tangent(ii), which
           needs only s^3 F'' >= CL on [20, inf) and n, s >= 20; CL is checked by check_CL) */
        int big = n >= S20;
        /* per threshold A */
        double mA[NA], tauB[NA], slackB[NA];
        int bestA = -1, bestB = -1;
        for (int a = 0; a < NA; a++)
        {
            double smin = 1 / (ALIST[a] * ALIST[a]) * (1 - 1e-15);
            double m = 1e300, mb = 1e300;
            for (int i = 0; i + 1 < NG; i++)
            {
                if (SG[i + 1] <= smin) continue;
                mb = fmin(mb, vB[i]);
                if (big && SG[i] >= S20 - 1e-9) continue;   /* F >= l_n on [20, inf) by convexity */
                if (cvx && SG[i] >= sLc - 1e-9 && SG[i + 1] <= sRc + 1e-9) continue;   /* F >= l_n by convexity */
                if (SG[i + 1] <= n - 1 + 1e-9) m = fmin(m, vL[i]);
                else if (SG[i] >= n + 1 - 1e-9) m = fmin(m, vR[i]);
                else m = -1;   /* not reached when cvx */
            }
            if (!big) m = fmin(m, TA);
            mb = fmin(mb, TB);
            /* m, mb are minima of lower bounds; smin <= 1/A^2 for the decimal A (A^2, 1/A^2 and the factor: 3 roundings
               and the representation of A); slackB: the sum rounded up, the difference one rounding (its sign exact) */
            mA[a] = (cvx && sRneg) ? m : -1;
            tauB[a] = sCneg ? fmax(0.0, -mb) : 1;
            slackB[a] = dn(Fn_lo - up(tauB[a] + c2_hi));
            if (mA[a] >= 0) bestA = a;
            if (slackB[a] >= 0) bestB = a;
        }
        /* quadratic coefficient at the best A of mode A (printed as "c"; not used by the drivers or by the paper, and
           not part of any verdict; its double arithmetic carries only the factor (1 - 1e-9)) */
        double cq = -1;
        if (bestA >= 0)
        {
            double smin = 1 / (ALIST[bestA] * ALIST[bestA]) * (1 - 1e-15);
            cq = (double) n * n * (n - eta) * Fmin;
            if (big) cq = fmin(cq, CL);
            {
                double run = Fmin;
                for (int j = (int) lround((n + eta - P0) / DS); j <= jrr; j++)
                {
                    run = fmin(run, Fpp[j]);
                    if (!(big && P0 + j * DS >= S20 - 1e-9)) cq = fmin(cq, (double) n * n * (P0 + j * DS) * run);
                }
                run = Fmin;
                for (int j = (int) lround((n - eta - P0) / DS) - 1; j >= jll; j--)
                {
                    run = fmin(run, Fpp[j]);
                    cq = fmin(cq, (double) n * n * (P0 + j * DS) * run);
                }
            }
            for (int i = 0; i + 1 < NG; i++)
            {
                if (SG[i + 1] <= smin) continue;
                if (big && SG[i] >= S20 - 1e-9) continue;
                double qv;
                if (SG[i] >= sLc - 1e-9 && SG[i + 1] <= sRc + 1e-9) continue;
                if (SG[i + 1] <= n - 1 + 1e-9) { qv = (n - SG[i]) * (n - SG[i]) / SG[i] / (2.0 * n * n); cq = fmin(cq, vL[i] / qv); }
                else if (SG[i] >= n + 1 - 1e-9) { qv = (SG[i + 1] - n) * (SG[i + 1] - n) / SG[i + 1] / (2.0 * n * n); cq = fmin(cq, vR[i] / qv); }
            }
            if (!big)
            {
                cq = fmin(cq, 2.0 * n * n * (-sR_hi));
                cq = fmin(cq, 2.0 * n * n * TA / (SMAX - n));
            }
            cq *= 1 - 1e-9;
        }
        bestA_all[n - nlo] = bestA; bestB_all[n - nlo] = bestB;
        /* odd n, mode A with target N(d_n) = Gamma(F(n) + delta_n). Box(eps) = {x : |n x_j - 1| <= eps for all j},
           Z(eps) = [n/(1+eps), n/(1-eps)] (inside the convexity cells, F'' > 0 there), c_eps = n^2 (n/(1+eps)) min_Z F'',
           so G(x) = sum_j x_j (F - l_n)(s_j) >= (c_eps/2)|w|^2 on Box(eps), w = x - x_d.
             (P1) -sig_R > delta  (vectors with fewer than n nonzero coordinates);
             (P3) Taylor on Box(eps_in): H_n(eps_in) < c_{eps_in} (H_n bounds |D^2 Rtilde| there, H_bound/H_new);
             (P4) shells eps_{k-1} < max_j |n x_j - 1| <= eps_k from eps_in to eps_out: pointwise,
                  Phi(x) - Phi(x_d) >= G(x) - E(eps_k) - (|w|^2/2) Hlog(eps_k) (HE_log), and |w|^2 > eps_{k-1}^2/(n(n-1)),
                  so (c - Hlog)(eps_k) > 0 and (c - Hlog)(eps_k) eps_{k-1}^2/(2n(n-1)) > E(eps_k) suffice;
             (P2) (F - l_n)(s)/s > delta for s >= s_min outside Z(eps_out)  (some |n x_j - 1| > eps_out).
           When the LCC box is larger (lcc_eps > eps_out), (P2) is checked outside Z(lcc_eps) instead, and (P3)-(P4)
           are not needed. */
#define NFE 49
        double odA = -1, odeps = 0, odc = 0, odP2 = 0, delta = 0, odH = 0, odein = 0, lcceps = 0;
        if (n % 2 && bestA >= 0 && -sR_hi > 0)
        {
            delta = delta_bound(&L, n, u0);
            int jn = (int) lround((n - P0) / DS);   /* the cell starting at n */
            double ceA[NFE + 1];
            for (int k = 1; k <= NFE; k++)
            {
                /* [z0, z1] contains Z(k/100) (one rounding each and the factors); ceA <= c_eps: z0 and fz are lower
                   bounds > 0, 2 roundings */
                double eps = 0.01 * k;
                double z0 = n / op_hi(eps) * (1 - 1e-15), z1 = n / om_lo(eps) * (1 + 1e-15);
                ceA[k] = -1;
                if (!(z0 >= P0 && z1 <= P1)) continue;
                double fz = 1e300; int ok = 1;
                for (int j = 0; j + 1 < NP; j++)
                {
                    double a = P0 + j * DS, b = a + DS;
                    if (b <= z0 || a >= z1) continue;
                    if (!(Fpp[j] > 0)) { ok = 0; break; }
                    fz = fmin(fz, Fpp[j]);
                }
                if (ok) ceA[k] = (double) n * n * z0 * fz * (1 - 1e-12);
            }
            /* (P3): the largest eps_in = 0.01 kin (kin <= 25) with H < c */
            int kin = 0; double Hin = 0;
            for (int k = 1; k <= 25; k++)
            {
                if (!(ceA[k] > 0)) break;
                double eps = 0.01 * k;
                double Hb = fmin(H_bound(&L, n, eps, u0, m2_hi), H_new(&L, n, eps, u0, m2_hi, NULL));
                if (verbose) printf("  n=%d core eps=%.2f c=%.4e H=%.4e\n", n, eps, ceA[k], Hb);
                if (Hb < ceA[k]) { kin = k; Hin = Hb; odein = 0.01 * k; } else break;
            }
            /* direct log-concavity comparison from eps_in (lcc_reach) */
            lcceps = lcc_reach(&L, n, kin, u0, m2_lo, m2_hi, m4_hi, verbose);
            /* (P4): shells. ceA[k] - Hl is one rounding of a difference of directed doubles (its sign is exact), ep^2
               and the quotient add at most 7 roundings (ep = 0.01 kout is within 2u of kout/100), and the factor
               (1 - 1e-12) covers them; Ee is an upper bound. r2 only chooses the cells of U' in HE_log. */
            int kout = kin;
            if (kin > 0)
                for (int k = kin + 1; k <= NFE; k++)
                {
                    if (!(ceA[k] > 0)) break;
                    double Hl, Ee;
                    double ep = 0.01 * kout, r2 = ep * ep / (n * (n - 1.0));
                    HE_log(&L, n, 0.01 * k, r2, u0, &Hl, &Ee);
                    if (verbose) printf("  n=%d shell eps=%.2f c=%.4e Hlog=%.4e E=%.3e gain=%.3e\n", n, 0.01 * k, ceA[k], Hl, Ee,
                                        (ceA[k] - Hl) * ep * ep / (2.0 * n * (n - 1)));
                    if (ceA[k] > Hl && (ceA[k] - Hl) * ep * ep / (2.0 * n * (n - 1)) * (1 - 1e-12) > Ee) kout = k;
                    else break;
                }
            if (verbose) printf("  n=%d delta=%.4e -sigR=%.4e eps_in=%.2f (H=%.4e c=%.4e) eps_out=%.2f\n", n, delta, -sR_hi,
                                0.01 * kin, Hin, kin ? ceA[kin] : 0, 0.01 * kout);
            /* the box where Phi >= Phi(x_d) is known: Box(eps_out) from (P3)-(P4), or Box(lcc_eps) from (5) */
            double ebox = kin > 0 ? 0.01 * kout : 0;
            if (lcceps > ebox) ebox = lcceps;
            if (ebox > 0 && ebox < 1 && -sR_hi > delta)
            {
                double eps = ebox;
                double z0 = n / (1 + eps) * (1 + 1e-12), z1 = n / (1 - eps) * (1 - 1e-12);   /* Z(eps) shrunk */
                /* (P2) on each grid cell outside Z(eps), the better of two lower bounds for (F - l_n)(s)/s:
                   the secant bound v_L (cells left of n) or v_R (cells right of n) of mode A, valid for every cell
                   (S_- - l_n >= kL (n - s) for s <= n, S_+ - l_n >= kR (s - n) for s >= n), and, while the cells of
                   F''_lo between n and the cell are positive, Taylor from n: (F - l_n)(s) >= (m/2)(s - n)^2 with m the
                   least F''_lo there; (s - n)^2/s is monotone on each side of n, so it is evaluated at the end of the
                   part of the cell outside Z(eps) nearest to n. */
                int jr = jn, jl = jn;
                while (jr + 1 < NP && Fpp[jr] > 0) jr++;
                while (jl - 1 >= 0 && Fpp[jl - 1] > 0) jl--;
                double sR_conv = P0 + jr * DS, sL_conv = P0 + jl * DS;   /* F''_lo > 0 on [sL_conv, sR_conv] */
                for (int a = bestA; a >= 0; a--)
                {
                    if (!(mA[a] >= 0)) continue;
                    double smin = 1 / (ALIST[a] * ALIST[a]) * (1 - 1e-15);
                    double p2 = 1e300, p2t = 1e300;
                    for (int i = 0; i + 1 < NG; i++)
                    {
                        double s0 = SG[i], s1 = SG[i + 1];
                        if (s1 <= smin) continue;
                        if (big && s0 >= S20 - 1e-9) continue;
                        if (s0 >= z0 && s1 <= z1) continue;          /* inside Z(eps) */
                        /* lower bounds: bnd one rounding (dn), tb at most 5 roundings and the factor (1 - 1e-12), with
                           n - se exact when se >= n/2 and one rounding otherwise; m > 0 is a minimum of lower bounds */
                        int left = s1 <= n + 1e-9;
                        double v = left ? vL[i] : vR[i];
                        double bnd = dn(v / (v >= 0 ? s1 : s0)), tb = -1;
                        if (left && s0 >= sL_conv - 1e-9)
                        {
                            double m = 1e300;
                            for (int j = (int) floor((s0 - P0) / DS + 1e-9); j < jn; j++) m = fmin(m, Fpp[j]);
                            double se = fmin(s1, z0);
                            tb = 0.5 * m * (n - se) * (n - se) / se * (1 - 1e-12);
                        }
                        if (!left && s1 <= sR_conv + 1e-9)
                        {
                            double m = 1e300;
                            for (int j = jn; j < (int) ceil((s1 - P0) / DS - 1e-9); j++) m = fmin(m, Fpp[j]);
                            double se = fmax(s0, z1);
                            tb = 0.5 * m * (se - n) * (se - n) / se * (1 - 1e-12);
                        }
                        p2t = fmin(p2t, fmax(tb, 0));
                        p2 = fmin(p2, fmax(bnd, tb));
                    }
                    /* CL eps^2/(2 n^2): eps within 2u of k/100, so at most 7 roundings (dn); TA/SMAX one */
                    if (big) p2 = fmin(p2, dn(CL * eps * eps / (2.0 * n * n)));
                    else p2 = fmin(p2, fmin(dn(TA / SMAX), -sR_hi));
                    if (verbose) printf("    A=%.2f P2=%.4e (Taylor alone %.4e)\n", ALIST[a], p2, p2t);
                    if (p2 > delta * (1 + 1e-12)) { odA = ALIST[a]; odeps = eps; odc = kin > 0 ? ceA[kout] : 0; odP2 = p2; odH = Hin; odein = 0.01 * kin; break; }
                }
            }
        }
        fp_check();   /* no record is printed after a floating-point exception */
        printf("{\"q\": [\"%s\", \"%s\"], \"n\": %d, \"eta\": %d, \"cvx\": %d, \"Fpp_min\": %.6e, \"kL\": %.6e, \"kR\": %.6e, "
               "\"Fn\": [%.15f, %.15f], \"c2_hi\": %.15f, \"g_lo\": %.15f, \"sigR_hi\": %.6e, \"sigC_hi\": %.6e, \"TA\": %.6e, \"TB\": %.6e, ",
               argv[1], argv[2], n, eta, cvx, Fmin, kL, kR, Fn_lo, Fn_hi, c2_hi, g_lo, sR_hi, sC_hi, TA, TB);
        printf("\"A\": [");
        for (int a = 0; a < NA; a++) printf("%s%.2f", a ? ", " : "", ALIST[a]);
        printf("], \"mA\": [");
        for (int a = 0; a < NA; a++) printf("%s%.4e", a ? ", " : "", mA[a]);
        printf("], \"tauB\": [");
        for (int a = 0; a < NA; a++) printf("%s%.4e", a ? ", " : "", tauB[a]);
        printf("], \"slackB\": [");
        for (int a = 0; a < NA; a++) printf("%s%.4e", a ? ", " : "", slackB[a]);
        char bA[16] = "null", bB[16] = "null";
        if (bestA >= 0) snprintf(bA, sizeof bA, "%.2f", ALIST[bestA]);
        if (bestB >= 0) snprintf(bB, sizeof bB, "%.2f", ALIST[bestB]);
        printf("], \"bestA\": %s, \"c\": %.6e, \"bestB\": %s", bA, cq, bB);
        if (n % 2 && bestA >= 0)
            printf(", \"delta\": %.6e, \"oddA\": %.2f, \"odd_eps_in\": %g, \"odd_eps\": %g, \"odd_c\": %.6e, \"odd_P2\": %.6e, \"odd_H\": %.6e, "
                   "\"lcc_eps\": %.2f",
                   delta, odA, odein, odeps, odc, odP2, odH, lcceps);
        printf("}\n");
        oddA_all[n - nlo] = odA;
        arb_clear(t); arb_clear(u); arb_clear(v); arb_clear(rs);
    }
    fp_check();
    printf("RESULT q=[%s,%s] n=%d..%d h2/8=%.3e", argv[1], argv[2], nlo, nhi, W.h2over8);
    for (int n = nlo; n <= nhi; n++)
    {
        char bA[16] = "-", bB[16] = "-";
        if (bestA_all[n - nlo] >= 0) snprintf(bA, sizeof bA, "%.2f", ALIST[bestA_all[n - nlo]]);
        if (bestB_all[n - nlo] >= 0) snprintf(bB, sizeof bB, "%.2f", ALIST[bestB_all[n - nlo]]);
        if (n % 2 && bestA_all[n - nlo] >= 0)
        {
            if (oddA_all[n - nlo] > 0) snprintf(bA, sizeof bA, "%.2fo", oddA_all[n - nlo]);
            else snprintf(bA, sizeof bA, "%.2fx", ALIST[bestA_all[n - nlo]]);
        }
        printf(" %d:%s/%s", n, bA, bB);
    }
    printf("\n");
    return 0;
}
