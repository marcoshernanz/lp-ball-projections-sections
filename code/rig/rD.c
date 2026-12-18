/* Large n, odd dimensions: the quantities of the diagonal comparison, on a window of exponents.
 *
 * Notation as in rS.c (phi = phi_q, u the variable of phi, D the bound |phi(u)| <= D/u). For odd n let
 *     delta_n = (4/(pi sqrt n)) int_{phi < 0} |phi(u)|^n du/u^2      (E|S(d_n)| = F_q(n) + delta_n),
 * and, for 0 < eps < 1, V_t = [sqrt(1 - eps) t, sqrt(1 + eps) t] and M(t) = sup_{V_t} |phi|. The program bounds, for
 * every q in [q0, q1] (phi > 0 on [0, u0], u0 = vc/sqrt(m2_hi), which cvxL.py certifies: 1 + delta > 0 on [0, vc]):
 *   delta  >= (4/(pi sqrt n)) int_{u0}^inf |phi|^n du/u^2  >= delta_n,
 *   mu     >= sup_{u >= u0} |phi|  (so sqrt(n+2) delta_{n+2} <= mu^2 sqrt(n) delta_n for the bound above),
 *   Mstar  >= sup_{u >= sqrt(1 - eps) u0} |phi|,
 *   H      >= (4/pi) (n/(1 - eps))^2 n^{-1/2} int_{u0}^inf (b2 M^{n-1} + (n - 1) b1^2 M^{n-2}) dt/t^2,
 * with b1 = sqrt(1+eps) t sqrt(m2)/2 >= |v phi'(v)|/2 and b2 = ((1+eps) t^2 m2 + sqrt(1+eps) t sqrt(m2))/4
 * >= |v^2 phi''(v) - v phi'(v)|/4 on V_t (|phi'| <= E|X| <= sqrt(m2), |phi''| <= m2). H bounds the second derivative
 * of Rtilde(x) = (4/pi) int_{U_-} (-prod_j phi(sqrt(x_j) u)) du/u^2, U_- = {u : phi(u/sqrt n) < 0}, at the points
 * x of the simplex with |n x_j - 1| <= eps, in units of |w|^2 (see largeN.py).
 * In the sums over the cells of the tables, M on a t-cell [a, b] is the largest table value over the cells that
 * meet [sqrt(1 - eps) a, sqrt(1 + eps) b]; beyond the tables |phi(u)| <= D/u.
 *
 * Usage: rD q0 q1 n eps vc [verbose]
 * Prints one RESULT line; exit status 0 (the program certifies bounds, the inequalities are checked in largeN.py).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arb_poly.h>
#include <flint/acb_calc.h>
#include "integ.h"

#pragma clang diagnostic ignored "-Wunused-function"   /* helpers shared with rS.c */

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

/* Directed conversions of the bounds of a ball. A NaN bound ends the run with no verdict: fmin and fmax ignore a NaN
   argument, so a NaN could otherwise disappear from a bound without raising a floating-point exception. */
static double nan_exit(double d) { if (isnan(d)) { fprintf(stderr, "NaN enclosure\n"); exit(1); } return d; }
static double ub(const arb_t x)
{
    arf_t t; arf_init(t); arb_get_ubound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_CEIL); arf_clear(t);
    return nan_exit(d);
}
static double lb(const arb_t x)
{
    arf_t t; arf_init(t); arb_get_lbound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_FLOOR); arf_clear(t);
    return nan_exit(d);
}

/* Error budgets of the double-precision bounds. By fpsafe.h every operation is correctly rounded: the result is
   x (1 + d), |d| <= u = 2^-53 (also pow, exp, log, sqrt, which are evaluated at the exact double arguments). A value
   built with +, *, / from nonnegative bounds (upper bounds in numerators, lower bounds in denominators) with r
   roundings on every path is at least (1 - u)^r >= 1 - r u times the bound it stands for (for a recursive sum of n
   terms, r includes the n - 1 additions); a factor 1 + c with c >= 1.01 (r + 1) u then gives an upper bound (lower
   bounds likewise). M_PI is below pi by a relative 3.9e-17 < u and is counted as one rounding. pow(x, y) with x itself
   carrying a relative error r u carries y r u more. The constants: fl(1 - 1e-15) = 1 - 9u, fl(1 + 1e-15) = 1 + 10u,
   fl(1 + 1e-14) = 1 + 90u, fl(1 - 1e-12) = 1 - 9007u, fl(1 + 1e-12) = 1 + 9008u, fl(1 + 1e-9) = 1 + 9007200u.
   Differences: if a <= A and b >= max(B, 0), dn_sub(a, b) <= A - B. Proof: let a' = fl(a (1 - 9u)) <= a (1 - 9u)(1 + u)
   for a >= 0, a' = fl(a (1 + 10u)) <= a (1 + 10u)(1 - u) for a < 0, and b' = fl(b (1 + 10u)) >= b (1 + 10u)(1 - u),
   b' >= 0. If a >= 0: fl(a' - b') <= a' - b' + u (a' + b') <= a (1 - 9u)(1 + u)^2 - b (1 + 10u)(1 - u)^2 <= a - b.
   If a < 0: a' - b' <= 0, so fl(a' - b') <= (a' - b')(1 - u) <= (a - b)(1 + 10u)(1 - u)^2 <= a - b. Likewise
   up_add(a, b) = -dn_sub(-a, b) >= A + B if a >= A and b >= max(B, 0). */
static double dn_sub(double a, double b) { return a * (a >= 0 ? 1 - 1e-15 : 1 + 1e-15) - b * (1 + 1e-15); }
static double up_add(double a, double b) { return -dn_sub(-a, b); }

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
    /* h^2/8 sup|f''| rounded up (two roundings, factor 1 + 1e-12); the sum and the difference rounded outward */
    *lo = dn_sub(vlo, W->h2over8 * s2 * (1 + 1e-12));
    *hi = up_add(vhi, W->h2over8 * s2 * (1 + 1e-12));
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
        double sf = 1 + 1e-14;   /* covers the at most 4 roundings of each product below */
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
   Double arithmetic with a relative safety factor: every candidate in fmin is a product of nonnegative upper bounds
   and the sum takes at most 5 roundings in all, so the factor 1 + 1e-12 makes the result an upper bound. */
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

/* sup over the window of |d^2/d alpha^2 int_0^U2 (1 - |phi|^s)/u^2 du|, 2 <= s <= 1000.
   Error budget. The cells [a, b], b = fl(a + du), tile [du, b_end] (each b is the next a) and b_end >= U2 is checked;
   on [a, b] the integrand is at most (s (s-1) Phi^{s-2} Lambda_1(b)^2 + s Phi^{s-1} Lambda_2(b)) / a^2, which increases
   in Phi >= sup |phi|. The computed D/a may be below D/a by a factor 1 - u, so the powers of Phi may be low by a factor
   (1 - u)^s; pow_up (an upper bound that does not underflow) and the other operations of a term add at most 9
   roundings (b - a is exact, Sterbenz). So each term is at least (1 - (s + 9) u) times a bound of its cell (the first
   cell: 7 roundings), and the at most 4000 nonnegative terms are added with a relative error below 4000 u: in all
   below 5.6e-13, covered by the factor 1 + 1e-9. */
static double cell_phi(double a);   /* sup_W |phi| on [a, a + 0.01], from the endpoint data */
static double M2_bound(const lam_t * L, double s, double U2)
{
    double du = 0.01, sum = 0, b = du;
    int nt = 1;
    /* first cell [0, du]: Lambda_k <= A_k u^2, Phi <= 1 */
    sum += du * (s * (s - 1) * L->A1 * L->A1 * du * du + s * L->A2);
    for (double a = du; a < U2 - 1e-12; a += du)
    {
        b = a + du;
        double Phi = fmin(1.0, fmin(L->D / a, cell_phi(a)));
        double l1 = Lam1(L, b), l2 = Lam2(L, b);
        double v = (s * (s - 1) * pow_up(Phi, s - 2) * l1 * l1 + s * pow_up(Phi, s - 1) * l2) / (a * a);
        sum += (b - a) * v;
        nt++;
    }
    if (!(b >= U2) || nt > 4000 || !(s >= 2 && s <= 1000)) { fprintf(stderr, "M2_bound: bad range\n"); exit(1); }
    return sum * (1 + 1e-9);
}

/* ------------------------------------------------------------------ endpoint data */

#define NCELL 20000
#define CW 0.002      /* cells [0.2 + i CW, 0.2 + (i+1) CW] for sup |phi| */
#define C0 0.2

typedef struct
{
    phi_ctx_t ctx[2];
    double phisup[NCELL];  /* max_k sup_{cell} |phi_{q_k}| + h^2/8 Lambda_2(cell end) */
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
        /* the cell, widened by a relative 1e-12 so that consecutive cells overlap: with x_i = C0 + i CW (exact real
           value), the computed a <= x_i (1 - 1e-12)(1 + 3u) < x_i and b > x_{i+1}; the same expressions are used in
           every later loop over the cells, so they give the same doubles */
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        double mx = 0;
        for (int k = 0; k < 2; k++)
        {
            set_iv(acb_realref(z), a, b, PREC);
            arb_zero(acb_imagref(z));
            if (!phi_eval(f, z, E->ctx[k], PREC)) { mx = 1e9; break; }
            acb_abs(m, f, PREC);
            mx = fmax(mx, ub(m));
        }
        /* two roundings in the product (factor 1 + 1e-12), then the sum and the factor 1 + 1e-15 = 1 + 10u */
        E->phisup[i] = (mx + W->h2over8 * Lam2(L, b) * (1 + 1e-12)) * (1 + 1e-15);
    }
    acb_clear(z); acb_clear(f); arb_clear(m);
}

static const endp_t * EG = NULL;
static double cell_phi(double a)
{
    if (!EG) return 1.0;
    /* one extra cell on each side absorbs the rounding of the indices: for 0 < a <= 41 the computed (a - C0)/CW is
       within 2.01 u * 20500 < 5e-12 of the exact value, so x_{i0} <= a and x_{i1} >= fl(a + 0.01), the b of
       M2_bound */
    int i0 = (int) floor((a - C0) / CW) - 1, i1 = (int) ceil((a + 0.01 - C0) / CW) + 1;
    if (i0 < 0) return 1.0;
    if (i1 > NCELL) return 1.0;
    double mx = 0;
    for (int i = i0; i < i1; i++) mx = fmax(mx, EG->phisup[i]);
    return mx;
}

/* sup over the window and u >= u0 of |phi_q(u)|. The cells from i0 cover u0 (x_{i0} <= u0 as in cell_phi) up to the
   end of the table, which is above U (1 + 9e-13), so fl(D/U) >= D/u beyond it; fl(D/a) >= D/x_i because the computed
   a is below x_i by a relative 1e-12 - 3u; after the break, D/u < D/x_i <= mx on the later cells. */
static double sup_phi_from(const endp_t * E, const lam_t * L, double u0)
{
    int i0 = (int) floor((u0 - C0) / CW) - 1;
    if (i0 < 0) return 1.0;
    double mx = 0;
    double Uend = C0 + NCELL * CW;
    for (int i = i0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12);
        double v = fmin(E->phisup[i], L->D / a);
        mx = fmax(mx, v);
        if (L->D / a <= mx) break;   /* beyond, D/u <= mx */
    }
    mx = fmax(mx, fmin(1.0, L->D / Uend));
    return mx;
}

/* ------------------------------------------------------------------ main */


/* ------------------------------------------------------------------ main */

int main(int argc, char ** argv)
{
    if (argc < 6) { fprintf(stderr, "usage: rD q0 q1 n eps vc [verbose]\n"); return 1; }
    verbose = argc > 6 ? atoi(argv[6]) : 0;
    int n = atoi(argv[3]);
    /* eps is rounded up and vc down: every bound below increases with eps and as vc decreases */
    double eps, vc;
    {
        arb_t x; arb_init(x);
        if (arb_set_str(x, argv[4], PREC)) { fprintf(stderr, "bad eps\n"); return 1; }
        eps = ub(x);
        if (arb_set_str(x, argv[5], PREC)) { fprintf(stderr, "bad vc\n"); return 1; }
        vc = lb(x);
        arb_clear(x);
    }
    if (n < 5 || n > 1000 || !(eps > 0 && eps < 0.5) || !(vc > 0.3)) { fprintf(stderr, "bad n/eps/vc\n"); return 1; }
    window_t W;
    slong prec = PREC;
    for (int k = 0; k < 2; k++) { fmpq_init(W.q[k]); parse_dec(W.q[k], argv[1 + k]); arb_init(W.al[k]); }
    if (fmpq_cmp(W.q[0], W.q[1]) >= 0) { fprintf(stderr, "need q0 < q1\n"); return 1; }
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
    double m2_lo, m2_hi; wbounds(&m2_lo, &m2_hi, NULL, NULL, W_M2, &W);
    lam_t L; lam_init(&L, W.aW);
    endp_t * E = malloc(sizeof(endp_t));
    endp_init(E, &W, &L);
    EG = E;
    /* Error budget. sm_hi >= sqrt(m2), sl <= sqrt(1 - eps), su >= sqrt(1 + eps) (at most 3 roundings, factors
       1 -+ 1e-15). u0 <= (1 - 9005u) vc/sqrt(m2), and the computed (u0 - C0)/CW exceeds the exact value by at most
       2.01u (u0 - C0)/CW, so x_{i0} <= u0 (1 + 2.01u): the cells from i0 cover u >= vc/sqrt(m2). On a cell, Ps (and
       M below) bounds sup |phi| as in sup_phi_from, int_a^b dt/t^2 = (b - a)/(a b) with b - a exact (Sterbenz), and
       pow_up is an upper bound that does not underflow. A term of dsum takes at most 4 roundings, the term beyond U
       n + 3 (n from the rounding of D/U), delta 5 more; a term of hsum at most 6, the tail term 8, H 11 more. The sums
       have at most 20001 nonnegative terms (relative error below 20000 u). In all the relative errors are below
       2.5e-12 (n <= 1000), covered by the factors 1 + 1e-9; M_PI < pi enters in denominators only. */
    double sm_hi = sqrt(m2_hi) * (1 + 1e-15);
    double u0 = vc / sm_hi * (1 - 1e-12);
    int i0 = (int) floor((u0 - C0) / CW);
    if (i0 < 1) { fprintf(stderr, "vc too small for the tables\n"); return 1; }
    double U = C0 + NCELL * CW;
    double sl = sqrt(1 - eps) * (1 - 1e-15), su = sqrt(1 + eps) * (1 + 1e-15);

    /* ---- delta_n and mu */
    double dsum = 0, mu = 0;
    for (int i = i0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        double Ps = fmin(1.0, fmin(E->phisup[i], L.D / a));
        mu = fmax(mu, Ps);
        dsum += pow_up(Ps, n) * ((b - a) / (a * b));
    }
    dsum += pow_up(L.D / U, n) / ((n + 1) * U);
    mu = fmax(mu, fmin(1.0, L.D / U));
    double delta = 4 / (M_PI * sqrt((double) n)) * dsum * (1 + 1e-9);

    /* ---- Mstar, from the first t-cell of H: the scan starts at or below the first table cell used for M on every
       t-cell below (the start sl a (1 - 1e-12) is at most every computed sl a, and the index computation is monotone),
       so Mstar >= M on every t-cell, and Mstar >= sup over u >= sqrt(1 - eps) u0 (as a <= u0 (1 + 2.01u)) */
    double Mstar = sup_phi_from(E, &L, sl * ((C0 + i0 * CW) * (1 - 1e-12)) * (1 - 1e-12));

    /* ---- H: t-cells [a, b] = table cells from i0 while sqrt(1 + eps) b stays in the tables */
    double hsum = 0, T = 0;
    double k1 = su * su * m2_hi / 4 * (1 + 1e-12);          /* b1^2/t^2 and the first part of b2/t^2 */
    double k2 = su * sqrt(m2_hi) / 4 * (1 + 1e-12);         /* b2/t^2 = k1 + k2/t */
    for (int i = i0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        if (su * b >= U - 2 * CW) { T = a; break; }
        int j0 = (int) floor((sl * a - C0) / CW) - 1, j1 = (int) ceil((su * b - C0) / CW) + 1;
        if (j0 < 0) { fprintf(stderr, "eps too large for the tables\n"); return 1; }
        if (j1 > NCELL) j1 = NCELL;
        double M = 0;
        for (int j = j0; j < j1; j++)
        {
            double aj = (C0 + j * CW) * (1 - 1e-12);
            M = fmax(M, fmin(1.0, fmin(E->phisup[j], L.D / aj)));
        }
        hsum += (b - a) * ((k1 + k2 / a) * pow_up(M, n - 1) + (n - 1) * k1 * pow_up(M, n - 2));
    }
    if (!(T > 1)) { fprintf(stderr, "no tail start\n"); return 1; }
    {
        /* t >= T: M <= D'/t, D' = D/sqrt(1 - eps); M^{n-1} <= M^{n-2} (D'/T < 1, checked) */
        double Dp = L.D / sl * (1 + 1e-15);
        if (!(Dp / T < 1)) { fprintf(stderr, "tail bound not small\n"); return 1; }
        double K = (k1 + k2 / T) + (n - 1) * k1;
        hsum += K * pow_up(Dp, n - 2) / ((n - 3) * pow(T, n - 3));   /* T > 1: no underflow */
    }
    double H = 4 / M_PI * pow(n / (1 - eps), 2) / sqrt((double) n) * hsum * (1 + 1e-9);
    if (verbose) printf("window q=[%s,%s] m2 in [%.6f,%.6f] D=%.4f u0=%.5f tail from t=%.3f\n", argv[1], argv[2], m2_lo, m2_hi, L.D, u0, T);
    fp_check();
    printf("RESULT q=[%s,%s] n=%d eps=%g vc=%g delta=%.6e mu=%.6f Mstar=%.6f H=%.6e m2=[%.6f,%.6f] D=%.4f\n",
           argv[1], argv[2], n, eps, vc, delta, mu, Mstar, H, m2_lo, m2_hi, L.D);
    return 0;
}
