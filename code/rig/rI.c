/* Region I lemma on a window of exponents.
 *
 * Claim checked: for every q in [q0, q1] and every s >= 2,
 *     G_q(s) = int_0^inf (1 - |phi_q(u)|^s)/u^2 du  >=  (pi/2) sqrt(s) c*(q),
 * i.e. F_q(s) >= c*(q). The window must not contain 4/3 in its interior (c* = c2 below, g above).
 *
 * Method. Work in alpha = 1/q; the window is [a1, a0] = [1/q1, 1/q0], h = a0 - a1.
 *  (1) Interpolation: for f smooth on the window, f >= min(f(a0), f(a1)) - (h^2/8) sup|f''|.
 *      G_q(s) is enclosed at the two exact endpoints by the phi engine; sup |d^2 G/d alpha^2| is
 *      bounded with Lambda_k(u) >= sup |d^k phi/d alpha^k| (explicit Gamma-function expectations,
 *      X = Y^{1-alpha} with Y ~ Gamma(alpha)) and |phi| <= min(1, D/u), D = 4 f_max.
 *      Closed-form targets (c2, g, theta, m2) are handled by Taylor series on the alpha-ball.
 *  (2) s in [2, s1]: G is concave in s and G(2) >= (pi/2) sqrt2 c*, so G(s1) >= the tangent value
 *      of (pi/2) c* sqrt(s) at s = 2 gives the claim on [2, s1].
 *      s in [s1, S]: chords on a grid, margins against the concavity gap of sqrt(s).
 *  (3) s >= S: either
 *      (T) crude tail: G(s) - (pi/2) sqrt(s) c* >= (pi/2) sqrt(s) (g - c*) - int_{u1}^inf |phi|^S/u^2,
 *          u1 = sqrt(2/m2) (envelope range), which increases in s; or
 *      (L) lambda-monotonicity: with v = sqrt(m2) u, psi(v) = phi(u), E = exp(-v^2/2),
 *          Q = (1 - theta v^2/2)^{1/theta}: if |psi| <= Q on [0, rho], |psi| <= lambda on [rho, inf),
 *          Q(rho) = lambda, then G(S) >= (pi/2) sqrt(S) c* and L'(S) >= 0 imply the claim for s >= S,
 *          L(s) = int ((E/lambda)^s - 1_{v<rho} (Q/lambda)^s)/v^2 dv (convex in s, L' increasing in theta).
 *
 * Usage: rI q0 q1 [verbose]   (q0 < q1 decimal strings, converted exactly to rationals)
 * Exit status 0 if every check passes, 2 otherwise.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arb_poly.h>
#include <flint/acb_calc.h>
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

/* ------------------------------------------------------------------ L'(theta, lambda, s) */

typedef struct { double th, lam, s; int part; } Lp_param;

static int Lp_integrand(acb_ptr out, const acb_t v, void * param, slong order, slong prec)
{
    Lp_param * P = (Lp_param *) param;
    acb_t a, b, t, w, v2;
    arb_t lam, th, s;
    acb_init(a); acb_init(b); acb_init(t); acb_init(w); acb_init(v2);
    arb_init(lam); arb_init(th); arb_init(s);
    arb_set_d(lam, P->lam); arb_set_d(th, P->th); arb_set_d(s, P->s);
    acb_mul(v2, v, v, prec);
    /* a = -v^2/2 - log lambda */
    acb_mul_2exp_si(a, v2, -1); acb_neg(a, a);
    arb_log(lam, lam, prec);
    arb_sub(acb_realref(a), acb_realref(a), lam, prec);
    /* e^{s a} a */
    acb_mul_arb(t, a, s, prec); acb_exp(t, t, prec); acb_mul(w, t, a, prec);
    if (P->part == 0)
    {
        /* b = log(1 - theta v^2/2)/theta - log lambda */
        acb_mul_arb(t, v2, th, prec); acb_mul_2exp_si(t, t, -1);
        acb_sub_ui(t, t, 1, prec); acb_neg(t, t);
        acb_log_analytic(t, t, order != 0, prec);
        acb_div_arb(b, t, th, prec);
        arb_sub(acb_realref(b), acb_realref(b), lam, prec);
        acb_mul_arb(t, b, s, prec); acb_exp(t, t, prec); acb_mul(t, t, b, prec);
        acb_sub(w, w, t, prec);
    }
    acb_div(out, w, v2, prec);
    acb_clear(a); acb_clear(b); acb_clear(t); acb_clear(w); acb_clear(v2);
    arb_clear(lam); arb_clear(th); arb_clear(s);
    return 0;
}

/* rigorous lower bound of L'(s) (theta, lambda exact doubles); rho = Q^{-1}(lambda) */
static double Lprime_lower(double th, double lam, double s, double * rho_out)
{
    slong prec = PREC;
    arb_t rho, t, u;
    arb_init(rho); arb_init(t); arb_init(u);
    /* rho^2 = 2 (1 - lambda^theta)/theta */
    arb_set_d(t, lam); arb_set_d(u, th); arb_pow(t, t, u, prec);
    arb_sub_ui(t, t, 1, prec); arb_neg(t, t); arb_mul_2exp_si(t, t, 1); arb_div(t, t, u, prec);
    arb_sqrt(rho, t, prec);
    double rho_d = arf_get_d(arb_midref(rho), ARF_RND_NEAR);
    if (rho_out) *rho_out = ub(rho);
    acb_calc_integrate_opt_t opt;
    acb_calc_integrate_opt_init(opt);
    opt->eval_limit = 2000000; opt->depth_limit = 200;
    mag_t tol; mag_init(tol); mag_set_ui_2exp_si(tol, 1, -40);
    acb_t a, b, r; acb_init(a); acb_init(b); acb_init(r);
    arb_t sum; arb_init(sum); arb_zero(sum);
    Lp_param P = { th, lam, s, 0 };
    /* [0, rho]: the integrand is >= 0 (E >= Q >= lambda there), drop [0, 1e-3] and the rounding
       sliver at rho; integrate [1e-3, rho_lo] */
    double rho_lo = lb(rho);
    acb_set_d(a, 1e-3); acb_set_d(b, rho_lo);
    acb_calc_integrate(r, Lp_integrand, &P, a, b, prec, tol, opt, prec);
    arb_add(sum, sum, acb_realref(r), prec);
    /* [rho, V]: e^{s a} a / v^2; it is >= 0 up to rho_E = sqrt(2 log(1/lambda)) > rho, so integrating
       from rho_hi drops a nonnegative sliver */
    {   /* the sliver [rho, ub(rho)] dropped below must lie where the integrand is >= 0: ub(rho) <= rho_E */
        arb_t rE; arb_init(rE);
        arb_set_d(rE, lam); arb_inv(rE, rE, prec); arb_log(rE, rE, prec); arb_mul_2exp_si(rE, rE, 1);
        arb_sqrt(rE, rE, prec);
        arb_set_d(t, ub(rho));
        if (!arb_le(t, rE)) { fprintf(stderr, "Lprime_lower: rho is not below rho_E\n"); exit(1); }
        arb_clear(rE);
    }
    P.part = 1;
    double V = 12.0;
    acb_set_d(a, ub(rho)); acb_set_d(b, V);
    acb_calc_integrate(r, Lp_integrand, &P, a, b, prec, tol, opt, prec);
    arb_add(sum, sum, acb_realref(r), prec);
    /* tail: >= -(1/(2 lambda^s)) e^{-s V^2/2}/(s V). Its size is bounded above: s V and -s V^2/2 are exact (s is a grid
       value with few significant bits), exp_up is an upper bound that does not underflow, and the 4 roundings are
       covered by the factor 1.01; dn_sub rounds the difference down */
    double tail = 0.5 * pow(lam, -s) * exp_up(-s * V * V / 2) / (s * V);
    double res = dn_sub(lb(sum), tail * 1.01);
    (void) rho_d;
    acb_clear(a); acb_clear(b); acb_clear(r); arb_clear(sum); mag_clear(tol);
    arb_clear(rho); arb_clear(t); arb_clear(u);
    return res;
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

/* upper bound of int_{u1}^inf sup_W |phi|^S / u^2, S <= 56. Error budget: on a cell, v >= sup |phi| (as in
   sup_phi_from) and int_a^b du/u^2 = (b - a)/(a b), b - a exact (Sterbenz); pow_up is an upper bound that does not
   underflow; so a term takes at most 4 roundings. The term beyond U (U is below the end of the table) takes 4, and S
   more from the rounding of D/U. The at most 20001 nonnegative terms are added with a relative error below 20000 u;
   in all below 2.3e-12, covered by the factor 1 + 1e-9. */
static double tail_T(const endp_t * E, const lam_t * L, double u1, double S)
{
    int i0 = (int) floor((u1 - C0) / CW) - 1;
    if (i0 < 0) return INFINITY;   /* u1 below the tables (never: u1 >= 1.4) */
    double sum = 0;
    for (int i = i0; i < NCELL; i++)
    {
        double a = (C0 + i * CW) * (1 - 1e-12), b = (C0 + (i + 1) * CW) * (1 + 1e-12);
        double v = fmin(1.0, fmin(E->phisup[i], L->D / a));
        sum += pow_up(v, S) * ((b - a) / (a * b));
    }
    double U = C0 + NCELL * CW;
    sum += pow_up(L->D / U, S) / ((S + 1) * U);
    return sum * (1 + 1e-9);
}

/* ------------------------------------------------------------------ main */

static const double SGRID[] = {2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10,
                               12, 14, 16, 18, 20, 24, 28, 32, 40, 48, 56};
#define NS ((int)(sizeof(SGRID)/sizeof(SGRID[0])))

int main(int argc, char ** argv)
{
    if (argc < 3) { fprintf(stderr, "usage: rI q0 q1 [verbose]\n"); return 1; }
    verbose = argc > 3 ? atoi(argv[3]) : 0;
    window_t W;
    slong prec = PREC;
    for (int k = 0; k < 2; k++) { fmpq_init(W.q[k]); parse_dec(W.q[k], argv[1 + k]); arb_init(W.al[k]); }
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
    {
        fmpq_t f; fmpq_init(f); fmpq_set_si(f, 4, 3);
        int c0 = fmpq_cmp(W.q[0], f), c1 = fmpq_cmp(W.q[1], f);
        if (fmpq_cmp(W.q[0], W.q[1]) > 0) { fprintf(stderr, "q0 > q1\n"); return 1; }
        if (c0 < 0 && c1 > 0) { fprintf(stderr, "window straddles 4/3\n"); return 1; }
        W.below = (c1 <= 0);
        fmpq_clear(f);
    }
    double pi_dn = M_PI, pi_up = M_PI * (1 + 1e-15);   /* pi_dn < pi < pi_up (M_PI = pi (1 - 3.9e-17)) */
    int fail = 0;

    /* closed-form window constants */
    int wc = W.below ? W_C2 : W_G;
    double cs_lo, cs_hi, cs_d2, cs_k[4];
    wbounds(&cs_lo, &cs_hi, cs_k, &cs_d2, wc, &W);
    double th_lo, th_hi; wbounds(&th_lo, &th_hi, NULL, NULL, W_THETA, &W);
    double m2_lo, m2_hi; wbounds(&m2_lo, &m2_hi, NULL, NULL, W_M2, &W);
    double gc_lo = 0, gc_hi = 0; if (W.below) wbounds(&gc_lo, &gc_hi, NULL, NULL, W_GMC2, &W);
    lam_t L; lam_init(&L, W.aW);
    if (verbose > 2)
        printf("lam: psi1=%g eb=(%g,%g,%g) e2=(%g,%g,%g,%g,%g)\n", L.psi1, L.eb_abslog, L.eb_log2, L.eb_logL,
               L.e2_L, L.e2_abslog, L.e2_log2, L.e2_logL, L.e2_L2m);
    if (verbose)
        printf("window q=[%s,%s] h^2/8=%.3e c*=[%.6f,%.6f] |c*''|<=%.3f theta>=%.4f m2 in [%.4f,%.4f] g-c*>=%.6f D=%.3f A1=%.2f A2=%.2f\n",
               argv[1], argv[2], W.h2over8, cs_lo, cs_hi, cs_d2, th_lo, m2_lo, m2_hi, gc_lo, L.D, L.A1, L.A2);

    endp_t * E = malloc(sizeof(endp_t));
    endp_init(E, &W, &L);
    EG = E;
    if (verbose > 2)
        for (double u = 0.5; u < 8; u += 0.5) printf("  sup|phi| from u=%.1f: %.4f\n", u, sup_phi_from(E, &L, u));

    /* ---- choose the large-s argument and S */
    int iS_T = -1, iS_L = -1;
    double U2 = 30.0;
    if (W.below && gc_lo > 0)
    {
        double u1 = sqrt(2 / m2_hi) * (1 - 1e-12);   /* <= sqrt(2/m2): three roundings, factor 1 - 1e-12 */
        for (int i = 0; i < NS; i++)
        {
            /* both sides directed: T is an upper bound, lhs a lower bound (pi_dn, gc_lo > 0 lower bounds, three
               roundings, factor 1 - 1e-12) */
            double T = tail_T(E, &L, u1, SGRID[i]);
            double lhs = pi_dn / 2 * sqrt(SGRID[i]) * gc_lo * (1 - 1e-12);
            if (verbose > 1) printf("  crude tail S=%g: (pi/2)sqrt(S)(g-c*)=%.3e T=%.3e\n", SGRID[i], lhs, T);
            if (lhs >= T) { iS_T = i; break; }
        }
    }
    double lam_used = 0, rho_used = 0, Lp_val = 0;
    {
        /* lambda: on [rho, sqrt2] the envelope lemma gives 0 <= psi <= Q <= Q(rho) = lambda, so only
           v >= sqrt2, i.e. u >= sqrt(2/m2) >= sqrt(2/m2_hi), needs the sup check */
        if (!(th_lo > 0)) { fprintf(stderr, "theta_lo <= 0\n"); return 1; }
        double th = th_lo * (1 - 1e-12);   /* 0 < th < theta */
        double lam_min;                    /* lambda >= Q(sqrt2) = (1 - th)^{1/th}: rho <= sqrt2 (in arb, rounded up) */
        {
            arb_t x, y; arb_init(x); arb_init(y);
            arb_set_d(x, th); arb_inv(y, x, prec); arb_sub_ui(x, x, 1, prec); arb_neg(x, x); arb_pow(x, x, y, prec);
            lam_min = ub(x);
            arb_clear(x); arb_clear(y);
        }
        double u0 = sqrt(2 / m2_hi) * (1 - 1e-12);
        double sp = sup_phi_from(E, &L, u0);
        /* fl(x + 1e-9) >= x + 1e-9 - 2u, and the rounding up to six decimals below loses at most 2u lam: lam is above
           fmax(lam_min, sp) */
        double lam = fmax(lam_min, sp) + 1e-9;
        lam = ceil(lam * 1e6) / 1e6;
        lam_used = lam;
        if (lam_used > 0 && lam_used < 1)   /* the lemma needs lambda < 1 */
        {
            rho_used = sqrt(2 * (1 - pow(lam, th)) / th);   /* printed only; Lprime_lower encloses rho in arb */
            for (int i = 0; i < NS; i++)
            {
                if (iS_T >= 0 && i >= iS_T) break;
                double lp = Lprime_lower(th, lam_used, SGRID[i], NULL);
                if (verbose > 1) printf("  L'(%g) >= %.5f (theta=%.4f lambda=%.4f)\n", SGRID[i], lp, th, lam_used);
                if (lp >= 0) { iS_L = i; Lp_val = lp; break; }
            }
        }
    }
    int iS;
    const char * how;
    if (iS_L >= 0 && (iS_T < 0 || iS_L <= iS_T)) { iS = iS_L; how = "L"; }
    else if (iS_T >= 0) { iS = iS_T; how = "T"; }
    else { iS = -1; how = "none"; }
    if (verbose)
        printf("large s: crude tail from S=%g, lambda-monotonicity from S=%g (lambda=%.4f rho=%.4f L'=%.4f) -> %s\n",
               iS_T >= 0 ? SGRID[iS_T] : -1.0, iS_L >= 0 ? SGRID[iS_L] : -1.0, lam_used, rho_used, Lp_val, how);
    if (iS < 0) { fp_check(); printf("RESULT q=[%s,%s] FAILED (no large-s argument)\n", argv[1], argv[2]); return 2; }

    /* ---- G at the endpoints and the chord checks.
       Error budget of the margins: marg and margt are lower bounds of the margins. Gk is a lower bound of G_k; every
       subtracted quantity is a sum of nonnegative terms, each an upper bound up to at most 5 roundings (pi_up, cs_hi,
       cs_k, cs_d2, M2 and eps are upper bounds, SGRID values and their differences are exact), and the sum adds at most
       3 more; the factor 1 + 1e-14 = 1 + 90u covers these 8 and its own; dn_sub rounds the difference down. */
    double worst = 1e9;
    double kmax = pi_up / 2 * cs_hi;
    arb_t s, G; arb_init(s); arb_init(G);
    for (int i = 0; i <= iS; i++)
    {
        double si = SGRID[i];
        double Gk[2];
        for (int k = 0; k < 2; k++)
        {
            arb_set_d(s, si);
            lq_G(G, E->ctx[k], s, prec);
            Gk[k] = lb(G);
        }
        double M2 = M2_bound(&L, si, U2);
        /* the width of the enclosure of the part over [U2, inf): S + 4 roundings (S from D/U2), factor 1 + 1e-12 */
        double eps = pow_up(L.D / U2, si) / ((si + 1) * U2) * (1 + 1e-12);
        double interp = W.h2over8 * M2 + eps;   /* 2 roundings */
        /* chord margin e_k = G_k - (pi/2) sqrt(s) c*_k (c*_k upper bound) */
        double need = 0;   /* 4 roundings */
        if (i > 0) { double d = si - SGRID[i-1]; need = fmax(need, d * d / (32 * pow(SGRID[i-1], 1.5))); }
        if (i < iS) { double d = SGRID[i+1] - si; need = fmax(need, d * d / (32 * pow(si, 1.5))); }
        need *= kmax;
        double sub = interp + W.h2over8 * pi_up / 2 * sqrt(si) * cs_d2 + need;   /* terms: 2, 4, 4 roundings */
        double m = 1e9;
        for (int k = 0; k < 2; k++)
            m = fmin(m, dn_sub(Gk[k], (pi_up / 2 * sqrt(si) * cs_k[2*k+1] + sub) * (1 + 1e-14)));
        double marg = m;
        worst = fmin(worst, marg);
        if (verbose)
            printf("  s=%-5g G=(%.6f,%.6f) M2<=%.1f interp=%.2e chord-need=%.2e margin=%+.3e%s\n",
                   si, Gk[0], Gk[1], M2, interp, need, marg, !(marg >= 0) ? "  FAIL" : "");
        if (!(marg >= 1e-12)) fail = 1;   /* marg is a lower bound, so marg >= 0 would do; the old slack is kept */
        if (i == 0)
        {
            /* tangent trick on [2, s1]: G(s1) >= (1 + (s1-2)/4) (pi/2) sqrt2 c*. K1: 3 roundings; terms: 4, 2, 5 */
            double K1 = (1 + (si - 2) / 4) * pi_up / 2 * sqrt(2.0);
            double mt = 1e9;
            double subt = interp + W.h2over8 * K1 * cs_d2;
            for (int k = 0; k < 2; k++) mt = fmin(mt, dn_sub(Gk[k], (K1 * cs_k[2*k+1] + subt) * (1 + 1e-14)));
            double margt = mt;
            worst = fmin(worst, margt);
            if (verbose) printf("  tangent at s1=%g: margin=%+.3e%s\n", si, margt, !(margt >= 0) ? "  FAIL" : "");
            if (!(margt >= 1e-12)) fail = 1;
        }
    }
    fp_check();
    printf("RESULT q=[%s,%s] S=%g via %s worst=%.3e %s\n", argv[1], argv[2], SGRID[iS], how, worst, fail ? "FAILED" : "OK");
    arb_clear(s); arb_clear(G);
    return fail ? 2 : 0;
}
