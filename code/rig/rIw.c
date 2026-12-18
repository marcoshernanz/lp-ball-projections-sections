/* Region I with a margin, at an exact exponent q.
 *
 * Claim checked: for every s >= s_min,
 *     w(s) := s (F_q(s) - g(q)) >= kappa,
 * equivalently G_q(s) >= (pi/2) (g sqrt(s) + kappa / sqrt(s)), where G_q(s) = int_0^inf (1 - |phi|^s)/u^2 du
 * and F_q(s) = 2 G_q(s) / (pi sqrt s).
 *
 * Method.
 *  (1) s in [s_min, S]: on a grid s_0 = s_min < s_1 < ... < s_m = S. G is concave in s, sqrt(s) lies at
 *      most (s_{i+1} - s_i)^2 / (32 s_i^{3/2}) above its chord on [s_i, s_{i+1}], and 1/sqrt(s) is convex,
 *      so it lies below its chord. Hence it suffices that at both ends of every cell
 *          G(s_k) - (pi/2)(g sqrt(s_k) + kappa/sqrt(s_k)) >= (pi/2) g (s_{i+1} - s_i)^2 / (32 s_i^{3/2}).
 *  (2) s >= S: with v = sqrt(m2) u, psi(v) = phi(u), the envelope lemma 0 <= psi <= (1 - theta v^2/2)^{1/theta}
 *      <= exp(-v^2/2 - theta v^4/8) on [0, sqrt2], theta = 1 - m4/(3 m2^2), and |psi| <= lambda on
 *      [sqrt2, inf) give, for every s > 0,
 *          w(s) >= (2 sqrt(m2)/pi) B(s),
 *          B(s) = (theta/8) sqrt(pi/2) - (15 theta^2/128) sqrt(pi/2)/s
 *                 - (theta/8) e^{-s} (sqrt(2 s) + 1/sqrt(2 s)) - sqrt(s/2) lambda^s,
 *      and every subtracted term is nonincreasing in s for s >= max(1/2, 1/(2 log(1/lambda))).
 *      So (2 sqrt(m2)/pi) B(S) >= kappa and S >= that bound give the claim for s >= S.
 *  lambda is an upper bound for sup |phi(u)| over u >= sqrt(2/m2), from enclosures of phi on cells of
 *  length 0.005 up to u = 60 and |phi(u)| <= D/u beyond, rounded up to four digits.
 *
 * Usage: rIw q s_min kappa [verbose]   (q and s_min exact decimals or fractions, kappa a decimal)
 * Exit status 0 if every check passes, 2 otherwise.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "integ.h"

#define PREC 128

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

/* "a/b" or an exact decimal */
static void parse_q(fmpq_t r, const char * s)
{
    /* read exactly or not at all: "a/b" with a, b strings of digits and b > 0, or digits with at most one point */
    const char * sl = strchr(s, '/');
    size_t n = strlen(s);
    if (sl)
    {
        size_t k = (size_t) (sl - s);
        if (k == 0 || k + 1 == n || strspn(s, "0123456789") != k || strspn(sl + 1, "0123456789") != n - k - 1
            || fmpq_set_str(r, s, 10) || fmpz_is_zero(fmpq_denref(r))) { fprintf(stderr, "bad fraction %s\n", s); exit(1); }
        fmpq_canonicalise(r);
        return;
    }
    fmpz_t num, den; fmpz_init(num); fmpz_init(den);
    fmpz_one(den);
    int frac = 0, digits = 0;
    for (const char * c = s; *c; c++)
    {
        if (*c == '.' && !frac) { frac = 1; continue; }
        if (*c < '0' || *c > '9') { fprintf(stderr, "bad decimal %s\n", s); exit(1); }
        fmpz_mul_ui(num, num, 10);
        fmpz_add_ui(num, num, (ulong) (*c - '0'));
        if (frac) fmpz_mul_ui(den, den, 10);
        digits++;
    }
    if (!digits) { fprintf(stderr, "bad decimal %s\n", s); exit(1); }
    fmpq_set_fmpz_frac(r, num, den);
    fmpz_clear(num); fmpz_clear(den);
}

static void set_iv(arb_t x, double a, double b, slong prec)
{
    arf_t l, u; arf_init(l); arf_init(u);
    arf_set_d(l, a); arf_set_d(u, b);
    arb_set_interval_arf(x, l, u, prec);
    arf_clear(l); arf_clear(u);
}

/* the grid of s: steps of 1/64 from s_min up to 2.75, then 1/16 to 3.5, 1/8 to 5, 1/4 to 8, 1/2 to 12,
   1 to 20, 2 to 32, 4 to 64 (all exact binary fractions once s_min is). Any increasing sequence of doubles from s_min
   would do: the checks below are made in arb at the computed points. */
static int make_grid(double * g, int nmax, double smin)
{
    static const double lim[] = {2.75, 3.5, 5, 8, 12, 20, 32, 64};
    static const double stp[] = {1.0 / 64, 1.0 / 16, 1.0 / 8, 0.25, 0.5, 1, 2, 4};
    int n = 0;
    double s = smin;
    g[n++] = s;
    for (int k = 0; k < 8; k++)
        while (s < lim[k] && n < nmax)
        {
            double nx = s + stp[k];
            /* snap to the step's lattice so that the later grid points are round numbers */
            nx = floor(nx / stp[k] + 1e-9) * stp[k];
            if (nx <= s) nx = s + stp[k];
            s = nx;
            g[n++] = s;
        }
    return n;
}

int main(int argc, char ** argv)
{
    if (argc < 4) { fprintf(stderr, "usage: rIw q s_min kappa [verbose]\n"); return 1; }
    int verbose = argc > 4 ? atoi(argv[4]) : 0;
    slong prec = PREC;
    fmpq_t q, sm; fmpq_init(q); fmpq_init(sm);
    parse_q(q, argv[1]); parse_q(sm, argv[2]);
    arb_t K; arb_init(K);   /* kappa as a ball (decimal) */
    if (arb_set_str(K, argv[3], prec)) { fprintf(stderr, "bad kappa %s\n", argv[3]); return 1; }
    /* the chord step treats kappa/sqrt(s) as convex, which needs kappa >= 0 */
    if (!arb_is_nonnegative(K)) { fprintf(stderr, "kappa must be >= 0: %s\n", argv[3]); return 1; }

    phi_ctx_t ctx;
    phi_ctx_init(ctx, q, 61.0, 0.5, 0.4, 24, 128);

    arb_t g, m2, m4, th, t, u, v, pi, r4;
    arb_init(g); arb_init(m2); arb_init(m4); arb_init(th); arb_init(t); arb_init(u); arb_init(v);
    arb_init(pi); arb_init(r4);
    arb_const_pi(pi, prec);
    lq_g(g, ctx, prec);
    arb_set(m2, ctx->m2);
    arb_set_ui(r4, 4);
    lq_moment(m4, ctx->alpha, ctx->beta, r4, prec);
    /* theta = 1 - m4 / (3 m2^2) */
    arb_sqr(t, m2, prec); arb_mul_ui(t, t, 3, prec); arb_div(th, m4, t, prec); arb_sub_ui(th, th, 1, prec); arb_neg(th, th);
    if (!(lb(th) > 0)) { fprintf(stderr, "theta not positive\n"); return 1; }

    /* lambda >= sup_{u >= sqrt(2/m2)} |phi(u)|. Error budget: u0 <= sqrt(2/m2) (lb, then one rounding and the factor
       1 - 1e-12). The cells [a, b] (b = fl(a + CW) is the next a, the last b is 60) are widened outward by the factors
       1 -+ 1e-12 (one rounding each) and cover [u0, 60]; on [a, b], |phi(u)| <= D/u <= D/a, and the computed
       D/(a (1 - 1e-12)) (1 + 1e-15) is above D/a (three roundings, factor (1 + 10u)/(1 - 9007u)). After the break,
       fl(D/a) < lam, and for u >= b: D/u <= D/b <= (D/a)(1 - 8e-5) < fl(D/a) (CW/b >= 8e-5). Beyond 60:
       D/60 (1 + 1e-15) >= D/60 (two roundings). All other values are maxima of upper bounds. */
    double u0;
    { arb_set_ui(t, 2); arb_div(t, t, m2, prec); arb_sqrt(t, t, prec); u0 = fp_pos(lb(t)) * (1 - 1e-12); }   /* the scan divides by a >= u0 */
    double D = ub(ctx->D);
    double lam = 0;
    {
        acb_t z, f; acb_init(z); acb_init(f);
        const double CW = 0.005;
        for (double a = u0; a < 60; a += CW)
        {
            double b = fmin(a + CW, 60.0);
            set_iv(acb_realref(z), a * (1 - 1e-12), b * (1 + 1e-12), prec);
            arb_zero(acb_imagref(z));
            double s;
            if (!phi_eval(f, z, ctx, prec)) s = 1.0;
            else { acb_abs(t, f, prec); s = ub(t); }
            s = fmin(s, D / (a * (1 - 1e-12)) * (1 + 1e-15));
            if (s > lam) lam = s;
            if (D / a < lam) break;
        }
        lam = fmax(lam, D / 60 * (1 + 1e-15));
        acb_clear(z); acb_clear(f);
    }
    /* rounded up to four digits, the value quoted in the paper: c = ceil(fl(fl(lam 1e4)(1 + 10u))) >= lam 1e4 (1 + 7u)
       and fl(c/1e4) >= lam (1 + 7u)(1 - u) > lam, so the rounding cannot go below the computed bound */
    lam = ceil(lam * 1e4 * (1 + 1e-15)) / 1e4;
    if (!(lam < 1)) { fprintf(stderr, "lambda >= 1\n"); return 1; }
    double s_mono;   /* max(1/2, 1/(2 log(1/lambda))), rounded up (in arb) */
    {
        arb_set_d(t, lam); arb_log(t, t, prec); arb_neg(t, t); arb_mul_2exp_si(t, t, 1); arb_inv(t, t, prec);
        s_mono = fmax(0.5, ub(t));
    }

    /* w_inf = sqrt(m2) theta / (4 sqrt(2 pi)), the limit of the large-s bound */
    arb_t winf; arb_init(winf);
    arb_sqrt(t, m2, prec); arb_mul(winf, t, th, prec);
    arb_mul_2exp_si(u, pi, 1); arb_sqrt(u, u, prec); arb_mul_2exp_si(u, u, 2); arb_div(winf, winf, u, prec);
    if (verbose)
        printf("q=%s: g=%.12f m2=%.10f m4=%.10f theta=%.10f lambda=%.6f (u>=%.4f) D=%.4f w_inf=%.8f\n",
               argv[1], lb(g), lb(m2), lb(m4), lb(th), lam, u0, D, lb(winf));

    /* grid */
    double sg[200];
    double smin_d;
    { arb_set_fmpq(t, sm, prec); smin_d = ub(t); if (lb(t) != smin_d) { fprintf(stderr, "s_min must be a double\n"); return 1; } }
    int ns = make_grid(sg, 200, smin_d);

    /* large-s bound: the first grid point S >= s_mono with (2 sqrt(m2)/pi) B(S) >= kappa */
    int iS = -1;
    double wS = 0;
    arb_t B, S, e;
    arb_init(B); arb_init(S); arb_init(e);
    for (int i = 0; i < ns; i++)
    {
        if (sg[i] < s_mono) continue;
        arb_set_d(S, sg[i]);
        /* (theta/8) sqrt(pi/2) */
        arb_mul_2exp_si(u, pi, -1); arb_sqrt(u, u, prec);           /* sqrt(pi/2) */
        arb_mul(B, th, u, prec); arb_mul_2exp_si(B, B, -3);
        /* - (15 theta^2/128) sqrt(pi/2) / S */
        arb_sqr(t, th, prec); arb_mul_ui(t, t, 15, prec); arb_mul_2exp_si(t, t, -7); arb_mul(t, t, u, prec);
        arb_div(t, t, S, prec); arb_sub(B, B, t, prec);
        /* - (theta/8) e^{-S} (sqrt(2S) + 1/sqrt(2S)) */
        arb_mul_2exp_si(v, S, 1); arb_sqrt(v, v, prec); arb_inv(e, v, prec); arb_add(v, v, e, prec);
        arb_neg(e, S); arb_exp(e, e, prec); arb_mul(v, v, e, prec); arb_mul(v, v, th, prec); arb_mul_2exp_si(v, v, -3);
        arb_sub(B, B, v, prec);
        /* - sqrt(S/2) lambda^S */
        arb_set_d(t, lam); arb_pow(t, t, S, prec);
        arb_mul_2exp_si(v, S, -1); arb_sqrt(v, v, prec); arb_mul(t, t, v, prec);
        arb_sub(B, B, t, prec);
        /* times 2 sqrt(m2) / pi */
        arb_sqrt(t, m2, prec); arb_mul(B, B, t, prec); arb_mul_2exp_si(B, B, 1); arb_div(B, B, pi, prec);
        arb_sub(t, B, K, prec);
        if (verbose > 1) printf("  large-s bound at S=%g: w >= %.6f\n", sg[i], lb(B));
        if (lb(t) >= 0) { iS = i; wS = lb(B); break; }
    }
    if (iS < 0)
    {
        fp_check();
        printf("RESULT q=%s smin=%s kappa=%s FAILED (no large-s bound on the grid)\n", argv[1], argv[2], argv[3]);
        return 2;
    }

    /* chords on [s_min, S] */
    int fail = 0;
    double worst = 1e9, wmin = 1e9, wmin_s = 0;
    arb_t G, T, s, rs, def;
    arb_init(G); arb_init(T); arb_init(s); arb_init(rs); arb_init(def);
    arb_ptr marg = _arb_vec_init(iS + 1);
    for (int i = 0; i <= iS; i++)
    {
        arb_set_d(s, sg[i]);
        lq_G(G, ctx, s, prec);
        arb_sqrt(rs, s, prec);
        /* T = (pi/2)(g sqrt(s) + kappa/sqrt(s)) */
        arb_mul(T, g, rs, prec); arb_div(t, K, rs, prec); arb_add(T, T, t, prec);
        arb_mul(T, T, pi, prec); arb_mul_2exp_si(T, T, -1);
        arb_sub(marg + i, G, T, prec);
        /* w(s_i) >= (2 sqrt(s)/pi)(G - (pi/2) sqrt(s) g) */
        arb_mul(t, g, rs, prec); arb_mul(t, t, pi, prec); arb_mul_2exp_si(t, t, -1); arb_sub(t, G, t, prec);
        arb_mul(t, t, rs, prec); arb_mul_2exp_si(t, t, 1); arb_div(t, t, pi, prec);
        if (lb(t) < wmin) { wmin = lb(t); wmin_s = sg[i]; }
        if (verbose) printf("  s=%-12.8g G in [%.10f, %.10f]  w(s)>=%.6f  G-T>=%.3e\n", sg[i], lb(G), ub(G), lb(t), lb(marg + i));
    }
    for (int i = 0; i < iS; i++)
    {
        /* defect (pi/2) g (s_{i+1} - s_i)^2 / (32 s_i^{3/2}) */
        arb_set_d(t, sg[i + 1]); arb_set_d(s, sg[i]); arb_sub(t, t, s, prec); arb_sqr(t, t, prec);
        arb_set_d(u, 1.5); arb_pow(u, s, u, prec); arb_mul_ui(u, u, 32, prec);
        arb_div(def, t, u, prec); arb_mul(def, def, g, prec); arb_mul(def, def, pi, prec); arb_mul_2exp_si(def, def, -1);
        for (int k = i; k <= i + 1; k++)
        {
            arb_sub(t, marg + k, def, prec);
            double m = lb(t);
            if (m < worst) worst = m;
            if (!(m >= 0)) { fail = 1; if (verbose) printf("  FAIL on [%g, %g] at s=%g: margin %.3e\n", sg[i], sg[i + 1], sg[k], m); }
        }
    }
    fp_check();
    printf("RESULT q=%s smin=%s kappa=%s theta>=%.6f lambda=%.4f w_inf>=%.6f S=%g (large-s bound w>=%.6f) "
           "grid=%d min_w_on_grid>=%.6f at s=%g worst=%.3e %s\n",
           argv[1], argv[2], argv[3], lb(th), lam, lb(winf), sg[iS], wS, iS + 1, wmin, wmin_s, worst, fail ? "FAILED" : "OK");
    _arb_vec_clear(marg, iS + 1);
    return fail ? 2 : 0;
}
