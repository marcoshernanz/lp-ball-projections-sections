/* The diagonal against (e1+e2) on a Barthe-Naor box, in dimensions n = nmin..nmax.
 *
 * Claim checked: for every q in [q_lo, q_hi] and every n in [nmin, nmax],
 *     N_q(d_n) < N_q(e_1 + e_2),   d_n = (1, ..., 1)/sqrt(n),
 * where N_q(a) = Gamma(1/q) E|sum a_j X_j| is the normalized volume of the projection onto a^perp.
 *
 * Method. N_q(e_1+e_2) = Gamma(1/q) c_2(q) = 2^{1/2-1/q} is increasing in q, and N_q(d_n) is nondecreasing in q
 * (Barthe-Naor), so it suffices that
 *     Gamma(1/q_hi) E|S_{q_hi}(d_n)| < 2^{1/2 - 1/q_lo}.
 * At the single exponent q_hi,
 *     E|S(d_n)| = (2/(pi sqrt n)) G_n,   G_n = int_0^inf (1 - phi(u)^n) / u^2 du,
 * and G_n is enclosed as follows: on [DELTA, U] the integrand is holomorphic and is integrated with
 * acb_calc_integrate on the pieces of the Taylor table of phi; on [0, DELTA] it lies in [0, n m2/2]
 * (0 <= 1 - phi^n <= n (1 - phi) <= n m2 u^2/2 there); on [U, inf) it equals 1/U minus
 * int_U^inf phi^n/u^2, which is at most D^n/((n+1) U^{n+1}) in absolute value by |phi(u)| <= D/u.
 *
 * Usage: rdiag q_lo q_hi nmin nmax [verbose]   (q's exact decimals or fractions, q_lo < q_hi)
 * With verbose >= 2 also one line "diag n=<n> lo hi" per n, lo <= N_{q_hi}(d_n) <= hi, lo and hi doubles printed
 * with %.17g (so that the decimal read back as a double is exactly lo or hi).
 * Prints one RESULT line; exit status 0 if the claim holds for every n, 2 otherwise.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/acb_calc.h>
#include "integ.h"

#define PREC 128
#define DELTA 1e-12

static double ub(const arb_t x) { arf_t t; arf_init(t); arb_get_ubound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_CEIL); arf_clear(t); return d; }
static double lb(const arb_t x) { arf_t t; arf_init(t); arb_get_lbound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_FLOOR); arf_clear(t); return d; }

/* "a/b" or an exact decimal */
static void parse_q(fmpq_t r, const char * s)
{
    const char * sl = strchr(s, '/');
    if (sl)
    {
        if (fmpq_set_str(r, s, 10)) { fprintf(stderr, "bad fraction %s\n", s); exit(1); }
        fmpq_canonicalise(r);
        return;
    }
    fmpz_t num, den; fmpz_init(num); fmpz_init(den);
    char buf[128]; size_t k = 0; int frac = 0, digits = 0;
    for (const char * c = s; *c && k < 120; c++)
    {
        if (*c == '.') { frac = 1; continue; }
        if (*c < '0' || *c > '9') { fprintf(stderr, "bad decimal %s\n", s); exit(1); }
        buf[k++] = *c;
        if (frac) digits++;
    }
    buf[k] = 0;
    fmpz_set_str(num, buf, 10);
    fmpz_ui_pow_ui(den, 10, digits);
    fmpq_set_fmpz_frac(r, num, den);
    fmpz_clear(num); fmpz_clear(den);
}

typedef struct { const phi_ctx_struct * ctx; ulong n; } Gn_param;

/* (1 - phi(z)^n) / z^2, holomorphic */
static int Gn_integrand(acb_ptr out, const acb_t z, void * param, slong order, slong prec)
{
    Gn_param * P = (Gn_param *) param;
    acb_t ph, w;
    acb_init(ph); acb_init(w);
    if (!phi_eval(ph, z, P->ctx, prec)) { acb_indeterminate(out); goto done; }
    acb_pow_ui(w, ph, P->n, prec);
    acb_sub_ui(w, w, 1, prec);
    acb_neg(w, w);
    acb_mul(ph, z, z, prec);
    acb_div(out, w, ph, prec);
done:
    acb_clear(ph); acb_clear(w);
    return 0;
}

static void Gn(arb_t res, const phi_ctx_t ctx, ulong n, slong prec)
{
    Gn_param P = { ctx, n };
    acb_calc_integrate_opt_t opt;
    acb_t a, b, r;
    arb_t sum, t, T, z;
    mag_t tol;
    acb_calc_integrate_opt_init(opt);
    opt->eval_limit = 4000000;
    opt->depth_limit = 400;
    acb_init(a); acb_init(b); acb_init(r);
    arb_init(sum); arb_init(t); arb_init(T); arb_init(z);
    mag_init(tol);
    mag_set_ui_2exp_si(tol, 1, -90);
    arb_zero(sum);
    double H = ctx->H;
    for (slong i = 0; i < ctx->M; i++)
    {
        double lo = (i == 0) ? DELTA : (i - 0.5) * H;
        double hi = (i == ctx->M - 1) ? i * H : (i + 0.5) * H;
        if (hi <= lo) continue;
        acb_set_d(a, lo); acb_set_d(b, hi);
        acb_calc_integrate(r, Gn_integrand, &P, a, b, prec, tol, opt, prec);
        arb_add(sum, sum, acb_realref(r), prec);
    }
    /* [0, DELTA]: integrand in [0, n m2/2] */
    arb_mul_ui(t, ctx->m2, n, prec);
    arb_mul_2exp_si(t, t, -1);
    arb_set_d(z, DELTA);
    arb_mul(t, t, z, prec);
    arb_zero(z);
    arb_union(t, t, z, prec);
    arb_add(sum, sum, t, prec);
    /* [U, inf): 1/U -+ D^n/((n+1) U^{n+1}) */
    arb_set_d(T, ctx->U);
    if (!arb_lt(ctx->D, T)) { fprintf(stderr, "D >= U\n"); exit(1); }
    arb_div(t, ctx->D, T, prec);
    arb_pow_ui(t, t, n, prec);
    arb_div(t, t, T, prec);
    arb_div_ui(t, t, n + 1, prec);
    arb_add_error(sum, t);
    arb_inv(t, T, prec);
    arb_add(sum, sum, t, prec);
    arb_set(res, sum);
    acb_clear(a); acb_clear(b); acb_clear(r);
    arb_clear(sum); arb_clear(t); arb_clear(T); arb_clear(z);
    mag_clear(tol);
}

int main(int argc, char ** argv)
{
    if (argc < 5) { fprintf(stderr, "usage: rdiag q_lo q_hi nmin nmax [verbose]\n"); return 1; }
    int verbose = argc > 5 ? atoi(argv[5]) : 0;
    slong prec = PREC;
    fmpq_t qlo, qhi; fmpq_init(qlo); fmpq_init(qhi);
    parse_q(qlo, argv[1]); parse_q(qhi, argv[2]);
    int nmin = atoi(argv[3]), nmax = atoi(argv[4]);
    if (fmpq_cmp(qlo, qhi) >= 0 || nmin < 2 || nmax < nmin) { fprintf(stderr, "bad arguments\n"); return 1; }
    {
        fmpq_t one, two; fmpq_init(one); fmpq_init(two);
        fmpq_set_si(one, 1, 1); fmpq_set_si(two, 2, 1);
        if (fmpq_cmp(qlo, one) <= 0 || fmpq_cmp(qhi, two) >= 0) { fprintf(stderr, "need 1 < q_lo < q_hi < 2\n"); return 1; }
        fmpq_clear(one); fmpq_clear(two);
    }

    phi_ctx_t ctx;
    phi_ctx_init(ctx, qhi, 61.0, 0.5, 0.4, 24, 128);

    arb_t gam, target, t, u, pi, G, N, marg;
    arb_init(gam); arb_init(target); arb_init(t); arb_init(u); arb_init(pi); arb_init(G); arb_init(N); arb_init(marg);
    arb_const_pi(pi, prec);
    arb_gamma(gam, ctx->alpha, prec);                       /* Gamma(1/q_hi) */
    /* target = 2^{1/2 - 1/q_lo} */
    arb_set_fmpq(t, qlo, prec); arb_inv(t, t, prec);
    arb_set_d(u, 0.5); arb_sub(t, u, t, prec);
    arb_set_ui(u, 2); arb_pow(target, u, t, prec);

    int fail = 0, nworst = nmin;
    double worst = 1e9;
    for (int n = nmin; n <= nmax; n++)
    {
        Gn(G, ctx, n, prec);
        /* N = Gamma(1/q_hi) * 2 G / (pi sqrt n) */
        arb_set_ui(t, n); arb_sqrt(t, t, prec); arb_mul(t, t, pi, prec);
        arb_div(N, G, t, prec); arb_mul_2exp_si(N, N, 1); arb_mul(N, N, gam, prec);
        arb_sub(marg, target, N, prec);
        double m = lb(marg);
        if (verbose)
            printf("  n=%d N(d_n) in [%.12f, %.12f] target >= %.12f margin >= %.3e (radius %.1e)\n",
                   n, lb(N), ub(N), lb(target), m, mag_get_d(arb_radref(N)));
        if (verbose >= 2)       /* exact doubles: N_{q_hi}(d_n) lies in [lo, hi] */
        {
            fp_check();
            printf("diag n=%d %.17g %.17g\n", n, lb(N), ub(N));
        }
        if (!(m > 0)) fail = 1;
        if (m < worst) { worst = m; nworst = n; }
    }
    fp_check();
    printf("RESULT q=[%s,%s] n=%d..%d min_margin=%.3e at n=%d %s\n", argv[1], argv[2], nmin, nmax, worst, nworst,
           fail ? "FAILED" : "OK");
    arb_clear(gam); arb_clear(target); arb_clear(t); arb_clear(u); arb_clear(pi); arb_clear(G); arb_clear(N); arb_clear(marg);
    phi_ctx_clear(ctx);
    fmpq_clear(qlo); fmpq_clear(qhi);
    flint_cleanup();
    return fail ? 2 : 0;
}
