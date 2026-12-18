/* Dimension n = DIM (3; 4 for n4p, built with -DDIM=4; 5 for n5p, -DDIM=5), projections: rigorous lower bounds for
 * N_q(a) = Gamma(1/q) E|a_1 X_1 + ... + a_n X_n| on spherical caps, at one exact exponent q.
 *
 * Method. For all vectors a, c we have |<a,X>| >= <a,X> sign(<c,X>), so N_q(a) >= <y(c), a> with
 *     y_j(c) = Gamma(1/q) E[X_j sign(<c,X>)] = dN_q/da_j (c)
 *            = -(2/pi) Gamma(1/q) int_0^inf phi'(c_j t) prod_{k != j} phi(c_k t) dt/t,
 * the derivative of N_q(a) = (2/pi) Gamma(1/q) int_0^inf (1 - prod_k phi(a_k t)) dt/t^2 (Euler: <y(c), c> = N_q(c)).
 * On the cap {a in S^{n-1} : angle(a, c) <= rho}, angle(a, y) <= angle(c, y) + rho, hence
 *     <y, a> >= cos(rho) <y, c> - sin(rho) |y - <y,c> c|     (c a unit vector, angle(c, y) + rho <= pi).
 * Integrals: acb_calc_integrate on [DELTA, T] using the Taylor table of phi and phi' (phi.h); on [0, DELTA] the
 * integrand is bounded by m_2 c_j; beyond T we use |phi^{(k)}(t)| <= B_k t^{-(p-1+k)}, B_k = 2 c_p Gamma(p-1+k) /
 * sin(th)^{p-1+k}, th = 5 pi/(12 p), obtained by rotating the path of int_0^inf x^{k+p-2} e^{itx - x^p} dx to the
 * ray arg x = th (where |e^{-x^p}| <= 1).
 *
 * Protocol (stdin -> stdout), after the exponent on the command line:
 *     cap c1 ... cn rho     ->  "cap <lower bound for N_q on the cap> <N_q(c)> <|y_tan|>"
 *     diag                  ->  "diag <enclosure of N_q(d)>"   (d = (1,...,1)/sqrt n)
 *     e12                   ->  "e12 <enclosure of 2^{1/2-1/q}>"
 *     N c1 ... cn           ->  "N <enclosure of N_q(c/|c|)>"
 *     grad c1 ... cn        ->  "grad lo_1 hi_1 ... lo_n hi_n", enclosures of y_j(c/|c|) (c with nonnegative coordinates)
 *     tol b                 ->  "tol b": the integrator's absolute tolerance becomes 2^-b (default 50); only the width
 *                               of the enclosures depends on it
 * Numbers are decimal strings (exact in binary floating point), read as exact values; a cap whose bound is not
 * finite, or a number that cannot be read, prints "cap nan" ("N nan", "grad nan").
 * Lower bounds are printed rounded down, upper ends rounded up.
 *
 * Usage: n3p q [U]     (q a fraction or exact decimal in (1, 2), U the table range, default 200); n4p q [U];
 *        n5p q [U]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/acb_calc.h>
#include "phi.h"

#define PREC 80
#ifndef DIM
#define DIM 3
#endif
#define DELTA 1e-12

static phi_ctx_t CTX;
static arb_t GAM;      /* Gamma(1/q) */
static arb_t B[3];     /* decay constants B_0, B_1, B_2 */
static arb_t PM1;      /* p - 1 */
static int TOLBITS = 50;

static double lbd(const arb_t x) { arf_t t; arf_init(t); arb_get_lbound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_FLOOR); arf_clear(t); return d; }
static double ubd(const arb_t x) { arf_t t; arf_init(t); arb_get_ubound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_CEIL); arf_clear(t); return d; }

static void parse_q(fmpq_t r, const char * s)
{
    if (strchr(s, '/'))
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

/* B_k = 2 c_p Gamma(p-1+k) / sin(th)^{p-1+k}, th = 5 pi / (12 p) */
static void decay_const(arb_t res, slong k)
{
    arb_t e, th, s, g;
    arb_init(e); arb_init(th); arb_init(s); arb_init(g);
    arb_add_si(e, PM1, k, PREC);
    arb_const_pi(th, PREC);
    arb_mul_ui(th, th, 5, PREC);
    arb_div_ui(th, th, 12, PREC);
    arb_div(th, th, CTX->p, PREC);
    arb_sin(s, th, PREC);
    arb_pow(s, s, e, PREC);
    arb_gamma(g, e, PREC);
    arb_div(res, g, s, PREC);
    arb_mul(res, res, CTX->cp, PREC);
    arb_mul_2exp_si(res, res, 1);
    arb_clear(e); arb_clear(th); arb_clear(s); arb_clear(g);
}

typedef struct { arb_srcptr c; int j; int kind; } I_param;   /* kind 0: gradient component j; kind 1: N */

static int integrand(acb_ptr out, const acb_t t, void * param, slong order, slong prec)
{
    I_param * P = (I_param *) param;
    acb_t x, v, w;
    acb_init(x); acb_init(v); acb_init(w);
    acb_one(w);
    for (int k = 0; k < DIM; k++)
    {
        if (arb_is_zero(P->c + k)) continue;            /* phi(0) = 1; the case phi'(0) is excluded by the caller */
        acb_mul_arb(x, t, P->c + k, prec);
        int ok = (P->kind == 0 && k == P->j) ? phi_eval_d(v, x, 1, CTX, prec) : phi_eval(v, x, CTX, prec);
        if (!ok) { acb_indeterminate(out); goto done; }
        acb_mul(w, w, v, prec);
    }
    if (P->kind == 0)
        acb_div(out, w, t, prec);                        /* phi'(c_j t) prod phi / t */
    else
    {
        acb_sub_ui(w, w, 1, prec);
        acb_neg(w, w);
        acb_mul(x, t, t, prec);
        acb_div(out, w, x, prec);                       /* (1 - prod phi) / t^2 */
    }
done:
    acb_clear(x); acb_clear(v); acb_clear(w);
    return 0;
}

/* tail bound: int_T^inf t^{-m} prod_k min(1, B_{e_k} (c_k t)^{-(p-1+e_k)}) dt, with e_k = 1 for k = j (kind 0);
   with m1tail, the factor phi'(c_j t) is bounded by m_1 = E|X| instead when that is smaller at t = T */
static void tail_bound(arb_t res, arb_srcptr c, int j, int kind, const arb_t T, int m1tail)
{
    arb_t coef, ex, t, b;
    arb_init(coef); arb_init(ex); arb_init(t); arb_init(b);
    arb_one(coef);
    arb_set_si(ex, kind == 0 ? 1 : 2);                  /* t^{-1} or t^{-2} */
    for (int k = 0; k < DIM; k++)
    {
        if (arb_is_zero(c + k)) continue;
        int e = (kind == 0 && k == j) ? 1 : 0;
        arb_add_si(t, PM1, e, PREC);                    /* exponent p - 1 + e */
        arb_mul(b, c + k, T, PREC);
        arb_pow(b, b, t, PREC);
        arb_div(b, B[e], b, PREC);                      /* bound at t = T */
        arb_t one; arb_init(one); arb_one(one);
        if (e == 1 && m1tail && !arb_lt(b, CTX->m1))
            arb_mul(coef, coef, CTX->m1, PREC);         /* |phi'| <= E|X| */
        else if (e == 1 || arb_lt(b, one))
        {
            /* use the decay (for phi' always: |phi'| <= m_1-type bounds are not needed beyond T) */
            arb_mul(coef, coef, B[e], PREC);
            arb_pow(b, c + k, t, PREC);
            arb_div(coef, coef, b, PREC);
            arb_add(ex, ex, t, PREC);
        }
        arb_clear(one);
    }
    /* int_T^inf t^{-ex} dt = T^{1-ex}/(ex-1) */
    arb_sub_ui(t, ex, 1, PREC);
    if (!arb_is_positive(t)) { arb_pos_inf(res); goto done; }
    arb_neg(b, t);
    arb_pow(b, T, b, PREC);
    arb_mul(res, coef, b, PREC);
    arb_div(res, res, t, PREC);
done:
    arb_clear(coef); arb_clear(ex); arb_clear(t); arb_clear(b);
}

/* (2/pi) Gamma(1/q) * integral; kind 0: y_j(c) (with the sign -), kind 1: N_q(c) */
static void compute(arb_t res, arb_srcptr c, int j, int kind, int m1tail)
{
    if (kind == 0 && arb_is_zero(c + j)) { arb_zero(res); return; }
    double cmax = 0;
    for (int k = 0; k < DIM; k++) { double v = ubd(c + k); if (v > cmax) cmax = v; }
    double L = 0.5 * CTX->H / cmax;
    double Tend = CTX->U / cmax * (1 - 1e-9);
    acb_calc_integrate_opt_t opt;
    acb_calc_integrate_opt_init(opt);
    opt->eval_limit = 4000000;
    opt->depth_limit = 400;
    mag_t tol; mag_init(tol); mag_set_ui_2exp_si(tol, 1, -TOLBITS);
    acb_t a, b, r; acb_init(a); acb_init(b); acb_init(r);
    arb_t sum, t, T; arb_init(sum); arb_init(t); arb_init(T);
    I_param P = { c, j, kind };
    long n = (long) ceil(Tend / L - 1e-9);
    arb_zero(sum);
    for (long i = 0; i < n; i++)
    {
        double lo = (i == 0) ? DELTA : i * L;
        double hi = (i == n - 1) ? Tend : (i + 1) * L;
        acb_set_d(a, lo); acb_set_d(b, hi);
        acb_calc_integrate(r, integrand, &P, a, b, PREC, tol, opt, PREC);
        arb_add(sum, sum, acb_realref(r), PREC);
    }
    /* [0, DELTA]: kind 0: |phi'(u)| <= m_2 |u|, so |integrand| <= m_2 c_j; kind 1: integrand in [0, m_2/2] */
    {
        mag_t m; mag_init(m);
        if (kind == 0) arb_mul(t, CTX->m2, c + j, PREC);
        else arb_mul_2exp_si(t, CTX->m2, -1);
        arb_mul_2exp_si(t, t, 0);
        arb_get_mag(m, t);
        mag_mul_2exp_si(m, m, -39);                     /* times DELTA <= 2^-39 */
        arb_add_error_mag(sum, m);
        mag_clear(m);
    }
    /* tail [T, inf) */
    arb_set_d(T, Tend);
    tail_bound(t, c, j, kind, T, m1tail);
    {
        mag_t m; mag_init(m);
        arb_get_mag(m, t);
        arb_add_error_mag(sum, m);
        mag_clear(m);
    }
    if (kind == 1) { arb_inv(t, T, PREC); arb_add(sum, sum, t, PREC); }   /* int_T^inf dt/t^2 */
    arb_const_pi(t, PREC);
    arb_div(sum, sum, t, PREC);
    arb_mul_2exp_si(sum, sum, 1);
    arb_mul(res, sum, GAM, PREC);
    if (kind == 0) arb_neg(res, res);
    acb_clear(a); acb_clear(b); acb_clear(r); mag_clear(tol);
    arb_clear(sum); arb_clear(t); arb_clear(T);
}

/* the arguments after the command word: up to m words of at most 63 characters; returns their number */
static int words(const char * line, char sc[][64], int m)
{
    int n = 0;
    const char * c = line;
    while (*c == ' ' || *c == '\t') c++;
    while (*c && *c != ' ' && *c != '\t' && *c != '\n') c++;           /* skip the command */
    while (1)
    {
        while (*c == ' ' || *c == '\t') c++;
        if (!*c || *c == '\n') break;
        if (n == m) return -1;
        int k = 0;
        while (*c && *c != ' ' && *c != '\t' && *c != '\n' && k < 63) sc[n][k++] = *c++;
        if (*c && *c != ' ' && *c != '\t' && *c != '\n') return -1;
        sc[n++][k] = 0;
    }
    return n;
}

int main(int argc, char ** argv)
{
    if (argc < 2) { fprintf(stderr, "usage: n%dp q [U]\n", DIM); return 1; }
    fmpq_t q; fmpq_init(q); parse_q(q, argv[1]);
    double U = argc > 2 ? atof(argv[2]) : 200.0;
    phi_ctx_init(CTX, q, U, 0.5, 0.4, 24, PREC);
    arb_init(GAM); arb_gamma(GAM, CTX->alpha, PREC);
    arb_init(PM1); arb_sub_ui(PM1, CTX->p, 1, PREC);
    for (int k = 0; k < 3; k++) { arb_init(B[k]); decay_const(B[k], k); }   /* orders 0, 1, 2 */
    char line[512];
    arb_struct c[DIM];
    for (int k = 0; k < DIM; k++) arb_init(c + k);
    arb_t y[DIM], s, nrm, rho, cr, sr, ytan, lb;
    for (int k = 0; k < DIM; k++) arb_init(y[k]);
    arb_init(s); arb_init(nrm); arb_init(rho); arb_init(cr); arb_init(sr); arb_init(ytan); arb_init(lb);
    printf("ready\n"); fflush(stdout);
    while (fgets(line, sizeof line, stdin))
    {
        char cmd[16]; char sc[DIM + 1][64];
        if (sscanf(line, "%15s", cmd) != 1) continue;
        if (!strcmp(cmd, "end")) break;
        if (!strcmp(cmd, "cap"))
        {
            if (words(line, sc, DIM + 1) != DIM + 1) { printf("cap nan\n"); fflush(stdout); continue; }
            /* the arguments are read exactly (arb_set_str encloses the decimal); an unreadable one gives "cap nan" */
            int bad = 0;
            for (int k = 0; k < DIM; k++) bad |= arb_set_str(c + k, sc[k], PREC);
            bad |= arb_set_str(rho, sc[DIM], PREC);
            /* the bound below is a lower bound on the cap only for a radius in [0, pi/2) */
            if (!bad) { arb_t hp; arb_init(hp); arb_const_pi(hp, PREC); arb_mul_2exp_si(hp, hp, -1);
                        bad = !(arb_is_nonnegative(rho) && arb_lt(rho, hp)); arb_clear(hp); }
            if (bad) { printf("cap nan\n"); fflush(stdout); continue; }
            /* normalize c */
            arb_zero(nrm);
            for (int k = 0; k < DIM; k++) arb_addmul(nrm, c + k, c + k, PREC);
            arb_sqrt(nrm, nrm, PREC);
            for (int k = 0; k < DIM; k++) arb_div(c + k, c + k, nrm, PREC);
            for (int k = 0; k < DIM; k++) arb_abs(c + k, c + k);     /* N_q is even in each coordinate */
            for (int j = 0; j < DIM; j++) compute(y[j], c, j, 0, 0);
            /* <y, c> and |y - <y,c> c| */
            arb_zero(s);
            for (int k = 0; k < DIM; k++) arb_addmul(s, y[k], c + k, PREC);
            arb_zero(ytan);
            for (int k = 0; k < DIM; k++)
            {
                arb_t u; arb_init(u);
                arb_mul(u, s, c + k, PREC);
                arb_sub(u, y[k], u, PREC);
                arb_addmul(ytan, u, u, PREC);
                arb_clear(u);
            }
            arb_sqrtpos(ytan, ytan, PREC);
            arb_cos(cr, rho, PREC);
            arb_sin(sr, rho, PREC);
            arb_mul(lb, cr, s, PREC);
            arb_submul(lb, sr, ytan, PREC);
            fp_check();                                 /* before each answer: no floating-point exception so far */
            if (!arb_is_finite(lb)) printf("cap nan\n");
            else printf("cap %.17g %.17g %.17g\n", lbd(lb), lbd(s), ubd(ytan));
            fflush(stdout);
        }
        else if (!strcmp(cmd, "diag"))
        {
            for (int k = 0; k < DIM; k++) { arb_set_ui(c + k, DIM); arb_rsqrt(c + k, c + k, PREC); }
            compute(lb, c, 0, 1, 0);
            fp_check();
            printf("diag %.17g %.17g\n", lbd(lb), ubd(lb));
            fflush(stdout);
        }
        else if (!strcmp(cmd, "e12"))
        {
            arb_t e; arb_init(e);
            arb_set_d(e, 0.5);
            arb_sub(e, e, CTX->alpha, PREC);
            arb_set_ui(lb, 2);
            arb_pow(lb, lb, e, PREC);
            fp_check();
            printf("e12 %.17g %.17g\n", lbd(lb), ubd(lb));
            fflush(stdout);
            arb_clear(e);
        }
        else if (!strcmp(cmd, "tol"))
        {
            if (words(line, sc, 1) != 1 || atoi(sc[0]) < 10 || atoi(sc[0]) > 60) { printf("tol nan\n"); fflush(stdout); continue; }
            TOLBITS = atoi(sc[0]);
            printf("tol %d\n", TOLBITS);
            fflush(stdout);
        }
        else if (!strcmp(cmd, "grad"))
        {
            int ok = words(line, sc, DIM) == DIM;
            for (int k = 0; ok && k < DIM; k++) ok = !arb_set_str(c + k, sc[k], PREC) && arb_is_nonnegative(c + k);
            if (!ok) { printf("grad nan\n"); fflush(stdout); continue; }
            arb_zero(nrm);
            for (int k = 0; k < DIM; k++) arb_addmul(nrm, c + k, c + k, PREC);
            arb_sqrt(nrm, nrm, PREC);
            for (int k = 0; k < DIM; k++) arb_div(c + k, c + k, nrm, PREC);
            for (int j = 0; j < DIM; j++) compute(y[j], c, j, 0, 1);
            int fin = 1;
            for (int j = 0; j < DIM; j++) fin = fin && arb_is_finite(y[j]);
            fp_check();
            if (!fin) printf("grad nan");
            else { printf("grad"); for (int j = 0; j < DIM; j++) printf(" %.17g %.17g", lbd(y[j]), ubd(y[j])); }
            printf("\n");
            fflush(stdout);
        }
        else if (!strcmp(cmd, "N"))
        {
            if (words(line, sc, DIM) != DIM) { printf("N nan\n"); fflush(stdout); continue; }
            int bad = 0;
            for (int k = 0; k < DIM; k++) bad |= arb_set_str(c + k, sc[k], PREC);
            if (bad) { printf("N nan\n"); fflush(stdout); continue; }
            arb_zero(nrm);
            for (int k = 0; k < DIM; k++) arb_addmul(nrm, c + k, c + k, PREC);
            arb_sqrt(nrm, nrm, PREC);
            for (int k = 0; k < DIM; k++) { arb_div(c + k, c + k, nrm, PREC); arb_abs(c + k, c + k); }
            compute(lb, c, 0, 1, 0);
            fp_check();
            printf("N %.17g %.17g\n", lbd(lb), ubd(lb));
            fflush(stdout);
        }
    }
    return 0;
}
