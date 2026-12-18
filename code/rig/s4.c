/* s4: hyperplane sections of B_p^4, for all p in an interval of exponents P = [p_lo, p_hi].
 *
 * Chart. Every unit vector is mapped by permutations and sign changes of the coordinates to one with
 * a_1 >= a_2 >= a_3 >= a_4 >= 0; we write it as a = (1, x)/f(x), x = (b, c, e) = (a_2, a_3, a_4)/a_1, f(x) = |(1, x)|.
 * With phi = phi_p the characteristic function of the density e^{-|z|^p} / (2 Gamma(1 + 1/p)),
 *
 *     vol_3(B_p^4 ∩ a^perp) = k_p J(x),   J(x) = f(x) I(x),   I(x) = int_0^oo phi(s) phi(bs) phi(cs) phi(es) ds,
 *
 * (k_p > 0 depends only on p), and by Busemann's theorem 1/I is a convex function of x (it is the restriction of the
 * norm |y| / vol(B_p^4 ∩ y^perp) to the affine plane y_1 = 1, up to the factor k_p). The candidates are
 * d = (1, 1, 1) and e12 = (1, 0, 0), with J(d) = 2 I(d) and J(e12) = sqrt2 I(e12).
 *
 * Taylor models. Every quantity is a function of p in P, represented as sum_{m <= 4} a_m eps^m + r with eps = p - p_m
 * and |r| <= rho |eps|^5. An integral int_0^oo s^j prod_i phi^{(k_i)}(x_i s) ds is split at s = S:
 *  - on [0, S], the exact eps-Taylor coefficients at p_m of the integrand (truncated products of the tables of phis.c)
 *    are integrated by Gauss-Legendre rules on cells of length L, with Trefethen's error bound on the Bernstein
 *    ellipse whose minor semi-axis is y (strip bounds from phis_bound); rho bounds the fifth eps-derivative over 5! at
 *    every xi in P of the integral over [0, S]: its integrand is sum over m_0 + ... + m_3 = 5 of prod_i c_{m_i}(x_i s; xi)
 *    (c_m = eps^m-coefficient at xi), analytic in s, so its integral is at most the Gauss-Legendre sum of bounds at the
 *    nodes plus the error bound (strip bounds over P); at a node, |c_m(v; xi)| <= sum_{i=m}^4 C(i,m) |T_i(v)| h^{i-m}
 *    + C(5,m) C5 h^{5-m} (Taylor expansion of c_m around p_m, with the bound C5 of the fifth coefficient over P);
 *  - the part s >= S is bounded for all p in P by the envelopes of phis.h, and added to the radius of a_0.
 *
 * Usage:
 *   s4 cover p_lo p_hi [S [r_d [r_e]]]   box cover of the chart for P (zones of radii r_d, r_e at d and e12)
 *   s4 cross p_lo p_hi [S [n [q...]]]    the function E = J(d) - J(e12) on 16 pieces of P, a bound for E' there,
 *                                        and E at the points q (n Gauss-Legendre nodes per cell, default 16)
 *   s4 test p_lo p_hi b c e              Taylor models of I and grad I at one point (for validation)
 *   s4 zone p_lo p_hi d|e r [S]          the local argument at one candidate
 * Exponents are rationals ("26/5"); S, r are decimals. Output: one JSON line (plus diagnostics on stderr).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <flint/arb_hypgeom.h>
#include "phis.h"

#define NE PHIS_NE
#define PREC 64

static void die(const char * s) { fprintf(stderr, "s4: %s\n", s); exit(2); }

/* ---------------------------------------------------------------- Taylor models in eps */

typedef struct { arb_struct a[NE]; mag_struct rho; } tm_struct;
typedef tm_struct tm_t[1];

static void tm_init(tm_t t) { for (int m = 0; m < NE; m++) arb_init(t->a + m); mag_init(&t->rho); }
static void tm_clear(tm_t t) { for (int m = 0; m < NE; m++) arb_clear(t->a + m); mag_clear(&t->rho); }

/* enclosure of the model on the eps-interval E (a ball) with |eps| <= emax on E */
static void tm_eval(arb_t res, const tm_t t, const arb_t E, const mag_t emax, slong prec)
{
    arb_zero(res);
    for (int m = NE - 1; m >= 0; m--)
    {
        arb_mul(res, res, E, prec);
        arb_add(res, res, t->a + m, prec);
    }
    mag_t r;
    mag_init(r);
    mag_pow_ui(r, emax, 5);
    mag_mul(r, r, &t->rho);
    arb_add_error_mag(res, r);
    mag_clear(r);
}

/* derivative in p: sum m a_m eps^{m-1}, with |error| <= 5 rho |eps|^4 (Taylor's formula for the derivative) */
static void tm_eval_deriv(arb_t res, const tm_t t, const arb_t E, const mag_t emax, slong prec)
{
    arb_t c;
    arb_init(c);
    arb_zero(res);
    for (int m = NE - 1; m >= 1; m--)
    {
        arb_mul(res, res, E, prec);
        arb_mul_ui(c, t->a + m, m, prec);
        arb_add(res, res, c, prec);
    }
    mag_t r;
    mag_init(r);
    mag_pow_ui(r, emax, 4);
    mag_mul(r, r, &t->rho);
    mag_mul_ui(r, r, 5);
    arb_add_error_mag(res, r);
    mag_clear(r);
    arb_clear(c);
}

/* ---------------------------------------------------------------- global state for one interval P */

static phis_ctx_t ctx;
static arb_t H_eps;          /* the half-width h of P */
static mag_t h_mag;          /* h (upper bound) */
static fmpq_t PLO, PHI;

/* strip bounds for |Im z| <= y: Bs[k][m] (eps^m-coefficient at p_m, m <= 4) and BsP[k][m] (at xi in P, m <= 5) */
typedef struct
{
    double L, y;             /* cell length, strip half-width */
    slong n, ncell, NN;      /* nodes per cell, cells, nodes */
    double S;                /* = ncell L */
    arb_ptr s, w;            /* nodes, weights */
    arb_ptr f0;              /* NN x NE: coefficients of phi(s) at the nodes */
    mag_ptr f0sig;           /* NN x 6: bounds over P of |c_m(s; xi)|, m <= 5 */
    mag_t glfac;             /* (64/15) rho^{2-2n} / (rho^2 - 1) (L/2) */
    mag_t Z[4];              /* sum over cells of zmax^j, j <= 3, zmax = mid + (L/2)(rho + 1/rho)/2 */
    mag_t Bs[4][NE], BsP[4][NE + 1];
} grid_struct;
typedef grid_struct grid_t[1];

/* bounds over P of |c_m(v; xi)| (m <= 5) from the coefficients T_0..T_4 at p_m of phi^{(k)}(v) */
static void shift_bounds(mag_ptr sig, arb_srcptr T, slong k)
{
    static const int BIN[6][6] = {{1}, {1, 1}, {1, 2, 1}, {1, 3, 3, 1}, {1, 4, 6, 4, 1}, {1, 5, 10, 10, 5, 1}};
    mag_t t, hp;
    mag_init(t); mag_init(hp);
    for (int m = 0; m < NE; m++)
    {
        mag_zero(sig + m);
        mag_one(hp);                                 /* h^{i-m} */
        for (int i = m; i < NE; i++)
        {
            arb_get_mag(t, T + i);
            mag_mul(t, t, hp);
            mag_mul_ui(t, t, BIN[i][m]);
            mag_add(sig + m, sig + m, t);
            mag_mul(hp, hp, h_mag);
        }
        mag_mul(t, ctx->C5[k], hp);                  /* hp = h^{5-m} */
        mag_mul_ui(t, t, BIN[5][m]);
        mag_add(sig + m, sig + m, t);
    }
    mag_set(sig + 5, ctx->C5[k]);
    mag_clear(t); mag_clear(hp);
}

static void grid_init(grid_t g, double L, slong n, double S, double y)
{
    slong prec = PREC + 32;
    g->L = L; g->n = n; g->y = y;
    g->ncell = (slong) ceil(S / L - 1e-9);
    g->S = g->ncell * L;
    if (g->S > ctx->U) die("S exceeds the table range");
    g->NN = g->ncell * n;
    g->s = _arb_vec_init(g->NN);
    g->w = _arb_vec_init(g->NN);
    arb_ptr gx = _arb_vec_init(n), gw = _arb_vec_init(n);
    for (slong k = 0; k < n; k++) arb_hypgeom_legendre_p_ui_root(gx + k, gw + k, n, k, prec);
    arb_t mid, half, t;
    arb_init(mid); arb_init(half); arb_init(t);
    arb_set_d(half, L / 2);             /* L = 4 in every call: L / 2 and (c + 0.5) L are exact */
    for (slong c = 0; c < g->ncell; c++)
    {
        arb_set_d(mid, (c + 0.5) * L);
        for (slong k = 0; k < n; k++)
        {
            arb_mul(t, gx + k, half, prec);
            arb_add(g->s + c * n + k, mid, t, PREC);
            arb_mul(g->w + c * n + k, gw + k, half, PREC);
        }
    }
    /* rho = y/hl + sqrt((y/hl)^2 + 1): minor semi-axis hl (rho - 1/rho)/2 = y */
    arb_t rho, q;
    arb_init(rho); arb_init(q);
    arb_set_d(q, y);
    arb_div(q, q, half, prec);
    arb_sqr(rho, q, prec);
    arb_add_ui(rho, rho, 1, prec);
    arb_sqrt(rho, rho, prec);
    arb_add(rho, rho, q, prec);
    arb_pow_ui(t, rho, 2 * n - 2, prec);             /* (64/15) rho^{2-2n} / (rho^2 - 1): see gl_factor in phis.c */
    arb_inv(t, t, prec);
    arb_sqr(q, rho, prec);
    arb_sub_ui(q, q, 1, prec);
    arb_div(t, t, q, prec);
    arb_mul_ui(t, t, 64, prec);
    arb_div_ui(t, t, 15, prec);
    arb_mul(t, t, half, prec);
    mag_init(g->glfac);
    arb_get_mag(g->glfac, t);
    /* zmax per cell */
    arb_inv(q, rho, prec);
    arb_add(q, q, rho, prec);
    arb_mul(q, q, half, prec);
    arb_mul_2exp_si(q, q, -1);                       /* hl (rho + 1/rho)/2 */
    for (int j = 0; j < 4; j++) { mag_init(g->Z[j]); mag_zero(g->Z[j]); }
    mag_t zm, zp;
    mag_init(zm); mag_init(zp);
    for (slong c = 0; c < g->ncell; c++)
    {
        arb_set_d(mid, (c + 0.5) * L);
        arb_add(t, mid, q, prec);
        arb_get_mag(zm, t);
        mag_one(zp);
        for (int j = 0; j < 4; j++)
        {
            mag_add(g->Z[j], g->Z[j], zp);
            mag_mul(zp, zp, zm);
        }
    }
    mag_clear(zm); mag_clear(zp);
    for (int k = 0; k < 4; k++)
    {
        for (int m = 0; m < NE; m++) { mag_init(g->Bs[k][m]); phis_bound(g->Bs[k][m], k, m, y, 0, ctx, prec); }
        for (int m = 0; m <= NE; m++) { mag_init(g->BsP[k][m]); phis_bound(g->BsP[k][m], k, m, y, 1, ctx, prec); }
    }
    /* phi(s) at the nodes */
    g->f0 = _arb_vec_init(g->NN * NE);
    g->f0sig = _mag_vec_init(g->NN * 6);
    for (slong i = 0; i < g->NN; i++)
    {
        if (!phis_eval_real(g->f0 + i * NE, g->s + i, 0, ctx, PREC)) die("node out of range");
        shift_bounds(g->f0sig + i * 6, g->f0 + i * NE, 0);
    }
    arb_clear(rho); arb_clear(q);
    arb_clear(mid); arb_clear(half); arb_clear(t);
    _arb_vec_clear(gx, n); _arb_vec_clear(gw, n);
}

/* ---------------------------------------------------------------- tails */

/* res >= int_S^oo s^c e^{-r s} ds (r >= 0); infinite if no bound applies */
static void tail_int(arb_t res, const arb_t c, const arb_t r, const arb_t S, slong prec)
{
    arb_t a, b, t;
    arb_init(a); arb_init(b); arb_init(t);
    arb_indeterminate(res);
    arb_pow(a, S, c, prec);
    arb_neg(t, r);
    arb_mul(t, t, S, prec);
    arb_exp(t, t, prec);
    arb_mul(a, a, t, prec);                          /* S^c e^{-rS} */
    arb_add_ui(b, c, 1, prec);                       /* c + 1 */
    if (arb_is_negative(b))
    {
        /* s^c e^{-rs} <= S^c e^{-rS} (s/S)^c: int <= S^{c+1} e^{-rS} / (-c-1) */
        arb_neg(t, b);
        arb_mul(res, a, S, prec);
        arb_div(res, res, t, prec);
    }
    if (arb_is_positive(r))
    {
        if (arb_is_nonpositive(c))
        {
            arb_div(t, a, r, prec);                  /* s^c <= S^c */
            if (!arb_is_finite(res) || arb_lt(t, res)) arb_set(res, t);
        }
        else
        {
            /* (1 + u/S)^c <= e^{c u / S}: int <= S^c e^{-rS} / (r - c/S) if r > c/S */
            arb_div(t, c, S, prec);
            arb_sub(t, r, t, prec);
            if (arb_is_positive(t))
            {
                arb_div(t, a, t, prec);
                if (!arb_is_finite(res) || arb_lt(t, res)) arb_set(res, t);
            }
        }
    }
    arb_clear(a); arb_clear(b); arb_clear(t);
}

/* res >= int_S^oo s^j prod_{i=0}^3 |phi^{(k_i)}(x_i s; xi)| ds for all xi in P (x_0 = 1, k_0 = 0). Each factor is
   bounded by its envelope A_k (x s)^{-a_k} + B_k e^{-eta x s} (a_k = k + p_lo + 1, B_k = 1.13 W_k) if x S >= 1 and
   that is better than the moment bound at s = S, else by the moment mom_k; the product is expanded. */
static void tail_bound(mag_t res, slong j, const slong * k, const arb_t * x, double S, slong prec)
{
    /* terms: coefficient, power of s, rate */
    arb_t cf[16], pw[16], rt[16];
    int nt = 1;
    for (int i = 0; i < 16; i++) { arb_init(cf[i]); arb_init(pw[i]); arb_init(rt[i]); }
    arb_one(cf[0]); arb_set_si(pw[0], j); arb_zero(rt[0]);
    arb_t Sb, xs, a, A, B, t, u;
    arb_init(Sb); arb_init(xs); arb_init(a); arb_init(A); arb_init(B); arb_init(t); arb_init(u);
    arb_set_d(Sb, S);
    mag_t env;
    mag_init(env);
    for (int i = 0; i < 4; i++)
    {
        slong kk = k[i];
        if (i == 0) arb_one(xs); else arb_set(xs, x[i - 1]);
        arb_abs(xs, xs);
        arb_mul(t, xs, Sb, prec);
        int use_env = 0;
        {
            arb_t one; arb_init(one); arb_one(one);
            if (arb_ge(t, one))
            {
                phis_envelope(env, kk, t, ctx, prec);
                use_env = mag_cmp(env, ctx->mom[kk]) < 0;
            }
            arb_clear(one);
        }
        if (!use_env)
        {
            arf_t mm; arf_init(mm);
            arf_set_mag(mm, ctx->mom[kk]);
            for (int q = 0; q < nt; q++) arb_mul_arf(cf[q], cf[q], mm, prec);
            arf_clear(mm);
            continue;
        }
        /* A_k x^{-a} s^{-a} and B_k e^{-eta x s} */
        arb_set_fmpq(a, PLO, prec);
        arb_add_ui(a, a, kk + 1, prec);
        arb_neg(u, a);
        arb_pow(u, xs, u, prec);
        arf_t mm; arf_init(mm);
        arf_set_mag(mm, ctx->Aenv[kk]);
        arb_mul_arf(A, u, mm, prec);
        arf_set_mag(mm, ctx->W[kk]);
        arb_set_arf(B, mm);
        arb_mul_ui(B, B, 113, prec);
        arb_div_ui(B, B, 100, prec);
        arf_clear(mm);
        arb_mul(u, ctx->eta, xs, prec);              /* rate */
        for (int q = 0; q < nt; q++)
        {
            arb_mul(cf[q + nt], cf[q], B, prec);
            arb_set(pw[q + nt], pw[q]);
            arb_add(rt[q + nt], rt[q], u, prec);
            arb_mul(cf[q], cf[q], A, prec);
            arb_sub(pw[q], pw[q], a, prec);
        }
        nt *= 2;
    }
    arb_zero(u);
    for (int q = 0; q < nt; q++)
    {
        tail_int(t, pw[q], rt[q], Sb, prec);
        arb_mul(t, t, cf[q], prec);
        arb_add(u, u, t, prec);
    }
    arb_get_mag(res, u);
    if (!mag_is_finite(res)) mag_inf(res);
    mag_clear(env);
    for (int i = 0; i < 16; i++) { arb_clear(cf[i]); arb_clear(pw[i]); arb_clear(rt[i]); }
    arb_clear(Sb); arb_clear(xs); arb_clear(a); arb_clear(A); arb_clear(B); arb_clear(t); arb_clear(u);
}

/* ---------------------------------------------------------------- integrals */

typedef struct { int j; int al[3]; } itype;

/* truncated product (length NE) */
static void tprod(arb_ptr c, arb_srcptr a, arb_srcptr b, slong prec)
{
    arb_t t; arb_init(t);
    for (int m = NE - 1; m >= 0; m--)
    {
        arb_mul(c + m, a + 0, b + m, prec);
        for (int i = 1; i <= m; i++) arb_addmul(c + m, a + i, b + m - i, prec);
    }
    arb_clear(t);
}

/* product of majorant series (length 6) */
static void mprod(mag_ptr c, mag_srcptr a, mag_srcptr b)
{
    mag_t t; mag_init(t);
    mag_struct tmp[6];
    for (int m = 0; m < 6; m++) mag_init(tmp + m);
    for (int m = 0; m < 6; m++)
    {
        mag_zero(tmp + m);
        for (int i = 0; i <= m; i++) { mag_mul(t, a + i, b + m - i); mag_add(tmp + m, tmp + m, t); }
    }
    for (int m = 0; m < 6; m++) { mag_set(c + m, tmp + m); mag_clear(tmp + m); }
    mag_clear(t);
}

/* quadrature error bounds for a type: E_m = glfac Z_j M_m, M_m = coefficient of t^m in prod_i sum_m' B[k_i][m'] t^m' */
static void quad_errors(mag_ptr E, const itype * ty, const grid_t g)
{
    mag_struct M[6], F[6];
    for (int m = 0; m < 6; m++) { mag_init(M + m); mag_init(F + m); }
    /* exact coefficients, m <= 4 */
    for (int m = 0; m < NE; m++) mag_set(M + m, g->Bs[0][m]);
    mag_zero(M + 5);
    for (int i = 0; i < 3; i++)
    {
        for (int m = 0; m < NE; m++) mag_set(F + m, g->Bs[ty->al[i]][m]);
        mag_zero(F + 5);
        mprod(M, M, F);
    }
    for (int m = 0; m < NE; m++) { mag_mul(E + m, M + m, g->glfac); mag_mul(E + m, E + m, g->Z[ty->j]); }
    /* the fifth coefficient at xi in P */
    for (int m = 0; m <= NE; m++) mag_set(M + m, g->BsP[0][m]);
    for (int i = 0; i < 3; i++)
    {
        for (int m = 0; m <= NE; m++) mag_set(F + m, g->BsP[ty->al[i]][m]);
        mprod(M, M, F);
    }
    mag_mul(E + 5, M + 5, g->glfac);
    mag_mul(E + 5, E + 5, g->Z[ty->j]);
    for (int m = 0; m < 6; m++) { mag_clear(M + m); mag_clear(F + m); }
}

static double t_integrals = 0;
static long n_integrals = 0;

/* Taylor models of int_0^oo s^j phi(s) prod_i phi^{(al_i)}(x_i s) ds for the types ty[0..nt-1], x real (|x_i| <= 1) */
static void integrals(tm_struct * out, const arb_t * x, const itype * ty, int nt, const grid_t g)
{
    clock_t c0 = clock();
    slong prec = PREC;
    int kmax[3] = {0, 0, 0};
    for (int t = 0; t < nt; t++)
        for (int i = 0; i < 3; i++) if (ty[t].al[i] > kmax[i]) kmax[i] = ty[t].al[i];
    arb_ptr val = _arb_vec_init(3 * 4 * NE);         /* val[(i*4 + k)*NE + m] */
    mag_ptr sig = _mag_vec_init(3 * 4 * 6);
    arb_ptr acc = _arb_vec_init(nt * NE);
    mag_ptr racc = _mag_vec_init(nt);
    arb_ptr p1 = _arb_vec_init(NE), p2 = _arb_vec_init(NE);
    mag_struct ms[6], mt[6];
    for (int m = 0; m < 6; m++) { mag_init(ms + m); mag_init(mt + m); }
    arb_t v, sw, sj;
    arb_init(v); arb_init(sw); arb_init(sj);
    mag_t r;
    mag_init(r);
    for (slong idx = 0; idx < g->NN; idx++)
    {
        for (int i = 0; i < 3; i++)
        {
            arb_mul(v, x[i], g->s + idx, prec);
            for (int k = 0; k <= kmax[i]; k++)
            {
                if (!phis_eval_real(val + (i * 4 + k) * NE, v, k, ctx, prec)) die("eval out of range");
                shift_bounds(sig + (i * 4 + k) * 6, val + (i * 4 + k) * NE, k);
            }
        }
        for (int t = 0; t < nt; t++)
        {
            tprod(p1, g->f0 + idx * NE, val + (0 * 4 + ty[t].al[0]) * NE, prec);
            tprod(p2, p1, val + (1 * 4 + ty[t].al[1]) * NE, prec);
            tprod(p1, p2, val + (2 * 4 + ty[t].al[2]) * NE, prec);
            arb_set(sw, g->w + idx);
            for (int q = 0; q < ty[t].j; q++) arb_mul(sw, sw, g->s + idx, prec);
            for (int m = 0; m < NE; m++) arb_addmul(acc + t * NE + m, p1 + m, sw, prec);
            for (int m = 0; m < 6; m++) mag_set(ms + m, g->f0sig + idx * 6 + m);
            for (int i = 0; i < 3; i++) mprod(ms, ms, sig + (i * 4 + ty[t].al[i]) * 6);
            arb_get_mag(r, sw);
            mag_mul(r, r, ms + 5);
            mag_add(racc + t, racc + t, r);
        }
    }
    mag_struct E[6];
    for (int m = 0; m < 6; m++) mag_init(E + m);
    for (int t = 0; t < nt; t++)
    {
        quad_errors(E, ty + t, g);
        for (int m = 0; m < NE; m++)
        {
            arb_set(out[t].a + m, acc + t * NE + m);
            arb_add_error_mag(out[t].a + m, E + m);
        }
        mag_add(&out[t].rho, racc + t, E + 5);
        slong k[4] = {0, ty[t].al[0], ty[t].al[1], ty[t].al[2]};
        tail_bound(r, ty[t].j, k, x, g->S, prec);
        arb_add_error_mag(out[t].a + 0, r);
    }
    for (int m = 0; m < 6; m++) { mag_clear(E + m); mag_clear(ms + m); mag_clear(mt + m); }
    arb_clear(v); arb_clear(sw); arb_clear(sj);
    mag_clear(r);
    _arb_vec_clear(val, 3 * 4 * NE);
    _mag_vec_clear(sig, 3 * 4 * 6);
    _arb_vec_clear(acc, nt * NE);
    _mag_vec_clear(racc, nt);
    _arb_vec_clear(p1, NE); _arb_vec_clear(p2, NE);
    t_integrals += (double) (clock() - c0) / CLOCKS_PER_SEC;
    n_integrals++;
}

/* ---------------------------------------------------------------- the candidates */

static grid_t GB;            /* grid for the boxes */
static tm_t That[2];         /* J(d) = 2 I(d), J(e12) = sqrt2 I(e12) */
static tm_t Icand[2];
static const double XSTAR[2][3] = {{1, 1, 1}, {1, 0, 0}};

static void candidates(void)
{
    itype ty0 = {0, {0, 0, 0}};
    arb_t x[3], f;
    for (int i = 0; i < 3; i++) arb_init(x[i]);
    arb_init(f);
    for (int c = 0; c < 2; c++)
    {
        tm_init(That[c]); tm_init(Icand[c]);
        for (int i = 0; i < 3; i++) arb_set_d(x[i], XSTAR[c][i]);
        integrals(Icand[c], x, &ty0, 1, GB);
        arb_set_ui(f, c == 0 ? 4 : 2);
        arb_sqrt(f, f, PREC);
        for (int m = 0; m < NE; m++) arb_mul(That[c]->a + m, Icand[c]->a + m, f, PREC);
        mag_t fm; mag_init(fm);
        arb_get_mag(fm, f);
        mag_mul(&That[c]->rho, &Icand[c]->rho, fm);
        mag_clear(fm);
    }
    for (int i = 0; i < 3; i++) arb_clear(x[i]);
    arb_clear(f);
}

/* eps sub-interval number i of 2^lev of [-h, h], as a ball, and the largest |eps| on it */
static void eps_piece(arb_t E, mag_t emax, slong i, int lev)
{
    arb_t a, b;
    arb_init(a); arb_init(b);
    arb_mul_si(a, H_eps, 2 * i - (1L << lev), PREC + 16);
    arb_mul_2exp_si(a, a, -lev);                     /* -h + 2h i/2^lev */
    arb_mul_si(b, H_eps, 2 * (i + 1) - (1L << lev), PREC + 16);
    arb_mul_2exp_si(b, b, -lev);
    arb_union(E, a, b, PREC + 16);
    arb_get_mag(emax, E);
    arb_clear(a); arb_clear(b);
}

/* ---------------------------------------------------------------- the box check */

static const itype TY_BOX[4] = {{0, {0, 0, 0}}, {1, {1, 0, 0}}, {1, {0, 1, 0}}, {1, {0, 0, 1}}};
#define MAXLEV 5

/* On the box x0 + [-w, w] (x0, w exact), for eps in the piece E: with T = That[c], I0 = I(x0), g = grad I(x0),
   D = T - f(x0) I0 must exceed sum_i |T g_i / I0 + I0 x0_i / f(x0)| w_i + I0 |w|^2 / 2. Returns the margin (lower bound
   of the difference, relative to T) or a negative number. */
static double box_piece(const tm_struct * Q, const arb_t f0, const arb_t * x, const double * w, int c, const arb_t E,
                        const mag_t emax)
{
    slong prec = PREC;
    arb_t D, I0, T, g, s, t, rhs;
    arb_init(D); arb_init(I0); arb_init(T); arb_init(g); arb_init(s); arb_init(t); arb_init(rhs);
    tm_t Dm;
    tm_init(Dm);
    for (int m = 0; m < NE; m++)
    {
        arb_mul(t, Q[0].a + m, f0, prec);
        arb_sub(Dm->a + m, That[c]->a + m, t, prec);
    }
    {
        mag_t fm; mag_init(fm);
        arb_get_mag(fm, f0);
        mag_mul(&Dm->rho, &Q[0].rho, fm);
        mag_add(&Dm->rho, &Dm->rho, &That[c]->rho);
        mag_clear(fm);
    }
    tm_eval(D, Dm, E, emax, prec);
    tm_eval(I0, &Q[0], E, emax, prec);
    tm_eval(T, That[c], E, emax, prec);
    arb_zero(rhs);
    arb_t w2;
    arb_init(w2);
    for (int i = 0; i < 3; i++)
    {
        tm_eval(g, &Q[1 + i], E, emax, prec);
        arb_mul(s, T, g, prec);
        arb_div(s, s, I0, prec);
        arb_mul(t, I0, x[i], prec);
        arb_div(t, t, f0, prec);
        arb_add(s, s, t, prec);
        arb_abs(s, s);
        arb_set_d(t, w[i]);
        arb_addmul(rhs, s, t, prec);
        arb_addmul(w2, t, t, prec);
    }
    arb_mul_2exp_si(w2, w2, -1);
    arb_addmul(rhs, I0, w2, prec);
    arb_clear(w2);
    arb_sub(D, D, rhs, prec);
    arb_div(D, D, T, prec);
    double res = -1;
    if (arb_is_positive(D))
    {
        arf_t lb; arf_init(lb);
        arb_get_lbound_arf(lb, D, prec);
        res = arf_get_d(lb, ARF_RND_DOWN);
        arf_clear(lb);
    }
    tm_clear(Dm);
    arb_clear(D); arb_clear(I0); arb_clear(T); arb_clear(g); arb_clear(s); arb_clear(t); arb_clear(rhs);
    return res;
}

static long n_epsplit = 0;

/* checks all eps in piece (i, lev), bisecting up to MAXLEV; returns the smallest margin or -1 */
static double box_eps(const tm_struct * Q, const arb_t f0, const arb_t * x, const double * w, slong i, int lev,
                      int * cmask)
{
    arb_t E;
    mag_t emax;
    arb_init(E); mag_init(emax);
    eps_piece(E, emax, i, lev);
    double best = -1;
    for (int c = 0; c < 2; c++)
    {
        double r = box_piece(Q, f0, x, w, c, E, emax);
        if (r > best) { best = r; if (r > 0) *cmask |= 1 << c; }
    }
    arb_clear(E); mag_clear(emax);
    if (best > 0 || lev >= MAXLEV) return best;
    n_epsplit++;
    double a = box_eps(Q, f0, x, w, 2 * i, lev + 1, cmask);
    if (a <= 0) return -1;
    double b = box_eps(Q, f0, x, w, 2 * i + 1, lev + 1, cmask);
    if (b <= 0) return -1;
    return a < b ? a : b;
}

static double box_check(const double * lo, const double * hi, int * cmask)
{
    arb_t x[3], f0;
    double w[3];
    for (int i = 0; i < 3; i++) { arb_init(x[i]); arb_set_d(x[i], (lo[i] + hi[i]) / 2); w[i] = (hi[i] - lo[i]) / 2; }
    arb_init(f0);
    arb_one(f0);
    for (int i = 0; i < 3; i++) arb_addmul(f0, x[i], x[i], PREC);
    arb_sqrt(f0, f0, PREC);
    tm_struct Q[4];
    for (int t = 0; t < 4; t++) tm_init(Q + t);
    integrals(Q, x, TY_BOX, 4, GB);
    *cmask = 0;
    double r = box_eps(Q, f0, x, w, 0, 0, cmask);
    for (int t = 0; t < 4; t++) tm_clear(Q + t);
    for (int i = 0; i < 3; i++) arb_clear(x[i]);
    arb_clear(f0);
    return r;
}

/* ---------------------------------------------------------------- sup tables for the crude bounds of the zones */

/* supt[k][c] >= |phi^{(k)}(v; xi)| for v in [c/16, (c+1)/16] and xi in P, k <= 4 (k = 4: envelope) */
#define SUPN 16
static mag_ptr supt[5];
static slong nsupt;

static void sup_tables(void)
{
    nsupt = (slong) (SUPN * ctx->U);
    arb_t v;
    arb_init(v);
    arb_ptr T = _arb_vec_init(NE);
    mag_struct sg[6];
    for (int m = 0; m < 6; m++) mag_init(sg + m);
    for (int k = 0; k < 5; k++)
    {
        supt[k] = _mag_vec_init(nsupt);
        for (slong c = 0; c < nsupt; c++)
        {
            if (k < 4)
            {
                arf_set_si_2exp_si(arb_midref(v), 2 * c + 1, -5);       /* (c + 1/2)/16 */
                mag_set_ui_2exp_si(arb_radref(v), 1, -5);                /* 1/32 */
                if (!phis_eval_real(T, v, k, ctx, PREC)) die("sup table");
                shift_bounds(sg, T, k);
                mag_set(supt[k] + c, sg + 0);
            }
            else
            {
                arf_set_si_2exp_si(arb_midref(v), c, -4);
                mag_zero(arb_radref(v));
                phis_envelope(supt[k] + c, 4, v, ctx, PREC);
            }
        }
    }
    for (int m = 0; m < 6; m++) mag_clear(sg + m);
    _arb_vec_clear(T, NE);
    arb_clear(v);
}

/* sup over v in [a, b] (0 <= a <= b) of |phi^{(k)}(v; xi)|, xi in P (16 a, 16 b, floor and ceil are exact; the table
   ends at nsupt/16 = U exactly, as U = (M - 1) H is an integer with H = 1, and the envelope covers [U, oo)) */
static void sup_range(mag_t res, int k, double a, double b)
{
    slong c0 = (slong) floor(SUPN * a), c1 = (slong) ceil(SUPN * b);
    if (c1 <= c0) c1 = c0 + 1;
    mag_zero(res);
    if (c1 > nsupt)
    {
        arb_t v; arb_init(v);
        arb_set_d(v, a > ctx->U ? a : ctx->U);
        phis_envelope(res, k, v, ctx, PREC);
        arb_clear(v);
        c1 = nsupt;
    }
    for (slong c = c0; c < c1; c++) mag_max(res, res, supt[k] + c);
}

/* ---------------------------------------------------------------- the zones */

static const itype * all_types(int * nt)
{
    static itype ty[20];
    int n = 0;
    for (int j = 0; j <= 3; j++)
        for (int a0 = j; a0 >= 0; a0--)
            for (int a1 = j - a0; a1 >= 0; a1--)
            {
                ty[n].j = j; ty[n].al[0] = a0; ty[n].al[1] = a1; ty[n].al[2] = j - a0 - a1;
                n++;
            }
    *nt = n;
    return ty;
}

static int type_index(const itype * ty, int nt, int a0, int a1, int a2)
{
    for (int t = 0; t < nt; t++)
        if (ty[t].al[0] == a0 && ty[t].al[1] == a1 && ty[t].al[2] == a2) return t;
    die("type");
    return -1;
}

/* K[k] >= sup |D_h^k I(x)| over |x - x*| <= r0 (coordinates in the box x* + [-r0, r0]^3), unit h, xi in P, k <= 4:
   int_0^oo s^k |phi(s)| sum_{|al| = k} (k!/al!) prod_i (al_i/k)^{al_i/2} sup|phi^{(al_i)}(x_i s)| ds, by upper
   Riemann sums on cells of length 1/32 up to SK and the envelopes beyond (the factors with al_i derivatives and
   their smallest |x_i|) */
static void crude_K(double * K, int which, double r0, double SK)
{
    double xl[3], xh[3];
    for (int i = 0; i < 3; i++)
    {
        double c = XSTAR[which][i];     /* rounded outward */
        xl[i] = c - r0 > 0 ? nextafter(c - r0, 0) : 0;
        xh[i] = nextafter(c + r0, INFINITY);
    }
    mag_t M0, Mi[3][5], t, sum[5], u;
    mag_init(M0); mag_init(t); mag_init(u);
    for (int i = 0; i < 3; i++) for (int k = 0; k < 5; k++) mag_init(Mi[i][k]);
    for (int k = 0; k < 5; k++) { mag_init(sum[k]); mag_zero(sum[k]); }
    const double cw = 1.0 / 32;
    slong nc = (slong) ceil(SK / cw);
    if ((nc * cw) * (1 + r0) > ctx->U) die("SK too large for the tables");
    for (slong c = 0; c < nc; c++)
    {
        double sa = c * cw, sb = (c + 1) * cw;
        sup_range(M0, 0, sa, sb);
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 5; k++)
                sup_range(Mi[i][k], k, nextafter(xl[i] * sa, 0), nextafter(xh[i] * sb, INFINITY));
        for (int k = 1; k <= 4; k++)
        {
            mag_zero(u);
            for (int a0 = 0; a0 <= k; a0++)
                for (int a1 = 0; a0 + a1 <= k; a1++)
                {
                    int a2 = k - a0 - a1, al[3] = {a0, a1, a2};
                    /* coef = (k!/al!) prod (al_i/k)^{al_i/2} (k <= 4): k! is exact, and so are the divisions made
                       before the first power; at most 2 divisions come after it. Each power has 1 rounding in al_i/k
                       amplified at most twice by the exponent al_i/2 <= 2, 1 in pow and 1 in its product: at most
                       3 x 4 + 2 + 1 = 15 roundings in all, below the factor 1 + 1e-12 (mag_set_d rounds up) */
                    double coef = 1;
                    for (int q = 2; q <= k; q++) coef *= q;
                    for (int i = 0; i < 3; i++)
                    {
                        for (int q = 2; q <= al[i]; q++) coef /= q;
                        if (al[i]) coef *= pow((double) al[i] / k, al[i] / 2.0);
                    }
                    mag_set_d(t, coef * (1 + 1e-12));
                    for (int i = 0; i < 3; i++) mag_mul(t, t, Mi[i][al[i]]);
                    mag_add(u, u, t);
                }
            mag_mul(u, u, M0);
            mag_set_d(t, pow(sb, k) * cw * (1 + 1e-12));     /* sb exact, pow 1 rounding, cw = 2^-5: 2 roundings */
            mag_mul(u, u, t);
            mag_add(sum[k], sum[k], u);
        }
    }
    /* tails beyond SK: each term separately with tail_bound at the smallest |x_i| */
    arb_t xa[3];
    for (int i = 0; i < 3; i++) { arb_init(xa[i]); arb_set_d(xa[i], xl[i]); }
    for (int k = 1; k <= 4; k++)
    {
        for (int a0 = 0; a0 <= k; a0++)
            for (int a1 = 0; a0 + a1 <= k; a1++)
            {
                int a2 = k - a0 - a1, al[3] = {a0, a1, a2};
                double coef = 1;
                for (int q = 2; q <= k; q++) coef *= q;
                for (int i = 0; i < 3; i++)
                {
                    for (int q = 2; q <= al[i]; q++) coef /= q;
                    if (al[i]) coef *= pow((double) al[i] / k, al[i] / 2.0);
                }
                slong kk[4] = {0, al[0], al[1], al[2]};
                tail_bound(t, k, kk, xa, nc * cw, PREC);
                mag_set_d(u, coef * (1 + 1e-12));                 /* as above */
                mag_mul(t, t, u);
                mag_add(sum[k], sum[k], t);
            }
        K[k] = mag_get_d(sum[k]) * (1 + 1e-9);                /* mag_get_d rounds up; one rounding */
    }
    for (int i = 0; i < 3; i++) arb_clear(xa[i]);
    mag_clear(M0); mag_clear(t); mag_clear(u);
    for (int i = 0; i < 3; i++) for (int k = 0; k < 5; k++) mag_clear(Mi[i][k]);
    for (int k = 0; k < 5; k++) mag_clear(sum[k]);
}

/* lower bound for the smallest eigenvalue of a symmetric 3x3 ball matrix: mu such that all leading principal minors
   of A - mu I are positive (then A - mu I is positive definite for every matrix in the balls); -inf if none found */
static double lambda_min(arb_t A[3][3], slong prec)
{
    double a[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) a[i][j] = arf_get_d(arb_midref(A[i][j]), ARF_RND_NEAR);
    /* numerical smallest eigenvalue: Jacobi sweeps */
    double v[3][3] = {{a[0][0], a[0][1], a[0][2]}, {a[1][0], a[1][1], a[1][2]}, {a[2][0], a[2][1], a[2][2]}};
    for (int sweep = 0; sweep < 50; sweep++)
        for (int p = 0; p < 3; p++)
            for (int q = p + 1; q < 3; q++)
            {
                if (fabs(v[p][q]) < 1e-300) continue;
                double th = (v[q][q] - v[p][p]) / (2 * v[p][q]);
                /* heuristic (mu is verified in arb below): skip a negligible off-diagonal entry, where th^2 would
                   overflow */
                if (fabs(th) > 1e150) continue;
                double t = (th >= 0 ? 1 : -1) / (fabs(th) + sqrt(th * th + 1));
                double cs = 1 / sqrt(t * t + 1), sn = t * cs;
                for (int k = 0; k < 3; k++)
                {
                    double x = v[k][p], y = v[k][q];
                    v[k][p] = cs * x - sn * y; v[k][q] = sn * x + cs * y;
                }
                for (int k = 0; k < 3; k++)
                {
                    double x = v[p][k], y = v[q][k];
                    v[p][k] = cs * x - sn * y; v[q][k] = sn * x + cs * y;
                }
            }
    double lmin = v[0][0];
    for (int i = 1; i < 3; i++) if (v[i][i] < lmin) lmin = v[i][i];
    double fr[] = {1e-6, 1e-4, 1e-2, 0.1, 0.3, 0.6, 0.9};
    arb_t B[3][3], d2, d3, t;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) arb_init(B[i][j]);
    arb_init(d2); arb_init(d3); arb_init(t);
    double res = -INFINITY;
    for (int f = 0; f < 7 && res == -INFINITY; f++)
    {
        double mu = lmin - fr[f] * (fabs(lmin) + 1e-12);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        {
            arb_set(B[i][j], A[i][j]);
            if (i == j) { arb_set_d(t, mu); arb_sub(B[i][j], B[i][j], t, prec); }
        }
        arb_mul(d2, B[0][0], B[1][1], prec);
        arb_submul(d2, B[0][1], B[1][0], prec);
        /* det */
        arb_mul(d3, B[1][1], B[2][2], prec); arb_submul(d3, B[1][2], B[2][1], prec); arb_mul(d3, d3, B[0][0], prec);
        arb_mul(t, B[1][0], B[2][2], prec); arb_submul(t, B[1][2], B[2][0], prec); arb_submul(d3, t, B[0][1], prec);
        arb_mul(t, B[1][0], B[2][1], prec); arb_submul(t, B[1][1], B[2][0], prec); arb_addmul(d3, t, B[0][2], prec);
        if (arb_is_positive(B[0][0]) && arb_is_positive(d2) && arb_is_positive(d3)) res = mu;
    }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) arb_clear(B[i][j]);
    arb_clear(d2); arb_clear(d3); arb_clear(t);
    return res;
}


/* sup over unit h of |sum T_ijk h_i h_j h_k|: the largest value over the points g/|g|, g on a grid of spacing 2/N on
   the faces of the cube [-1, 1]^3 (every unit vector is within sqrt2/N of one: radial projection onto the sphere from
   outside the ball is 1-Lipschitz), plus 3 |T|_F sqrt2/N (the form is 3|T|_F-Lipschitz on the sphere; tauF >= |T|_F).
   Rounding. tm = midpoints rounded to nearest, |T - tm| <= r = rad + 1e-15 |tm| (mag_get_d rounds up). The grid points
   g and |g|^2 are exact (N = 64), |g| has 1 rounding and g_i/|g| one more, so the computed point is e (1 + eta_i) with
   e = g/|g| and |eta_i| <= 2.01u (u = 2^-53); the cubic form at it differs from the one at e by at most
   6.1u sum|tm| <= 6.1u 27 tmax, and its evaluation (3 products per term, 26 additions) errs by at most
   29.1u 27 tmax: in all 35.2u 27 tmax < 27 tmax 1e-14. The sum of radii tr and the last terms have at most 27 and
   5 roundings, below the factor 1 + 1e-12 (all terms are nonnegative). */
static double cubic_sup(arb_t T[3][3][3], double tauF)
{
    const int N = 64;
    double tm[3][3][3], tr = 0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++)
    {
        tm[i][j][k] = arf_get_d(arb_midref(T[i][j][k]), ARF_RND_NEAR);
        double r = mag_get_d(arb_radref(T[i][j][k])) + fabs(tm[i][j][k]) * 1e-15;
        tr += r;                                     /* sum of radii: |sum r_ijk h_i h_j h_k| <= sum r_ijk */
    }
    double best = 0;
    for (int face = 0; face < 3; face++)
        for (int a = 0; a <= N; a++)
            for (int b = 0; b <= N; b++)
            {
                double g[3];
                g[face] = 1;
                g[(face + 1) % 3] = -1 + 2.0 * a / N;
                g[(face + 2) % 3] = -1 + 2.0 * b / N;
                double nn = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
                for (int i = 0; i < 3; i++) g[i] /= nn;
                double v = 0;
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++)
                    v += tm[i][j][k] * g[i] * g[j] * g[k];
                if (fabs(v) > best) best = fabs(v);      /* the opposite face gives -v */
            }
    /* floating-point error of v (see above) */
    double tmax = 0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++)
        if (fabs(tm[i][j][k]) > tmax) tmax = fabs(tm[i][j][k]);
    return (best + tr + 27 * tmax * 1e-14 + 3 * tauF * sqrt(2.0) / N) * (1 + 1e-12);
}

typedef struct
{
    int ok;
    double r0, lam, tau, K4, K[5], Ilo, cond;
    int pieces;
} zone_res;

/* the local argument at x* = XSTAR[which]: G = 1/I - f/T (T = f(x*) I(x*)) has G(x*) = 0 and grad G(x*) = 0 (by
   symmetry), so for |x - x*| = t <= r0, G(x) >= t^2 (lam/2 - tau t/6 - K4 t^2/24) with lam the smallest eigenvalue of
   the Hessian at x*, tau a bound for the sup of the cubic form of the third derivative at x* on unit vectors (cubic_sup)
   and K4 a bound for the fourth directional derivatives on the ball. lam and tau are computed from the Taylor models
   of the 20 derivatives of I at x* of order <= 3 (on eps-pieces of P); K4 from crude_K. */
static zone_res zone1(int which, double r0, const tm_struct * Q, double SK)
{
    zone_res Z;
    memset(&Z, 0, sizeof Z);
    Z.r0 = r0;
    int nt;
    const itype * ty = all_types(&nt);
    arb_t x[3];
    for (int i = 0; i < 3; i++) { arb_init(x[i]); arb_set_d(x[i], XSTAR[which][i]); }
    crude_K(Z.K, which, r0, SK);
    slong prec = PREC;
    arb_t E, f, T, I, Ii[3], Iij[3][3], Iijk[3][3][3], HG[3][3], TG[3][3][3], t, u, tau2, fi, fij, fijk;
    mag_t emax;
    mag_init(emax);
    arb_init(E); arb_init(f); arb_init(T); arb_init(I); arb_init(t); arb_init(u); arb_init(tau2);
    arb_init(fi); arb_init(fij); arb_init(fijk);
    for (int i = 0; i < 3; i++)
    {
        arb_init(Ii[i]);
        for (int j = 0; j < 3; j++)
        {
            arb_init(Iij[i][j]); arb_init(HG[i][j]);
            for (int k = 0; k < 3; k++) { arb_init(Iijk[i][j][k]); arb_init(TG[i][j][k]); }
        }
    }
    arb_one(f);
    for (int i = 0; i < 3; i++) arb_addmul(f, x[i], x[i], prec);
    arb_sqrt(f, f, prec);
    /* I over all of P, for K4 */
    eps_piece(E, emax, 0, 0);
    tm_eval(I, Q + 0, E, emax, prec);
    {
        arf_t lb; arf_init(lb);
        arb_get_lbound_arf(lb, I, prec);
        /* I >= I(x*) - K1 r0 on the zone, rounded down (R3: the positive part times 1 - 1e-15, K1 r0 rounded up) */
        Z.Ilo = arf_get_d(lb, ARF_RND_DOWN) * (1 - 1e-15) - Z.K[1] * r0 * (1 + 1e-15);
        arf_clear(lb);
    }
    double Tlo = 0;
    {
        arb_mul(t, I, f, prec);
        arf_t lb; arf_init(lb);
        arb_get_lbound_arf(lb, t, prec);
        Tlo = arf_get_d(lb, ARF_RND_DOWN);
        arf_clear(lb);
    }
    if (Z.Ilo <= 0 || Tlo <= 0) { Z.ok = 0; goto done; }
    {
        /* positive terms (Il, Tlo lower bounds), each with at most 10 roundings, 4 more in the sum, below 1e-9 */
        double Il = Z.Ilo, *K = Z.K;
        Z.K4 = (K[4] / (Il * Il) + (8 * K[3] * K[1] + 6 * K[2] * K[2]) / (Il * Il * Il)
                + 36 * K[2] * K[1] * K[1] / (Il * Il * Il * Il) + 24 * pow(K[1], 4) / pow(Il, 5) + 3 / Tlo)
               * (1 + 1e-9);
    }
    /* eps-pieces: bisect up to level 4 where needed */
    Z.ok = 1;
    Z.lam = INFINITY; Z.tau = 0; Z.cond = INFINITY;
    slong stack_i[256]; int stack_l[256], sp = 0;
    for (slong q = 3; q >= 0; q--) { stack_i[sp] = q; stack_l[sp] = 2; sp++; }
    while (sp > 0 && Z.ok)
    {
        sp--;
        slong pi = stack_i[sp]; int lev = stack_l[sp];
        eps_piece(E, emax, pi, lev);
        tm_eval(I, Q + 0, E, emax, prec);
        for (int i = 0; i < 3; i++)
        {
            int a[3] = {0, 0, 0}; a[i]++;
            tm_eval(Ii[i], Q + type_index(ty, nt, a[0], a[1], a[2]), E, emax, prec);
            for (int j = 0; j < 3; j++)
            {
                int b[3] = {a[0], a[1], a[2]}; b[j]++;
                tm_eval(Iij[i][j], Q + type_index(ty, nt, b[0], b[1], b[2]), E, emax, prec);
                for (int k = 0; k < 3; k++)
                {
                    int c[3] = {b[0], b[1], b[2]}; c[k]++;
                    tm_eval(Iijk[i][j][k], Q + type_index(ty, nt, c[0], c[1], c[2]), E, emax, prec);
                }
            }
        }
        arb_mul(T, f, I, prec);
        /* Hessian of G: 2 I_i I_j / I^3 - I_ij / I^2 - f_ij / T, f_ij = delta_ij / f - x_i x_j / f^3 */
        arb_t I2, I3, I4;
        arb_init(I2); arb_init(I3); arb_init(I4);
        arb_sqr(I2, I, prec); arb_mul(I3, I2, I, prec); arb_mul(I4, I3, I, prec);
        arb_t f3, f5;
        arb_init(f3); arb_init(f5);
        arb_pow_ui(f3, f, 3, prec); arb_pow_ui(f5, f, 5, prec);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
            {
                arb_mul(t, Ii[i], Ii[j], prec);
                arb_mul_2exp_si(t, t, 1);
                arb_div(HG[i][j], t, I3, prec);
                arb_div(t, Iij[i][j], I2, prec);
                arb_sub(HG[i][j], HG[i][j], t, prec);
                arb_mul(fij, x[i], x[j], prec);
                arb_div(fij, fij, f3, prec);
                arb_neg(fij, fij);
                if (i == j) { arb_inv(t, f, prec); arb_add(fij, fij, t, prec); }
                arb_div(t, fij, T, prec);
                arb_sub(HG[i][j], HG[i][j], t, prec);
            }
        double lam = lambda_min(HG, prec);
        /* third derivatives: -I_ijk/I^2 + 2 (I_ij I_k + I_ik I_j + I_jk I_i)/I^3 - 6 I_i I_j I_k / I^4 - f_ijk / T,
           f_ijk = -(d_ij x_k + d_ik x_j + d_jk x_i)/f^3 + 3 x_i x_j x_k / f^5 */
        arb_zero(tau2);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                for (int k = 0; k < 3; k++)
                {
                    arb_div(u, Iijk[i][j][k], I2, prec);
                    arb_neg(u, u);
                    arb_mul(t, Iij[i][j], Ii[k], prec);
                    arb_addmul(t, Iij[i][k], Ii[j], prec);
                    arb_addmul(t, Iij[j][k], Ii[i], prec);
                    arb_mul_2exp_si(t, t, 1);
                    arb_div(t, t, I3, prec);
                    arb_add(u, u, t, prec);
                    arb_mul(t, Ii[i], Ii[j], prec);
                    arb_mul(t, t, Ii[k], prec);
                    arb_mul_ui(t, t, 6, prec);
                    arb_div(t, t, I4, prec);
                    arb_sub(u, u, t, prec);
                    arb_zero(fijk);
                    if (i == j) arb_add(fijk, fijk, x[k], prec);
                    if (i == k) arb_add(fijk, fijk, x[j], prec);
                    if (j == k) arb_add(fijk, fijk, x[i], prec);
                    arb_div(fijk, fijk, f3, prec);
                    arb_neg(fijk, fijk);
                    arb_mul(t, x[i], x[j], prec);
                    arb_mul(t, t, x[k], prec);
                    arb_mul_ui(t, t, 3, prec);
                    arb_div(t, t, f5, prec);
                    arb_add(fijk, fijk, t, prec);
                    arb_div(t, fijk, T, prec);
                    arb_sub(u, u, t, prec);
                    arb_set(TG[i][j][k], u);
                    arb_addmul(tau2, u, u, prec);
                }
        arb_sqrtpos(tau2, tau2, prec);
        /* tauF >= |T|_F up to one rounding of the sum, which the factor 1 + 1e-12 in cubic_sup covers */
        double tauF = mag_get_d(arb_radref(tau2)) + fabs(arf_get_d(arb_midref(tau2), ARF_RND_UP));
        double tau = cubic_sup(TG, tauF);
        /* lam, tau, K4 are exact doubles (lower, upper, upper bounds). With S = |lam| + tau r0 + K4 r0^2, the computed
           lam/2 - tau r0/6 - K4 r0^2/24 (5 roundings in the products and quotients, 2 in the differences) is within
           5.1u S of the exact value (u = 2^-53), and the computed slack is at least 1e-12 S (1 - 5u) > 5.1u S. The sign
           of the last difference is exact, so cond > 0 implies that the exact value is positive. */
        double cond = lam / 2 - tau * r0 / 6 - Z.K4 * r0 * r0 / 24;
        cond -= 1e-12 * (fabs(lam) + tau * r0 + Z.K4 * r0 * r0);
        arb_clear(I2); arb_clear(I3); arb_clear(I4); arb_clear(f3); arb_clear(f5);
        if (cond > 0)
        {
            Z.pieces++;
            if (lam < Z.lam) Z.lam = lam;
            if (tau > Z.tau) Z.tau = tau;
            if (cond < Z.cond) Z.cond = cond;
        }
        else if (lev < 6 && sp + 2 <= 256)
        {
            stack_i[sp] = 2 * pi; stack_l[sp] = lev + 1; sp++;
            stack_i[sp] = 2 * pi + 1; stack_l[sp] = lev + 1; sp++;
        }
        else
        {
            Z.ok = 0;
            Z.lam = lam; Z.tau = tau; Z.cond = cond;
        }
    }
done:
    for (int i = 0; i < 3; i++)
    {
        arb_clear(x[i]); arb_clear(Ii[i]);
        for (int j = 0; j < 3; j++)
        {
            arb_clear(Iij[i][j]); arb_clear(HG[i][j]);
            for (int k = 0; k < 3; k++) { arb_clear(Iijk[i][j][k]); arb_clear(TG[i][j][k]); }
        }
    }
    arb_clear(E); arb_clear(f); arb_clear(T); arb_clear(I); arb_clear(t); arb_clear(u); arb_clear(tau2);
    arb_clear(fi); arb_clear(fij); arb_clear(fijk);
    mag_clear(emax);
    return Z;
}

/* the zone at XSTAR[which] with the largest radius in the list that works (Z.ok = 0 if none) */
static const double R0LIST[] = {1.0 / 32, 1.0 / 48, 1.0 / 64, 1.0 / 96, 1.0 / 128};

static zone_res zone(int which, double rmax, const grid_t g, double SK)
{
    int nt;
    const itype * ty = all_types(&nt);
    tm_struct Q[20];
    for (int t = 0; t < nt; t++) tm_init(Q + t);
    arb_t x[3];
    for (int i = 0; i < 3; i++) { arb_init(x[i]); arb_set_d(x[i], XSTAR[which][i]); }
    integrals(Q, x, ty, nt, g);
    zone_res Z;
    memset(&Z, 0, sizeof Z);
    for (int q = 0; q < 5; q++)
    {
        if (R0LIST[q] > rmax) continue;
        Z = zone1(which, R0LIST[q], Q, SK);
        if (Z.ok) break;
    }
    for (int t = 0; t < nt; t++) tm_clear(Q + t);
    for (int i = 0; i < 3; i++) arb_clear(x[i]);
    return Z;
}

/* ---------------------------------------------------------------- the cover */

typedef struct { double lo[3], hi[3]; int depth; } box_t;

static int in_zone(const double * lo, const double * hi, int which, double r0)
{
    if (r0 <= 0) return 0;
    /* largest squared distance from x* to a corner, exactly (dyadic coordinates) */
    arb_t d, t;
    arb_init(d); arb_init(t);
    arb_zero(d);
    for (int i = 0; i < 3; i++)
    {
        double a = fabs(lo[i] - XSTAR[which][i]), b = fabs(hi[i] - XSTAR[which][i]);
        arb_set_d(t, a > b ? a : b);
        arb_addmul(d, t, t, 256);
    }
    arb_set_d(t, r0);
    arb_mul(t, t, t, 256);
    int res = arb_le(d, t);
    arb_clear(d); arb_clear(t);
    return res;
}

static void print_tm(const char * name, const tm_t t)
{
    printf("\"%s\": [", name);
    for (int m = 0; m < NE; m++)
    {
        char * s = arb_get_str(t->a + m, 25, ARB_STR_MORE | ARB_STR_NO_RADIUS);
        printf("[\"%s\", %.3e], ", s, mag_get_d(arb_radref(t->a + m)));
        flint_free(s);
    }
    printf("%.6e]", mag_get_d(&t->rho));
}

static void setup(const char * slo, const char * shi, double S, double U)
{
    fmpq_init(PLO); fmpq_init(PHI);
    if (fmpq_set_str(PLO, slo, 10) || fmpq_set_str(PHI, shi, 10)) die("exponents");
    phis_init(ctx, PLO, PHI, U, 1.0, 1.0, 2.5, 48, 64);
    arb_init(H_eps);
    arb_set(H_eps, ctx->h);
    mag_init(h_mag);
    arb_get_mag(h_mag, ctx->h);
    (void) S;
}

int main(int argc, char ** argv)
{
    if (argc < 4) die("usage: s4 cover|cross|test|zone p_lo p_hi ...");
    const char * mode = argv[1];
    clock_t c0 = clock();
    /* a first context to find eta (hence S and U) cheaply: eta depends on p_hi only. S and U are heuristic choices
       (the values used are certified: the grid extends to a multiple of 4 near S, and U is an integer) */
    double eta;
    {
        fmpq_t ph; fmpq_init(ph);
        fmpq_set_str(ph, argv[3], 10);
        double p = fmpq_get_d(ph);
        eta = sin(M_PI / (2 * p));
        fmpq_clear(ph);
    }
    double S = 30 / eta;
    if (S < 40) S = 40;
    S = 4 * ceil(S / 4);
    if (!strcmp(mode, "cover") || !strcmp(mode, "cross")) { if (argc > 4 && atof(argv[4]) > 0) S = atof(argv[4]); }
    slong gln = 16;
    if (!strcmp(mode, "cross") && argc > 5) gln = atol(argv[5]);
    if (!strcmp(mode, "zone") && argc > 6) S = atof(argv[6]);
    if (!strcmp(mode, "test") && argc > 7) S = atof(argv[7]);
    double U = ceil(1.1 * S) + 2;
    setup(argv[2], argv[3], S, U);
    double t_setup = (double) (clock() - c0) / CLOCKS_PER_SEC;
    if (!strcmp(mode, "env"))
    {
        /* the envelopes at v = 1, 1.5, 2, 3, ..., for validation */
        fp_check();
        printf("{\"p\": [\"%s\", \"%s\"], \"eta\": %.10g, \"W\": [", argv[2], argv[3],
               arf_get_d(arb_midref(ctx->eta), ARF_RND_NEAR));
        for (int k = 0; k < 5; k++) printf("%s%.6e", k ? ", " : "", mag_get_d(ctx->W[k]));
        printf("], \"mom\": [");
        for (int k = 0; k < 5; k++) printf("%s%.6e", k ? ", " : "", mag_get_d(ctx->mom[k]));
        printf("], \"env\": [");
        double vs[] = {1, 1.5, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500};
        arb_t v; arb_init(v);
        mag_t e; mag_init(e);
        int first = 1;
        for (int i = 0; i < 15; i++)
            for (int k = 0; k < 5; k++)
            {
                arb_set_d(v, vs[i]);
                phis_envelope(e, k, v, ctx, PREC);
                printf("%s[%g, %d, %.6e]", first ? "" : ", ", vs[i], k, mag_get_d(e));
                first = 0;
            }
        fp_check();
        printf("]}\n");
        return 0;
    }
    grid_init(GB, 4.0, gln, S, 3.0);
    if (!strcmp(mode, "test"))
    {
        if (argc < 7) die("test p_lo p_hi b c e");
        arb_t x[3];
        for (int i = 0; i < 3; i++)
        {
            arb_init(x[i]);
            fmpq_t q; fmpq_init(q);
            fmpq_set_str(q, argv[4 + i], 10);
            arb_set_fmpq(x[i], q, PREC);
            fmpq_clear(q);
        }
        tm_struct Q[4];
        for (int t = 0; t < 4; t++) tm_init(Q + t);
        integrals(Q, x, TY_BOX, 4, GB);
        fp_check();
        printf("{\"S\": %g, ", GB->S);
        print_tm("I", Q + 0); printf(", ");
        print_tm("gb", Q + 1); printf(", ");
        print_tm("gc", Q + 2); printf(", ");
        print_tm("ge", Q + 3);
        fp_check();
        printf(", \"pm\": \"%s\", \"t\": %.2f}\n", arb_get_str(ctx->pm, 30, 0), (double) (clock() - c0) / CLOCKS_PER_SEC);
        return 0;
    }
    if (!strcmp(mode, "zone"))
    {
        if (argc < 6) die("zone p_lo p_hi d|e r [S]");
        int which = argv[4][0] == 'd' ? 0 : 1;
        double r0 = atof(argv[5]);
        grid_t GZ;
        grid_init(GZ, 4.0, 32, S, 3.0);
        sup_tables();
        zone_res Z = zone(which, r0, GZ, S);
        fp_check();
        printf("{\"zone\": \"%c\", \"p\": [\"%s\", \"%s\"], \"ok\": %d, \"r0\": %g, \"lam\": %.6e, \"tau\": %.6e, "
               "\"K4\": %.6e, \"K\": [%.4e, %.4e, %.4e, %.4e], \"Ilo\": %.6e, \"cond\": %.4e, \"pieces\": %d, "
               "\"S\": %g, \"t\": %.1f}\n", argv[4][0], argv[2], argv[3], Z.ok, Z.r0, Z.lam, Z.tau, Z.K4, Z.K[1],
               Z.K[2], Z.K[3], Z.K[4], Z.Ilo, Z.cond, Z.pieces, S, (double) (clock() - c0) / CLOCKS_PER_SEC);
        return 0;
    }
    candidates();
    if (!strcmp(mode, "cross"))
    {
        /* E = J(d) - J(e12) on 2^lev pieces, and E' */
        tm_t Em;
        tm_init(Em);
        for (int m = 0; m < NE; m++) arb_sub(Em->a + m, That[0]->a + m, That[1]->a + m, PREC);
        mag_add(&Em->rho, &That[0]->rho, &That[1]->rho);
        /* The model of E encloses the part s >= S only through the radius of a_0, so its derivative misses
           d/dp of 2 int_S^oo phi^4 - sqrt2 int_S^oo phi^2 (phi(0) = 1). With B1 >= |d_p phi(v; xi)| (real v, xi in P),
           that is at most 8 B1 int_S^oo |phi|^3 + 2 sqrt2 B1 int_S^oo |phi| <= B1 (8 tb3 + 3 tb1) (differentiation
           under the integral sign, dominated by the envelopes). */
        mag_t B1, tb3, tb1, dtail;
        mag_init(B1); mag_init(tb3); mag_init(tb1); mag_init(dtail);
        phis_bound(B1, 0, 1, 0.0, 1, ctx, PREC);
        {
            arb_t xt[3];
            slong k0[4] = {0, 0, 0, 0};
            for (int i = 0; i < 3; i++) arb_init(xt[i]);
            arb_one(xt[0]); arb_one(xt[1]); arb_zero(xt[2]);
            tail_bound(tb3, 0, k0, xt, GB->S, PREC);       /* >= int_S^oo |phi(s)|^3 mom_0, mom_0 >= 1 */
            arb_zero(xt[0]); arb_zero(xt[1]);
            tail_bound(tb1, 0, k0, xt, GB->S, PREC);       /* >= int_S^oo |phi(s)| mom_0^3 */
            for (int i = 0; i < 3; i++) arb_clear(xt[i]);
        }
        mag_mul_ui(dtail, tb3, 8);
        mag_mul_ui(tb1, tb1, 3);
        mag_add(dtail, dtail, tb1);
        mag_mul(dtail, dtail, B1);
        if (!mag_is_finite(dtail)) die("tail derivative");
        fp_check();
        printf("{\"p\": [\"%s\", \"%s\"], \"S\": %g, \"dtail\": %.4e, ", argv[2], argv[3], GB->S,
               mag_get_d(dtail));
        print_tm("E", Em);
        printf(", \"pieces\": [");
        arb_t E, v, dv;
        mag_t emax;
        arb_init(E); arb_init(v); arb_init(dv); mag_init(emax);
        int lev = 4;
        for (slong i = 0; i < (1 << lev); i++)
        {
            eps_piece(E, emax, i, lev);
            tm_eval(v, Em, E, emax, PREC);
            tm_eval_deriv(dv, Em, E, emax, PREC);
            arb_add_error_mag(dv, dtail);
            char * a = arb_get_str(v, 12, 0), * b = arb_get_str(dv, 12, 0);
            printf("%s[\"%s\", \"%s\"]", i ? ", " : "", a, b);
            flint_free(a); flint_free(b);
        }
        printf("], \"points\": [");
        /* E at the exact points argv[6..] (rationals in P) */
        for (int a = 6; a < argc; a++)
        {
            fmpq_t q, pm;
            fmpq_init(q); fmpq_init(pm);
            fmpq_set_str(q, argv[a], 10);
            if (fmpq_cmp(q, PLO) < 0 || fmpq_cmp(q, PHI) > 0) die("point outside P");
            fmpq_add(pm, PLO, PHI);
            fmpq_div_2exp(pm, pm, 1);
            fmpq_sub(q, q, pm);
            arb_set_fmpq(E, q, PREC + 64);
            arb_get_mag(emax, E);
            tm_eval(v, Em, E, emax, PREC);
            char * s = arb_get_str(v, 12, 0);
            printf("%s[\"%s\", \"%s\"]", a > 6 ? ", " : "", argv[a], s);
            flint_free(s);
            fmpq_clear(q); fmpq_clear(pm);
        }
        fp_check();
        printf("], \"t\": %.1f}\n", (double) (clock() - c0) / CLOCKS_PER_SEC);
        mag_clear(B1); mag_clear(tb3); mag_clear(tb1); mag_clear(dtail);
        return 0;
    }
    if (strcmp(mode, "cover")) die("mode");
    /* largest zone radii to try; the radius used (and certified) is the double of R0LIST that zone returns */
    double rz[2] = {argc > 5 ? atof(argv[5]) : 1.0 / 32, argc > 6 ? atof(argv[6]) : 1.0 / 32};
    zone_res Z[2];
    {
        grid_t GZ;
        grid_init(GZ, 4.0, 32, S, 3.0);
        sup_tables();
        for (int c = 0; c < 2; c++)
        {
            memset(Z + c, 0, sizeof(zone_res));
            if (rz[c] > 0) Z[c] = zone(c, rz[c], GZ, S);
            rz[c] = Z[c].ok ? Z[c].r0 : 0;
        }
    }
    double t_zone = (double) (clock() - c0) / CLOCKS_PER_SEC;
    /* the cover */
    long nexam = 0, nacc = 0, nzone = 0, nout = 0, ndepth[32] = {0}, ncand[4] = {0};
    (void) nout;
    double minmarg = INFINITY;
    int fail = 0;
    double faillo[3] = {0}, failhi[3] = {0};
    box_t * stack = malloc(sizeof(box_t) * 100000);
    long sp = 0;
    stack[sp++] = (box_t) {{0, 0, 0}, {1, 1, 1}, 0};
    while (sp > 0)
    {
        box_t B = stack[--sp];
        if (B.lo[1] > B.hi[0] || B.lo[2] > B.hi[1]) { nout++; continue; }     /* misses 1 >= b >= c >= e */
        if (in_zone(B.lo, B.hi, 0, rz[0]) || in_zone(B.lo, B.hi, 1, rz[1])) { nzone++; continue; }
        nexam++;
        int cm = 0;
        double r = B.depth >= 2 ? box_check(B.lo, B.hi, &cm) : -1;
        if (r > 0)
        {
            nacc++;
            ndepth[B.depth]++;
            ncand[cm]++;
            if (r < minmarg) minmarg = r;
            continue;
        }
        if (B.depth >= 16) { fail = 1; memcpy(faillo, B.lo, sizeof faillo); memcpy(failhi, B.hi, sizeof failhi); break; }
        if (sp + 8 > 100000) die("stack");
        for (int q = 0; q < 8; q++)
        {
            box_t C;
            C.depth = B.depth + 1;
            for (int i = 0; i < 3; i++)
            {
                double m = (B.lo[i] + B.hi[i]) / 2;
                if ((q >> i) & 1) { C.lo[i] = m; C.hi[i] = B.hi[i]; }
                else { C.lo[i] = B.lo[i]; C.hi[i] = m; }
            }
            stack[sp++] = C;
        }
    }
    free(stack);
    int Esign = 0;
    {
        tm_t Em;
        tm_init(Em);
        for (int m = 0; m < NE; m++) arb_sub(Em->a + m, That[0]->a + m, That[1]->a + m, PREC);
        mag_add(&Em->rho, &That[0]->rho, &That[1]->rho);
        int pos = 1, neg = 1;
        arb_t E, v; mag_t emax;
        arb_init(E); arb_init(v); mag_init(emax);
        for (slong i = 0; i < 16; i++)
        {
            eps_piece(E, emax, i, 4);
            tm_eval(v, Em, E, emax, PREC);
            if (!arb_is_positive(v)) pos = 0;
            if (!arb_is_negative(v)) neg = 0;
        }
        Esign = pos ? 1 : (neg ? -1 : 0);
        arb_clear(E); arb_clear(v); mag_clear(emax);
        tm_clear(Em);
    }
    if (!(minmarg < INFINITY)) minmarg = -1;
    fp_check();
    printf("{\"p\": [\"%s\", \"%s\"], \"ok\": %d, \"E_sign\": %d, \"S\": %g, \"examined\": %ld, \"accepted\": %ld, \"in_zones\": %ld, "
           "\"min_margin\": %.4e, \"cand\": [%ld, %ld, %ld], \"eps_splits\": %ld, \"depths\": [",
           argv[2], argv[3], !fail, Esign, GB->S, nexam, nacc, nzone, minmarg, ncand[1], ncand[2], ncand[3], n_epsplit);
    for (int d = 0; d < 17; d++) printf("%s%ld", d ? ", " : "", ndepth[d]);
    printf("], \"zones\": [");
    for (int c = 0; c < 2; c++)
        printf("%s{\"ok\": %d, \"r0\": %g, \"lam\": %.6e, \"tau\": %.6e, \"K4\": %.6e, \"cond\": %.4e, \"pieces\": %d}",
               c ? ", " : "", Z[c].ok, rz[c], Z[c].lam, Z[c].tau, Z[c].K4, Z[c].cond, Z[c].pieces);
    printf("], ");
    if (fail) printf("\"fail_box\": [[%.17g, %.17g, %.17g], [%.17g, %.17g, %.17g]], ", faillo[0], faillo[1], faillo[2],
                     failhi[0], failhi[1], failhi[2]);
    fp_check();
    printf("\"t_setup\": %.1f, \"t_zones\": %.1f, \"t\": %.1f, \"t_per_box\": %.4f}\n", t_setup, t_zone,
           (double) (clock() - c0) / CLOCKS_PER_SEC, n_integrals ? t_integrals / n_integrals : 0);
    return fail;
}
