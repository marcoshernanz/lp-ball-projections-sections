#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/acb_calc.h>
#include "integ.h"

#define DELTA 1e-12   /* the piece [0, DELTA] is bounded crudely */

slong lq_G_tol_exp = -90;   /* requested tolerance 2^lq_G_tol_exp of the integrator in lq_G (the enclosure is
                               rigorous for any value; a larger one is faster and less accurate) */

static void arb_mul_dbl(arb_t res, const arb_t x, double d, slong prec)
{
    arb_t t; arb_init(t);
    arb_set_d(t, d);
    arb_mul(res, x, t, prec);
    arb_clear(t);
}

static void integ_opts(acb_calc_integrate_opt_t opt)
{
    acb_calc_integrate_opt_init(opt);
    opt->eval_limit = 4000000;
    opt->depth_limit = 400;
}

/* |w|^s for a complex ball w.
   analytic != 0: holomorphic branch (+-w)^s, indeterminate if Re w may vanish.
   analytic == 0: a real enclosure of sup |w|^s over the ball, i.e. [0, |w|_max^s] or [|w|_min^s, |w|_max^s]. */
static void abs_pow(acb_t res, const acb_t w, const arb_t s, int analytic, slong prec)
{
    if (analytic)
    {
        acb_t a; acb_init(a);
        acb_real_abs(a, w, 1, prec);
        if (!acb_is_finite(a)) acb_indeterminate(res);
        else acb_pow_arb(res, a, s, prec);
        acb_clear(a);
    }
    else
    {
        arb_t m, lo, hi;
        arf_t u, l;
        arb_init(m); arb_init(lo); arb_init(hi); arf_init(u); arf_init(l);
        acb_abs(m, w, prec);
        arb_get_ubound_arf(u, m, prec);
        arb_get_lbound_arf(l, m, prec);
        if (arf_sgn(l) < 0) arf_zero(l);
        arb_set_arf(hi, u);
        if (arf_is_zero(u)) arb_zero(hi); else arb_pow(hi, hi, s, prec);
        arb_set_arf(lo, l);
        if (arf_is_zero(l)) arb_zero(lo); else arb_pow(lo, lo, s, prec);
        arb_union(m, lo, hi, prec);
        acb_set_arb(res, m);
        arb_clear(m); arb_clear(lo); arb_clear(hi); arf_clear(u); arf_clear(l);
    }
}

/* ----------------------------- G(s) ----------------------------- */

typedef struct { const phi_ctx_struct * ctx; arb_srcptr s; } G_param;

static int G_integrand(acb_ptr out, const acb_t z, void * param, slong order, slong prec)
{
    G_param * P = (G_param *) param;
    acb_t ph, w;
    acb_init(ph); acb_init(w);
    if (!phi_eval(ph, z, P->ctx, prec)) { acb_indeterminate(out); goto done; }
    abs_pow(w, ph, P->s, order != 0, prec);
    if (!acb_is_finite(w)) { acb_indeterminate(out); goto done; }
    acb_sub_ui(w, w, 1, prec);
    acb_neg(w, w);
    acb_mul(ph, z, z, prec);
    acb_div(out, w, ph, prec);
done:
    acb_clear(ph); acb_clear(w);
    return 0;
}

/* upper bound for int_T^inf min(1, D/u)^s / u^2 du (s >= 1, T > 0) */
static void tail_pow(arb_t res, const arb_t D, const arb_t s, const arb_t T, slong prec)
{
    arb_t t, u;
    arb_init(t); arb_init(u);
    if (arb_le(D, T))
    {
        /* D^s T^{-s-1}/(s+1) */
        arb_div(t, D, T, prec);
        arb_pow(t, t, s, prec);
        arb_div(t, t, T, prec);
        arb_add_ui(u, s, 1, prec);
        arb_div(res, t, u, prec);
    }
    else
    {
        /* int_T^D du/u^2 + int_D^inf (D/u)^s/u^2 <= 1/T - 1/D + 1/((s+1) D) <= 1/T */
        arb_inv(res, T, prec);
    }
    arb_clear(t); arb_clear(u);
}

void lq_G(arb_t res, const phi_ctx_t ctx, const arb_t s, slong prec)
{
    G_param P = { ctx, s };
    acb_calc_integrate_opt_t opt;
    acb_t a, b, r;
    arb_t sum, t, T;
    mag_t tol;
    integ_opts(opt);
    acb_init(a); acb_init(b); acb_init(r);
    arb_init(sum); arb_init(t); arb_init(T);
    mag_init(tol);
    mag_set_ui_2exp_si(tol, 1, lq_G_tol_exp);
    arb_zero(sum);
    if (ctx->rademacher) { fprintf(stderr, "lq_G: use the Rademacher routine\n"); abort(); }
    double H = ctx->H;
    for (slong i = 0; i < ctx->M; i++)
    {
        double lo = (i == 0) ? DELTA : (i - 0.5) * H;
        double hi = (i == ctx->M - 1) ? i * H : (i + 0.5) * H;
        if (hi <= lo) continue;
        acb_set_d(a, lo); acb_set_d(b, hi);
        acb_calc_integrate(r, G_integrand, &P, a, b, prec, tol, opt, prec);
        arb_add(sum, sum, acb_realref(r), prec);
    }
    /* [0, DELTA]: integrand in [0, s m2/2] */
    arb_mul(t, s, ctx->m2, prec);
    arb_mul_2exp_si(t, t, -1);
    arb_mul_dbl(t, t, DELTA, prec);
    {
        arb_t z; arb_init(z); arb_zero(z);
        arb_union(t, t, z, prec);
        arb_add(sum, sum, t, prec);
        arb_clear(z);
    }
    /* tail [U, inf): 1/U - [0, tail_pow] */
    arb_set_d(T, ctx->U);
    tail_pow(t, ctx->D, s, T, prec);
    {
        arb_t z; arb_init(z); arb_zero(z);
        arb_union(t, t, z, prec);
        arb_neg(t, t);
        arb_add(sum, sum, t, prec);
        arb_inv(t, T, prec);
        arb_add(sum, sum, t, prec);
        arb_clear(z);
    }
    arb_set(res, sum);
    acb_clear(a); acb_clear(b); acb_clear(r);
    arb_clear(sum); arb_clear(t); arb_clear(T);
    mag_clear(tol);
}

void lq_F(arb_t res, const phi_ctx_t ctx, const arb_t s, slong prec)
{
    arb_t t;
    arb_init(t);
    lq_G(res, ctx, s, prec);
    arb_sqrt(t, s, prec);
    arb_div(res, res, t, prec);
    arb_const_pi(t, prec);
    arb_div(res, res, t, prec);
    arb_mul_2exp_si(res, res, 1);
    arb_clear(t);
}

/* ----------------------------- helpers ----------------------------- */

static void add_interval_0(arb_t sum, const arb_t bound, slong prec)
{
    /* sum += [0, bound] */
    arb_t z, t; arb_init(z); arb_init(t);
    arb_zero(z);
    arb_union(t, bound, z, prec);
    arb_add(sum, sum, t, prec);
    arb_clear(z); arb_clear(t);
}

static void add_pm(arb_t sum, const arb_t bound, slong prec)
{
    /* sum += [-bound, bound] */
    mag_t m; mag_init(m);
    arb_get_mag(m, bound);
    arb_add_error_mag(sum, m);
    mag_clear(m);
}

/* integrate f over [DELTA, Tend] in chunks of length L */
static void integrate_chunks(arb_t sum, acb_calc_func_t f, void * P, double L, double Tend, slong prec)
{
    acb_calc_integrate_opt_t opt;
    acb_t a, b, r;
    mag_t tol;
    integ_opts(opt);
    acb_init(a); acb_init(b); acb_init(r);
    mag_init(tol);
    mag_set_ui_2exp_si(tol, 1, -90);
    long n = (long) ceil(Tend / L - 1e-9);
    for (long i = 0; i < n; i++)
    {
        double lo = (i == 0) ? DELTA : i * L;
        double hi = (i == n - 1) ? Tend : (i + 1) * L;
        acb_set_d(a, lo); acb_set_d(b, hi);
        acb_calc_integrate(r, f, P, a, b, prec, tol, opt, prec);
        arb_add(sum, sum, acb_realref(r), prec);
    }
    acb_clear(a); acb_clear(b); acb_clear(r);
    mag_clear(tol);
}

/* ----------------------------- I_k(s) ----------------------------- */

/* I_k(s) = int_0^inf |phi(u)|^s log^k|phi(u)| du/u^2 (k >= 1, s > 1): the k-th derivative of -G at s, up to sign:
   G' = -I_1, G'' = -I_2, and so on. */

typedef struct { const phi_ctx_struct * ctx; arb_srcptr s; int k; } I_param;

/* y^s |log y|^k for y = x in [0, 1] (exact arf point); 0 at y = 0 */
static void hfun(arb_t res, const arf_t x, const arb_t s, int k, slong prec)
{
    if (arf_is_zero(x)) { arb_zero(res); return; }
    arb_t y, l; arb_init(y); arb_init(l);
    arb_set_arf(y, x);
    arb_log(l, y, prec); arb_abs(l, l);
    arb_pow_ui(l, l, k, prec);
    arb_pow(y, y, s, prec);
    arb_mul(res, y, l, prec);
    arb_clear(y); arb_clear(l);
}

static int I_integrand(acb_ptr out, const acb_t z, void * param, slong order, slong prec)
{
    I_param * P = (I_param *) param;
    acb_t ph, w, a;
    acb_init(ph); acb_init(w); acb_init(a);
    if (!phi_eval(ph, z, P->ctx, prec)) { acb_indeterminate(out); goto done; }
    if (order != 0)
    {
        /* holomorphic branch (+-phi)^s log^k(+-phi), indeterminate if Re phi may vanish */
        acb_real_abs(a, ph, 1, prec);
        if (!acb_is_finite(a)) { acb_indeterminate(out); goto done; }
        acb_log(w, a, prec);
        acb_pow_ui(w, w, P->k, prec);
        acb_pow_arb(a, a, P->s, prec);
        acb_mul(w, w, a, prec);
    }
    else
    {
        /* real enclosure of sign * y^s |log y|^k over y in [ylo, yhi], y = |phi| <= 1; h(y) = y^s |log y|^k
           increases on [0, e^{-k/s}] and decreases on [e^{-k/s}, 1], with maximum (k/(e s))^k */
        arb_t m, pk, h1, h2, hm; arf_t lo, hi;
        arb_init(m); arb_init(pk); arb_init(h1); arb_init(h2); arb_init(hm); arf_init(lo); arf_init(hi);
        acb_abs(m, ph, prec);
        arb_get_lbound_arf(lo, m, prec); arb_get_ubound_arf(hi, m, prec);
        if (arf_sgn(lo) < 0) arf_zero(lo);
        if (arf_cmp_si(hi, 1) > 0) arf_one(hi);
        if (arf_cmp(lo, hi) > 0) arf_set(lo, hi);
        hfun(h1, lo, P->s, P->k, prec); hfun(h2, hi, P->s, P->k, prec);
        arb_set_si(pk, -P->k); arb_div(pk, pk, P->s, prec); arb_exp(pk, pk, prec);   /* the peak e^{-k/s} */
        arb_union(m, h1, h2, prec);
        arf_t pl, ph2; arf_init(pl); arf_init(ph2);
        arb_get_lbound_arf(pl, pk, prec); arb_get_ubound_arf(ph2, pk, prec);
        if (!(arf_cmp(ph2, lo) < 0 || arf_cmp(pl, hi) > 0))
        {
            /* the peak may lie in [lo, hi]: add its value (k/(e s))^k */
            arb_set_ui(hm, P->k); arb_div(hm, hm, P->s, prec);
            arb_const_e(h1, prec); arb_div(hm, hm, h1, prec);
            arb_pow_ui(hm, hm, P->k, prec);
            arb_union(m, m, hm, prec);
        }
        arf_clear(pl); arf_clear(ph2);
        if (P->k % 2) arb_neg(m, m);
        acb_set_arb(w, m);
        arb_clear(m); arb_clear(pk); arb_clear(h1); arb_clear(h2); arb_clear(hm); arf_clear(lo); arf_clear(hi);
    }
    acb_mul(a, z, z, prec);
    acb_div(out, w, a, prec);
done:
    acb_clear(ph); acb_clear(w); acb_clear(a);
    return 0;
}

void lq_Ik(arb_t res, const phi_ctx_t ctx, const arb_t s, int k, slong prec)
{
    I_param P = { ctx, s, k };
    acb_calc_integrate_opt_t opt;
    acb_t a, b, r;
    arb_t sum, t, T;
    mag_t tol;
    integ_opts(opt);
    acb_init(a); acb_init(b); acb_init(r);
    arb_init(sum); arb_init(t); arb_init(T);
    mag_init(tol);
    mag_set_ui_2exp_si(tol, 1, lq_G_tol_exp);
    arb_zero(sum);
    if (ctx->rademacher || k < 1) { fprintf(stderr, "lq_Ik: needs q > 1 and k >= 1\n"); abort(); }
    double H = ctx->H;
    for (slong i = 0; i < ctx->M; i++)
    {
        double lo = (i == 0) ? DELTA : (i - 0.5) * H;
        double hi = (i == ctx->M - 1) ? i * H : (i + 0.5) * H;
        if (hi <= lo) continue;
        acb_set_d(a, lo); acb_set_d(b, hi);
        acb_calc_integrate(r, I_integrand, &P, a, b, prec, tol, opt, prec);
        arb_add(sum, sum, acb_realref(r), prec);
    }
    /* [0, DELTA]: phi >= 1 - m2 u^2/2 there, so 0 <= -log phi <= m2 u^2 (m2 u^2 <= 1), and the integrand has the
       sign (-1)^k and absolute value <= m2^k u^{2k-2} <= m2^k */
    arb_pow_ui(t, ctx->m2, k, prec);
    arb_mul_dbl(t, t, DELTA, prec);
    if (k % 2) arb_neg(t, t);
    add_interval_0(sum, t, prec);
    /* tail [U, inf): |phi| <= D/u <= 1 and y^s |log y|^k <= y^{s-1} (k/e)^k, so the absolute value is at most
       (k/e)^k D^{s-1} U^{-s}/s, with the sign (-1)^k */
    arb_set_d(T, ctx->U);
    if (!arb_le(ctx->D, T)) { fprintf(stderr, "lq_Ik: D > U\n"); abort(); }
    {
        arb_t e; arb_init(e);
        arb_set_ui(e, k); arb_const_e(t, prec); arb_div(e, e, t, prec); arb_pow_ui(e, e, k, prec);
        arb_sub_ui(t, s, 1, prec); arb_pow(t, ctx->D, t, prec); arb_mul(e, e, t, prec);
        arb_pow(t, T, s, prec); arb_div(e, e, t, prec); arb_div(e, e, s, prec);
        if (k % 2) arb_neg(e, e);
        add_interval_0(sum, e, prec);
        arb_clear(e);
    }
    arb_set(res, sum);
    acb_clear(a); acb_clear(b); acb_clear(r);
    arb_clear(sum); arb_clear(t); arb_clear(T);
    mag_clear(tol);
}

/* ----------------------------- H(a,b) ----------------------------- */

typedef struct { const phi_ctx_struct * ctx; arb_srcptr a, b, e; } H_param;

static int H_integrand(acb_ptr out, const acb_t t, void * param, slong order, slong prec)
{
    H_param * P = (H_param *) param;
    acb_t x, pa, pb, w;
    acb_init(x); acb_init(pa); acb_init(pb); acb_init(w);
    acb_mul_arb(x, t, P->a, prec);
    if (!phi_eval(pa, x, P->ctx, prec)) { acb_indeterminate(out); goto done; }
    acb_mul_arb(x, t, P->b, prec);
    if (!phi_eval(pb, x, P->ctx, prec)) { acb_indeterminate(out); goto done; }
    {
        arb_t one; arb_init(one); arb_one(one);
        abs_pow(w, pa, one, order != 0, prec);
        arb_clear(one);
    }
    abs_pow(pb, pb, P->e, order != 0, prec);
    if (!acb_is_finite(w) || !acb_is_finite(pb)) { acb_indeterminate(out); goto done; }
    acb_mul(w, w, pb, prec);
    acb_sub_ui(w, w, 1, prec);
    acb_neg(w, w);
    acb_mul(x, t, t, prec);
    acb_div(out, w, x, prec);
done:
    acb_clear(x); acb_clear(pa); acb_clear(pb); acb_clear(w);
    return 0;
}

void lq_H(arb_t res, const phi_ctx_t ctx, const arb_t a, const arb_t b, slong prec)
{
    arb_t e, sum, t, T, u;
    arb_init(e); arb_init(sum); arb_init(t); arb_init(T); arb_init(u);
    /* e = (1 - a^2)/b^2 */
    arb_mul(e, a, a, prec);
    arb_sub_ui(e, e, 1, prec);
    arb_neg(e, e);
    arb_mul(t, b, b, prec);
    arb_div(e, e, t, prec);
    H_param P = { ctx, a, b, e };
    double ad = arf_get_d(arb_midref(a), ARF_RND_UP);
    double L = 0.5 * ctx->H / ad;
    double Tend = ctx->U / ad * (1 - 1e-12);
    arb_zero(sum);
    integrate_chunks(sum, H_integrand, &P, L, Tend, prec);
    /* [0, DELTA]: integrand in [0, m2/2] */
    arb_mul_dbl(t, ctx->m2, 0.5 * DELTA, prec);
    add_interval_0(sum, t, prec);
    /* tail [T, inf), T = Tend: 1/T - [0, B],
       B >= int_T^inf |phi(a t)| |phi(b t)|^e / t^2 with |phi(x)| <= min(1, D/x) */
    arb_set_d(T, Tend);
    {
        arb_t B, bt; arb_init(B); arb_init(bt);
        arb_mul(bt, b, T, prec);
        if (arb_le(ctx->D, bt))
        {
            /* (D/a)(D/b)^e T^{-2-e}/(2+e) */
            arb_div(B, ctx->D, b, prec);
            arb_pow(B, B, e, prec);
            arb_mul(B, B, ctx->D, prec);
            arb_div(B, B, a, prec);
            arb_add_ui(u, e, 2, prec);
            arb_neg(t, u);
            arb_pow(t, T, t, prec);
            arb_mul(B, B, t, prec);
            arb_div(B, B, u, prec);
        }
        else
        {
            /* (D/a) T^{-2}/2 */
            arb_div(B, ctx->D, a, prec);
            arb_div(B, B, T, prec);
            arb_div(B, B, T, prec);
            arb_mul_2exp_si(B, B, -1);
        }
        arb_neg(B, B);
        add_interval_0(sum, B, prec);
        arb_inv(t, T, prec);
        arb_add(sum, sum, t, prec);
        arb_clear(B); arb_clear(bt);
    }
    arb_const_pi(t, prec);
    arb_div(sum, sum, t, prec);
    arb_mul_2exp_si(res, sum, 1);
    arb_clear(e); arb_clear(sum); arb_clear(t); arb_clear(T); arb_clear(u);
}

/* ----------------------------- k_U and P_U ----------------------------- */

typedef struct { const phi_ctx_struct * ctx; arb_srcptr a1, a2, z; int kind; } U_param;

static int U_integrand(acb_ptr out, const acb_t t, void * param, slong order, slong prec)
{
    U_param * P = (U_param *) param;
    acb_t x, p1, p2, w;
    acb_init(x); acb_init(p1); acb_init(p2); acb_init(w);
    acb_mul_arb(x, t, P->a1, prec);
    if (!phi_eval(p1, x, P->ctx, prec)) { acb_indeterminate(out); goto done; }
    acb_mul_arb(x, t, P->a2, prec);
    if (!phi_eval(p2, x, P->ctx, prec)) { acb_indeterminate(out); goto done; }
    acb_mul(p1, p1, p2, prec);
    acb_mul_arb(x, t, P->z, prec);
    if (P->kind == 0)
    {
        acb_cos(w, x, prec);          /* (1 - cos zt)/t^2 */
        acb_sub_ui(w, w, 1, prec);
        acb_neg(w, w);
        acb_mul(x, t, t, prec);
        acb_div(w, w, x, prec);
    }
    else
    {
        acb_sin(w, x, prec);          /* sin(zt)/t */
        acb_div(w, w, t, prec);
    }
    acb_mul(out, p1, w, prec);
done:
    acb_clear(x); acb_clear(p1); acb_clear(p2); acb_clear(w);
    return 0;
}

static void U_common(arb_t res, const phi_ctx_t ctx, const arb_t a1, const arb_t a2, const arb_t z,
                     int kind, slong prec)
{
    arb_t sum, t, T, B, at;
    arb_init(sum); arb_init(t); arb_init(T); arb_init(B); arb_init(at);
    U_param P = { ctx, a1, a2, z, kind };
    double ad = arf_get_d(arb_midref(a1), ARF_RND_UP);
    double zd = arf_get_d(arb_midref(z), ARF_RND_UP);
    double L = 0.5 * ctx->H / ad;
    if (zd > 0 && 1.0 / zd < L) L = 1.0 / zd;
    double Tend = ctx->U / ad * (1 - 1e-12);
    arb_zero(sum);
    integrate_chunks(sum, U_integrand, &P, L, Tend, prec);
    /* [0, DELTA] */
    if (kind == 0) { arb_mul(t, z, z, prec); arb_mul_dbl(t, t, 0.5 * DELTA, prec); }
    else { arb_mul_dbl(t, z, DELTA, prec); }
    add_pm(sum, t, prec);
    /* tail: kind 0: |.| <= 2 int_T^inf |phi(a1 t) phi(a2 t)|/t^2 ; kind 1: int_T^inf |phi phi|/t */
    arb_set_d(T, Tend);
    arb_mul(at, a2, T, prec);
    if (arb_le(ctx->D, at))
    {
        /* |phi(a1 t) phi(a2 t)| <= D^2/(a1 a2 t^2) */
        arb_mul(B, ctx->D, ctx->D, prec);
        arb_div(B, B, a1, prec);
        arb_div(B, B, a2, prec);
        arb_pow_ui(t, T, kind == 0 ? 3 : 2, prec);
        arb_div(B, B, t, prec);
        if (kind == 0) { arb_mul_2exp_si(B, B, 1); arb_div_ui(B, B, 3, prec); }
        else arb_mul_2exp_si(B, B, -1);
    }
    else
    {
        arb_div(B, ctx->D, a1, prec);
        arb_pow_ui(t, T, kind == 0 ? 2 : 1, prec);
        arb_div(B, B, t, prec);
        /* kind 0: 2 * (D/a1) T^{-2}/2 ; kind 1: (D/a1)/T */
    }
    add_pm(sum, B, prec);
    arb_const_pi(t, prec);
    arb_div(sum, sum, t, prec);
    arb_mul_2exp_si(res, sum, 1);
    arb_clear(sum); arb_clear(t); arb_clear(T); arb_clear(B); arb_clear(at);
}

void lq_kU(arb_t res, const phi_ctx_t ctx, const arb_t a1, const arb_t a2, const arb_t z, slong prec)
{
    U_common(res, ctx, a1, a2, z, 0, prec);
}

void lq_PU(arb_t res, const phi_ctx_t ctx, const arb_t a1, const arb_t a2, const arb_t z, slong prec)
{
    U_common(res, ctx, a1, a2, z, 1, prec);
}

/* ----------------------------- closed forms ----------------------------- */

void lq_c2(arb_t res, const phi_ctx_t ctx, slong prec)
{
    arb_t t; arb_init(t);
    arb_one(t);
    arb_mul_2exp_si(t, t, -1);
    arb_sub(t, t, ctx->alpha, prec);    /* 1/2 - 1/q */
    arb_set_ui(res, 2);
    arb_pow(res, res, t, prec);
    arb_mul(res, res, ctx->m1, prec);
    arb_clear(t);
}

void lq_g(arb_t res, const phi_ctx_t ctx, slong prec)
{
    arb_t t; arb_init(t);
    arb_const_pi(t, prec);
    arb_div(res, ctx->m2, t, prec);
    arb_mul_2exp_si(res, res, 1);
    arb_sqrt(res, res, prec);
    arb_clear(t);
}

void lq_cstar(arb_t res, const phi_ctx_t ctx, slong prec)
{
    arb_t a, b; arb_init(a); arb_init(b);
    lq_c2(a, ctx, prec);
    lq_g(b, ctx, prec);
    arb_min(res, a, b, prec);
    arb_clear(a); arb_clear(b);
}

void lq_E2(arb_t res, const phi_ctx_t ctx, const arb_t a1, const arb_t a2, slong prec)
{
    arb_t x, y, r;
    arb_init(x); arb_init(y); arb_init(r);
    if (ctx->rademacher)
    {
        arb_max(res, a1, a2, prec);
    }
    else
    {
        arb_pow(x, a1, ctx->p, prec);
        arb_pow(y, a2, ctx->p, prec);
        arb_add(x, x, y, prec);
        arb_pow(res, x, ctx->beta, prec);
        arb_mul(res, res, ctx->m1, prec);
    }
    arb_clear(x); arb_clear(y); arb_clear(r);
}
