#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/arb_hypgeom.h>
#include <flint/acb_calc.h>
#include "phi.h"

void lq_moment(arb_t res, const arb_t alpha, const arb_t beta, const arb_t r, slong prec)
{
    arb_t x, g;
    arb_init(x); arb_init(g);
    arb_mul(x, r, beta, prec);
    arb_add(x, x, alpha, prec);
    arb_gamma(res, x, prec);
    arb_gamma(g, alpha, prec);
    arb_div(res, res, g, prec);
    arb_clear(x); arb_clear(g);
}

static void moment_si(arb_t res, const phi_ctx_t ctx, slong r, slong prec)
{
    arb_t rr; arb_init(rr);
    arb_set_si(rr, r);
    lq_moment(res, ctx->alpha, ctx->beta, rr, prec);
    arb_clear(rr);
}

/* log of b_n = m_{2n} y^{2n} / (2n)! in double precision (estimate only) */
static double log_bn(double alpha, double beta, double y, long n)
{
    return lgamma(alpha + 2.0 * n * beta) - lgamma(alpha) + 2.0 * n * log(y) - lgamma(2.0 * n + 1.0);
}

void phi_taylor_series(arb_ptr out, const phi_ctx_t ctx, const arb_t c, slong K, slong prec)
{
    double al = arf_get_d(arb_midref(ctx->alpha), ARF_RND_NEAR);
    double be = arf_get_d(arb_midref(ctx->beta), ARF_RND_NEAR);
    double cd = arf_get_d(arb_midref(c), ARF_RND_NEAR);
    double y = cd + 1.0, lmax = 0.0;
    long n, N;
    /* find peak and cut-off */
    for (n = 0; ; n++)
    {
        double l = log_bn(al, be, y, n);
        if (l > lmax) lmax = l;
        if (n > 2 && l < lmax - 1.0 && l < -(prec + 40) * log(2.0))
        {
            /* ratio bound must be <= 1/2 from here on */
            double r = pow(al + 2.0 * n * be, 2.0 * be) * y * y / ((2.0 * n + 1) * (2.0 * n + 2));
            if (r < 0.25) break;
        }
        if (n > 2000000) { fprintf(stderr, "series: too many terms\n"); abort(); }
    }
    N = n;
    slong ip = prec + (slong) (lmax / log(2.0)) + 40;
    arb_ptr acc = _arb_vec_init(K), nw = _arb_vec_init(K);
    arb_t a, m, f, c2, tc, t;
    arb_init(a); arb_init(m); arb_init(f); arb_init(c2); arb_init(tc); arb_init(t);
    arb_t al_ip, be_ip;
    arb_init(al_ip); arb_init(be_ip);
    if (!ctx->is_ball)
    {
        fmpq_t a; fmpq_init(a);
        fmpq_inv(a, ctx->q);
        arb_set_fmpq(al_ip, a, ip);
        fmpq_sub_si(a, a, 1);
        fmpq_neg(a, a);
        arb_set_fmpq(be_ip, a, ip);
        fmpq_clear(a);
    }
    else
    {
        arb_set(al_ip, ctx->alpha);
        arb_set(be_ip, ctx->beta);
    }
    arb_mul(c2, c, c, ip);
    arb_mul_2exp_si(tc, c, 1);
    for (n = N; n >= 0; n--)
    {
        slong j;
        /* nw = (c^2 + 2 c x + x^2) acc */
        for (j = 0; j < K; j++)
        {
            arb_mul(nw + j, c2, acc + j, ip);
            if (j >= 1) arb_addmul(nw + j, tc, acc + j - 1, ip);
            if (j >= 2) arb_add(nw + j, nw + j, acc + j - 2, ip);
        }
        /* a_n = (-1)^n m_{2n} / (2n)!, with alpha, beta exact at precision ip */
        {
            arb_t rr; arb_init(rr);
            arb_set_si(rr, 2 * n);
            lq_moment(m, al_ip, be_ip, rr, ip);
            arb_clear(rr);
        }
        arb_fac_ui(f, 2 * n, ip);
        arb_div(a, m, f, ip);
        if (n & 1) arb_neg(a, a);
        arb_add(nw + 0, nw + 0, a, ip);
        _arb_vec_swap(acc, nw, K);
    }
    /* tail: sum_{n>N} m_{2n} (c+1)^{2n}/(2n)! <= 2 b_{N+1} provided the ratio bound <= 1/2 */
    {
        arb_t b, r, y1, x;
        arb_init(b); arb_init(r); arb_init(y1); arb_init(x);
        arb_add_ui(y1, c, 1, ip);
        arb_set_si(x, 2 * (N + 1));
        lq_moment(m, al_ip, be_ip, x, ip);
        arb_pow_ui(b, y1, 2 * (N + 1), ip);
        arb_mul(b, b, m, ip);
        arb_fac_ui(f, 2 * (N + 1), ip);
        arb_div(b, b, f, ip);
        /* ratio bound at n = N+1: (alpha + 2n beta)^{2 beta} y^2 / ((2n+1)(2n+2)), decreasing in n */
        arb_set_si(x, 2 * (N + 1));
        arb_mul(x, x, ctx->beta, ip);
        arb_add(x, x, ctx->alpha, ip);
        arb_mul_2exp_si(t, ctx->beta, 1);
        arb_pow(r, x, t, ip);
        arb_mul(r, r, y1, ip);
        arb_mul(r, r, y1, ip);
        arb_div_ui(r, r, (2 * (N + 1) + 1) * (2 * (N + 1) + 2), ip);
        arb_set_d(t, 0.5);
        if (!arb_le(r, t)) { fprintf(stderr, "series: ratio bound failed\n"); abort(); }
        arb_mul_2exp_si(b, b, 1);
        mag_t e; mag_init(e);
        arb_get_mag(e, b);
        for (slong j = 0; j < K; j++)
        {
            arb_add_error_mag(acc + j, e);
            arb_set_round(out + j, acc + j, prec);
        }
        mag_clear(e);
        arb_clear(b); arb_clear(r); arb_clear(y1); arb_clear(x);
    }
    arb_clear(al_ip); arb_clear(be_ip);
    _arb_vec_clear(acc, K); _arb_vec_clear(nw, K);
    arb_clear(a); arb_clear(m); arb_clear(f); arb_clear(c2); arb_clear(tc); arb_clear(t);
}

/* ------------------------------------------------------------------ */
/* Rotated-contour integral  J_j = int_0^Rmax r^{j+p-2} exp(i c e^{i th} r - r^p e^{i p th}) dr */

typedef struct
{
    arb_t expo;      /* j + p - 2 */
    arb_t p;
    acb_t lin;       /* i c e^{i th} */
    acb_t pw;        /* e^{i p th} */
    arb_t c;
} contour_param;

static int contour_integrand(acb_ptr out, const acb_t r, void * param, slong order, slong prec)
{
    contour_param * P = (contour_param *) param;
    if (!arb_is_positive(acb_realref(r)))
    {
        if (order == 1) { acb_indeterminate(out); return 0; }
        /* crude bound on a box touching 0: |r|^{expo} * exp(|c||r|) (|exp(-r^p e^{i p th})| <= e^{|r|^p}) */
        mag_t m, t; arb_t rm, b;
        mag_init(m); mag_init(t); arb_init(rm); arb_init(b);
        acb_get_mag(m, r);
        arf_set_mag(arb_midref(rm), m);
        mag_zero(arb_radref(rm));
        arb_pow(b, rm, P->expo, prec);
        arb_t e; arb_init(e);
        arb_mul(e, rm, P->c, prec);
        arb_abs(e, e);
        arb_t rp; arb_init(rp);
        arb_pow(rp, rm, P->p, prec);
        arb_add(e, e, rp, prec);
        arb_exp(e, e, prec);
        arb_mul(b, b, e, prec);
        arb_get_mag(t, b);
        acb_zero(out);
        acb_add_error_mag(out, t);
        mag_clear(m); mag_clear(t); arb_clear(rm); arb_clear(b); arb_clear(e); arb_clear(rp);
        return 0;
    }
    acb_t l, u, v;
    acb_init(l); acb_init(u); acb_init(v);
    acb_log(l, r, prec);
    acb_mul_arb(u, l, P->expo, prec);          /* expo log r */
    acb_mul(v, P->lin, r, prec);               /* i c e^{i th} r */
    acb_add(u, u, v, prec);
    acb_mul_arb(v, l, P->p, prec);
    acb_exp(v, v, prec);                       /* r^p */
    acb_mul(v, v, P->pw, prec);
    acb_sub(u, u, v, prec);
    acb_exp(out, u, prec);
    acb_clear(l); acb_clear(u); acb_clear(v);
    return 0;
}

void phi_taylor_contour(arb_ptr out, const phi_ctx_t ctx, const arb_t c, slong K, slong prec)
{
    contour_param P;
    arb_t th, s, cs, t, pth, Rmax;
    acb_t a, b, J, I, rot;
    mag_t tol;
    acb_calc_integrate_opt_t opt;
    arb_init(th); arb_init(s); arb_init(cs); arb_init(t); arb_init(pth); arb_init(Rmax);
    acb_init(a); acb_init(b); acb_init(J); acb_init(I); acb_init(rot);
    mag_init(tol);
    arb_init(P.expo); arb_init(P.p); acb_init(P.lin); acb_init(P.pw); arb_init(P.c);
    acb_calc_integrate_opt_init(opt);
    opt->eval_limit = 1000000;
    opt->depth_limit = 200;

    arb_set(P.p, ctx->p);
    arb_set(P.c, c);
    /* th = pi / (3 p) */
    arb_const_pi(th, prec);
    arb_div(th, th, ctx->p, prec);
    arb_div_ui(th, th, 3, prec);
    arb_sin_cos(s, cs, th, prec);
    /* lin = i c e^{i th} = c(-sin th + i cos th) */
    arb_mul(acb_realref(P.lin), c, s, prec);
    arb_neg(acb_realref(P.lin), acb_realref(P.lin));
    arb_mul(acb_imagref(P.lin), c, cs, prec);
    /* pw = e^{i p th} = e^{i pi/3} */
    arb_mul(pth, ctx->p, th, prec);
    arb_sin_cos(acb_imagref(P.pw), acb_realref(P.pw), pth, prec);

    double cd = arf_get_d(arb_midref(c), ARF_RND_NEAR);
    double pd = arf_get_d(arb_midref(ctx->p), ARF_RND_NEAR);
    double sd = sin(M_PI / (3 * pd));
    mag_set_ui_2exp_si(tol, 1, -prec + 20);

    for (slong j = 0; j < K; j++)
    {
        /* truncation: integrand modulus r^{j+p-2} exp(-c r sin th - r^p/2) */
        double ex = j + pd - 2.0, R0;
        double target = -(prec + 30) * log(2.0);
        /* choose Rmax with  log(full integral bound) - c Rmax sin th < target  */
        double lfull = lgamma((j + pd - 1) / pd) - log(pd) + ((j + pd - 1) / pd) * log(2.0);
        R0 = 1.0;
        while (lfull - cd * R0 * sd > target && R0 < 1e6) R0 *= 1.25;
        /* also make sure exp(-R0^p/2) small enough on its own */
        while (ex * log(R0) - pow(R0, pd) / 2 > target) R0 *= 1.25;
        arb_set_d(Rmax, R0);
        arb_set_si(P.expo, j);
        arb_add(P.expo, P.expo, ctx->p, prec);
        arb_sub_ui(P.expo, P.expo, 2, prec);
        acb_zero(a);
        acb_set_arb(b, Rmax);
        acb_calc_integrate(J, contour_integrand, &P, a, b, prec, tol, opt, prec);
        /* rigorous tail beyond Rmax: e^{-c Rmax sin th} * int_0^inf r^{j+p-2} e^{-r^p cos(p th)} dr,
           cos(p th) = 1/2: the integral equals Gamma((j+p-1)/p) 2^{(j+p-1)/p} / p */
        {
            arb_t tail, g, e;
            arb_init(tail); arb_init(g); arb_init(e);
            arb_add_si(g, ctx->p, j - 1, prec);
            arb_div(g, g, ctx->p, prec);
            arb_set_ui(e, 2);
            arb_pow(e, e, g, prec);
            arb_gamma(tail, g, prec);
            arb_mul(tail, tail, e, prec);
            arb_div(tail, tail, ctx->p, prec);
            arb_mul(e, c, s, prec);
            arb_mul(e, e, Rmax, prec);
            arb_neg(e, e);
            arb_exp(e, e, prec);
            arb_mul(tail, tail, e, prec);
            mag_t m; mag_init(m);
            arb_get_mag(m, tail);
            acb_add_error_mag(J, m);
            mag_clear(m);
            arb_clear(tail); arb_clear(g); arb_clear(e);
        }
        /* I_j = c_p e^{i (j+p-1) th} J_j */
        arb_add_si(t, ctx->p, j - 1, prec);
        arb_mul(t, t, th, prec);
        arb_sin_cos(acb_imagref(rot), acb_realref(rot), t, prec);
        acb_mul(I, J, rot, prec);
        acb_mul_arb(I, I, ctx->cp, prec);
        /* phi^{(j)}(c)/j! = 2 Re(i^j I_j) / j! */
        acb_set(rot, I);
        for (slong k = 0; k < (j & 3); k++) acb_mul_onei(rot, rot);
        arb_mul_2exp_si(out + j, acb_realref(rot), 1);
        arb_fac_ui(t, j, prec);
        arb_div(out + j, out + j, t, prec);
    }
    arb_clear(th); arb_clear(s); arb_clear(cs); arb_clear(t); arb_clear(pth); arb_clear(Rmax);
    acb_clear(a); acb_clear(b); acb_clear(J); acb_clear(I); acb_clear(rot);
    mag_clear(tol);
    arb_clear(P.expo); arb_clear(P.p); acb_clear(P.lin); acb_clear(P.pw); arb_clear(P.c);
}

/* ------------------------------------------------------------------ */

static void phi_ctx_init_common(phi_ctx_t ctx, const fmpq_t q, const fmpq_t q_hi, double U, double H,
                                double R, slong K, slong wp);

void phi_ctx_init(phi_ctx_t ctx, const fmpq_t q, double U, double H, double R, slong K, slong wp)
{
    phi_ctx_init_common(ctx, q, q, U, H, R, K, wp);
}

void phi_ctx_init_ball(phi_ctx_t ctx, const fmpq_t q_lo, const fmpq_t q_hi, double U, double H, double R,
                       slong K, slong wp)
{
    phi_ctx_init_common(ctx, q_lo, q_hi, U, H, R, K, wp);
}

static void phi_ctx_init_common(phi_ctx_t ctx, const fmpq_t q, const fmpq_t q_hi, double U, double H,
                                double R, slong K, slong wp)
{
    slong prec = wp + 30;
    fmpq_init(ctx->q);
    fmpq_set(ctx->q, q);
    fmpq_init(ctx->q_hi);
    fmpq_set(ctx->q_hi, q_hi);
    ctx->is_ball = !fmpq_equal(q, q_hi);
    arb_init(ctx->qa); arb_init(ctx->alpha); arb_init(ctx->beta); arb_init(ctx->p);
    arb_init(ctx->cp); arb_init(ctx->m2); arb_init(ctx->m1); arb_init(ctx->D);
    mag_init(ctx->rem);
    ctx->K = K; ctx->H = H; ctx->R = R; ctx->wp = wp;
    ctx->rademacher = fmpq_is_one(q);
    ctx->coef = NULL;
    ctx->M = 0;
    ctx->U = U;
    arb_set_fmpq(ctx->qa, q, prec);
    if (ctx->is_ball)
    {
        arb_t t; arb_init(t);
        arb_set_fmpq(t, q_hi, prec);
        arb_union(ctx->qa, ctx->qa, t, prec);
        arb_clear(t);
        if (ctx->rademacher) { fprintf(stderr, "q-interval must not contain 1\n"); abort(); }
    }
    arb_inv(ctx->alpha, ctx->qa, prec);
    arb_sub_ui(ctx->beta, ctx->alpha, 1, prec);
    arb_neg(ctx->beta, ctx->beta);
    if (ctx->rademacher)
    {
        arb_one(ctx->m2); arb_one(ctx->m1);
        arb_pos_inf(ctx->p);
        return;
    }
    arb_inv(ctx->p, ctx->beta, prec);
    /* c_p = p / (2 Gamma(alpha)) */
    arb_gamma(ctx->cp, ctx->alpha, prec);
    arb_div(ctx->cp, ctx->p, ctx->cp, prec);
    arb_mul_2exp_si(ctx->cp, ctx->cp, -1);
    moment_si(ctx->m2, ctx, 2, prec);
    moment_si(ctx->m1, ctx, 1, prec);
    /* f_max = c_p (1-2 beta)^{1-2 beta} e^{-(1-2 beta)}, D = 4 f_max */
    {
        arb_t u, v;
        arb_init(u); arb_init(v);
        arb_mul_2exp_si(u, ctx->beta, 1);
        arb_sub_ui(u, u, 1, prec);
        arb_neg(u, u);                    /* 1 - 2 beta >= 0 */
        if (arb_is_zero(u)) arb_one(v);
        else if (!arb_is_positive(u))
        {
            /* x^x e^{-x} on [0, ub]: decreasing from 1, so bounded by 1 and >= its value at ub */
            arb_t w, e; arb_init(w); arb_init(e);
            arf_t ub; arf_init(ub);
            arb_get_ubound_arf(ub, u, prec);
            arb_set_arf(w, ub);
            arb_pow(v, w, w, prec);
            arb_neg(e, w); arb_exp(e, e, prec);
            arb_mul(v, v, e, prec);
            arb_one(w);
            arb_union(v, v, w, prec);
            arb_clear(w); arb_clear(e); arf_clear(ub);
        }
        else
        {
            arb_pow(v, u, u, prec);
            arb_t e; arb_init(e);
            arb_neg(e, u); arb_exp(e, e, prec);
            arb_mul(v, v, e, prec);
            arb_clear(e);
        }
        arb_mul(ctx->D, ctx->cp, v, prec);
        arb_mul_2exp_si(ctx->D, ctx->D, 2);
        arb_clear(u); arb_clear(v);
    }
    /* remainder sum_{j>=K} m_j R^j / j!  <= 2 m_K R^K / K!  if the ratio bound
       (alpha + j beta)^beta R/(j+1) <= 1/2 at j = K (it decreases in j) */
    {
        arb_t m, Rr, t, x, r;
        arb_init(m); arb_init(Rr); arb_init(t); arb_init(x); arb_init(r);
        arb_set_d(Rr, R);
        arb_set_si(x, K);
        arb_mul(x, x, ctx->beta, prec);
        arb_add(x, x, ctx->alpha, prec);
        arb_pow(r, x, ctx->beta, prec);
        arb_mul(r, r, Rr, prec);
        arb_div_ui(r, r, K + 1, prec);
        arb_set_d(t, 0.5);
        if (!arb_le(r, t)) { fprintf(stderr, "remainder ratio bound failed\n"); abort(); }
        moment_si(m, ctx, K, prec);
        arb_pow_ui(t, Rr, K, prec);
        arb_mul(m, m, t, prec);
        arb_fac_ui(t, K, prec);
        arb_div(m, m, t, prec);
        arb_mul_2exp_si(m, m, 1);
        arb_get_mag(ctx->rem, m);
        arb_clear(m); arb_clear(Rr); arb_clear(t); arb_clear(x); arb_clear(r);
    }
    ctx->M = (slong) floor(U / H + 1e-9) + 1;
    ctx->U = (ctx->M - 1) * H;
    ctx->coef = _arb_vec_init(ctx->M * K);
    {
        /* series up to where its precision cost is moderate: E cosh((c+1)X) <= 2^200 */
        double al = arf_get_d(arb_midref(ctx->alpha), ARF_RND_NEAR);
        double be = arf_get_d(arb_midref(ctx->beta), ARF_RND_NEAR);
        double c;
        ctx->series_max = 0;
        for (c = 0; c <= U + H && !ctx->is_ball; c += H)
        {
            double lmax = 0;
            for (long n = 0; n < 100000; n++)
            {
                double l = log_bn(al, be, c + 1.0, n);
                if (l > lmax) lmax = l;
                if (n > 10 && l < lmax - 50) break;
            }
            if (lmax / log(2.0) > 200) break;
            ctx->series_max = c;
        }
    }
    arb_t c; arb_init(c);
    for (slong i = 0; i < ctx->M; i++)
    {
        arb_set_d(c, i * H);
        if (i * H <= ctx->series_max + 1e-12)
            phi_taylor_series(ctx->coef + i * K, ctx, c, K, wp);
        else
            phi_taylor_contour(ctx->coef + i * K, ctx, c, K, wp);
    }
    arb_clear(c);
}

void phi_ctx_clear(phi_ctx_t ctx)
{
    if (ctx->coef) _arb_vec_clear(ctx->coef, ctx->M * ctx->K);
    fmpq_clear(ctx->q);
    fmpq_clear(ctx->q_hi);
    arb_clear(ctx->qa); arb_clear(ctx->alpha); arb_clear(ctx->beta); arb_clear(ctx->p);
    arb_clear(ctx->cp); arb_clear(ctx->m2); arb_clear(ctx->m1); arb_clear(ctx->D);
    mag_clear(ctx->rem);
}

int phi_eval(acb_t res, const acb_t z, const phi_ctx_t ctx, slong prec)
{
    if (ctx->rademacher) { acb_cos(res, z, prec); return 1; }
    acb_t w;
    acb_init(w);
    acb_set(w, z);
    if (arf_sgn(arb_midref(acb_realref(w))) < 0) acb_neg(w, w);
    double x = arf_get_d(arb_midref(acb_realref(w)), ARF_RND_NEAR);
    slong i = (slong) floor(x / ctx->H + 0.5);
    if (i < 0) i = 0;
    if (i >= ctx->M) { acb_indeterminate(res); acb_clear(w); return 0; }
    {
        arb_t ci; arb_init(ci);
        arb_set_d(ci, i * ctx->H);
        arb_sub(acb_realref(w), acb_realref(w), ci, prec);
        arb_clear(ci);
    }
    {
        mag_t m, r;
        mag_init(m); mag_init(r);
        acb_get_mag(m, w);
        mag_set_d_lower(r, ctx->R);
        if (mag_cmp(m, r) > 0)
        {
            mag_clear(m); mag_clear(r);
            acb_indeterminate(res); acb_clear(w); return 0;
        }
        mag_clear(m); mag_clear(r);
    }
    arb_srcptr cf = ctx->coef + i * ctx->K;
    acb_t s;
    acb_init(s);
    acb_set_arb(s, cf + ctx->K - 1);
    for (slong j = ctx->K - 2; j >= 0; j--)
    {
        acb_mul(s, s, w, prec);
        arb_add(acb_realref(s), acb_realref(s), cf + j, prec);
    }
    acb_add_error_mag(s, ctx->rem);
    acb_swap(res, s);
    acb_clear(s); acb_clear(w);
    return 1;
}

/* Derivatives phi^{(k)}(z), 0 <= k <= 3, from the same Taylor table as phi_eval. On the disk |w| <= R around a
   real centre c the remainder of the k-th derivative is at most
       sum_{j>=K} m_j R^{j-k}/(j-k)! <= (T_K K^k / R^k) sum_i (e^{k/K}/2)^i = rem (K/R)^k / (2 - e^{k/K}),
   where T_j = m_j R^j / j! (T_{j+1} <= T_j / 2 for j >= K, checked at initialisation), rem = 2 T_K and
   j!/(j-k)! <= j^k <= K^k e^{k(j-K)/K}. phi^{(k)} has the parity of k. */
int phi_eval_d(acb_t res, const acb_t z, slong k, const phi_ctx_t ctx, slong prec)
{
    if (k < 0 || k > 3) { fprintf(stderr, "phi_eval_d: k = %ld\n", (long) k); abort(); }
    if (k == 0) return phi_eval(res, z, ctx, prec);
    if (ctx->rademacher)
    {
        if (k == 1) { acb_sin(res, z, prec); acb_neg(res, res); }
        else if (k == 2) { acb_cos(res, z, prec); acb_neg(res, res); }
        else acb_sin(res, z, prec);
        return 1;
    }
    acb_t w;
    acb_init(w);
    acb_set(w, z);
    int flip = 0;
    if (arf_sgn(arb_midref(acb_realref(w))) < 0) { acb_neg(w, w); flip = (k % 2 == 1); }
    double x = arf_get_d(arb_midref(acb_realref(w)), ARF_RND_NEAR);
    slong i = (slong) floor(x / ctx->H + 0.5);
    if (i < 0) i = 0;
    if (i >= ctx->M) { acb_indeterminate(res); acb_clear(w); return 0; }
    {
        arb_t ci; arb_init(ci);
        arb_set_d(ci, i * ctx->H);
        arb_sub(acb_realref(w), acb_realref(w), ci, prec);
        arb_clear(ci);
    }
    {
        mag_t m, r;
        mag_init(m); mag_init(r);
        acb_get_mag(m, w);
        mag_set_d_lower(r, ctx->R);
        if (mag_cmp(m, r) > 0)
        {
            mag_clear(m); mag_clear(r);
            acb_indeterminate(res); acb_clear(w); return 0;
        }
        mag_clear(m); mag_clear(r);
    }
    arb_srcptr cf = ctx->coef + i * ctx->K;
    acb_t s;
    arb_t c;
    acb_init(s); arb_init(c);
    /* sum_{j>=k} cf_j j!/(j-k)! w^{j-k} by Horner */
    acb_zero(s);
    for (slong j = ctx->K - 1; j >= k; j--)
    {
        acb_mul(s, s, w, prec);
        arb_set(c, cf + j);
        for (slong l = 0; l < k; l++) arb_mul_si(c, c, j - l, prec);
        arb_add(acb_realref(s), acb_realref(s), c, prec);
    }
    {
        arb_t f, e;
        mag_t m;
        arb_init(f); arb_init(e); mag_init(m);
        arb_set_si(e, k);
        arb_div_si(e, e, ctx->K, prec);
        arb_exp(e, e, prec);
        arb_sub_ui(e, e, 2, prec);
        arb_neg(e, e);                                 /* 2 - e^{k/K} > 0 for k <= 3 < K */
        arb_set_si(f, ctx->K);
        {
            arb_t Rr; arb_init(Rr);
            arb_set_d(Rr, ctx->R);
            arb_div(f, f, Rr, prec);
            arb_clear(Rr);
        }
        arb_pow_ui(f, f, k, prec);
        arb_div(f, f, e, prec);
        arb_get_mag(m, f);
        mag_mul(m, m, ctx->rem);
        acb_add_error_mag(s, m);
        arb_clear(f); arb_clear(e); mag_clear(m);
    }
    if (flip) acb_neg(s, s);
    acb_swap(res, s);
    acb_clear(s); acb_clear(w); arb_clear(c);
    return 1;
}

/* D_k with |phi^{(k)}(t)| <= D_k/|t| for real t != 0: integrating by parts once,
   |phi^{(k)}(t)| <= ||(x^k f)'||_1 / |t|, and x^k f is unimodal on (0, inf), vanishing at 0 (k >= 1, or p > 2)
   and at infinity, so ||(x^k f)'||_1 = 4 max_x x^k f(x) = 4 c_p u^u e^{-u}, u = (k + p - 2)/p = 1 - 2 beta + k beta.
   (For k = 0 and p = 2 this is an upper bound as well.) */
void phi_decay(arb_t res, const phi_ctx_t ctx, slong k, slong prec)
{
    if (k == 0) { arb_set(res, ctx->D); return; }
    if (ctx->rademacher) { arb_pos_inf(res); return; }
    arb_t u, v, e;
    arb_init(u); arb_init(v); arb_init(e);
    arb_mul_si(u, ctx->beta, k - 2, prec);
    arb_add_ui(u, u, 1, prec);                         /* 1 + (k - 2) beta > 0 */
    if (!arb_is_positive(u)) { fprintf(stderr, "phi_decay: u not positive\n"); abort(); }
    arb_pow(v, u, u, prec);
    arb_neg(e, u);
    arb_exp(e, e, prec);
    arb_mul(v, v, e, prec);
    arb_mul(res, v, ctx->cp, prec);
    arb_mul_2exp_si(res, res, 2);
    arb_clear(u); arb_clear(v); arb_clear(e);
}
