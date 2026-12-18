#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/arb_poly.h>
#include <flint/arb_hypgeom.h>
#include "phis.h"

#define NQ PHIS_NE                /* integrands e^{icx - w} L^q B_q(w) / q!, q <= 4 */
#define NB 24                     /* balls covering the boundary of an ellipse */
#define LOG2_YMIN 72              /* the explicit piece [0, 2^-72] at the start of the path */
#define LOG2_TOL 76               /* acceptance threshold of a segment (absolute, per output) */
#define CSTAR 10.0                /* centres c <= CSTAR: path along the real axis */

static const slong GL_N[PHIS_NGL] = {8, 12, 16, 24, 32};
static const double RHO_INV[3] = {0.25, 0.375, 0.625};   /* exact doubles: rho = 4, 8/3, 1.6 */

/* |coefficients| of B_q(w) = sum_j b_{q,j} w^j (B_0 = 1, B_{q+1} = w (B_q' - B_q)): the Stirling numbers S(q, j) */
static const int BABS[6][6] = {{1, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 0}, {0, 1, 1, 0, 0, 0}, {0, 1, 3, 1, 0, 0},
                               {0, 1, 7, 6, 1, 0}, {0, 1, 15, 25, 10, 1}};

static void die(const char * s) { fprintf(stderr, "phis: %s\n", s); abort(); }

/* N(p) = 1/Gamma(1 + 1/p) as a series in eps = p - pb, length n */
static void norm_series(arb_ptr out, const arb_t pb, slong n, slong prec)
{
    arb_ptr a = _arb_vec_init(n);
    arb_inv(a + 0, pb, prec);                 /* 1/(pb + eps) = sum (-1)^i eps^i / pb^{i+1} */
    for (slong i = 1; i < n; i++)
    {
        arb_mul(a + i, a + i - 1, a + 0, prec);
        arb_neg(a + i, a + i);
    }
    /* a[i] = (-1)^i / pb^{i+1} */
    arb_add_ui(a + 0, a + 0, 1, prec);
    _arb_poly_rgamma_series(out, a, n, n, prec);
    _arb_vec_clear(a, n);
}

/* v_q = e^{icx - w} L^q B_q(w) / q!, q <= 4, w = x^{p_m}, L = log x, at x (point or ball) */
static void integrands(acb_ptr v, const acb_t x, const arb_t c, const phis_ctx_t ctx, slong prec)
{
    acb_t L, w, e, b, t;
    acb_init(L); acb_init(w); acb_init(e); acb_init(b); acb_init(t);
    acb_log(L, x, prec);
    acb_mul_arb(w, L, ctx->pm, prec);
    acb_exp(w, w, prec);
    acb_mul_arb(e, x, c, prec);
    acb_mul_onei(e, e);
    acb_sub(e, e, w, prec);
    acb_exp(e, e, prec);
    acb_set(v + 0, e);
    /* B_1 = -w */
    acb_neg(b, w);
    acb_mul(t, e, L, prec);
    acb_mul(v + 1, t, b, prec);
    /* B_2 = w^2 - w = w (w - 1) */
    acb_sub_ui(b, w, 1, prec);
    acb_mul(b, b, w, prec);
    acb_mul(t, t, L, prec);
    acb_mul(v + 2, t, b, prec);
    acb_mul_2exp_si(v + 2, v + 2, -1);
    /* B_3 = -w^3 + 3 w^2 - w = -w (w^2 - 3 w + 1) */
    acb_sub_ui(b, w, 3, prec);
    acb_mul(b, b, w, prec);
    acb_add_ui(b, b, 1, prec);
    acb_mul(b, b, w, prec);
    acb_neg(b, b);
    acb_mul(t, t, L, prec);
    acb_mul(v + 3, t, b, prec);
    acb_div_ui(v + 3, v + 3, 6, prec);
    /* B_4 = w^4 - 6 w^3 + 7 w^2 - w = w (((w - 6) w + 7) w - 1) */
    acb_sub_ui(b, w, 6, prec);
    acb_mul(b, b, w, prec);
    acb_add_ui(b, b, 7, prec);
    acb_mul(b, b, w, prec);
    acb_sub_ui(b, b, 1, prec);
    acb_mul(b, b, w, prec);
    acb_mul(t, t, L, prec);
    acb_mul(v + 4, t, b, prec);
    acb_div_ui(v + 4, v + 4, 24, prec);
    acb_clear(L); acb_clear(w); acb_clear(e); acb_clear(b); acb_clear(t);
}

/* a ball avoids the branch cut (-oo, 0] of log if its real part or its imaginary part is positive */
static int off_cut(const acb_t x)
{
    return arb_is_positive(acb_realref(x)) || arb_is_positive(acb_imagref(x));
}

/* Mq >= |v_q| on the ball x, X >= |x|; returns 0 if the ball meets the cut or a bound is not finite */
static int ball_bounds(mag_ptr Mq, mag_t X, const acb_t x, const arb_t c, const phis_ctx_t ctx, slong prec)
{
    if (!off_cut(x)) return 0;
    acb_ptr v = _acb_vec_init(NQ);
    integrands(v, x, c, ctx, prec);
    mag_t m;
    mag_init(m);
    int ok = 1;
    for (int q = 0; q < NQ; q++)
    {
        acb_get_mag(m, v + q);
        if (!mag_is_finite(m)) ok = 0;
        mag_max(Mq + q, Mq + q, m);
    }
    acb_get_mag(m, x);
    mag_max(X, X, m);
    mag_clear(m);
    _acb_vec_clear(v, NQ);
    return ok;
}

/* bounds on the ellipse mid + half E_rho, E_rho = {(z + 1/z)/2 : 1 <= |z| <= rho}: by one covering disk (mode 0) or
   by NB disks covering the boundary (mode 1; maximum modulus principle) */
static int ellipse_bounds(mag_ptr Mq, mag_t X, const acb_t mid, const acb_t half, const arb_t rho,
                          const arb_t rinv, int mode, const arb_t c, const phis_ctx_t ctx, slong prec)
{
    arb_t A, Bm, t, s, co, r;
    acb_t x, tau;
    arb_init(A); arb_init(Bm); arb_init(t); arb_init(s); arb_init(co); arb_init(r);
    acb_init(x); acb_init(tau);
    arb_add(A, rho, rinv, prec);
    arb_mul_2exp_si(A, A, -1);                 /* (rho + 1/rho)/2: semi-axis along the segment, and >= |d tau/dt| */
    arb_sub(Bm, rho, rinv, prec);
    arb_mul_2exp_si(Bm, Bm, -1);
    for (int q = 0; q < NQ; q++) mag_zero(Mq + q);
    mag_zero(X);
    int ok = 1;
    mag_t rad, hm;
    mag_init(rad); mag_init(hm);
    acb_get_mag(hm, half);
    if (mode == 0)
    {
        arb_get_mag(rad, A);
        mag_mul(rad, rad, hm);
        acb_set(x, mid);
        acb_add_error_mag(x, rad);
        ok = ball_bounds(Mq, X, x, c, ctx, prec);
    }
    else
    {
        /* the arc between consecutive t has length <= A |half| 2 pi / NB; disks of radius A |half| pi / NB around
           the points at the middle parameters cover it */
        arb_const_pi(r, prec);
        arb_mul(r, r, A, prec);
        arb_div_ui(r, r, NB, prec);
        arb_get_mag(rad, r);
        mag_mul(rad, rad, hm);
        for (int k = 0; k < NB && ok; k++)
        {
            arb_const_pi(t, prec);
            arb_mul_ui(t, t, 2 * k + 1, prec);
            arb_div_ui(t, t, NB, prec);
            arb_sin_cos(s, co, t, prec);
            arb_mul(acb_realref(tau), A, co, prec);
            arb_mul(acb_imagref(tau), Bm, s, prec);
            acb_mul(x, tau, half, prec);
            acb_add(x, x, mid, prec);
            acb_add_error_mag(x, rad);
            ok = ball_bounds(Mq, X, x, c, ctx, prec);
        }
    }
    mag_clear(rad); mag_clear(hm);
    arb_clear(A); arb_clear(Bm); arb_clear(t); arb_clear(s); arb_clear(co); arb_clear(r);
    acb_clear(x); acb_clear(tau);
    return ok;
}

/* fj[j] = X^j / j! and SX = max_{j < K} fj[j] */
static void powfac(mag_ptr fj, mag_t SX, const mag_t X, slong K)
{
    mag_one(fj + 0);
    mag_one(SX);
    for (slong j = 1; j < K; j++)
    {
        mag_mul(fj + j, fj + j - 1, X);
        mag_div_ui(fj + j, fj + j, j);
        mag_max(SX, SX, fj + j);
    }
}

/* error factor of the n-point Gauss-Legendre rule on [-1, 1] for integrands analytic and bounded by 1 in the open
   Bernstein ellipse E_rho: (64/15) rho^{2-2n} / (rho^2 - 1) (Trefethen's bound, whose I_n uses n + 1 nodes: the rule
   is exact up to degree 2n - 1, the Chebyshev coefficients satisfy |a_k| <= 2 rho^{-k}, odd k contribute nothing and
   |I(T_k) - I_n(T_k)| <= 2 + 2/(k^2 - 1) <= 32/15 for even k >= 4), times |half|; n >= 2 */
static void gl_factor(mag_t res, const arb_t rho, const arb_t rinv, slong n, const mag_t hm, slong prec)
{
    arb_t t, d;
    arb_init(t); arb_init(d);
    arb_pow_ui(t, rinv, 2 * n - 2, prec);
    arb_mul(d, rho, rho, prec);
    arb_sub_ui(d, d, 1, prec);
    arb_div(t, t, d, prec);
    arb_mul_ui(t, t, 64, prec);
    arb_div_ui(t, t, 15, prec);
    arb_get_mag(res, t);
    mag_mul(res, res, hm);
    arb_clear(t); arb_clear(d);
}

/* acc[q K + j] += int_{xa}^{xb} (ix)^j / j! v_q(x) dx, err[q K + j] += a bound for the error. The integrand is
   analytic off the cut (-oo, 0]; the ellipses used are checked to avoid it. */
static int segment(acb_ptr acc, mag_ptr err, const acb_t xa, const acb_t xb, phis_ctx_t ctx, const arb_t c,
                   const mag_t tol, int depth, slong prec)
{
    slong K = ctx->K;
    int ok = 1;
    acb_t mid, half;
    acb_init(mid); acb_init(half);
    acb_add(mid, xa, xb, prec);
    acb_mul_2exp_si(mid, mid, -1);
    acb_sub(half, xb, xa, prec);
    acb_mul_2exp_si(half, half, -1);
    mag_ptr Mq = _mag_vec_init(NQ), fj = _mag_vec_init(K), bestM = _mag_vec_init(NQ);
    mag_t X, SX, hm, b, f, best_f, bestX;
    mag_init(X); mag_init(SX); mag_init(hm); mag_init(b); mag_init(f); mag_init(best_f); mag_init(bestX);
    acb_get_mag(hm, half);
    arb_t rho, rinv;
    arb_init(rho); arb_init(rinv);
    int best_n = -1, best_r = -1;

    /* negligible segment: |integral| <= 2 |half| sup over the disk around mid of radius |half| */
    {
        acb_t x;
        acb_init(x);
        acb_set(x, mid);
        acb_add_error_mag(x, hm);
        for (int q = 0; q < NQ; q++) mag_zero(Mq + q);
        mag_zero(X);
        int okb = ball_bounds(Mq, X, x, c, ctx, prec);
        acb_clear(x);
        if (okb)
        {
            powfac(fj, SX, X, K);
            mag_zero(b);
            for (int q = 0; q < NQ; q++) mag_max(b, b, Mq + q);
            mag_mul(b, b, SX);
            mag_mul(b, b, hm);
            mag_mul_2exp_si(b, b, 1);
            if (mag_cmp(b, tol) <= 0)
            {
                for (int q = 0; q < NQ; q++)
                    for (slong j = 0; j < K; j++)
                    {
                        mag_mul(f, Mq + q, fj + j);
                        mag_mul(f, f, hm);
                        mag_mul_2exp_si(f, f, 1);
                        mag_add(err + q * K + j, err + q * K + j, f);
                    }
                goto done;
            }
        }
    }

    /* Gauss-Legendre: the smallest n over the ellipses tried */
    for (int ri = 0; ri < 3 && best_n != 0; ri++)
    {
        arb_set_d(rinv, RHO_INV[ri]);
        arb_inv(rho, rinv, prec);
        for (int mode = 0; mode < 2; mode++)
        {
            if (!ellipse_bounds(Mq, X, mid, half, rho, rinv, mode, c, ctx, prec)) continue;
            powfac(fj, SX, X, K);
            mag_zero(b);
            for (int q = 0; q < NQ; q++) mag_max(b, b, Mq + q);
            mag_mul(b, b, SX);
            int found = -1;
            for (int ni = 0; ni < PHIS_NGL; ni++)
            {
                gl_factor(f, rho, rinv, GL_N[ni], hm, prec);
                mag_mul(f, f, b);
                if (mag_cmp(f, tol) <= 0) { found = ni; break; }
            }
            if (found >= 0)
            {
                if (best_n < 0 || found < best_n)
                {
                    best_n = found; best_r = ri;
                    for (int q = 0; q < NQ; q++) mag_set(bestM + q, Mq + q);
                    mag_set(bestX, X);
                }
                break;
            }
        }
    }

    if (best_n < 0)
    {
        if (depth >= 40) { ok = 0; }
        else
        {
            mag_t t2;
            mag_init(t2);
            mag_mul_2exp_si(t2, tol, -1);
            ok = segment(acc, err, xa, mid, ctx, c, t2, depth + 1, prec)
                 && segment(acc, err, mid, xb, ctx, c, t2, depth + 1, prec);
            mag_clear(t2);
        }
    }
    else
    {
        slong n = GL_N[best_n];
        arb_set_d(rinv, RHO_INV[best_r]);
        arb_inv(rho, rinv, prec);
        gl_factor(best_f, rho, rinv, n, hm, prec);
        powfac(fj, SX, bestX, K);
        for (int q = 0; q < NQ; q++)
            for (slong j = 0; j < K; j++)
            {
                mag_mul(f, best_f, bestM + q);
                mag_mul(f, f, fj + j);
                mag_add(err + q * K + j, err + q * K + j, f);
            }
        acb_ptr v = _acb_vec_init(NQ);
        acb_t x, tpow, ix, hw;
        acb_init(x); acb_init(tpow); acb_init(ix); acb_init(hw);
        for (slong k = 0; k < n; k++)
        {
            acb_mul_arb(x, half, ctx->glx[best_n] + k, prec);
            acb_add(x, x, mid, prec);
            integrands(v, x, c, ctx, prec);
            acb_mul_arb(hw, half, ctx->glw[best_n] + k, prec);
            for (int q = 0; q < NQ; q++) acb_mul(v + q, v + q, hw, prec);
            acb_mul_onei(ix, x);
            acb_one(tpow);
            for (slong j = 0; j < K; j++)
            {
                for (int q = 0; q < NQ; q++) acb_addmul(acc + q * K + j, tpow, v + q, prec);
                acb_mul(tpow, tpow, ix, prec);
                acb_div_ui(tpow, tpow, j + 1, prec);
            }
        }
        ctx->nseg++;
        ctx->nnodes += n;
        _acb_vec_clear(v, NQ);
        acb_clear(x); acb_clear(tpow); acb_clear(ix); acb_clear(hw);
    }

done:
    _mag_vec_clear(Mq, NQ); _mag_vec_clear(fj, K); _mag_vec_clear(bestM, NQ);
    mag_clear(X); mag_clear(SX); mag_clear(hm); mag_clear(b); mag_clear(f); mag_clear(best_f); mag_clear(bestX);
    arb_clear(rho); arb_clear(rinv);
    acb_clear(mid); acb_clear(half);
    return ok;
}

static void set_point(acb_t x, double re, const arb_t im_factor, double im_scale, slong prec)
{
    arb_set_d(acb_realref(x), re);
    arb_set_d(acb_imagref(x), im_scale);
    arb_mul(acb_imagref(x), acb_imagref(x), im_factor, prec);
}

/* out[m*K + j], m <= 4: d_p^m [phi^{(j)}(c)] / (j! m!) at p_m */
void phis_taylor(arb_ptr out, phis_ctx_t ctx, const arb_t c, slong K, slong prec)
{
    if (K != ctx->K) die("K");
    if (!arb_is_nonnegative(c)) die("c < 0");
    acb_ptr acc = _acb_vec_init(NQ * K);
    mag_ptr err = _mag_vec_init(NQ * K);
    mag_t tol, e;
    mag_init(tol); mag_init(e);
    mag_set_ui_2exp_si(tol, 1, -LOG2_TOL);
    double pmd = arf_get_d(arb_midref(ctx->pm), ARF_RND_NEAR);
    int real_axis = arf_cmp_d(arb_midref(c), CSTAR) <= 0 && arb_is_exact(c);

    /* bent path: 0 -> i t -> 1 + i t -> oo (1 + i t), t = tan(pi/(3 p_m)) rounded down to a multiple of 2^-24, so
       that cos(p_m arg x) >= 1/2 on the ray; real axis: t = 0 */
    arb_t t, tt;
    arb_init(t); arb_init(tt);
    if (real_axis) arb_zero(t);
    else
    {
        arb_const_pi(tt, prec);
        arb_div(tt, tt, ctx->pm, prec);
        arb_div_ui(tt, tt, 3, prec);
        double td = floor(tan(arf_get_d(arb_midref(tt), ARF_RND_DOWN)) * 16777216.0 * (1 - 1e-9)) / 16777216.0;
        arb_tan(tt, tt, prec);
        arb_set_d(t, td);
        if (!(td > 0) || !arb_lt(t, tt)) die("t");
    }

    /* [0, 2^-72] (on the real or the imaginary axis): |(ix)^j/j!| <= 1, |e^{icx}| <= 1, |e^{-w}| < 2, and
       |L^q B_q(w)/q!| <= 15 |w| (|log|x|| + pi/2)^4 < 1 for q >= 1 */
    mag_set_ui_2exp_si(e, 1, -LOG2_YMIN + 1);
    for (slong i = 0; i < NQ * K; i++) mag_add(err + i, err + i, e);

    int ok = 1;
    acb_t xa, xb;
    acb_init(xa); acb_init(xb);
    arb_t a, b2, one;
    arb_init(a); arb_init(b2); arb_init(one);
    arb_one(one);
    /* first piece, dyadic segments [a, 2a] up to 1/2 (real axis) or t (imaginary axis) */
    arb_one(a);
    arb_mul_2exp_si(a, a, -LOG2_YMIN);
    {
        arb_t top;
        arb_init(top);
        if (real_axis) arb_set_d(top, 0.5); else arb_set(top, t);
        while (ok && arb_lt(a, top))
        {
            arb_mul_2exp_si(b2, a, 1);
            if (arb_gt(b2, top)) arb_set(b2, top);
            acb_zero(xa); acb_zero(xb);
            if (real_axis) { arb_set(acb_realref(xa), a); arb_set(acb_realref(xb), b2); }
            else { arb_set(acb_imagref(xa), a); arb_set(acb_imagref(xb), b2); }
            ok = segment(acc, err, xa, xb, ctx, c, tol, 0, prec);
            arb_set(a, b2);
        }
        arb_clear(top);
    }
    /* bent path: second segment, i t -> 1 + i t, in 8 pieces */
    if (!real_axis)
        for (int k = 0; k < 8 && ok; k++)
        {
            set_point(xa, k / 8.0, t, 1.0, prec);
            set_point(xb, (k + 1) / 8.0, t, 1.0, prec);
            ok = segment(acc, err, xa, xb, ctx, c, tol, 0, prec);
        }
    /* the ray x = r (1 + i t), r >= r0 (r0 = 1/2 on the real axis, 1 on the bent path), and its tail. On it
       S = |x| = r |1 + it|, |e^{icx}| <= 1, |e^{-w}| <= e^{-S^p/2} (p = p_m), |L| <= log S + pi/(3p) <= S for
       S >= 1, |B_q(w)| <= 15 |w|^4 for |w| >= 1, |(ix)^j/j!| <= S^{K-1}: |integrand| <= 15 S^a e^{-S^p/2},
       a = K + 3 + 4p. If a < (p/4) S0^p then S^a e^{-S^p/4} decreases for S >= S0 and the tail is at most
       60 S0^{a+1-p} e^{-S0^p/2} / p. */
    double a_exp = K + 3 + 4 * pmd;
    double Rm = 1.0;
    for (;;)
    {
        double lt = log(60 / pmd) + (a_exp + 1 - pmd) * log(Rm) - pow(Rm, pmd) / 2;
        if (a_exp < pmd / 4 * pow(Rm, pmd) && lt < -(LOG2_TOL + 2) * log(2.0)) break;
        Rm += 1.0 / 16;
        if (Rm > 1000) die("Rmax");
    }
    {
        arb_t S, u, v, ah;
        arb_init(S); arb_init(u); arb_init(v); arb_init(ah);
        arb_set_d(S, Rm);
        arb_mul_ui(ah, ctx->pm, 4, prec);
        arb_add_si(ah, ah, K + 3, prec);              /* a = K + 3 + 4 p_m */
        arb_pow(u, S, ctx->pm, prec);
        arb_mul(u, u, ctx->pm, prec);
        arb_mul_2exp_si(u, u, -2);
        if (!arb_lt(ah, u)) die("tail monotonicity");
        arb_add_ui(v, ah, 1, prec);
        arb_sub(v, v, ctx->pm, prec);
        arb_pow(u, S, v, prec);
        arb_pow(v, S, ctx->pm, prec);
        arb_mul_2exp_si(v, v, -1);
        arb_neg(v, v);
        arb_exp(v, v, prec);
        arb_mul(u, u, v, prec);
        arb_mul_ui(u, u, 60, prec);
        arb_div(u, u, ctx->pm, prec);
        arb_get_mag(e, u);
        mag_t lim;
        mag_init(lim);
        mag_set_ui_2exp_si(lim, 1, -LOG2_TOL);
        if (mag_cmp(e, lim) > 0) die("tail");
        mag_clear(lim);
        for (slong i = 0; i < NQ * K; i++) mag_add(err + i, err + i, e);
        arb_clear(S); arb_clear(u); arb_clear(v); arb_clear(ah);
    }
    double r0 = real_axis ? 0.5 : 1.0, step = real_axis ? 0.125 : 0.5;
    for (double r = r0; r < Rm && ok; r += step)
    {
        double r2 = r + step < Rm ? r + step : Rm;
        set_point(xa, r, t, r, prec);
        set_point(xb, r2, t, r2, prec);
        ok = segment(acc, err, xa, xb, ctx, c, tol, 0, prec);
    }
    if (!ok) die("segment did not converge");
    for (slong i = 0; i < NQ * K; i++) acb_add_error_mag(acc + i, err + i);

    arb_ptr Nm = _arb_vec_init(NQ);
    norm_series(Nm, ctx->pm, NQ, prec);
    acb_t s;
    acb_init(s);
    for (slong m = 0; m < NQ; m++)
        for (slong j = 0; j < K; j++)
        {
            acb_zero(s);
            for (slong i = 0; i <= m; i++) acb_addmul_arb(s, acc + (m - i) * K + j, Nm + i, prec);
            arb_set(out + m * K + j, acb_realref(s));
        }
    acb_clear(s);
    _arb_vec_clear(Nm, NQ);
    acb_clear(xa); acb_clear(xb);
    arb_clear(a); arb_clear(b2); arb_clear(one);
    arb_clear(t); arb_clear(tt);
    mag_clear(tol); mag_clear(e);
    _acb_vec_clear(acc, NQ * K);
    _mag_vec_clear(err, NQ * K);
}

/* I[r] >= int_0^oo |log u|^r u^{s-1} e^{-u} du, r <= n, at an exact s: Gamma^{(r)}(s) for even r, sqrt(I[r-1] I[r+1])
   for odd r (Cauchy-Schwarz) */
static void logmoments_exact(arb_ptr I, slong n, const arb_t s, slong prec);

/* the same for a ball s: each integral is a log-convex function of s (Hoelder), so its maximum over [s_lo, s_hi] is
   at an endpoint; I[r] is then an upper bound (an exact number), to be used only with nonnegative multipliers */
static void logmoments(arb_ptr I, slong n, const arb_t s, slong prec)
{
    if (arb_is_exact(s)) { logmoments_exact(I, n, s, prec); return; }
    arb_ptr J = _arb_vec_init(n + 1);
    arb_t e;
    arf_t u1, u2;
    arb_init(e);
    arf_init(u1); arf_init(u2);
    arb_get_lbound_arf(arb_midref(e), s, prec);
    mag_zero(arb_radref(e));
    logmoments_exact(I, n, e, prec);
    arb_get_ubound_arf(arb_midref(e), s, prec);
    logmoments_exact(J, n, e, prec);
    for (slong r = 0; r <= n; r++)
    {
        arb_get_ubound_arf(u1, I + r, prec);
        arb_get_ubound_arf(u2, J + r, prec);
        if (arf_cmp(u2, u1) > 0) arf_set(u1, u2);
        arb_set_arf(I + r, u1);
    }
    arb_clear(e);
    arf_clear(u1); arf_clear(u2);
    _arb_vec_clear(J, n + 1);
}

static void logmoments_exact(arb_ptr I, slong n, const arb_t s, slong prec)
{
    slong len = n + 2;
    arb_ptr h = _arb_vec_init(2), g = _arb_vec_init(len);
    arb_set(h + 0, s);
    arb_one(h + 1);
    _arb_poly_gamma_series(g, h, 2, len, prec);      /* g[r] = Gamma^{(r)}(s) / r! */
    arb_t f;
    arb_init(f);
    for (slong r = 0; r < len; r += 2)
    {
        arb_fac_ui(f, r, prec);
        arb_mul(g + r, g + r, f, prec);
    }
    for (slong r = 0; r <= n; r++)
    {
        if (r % 2 == 0) arb_set(I + r, g + r);
        else
        {
            arb_mul(f, g + r - 1, g + r + 1, prec);
            arb_sqrtpos(I + r, f, prec);
        }
    }
    arb_clear(f);
    _arb_vec_clear(h, 2); _arb_vec_clear(g, len);
}

/* res >= int_0^oo x^k e^{y x} |log x|^q |B_q(x^p)| e^{-x^p} dx / q! (p a point or a ball, all p in it). With
   e^{yx - W} <= e^C e^{-W/2} (W = x^p, C = y x* (1 - 1/p), x* = (2y/p)^{1/(p-1)}; beta = 1/2) or beta = 1 if y = 0,
   and u = beta W: int x^k |log x|^q W^j e^{-beta W} dx = beta^{-s} p^{-q-1} int |log u - log beta|^q u^{s-1} e^{-u} du,
   s = (k+1)/p + j, |log u - log beta|^q <= sum_r C(q,r) |log beta|^{q-r} |log u|^r. */
static void Lambda(arb_t res, slong k, slong q, double y, const arb_t p, slong prec)
{
    arb_t beta, lb, eC, s, t, u, inner, bin;
    arb_init(beta); arb_init(lb); arb_init(eC); arb_init(s); arb_init(t); arb_init(u); arb_init(inner);
    arb_init(bin);
    arb_ptr I = _arb_vec_init(q + 1);
    if (y == 0)
    {
        arb_one(beta); arb_zero(lb); arb_one(eC);
    }
    else
    {
        arb_set_d(beta, 0.5);
        arb_log(lb, beta, prec);
        arb_abs(lb, lb);
        arb_set_d(t, 2 * y);
        arb_div(t, t, p, prec);
        arb_sub_ui(u, p, 1, prec);
        arb_inv(u, u, prec);
        arb_pow(t, t, u, prec);                          /* x* */
        arb_inv(u, p, prec);
        arb_sub_ui(u, u, 1, prec);
        arb_neg(u, u);
        arb_mul(eC, t, u, prec);
        arb_set_d(t, y);
        arb_mul(eC, eC, t, prec);
        arb_exp(eC, eC, prec);
    }
    arb_zero(res);
    for (slong j = 0; j <= q; j++)
    {
        if (BABS[q][j] == 0) continue;
        arb_set_si(s, k + 1);
        arb_div(s, s, p, prec);
        arb_add_si(s, s, j, prec);
        logmoments(I, q, s, prec);
        arb_zero(inner);
        for (slong r = 0; r <= q; r++)
        {
            arb_bin_uiui(bin, q, r, prec);
            arb_pow_ui(t, lb, q - r, prec);
            arb_mul(t, t, bin, prec);
            arb_mul(t, t, I + r, prec);
            arb_add(inner, inner, t, prec);
        }
        arb_neg(t, s);
        arb_pow(t, beta, t, prec);                       /* beta^{-s} */
        arb_mul(inner, inner, t, prec);
        arb_mul_si(inner, inner, BABS[q][j], prec);
        arb_add(res, res, inner, prec);
    }
    arb_set_si(t, -q - 1);
    arb_pow(t, p, t, prec);
    arb_mul(res, res, t, prec);
    arb_mul(res, res, eC, prec);
    arb_fac_ui(t, q, prec);
    arb_div(res, res, t, prec);
    _arb_vec_clear(I, q + 1);
    arb_clear(beta); arb_clear(lb); arb_clear(eC); arb_clear(s); arb_clear(t); arb_clear(u); arb_clear(inner);
    arb_clear(bin);
}

/* |eps^m-coefficient of phi^{(k)}(z; p)| <= sum_{i <= m} |N_i(p)| int x^k cosh(y x) |d_p^{m-i} e^{-x^p}| dx/(m-i)!,
   |Im z| <= y (|cos^{(k)}(zx)| <= x^k cosh(y x) <= x^k e^{y x}), at one exponent p (a point or a narrow ball) */
static void bound1(mag_t res, slong k, slong m, double y, const arb_t p, slong prec)
{
    arb_ptr N = _arb_vec_init(m + 1);
    norm_series(N, p, m + 1, prec);
    arb_t b, t, l;
    arb_init(b); arb_init(t); arb_init(l);
    arb_zero(b);
    for (slong i = 0; i <= m; i++)
    {
        Lambda(l, k, m - i, y, p, prec);
        arb_abs(t, N + i);
        arb_mul(t, t, l, prec);
        arb_add(b, b, t, prec);
    }
    arb_get_mag(res, b);
    if (!mag_is_finite(res)) die("bound");
    arb_clear(b); arb_clear(t); arb_clear(l);
    _arb_vec_clear(N, m + 1);
}

/* over P: the maximum over 32 pieces of P (one ball for all of P overestimates the Gamma series badly) */
void phis_bound(mag_t res, slong k, slong m, double y, int overP, const phis_ctx_t ctx, slong prec)
{
    if (m > 5) die("m");
    if (!overP) { bound1(res, k, m, y, ctx->pm, prec); return; }
    const slong NS = 32;
    arb_t p, lo, w;
    mag_t r;
    arb_init(p); arb_init(lo); arb_init(w);
    mag_init(r);
    arb_set_fmpq(lo, ctx->plo, prec);
    arb_mul_2exp_si(w, ctx->h, 1);
    arb_div_ui(w, w, NS, prec);                  /* width of a piece */
    mag_zero(res);
    for (slong i = 0; i < NS; i++)
    {
        arb_mul_ui(p, w, 2 * i + 1, prec);
        arb_mul_2exp_si(p, p, -1);
        arb_add(p, p, lo, prec);                 /* centre of piece i */
        mag_t hw; mag_init(hw);
        arb_get_mag(hw, w);
        mag_mul_2exp_si(hw, hw, -1);
        arb_add_error_mag(p, hw);                /* the piece [lo + i w, lo + (i+1) w] */
        mag_clear(hw);
        bound1(r, k, m, y, p, prec);
        mag_max(res, res, r);
    }
    arb_clear(p); arb_clear(lo); arb_clear(w);
    mag_clear(r);
}

/* remainder of the k-th derivative of a Kt-term Taylor polynomial at |w| <= rw, coefficients |t_j| <= B / Rp^j:
   sum_{j >= Kt} j^k rw^{j-k} B / Rp^j <= B Kt^k q^Kt / (rw^k (1 - q e^{k/Kt})), q = rw / Rp, as (1 + i/Kt)^k <=
   e^{ik/Kt}; returns 0 if 1 - q e^{k/Kt} is not positive */
static int rem_bound(mag_t res, const mag_t B, slong Kt, slong k, double rw, double Rp, slong prec)
{
    arb_t q, e, d, v, r;
    arb_init(q); arb_init(e); arb_init(d); arb_init(v); arb_init(r);
    arb_set_d(r, rw);
    arb_set_d(q, Rp);
    arb_div(q, r, q, prec);
    arb_set_si(e, k);
    arb_div_si(e, e, Kt, prec);
    arb_exp(e, e, prec);
    arb_mul(d, q, e, prec);
    arb_sub_ui(d, d, 1, prec);
    arb_neg(d, d);
    int ok = arb_is_positive(d);
    if (ok)
    {
        arb_pow_ui(v, q, Kt, prec);
        arb_set_si(e, Kt);
        arb_pow_ui(e, e, k, prec);
        arb_mul(v, v, e, prec);
        arb_pow_ui(e, r, k, prec);
        arb_div(v, v, e, prec);
        arb_div(v, v, d, prec);
        arb_get_mag(res, v);
        mag_mul(res, res, B);
    }
    arb_clear(q); arb_clear(e); arb_clear(d); arb_clear(v); arb_clear(r);
    return ok;
}


/* the envelopes of phis.h: W[k] by upper Riemann sums on [0, 8] (cells of width 1/64, P in 16 pieces, enclosures in
   ball arithmetic), plus the part t >= 8: there |x| <= t + eta <= 1.25 t, xi arg x <= xi eta / 8 <= pi/16, so
   |e^{-x^xi}| <= e^{-0.98 t^xi}, and (1.25 t)^k <= e^{0.46 t^xi} (true at t = 8 for xi >= 5/2, k <= 4, and the right
   side grows faster), so the part is at most int_8^oo e^{-0.46 t^xi} dt <= e^{-0.46 8^xi} / (0.46 8^{xi-1}) < 1e-30. */
static void env_init(phis_ctx_t ctx, slong prec)
{
    {
        fmpq_t a; fmpq_init(a); fmpq_set_si(a, 5, 2);
        if (fmpq_cmp(ctx->plo, a) < 0) die("envelopes need p_lo >= 5/2");
        fmpq_clear(a);
    }
    arb_t t, u, phi, xi, lo, wdt, e;
    acb_t x, w;
    arb_init(t); arb_init(u); arb_init(phi); arb_init(xi); arb_init(lo); arb_init(wdt); arb_init(e);
    acb_init(x); acb_init(w);
    arb_init(ctx->eta);
    arb_set_fmpq(phi, ctx->phi, prec);
    /* eta = sin(pi / (2 p_hi)), rounded down to a multiple of 2^-20 */
    arb_const_pi(t, prec);
    arb_div(t, t, phi, prec);
    arb_mul_2exp_si(t, t, -1);
    arb_sin(t, t, prec);
    arb_mul_2exp_si(t, t, 20);
    {
        arf_t f; arf_init(f);
        arb_get_lbound_arf(f, t, prec);
        arf_floor(f, f);
        arb_set_arf(ctx->eta, f);
        arf_clear(f);
    }
    arb_mul_2exp_si(ctx->eta, ctx->eta, -20);
    if (!arb_is_positive(ctx->eta)) die("eta");
    const slong NP = 16, NC = 512;
    arb_set_fmpq(lo, ctx->plo, prec);
    arb_mul_2exp_si(wdt, ctx->h, 1);
    arb_div_ui(wdt, wdt, NP, prec);
    mag_t sum[5], piece, hw, ax, val;
    for (int k = 0; k < 5; k++) { mag_init(ctx->W[k]); mag_zero(ctx->W[k]); mag_init(sum[k]); }
    mag_init(piece); mag_init(hw); mag_init(ax); mag_init(val);
    for (slong i = 0; i < NP; i++)
    {
        arb_mul_ui(xi, wdt, 2 * i + 1, prec);
        arb_mul_2exp_si(xi, xi, -1);
        arb_add(xi, xi, lo, prec);
        arb_get_mag(hw, wdt);
        mag_mul_2exp_si(hw, hw, -1);
        arb_add_error_mag(xi, hw);
        for (int k = 0; k < 5; k++) mag_zero(sum[k]);
        for (slong j = 0; j < NC; j++)
        {
            /* cell [j/64, (j+1)/64] */
            arf_set_si_2exp_si(arb_midref(acb_realref(x)), 2 * j + 1, -7);
            mag_set_ui_2exp_si(arb_radref(acb_realref(x)), 1, -7);
            arb_set(acb_imagref(x), ctx->eta);
            acb_pow_arb(w, x, xi, prec);
            arb_neg(e, acb_realref(w));
            arb_exp(e, e, prec);
            arb_get_mag(val, e);
            acb_get_mag(ax, x);
            for (int k = 0; k < 5; k++)
            {
                mag_mul_2exp_si(piece, val, -6);       /* times the width 1/64 */
                mag_add(sum[k], sum[k], piece);
                mag_mul(val, val, ax);
            }
        }
        for (int k = 0; k < 5; k++) mag_max(ctx->W[k], ctx->W[k], sum[k]);
    }
    for (int k = 0; k < 5; k++)
    {
        mag_set_d(piece, 1e-30);
        mag_add(ctx->W[k], ctx->W[k], piece);
        if (!mag_is_finite(ctx->W[k])) die("W");
    }
    /* Aenv[k] = 1.13 e Gamma(k + p_hi + 1) and mom[k] = max over pieces of Gamma((k+1)/xi) / Gamma(1/xi) */
    for (int k = 0; k < 5; k++)
    {
        mag_init(ctx->Aenv[k]); mag_init(ctx->mom[k]);
        arb_add_ui(t, phi, k + 1, prec);
        arb_gamma(t, t, prec);
        arb_const_e(u, prec);
        arb_mul(t, t, u, prec);
        arb_set_d(u, 1.13);
        arb_mul(t, t, u, prec);
        arb_get_mag(ctx->Aenv[k], t);
        mag_zero(ctx->mom[k]);
        for (slong i = 0; i < 4 * NP; i++)
        {
            arb_set_fmpq(lo, ctx->plo, prec);
            arb_mul_2exp_si(wdt, ctx->h, 1);
            arb_div_ui(wdt, wdt, 4 * NP, prec);
            arb_mul_ui(xi, wdt, 2 * i + 1, prec);
            arb_mul_2exp_si(xi, xi, -1);
            arb_add(xi, xi, lo, prec);
            arb_get_mag(hw, wdt);
            mag_mul_2exp_si(hw, hw, -1);
            arb_add_error_mag(xi, hw);
            arb_inv(u, xi, prec);
            arb_gamma(e, u, prec);
            arb_mul_ui(u, u, k + 1, prec);
            arb_gamma(u, u, prec);
            arb_div(u, u, e, prec);
            arb_get_mag(val, u);
            mag_max(ctx->mom[k], ctx->mom[k], val);
        }
        if (k == 0) mag_one(ctx->mom[0]);
    }
    for (int k = 0; k < 5; k++) mag_clear(sum[k]);
    mag_clear(piece); mag_clear(hw); mag_clear(ax); mag_clear(val);
    arb_clear(t); arb_clear(u); arb_clear(phi); arb_clear(xi); arb_clear(lo); arb_clear(wdt); arb_clear(e);
    acb_clear(x); acb_clear(w);
}

void phis_envelope(mag_t res, slong k, const arb_t v, const phis_ctx_t ctx, slong prec)
{
    if (k < 0 || k > 4) die("envelope k");
    arf_t a;
    arf_init(a);
    arb_get_abs_lbound_arf(a, v, prec);
    if (arf_cmp_si(a, 1) < 0) { mag_set(res, ctx->mom[k]); arf_clear(a); return; }
    arb_t x, t, u;
    arb_init(x); arb_init(t); arb_init(u);
    arb_set_arf(x, a);
    arb_set_fmpq(t, ctx->plo, prec);
    arb_add_ui(t, t, k + 1, prec);
    arb_neg(t, t);
    arb_pow(t, x, t, prec);                      /* v^{-(k + p_lo + 1)} */
    arb_mul_arf(u, ctx->eta, a, prec);
    arb_neg(u, u);
    arb_exp(u, u, prec);
    mag_t m1, m2;
    mag_init(m1); mag_init(m2);
    arb_get_mag(m1, t);
    mag_mul(m1, m1, ctx->Aenv[k]);
    arb_get_mag(m2, u);
    mag_mul(m2, m2, ctx->W[k]);
    mag_mul_ui(m2, m2, 113);
    mag_div_ui(m2, m2, 100);
    mag_add(m1, m1, m2);
    mag_min(res, m1, ctx->mom[k]);
    mag_clear(m1); mag_clear(m2);
    arb_clear(x); arb_clear(t); arb_clear(u);
    arf_clear(a);
}

void phis_init(phis_ctx_t ctx, const fmpq_t plo, const fmpq_t phi, double U, double H, double R, double Rp,
               slong K, slong wp)
{
    slong prec = wp + 32;
    fmpq_init(ctx->plo); fmpq_init(ctx->phi);
    fmpq_set(ctx->plo, plo); fmpq_set(ctx->phi, phi);
    arb_init(ctx->pm); arb_init(ctx->h); arb_init(ctx->P);
    if (fmpq_cmp_si(plo, 2) <= 0 || fmpq_cmp(plo, phi) > 0) die("need 2 < plo <= phi");
    {
        fmpq_t a; fmpq_init(a);
        fmpq_add(a, plo, phi);
        fmpq_div_2exp(a, a, 1);
        arb_set_fmpq(ctx->pm, a, prec);
        fmpq_sub(a, phi, plo);
        fmpq_div_2exp(a, a, 1);
        arb_set_fmpq(ctx->h, a, prec);
        fmpq_clear(a);
    }
    {
        arb_t t; arb_init(t);
        arb_set_fmpq(ctx->P, plo, prec);
        arb_set_fmpq(t, phi, prec);
        arb_union(ctx->P, ctx->P, t, prec);
        arb_clear(t);
    }
    ctx->K = K; ctx->H = H; ctx->R = R; ctx->Rp = Rp; ctx->wp = wp;
    ctx->nseg = ctx->nnodes = 0;
    if (!(R < Rp) || !(H / 2 <= R)) die("radii");
    ctx->M = (slong) floor(U / H + 1e-9) + 1;
    ctx->U = (ctx->M - 1) * H;
    for (int i = 0; i < PHIS_NGL; i++)
    {
        ctx->glx[i] = _arb_vec_init(GL_N[i]);
        ctx->glw[i] = _arb_vec_init(GL_N[i]);
        for (slong k = 0; k < GL_N[i]; k++)
            arb_hypgeom_legendre_p_ui_root(ctx->glx[i] + k, ctx->glw[i] + k, GL_N[i], k, prec);
    }
    for (int m = 0; m < PHIS_NE; m++)
    {
        mag_init(ctx->B[m]);
        phis_bound(ctx->B[m], 0, m, Rp, 0, ctx, prec);
    }
    for (int k = 0; k < 4; k++)
    {
        mag_init(ctx->C5[k]);
        phis_bound(ctx->C5[k], k, 5, 0, 1, ctx, prec);
    }
    /* remainders: full length on |w| <= R; on |w| <= H/2 the shortest length with remainder <= 2^-(wp+8) */
    {
        mag_t lim, Bmax, t;
        mag_init(lim); mag_init(Bmax); mag_init(t);
        mag_set_ui_2exp_si(lim, 1, -(wp + 8));
        mag_zero(Bmax);
        for (int m = 0; m < PHIS_NE; m++) mag_max(Bmax, Bmax, ctx->B[m]);
        for (int k = 0; k < 4; k++)
        {
            for (int m = 0; m < PHIS_NE; m++)
            {
                mag_init(ctx->rem[m][k]);
                mag_init(ctx->remr[m][k]);
                if (!rem_bound(ctx->rem[m][k], ctx->B[m], K, k, R, Rp, prec)) die("rem");
            }
            slong Kt;
            for (Kt = k + 4; Kt < K; Kt++)
                if (rem_bound(t, Bmax, Kt, k, H / 2, Rp, prec) && mag_cmp(t, lim) <= 0) break;
            ctx->Kr[k] = Kt;
            for (int m = 0; m < PHIS_NE; m++)
                if (!rem_bound(ctx->remr[m][k], ctx->B[m], Kt, k, H / 2, Rp, prec)) die("remr");
        }
        mag_clear(lim); mag_clear(Bmax); mag_clear(t);
    }
    for (int m = 0; m < PHIS_NE; m++) ctx->t[m] = _arb_vec_init(ctx->M * K);
    arb_ptr tmp = _arb_vec_init(PHIS_NE * K);
    arb_t c; arb_init(c);
    for (slong i = 0; i < ctx->M; i++)
    {
        arb_set_d(c, i * H);
        phis_taylor(tmp, ctx, c, K, prec);
        for (int m = 0; m < PHIS_NE; m++)
            for (slong j = 0; j < K; j++)
                arb_set_round(ctx->t[m] + i * K + j, tmp + m * K + j, wp);
    }
    arb_clear(c);
    _arb_vec_clear(tmp, PHIS_NE * K);
    env_init(ctx, prec);
}

void phis_clear(phis_ctx_t ctx)
{
    for (int m = 0; m < PHIS_NE; m++)
    {
        _arb_vec_clear(ctx->t[m], ctx->M * ctx->K);
        mag_clear(ctx->B[m]);
        for (int k = 0; k < 4; k++) { mag_clear(ctx->rem[m][k]); mag_clear(ctx->remr[m][k]); }
    }
    for (int k = 0; k < 4; k++) mag_clear(ctx->C5[k]);
    for (int k = 0; k < 5; k++) { mag_clear(ctx->W[k]); mag_clear(ctx->Aenv[k]); mag_clear(ctx->mom[k]); }
    arb_clear(ctx->eta);
    for (int i = 0; i < PHIS_NGL; i++) { _arb_vec_clear(ctx->glx[i], GL_N[i]); _arb_vec_clear(ctx->glw[i], GL_N[i]); }
    fmpq_clear(ctx->plo); fmpq_clear(ctx->phi);
    arb_clear(ctx->pm); arb_clear(ctx->h); arb_clear(ctx->P);
}

int phis_eval(acb_ptr out, const acb_t z, slong k, const phis_ctx_t ctx, slong prec)
{
    if (k < 0 || k > 3) die("k");
    acb_t w;
    acb_init(w);
    acb_set(w, z);
    int flip = 0;
    if (arf_sgn(arb_midref(acb_realref(w))) < 0) { acb_neg(w, w); flip = (k & 1); }
    double x = arf_get_d(arb_midref(acb_realref(w)), ARF_RND_NEAR);
    slong i = (slong) floor(x / ctx->H + 0.5);
    if (i < 0) i = 0;
    if (i >= ctx->M) { for (int m = 0; m < PHIS_NE; m++) acb_indeterminate(out + m); acb_clear(w); return 0; }
    {
        arb_t ci; arb_init(ci);
        arb_set_d(ci, i * ctx->H);
        arb_sub(acb_realref(w), acb_realref(w), ci, prec);
        arb_clear(ci);
    }
    int real_path;
    {
        mag_t m, r;
        mag_init(m); mag_init(r);
        acb_get_mag(m, w);
        mag_set_d_lower(r, ctx->H / 2);
        real_path = mag_cmp(m, r) <= 0;
        mag_set_d_lower(r, ctx->R);
        int bad = mag_cmp(m, r) > 0;
        mag_clear(m); mag_clear(r);
        if (bad) { for (int mm = 0; mm < PHIS_NE; mm++) acb_indeterminate(out + mm); acb_clear(w); return 0; }
    }
    slong Kt = real_path ? ctx->Kr[k] : ctx->K;
    arb_t c;
    arb_init(c);
    for (int m = 0; m < PHIS_NE; m++)
    {
        arb_srcptr cf = ctx->t[m] + i * ctx->K;
        acb_zero(out + m);
        for (slong j = Kt - 1; j >= k; j--)
        {
            acb_mul(out + m, out + m, w, prec);
            arb_set(c, cf + j);
            for (slong l = 0; l < k; l++) arb_mul_si(c, c, j - l, prec);
            arb_add(acb_realref(out + m), acb_realref(out + m), c, prec);
        }
        acb_add_error_mag(out + m, real_path ? ctx->remr[m][k] : ctx->rem[m][k]);
        if (flip) acb_neg(out + m, out + m);
    }
    arb_clear(c);
    acb_clear(w);
    return 1;
}

/* real z with radius <= H/4: the same as phis_eval, in real arithmetic */
static int eval_real_narrow(arb_ptr out, const arb_t z, slong k, const phis_ctx_t ctx, slong prec)
{
    arb_t w, c, t;
    arb_init(w); arb_init(c); arb_init(t);
    arb_set(w, z);
    int flip = 0, ok = 1;
    if (arf_sgn(arb_midref(w)) < 0) { arb_neg(w, w); flip = (k & 1); }
    double x = arf_get_d(arb_midref(w), ARF_RND_NEAR);
    slong i = (slong) floor(x / ctx->H + 0.5);
    if (i < 0) i = 0;
    if (i >= ctx->M) ok = 0;
    int real_path = 0;
    if (ok)
    {
        arb_set_d(c, i * ctx->H);
        arb_sub(w, w, c, prec);
        mag_t m, r;
        mag_init(m); mag_init(r);
        arb_get_mag(m, w);
        mag_set_d_lower(r, ctx->H / 2);
        real_path = mag_cmp(m, r) <= 0;
        mag_set_d_lower(r, ctx->R);
        if (mag_cmp(m, r) > 0) ok = 0;
        mag_clear(m); mag_clear(r);
    }
    if (ok)
    {
        slong Kt = real_path ? ctx->Kr[k] : ctx->K;
        for (int m = 0; m < PHIS_NE; m++)
        {
            arb_srcptr cf = ctx->t[m] + i * ctx->K;
            arb_zero(out + m);
            for (slong j = Kt - 1; j >= k; j--)
            {
                arb_mul(out + m, out + m, w, prec);
                if (k == 0) arb_add(out + m, out + m, cf + j, prec);
                else
                {
                    slong f = j;
                    for (slong l = 1; l < k; l++) f *= j - l;
                    arb_mul_si(t, cf + j, f, prec);
                    arb_add(out + m, out + m, t, prec);
                }
            }
            arb_add_error_mag(out + m, real_path ? ctx->remr[m][k] : ctx->rem[m][k]);
            if (flip) arb_neg(out + m, out + m);
        }
    }
    else for (int m = 0; m < PHIS_NE; m++) arb_indeterminate(out + m);
    arb_clear(w); arb_clear(c); arb_clear(t);
    return ok;
}

int phis_eval_real(arb_ptr out, const arb_t z, slong k, const phis_ctx_t ctx, slong prec)
{
    acb_t zz;
    acb_ptr t = _acb_vec_init(PHIS_NE);
    acb_init(zz);
    int ok;
    mag_t r;
    mag_init(r);
    mag_set_d_lower(r, ctx->H / 4);
    if (k < 0 || k > 3) die("k");
    if (mag_cmp(arb_radref(z), r) <= 0)
        ok = eval_real_narrow(out, z, k, ctx, prec);
    else
    {
        /* pieces of width H/4 covering [lo, hi], which contains z */
        arf_t lo, hi;
        arf_init(lo); arf_init(hi);
        arb_get_lbound_arf(lo, z, prec);
        arb_get_ubound_arf(hi, z, prec);
        double a = arf_get_d(lo, ARF_RND_DOWN), b = arf_get_d(hi, ARF_RND_UP), step = ctx->H / 4;
        slong n = (slong) ceil((b - a) / step);
        ok = 1;
        arb_t piece;
        arb_init(piece);
        for (slong i = 0; i < n && ok; i++)
        {
            arf_set_d(arb_midref(piece), a + (i + 0.5) * step);
            mag_set_d(arb_radref(piece), step / 2 * (1 + 1e-9));
            arb_ptr o = _arb_vec_init(PHIS_NE);
            ok = eval_real_narrow(o, piece, k, ctx, prec);
            for (int m = 0; m < PHIS_NE; m++)
            {
                if (i == 0) arb_set(out + m, o + m);
                else arb_union(out + m, out + m, o + m, prec);
            }
            _arb_vec_clear(o, PHIS_NE);
        }
        arb_clear(piece);
        arf_clear(lo); arf_clear(hi);
    }
    if (!ok) for (int m = 0; m < PHIS_NE; m++) arb_indeterminate(out + m);
    mag_clear(r);
    acb_clear(zz);
    _acb_vec_clear(t, PHIS_NE);
    return ok;
}
