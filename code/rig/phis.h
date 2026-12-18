/* Sections: rigorous Taylor-model tables of the characteristic function
 *
 *     phi(v; p) = E cos(v Z),   Z with density e^{-|z|^p} / (2 Gamma(1 + 1/p)),
 *
 * on an interval of exponents P = [p_lo, p_hi] (p_lo > 2) with midpoint p_m and half-width h. For eps = p - p_m in
 * [-h, h] and every derivative order k <= 3 in v,
 *
 *     phi^{(k)}(v; p) = sum_{m <= 4} T_m(v) eps^m + R_5(v; xi) eps^5,     |R_5| <= C5[k]  (xi in P, v real),
 *
 * where T_m = d_p^m phi^{(k)}(v; p_m) / m! (Taylor-Lagrange). The T_m are tabulated as Taylor polynomials of length K
 * in w = v - c_i at the centres c_i = i H, i < M, valid on the disks |w| <= R, with remainders from Cauchy estimates
 * on the disks |w| <= Rp. The Taylor coefficients are
 *
 *     d_p^m [phi^{(j)}(c)] / (j! m!) = sum_{i <= m} N_i Re int_0^oo (ix)^j / j! e^{icx} e^{-w} L^{m-i} B_{m-i}(w) / (m-i)! dx,
 *
 * w = x^{p_m}, L = log x, where N(p) = 1/Gamma(1 + 1/p) = sum N_i eps^i and d_p^q e^{-x^p} = e^{-w} L^q B_q(w) with
 * B_0 = 1, B_{q+1}(w) = w (B_q'(w) - B_q(w)). The integral is taken along the real axis for c <= 10 and otherwise along
 * the path 0 -> i t -> 1 + i t -> oo (1 + i t), t <= tan(pi / (3 p_m)) (Cauchy's theorem: the integrand is analytic in
 * the sector 0 < arg x < pi/2 and decays where |arg x| <= pi / (3 p_m)); on each segment a Gauss-Legendre rule with
 * the error bound of Trefethen on Bernstein ellipses, plus explicit bounds near 0 and on the tail. All j < K and
 * m <= 4 are accumulated in one pass. The bounds C5 and the Cauchy bounds come from
 *
 *     int_0^oo x^k e^{y x} |log x|^q |B_q(x^p)| e^{-x^p} dx,
 *
 * computed from derivatives of the Gamma function (|log u|^r for odd r by Cauchy-Schwarz).
 *
 * Envelopes. With the contour 0 -> i eta -> i eta + oo (0 < eta <= 1),
 *
 *     |phi^{(k)}(v; xi)| <= N(xi) (e Gamma(k + xi + 1) v^{-(k + xi + 1)} + e^{-v eta} W_k),   v > 0:
 *
 * on the vertical part x = i y the factor (ix)^k i is i times a real number, so only Im e^{-(iy)^xi} counts, and
 * |Im e^{-(iy)^xi}| <= e^{y^xi} y^xi <= e y^xi; on the horizontal part |e^{ivx}| = e^{-v eta}. N(xi) <= 1/0.8856 < 1.13
 * (the minimum of Gamma on (0, oo) exceeds 0.8856). We take eta = sin(pi / (2 p_hi)) (rounded down), so that on the
 * horizontal line the points with xi arg x >= pi/2, where e^{-x^xi} need not be small, have |x| <= 1.
 */
#ifndef LQ_PHIS_H
#define LQ_PHIS_H

#include <flint/fmpq.h>
#include <flint/arb.h>
#include <flint/acb.h>
#include <flint/mag.h>

#define PHIS_NGL 5
#define PHIS_NE 5         /* eps-orders 0..4 at p_m */

typedef struct
{
    fmpq_t plo, phi;     /* exponent interval */
    arb_t pm, h, P;      /* exact midpoint and half-width, and the ball [plo, phi] */
    slong K;             /* Taylor length in w */
    double H, R, Rp;     /* centre spacing, evaluation radius, Cauchy radius */
    slong M;             /* number of centres; the table covers real v in [0, (M-1) H] */
    double U;
    arb_ptr t[PHIS_NE];  /* M*K coefficients: t[m][i K + j] = coefficient of w^j eps^m at c_i */
    mag_t B[PHIS_NE];    /* |eps^m-coefficient of phi(z; p_m)| <= B[m] for |Im z| <= Rp */
    mag_t C5[4];         /* |R_5| for phi^{(k)}, real v, xi in P */
    slong Kr[4];         /* truncation for |w| <= H/2 and derivative order k */
    mag_t remr[PHIS_NE][4];   /* remainders for |w| <= H/2 (truncation Kr[k]) */
    mag_t rem[PHIS_NE][4];    /* remainders for |w| <= R (full length K) */
    arb_ptr glx[PHIS_NGL], glw[PHIS_NGL];   /* Gauss-Legendre nodes and weights on [-1, 1] */
    slong nseg, nnodes;  /* statistics */
    slong wp;
    /* envelopes for real v >= 1 and all xi in P (phis_envelope) */
    arb_t eta;           /* height of the horizontal part of the contour */
    mag_t W[5];          /* >= int_0^oo |x|^k |e^{-x^xi}| dt on x = t + i eta, k <= 4 */
    mag_t Aenv[5];       /* 1.13 e Gamma(k + p_hi + 1) */
    mag_t mom[5];        /* >= E|X|^k = Gamma((k+1)/xi) / Gamma(1/xi) */
} phis_ctx_struct;

typedef phis_ctx_struct phis_ctx_t[1];

/* U: table range; H: spacing; R: evaluation radius (|w| <= R, R >= H/2); Rp > R: Cauchy radius; K: Taylor length. */
void phis_init(phis_ctx_t ctx, const fmpq_t plo, const fmpq_t phi, double U, double H, double R, double Rp,
               slong K, slong wp);
void phis_clear(phis_ctx_t ctx);

/* out[m], m <= 4: the eps^m-coefficients at p_m of phi^{(k)}(z) (0 <= k <= 3) for complex z with |Re z| <= U and
   distance at most R from the nearest centre; returns 0 (out indeterminate) otherwise. */
int phis_eval(acb_ptr out, const acb_t z, slong k, const phis_ctx_t ctx, slong prec);

/* the same for a real ball z of any width (pieces of width at most H/4, union of the enclosures) */
int phis_eval_real(arb_ptr out, const arb_t z, slong k, const phis_ctx_t ctx, slong prec);

/* res >= |eps^m-coefficient of phi^{(k)}(z; p)| for |Im z| <= y and all real parts: at p = p_m (overP = 0) or, for
   every xi in P, of the Taylor coefficient at xi (overP = 1; m = 5 gives the Lagrange remainder bound) */
void phis_bound(mag_t res, slong k, slong m, double y, int overP, const phis_ctx_t ctx, slong prec);

/* res >= |phi^{(k)}(v'; xi)| for all real v' with |v'| >= |v| (lower end) and xi in P, k <= 4:
   min(mom[k], Aenv[k] v^{-(k + p_lo + 1)} + 1.13 W[k] e^{-eta v}) if v >= 1, else mom[k] */
void phis_envelope(mag_t res, slong k, const arb_t v, const phis_ctx_t ctx, slong prec);

/* Taylor coefficients at one real centre c >= 0: out[m*K + j] */
void phis_taylor(arb_ptr out, phis_ctx_t ctx, const arb_t c, slong K, slong prec);

#endif
