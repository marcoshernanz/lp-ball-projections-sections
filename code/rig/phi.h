/* Rigorous enclosures of the characteristic function
 *
 *     phi_q(t) = E cos(t X),   X with density f(x) = c_p |x|^{p-2} exp(-|x|^p),
 *     p = q/(q-1),  c_p = p / (2 Gamma(1 - 1/p)),
 *
 * for an exact rational exponent q in (1, 2].
 *
 * Representation: Taylor polynomials of length K at the centres c_i = i*H, i = 0..M-1,
 * valid on the complex disks |z - c_i| <= R, with the global remainder
 *     |phi(z) - sum_{j<K} phi^{(j)}(c) (z-c)^j / j!| <= sum_{j>=K} m_j R^j / j!,
 * where m_j = E|X|^j (|phi^{(j)}(c)| <= m_j for real c).
 * Taylor coefficients come from the power series (small c) or from the Fourier integral
 * on a rotated contour (large c).
 */
#ifndef LQ_PHI_H
#define LQ_PHI_H

#include <flint/fmpq.h>
#include <flint/arb.h>
#include <flint/acb.h>
#include <flint/mag.h>

typedef struct
{
    fmpq_t q;        /* exact exponent (lower end of the q-interval) */
    fmpq_t q_hi;     /* upper end; q == q_hi for an exact exponent */
    int is_ball;     /* q-interval of positive width */
    int rademacher;  /* q == 1: X is a random sign, phi = cos */
    arb_t qa;        /* q */
    arb_t alpha;     /* 1/q */
    arb_t beta;      /* 1 - 1/q = 1/p */
    arb_t p;         /* p = q/(q-1) */
    arb_t cp;        /* c_p */
    arb_t m2;        /* E X^2 */
    arb_t m1;        /* E|X| = 1/Gamma(1/q) */
    arb_t D;         /* |phi(t)| <= D/|t| for real t */
    slong K;         /* Taylor length */
    double H;        /* centre spacing */
    double R;        /* disk radius */
    slong M;         /* number of centres */
    double U;        /* table covers real t in [0, U], U = (M-1)*H */
    arb_ptr coef;    /* M*K Taylor coefficients phi^{(j)}(c_i)/j! */
    mag_t rem;       /* global remainder on the disks */
    slong wp;        /* working precision for evaluation */
    double series_max; /* centres <= series_max use the power series */
} phi_ctx_struct;

typedef phi_ctx_struct phi_ctx_t[1];

/* moment E|X|^r = Gamma(1/q + r/p) / Gamma(1/q) */
void lq_moment(arb_t res, const arb_t alpha, const arb_t beta, const arb_t r, slong prec);

void phi_ctx_init(phi_ctx_t ctx, const fmpq_t q, double U, double H, double R, slong K, slong wp);
/* the same for all q in [q_lo, q_hi] at once: every enclosure is valid uniformly in q */
void phi_ctx_init_ball(phi_ctx_t ctx, const fmpq_t q_lo, const fmpq_t q_hi, double U, double H, double R,
                       slong K, slong wp);
void phi_ctx_clear(phi_ctx_t ctx);

/* phi(z) for complex z with |Re z| <= U (+R); returns 0 (and sets res indeterminate) if the
   ball is not inside one of the disks. Even symmetry is used for Re z < 0. */
int phi_eval(acb_t res, const acb_t z, const phi_ctx_t ctx, slong prec);

/* Taylor coefficients at a single real centre c >= 0 (exact algorithms; used to build the
   table and for validation): out[j] = phi^{(j)}(c)/j!, j < K. */
void phi_taylor_series(arb_ptr out, const phi_ctx_t ctx, const arb_t c, slong K, slong prec);
void phi_taylor_contour(arb_ptr out, const phi_ctx_t ctx, const arb_t c, slong K, slong prec);

/* phi^{(k)}(z) for 0 <= k <= 3, on the same domain as phi_eval (same return convention) */
int phi_eval_d(acb_t res, const acb_t z, slong k, const phi_ctx_t ctx, slong prec);

/* D_k with |phi^{(k)}(t)| <= D_k/|t| for real t != 0 (D_0 = ctx->D) */
void phi_decay(arb_t res, const phi_ctx_t ctx, slong k, slong prec);

#endif
