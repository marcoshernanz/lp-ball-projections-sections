/* Rigorous integrals built on phi_ctx (see phi.h). All results are arb enclosures. */
#ifndef LQ_INTEG_H
#define LQ_INTEG_H

#include "phi.h"

/* G(s) = int_0^inf (1 - |phi(u)|^s)/u^2 du, s >= 1.  F(s) = 2 G(s) / (pi sqrt s). */
void lq_G(arb_t res, const phi_ctx_t ctx, const arb_t s, slong prec);
extern slong lq_G_tol_exp;   /* the tolerance of lq_G is 2^lq_G_tol_exp, default -90 */
void lq_F(arb_t res, const phi_ctx_t ctx, const arb_t s, slong prec);

/* I_k(s) = int_0^inf |phi(u)|^s log^k|phi(u)| du/u^2, k >= 1, s > 1 (so G' = -I_1, G'' = -I_2, ...) */
void lq_Ik(arb_t res, const phi_ctx_t ctx, const arb_t s, int k, slong prec);

/* H(a,b) = (2/pi) int_0^inf (1 - |phi(a t)| |phi(b t)|^{(1-a^2)/b^2})/t^2 dt, 0 < b <= a < 1, b^2 <= 1-a^2 */
void lq_H(arb_t res, const phi_ctx_t ctx, const arb_t a, const arb_t b, slong prec);

/* U = a1 X1 + a2 X2 (a1 >= a2 > 0):
   k_U(z) = E(z - |U|)_+ = (2/pi) int_0^inf phi(a1 t) phi(a2 t) (1 - cos z t)/t^2 dt,
   P_U(z) = P(|U| < z)   = (2/pi) int_0^inf phi(a1 t) phi(a2 t) sin(z t)/t dt  (z > 0, continuity point). */
void lq_kU(arb_t res, const phi_ctx_t ctx, const arb_t a1, const arb_t a2, const arb_t z, slong prec);
void lq_PU(arb_t res, const phi_ctx_t ctx, const arb_t a1, const arb_t a2, const arb_t z, slong prec);

/* closed forms */
void lq_c2(arb_t res, const phi_ctx_t ctx, slong prec);     /* 2^{1/2-1/q}/Gamma(1/q) */
void lq_g(arb_t res, const phi_ctx_t ctx, slong prec);      /* sqrt(2 m2/pi) */
void lq_cstar(arb_t res, const phi_ctx_t ctx, slong prec);  /* min(c2, g) */
void lq_E2(arb_t res, const phi_ctx_t ctx, const arb_t a1, const arb_t a2, slong prec); /* ||(a1,a2)||_p/Gamma(1/q) */

#endif
