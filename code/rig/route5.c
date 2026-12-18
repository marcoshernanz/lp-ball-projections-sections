/* Dimension 5, exponents above q_0(5): Haagerup's bound at one exact exponent q.
 *
 * Notation of sec-large: F(s) = (2/pi) int_0^inf (1 - |phi(t/sqrt s)|^s) dt/t^2 = 2 G(s)/(pi sqrt s) (Haagerup's
 * function), Phi(x) = E|sum_j sqrt(x_j) X_j| for x in the simplex Delta_5, and lem:refined:
 *     Phi(x) >= sum_{x_j > 0} x_j F(s_j),   s_j = 1/x_j.
 * Let l(s) = F(5) + F'(5) (s - 5) be the tangent of F at 5. Since sum_j x_j = 1 and sum_{x_j>0} x_j s_j = k, the
 * number of nonzero x_j,
 *     sum_{x_j>0} x_j F(s_j) = F(5) + |F'(5)| (5 - k) + sum_{x_j>0} x_j (F - l)(s_j)      (F'(5) < 0).
 * Claim checked: with s_min = 1/A^2 and a constant c > 0 (printed),
 *     (E)  F(s) - l(s) >= (c/50) (s - 5)^2/s   for every s >= s_min,
 * so that, by the identity x_j (s_j - 5)^2/(25 s_j) = (x_j - 1/5)^2, for every x in Delta_5 with all x_j <= A^2,
 *     Phi(x) >= F(5) + (c/2) |x - x_d|^2   and, if some x_j = 0,   Phi(x) >= F(5) + |F'(5)|.
 * For a unit vector a in R^5 with nonnegative coordinates at angle theta >= s0 from d = (1,...,1)/sqrt5 and
 * x = (a_1^2, ..., a_5^2), write a_j = 1/sqrt5 + e_j, r = |e| = |a - d| = 2 sin(theta/2) >= r0 = 2 sin(s0/2). Then
 * |x - x_d|^2 = sum_j e_j^2 (2/sqrt5 + e_j)^2 >= (4/5) r^2 - (4/sqrt5) r^3 =: h(r) (as sum |e_j|^3 <= r^3), and
 * |x - x_d|^2 >= r^2/5 (as 2/sqrt5 + e_j >= 1/sqrt5). h increases on [0, 0.29], so for r0 <= 0.29
 *     |x - x_d|^2 >= w0^2 = min{h(r0), 0.29^2/5}.
 * The program prints a lower bound Nallow for
 *     Gamma(1/q) min{F(5) + (c/2) w0^2, F(5) + |F'(5)|},
 * so that N_q(a) = Gamma(1/q) Phi(x) >= Nallow for every such a with max_j a_j <= A.
 *
 * Certification of (E).
 *  (1) Near 5. F''(s) = (2/(pi sqrt s)) K(s), K(s) = int_0^inf |phi(v)|^{s-2} (P/s - Q) dv (the formula of
 *      sec-large-comp for phi itself), P = (phi phi' - v phi phi'' + v phi'^2)/(4v), Q = (phi log|phi| - v phi'/2)^2
 *      /v^2. K is bounded below for all s in [5 - ETA, 5 + ETA] at once, on subintervals of s of width SW (the
 *      s-dependence is carried by ball arithmetic), by cells in v: on [0, V0], |phi'| <= m2 v, |phi''| <= m2 and
 *      |phi'''| <= m4 v give |E'| <= (3 m2^2 + m4) v^2, so |P| <= (m2^2 + m4/3) v^2/4; with u = 1 - phi in
 *      [0, m2 v^2/2], N2 = ((1-u) log(1-u) + u) + E f(vX)/2 with f(t) = t sin t - 2 (1 - cos t), |f(t)| <= t^4/12,
 *      and 0 <= (1-u) log(1-u) + u <= u^2, so |N2| <= (m4/24 + m2^2/4) v^4;
 *      on cells of [V0, V1] (width DV) and [V1, U] (width 10 DV) with phi of constant sign, the numerators
 *      E = phi phi' - v phi phi'' + v phi'^2 and N2 = phi log|phi| - v phi'/2 are enclosed in mean-value form
 *      (E' = 2 phi'^2 + v phi' phi'' - v phi phi''', N2' = phi' (log|phi| + 1/2) - v phi''/2, both invariant
 *      under phi -> -phi up to the sign of N2), and crudely where the sign of phi is not known; beyond U,
 *      |phi^(k)(v)| <= D_k/v (phi_decay). With F'' >= F''_- > 0 on [5 - ETA, 5 + ETA], Taylor's formula gives
 *      F - l = (F''(xi)/2) (s - 5)^2 there (xi between 5 and s), which is (E) as soon as c <= 25 s F''(xi); this is
 *      checked with the lower bounds for F'' on the subintervals between 5 and s (cnear).
 *  (2) Slopes. By convexity on [5 - H, 5 + H], sig_lo = (F(5) - F(5-H))/H <= F'(5) <= (F(5+H) - F(5))/H = sig_hi,
 *      so l(s) <= F(5) + sig(s) (s - 5) with sig = sig_lo for s < 5 and sig_hi for s > 5.
 *  (3) Far from 5 (s_min <= s <= 5 - ETA and 5 + ETA <= s <= S). With D(s) = G(s) - R(s),
 *      R(s) = (pi/2) sqrt(s) [F(5) + sig (s - 5) + (c/50)(s - 10 + 25/s)], (E) holds where D >= 0. G is concave
 *      (G'' = -int |phi|^s log^2|phi| du/u^2), so between grid points s_i < s_{i+1} (step d)
 *      D >= min(D(s_i), D(s_{i+1})) - (d^2/8) sup |R''|, with |R''| bounded at s_i (each term decreases in s).
 *      The intervals start with length 1/4 on [s_min rounded down to a multiple of 1/64, 5 - ETA] (the first one
 *      shorter) and 1/2 on [5 + ETA, 24], and are halved where the check fails, down to the length 1/64. The values
 *      of F come from lq_F (lq_G with the integrator tolerance 2^TOLEXP, which affects the accuracy only).
 *  (4) Tail s >= S >= 20. F is convex on [20, inf) for every q in [4/3, 1.9] (prop:large-F(a)) and bounded,
 *      hence nonincreasing with limit g = (2 m2/pi)^{1/2}, so F(s) >= g and
 *      F - l - (c/50)(s - 10 + 25/s) >= g - F(5) + (|sig_hi| - c/50)(s - 5) + (c/50)(5 - 25/s),
 *      which is nondecreasing in s if |sig_hi| >= c/50 and is checked at s = S.
 * c is cnear if (3) and (4) hold for it, and otherwise the largest value found by bisection (20 steps) on [0, cnear]
 * for which they hold.
 *
 * Usage: route5 q A s0 [verbose]   (q, A, s0 decimal strings or fractions, read exactly; 1 < q < 2)
 * Prints "RESULT q=... A=... s0=... c=... F5=[...] sig=[sig_lo,sig_hi] Fpp=... w0sq=... worstD=... pieces=... Fvals=...
 * Nallow=... OK|FAILED" (exit 0 or 2); Nallow is printed with %.17g and is a lower bound (a double).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "integ.h"

#define PREC 128
#define ETA 0.5
#define SW 0.0625
#define HSTEP 0.03125
#define SBIG 24.0
#define V0 0.015625
#define V1 4.0
#define DV 0.0009765625
#ifndef TOLEXP
#define TOLEXP -50   /* tolerance of the integrator in lq_G (accuracy only) */
#endif

static phi_ctx_t CTX;
static int verbose = 0;
static arb_t M4;

static double lbd(const arb_t x) { arf_t t; arf_init(t); arb_get_lbound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_FLOOR); arf_clear(t); return d; }
static double ubd(const arb_t x) { arf_t t; arf_init(t); arb_get_ubound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_CEIL); arf_clear(t); return d; }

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

/* the real interval [a, b] (a <= b doubles) */
static void set_iv(arb_t x, double a, double b)
{
    arb_t t; arb_init(t);
    arb_set_d(x, a); arb_set_d(t, b);
    arb_union(x, x, t, PREC);
    arb_clear(t);
}

/* phi^(k) on the real ball x (k = 0..3), as a real ball; returns 0 on failure */
static int phid(arb_t res, const arb_t x, int k)
{
    acb_t z, r; acb_init(z); acb_init(r);
    acb_set_arb(z, x);
    int ok = (k == 0) ? phi_eval(r, z, CTX, PREC) : phi_eval_d(r, z, k, CTX, PREC);
    /* phi^(k) is real on the real axis: keep the real part (the imaginary part encloses 0) */
    if (ok) arb_set(res, acb_realref(r));
    acb_clear(z); acb_clear(r);
    return ok && arb_is_finite(res);
}

/* sup of x |log x| over x in [0, h], h <= 1 */
static void xlog_sup(arb_t res, const arb_t h)
{
    arb_t e; arb_init(e);
    arb_const_e(e, PREC); arb_inv(e, e, PREC);
    if (arb_is_positive(h) && arb_lt(h, e)) { arb_log(res, h, PREC); arb_mul(res, res, h, PREC); arb_neg(res, res); }
    else arb_set(res, e);                                    /* the maximum 1/e, at x = 1/e */
    arb_clear(e);
}

/* The cells of [V0, U] and, on each, enclosures independent of s: for phi of constant sign on the cell,
   A = E/(4v), Q = N2^2/v^2 and |phi| (balls over the cell); otherwise upper bounds of |E|/(4v), N2^2/v^2 and |phi|. */
static long NCELL = 0, NCRUDE = 0;
static arb_ptr CA, CQ, CP;
static double * CW, * CH;
static int * CSG;

static int cells_init(void)
{
    long cap = 0;
    for (double v = V0; v < CTX->U - 1e-12; v += (v < V1 ? DV : 10 * DV)) cap++;
    CA = _arb_vec_init(cap); CQ = _arb_vec_init(cap); CP = _arb_vec_init(cap);
    CW = malloc(cap * sizeof(double)); CH = malloc(cap * sizeof(double)); CSG = malloc(cap * sizeof(int));
    arb_t v, vm, p0, p1, p2, p3, m0, m1, m2, E, Ep, N2, N2p, L, t, u, w, dv2;
    arb_init(v); arb_init(vm); arb_init(p0); arb_init(p1); arb_init(p2); arb_init(p3);
    arb_init(m0); arb_init(m1); arb_init(m2); arb_init(E); arb_init(Ep); arb_init(N2); arb_init(N2p); arb_init(L);
    arb_init(t); arb_init(u); arb_init(w); arb_init(dv2);
    int ok = 1;
    double vstart = V0;
    long i = 0;
    while (vstart < CTX->U - 1e-12 && i < cap)
    {
        double h = vstart < V1 ? DV : 10 * DV;
        double vend = vstart + h;
        if (vend > CTX->U) vend = CTX->U;
        CW[i] = vend - vstart;                          /* exact: multiples of 2^-10 below 64, or Sterbenz at U */
        set_iv(v, vstart, vend);
        arb_set_d(vm, 0.5 * (vstart + vend));
        arb_sub(dv2, v, vm, PREC);                       /* contains v - vm for every v in the cell, in Arb */
        if (!(phid(p0, v, 0) && phid(p1, v, 1) && phid(p2, v, 2) && phid(p3, v, 3)
              && phid(m0, vm, 0) && phid(m1, vm, 1) && phid(m2, vm, 2))) { ok = 0; break; }
        int sgn = arb_is_positive(p0) ? 1 : arb_is_negative(p0) ? -1 : 0;
        CSG[i] = sgn;
        if (sgn != 0)
        {
            if (sgn < 0) { arb_neg(p0, p0); arb_neg(p1, p1); arb_neg(p2, p2); arb_neg(p3, p3);
                           arb_neg(m0, m0); arb_neg(m1, m1); arb_neg(m2, m2); }
            /* E at the midpoint plus E' = 2 phi'^2 + v phi' phi'' - v phi phi''' over the cell times [-h/2, h/2] */
            arb_mul(E, m0, m1, PREC);
            arb_mul(t, m0, m2, PREC); arb_mul(t, t, vm, PREC); arb_sub(E, E, t, PREC);
            arb_mul(t, m1, m1, PREC); arb_mul(t, t, vm, PREC); arb_add(E, E, t, PREC);
            arb_mul(Ep, p1, p1, PREC); arb_mul_2exp_si(Ep, Ep, 1);
            arb_mul(t, p1, p2, PREC); arb_mul(t, t, v, PREC); arb_add(Ep, Ep, t, PREC);
            arb_mul(t, p0, p3, PREC); arb_mul(t, t, v, PREC); arb_sub(Ep, Ep, t, PREC);
            arb_addmul(E, Ep, dv2, PREC);
            /* N2 = phi log phi - v phi'/2 at the midpoint plus N2' = phi' (log phi + 1/2) - v phi''/2 over the cell */
            arb_log(L, m0, PREC);
            arb_mul(N2, m0, L, PREC);
            arb_mul(t, vm, m1, PREC); arb_mul_2exp_si(t, t, -1); arb_sub(N2, N2, t, PREC);
            arb_log(L, p0, PREC);
            arb_set_d(t, 0.5); arb_add(t, t, L, PREC); arb_mul(N2p, p1, t, PREC);
            arb_mul(t, v, p2, PREC); arb_mul_2exp_si(t, t, -1); arb_sub(N2p, N2p, t, PREC);
            arb_addmul(N2, N2p, dv2, PREC);
            arb_mul_2exp_si(t, v, 2); arb_div(CA + i, E, t, PREC);
            arb_mul(t, N2, N2, PREC); arb_mul(u, v, v, PREC); arb_div(CQ + i, t, u, PREC);
            arb_set(CP + i, p0);
        }
        else
        {
            NCRUDE++;
            /* |phi| <= h0, |E| <= |phi||phi'| + v|phi||phi''| + v phi'^2, |N2| <= sup_{x <= h0} x|log x| + v|phi'|/2 */
            double h0 = fmin(1.0, ubd(p0) > -lbd(p0) ? ubd(p0) : -lbd(p0));
            CH[i] = h0;
            arb_t hb; arb_init(hb); arb_set_d(hb, h0);
            arb_abs(t, p0); arb_abs(u, p1); arb_mul(E, t, u, PREC);
            arb_abs(w, p2); arb_mul(w, w, t, PREC); arb_mul(w, w, v, PREC); arb_add(E, E, w, PREC);
            arb_mul(w, u, u, PREC); arb_mul(w, w, v, PREC); arb_add(E, E, w, PREC);
            xlog_sup(N2, hb);
            arb_mul(w, v, u, PREC); arb_mul_2exp_si(w, w, -1); arb_add(N2, N2, w, PREC);
            arb_mul_2exp_si(t, v, 2); arb_div(t, E, t, PREC); arb_set_d(CA + i, ubd(t));
            arb_mul(t, N2, N2, PREC); arb_mul(u, v, v, PREC); arb_div(t, t, u, PREC); arb_set_d(CQ + i, ubd(t));
            arb_clear(hb);
        }
        vstart = vend;
        i++;
    }
    NCELL = i;
    arb_clear(v); arb_clear(vm); arb_clear(p0); arb_clear(p1); arb_clear(p2); arb_clear(p3);
    arb_clear(m0); arb_clear(m1); arb_clear(m2); arb_clear(E); arb_clear(Ep); arb_clear(N2); arb_clear(N2p); arb_clear(L);
    arb_clear(t); arb_clear(u); arb_clear(w); arb_clear(dv2);
    return ok && vstart == CTX->U;                      /* the cells cover [V0, U] exactly */
}

/* lower bound of K(s) for all s in the ball S (s - 2 > 0) */
static void K_lower(arb_t res, const arb_t S)
{
    arb_t sum, t, u, w, pw, f, sm2, Sl;
    arb_init(sum); arb_init(t); arb_init(u); arb_init(w); arb_init(pw); arb_init(f); arb_init(sm2); arb_init(Sl);
    arb_sub_ui(sm2, S, 2, PREC);                       /* s - 2 */
    arb_set_d(Sl, lbd(S));
    /* [0, V0]: |phi|^{s-2} <= 1, |E|/(4v) <= (m2^2 + m4/3) v^2/4 and |N2| <= (m4/24 + m2^2/4) v^4, so the
       integral over [0, V0] is >= -(m2^2 + m4/3) V0^3/(12 s) - (m4/24 + m2^2/4)^2 V0^7/7 */
    {
        arb_t a, b; arb_init(a); arb_init(b);
        arb_div_ui(a, M4, 3, PREC); arb_addmul(a, CTX->m2, CTX->m2, PREC);
        arb_set_d(t, V0); arb_pow_ui(t, t, 3, PREC);
        arb_mul(a, a, t, PREC); arb_div_ui(a, a, 12, PREC); arb_div(a, a, Sl, PREC);
        arb_div_ui(b, M4, 24, PREC); arb_mul(t, CTX->m2, CTX->m2, PREC); arb_mul_2exp_si(t, t, -2);
        arb_add(b, b, t, PREC); arb_mul(b, b, b, PREC);
        arb_set_d(t, V0); arb_pow_ui(t, t, 7, PREC); arb_mul(b, b, t, PREC); arb_div_ui(b, b, 7, PREC);
        arb_add(a, a, b, PREC);
        arb_neg(sum, a);
        arb_clear(a); arb_clear(b);
    }
    /* the cells: f = |phi|^{s-2} (A/s - Q), or f >= -h0^{s_lo-2} (A/s_lo + Q) */
    for (long i = 0; i < NCELL; i++)
    {
        if (CSG[i] != 0)
        {
            arb_pow(pw, CP + i, sm2, PREC);
            arb_div(f, CA + i, S, PREC); arb_sub(f, f, CQ + i, PREC); arb_mul(f, f, pw, PREC);
        }
        else
        {
            arb_set_d(t, CH[i]); arb_sub_ui(u, Sl, 2, PREC); arb_pow(pw, t, u, PREC);
            arb_div(f, CA + i, Sl, PREC); arb_add(f, f, CQ + i, PREC); arb_mul(f, f, pw, PREC);
            arb_set_d(t, ubd(f)); arb_neg(f, t);
        }
        arb_set_d(t, CW[i]);
        arb_mul(f, f, t, PREC);
        arb_set_d(t, lbd(f)); arb_add(sum, sum, t, PREC);
    }
    /* [U, inf): |phi^(k)(v)| <= D_k/v gives |E| <= (D0 D1/U + D0 D2 + D1^2)/v = C1/v, |N2| <= 1/e + D1/2 = C2 and
       |phi|^{s-2} <= (D0/v)^{s-2}, so the integral over [U, inf) is >= -(C1/(4s) + C2^2) (D0/U)^{s-2}/((s-1) U) */
    {
        arb_t D0, D1, D2, C1, C2, e; arb_init(D0); arb_init(D1); arb_init(D2); arb_init(C1); arb_init(C2); arb_init(e);
        phi_decay(D0, CTX, 0, PREC); phi_decay(D1, CTX, 1, PREC); phi_decay(D2, CTX, 2, PREC);
        arb_set_d(t, CTX->U);
        arb_mul(C1, D0, D1, PREC); arb_div(C1, C1, t, PREC); arb_addmul(C1, D0, D2, PREC); arb_addmul(C1, D1, D1, PREC);
        arb_const_e(e, PREC); arb_inv(e, e, PREC); arb_mul_2exp_si(C2, D1, -1); arb_add(C2, C2, e, PREC);
        arb_mul(C2, C2, C2, PREC);
        arb_mul_2exp_si(u, Sl, 2); arb_div(C1, C1, u, PREC); arb_add(C1, C1, C2, PREC);
        if (arb_lt(D0, t))
        {
            arb_sub_ui(u, Sl, 2, PREC); arb_div(w, D0, t, PREC); arb_pow(w, w, u, PREC);
            arb_mul(C1, C1, w, PREC); arb_div(C1, C1, t, PREC);
            arb_sub_ui(u, Sl, 1, PREC); arb_div(C1, C1, u, PREC);
        }
        else arb_pos_inf(C1);
        arb_sub(sum, sum, C1, PREC);
        arb_clear(D0); arb_clear(D1); arb_clear(D2); arb_clear(C1); arb_clear(C2); arb_clear(e);
    }
    arb_set(res, sum);
    if (verbose > 1) printf("  K on s=[%.4f,%.4f]: >= %.6e\n", lbd(S), ubd(S), lbd(sum));
    arb_clear(sum); arb_clear(t); arb_clear(u); arb_clear(w); arb_clear(pw); arb_clear(f); arb_clear(sm2); arb_clear(Sl);
}

/* F(s) at an exact double s */
static void Fat(arb_t res, double s)
{
    arb_t x; arb_init(x); arb_set_d(x, s);
    lq_F(res, CTX, x, PREC);
    arb_clear(x);
}

/* the values of F at the points of the grids of (3), computed once (the points are dyadic, hence exact doubles) */
#define NCACHE 4000
#define MINSTEP 0.015625
static double CS[NCACHE];
static arb_t CF[NCACHE];
static int NC = 0;
static double SLOW = 0;                 /* the left end of the grid: s_min rounded down to a multiple of 1/64 */
static arb_t F5, SLO, SHI, GLIM;

static arb_srcptr Fcached(double s)
{
    for (int i = 0; i < NC; i++) if (CS[i] == s) return CF[i];
    if (NC >= NCACHE) { fprintf(stderr, "F cache full\n"); exit(3); }
    arb_init(CF[NC]); Fat(CF[NC], s); CS[NC] = s;
    return CF[NC++];
}

/* D(s) = (pi/2) sqrt(s) [F(s) - F5 - sig (s - 5) - (c/50)(s - 10 + 25/s)] */
static void Dval(arb_t res, double s, const arb_t sig, const arb_t cc)
{
    arb_t sv, u, w; arb_init(sv); arb_init(u); arb_init(w);
    arb_set_d(sv, s);
    arb_sub(res, Fcached(s), F5, PREC);
    arb_sub_ui(u, sv, 5, PREC); arb_submul(res, sig, u, PREC);
    arb_sub_ui(u, sv, 10, PREC); arb_set_ui(w, 25); arb_div(w, w, sv, PREC); arb_add(u, u, w, PREC);
    arb_submul(res, cc, u, PREC);
    arb_sqrt(u, sv, PREC); arb_mul(res, res, u, PREC);
    arb_const_pi(u, PREC); arb_mul(res, res, u, PREC); arb_mul_2exp_si(res, res, -1);
    arb_clear(sv); arb_clear(u); arb_clear(w);
}

/* (3) on [sa, sb] (both on one side of 5): min(D(sa), D(sb)) - (d^2/8) sup |R''| >= 0, with
   |R''| <= (pi/2) [|F5 - 5 sig|/(4 s^{3/2}) + 3|sig|/(4 sqrt s) + (c/50)(3/(4 sqrt s) + 10/(4 s^{3/2}) + 75/(4 s^{5/2}))]
   at s = sa; otherwise the interval is halved, down to the length MINSTEP. Returns 1 if it holds. */
static int interval_ok(double sa, double sb, const arb_t cc, double * worst, int * npieces)
{
    arb_t D0, D1, Rpp, sig, a0, t, u, sv, r1, r3, r5;
    arb_init(D0); arb_init(D1); arb_init(Rpp); arb_init(sig); arb_init(a0); arb_init(t); arb_init(u);
    arb_init(sv); arb_init(r1); arb_init(r3); arb_init(r5);
    arb_set(sig, sb <= 5 ? SLO : SHI);
    Dval(D0, sa, sig, cc); Dval(D1, sb, sig, cc);
    arb_set_d(sv, sa);
    arb_sqrt(r1, sv, PREC); arb_pow_ui(r3, r1, 3, PREC); arb_pow_ui(r5, r1, 5, PREC);
    arb_mul_ui(a0, sig, 5, PREC); arb_sub(a0, F5, a0, PREC); arb_abs(a0, a0);
    arb_div(Rpp, a0, r3, PREC); arb_mul_2exp_si(Rpp, Rpp, -2);
    arb_abs(t, sig); arb_mul_ui(t, t, 3, PREC); arb_div(t, t, r1, PREC); arb_mul_2exp_si(t, t, -2);
    arb_add(Rpp, Rpp, t, PREC);
    arb_set_ui(t, 3); arb_div(t, t, r1, PREC); arb_set_ui(u, 10); arb_div(u, u, r3, PREC); arb_add(t, t, u, PREC);
    arb_set_ui(u, 75); arb_div(u, u, r5, PREC); arb_add(t, t, u, PREC); arb_mul_2exp_si(t, t, -2);
    arb_addmul(Rpp, cc, t, PREC);
    arb_const_pi(t, PREC); arb_mul(Rpp, Rpp, t, PREC); arb_mul_2exp_si(Rpp, Rpp, -1);
    arb_set_d(t, sb); arb_set_d(u, sa); arb_sub(t, t, u, PREC); arb_sqr(t, t, PREC); arb_mul_2exp_si(t, t, -3);
    arb_mul(Rpp, Rpp, t, PREC);                         /* (sb - sa)^2 / 8 in Arb */
    /* fmin would drop a NaN: the bounds at both ends must be numbers (fpsafe.h also ends the run on a NaN) */
    if (!arb_is_finite(D0) || !arb_is_finite(D1) || !arb_is_finite(Rpp)) { fprintf(stderr, "a bound is not finite\n"); exit(1); }
    double m = fmin(lbd(D0), lbd(D1)) - ubd(Rpp);     /* m >= 0 iff min lbd(D) >= ubd(Rpp): the sign is exact */
    double dmin = fmin(lbd(D0), lbd(D1));
    arb_clear(D0); arb_clear(D1); arb_clear(Rpp); arb_clear(sig); arb_clear(a0); arb_clear(t); arb_clear(u);
    arb_clear(sv); arb_clear(r1); arb_clear(r3); arb_clear(r5);
    if (m >= 0)
    {
        if (m < *worst) *worst = m;
        (*npieces)++;
        return 1;
    }
    if (sb - sa <= MINSTEP || !(dmin >= 0))
    {
        if (m < *worst) *worst = m;
        if (verbose > 2) printf("  fails on [%g,%g]: %.3e\n", sa, sb, m);
        return 0;
    }
    double mid = 0.5 * (sa + sb);
    return interval_ok(sa, mid, cc, worst, npieces) && interval_ok(mid, sb, cc, worst, npieces);
}

/* checks (3) and (4) for the constant c; returns 1 if both hold, the smallest margin of (3) in *worst and the
   number of intervals of (3) in *npieces. The initial intervals of (3) have length 1/4 on [SLOW, 5 - ETA] (the
   first one shorter) and 1/2 on [5 + ETA, SBIG]. */
static int far_ok(const arb_t c, double * worst, int * npieces)
{
    int good = 1;
    *worst = 1e9; *npieces = 0;
    arb_t cc, t, u, w;
    arb_init(cc); arb_init(t); arb_init(u); arb_init(w);
    arb_div_ui(cc, c, 50, PREC);
    for (double sa = SLOW; sa < 5 - ETA && good; )
    {
        double sb = fmin(5 - ETA, floor(sa * 4 + 1e-9) / 4 + 0.25);
        good = interval_ok(sa, sb, cc, worst, npieces);
        sa = sb;
    }
    for (double sa = 5 + ETA; sa < SBIG && good; sa += 0.5)
        good = interval_ok(sa, fmin(SBIG, sa + 0.5), cc, worst, npieces);
    /* (4): g - F5 + (|sig_hi| - c/50)(S - 5) + (c/50)(5 - 25/S) >= 0 and |sig_hi| >= c/50 */
    if (good)
    {
        arb_t sv; arb_init(sv); arb_set_d(sv, SBIG);
        arb_neg(u, SHI); arb_sub(u, u, cc, PREC);
        if (!arb_is_nonnegative(u)) good = 0;
        arb_sub(t, GLIM, F5, PREC);
        arb_set_d(w, SBIG - 5); arb_addmul(t, u, w, PREC);
        arb_set_ui(w, 25); arb_div(w, w, sv, PREC); arb_sub_ui(w, w, 5, PREC); arb_neg(w, w);
        arb_addmul(t, cc, w, PREC);
        if (!arb_is_nonnegative(t)) good = 0;
        arb_clear(sv);
    }
    arb_clear(cc); arb_clear(t); arb_clear(u); arb_clear(w);
    return good;
}

int main(int argc, char ** argv)
{
    if (argc < 4) { fprintf(stderr, "usage: route5 q A s0 [verbose]\n"); return 1; }
    verbose = argc > 4 ? atoi(argv[4]) : 0;
    fmpq_t q, Aq, s0q; fmpq_init(q); fmpq_init(Aq); fmpq_init(s0q);
    parse_q(q, argv[1]); parse_q(Aq, argv[2]); parse_q(s0q, argv[3]);
    {   /* step (d) uses that F_q is convex on [20, inf), which is proved for 4/3 <= q <= 19/10 only */
        fmpq_t lo, hi; fmpq_init(lo); fmpq_init(hi);
        fmpq_set_si(lo, 4, 3); fmpq_set_si(hi, 19, 10);
        if (fmpq_cmp(q, lo) < 0 || fmpq_cmp(q, hi) > 0) { fprintf(stderr, "q outside [4/3, 19/10]\n"); return 1; }
        fmpq_clear(lo); fmpq_clear(hi);
    }
    phi_ctx_init(CTX, q, 60.0, 0.5, 0.4, 24, PREC);
    lq_G_tol_exp = TOLEXP;
    arb_init(M4);
    { arb_t r; arb_init(r); arb_set_ui(r, 4); lq_moment(M4, CTX->alpha, CTX->beta, r, PREC); arb_clear(r); }
    arb_t A, s0, smin, t, u, w, Fm, Fp, c, cbest, gam, K, S;
    arb_init(A); arb_init(s0); arb_init(smin); arb_init(t); arb_init(u); arb_init(w);
    arb_init(F5); arb_init(Fm); arb_init(Fp); arb_init(SLO); arb_init(SHI); arb_init(c); arb_init(cbest);
    arb_init(GLIM); arb_init(gam); arb_init(K); arb_init(S);
    arb_set_fmpq(A, Aq, PREC); arb_set_fmpq(s0, s0q, PREC);
    arb_mul(smin, A, A, PREC); arb_inv(smin, smin, PREC);
    int ok = 1;
    if (!(lbd(smin) > 1 && ubd(smin) < 5 - ETA)) { fprintf(stderr, "A out of range\n"); return 1; }
    /* (1) F'' >= fpp[i] on the i-th subinterval [5 - ETA + i SW, 5 - ETA + (i+1) SW] */
    if (!cells_init()) { fp_check(); printf("RESULT q=%s cells FAILED\n", argv[1]); return 2; }
    if (verbose) printf("  %ld cells, %ld with the sign of phi unknown\n", NCELL, NCRUDE);
    const int NS = (int) (2 * ETA / SW + 0.5);
    double fpp[64];
    for (int i = 0; i < NS; i++)
    {
        double sa = 5 - ETA + i * SW;
        set_iv(S, sa, sa + SW);
        K_lower(K, S);
        /* F'' >= 2 K/(pi sqrt(s_hi)) if K >= 0 */
        arb_set_d(t, sa + SW); arb_sqrt(t, t, PREC); arb_const_pi(u, PREC); arb_mul(t, t, u, PREC);
        arb_mul_2exp_si(u, K, 1); arb_div(u, u, t, PREC);
        fpp[i] = lbd(u);
        if (!arb_is_finite(u) || !(lbd(K) > 0)) { ok = 0; fpp[i] = 0; if (verbose) printf("  K not positive on [%g,%g]\n", sa, sa + SW); }
    }
    /* c <= 25 s F''(xi) for s in each subinterval and xi between 5 and s (Taylor's formula at 5) */
    double cnear = 1e9, fppmin = 1e9;
    for (int i = 0; i < NS; i++)
    {
        double sa = 5 - ETA + i * SW, m = 1e9;
        if (sa < 5) for (int j = i; j < NS && 5 - ETA + j * SW < 5; j++) m = fmin(m, fpp[j]);
        else for (int j = NS / 2; j <= i; j++) m = fmin(m, fpp[j]);
        cnear = fmin(cnear, 25 * sa * m * (1 - 1e-12));
        fppmin = fmin(fppmin, fpp[i]);
    }
    /* (2) slopes */
    Fat(F5, 5.0); Fat(Fm, 5.0 - HSTEP); Fat(Fp, 5.0 + HSTEP);
    arb_set_d(t, HSTEP);
    arb_sub(SLO, F5, Fm, PREC); arb_div(SLO, SLO, t, PREC);
    arb_sub(SHI, Fp, F5, PREC); arb_div(SHI, SHI, t, PREC);
    if (!arb_is_negative(SHI)) { ok = 0; if (verbose) printf("  sig_hi not negative\n"); }
    lq_g(GLIM, CTX, PREC);
    SLOW = floor(lbd(smin) * 64) / 64;      /* the grid of (3) starts at s_min rounded down to a multiple of 1/64 */
    /* the largest c <= cnear (bisection, 20 steps) for which (3) and (4) hold */
    double worst = 0, lo = 0, hi = cnear;
    int npieces = 0;
    arb_set_d(c, cnear);
    if (ok && far_ok(c, &worst, &npieces)) lo = cnear;
    else if (ok)
    {
        for (int it = 0; it < 20; it++)
        {
            double mid = 0.5 * (lo + hi), wm;
            int np;
            arb_set_d(c, mid);
            if (far_ok(c, &wm, &np)) lo = mid; else hi = mid;
        }
    }
    arb_set_d(cbest, lo);
    if (!(lo > 0)) ok = 0;
    else if (!far_ok(cbest, &worst, &npieces)) ok = 0;
    if (verbose) printf("  cnear=%.6e c=%.6e (F'' >= %.6e on [%g,%g])\n", cnear, lo, fppmin, 5 - ETA, 5 + ETA);
    /* w0^2: r = |a - d| >= r0 = 2 sin(s0/2); |x - x_d|^2 >= (4/5) r^2 - (4/sqrt5) r^3 =: h(r), which increases on
       [0, 0.29], and |x - x_d|^2 >= r^2/5 >= 0.29^2/5 for r >= 0.29 */
    arb_t w0; arb_init(w0);
    {
        arb_t r0, sq5; arb_init(r0); arb_init(sq5);
        arb_mul_2exp_si(t, s0, -1); arb_sin(r0, t, PREC); arb_mul_2exp_si(r0, r0, 1);
        arb_set_ui(sq5, 5); arb_sqrt(sq5, sq5, PREC);
        arb_mul(w0, r0, r0, PREC); arb_mul_ui(w0, w0, 4, PREC); arb_div_ui(w0, w0, 5, PREC);
        arb_pow_ui(t, r0, 3, PREC); arb_mul_ui(t, t, 4, PREC); arb_div(t, t, sq5, PREC); arb_sub(w0, w0, t, PREC);
        /* with r* = the double 0.29 (h increases on [0, 0.298]): r0 <= r* is checked, and w0^2 = min(h(r0), r*^2 / 5)
           is formed in Arb (r*^2 exactly; arb_min encloses the minimum also when the two balls overlap) */
        arb_set_d(t, 0.29); arb_sqr(t, t, PREC); arb_div_ui(t, t, 5, PREC);
        if (!(ubd(r0) <= 0.29)) ok = 0;
        arb_min(w0, w0, t, PREC);
        arb_clear(r0); arb_clear(sq5);
    }
    /* Nallow = Gamma(1/q) min(F5 + (c/2) w0^2, F5 + |sig_hi|) */
    arb_t N1, N2v; arb_init(N1); arb_init(N2v);
    arb_mul(N1, cbest, w0, PREC); arb_mul_2exp_si(N1, N1, -1); arb_add(N1, N1, F5, PREC);
    arb_sub(N2v, F5, SHI, PREC);
    if (lbd(N2v) < lbd(N1)) arb_set(N1, N2v);
    arb_gamma(gam, CTX->alpha, PREC);
    arb_mul(N1, N1, gam, PREC);
    if (!arb_is_finite(N1) || !(lbd(w0) > 0)) ok = 0;
    fp_check();
    printf("RESULT q=%s A=%s s0=%s c=%.6e F5=[%.12f,%.12f] sig=[%.6e,%.6e] Fpp=%.6e w0sq=%.6e worstD=%.3e "
           "pieces=%d Fvals=%d Nallow=%.17g %s\n", argv[1], argv[2], argv[3], lo, lbd(F5), ubd(F5), lbd(SLO),
           ubd(SHI), fppmin, lbd(w0), worst, npieces, NC, ok ? lbd(N1) : 0.0, ok ? "OK" : "FAILED");
    return ok ? 0 : 2;
}
