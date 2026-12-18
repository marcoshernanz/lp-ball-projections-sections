/* cross: the diagonal section against Ball's section, for every n >= 5, on an interval of exponents P.
 *
 * With phi = phi_p and kappa = 1/N = sqrt2 Gamma(1 + 1/p) 2^{1/p} / pi as in bg.c (whose engine this program
 * includes unchanged), the section of B_p^n by d_n^perp, normalized by Ball's section, is
 *
 *     V_n(p) = sqrt(n) kappa(p) W_n(p),   W_n(p) = int_0^oo phi_p(v)^n dv
 *
 * (for odd n the integrand changes sign; for even n, V_n = G(n)). P is cut into NSUB equal pieces E, and for every
 * n >= 5 and every piece E the program shows one of
 *
 *     '+'  V_n > 1 on E,     '-'  V_n < 1 on E,     'd'  V_n' < 0 on E      ('?': none of them was shown).
 *
 * If consecutive closed intervals of these three types cover [a, b], then {p in [a, b] : V_n(p) >= 1} is an initial
 * segment of [a, b] and V_n - 1 has at most one zero in [a, b]: a zero lies in a 'd' interval, and V_n is strictly
 * decreasing on every 'd' interval, so V_n < 1 just after a zero and V_n > 1 just before it, and V_n - 1 cannot return
 * from negative to non-negative values (at the first point after a negative value where V_n = 1, the interval
 * to the left of that point would be of type 'd' and V_n > 1 just before it).
 *
 * n < SB: Taylor models. On every v-cell of bg.c the model of phi^n is the n-fold product of the model of phi at the
 * midpoint (no logarithms, so the cells where phi may vanish are treated like the others). The midpoint sum S_n is a
 * model with exact Taylor coefficients at p_m and rho >= sup_P |S_n^{(5)}| / 5!, so S_n' is enclosed by the derivative
 * of the polynomial and 5 rho |eps|^4. The midpoint errors are (len^3/24) sup |d_v^2 f| for f = phi^n (values) and for
 * f = d_p phi^n = n phi^{n-1} d_p phi (derivatives), with
 *     d_v^2 phi^n = n (n-1) phi^{n-2} phi'^2 + n phi^{n-1} phi'',
 *     d_v^2 d_p phi^n = n (n-1) (n-2) phi^{n-3} phi'^2 B + n (n-1) phi^{n-2} (phi'' B + 2 phi' B') + n phi^{n-1} B'',
 * B = d_p phi, enclosed over cell x P from the tables of phis.c (phi^{(k)} = sum_m T_m eps^m + R with
 * C5 >= sup_P |d_p^5 phi^{(k)}| / 5!, the Lagrange form, so d_p phi^{(k)} lies in sum_m m T_m eps^{m-1} + 5 C5 |eps|^4). Beyond U: int |phi|^n by tail_bound, and
 * |d_p phi^n| <= n B1 |phi|^{n-1}, B1 >= sup |d_p phi| over real v and P (phis_bound). kappa and kappa' come from the
 * closed-form model of 1/N.
 *
 * n >= SB: one bound for all n (and all real s >= SB, with |phi|^s or, for integer s, phi^s). With w_a <= the range of
 * the series lemma (L(w) = log phi(sqrt w) concave on [0, w_a], so phi(v)^s <= e^{-s g v^2}, g = m_2/2), V_a = sqrt(w_a):
 *   L(w) >= -g w - K w^2 on [0, w_a], K = sum_{k >= 2} |l_k| w_a^{k-2} (log-series l_k of bg.c, Cauchy tail);
 *   L_p(w) = d_p L(w) = C_p(w)/C(w) (C(w) = sum (-1)^k m_{2k} w^k / (2k)!, C_p its p-derivative, m_{2k}' =
 *   m_{2k} (psi(1/p) - (2k+1) psi((2k+1)/p)) / p^2) has the series lambda_k = [w^k] C_p/C, lambda_1 = -g', and
 *   L_p(w) <= lambda_1 w + C2 w^2 on [0, w_a], C2 = max(0, lambda_2 + sum_{k >= 3} |lambda_k| w_a^{k-2}) with the Cauchy
 *   tail |lambda_k| <= Mp RS^{-k}, Mp = sup_{|w| <= RS} |C_p| / (1 - delta), sup |C_p| <= sup_{|Im z| <= sqrt RS} |d_p phi|;
 *   theta_a = sup_{v >= V_a} |phi|, J0 = int_{V_a}^oo |phi|^{S0} (S0 = SB/2).
 * Then, with u = s g and nrm = 2 sqrt(u) / sqrt(pi),
 *   nrm W_s >= A0 = 1 - (3/4) K / (g^2 s) - nrm (T0 + theta_a^{s - S0} J0),
 *   nrm d_p W_s <= lambda_1 nrm s M_2 + C2 (3/4) / (g^2 s) + nrm s B1 theta_a^{s - 1 - S0} J0,
 *   1/(2g) (1 - (15/4) K / (g^2 s)) - nrm s T2 <= nrm s M_2 <= 1/(2g),  M_2 = int_0^{V_a} phi^s v^2,
 * T0 = int_{V_a}^oo e^{-u v^2} <= e^{-u w_a} / (2 u V_a), T2 = int_{V_a}^oo v^2 e^{-u v^2} <= e^{-u w_a} (V_a/(2u) +
 * 1/(4 u^2 V_a)) (e^{-x} >= 1 - x on the core, where phi > 0). Every term moves in the right direction as s grows
 * beyond SB (checked: u w_a >= 1, SB log(1/theta_a) >= 1.5), so with kappa' < 0
 *   nrm (kappa' W_s + kappa d_p W_s) <= kappa' A0(SB) + kappa X(SB)   (X the bound for nrm d_p W at SB),
 * and 'd' holds for all s >= SB on E if the right side is negative. Otherwise '+' is tried: V_n >= G(n) -
 * 2 sqrt(n) kappa int_{V_a}^oo |phi|^n >= G(SB) - 2 sqrt(SB) kappa theta_a^{SB - S0} J0 for n >= SB, as G is
 * nondecreasing on [5, oo) (concave and bounded there: bg flat) and sqrt(n) theta_a^n decreases.
 *
 * At p_hi >= 26.3 (> p_0) the program also checks G(oo) = gt(1/p) / 2^{1/2 - 1/p} < 1, gt(a) = 2 Gamma(1 + a)
 * (Gamma(a) / (2 pi Gamma(3 a)))^{1/2} (the limit of the normalized diagonal sections), so V_n(p_hi) <= G(n) < G(oo) < 1
 * for every n >= 5 (G strictly increasing on [5, oo)).
 *
 * Usage: cross p_lo p_hi [SB = 32] [NSUB = 16]. Output: one JSON line.
 */
#define main bg_main
#include "bg.c"
#undef main

#define NSUBMAX 64

/* value and derivative of a Taylor model on the eps-ball E (emax >= sup |eps| on E) */
static void tm_eval_on(arb_t out, const tm_t f, const arb_t E, const mag_t emax)
{
    arb_zero(out);
    for (int m = NE - 1; m >= 0; m--) { arb_mul(out, out, E, PREC); arb_add(out, out, f->c + m, PREC); }
    mag_t t; mag_init(t);
    mag_pow_ui(t, emax, 5); mag_mul(t, t, &f->rho);
    arb_add_error_mag(out, t);
    mag_clear(t);
}

static void tm_deriv_on(arb_t out, const tm_t f, const arb_t E, const mag_t emax)
{
    arb_zero(out);
    for (int m = NE - 1; m >= 1; m--) { arb_mul(out, out, E, PREC); arb_addmul_si(out, f->c + m, m, PREC); }
    mag_t t; mag_init(t);
    mag_pow_ui(t, emax, 4); mag_mul(t, t, &f->rho); mag_mul_ui(t, t, 5);
    arb_add_error_mag(out, t);
    mag_clear(t);
}

static double arb_hi(const arb_t x) { return arb_ub(x); }
static double arb_lo(const arb_t x) { return arb_lb(x); }

/* the pieces of P: E_j as a ball of eps and the exact exponent interval */
static int NSUB;
static arb_struct EJ[NSUBMAX];
static mag_struct EMAX[NSUBMAX];
static arb_struct PJ[NSUBMAX];

static void pieces_init(void)
{
    fmpq_t a, b, d;
    fmpq_init(a); fmpq_init(b); fmpq_init(d);
    arb_t t, pa, pb;
    arb_init(t); arb_init(pa); arb_init(pb);
    fmpq_sub(d, ctx->phi, ctx->plo);
    for (int j = 0; j < NSUB; j++)
    {
        fmpq_mul_si(a, d, j); fmpq_div_fmpz(a, a, (fmpz[]){NSUB}); fmpq_add(a, a, ctx->plo);
        fmpq_mul_si(b, d, j + 1); fmpq_div_fmpz(b, b, (fmpz[]){NSUB}); fmpq_add(b, b, ctx->plo);
        arb_init(PJ + j);
        arb_set_fmpq(pa, a, PREC); arb_set_fmpq(pb, b, PREC);
        arb_union(PJ + j, pa, pb, PREC);
        arb_init(EJ + j);
        arb_sub(EJ + j, PJ + j, ctx->pm, PREC);
        mag_init(EMAX + j);
        arb_sub(pa, pa, ctx->pm, PREC); arb_sub(pb, pb, ctx->pm, PREC);
        arb_get_mag(EMAX + j, pa);                               /* max(|a - p_m|, |b - p_m|) */
        mag_t mb; mag_init(mb); arb_get_mag(mb, pb); mag_max(EMAX + j, EMAX + j, mb); mag_clear(mb);
    }
    fmpq_clear(a); fmpq_clear(b); fmpq_clear(d);
    arb_clear(t); arb_clear(pa); arb_clear(pb);
}

/* ------------------------------------------------------------------ n < SB */

static tm_struct * PHI, * FP;       /* model of phi at the midpoint of each cell; phi^n */
static arb_struct * BE;            /* d_p phi^{(k)}, k = 0, 1, 2, over cell x P: BE[3 i + k] */
static mag_t B1;                   /* sup |d_p phi| over real v and P */

static void cells_init(void)
{
    PHI = malloc(NCELLS * sizeof(tm_struct));
    FP = malloc(NCELLS * sizeof(tm_struct));
    BE = malloc(3 * NCELLS * sizeof(arb_struct));
    arb_ptr T = _arb_vec_init(NE);
    arb_t z, m;
    arb_init(z); arb_init(m);
    for (slong i = 0; i < NCELLS; i++)
    {
        cell_struct * c = CELLS + i;
        tm_init(PHI + i); tm_init(FP + i);
        arb_set_d(m, c->mid);
        if (!phis_eval_real(T, m, 0, ctx, PREC)) die("phis_eval_real");
        for (int j = 0; j < NE; j++) arb_set(PHI[i].c + j, T + j);
        mag_set(&PHI[i].rho, ctx->C5[0]);
        tm_set(FP + i, PHI + i);
        arb_set_d(z, c->mid);
        mag_set_d(arb_radref(z), c->len / 2 * (1 + 1e-12));
        for (int k = 0; k < 3; k++)
        {
            if (!phis_eval_real(T, z, k, ctx, PREC)) die("phis_eval_real");
            tm_t f; tm_init(f);
            for (int j = 0; j < NE; j++) arb_set(f->c + j, T + j);
            mag_set(&f->rho, ctx->C5[k]);
            arb_init(BE + 3 * i + k);
            tm_deriv_on(BE + 3 * i + k, f, EPS, h_mag);
            tm_clear(f);
        }
    }
    arb_clear(z); arb_clear(m);
    _arb_vec_clear(T, NE);
    mag_init(B1);
    phis_bound(B1, 0, 1, 0.0, 1, ctx, PREC);
}

/* advance FP to phi^n (from phi^{n-1}), and return the models: V (value, errors in c_0), S (exact midpoint sum) and
   dE >= |W_n' - S'| on P */
static void wn(int n, tm_t V, tm_t S, mag_t dE)
{
    if (n < 5)
    {
        for (slong i = 0; i < NCELLS; i++) if (n > 1) tm_mul(FP + i, FP + i, PHI + i);
        return;
    }
    tm_zero(S);
    mag_t ev, ed, x;
    mag_init(ev); mag_init(ed); mag_init(x);
    arb_t w, a, t, u, A, A1, A2, P1, P2, P3;
    arb_init(w); arb_init(a); arb_init(t); arb_init(u); arb_init(A); arb_init(A1); arb_init(A2);
    arb_init(P1); arb_init(P2); arb_init(P3);
    for (slong i = 0; i < NCELLS; i++)
    {
        cell_struct * c = CELLS + i;
        if (n > 1) tm_mul(FP + i, FP + i, PHI + i);
        arb_set_d(w, c->len);
        tm_addmul(S, FP + i, w);
        /* enclosures over cell x P */
        arb_set(A, c->e); arb_set(A1, c->e + 1); arb_set(A2, c->e + 2);
        arb_pow_ui(P3, A, n - 3, PREC);           /* phi^{n-3}, phi^{n-2}, phi^{n-1} */
        arb_mul(P2, P3, A, PREC);
        arb_mul(P1, P2, A, PREC);
        /* value: n (n-1) phi^{n-2} phi'^2 + n phi^{n-1} phi'' */
        arb_mul(t, A1, A1, PREC); arb_mul(t, t, P2, PREC); arb_mul_si(t, t, (slong) n * (n - 1), PREC);
        arb_mul(u, P1, A2, PREC); arb_mul_si(u, u, n, PREC); arb_add(t, t, u, PREC);
        arb_get_mag(x, t);
        mag_mul_d(x, x, c->len * c->len * c->len / 24 * (1 + 1e-12));
        mag_add(ev, ev, x);
        /* derivative */
        arb_srcptr B = BE + 3 * i, Bv = BE + 3 * i + 1, Bvv = BE + 3 * i + 2;
        arb_mul(t, A1, A1, PREC); arb_mul(t, t, B, PREC); arb_mul(t, t, P3, PREC);
        arb_mul_si(t, t, (slong) n * (n - 1) * (n - 2), PREC);
        arb_mul(u, A2, B, PREC); arb_mul(a, A1, Bv, PREC); arb_mul_2exp_si(a, a, 1); arb_add(u, u, a, PREC);
        arb_mul(u, u, P2, PREC); arb_mul_si(u, u, (slong) n * (n - 1), PREC); arb_add(t, t, u, PREC);
        arb_mul(u, P1, Bvv, PREC); arb_mul_si(u, u, n, PREC); arb_add(t, t, u, PREC);
        arb_get_mag(x, t);
        mag_mul_d(x, x, c->len * c->len * c->len / 24 * (1 + 1e-12));
        mag_add(ed, ed, x);
    }
    /* beyond U */
    tail_bound(x, KI, n);
    mag_add(ev, ev, x);
    tail_bound(x, KI, n - 1);
    mag_mul(x, x, B1); mag_mul_ui(x, x, n);
    mag_add(ed, ed, x);
    tm_set(V, S);
    tm_add_error(V, ev);
    mag_set(dE, ed);
    mag_clear(ev); mag_clear(ed); mag_clear(x);
    arb_clear(w); arb_clear(a); arb_clear(t); arb_clear(u); arb_clear(A); arb_clear(A1); arb_clear(A2);
    arb_clear(P1); arb_clear(P2); arb_clear(P3);
}

/* ------------------------------------------------------------------ n >= SB */

typedef struct { double B, A0, X, K, C2, l1, g, Td, F0, kp, kplo; } large_t;

/* the bound kappa' A0 + kappa X on piece j (returns it; > 0 or NaN means failure) */
static double large_n(int j, double SB, double wa, double thA, double J0, large_t * out)
{
    slong prec = 160;
    if (!(wa <= SER_WS)) die("large_n: w_a");
    arb_ptr c = _arb_vec_init(KS + 1), cp = _arb_vec_init(KS + 1), l = _arb_vec_init(KS + 1),
            lam = _arb_vec_init(KS + 1);
    arb_t P, t, u, m, g0, ps0, del, ML, Mp, fac, K, C2, x, g, kap, kp, A0, A2lo, A4, Ad, X, nrm, uu, Va, T0, T2, F0,
          Td, B;
    arb_struct * all[] = {P, t, u, m, g0, ps0, del, ML, Mp, fac, K, C2, x, g, kap, kp, A0, A2lo, A4, Ad, X, nrm, uu,
                          Va, T0, T2, F0, Td, B};
    int na = sizeof(all) / sizeof(all[0]);
    for (int i = 0; i < na; i++) arb_init(all[i]);
    arb_set_round(P, PJ + j, prec);
    /* moments and their p-derivatives */
    arb_inv(t, P, prec); arb_gamma(g0, t, prec); arb_digamma(ps0, t, prec);
    arb_zero(del); arb_one(fac);
    for (slong k = 0; k <= KD; k++)
    {
        arb_set_ui(t, 2 * k + 1); arb_div(t, t, P, prec); arb_gamma(m, t, prec); arb_div(m, m, g0, prec);
        if (k > 0) arb_mul_ui(fac, fac, (2 * k - 1) * (2 * k), prec);
        arb_div(u, m, fac, prec);
        if (k <= KS)
        {
            arb_set(c + k, u); if (k & 1) arb_neg(c + k, c + k);
            /* m' = m (psi(1/p) - (2k+1) psi((2k+1)/p)) / p^2 */
            arb_digamma(x, t, prec); arb_mul_ui(x, x, 2 * k + 1, prec); arb_sub(x, ps0, x, prec);
            arb_mul(x, x, c + k, prec); arb_div(x, x, P, prec); arb_div(cp + k, x, P, prec);
        }
        if (k >= 1)
        {
            arb_set_d(t, SER_RS); arb_pow_ui(t, t, k, prec); arb_mul(t, t, u, prec);
            arb_add(del, del, t, prec);
            if (k == KD)
            {
                if (!tail_ratio_ok(P, SER_RS, k, prec)) die("large_n: slow tail");     /* ball arithmetic */
                arb_add(del, del, t, prec);
            }
        }
    }
    arb_get_ubound_arf(arb_midref(t), del, prec); mag_zero(arb_radref(t));
    if (arf_cmp_d(arb_midref(t), 0.95) > 0) die("large_n: delta");
    arb_set(del, t);
    arb_sub_ui(ML, del, 1, prec); arb_neg(ML, ML); arb_log(ML, ML, prec); arb_neg(ML, ML);
    arb_zero(cp);
    _arb_poly_log_series(l, c, KS + 1, KS + 1, prec);
    _arb_poly_div_series(lam, cp, KS + 1, c, KS + 1, KS + 1, prec);
    /* Mp = sup_{|w| <= RS} |C_p| / (1 - delta), |C_p(w)| = |d_p phi(sqrt w)| <= phis_bound(y = sqrt RS) */
    {
        mag_t bp; mag_init(bp);
        phis_bound(bp, 0, 1, nextafter(sqrt(SER_RS), INFINITY), 1, ctx, PREC);
        arb_zero(Mp); arb_add_error_mag(Mp, bp);
        arb_get_ubound_arf(arb_midref(Mp), Mp, prec); mag_zero(arb_radref(Mp));
        arb_sub_ui(t, del, 1, prec); arb_neg(t, t); arb_div(Mp, Mp, t, prec);
        mag_clear(bp);
    }
    /* K and C2 */
    arb_set_d(x, wa); arb_set_d(t, SER_RS); arb_div(x, x, t, prec);
    arb_set_d(t, 0.5);
    if (!arb_le(x, t)) die("large_n: w_a/RS > 1/2");                    /* x = w_a/RS <= 1/2, in ball arithmetic */
    arb_abs(K, l + 2);
    arb_set(C2, lam + 2);
    for (slong k = 3; k <= KS; k++)
    {
        arb_set_d(u, wa); arb_pow_ui(u, u, k - 2, prec);
        arb_abs(t, l + k); arb_mul(t, t, u, prec); arb_add(K, K, t, prec);
        arb_abs(t, lam + k); arb_mul(t, t, u, prec); arb_add(C2, C2, t, prec);
    }
    /* tails k > KS: sum_{k > KS} x^{k-2} <= 2 x^{KS-1} (x <= 1/2) */
    arb_pow_ui(u, x, KS - 1, prec); arb_mul_2exp_si(u, u, 1);
    arb_set_d(t, SER_RS); arb_mul(t, t, t, prec); arb_div(u, u, t, prec);
    arb_mul(t, u, ML, prec); arb_add(K, K, t, prec);
    arb_mul(t, u, Mp, prec); arb_add(C2, C2, t, prec);
    if (arb_ub(C2) < 0) arb_zero(C2);
    else { arb_get_ubound_arf(arb_midref(C2), C2, prec); mag_zero(arb_radref(C2)); }
    arb_neg(g, l + 1);
    /* kappa, kappa' on the piece */
    tm_eval_on(kap, NINV, EJ + j, EMAX + j);
    tm_deriv_on(kp, NINV, EJ + j, EMAX + j);
    if (!arb_is_negative(kp)) { out->B = NAN; goto done; }
    /* u = SB g, nrm = 2 sqrt(u / pi) */
    arb_mul_d(uu, g, SB, prec);
    arb_const_pi(t, prec); arb_div(nrm, uu, t, prec); arb_sqrt(nrm, nrm, prec); arb_mul_2exp_si(nrm, nrm, 1);
    arb_set_d(Va, wa); arb_sqrt(Va, Va, prec);
    arb_mul_d(t, uu, wa, prec);
    if (!(arb_lb(t) >= 1)) die("large_n: u w_a < 1");
    arb_neg(t, t); arb_exp(t, t, prec);                                  /* e^{-u w_a} */
    arb_mul(u, uu, Va, prec); arb_mul_2exp_si(u, u, 1); arb_div(T0, t, u, prec);
    arb_div(u, Va, uu, prec); arb_mul_2exp_si(u, u, -1);
    arb_mul(x, uu, uu, prec); arb_mul(x, x, Va, prec); arb_mul_2exp_si(x, x, 2); arb_inv(x, x, prec);
    arb_add(u, u, x, prec); arb_mul(T2, t, u, prec);
    /* F0 = theta^{SB - S0} J0, Td = SB B1 theta^{SB - 1 - S0} J0, S0 = SB/2 */
    {
        double S0 = SB / 2;
        arb_set_d(t, thA); arb_log(t, t, prec);
        arb_mul_d(u, t, SB - S0, prec); arb_exp(u, u, prec); arb_mul_d(F0, u, J0, prec);
        arb_mul_d(u, t, SB - 1 - S0, prec); arb_exp(u, u, prec);
        arb_mul_d(Td, u, J0, prec); arb_mul_d(Td, Td, SB, prec);
        arb_zero(t); arb_add_error_mag(t, B1); arb_get_ubound_arf(arb_midref(t), t, prec); mag_zero(arb_radref(t));
        arb_mul(Td, Td, t, prec);
    }
    /* K / (g^2 SB) */
    arb_mul(x, g, g, prec); arb_mul_d(x, x, SB, prec); arb_div(x, K, x, prec);
    /* A0 = 1 - (3/4) x - nrm (T0 + F0) */
    arb_mul_d(A0, x, -0.75, prec); arb_add_ui(A0, A0, 1, prec);
    arb_add(t, T0, F0, prec); arb_mul(t, t, nrm, prec); arb_sub(A0, A0, t, prec);
    if (!arb_is_positive(A0)) die("large_n: A0");
    /* A2lo = (1 - (15/4) x) / (2 g) - nrm SB T2;  A2hi = 1/(2g) */
    arb_mul_d(A2lo, x, -3.75, prec); arb_add_ui(A2lo, A2lo, 1, prec); arb_div(A2lo, A2lo, g, prec);
    arb_mul_2exp_si(A2lo, A2lo, -1);
    arb_mul(t, nrm, T2, prec); arb_mul_d(t, t, SB, prec); arb_sub(A2lo, A2lo, t, prec);
    /* A4 = (3/4) / (g^2 SB), Ad = nrm Td */
    arb_mul(A4, g, g, prec); arb_mul_d(A4, A4, SB, prec); arb_inv(A4, A4, prec); arb_mul_d(A4, A4, 0.75, prec);
    arb_mul(Ad, nrm, Td, prec);
    /* X = lambda_1 (A2lo or A2hi) + C2 A4 + Ad, upper bound */
    {
        double l1hi = arb_ub(lam + 1);
        arb_t l1; arb_init(l1);
        arb_set_d(l1, l1hi);
        if (l1hi <= 0) arb_mul(X, l1, A2lo, prec);
        else { arb_inv(t, g, prec); arb_mul_2exp_si(t, t, -1); arb_mul(X, l1, t, prec); }
        arb_clear(l1);
    }
    arb_mul(t, C2, A4, prec); arb_add(X, X, t, prec);
    arb_add(X, X, Ad, prec);
    arb_get_ubound_arf(arb_midref(X), X, prec); mag_zero(arb_radref(X));
    /* B = kappa' A0 + kappa X (upper bound) */
    arb_mul(B, kp, A0, prec);
    if (arf_sgn(arb_midref(X)) <= 0)
    {
        arb_get_lbound_arf(arb_midref(t), kap, prec); mag_zero(arb_radref(t));
        arb_mul(t, t, X, prec);
    }
    else
    {
        arb_get_ubound_arf(arb_midref(t), kap, prec); mag_zero(arb_radref(t));
        arb_mul(t, t, X, prec);
    }
    arb_add(B, B, t, prec);
    out->B = arb_ub(B);
    out->A0 = arb_lb(A0); out->X = arb_ub(X); out->K = arb_ub(K); out->C2 = arb_ub(C2); out->l1 = arb_ub(lam + 1);
    out->g = arb_lb(g); out->Td = arb_ub(Td); out->F0 = arb_ub(F0); out->kp = arb_ub(kp); out->kplo = arb_lb(kp);
done:
    _arb_vec_clear(c, KS + 1); _arb_vec_clear(cp, KS + 1); _arb_vec_clear(l, KS + 1); _arb_vec_clear(lam, KS + 1);
    for (int i = 0; i < na; i++) arb_clear(all[i]);
    return out->B;
}

/* ------------------------------------------------------------------ main */

int main(int argc, char ** argv)
{
    if (argc < 3) die("usage: cross p_lo p_hi [SB] [NSUB]");
    int SB = argc > 3 ? atoi(argv[3]) : 32;
    NSUB = argc > 4 ? atoi(argv[4]) : 16;
    if (NSUB < 1 || NSUB > NSUBMAX || SB < 8) die("SB, NSUB");
    clock_t t0 = clock();
    setup(argv[1], argv[2]);
    norm_init();
    pieces_init();
    double tset = (double) (clock() - t0) / CLOCKS_PER_SEC;
    /* the series lemma (as in bg flat) */
    double rs[] = {3.0, 2.5, 2.1, 1.7};
    for (int i = 0; i < 4 && VS == 0; i++)
    {
        double ws = rs[i] * 0.33 < 1.0 ? rs[i] * 0.33 : 1.0;
        if (series_lemma(ws, rs[i])) { VS = sqrt(ws) * (1 - 1e-12); SER_RS = rs[i]; SER_WS = ws; }
    }
    if (VS == 0) die("series lemma failed");
    cells_init();
    fp_check();
    printf("{\"p\": [\"%s\", \"%s\"], \"SB\": %d, \"nsub\": %d, \"B1\": %.6e, \"small\": {", argv[1], argv[2], SB, NSUB,
           mag_get_d(B1));
    /* n < SB */
    tm_t V, S;
    tm_init(V); tm_init(S);
    mag_t dE;
    mag_init(dE);
    arb_t kap, kp, W, Wd, val, der, rn, t;
    arb_init(kap); arb_init(kp); arb_init(W); arb_init(Wd); arb_init(val); arb_init(der); arb_init(rn); arb_init(t);
    int nbad = 0;
    double dworst = -1e300;          /* largest relative bound der/V over the 'd' pieces */
    for (int n = 2; n < SB; n++)
    {
        wn(n, V, S, dE);
        if (n < 5) continue;
        char cls[NSUBMAX + 1];
        double vlo[NSUBMAX], vhi[NSUBMAX], dhi[NSUBMAX];
        arb_set_ui(rn, n); arb_sqrt(rn, rn, PREC);
        for (int j = 0; j < NSUB; j++)
        {
            tm_eval_on(kap, NINV, EJ + j, EMAX + j);
            tm_deriv_on(kp, NINV, EJ + j, EMAX + j);
            tm_eval_on(W, V, EJ + j, EMAX + j);
            tm_deriv_on(Wd, S, EJ + j, EMAX + j);
            arb_add_error_mag(Wd, dE);
            arb_mul(val, kap, W, PREC); arb_mul(val, val, rn, PREC);
            arb_mul(der, kp, W, PREC); arb_mul(t, kap, Wd, PREC); arb_add(der, der, t, PREC); arb_mul(der, der, rn, PREC);
            arb_sub_ui(t, val, 1, PREC);
            vlo[j] = arb_lo(t); vhi[j] = arb_hi(t); dhi[j] = arb_hi(der);
            cls[j] = vlo[j] > 0 ? '+' : vhi[j] < 0 ? '-' : dhi[j] < 0 ? 'd' : '?';
            if (cls[j] == '?') nbad++;
            if (cls[j] == 'd' && dhi[j] / (1 + vhi[j]) > dworst) dworst = dhi[j] / (1 + vhi[j]);
        }
        cls[NSUB] = 0;
        printf("%s\"%d\": {\"cls\": \"%s\"", n > 5 ? ", " : "", n, cls);
        /* the pieces that are not '+' or '-': value and derivative bounds */
        int any = 0;
        for (int j = 0; j < NSUB; j++)
            if (cls[j] != '+' && cls[j] != '-')
            {
                printf("%s[%d, %.6e, %.6e, %.6e]", any ? ", " : ", \"open\": [", j, vlo[j], vhi[j], dhi[j]);
                any = 1;
            }
        if (any) printf("]");
        printf("}");
    }
    printf("}, \"small_bad\": %d, \"dworst\": %.6e", nbad, dworst);
    /* n >= SB */
    {
        /* Va_lo < sqrt(w_a): every cell that meets [sqrt(w_a), oo) enters theta_a and J0 (wa is any double <= SER_WS:
           1 rounding against 1e-12; Va_lo has 2 roundings against 1e-15); S0, SB - S0, SB - 1 - S0, 2 J0 are exact */
        double wa = fmin(SER_WS, 0.4 * SER_RS) * (1 - 1e-12), Va_lo = sqrt(wa) * (1 - 1e-15), thA = 0, S0 = SB / 2.0;
        mag_t m, x, J;
        mag_init(m); mag_init(x); mag_init(J);
        for (slong i = 0; i < NCELLS; i++)
        {
            cell_struct * c = CELLS + i;
            if (c->mid + c->len / 2 <= Va_lo) continue;
            arb_get_mag(m, c->e);
            if (mag_get_d(m) > thA) thA = mag_get_d(m);
            /* J0: len sup |phi|^{S0} */
            if (mag_cmp_2exp_si(m, 0) > 0) mag_one(m);
            arb_zero(t); arb_add_error_mag(t, m); arb_get_ubound_arf(arb_midref(t), t, PREC); mag_zero(arb_radref(t));
            arb_set_d(W, S0); arb_pow(t, t, W, PREC);
            arb_get_mag(x, t); mag_mul_d(x, x, c->len * (1 + 1e-12)); mag_add(J, J, x);
        }
        arb_set_d(t, UMAX);
        phis_envelope(m, 0, t, ctx, PREC);
        if (mag_get_d(m) > thA) thA = mag_get_d(m);
        tail_bound(x, KI, S0);
        mag_add(J, J, x);
        double J0 = mag_get_d(J);
        if (!(thA < 1)) die("theta_a >= 1");
        /* SB log(1/theta_a) >= 3/2: used by the lemma ('d') and by the '+' bound (sqrt(n) theta_a^n decreases) */
        arb_set_d(t, thA); arb_log(t, t, PREC); arb_mul_si(t, t, SB, PREC);
        if (!(arb_ub(t) <= -1.5)) die("SB log(1/theta_a) < 3/2");
        /* G(SB) */
        tm_t GS; tm_init(GS);
        integral(GS, KI, SB);
        printf(", \"large\": {\"wa\": %.6e, \"theta_a\": %.6e, \"J0\": %.6e, \"pieces\": [", wa, thA, J0);
        char lcls[NSUBMAX + 1];
        double lworst = -1e300;
        for (int j = 0; j < NSUB; j++)
        {
            large_t L = {0};
            double Bj = large_n(j, SB, wa, thA, J0, &L);
            /* '+': G(SB) - 2 sqrt(SB) kappa theta^{SB - S0} J0 > 1 */
            tm_eval_on(kap, NINV, EJ + j, EMAX + j);
            tm_eval_on(W, GS, EJ + j, EMAX + j);
            arb_set_d(rn, SB); arb_sqrt(rn, rn, PREC);
            arb_mul(val, kap, W, PREC); arb_mul(val, val, rn, PREC);
            arb_set_d(t, thA); arb_log(t, t, PREC); arb_mul_d(t, t, SB - S0, PREC); arb_exp(t, t, PREC);
            arb_mul_d(t, t, 2 * J0, PREC); arb_mul(t, t, rn, PREC); arb_mul(t, t, kap, PREC);
            arb_sub(val, val, t, PREC); arb_sub_ui(val, val, 1, PREC);
            double glo = arb_lo(val);
            lcls[j] = glo > 0 ? '+' : (Bj < 0 ? 'd' : '?');
            if (lcls[j] == '?') nbad++;
            if (lcls[j] == 'd') { double r = Bj / (-L.kplo); if (r > lworst) lworst = r; }   /* <= B / |kappa'| */
            printf("%s[%d, %.6e, %.6e, %.4e, %.4e, %.4e, %.4e, %.4e]", j ? ", " : "", j, glo, Bj, L.A0, L.X, L.K, L.C2,
                   L.l1);
        }
        lcls[NSUB] = 0;
        printf("], \"cls\": \"%s\", \"worst_rel\": %.6e}", lcls, lworst);
        tm_clear(GS);
        mag_clear(m); mag_clear(x); mag_clear(J);
    }
    /* at the top: G(oo) < 1 */
    {
        arb_t p, a, gt, r;
        arb_init(p); arb_init(a); arb_init(gt); arb_init(r);
        arb_set_fmpq(p, ctx->phi, PREC);
        arb_inv(a, p, PREC);
        arb_mul_ui(t, a, 3, PREC); arb_gamma(t, t, PREC); arb_const_pi(r, PREC); arb_mul(t, t, r, PREC);
        arb_mul_2exp_si(t, t, 1);
        arb_gamma(gt, a, PREC); arb_div(gt, gt, t, PREC); arb_sqrt(gt, gt, PREC);
        arb_add_ui(t, a, 1, PREC); arb_gamma(t, t, PREC); arb_mul(gt, gt, t, PREC); arb_mul_2exp_si(gt, gt, 1);
        arb_set_d(t, 0.5); arb_sub(t, t, a, PREC); arb_set_ui(r, 2); arb_pow(t, r, t, PREC);
        arb_div(gt, gt, t, PREC);
        printf(", \"Ginf_at_phi\": [%.10e, %.10e]", arb_lo(gt), arb_hi(gt));
        arb_clear(p); arb_clear(a); arb_clear(gt); arb_clear(r);
    }
    fp_check();
    printf(", \"bad\": %d, \"t_setup\": %.1f, \"t\": %.1f}\n", nbad, tset, (double) (clock() - t0) / CLOCKS_PER_SEC);
    return 0;
}
