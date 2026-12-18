/* bg: Ball's function for the sections of B_p^n, for all p in an interval of exponents P = [p_lo, p_hi].
 *
 * With phi = phi_p the characteristic function of the density e^{-|z|^p} / (2 Gamma(1 + 1/p)) (phis.h),
 *
 *     G(s) = sqrt(s) I(s) / N,   I(s) = int_0^oo |phi(v)|^s dv,   N = sqrt2 I(2),
 *
 * so G(2) = 1 (Ball's section) and, for a unit vector a with x_j = a_j^2 > 0, Ball's inequality reads
 * vol(B_p^n ∩ a^perp) / vol(B_p^n ∩ (e_1 + e_2)^perp) <= sum_j x_j G(1/x_j). G does not change if phi(v) is replaced by
 * phi(cv), and its derivatives in s are integrals without cancellation (N1 = N2 = 0 for a Gaussian):
 *
 *     G'(s)  =  sqrt(s) J(s) / N,   J(s) = int_0^oo |phi|^{s-2} phi N2 dv,         N2 = phi log|phi| - v phi'/2,
 *     G''(s) = -sqrt(s) Q(s) / N,   Q(s) = int_0^oo |phi|^{s-2} [N1/(4s) - N2^2] dv,
 *                                    N1 = v phi phi' - v^2 (phi phi'' - phi'^2).
 *
 * Taylor models. Every quantity is a function of p in P, represented by its Taylor coefficients c_0..c_4 at p_m in
 * eps = p - p_m (balls) and a bound rho >= sup_P |f^{(5)}| / 5! (Lagrange), so f(p_m + eps) = sum c_m eps^m + r,
 * |r| <= rho |eps|^5. Sums, products and compositions with log, exp and powers are exact on the coefficients; the
 * remainders come from the bounds sigma_k >= sup_P |f^{(k)}| / k! (Taylor expansion of f^{(k)} around p_m) by the
 * majorant rule: (F o f)^{(5)} / 5! <= sum_{j <= 5} (sup|F^{(j)}| / j!) [t^5] (sum_k sigma_k t^k)^j.
 * Quadrature and tail errors depend on p; here they only enter the values (radius of c_0), so the models below are
 * used for values over P, not for derivatives in p.
 *
 * Integrals. Composite midpoint rule on v-cells: [0, 2^-13], 16 cells in each [2^{-j-1}, 2^{-j}] (j = 12..1), cells
 * of length 1/64 on [1/2, U], halved where the enclosure of phi over the cell and P contains 0 (down to 2^-14); the
 * node values are Taylor models (phis_eval_real at the exact midpoint); the error of a cell is at most
 * (len^3/24) sup |f''|, with f'' enclosed over cell x P in interval arithmetic from enclosures of phi..phi''' and
 * |phi''''| <= E X^4; a cell where phi may vanish contributes [-len sup|f|, len sup|f|] (with t^s |log t|^k <=
 * its maximum on [0, sup|phi|]); beyond U the envelopes of phis.h on dyadic shells and, beyond V0, the bound
 * |phi^{(k)}(v)| <= 2 A_k v^{-(k + p_lo + 1)}.
 *
 * Usage:
 *   bg G p_lo p_hi s1 [s2 ...]   Taylor models of G, G', G'' at the given s (for validation)
 *   bg flat p_lo p_hi            the flat region for every n: the series lemma (N1 > 0 on [0, VS]); Q > 0 on s-cells of
 *                                [s_q, SMID] (concavity of G); G and G' at N = 5..10; G <= l_N (the tangent at N) on
 *                                s-cells of [s_F(N), s_q]; D_5, D_7, D_9, theta and int_{phi<0} phi^2; the odd check
 *                                near the diagonal for N = 5, 7, 9 (x_F(N)) and the constants for odd N >= 11
 * Exponents are rationals ("26/5"); s values are decimals. Output: one JSON line.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <flint/arb_hypgeom.h>
#include <flint/arb_poly.h>
#include "phis.h"

#define NE PHIS_NE
static slong PREC = 96;

static void die(const char * s) { fprintf(stderr, "bg: %s\n", s); exit(2); }

/* The doubles exchanged with the driver (secn.py) are written in hexadecimal: the driver passes float.hex() strings,
   read here by strtod, and the doubles it reads back are printed with %a. Both conversions are exact by the C
   standard (C11 7.22.1.3: a hexadecimal subject sequence is correctly rounded, so a representable value is read
   exactly; 7.21.6.1: %a without a precision prints the exact value), so no decimal conversion of the C library is
   relied on. An argument that is not in hexadecimal is refused. */
static double hex_arg(const char * s)
{
    const char * t = s + (s[0] == '-');
    char * end;
    if (!(t[0] == '0' && (t[1] == 'x' || t[1] == 'X'))) die("an argument is not a hexadecimal double");
    double d = strtod(s, &end);
    if (end == s || *end != 0 || !isfinite(d)) die("an argument is not a hexadecimal double");
    return d;
}

/* r = x d (d a double, exact) */
static void arb_mul_d(arb_t r, const arb_t x, double d, slong prec)
{
    arb_t t;
    arb_init(t);
    arb_set_d(t, d);
    arb_mul(r, x, t, prec);
    arb_clear(t);
}

/* r = x d (rounded up), d >= 0 */
static void mag_mul_d(mag_t r, const mag_t x, double d)
{
    mag_t t;
    mag_init(t);
    mag_set_d(t, d);
    mag_mul(r, x, t);
    mag_clear(t);
}

static phis_ctx_t ctx;
static mag_t h_mag;          /* half-width of P */
static arb_t EPS;            /* the ball [-h, h] */

/* ------------------------------------------------------------------ Taylor models */

typedef struct { arb_struct c[NE]; mag_struct rho; } tm_struct;
typedef tm_struct tm_t[1];

static void tm_init(tm_t f) { for (int m = 0; m < NE; m++) arb_init(f->c + m); mag_init(&f->rho); }
static void tm_clear(tm_t f) { for (int m = 0; m < NE; m++) arb_clear(f->c + m); mag_clear(&f->rho); }
static void tm_set(tm_t r, const tm_t f) { for (int m = 0; m < NE; m++) arb_set(r->c + m, f->c + m); mag_set(&r->rho, &f->rho); }
static void tm_zero(tm_t r) { for (int m = 0; m < NE; m++) arb_zero(r->c + m); mag_zero(&r->rho); }

static void tm_add(tm_t r, const tm_t f, const tm_t g)
{
    for (int m = 0; m < NE; m++) arb_add(r->c + m, f->c + m, g->c + m, PREC);
    mag_add(&r->rho, &f->rho, &g->rho);
}

static void tm_sub(tm_t r, const tm_t f, const tm_t g)
{
    for (int m = 0; m < NE; m++) arb_sub(r->c + m, f->c + m, g->c + m, PREC);
    mag_add(&r->rho, &f->rho, &g->rho);
}

static void tm_scale(tm_t r, const tm_t f, const arb_t a)
{
    mag_t t;
    mag_init(t);
    arb_get_mag(t, a);
    for (int m = 0; m < NE; m++) arb_mul(r->c + m, f->c + m, a, PREC);
    mag_mul(&r->rho, &f->rho, t);
    mag_clear(t);
}

/* r += a f (a a ball) */
static void tm_addmul(tm_t r, const tm_t f, const arb_t a)
{
    tm_t t;
    tm_init(t);
    tm_scale(t, f, a);
    tm_add(r, r, t);
    tm_clear(t);
}

/* sigma[k] >= sup_P |f^{(k)}| / k!, k <= 5 */
static void tm_sig(mag_ptr sig, const tm_t f)
{
    static const int BIN[6][6] = {{1}, {1, 1}, {1, 2, 1}, {1, 3, 3, 1}, {1, 4, 6, 4, 1}, {1, 5, 10, 10, 5, 1}};
    mag_t t, hp;
    mag_init(t); mag_init(hp);
    for (int k = 0; k < NE; k++)
    {
        mag_zero(sig + k);
        mag_one(hp);
        for (int m = k; m < NE; m++)
        {
            arb_get_mag(t, f->c + m);
            mag_mul(t, t, hp);
            mag_mul_ui(t, t, BIN[m][k]);
            mag_add(sig + k, sig + k, t);
            mag_mul(hp, hp, h_mag);
        }
        mag_mul(t, &f->rho, hp);
        mag_mul_ui(t, t, BIN[5][k]);
        mag_add(sig + k, sig + k, t);
    }
    mag_set(sig + 5, &f->rho);
    mag_clear(t); mag_clear(hp);
}

/* enclosure of f over P */
static void tm_range(arb_t out, const tm_t f)
{
    arb_t e;
    arb_init(e);
    arb_zero(out);
    for (int m = NE - 1; m >= 0; m--)        /* Horner in the ball eps */
    {
        arb_mul(out, out, EPS, PREC);
        arb_add(out, out, f->c + m, PREC);
    }
    mag_t t;
    mag_init(t);
    mag_pow_ui(t, h_mag, 5);
    mag_mul(t, t, &f->rho);
    arb_add_error_mag(out, t);
    mag_clear(t);
    arb_clear(e);
}

/* truncated product of coefficient vectors (degree < NE) */
static void poly_mul(arb_ptr c, arb_srcptr a, arb_srcptr b)
{
    arb_ptr t = _arb_vec_init(NE);
    for (int i = 0; i < NE; i++)
        for (int j = 0; i + j < NE; j++) arb_addmul(t + i + j, a + i, b + j, PREC);
    _arb_vec_set(c, t, NE);
    _arb_vec_clear(t, NE);
}

static void tm_mul(tm_t r, const tm_t f, const tm_t g)
{
    mag_struct sf[6], sg[6];
    for (int k = 0; k < 6; k++) { mag_init(sf + k); mag_init(sg + k); }
    tm_sig(sf, f);
    tm_sig(sg, g);
    mag_t rho, t;
    mag_init(rho); mag_init(t);
    for (int i = 0; i <= 5; i++)
    {
        mag_mul(t, sf + i, sg + 5 - i);
        mag_add(rho, rho, t);
    }
    arb_struct a[NE], b[NE];
    for (int m = 0; m < NE; m++) { a[m] = f->c[m]; b[m] = g->c[m]; }   /* shallow copies, read only */
    arb_ptr c = _arb_vec_init(NE);
    poly_mul(c, a, b);
    for (int m = 0; m < NE; m++) arb_swap(r->c + m, c + m);
    mag_swap(&r->rho, rho);
    _arb_vec_clear(c, NE);
    mag_clear(rho); mag_clear(t);
    for (int k = 0; k < 6; k++) { mag_clear(sf + k); mag_clear(sg + k); }
}

/* r = F(f): Fd[j] = F^{(j)}(c_0)/j! (j <= 4, balls), M[j] >= sup over the range of f of |F^{(j)}|/j! (j = 1..5) */
static void tm_compose(tm_t r, const tm_t f, arb_srcptr Fd, mag_srcptr M)
{
    /* coefficients: sum_j Fd[j] delta^j, delta = sum_{m >= 1} c_m eps^m */
    arb_ptr d = _arb_vec_init(NE), pw = _arb_vec_init(NE), out = _arb_vec_init(NE);
    for (int m = 1; m < NE; m++) arb_set(d + m, f->c + m);
    arb_one(pw);
    arb_set(out, Fd);
    for (int j = 1; j < NE; j++)
    {
        poly_mul(pw, pw, d);
        for (int m = 0; m < NE; m++) arb_addmul(out + m, pw + m, Fd + j, PREC);
    }
    /* remainder: sum_{j=1}^5 M[j] [t^5] (sum_{k=1}^5 sigma_k t^k)^j, with mags */
    mag_struct sg[6], q[6], qn[6];
    for (int k = 0; k < 6; k++) { mag_init(sg + k); mag_init(q + k); mag_init(qn + k); }
    tm_sig(sg, f);
    mag_t rho, t;
    mag_init(rho); mag_init(t);
    for (int k = 0; k < 6; k++) mag_zero(q + k);
    mag_one(q + 0);                                       /* q = (sum sigma_k t^k)^j, truncated at t^5 */
    for (int j = 1; j <= 5; j++)
    {
        for (int k = 0; k < 6; k++) mag_zero(qn + k);
        for (int a = 0; a < 6; a++)
            for (int b = 1; a + b < 6; b++)
            {
                mag_mul(t, q + a, sg + b);
                mag_add(qn + a + b, qn + a + b, t);
            }
        for (int k = 0; k < 6; k++) mag_set(q + k, qn + k);
        mag_mul(t, M + j, q + 5);
        mag_add(rho, rho, t);
    }
    for (int m = 0; m < NE; m++) arb_swap(r->c + m, out + m);
    mag_swap(&r->rho, rho);
    for (int k = 0; k < 6; k++) { mag_clear(sg + k); mag_clear(q + k); mag_clear(qn + k); }
    mag_clear(rho); mag_clear(t);
    _arb_vec_clear(d, NE); _arb_vec_clear(pw, NE); _arb_vec_clear(out, NE);
}

/* r = log|f|; returns 0 if f may vanish on P */
static int tm_log_abs(tm_t r, const tm_t f)
{
    arb_t R, c0;
    arb_init(R); arb_init(c0);
    tm_range(R, f);
    int ok = !arb_contains_zero(R);
    if (ok)
    {
        arb_ptr Fd = _arb_vec_init(NE);
        mag_struct M[6];
        for (int j = 0; j < 6; j++) mag_init(M + j);
        arb_abs(c0, f->c);
        arb_log(Fd, c0, PREC);
        arb_t y, t;
        arb_init(y); arb_init(t);
        arb_set(y, f->c);                                  /* F(y) = log|y|: F^{(j)}/j! = (-1)^{j-1} / (j y^j) */
        for (int j = 1; j < NE; j++)
        {
            arb_pow_ui(t, y, j, PREC);
            arb_mul_si(t, t, j, PREC);
            arb_inv(Fd + j, t, PREC);
            if (!(j & 1)) arb_neg(Fd + j, Fd + j);
        }
        mag_t ymin;
        mag_init(ymin);
        arb_get_mag_lower(ymin, R);
        for (int j = 1; j <= 5; j++)                       /* sup |F^{(j)}|/j! = 1/(j ymin^j) */
        {
            mag_t u;
            mag_init(u);
            mag_pow_ui_lower(u, ymin, j);
            mag_mul_ui_lower(u, u, j);
            mag_one(M + j);
            mag_div(M + j, M + j, u);
            mag_clear(u);
        }
        tm_compose(r, f, Fd, M);
        mag_clear(ymin);
        arb_clear(y); arb_clear(t);
        for (int j = 0; j < 6; j++) mag_clear(M + j);
        _arb_vec_clear(Fd, NE);
    }
    arb_clear(R); arb_clear(c0);
    return ok;
}

static void tm_exp(tm_t r, const tm_t f)
{
    arb_t R, e, t;
    arb_init(R); arb_init(e); arb_init(t);
    tm_range(R, f);
    arb_ptr Fd = _arb_vec_init(NE);
    mag_struct M[6];
    for (int j = 0; j < 6; j++) mag_init(M + j);
    arb_exp(e, f->c, PREC);
    for (int j = 0; j < NE; j++)                           /* e^{c0} / j! */
    {
        arb_fac_ui(t, j, PREC);
        arb_div(Fd + j, e, t, PREC);
    }
    arb_exp(t, R, PREC);
    mag_t emax, u;
    mag_init(emax); mag_init(u);
    arb_get_mag(emax, t);
    for (int j = 1; j <= 5; j++)
    {
        mag_set_ui_lower(u, j == 1 ? 1 : j == 2 ? 2 : j == 3 ? 6 : j == 4 ? 24 : 120);
        mag_div(M + j, emax, u);
    }
    tm_compose(r, f, Fd, M);
    mag_clear(emax); mag_clear(u);
    for (int j = 0; j < 6; j++) mag_clear(M + j);
    _arb_vec_clear(Fd, NE);
    arb_clear(R); arb_clear(e); arb_clear(t);
}

/* add a value error (radius of c_0) */
static void tm_add_error(tm_t f, const mag_t e) { arb_add_error_mag(f->c, e); }

/* ------------------------------------------------------------------ the grid of v-cells */

typedef struct
{
    double mid, len;
    int zero;                   /* phi may vanish on the cell (crude treatment) */
    tm_struct phi[3];           /* Taylor models of phi, phi', phi'' at mid (if !zero) */
    tm_struct L, N1, N2;        /* log|phi|, N1, N2 at mid (if !zero) */
    arb_struct e[4];            /* enclosures of phi^{(k)}, k <= 3, over cell x P */
} cell_struct;

static cell_struct * CELLS;
static slong NCELLS, CAP;
static mag_t MOM4;              /* >= E X^4 over P (bound for |phi''''|) */
static double UMAX;

/* enclosure of phi^{(k)}(z; p) over the ball z and P */
static void phi_encl(arb_t out, const arb_t z, int k)
{
    arb_ptr T = _arb_vec_init(NE);
    if (!phis_eval_real(T, z, k, ctx, PREC)) die("phis_eval_real");
    tm_t f;
    tm_init(f);
    for (int m = 0; m < NE; m++) arb_set(f->c + m, T + m);
    mag_set(&f->rho, ctx->C5[k]);
    tm_range(out, f);
    tm_clear(f);
    _arb_vec_clear(T, NE);
}

static void cell_add(double a, double b, int depth)
{
    arb_t z, e;
    arb_init(z); arb_init(e);
    arb_set_d(z, (a + b) / 2);
    mag_set_d(arb_radref(z), (b - a) / 2 * (1 + 1e-12));
    phi_encl(e, z, 0);
    int z0 = arb_contains_zero(e);
    mag_t me;
    mag_init(me);
    arb_get_mag(me, e);
    int split = z0 && depth < 8 && b - a > 1.0 / 16384 && mag_cmp_2exp_si(me, -20) > 0;
    mag_clear(me);
    if (split)
    {
        cell_add(a, (a + b) / 2, depth + 1);
        cell_add((a + b) / 2, b, depth + 1);
        arb_clear(z); arb_clear(e);
        return;
    }
    if (NCELLS == CAP)
    {
        CAP = CAP ? 2 * CAP : 4096;
        CELLS = realloc(CELLS, CAP * sizeof(cell_struct));
    }
    cell_struct * c = CELLS + NCELLS++;
    c->mid = (a + b) / 2;
    c->len = b - a;
    for (int k = 0; k < 4; k++)
    {
        arb_init(c->e + k);
        if (k == 0) arb_set(c->e, e);
        else phi_encl(c->e + k, z, k);
    }
    for (int k = 0; k < 3; k++) tm_init(c->phi + k);
    tm_init(&c->L); tm_init(&c->N1); tm_init(&c->N2);
    c->zero = z0;
    if (!z0)
    {
        arb_t m;
        arb_init(m);
        arb_set_d(m, c->mid);
        for (int k = 0; k < 3; k++)
        {
            arb_ptr T = _arb_vec_init(NE);
            if (!phis_eval_real(T, m, k, ctx, PREC)) die("phis_eval_real");
            for (int j = 0; j < NE; j++) arb_set(c->phi[k].c + j, T + j);
            mag_set(&c->phi[k].rho, ctx->C5[k]);
            _arb_vec_clear(T, NE);
        }
        /* crude treatment where the variation of phi over P is not small against |phi| (the remainders of log|phi|
           would be large) */
        arb_t R;
        mag_t lo, rr;
        arb_init(R); mag_init(lo); mag_init(rr);
        tm_range(R, c->phi);
        arb_get_mag_lower(lo, R);
        mag_set(rr, arb_radref(R));
        mag_mul_2exp_si(rr, rr, 3);
        int crude = mag_cmp(rr, lo) > 0;
        arb_clear(R); mag_clear(lo); mag_clear(rr);
        if (crude || !tm_log_abs(&c->L, c->phi)) c->zero = 1;
        else
        {
            /* N2 = phi L - v phi'/2;  N1 = v phi phi' - v^2 (phi phi'' - phi'^2) */
            tm_t t, u;
            tm_init(t); tm_init(u);
            arb_t hv, v2;
            arb_init(hv); arb_init(v2);
            arb_set_d(hv, -c->mid / 2);
            tm_mul(&c->N2, c->phi, &c->L);
            tm_addmul(&c->N2, c->phi + 1, hv);
            tm_mul(t, c->phi, c->phi + 1);
            arb_set(hv, m);
            tm_scale(&c->N1, t, hv);
            tm_mul(t, c->phi, c->phi + 2);
            tm_mul(u, c->phi + 1, c->phi + 1);
            tm_sub(t, t, u);
            arb_mul(v2, m, m, PREC);
            arb_neg(v2, v2);
            tm_addmul(&c->N1, t, v2);
            arb_clear(hv); arb_clear(v2);
            tm_clear(t); tm_clear(u);
        }
        arb_clear(m);
    }
    arb_clear(z); arb_clear(e);
}

static void grid_build(double U)
{
    NCELLS = 0;
    cell_add(0, ldexp(1, -13), 0);
    for (int j = 12; j >= 1; j--)
    {
        double a = ldexp(1, -j - 1), w = ldexp(1, -j - 1) / 16;
        for (int i = 0; i < 16; i++) cell_add(a + i * w, a + (i + 1) * w, 0);
    }
    /* cells of length 1/64 from 1/2; where |phi| < 2^-30 on a cell, cells of length 1/4 (split again into 1/64 when
       |phi| is not that small on them) */
    double a = 0.5;
    int coarse = 0;
    while (a < U)
    {
        double len = coarse ? 0.25 : 1.0 / 64;
        arb_t z, e;
        mag_t me;
        arb_init(z); arb_init(e); mag_init(me);
        arb_set_d(z, a + len / 2);
        mag_set_d(arb_radref(z), len / 2 * (1 + 1e-12));
        phi_encl(e, z, 0);
        arb_get_mag(me, e);
        int small = mag_cmp_2exp_si(me, -30) < 0;
        arb_clear(z); arb_clear(e); mag_clear(me);
        if (coarse && !small)
        {
            for (int i = 0; i < 16; i++) cell_add(a + i / 64.0, a + (i + 1) / 64.0, 0);
            coarse = 0;
        }
        else
        {
            cell_add(a, a + len, 0);
            coarse = small;
        }
        a += len;
    }
    UMAX = a;
}

/* ------------------------------------------------------------------ integrals */

/* the three integrands at a cell, as intervals over cell x P (for the error terms) */
enum { KI = 0, KJ = 1, KQ = 2, KQ1 = 3, KQ2 = 4 };

/* sup over cell x P of |f''| (non-zero cell), f the integrand of kind `kind` at exponent s */
static void second_deriv_bound(mag_t res, const cell_struct * c, int kind, double s)
{
    arb_t a, a1, a2, a3, a4, sg, la, v, t, u, w, S, P0, P1, P2, N2, N2p, N2pp, N1, N1p, N1pp, E, Ep, Epp;
    arb_struct * all[] = {a, a1, a2, a3, a4, sg, la, v, t, u, w, S, P0, P1, P2, N2, N2p, N2pp, N1, N1p, N1pp,
                          E, Ep, Epp};
    int na = sizeof(all) / sizeof(all[0]);
    for (int i = 0; i < na; i++) arb_init(all[i]);
    /* phi = sg a, a = |phi| > 0; derivatives of phi: f0..f4 */
    arb_set_si(sg, arb_is_positive(c->e) ? 1 : -1);
    arb_abs(a, c->e);
    arb_set(a1, c->e + 1); arb_set(a2, c->e + 2); arb_set(a3, c->e + 3);
    arb_zero(a4); arb_add_error_mag(a4, MOM4);
    arb_log(la, a, PREC);
    arb_set_d(v, c->mid);
    mag_set_d(arb_radref(v), c->len / 2 * (1 + 1e-12));
    arb_set_d(S, s);
    /* p_k(e) = a^{s-e} and its first two derivatives (in v), e the exponent offset: P0, P1, P2 */
#define POWJET(e)                                                                    \
    do {                                                                             \
        arb_set_d(t, s); arb_sub_ui(t, t, (e), PREC);              /* s - e, exact */ \
        arb_pow(P0, a, t, PREC);                                                     \
        arb_sub_ui(u, t, 1, PREC); arb_pow(w, a, u, PREC);   /* a^{s-e-1} */         \
        arb_mul(P1, t, w, PREC); arb_mul(P1, P1, sg, PREC); arb_mul(P1, P1, a1, PREC); \
        /* P2 = (s-e)(s-e-1) a^{s-e-2} a'^2 + (s-e) a^{s-e-1} a'' with a' = sg phi', a'' = sg phi'' */ \
        arb_sub_ui(u, t, 2, PREC); arb_pow(P2, a, u, PREC);                          \
        arb_mul(P2, P2, a1, PREC); arb_mul(P2, P2, a1, PREC);                         \
        arb_sub_ui(u, t, 1, PREC); arb_mul(u, u, t, PREC); arb_mul(P2, P2, u, PREC);  \
        arb_mul(u, w, a2, PREC); arb_mul(u, u, sg, PREC); arb_mul(u, u, t, PREC);     \
        arb_add(P2, P2, u, PREC);                                                     \
    } while (0)
    if (kind == KI)
    {
        POWJET(0);
        arb_get_mag(res, P2);
    }
    else
    {
        /* N2 = phi la - v phi'/2, N2' = phi' la + phi'/2 - v phi''/2, N2'' = phi'' la + sg phi'^2/a - v phi'''/2 */
        arb_mul(N2, c->e, la, PREC); arb_mul(t, v, a1, PREC); arb_mul_2exp_si(t, t, -1); arb_sub(N2, N2, t, PREC);
        arb_mul(N2p, a1, la, PREC); arb_mul_2exp_si(t, a1, -1); arb_add(N2p, N2p, t, PREC);
        arb_mul(t, v, a2, PREC); arb_mul_2exp_si(t, t, -1); arb_sub(N2p, N2p, t, PREC);
        arb_mul(N2pp, a2, la, PREC); arb_mul(t, a1, a1, PREC); arb_div(t, t, a, PREC); arb_mul(t, t, sg, PREC);
        arb_add(N2pp, N2pp, t, PREC); arb_mul(t, v, a3, PREC); arb_mul_2exp_si(t, t, -1); arb_sub(N2pp, N2pp, t, PREC);
        if (kind == KJ)
        {
            /* f = sg a^{s-1} N2 */
            POWJET(1);
            arb_mul(E, P2, N2, PREC);
            arb_mul(t, P1, N2p, PREC); arb_mul_2exp_si(t, t, 1); arb_add(E, E, t, PREC);
            arb_mul(t, P0, N2pp, PREC); arb_add(E, E, t, PREC);
            arb_get_mag(res, E);
        }
        else
        {
            /* N1 = v phi phi' - v^2 (phi phi'' - phi'^2) */
            arb_t p0;
            arb_init(p0);
            arb_set(p0, c->e);
            arb_mul(N1, p0, a1, PREC); arb_mul(N1, N1, v, PREC);
            arb_mul(t, p0, a2, PREC); arb_mul(u, a1, a1, PREC); arb_sub(t, t, u, PREC);
            arb_mul(u, v, v, PREC); arb_mul(t, t, u, PREC); arb_sub(N1, N1, t, PREC);
            /* N1' = phi phi' + 3 v phi'^2 - v phi phi'' - v^2 (phi phi''' - phi' phi'') */
            arb_mul(N1p, p0, a1, PREC);
            arb_mul(t, a1, a1, PREC); arb_mul(t, t, v, PREC); arb_mul_ui(t, t, 3, PREC); arb_add(N1p, N1p, t, PREC);
            arb_mul(t, p0, a2, PREC); arb_mul(t, t, v, PREC); arb_sub(N1p, N1p, t, PREC);
            arb_mul(t, p0, a3, PREC); arb_mul(u, a1, a2, PREC); arb_sub(t, t, u, PREC);
            arb_mul(u, v, v, PREC); arb_mul(t, t, u, PREC); arb_sub(N1p, N1p, t, PREC);
            /* N1'' = 4 phi'^2 + 7 v phi' phi'' - 3 v phi phi''' + v^2 (phi''^2 - phi phi'''') */
            arb_mul(N1pp, a1, a1, PREC); arb_mul_ui(N1pp, N1pp, 4, PREC);
            arb_mul(t, a1, a2, PREC); arb_mul(t, t, v, PREC); arb_mul_ui(t, t, 7, PREC); arb_add(N1pp, N1pp, t, PREC);
            arb_mul(t, p0, a3, PREC); arb_mul(t, t, v, PREC); arb_mul_ui(t, t, 3, PREC); arb_sub(N1pp, N1pp, t, PREC);
            arb_mul(t, a2, a2, PREC); arb_mul(u, p0, a4, PREC); arb_sub(t, t, u, PREC);
            arb_mul(u, v, v, PREC); arb_mul(t, t, u, PREC); arb_add(N1pp, N1pp, t, PREC);
            /* E = N1/(4s) - N2^2 (KQ), N1 (KQ1) or N2^2 (KQ2), and its first two derivatives */
            arb_t F, Fp, Fpp;
            arb_init(F); arb_init(Fp); arb_init(Fpp);
            arb_mul(F, N2, N2, PREC);
            arb_mul(Fp, N2, N2p, PREC); arb_mul_2exp_si(Fp, Fp, 1);
            arb_mul(t, N2p, N2p, PREC); arb_mul(w, N2, N2pp, PREC); arb_add(Fpp, t, w, PREC);
            arb_mul_2exp_si(Fpp, Fpp, 1);
            if (kind == KQ1) { arb_set(E, N1); arb_set(Ep, N1p); arb_set(Epp, N1pp); }
            else if (kind == KQ2) { arb_set(E, F); arb_set(Ep, Fp); arb_set(Epp, Fpp); }
            else
            {
                arb_mul_ui(u, S, 4, PREC);
                arb_div(E, N1, u, PREC); arb_sub(E, E, F, PREC);
                arb_div(Ep, N1p, u, PREC); arb_sub(Ep, Ep, Fp, PREC);
                arb_div(Epp, N1pp, u, PREC); arb_sub(Epp, Epp, Fpp, PREC);
            }
            arb_clear(F); arb_clear(Fp); arb_clear(Fpp);
            /* f = a^{s-2} E */
            POWJET(2);
            arb_mul(t, P2, E, PREC);
            arb_mul(u, P1, Ep, PREC); arb_mul_2exp_si(u, u, 1); arb_add(t, t, u, PREC);
            arb_mul(u, P0, Epp, PREC); arb_add(t, t, u, PREC);
            arb_get_mag(res, t);
            arb_clear(p0);
        }
    }
#undef POWJET
    for (int i = 0; i < na; i++) arb_clear(all[i]);
}

/* m^s |log m|^k maximized over [0, M] (M <= 1): t^s |log t|^k increases up to e^{-k/s} */
static void tslog_max(mag_t res, const arb_t M, double s, int k)
{
    arb_t t, l;
    arb_init(t); arb_init(l);
    double thr = exp(-k / s);
    arb_set_d(t, thr * (1 - 1e-9));
    if (k == 0 || arb_lt(M, t))
    {
        arb_set_d(t, s);
        arb_pow(l, M, t, PREC);
        if (k)
        {
            arb_log(t, M, PREC);
            arb_pow_ui(t, t, k, PREC);
            arb_mul(l, l, t, PREC);
        }
        arb_get_mag(res, l);
    }
    else
    {
        arb_set_d(t, k / (exp(1.0) * s) * (1 + 1e-9));
        arb_pow_ui(l, t, k, PREC);
        arb_get_mag(res, l);
    }
    arb_clear(t); arb_clear(l);
}

/* sup over a zero cell of |f| */
static void zero_cell_bound(mag_t res, const cell_struct * c, int kind, double s)
{
    /* a^{s-1} and a^{s-2} with an upper bound a of |phi| are upper bounds only for these s */
    if (kind == KJ ? !(s >= 1) : kind >= KQ ? !(s >= 2) : 0) die("zero_cell_bound: s too small");
    arb_t M, M1, M2, v, t;
    arb_init(M); arb_init(M1); arb_init(M2); arb_init(v); arb_init(t);
    mag_t m, x;
    mag_init(m); mag_init(x);
    arb_get_mag(m, c->e); arf_set_mag(arb_midref(M), m); mag_zero(arb_radref(M));          /* |phi| <= M */
    arb_get_mag(m, c->e + 1); arf_set_mag(arb_midref(M1), m); mag_zero(arb_radref(M1));
    arb_get_mag(m, c->e + 2); arf_set_mag(arb_midref(M2), m); mag_zero(arb_radref(M2));
    if (arf_cmp_si(arb_midref(M), 1) > 0) arb_one(M);
    arb_set_d(v, c->mid + c->len / 2);
    if (kind == KI) tslog_max(res, M, s, 0);
    else if (kind == KJ)
    {
        /* |a^{s-1} N2| <= a^s |log a| + a^{s-1} v |phi'|/2 */
        tslog_max(res, M, s, 1);
        arb_set_d(t, s); arb_sub_ui(t, t, 1, PREC); arb_pow(t, M, t, PREC); arb_mul(t, t, v, PREC);
        arb_mul(t, t, M1, PREC);
        arb_mul_2exp_si(t, t, -1);
        arb_get_mag(x, t); mag_add(res, res, x);
    }
    else
    {
        /* a^{s-2} |N1|/(4s) + 2 a^s log^2 a + a^{s-2} v^2 phi'^2 / 2, |N1| <= v a M1 + v^2 (a M2 + M1^2) */
        tslog_max(res, M, s, 2);
        mag_mul_2exp_si(res, res, 1);
        arb_t N1;
        arb_init(N1);
        arb_mul(N1, v, M, PREC); arb_mul(N1, N1, M1, PREC);
        arb_mul(t, M, M2, PREC); arb_addmul(t, M1, M1, PREC); arb_mul(t, t, v, PREC); arb_mul(t, t, v, PREC);
        arb_add(N1, N1, t, PREC);
        arb_set_d(t, 4 * s); arb_div(N1, N1, t, PREC);
        arb_mul(t, v, M1, PREC); arb_mul(t, t, t, PREC); arb_mul_2exp_si(t, t, -1);
        arb_add(N1, N1, t, PREC);
        arb_set_d(t, s); arb_sub_ui(t, t, 2, PREC); arb_pow(t, M, t, PREC); arb_mul(N1, N1, t, PREC);
        arb_get_mag(x, N1); mag_add(res, res, x);
        arb_clear(N1);
    }
    mag_clear(m); mag_clear(x);
    arb_clear(M); arb_clear(M1); arb_clear(M2); arb_clear(v); arb_clear(t);
}

/* bound for int_U^oo |f| (all three kinds): on [U 2^i, U 2^{i+1}] the envelopes at the left end; beyond V0 = U 2^NSH
   |phi^{(k)}| <= 2 A_k v^{-(k + p_lo + 1)} (checked at V0 against the envelope's exponential part) */
#define NSH 12
static void tail_bound(mag_t res, int kind, double s)
{
    mag_zero(res);
    arb_t v, e0, e1, e2, t, u, M, M1, M2;
    arb_init(v); arb_init(e0); arb_init(e1); arb_init(e2); arb_init(t); arb_init(u);
    arb_init(M); arb_init(M1); arb_init(M2);
    mag_t m, x;
    mag_init(m); mag_init(x);
    double a = UMAX;
    for (int i = 0; i < NSH; i++, a *= 2)
    {
        arb_set_d(v, a);
        phis_envelope(m, 0, v, ctx, PREC); arb_zero(M); arb_add_error_mag(M, m);
        arb_get_ubound_arf(arb_midref(M), M, PREC); mag_zero(arb_radref(M));
        phis_envelope(m, 1, v, ctx, PREC); arb_zero(M1); arb_add_error_mag(M1, m);
        arb_get_ubound_arf(arb_midref(M1), M1, PREC); mag_zero(arb_radref(M1));
        phis_envelope(m, 2, v, ctx, PREC); arb_zero(M2); arb_add_error_mag(M2, m);
        arb_get_ubound_arf(arb_midref(M2), M2, PREC); mag_zero(arb_radref(M2));
        if (arf_cmp_d(arb_midref(M), exp(-2.0)) > 0) die("tail: envelope not small at U");   /* heuristic guard */
        /* sup of |f| on the shell, as for a zero cell with v = 2a */
        cell_struct c;
        c.mid = 1.5 * a; c.len = a;
        arb_init(c.e); arb_init(c.e + 1); arb_init(c.e + 2);
        arf_get_mag(m, arb_midref(M)); arb_zero(c.e); arb_add_error_mag(c.e, m);
        arf_get_mag(m, arb_midref(M1)); arb_zero(c.e + 1); arb_add_error_mag(c.e + 1, m);
        arf_get_mag(m, arb_midref(M2)); arb_zero(c.e + 2); arb_add_error_mag(c.e + 2, m);
        zero_cell_bound(x, &c, kind, s);
        mag_mul_d(x, x, a);
        mag_add(res, res, x);
        arb_clear(c.e); arb_clear(c.e + 1); arb_clear(c.e + 2);
    }
    /* beyond V0 = a: |phi^{(k)}(v)| <= 2 A_k v^{-g_k}, g_k = k + p_lo + 1; check that the exponential part of the
       envelope is below the power part at V0 (both decrease, the ratio too beyond V0 since e^{-eta v} v^{g} decreases
       for v >= g/eta). The checks and the exponents are in ball arithmetic with the exact p_lo, s and eta. */
    {
        arb_set_d(v, a);
        arb_t g0, gm;
        arb_init(g0); arb_init(gm);
        arb_set_fmpq(g0, ctx->plo, PREC);
        arb_add_ui(t, g0, 3, PREC);
        arb_div(t, t, ctx->eta, PREC);
        if (!arb_le(t, v)) die("tail: V0 too small");
        mag_t A[3], W;
        for (int k = 0; k < 3; k++)
        {
            mag_init(A[k]);
            mag_set(A[k], ctx->Aenv[k]);
            /* exponential part 1.13 W_k e^{-eta V0} <= A_k V0^{-g_k} ? (the double 1.13 is below 1.13 but above
               1/0.8856 >= N(xi), phis.h) */
            arb_mul(t, ctx->eta, v, PREC); arb_neg(t, t); arb_exp(t, t, PREC);
            mag_init(W);
            arb_get_mag(W, t);
            mag_mul(W, W, ctx->W[k]); mag_mul_d(W, W, 1.13);
            arb_add_ui(u, g0, k + 1, PREC); arb_neg(u, u); arb_pow(u, v, u, PREC);
            arb_get_mag_lower(x, u); mag_mul_lower(x, x, ctx->Aenv[k]);
            if (mag_cmp(W, x) > 0) die("tail: exponential part dominates at V0");
            mag_mul_2exp_si(A[k], A[k], 1);
            mag_clear(W);
        }
        /* integrand <= sum_i C_i v^{-gamma_i}; int_V0^oo C v^{-gamma} = C V0^{1-gamma}/(gamma - 1), in arb (logs);
           g0 = p_lo + 1 */
        arb_add_ui(g0, g0, 1, PREC);
        arb_t lA0, lA1, lA2, lV, term, acc;
        arb_init(lA0); arb_init(lA1); arb_init(lA2); arb_init(lV); arb_init(term); arb_init(acc);
        arb_set_d(t, mag_get_d(A[0])); arb_log(lA0, t, PREC);           /* mag_get_d rounds up */
        arb_set_d(t, mag_get_d(A[1])); arb_log(lA1, t, PREC);
        arb_set_d(t, mag_get_d(A[2])); arb_log(lA2, t, PREC);
        arb_set_d(t, a); arb_log(lV, t, PREC);
        arb_zero(acc);
        /* one term: exp(logC + (1 - gam) log V0) / (gam - 1), gam = (s - C) g0 + D (g0 + J) - D J (exact balls) */
#define TAILTERM(LOGC, C, D, J)                                                      \
        do {                                                                         \
            arb_set_d(gm, s); arb_set_d(term, C); arb_sub(gm, gm, term, PREC); arb_mul(gm, gm, g0, PREC); \
            arb_add_ui(term, g0, J, PREC); arb_mul_ui(term, term, D, PREC); arb_add(gm, gm, term, PREC); \
            arb_sub_ui(gm, gm, (D) * (J), PREC);                                    \
            arb_set_d(term, 1.5);                                                    \
            if (!arb_gt(gm, term)) die("tail: slow decay");                          \
            arb_sub_ui(term, gm, 1, PREC);                                           \
            arb_neg(u, term); arb_mul(u, u, lV, PREC); arb_add(u, u, LOGC, PREC);    \
            arb_exp(u, u, PREC);                                                     \
            arb_div(u, u, term, PREC); arb_add(acc, acc, u, PREC);                   \
        } while (0)
        arb_t lc;
        arb_init(lc);
        if (kind == KI)
        {
            arb_mul_d(lc, lA0, s, PREC);
            TAILTERM(lc, 0, 0, 0);
        }
        else if (kind == KJ)
        {
            /* a^s |log a| <= (2/e) a^{s-1/2};  v a^{s-1} |phi'|/2. The double 2/e * 1.0000001 has 3 roundings
               (relative error < 4e-16), so it exceeds 2/e. */
            arb_set_d(t, s); arb_set_d(u, 0.5); arb_sub(t, t, u, PREC); arb_mul(lc, lA0, t, PREC);
            arb_set_d(t, 2 / exp(1.0) * 1.0000001); arb_log(t, t, PREC);
            arb_add(lc, lc, t, PREC);
            TAILTERM(lc, 0.5, 0, 0);
            arb_set_d(t, s); arb_sub_ui(t, t, 1, PREC); arb_mul(lc, lA0, t, PREC); arb_add(lc, lc, lA1, PREC);
            arb_set_d(t, 0.5); arb_log(t, t, PREC);
            arb_add(lc, lc, t, PREC);
            TAILTERM(lc, 1, 1, 1);
        }
        else
        {
            /* 2 a^s log^2 a <= 2 (4/e)^2 a^{s-1/2}; a^{s-2} (a |phi'| v + v^2 (a |phi''| + phi'^2)) / (4s) and
               a^{s-2} v^2 phi'^2 / 2. The double 2 * 16 / e^2 * 1.0000001 has 3 roundings, so it exceeds 32/e^2;
               1/(4s) and 1/(4s) + 1/2 are balls. */
            arb_t q4;
            arb_init(q4);
            arb_set_d(q4, s); arb_mul_2exp_si(q4, q4, 2); arb_inv(q4, q4, PREC);
            arb_set_d(t, s); arb_set_d(u, 0.5); arb_sub(t, t, u, PREC); arb_mul(lc, lA0, t, PREC);
            arb_set_d(t, 2 * 16 / exp(2.0) * 1.0000001); arb_log(t, t, PREC);
            arb_add(lc, lc, t, PREC);
            TAILTERM(lc, 0.5, 0, 0);
            arb_set_d(t, s); arb_sub_ui(t, t, 1, PREC); arb_mul(lc, lA0, t, PREC); arb_add(lc, lc, lA1, PREC);
            arb_log(t, q4, PREC);
            arb_add(lc, lc, t, PREC);
            TAILTERM(lc, 1, 1, 1);
            arb_set_d(t, s); arb_sub_ui(t, t, 1, PREC); arb_mul(lc, lA0, t, PREC); arb_add(lc, lc, lA2, PREC);
            arb_log(t, q4, PREC);
            arb_add(lc, lc, t, PREC);
            TAILTERM(lc, 1, 1, 2);
            arb_set_d(t, s); arb_sub_ui(t, t, 2, PREC); arb_mul(lc, lA0, t, PREC);
            arb_add(lc, lc, lA1, PREC); arb_add(lc, lc, lA1, PREC);
            arb_set_d(t, 0.5); arb_add(t, t, q4, PREC); arb_log(t, t, PREC); arb_add(lc, lc, t, PREC);
            TAILTERM(lc, 2, 2, 1);
            arb_clear(q4);
        }
#undef TAILTERM
        arb_get_mag(x, acc);
        mag_add(res, res, x);
        arb_clear(lc);
        arb_clear(lA0); arb_clear(lA1); arb_clear(lA2); arb_clear(lV); arb_clear(term); arb_clear(acc);
        arb_clear(g0); arb_clear(gm);
        for (int k = 0; k < 3; k++) mag_clear(A[k]);
    }
    mag_clear(m); mag_clear(x);
    arb_clear(v); arb_clear(e0); arb_clear(e1); arb_clear(e2); arb_clear(t); arb_clear(u);
    arb_clear(M); arb_clear(M1); arb_clear(M2);
}

/* Taylor model of the integral of kind `kind` at exponent s (errors in the radius of c_0) */
static void integral(tm_t res, int kind, double s)
{
    tm_t A, f, t;
    tm_init(A); tm_init(f); tm_init(t);
    tm_zero(res);
    mag_t err, x;
    mag_init(err); mag_init(x);
    arb_t S, w, sc;
    arb_init(S); arb_init(w); arb_init(sc);
    arb_set_d(S, s); arb_sub_ui(S, S, 2, PREC);
    for (slong i = 0; i < NCELLS; i++)
    {
        cell_struct * c = CELLS + i;
        if (c->zero)
        {
            zero_cell_bound(x, c, kind, s);
            mag_mul_d(x, x, c->len * (1 + 1e-12));
            mag_add(err, err, x);
            continue;
        }
        tm_scale(t, &c->L, S);               /* |phi|^{s-2} = exp((s-2) L) */
        tm_exp(A, t);
        if (kind == KI) { tm_mul(f, c->phi, c->phi); tm_mul(f, f, A); }
        else if (kind == KJ) { tm_mul(f, c->phi, &c->N2); tm_mul(f, f, A); }
        else
        {
            arb_set_d(sc, 1 / (4 * s)); arb_set_d(w, 4 * s); arb_inv(sc, w, PREC);
            tm_scale(f, &c->N1, sc);
            tm_mul(t, &c->N2, &c->N2);
            tm_sub(f, f, t);
            tm_mul(f, f, A);
        }
        arb_set_d(w, c->len);
        tm_addmul(res, f, w);
        second_deriv_bound(x, c, kind, s);
        mag_mul_d(x, x, c->len * c->len * c->len / 24 * (1 + 1e-12));
        mag_add(err, err, x);
    }
    if (getenv("BG_DEBUG2"))
    {
        mag_t ez, em;
        mag_init(ez); mag_init(em);
        for (slong i = 0; i < NCELLS; i++)
        {
            cell_struct * c = CELLS + i;
            if (c->zero) { zero_cell_bound(x, c, kind, s); mag_mul_d(x, x, c->len); mag_add(ez, ez, x); }
            else { second_deriv_bound(x, c, kind, s); mag_mul_d(x, x, c->len * c->len * c->len / 24); mag_add(em, em, x); }
        }
        tail_bound(x, kind, s);
        fprintf(stderr, "kind %d s %g: zero cells %.3e, midpoint %.3e, tail %.3e, c0 radius of sum %.3e\n", kind, s,
                mag_get_d(ez), mag_get_d(em), mag_get_d(x), mag_get_d(arb_radref(res->c)));
        mag_clear(ez); mag_clear(em);
    }
    tail_bound(x, kind, s);
    mag_add(err, err, x);
    tm_add_error(res, err);
    mag_clear(err); mag_clear(x);
    arb_clear(S); arb_clear(w); arb_clear(sc);
    tm_clear(A); tm_clear(f); tm_clear(t);
}

/* ------------------------------------------------------------------ G, G', G'' */

static tm_t NINV;               /* 1/N = 1/(sqrt2 I(2)) */

/* 1/N in closed form: int_0^oo phi^2 = pi int f^2 = pi 2^{-1/p} / (2 Gamma(1 + 1/p)) (Plancherel), so
   1/N = sqrt2 Gamma(1 + 1/p) 2^{1/p} / pi. Taylor coefficients at p_m from power series in eps; the Lagrange bound from
   the coefficient of order 5 of the same series expanded at the ball P (it encloses f^{(5)}(xi)/5! for xi in P). */
static void ninv_series(arb_ptr out, const arb_t centre, slong len)
{
    arb_ptr u = _arb_vec_init(len), w = _arb_vec_init(len), t = _arb_vec_init(len);
    arb_t l2;
    arb_init(l2);
    /* u = 1/(centre + eps) */
    arb_set(t, centre); if (len > 1) arb_one(t + 1);
    _arb_poly_inv_series(u, t, 2, len, PREC);
    _arb_vec_set(w, u, len); arb_add_ui(w, w, 1, PREC);
    _arb_poly_lgamma_series(t, w, len, len, PREC);
    arb_const_log2(l2, PREC);
    _arb_vec_scalar_addmul(t, u, len, l2, PREC);
    _arb_poly_exp_series(out, t, len, len, PREC);
    arb_sqrt_ui(l2, 2, PREC);
    _arb_vec_scalar_mul(out, out, len, l2, PREC);
    arb_const_pi(l2, PREC);
    _arb_vec_scalar_div(out, out, len, l2, PREC);
    arb_clear(l2);
    _arb_vec_clear(u, len); _arb_vec_clear(w, len); _arb_vec_clear(t, len);
}

static void norm_init(void)
{
    tm_init(NINV);
    arb_ptr c = _arb_vec_init(NE + 1);
    ninv_series(c, ctx->pm, NE + 1);
    for (int m = 0; m < NE; m++) arb_set(NINV->c + m, c + m);
    ninv_series(c, ctx->P, NE + 1);
    arb_get_mag(&NINV->rho, c + NE);
    _arb_vec_clear(c, NE + 1);
    if (getenv("BG_DEBUG2"))
    {
        /* compare with the quadrature value */
        tm_t I2, chk;
        tm_init(I2); tm_init(chk);
        integral(I2, KI, 2.0);
        arb_t r2; arb_init(r2); arb_sqrt_ui(r2, 2, PREC);
        tm_scale(I2, I2, r2);
        tm_mul(chk, I2, NINV);
        fprintf(stderr, "check N * (1/N): %s\n", arb_get_str(chk->c, 10, 0));
        arb_clear(r2); tm_clear(I2); tm_clear(chk);
    }
}

/* G^{(d)}(s), d = 0, 1, 2 */
static void Gd(tm_t res, int d, double s)
{
    integral(res, d == 0 ? KI : d == 1 ? KJ : KQ, s);
    arb_t r;
    arb_init(r);
    arb_set_d(r, s);
    arb_sqrt(r, r, PREC);
    if (d == 2) arb_neg(r, r);
    tm_scale(res, res, r);
    tm_mul(res, res, NINV);
    arb_clear(r);
}

static void print_tm(const char * name, const tm_t f)
{
    arb_t R;
    arb_init(R);
    tm_range(R, f);
    printf("\"%s\": {\"c\": [", name);
    for (int m = 0; m < NE; m++) printf("%s\"%s\"", m ? ", " : "", arb_get_str(f->c + m, 12, 0));
    printf("], \"rho\": %.3e, \"range\": \"%s\"}", mag_get_d(&f->rho), arb_get_str(R, 10, 0));
    arb_clear(R);
}

/* ------------------------------------------------------------------ the series lemma (sign of N1 near 0) */

/* L(w) = log phi(sqrt w) = sum_{k>=1} l_k w^k, where phi(sqrt w) = sum_k (-1)^k m_{2k} w^k / (2k)! and
   m_{2k} = Gamma((2k+1)/p) / Gamma(1/p). On |w| <= RS, |phi(sqrt w) - 1| <= delta = sum_{k>=1} m_{2k} RS^k / (2k)!; if
   delta < 1, then |L| <= ML = -log(1 - delta) there and |l_k| <= ML RS^{-k} (Cauchy). L'' = -N1 / (4 v^4 phi^2) with
   v = sqrt w, so L'' < 0 on (0, WS] gives N1 > 0 for 0 < v <= sqrt(WS). Checked on 32 pieces of P, with l_k for k <= KS
   from the logarithm of the power series and the rest from the Cauchy bound; the tail of delta beyond k = KD by
   Wendel's inequality Gamma(x + a) <= x^a Gamma(x) (0 <= a <= 1): m_{2k+2} / m_{2k} <= ((2k+1)/p)^{2/p}. */
#define KS 30
#define KD 60

/* RS ((2k+1)/p)^{2/p} / ((2k+1)(2k+2)) <= 1/2 for every p in the ball P (ball arithmetic) */
static int tail_ratio_ok(const arb_t P, double RS, slong k, slong prec)
{
    arb_t r, e;
    arb_init(r); arb_init(e);
    arb_set_ui(r, 2 * k + 1); arb_div(r, r, P, prec);
    arb_set_ui(e, 2); arb_div(e, e, P, prec);
    arb_pow(r, r, e, prec);
    arb_set_d(e, RS); arb_mul(r, r, e, prec);
    arb_div_ui(r, r, (2 * k + 1) * (2 * k + 2), prec);
    arb_set_d(e, 0.5);
    int ok = arb_le(r, e);
    arb_clear(r); arb_clear(e);
    return ok;
}
static double SER_NL2 = 0;     /* sup of -L'' on [0, WS] over P (from the last call) */
static int series_lemma(double WS, double RS)
{
    SER_NL2 = 0;
    slong prec = 160;
    int ok = 1;
    arb_ptr c = _arb_vec_init(KS + 1), l = _arb_vec_init(KS + 1);
    arb_t P, t, u, m, g0, del, ML, w, acc, wp, fac;
    arb_init(P); arb_init(t); arb_init(u); arb_init(m); arb_init(g0); arb_init(del); arb_init(ML); arb_init(w);
    arb_init(acc); arb_init(wp); arb_init(fac);
    double phi_ = fmpq_get_d(ctx->phi);
    for (int i = 0; i < 32 && ok; i++)
    {
        /* the piece [plo + i (phi - plo)/32, plo + (i+1) (phi - plo)/32], enclosed exactly */
        fmpq_t a, b, d;
        fmpq_init(a); fmpq_init(b); fmpq_init(d);
        fmpq_sub(d, ctx->phi, ctx->plo);
        fmpq_mul_si(a, d, i); fmpq_div_fmpz(a, a, (fmpz[]){32}); fmpq_add(a, a, ctx->plo);
        fmpq_mul_si(b, d, i + 1); fmpq_div_fmpz(b, b, (fmpz[]){32}); fmpq_add(b, b, ctx->plo);
        arb_set_fmpq(P, a, prec); arb_set_fmpq(t, b, prec); arb_union(P, P, t, prec);
        fmpq_clear(a); fmpq_clear(b); fmpq_clear(d);
        /* Gamma(1/p) */
        arb_inv(t, P, prec); arb_gamma(g0, t, prec);
        arb_zero(del);
        arb_one(fac);
        for (slong k = 0; k <= KD; k++)
        {
            /* m = Gamma((2k+1)/p) / Gamma(1/p) */
            arb_set_ui(t, 2 * k + 1); arb_div(t, t, P, prec); arb_gamma(m, t, prec); arb_div(m, m, g0, prec);
            if (k > 0) { arb_mul_ui(fac, fac, (2 * k - 1) * (2 * k), prec); }
            arb_div(u, m, fac, prec);
            if (k <= KS) { arb_set(c + k, u); if (k & 1) arb_neg(c + k, c + k); }
            if (k >= 1)
            {
                arb_set_d(t, RS); arb_pow_ui(t, t, k, prec); arb_mul(t, t, u, prec);
                arb_add(del, del, t, prec);
                if (k == KD)
                {
                    /* ratio of consecutive terms beyond KD: RS ((2k+1)/p)^{2/p} / ((2k+1)(2k+2)) <= 1/2 (it decreases
                       in k as 2/p < 1); checked in ball arithmetic over the piece P */
                    if (!tail_ratio_ok(P, RS, k, prec)) die("series lemma: slow tail");
                    arb_add(del, del, t, prec);      /* tail <= last term */
                }
            }
        }
        arb_get_ubound_arf(arb_midref(t), del, prec); mag_zero(arb_radref(t));
        if (arf_cmp_d(arb_midref(t), 0.95) > 0) { ok = 0; break; }
        arb_sub_ui(ML, t, 1, prec); arb_neg(ML, ML); arb_log(ML, ML, prec); arb_neg(ML, ML);
        _arb_poly_log_series(l, c, KS + 1, KS + 1, prec);
        /* tail of L'': ML sum_{k > KS} k (k-1) WS^{k-2} RS^{-k}, summed to k = 4 KS plus a geometric bound */
        arb_zero(acc);
        arb_t q;                        /* q = WS/RS, a ball */
        arb_init(q);
        arb_set_d(q, WS); arb_set_d(t, RS); arb_div(q, q, t, prec);
        arb_set_d(t, 0.5);
        if (!arb_lt(q, t)) die("series lemma: WS/RS");
        for (slong k = KS + 1; k <= 4 * KS; k++)
        {
            arb_pow_ui(t, q, k - 2, prec); arb_mul_ui(t, t, k * (k - 1), prec);
            arb_add(acc, acc, t, prec);
        }
        arb_pow_ui(t, q, 4 * KS - 1, prec); arb_mul_ui(t, t, 4 * 4 * KS * KS * 4, prec);
        arb_clear(q);
        arb_add(acc, acc, t, prec);     /* sum_{k > 4KS} k(k-1) q^{k-2} <= 4 (4KS)^2 q^{4KS-1} for q < 1/2: the ratio of
                                           consecutive terms is q (k+1)/(k-1) < 0.51 */
        arb_set_d(t, RS); arb_mul(t, t, t, prec); arb_div(acc, acc, t, prec); arb_mul(acc, acc, ML, prec);
        /* L''(w) on 64 pieces of [0, WS] */
        for (int j = 0; j < 64 && ok; j++)
        {
            /* the centre has one rounding (relative 1.2e-16), far below the slack 1e-9 of the radius */
            arb_set_d(w, WS * (j + 0.5) / 64); mag_set_d(arb_radref(w), WS * 0.5 / 64 * (1 + 1e-9));
            arb_zero(u); arb_one(wp);
            for (slong k = 2; k <= KS; k++)
            {
                arb_mul_ui(t, l + k, k * (k - 1), prec); arb_mul(t, t, wp, prec); arb_add(u, u, t, prec);
                arb_mul(wp, wp, w, prec);
            }
            arb_add_error(u, acc);
            if (!arb_is_negative(u)) ok = 0;
            {
                arf_t lb; arf_init(lb); arb_get_lbound_arf(lb, u, prec);
                double d = -arf_get_d(lb, ARF_RND_FLOOR);
                if (d > SER_NL2) SER_NL2 = d;
                arf_clear(lb);
            }
        }
    }
    _arb_vec_clear(c, KS + 1); _arb_vec_clear(l, KS + 1);
    arb_clear(P); arb_clear(t); arb_clear(u); arb_clear(m); arb_clear(g0); arb_clear(del); arb_clear(ML); arb_clear(w);
    arb_clear(acc); arb_clear(wp); arb_clear(fac);
    (void) phi_;
    return ok;
}

static double VS = 0;          /* N1 > 0 for 0 < v <= VS */
static double SER_RS = 0, SER_WS = 0;   /* the parameters of the series lemma that passed */

/* enclosure over cell x P of N1 and of N1' (interval arithmetic from the enclosures of phi^{(k)}) */
static void n1_encl(arb_t N1, arb_t N1p, const cell_struct * c)
{
    arb_t v, t, u, p0, a1, a2, a3;
    arb_init(v); arb_init(t); arb_init(u); arb_init(p0); arb_init(a1); arb_init(a2); arb_init(a3);
    arb_set_d(v, c->mid); mag_set_d(arb_radref(v), c->len / 2 * (1 + 1e-12));
    arb_set(p0, c->e); arb_set(a1, c->e + 1); arb_set(a2, c->e + 2); arb_set(a3, c->e + 3);
    arb_mul(N1, p0, a1, PREC); arb_mul(N1, N1, v, PREC);
    arb_mul(t, p0, a2, PREC); arb_mul(u, a1, a1, PREC); arb_sub(t, t, u, PREC);
    arb_mul(u, v, v, PREC); arb_mul(t, t, u, PREC); arb_sub(N1, N1, t, PREC);
    arb_mul(N1p, p0, a1, PREC);
    arb_mul(t, a1, a1, PREC); arb_mul(t, t, v, PREC); arb_mul_ui(t, t, 3, PREC); arb_add(N1p, N1p, t, PREC);
    arb_mul(t, p0, a2, PREC); arb_mul(t, t, v, PREC); arb_sub(N1p, N1p, t, PREC);
    arb_mul(t, p0, a3, PREC); arb_mul(u, a1, a2, PREC); arb_sub(t, t, u, PREC);
    arb_mul(u, v, v, PREC); arb_mul(t, t, u, PREC); arb_sub(N1p, N1p, t, PREC);
    arb_clear(v); arb_clear(t); arb_clear(u); arb_clear(p0); arb_clear(a1); arb_clear(a2); arb_clear(a3);
}

/* the sign of N1 on the whole cell for every p in P: +1 (N1 >= 0), -1 (N1 <= 0) or 0 (unknown) */
static int n1_sign(const cell_struct * c)
{
    if (c->zero) return 0;
    if (c->mid + c->len / 2 <= VS) return 1;
    arb_t R, N1, N1p;
    arb_init(R); arb_init(N1); arb_init(N1p);
    tm_range(R, &c->N1);
    n1_encl(N1, N1p, c);
    mag_t d, lo;
    mag_init(d); mag_init(lo);
    arb_get_mag(d, N1p); mag_mul_d(d, d, c->len / 2 * (1 + 1e-12));
    int sg = 0;
    if (arb_is_positive(R)) { arb_get_mag_lower(lo, R); if (mag_cmp(lo, d) > 0) sg = 1; }
    else if (arb_is_negative(R)) { arb_get_mag_lower(lo, R); if (mag_cmp(lo, d) > 0) sg = -1; }
    mag_clear(d); mag_clear(lo);
    arb_clear(R); arb_clear(N1); arb_clear(N1p);
    return sg;
}

/* sup over cell x P of a^{s-2} |N1| (s >= 2), from the enclosures */
static void crude_n1(mag_t res, const cell_struct * c, double s)
{
    if (!(s >= 2)) die("crude_n1: s < 2");
    arb_t N1, N1p, a, t;
    arb_init(N1); arb_init(N1p); arb_init(a); arb_init(t);
    n1_encl(N1, N1p, c);
    mag_t m;
    mag_init(m);
    arb_get_mag(m, c->e); arf_set_mag(arb_midref(a), m); mag_zero(arb_radref(a));
    if (arf_cmp_si(arb_midref(a), 1) > 0) arb_one(a);
    arb_set_d(t, s); arb_sub_ui(t, t, 2, PREC); arb_pow(a, a, t, PREC);
    arb_abs(N1, N1); arb_mul(t, a, N1, PREC);
    arb_get_mag(res, t);
    mag_clear(m);
    arb_clear(N1); arb_clear(N1p); arb_clear(a); arb_clear(t);
}

/* ------------------------------------------------------------------ integrals over a range of exponents */

/* For s in [sa, sb] (2 <= sa <= sb unless noted), Taylor models (value semantics, errors in the radius of c_0) of
     QLOW:  a lower bound for Q(s) = int |phi|^{s-2} (N1/(4s) - N2^2): on a cell where N1 >= 0 the N1-term is smallest
            at s = sb, where N1 <= 0 at s = sa, and the N2^2-term is largest at s = sa (|phi| <= 1);
     QABS:  an upper bound for int |phi|^{s-2} (|N1|/(4s) + N2^2) >= |Q(s)|;
     JABS:  an upper bound for int |phi|^{s-1} |N2| >= |J(s)| (crude, cell suprema; 1 <= sa);
     DNEG:  an upper bound for int_{phi < 0} |phi|^sa (sa = sb).
   In each case the value at a cell is a function of p only, so the composite midpoint rule applies per cell. */
enum { BQLOW, BQABS, BJABS, BDNEG };

static void bracket_integral(tm_t res, int mode, double sa, double sb)
{
    tm_t Aa, Ab, f, t, n2s;
    tm_init(Aa); tm_init(Ab); tm_init(f); tm_init(t); tm_init(n2s);
    tm_zero(res);
    mag_t err, x, y;
    mag_init(err); mag_init(x); mag_init(y);
    arb_t S, w;
    arb_init(S); arb_init(w);
    for (slong i = 0; i < NCELLS; i++)
    {
        cell_struct * c = CELLS + i;
        double len = c->len;
        if (mode == BJABS)
        {
            zero_cell_bound(x, c, KJ, sa);
            mag_mul_d(x, x, len * (1 + 1e-12));
            mag_add(err, err, x);
            continue;
        }
        if (mode == BDNEG)
        {
            if (!c->zero && arb_is_positive(c->e)) continue;
            if (c->zero || !arb_is_negative(c->e))
            {
                zero_cell_bound(x, c, KI, sa);
                mag_mul_d(x, x, len * (1 + 1e-12));
                mag_add(err, err, x);
                continue;
            }
            arb_set_d(S, sa); tm_scale(t, &c->L, S); tm_exp(f, t);
            arb_set_d(w, len); tm_addmul(res, f, w);
            second_deriv_bound(x, c, KI, sa);
            mag_mul_d(x, x, len * len * len / 24 * (1 + 1e-12));
            mag_add(err, err, x);
            continue;
        }
        if (c->zero)
        {
            zero_cell_bound(x, c, KQ, sa);
            mag_mul_d(x, x, len * (1 + 1e-12));
            mag_add(err, err, x);
            continue;
        }
        int sg = n1_sign(c);
        arb_set_d(S, sa); arb_sub_ui(S, S, 2, PREC); tm_scale(t, &c->L, S); tm_exp(Aa, t);
        tm_mul(n2s, &c->N2, &c->N2);
        tm_mul(f, Aa, n2s);
        if (mode == BQLOW) { arb_set_si(w, -1); tm_scale(f, f, w); }
        second_deriv_bound(y, c, KQ2, sa);
        double e1 = sa;               /* exponent of the N1-term */
        if (sg != 0)
        {
            if (mode == BQLOW && sg > 0)
            {
                e1 = sb;
                arb_set_d(S, sb); arb_sub_ui(S, S, 2, PREC); tm_scale(t, &c->L, S); tm_exp(Ab, t);
                tm_mul(t, Ab, &c->N1);
            }
            else tm_mul(t, Aa, &c->N1);
            arb_set_d(w, 4 * e1); arb_inv(w, w, PREC);
            if (mode == BQABS && sg < 0) arb_neg(w, w);
            tm_addmul(f, t, w);
            second_deriv_bound(x, c, KQ1, e1);
            mag_mul_d(x, x, 1 / (4 * e1) * (1 + 1e-12));
            mag_add(y, y, x);
        }
        else
        {
            crude_n1(x, c, sa);
            mag_mul_d(x, x, len / (4 * sa) * (1 + 1e-12));
            mag_add(err, err, x);
        }
        arb_set_d(w, len); tm_addmul(res, f, w);
        mag_mul_d(y, y, len * len * len / 24 * (1 + 1e-12));
        mag_add(err, err, y);
    }
    if (mode == BJABS) tail_bound(x, KJ, sa);
    else if (mode == BDNEG) tail_bound(x, KI, sa);
    else tail_bound(x, KQ, sa);
    mag_add(err, err, x);
    tm_add_error(res, err);
    mag_clear(err); mag_clear(x); mag_clear(y);
    arb_clear(S); arb_clear(w);
    tm_clear(Aa); tm_clear(Ab); tm_clear(f); tm_clear(t); tm_clear(n2s);
}

/* lower end of the range of a Taylor model over P, as a double rounded down; upper end rounded up */
static double tm_lo(const tm_t f)
{
    arb_t R; arb_init(R); tm_range(R, f);
    arf_t a; arf_init(a); arb_get_lbound_arf(a, R, 64);
    double d = arf_get_d(a, ARF_RND_FLOOR);
    arf_clear(a); arb_clear(R);
    return d;
}

static double tm_hi(const tm_t f)
{
    arb_t R; arb_init(R); tm_range(R, f);
    arf_t a; arf_init(a); arb_get_ubound_arf(a, R, 64);
    double d = arf_get_d(a, ARF_RND_CEIL);
    arf_clear(a); arb_clear(R);
    return d;
}

/* ------------------------------------------------------------------ main */

static void setup(const char * slo, const char * shi)
{
    fmpq_t lo, hi;
    fmpq_init(lo); fmpq_init(hi);
    if (fmpq_set_str(lo, slo, 10) || fmpq_set_str(hi, shi, 10)) die("exponents");
    /* table range: the integrands are below the envelopes far out; U = max(60, 12/eta) */
    double phd = fmpq_get_d(hi);
    double eta = sin(M_PI / (2 * phd));
    double U = 12 / eta > 60 ? 12 / eta : 60;
    phis_init(ctx, lo, hi, U + 2, 1.0, 1.0, 2.5, 48, 64);
    mag_init(h_mag);
    arb_get_mag(h_mag, ctx->h);
    arb_init(EPS);
    arb_zero(EPS);
    arb_add_error_mag(EPS, h_mag);
    mag_init(MOM4);
    mag_set(MOM4, ctx->mom[4]);
    grid_build(U);
    fmpq_clear(lo); fmpq_clear(hi);
}

/* ------------------------------------------------------------------ the flat mode */

#define SMID 100.0         /* concavity cells on [s_q, SMID] are recorded; [SMID, SBIG] is checked; beyond, large_s */
#define SBIG 2048.0
#define SMIN 1.25          /* the tangent checks go down to SMIN at most */
#define SQMIN 4.375        /* concavity is not checked below SQMIN (dyadic, so that the tangent cells are exact) */
#define NLO 5
#define NHI 10

/* ------------------------------------------------------------------ odd n near the diagonal
 *
 * For odd N, c = 1/N and x in the simplex, Phi(x) = int |P_x| - 2 int (P_x)_- <= sum_j x_j G(1/x_j) - 2 int (P_x)_-
 * (Ball's AM-GM), and sum_j x_j G(1/x_j) = G(N) - sum_j gamma(x_j), gamma(x) = x (l_N - G)(1/x), gamma(0) = G'(N).
 * With v = sqrt(c) u, P_d(u) = phi(v)^N and tau = sqrt(N x), the factor of coordinate j is phi(tau_j v). On a cell C
 * of v where phi < 0 (for all p in P), inside the maximal run [A, B] of such cells: if every tau_j v lies in [A, B],
 * then |P_x(u)| = |P_d(u)| exp(-sum_j h(v, tau_j)) (the linear terms cancel as sum_j (x_j - c) = 0), with
 *     h(v, t) = log|phi(v)| + (v phi'(v)/phi(v)) (t^2 - 1)/2 - log|phi(t v)|,   h(v, 1) = d_t h(v, 1) = 0,
 *     d_t^2 h(v, t) = v phi'(v)/phi(v) - v^2 (phi''/phi - (phi'/phi)^2)(t v),
 * so h(v, t) <= ((t - 1)^2/2) sup_{[1, t]} (d_t^2 h)_+ =: H; and 1 - e^{-y} <= min(1, y_+). Hence
 *     2 int_near (P_x)_- >= D_near - sum_j ell(x_j),
 *     ell(x) = (2 sqrt(N)/N) [ sum_{in cells} len sup|phi|^N min(1, H) + sum_{out cells} len sup|phi|^N ].
 * The remaining set F (cells of uncertain sign, cells near the ends of the runs, v >= U) is treated by the pointwise
 * Taylor bound |P_x - P_d| <= (|w|^2/2) [M2 M0^{N-1} + (N-1) M1^2 M0^{N-2}] (first order cancels at d), valid when all
 * x_j are in X_0 = [c - r', c + r'], r' = r_A sqrt((N-1)/N) (true when |w| = |x - x_d| <= r_A), with M_k the sups of
 * |d_x^k phi(sqrt(x) u)| over X_0: the loss is at most C_F |w|^2; for |w| >= r_A the set F is dropped (loss D_F).
 * Every cell outside F is "in" for all x in X_0. Then, if
 *     (1) gamma(x) - ell(x) >= kappa (x - c)^2 on [0, x_F],   (2) C_F <= kappa,   (3) D_F <= kappa r_A^2,
 * every x with max x_j <= x_F satisfies Phi(x) <= G(N) - D_N = V(d_N).
 * gamma is bounded below by Lambda(s) = int_N^s (s - t) k(t) dt <= (l_N - G)(s) on [s_q, oo) (k = sqrt(s_a) lo from the
 * concavity cells, 0 beyond SMID, where G is concave by the large-s lemma), and by the tangent cells below s_q. Near c
 * the comparison is made in quadratic form: gamma(x) >= (kappa_G/2) N^2 (x - c)^2 / x with kappa_G a lower bound for
 * -G'' between N and 1/x, and (tau - 1)^2 = N^2 (x - c)^2/(sqrt(N x) + 1)^2. */

#define OKAPPA 1e-3
#define ORA 2e-3
#define QR 1.08
#define OXMAX 0.75        /* the flat region is not extended beyond x_1 = OXMAX */

typedef struct
{
    double (* conc)[3]; int nc;     /* -G''(t)/sqrt(t) >= lo on [sa, sb] */
    double (* tan)[3]; int nt;      /* (l_N - G)(s) >= low on [sa, sb], contiguous from sq down to sF */
    double sq;
} gam_data;

/* Lambda(s) rounded down: each cell adds k ((s-a)^2 - (s-b)^2)/2 = k (b-a)((s-a)+(s-b))/2 (s >= b > a; mirrored for
   s < N), written without cancellation: a sum of nonnegative terms, each with at most 7 roundings (2 in k), and at
   most nc - 1 < 4000 roundings in the sum (nc <= 4000, the size of conc in flat), far below the factor 1 - 1e-9 */
static double Lam(const gam_data * g, double N, double s)
{
    double acc = 0;
    for (int i = 0; i < g->nc; i++)
    {
        double sa = g->conc[i][0], sb = g->conc[i][1], k = sqrt(sa) * g->conc[i][2], a, b;
        if (k <= 0) continue;
        if (s >= N) { a = fmax(sa, N); b = fmin(sb, s); if (b > a) acc += k * ((b - a) * ((s - a) + (s - b))) / 2; }
        else { a = fmax(sa, s); b = fmin(sb, N); if (b > a) acc += k * ((b - a) * ((b - s) + (a - s))) / 2; }
    }
    return acc * (1 - 1e-9);
}

/* lower bound for gamma on [xa, xb] (0 < xa) */
static double gamma_lo(const gam_data * g, double N, double xa, double xb)
{
    double s1 = (1 / xb) * (1 - 1e-12), s2 = (1 / xa) * (1 + 1e-12), lo = INFINITY;
    if (s2 > g->sq)
    {
        double a = fmax(s1, g->sq);
        lo = (a <= N && N <= s2) ? 0 : (s2 < N ? Lam(g, N, s2) : Lam(g, N, a));
    }
    if (s1 < g->sq)
    {
        double b = fmin(s2, g->sq), m = INFINITY, cov = INFINITY;
        for (int i = 0; i < g->nt; i++)
        {
            double ta = g->tan[i][0], tb = g->tan[i][1];
            if (ta < cov) cov = ta;
            if (tb >= s1 && ta <= b && g->tan[i][2] < m) m = g->tan[i][2];
        }
        if (cov > s1) return -INFINITY;
        lo = fmin(lo, m);
    }
    return lo >= 0 ? xa * lo * (1 - 1e-15) : xb * lo * (1 + 1e-15);    /* 2 roundings */
}

/* lower bound for -G'' on [sa, sb] (within the concavity cells), or -1 */
static double kappaG(const gam_data * g, double sa, double sb)
{
    if (sa < g->sq) return -1;
    double m = INFINITY;
    for (int i = 0; i < g->nc; i++)
        if (g->conc[i][1] >= sa && g->conc[i][0] <= sb)
        {
            double k = sqrt(g->conc[i][0]) * g->conc[i][2] * (1 - 1e-12);
            if (k < m) m = k;
        }
    return sb <= SMID ? m : -1;
}

static double mag_d(const mag_t m) { return mag_get_d(m); }   /* rounds up */

static double arb_ub(const arb_t x)
{
    arf_t a; arf_init(a); arb_get_ubound_arf(a, x, 64);
    double d = arf_get_d(a, ARF_RND_CEIL); arf_clear(a); return d;
}

static double arb_lb(const arb_t x)
{
    arf_t a; arf_init(a); arb_get_lbound_arf(a, x, 64);
    double d = arf_get_d(a, ARF_RND_FLOOR); arf_clear(a); return d;
}

/* a ball containing [lo, hi] (the union of the two exact endpoints) */
static void arb_set_ival(arb_t z, double lo, double hi)
{
    arb_t t;
    arb_init(t);
    arb_set_d(z, lo); arb_set_d(t, hi);
    arb_union(z, z, t, PREC);
    arb_clear(t);
}

typedef struct { int kind; double A, B; double m; } ocell;   /* kind: 1 neg, 0 pos, -1 uncertain */
static ocell * OC;

static void ocells_init(void)
{
    OC = malloc(NCELLS * sizeof(ocell));
    mag_t m; mag_init(m);
    for (slong i = 0; i < NCELLS; i++)
    {
        cell_struct * c = CELLS + i;
        OC[i].kind = arb_is_negative(c->e) ? 1 : arb_is_positive(c->e) ? 0 : -1;
        arb_get_mag(m, c->e);
        OC[i].m = mag_d(m);
    }
    for (slong i = 0; i < NCELLS; )
    {
        if (OC[i].kind != 1) { i++; continue; }
        slong j = i;
        while (j + 1 < NCELLS && OC[j + 1].kind == 1) j++;
        double A = CELLS[i].mid - CELLS[i].len / 2, B = CELLS[j].mid + CELLS[j].len / 2;
        for (slong k = i; k <= j; k++) { OC[k].A = A; OC[k].B = B; }
        i = j + 1;
    }
    mag_clear(m);
}

/* every t v (v in the cell, t in [ta, tb]) lies in the run of the cell */
static int cell_in(slong i, double ta, double tb)
{
    cell_struct * c = CELLS + i;
    double lo = c->mid - c->len / 2, hi = c->mid + c->len / 2;
    return ta * lo * (1 - 1e-12) >= OC[i].A && tb * hi * (1 + 1e-12) <= OC[i].B;
}

/* R = phi''/phi - (phi'/phi)^2 enclosed over each negative cell x P (from the cell enclosures) */
static arb_struct * RC;

static void rc_init(void)
{
    RC = malloc(NCELLS * sizeof(arb_struct));
    arb_t r1;
    arb_init(r1);
    for (slong i = 0; i < NCELLS; i++)
    {
        arb_init(RC + i);
        if (OC[i].kind != 1) continue;
        cell_struct * c = CELLS + i;
        arb_div(r1, c->e + 1, c->e, PREC);
        arb_div(RC + i, c->e + 2, c->e, PREC);
        arb_submul(RC + i, r1, r1, PREC);
    }
    arb_clear(r1);
}

static void rc_clear(void) { for (slong i = 0; i < NCELLS; i++) arb_clear(RC + i); free(RC); }

/* first cell whose upper end is >= z */
static slong cell_find(double z)
{
    slong lo = 0, hi = NCELLS - 1;
    while (lo < hi)
    {
        slong m = (lo + hi) / 2;
        if (CELLS[m].mid + CELLS[m].len / 2 >= z) hi = m; else lo = m + 1;
    }
    return lo;
}

/* sup over v in the cell and t in [ta, tb] (containing 1) of d_t^2 h = v phi'(v)/phi(v) - v^2 R(t v), with R(t v)
   enclosed by the union of RC over the cells meeting [ta lo, tb hi] (all in the run of the cell, by cell_in) */
static double d2h_sup(slong i, double ta, double tb)
{
    cell_struct * c = CELLS + i;
    double lo = c->mid - c->len / 2, hi = c->mid + c->len / 2;
    double zl = ta * lo * (1 - 1e-12), zh = tb * hi * (1 + 1e-12);
    arb_t v, a1, R;
    arb_init(v); arb_init(a1); arb_init(R);
    arb_set_ival(v, lo, hi);
    arb_mul(a1, v, c->e + 1, PREC);
    arb_div(a1, a1, c->e, PREC);
    slong j = cell_find(zl);
    arb_set(R, RC + j);
    for (j++; j < NCELLS && CELLS[j].mid - CELLS[j].len / 2 <= zh; j++) arb_union(R, R, RC + j, PREC);
    arb_mul(R, R, v, PREC); arb_mul(R, R, v, PREC);
    arb_sub(a1, a1, R, PREC);
    double s = arb_is_finite(a1) ? arb_ub(a1) : INFINITY;
    arb_clear(v); arb_clear(a1); arb_clear(R);
    return s;
}

/* Small upper bounds. A product of several small numbers can underflow, and a result rounded to zero or to a
   subnormal number is not an upper bound (fpsafe.h makes such a run fail). Any larger number is an upper bound too,
   so the factors are raised to at least 1e-25 first; with at most ten of them the products stay above 1e-250. */
static double up25(double x) { return x < 1e-25 ? 1e-25 : x; }

/* sup over v in the cell of h(v, tf) = int_1^tf (tf - t) d_t^2 h dt, with [1, tf] cut into OSUB pieces */
#define OSUB 8
static double h_bound(slong i, double tf)
{
    double a = fmin(1.0, tf), b = fmax(1.0, tf), acc = 0;
    for (int k = 0; k < OSUB; k++)
    {
        /* consecutive pieces share the same double end, the first starts at a and the last ends at b */
        double t0 = a + (b - a) * k / OSUB, t1 = k == OSUB - 1 ? b : a + (b - a) * (k + 1) / OSUB;
        double S = d2h_sup(i, t0, t1);
        if (S <= 0) continue;                      /* the weight is >= 0 */
        S = up25(S);
        /* weight int_{t0}^{t1} |tf - t| dt = (t1 - t0)(d0 + d1)/2 (tf is an end of [a, b], outside the piece): with
           the product by S, 6 roundings; the sum of OSUB = 8 nonnegative terms 7 more, all below the factor 1e-9 */
        double d0 = fabs(tf - t0), d1 = fabs(tf - t1);
        acc += S * ((t1 - t0) * (d0 + d1) / 2);
    }
    return acc * (1 + 1e-9);
}

/* upper bound of m^N, 0 <= m, N <= 10 */
static double powN(double m, int N)
{
    if (N > 10) die("powN: N > 10");
    double r = 1;
    m = up25(m);
    for (int k = 0; k < N; k++) r *= m;
    return r * (1 + 1e-12);
}

/* The shells [a, 2a] beyond z: hypotheses under which each is at most half the previous one. With
   g_k(z) = A_k z^{-(k + p_lo + 1)} + 1.13 W_k e^{-eta z} (phis_envelope is min(g_k, moment bound)) we check, at z,
   that the envelope is below the moment bound for k <= 2 (so it is g_k, at z and beyond, g_k being decreasing), that
   eta z >= 2 (then z^k e^{-eta z} decreases beyond z for k <= 2, so z^k g_k(z) decreases) and that
   e^{-eta z} <= 2^{-(p_lo + 1)} (then g_0(2z') <= 2^{-(p_lo + 1)} g_0(z') for z' >= z). A shell is a times a sum of
   products of nonincreasing factors z^k g_k and at least N - 2 >= 1 factors g_0, so doubling a multiplies it by at
   most 2 * 2^{-(p_lo + 1)} <= 1/2 (p_lo > 2). */
static void shell_decay_check(double z)
{
    arb_t zs, t, u, l;
    mag_t m;
    arb_init(zs); arb_init(t); arb_init(u); arb_init(l); mag_init(m);
    arb_set_d(zs, z);
    for (int k = 0; k < 3; k++)
    {
        phis_envelope(m, k, zs, ctx, PREC);
        if (mag_cmp(m, ctx->mom[k]) >= 0) die("tail shells: envelope not below the moment bound");
    }
    arb_mul(t, ctx->eta, zs, PREC);
    arb_set_fmpq(u, ctx->plo, PREC); arb_add_ui(u, u, 1, PREC);
    arb_const_log2(l, PREC); arb_mul(u, u, l, PREC);
    arb_set_ui(l, 2);
    if (!arb_ge(t, u) || !arb_ge(t, l)) die("tail shells: eta z too small");
    arb_clear(zs); arb_clear(t); arb_clear(u); arb_clear(l); mag_clear(m);
}

/* ell on X = [xa, xb] (normalization factor not included): L2 = coefficient of (x - c)^2 of the in-part (with
   (t - 1)^2 <= N^2 (x - c)^2/(t_a + 1)^2), OUT = out-part, FULL = in-part with min(1, H) plus OUT */
static void ell_bound(int N, const char * isF, double xa, double xb, double * L2, double * OUT, double * FULL)
{
    int want_full = FULL != NULL;
    double ta = sqrt(N * xa) * (1 - 1e-14), tb = sqrt(N * xb) * (1 + 1e-14);
    double Ta = fmin(ta, 1.0), Tb = fmax(tb, 1.0), tf = fmax(fabs(ta - 1), fabs(tb - 1));
    double l2 = 0, out = 0, full = 0;
    for (slong i = 0; i < NCELLS; i++)
    {
        if (OC[i].kind != 1 || isF[i]) continue;
        double len = CELLS[i].len, mN = powN(OC[i].m, N) * len;
        if (!cell_in(i, ta, tb)) { out += mN; continue; }
        double S2 = (ta <= 1 && 1 <= tb) || !want_full ? d2h_sup(i, Ta, Tb) : 0;
        if (S2 < 0) S2 = 0;
        if (S2 > 0) S2 = up25(S2);
        l2 += mN * S2 * N * N / (2 * (ta + 1) * (ta + 1));
        double H = 0;
        if (want_full)
        {
            double tfar = fabs(ta - 1) > fabs(tb - 1) ? ta : tb;
            if (ta <= 1 && 1 <= tb) H = tf * tf / 2 * S2;
            else H = h_bound(i, tfar);
        }
        double h1 = H < 1 ? H : 1;
        if (h1 > 0) h1 = up25(h1);
        full += mN * h1;
    }
    if (L2) *L2 = l2 * (1 + 1e-9);
    if (OUT) *OUT = out * (1 + 1e-9);
    if (want_full) *FULL = (full + out) * (1 + 1e-9);
}

/* C_F (without normalization) and the F-part of the negative mass */
static void F_consts(int N, const char * isF, double xlo, double xhi, double * CF, double * DFm)
{
    double ta = sqrt(N * xlo) * (1 - 1e-14), tb = sqrt(N * xhi) * (1 + 1e-14);
    double cf = 0, df = 0;
    arb_t Z, E, zs;
    arb_init(Z); arb_init(E); arb_init(zs);
    for (slong i = 0; i < NCELLS; i++)
    {
        if (!isF[i]) continue;
        cell_struct * c = CELLS + i;
        double lo = c->mid - c->len / 2, hi = c->mid + c->len / 2, len = c->len;
        df += powN(OC[i].m, N) * len;
        double zl = ta * lo * (1 - 1e-12), zh = tb * hi * (1 + 1e-12), M[3];
        if (zh <= UMAX)
        {
            arb_set_ival(Z, zl, zh);
            for (int k = 0; k < 3; k++) { phi_encl(E, Z, k); M[k] = arb_ub(E) > -arb_lb(E) ? arb_ub(E) : -arb_lb(E); }
        }
        else
        {
            mag_t m; mag_init(m);
            arb_set_d(zs, zl);
            for (int k = 0; k < 3; k++) { phis_envelope(m, k, zs, ctx, PREC); M[k] = mag_d(m); }
            mag_clear(m);
        }
        double m0 = M[0], m1 = up25(zh * up25(M[1]) / (2 * xlo));
        double m2 = up25((zh * zh * up25(M[2]) + zh * up25(M[1])) / (4 * xlo * xlo));
        cf += len * (m2 * powN(m0, N - 1) + (N - 1) * m1 * m1 * powN(m0, N - 2));
    }
    /* beyond UMAX: dyadic shells with the envelopes at the lower end */
    {
        double a = UMAX, last = 0, zlast = 0;
        mag_t m; mag_init(m);
        for (int sh = 0; sh < 48; sh++, a *= 2)
        {
            double zl = ta * a * (1 - 1e-12), zh = tb * 2 * a * (1 + 1e-12), M[3];
            arb_set_d(zs, zl);
            for (int k = 0; k < 3; k++) { phis_envelope(m, k, zs, ctx, PREC); M[k] = up25(mag_d(m)); }
            double m0 = M[0] > 1 ? 1 : M[0], m1 = zh * M[1] / (2 * xlo), m2 = (zh * zh * M[2] + zh * M[1]) / (4 * xlo * xlo);
            last = a * (m2 * powN(m0, N - 1) + (N - 1) * m1 * m1 * powN(m0, N - 2));
            cf += last;
            zlast = zl;
        }
        /* beyond the last shell: each further shell (with g_k in place of the envelopes) is at most half the previous
           one (shell_decay_check), so the rest is at most the last shell, of which last is an upper bound */
        shell_decay_check(zlast);
        cf += last;
        mag_clear(m);
    }
    mag_t t; mag_init(t);
    tail_bound(t, KI, N);
    df += mag_d(t);
    mag_clear(t);
    arb_clear(Z); arb_clear(E); arb_clear(zs);
    *CF = cf * (1 + 1e-9); *DFm = df * (1 + 1e-9);
}

/* Odd N >= 11 (one argument for all N). With eps = OEPS, W = [c(1 - eps), c(1 + eps)], tau in [sqrt(1 - eps),
   sqrt(1 + eps)], over the cells where phi may be negative (and v >= U by the envelopes):
     m0(v) = sup_tau |phi(tau v)|,  m1 = sup tau v |phi'(tau v)|,  m2 = sup (tau^2 v^2 |phi''| + tau v |phi'|)(tau v),
     theta_W = sup m0,   I_W = int (m2 m0^10 + m1^2 m0^9) dv   (upper bounds). */
#define OEPS 0.1
static void odd_uniform_consts(double * thW, double * IW)
{
    double tm = sqrt(1 - OEPS) * (1 - 1e-14), tp = sqrt(1 + OEPS) * (1 + 1e-14), th = 0, acc = 0;
    arb_t Z, E, zs;
    arb_init(Z); arb_init(E); arb_init(zs);
    mag_t m; mag_init(m);
    for (slong i = 0; i < NCELLS; i++)
    {
        if (OC[i].kind == 0) continue;
        cell_struct * c = CELLS + i;
        double lo = c->mid - c->len / 2, hi = c->mid + c->len / 2;
        double zl = tm * lo * (1 - 1e-12), zh = tp * hi * (1 + 1e-12), M[3];
        if (zh <= UMAX)
        {
            arb_set_ival(Z, zl, zh);
            for (int k = 0; k < 3; k++) { phi_encl(E, Z, k); M[k] = fmax(arb_ub(E), -arb_lb(E)); }
        }
        else
        {
            arb_set_d(zs, zl);
            for (int k = 0; k < 3; k++) { phis_envelope(m, k, zs, ctx, PREC); M[k] = mag_d(m); }
        }
        double m0 = M[0], m1 = up25(zh * up25(M[1])), m2 = up25(zh * zh * up25(M[2]) + zh * up25(M[1]));
        if (m0 > th) th = m0;
        acc += c->len * (m2 * powN(m0, 10) + m1 * m1 * powN(m0, 9));
    }
    double a = UMAX, last = 0, zlast = 0;
    for (int sh = 0; sh < 48; sh++, a *= 2)
    {
        double zl = tm * a * (1 - 1e-12), zh = tp * 2 * a * (1 + 1e-12), M[3];
        arb_set_d(zs, zl);
        for (int k = 0; k < 3; k++) { phis_envelope(m, k, zs, ctx, PREC); M[k] = up25(mag_d(m)); }
        double m0 = M[0] > 1 ? 1 : M[0], m1 = zh * M[1], m2 = zh * zh * M[2] + zh * M[1];
        if (m0 > th) th = m0;
        last = a * (m2 * powN(m0, 10) + m1 * m1 * powN(m0, 9));
        acc += last;
        zlast = zl;
    }
    /* the rest after 48 shells is at most the last shell, as in F_consts */
    shell_decay_check(zlast);
    acc += last;
    mag_clear(m);
    arb_clear(Z); arb_clear(E); arb_clear(zs);
    *thW = th * (1 + 1e-9); *IW = acc * (1 + 1e-9);
}

/* kappa (x - 1/N)^2 rounded up for x in [xa, xb], with clo <= 1/N <= chi: the deviation has 1 rounding and the
   product 3, each covered by its factor 1 + 1e-15 */
static double odd_pen(double kap, double clo, double chi, double xa, double xb)
{
    double dev = fmax(xb - clo, chi - xa) * (1 + 1e-15);
    return kap * dev * dev * (1 + 1e-15);
}

/* the odd check for one N: returns x_F (0 if it fails at the diagonal) and prints a JSON object. Here r_A and kappa
   are the doubles ORA and OKAPPA; c = 1/N and r' are not doubles, so the cells are built from c = fl(1/N) and
   rp = fl(r'), and X_0 is enlarged to [xa0, xb0], which contains [1/N - r', 1/N + r'] and [c - rp, c + rp] (where the
   next cells start). Differences gamma - penalty are rounded down as in R3: (1 - 1e-15) on the positive part. */
static double odd_check(int N, const gam_data * g, double sF)
{
    double c = 1.0 / N, rp = ORA * sqrt((N - 1.0) / N), kap = OKAPPA, clo, chi, xa0, xb0;
    {
        arb_t ic, r, t;
        arb_init(ic); arb_init(r); arb_init(t);
        arb_set_ui(ic, N); arb_inv(ic, ic, PREC);
        clo = arb_lb(ic); chi = arb_ub(ic);
        arb_set_ui(r, N - 1); arb_div_ui(r, r, N, PREC); arb_sqrt(r, r, PREC); arb_mul_d(r, r, ORA, PREC);
        arb_sub(t, ic, r, PREC); xa0 = fmin(arb_lb(t), c - rp);
        arb_add(t, ic, r, PREC); xb0 = fmax(arb_ub(t), c + rp);
        arb_clear(ic); arb_clear(r); arb_clear(t);
    }
    double ninv = tm_hi(NINV), K = 2 * sqrt((double) N) * ninv * (1 + 1e-12), KF = sqrt((double) N) * ninv * (1 + 1e-12);
    char * isF = calloc(NCELLS, 1);
    double ta0 = sqrt(N * xa0) * (1 - 1e-14), tb0 = sqrt(N * xb0) * (1 + 1e-14);
    double dnear = 0;
    for (slong i = 0; i < NCELLS; i++)
    {
        if (OC[i].kind == 0) continue;
        if (OC[i].kind == -1 || !cell_in(i, ta0, tb0)) isF[i] = 1;
        else dnear += powN(OC[i].m, N) * CELLS[i].len;
    }
    double CF, DFm;
    F_consts(N, isF, xa0, xb0, &CF, &DFm);
    /* the factors 1 + 1e-12 of K and KF also cover the rounding of these products */
    CF *= KF; double DF = DFm * K, Dcap = dnear * K * (1 + 1e-9);
    int ok = CF <= kap && DF <= kap * ORA * ORA * (1 - 1e-15);
    /* the cell X_0 in quadratic form; then cells [c + d, c + d QR] and mirror up to dq, compared directly (gamma from
       Lambda at the end nearest c, ell with t up to the far end); consecutive cells share their double ends */
    double dq = c / 10;
    if (1 / (c + dq) < g->sq) dq = (1 / g->sq - c) * 0.999;        /* heuristic choice */
    double qmin = INFINITY;
    {
        double xa = xa0, xb = xb0;
        double sa = (1 / xb) * (1 - 1e-12), sb = (1 / xa) * (1 + 1e-12);
        double kg = kappaG(g, fmin(sa, (double) N), fmax(sb, (double) N)), L2, OUT;
        ell_bound(N, isF, xa, xb, &L2, &OUT, NULL);
        double lhs = kg * N * N / (2 * xb) * (1 - 1e-12) - kap, rhs = K * L2;
        if (OUT > 0 || kg < 0 || !(lhs > rhs)) ok = 0;
        else qmin = rhs > 0 ? lhs / rhs : INFINITY;      /* printed only; rhs may be 0 */
        if (getenv("BG_DEBUG")) fprintf(stderr, "odd N=%d X0: kg %.3e lhs %.4e rhs %.4e\n", N, kg, lhs, rhs);
    }
    for (int side = -1; side <= 1 && ok; side += 2)
        for (double d = rp; d < dq && ok; d *= QR)
        {
            double d1 = fmin(d * QR, dq);
            double xa = side > 0 ? c + d : c - d1, xb = side > 0 ? c + d1 : c - d, FULL;
            double gl = gamma_lo(g, N, xa, xb) * (1 - 1e-15) - odd_pen(kap, clo, chi, xa, xb);
            ell_bound(N, isF, xa, xb, NULL, NULL, &FULL);
            double el = K * FULL;
            if (getenv("BG_DEBUG")) fprintf(stderr, "odd N=%d [%.5f, %.5f]: gamma %.4e ell %.4e\n", N, xa, xb, gl, el);
            if (!(gl > el)) { ok = 0; qmin = el > 0 ? -gl / el : -INFINITY; break; }
            if (el > 0 && gl / el < qmin) qmin = gl / el;      /* the ratios are printed only; el may be 0 */
        }
    /* outer zone, below: cells [c - d QR, c - d] from d = dq down to x = c/2 (width at most c/64; the last one ends at
       clo/2 <= 1/(2N)), and [0, 1/(2N)] */
    double omin = INFINITY, xF = 0;
    if (ok)
    {
        for (double d = dq; d < c / 2 && ok; )
        {
            double d1 = fmin(fmin(d * QR, d + c / 64), c / 2);
            double xa = d1 == c / 2 ? clo / 2 : c - d1, xb = c - d, FULL = INFINITY;
            double gl = gamma_lo(g, N, xa, xb) * (1 - 1e-15) - odd_pen(kap, clo, chi, xa, xb), el = Dcap;
            if (!(gl > Dcap)) { ell_bound(N, isF, xa, xb, NULL, NULL, &FULL); el = K * FULL; }
            if (!(gl > el)) { ok = 0; omin = el > 0 ? -gl / el : -INFINITY; break; }
            if (el > 0 && gl / el < omin) omin = gl / el;
            d = d1;
        }
        /* x <= 1/(2N): gamma(x) >= Lambda(2N)/(2N), (x - 1/N)^2 <= chi^2 */
        double s0 = 2.0 * N, low = Lam(g, N, s0) / s0 * (1 - 1e-15) - kap * chi * chi * (1 + 1e-15);
        if (!(low > Dcap)) ok = 0;
        else if (Dcap > 0 && low / Dcap < omin) omin = low / Dcap;
    }
    /* outer zone, above: cells [c + d, c + d QR] (width at most c/64) from dq until failure or 1/sF */
    double umin = INFINITY;
    if (ok)
    {
        xF = c + dq;
        double top = fmin((1 / sF) * (1 - 1e-12), OXMAX);
        for (double d = dq; c + d < top; )
        {
            double d1 = fmin(d * QR, d + c / 64);
            double xa = c + d, xb = fmin(c + d1, top), FULL;
            double gl = gamma_lo(g, N, xa, xb) * (1 - 1e-15) - odd_pen(kap, clo, chi, xa, xb), el = Dcap;
            if (!(gl > Dcap)) { ell_bound(N, isF, xa, xb, NULL, NULL, &FULL); el = K * FULL; }
            if (!(gl > el)) break;
            if (el > 0 && gl / el < umin) umin = gl / el;
            xF = xb;
            d = d1;
        }
    }
    printf("\"%d\": {\"ok\": %d, \"xF\": %.10g, \"kappa\": %g, \"rA\": %g, \"CF\": %.3e, \"DF\": %.3e, \"Dcap\": %.4e, "
           "\"qmin\": %.4f, \"omin\": %.4f, \"umin\": %.4f, \"dq\": %.5f}", N, ok, ok ? xF : 0.0, kap, ORA, CF, DF, Dcap,
           fmin(qmin, 1e9), fmin(omin, 1e9), fmin(umin, 1e9), dq);
    free(isF);
    return ok ? xF : 0;
}

/* ------------------------------------------------------------------ the middle region
 *
 * Sorted x (x_1 >= x_2 >= ...), a_j = sqrt(x_j), rho = 1 - x_1 - x_2 (the tail mass), m = min(x_2, rho) (>= every
 * tail x_j). With lambda(v) = -log|phi(v)|/v^2 and Lam*(V) = inf_{0 < v <= V} lambda(v) (nonincreasing),
 *     prod_{j >= 3} |phi(a_j u)| = exp(-u^2 sum_j x_j lambda(a_j u)) <= exp(-rho u^2 Lam*(sqrt(m) u)).
 * For n <= 9 also (Jensen): L(w) = log phi(sqrt w) is concave on [0, w_c] with L(0) = 0, there are at most k = n - 2
 * tail coordinates and t -> t L(Y/t) is nondecreasing, so while m u^2 <= w_c,
 *     prod_{j >= 3} |phi(a_j u)| <= exp(k L(rho u^2/k)) = |phi(sqrt(rho/k) u)|^k,
 * which decreases in rho. Hence Phi(x) <= B(x) = (1/N) int_0^oo |phi(a_1 u) phi(a_2 u)| T(u) du with T the smaller of
 * the two bounds, and on a box of (x_1, x_2) every factor is replaced by its sup over the box and the u-cell: |phi| by
 * range maxima of a sup table on the v-cells (envelopes beyond U), Lam* by prefix minima of lower bounds of lambda on
 * the cells (lambda >= m_2/2 - m_4 v^2/24 for v <= 1/10, as cos t <= 1 - t^2/2 + t^4/24; elsewhere the mean value
 * form lambda(mid) - sup|lambda'| len/2 with lambda' = -(phi'/phi)/v^2 - 2 lambda/v, or -log(sup|phi|)/b^2), rho by
 * its minimum. Beyond u = U/a_2 (or U/a_1, with |phi(a_2 u)| <= 1) the envelope |phi(v)| <= EA v^{-EG} + EW e^{-EETA v}
 * (env_d) bounds the u-tail. A box passes if its bound is below the target; failing boxes are split down to MIDMIN;
 * boxes inside the zone {rho <= rho_e, x_2/x_1 >= q_e} are left to the local lemma at e12.
 * Barthe's bound V <= exp(eta (H(a) - log 2)), H(a) <= h(x_1) + 1 - x_1, h(x) = -(1-x) log(1-x), eta = 1/2 - 1/p,
 * covers x_1 >= x_B (h(x) + 1 - x decreases). */

static double * SUPA;       /* sup |phi| over cell x P, capped at 1 */
static double * LAMLO;      /* lower bound for lambda on the cell */
static double * PMIN;       /* prefix minima of LAMLO */
static double ** ST;        /* sparse table of SUPA */
static int STK;
static double WC = 0;       /* L concave on [0, WC] */
static double * LA0, * LA1, * LB0, * LB1, * LC;   /* phi(mid), phi'(mid) over P; sup |phi''| over cell x P */
static double LAMU;         /* -log env_0(U) <= -log|phi(v)| for v >= U (the envelope decreases), so lambda(v) >= LAMU / v^2 */

static void mid_tables(void)
{
    SUPA = malloc(NCELLS * sizeof(double));
    LA0 = malloc(NCELLS * sizeof(double)); LA1 = malloc(NCELLS * sizeof(double));
    LB0 = malloc(NCELLS * sizeof(double)); LB1 = malloc(NCELLS * sizeof(double));
    LC = malloc(NCELLS * sizeof(double));
    LAMLO = malloc(NCELLS * sizeof(double));
    PMIN = malloc(NCELLS * sizeof(double));
    mag_t m; mag_init(m);
    arb_t v, t, u, lam, m2, m4, g0;
    arb_init(v); arb_init(t); arb_init(u); arb_init(lam); arb_init(m2); arb_init(m4); arb_init(g0);
    /* m_2, m_4 over P */
    arb_inv(t, ctx->P, PREC); arb_gamma(g0, t, PREC);
    arb_set_ui(t, 3); arb_div(t, t, ctx->P, PREC); arb_gamma(m2, t, PREC); arb_div(m2, m2, g0, PREC);
    arb_set_ui(t, 5); arb_div(t, t, ctx->P, PREC); arb_gamma(m4, t, PREC); arb_div(m4, m4, g0, PREC);
    double m2lo = arb_lb(m2), m4hi = arb_ub(m4);
    for (slong i = 0; i < NCELLS; i++)
    {
        cell_struct * c = CELLS + i;
        double a = c->mid - c->len / 2, b = c->mid + c->len / 2;
        arb_get_mag(m, c->e);
        double M = mag_d(m);
        SUPA[i] = M > 1 ? 1 : M;
        LC[i] = -1;
        if (!c->zero && arb_is_finite(c->e + 2))
        {
            LA0[i] = tm_lo(c->phi); LA1[i] = tm_hi(c->phi);
            LB0[i] = tm_lo(c->phi + 1); LB1[i] = tm_hi(c->phi + 1);
            arb_get_mag(m, c->e + 2);
            LC[i] = mag_d(m);
            if (!isfinite(LA0[i] + LA1[i] + LB0[i] + LB1[i] + LC[i])) LC[i] = -1;
        }
        /* lower bounds for lambda on the cell; only a positive one can replace crude >= 0, and a positive difference
           with the factor 1 - 1e-12 (or 1 - 1e-15) on its positive part is rounded down (R3) */
        double crude = M >= 1 ? 0 : -log(M) / (b * b) * (1 - 1e-12);      /* 4 roundings */
        double best = crude;
        if (b <= 0.1)
        {
            double l = m2lo / 2 * (1 - 1e-12) - m4hi * b * b / 24 * (1 + 1e-12);
            if (l > best) best = l;
        }
        else if (!c->zero && arb_is_nonzero(c->e))
        {
            /* lambda(mid) over P */
            arb_t R; arb_init(R);
            tm_range(R, &c->L);
            arb_set_d(v, c->mid);
            arb_mul(t, v, v, PREC);
            arb_div(lam, R, t, PREC); arb_neg(lam, lam);
            /* lambda' over the cell: -(e1/e0)/v^2 + 2 log|e0|/v^3 */
            arb_set_ival(v, a, b);
            arb_div(t, c->e + 1, c->e, PREC);
            arb_mul(u, v, v, PREC); arb_div(t, t, u, PREC); arb_neg(t, t);
            arb_abs(u, c->e); arb_log(u, u, PREC); arb_mul_2exp_si(u, u, 1);
            arb_t v3; arb_init(v3); arb_pow_ui(v3, v, 3, PREC); arb_div(u, u, v3, PREC); arb_clear(v3);
            arb_add(t, t, u, PREC);
            if (arb_is_finite(t) && arb_is_finite(lam))
            {
                double l = arb_lb(lam) * (1 - 1e-15) - fmax(arb_ub(t), -arb_lb(t)) * c->len / 2 * (1 + 1e-12);
                if (l > best) best = l;
            }
            arb_clear(R);
        }
        LAMLO[i] = best;
        PMIN[i] = i ? fmin(PMIN[i - 1], best) : best;
    }
    /* sparse table */
    STK = 1;
    while ((1L << STK) <= NCELLS) STK++;
    ST = malloc(STK * sizeof(double *));
    ST[0] = SUPA;
    for (int k = 1; k < STK; k++)
    {
        ST[k] = malloc(NCELLS * sizeof(double));
        for (slong i = 0; i + (1L << k) <= NCELLS; i++) ST[k][i] = fmax(ST[k - 1][i], ST[k - 1][i + (1L << (k - 1))]);
    }
    /* w_c: the cells from 0 with N1 > 0 certified */
    WC = VS * VS;
    for (slong i = 0; i < NCELLS; i++)
    {
        double b = CELLS[i].mid + CELLS[i].len / 2;
        if (b <= VS) continue;
        if (n1_sign(CELLS + i) != 1) break;
        WC = b * b * (1 - 1e-12);
    }
    arb_set_d(v, UMAX);
    phis_envelope(m, 0, v, ctx, PREC);
    LAMU = mag_d(m) >= 1 ? 0 : -log(mag_d(m)) * (1 - 1e-12);
    mag_clear(m);
    arb_clear(v); arb_clear(t); arb_clear(u); arb_clear(lam); arb_clear(m2); arb_clear(m4); arb_clear(g0);
}

/* the envelope of phis_envelope (k = 0) in doubles, constants rounded up: for v >= 1,
   |phi(v)| <= EA v^{-EG} + EW e^{-EETA v} (EA = Aenv_0, EG = p_lo + 1, EW = 1.13 W_0, EETA <= eta) */
static double EA, EG, EW, EETA, EMOM;
static double env_d(double v)
{
    if (v < 1) return EMOM;
    /* pow_up and exp_up (one rounding each, no underflow; the exponent -EETA v moved up by a relative 1e-15, more than
       its 2 roundings), 3 more roundings, all below the factor 1 + 1e-12 */
    double e = (EA * pow_up(v, -EG) + EW * exp_up(-EETA * v * (1 - 1e-15))) * (1 + 1e-12);
    return e < EMOM ? e : EMOM;
}

/* sup of |phi| over [va, vb] inside cell i: |phi(mid + t)| <= |phi(mid) + phi'(mid) t| + sup|phi''| t^2/2, the
   linear part maximal at a vertex of P-range(phi(mid)) x P-range(phi'(mid)) x {ta, tb} (convex in each) */
static double cell_sup(slong i, double va, double vb)
{
    if (LC[i] < 0) return SUPA[i];
    double a = CELLS[i].mid - CELLS[i].len / 2, b = CELLS[i].mid + CELLS[i].len / 2;
    double ta = fmax(va, a) - CELLS[i].mid, tb = fmin(vb, b) - CELLS[i].mid;
    double lin = 0;
    double As[2] = {LA0[i], LA1[i]}, Bs[2] = {LB0[i], LB1[i]}, Ts[2] = {ta, tb};
    for (int x = 0; x < 2; x++)
        for (int y = 0; y < 2; y++)
            for (int z = 0; z < 2; z++) lin = fmax(lin, fabs(As[x] + Bs[y] * Ts[z]));
    /* ta, tb have at most 1 rounding and each |A + B t| at most 2 more, so the computed lin is below the true maximum
       by at most 3.4e-16 (max|A| + max|B| max|t|), which the slack term covers; the rest are positive terms with at
       most 5 roundings, below the factor 1 + 1e-12 */
    double sl = 1e-15 * (fmax(fabs(LA0[i]), fabs(LA1[i]))
                         + fmax(fabs(LB0[i]), fabs(LB1[i])) * fmax(fabs(ta), fabs(tb)));
    double r = (lin + LC[i] * fmax(ta * ta, tb * tb) / 2 + sl) * (1 + 1e-12) + 1e-300;
    return r < SUPA[i] ? r : SUPA[i];
}

/* sup of |phi| over [va, vb] (0 <= va <= vb) */
static double sup_phi(double va, double vb)
{
    double r = 0;
    if (va < UMAX)
    {
        slong i = cell_find(va), j = vb < UMAX ? cell_find(vb) : NCELLS - 1;
        if (j - i <= 3)
            for (slong l = i; l <= j; l++) r = fmax(r, cell_sup(l, va, vb));
        else
        {
            int k = 0;
            while ((1L << (k + 1)) <= j - i + 1) k++;
            r = fmax(ST[k][i], ST[k][j - (1L << k) + 1]);
        }
    }
    if (vb >= UMAX)
    {
        double e = env_d(fmax(va, UMAX));
        if (e > r) r = e > 1 ? 1 : e;
    }
    return r;
}

/* lower bound for Lam*(V) */
static double lamstar(double V)
{
    if (V < UMAX) return PMIN[cell_find(V)];
    double l = LAMU / (V * V) * (1 - 1e-15);    /* inf of lambda over [U, V] >= LAMU / V^2 */
    return fmin(PMIN[NCELLS - 1], l);
}



/* upper bound for B over the box (n <= 9: Jensen tail with k = n - 2; n >= 10: none). The box ends x1a, x1b, x2b are
   multiples of 2^-30 in [0, 1] (mid), so rmin and 1 - x1a are exact; x2a may not be (mid_rec), so rmax is rounded up.
   Each sqrt with its product has 2 or 3 roundings, below the factors 1 -+ 1e-15, and the products with ua, ub one
   more, still below them, so the arguments of sup_phi enclose the true ones. */
static double mid_box(int n, double x1a, double x1b, double x2a, double x2b, int R)
{
    double rmin = fmax(0, 1 - x1b - x2b), rmax = (1 - x1a - x2a) * (1 + 1e-15), mmax = fmin(x2b, rmax);
    double s1a = sqrt(x1a) * (1 - 1e-15), s1b = sqrt(x1b) * (1 + 1e-15), s2a = sqrt(x2a) * (1 - 1e-15),
           s2b = sqrt(x2b) * (1 + 1e-15), smb = sqrt(mmax) * (1 + 1e-15);
    int k = n - 2;
    double sj = n <= 9 && rmin > 0 ? sqrt(rmin / k) * (1 - 1e-15) : 0;
    int two = s2a >= s1a / 16;       /* both envelopes in the tail, else only the first (|phi(a_2 u)| <= 1) */
    double Uend = UMAX / (two ? s2a : s1a), acc = 0, u = 0;
    long nu = 0;
    while (u < Uend)
    {
        if (++nu > 1000000) die("mid_box: too many u-cells");
        double du = u < 4 ? 1.0 / (128 * R) : u / (512 * R);
        double ua = u, ub = fmin(u + du, Uend);
        double S1 = up25(sup_phi(s1a * ua, s1b * ub)), S2 = up25(sup_phi(s2a * ua, s2b * ub));
        double T = 1;
        if (rmin > 0)
        {
            /* the exponent has 4 roundings, below its factor 1 - 1e-12, so it is rounded toward zero */
            T = up25(exp_up(-rmin * ua * ua * lamstar(smb * ub) * (1 - 1e-12)));
            if (n <= 9 && mmax * ub * ub * (1 + 1e-15) <= WC)
            {
                double J = sup_phi(sj * ua, sqrt(rmin / k) * (1 + 1e-15) * ub), Jk = powN(J, k);
                if (Jk < T) T = Jk;
            }
        }
        acc += (ub - ua) * S1 * S2 * T;
        u = ub;
    }
    /* acc: positive terms with at most 5 roundings (exp_up one), fewer than 10^6 of them, below the factor 1 + 1e-9
       (S1, S2, T <= 1, so the floors up25 add at most 3e-25 (ub - ua) to a term).
       tail u >= Uend (a_i u >= UMAX (1 - 2^-52) >= 1, where the envelope holds; T <= 1): expand the product of the two
       envelopes; with int_U^oo u^{-g} e^{-c u} <= U^{-g} e^{-c U}/c and int_U^oo u^{-g} = U^{1-g}/(g - 1). Each term
       has one small factor, evaluated by one pow_up or exp_up (no underflow; the other factors are >= 1 or rates):
       (s1a s2a)^{-EG} U^{1-2EG} = U (s1a s2a U^2)^{-EG}, s1a^{-EG} U^{1-EG} = U (s1a U)^{-EG}, and
       (s1a U)^{-EG} e^{-e2 U} = exp(-(EG log(s1a U) + e2 U)) with log(s1a U) > 0 (UMAX >= 2, env_setup). The rates
       e1, e2 and e1 + e2 and the bases are rounded down, and the exponents of exp (sums of two positive terms, at most
       4 roundings) moved toward zero, all by factors 1 - 1e-15; the divisors 2EG - 1, EG - 1 are exact (EG in [3, 30]);
       every term has at most 8 roundings (pow_up and exp_up one each), below 1 + 1e-9. */
    double U = Uend, e1 = EETA * s1a * (1 - 1e-15), e2 = EETA * s2a * (1 - 1e-15), tail;
    if (two)
    {
        double e12 = (e1 + e2) * (1 - 1e-15);
        tail = EA * EA * U * pow_up(s1a * s2a * U * U * (1 - 1e-15), -EG) / (2 * EG - 1)
             + EA * EW * exp_up(-(EG * log(s1a * U * (1 - 1e-15)) + e2 * U) * (1 - 1e-15)) / e2
             + EA * EW * exp_up(-(EG * log(s2a * U * (1 - 1e-15)) + e1 * U) * (1 - 1e-15)) / e1
             + EW * EW * exp_up(-e12 * U * (1 - 1e-15)) / e12;
    }
    else
        tail = EA * U * pow_up(s1a * U * (1 - 1e-15), -EG) / (EG - 1) + EW * exp_up(-e1 * U * (1 - 1e-15)) / e1;
    tail *= 1 + 1e-9;
    return (acc * (1 + 1e-9) + tail) * tm_hi(NINV) * (1 + 1e-9);
}

#define MIDMIN (1.0 / 4096)
static long mid_nbox, mid_nfail, mid_ne12, mid_nfine;
static double mid_worst;
static FILE * mid_failf;

static double RHOE, QE;
static void mid_rec(int n, double x1a, double x1b, double x2a, double x2b, double target)
{
    /* clip to the region: x_2 <= x_1, x_1 + x_2 <= 1, x_2 >= (1 - x_1)/(n - 1) for n <= 9 (lo2 rounded down, 3
       roundings; 1 - x1a is exact as the box ends are multiples of 2^-30 in [0, 1]) */
    double lo2 = n <= 9 ? (1 - x1b) / (n - 1) * (1 - 1e-12) : 0;
    double a2 = fmax(x2a, lo2), b2 = fmin(x2b, fmin(x1b, 1 - x1a));
    if (a2 > b2) return;
    /* the zone of the local lemma at e12: tail mass rho <= RHOE and x_2 / x_1 >= QE on the whole box, i.e.
       1 - x1a - a2 <= RHOE and a2 >= QE x1b, decided exactly (ball arithmetic, exact for these doubles) */
    {
        arb_t r, q;
        arb_init(r); arb_init(q);
        arb_one(r); arb_set_d(q, x1a); arb_sub(r, r, q, 128); arb_set_d(q, a2); arb_sub(r, r, q, 128);
        arb_set_d(q, RHOE);
        int in = arb_le(r, q);
        arb_set_d(r, QE); arb_set_d(q, x1b); arb_mul(r, r, q, 128); arb_set_d(q, a2);
        in = in && arb_ge(q, r);
        arb_clear(r); arb_clear(q);
        if (in) { mid_ne12++; return; }
    }
    double B = mid_box(n, x1a, x1b, a2, b2, 1);
    mid_nbox++;
    if (B >= target && B < target + 0.01) { B = mid_box(n, x1a, x1b, a2, b2, 8); mid_nfine++; }
    if (B < target)
    {
        if (target - B < mid_worst) mid_worst = target - B;
        return;
    }
    if (x1b - x1a <= MIDMIN)
    {
        mid_nfail++;
        if (mid_failf && mid_nfail <= 20) fprintf(mid_failf, "%s[%.6f, %.6f, %.6f, %.6f, %.6e]", mid_nfail > 1 ? ", " : "",
                                                  x1a, x1b, a2, b2, B - target);
        return;
    }
    double xm = (x1a + x1b) / 2, ym = (x2a + x2b) / 2;
    mid_rec(n, x1a, xm, x2a, ym, target);
    mid_rec(n, xm, x1b, x2a, ym, target);
    mid_rec(n, x1a, xm, ym, x2b, target);
    mid_rec(n, xm, x1b, ym, x2b, target);
}

/* x_B: the smallest multiple of 1/1024 with max(eta_lo D, eta_hi D) <= log(target), D = h(x) + 1 - x - log 2 */
static double barthe_xB(double target)
{
    arb_t x, h, t, lt, el, eh;
    arb_init(x); arb_init(h); arb_init(t); arb_init(lt); arb_init(el); arb_init(eh);
    arb_set_d(t, target); arb_log(lt, t, PREC);
    arb_set_fmpq(t, ctx->plo, PREC); arb_inv(t, t, PREC); arb_set_d(el, 0.5); arb_sub(el, el, t, PREC);
    arb_set_fmpq(t, ctx->phi, PREC); arb_inv(t, t, PREC); arb_set_d(eh, 0.5); arb_sub(eh, eh, t, PREC);
    double res = 1;
    for (int i = 1024; i >= 512; i--)
    {
        arb_set_d(x, i / 1024.0);
        if (i == 1024) continue;
        arb_sub_ui(t, x, 1, PREC); arb_neg(t, t);            /* 1 - x */
        arb_log(h, t, PREC); arb_mul(h, h, t, PREC); arb_neg(h, h);
        arb_add(h, h, t, PREC);
        arb_const_log2(t, PREC); arb_sub(h, h, t, PREC);     /* D */
        arb_mul(t, h, el, PREC); arb_sub(t, t, lt, PREC);
        int ok1 = arb_is_nonpositive(t);
        arb_mul(t, h, eh, PREC); arb_sub(t, t, lt, PREC);
        int ok2 = arb_is_nonpositive(t);
        if (ok1 && ok2) res = i / 1024.0; else break;
    }
    arb_clear(x); arb_clear(h); arb_clear(t); arb_clear(lt); arb_clear(el); arb_clear(eh);
    return res;
}

static void env_setup(void);
static void mid(const char * slo, const char * shi, int n, double xF, double target, double rhoe, double qe, double t_setup)
{
    clock_t t0 = clock();
    double rs[] = {3.0, 2.5, 2.1, 1.7};
    for (int i = 0; i < 4 && VS == 0; i++)
    {
        double ws = rs[i] * 0.33 < 1.0 ? rs[i] * 0.33 : 1.0;
        if (series_lemma(ws, rs[i])) { VS = sqrt(ws) * (1 - 1e-12); SER_RS = rs[i]; SER_WS = ws; }
    }
    if (VS == 0) die("series lemma failed");
    mid_tables();
    env_setup();
    double xB = barthe_xB(target);
    RHOE = rhoe; QE = qe;
    mid_nbox = mid_nfail = mid_ne12 = mid_nfine = 0;
    mid_worst = 1e9;
    /* xF and target are read exactly (hex_arg) and printed back exactly (%a), so the driver can compare them with what
       it passed; the box arithmetic needs xF to be a multiple of 2^-30 (the driver passes multiples of 2^-24) */
    if (ldexp(xF, 30) != floor(ldexp(xF, 30)) || !(xF > 0 && xF < 1)) die("mid: x_F not a multiple of 2^-30 in (0, 1)");
    fp_check();
    printf("{\"p\": [\"%s\", \"%s\"], \"n\": %d, \"xF\": \"%a\", \"target\": \"%a\", \"rhoe\": \"%a\", \"qe\": \"%a\", \"xB\": %.10g, \"wc\": %.4f, "
           "\"fails\": [", slo, shi, n, xF, target, rhoe, qe, xB, WC);
    mid_failf = stdout;
    double h = 1.0 / 64;
    for (double x1 = xF; x1 < xB; x1 += h)
        for (double x2 = 0; x2 < 0.5; x2 += h)
            mid_rec(n, x1, fmin(x1 + h, xB), x2, x2 + h, target);
    fp_check();
    printf("], \"ok\": %d, \"boxes\": %ld, \"fine\": %ld, \"fail\": %ld, \"e12\": %ld, \"worst\": %.4e, \"t_setup\": %.1f, \"t\": %.1f}\n",
           mid_nfail == 0, mid_nbox, mid_nfine, mid_nfail, mid_ne12, mid_worst, t_setup, t_setup + (double) (clock() - t0) / CLOCKS_PER_SEC);
}

/* ------------------------------------------------------------------ the local lemma at e12
 *
 * x sorted, rho = 1 - x_1 - x_2, (a_1, a_2) = r (cos th, sin th), r = sqrt(1 - rho), W(u) = phi(a_1 u) phi(a_2 u),
 * R(u) = prod_{j >= 3} phi(a_j u), so N Phi = int_0^oo W R. L(w) = log phi(sqrt w) is concave on [0, w_c] (cells of
 * N1 > 0) with L(0) = 0, L'(0) = -g, g = m_2/2, so lambda >= g on (0, sqrt w_c] and Lam*(V) = g for V <= sqrt w_c;
 * with -L'' <= 2 A on [0, v_0^2], lambda(v) <= g + A v^2 for v <= v_0. Hence, with t = rho g u^2, every tail
 * argument a_j u <= sqrt(rho) u, sum x_j^2 <= rho^2 and T(u) = exp(-rho u^2 Lam*(sqrt(rho) u)) >= |R(u)|:
 *   R <= T = e^{-t} for u <= U_c = sqrt(w_c/rho);  R >= e^{-t - A rho^2 u^4} for u <= U = v_0/sqrt(rho).
 * Splitting W = W_+ - W_-:
 *   N Phi <= int W e^{-t} + A rho^2 int_0^U W_- u^4 e^{-t} + 2 int_U^oo W_- T + int_{U_c}^oo |W| T.
 * The first term is N F with F = r^{-1} G(2 rho g/r^2), G(s2) = (1/N) int w_th e^{-s2 u^2/2} (unit head w_th), and
 * Taylor in s2 with |G''| <= Q4/4 gives F <= r^{-1} V2 - rho g r^{-3} M2 + (g^2/2) rho^2 r^{-5} Q4, where (closed forms,
 * X_j iid with density e^{-|x|^p}/(2 Gamma(1+1/p)), k = cot th):
 *   V2 = (1/N) int w_th = 2^{1/p - 1/2} / (cos^p th + sin^p th)^{1/p} <= 1 (Ball's section is the 2D maximum),
 *   M2 = (1/N) int w_th u^2 = Gamma(1-1/p) (p-1) k^{p-2} (1+k^p)^{-2+1/p} 2^{1/p} / (sqrt2 Gamma(1+1/p) sin^3 th),
 *   Q4 = (1/N) int |w_th| u^4 <= (cos th sin th)^{-5/2} Q0 (Cauchy-Schwarz), Q0 = (1/N) int phi^2 v^4 = pi int (f'')^2 / N
 *      = 2^{1/2+1/p} / (2 Gamma(1+1/p)) [p^3 G(4-3/p) 2^{3/p-4} - 2 p^2 (p-1) G(3-3/p) 2^{3/p-3} + p (p-1)^2 G(2-3/p) 2^{3/p-2}].
 * So 1 - Phi >= rho [ (1 - V2)/rho + g M2 - V2 (r^{-1} - 1)/rho - (g^2/2) rho r^{-5} Q4 ] - (remainders), checked on
 * rho-cells (geometric, from rho_e down to rho_min) x theta-cells of [atan sqrt(q_e), pi/4]; the remainders from the
 * sup tables (W_- = 0 where the signs of the two factors are certified equal), and on (0, rho_min] from the envelope
 * (every remainder / rho is nondecreasing in rho there). At rho = 0, Phi = V2 <= 1. */

static signed char * SGN;      /* certified sign of phi on the cell (0: unknown) */
static int * SRUN;             /* index of the run of cells with one certified sign */

static void sign_runs(void)
{
    SGN = malloc(NCELLS);
    SRUN = malloc(NCELLS * sizeof(int));
    int run = 0;
    for (slong i = 0; i < NCELLS; i++)
    {
        cell_struct * c = CELLS + i;
        SGN[i] = c->zero ? 0 : arb_is_positive(c->e) ? 1 : arb_is_negative(c->e) ? -1 : 0;
        if (i > 0 && (SGN[i] != SGN[i - 1] || SGN[i] == 0)) run++;
        SRUN[i] = run;
    }
}

/* the certified sign of phi on [va, vb], or 0 */
static int sign_on(double va, double vb)
{
    if (vb >= UMAX) return 0;
    slong i = cell_find(va), j = cell_find(vb);
    if (SGN[i] == 0 || SRUN[i] != SRUN[j]) return 0;
    return SGN[i];
}

/* sup of -L'' on [0, v0^2]: the series bound on [0, VS^2], -L'' = N1/(4 v^4 phi^2) on the cells beyond */
static double negL2_sup(double v0)
{
    double r = SER_NL2;
    arb_t R, N1, N1p;
    arb_init(R); arb_init(N1); arb_init(N1p);
    mag_t m, lo;
    mag_init(m); mag_init(lo);
    for (slong i = 0; i < NCELLS; i++)
    {
        cell_struct * c = CELLS + i;
        double a = c->mid - c->len / 2, b = c->mid + c->len / 2;
        if (b <= VS) continue;
        if (a >= v0) break;
        if (c->zero) { r = INFINITY; break; }
        tm_range(R, &c->N1);
        n1_encl(N1, N1p, c);
        arb_get_mag(m, N1p);
        double nhi = arb_ub(R) + mag_d(m) * c->len / 2 * (1 + 1e-12);
        double plo = fmax(arb_lb(c->e), -arb_ub(c->e));
        if (!(plo > 0)) { r = INFINITY; break; }
        double av = fmax(a, VS * 0.5);
        double val = nhi / (4 * av * av * av * av * plo * plo) * (1 + 1e-10);
        if (val > r) r = val;
    }
    mag_clear(m); mag_clear(lo);
    arb_clear(R); arb_clear(N1); arb_clear(N1p);
    return r;
}

/* the envelope constants of mid / e12: EA, EW, EMOM rounded up (factors 1 + 1e-12 against 1 or 2 roundings; the
   double 1.13 exceeds 1/0.8856, phis.h); EG <= p_lo + 1 (fmpq_get_d rounds toward zero, and the factor 1 - 1e-15 moves
   it down by more than the rounding of the sum, 1.1e-16 (p_lo + 1)); EETA <= eta (eta is an exact binary number) */
static void env_setup(void)
{
    EA = mag_d(ctx->Aenv[0]) * (1 + 1e-12);
    EW = mag_d(ctx->W[0]) * 1.13 * (1 + 1e-12);
    EMOM = mag_d(ctx->mom[0]) * (1 + 1e-12);
    EG = fmpq_get_d(ctx->plo) * (1 - 1e-15) + 1;
    EETA = arf_get_d(arb_midref(ctx->eta), ARF_RND_DOWN) * (1 - 1e-15);
    if (UMAX < 2) die("UMAX < 2");
}

/* int_U^oo env(b1 u) env(b2 u) u^k du for b_i U >= UMAX (1 - 2^-52), UMAX >= 2 (env_setup), lower bounds b_i, k in
   {0, 4} (EG > 5 for k = 4). As in the
   tail of mid_box, each term has one small factor, evaluated by one pow_up or exp_up (no underflow):
   (b1 b2)^{-EG} U^{k+1-2EG} = U^{k+1} (b1 b2 U^2)^{-EG} and b1^{-EG} U^{k-EG} e^{-c2 U} =
   U^k exp(-(EG log(b1 U) + c2 U)), log(b1 U) > 0. The rates c1, c2, c and the bases are rounded down and the
   exponents of exp moved toward zero (factors 1 - 1e-15 against at most 4 roundings); the divisors 2EG - 1, 2EG - 5
   are exact (EG in [3, 30]). Every term has at most 20 roundings, below the factor 1 + 1e-9. */
static double env2_tail(double b1, double b2, double U, int k)
{
    double c1 = EETA * b1 * (1 - 1e-15), c2 = EETA * b2 * (1 - 1e-15), c = (c1 + c2) * (1 - 1e-15), r;
    double F1 = exp_up(-(EG * log(b1 * U * (1 - 1e-15)) + c2 * U) * (1 - 1e-15));    /* (b1 U)^{-EG} e^{-c2 U} */
    double F2 = exp_up(-(EG * log(b2 * U * (1 - 1e-15)) + c1 * U) * (1 - 1e-15));    /* (b2 U)^{-EG} e^{-c1 U} */
    double E12 = exp_up(-c * U * (1 - 1e-15));
    double P12 = pow_up(b1 * b2 * U * U * (1 - 1e-15), -EG);                          /* (b1 b2 U^2)^{-EG} */
    if (k == 0)
        r = EA * EA * U * P12 / (2 * EG - 1) + EA * EW * F1 / c2 + EA * EW * F2 / c1 + EW * EW * E12 / c;
    else
    {
        if (!(EG > 5)) die("env2_tail: EG <= 5");
        double U4 = U * U * U * U;
        r = EA * EA * U4 * U * P12 / (2 * EG - 5) + EA * EW * U4 * F1 / c2 + EA * EW * U4 * F2 / c1
          + EW * EW * E12 * (U4 / c + 4 * U * U * U / (c * c) + 12 * U * U / (c * c * c) + 24 * U / (c * c * c * c)
                             + 24 / (c * c * c * c * c));
    }
    return r * (1 + 1e-9);
}

static double E12_A, E12_G;    /* A (lambda <= g + A v^2 on [0, v0]) and a lower bound for g */

/* remainders on rho in [ra, rb], theta in [ta, tb] (all times 1/N): e1 = A rb^2 int_0^{U(ra)} W_- u^4 e^{-ra g ua^2},
   e23 = 2 int_{U(rb)}^oo W_- T + int_{Uc(rb)}^oo |W| T. With ra = 0: e1 / A rb^2 without the exponential and to oo. */
static void e12_rem(double ra, double rb, double ta, double tb, double v0, double * e1, double * e23)
{
    /* rounded outward: rr, rR and the sqrt below have at most 3 roundings, a1a .. a2b at most 3 more (sin and cos are
       correctly rounded, one rounding each), the products with ua, ub one more: below the factors 1 -+ 1e-15 */
    double rr = sqrt(1 - rb) * (1 - 1e-15), rR = sqrt(1 - ra) * (1 + 1e-15);
    double a1a = rr * cos(tb) * (1 - 1e-15), a1b = rR * cos(ta) * (1 + 1e-15);
    double a2a = rr * sin(ta) * (1 - 1e-15), a2b = rR * sin(tb) * (1 + 1e-15);
    /* rounded outward: the cells that meet [U(rb), oo), [Uc(rb), oo) or [0, U(ra)] are all counted */
    double Ulo = v0 / sqrt(rb) * (1 - 1e-15), Uhi = ra > 0 ? v0 / sqrt(ra) * (1 + 1e-15) : INFINITY,
           Uclo = sqrt(WC / rb) * (1 - 1e-15), srb = sqrt(rb) * (1 + 1e-15);
    double Uend = UMAX / a2a;           /* beyond, a_i u >= UMAX (1 - 2^-52) >= 1, where the envelope holds */
    double s1 = 0, s23 = 0, u = 0;
    long nu = 0;
    /* s1, s23: positive terms with at most 8 roundings (exp_up one), fewer than 10^6 of them, below 1 + 1e-9 */
    while (u < Uend)
    {
        if (++nu > 1000000) die("e12_rem: too many u-cells");
        double du = u < 8 ? 1.0 / 64 : u / 512;
        double ua = u, ub = fmin(u + du, Uend);
        double S1 = up25(sup_phi(a1a * ua, a1b * ub)), S2 = up25(sup_phi(a2a * ua, a2b * ub));
        int g1 = sign_on(a1a * ua, a1b * ub), g2 = sign_on(a2a * ua, a2b * ub);
        double Wm = (g1 && g1 == g2) ? 0 : S1 * S2;
        if (ua < Uhi)
        {
            /* the exponent ra g ua^2 has 3 roundings, moved toward zero by a relative 1e-15 */
            double ub4 = ub * ub * ub * ub;
            s1 += (ub - ua) * Wm * ub4 * (ra > 0 ? up25(exp_up(-(ra * E12_G * ua * ua) * (1 - 1e-15))) : 1);
        }
        if (ub > Ulo && ra > 0)
        {
            /* the exponent has 4 roundings, below its factor 1 - 1e-12 */
            double T = up25(exp_up(-ra * ua * ua * lamstar(srb * ub) * (1 - 1e-12)));
            s23 += (ub - ua) * 2 * Wm * T;
            if (ub > Uclo) s23 += (ub - ua) * S1 * S2 * T;
        }
        u = ub;
    }
    /* beyond Uend: both arguments >= UMAX; T <= 1, e^{-t} <= 1 */
    if (Uhi > Uend) s1 += env2_tail(a1a, a2a, Uend, 4);
    if (ra > 0) s23 += 3 * env2_tail(a1a, a2a, Uend, 0);
    /* the factors 1 + 1e-9 also cover the roundings of these products and of the division by ra (or rb) in e12 */
    double ni = tm_hi(NINV) * (1 + 1e-9);
    *e1 = E12_A * rb * rb * s1 * (1 + 1e-9) * ni;
    *e23 = s23 * (1 + 1e-9) * ni;
}

static void e12(const char * slo, const char * shi, double rhoe, double qe, double v0, double t_setup)
{
    clock_t t0 = clock();
    double rs[] = {3.0, 2.5, 2.1, 1.7};
    for (int i = 0; i < 4 && VS == 0; i++)
    {
        double ws = rs[i] * 0.33 < 1.0 ? rs[i] * 0.33 : 1.0;
        if (series_lemma(ws, rs[i])) { VS = sqrt(ws) * (1 - 1e-12); SER_RS = rs[i]; SER_WS = ws; }
    }
    if (VS == 0) die("series lemma failed");
    mid_tables();
    sign_runs();
    env_setup();
    if (v0 * v0 * (1 + 1e-15) > WC) die("e12: v0 beyond the concavity range");   /* v0^2 rounded up */
    E12_A = negL2_sup(v0) / 2;
    /* closed-form constants on NP pieces of P (worst case over the pieces, componentwise) */
    slong prec = PREC;
    enum { NP = 16, NT = 32 };
    /* thE <= atan(sqrt(q_e)) and thM >= pi/4 (3 and 2 roundings against 1e-12); the theta-cells share their double
       ends, from thE to thM (the last end is set to thM) */
    double thE = atan(sqrt(qe)) * (1 - 1e-12), thM = M_PI / 4 * (1 + 1e-12);
    static double omV[NT], V2H[NT], C1[NT], GQ[NT];
    for (int it = 0; it < NT; it++) { omV[it] = 1; V2H[it] = 0; C1[it] = 1e300; GQ[it] = 0; }
    double glo = 1e300, Q0hi = 0;
    arb_t P, t, u, w, g, gl2, Q0, G1, th, cs, sn, V2, M2, k, A;
    arb_init(P); arb_init(t); arb_init(u); arb_init(w); arb_init(g); arb_init(gl2); arb_init(Q0); arb_init(G1);
    arb_init(th); arb_init(cs); arb_init(sn); arb_init(V2); arb_init(M2); arb_init(k); arb_init(A);
    for (int ip = 0; ip < NP; ip++)
    {
        fmpq_t a, b, d;
        fmpq_init(a); fmpq_init(b); fmpq_init(d);
        fmpq_sub(d, ctx->phi, ctx->plo);
        fmpq_mul_si(a, d, ip); fmpq_div_fmpz(a, a, (fmpz[]){NP}); fmpq_add(a, a, ctx->plo);
        fmpq_mul_si(b, d, ip + 1); fmpq_div_fmpz(b, b, (fmpz[]){NP}); fmpq_add(b, b, ctx->plo);
        arb_set_fmpq(P, a, prec); arb_set_fmpq(t, b, prec); arb_union(P, P, t, prec);
        fmpq_clear(a); fmpq_clear(b); fmpq_clear(d);
        arb_inv(t, P, prec); arb_gamma(u, t, prec);
        arb_mul_ui(t, t, 3, prec); arb_gamma(g, t, prec); arb_div(g, g, u, prec); arb_mul_2exp_si(g, g, -1);
        arb_mul(gl2, g, g, prec); arb_mul_2exp_si(gl2, gl2, -1);
        arb_inv(t, P, prec); arb_add_ui(t, t, 1, prec); arb_gamma(G1, t, prec);
        {
            arb_t br, e, three, pm1;
            arb_init(br); arb_init(e); arb_init(three); arb_init(pm1);
            arb_sub_ui(pm1, P, 1, prec);
            arb_set_ui(three, 3); arb_div(three, three, P, prec);
            arb_zero(br);
            for (int j = 0; j < 3; j++)
            {
                arb_set_ui(t, 4 - j); arb_sub(t, t, three, prec); arb_gamma(u, t, prec);
                arb_neg(t, t); arb_set_ui(e, 2); arb_pow(e, e, t, prec); arb_mul(u, u, e, prec);
                if (j == 0) { arb_pow_ui(t, P, 3, prec); arb_mul(u, u, t, prec); }
                if (j == 1) { arb_mul(t, P, P, prec); arb_mul(t, t, pm1, prec); arb_mul_2exp_si(t, t, 1); arb_mul(u, u, t, prec); arb_neg(u, u); }
                if (j == 2) { arb_mul(t, pm1, pm1, prec); arb_mul(t, t, P, prec); arb_mul(u, u, t, prec); }
                arb_add(br, br, u, prec);
            }
            arb_inv(t, P, prec); arb_set_d(u, 0.5); arb_add(t, t, u, prec); arb_set_ui(e, 2); arb_pow(e, e, t, prec);
            arb_mul(Q0, br, e, prec); arb_div(Q0, Q0, G1, prec); arb_mul_2exp_si(Q0, Q0, -1);
            arb_clear(br); arb_clear(e); arb_clear(three); arb_clear(pm1);
        }
        glo = fmin(glo, arb_lb(g));
        Q0hi = fmax(Q0hi, arb_ub(Q0));
        double gl2Q0 = arb_ub(gl2) * arb_ub(Q0) * (1 + 1e-12);
        for (int it = 0; it < NT; it++)
        {
            double ta = thE + (thM - thE) * it / NT, tb = it + 1 == NT ? thM : thE + (thM - thE) * (it + 1) / NT;
            arb_set_ival(th, ta, tb);
            arb_cos(cs, th, prec); arb_sin(sn, th, prec);
            arb_pow(t, cs, P, prec); arb_pow(u, sn, P, prec); arb_add(t, t, u, prec);
            arb_inv(u, P, prec); arb_pow(t, t, u, prec);
            arb_inv(u, P, prec); arb_set_d(w, 0.5); arb_sub(u, u, w, prec); arb_set_ui(w, 2); arb_pow(w, w, u, prec);
            arb_div(V2, w, t, prec);
            arb_div(k, cs, sn, prec);
            arb_pow(A, k, P, prec); arb_add_ui(A, A, 1, prec);
            arb_inv(t, P, prec); arb_sub_ui(t, t, 2, prec); arb_pow(A, A, t, prec);
            arb_sub_ui(t, P, 2, prec); arb_pow(u, k, t, prec); arb_mul(M2, A, u, prec);
            arb_inv(t, P, prec); arb_sub_ui(t, t, 1, prec); arb_neg(t, t); arb_gamma(u, t, prec); arb_mul(M2, M2, u, prec);
            arb_sub_ui(t, P, 1, prec); arb_mul(M2, M2, t, prec);
            arb_inv(t, P, prec); arb_set_ui(w, 2); arb_pow(w, w, t, prec); arb_mul(M2, M2, w, prec);
            arb_sqrt_ui(t, 2, prec); arb_div(M2, M2, t, prec); arb_div(M2, M2, G1, prec);
            arb_pow_ui(t, sn, 3, prec); arb_div(M2, M2, t, prec);
            arb_mul(M2, M2, g, prec);                                                 /* g M2 */
            /* V2 <= 1 (power means), so 1 - V2 >= max(0, 1 - ub V2), rounded down */
            omV[it] = fmin(omV[it], fmax(0, (1 - arb_ub(V2)) * (1 - 1e-15)));
            V2H[it] = fmax(V2H[it], fmin(1, arb_ub(V2)));
            if (!(arb_lb(M2) > 0)) die("e12: M2 not positive");
            C1[it] = fmin(C1[it], arb_lb(M2) * (1 - 1e-12));
            arb_mul(t, cs, sn, prec); arb_set_d(u, -2.5); arb_pow(t, t, u, prec);
            GQ[it] = fmax(GQ[it], arb_ub(t) * gl2Q0 * (1 + 1e-12));
        }
    }
    E12_G = glo;
    double rmin = 0;
    fp_check();
    printf("{\"p\": [\"%s\", \"%s\"], \"rhoe\": \"%a\", \"qe\": \"%a\", \"v0\": \"%a\", \"wc\": %.4f, \"A\": %.6g, \"g\": %.6f, \"Q0\": %.6g, \"fails\": [",
           slo, shi, rhoe, qe, v0, WC, E12_A, glo, Q0hi);
    int nfail = 0, ncell = 0;
    double worst = 1e9;
    for (int it = 0; it < NT; it++)
    {
        double ta = thE + (thM - thE) * it / NT, tb = it + 1 == NT ? thM : thE + (thM - thE) * (it + 1) / NT;
        double V2hi = V2H[it], c1 = C1[it], om = omV[it], gq = GQ[it];
        /* rho-cells */
        double rb = rhoe;
        while (1)
        {
            double ra = rb / 1.1;
            int last = 0;
            /* lower bounds a1a <= a_1, a2a <= a_2 for rho <= rb (4 roundings each, sin and cos correctly rounded) and
               Ulo <= U(rb) = v0/sqrt(rb) (3 roundings), all below the factors 1 - 1e-15 */
            double a1a = sqrt(1 - rb) * cos(tb) * (1 - 1e-15), a2a = sqrt(1 - rb) * sin(ta) * (1 - 1e-15);
            double Ulo = v0 / sqrt(rb) * (1 - 1e-15);
            if (ra < 1e-7)
            {
                /* (0, rb] in one step once U(rb) is beyond the table range and the exponential tail term is
                   increasing in rho (true when 2 eta a_2 U(rho) > 2; the product has 3 roundings, below 1e-15);
                   otherwise one more ordinary cell [ra, rb] */
                last = Ulo * a2a * (1 - 1e-15) >= UMAX && EETA * 2 * a2a * Ulo * (1 - 1e-15) > 2.02;
                if (last) rmin = rb;
            }
            double rr = 1 - rb;
            double sr = sqrt(rr);                /* (1/sqrt(rr) - 1)/rb = 1/(sr (1 + sr)), increasing in rb */
            /* lhs = pos - X - Y: the subtracted terms are upper bounds (at most 7 roundings against 1e-12 each) and
               pos is rounded down by the factor 1 - 1e-15 (2 roundings in pos, 2 in the differences) */
            double pos = om / rb + c1, X = V2hi / (sr * (1 + sr)) * (1 + 1e-12);
            double Y = gq * rb * pow(rr, -2.5) * (1 + 1e-12);
            double lhs = pos * (1 - 1e-15) - (X + Y);
            double e1, e23;
            if (last)
            {
                double s1, d;
                e12_rem(0, rb, ta, tb, v0, &s1, &d);            /* A rb^2 int W_- u^4 (no exponential) */
                e1 = s1 / rb;
                e23 = 3 * env2_tail(a1a, a2a, Ulo, 0) * tm_hi(NINV) * (1 + 1e-9) / rb;
            }
            else
            {
                e12_rem(ra, rb, ta, tb, v0, &e1, &e23);
                e1 /= ra; e23 /= ra;
            }
            /* the sum of the four upper bounds loses at most 3 roundings, covered by the slack of each (1e-12, 1e-9) */
            double mg = pos * (1 - 1e-15) - (X + Y + e1 + e23);
            ncell++;
            if (mg < worst) worst = mg;
            if (!(mg > 0))
            {
                if (nfail < 20) printf("%s[%.6f, %.6f, %.3e, %.3e, %.4e, %.3e, %.3e]", nfail ? ", " : "", ta, tb, ra, rb, lhs, e1, e23);
                nfail++;
            }
            if (last) break;
            rb = ra;
        }
    }
    fp_check();
    printf("], \"ok\": %d, \"cells\": %d, \"fail\": %d, \"worst\": %.4e, \"rhomin\": %.3e, \"t_setup\": %.1f, \"t\": %.1f}\n",
           nfail == 0, ncell, nfail, worst, rmin, t_setup, t_setup + (double) (clock() - t0) / CLOCKS_PER_SEC);
    arb_clear(th); arb_clear(cs); arb_clear(sn); arb_clear(V2); arb_clear(M2); arb_clear(k); arb_clear(A);
    arb_clear(P); arb_clear(t); arb_clear(u); arb_clear(w); arb_clear(g); arb_clear(gl2); arb_clear(Q0); arb_clear(G1);
}

/* ------------------------------------------------------------------ concavity for large s
 *
 * Q(s) = int |phi|^{s-2} [N1/(4s) - N2^2] dv. On [0, V_a], V_a^2 = w_a <= WS, phi = e^{l(v)} with l(v) = L(v^2) =
 * sum_k l_k v^{2k} (l_1 = -g), and N1 = phi^2 (v l' - v^2 l''), N2 = phi (l - v l'/2), so the integrand is
 * phi^s [A/(4s) - B^2] with A = -sum_k 4k(k-1) l_k v^{2k} and B = sum_k (1-k) l_k v^{2k} (the k = 1 terms vanish).
 * With l_2 < 0 (negative excess kurtosis) and the bounds, for w = v^2 <= w_a,
 *     A >= v^4 (8|l_2| - K_A),  |B| <= K_B v^4,  -g w - K_l w^2 <= l <= -g w (L concave on [0, WS]),
 * (l_3..l_KS from the logarithm of the moment series, Cauchy's bound ML RS^-k beyond) and Gaussian moments
 * M_m(s) = int_0^oo e^{-s g v^2} v^m dv = Gamma((m+1)/2) / (2 (s g)^{(m+1)/2}):
 *     s^{7/2} Q(s) >= (8|l_2| - K_A)/4 [s^{5/2} M_4 - s^{5/2} T_4(s) - K_l s^{7/2} M_8] - K_B^2 s^{7/2} M_8 - s^{7/2} Far(s),
 * T_4(s) = int_{V_a}^oo e^{-s g v^2} v^4 <= e^{-a V^2} (a^2 V^4 + 2 a V^2 + 2) / (2 a^3 V) (a = s g), and
 * Far(s) = int_{V_a}^oo |phi|^{s-2} (|N1|/(4s) + N2^2) <= theta_a^{s - S0} QABS(S0) for s >= S0, theta_a = sup_{v >= V_a} |phi|.
 * Every s-dependent term is nonincreasing in s for s >= SB (checked: a V_a^2 >= 3 at SB, SB log(1/theta_a) >= 3.5), so
 * the bound at SB holds for all s >= SB. Returns the bound for s^{7/2} Q(s) / N (worst over 32 pieces of P). */
static double large_s(double SB, double wa, double S0, double qabs0_hi, double theta_a, double * l2out)
{
    slong prec = 160;
    if (!(wa <= SER_WS)) die("large_s: w_a");
    arb_ptr c = _arb_vec_init(KS + 1), l = _arb_vec_init(KS + 1);
    arb_t P, t, u, m, g0, del, ML, fac, KA, KB, KL, x, g, l2a, res, worst;
    arb_struct * all[] = {P, t, u, m, g0, del, ML, fac, KA, KB, KL, x, g, l2a, res, worst};
    for (int i = 0; i < 16; i++) arb_init(all[i]);
    /* x = wa/RS (a ball) <= 0.4: tail ratios (k+1)/(k-1) x <= 1/2 */
    arb_set_d(x, wa); arb_set_d(t, SER_RS); arb_div(x, x, t, prec);
    arb_set_d(t, 0.4);
    if (!arb_le(x, t)) die("large_s: w_a");
    double best = 1e300, l2max = -1e300;
    for (int i = 0; i < 32; i++)
    {
        fmpq_t a, b, d;
        fmpq_init(a); fmpq_init(b); fmpq_init(d);
        fmpq_sub(d, ctx->phi, ctx->plo);
        fmpq_mul_si(a, d, i); fmpq_div_fmpz(a, a, (fmpz[]){32}); fmpq_add(a, a, ctx->plo);
        fmpq_mul_si(b, d, i + 1); fmpq_div_fmpz(b, b, (fmpz[]){32}); fmpq_add(b, b, ctx->plo);
        arb_set_fmpq(P, a, prec); arb_set_fmpq(t, b, prec); arb_union(P, P, t, prec);
        fmpq_clear(a); fmpq_clear(b); fmpq_clear(d);
        arb_inv(t, P, prec); arb_gamma(g0, t, prec);
        arb_zero(del); arb_one(fac);
        for (slong k = 0; k <= KD; k++)
        {
            arb_set_ui(t, 2 * k + 1); arb_div(t, t, P, prec); arb_gamma(m, t, prec); arb_div(m, m, g0, prec);
            if (k > 0) arb_mul_ui(fac, fac, (2 * k - 1) * (2 * k), prec);
            arb_div(u, m, fac, prec);
            if (k <= KS) { arb_set(c + k, u); if (k & 1) arb_neg(c + k, c + k); }
            if (k >= 1)
            {
                arb_set_d(t, SER_RS); arb_pow_ui(t, t, k, prec); arb_mul(t, t, u, prec);
                arb_add(del, del, t, prec);
                if (k == KD)
                {
                    if (!tail_ratio_ok(P, SER_RS, k, prec)) die("large_s: slow tail");
                    arb_add(del, del, t, prec);
                }
            }
        }
        arb_get_ubound_arf(arb_midref(t), del, prec); mag_zero(arb_radref(t));
        if (arf_cmp_d(arb_midref(t), 0.95) > 0) die("large_s: delta");
        arb_sub_ui(ML, t, 1, prec); arb_neg(ML, ML); arb_log(ML, ML, prec); arb_neg(ML, ML);
        _arb_poly_log_series(l, c, KS + 1, KS + 1, prec);
        /* K_A, K_B, K_l */
        arb_zero(KA); arb_zero(KB); arb_zero(KL);
        arb_abs(l2a, l + 2);
        arb_add(KB, KB, l2a, prec);
        arb_add(KL, KL, l2a, prec);
        for (slong k = 3; k <= KS; k++)
        {
            arb_abs(t, l + k);
            arb_set_d(u, wa); arb_pow_ui(u, u, k - 2, prec); arb_mul(t, t, u, prec);      /* |l_k| w_a^{k-2} */
            arb_add(KL, KL, t, prec);
            arb_mul_ui(u, t, k - 1, prec); arb_add(KB, KB, u, prec);
            arb_mul_ui(u, t, 4 * k * (k - 1), prec); arb_add(KA, KA, u, prec);
        }
        /* Cauchy tail k > KS: |l_k| w_a^{k-2} <= ML RS^-2 x^{k-2}, x = w_a/RS <= 1/2; sum_{k > KS} k(k-1) x^{k-2} <= 2 (KS+1) KS x^{KS-1} */
        arb_pow_ui(t, x, KS - 1, prec); arb_mul(t, t, ML, prec);
        arb_set_d(u, SER_RS); arb_mul(u, u, u, prec); arb_div(t, t, u, prec);           /* ML RS^-2 x^{KS-1} */
        arb_mul_ui(u, t, 2, prec); arb_add(KL, KL, u, prec);
        arb_mul_ui(u, t, 2 * KS, prec); arb_add(KB, KB, u, prec);
        arb_mul_ui(u, t, 8 * (KS + 1) * KS, prec); arb_add(KA, KA, u, prec);
        /* g = -l_1, l_2 < 0 */
        arb_neg(g, l + 1);
        if (!arb_is_negative(l + 2)) die("large_s: l_2 not negative");
        l2max = fmax(l2max, arb_ub(l + 2));
        /* main: (8|l_2| - K_A)/4 [Gamma(5/2)/(2 g^{5/2}) - SB^{5/2} T4(SB) - K_l Gamma(9/2)/(2 g^{9/2} SB)] - K_B^2 Gamma(9/2)/(2 g^{9/2} SB) */
        arb_mul_ui(res, l2a, 8, prec); arb_sub(res, res, KA, prec);
        if (!arb_is_positive(res)) die("large_s: 8|l_2| <= K_A");
        arb_mul_2exp_si(res, res, -2);
        arb_t G52, G92, br, aV;
        arb_init(G52); arb_init(G92); arb_init(br); arb_init(aV);
        arb_set_d(t, 2.5); arb_gamma(G52, t, prec);
        arb_set_d(t, 4.5); arb_gamma(G92, t, prec);
        arb_set_d(t, 2.5); arb_pow(t, g, t, prec); arb_mul_2exp_si(t, t, 1); arb_div(br, G52, t, prec);
        /* T4 at SB: a = SB g, V = sqrt(wa) */
        arb_set_d(t, SB); arb_mul(aV, t, g, prec);                     /* a */
        arb_set_d(u, wa); arb_mul(u, u, aV, prec);                    /* a V^2 */
        if (!(arb_lb(u) >= 3)) die("large_s: a V^2 < 3");
        arb_t T4; arb_init(T4);
        arb_mul(T4, u, u, prec); arb_mul_2exp_si(t, u, 1); arb_add(T4, T4, t, prec); arb_add_ui(T4, T4, 2, prec);
        arb_neg(t, u); arb_exp(t, t, prec); arb_mul(T4, T4, t, prec);
        arb_pow_ui(t, aV, 3, prec); arb_mul_2exp_si(t, t, 1); arb_div(T4, T4, t, prec);
        arb_set_d(t, sqrt(wa) * (1 - 1e-15)); arb_div(T4, T4, t, prec);   /* <= V (2 roundings), so T4 is larger */
        arb_set_d(t, SB); arb_set_d(u, 2.5); arb_pow(t, t, u, prec); arb_mul(T4, T4, t, prec);   /* SB^{5/2} T4 */
        arb_sub(br, br, T4, prec);
        arb_set_d(t, 4.5); arb_pow(t, g, t, prec); arb_mul_2exp_si(t, t, 1); arb_set_d(u, SB); arb_mul(t, t, u, prec);
        arb_div(u, G92, t, prec);                                      /* Gamma(9/2)/(2 g^{9/2} SB) */
        arb_mul(t, KL, u, prec); arb_sub(br, br, t, prec);
        arb_mul(res, res, br, prec);
        arb_mul(t, KB, KB, prec); arb_mul(t, t, u, prec); arb_sub(res, res, t, prec);
        arb_clear(G52); arb_clear(G92); arb_clear(br); arb_clear(aV); arb_clear(T4);
        double lo = arb_lb(res);
        if (lo < best) best = lo;
    }
    /* times 1/N; minus the far part SB^{7/2} theta_a^{SB - S0} QABS(S0)/N (QABS already divided by N) */
    arb_set_d(t, theta_a); arb_log(t, t, prec); arb_set_d(u, -SB); arb_mul(t, t, u, prec);
    arb_set_d(u, 3.5);
    if (!(SB >= S0 && arb_ge(t, u))) die("large_s: theta_a");      /* SB log(1/theta_a) >= 3.5, in ball arithmetic */
    /* far: the exponent (SB - S0) log(theta_a) <= 0 has 3 roundings (relative 3.4e-16), so moving it up by a relative
       1e-15 and exp_up give an upper bound; the 4 roundings of the product are below the factor 1 + 1e-9 */
    double far = pow(SB, 3.5) * exp_up((SB - S0) * log(theta_a) * (1 - 1e-15)) * qabs0_hi * (1 + 1e-9);
    double ninv_lo = tm_lo(NINV);
    /* a lower bound if best > 0 (2 roundings against 1e-12); if best <= 0 then r < 0 and nothing is claimed */
    double r = best * ninv_lo * (1 - 1e-12) - far;
    *l2out = l2max;
    _arb_vec_clear(c, KS + 1); _arb_vec_clear(l, KS + 1);
    for (int i = 0; i < 16; i++) arb_clear(all[i]);
    return r;
}

static void print_mag_list(const char * name, double (* a)[3], int n)
{
    printf("\"%s\": [", name);
    for (int i = 0; i < n; i++) printf("%s[\"%a\", \"%a\", %.6e]", i ? ", " : "", a[i][0], a[i][1], a[i][2]);
    printf("]");
}

static void flat(const char * slo, const char * shi, double t_setup)
{
    clock_t t0 = clock();
    /* 1. the series lemma */
    double rs[] = {3.0, 2.5, 2.1, 1.7};
    for (int i = 0; i < 4 && VS == 0; i++)
    {
        double ws = rs[i] * 0.33 < 1.0 ? rs[i] * 0.33 : 1.0;
        if (series_lemma(ws, rs[i])) { VS = sqrt(ws) * (1 - 1e-12); SER_RS = rs[i]; SER_WS = ws; }
    }
    if (VS == 0) die("series lemma failed");
    /* 2. concavity: Q > 0 on geometric s-cells from SMID down; s_q = lower end of the passing range */
    static double conc[4000][3];
    int nc = 0;
    double sq = SMID, cqmin = 1e300;
    tm_t q;
    tm_init(q);
    {
        double sb = SMID;
        while (sb > SQMIN)
        {
            double sa = sb / 1.02;
            if (sa < SQMIN) sa = SQMIN;
            int ok = 0;
            double lo = 0;
            for (int tries = 0; tries < 4 && !ok; tries++)
            {
                bracket_integral(q, BQLOW, sa, sb);
                tm_mul(q, q, NINV);
                lo = tm_lo(q);
                if (lo > 0) ok = 1;
                else sa = (sa + sb) / 2;
            }
            if (!ok) break;
            if (nc == 4000) die("concavity: too many cells");
            conc[nc][0] = sa; conc[nc][1] = sb; conc[nc][2] = lo;   /* -G''(t)/sqrt(t) >= lo on [sa, sb] */
            nc++;
            double c3 = pow(sa, 3.5) * lo * (1 - 1e-15);              /* lo > 0; 3 roundings */
            if (c3 < cqmin) cqmin = c3;
            sq = sa;
            sb = sa;
        }
    }
    if (sq > 4.8) die("concavity fails above 4.8");
    /* 2b. concavity on [SMID, SBIG] (cells growing by 1.05) and the large-s lemma beyond; A10 = inf_{t >= 10} t^{7/2} Q(t)/N */
    double chmin = 1e300, a10 = 1e300, large = 0, l2hi = 0, thA = 0, wa = 0, sbig = SBIG;
    {
        double sa = SMID;
        while (sa < SBIG)
        {
            double sb = fmin(sa * 1.05, SBIG);
            bracket_integral(q, BQLOW, sa, sb);
            tm_mul(q, q, NINV);
            double lo = tm_lo(q);
            if (!(lo > 0)) break;            /* the cells lose relative accuracy at large s; the lemma takes over */
            double c3 = pow(sa, 3.5) * lo * (1 - 1e-15);
            if (c3 < chmin) chmin = c3;
            sa = sb;
        }
        sbig = sa;
        if (sbig < 200) die("concavity cells fail below 200");
        for (int i = 0; i < nc; i++)
            if (conc[i][1] > 10)
            {
                double c3 = pow(fmax(conc[i][0], 10), 3.5) * conc[i][2] * (1 - 1e-15);
                if (c3 < a10) a10 = c3;
            }
        if (chmin < a10) a10 = chmin;
        /* the large-s lemma */
        double S0 = sbig / 2;
        bracket_integral(q, BQABS, S0, S0);
        tm_mul(q, q, NINV);
        double qabs0 = tm_hi(q);
        arb_t gl, t; arb_init(gl); arb_init(t);
        arb_inv(t, ctx->P, PREC); arb_gamma(gl, t, PREC); arb_mul_ui(t, t, 3, PREC); arb_gamma(t, t, PREC);
        arb_div(gl, t, gl, PREC); arb_mul_2exp_si(gl, gl, -1);
        wa = fmax(0.05, 16 / (sbig * arb_lb(gl)));       /* a heuristic choice; large_s checks what it needs */
        arb_clear(gl); arb_clear(t);
        double Va = sqrt(wa) * (1 - 1e-15);               /* <= sqrt(wa): no cell meeting [sqrt(wa), oo) is skipped */
        mag_t m; mag_init(m);
        for (slong i = 0; i < NCELLS; i++)
        {
            cell_struct * c = CELLS + i;
            if (c->mid + c->len / 2 <= Va) continue;
            arb_get_mag(m, c->e);
            if (mag_get_d(m) > thA) thA = mag_get_d(m);
        }
        arb_t v; arb_init(v); arb_set_d(v, UMAX);
        phis_envelope(m, 0, v, ctx, PREC);
        if (mag_get_d(m) > thA) thA = mag_get_d(m);
        arb_clear(v); mag_clear(m);
        if (!(thA < 1)) die("large_s: theta_a >= 1");
        large = large_s(sbig, wa, S0, qabs0, thA, &l2hi);
        if (!(large > 0)) die("large_s: bound not positive");
        if (large < a10) a10 = large;
    }
    double tconc = (double) (clock() - t0) / CLOCKS_PER_SEC;
    /* 3. G(N), G'(N) */
    tm_t GN[NHI + 1], G1N[NHI + 1];
    for (int N = NLO; N <= NHI; N++) { tm_init(GN[N]); tm_init(G1N[N]); Gd(GN[N], 0, N); Gd(G1N[N], 1, N); }
    /* 4. tangent checks on cells below s_q */
    static double tan_[NHI + 1][1000][3];
    int ntan[NHI + 1], active[NHI + 1];
    double sF[NHI + 1];
    for (int N = NLO; N <= NHI; N++) { ntan[N] = 0; active[N] = 1; sF[N] = sq; }
    {
        tm_t g, g1, d, e, w2;
        tm_init(g); tm_init(g1); tm_init(d); tm_init(e); tm_init(w2);
        arb_t a;
        arb_init(a);
        double sb = sq;
        int nact = NHI - NLO + 1;
        while (nact > 0 && sb > SMIN + 1e-12)
        {
            /* cells of length 1/32 above 2 and 1/64 below, on the grid of multiples (exact doubles) */
            double h = sb > 2 ? 1.0 / 32 : 1.0 / 64;
            double sa = (ceil(sb / h) - 1) * h;
            double sm = (sa + sb) / 2, r = fmax(sb - sm, sm - sa);   /* exact differences: [sm - r, sm + r] covers [sa, sb] */
            Gd(g, 0, sm); Gd(g1, 1, sm);
            double B;
            int second = sa >= 2 - 1e-12;
            if (second)
            {
                bracket_integral(w2, BQABS, sa, sb);
                tm_mul(w2, w2, NINV);
                B = tm_hi(w2) * sqrt(sb) * (1 + 1e-12);           /* >= sup |G''| on the cell */
            }
            else
            {
                bracket_integral(w2, BJABS, sa, sb);
                tm_mul(w2, w2, NINV);
                B = tm_hi(w2) * sqrt(sb) * (1 + 1e-12);           /* >= sup |G'| on the cell */
            }
            for (int N = NLO; N <= NHI; N++)
            {
                if (!active[N]) continue;
                /* (l_N - G)(sm) = G(N) + G'(N)(sm - N) - G(sm) */
                arb_set_d(a, sm); arb_sub_ui(a, a, N, PREC);
                tm_set(e, GN[N]);
                tm_addmul(e, G1N[N], a);
                tm_sub(e, e, g);
                double lo = tm_lo(e);
                double low;
                if (second)
                {
                    tm_sub(d, G1N[N], g1);
                    double sl = fmax(fabs(tm_lo(d)), fabs(tm_hi(d)));
                    low = lo * (1 - 1e-15) - (sl * r + B * r * r / 2) * (1 + 1e-12);   /* R3; 4 roundings in (...) */
                }
                else
                {
                    double sl = fmax(fabs(tm_lo(G1N[N])), fabs(tm_hi(G1N[N])));
                    low = lo * (1 - 1e-15) - (sl + B) * r * (1 + 1e-12);
                }
                if (getenv("BG_DEBUG")) fprintf(stderr, "N=%d cell [%g, %g]: value lo %.4e, low %.4e, B %.3e\n", N, sa, sb, lo, low, B);
                if (low > 0)
                {
                    tan_[N][ntan[N]][0] = sa; tan_[N][ntan[N]][1] = sb; tan_[N][ntan[N]][2] = low;
                    ntan[N]++;
                    sF[N] = sa;
                }
                else { active[N] = 0; nact--; }
            }
            sb = sa;
        }
        arb_clear(a);
        tm_clear(g); tm_clear(g1); tm_clear(d); tm_clear(e); tm_clear(w2);
    }
    double ttan = (double) (clock() - t0) / CLOCKS_PER_SEC - tconc;
    /* 5. the negative parts: D_N for odd N, and theta_- and int_{phi < 0} phi^2 for the bound for larger n */
    tm_t D[NHI + 1], D2;
    tm_init(D2);
    bracket_integral(D2, BDNEG, 2, 2);
    tm_mul(D2, D2, NINV);
    for (int N = NLO; N <= NHI; N += 2)
    {
        tm_init(D[N]);
        bracket_integral(D[N], BDNEG, N, N);
        arb_t r2; arb_init(r2); arb_set_ui(r2, N); arb_sqrt(r2, r2, PREC); arb_mul_2exp_si(r2, r2, 1);
        tm_scale(D[N], D[N], r2);
        tm_mul(D[N], D[N], NINV);
        arb_clear(r2);
    }
    double theta = 0;
    {
        mag_t m;
        mag_init(m);
        for (slong i = 0; i < NCELLS; i++)
        {
            cell_struct * c = CELLS + i;
            if (!c->zero && arb_is_positive(c->e)) continue;
            arb_get_mag(m, c->e);
            if (mag_get_d(m) > theta) theta = mag_get_d(m);
        }
        arb_t v; arb_init(v); arb_set_d(v, UMAX);
        phis_envelope(m, 0, v, ctx, PREC);
        if (mag_get_d(m) > theta) theta = mag_get_d(m);
        arb_clear(v);
        mag_clear(m);
    }
    /* output */
    fp_check();
    printf("{\"p\": [\"%s\", \"%s\"], \"cells\": %ld, \"U\": %.2f, \"VS\": %.6f, \"s_q\": \"%a\", \"cq_min\": %.6e, ",
           slo, shi, NCELLS, UMAX, VS, sq, cqmin);
    print_mag_list("conc", conc, nc);
    printf(", \"conc_hi_min\": %.6e, \"large\": {\"S\": %g, \"c35\": %.6e, \"wa\": %.4f, \"theta_a\": %.6f, \"l2_hi\": %.6e}, \"A10\": %.6e",
           chmin, sbig, large, wa, thA, l2hi, a10);
    printf(", \"G\": {");
    for (int N = NLO; N <= NHI; N++)
        printf("%s\"%d\": [\"%a\", \"%a\", \"%a\", \"%a\"]", N > NLO ? ", " : "", N, tm_lo(GN[N]), tm_hi(GN[N]),
               tm_lo(G1N[N]), tm_hi(G1N[N]));
    printf("}, \"D\": {");
    for (int N = NLO; N <= NHI; N += 2) printf("%s\"%d\": %.6e", N > NLO ? ", " : "", N, tm_hi(D[N]));
    printf("}, \"Dneg2\": %.6e, \"theta\": %.6e, \"sF\": {", tm_hi(D2), theta);
    for (int N = NLO; N <= NHI; N++) printf("%s\"%d\": \"%a\"", N > NLO ? ", " : "", N, sF[N]);
    printf("}, \"tan\": {");
    for (int N = NLO; N <= NHI; N++)
    {
        printf("%s", N > NLO ? ", " : "");
        char nm[8]; snprintf(nm, 8, "%d", N);
        print_mag_list(nm, tan_[N], ntan[N]);
    }
    printf("}, \"odd\": {");
    {
        ocells_init();
        rc_init();
        clock_t to = clock();
        for (int N = NLO; N <= 9; N += 2)
        {
            gam_data g = {conc, nc, tan_[N], ntan[N], sq};
            if (N > NLO) printf(", ");
            odd_check(N, &g, sF[N]);
        }
        double thW, IW;
        odd_uniform_consts(&thW, &IW);
        printf("}, \"odd_uniform\": {\"eps\": %g, \"thetaW\": %.6e, \"IW\": %.6e, \"ninv_hi\": %.10e}", OEPS,
               thW * (1 + 1e-6), IW * (1 + 1e-6), tm_hi(NINV) * (1 + 1e-9));
        printf(", \"t_odd\": %.1f", (double) (clock() - to) / CLOCKS_PER_SEC);
        rc_clear();
        free(OC);
    }
    fp_check();
    printf(", \"t_setup\": %.1f, \"t_conc\": %.1f, \"t_tan\": %.1f, \"t\": %.1f}\n", t_setup, tconc, ttan,
           t_setup + (double) (clock() - t0) / CLOCKS_PER_SEC);
    for (int N = NLO; N <= NHI; N++) { tm_clear(GN[N]); tm_clear(G1N[N]); }
    for (int N = NLO; N <= NHI; N += 2) tm_clear(D[N]);
    tm_clear(D2); tm_clear(q);
}

int main(int argc, char ** argv)
{
    if (argc < 4) die("usage");
    clock_t t0 = clock();
    setup(argv[2], argv[3]);
    norm_init();
    double tset = (double) (clock() - t0) / CLOCKS_PER_SEC;
    slong nz = 0;
    for (slong i = 0; i < NCELLS; i++) nz += CELLS[i].zero;
    if (!strcmp(argv[1], "G"))
    {
        fp_check();
        printf("{\"p\": [\"%s\", \"%s\"], \"cells\": %ld, \"zero_cells\": %ld, \"U\": %.2f, \"pts\": [", argv[2], argv[3],
               NCELLS, nz, UMAX);
        for (int i = 4; i < argc; i++)
        {
            double s = atof(argv[i]);           /* for validation only */
            tm_t g;
            tm_init(g);
            printf("%s{\"s\": %g, ", i > 4 ? ", " : "", s);
            for (int d = 0; d < 3; d++)
            {
                Gd(g, d, s);
                print_tm(d == 0 ? "G" : d == 1 ? "G1" : "G2", g);
                printf(d < 2 ? ", " : "}");
            }
            tm_clear(g);
        }
        fp_check();
        printf("], \"t_setup\": %.1f, \"t\": %.1f}\n", tset, (double) (clock() - t0) / CLOCKS_PER_SEC);
    }
    else if (!strcmp(argv[1], "flat")) flat(argv[2], argv[3], tset);
    else if (!strcmp(argv[1], "mid"))
    {
        if (argc < 9) die("usage: bg mid p_lo p_hi n xF target rho_e q_e");
        mid(argv[2], argv[3], atoi(argv[4]), hex_arg(argv[5]), hex_arg(argv[6]), hex_arg(argv[7]), hex_arg(argv[8]), tset);
    }
    else if (!strcmp(argv[1], "e12"))
    {
        if (argc < 6) die("usage: bg e12 p_lo p_hi rho_e q_e [v0]");
        e12(argv[2], argv[3], hex_arg(argv[4]), hex_arg(argv[5]), argc > 6 ? hex_arg(argv[6]) : 2.0, tset);
    }
    else die("mode");
    return 0;
}
