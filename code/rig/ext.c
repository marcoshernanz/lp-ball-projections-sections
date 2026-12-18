/* Extremiser lemma: rigorous check of the two-coordinate bound near a = (e1 + e2)/sqrt2,
 * uniformly for q in a box [q_lo, q_hi] (interval arithmetic in q), for every n.
 *
 * Notation. a_1 = r cos(th), a_2 = r sin(th), r = sqrt(1 - rho^2), th in [th_min, pi/4],
 * U = a_1 X_1 + a_2 X_2 = r V, W = sum_{j >= 3} a_j X_j, Z = |W|.
 *   E|S| = E|U| + E k_U(Z),   k_U(z) = E(z - |U|)_+ = r k_V(z / r),
 *   E|U| = r m1 ||(cos th, sin th)||_p,
 *   k_V(y) = int_0^y P(|V| < t) dt,  P(|V| < t) = (1/2) Phi(t) + (1/2) P(cos th R_1 + sin th R_2 < t),
 *   Phi(t) = P(|cos th R_1 - sin th R_2| < t)  (klo_build uses lower bounds for the densities of both parts),
 * where R = |X| has density h(x) = (p / Gamma(1/q)) x^{p-2} exp(-x^p) and CDF H(y) = P(1/q, y^p).
 * Moments of Z: E Z >= rho c* (induction), E Z^2 = rho^2 m2, E Z^4 <= 3 rho^4 m2^2.
 * A certificate P(y) = alpha + beta y + gamma y^2 - delta y^4 <= k_V(y) (beta, delta >= 0) gives
 *   E|S| >= r m1 N + r (alpha + beta rho c* / r + gamma rho^2 m2/r^2 - 3 delta rho^4 m2^2/r^4).
 * Target: E|S| >= c* = min(c2, g), or E|S| >= c2 with the optional argument c2, or E|S| >= kappa c2,
 * kappa = min(1, Nd / 2^{1/2-1/q_lo}) rounded up, with the optional argument d:<Nd> (Nd an upper bound
 * for the target in the normalization N_q = Gamma(1/q) E|.|, uniformly over the q-box). The moments of Z
 * always use E Z >= rho c*, which is the main theorem in dimension n - 2.
 *
 * Lower bounds for k_V use only positive quantities: a lower Riemann sum for Phi (cells in x, grid
 * values of H), and Phi(t) >= 2 t f_lo for t <= t1, where f_lo bounds the density of
 * D = cos th R_1 - sin th R_2 on [-t1, t1] from below.
 *
 * Usage: ext q_lo q_hi astar [nth] [nrho] [verbose] [c2|d:<Nd>]   (q_lo, q_hi and astar exact decimals or fractions
 * a/b of exact decimals, read exactly; the closed box [q_lo, q_hi] of exact rationals is covered, see main)
 *
 * Double precision. The Riemann sums of the densities and the function k_lo are computed in double precision with
 * directed safety factors; their error budget is written next to SAFE. Everything else that is certified is
 * evaluated in ball arithmetic (Arb) from exact doubles. The certificate search (cert_alpha_float, cert_obj, nm_max,
 * klo_val, the golden section in do_rho), the grids (dy, dt, the theta, rho and piece subdivisions, kmin, kmax) and
 * the reported numbers are heuristic: the certified inequalities hold for whatever values they produce.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <flint/fmpq.h>
#include <flint/arb.h>
#include <flint/arb_hypgeom.h>

#define PREC 96
#define NYMAX 8000      /* largest number of y-cells and of tau-cells allowed by the error budget (see SAFE) */
#define JMAX 4000


static void xmul_d(arb_t r, const arb_t x, double d) { arb_t t; arb_init(t); arb_set_d(t, d); arb_mul(r, x, t, PREC); arb_clear(t); }
static void xadd_d(arb_t r, const arb_t x, double d) { arb_t t; arb_init(t); arb_set_d(t, d); arb_add(r, x, t, PREC); arb_clear(t); }
static void xsub_d(arb_t r, const arb_t x, double d) { arb_t t; arb_init(t); arb_set_d(t, d); arb_sub(r, x, t, PREC); arb_clear(t); }

static double lo_d(const arb_t x) { arf_t t; arf_init(t); arb_get_lbound_arf(t, x, PREC);
    double d = arf_get_d(t, ARF_RND_FLOOR); arf_clear(t); return d; }
static double hi_d(const arb_t x) { arf_t t; arf_init(t); arb_get_ubound_arf(t, x, PREC);
    double d = arf_get_d(t, ARF_RND_CEIL); arf_clear(t); return d; }
static void set_iv(arb_t x, double a, double b)
{
    arf_t l, u; arf_init(l); arf_init(u);
    arf_set_d(l, a); arf_set_d(u, b);
    arb_set_interval_arf(x, l, u, PREC);
    arf_clear(l); arf_clear(u);
}

/* an exact decimal "123.456" or a fraction "a/b" of two exact decimals; returns 0 on success */
static int parse_rat(fmpq_t r, const char *s)
{
    const char *sl = strchr(s, '/');
    if (sl)
    {
        char buf[128]; size_t n = (size_t) (sl - s);
        if (n == 0 || n >= sizeof buf || strchr(sl + 1, '/')) return 1;
        memcpy(buf, s, n); buf[n] = 0;
        fmpq_t a, b; fmpq_init(a); fmpq_init(b);
        int bad = parse_rat(a, buf) || parse_rat(b, sl + 1) || fmpq_is_zero(b);
        if (!bad) fmpq_div(r, a, b);
        fmpq_clear(a); fmpq_clear(b);
        return bad;
    }
    fmpz_t num, den; fmpz_init(num); fmpz_init(den); fmpz_one(den);
    int frac = 0, digits = 0, bad = 0;
    for (const char *c = s; *c; c++)
    {
        if (*c == '.' && !frac) frac = 1;
        else if (*c >= '0' && *c <= '9')
        {
            fmpz_mul_ui(num, num, 10); fmpz_add_ui(num, num, *c - '0');
            if (frac) fmpz_mul_ui(den, den, 10);
            digits++;
        }
        else bad = 1;
    }
    if (!digits) bad = 1;
    fmpq_set_fmpz_frac(r, num, den);
    fmpz_clear(num); fmpz_clear(den);
    return bad;
}

/* the largest double <= x (rnd = ARF_RND_FLOOR) or the smallest double >= x (rnd = ARF_RND_CEIL), for a rational x
   in [2^-1000, 2^1000]: x is rounded to 53 bits in the direction rnd, which a double holds exactly; the direction is
   checked in exact arithmetic */
static double rat_d(const fmpq_t x, arf_rnd_t rnd)
{
    arf_t t; fmpq_t c; arf_init(t); fmpq_init(c);
    arf_set_fmpq(t, x, 53, rnd);
    double d = arf_get_d(t, rnd);
    arf_set_d(t, d); arf_get_fmpq(c, t);
    int cmp = fmpq_cmp(c, x);
    if ((rnd == ARF_RND_FLOOR && cmp > 0) || (rnd == ARF_RND_CEIL && cmp < 0)) { fprintf(stderr, "rat_d\n"); abort(); }
    arf_clear(t); fmpq_clear(c);
    return d;
}

/* ---------- quantities depending on q only ---------- */
typedef struct
{
    arb_t q, al, be, p, gal, m1, m2, c2, g, cs;
    /* tables on the grid y_i = fl(i dy), i = 0..ny+2: the doubles computed as i * dy, the same expression everywhere,
       so the cells [y_i, y_{i+1}] tile [0, y_{ny+2}] (rounding is monotone) */
    double dy; slong ny; slong kmin, kmax; /* cells with non-negligible h */
    double *hcell;      /* lower bound of h on [y_i, y_{i+1}] over the q-box (rounded down; 0 if below FP_TINY) */
} qdata;

static void qdata_init(qdata *Q, double qlo, double qhi, double dy, double ymax)
{
    arb_t t, u;
    arb_init(t); arb_init(u);
    arb_init(Q->q); arb_init(Q->al); arb_init(Q->be); arb_init(Q->p); arb_init(Q->gal);
    arb_init(Q->m1); arb_init(Q->m2); arb_init(Q->c2); arb_init(Q->g); arb_init(Q->cs);
    set_iv(Q->q, qlo, qhi);
    arb_inv(Q->al, Q->q, PREC);
    arb_one(t); arb_sub(Q->be, t, Q->al, PREC);
    arb_inv(Q->p, Q->be, PREC);
    arb_gamma(Q->gal, Q->al, PREC);
    arb_inv(Q->m1, Q->gal, PREC);
    /* m2 = Gamma(al + 2 be)/Gamma(al) */
    arb_mul_2exp_si(t, Q->be, 1); arb_add(t, t, Q->al, PREC); arb_gamma(t, t, PREC);
    arb_div(Q->m2, t, Q->gal, PREC);
    /* c2 = 2^{1/2 - 1/q} m1 */
    arb_set_d(t, 0.5); arb_sub(t, t, Q->al, PREC); arb_set_ui(u, 2); arb_pow(t, u, t, PREC);
    arb_mul(Q->c2, t, Q->m1, PREC);
    /* g = sqrt(2 m2 / pi) */
    arb_const_pi(t, PREC); arb_div(u, Q->m2, t, PREC); arb_mul_2exp_si(u, u, 1); arb_sqrt(Q->g, u, PREC);
    arb_min(Q->cs, Q->c2, Q->g, PREC);

    Q->dy = dy; Q->ny = (slong) ceil(ymax / dy);
    if (Q->ny > NYMAX) { fprintf(stderr, "dy too small for the error budget (ny > %d)\n", NYMAX); exit(1); }
    Q->hcell = flint_malloc(sizeof(double) * (Q->ny + 2));
    arb_t y, z, v;
    arb_init(y); arb_init(z); arb_init(v);
    for (slong i = 0; i <= Q->ny + 1; i++)
    {
        /* lower bound of h on [y_i, y_{i+1}] (h(0) = 0, and the cell at 0 is dropped) */
        if (i == 0) { Q->hcell[i] = 0.0; continue; }
        set_iv(y, i * dy, (i + 1) * dy);
        /* h = p/Gamma(al) * y^{p-2} exp(-y^p) */
        arb_sub_ui(z, Q->p, 2, PREC);
        arb_pow(v, y, z, PREC);
        arb_pow(z, y, Q->p, PREC); arb_neg(z, z); arb_exp(z, z, PREC);
        arb_mul(v, v, z, PREC);
        arb_mul(v, v, Q->p, PREC); arb_div(v, v, Q->gal, PREC);
        double d = lo_d(v);
        Q->hcell[i] = d >= FP_TINY ? d : 0.0;      /* a lower bound; 0 for tiny values, so no product underflows */
    }
    Q->kmin = 1; while (Q->kmin < Q->ny && Q->hcell[Q->kmin] * dy < 1e-18) Q->kmin++;
    Q->kmax = Q->ny; while (Q->kmax > Q->kmin && Q->hcell[Q->kmax - 1] * dy < 1e-18) Q->kmax--;
    arb_clear(y); arb_clear(z); arb_clear(v); arb_clear(t); arb_clear(u);
}

static void qdata_clear(qdata *Q)
{
    arb_clear(Q->q); arb_clear(Q->al); arb_clear(Q->be); arb_clear(Q->p); arb_clear(Q->gal);
    arb_clear(Q->m1); arb_clear(Q->m2); arb_clear(Q->c2); arb_clear(Q->g); arb_clear(Q->cs);
    flint_free(Q->hcell);
}

/* lower bound of min of h over [a, b] (h unimodal on (0, inf)), for 0 < a <= b. With ia = floor(fl(fl(a/dy) c-)),
   c- = fl(1 - 1e-12): ia <= (a/dy)(1 + u)^2 (1 - 1e-12 + u), so y_ia <= ia dy (1 + u) < a; likewise
   (ib + 1) dy >= (b/dy)(1 - u)^2 (1 + 1e-12 - u) dy and y_{ib+1} >= (ib + 1) dy (1 - u) > b. So [a, b] lies in
   [y_ia, y_{ib+1}], where the minimum of h is at an end, in cell ia or in cell ib. */
static double h_min(const qdata *Q, double a, double b)
{
    if (a <= 0) return 0.0;
    slong ia = (slong) floor(a / Q->dy * (1 - 1e-12)), ib = (slong) floor(b / Q->dy * (1 + 1e-12));
    if (ib > Q->ny) return 0.0;
    double x = Q->hcell[ia], y = Q->hcell[ib];
    return x < y ? x : y;
}

/* ---------- theta box ---------- */
typedef struct { double clo, chi, slo, shi, th_lo, th_hi; arb_t c, s; } thbox;
static void thbox_set(thbox *T, double th_lo, double th_hi)
{
    arb_t th; arb_init(th);
    arb_init(T->c); arb_init(T->s);
    T->th_lo = th_lo; T->th_hi = th_hi;
    set_iv(th, th_lo, th_hi);
    arb_cos(T->c, th, PREC); arb_sin(T->s, th, PREC);
    /* the angles that the box stands for lie in [0, pi/2] (the box itself may reach beyond pi/2 by a relative
       1e-15, see ylaw_build in ext4.c), so 0 is a lower bound of their cosine; the sines are used as divisors */
    T->clo = lo_d(T->c); if (T->clo < 0) T->clo = 0;
    T->chi = fp_pos(hi_d(T->c)); T->slo = fp_pos(lo_d(T->s)); T->shi = fp_pos(hi_d(T->s));
    arb_clear(th);
}
static void thbox_clear(thbox *T) { arb_clear(T->c); arb_clear(T->s); }

/* Error budget of the double-precision parts (u = 2^-53). In an accepted run no operation underflowed (fpsafe.h), so
   each + - * / has relative error at most u; halving and doubling are exact. The constants fl(1 - 1e-12),
   fl(1 - 1e-15), fl(1 - 1e-9) are at most 1 - 1e-12 + u, 1 - 1e-15 + u, 1 - 1e-9 + u, and fl(1 + 1e-12), fl(1 + 1e-15)
   at least 1 + 1e-12 - u, 1 + 1e-15 - u. Note (1 + u)^3 (1 - 1e-15 + u) < 1.
   Grids. y_i = fl(i dy), t_j = fl(j dt) (i, j integers), so |y_i - i dy| <= u i dy, and the cells have lengths
   y_{i+1} - y_i >= dy (1 - (2i + 1) u) and t_{j+1} - t_j >= dt (1 - (2j + 1) u). The program stops if ny > NYMAX
   or J > JMAX, so (2i + 1) u <= 1.8e-12 for every cell index i <= ny + 1 and (2j + 1) u <= 9e-13 for j <= J.
   (a) fD_cell, fDplus_cell. The term of cell k is T_k = fl(SAFE(fl(fl(fl(SAFE(fl(dy hx)) hm) / s_hi) c))),
       c = fl(1 - 1e-12): 6 roundings and 3 factors, so T_k <= (dy hx hm / s_hi)(1 + u)^6 (1 - 1e-12 + u)^3
       <= (dy hx hm / s_hi)(1 - 3e-12 + 10u), below hx hm (y_{k+1} - y_k) / s_hi >= (dy hx hm / s_hi)(1 - 1.8e-12),
       which bounds the integral over cell k (h >= hx there, h(arg) >= hm, 1/s >= 1/s_hi). The recursive sum of
       n <= ny <= NYMAX terms is at most (1 + u)^(n-1) times their exact sum, and the factor fl(1 - 1e-9), with one
       more rounding, brings it below the exact sum, since (1 + u)^n (1 - 1e-9 + u) < 1 for n <= 10^6.
       Every term is at least 1e-18 FP_TINY / 4 (hx dy >= 1e-18, hm >= FP_TINY, s_hi < 2), so nothing underflows.
       The bracket [a, b] of the argument of h (c x - tau)/s, resp. (tau - c x)/s, is directed (rule R3): num_lo is
       a lower bound for the least numerator over the cell, the box of theta and the tau-cell (the positive part
       rounded down by the factor fl(1 - 1e-15), the negative part rounded up by fl(1 + 1e-15); when the difference
       is positive the factor fl(1 - 1e-15) covers its rounding), num_hi likewise an upper bound for the largest,
       and a = fl(fl(num_lo / s_hi) c) < num_lo / s_hi, b = fl(fl(num_hi / s_lo) fl(1 + 1e-12)) > num_hi / s_lo. A
       cell with num_lo <= 0 is skipped (fl(x - y) > 0 only if x > y), which only lowers the sum.
   (b) klo_build. With B_j = fp + fm + fpl (exact sum of the three lower bounds), the density of |V| on
       [t_j, t_{j+1}] is at least B_j / 2 (the tau-cells of fD_cell are these cells), so if Ph_j / 2 <= P(|V| < t_j)
       and K_j <= k_V(t_j), then P(|V| < t) >= Ph_j / 2 + (B_j / 2)(t - t_j) and
       k_V(y) >= K_j + (Ph_j / 2)(y - t_j) + (B_j / 4)(y - t_j)^2 on [t_j, t_{j+1}]. Then
       m_j = fl(fl(fl(fl(fp + fm) + fpl) / 2) c) <= (B_j / 2)(1 + u)^3 (1 - 1e-12 + u) <= (B_j / 2)(1 - 1e-12 + 5u),
       Ph_{j+1} <= (Ph_j + B_j dt (1 + u)^4 (1 - 1e-12 + u))(1 + u)^2 (1 - 1e-15 + u) <= Ph_j + B_j dt (1 - 1e-12 + 6u)
       <= Ph_j + B_j (t_{j+1} - t_j). K_{j+1} <= (K_j + X1 + X2)(1 + u)^3 (1 - 1e-15 + u) <= K_j + X1 + X2, where
       X1 <= (Ph_j / 2) dt (1 + u)^2 (1 - 1e-12 + u) <= (Ph_j / 2)(t_{j+1} - t_j) and
       X2 <= (m_j / 2) dt^2 (1 + u)^3 (1 - 1e-12 + u) <= (B_j / 4) dt^2 (1 - 2e-12 + 10u) <= (B_j / 4)(t_{j+1} - t_j)^2.
       By induction from Ph_0 = K_0 = 0 (the cap Ph <= 1 only lowers a lower bound), the piecewise quadratic
       k_lo = K_j + (Ph_j / 2)(y - t_j) + (m_j / 2)(y - t_j)^2 on [t_j, t_{j+1}] (m_j <= B_j / 2), and
       K_J + (Ph_J / 2)(y - t_J) beyond t_J, is a lower bound for k_V. Its coefficients are exact doubles, and it is
       evaluated in Arb (piece_min).
   (c) piece_min, cert_alpha_rig, margin_box. Arb, from exact doubles; the combinations of the coefficients are formed
       in Arb, the starting value of each piece beyond t_J and the half-widths of the sub-intervals are rounded in
       the safe direction (see there), and the stopping test of the tail compares directed bounds. */
#define SAFE(x) ((x) * (1 - 1e-12))

/* lower bound of the density of D = c R_1 - s R_2 on the tau-cell [ta, tb], uniformly over the boxes:
   f_D(tau) = int h(x) h((c x - tau)/s) / s dx >= sum_k dy hcell[k] min h(arg) / s_hi (error budget above) */
static double fD_cell(const qdata *Q, const thbox *T, double ta, double tb, double xmax)
{
    double sum = 0;
    slong n = (slong) (xmax / Q->dy); if (n > Q->kmax) n = Q->kmax;
    for (slong k = Q->kmin; k < n; k++)
    {
        double hx = Q->hcell[k];
        if (!(hx * Q->dy >= 1e-18)) continue;
        double x0 = k * Q->dy, x1 = (k + 1) * Q->dy;
        double num_lo = T->clo * x0 * (1 - 1e-15) - tb, num_hi = T->chi * x1 * (1 + 1e-15) - ta;
        if (num_lo <= 0) continue;
        num_lo *= 1 - 1e-15; num_hi *= 1 + 1e-15;
        double a = num_lo / T->shi * (1 - 1e-12), b = num_hi / T->slo * (1 + 1e-12);
        double hm = h_min(Q, a, b);
        if (hm <= 0) continue;
        sum += SAFE(SAFE(Q->dy * hx) * hm / T->shi * (1 - 1e-12));
    }
    return sum * (1 - 1e-9);
}

/* lower bound of the density of D+ = c R_1 + s R_2 on [ta, tb] (ta >= 0):
   f(tau) = int h(x) h((tau - c x)/s) / s dx */
static double fDplus_cell(const qdata *Q, const thbox *T, double ta, double tb, double xmax)
{
    double sum = 0;
    slong n = (slong) (xmax / Q->dy); if (n > Q->kmax) n = Q->kmax;
    for (slong k = Q->kmin; k < n; k++)
    {
        double hx = Q->hcell[k];
        if (!(hx * Q->dy >= 1e-18)) continue;
        double x0 = k * Q->dy, x1 = (k + 1) * Q->dy;
        double num_lo = ta - T->chi * x1 * (1 + 1e-15), num_hi = tb - T->clo * x0 * (1 - 1e-15);
        if (num_lo <= 0) continue;
        num_lo *= 1 - 1e-15; num_hi *= 1 + 1e-15;
        double a = num_lo / T->shi * (1 - 1e-12), b = num_hi / T->slo * (1 + 1e-12);
        double hm = h_min(Q, a, b);
        if (hm <= 0) continue;
        sum += SAFE(SAFE(Q->dy * hx) * hm / T->shi * (1 - 1e-12));
    }
    return sum * (1 - 1e-9);
}

/* ---------- lower bound k_lo of k_V ----------
   tau-grid t_j = j dt, j = 0..J. fp, fm, fpl: density lower bounds of D on [t_j, t_{j+1}], [-t_{j+1}, -t_j]
   and of D+ on [t_j, t_{j+1}]. With A_j = sum_{i<j} (fp+fm+fpl)_i dt and m_j = (fp+fm+fpl)_j / 2,
   P(|V| < t) >= A_j/2 + m_j (t - t_j), so k_V(y) >= K_j + (A_j/2)(y - t_j) + (m_j/2)(y - t_j)^2 on [t_j, t_{j+1}]. */
typedef struct
{
    slong J; double dt;
    double *t, *Ph, *m, *K;
    double f_lo, t1; /* for reporting: f_lo = min density near 0 */
} klo_t;

static void klo_build(klo_t *k, const qdata *Q, const thbox *T, double dt, double T_end, double xmax)
{
    slong J = (slong) ceil(T_end / dt);
    if (J > JMAX) { fprintf(stderr, "dt too small for the error budget (J > %d)\n", JMAX); exit(1); }
    k->J = J; k->dt = dt;
    k->t = malloc(sizeof(double) * (J + 1)); k->Ph = malloc(sizeof(double) * (J + 1));
    k->m = malloc(sizeof(double) * (J + 1)); k->K = malloc(sizeof(double) * (J + 1));
    double Ph = 0, K = 0;
    for (slong j = 0; j <= J; j++)
    {
        double ta = j * dt, tb = (j + 1) * dt;
        /* P(|V| < t) = (1/2) P(|D| < t) + (1/2) P(D+ < t) >= (A_j + B_j (t - t_j)) / 2 on [t_j, t_{j+1}],
           B_j = fp + fm + fplus; stored as Ph = A, m = B/2 */
        double fp = fD_cell(Q, T, ta, tb, xmax), fm = fD_cell(Q, T, -tb, -ta, xmax);
        double fpl = fDplus_cell(Q, T, ta, tb, xmax);
        double mm = (fp + fm + fpl) / 2 * (1 - 1e-12);
        k->t[j] = ta; k->Ph[j] = Ph; k->m[j] = mm; k->K[j] = K;
        if (j == 0) { k->f_lo = mm; k->t1 = dt; }
        /* advance (rounded down; error budget (b) above) */
        K = (K + (Ph / 2) * dt * (1 - 1e-12) + (mm / 2) * dt * dt * (1 - 1e-12)) * (1 - 1e-15);
        Ph = (Ph + (fp + fm + fpl) * dt * (1 - 1e-12)) * (1 - 1e-15);
        if (Ph > 1) Ph = 1;
    }
}
static void klo_clear(klo_t *k) { free(k->t); free(k->Ph); free(k->m); free(k->K); }

/* k_lo(y) in double precision, for the certificate search only (heuristic) */
static double klo_val(const klo_t *k, double y)
{
    slong j = (slong) floor(y / k->dt);
    if (j > k->J) j = k->J;
    double d = y - k->t[j];
    return k->K[j] + k->Ph[j] / 2 * d + k->m[j] / 2 * d * d;
}

/* ---------- certificate search (floating point, no rigour needed) ---------- */
typedef struct { double alpha, beta, gamma, delta; } cert_t;

static double cert_alpha_float(const klo_t *k, double be, double ga, double de, const double *ys, int ny)
{
    double m = 0;
    for (int i = 0; i < ny; i++)
    {
        double y = ys[i];
        double v = klo_val(k, y) - be * y - ga * y * y + de * y * y * y * y;
        if (v < m) m = v;
    }
    return m;
}

static double cert_obj(const klo_t *k, const double *x, double M1, double M2, double M4, const double *ys, int ny, int quad)
{
    double be = quad ? 0 : fabs(x[0]), ga = x[1], de = fabs(x[2]);
    double al = cert_alpha_float(k, be, ga, de, ys, ny);
    if (quad && al < -1e-15) return -1e9;
    return al + be * M1 + ga * M2 - de * M4;
}

/* Nelder-Mead maximisation in 3 variables */
static void nm_max(const klo_t *k, double *x0, double M1, double M2, double M4, const double *ys, int ny, int quad)
{
    double P[4][3], f[4];
    double sc[3] = {0.1, 0.05, 0.5};
    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 3; j++) P[i][j] = x0[j] + (i == j + 1 ? sc[j] * (fabs(x0[j]) + 0.05) : 0);
        f[i] = cert_obj(k, P[i], M1, M2, M4, ys, ny, quad);
    }
    for (int it = 0; it < 600; it++)
    {
        /* sort descending */
        for (int a = 0; a < 4; a++) for (int b = a + 1; b < 4; b++) if (f[b] > f[a])
        { double tf = f[a]; f[a] = f[b]; f[b] = tf; for (int j = 0; j < 3; j++) { double t = P[a][j]; P[a][j] = P[b][j]; P[b][j] = t; } }
        double c[3] = {0, 0, 0};
        for (int a = 0; a < 3; a++) for (int j = 0; j < 3; j++) c[j] += P[a][j] / 3;
        double xr[3], xe[3], xc[3];
        for (int j = 0; j < 3; j++) xr[j] = c[j] + (c[j] - P[3][j]);
        double fr = cert_obj(k, xr, M1, M2, M4, ys, ny, quad);
        if (fr > f[0])
        {
            for (int j = 0; j < 3; j++) xe[j] = c[j] + 2 * (c[j] - P[3][j]);
            double fe = cert_obj(k, xe, M1, M2, M4, ys, ny, quad);
            if (fe > fr) { memcpy(P[3], xe, sizeof xe); f[3] = fe; } else { memcpy(P[3], xr, sizeof xr); f[3] = fr; }
        }
        else if (fr > f[2]) { memcpy(P[3], xr, sizeof xr); f[3] = fr; }
        else
        {
            for (int j = 0; j < 3; j++) xc[j] = c[j] + 0.5 * (P[3][j] - c[j]);
            double fc = cert_obj(k, xc, M1, M2, M4, ys, ny, quad);
            if (fc > f[3]) { memcpy(P[3], xc, sizeof xc); f[3] = fc; }
            else for (int a = 1; a < 4; a++) { for (int j = 0; j < 3; j++) P[a][j] = P[0][j] + 0.5 * (P[a][j] - P[0][j]);
                f[a] = cert_obj(k, P[a], M1, M2, M4, ys, ny, quad); }
        }
    }
    int best = 0; for (int a = 1; a < 4; a++) if (f[a] > f[best]) best = a;
    memcpy(x0, P[best], sizeof(double) * 3);
}

/* ---------- rigorous lower bound of min_{y >= 0} [k_lo(y) - (beta y + gamma y^2 - delta y^4)] ---------- */
static void poly_eval(arb_t res, const arb_t y, double be, double ga, double de)
{
    arb_t t, y2; arb_init(t); arb_init(y2);
    arb_sqr(y2, y, PREC);
    xmul_d(t, y2, -de);     /* -de y^2 */
    xadd_d(t, t, ga);       /* ga - de y^2 */
    arb_mul(t, t, y, PREC);          /* ga y - de y^3 */
    xadd_d(t, t, be);
    arb_mul(res, t, y, PREC);        /* be y + ga y^2 - de y^4 */
    arb_clear(t); arb_clear(y2);
}

/* min over [a, b] of f(y) = K + S (y - a) + Q2 (y - a)^2 - poly(y): second-order centred form on
   sub-intervals [x0, x1] with a point m in it and hw >= max(m - x0, x1 - m):
   f(y) >= f(m) - |f'(m)| hw - max|f''| hw^2 / 2,
   f' = S + 2 Q2 (y - a) - beta - 2 gamma y + 4 delta y^3,  f'' = 2 Q2 - 2 gamma + 12 delta y^2 (max over [x0, x1]).
   The sub-interval ends x0, x1 are the same doubles for neighbouring sub-intervals (they cover [a, b] whatever their
   rounding), m = fl(x0 + x1)/2 lies in [x0, x1], and hw = fl(fl(max(m - x0, x1 - m)) fl(1 + 1e-12)) is an upper bound
   for max(m - x0, x1 - m) (a positive difference rounded to nearest, then raised by more than 2u). All the rest is
   evaluated in Arb from the exact doubles a, K, S, Q2, be, ga, de, m, hw, x0, x1. */
static double piece_min(double a, double b, double K, double S, double Q2, double be, double ga, double de, double h0)
{
    arb_t y, v, w, d, e;
    arb_init(y); arb_init(v); arb_init(w); arb_init(d); arb_init(e);
    slong n = (slong) ceil((b - a) / h0); if (n < 1) n = 1;
    double r = 1e300;
    for (slong i = 0; i < n; i++)
    {
        double x0 = a + (b - a) * i / n, x1 = (i == n - 1) ? b : a + (b - a) * (i + 1) / n;
        double m = 0.5 * (x0 + x1);
        double hw = fmax(m - x0, x1 - m) * (1 + 1e-12);
        /* f(m) */
        arb_set_d(y, m);
        poly_eval(w, y, be, ga, de);
        arb_set_d(v, m); xsub_d(v, v, a); arb_sqr(d, v, PREC); xmul_d(d, d, Q2);
        xmul_d(v, v, S); xadd_d(v, v, K); arb_add(v, v, d, PREC); arb_sub(v, v, w, PREC);
        /* f'(m) */
        arb_set_d(y, m);
        arb_pow_ui(d, y, 3, PREC); xmul_d(d, d, 4 * de);
        arb_set(w, y); xmul_d(w, w, -2 * ga); arb_add(d, d, w, PREC);
        xadd_d(d, d, S); xsub_d(d, d, be);
        arb_set(w, y); xsub_d(w, w, a); xmul_d(w, w, 2 * Q2); arb_add(d, d, w, PREC);
        arb_abs(d, d);
        arb_set_d(w, hw); arb_mul(d, d, w, PREC);
        arb_sub(v, v, d, PREC);
        /* f'' on [x0, x1] (the factors 4, -2, 2 above are exact in double; 12 and the sum are formed in Arb) */
        set_iv(y, x0, x1);
        arb_sqr(e, y, PREC); xmul_d(e, e, de); arb_mul_ui(e, e, 12, PREC);
        xadd_d(e, e, 2 * Q2); xsub_d(e, e, 2 * ga);
        arb_abs(e, e);
        arb_set_d(w, hw); arb_sqr(w, w, PREC); arb_mul_2exp_si(w, w, -1); arb_mul(e, e, w, PREC);
        arb_get_ubound_arf(arb_midref(w), e, PREC); mag_zero(arb_radref(w));
        arb_sub(v, v, w, PREC);
        double rr = lo_d(v);
        if (rr < r) r = rr;
    }
    arb_clear(y); arb_clear(v); arb_clear(w); arb_clear(d); arb_clear(e);
    return r;
}

/* Rigorous lower bound alpha of min_{y >= 0} [k_lo(y) - (beta y + gamma y^2 - delta y^4)] (alpha <= 0).
   Returns 0 if the tail could not be controlled. For beta = 0 and gamma <= m_0/2 the first piece is
   exactly nonnegative: (m_0/2 - gamma) y^2 + delta y^4. */
static int cert_alpha_rig(const klo_t *k, double be, double ga, double de, double *alpha)
{
    double m = 0;
    /* analytic part: if beta = 0 and gamma <= min_{i<J1} m_i / 2, then on [0, t_J1] the density bound gives
       k_V(y) >= (min m / 2) y^2 >= gamma y^2, so k - poly >= delta y^4 >= 0 there. */
    slong J1 = 0;
    if (be == 0) { double mm = 1e300; while (J1 < k->J) { if (k->m[J1] < mm) mm = k->m[J1]; if (mm / 2 < ga) break; J1++; } }
    for (slong j = J1; j < k->J; j++)
    {
        double a = k->t[j], b = k->t[j + 1];
        double h0 = fmin(k->dt / 4, 0.05 * b);
        double r = piece_min(a, b, k->K[j], k->Ph[j] / 2, k->m[j] / 2, be, ga, de, h0);
        if (r < m) m = r;
    }
    /* beyond t_J: k >= K_J + S (y - t_J), S = Ph_J / 2. On the piece [a, 2a] (a = 2^i T, exact) the value at a is
       K_J + S (a - T) >= Ka = fl(fl(K_J + fl(fl(fl(a - T) S) fl(1 - 1e-15))) fl(1 - 1e-15)): all terms are >= 0, so
       Ka <= (K_J + S (a - T)(1 + u)^3 (1 - 1e-15 + u))(1 + u)^2 (1 - 1e-15 + u) < K_J + S (a - T). */
    double T = k->t[k->J], S = k->Ph[k->J] / 2, KJ = k->K[k->J];
    double a = T;
    for (int i = 0; i < 40; i++)
    {
        double b = 2 * a;
        double r = piece_min(a, b, (KJ + S * (a - T) * (1 - 1e-15)) * (1 - 1e-15), S, 0, be, ga, de, (b - a) / 64);
        if (r < m) m = r;
        a = b;
        /* for y >= a: f = A0 + A1 y + A2 y^2 + de y^4 (A1 = S - be, A2 = -ga) is nondecreasing if
           phi(a) = 4 de a^3 + 2 min(A2, 0) a + min(A1, 0) > 0: f'(y) >= phi(y) for y >= 0, and phi(a) > 0 forces
           4 de a^2 + 2 min(A2, 0) > 0, so phi is increasing on [a, inf). Then f(y) >= f(a) >= m on [a, inf), as a ends
           the last piece. The test is made with directed bounds: pos <= 4 de a^3 (1 + u)^4 (1 - 1e-15 + u) < 4 de a^3
           (4 de exact, 4 roundings), neg >= 2 |min(A2, 0)| a + |min(A1, 0)|, where |min(A2, 0)| = max(ga, 0) and
           |min(A1, 0)| = be - S if be > S, else 0 (the part 2 max(ga, 0) a has 3 roundings and one factor
           fl(1 + 1e-15) >= 1 + 1e-15 - u, the part be - S 4 roundings and two such factors), and pos > neg. The
           tests on g1 and g0 are only a heuristic choice of when to stop. */
        double A1 = S - be, A2 = -ga, A0 = KJ - S * T;
        double g1 = 4 * de * a * a * a + 2 * fmin(A2, 0) * a + fmin(A1, 0);
        double g0 = A0 + fmin(A1, 0) * a + fmin(A2, 0) * a * a + de * a * a * a * a;
        double pos = 4 * de * a * a * a * (1 - 1e-15);
        double neg = (2 * fmax(ga, 0) * a + (be > S ? (be - S) * (1 + 1e-15) : 0)) * (1 + 1e-15);
        if (g1 > 1e-9 * (1 + fabs(g1)) && g0 > m + 1e-9 && pos > neg) break;
        if (de == 0 && be <= S && ga <= 0) break;        /* f' = A1 + 2 A2 y >= 0 on [0, inf): exact comparisons */
        if (i == 39) return 0;
    }
    /* m is a directed lower bound (lo_d of Arb balls) of the minimum over [0, inf), so no slack is needed; for m < 0,
       fl(fl(m fl(1 + 1e-9)) - 1e-300) <= m (rounding is monotone) */
    if (m >= 0) { *alpha = 0; return 1; }
    *alpha = m * (1 + 1e-9) - 1e-300;
    return 1;
}

/* ---------- margin on a (q, theta, rho) box ---------- */
static int g_target_c2 = 0;   /* target c2 (kappa = 1) instead of c* */
static int g_target_d = 0;    /* target kappa c2 with kappa = g_kappa_d */
static double g_kappa_d = 1;  /* an upper bound for min(1, Nd / 2^{1/2-1/q_lo}), a double */
/* returns a lower bound of the margin (a directed bound, so the tests mg >= 0 and mg > 0 of do_rho need no slack); for
   the quadratic type, B (a lower bound of margin / rho^2) when B >= 0 */
static double margin_box(const qdata *Q, const thbox *T, double rlo, double rhi, const cert_t *C, int quad)
{
    arb_t rho, r, N, t, u, v, E;
    arb_init(rho); arb_init(r); arb_init(N); arb_init(t); arb_init(u); arb_init(v); arb_init(E);
    set_iv(rho, rlo, rhi);
    arb_sqr(t, rho, PREC); arb_neg(t, t); arb_add_ui(t, t, 1, PREC); arb_sqrt(r, t, PREC);
    /* nu = ||(c,s)||_p / 2^{1/p - 1/2} = sqrt2 ((c^p + s^p)/2)^{1/p}  (>= 1; weakly dependent on p),
       so that m1 ||(c,s)||_p = c2 nu and c* = c2 kappa, kappa = min(1, g/c2). */
    arb_t nu, kap;
    arb_init(nu); arb_init(kap);
    /* nu(theta) is decreasing on [0, pi/4] (p > 2), so on the theta-box nu lies between nu(th_hi) and
       nu(th_lo); both are evaluated at exact points (q-ball only), avoiding the c/s dependency. */
    arb_t nulo, nuhi; arb_init(nulo); arb_init(nuhi);
    for (int e = 0; e < 2; e++)
    {
        arb_t th, c, sn; arb_init(th); arb_init(c); arb_init(sn);
        /* nu is decreasing on [0, pi/4] and symmetric about pi/4: its minimum over the box is at
           min(th_hi, pi/4) (M_PI / 4 < pi/4; if th_hi lies between them, nu(pi/4), the least value of nu, is still a
           lower bound) */
        if (e == 0 && T->th_hi >= M_PI / 4) { arb_const_pi(th, PREC); arb_mul_2exp_si(th, th, -2); }
        else arb_set_d(th, e == 0 ? T->th_hi : T->th_lo);
        /* nu = sqrt2 cos th ((1 + tan^p th)/2)^{1/p}: tan^p = exp(p log tan) is insensitive to the width of p */
        arb_cos(c, th, PREC); arb_tan(sn, th, PREC);
        arb_log(t, sn, PREC); arb_mul(t, t, Q->p, PREC); arb_exp(t, t, PREC);
        arb_add_ui(t, t, 1, PREC); arb_mul_2exp_si(t, t, -1);
        arb_log(t, t, PREC); arb_mul(t, t, Q->be, PREC); arb_exp(t, t, PREC);
        arb_mul(t, t, c, PREC);
        arb_set_ui(u, 2); arb_sqrt(u, u, PREC); arb_mul(e == 0 ? nulo : nuhi, t, u, PREC);
        arb_clear(th); arb_clear(c); arb_clear(sn);
    }
    arb_union(nu, nulo, nuhi, PREC);
    if (g_target_c2) arb_one(kap);
    else if (g_target_d) arb_set_d(kap, g_kappa_d);
    else { arb_div(kap, Q->g, Q->c2, PREC); arb_one(t); arb_min(kap, kap, t, PREC); }
    double res;
    if (quad)
    {
        /* margin = c2 (nu - kappa) + c2 nu (r - 1) + ...;  c2 (nu - kappa) >= 0 analytically
           (nu >= 1 >= kappa), and r - 1 = -rho^2/(1+r):  margin >= rho^2 B,
           B = -c2 nu/(1+r) + ga m2 / r - 3 de rho^2 m2^2 / r^3 */
        arb_mul(t, Q->c2, nuhi, PREC); arb_add_ui(u, r, 1, PREC); arb_div(t, t, u, PREC); arb_neg(E, t);
        xmul_d(t, Q->m2, C->gamma); arb_div(t, t, r, PREC); arb_add(E, E, t, PREC);
        arb_sqr(t, Q->m2, PREC); arb_sqr(u, rho, PREC); arb_mul(t, t, u, PREC);
        xmul_d(t, t, C->delta); arb_mul_ui(t, t, 3, PREC);
        arb_pow_ui(u, r, 3, PREC); arb_div(t, t, u, PREC); arb_sub(E, E, t, PREC);
        /* margin >= A + rho^2 B with A = c2 (nu_lo - kappa) >= 0 (theorem: nu_lo >= 1 >= kappa, so a
           negative lower bound of the ball A is replaced by 0); the sum is formed in ball arithmetic */
        double B = lo_d(E);
        arb_sub(t, nulo, kap, PREC); arb_mul(t, t, Q->c2, PREC);
        if (lo_d(t) < 0) { double ah = hi_d(t); if (ah < 0) ah = 0; set_iv(t, 0.0, ah); }
        arb_sqr(u, rho, PREC); arb_mul(u, u, E, PREC); arb_add(t, t, u, PREC);
        double mg = lo_d(t);
        res = (B >= 0) ? B : mg;    /* B when it carries the box, else the lower bound mg of the margin A + rho^2 B */
    }
    else
    {
        /* c2 (r nu - kappa) + r alpha + beta rho c* + gamma rho^2 m2 / r - 3 delta rho^4 m2^2 / r^3 */
        arb_mul(t, r, nulo, PREC); arb_sub(t, t, kap, PREC); arb_mul(E, t, Q->c2, PREC);
        xmul_d(t, r, C->alpha); arb_add(E, E, t, PREC);
        arb_mul(t, rho, Q->cs, PREC); xmul_d(t, t, C->beta); arb_add(E, E, t, PREC);
        arb_sqr(u, rho, PREC); arb_mul(t, u, Q->m2, PREC); arb_div(t, t, r, PREC); xmul_d(t, t, C->gamma);
        arb_add(E, E, t, PREC);
        arb_sqr(t, Q->m2, PREC); arb_sqr(v, u, PREC); arb_mul(t, t, v, PREC);
        xmul_d(t, t, C->delta); arb_mul_ui(t, t, 3, PREC);
        arb_pow_ui(u, r, 3, PREC); arb_div(t, t, u, PREC); arb_sub(E, E, t, PREC);
        res = lo_d(E);
    }
    arb_clear(nu); arb_clear(kap); arb_clear(nulo); arb_clear(nuhi);
    arb_clear(rho); arb_clear(r); arb_clear(N); arb_clear(t); arb_clear(u); arb_clear(v); arb_clear(E);
    return res;
}

/* try to certify the rho-box with a certificate found at its midpoint; recursive splitting */
static int g_nboxes = 0, g_fail = 0;
static double g_worst = 1e9;

static int do_rho(const qdata *Q, const thbox *T, const klo_t *k, double rlo, double rhi, int depth, int verbose)
{
    double rm = 0.5 * (rlo + rhi);
    double cs = 0.5 * (lo_d(Q->cs) + hi_d(Q->cs)), m2 = 0.5 * (lo_d(Q->m2) + hi_d(Q->m2));
    double rr = sqrt(1 - rm * rm);
    double M1 = rm * cs / rr, M2 = rm * rm * m2 / (rr * rr), M4 = 3 * M2 * M2;
    static double ys[800]; static int ny = 0;
    if (ny == 0) { for (int i = 0; i < 800; i++) { double u = (i + 1) / 800.0; ys[i] = 3.0 * u * u; } ny = 800; }
    /* certificate search: quadratic type first. For fixed gamma the least delta is
       max_y (gamma y^2 - k_lo(y)) / y^4; maximise gamma M2 - delta M4 over gamma by golden section. */
    int ok = 0;
    cert_t C;
    {
        double glo = 0, ghi = k->m[0] / 2;
        #define DEL(ga_) ({ double dm = 0; for (int i_ = 0; i_ < ny; i_++) { double y_ = ys[i_]; double v_ = ((ga_) * y_ * y_ - klo_val(k, y_)) / (y_ * y_ * y_ * y_); if (v_ > dm) dm = v_; } dm; })
        double gr = 0.6180339887;
        double a = glo, b = ghi;
        double c1 = b - gr * (b - a), c2 = a + gr * (b - a);
        double f1 = c1 * M2 - DEL(c1) * M4, f2 = c2 * M2 - DEL(c2) * M4;
        for (int it = 0; it < 60; it++)
        {
            if (f1 > f2) { b = c2; c2 = c1; f2 = f1; c1 = b - gr * (b - a); f1 = c1 * M2 - DEL(c1) * M4; }
            else { a = c1; c1 = c2; f1 = f2; c2 = a + gr * (b - a); f2 = c2 * M2 - DEL(c2) * M4; }
        }
        C.beta = 0; C.gamma = 0.5 * (a + b) * (1 - 1e-6);
        C.delta = DEL(C.gamma) * 1.1 + 1e-6;
        #undef DEL
        double al;
        if (cert_alpha_rig(k, 0, C.gamma, C.delta, &al) && al == 0)
        {
            C.alpha = 0;
            double mg = margin_box(Q, T, rlo, rhi, &C, 1);
            if (mg >= 0) { ok = 1; if (mg < g_worst) g_worst = mg; if (verbose > 1) printf("    rho [%.4f,%.4f] Q ga=%.4f de=%.4f  B>=%.5f\n", rlo, rhi, C.gamma, C.delta, mg); }
            else if (verbose > 2) printf("    rho [%.4f,%.4f] Q ga=%.4f de=%.4f  B>=%.5f (fail)\n", rlo, rhi, C.gamma, C.delta, mg);
        }
        else if (verbose > 2) printf("    rho [%.4f,%.4f] Q ga=%.4f de=%.4f  alpha check failed\n", rlo, rhi, C.gamma, C.delta);
    }
    if (!ok)
    {
        /* the trivial certificate P = 0 (k_V >= 0): margin c2 (r nu - kappa), which is positive for
           small rho when theta is away from pi/4 */
        C.alpha = C.beta = C.gamma = C.delta = 0;
        double mg = margin_box(Q, T, rlo, rhi, &C, 1);
        if (mg >= 0) { ok = 1; if (mg < g_worst) g_worst = mg; if (verbose > 1) printf("    rho [%.4f,%.4f] trivial certificate\n", rlo, rhi); }
    }
    if (!ok)
    {
        double x[3] = {0.3, 0.1, 0.05};
        nm_max(k, x, M1, M2, M4, ys, ny, 0);
        C.beta = fabs(x[0]); C.gamma = x[1]; C.delta = fabs(x[2]);
        double al;
        if (verbose > 2) printf("    G try be=%.4f ga=%.4f de=%.4f float obj=%.6f\n", C.beta, C.gamma, C.delta, cert_obj(k, x, M1, M2, M4, ys, ny, 0));
        if (cert_alpha_rig(k, C.beta, C.gamma, C.delta, &al))
        {
            C.alpha = al;
            double mg = margin_box(Q, T, rlo, rhi, &C, 0);
            if (verbose > 2) printf("    G al=%.6f margin %.6f\n", al, mg);
            if (mg > 0) { ok = 1; double nm = rlo > 0 ? mg / (rlo * rlo) : mg; if (nm < g_worst) g_worst = nm;
                if (verbose > 1) printf("    rho [%.4f,%.4f] G al=%.5f be=%.4f ga=%.4f de=%.4f  margin>=%.6f (/rho^2 %.4f)\n", rlo, rhi, C.alpha, C.beta, C.gamma, C.delta, mg, nm); }
        }
    }
    g_nboxes++;
    if (ok) return 1;
    if (depth == 0) { g_fail++; printf("  FAIL rho [%.5f,%.5f]\n", rlo, rhi); return 0; }
    int a = do_rho(Q, T, k, rlo, rm, depth - 1, verbose);
    int b = do_rho(Q, T, k, rm, rhi, depth - 1, verbose);
    return a && b;
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: ext q_lo q_hi astar [nth] [nrho] [verbose] [c2|d:<Nd>]\n"); return 1; }
    if (argc > 7 && strcmp(argv[7], "c2") == 0) g_target_c2 = 1;
    else if (argc > 7 && strncmp(argv[7], "d:", 2) == 0) g_target_d = 1;
    else if (argc > 7) { fprintf(stderr, "bad target\n"); return 1; }
    /* The arguments q_lo, q_hi, astar are read as exact rationals. The program works with the doubles qlo <= q_lo
       (rounded down) and qhi >= q_hi (rounded up), so the q-box it certifies contains [q_lo, q_hi], and with the
       double astar rounded down, so the zone a_2 >= astar it certifies contains the zone of the exact astar. The
       RESULT line prints the doubles qlo, qhi and astar with %.17g (each read back exactly): the box [qlo, qhi] is
       the one certified, and it contains the box of the arguments. */
    fmpq_t Qlo, Qhi, Qa; fmpq_init(Qlo); fmpq_init(Qhi); fmpq_init(Qa);
    if (parse_rat(Qlo, argv[1]) || parse_rat(Qhi, argv[2]) || parse_rat(Qa, argv[3]))
    { fprintf(stderr, "q_lo, q_hi, astar: exact decimals or fractions a/b\n"); return 1; }
    if (fmpq_cmp_si(Qlo, 1) <= 0 || fmpq_cmp(Qlo, Qhi) > 0 || fmpq_sgn(Qa) <= 0 || fmpq_cmp_si(Qa, 1) >= 0)
    { fprintf(stderr, "need 1 < q_lo <= q_hi and 0 < astar < 1\n"); return 1; }
    double qlo = rat_d(Qlo, ARF_RND_FLOOR), qhi = rat_d(Qhi, ARF_RND_CEIL), astar = rat_d(Qa, ARF_RND_FLOOR);
    if (!(qlo > 1)) { fprintf(stderr, "q_lo too close to 1\n"); return 1; }
    int nth = argc > 4 ? atoi(argv[4]) : 8, nrho = argc > 5 ? atoi(argv[5]) : 8, verbose = argc > 6 ? atoi(argv[6]) : 0;
    if (nth < 1 || nrho < 1) { fprintf(stderr, "nth and nrho must be positive\n"); return 1; }   /* else no box is tested */
    double p_hi = qlo / (qlo - 1);
    /* grid resolution: relative to the width ~ 1/p of the bump of R near 1 */
    double dy = fmin(0.002, 0.05 / p_hi);
    qdata Q;
    qdata_init(&Q, qlo, qhi, dy, 3.0);
    if (g_target_d)
    {
        /* kappa = min(1, Nd / 2^{1/2 - 1/qlo}) rounded up (as a double); qlo is the double below q_lo, and
           2^{1/2 - 1/q} is increasing in q, so kappa c2(q) >= min(c2(q), Nd / Gamma(1/q)) on the box [qlo, qhi] */
        arb_t Nd, t, u; arb_init(Nd); arb_init(t); arb_init(u);
        if (arb_set_str(Nd, argv[7] + 2, PREC)) { fprintf(stderr, "bad Nd\n"); return 1; }
        arb_set_d(t, qlo); arb_inv(t, t, PREC); arb_neg(t, t); arb_set_d(u, 0.5); arb_add(t, t, u, PREC);
        arb_set_ui(u, 2); arb_pow(u, u, t, PREC);
        arb_div(t, Nd, u, PREC);
        g_kappa_d = hi_d(t); if (g_kappa_d > 1) g_kappa_d = 1;
        arb_clear(Nd); arb_clear(t); arb_clear(u);
    }
    printf("q in [%.6f, %.6f]: c* in [%.6f, %.6f], m2 in [%.6f, %.6f], dy = %g\n", qlo, qhi, lo_d(Q.cs), hi_d(Q.cs), lo_d(Q.m2), hi_d(Q.m2), dy);
    double pi4 = M_PI / 4;
    /* th_min: a lower bound for asin(astar) */
    double thmin;
    { arb_t t; arb_init(t); arb_set_d(t, astar); arb_asin(t, t, PREC); thmin = lo_d(t); arb_clear(t); }
    int allok = 1;
    for (int i = 0; i < nth; i++)
    {
        double tlo = thmin + (pi4 - thmin) * i / nth, thi = thmin + (pi4 - thmin) * (i + 1) / nth;
        if (i == nth - 1) thi = pi4 + 1e-15;  /* covers pi/4 */
        thbox T; thbox_set(&T, tlo, thi);
        /* a_2 = r sin th >= astar iff rho^2 <= 1 - astar^2 / sin^2 th; over the box the largest
           admissible rho is at the largest sin th, so rho_max is an upper bound for
           sqrt(1 - astar^2 / shi^2). */
        double rmax;
        {
            arb_t t, u; arb_init(t); arb_init(u);
            arb_set_d(t, astar); arb_sqr(t, t, PREC);
            arb_set_d(u, T.shi); arb_sqr(u, u, PREC); arb_div(t, t, u, PREC);
            arb_sub_ui(t, t, 1, PREC); arb_neg(t, t);
            rmax = hi_d(t) > 0 ? hi_d(t) : 0;
            if (rmax > 0) { arb_set_d(t, rmax); arb_sqrt(t, t, PREC); rmax = hi_d(t); }
            arb_clear(t); arb_clear(u);
        }
        klo_t k;
        double dt = fmin(0.005, 0.1 / p_hi);
        klo_build(&k, &Q, &T, dt, 2.5, 3.0);
        if (verbose) printf("  th [%.5f, %.5f] f_lo = %.5f  Phi(T) = %.5f  rho_max = %.4f\n", tlo, thi, k.f_lo, k.Ph[k.J], rmax);
        for (int j = 0; j < nrho; j++)
        {
            double rlo = rmax * j / nrho, rhi = (j == nrho - 1) ? rmax : rmax * (j + 1) / nrho;
            if (!do_rho(&Q, &T, &k, rlo, rhi, 6, verbose)) allok = 0;
        }
        klo_clear(&k); thbox_clear(&T);
    }
    fp_check();
    if (g_target_d)
        printf("RESULT q=[%.17g,%.17g] astar=%.17g target=%s kappa=%.17g boxes=%d fail=%d worst=%.3e %s\n", qlo, qhi,
               astar, argv[7], g_kappa_d, g_nboxes, g_fail, g_worst, allok ? "OK" : "FAILED");
    else
        printf("RESULT q=[%.17g,%.17g] astar=%.17g target=%s boxes=%d fail=%d worst=%.3e %s\n", qlo, qhi, astar,
               g_target_c2 ? "c2" : "c*", g_nboxes, g_fail, g_worst, allok ? "OK" : "FAILED");
    fmpq_clear(Qlo); fmpq_clear(Qhi); fmpq_clear(Qa);
    qdata_clear(&Q);
    return allok ? 0 : 2;
}
