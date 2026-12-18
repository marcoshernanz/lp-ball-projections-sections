/* Dimension 4, projections: the zone near (e1+e2)/sqrt2, uniformly for q in a box [q_lo, q_hi] (interval
 * arithmetic in q). The same as ext3.c, with W = a_3 X_3 + a_4 X_4 in place of a_3 X_3.
 *
 * a = (r cos th, r sin th, rho cos chi, rho sin chi), r = sqrt(1 - rho^2), th in [th_min, pi/4], chi in [0, pi/4]
 * (a_3 >= a_4 >= 0). U = a_1 X_1 + a_2 X_2 = r V, W = rho Y, Y = cos chi X_3 + sin chi X_4. Then
 *   E|S| = E|U| + E k_U(W) = c2 r nu + r E k_V(tau |Y|),   tau = rho / r,
 * with nu, k_V, k_lo as in ext3.c. The law of |Y|: with probability 1/2 it is that of D+ = cos chi R_3 + sin chi R_4,
 * and with probability 1/2 that of |D-|, D- = cos chi R_3 - sin chi R_4 (R_j = |X_j|, independent signs). Its
 * density is bounded below on the cells [t_j, t_{j+1}] of a grid, uniformly over a chi-box and the q-box, by the
 * routines that bound the densities of the corresponding combinations of R_1, R_2 for k_lo, applied at the angle
 * pi/2 - chi (sin chi R_1 - cos chi R_2 has the law of -D-, and sin chi R_1 + cos chi R_2 that of D+; dividing by
 * cos chi >= 1/sqrt2 keeps the bounds uniform as chi -> 0). With g_j these lower bounds (k_lo is nondecreasing),
 *   E k_V(tau |Y|) >= EK(tau) = sum_j k_lo(tau t_j) dt g_j.
 * Direct form on a box (th, rho in [rho_-, rho_+], chi):  margin >= c2 (r_- nu_- - kappa) + r_- EK(tau_-).
 * Quadratic form for rho in [0, rho_0]: as in ext3.c, with E Y^2 = m_2 for every chi and
 *   E[Y^2; |Y| <= X] >= m_2 - E Y^12 / X^10,   E Y^12 <= 2^6 E R^12   (Minkowski: ||Y||_12 <= (cos chi + sin chi) ||X||_12).
 * Target: kappa = 1 (target "c2") or kappa = min(1, Nd / 2^{1/2-1/q_lo}) (target "d:Nd", Nd an upper bound for
 * N_{q_hi}(d_4), d_4 = (1,1,1,1)/2); then N_q(a) >= min(2^{1/2-1/q}, N_q(d_4)) for every q in the box.
 *
 * Usage: ext4 q_lo q_hi astar target [nth] [eps] [verbose] [dy] [dt] [nchi]   (q_lo, q_hi, astar exact decimals or
 * fractions a/b, read exactly)
 * Covers {a in S^3 : a_1 >= a_2 >= astar, a_3 >= a_4 >= 0} (astar >= 1/sqrt3).
 * Prints one RESULT line; exit status 0 if every box is certified.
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
    double *hcell;      /* lower bound of h on [y_i, y_{i+1}] over the q-box (rounded down) */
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
    /* h = p/Gamma(al) * y^{p-2} exp(-y^p) is unimodal on (0, inf) ((log h)' = (p-2)/y - p y^{p-1} is decreasing),
       so its minimum over a cell [y_i, y_{i+1}] is attained at an endpoint: hcell_i = min(h(y_i), h(y_{i+1})), with
       h at the exact grid points enclosed over the q-box (h(0) = 0) */
    double *hpt = flint_malloc(sizeof(double) * (Q->ny + 3));
    hpt[0] = 0.0;
    for (slong i = 1; i <= Q->ny + 2; i++)
    {
        arb_set_d(y, i * dy);
        arb_log(z, y, PREC);
        arb_sub_ui(v, Q->p, 2, PREC); arb_mul(v, v, z, PREC);          /* (p - 2) log y */
        arb_mul(z, z, Q->p, PREC); arb_exp(z, z, PREC);               /* y^p */
        arb_sub(v, v, z, PREC);
        arb_exp(v, v, PREC);
        arb_mul(v, v, Q->p, PREC); arb_div(v, v, Q->gal, PREC);
        double d = lo_d(v);
        hpt[i] = d >= FP_TINY ? d : 0.0;        /* a lower bound; 0 for tiny values, so no product underflows */
    }
    for (slong i = 0; i <= Q->ny + 1; i++) Q->hcell[i] = hpt[i] < hpt[i + 1] ? hpt[i] : hpt[i + 1];
    flint_free(hpt);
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

/* lower bound of min of h over [a, b] (h unimodal on (0, inf)), for 0 < a <= b: [a, b] lies in [y_ia, y_{ib+1}]
   (proof at h_min in ext.c) */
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

/* Error budget of the double-precision parts (u = 2^-53): fD_cell, fDplus_cell, klo_build and h_min are those of ext.c,
   with the same grids, the same limits NYMAX and JMAX and the same proof (the comment before SAFE in ext.c, parts (a)
   and (b)); in particular each cell length is at least dy (1 - 1.8e-12), resp. dt (1 - 9e-13), and k_lo is a lower
   bound for k_V with exact double coefficients. The other parts:
   (c) klo_eval(y) for a double y >= 0 picks the piece j with t_j <= y < t_{j+1} (or j = J) by exact comparisons, so
       d = fl(y - t_j) >= 0, d <= (y - t_j)(1 + u), and v = K_j + (Ph_j / 2) d + (m_j / 2) d^2 (all terms >= 0; each
       carries at most 5 factors 1 + u, from d and the roundings) times fl(1 - 1e-12) is at most
       k_lo(y) (1 + u)^6 (1 - 1e-12 + u) < k_lo(y).
   (d) ylaw_build, EK. g_j = fl(fl(fl(fl(fp + fm) + fpl) / 2) c) is at most half the exact sum of the three lower
       bounds, the lower bound of the density of |Y| on the cell [t_j, t_{j+1}], t_j = fl(j dt), of the Y-grid (as m_j
       in part (b); J <= JMAX). In EK the argument of k_lo is fl(fl(tau t_j) fl(1 - 1e-15)) < tau t_j, and k_lo is
       nondecreasing. The term of cell j is fl(SAFE(fl(klo SAFE(fl(dt g_j))))): 4 roundings and 2 factors, so it is
       at most klo dt g_j (1 - 2e-12 + 7u) <= klo g_j (t_{j+1} - t_j); the sum of at most JMAX terms is covered by
       the factor fl(1 - 1e-9) as in ext.c. (The mass of L is only printed.)
   (e) mu_Y. On piece j, P_lo(t) / t is monotone, with the values Ph_j / (2 t_j) at t_j and
       (Ph_j / 2 + m_j (t_{j+1} - t_j)) / t_{j+1} at t_{j+1}; the latter is at least Ph_{j+1} / (2 t_{j+1}) times
       1 - (2j + 13) u, by part (b) (Ph_{j+1} <= Ph_j + B_j dt (1 - 1e-12 + 6u), m_j >= (B_j / 2)(1 - 1e-12 - 5u),
       t_{j+1} - t_j >= dt (1 - (2j + 1) u)). Each quotient Ph_j / 2 / t_j has 1 rounding, so the computed minimum is
       at most the exact one times 1 + (2j + 15) u <= 1 + 9e-13, and the factor fl(1 - 1e-12), with its rounding,
       makes mu a lower bound. (Y = 0.05 is far below t_J ~ 2.5, so the pieces meeting [0, Y] are pieces of the grid,
       j <= 2 + Y / dt < JMAX.)
   (f) The rest is evaluated in Arb from exact doubles; the doubles that enter it are directed bounds (lo_d, hi_d, the
       factors noted at each place). */
#define SAFE(x) ((x) * (1 - 1e-12))

/* lower bound of the density of D = c R_1 - s R_2 on the tau-cell [ta, tb], uniformly over the boxes:
   f_D(tau) = int h(x) h((c x - tau)/s) / s dx >= sum_k dy hcell[k] min h(arg) / s_hi */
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
        /* advance (rounded down) */
        K = (K + (Ph / 2) * dt * (1 - 1e-12) + (mm / 2) * dt * dt * (1 - 1e-12)) * (1 - 1e-15);
        Ph = (Ph + (fp + fm + fpl) * dt * (1 - 1e-12)) * (1 - 1e-15);
        if (Ph > 1) Ph = 1;
    }
}
static void klo_clear(klo_t *k) { free(k->t); free(k->Ph); free(k->m); free(k->K); }

/* ---------- the law of |Y|, Y = cos chi X_3 + sin chi X_4, on a chi-box ----------
   g[j] <= density of |Y| on [j dt, (j+1) dt], uniformly over the chi-box and the q-box */
typedef struct { slong J; double dt; double *g; double mass; } ylaw_t;

static void ylaw_build(ylaw_t *L, const qdata *Q, double chi_lo, double chi_hi, double dt, double T_end, double xmax)
{
    thbox T;
    double a = M_PI / 2 - chi_hi, b = M_PI / 2 - chi_lo;
    /* [a (1 - 1e-15), b (1 + 1e-15)] contains [pi/2 - chi_hi, pi/2 - chi_lo]: M_PI / 2 < pi/2, a and b exceed 0.78
       and carry one rounding, and pi/2 - M_PI / 2 < 7e-17 < (1e-15 - 3u) pi/4 */
    thbox_set(&T, a * (1 - 1e-15), b * (1 + 1e-15));
    L->J = (slong) ceil(T_end / dt); L->dt = dt;
    if (L->J > JMAX) { fprintf(stderr, "dt too small for the error budget (J > %d)\n", JMAX); exit(1); }
    L->g = malloc(sizeof(double) * L->J);
    double mass = 0;
    for (slong j = 0; j < L->J; j++)
    {
        double ta = j * dt, tb = (j + 1) * dt;
        double fp = fD_cell(Q, &T, ta, tb, xmax), fm = fD_cell(Q, &T, -tb, -ta, xmax);
        double fpl = fDplus_cell(Q, &T, ta, tb, xmax);
        L->g[j] = (fp + fm + fpl) / 2 * (1 - 1e-12);
        mass += L->g[j] * dt;
    }
    L->mass = mass;
    thbox_clear(&T);
}
static void ylaw_clear(ylaw_t *L) { free(L->g); }


static double klo_eval(const klo_t *k, double y)
{
    if (y <= 0) return 0.0;
    slong j = (slong) floor(y / k->dt);
    if (j > k->J) j = k->J;
    while (j > 0 && k->t[j] > y) j--;                   /* exact comparisons: t_j <= y < t_{j+1}, or j = J */
    while (j < k->J && k->t[j + 1] <= y) j++;
    double v;
    if (j >= k->J)
    {
        /* beyond the grid: P(|V| < t) >= Ph_J / 2, so k_V(y) >= K_J + (Ph_J / 2)(y - t_J) */
        double d = y - k->t[k->J];
        v = k->K[k->J] + k->Ph[k->J] / 2 * d;
    }
    else
    {
        double d = y - k->t[j];
        v = k->K[j] + k->Ph[j] / 2 * d + k->m[j] / 2 * d * d;
    }
    return v * (1 - 1e-12);
}

/* EK(tau) = sum_j k_lo(tau t_j) dt g_j, a lower bound for E k_V(tau' |Y|) for every tau' >= tau */
static double EK(const ylaw_t *L, const klo_t *k, double tau)
{
    double s = 0;
    for (slong j = 1; j < L->J; j++)
        if (L->g[j] > 0) s += SAFE(klo_eval(k, tau * (j * L->dt) * (1 - 1e-15)) * SAFE(L->dt * L->g[j]));
    return s * (1 - 1e-9);
}

/* mu with P_lo(t) >= mu t on [0, Y]: on each piece P_lo(t) / t is monotone, so its minimum over the pieces
   meeting [0, Y] is attained at a grid point (or is m_0 at t -> 0) */
static double mu_Y(const klo_t *k, double Y)
{
    double mu = k->m[0];
    slong jmax = (slong) ceil(Y / k->dt) + 1;
    if (jmax > k->J) jmax = k->J;
    for (slong j = 1; j <= jmax; j++)
    {
        double v = k->Ph[j] / 2 / k->t[j];
        if (v < mu) mu = v;
    }
    return mu * (1 - 1e-12);
}

/* E[Y^2; |Y| <= X] >= m2 - 2^6 E[R^12] / X^10, E R^r = Gamma(al + r be) / Gamma(al) */
static double ER2(const qdata *Q, double X)
{
    arb_t t, u;
    arb_init(t); arb_init(u);
    arb_mul_ui(t, Q->be, 12, PREC); arb_add(t, t, Q->al, PREC); arb_gamma(t, t, PREC); arb_div(t, t, Q->gal, PREC);
    arb_set_d(u, X); arb_pow_ui(u, u, 10, PREC); arb_div(t, t, u, PREC);
    arb_mul_2exp_si(t, t, 6);
    arb_sub(t, Q->m2, t, PREC);
    double r = lo_d(t);
    arb_clear(t); arb_clear(u);
    return r;
}

typedef struct { arb_t c2, kappa, nulo; } tgt_t;

/* nu at the exact angle th and the exact exponent pmin = q_hi/(q_hi - 1): nu = sqrt2 cos th M_p(1, tan th) with the
   power mean M_p(x, y) = ((x^p + y^p)/2)^{1/p}, which is nondecreasing in p; so nu(th) over the q-box is at least
   its value at the smallest p, which is attained at q_hi. Only a lower bound for nu - 1 >= 0 is used. */
static double g_qhi;
static void nu_at(arb_t res, const qdata *Q, double th_d, int pi4)
{
    arb_t pm, bm; arb_init(pm); arb_init(bm);
    arb_set_d(pm, g_qhi); arb_sub_ui(bm, pm, 1, PREC); arb_div(pm, pm, bm, PREC); arb_inv(bm, pm, PREC);
    arb_t th, c, t, u;
    arb_init(th); arb_init(c); arb_init(t); arb_init(u);
    if (pi4) { arb_const_pi(th, PREC); arb_mul_2exp_si(th, th, -2); } else arb_set_d(th, th_d);
    arb_cos(c, th, PREC); arb_tan(u, th, PREC);
    arb_log(t, u, PREC); arb_mul(t, t, pm, PREC); arb_exp(t, t, PREC);
    arb_add_ui(t, t, 1, PREC); arb_mul_2exp_si(t, t, -1);
    arb_log(t, t, PREC); arb_mul(t, t, bm, PREC); arb_exp(t, t, PREC);
    arb_mul(t, t, c, PREC);
    arb_set_ui(u, 2); arb_sqrt(u, u, PREC); arb_mul(res, t, u, PREC);
    arb_clear(th); arb_clear(c); arb_clear(t); arb_clear(u); arb_clear(pm); arb_clear(bm);
}

static int g_nboxes = 0, g_fail = 0;
static double g_worst_direct = 1e9, g_worst_B = 1e9;

/* direct form on [rlo, rhi] (rlo > 0); returns the lower bound of the margin */
static double direct_margin(const ylaw_t *L, const klo_t *k, const arb_t c2, const arb_t kappa, const arb_t nulo,
                            double rlo, double rhi)
{
    arb_t r, t, u, E;
    arb_init(r); arb_init(t); arb_init(u); arb_init(E);
    /* r_- = sqrt(1 - rhi^2) (lower bound) */
    arb_set_d(t, rhi); arb_sqr(t, t, PREC); arb_sub_ui(t, t, 1, PREC); arb_neg(t, t); arb_sqrt(r, t, PREC);
    double r_lo = lo_d(r);
    /* tau_- = rlo / sqrt(1 - rlo^2), rounded down (k_lo is nondecreasing) */
    arb_set_d(t, rlo); arb_sqr(u, t, PREC); arb_sub_ui(u, u, 1, PREC); arb_neg(u, u); arb_sqrt(u, u, PREC);
    arb_div(t, t, u, PREC);
    double ek = EK(L, k, lo_d(t));
    /* c2 (r nu - kappa) = c2 r (nu - 1) + c2 (r - kappa), with nu - 1 >= max(0, lower bound) */
    /* lo_d(nulo) <= nu <= sqrt2: the subtraction is exact (Sterbenz) if lo_d(nulo) >= 1/2, and negative otherwise */
    double nm1 = lo_d(nulo) - 1; if (nm1 < 0) nm1 = 0;
    arb_set_d(u, nm1); arb_mul(u, u, r, PREC); arb_mul(u, u, c2, PREC);
    arb_sub(t, r, kappa, PREC); arb_mul(E, t, c2, PREC); arb_add(E, E, u, PREC);
    arb_set_d(u, r_lo); arb_set_d(t, ek); arb_mul(t, t, u, PREC); arb_add(E, E, t, PREC);
    double res = lo_d(E);
    arb_clear(r); arb_clear(t); arb_clear(u); arb_clear(E);
    return res;
}

static int do_rho(const ylaw_t *L, const klo_t *k, const arb_t c2, const arb_t kappa, const arb_t nulo,
                  double rlo, double rhi, int depth, int verbose)
{
    g_nboxes++;
    double m = direct_margin(L, k, c2, kappa, nulo, rlo, rhi);
    if (m >= 0) { double nm = m / (rlo * rlo); if (nm < g_worst_direct) g_worst_direct = nm; return 1; }
    if (depth == 0) { g_fail++; if (verbose > 2) printf("  FAIL rho [%.6f, %.6f] margin %.3e\n", rlo, rhi, m); return 0; }
    double rm = 0.5 * (rlo + rhi);
    int a = do_rho(L, k, c2, kappa, nulo, rlo, rm, depth - 1, verbose);
    int b = do_rho(L, k, c2, kappa, nulo, rm, rhi, depth - 1, verbose);
    return a && b;
}

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: ext4 q_lo q_hi astar target [nth] [eps] [verbose] [dy] [dt] [nchi]\n"); return 1; }
    /* q_lo, q_hi and astar are read as exact rationals; the program works with the doubles qlo <= q_lo and
       qhi >= q_hi and with astar rounded down, so it certifies a box and a zone that contain those of the arguments
       (as in ext.c). The RESULT line prints the doubles qlo, qhi and astar with %.17g (read back exactly); [qlo, qhi]
       is the box certified. */
    fmpq_t Qlo, Qhi, Qa; fmpq_init(Qlo); fmpq_init(Qhi); fmpq_init(Qa);
    if (parse_rat(Qlo, argv[1]) || parse_rat(Qhi, argv[2]) || parse_rat(Qa, argv[3]))
    { fprintf(stderr, "q_lo, q_hi, astar: exact decimals or fractions a/b\n"); return 1; }
    if (fmpq_cmp_si(Qlo, 1) <= 0 || fmpq_cmp(Qlo, Qhi) > 0 || fmpq_sgn(Qa) <= 0 || fmpq_cmp_si(Qa, 1) >= 0)
    { fprintf(stderr, "need 1 < q_lo <= q_hi and 0 < astar < 1\n"); return 1; }
    double qlo = rat_d(Qlo, ARF_RND_FLOOR), qhi = rat_d(Qhi, ARF_RND_CEIL), astar = rat_d(Qa, ARF_RND_FLOOR);
    if (!(qlo > 1)) { fprintf(stderr, "q_lo too close to 1\n"); return 1; }
    g_qhi = qhi;
    if (astar < 0.5774) { fprintf(stderr, "astar must be >= 1/sqrt3\n"); return 1; }
    int nth = argc > 5 ? atoi(argv[5]) : 32;
    double eps = argc > 6 ? atof(argv[6]) : 0.005;
    int verbose = argc > 7 ? atoi(argv[7]) : 0;
    double p_hi = qlo / (qlo - 1);
    double dy = argc > 8 ? atof(argv[8]) : fmin(0.002, 0.05 / p_hi);
    double dt0 = argc > 9 ? atof(argv[9]) : fmin(0.005, 0.1 / p_hi);
    int nchi = argc > 10 ? atoi(argv[10]) : 8;
    if (nth < 1 || nchi < 1) { fprintf(stderr, "nth and nchi must be positive\n"); return 1; }   /* else no box is tested */
    qdata Q;
    qdata_init(&Q, qlo, qhi, dy, 3.0);
    /* kappa */
    arb_t kappa, t, u, v;
    arb_init(kappa); arb_init(t); arb_init(u); arb_init(v);
    const char *tg = argv[4];
    if (!strcmp(tg, "c2")) arb_one(kappa);
    else if (!strncmp(tg, "d:", 2))
    {
        /* kappa = min(1, Nd / 2^{1/2 - 1/qlo}) rounded up; qlo <= q_lo is the left end of the box of doubles */
        arb_t Nd; arb_init(Nd);
        if (arb_set_str(Nd, tg + 2, PREC)) { fprintf(stderr, "bad Nd\n"); return 1; }
        arb_set_d(t, qlo); arb_inv(t, t, PREC); arb_neg(t, t); arb_set_d(u, 0.5); arb_add(t, t, u, PREC);
        arb_set_ui(u, 2); arb_pow(u, u, t, PREC);
        arb_div(kappa, Nd, u, PREC);
        double kh = hi_d(kappa); if (kh > 1) kh = 1;
        arb_set_d(kappa, kh);
        arb_clear(Nd);
    }
    else { fprintf(stderr, "bad target\n"); return 1; }
    printf("q in [%.6f, %.6f]: c2 in [%.6f, %.6f], kappa <= %.8f, dy = %g\n", qlo, qhi, lo_d(Q.c2), hi_d(Q.c2), hi_d(kappa), dy);
    double pi4 = M_PI / 4;
    ylaw_t *YL = malloc(sizeof(ylaw_t) * nchi);
    double minmass = 1;
    for (int c = 0; c < nchi; c++)
    {
        ylaw_build(YL + c, &Q, pi4 * c / nchi, c == nchi - 1 ? pi4 + 1e-15 : pi4 * (c + 1) / nchi, 2 * dt0, 4.0, 3.0);
        if (YL[c].mass < minmass) minmass = YL[c].mass;
    }
    printf("laws of |Y| on %d chi-boxes, smallest mass %.6f\n", nchi, minmass);
    double thmin;
    { arb_set_d(t, astar); arb_asin(t, t, PREC); thmin = lo_d(t); }
    int allok = 1;
    const double RHO0 = 0.01, Y = 0.05;
    for (int i = 0; i < nth; i++)
    {
        double tlo = thmin + (pi4 - thmin) * i / nth, thi = thmin + (pi4 - thmin) * (i + 1) / nth;
        int top = (i == nth - 1);
        if (top) thi = pi4 + 1e-15;
        thbox T; thbox_set(&T, tlo, thi);
        /* rho_max >= sqrt(1 - astar^2 / sin^2 th_+) */
        double rmax;
        {
            arb_set_d(t, astar); arb_sqr(t, t, PREC);
            arb_set_d(u, T.shi); arb_sqr(u, u, PREC); arb_div(t, t, u, PREC);
            arb_sub_ui(t, t, 1, PREC); arb_neg(t, t);
            rmax = hi_d(t) > 0 ? hi_d(t) : 0;
            if (rmax > 0) { arb_set_d(t, rmax); arb_sqrt(t, t, PREC); rmax = hi_d(t); }
        }
        klo_t k;
        klo_build(&k, &Q, &T, dt0, 2.5, 3.0);
        arb_t nulo; arb_init(nulo);
        nu_at(nulo, &Q, T.th_hi, top);
        /* quadratic form on [0, RHO0] */
        int okq;
        {
            double mu = mu_Y(&k, Y);
            double r_lo; arb_set_d(t, RHO0); arb_sqr(t, t, PREC); arb_sub_ui(t, t, 1, PREC); arb_neg(t, t); arb_sqrt(t, t, PREC); r_lo = fp_pos(lo_d(t));
            double tau_hi = RHO0 / r_lo * (1 + 1e-12);         /* >= tau_0: 2 roundings and the factor */
            double er2 = ER2(&Q, Y / tau_hi);                  /* X = fl(Y / tau_hi) <= Y / tau_0 */
            /* B >= -c2 / (1 + r_lo) + (mu / 2) er2   (1 / r >= 1) */
            arb_set_d(u, r_lo); arb_add_ui(u, u, 1, PREC); arb_div(t, Q.c2, u, PREC); arb_neg(t, t);
            arb_set_d(u, mu); arb_set_d(v, er2); arb_mul(u, u, v, PREC); arb_mul_2exp_si(u, u, -1);
            arb_add(t, t, u, PREC);                     /* in Arb: valid for either sign of er2 */
            double B = lo_d(t);
            okq = B >= 0;
            if (!okq)
            {
                /* margin >= c2 (nu - 1)_+ (1 - rho0^2) + c2 (1 - kappa) + rho0^2 B */
                double nm1 = lo_d(nulo) - 1; if (nm1 < 0) nm1 = 0;            /* exact, see direct_margin */
                arb_set_d(u, nm1 * (1 - RHO0 * RHO0) * (1 - 1e-12)); arb_mul(u, u, Q.c2, PREC);   /* nm1 >= 0; the factor absorbs the roundings */
                arb_one(t); arb_sub(t, t, kappa, PREC); arb_mul(t, t, Q.c2, PREC); arb_add(u, u, t, PREC);
                { double rb = RHO0 * RHO0 * B; arb_set_d(t, rb * (rb < 0 ? 1 + 1e-12 : 1 - 1e-12)); } arb_add(u, u, t, PREC);   /* rounded down */
                okq = lo_d(u) >= 0;
            }
            if (B < g_worst_B) g_worst_B = B;
            g_nboxes++;
            if (!okq) { g_fail++; if (verbose) printf("  FAIL quadratic form, th box %d: B >= %.3e (mu %.5f, E R^2 %.5f)\n", i, B, mu, er2); }
            if (verbose > 1) printf("  th [%.5f, %.5f]: m0 = %.5f mu = %.5f ER2 = %.5f B = %.5f rho_max = %.4f\n", tlo, thi, k.m[0], mu, er2, B, rmax);
        }
        int okd = 1;
        if (rmax > RHO0)
            for (int c = 0; c < nchi && (okd || verbose); c++)
            {
                double rlo = RHO0;
                while (rlo < rmax)
                {
                    double rhi = fmin(rlo * (1 + eps), rmax);
                    if (!do_rho(YL + c, &k, Q.c2, kappa, nulo, rlo, rhi, 8, verbose))
                    {
                        okd = 0;
                        if (verbose) printf("  FAIL th box %d chi box %d rho [%.5f, %.5f]\n", i, c, rlo, rhi);
                        else break;
                    }
                    rlo = rhi;
                }
            }
        if (!(okq && okd)) { allok = 0; if (verbose) printf("  th box %d [%.5f, %.5f] failed (m0 = %.5f)\n", i, tlo, thi, k.m[0]); }
        arb_clear(nulo);
        klo_clear(&k); thbox_clear(&T);
        if (!allok && !verbose) break;                  /* the box is not certified: stop early */
    }
    fp_check();
    printf("RESULT q=[%.17g,%.17g] astar=%.17g target=%s kappa=%.10f nchi=%d boxes=%d fail=%d worstB=%.3e "
           "worst_direct/rho^2=%.3e %s\n", qlo, qhi, astar, tg, hi_d(kappa), nchi, g_nboxes, g_fail, g_worst_B,
           g_worst_direct, allok ? "OK" : "FAILED");
    for (int c = 0; c < nchi; c++) ylaw_clear(YL + c);
    free(YL);
    fmpq_clear(Qlo); fmpq_clear(Qhi); fmpq_clear(Qa); arb_clear(kappa); arb_clear(t); arb_clear(u); arb_clear(v);
    qdata_clear(&Q);
    return allok ? 0 : 2;
}
