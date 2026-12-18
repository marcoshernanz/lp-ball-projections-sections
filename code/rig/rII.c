/* Region II at an exact exponent q0, with a Barthe-Naor box [q0, q1].
 *
 * Claim checked: for every unit a with a_1 > 1/sqrt2 and a_2 <= a* (a* = 0: no restriction on a_2),
 *     E|sum a_j X_j|  >=  tau := sup_{q in [q0, q1]} T(q) / Gamma(1/q0),   T(q) = Gamma(1/q) c*(q),
 * at q = q0. By Barthe-Naor monotonicity (Gamma(1/q) E|S_q(a)| nondecreasing in q) this gives
 * E|S_q(a)| >= c*(q) for all q in [q0, q1].
 *
 * Bounds used:
 *  Region III: E|S| >= a_1 m1, so a_1 >= A0 = tau/m1 is done.
 *  H bound:    E|S| >= sum_{j>=2} (a_j^2/sigma^2) H(a_1, a_j),  sigma^2 = 1 - a_1^2,
 *              H(a, b) = (2/pi) int_0^inf (1 - |phi(a t)| |phi(b t)|^{sigma^2/b^2}) / t^2 dt,
 *              so it suffices that H(a, b) >= tau for a in (1/sqrt2, A0], b in (0, min(a*, sigma)].
 *  Cells in (a, b): with kappa(u) = log|phi(u)|/u^2 <= 0,
 *              |phi(b t)|^{sigma^2/b^2} = exp(sigma^2 t^2 kappa(b t)),
 *              and on a t-cell the integrand is bounded below with range maxima of |phi| and kappa
 *              (tabulated rigorously on a fine u-grid); kappa <= -m2/2 on [0, sqrt(2/m2)] (envelope lemma).
 *  Small t:    1 - AB >= m2 t^2/2 - K4 t^4 on [0, t0].
 *  Large t:    |phi(u)| <= D/u.
 *  q0 = 1:     Rademacher mode, phi(u) = cos u (m2 = m4 = m1 = 1, kappa <= -1/2 on [0, sqrt2] since
 *              log cos u <= -u^2/2 there); the integrand is dropped (it is >= 0) beyond t = UMAX/a.
 * Floating-point sums use explicit relative safety factors on top of rigorously rounded table values (fpsafe.h:
 * every operation is correctly rounded, u = 2^-53, and the run fails if an operation underflows or overflows).
 * Error budget of H_cell: the exponentials are upper bounds (exp_ub of fpsafe.h, with the argument moved up by a
 * relative 2e-15, more than the 7 roundings that produce it); each term of the sum is produced by at most 8 further
 * roundings (relative error below 1e-15) before its factor (1 - 1e-14); the terms, all >= 0, are added in blocks of at
 * most 4097 (relative error at most 4096 u < 5e-13 by the standard bound for recursive summation), each block is
 * multiplied by (1 - 1e-12), and the at most 400001 blocks and the head are added (relative error below 4.5e-11);
 * the final factor (1 - 1e-10) absorbs this and the roundings of 2/pi.
 *
 * With the optional last argument c2 the target is c2 instead of c*: T(q) = Gamma(1/q) c2(q) = 2^{1/2-1/q}.
 * With d:<Nd> it is T(q) = min(2^{1/2-1/q}, Nd), Nd a decimal upper bound for the second target over the box
 * (for the diagonal, N_{q1}(d_n): N_q(d_n) is nondecreasing in q), so that sup T <= min(sup 2^{1/2-1/q}, Nd).
 *
 * With a further argument alo the range of a_1 is (alo, A0] instead of (1/sqrt2, A0] (lem:H holds for any a_1).
 *
 * Fixed dimension n (last argument n:<n>:<mu>, mu >= 0): the cells must satisfy
 *     H(a, b) >= tau + mu (1 - sigma^2/((n - 1) b^2))      instead of H(a, b) >= tau.
 * This suffices for unit vectors in R^n: if m <= n - 1 of a_2, ..., a_n are nonzero, the weights a_j^2/sigma^2 sum
 * to 1, so sum_j (a_j^2/sigma^2) (tau + mu (1 - sigma^2/((n - 1) a_j^2))) = tau + mu (1 - m/(n - 1)) >= tau.
 * The right side is largest at the corner (a_hi, b_hi) of a cell, where it is evaluated (rounded up).
 *
 * With the further argument sorted, b also stays below the upper end of the a-cell: when a_1 is the largest
 * coordinate, every b = a_j (j >= 2) satisfies b <= a_1. (Without it, b runs up to min(a*, sigma), which is below
 * a_1 anyway when a_1 > 1/sqrt2.)
 *
 * Small distinguished coordinate (argument small:<ahi>:<bmax> in place of sorted): the cells cover a in [0, ahi]
 * and b in (0, min(bmax, sigma)], i.e. the claim is checked for unit vectors with some coordinate |a_k| <= ahi and all
 * the others at most bmax (lem:H with a_k as the distinguished coordinate). The t-integration then stops at
 * UMAX/max(a_hi, b_hi), and the tail uses 1 - |phi(a t)| |phi(b t)|^{sigma^2/b^2} >= 1 - D/(max(a, b) t), from
 * |phi(u)| <= min(1, D/u) and (D/(b t))^{sigma^2/b^2} <= D/(b t) when b <= sigma and D <= b t.
 *
 * Usage: rII q0 q1 astar [verbose] [minmargin] [c2|cs|d:<Nd>] [alo] [n:<n>:<mu>] [sorted|small:<ahi>:<bmax>]   (cells must have
 * H - tau >= minmargin, default 0)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "integ.h"

#define PREC 128
static int verbose = 0;
static double MINMARG = 0;   /* a cell counts as certified only if H - tau >= MINMARG */
static int NDIM = 0;         /* fixed dimension (0: none) */
static double MU = 0;        /* the slope mu of the fixed-dimension criterion */
/* auto slope (n:<n>:auto): each a-strip of width 0.01 is checked with the first slope of MUS that certifies it. The
   argument of the fixed-dimension criterion fixes a_1 (resp. the distinguished coordinate), so mu may depend on it. */
static int AUTO = 0, STRIP_FAIL = 0;
static const double MUS[] = {0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.008, 0.010, 0.013, 0.016, 0.02};
#define NMUS ((int) (sizeof(MUS) / sizeof(MUS[0])))
static int SORTED = 0;       /* b <= a_1: cells with blo > ahi are empty */
static int SMALL = 0;        /* small distinguished coordinate: a in [0, SAHI], b <= SBMAX */
static double SAHI = 0, SBMAX = 0;

static double ub(const arb_t x) { arf_t t; arf_init(t); arb_get_ubound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_CEIL); arf_clear(t); return d; }
static double lb(const arb_t x) { arf_t t; arf_init(t); arb_get_lbound_arf(t, x, 60); double d = arf_get_d(t, ARF_RND_FLOOR); arf_clear(t); return d; }

static void parse_q(fmpq_t r, const char * s)
{
    const char * sl = strchr(s, '/');
    if (sl)
    {
        fmpq_t a, b; fmpq_init(a); fmpq_init(b);
        char buf[64]; size_t n = (size_t)(sl - s); if (n > 63) n = 63;
        memcpy(buf, s, n); buf[n] = 0;
        parse_q(a, buf); parse_q(b, sl + 1);
        fmpq_div(r, a, b);
        fmpq_clear(a); fmpq_clear(b);
        return;
    }
    fmpz_t num, den; fmpz_init(num); fmpz_init(den); fmpz_one(den);
    int frac = 0;
    for (const char * c = s; *c; c++)
    {
        if (*c == '.' && !frac) frac = 1;
        else if (*c >= '0' && *c <= '9')
        {
            fmpz_mul_ui(num, num, 10); fmpz_add_ui(num, num, *c - '0');
            if (frac) fmpz_mul_ui(den, den, 10);
        }
        else { fprintf(stderr, "bad number %s (digits, at most one point, a/b)\n", s); exit(1); }
    }
    if (!*s) { fprintf(stderr, "empty number\n"); exit(1); }
    fmpq_set_fmpz_frac(r, num, den);
    fmpz_clear(num); fmpz_clear(den);
}

static void set_iv(arb_t x, double a, double b, slong prec)
{
    arf_t l, u; arf_init(l); arf_init(u);
    arf_set_d(l, a); arf_set_d(u, b);
    arb_set_interval_arf(x, l, u, prec);
    arf_clear(l); arf_clear(u);
}

/* ------------------------------------------------------------------ range-max tables */

typedef struct { int n, levels; double * v; } rmq_t;   /* sparse table, v[k*n + i] = max over [i, i + 2^k) */

static void rmq_build(rmq_t * R, const double * x, int n)
{
    int L = 1; while ((1 << L) <= n) L++;
    R->n = n; R->levels = L;
    R->v = malloc(sizeof(double) * (size_t) n * L);
    memcpy(R->v, x, sizeof(double) * n);
    for (int k = 1; k < L; k++)
        for (int i = 0; i + (1 << k) <= n; i++)
            R->v[(size_t) k * n + i] = fmax(R->v[(size_t)(k-1) * n + i], R->v[(size_t)(k-1) * n + i + (1 << (k-1))]);
}

static double rmq(const rmq_t * R, int i, int j)   /* max over cells i..j inclusive */
{
    if (i < 0) i = 0;                       /* cell 0 starts at u = 0 */
    if (j >= R->n) { fprintf(stderr, "table too short\n"); exit(1); }
    if (j < i) j = i;
    int len = j - i + 1, k = 0;
    while ((2 << k) <= len) k++;
    return fmax(R->v[(size_t) k * R->n + i], R->v[(size_t) k * R->n + j - (1 << k) + 1]);
}

#define DU 0.0005
static int NU;
static double UMAX = 60.0;
static rmq_t Rphi, Rkap;

/* Table cell i contains [i/2000, (i+1)/2000] (it is widened by a relative 1e-12). The exact u in
   [u0, u1] (u0, u1 computed products, relative error < 3e-16) lie in the cells floor(2000 u), and the
   relative factors 1 -+ 1e-13 make the computed indices bracket these. */
static double phi_sup(double u0, double u1)    /* sup |phi| on [u0, u1] */
{
    return rmq(&Rphi, (int) floor(u0 * (1 - 1e-13) / DU), (int) floor(u1 * (1 + 1e-13) / DU));
}
static double kap_sup(double u0, double u1)    /* sup kappa on [u0, u1] */
{
    return rmq(&Rkap, (int) floor(u0 * (1 - 1e-13) / DU), (int) floor(u1 * (1 + 1e-13) / DU));
}

/* ------------------------------------------------------------------ cell bound */

typedef struct { double m2, m2lo, m4, D, u1, tau; } consts_t;
static consts_t C;

/* lower bound of min over the cell of H(a, b) */
static double H_cell(double alo, double ahi, double blo, double bhi)
{
    /* 1 - a^2 = (1 - a)(1 + a): 1 - a is exact for a in [1/2, 1], so the relative error is < 3e-16 */
    double sig2min = (1 - ahi) * (1 + ahi) * (1 - 1e-15);
    double sig2max = (1 - alo) * (1 + alo) * (1 + 1e-15);
    double t0 = 0.02;
    /* [0, t0] */
    double K4 = C.m4 * (ahi * ahi * ahi * ahi) / 24 + C.m2 * C.m2 * (ahi * ahi * sig2max / 4 + sig2max * sig2max / 8);
    /* m2lo: lower bound of m2. The factor (1 - 1e-15) on the positive part also covers the rounding of the
       difference, and (1 + 1e-13) the roundings of K4 t0^3/3 (sums and products of positive numbers) */
    double head = C.m2lo * t0 / 2 * (1 - 1e-15) - K4 * (t0 * t0 * t0) / 3 * (1 + 1e-13);
    if (!(head > 0)) { fprintf(stderr, "head not positive\n"); exit(1); }
    double sum = 0, blk = 0;
    long nblk = 0;
    int inblk = 0;
    if (bhi * t0 > C.u1 || ahi * t0 > 0.5) { fprintf(stderr, "t0 too large\n"); exit(1); }
    double Tend = UMAX / fmax(ahi, SMALL ? bhi : 0) * (1 - 1e-12);
    double t = t0;
    while (t < Tend)
    {
        double dt = t < 4 ? 0.0005 : (t < 10 ? 0.001 : 0.004);
        double tb = fmin(t + dt, Tend);
        double A = fmin(1.0, phi_sup(alo * t, ahi * tb));
        double K = kap_sup(blo * t, bhi * tb);
        if (K > 0) K = 0;
        /* the computed argument x <= 0 has relative error below 4u; x (1 - 2e-15) is above the exact product */
        double B = exp_ub(sig2min * t * t * K * (1 - 2e-15));
        if (B > 1) B = 1;
        double v = 1 - A * B * (1 + 1e-15);
        /* on [t, tb] the integrand is at least w(t') = (1 - A exp(-c t'^2))/t'^2, c = -sig2min K >= 0 (A <= 1), which is
           nonincreasing in t'; so the step contributes at least v(t) (1/t - 1/tb) (v nondecreasing) and at least
           w(tb) (tb - t). 1/t - 1/tb = (tb - t)/(t tb); tb - t is exact (Sterbenz, t >= t0 > tb - t) */
        double Bb = exp_ub(sig2min * tb * tb * K * (1 - 2e-15));
        if (Bb > 1) Bb = 1;
        double vb = 1 - A * Bb * (1 + 1e-15);
        double s1 = v > 0 ? v * ((tb - t) / (t * tb)) : 0, s2 = vb > 0 ? vb * ((tb - t) / (tb * tb)) : 0;
        /* both factors in kappa form: |phi(a t')| = exp(a^2 t'^2 kappa(a t')) <= exp(alo^2 t'^2 KA), KA = sup kappa on
           [alo t, ahi tb] (<= 0), so A(t') B(t') <= exp(-cc t'^2), cc = -(alo^2 KA + sig2min K) >= 0, and the integrand
           is at least (1 - exp(-cc t'^2))/t'^2, nonincreasing in t' */
        double KA = kap_sup(alo * t, ahi * tb);
        if (KA > 0) KA = 0;
        double Bc = exp_ub((alo * alo * KA + sig2min * K) * tb * tb * (1 - 2e-15));   /* 7 roundings, same signs */
        double s3 = Bc < 1 ? (1 - Bc * (1 + 1e-15)) * ((tb - t) / (tb * tb)) : 0;
        double st = fmax(fmax(s1, s2), s3);
        if (st > 0)
        {
            blk += st * (1 - 1e-14);
            if (++inblk == 4096) { sum += blk * (1 - 1e-12); blk = 0; inblk = 0; nblk++; }
        }
        t = tb;
    }
    /* tail: 1 - |phi(a t)| >= 1 - D/(a t); in Rademacher mode (D = 0) the tail is dropped */
    if (C.D > 0)
    {
        double am = alo;
        if (SMALL && blo > am && bhi * bhi * (1 + 1e-15) <= sig2min && C.D <= blo * Tend * (1 - 1e-15)) am = blo;
        if (am > 0)
        {
            /* (1 - 1e-15) on the positive part covers its rounding and that of the difference */
            double tl = 1 / Tend * (1 - 1e-15) - C.D / (2 * am * Tend * Tend) * (1 + 1e-15);
            if (tl > 0) blk += tl * (1 - 1e-14);
        }
    }
    sum += blk * (1 - 1e-12); nblk++;
    if (nblk > 400000) { fprintf(stderr, "too many blocks\n"); exit(1); }
    return 2 / M_PI * (head + sum) * (1 - 1e-10);
}

/* ------------------------------------------------------------------ main */

static long ncell = 0;
static const char * Q0S, * Q1S;
static double worst = 1e9;
static int fails = 0;

static void check(double alo, double ahi, double blo, double bhi, int depth)
{
    if (SORTED && blo > ahi) return;
    if (AUTO && STRIP_FAIL) return;
    ncell++;
    double h = H_cell(alo, ahi, blo, bhi);
    double req = C.tau;
    if (NDIM)
    {
        /* tau + mu - mu sigma^2/((n-1) b^2) at (ahi, bhi), with sigma^2 >= (1 - ahi)(1 + ahi), rounded up */
        double sig2lo = (1 - ahi) * (1 + ahi) * (1 - 1e-15);
        double r = MU * sig2lo / ((NDIM - 1) * bhi * bhi) * (1 - 1e-14);
        req = (C.tau + MU) * (1 + 1e-15) - r;
    }
    double m = h - req;
    if (m >= MINMARG) { if (m < worst) worst = m; return; }
    if (ahi - alo < 2e-5 && bhi - blo < 2e-4)
    {
        if (AUTO) { STRIP_FAIL = 1; return; }
        fails++;
        if (verbose) printf("  FAIL a=[%.6f,%.6f] b=[%.5f,%.5f] H>=%.6f req=%.6f\n", alo, ahi, blo, bhi, h, req);
        if (m < worst) worst = m;
        if (!verbose)
        {
            printf("RESULT q0=%s q1=%s FAILED at a=[%.6f,%.6f] b=[%.5f,%.5f] H>=%.6f req=%.6f\n",
                   Q0S, Q1S, alo, ahi, blo, bhi, h, req);
            exit(2);
        }
        return;
    }
    /* split the longer side relative to its loss weight */
    if ((ahi - alo) * 8 > (bhi - blo))
    {
        double mid = 0.5 * (alo + ahi);
        check(alo, mid, blo, bhi, depth + 1); check(mid, ahi, blo, bhi, depth + 1);
    }
    else
    {
        double mid = 0.5 * (blo + bhi);
        check(alo, ahi, blo, mid, depth + 1); check(alo, ahi, mid, bhi, depth + 1);
    }
}

int main(int argc, char ** argv)
{
    if (argc < 4) { fprintf(stderr, "usage: rII q0 q1 astar [verbose] [minmargin] [c2|cs|d:<Nd>] [alo]\n"); return 1; }
    int target_c2 = argc > 6 && strcmp(argv[6], "c2") == 0;
    int target_d = argc > 6 && strncmp(argv[6], "d:", 2) == 0;
    if (argc > 6 && !target_c2 && !target_d && strcmp(argv[6], "cs") != 0) { fprintf(stderr, "bad target %s\n", argv[6]); return 1; }
    double Nd_up = INFINITY;
    if (target_d) { arb_t x; arb_init(x); if (arb_set_str(x, argv[6] + 2, PREC)) { fprintf(stderr, "bad Nd\n"); return 1; }
        Nd_up = fp_pos(ub(x)); arb_clear(x); }
    double a_lo = 0.70710678118654746;   /* <= 1/sqrt2 */
    if (argc > 7) { arb_t x; arb_init(x); if (arb_set_str(x, argv[7], PREC)) { fprintf(stderr, "bad alo\n"); return 1; }
        a_lo = lb(x); arb_clear(x); }
    if (argc > 8)
    {
        if (sscanf(argv[8], "n:%d:auto", &NDIM) == 1 && strstr(argv[8], ":auto")) { AUTO = 1; if (NDIM < 3) { fprintf(stderr, "bad n\n"); return 1; } }
        else if (sscanf(argv[8], "n:%d:%lf", &NDIM, &MU) != 2 || NDIM < 3 || MU < 0) { fprintf(stderr, "bad n:<n>:<mu>\n"); return 1; }
    }
    if (argc > 9)
    {
        if (strcmp(argv[9], "sorted") == 0) SORTED = 1;
        else if (strncmp(argv[9], "small:", 6) == 0)
        {
            char buf[64]; snprintf(buf, sizeof buf, "%s", argv[9] + 6);
            char * c = strchr(buf, ':');
            if (!c) { fprintf(stderr, "bad option %s\n", argv[9]); return 1; }
            *c = 0;
            arb_t x; arb_init(x);
            if (arb_set_str(x, buf, PREC)) { fprintf(stderr, "bad ahi\n"); return 1; }
            SAHI = ub(x);
            if (arb_set_str(x, c + 1, PREC)) { fprintf(stderr, "bad bmax\n"); return 1; }
            SBMAX = ub(x);
            arb_clear(x);
            if (!(SAHI > 0 && SAHI < 0.5 && SBMAX > 0 && SBMAX < 0.71)) { fprintf(stderr, "bad small range\n"); return 1; }
            SMALL = 1;
        }
        else { fprintf(stderr, "bad option %s\n", argv[9]); return 1; }
    }
    /* alo is the lower end of the a-range and a divisor below; with small: the range starts at 0 and alo is not used */
    if (!SMALL) a_lo = fp_pos(a_lo);
    verbose = argc > 4 ? atoi(argv[4]) : 0;
    MINMARG = argc > 5 ? atof(argv[5]) : 0;
    if (MINMARG < 0) MINMARG = 0;
    Q0S = argv[1]; Q1S = argv[2];
    double astar;                        /* the decimal a* rounded up: the cells cover b <= a* */
    { arb_t x; arb_init(x); if (arb_set_str(x, argv[3], PREC)) { fprintf(stderr, "bad astar\n"); return 1; }
        astar = arb_is_zero(x) ? 0 : fp_pos(ub(x)); arb_clear(x); }
    slong prec = PREC;
    fmpq_t q0, q1; fmpq_init(q0); fmpq_init(q1);
    parse_q(q0, argv[1]); parse_q(q1, argv[2]);
    if (fmpq_cmp(q0, q1) > 0) { fprintf(stderr, "q0 > q1\n"); return 1; }

    int rad = fmpq_is_one(q0);   /* q0 = 1: Rademacher */
    phi_ctx_t ctx;
    if (rad) UMAX = 600.0;
    /* the integration in t stops at UMAX/a_1, where b t <= UMAX as long as b <= a_1; when a* > a_lo the
       b-cells may lie above the a-cells, and the tables are extended to UMAX astar / a_lo */
    double TABMAX = UMAX;
    if (!SMALL && astar > a_lo) TABMAX = UMAX * astar / a_lo * (1 + 1e-9);
    if (!rad) phi_ctx_init(ctx, q0, TABMAX + 1, 0.5, 0.4, 24, 128);

    /* constants at q0 */
    arb_t t, u, al, aW, T1, T2, m1;
    arb_init(t); arb_init(u); arb_init(al); arb_init(aW); arb_init(T1); arb_init(T2); arb_init(m1);
    if (rad)
    {
        C.m2 = C.m2lo = C.m4 = 1.0;
        C.D = 0;                              /* no tail term */
        arb_one(m1);
    }
    else
    {
        C.m2 = fp_pos(ub(ctx->m2));
        C.m2lo = fp_pos(lb(ctx->m2));
        arb_t r; arb_init(r); arb_set_ui(r, 4);
        lq_moment(t, ctx->alpha, ctx->beta, r, prec); C.m4 = fp_pos(ub(t));
        arb_clear(r);
        C.D = fp_pos(ub(ctx->D));
        arb_set(m1, ctx->m1);
    }
    C.u1 = sqrt(2 / C.m2) * (1 - 1e-12);   /* m2 rounded up: smaller u1 is safe */
    /* tau = sup_{alpha in [1/q1, 1/q0]} T / Gamma(1/q0),  T <= min(2^{1/2-alpha}, sqrt(2(1-alpha)/sin(pi alpha))) */
    arb_set_fmpq(t, q0, prec); arb_inv(t, t, prec);
    arb_set_fmpq(u, q1, prec); arb_inv(u, u, prec);
    arb_union(aW, t, u, prec);
    arb_set_d(T1, 0.5); arb_sub(T1, T1, aW, prec); arb_const_log2(t, prec); arb_mul(T1, T1, t, prec); arb_exp(T1, T1, prec);
    arb_sub_ui(t, aW, 1, prec); arb_neg(t, t); arb_mul_2exp_si(t, t, 1);
    arb_sin_pi(u, aW, prec); arb_div(T2, t, u, prec); arb_sqrt(T2, T2, prec);
    /* T2 is indeterminate when the window contains alpha = 1 (q0 = 1); then only T1 is used */
    double T2up = arb_is_finite(T2) ? ub(T2) : INFINITY;
    double Tsup = target_c2 ? ub(T1) : target_d ? fmin(ub(T1), Nd_up) : fmin(ub(T1), T2up);
    arb_set_fmpq(t, q0, prec); arb_inv(t, t, prec); arb_gamma(t, t, prec);
    /* the bounds that the error budgets below assume to be finite and positive (fp_pos ends the run otherwise) */
    C.tau = fp_pos(Tsup) / fp_pos(lb(t)) * (1 + 1e-15);
    double A0 = C.tau / fp_pos(lb(m1)) * (1 + 1e-15);
    double cs0 = 0;
    if (rad) cs0 = sqrt(0.5);
    else { arb_t c; arb_init(c); lq_cstar(c, ctx, prec); cs0 = fp_pos(ub(c)); arb_clear(c); }
    if (verbose)
        printf("q0=%s q1=%s: c*(q0)=%.6f tau=%.6f (Delta=%.2e) m2=%.5f D=%.3f A0=%.4f\n",
               argv[1], argv[2], cs0, C.tau, C.tau - cs0, C.m2, C.D, A0);

    /* tables on u-cells [i DU, (i+1) DU] */
    NU = (int) ceil(TABMAX / DU) + 3;
    double * ph = malloc(sizeof(double) * NU), * ka = malloc(sizeof(double) * NU);
    acb_t z, f; acb_init(z); acb_init(f);
    arb_t m; arb_init(m);
    double m2lo = C.m2lo;
    for (int i = 0; i < NU; i++)
    {
        /* the cell [i DU, (i+1) DU], widened by a relative 1e-12 so that consecutive cells overlap */
        double a = i * DU * (1 - 1e-12), b = (i + 1) * DU * (1 + 1e-12);
        set_iv(acb_realref(z), a, b, prec); arb_zero(acb_imagref(z));
        double s;
        if (rad) { arb_cos(m, acb_realref(z), prec); arb_abs(m, m); s = fmin(1.0, ub(m)); }
        else if (!phi_eval(f, z, ctx, prec)) s = 1.0;
        else { acb_abs(m, f, prec); s = fmin(1.0, ub(m)); }
        if (a > 0 && !rad) s = fmin(s, C.D / a * (1 + 1e-15));
        ph[i] = s;
        /* kappa = log|phi|/u^2 <= log(s)/b^2 (log s <= 0); on [0, u1]: kappa <= -m2/2 (envelope lemma),
           used with the lower bound of m2 */
        double kk = (s > 0) ? log(s) * (1 - 1e-12) / (b * b) : -INFINITY;
        if (b <= C.u1) kk = fmin(kk, -m2lo / 2 * (1 - 1e-12));
        /* mean-value form where phi has no zero on the cell: kappa(u) = kappa(m) + (u - m) kappa'(xi),
           kappa' = (phi'/phi)/u^2 - 2 log|phi|/u^3, m the midpoint (log(s)/b^2 loses a relative 2 DU/u) */
        if (!rad && a > 0 && !arb_contains_zero(acb_realref(f)))
        {
            arb_t mv, lm, k1, uu, tt; acb_t zm, fm, f1;
            arb_init(mv); arb_init(lm); arb_init(k1); arb_init(uu); arb_init(tt); acb_init(zm); acb_init(fm); acb_init(f1);
            arb_set_d(mv, (i + 0.5) * DU);
            acb_set_arb(zm, mv);
            if (phi_eval(fm, zm, ctx, prec) && phi_eval_d(f1, z, 1, ctx, prec) && !arb_contains_zero(acb_realref(fm)))
            {
                arb_abs(lm, acb_realref(fm)); arb_log(lm, lm, prec); arb_sqr(tt, mv, prec); arb_div(lm, lm, tt, prec);  /* kappa(m) */
                arb_set(uu, acb_realref(z));
                arb_div(k1, acb_realref(f1), acb_realref(f), prec);
                arb_sqr(tt, uu, prec); arb_div(k1, k1, tt, prec);                      /* (phi'/phi)/u^2 */
                arb_abs(tt, acb_realref(f)); arb_log(tt, tt, prec);
                arb_mul_2exp_si(tt, tt, 1);
                arb_div(tt, tt, uu, prec); arb_div(tt, tt, uu, prec); arb_div(tt, tt, uu, prec);
                arb_sub(k1, k1, tt, prec);                                             /* kappa' on the cell */
                arb_sub(tt, uu, mv, prec);
                arb_addmul(lm, tt, k1, prec);
                double km = ub(lm);
                if (km < kk) kk = km;
            }
            arb_clear(mv); arb_clear(lm); arb_clear(k1); arb_clear(uu); arb_clear(tt); acb_clear(zm); acb_clear(fm); acb_clear(f1);
        }
        /* sharper on small cells: phi(u) <= 1 - y(u), y = m2 u^2/2 - m4 u^4/24 (cos z <= 1 - z^2/2 + z^4/24), and
           log(1 - y) <= -y - y^2/2 for 0 <= y < 1, so kappa(u) <= -c2 + c4 u^2 - u^2 (c2 - c4 u^2)^2/2 with
           c2 = m2/2, c4 = m4/24; on the cell [a, b] this is at most -c2 + c4 b^2 - a^2 (c2 - c4 b^2)^2/2
           (c2 with the lower bound of m2, c4 with the upper bound of m4) */
        if (!rad && b <= C.u1 && a > 0)
        {
            double c2 = m2lo / 2 * (1 - 1e-15), c4 = C.m4 / 24 * (1 + 1e-15);
            /* c2 and c4 carry a spare factor (the division by 2 is exact, the one by 24 is one rounding), which covers
               the roundings of the products below and of the differences: ypos <= c2 a^2 and yneg >= c4 b^4, so
               ypos >= yneg implies y >= 0 on the cell; d is a lower bound of c2 - c4 b^2. y < 1 holds since
               b <= u1 < sqrt(2/m2). The bound is -(d + a^2 d^2/2), a sum of positive terms (4 roundings) */
            double ypos = c2 * a * a * (1 - 1e-15), yneg = c4 * b * b * b * b * (1 + 1e-15);
            double d = c2 - c4 * b * b;
            if (ypos >= yneg && d > 0)
            {
                double g = -(d + a * a * d * d / 2) * (1 - 1e-13);
                kk = fmin(kk, g);
            }
        }
        ka[i] = kk;
    }
    rmq_build(&Rphi, ph, NU); rmq_build(&Rkap, ka, NU);

    /* cells */
    double da = 0.01;
    double mumax = 0;
    double a_start = SMALL ? 0 : a_lo, a_end = SMALL ? SAHI : A0;
    for (double a = a_start; a < a_end; a += da)
    {
        double ah = fmin(a + da, a_end);
        double bmax;
        if (SMALL) bmax = fmin(SBMAX, sqrt((1 - ah) * (1 + ah)) * (1 + 1e-12));
        else
        {
            bmax = sqrt((1 - a) * (1 + a)) * (1 + 1e-12);
            if (astar > 0) bmax = fmin(bmax, astar);
            if (SORTED) bmax = fmin(bmax, ah * (1 + 1e-12));
        }
        double db = 0.04;
        /* auto: the slope of the previous strip first, then the others in increasing order */
        static int kprev = 0;
        for (int att = 0; att <= NMUS; att++)
        {
            if (AUTO)
            {
                int k = att == 0 ? kprev : att - 1;
                if (att > 0 && k == kprev) continue;
                if (att == NMUS && kprev == NMUS - 1) break;
                MU = MUS[k]; STRIP_FAIL = 0;
                for (double b = 0; b < bmax; b += db)
                    check(a, ah, b, fmin(b + db, bmax), 0);
                if (!STRIP_FAIL) { kprev = k; break; }
            }
            else
            {
                for (double b = 0; b < bmax; b += db)
                    check(a, ah, b, fmin(b + db, bmax), 0);
                break;
            }
        }
        if (AUTO)
        {
            if (STRIP_FAIL)
            {
                printf("RESULT q0=%s q1=%s FAILED strip a=[%.6f,%.6f] for every slope\n", Q0S, Q1S, a, ah);
                return 2;
            }
            if (verbose) printf("  strip a=[%.4f,%.4f] mu=%g\n", a, ah, MU);
            mumax = fmax(mumax, MU);
        }
    }
    if (AUTO) MU = mumax;
    fp_check();
    if (SMALL) printf("RESULT q0=%s q1=%s small ahi=%.17g bmax=%.17g target=%s tau=%.6f n=%d mu%s=%g cells=%ld fail=%d worst=%.3e %s\n",
           argv[1], argv[2], SAHI, SBMAX, target_c2 ? "c2" : target_d ? argv[6] : "c*", C.tau, NDIM, AUTO ? "(auto,max)" : "", MU, ncell, fails, worst, fails ? "FAILED" : "OK");
    else if (NDIM) printf("RESULT q0=%s q1=%s astar=%g target=%s alo=%.17g tau=%.6f n=%d mu%s=%g cells=%ld fail=%d worst=%.3e %s\n",
           argv[1], argv[2], astar, target_c2 ? "c2" : target_d ? argv[6] : "c*", a_lo, C.tau, NDIM, AUTO ? "(auto,max)" : "", MU, ncell, fails, worst, fails ? "FAILED" : "OK");
    else printf("RESULT q0=%s q1=%s astar=%g target=%s alo=%.17g tau=%.6f cells=%ld fail=%d worst=%.3e %s\n",
           argv[1], argv[2], astar, target_c2 ? "c2" : target_d ? argv[6] : "c*", a_lo, C.tau, ncell, fails, worst, fails ? "FAILED" : "OK");
    return fails ? 2 : 0;
}
