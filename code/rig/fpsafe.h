/* Double precision with proved error bounds (Section 19 of the paper). The Makefile includes this header first in
 * every translation unit of every program (-include fpsafe.h) and compiles with -ffp-model=strict, so that the
 * compiler evaluates every floating-point operation as written (no contraction to fused multiply-adds, no evaluation
 * at compile time) and keeps its effect on the exception flags.
 *
 * 1. Elementary functions. The functions of the C library are not required to be correctly rounded, so the
 *    programs do not call them. After this header exp, expm1, log, pow, sin, cos, tan, atan, asin, cosh and lgamma are
 *    evaluated by MPFR at precision 53 with rounding to nearest. MPFR guarantees correct rounding, so for finite
 *    arguments the result is the double nearest to the exact value, with relative error at most 2^-53, provided
 *    the exact value rounds into the range of normal doubles (or is exactly zero). Otherwise the underflow, overflow or
 *    invalid flag is raised (see 3). The other inexact double functions of math.h listed in the poison pragma below
 *    cannot be used by name (a compilation error); the programs call no other function of the C library's
 *    mathematics (the binaries reference only ldexp and nextafter, which are exact; `nm -u` shows this). (sqrt is
 *    correctly rounded by IEEE 754; fabs, floor, ceil, fmin, fmax, ldexp, nearbyint and lround are exact.)
 *
 *    A quantity that may be extremely small is evaluated with exp_up, pow_up (for upper bounds: the correctly
 *    rounded value, which is at least (1 - 2^-53) times the exact one, or FP_TINY = 1e-250 if the exact value is
 *    below FP_TINY) or exp_dn, pow_dn (for lower bounds: the correctly rounded value, at most (1 + 2^-53) times the
 *    exact one, or 0 if the exact value is below FP_TINY), which never underflow. The callers count them as one
 *    rounding.
 *
 * 2. exp_ub(x), x <= 0: an upper bound for e^x with e^x <= exp_ub(x) <= e^x (1 + 2e-14) for x >= -600, and
 *    exp_ub(x) = 1e-260 > e^x for x < -600. It uses +, -, * and ldexp only, and replaces exp in the inner loop of
 *    rII, which evaluates it about 10^12 times. The error analysis is next to the code and in the paper (lem:expub).
 *
 * 3. Exceptions. IEEE 754 arithmetic is correctly rounded: fl(a o b) = (a o b)(1 + d), |d| <= 2^-53, for
 *    o in {+, -, *, /} and for sqrt, unless the operation underflows, overflows or is invalid. A constructor clears
 *    the exception flags when the program starts, and at exit the program checks that none of FE_UNDERFLOW,
 *    FE_OVERFLOW, FE_INVALID and FE_DIVBYZERO was raised; otherwise it prints FPFLAG_FAILURE on stdout and exits with
 *    status 86, which the drivers treat as a failed run; fp_check() does the same test before a program prints its
 *    verdict. So in a run that is accepted, every double operation had relative error at most 2^-53, which is what
 *    the safety factors in the programs are budgeted for. The programs are single-threaded (the flags are per
 *    thread). FLINT and MPFR compute with integers and their results do not depend on the flags; where FLINT raises
 *    one on the way, this can only make a run fail.
 *
 *    The same checks verify the floating-point environment: rounding to nearest, and on arm64 and x86-64 no
 *    flush-to-zero and no other non-IEEE mode (with flush-to-zero a subnormal operand would be replaced by zero
 *    without raising any of the four flags). Nothing that the programs call changes the environment.
 *
 * 4. Conversions from ball arithmetic raise no flags: the upper or lower bound of a ball, converted to a double with
 *    directed rounding, may be infinite or NaN, and a lower bound of a positive quantity may fail to be positive.
 *    A NaN would be dangerous, because fmin and fmax drop a NaN argument without raising a flag. So after this header
 *    arf_get_d, through which every conversion from a ball to a double goes, ends the run like an exception if its
 *    result is NaN. An infinite result is a valid bound in the direction of the rounding, and IEEE arithmetic with
 *    it stays valid or raises the invalid flag (inf - inf, 0 * inf). fp_pos(x) returns x if it is finite and positive
 *    and ends the run like an exception otherwise; the programs apply it where an error budget assumes that a
 *    converted bound is finite and positive, in particular to lower bounds that are used as divisors.
 */
#ifndef FPSAFE_H
#define FPSAFE_H
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <mpfr.h>
#include <flint/arf.h>

#define FP_BAD (FE_UNDERFLOW | FE_OVERFLOW | FE_INVALID | FE_DIVBYZERO)

__attribute__((weak)) int fp_registered = 0;

/* 1 if the floating-point environment is the IEEE default one: rounding to nearest; on arm64 the bits FZ, DN, AH
   and RMode of FPCR are zero (no flush-to-zero, no default NaN, no alternate handling); on x86-64 the bits FTZ, DAZ
   and RC of MXCSR are zero */
static inline int fp_env_ok(void)
{
    if (fegetround() != FE_TONEAREST) return 0;
#if defined(__aarch64__)
    return (__builtin_arm_rsr64("FPCR") & ((1ULL << 24) | (1ULL << 25) | (1ULL << 26) | (3ULL << 22))) == 0;
#elif defined(__x86_64__)
    return (__builtin_ia32_stmxcsr() & ((1u << 15) | (1u << 6) | (3u << 13))) == 0;
#else
    return 1;
#endif
}

static void fp_check_exit(void)
{
    int f = fetestexcept(FP_BAD);
    if (!fp_env_ok())
    {
        fflush(stdout);
        printf("\nFPFLAG_FAILURE floating-point environment is not the IEEE default\n");
        fflush(stdout);
        _exit(86);
    }
    if (f)
    {
        fflush(stdout);
        printf("\nFPFLAG_FAILURE underflow=%d overflow=%d invalid=%d divbyzero=%d\n", !!(f & FE_UNDERFLOW),
               !!(f & FE_OVERFLOW), !!(f & FE_INVALID), !!(f & FE_DIVBYZERO));
        fflush(stdout);
        _exit(86);
    }
}

/* before a verdict is printed */
static inline void fp_check(void) { fp_check_exit(); }

__attribute__((constructor)) static void fp_start(void)
{
    if (!fp_registered) { fp_registered = 1; feclearexcept(FE_ALL_EXCEPT); atexit(fp_check_exit); fp_check_exit(); }
}

/* every conversion of an arf to a double: the run ends as after an exception if the result is NaN (see 4 above) */
static inline double fp_arf_get_d(const arf_t x, arf_rnd_t rnd)
{
    double d = arf_get_d(x, rnd);
    if (d != d)
    {
        fflush(stdout);
        printf("\nFPFLAG_FAILURE a bound converted from ball arithmetic is NaN\n");
        fflush(stdout);
        _exit(86);
    }
    return d;
}
#define arf_get_d(x, rnd) fp_arf_get_d(x, rnd)

/* x if it is finite and positive; otherwise the run ends as after an exception (see 4 above) */
static inline double fp_pos(double x)
{
    if (!(x > 0 && x <= DBL_MAX))
    {
        fflush(stdout);
        printf("\nFPFLAG_FAILURE a bound that must be finite and positive is %g\n", x);
        fflush(stdout);
        _exit(86);
    }
    return x;
}

/* MPFR computes with integers and its results do not depend on the floating-point environment, but some of its
   functions raise exception flags on the way. So the flags are saved before the calls to MPFR and restored after
   them (FP_MPFR_BEGIN, FP_MPFR_END), and then the flags that describe the result are raised. */
#define FP_MPFR_BEGIN fexcept_t fp_saved; fegetexceptflag(&fp_saved, FE_ALL_EXCEPT); mpfr_clear_flags()
#define FP_MPFR_END(raise) do { fesetexceptflag(&fp_saved, FE_ALL_EXCEPT); if (raise) feraiseexcept(raise); } while (0)

/* y holds the exact value rounded to 53 bits (to nearest) with unbounded exponent; convert it (the conversion is
   exact for a value in the range of normal doubles); *raise receives the flags of a value outside that range */
static inline double fp_from_mpfr(mpfr_t y, int * raise)
{
    *raise = 0;
    if (mpfr_underflow_p()) { *raise = FE_UNDERFLOW; return 0.0; }       /* outside the exponent range of MPFR */
    if (mpfr_overflow_p()) { *raise = FE_OVERFLOW; return mpfr_sgn(y) > 0 ? INFINITY : -INFINITY; }
    if (mpfr_nan_p(y)) { *raise = FE_INVALID; return NAN; }
    if (mpfr_inf_p(y)) { *raise = FE_OVERFLOW; return mpfr_sgn(y) > 0 ? INFINITY : -INFINITY; }
    if (mpfr_zero_p(y)) return 0.0;      /* an exact zero (MPFR rounds to zero only with its underflow flag) */
    mpfr_exp_t e = mpfr_get_exp(y);      /* |y| in [2^(e-1), 2^e) */
    if (e < -1021) *raise = FE_UNDERFLOW;
    if (e > 1024) *raise = FE_OVERFLOW;
    return mpfr_get_d(y, MPFR_RNDN);
}

#define FP_CR1(name, mpname) \
    static inline double cr_##name(double x) \
    { \
        int raise; \
        FP_MPFR_BEGIN; \
        mpfr_t t; mpfr_init2(t, 53); mpfr_set_d(t, x, MPFR_RNDN); mpname(t, t, MPFR_RNDN); \
        double r = fp_from_mpfr(t, &raise); mpfr_clear(t); \
        FP_MPFR_END(raise); \
        return r; \
    }
FP_CR1(exp, mpfr_exp)
FP_CR1(expm1, mpfr_expm1)
FP_CR1(log, mpfr_log)
FP_CR1(sin, mpfr_sin)
FP_CR1(cos, mpfr_cos)
FP_CR1(tan, mpfr_tan)
FP_CR1(atan, mpfr_atan)
FP_CR1(asin, mpfr_asin)
FP_CR1(cosh, mpfr_cosh)

static inline double cr_pow(double x, double y)
{
    int raise;
    FP_MPFR_BEGIN;
    mpfr_t t, u; mpfr_init2(t, 53); mpfr_init2(u, 53);
    mpfr_set_d(t, x, MPFR_RNDN); mpfr_set_d(u, y, MPFR_RNDN); mpfr_pow(t, t, u, MPFR_RNDN);
    double r = fp_from_mpfr(t, &raise); mpfr_clear(t); mpfr_clear(u);
    FP_MPFR_END(raise);
    return r;
}

static inline double cr_lgamma(double x)      /* log|Gamma(x)| */
{
    int raise, sg;
    FP_MPFR_BEGIN;
    mpfr_t t; mpfr_init2(t, 53); mpfr_set_d(t, x, MPFR_RNDN); mpfr_lgamma(t, &sg, t, MPFR_RNDN);
    double r = fp_from_mpfr(t, &raise); mpfr_clear(t);
    FP_MPFR_END(raise);
    return r;
}

/* Bounds for quantities that may be extremely small. dir > 0: the correctly rounded value of e^x (y = NULL) or x^y if
   it is at least FP_TINY, else FP_TINY, so the result r satisfies r >= (1 - 2^-53) * exact. dir < 0: the correctly
   rounded value if it is at least FP_TINY, else 0, so r <= (1 + 2^-53) * exact. No underflow in either case. */
#define FP_TINY 1e-250
static inline double fp_small(double x, const double * y, int dir)
{
    int raise = 0;
    double r;
    FP_MPFR_BEGIN;
    mpfr_t t, u; mpfr_init2(t, 53); mpfr_init2(u, 53);
    mpfr_set_d(t, x, MPFR_RNDN);
    if (y && !(x >= 0)) mpfr_set_nan(t);   /* a negative base is outside the contract: invalid */
    else if (y) { mpfr_set_d(u, *y, MPFR_RNDN); mpfr_pow(t, t, u, MPFR_RNDN); }
    else mpfr_exp(t, t, MPFR_RNDN);
    if (!mpfr_nan_p(t) && (mpfr_underflow_p() || mpfr_cmp_d(t, FP_TINY) < 0)) r = dir > 0 ? FP_TINY : 0.0;
    else r = fp_from_mpfr(t, &raise);
    mpfr_clear(t); mpfr_clear(u);
    FP_MPFR_END(raise);
    return r;
}
static inline double exp_up(double x) { return fp_small(x, NULL, 1); }
static inline double exp_dn(double x) { return fp_small(x, NULL, -1); }
static inline double pow_up(double x, double y) { return fp_small(x, &y, 1); }   /* x >= 0 */
static inline double pow_dn(double x, double y) { return fp_small(x, &y, -1); }  /* x >= 0 */

/* exp_ub(x) >= e^x for x <= 0, and exp_ub(x) <= e^x (1 + 2e-14) for -600 <= x <= 0.
 *
 * Proof. Let u = 2^-53. For x < -600, e^x < 3e-261 < 1e-260. Let -600 <= x <= 0, and let k be the integer chosen
 * below; |k| <= 867, and k may be any integer for which the reduced argument r is small, so the rounding of
 * x * INVLN2 does not matter: |x/ln2 - k| <= 1/2 + 1e-12, hence |x - k ln2| <= 0.3466.
 * LN2HI has 32 significant bits, so k * LN2HI is exact, and r1 = fl(x - k LN2HI) = (x - k LN2HI)(1 + d1), |d1| <= u.
 * LN2LO = fl(ln2 - LN2HI) with |ln2 - LN2HI - LN2LO| <= 2e-26, and r = fl(r1 - fl(k LN2LO)); since |k LN2LO| <= 2e-7
 * and |r1|, |r| <= 0.35, |r - (x - k ln2)| <= 0.35 u + 2e-7 u + 0.35 u + 867 * 2e-26 <= 8e-17. Hence e^(x - k ln2) = e^r (1 + d2), |d2| <= 9e-17.
 * Horner's rule for p(r) = sum_{i <= 13} c_i r^i, c_i = fl(1/i!), returns P with |P - p(r)| <= g sum |c_i| |r|^i,
 * g = 26u/(1 - 26u) (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., (5.3)); the c_i have relative
 * error at most u, and the series is truncated with |sum_{i >= 14} r^i/i!| <= |r|^14/14! * e^|r| <= 6e-18. As
 * sum |r|^i/i! <= e^0.35 <= 1.42 and e^r >= e^-0.35 >= 0.70, |P - e^r| <= (27u * 1.42 * (1 + u) + 6e-18) <= 4.3e-15,
 * that is P = e^r (1 + d3), |d3| <= 6.2e-15. ldexp(P, k) is exact, because P 2^k >= 0.69 e^-600 > 2^-1022. So
 * ldexp(P, k) = e^x (1 + d), |d| <= 6.4e-15, and multiplying by the double 1 + 1e-14 (which is at least 1 + 9.9e-15),
 * with one more rounding, gives a number between e^x (1 + 3e-15) and e^x (1 + 2e-14). */
static inline double exp_ub(double x)
{
    static const double INVLN2 = 0x1.71547652b82fep+0, LN2HI = 0x1.62e42fee00000p-1, LN2LO = 0x1.a39ef35793c76p-33;
    static const double c[14] = { 1.0, 1.0, 0x1p-1, 0x1.5555555555555p-3, 0x1.5555555555555p-5, 0x1.1111111111111p-7,
        0x1.6c16c16c16c17p-10, 0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-16, 0x1.71de3a556c734p-19,
        0x1.27e4fb7789f5cp-22, 0x1.ae64567f544e4p-26, 0x1.1eed8eff8d898p-29, 0x1.6124613a86d09p-33 };
    if (!(x <= 0)) { feraiseexcept(FE_INVALID); return NAN; }
    if (x < -600) return 1e-260;
    double k = nearbyint(x * INVLN2);
    double r = (x - k * LN2HI) - k * LN2LO;
    if (!(fabs(r) <= 0.3466)) { feraiseexcept(FE_INVALID); return NAN; }
    double P = c[13];
    for (int i = 12; i >= 0; i--) P = P * r + c[i];
    return ldexp(P, (int) k) * (1 + 1e-14);
}

#define exp(x) cr_exp(x)
#define expm1(x) cr_expm1(x)
#define log(x) cr_log(x)
#define sin(x) cr_sin(x)
#define cos(x) cr_cos(x)
#define tan(x) cr_tan(x)
#define atan(x) cr_atan(x)
#define asin(x) cr_asin(x)
#define cosh(x) cr_cosh(x)
#define pow(x, y) cr_pow(x, y)
#define lgamma(x) cr_lgamma(x)
#pragma GCC poison acos atan2 sinh tanh asinh acosh atanh log1p log2 log10 exp2 cbrt hypot tgamma erf erfc
#pragma GCC poison expf logf powf sinf cosf tanf expl logl powl sinl cosl tanl
#endif
