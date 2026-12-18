#include "fpsafe.h"
#include <gmp.h>
int main(void)
{
    /* constants: LN2HI has 32 bits, LN2LO = fl(ln2 - LN2HI), c_i = fl(1/i!) */
    mpfr_t a, b, c; mpfr_inits2(300, a, b, c, (mpfr_ptr) 0);
    mpfr_const_log2(a, MPFR_RNDN); mpfr_set_d(b, 0x1.62e42fee00000p-1, MPFR_RNDN); mpfr_sub(c, a, b, MPFR_RNDN);
    printf("LN2LO ok %d  ln2-LN2HI = %.3e\n", mpfr_get_d(c, MPFR_RNDN) == 0x1.a39ef35793c76p-33, mpfr_get_d(c, MPFR_RNDN));
    mpfr_set_d(b, 0x1.a39ef35793c76p-33, MPFR_RNDN); mpfr_sub(c, c, b, MPFR_RNDN); printf("|ln2-HI-LO| = %.3e\n", fabs(mpfr_get_d(c, MPFR_RNDN)));
    mpfr_ui_div(c, 1, a, MPFR_RNDN); printf("INVLN2 ok %d\n", mpfr_get_d(c, MPFR_RNDN) == 0x1.71547652b82fep+0);
    static const double cc[14] = { 1.0, 1.0, 0x1p-1, 0x1.5555555555555p-3, 0x1.5555555555555p-5, 0x1.1111111111111p-7,
        0x1.6c16c16c16c17p-10, 0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-16, 0x1.71de3a556c734p-19,
        0x1.27e4fb7789f5cp-22, 0x1.ae64567f544e4p-26, 0x1.1eed8eff8d898p-29, 0x1.6124613a86d09p-33 };
    int okc = 1; mpz_t f; mpz_init(f);
    for (int i = 0; i < 14; i++) { mpz_fac_ui(f, i); mpfr_set_z(a, f, MPFR_RNDN); mpfr_ui_div(a, 1, a, MPFR_RNDN); if (mpfr_get_d(a, MPFR_RNDN) != cc[i]) { okc = 0; printf("c[%d] differs: %a vs %a\n", i, mpfr_get_d(a, MPFR_RNDN), cc[i]); } }
    printf("coefficients ok %d; hi bits: %a\n", okc, 0x1.62e42fee00000p-1);
    /* exp_ub against 200-bit MPFR */
    unsigned long long s = 88172645463325252ULL; double lo = 1e9, hi = 0; long n = 20000000, bad = 0;
    mpfr_t X, Y; mpfr_init2(X, 53); mpfr_init2(Y, 200);
    for (long i = 0; i < n; i++)
    {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        double v = (double) (s >> 11) / 9007199254740992.0, x;
        switch (i % 4) { case 0: x = -600 * v; break; case 1: x = -v; break; case 2: x = -40 * v; break; default: x = -ldexp(v, -(int) (i % 60)); }
        double e = exp_ub(x);
        if (i < 2000000 || i % 10 == 0)
        {
            FP_MPFR_BEGIN;
            mpfr_set_d(X, x, MPFR_RNDN); mpfr_exp(Y, X, MPFR_RNDN); mpfr_d_div(Y, e, Y, MPFR_RNDN);
            double q = mpfr_get_d(Y, MPFR_RNDN) - 1;
            FP_MPFR_END(0);
            if (q < lo) lo = q; if (q > hi) hi = q; if (q < 0) bad++;
        }
    }
    printf("exp_ub/e^x - 1 in [%.3e, %.3e], below e^x: %ld\n", lo, hi, bad);
    printf("exp_ub(-600)=%.3e exp_ub(-601)=%.3e exp_ub(0)=%.17g cr_exp(1)=%.17g cr_pow(2,0.5)=%.17g\n", exp_ub(-600), exp_ub(-601), exp_ub(0), exp(1.0), pow(2.0, 0.5));
    printf("exp_up(-1e10)=%g exp_dn(-1e10)=%g pow_up(1e-30,20)=%g pow_dn(1e-30,20)=%g exp_up(-1e300)=%g pow_up(0.5,3)=%g exp_dn(-2)=%.17g\n",
           exp_up(-1e10), exp_dn(-1e10), pow_up(1e-30, 20), pow_dn(1e-30, 20), exp_up(-1e300), pow_up(0.5, 3), exp_dn(-2));
    int before = fetestexcept(FP_BAD);
    volatile double z = exp(-800.0);
    int after = fetestexcept(FP_BAD);
    printf("flags before the underflow test: %d (must be 0); cr_exp(-800)=%g raises %d (must be %d)\n", before, z, after, FE_UNDERFLOW);
    feclearexcept(FE_ALL_EXCEPT);
    return !(okc && bad == 0 && lo > 0 && hi < 2e-14 && before == 0 && after == FE_UNDERFLOW);
}
