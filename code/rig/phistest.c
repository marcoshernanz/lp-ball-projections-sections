/* phistest: values of the tables of phis.c at a few points, for comparison with an independent computation
   (validate_phis.py). usage: phistest plo phi U  (exponents as rationals) */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "phis.h"

int main(int argc, char ** argv)
{
    if (argc < 4) { fprintf(stderr, "usage: phistest plo phi U\n"); return 1; }
    fmpq_t plo, phi;
    fmpq_init(plo); fmpq_init(phi);
    fmpq_set_str(plo, argv[1], 10);
    fmpq_set_str(phi, argv[2], 10);
    double U = atof(argv[3]);                   /* the table range (any value; the tables are certified as built) */
    clock_t t0 = clock();
    phis_ctx_t ctx;
    phis_init(ctx, plo, phi, U, 1.0, 1.0, 2.5, 48, 64);
    double dt = (double) (clock() - t0) / CLOCKS_PER_SEC;
    fp_check();
    printf("# init %.2f s, %ld centres, %ld segments, %ld nodes; Kr = %ld %ld %ld %ld\n", dt, ctx->M, ctx->nseg,
           ctx->nnodes, ctx->Kr[0], ctx->Kr[1], ctx->Kr[2], ctx->Kr[3]);
    printf("# B =");
    for (int m = 0; m < PHIS_NE; m++) printf(" %.3e", mag_get_d(ctx->B[m]));
    printf("\n# C5 =");
    for (int k = 0; k < 4; k++) printf(" %.3e", mag_get_d(ctx->C5[k]));
    printf("\n");
    double vs[] = {0, 0.3125, 1.75, 5.25, 13.875, 26.625, 37.375, 61.25, 97.375};   /* dyadic: exact in decimal */
    arb_ptr out = _arb_vec_init(PHIS_NE);
    arb_t z;
    arb_init(z);
    for (int i = 0; i < 9; i++)
    {
        if (vs[i] > ctx->U) continue;
        for (int k = 0; k < 4; k++)
        {
            arb_set_d(z, vs[i]);
            if (!phis_eval_real(out, z, k, ctx, 128)) { printf("fail\n"); continue; }
            fp_check();
            printf("%.17g %d", vs[i], k);
            for (int m = 0; m < PHIS_NE; m++)
            {
                char * s = arb_get_str(out + m, 30, ARB_STR_MORE | ARB_STR_NO_RADIUS);
                printf(" %s %.1e", s, mag_get_d(arb_radref(out + m)));
                flint_free(s);
            }
            printf("\n");
        }
    }
    arb_clear(z);
    _arb_vec_clear(out, PHIS_NE);
    phis_clear(ctx);
    fmpq_clear(plo); fmpq_clear(phi);
    flint_cleanup();
    return 0;
}
