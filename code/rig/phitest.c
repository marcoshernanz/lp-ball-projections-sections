/* Validation: phi at a few points, series vs contour Taylor data, table evaluation. */
#include <stdio.h>
#include <stdlib.h>
#include <flint/fmpq.h>
#include "phi.h"

int main(int argc, char ** argv)
{
    if (argc < 3) { fprintf(stderr, "usage: phitest num den [U H R K]\n"); return 1; }
    fmpq_t q; fmpq_init(q);
    fmpq_set_si(q, atol(argv[1]), atol(argv[2]));
    double U = argc > 3 ? atof(argv[3]) : 20.0;
    double H = argc > 4 ? atof(argv[4]) : 0.5;
    double R = argc > 5 ? atof(argv[5]) : 0.4;
    slong K = argc > 6 ? atol(argv[6]) : 24;
    phi_ctx_t ctx;
    phi_ctx_init(ctx, q, U, H, R, K, 128);
    printf("series_max = %g  M = %ld  rem = %g\n", ctx->series_max, ctx->M, mag_get_d(ctx->rem));
    printf("m2 = "); arb_printd(ctx->m2, 20); printf("\nD = "); arb_printd(ctx->D, 10); printf("\n");
    double ts[] = {0.0, 0.3, 1.0, 2.5, 4.0, 7.3, 10.0, 15.2, 19.9};
    acb_t z, r; acb_init(z); acb_init(r);
    for (int i = 0; i < 9; i++)
    {
        if (ts[i] > ctx->U) break;
        acb_set_d(z, ts[i]);
        phi_eval(r, z, ctx, 128);
        printf("phi(%g) = ", ts[i]); acb_printd(r, 20); printf("\n");
    }
    /* compare the two Taylor algorithms at a centre */
    arb_t c; arb_init(c);
    arb_ptr a = _arb_vec_init(K), b = _arb_vec_init(K);
    double cs[] = {2.0, 5.0, 8.0};
    for (int i = 0; i < 3; i++)
    {
        arb_set_d(c, cs[i]);
        phi_taylor_series(a, ctx, c, K, 128);
        phi_taylor_contour(b, ctx, c, K, 128);
        fp_check();                                     /* before the overlap verdicts */
        printf("c=%g:\n", cs[i]);
        for (slong j = 0; j < 4; j++)
        {
            printf("  j=%ld series ", j); arb_printd(a + j, 18);
            printf("  contour "); arb_printd(b + j, 18); printf("  overlap=%d\n", arb_overlaps(a + j, b + j));
        }
    }
    phi_ctx_clear(ctx);
    return 0;
}
