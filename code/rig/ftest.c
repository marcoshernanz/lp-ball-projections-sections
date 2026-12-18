#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "integ.h"
int main(int argc, char ** argv)
{
    fmpq_t q; fmpq_init(q);
    fmpq_set_si(q, atol(argv[1]), atol(argv[2]));
    double U = argc > 3 ? atof(argv[3]) : 60.0;
    phi_ctx_t ctx;
    clock_t t0 = clock();
    if (argc > 5)
    {
        fmpq_t q2; fmpq_init(q2);
        fmpq_set_si(q2, atol(argv[4]), atol(argv[5]));
        phi_ctx_init_ball(ctx, q, q2, U, 0.5, 0.4, 24, 128);
    }
    else
        phi_ctx_init(ctx, q, U, 0.5, 0.4, 24, 128);
    printf("table %.2fs\n", (double)(clock()-t0)/CLOCKS_PER_SEC);
    arb_t s, F, c2, g, a, b;
    arb_init(s); arb_init(F); arb_init(c2); arb_init(g); arb_init(a); arb_init(b);
    lq_c2(c2, ctx, 128); lq_g(g, ctx, 128);
    printf("c2 = "); arb_printd(c2, 16); printf("  g = "); arb_printd(g, 16); printf("\n");
    double ss[] = {1.0, 2.0, 2.25, 3.0, 10.0, 100.0};
    for (int i = 0; i < 6; i++)
    {
        t0 = clock();
        arb_set_d(s, ss[i]);
        lq_F(F, ctx, s, 128);
        printf("F(%g) = ", ss[i]); arb_printd(F, 16);
        printf("   [%.2fs]\n", (double)(clock()-t0)/CLOCKS_PER_SEC);
    }
    t0 = clock();
    arb_set_d(a, 0.75); arb_set_d(b, 0.5);
    lq_H(F, ctx, a, b, 128);
    printf("H(0.75,0.5) = "); arb_printd(F, 16); printf("   [%.2fs]\n", (double)(clock()-t0)/CLOCKS_PER_SEC);
    arb_set_d(a, 0.7071067811865476); arb_set_d(b, 0.7071067811865476);
    lq_H(F, ctx, a, b, 128);
    printf("H(1/sqrt2,1/sqrt2) = "); arb_printd(F, 16); printf("\n");
    arb_set_d(s, 0.3);
    t0 = clock();
    lq_kU(F, ctx, a, b, s, 128);
    printf("kU(0.3) = "); arb_printd(F, 16); printf("   [%.2fs]\n", (double)(clock()-t0)/CLOCKS_PER_SEC);
    lq_E2(F, ctx, a, b, 128);
    printf("E2 = "); arb_printd(F, 16); printf("\n");
    return 0;
}
