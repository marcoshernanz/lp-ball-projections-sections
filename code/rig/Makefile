CC = clang
# fpsafe.h is included first in every translation unit: correctly rounded elementary functions (MPFR) in place of
# those of the C library, and a check of the floating-point exception flags at exit. -ffp-model=strict: every
# floating-point operation is evaluated as written (no fused multiply-add, no evaluation at compile time).
CFLAGS = -O2 -Wall -ffp-model=strict -include fpsafe.h -I/opt/homebrew/include
LDFLAGS = -L/opt/homebrew/lib -lflint -lgmp -lmpfr -lm
OBJ = phi.o integ.o
DEPS = fpsafe.h Makefile
PROGS = ext ext3 ext4 n3p n4p n5p rI rII rIw rdiag rD rS rT route5 s4 bg cross

all: $(PROGS)

tests: phitest ftest phistest fptest

%.o: %.c phi.h integ.h $(DEPS)
	$(CC) $(CFLAGS) -c $< -o $@

phitest: phitest.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

clean:
	rm -f *.o phitest ftest phistest fptest $(PROGS)

fptest: fptest.c $(DEPS)
	$(CC) $(CFLAGS) fptest.c -o fptest $(LDFLAGS)

ftest: ftest.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

ext: ext.c $(DEPS)
	$(CC) $(CFLAGS) ext.c -o ext $(LDFLAGS)

rI: rI.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

rII: rII.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

rIw: rIw.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

rdiag: rdiag.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

n3p: n3p.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

ext3: ext3.c $(DEPS)
	$(CC) $(CFLAGS) ext3.c -o ext3 $(LDFLAGS)

ext4: ext4.c $(DEPS)
	$(CC) $(CFLAGS) ext4.c -o ext4 $(LDFLAGS)

n4p: n3p.c phi.h $(OBJ) $(DEPS)
	$(CC) $(CFLAGS) -DDIM=4 n3p.c $(OBJ) -o n4p $(LDFLAGS)

n5p: n3p.c phi.h $(OBJ) $(DEPS)
	$(CC) $(CFLAGS) -DDIM=5 n3p.c $(OBJ) -o n5p $(LDFLAGS)

rS: rS.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

route5: route5.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

rT: rT.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

rD: rD.o $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

phistest: phistest.c phis.c phis.h $(DEPS)
	$(CC) $(CFLAGS) phistest.c phis.c -o phistest $(LDFLAGS)

s4: s4.c phis.c phis.h $(DEPS)
	$(CC) $(CFLAGS) s4.c phis.c -o s4 $(LDFLAGS)

bg: bg.c phis.c phis.h $(DEPS)
	$(CC) $(CFLAGS) bg.c phis.c -o bg $(LDFLAGS)

cross: cross.c bg.c phis.c phis.h $(DEPS)
	$(CC) $(CFLAGS) cross.c phis.c -o cross $(LDFLAGS)
