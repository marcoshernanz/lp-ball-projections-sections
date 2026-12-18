"""Accuracy of the elementary functions of the C library on this machine (an earlier version of the rigorous programs
called them; they now use the correctly rounded functions of MPFR, see Section 19): the largest error, in units in the last place, of exp, expm1, log, pow, sin, cos,
atan and lgamma at random arguments, against 200-bit references from mpmath. A test, not a proof.
usage: validate_libm.py [N]   (N random arguments per function, default 100000)"""
import ctypes
import ctypes.util
import math
import platform
import random
import sys

import mpmath as mp
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig"))
import provenance  # noqa: E402

mp.mp.prec = 200
LIBM = ctypes.CDLL(ctypes.util.find_library("m"))


def cfun(name, nargs):
    f = getattr(LIBM, name)
    f.restype = ctypes.c_double
    f.argtypes = [ctypes.c_double] * nargs
    return f


def ulp_err(x, ref):
    return float(abs(mp.mpf(x) - ref) / math.ulp(float(ref)))


def main():
    print(provenance.header(drivers=[os.path.abspath(__file__)]), flush=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    rnd = random.Random(20261207)
    unif = rnd.uniform
    # (name, arity, argument generator, reference)
    tests = [
        ("exp", 1, lambda: (unif(-60, 8),), lambda a: mp.exp(a)),
        ("expm1", 1, lambda: (unif(-40, 5) if rnd.random() < 0.5 else unif(-1, 1),), lambda a: mp.expm1(a)),
        ("log", 1, lambda: (math.exp(unif(-40, 10)),), lambda a: mp.log(a)),
        ("pow", 2, lambda: (math.exp(unif(-14, 5)), unif(-30, 30)), lambda a, b: mp.power(a, b)),
        ("sin", 1, lambda: (unif(0, 200),), lambda a: mp.sin(a)),
        ("cos", 1, lambda: (unif(0, 200),), lambda a: mp.cos(a)),
        ("atan", 1, lambda: (math.exp(unif(-10, 5)),), lambda a: mp.atan(a)),
        ("lgamma", 1, lambda: (unif(0.05, 60),), lambda a: mp.loggamma(a)),
    ]
    print(f"== validate_libm.py {n}  ({platform.platform()}, {ctypes.util.find_library('m')})")
    worst_all = 0
    for name, k, gen, ref in tests:
        f = cfun(name, k)
        worst, at = 0.0, None
        for _ in range(n):
            args = gen()
            r = ref(*[mp.mpf(a) for a in args])
            if r == 0:
                continue
            e = ulp_err(f(*args), r)
            if e > worst:
                worst, at = e, args
        worst_all = max(worst_all, worst)
        print(f"{name:7s} max error {worst:.4f} ulp at {', '.join(repr(a) for a in at)}")
    print(f"largest error {worst_all:.4f} ulp")


if __name__ == "__main__":
    main()
