"""Rigorous tests on the sphere for the cover drivers sweep_caps.py, sweep_tet4.py and sweep_simp5.py.

The vertices of the covers are tuples of doubles (not exactly unit vectors); they stand for the directions they span.
Every test here is exact or uses ball arithmetic (python-flint, 128 bits) on the exact values of the doubles:
    angle_up(u, v)     an upper bound (exact rational) for the angle between the directions of u and v;
    in_zone(v, t)      the direction of v has second coordinate >= t (exact rational test);
    dec_up(x)          a decimal string (at most 24 characters) whose value is >= the rational x;
    read_zones(...)    the astar of the ext logs and the cap radii of the dball logs, as exact rationals;
    cap_radius(...)    the smallest cap radius over the alpha-boxes meeting an interval, if they cover it.
"""
import json
import re
from fractions import Fraction

from flint import arb, ctx, fmpq

import provenance

PREC = 128
ctx.prec = PREC     # set once: angle_up runs in threads, so it must not change the global precision


def _arb(x):
    x = Fraction(x)
    return arb(fmpq(x.numerator, x.denominator))


def _exact(x):
    """the exact value of an arb with radius 0"""
    m, e = x.mid().man_exp()
    return Fraction(int(m)) * Fraction(2) ** int(e)


def angle_up(u, v):
    """an exact rational >= the angle between the (nonzero) vectors u and v: atan2(|u x v|, <u, v>) in ball
    arithmetic, with |u x v|^2 = sum_{i<j} (u_i v_j - u_j v_i)^2"""
    if ctx.prec != PREC:
        raise RuntimeError(f"angle_up: the working precision is {ctx.prec}, not {PREC}")
    a, b = [_arb(x) for x in u], [_arb(x) for x in v]
    n = len(a)
    cr = sum(((a[i] * b[j] - a[j] * b[i]) ** 2 for i in range(n) for j in range(i + 1, n)), arb(0))
    dot = sum((a[i] * b[i] for i in range(n)), arb(0))
    t = arb.atan2(cr.nonnegative_part().sqrt(), dot)     # the ball of the norm, cut at 0
    if not t.is_finite():
        raise RuntimeError(f"angle_up: no enclosure for {u}, {v}")
    return _exact(t.upper())


def in_zone(v, t):
    """exact: v_2 >= 0 and v_2^2 >= t^2 |v|^2 (t >= 0), i.e. the direction of v has second coordinate >= t"""
    f = [Fraction(x) for x in v]
    return f[1] >= 0 and f[1] * f[1] >= t * t * sum(x * x for x in f)


def dec_up(x, digits=20):
    """a decimal string >= the rational x >= 0, with `digits` decimals"""
    x = Fraction(x)
    if x < 0:
        raise RuntimeError("dec_up: negative")
    n = -((-x.numerator * 10 ** digits) // x.denominator)       # ceil(x 10^digits)
    s = f"{n // 10 ** digits}.{n % 10 ** digits:0{digits}d}"
    if Fraction(s) < x:
        raise RuntimeError("dec_up")
    return s


HALF_PI_LOW = Fraction(15707963267948966, 10 ** 16)            # < pi/2


def read_zones(ext_log, dball_log):
    """({k: astar as exact rational}, [(alpha_lo, alpha_hi, s0)], '# input' lines) from an ext log (BOX lines of
    sweep_ext3/4/5.py; only certified boxes, ending in ' OK') and a dball log (one JSON line per alpha-box
    [k2/1024, (k2+2)/1024]; s0 = the certified radius k/100, taken as the smaller of the printed decimal and the
    double; 0 if there is no ball)"""
    text, inp1 = provenance.read_input(ext_log)
    astar = {}
    for line in provenance.data_lines(text):
        m = re.match(r"BOX (\d+) \S+ \S+ Nd=\S+ astar=(\S+) ", line)
        if m and m.group(2) != "none" and line.rstrip().endswith(" OK") and " EXIT=" not in line:
            if int(m.group(1)) in astar:
                raise RuntimeError(f"{ext_log}: box {m.group(1)} twice")
            astar[int(m.group(1))] = Fraction(m.group(2))
    text, inp2 = provenance.read_input(dball_log)
    balls = []
    for line in provenance.data_lines(text):
        o = json.loads(line)
        k2 = o["k2"]
        s0 = o["ball"]["s0"] if o["ball"] else 0.0
        balls.append((Fraction(k2, 1024), Fraction(k2 + 2, 1024), min(Fraction(repr(s0)), Fraction(s0))))
    return astar, sorted(balls), [inp1, inp2]


def cap_radius(balls, qlo, qhi):
    """the smallest s0 over the alpha-boxes meeting [1/qhi, 1/qlo], if these boxes cover it without a gap, else 0"""
    lo, hi = 1 / Fraction(qhi), 1 / Fraction(qlo)
    meet = sorted(b for b in balls if b[0] <= hi and b[1] >= lo)
    pos = lo
    for b in meet:
        if b[0] > pos:
            break
        pos = max(pos, b[1])
    return min(b[2] for b in meet) if meet and pos >= hi else Fraction(0)
