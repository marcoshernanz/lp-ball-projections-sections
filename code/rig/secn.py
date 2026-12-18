"""Sections of B_p^n for every n >= 5: the certificate for one interval of exponents P = [p_lo, p_hi].

Everything is computed by rig/bg (Ball's function engine, bg.c, on the Taylor-model tables of phis.c); this module
runs it and checks the conditions that tie the pieces together, in exact rational arithmetic on the printed bounds.
With x_j = a_j^2 sorted decreasingly and Phi(x) the section volume normalized by Ball's section (Phi(e12) = 1), the
claim on P is Phi(x) <= max(1, V(d_n)) for every n >= 5 and x, in the classes n = 5, 6, 7, 8, 9 and n >= 10:

  flat region  x_1 <= x_F(n)    bg flat: concavity of G on [s_q, oo) (cells, then the large-s lemma), the tangent
                                cells (G <= l_N on [s_F(N), s_q]), so Phi <= G(n) - sum gamma(x_j) - 2 int (P_x)_-;
                                even n: done (V(d_n) = G(n)); odd n <= 9: the one-dimensional criterion near d_n
                                (odd_check), or G(n) < 1; odd n >= 11: U1 and U2 below;
  middle       x_F <= x_1 <= x_B  bg mid: box cover with the s-free bound, target max(1, V(d_n)) from below,
                                outside the zone of the local lemma at e12;
  zone at e12  rho <= rho_e, x_2/x_1 >= q_e   bg e12 (when it passes on P; otherwise no zone, and mid covers e12);
  Barthe       x_1 >= x_B       Barthe's bound, x_B computed by mid for the same target.

Odd n >= 11 (flat region, x_1 <= 1/s_F(10)). With A = inf_{t >= 10} t^3 (-G''(t)) (A10), eps = 0.1, c = 1/n and
W = [c(1 - eps), c(1 + eps)]: gamma(x) >= (A/2)(x - c)^2 for x <= 1/10 (Taylor, t^{-3} weights), gamma(x) >= x A J with
J = int_10^11 (t - 10) t^-3 dt = 1/2420 for x > 1/10 (l_n - l_10 = int_10^n (-G'')(t - s) dt and G <= l_10 on
[s_F(10), 10]), gamma(0) = G'(n) >= A/(2 n^2); D_n <= 2 sqrt(n) theta^{n-2} Dneg2.
  U1  some x_j outside W: Phi <= G(n) - gamma(x_j) <= V(d_n) if D_n <= min(A eps^2/(2 n^2), A/24200);
  U2  all x_j in W: Phi <= V(d_n) - (A/2 - L_n)|w|^2 with the pointwise second-order Taylor bound of (P_x)_- around
      d_n (the first order cancels), L_n = ninv sqrt(n) n^2 (n-1) theta_W^{n-11} I_W / (4 (1 - eps)^2).
Both are checked at n = 11 and propagate to all odd n >= 11 by the ratio tests (13/11)^{5/2} theta^2 < 1 and
(13/11)^{5/2} (12/10) theta_W^2 < 1 (the ratios decrease in n).
"""
import functools
import json
import os
import re
import subprocess
from fractions import Fraction as Fr

import provenance

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILY = ("secn_sweep.py",)      # the drivers of the computation
PROGRAMS = ("bg",)
RHO_E, Q_E, V0 = "0.01", "0.9", "2.0"      # the zone of the local lemma at e12, and v_0 there


def require(cond, msg=""):
    """a check the certificates rely on (unlike assert, it is not removed by python -O)"""
    if not cond:
        raise RuntimeError(f"check failed: {msg}")


@functools.lru_cache(maxsize=None)
def code_hash():
    """the code hash of the files of the computation (first 16 hex digits), stored in every
    record: the code hash of provenance.py over the drivers FAMILY, the local modules they import, the C sources of
    PROGRAMS, fpsafe.h and the Makefile"""
    return provenance.code_hash(drivers=FAMILY, programs=PROGRAMS)[:16]


def header():
    """the provenance line of a log of this computation"""
    return provenance.header(drivers=FAMILY, programs=PROGRAMS)


def build():
    subprocess.run(["make", "-s", "bg"], cwd=HERE, check=True)


# The doubles exchanged with bg are written in hexadecimal, both ways: hx() passes float.hex() strings, which bg reads
# exactly with strtod, and bg prints the doubles it returns with %a, which from_hex() reads exactly (see hex_arg in
# bg.c). Decimal strings in this file (repr of a double, "0.01") are read by Python's float(), which rounds correctly.
HEXD = re.compile(r"-?0x[0-9a-f]+(\.[0-9a-f]*)?p[+-][0-9]+")


def hx(s):
    """the double float(s) in hexadecimal, for bg"""
    return float(s).hex()


def from_hex(o):
    """o with every hexadecimal string (a double printed by bg with %a) replaced by that double"""
    if isinstance(o, dict):
        return {k: from_hex(v) for k, v in o.items()}
    if isinstance(o, list):
        return [from_hex(v) for v in o]
    if isinstance(o, str) and HEXD.fullmatch(o):
        return float.fromhex(o)
    return o


def run(*args):
    """run bg with the given arguments; returns the JSON record (status: the exit code; error: the end of stderr)"""
    out = subprocess.run([os.path.join(HERE, "bg")] + [str(a) for a in args], capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
    if provenance.failed(out) or not lines:     # nonzero exit status (86: floating-point exception) or FPFLAG
        return {"status": out.returncode or 1, "error": (out.stderr[-300:] + provenance.status(out)).strip(), "ok": 0}
    rec = from_hex(json.loads(lines[-1]))
    rec["status"] = out.returncode
    return rec


# Printed bounds: hexadecimal ("%a") values are exact doubles; "%.6e" and "%.10g" values are rounded to nearest, so an upper
# bound is inflated and a lower bound deflated by a relative 1e-6 (resp. 1e-9).
def up6(x):
    x = Fr(x)
    return x * Fr(1000001, 1000000) if x > 0 else x * Fr(999999, 1000000)


def lo6(x):
    x = Fr(x)
    return x * Fr(999999, 1000000) if x > 0 else x * Fr(1000001, 1000000)


def lo10(x):
    x = Fr(x)
    return x * Fr(999999999, 1000000000) if x > 0 else x * Fr(1000000001, 1000000000)


def dyadic_floor(x, bits=24):
    """the largest multiple of 2^-bits that is <= x (a rational), as a float (exact) and its decimal string"""
    k = (x.numerator * 2 ** bits) // x.denominator
    f = k / 2 ** bits
    require(Fr(f) <= x)
    return f, repr(f)


SQRT11_UP = Fr(33167, 10000)        # > sqrt(11) = 3.31662...


def odd_uniform(F):
    """U1 and U2 for odd n >= 11 (see the module docstring); returns a dict with the margins"""
    A = lo6(F["A10"])
    th, d2 = up6(F["theta"]), up6(F["Dneg2"])
    ou = F["odd_uniform"]
    eps = Fr(ou["eps"]).limit_denominator(1000)
    require(eps == Fr(1, 10))
    thW, IW, ninv = up6(ou["thetaW"]), up6(ou["IW"]), Fr(ou["ninv_hi"]) * Fr(1000000001, 1000000000)
    n = 11
    Dn = 2 * SQRT11_UP * th ** (n - 2) * d2
    u1 = min(A * eps ** 2 / (2 * n * n), A / 24200)
    L = ninv * SQRT11_UP * n * n * (n - 1) * IW / (4 * (1 - eps) ** 2)
    r1 = Fr(13, 11) ** 2 * th ** 2          # (13/11)^{5/2} theta^2 <= (13/11)^2 * (13/11)^{1/2} theta^2
    r1 *= Fr(10873, 10000)                  # > sqrt(13/11) = 1.08711...
    r2 = Fr(13, 11) ** 2 * Fr(10873, 10000) * Fr(12, 10) * thW ** 2
    ok = A > 0 and Dn < u1 and L < A / 2 and r1 < 1 and r2 < 1
    return {"ok": bool(ok), "A": float(A), "D11": float(Dn), "U1": float(u1 / Dn) if Dn > 0 else 1e300,
            "U2": float(A / 2 / L) if L > 0 else 1e300, "r1": float(r1), "r2": float(r2)}


def classes(F):
    """for n = 5..9 and the class n >= 10 (key 10): (x_F as a dyadic string, target as a string, note) or None"""
    out = {}
    G = F["G"]
    for n in range(5, 11):
        sF = Fr(F["sF"][str(n)])
        xs = 1 / sF                                         # flat region of the tangent at n: x_1 <= 1/s_F(n)
        Glo, Ghi = Fr(G[str(n)][0]), Fr(G[str(n)][1])
        if n in (6, 8):
            out[n] = (dyadic_floor(xs)[1], repr(float(max(Fr(1), Glo))), "even")
        elif n in (5, 7, 9):
            od = F["odd"][str(n)]
            Dhi = up6(F["D"][str(n)])
            if od["ok"] == 1:
                xo = min(lo10(od["xF"]), xs)
                tgt = max(Fr(1), Glo - Dhi)
                out[n] = (dyadic_floor(xo)[1], repr(float(tgt)) if tgt == 1 else repr(dyadic_floor(tgt, 40)[0]), "odd")
            elif Ghi < 1:
                out[n] = (dyadic_floor(xs)[1], "1", "G<1")
            else:
                out[n] = None
        else:
            th, d2 = up6(F["theta"]), up6(F["Dneg2"])
            D11 = 2 * SQRT11_UP * th ** 9 * d2
            tgt = max(Fr(1), Glo - D11)
            out[n] = (dyadic_floor(xs)[1], "1" if tgt == 1 else repr(dyadic_floor(tgt, 40)[0]), "class>=10")
    return out


def certify(plo, phi):
    """the certificate for P = [plo, phi] (Fractions); returns the record"""
    rec = {"p": [str(plo), str(phi)], "code": code_hash()}
    F = run("flat", plo, phi)
    rec["flat"] = {k: F.get(k) for k in ("status", "error", "s_q", "cq_min", "conc_hi_min", "large", "A10", "sF", "G",
                                          "D", "theta", "Dneg2", "odd", "odd_uniform", "t")}
    if F["status"] != 0:
        rec["ok"] = False
        rec["why"] = "flat"
        return rec
    rec["odd11"] = odd_uniform(F)
    cl = classes(F)
    rec["classes"] = {str(n): cl[n] for n in cl}
    E = run("e12", plo, phi, hx(RHO_E), hx(Q_E), hx(V0))
    if E["status"] == 0:                        # bg used the values passed
        require(E["rhoe"] == float(RHO_E) and E["qe"] == float(Q_E) and E["v0"] == float(V0), "e12 arguments")
    rec["e12"] = {k: E.get(k) for k in ("status", "error", "ok", "worst", "rhomin", "A", "t")}
    zone = (RHO_E, Q_E) if E.get("ok") == 1 and E["status"] == 0 else ("-1", "2")
    rec["zone"] = list(zone)
    rec["mid"] = {}
    ok = rec["odd11"]["ok"] and all(cl[n] is not None for n in cl)
    for n in range(5, 11):
        if cl[n] is None:
            continue
        xF, tgt, _ = cl[n]
        M = run("mid", plo, phi, n, hx(xF), hx(tgt), hx(zone[0]), hx(zone[1]))
        if M["status"] == 0:                    # bg used the values passed
            require(M["xF"] == float(xF) and M["target"] == float(tgt) and M["rhoe"] == float(zone[0])
                    and M["qe"] == float(zone[1]), f"mid arguments, n = {n}")
        rec["mid"][str(n)] = {k: M.get(k) for k in ("status", "error", "ok", "xF", "target", "xB", "boxes", "fine",
                                                    "fail", "e12", "worst", "fails", "t")}
        ok = ok and M["status"] == 0 and M.get("ok") == 1
    rec["ok"] = bool(ok)
    return rec
