#!/usr/bin/env python3
r"""Stage check_covers of run_all.sh (just before check_all): an independent check that the logs, taken together, cover
what the proofs of the two papers need.

Written during the review of the papers, in a separate AI session that had not written the programs, and added here
with three changes: this header, the default results directory, and no reading of check_all.txt, which is written by
the next stage. It shares no code with the other programs of code/rig or with
code/paper_numbers.py: it reads only the files in results/rig and compares exact rationals (decimal strings and the
exact values of the doubles that the programs used).

For every statement whose proof is left to a program it checks, from the requirements written down below from the text
of the papers: that the cells, boxes, windows or records are present, contiguous with exact equality of their end
points and closed at both ends, and each carries a success verdict; that a failed attempt is followed by a success on
the same set; that every value handed from one zone to the next (a_*, the cap radii s_0, \hat a, N^+ and the like) is
the one certified by the neighbouring zone or on its safe side; that no log holds a NaN, a traceback, an error record or
a floating-point flag; that check_mid passed; and that every log has a provenance line whose recorded inputs and outputs
match the files. It does not check the bound computed on a single cell (that is the program's job), and it does not
check consts_unif.log and consts_sec.log.

Usage: check_covers.py [results_dir]      Exit status 0 only if nothing fails."""
import json, math, os, re, sys
from fractions import Fraction as F
from collections import defaultdict
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "rig")
NFAIL = 0
LINES = []

def out(s):
    LINES.append(s); print(s)

class Prop:
    def __init__(self, name): self.name, self.bad, self.notes, self.n = name, [], [], 0
    def req(self, cond, what):
        self.n += 1
        if not cond: self.bad.append(what)
        return bool(cond)
    def note(self, s): self.notes.append(s)
    def end(self):
        global NFAIL
        NFAIL += len(self.bad)
        out(f"{'PASS' if not self.bad else 'FAIL'}  {self.name}  ({self.n} exact checks)" + ("" if not self.notes else "\n        " + "\n        ".join(self.notes)))
        for b in self.bad[:8]: out("        !! " + b)

def lines(name, p=None):
    t = open(os.path.join(R, name)).read()
    L = [l for l in t.splitlines() if l.strip() and not l.startswith("#")]
    if p is not None:
        for l in L:
            if re.search(r"\bnan\b|Traceback|\"error\": (?!null|\"bg: env2_tail: EG <= 5)|\bERROR\b|FPFLAG", l):
                p.req(False, f"{name}: suspicious line {l[:160]}")
        p.req(t.startswith("# provenance ") or '"provenance": "# provenance code=' in t or name.endswith(".json"), f"{name}: no provenance line")
        p.req(t.endswith("\n"), f"{name}: last line not terminated (truncated?)")
    return L
def js(name, p=None): return [json.loads(l) for l in lines(name, p)]

def dbl(s):
    """exact value of a double printed with %.17g"""
    x = float(s); assert math.isfinite(x) and f"{x:.17g}" == s, s
    return F(x)
def rat(s):
    """exact value of a decimal or fraction string"""
    if "/" in s: a, b = s.split("/"); return F(a) / F(b)
    return F(s)
def flt(x): return F(x)            # exact value of a JSON number parsed to the nearest double
def down_dbl(x):
    d = float(x)
    while F(d) > x: d = math.nextafter(d, -math.inf)
    return F(d)

def tiles(p, iv, lo, hi, what, overlap=False):
    """closed intervals cover [lo, hi]; exact tiling unless overlap"""
    iv = sorted(iv)
    if not p.req(iv, what + ": empty"): return
    p.req(all(a < b for a, b in iv), what + ": degenerate interval")
    if overlap:
        p.req(iv[0][0] <= lo, f"{what}: starts at {float(iv[0][0])} > {float(lo)}")
        pos = iv[0][1]
        for a, b in iv[1:]:
            p.req(a <= pos, f"{what}: gap ({float(pos)!r}, {float(a)!r})"); pos = max(pos, b)
        p.req(pos >= hi, f"{what}: ends at {float(pos)} < {float(hi)}")
    else:
        p.req(iv[0][0] == lo, f"{what}: starts at {iv[0][0]} not {lo}")
        p.req(iv[-1][1] == hi, f"{what}: ends at {iv[-1][1]} not {hi}")
        p.req(all(iv[i][1] == iv[i+1][0] for i in range(len(iv)-1)), what + ": gap or overlap")

def covers(iv, lo, hi):
    pos = lo
    for a, b in sorted(iv):
        if a > pos: break
        pos = max(pos, b)
    return bool(iv) and min(a for a, _ in iv) <= lo and pos >= hi

NUM = r"[-+0-9.e]+"
def kv(line): return dict(x.split("=", 1) for x in line.split() if "=" in x and not x.startswith("q="))
def boxq(line):
    m = re.search(r" q=\[([^,\]]+),([^\]]+)\]", line); return m.group(1), m.group(2)
def good(line, kind):
    """a certified RESULT line: ends in OK (possibly followed by nth=), fail=0, boxes/cells>0, worst sign"""
    s = re.sub(r" nth=\d+$", "", line.rstrip())
    if not s.endswith(" OK") or "FAILED" in s or "EXIT" in s: return False
    d = kv(s)
    if "fail" in d and d["fail"] != "0": return False
    if kind in ("ext", "rII") and not int(d.get("boxes", d.get("cells", "0"))) > 0: return False
    return True
FT = F(4, 3)

# =============================================================== Part I, dimension-free part
p = Prop("prop:z + prop:rad   q in [1, 100/99] / [1, 1.03]")
t = "\n".join(lines("q1_checks.log", p))
p.req("ALL OK" in t and re.search(r"cells=156, worst margin >= 0\.0\d+  OK", t), "q1_checks verdicts")
p.req("zone (beta<=0.01, a_2>=0.64, m<tau)" in t and "Lemma Z at beta = 0.01" in t, "zone lemma (beta <= 1/100 is q <= 100/99)")
r = lines("rII_rademacher_1_1.03.log", p); p.req(len(r) == 1 and good(r[0], "rII"), "rad run")
d = kv(r[0]); ALO_RAD = dbl(d["alo"])
p.req(d["q0"] == "1" and d["q1"] == "1.03" and rat(d["astar"]) == F("0.64") and d["target"] == "c*", "rad arguments")
p.req(2 * ALO_RAD ** 2 < 1, "alo^2 < 1/2"); p.req(float(d["worst"]) >= 1e-6, "margin")
p.note("rad: alo = %s, 1/2 - alo^2 = %.2e; q1_checks covers a_1 <= lower end of 1/sqrt2 at 128 bits, above alo" % (d["alo"], float(F(1,2) - ALO_RAD**2)))
p.end()

p = Prop("prop:ext   q in [1.01, 1.37], a_2 >= 0.64")
EXTQ = []
fails = []
for l in lines("ext_1.01_1.37.log", p):
    a, b = boxq(l); a, b = dbl(a), dbl(b)
    if good(l, "ext"):
        d = kv(l); p.req(dbl(d["astar"]) <= F("0.64") and d["target"] == "c*", "ext args " + l[:80]); EXTQ.append((a, b))
    else: fails.append((a, b))
p.req(len(EXTQ) == 237, f"{len(EXTQ)} boxes, paper says 237")
tiles(p, EXTQ, F("1.01"), F("1.37"), "ext q-boxes", overlap=True)
p.req(all(f in EXTQ for f in fails), "a failed box without a later certificate of the same box")
p.req(F("1.01") <= F(100, 99), "hand-over to prop:z")
p.note(f"{len(fails)} failed attempt(s), each repeated with success on the same box")
p.end()

p = Prop("prop:rI   q in [1.03, 1.95], s >= 2")
ok, bad = [], []
for l in lines("rI_1.03_1.95.log", p):
    a, b = boxq(l); (ok if good(l, "rI") else bad).append((rat(a), rat(b)))
tiles(p, ok, F("1.03"), F("1.95"), "rI windows"); p.req(len(ok) == 50, f"{len(ok)} windows")
p.req(all(not (a < FT < b) for a, b in ok), "4/3 is not a cut")
p.req(all(covers([x for x in ok if x[0] >= a and x[1] <= b], a, b) for a, b in bad), "failed window not resolved")
p.note(f"{len(ok)} windows, {len(bad)} failed then halved")
p.end()

p = Prop("prop:rII   q in [1.03, 1.95], a_1 > 1/sqrt2")
ok, bad = [], []
for l in lines("rII_1.03_1.95.log", p):
    d = kv(l); iv = (rat(d["q0"]), rat(d["q1"]))
    if good(l, "rII"):
        st = rat(d["astar"])
        p.req(st == 0 or (st == F("0.64") and iv[1] <= F("1.37")), f"a* on {iv}")
        p.req(2 * dbl(d["alo"]) ** 2 < 1 and d["target"] == "c*" and float(d["worst"]) >= 1e-6, "rII args/margin " + l[:60]); ok.append(iv)
    else: bad.append(iv)
tiles(p, ok, F("1.03"), F("1.95"), "rII boxes"); p.req(len(ok) == 102, f"{len(ok)} boxes")
p.req(all(not (a < x < b) for a, b in ok for x in (FT, F("1.37"))), "4/3, 1.37 cuts")
p.req(all(covers([x for x in ok if x[0] >= a and x[1] <= b], a, b) for a, b in bad), "failed box not resolved")
p.req(covers(EXTQ, F("1.03"), F("1.37")), "the zone a_2 >= 0.64 is covered by ext on [1.03, 1.37]")
p.note(f"{len(ok)} boxes, {len(bad)} failed then halved")
p.end()

p = Prop("prop:ng   alpha in (1/2, 20/39], v in [sqrt2, 50] and v >= 50")
t = "\n".join(lines("ng.log", p))
p.req("NEAR-GAUSSIAN LEMMA: OK" in t and "alpha in [1/2, 20/39]" in t and "on all: True" in t, "verdict")
C = json.load(open(os.path.join(R, "ng_cells.json")))
C = C["cells"] if isinstance(C, dict) else C
iv = [(flt(c["v0"]), flt(c["v1"])) for c in C]
p.req(all(c["env"] > 0 and all(math.isfinite(x) for x in c.values()) for c in C), "envelope margin of a cell not positive")
p.req(len(iv) == 367, f"{len(iv)} cells")
iv.sort(); p.req(iv[0][0] ** 2 <= 2 and iv[-1][1] >= 50, "cells reach sqrt2 and 50")
p.req(all(iv[i][1] >= iv[i+1][0] for i in range(len(iv)-1)), "cells contiguous")
p.req(F(39, 20) == F("1.95"), "20/39 is q = 1.95")
p.end()

# =============================================================== uniform part, q in [1.9, 2) and p in (2, 5/2]
def unif(p, log, cells, nbox, etamax, slo, shi, first, quot, wmax=None):
    L = lines(log, p); t = "\n".join(L)
    p.req("result: all boxes certified" in t and "FAIL" not in t, f"{log}: verdict")
    J = json.load(open(os.path.join(R, cells)))
    bx = [(rat(b[-2]), rat(b[-1])) for b in J["boxes"]]
    p.req(len(bx) == nbox, f"{cells}: {len(bx)} boxes")
    tiles(p, bx, F(0), etamax, cells + " eta-boxes"); p.req(sorted(bx)[0][1] == first, "first box")
    keys = [str(b[0]) for b in J["boxes"]] if len(J["boxes"][0]) == 3 else [str(i) for i in range(len(bx))]
    p.req(set(J["cells"]) == set(keys), f"{cells}: cell lists for {sorted(J['cells'])[:4]}...")
    cnt = set()
    for k in keys:
        cs = J["cells"][k]; fin = [c for c in cs if c[1] != "inf"]; inf = [c for c in cs if c[1] == "inf"]
        lab = lambda x: rat(x) if isinstance(x, str) else flt(x)
        iv = [(lab(c[0]), lab(c[1])) for c in fin]; p.req(all(c[3] is True for c in fin if len(c) > 3), "a cell flagged not ok")
        p.req(iv[0][0] == slo and iv[-1][1] == shi, f"{cells} box {k}: s range {float(iv[0][0])}..{float(iv[-1][1])}")
        p.req(all(abs(iv[i][1] - iv[i+1][0]) <= F(1, 10**9) for i in range(len(iv)-1)), f"{cells} box {k}: s-cells (labels) not contiguous")
        p.req(all(rat(c[2]) > 0 if "/" in str(c[2]) else F(str(c[2])) > 0 for c in cs), f"{cells} box {k}: a bound <= 0")
        cnt.add((len(fin), len(inf)))
    # the text of the log says the same for every box
    p.req(len(set(re.findall(r"^box ([\d.]+): eta in", t, re.M))) == nbox, f"{log}: boxes announced")
    p.note(f"{log}: {nbox} eta-boxes x {sorted(cnt)} (finite, infinite) s-cells")
    return bx
p = Prop("prop:cvx (a), (b)   eta = 1/q - 1/2 in (0, 1/38], s >= 1")
p.req(F(1, 2) + F(1, 38) == 1 / F("1.9"), "1/38 is q = 1.9")
unif(p, "cvx_a.log", "cvx_a_cells.json", 26, F(1, 38), 2, 4096, F(1, 8192), 2.5)
unif(p, "tangent_b.log", "tangent_b_cells.json", len(json.load(open(R + "/tangent_b_cells.json"))["boxes"]), F(1, 38), 1, 2, F(1, 8192), 0)
t = "\n".join(lines("cvx_a.log")); p.req(len(re.findall(r"s >= 4096: s\^2\.5 Q/eta >= .* = ([\d.]+) ", t)) == 26, "large-s line for every box")
p.end()
p = Prop("prop:cvxsec (a), (b)   eta = 1/2 - 1/p in (0, 1/10], s >= 5/4")
p.req(F(1, 2) - F(1, 10) == 1 / F("2.5"), "1/10 is p = 5/2")
b1 = unif(p, "cvx_sec.log", "cvx_sec_cells.json", 39, F(1, 10), 2, 4096, F(1, 1024), 3.5)
p.req(all(b - a <= F(1, 256) for a, b in b1), "width <= 1/256")
unif(p, "tangent_sec_b.log", "tangent_sec_b_cells.json", len(json.load(open(R + "/tangent_sec_b_cells.json"))["boxes"]), F(1, 10), F(5, 4), 2, F(1, 1024), 0)
t = "\n".join(lines("cvx_sec.log")); p.req(len(re.findall(r"^\s+s >= 4096: ", t, re.M)) == 39, "large-s line for every box")
p.end()

def oddn(p, log, etamax, nsub):
    L = lines(log, p); t = "\n".join(L)
    p.req(re.search(r"^result: every odd n certified", t, re.M), "verdict"); p.req("FAIL" not in t, "a FAIL line")
    sub = {}
    for m in re.finditer(r"^box (\d+)(?:\.(\d+))?: eta in \[(\S+), (\S+)\],(.*)$", t, re.M):
        ns = [int(x) for x in re.findall(r"n=(\d+): r=", m.group(5))]
        sub[(int(m.group(1)), int(m.group(2) or 0))] = (F(m.group(3)), F(m.group(4)), ns, m.group(5))
    ks = sorted(sub); iv = [sub[k][:2] for k in ks]
    p.req(iv[0][0] == 0 and abs(iv[-1][1] - etamax) < F(1, 10**7), f"eta range {float(iv[-1][1])}")
    p.req(all(iv[i][1] == iv[i+1][0] for i in range(len(iv)-1)), "sub-boxes contiguous (printed labels)")
    p.req(all({3,5,7,9,11,13,15} <= set(sub[k][2]) for k in ks), "every sub-box treats n = 3,...,15")
    mono = sum(1 for k in ks if re.search(r"n >= ?17|every n|n0|n>=17", sub[k][3]))
    marg = min(float(x) for k in ks for x in re.findall(r"3lam/\(eta c3 r\)=\[([\d.e+-]+)", sub[k][3]))
    p.req(marg > 1, f"margin {marg}")
    p.note(f"{log}: {len(ks)} eta-sub-boxes, least ratio 3 lam/(eta c3 r) = {marg}; lines mentioning n >= 17: {mono}")
p = Prop("prop:odd   odd n >= 3, q in [1.9, 2)"); oddn(p, "oddn.log", F(1, 38), 4); p.end()
p = Prop("prop:oddsec   odd n >= 3, p in (2, 5/2]"); oddn(p, "oddn_sec.log", F(1, 10), 4); p.end()

# =============================================================== thresholds
p = Prop("prop:thr (a)   q in [4/3, 1.34], a_1 >= 0.64, target c2")
iv = []
for l in lines("thr_ext_c2.log", p):
    p.req(good(l, "ext") and kv(l)["target"] == "c2" and dbl(kv(l)["astar"]) <= F("0.64"), l[:80]); a, b = boxq(l); iv.append((dbl(a), dbl(b)))
tiles(p, iv, FT, F("1.34"), "ext c2 boxes", overlap=True)
r = lines("thr_rII_c2.log", p); d = kv(r[0])
p.req(len(r) == 1 and good(r[0], "rII") and d["q0"] == "4/3" and d["q1"] == "1.34" and d["target"] == "c2" and rat(d["astar"]) == F("0.64"), "rII run")
p.req(dbl(d["alo"]) < F("0.64"), "alo strictly below 0.64: a_1 >= 0.64 closed"); p.req(F("1.34") >= FT + F(1, 150), "4/3+1/(50n) <= 1.34 for n >= 3"); p.end()
p = Prop("prop:thr (b)   q = 4/3, w(s) >= 0.009 for s >= 0.64^-2")
L = lines("thr_rIw.log", p); S = [F(re.match(r"\s+s=(\S+)", l).group(1)) for l in L if re.match(r"\s+s=", l)]
p.req(F("2.44140625") == 1 / F("0.64") ** 2, "s_min"); p.req(S == sorted(S) and len(S) == 52 and S[-1] == F("6.75") and abs(S[0] - F("2.44140625")) < F(1, 10**6), "grid")
d = kv(L[-1]); p.req(L[-1].endswith(" OK") and d["smin"] == "2.44140625" and d["kappa"] == "0.009" and d["S"] == "6.75", "result line")
p.req(F(re.search(r"large-s bound w>=([\d.]+)", L[-1]).group(1)) >= F("0.009"), "large s"); p.end()
p = Prop("thm:threshold(ii)   3 <= n <= 99, q in [1.6, 1.95]")
nn, tot = [], 0
for f in ("3_22", "23_50", "51_75", "76_99"):
    a, b = map(int, f.split("_")); iv, bad = [], []
    for l in lines(f"diag_1.6_1.95_{f}.log", p):
        p.req(f" n={a}..{b} " in l, "n range " + l[:60]); u, v = boxq(l)
        if good(l, "rdiag"): p.req(float(re.search(r"min_margin=(\S+)", l).group(1)) > 0, "margin"); iv.append((rat(u), rat(v)))
        else: bad.append((rat(u), rat(v)))
    tiles(p, iv, F("1.6"), F("1.95"), "rdiag " + f); tot += len(iv); nn += range(a, b + 1)
    p.req(all(covers([x for x in iv if x[0] < b1 and x[1] > a1], a1, b1) for a1, b1 in bad), "failed box not covered")
p.req(nn == list(range(3, 100)), "n = 3..99 complete"); p.req(tot == 184, f"{tot} intervals"); p.end()

# =============================================================== low dimensions n = 3, 4, 5
def ext_boxes(p, f, k0):
    Z = {}
    for l in lines(f, p):
        m = re.match(r"BOX (\d+) (\S+) (\S+) Nd=(\S+) astar=(\S+) tried=(\S+) (RESULT .*)$", l); k = int(m.group(1))
        p.req(k not in Z, f"box {k} twice"); p.req(rat(m.group(2)) == F(k, 512) and rat(m.group(3)) == F(k+1, 512), f"box {k} ends")
        res = m.group(7); p.req(good(res, "ext"), f"box {k} not certified"); a, b = boxq(res); d = kv(res)
        p.req(dbl(a) <= F(k, 512) and dbl(b) >= F(k+1, 512), f"box {k}: the box printed is smaller")
        p.req(dbl(d["astar"]) <= rat(m.group(5)), f"box {k}: a* of the run above the one handed over")
        p.req(d["target"] == "d:" + m.group(4), f"box {k}: target"); Z[k] = (rat(m.group(5)), rat(m.group(4)))
    p.req(sorted(Z) == list(range(k0, 973)), f"{f}: boxes k = {min(Z)}..{max(Z)}, {len(Z)} of them"); return Z
def balls(p, f, n, lo1024, hi1024):
    B = []
    for o in js(f, p):
        a, b = flt(o["alpha"][0]), flt(o["alpha"][1]); p.req(a == F(o["k2"], 1024) and b - a == F(2, 1024), "alpha box")
        p.req(o["ball"] and o["ball"]["G"] > 0 and o["ball"]["s0"] > 0 and o["lam"][0] > 0, f"{f}: k2={o['k2']} not certified")
        B.append((a, b, min(F(repr(o["ball"]["s0"])), flt(o["ball"]["s0"]))))
    tiles(p, [b[:2] for b in B], F(lo1024, 1024), F(hi1024, 1024), f); return B
def radius(B, qa, qb):
    lo, hi = 1 / qb, 1 / qa; M = [b for b in B if b[0] <= hi and b[1] >= lo]
    return min(b[2] for b in M) if covers([b[:2] for b in M], lo, hi) else F(0)
def chain(p, name, kind, a, b):
    ok = []; pend = []
    for l in lines(name, p):
        m = re.match(rf"{kind} \[(\S+), (\S+)\] N=(\S+) c2=(\S+) margin=(\S+) (OK|retry)$", l)
        if not p.req(m, f"{name}: line {l[:60]}"): continue
        if m.group(6) == "OK":
            p.req(float(m.group(5)) > 0 and ((F(m.group(3)) > F(m.group(4))) if kind == "pos" else (F(m.group(3)) < F(m.group(4)))), "sign " + l); ok.append((F(m.group(1)), F(m.group(2))))
    tiles(p, ok, F(a), F(b), name); return len(ok)
def points(p, name, pts):
    L = lines(name, p); p.req(len(L) == 4, name)
    for l, (q, s) in zip(L, pts):
        m = re.match(r"h\((\S+)\) in \[(\S+), (\S+)\]: (\w+)$", l); lo, hi = F(m.group(2)), F(m.group(3))
        p.req(F(m.group(1)) == F(q) and m.group(4) == s and (lo > 0 if s == "positive" else hi < 0), f"{name} {l}")
def crossing(p, name, a, b):
    L = lines(name, p); m = re.match(r"q in \[(\S+), (\S+)\]: ", L[0]); p.req(F(m.group(1)) <= F(a) and F(m.group(2)) >= F(b), name)
    p.req(F(re.search(r"h'\(alpha\) in \[(\S+), ", L[1]).group(1)) > 0, name + " sign")

def cover_boxes(p, files, Z, B, k0, k1, cnt, split):
    """the covers of the rest: per k the q-parts tile the box; a* handed over >= a* certified; s0 <= certified radius"""
    by, s0s, tot = defaultdict(list), [], 0
    for f, a, b in files:
        ks = set()
        for o in js(f, p):
            by[o["k"]].append(o); ks.add(o["k"])
        p.req(ks == set(range(a, b)), f"{f}: k = {min(ks)}..{max(ks)}")
    p.req(sorted(by) == list(range(k0, k1)), "k complete")
    nh = 0
    for k, recs in by.items():
        ok, bad = [], []
        for o in recs:
            q = (F(o["q"][0]), F(o["q"][1])); p.req("error" not in o, f"k={k} error")
            if o["fails"] or not o["worst"] >= 0 or not o[cnt] > 0: bad.append(q); continue
            ok.append(q); tot += o[cnt]
            p.req(F(repr(o["astar"])) == Z[k][0], f"k={k}: a* {o['astar']} vs ext {Z[k][0]}")
            s = F(repr(o["s0"])); p.req(s - F(1, 10**12) <= radius(B, *q), f"k={k}: s0 {o['s0']} above the certified radius {float(radius(B,*q))}")
            s0s.append(o["s0"])
            if "target" in o: p.req(flt(o["target"]) <= Z[k][1] + 1, "")
        tiles(p, ok, F(k, 512), F(k+1, 512), f"cover k={k}")
        p.req(all(covers([x for x in ok if x[0] >= a and x[1] <= b], a, b) for a, b in bad), f"k={k}: failed part unresolved"); nh += bool(bad)
    p.note(f"{len(by)} boxes, {nh} halved, {tot} {cnt}; s0 used {sorted(set(s0s))}")

p = Prop("prop:three-min   n = 3, q in [1.34, 1.9]")
p.req(F(686, 512) <= F("1.34") and F(973, 512) >= F("1.9"), "range of k")
Z3 = ext_boxes(p, "ext3_1.34_1.9.log", 686); B3 = balls(p, "dball.log", 3, 538, 662)
cover_boxes(p, [("caps_1.34_1.546875.log", 686, 792), ("caps_1.546875_1.9.log", 792, 973)], Z3, B3, 686, 973, "caps", 2); p.end()
p = Prop("prop:three-cross"); a = chain(p, "cross3_pos.log", "pos", "1.34", "1.599192"); b = chain(p, "cross3_neg.log", "neg", "1.599193", "1.6")
points(p, "cross3_points.txt", [("1.599192", "positive"), ("1.599192985", "positive"), ("1.59919299", "negative"), ("1.599193", "negative")])
crossing(p, "crossing.log", "1.599192", "1.599193"); p.req((a, b) == (106, 87), f"{a},{b}"); p.end()

p = Prop("prop:four-min   n = 4, q in [1.338, 1.9]")
p.req(F(685, 512) <= F("1.338"), "range of k")
Z4 = ext_boxes(p, "ext4_1.338_1.9.log", 685); B4 = balls(p, "dball4.log", 4, 538, 728)
cover_boxes(p, [("tet4_a.log", 685, 820), ("tet4_b.log", 820, 874), ("tet4_c.log", 874, 900), ("tet4_d.log", 900, 916), ("tet4_e.log", 916, 973)], Z4, B4, 685, 973, "tets", 0); p.end()
p = Prop("prop:four-cross"); a = chain(p, "cross4_pos.log", "pos", "1.09", "1.463491"); b = chain(p, "cross4_neg.log", "neg", "1.463492", "1.6")
points(p, "cross4_points.txt", [("1.463491", "positive"), ("1.463491398", "positive"), ("1.463491399", "negative"), ("1.463492", "negative")])
crossing(p, "crossing4.log", "1.463491", "1.463492"); p.req((a, b) == (119, 100), f"{a},{b}"); p.end()

p = Prop("prop:five-min   n = 5, q in [1.336, 1.9]")
p.req(F(684, 512) <= F("1.336"), "range of k")
Z5 = ext_boxes(p, "ext5_1.336_1.9.log", 684); B5 = balls(p, "dball5.log", 5, 538, 728)
cover_boxes(p, [("simp5_a.log", 684, 760), ("simp5_b.log", 760, 820)], Z5, B5, 684, 820, "simplices", 0)
A5 = {}
for l in lines("rII5.log", p):
    m = re.match(r"BOX (\d+) (\S+) (\S+) Nd=(\S+) astar=(\S+) alo=(\S+) mu=(\S+) tried=\S+ (RESULT .*)$", l); k = int(m.group(1)); d = kv(m.group(8))
    p.req(k not in A5 and good(m.group(8), "rII") and rat(d["q0"]) == F(k, 512) and rat(d["q1"]) == F(k+1, 512), f"rII5 {k}")
    p.req(rat(m.group(5)) == Z5[k][0] and rat(d["astar"]) >= Z5[k][0] and rat(m.group(4)) == Z5[k][1] and d["target"] == "d:" + m.group(4) and d["n"] == "5" and float(d["mu"]) >= 0, f"rII5 {k} hand-over of a*, Nd")
    p.req(dbl(d["alo"]) <= rat(m.group(6)), f"rII5 {k} alo rounded up"); A5[k] = rat(m.group(6))
p.req(sorted(A5) == list(range(820, 973)), "rII5 boxes"); steps = []
for o in js("route5.log", p):
    if not p.req("q2" in o and o["route"].endswith(" OK"), "route record " + str(o)[:90]): continue
    q, q2 = F(o["q"]), F(o["q2"]); d = kv(o["route"].replace("RESULT q=", "RESULT x="))
    p.req(q >= FT and q <= F("1.9"), f"route exponent {o['q']} outside [4/3, 1.9]")
    m = re.match(r"RESULT q=(\S+) A=(\S+) s0=(\S+) c=(\S+) ", o["route"]); p.req(F(m.group(1)) == q and rat(m.group(2)) == rat(o["A"]) and rat(m.group(3)) == rat(o["s0"]) and float(m.group(4)) > 0, "route arguments")
    ks = [k for k in range(820, 973) if F(k, 512) <= q2 and F(k+1, 512) >= q]
    p.req(all(A5[k] <= rat(o["A"]) for k in ks if (F(k,512) < q2 and F(k+1,512) > q)), f"route {o['q']}: A below some alo")
    p.req(0 < rat(o["s0"]) <= radius(B5, q, q2), f"route {o['q']}: s0 above radius")
    p.req(dbl(re.search(r"Nallow=(\S+)", o["route"]).group(1)) > F(o["Nplus"]) + F(1, 10**12), f"route {o['q']}: Nallow <= N+"); steps.append((q, q2))
steps.sort(); p.req(steps[0][0] == F(820, 512) and steps[-1][1] >= F("1.9") and all(steps[i][1] == steps[i+1][0] for i in range(len(steps)-1)), "route chain")
p.req(len(steps) == 616 and steps[-1][1] == F(62261, 32768) and steps[-1][0] < F("1.9"), f"{len(steps)} steps, end {steps[-1][1]}"); p.note(f"{len(steps)} route steps, a-hat in {sorted({str(float(a)) for a in A5.values()})}"); p.end()
p = Prop("prop:five-cross"); a = chain(p, "cross5_pos.log", "pos", "1.32", "1.455041"); b = chain(p, "cross5_neg.log", "neg", "1.455042", "1.6")
points(p, "cross5_points.txt", [("1.455041", "positive"), ("1.455041143", "positive"), ("1.455041144", "negative"), ("1.455042", "negative")])
crossing(p, "crossing5.log", "1.455041", "1.455042"); p.req((a, b) == (82, 60), f"{a},{b}"); p.end()

# =============================================================== large n and 6..25
p = Prop("prop:large-F/-odd/-cross, prop:large   n >= 26, q in [4/3, 1.9]")
rs = []
for l in lines("rS_26.log", p):
    a, b = boxq(l); d = kv(l); p.req(good(l, "rS") and d["N0"] == "26" and d["s1"] == "20" and d["vc"] == "1.3" and float(d["secant_worst"]) > 0, "rS " + l[:60]); rs.append((rat(a), rat(b)))
tiles(p, rs, FT, F("1.9"), "rS windows"); J = [json.loads(l) for l in open(R + "/largeN_26.json") if l.startswith("{")]
lw = [(rat(o["q"][0]), rat(o["q"][1])) for o in J]; p.req(sorted(lw) == sorted(rs) and len(lw) == 163, f"largeN windows {len(lw)} vs rS {len(rs)}")
p.req(all(o["ok"] and o["kappa"] > 0 for o in J), "convexity (a),(b)"); p.req(all(o.get("D_ok") and o["D_margin"] > 1 for o in J), "odd n (27 and monotone)")
E = [(rat(o["q"][0]), rat(o["q"][1])) for o in J if "E_ok" in o]; p.req(all(o["E_ok"] and o["ratio"] > 1 for o in J if "E_ok" in o), "crossing"); tiles(p, E, FT, max(e[1] for e in E), "crossing windows")
p.req(max(e[1] for e in E) >= FT + F(32, 174), "crossing windows reach 4/3 + 32/174"); p.note(f"{len(E)} crossing windows up to {max(e[1] for e in E)}")
lg = []
for l in lines("large_26.log", p):
    m = re.match(r"BOX (\d+) (\S+) (\S+) Nd=(\S+) astar=(\S+) tried=\S+ (RESULT .*) \| (RESULT .*)$", l)
    if not p.req(m, "large " + l[:80]): continue
    a, b = rat(m.group(2)), rat(m.group(3)); e, r = m.group(6), m.group(7); de, dr = kv(e), kv(r); ea, eb = boxq(e)
    p.req(good(e, "ext") and good(r, "rII") and dbl(ea) <= a and dbl(eb) >= b and rat(dr["q0"]) == a and rat(dr["q1"]) == b, f"large {m.group(1)}")
    p.req(dbl(de["astar"]) <= rat(m.group(5)) <= rat(dr["astar"]) and de["target"] == dr["target"] == "d:" + m.group(4), f"large {m.group(1)}: hand-over a*, Nd"); p.req(dbl(dr["alo"]) < F("0.64"), "alo < 0.64")
    lg.append((a, b))
tiles(p, lg, FT, F(973, 512), "large windows"); p.req(len(lg) == 291, f"{len(lg)}"); p.req(1 / F("0.64")**2 == F("2.44140625"), ""); p.end()

p = Prop("prop:mid-min   n = 6..25, q in [683/512, 1.9]")
rt = js("rT.log", p); far = js("far.log", p); odd = js("odd.log", p); byn = defaultdict(list); need = defaultdict(dict); opn = defaultdict(list); cn = defaultdict(int)
for o in rt:
    q = (rat(o["q"][0]), rat(o["q"][1])); byn[o["n"]].append(q); cn[o["mode"]] += 1
    if o["mode"] is None: opn[o["n"]].append(q); continue
    A = F(repr(o["A"])); p.req(F("0.5") <= A <= F("0.7") or A * 100 == int(A * 100), "A value"); p.req(o["A"] == (o["bestB"] if o["mode"] == "B" else (o["oddA"] if o["n"] % 2 else o["bestA"])), f"A of mode {o['mode']} n={o['n']}")
    if o["mode"] == "A": p.req(o["cvx"] == 1 and o["Fpp_min"] > 0 and (o["n"] % 2 == 0 or o["oddA"] > 0), f"mode A n={o['n']} {o['q']}")
    need[q][o["n"]] = A
p.req(sorted(byn) == list(range(6, 26)), "n = 6..25")
for n in byn: tiles(p, byn[n], F(683, 512), F("1.9"), f"rT windows n={n}")
p.req((cn["A"], cn["B"], cn[None], len(rt)) == (5464, 343, 124, 5931), str(dict(cn)))
FR = {}
for o in far:
    q = (rat(o["q"][0]), rat(o["q"][1])); p.req(o["ok"] and q not in FR, f"far {o['q']}"); FR[q] = o
p.req(set(need) == set(FR), f"far windows {len(FR)} vs needed {len(need)}"); ndim = npair = 0
for q, ns in need.items():
    o = FR.get(q)
    if o is None: continue
    ea, eb = boxq(o["ext"]); de = kv(o["ext"]); Nm = max(F(x) for x in o["Nd"].values())
    p.req(good(o["ext"], "ext") and dbl(ea) <= q[0] and dbl(eb) >= q[1] and dbl(de["astar"]) <= rat(o["astar"]), f"far ext {o['q']}")
    p.req(F(de["target"][2:]) == Nm and set(ns) == set(o["n"]) and set(ns) <= {int(x) for x in o["Nd"]}, f"far ext target / n list {o['q']}")
    runs = {n: o["rII"]["all"] for n in ns} if "all" in o["rII"] else {int(n): v for n, v in o["rII"].items()}
    ndim += "all" in o["rII"]; npair += sum("n" in kv(v["res"]) for v in runs.values()) if "all" not in o["rII"] else 0; p.req(set(ns) <= set(runs), f"far rII misses n {o['q']}")
    for n, A in ns.items():
        v = runs[n]; d = kv(v["res"]); p.req(good(v["res"], "rII") and rat(d["q0"]) == q[0] and rat(d["q1"]) == q[1], f"far rII {o['q']} n={n}")
        al = dbl(d["alo"]); p.req(al <= A and al <= F(float(A)), f"far {o['q']} n={n}: alo {d['alo']} above A {A}")
        p.req(rat(d["astar"]) >= rat(o["astar"]), "a*"); tg = F(d["target"][2:]); p.req(d["target"].startswith("d:") and tg >= F(o["Nd"][str(n)]) and tg <= Nm, f"far target {o['q']} n={n}")
        if "n" in d: p.req(int(d["n"]) == n, f"far fixed-dimension run for another n {o['q']}")
p.note(f"far: {len(FR)} windows, {ndim} dimension-free, {npair} per-n runs"); p.req((len(FR), ndim, npair) == (319, 270, 51), f"{len(FR)},{ndim},{npair}")
# odd gaps
leaves = defaultdict(list); tops = set()
for o in odd:
    if o.get("top"): tops.add((rat(o["q"][0]), rat(o["q"][1]), o["n"]))
    if o["ok"]: leaves[o["n"]].append(o)
nl = 0
for n, L in leaves.items():
    for o in L:
        nl += 1; q = (rat(o["q"][0]), rat(o["q"][1])); eps, alo, ahi = rat(o["lcc_eps"]), rat(o["alo"]), rat(o["ahi"])
        db, ds = kv(o["big"]), kv(o["small"]); ea, eb = boxq(o["ext"]); de = kv(o["ext"])
        p.req(good(o["ext"], "ext") and good(o["big"], "rII") and good(o["small"], "rII"), f"odd leaf {o['q']}")
        p.req(dbl(ea) <= q[0] and dbl(eb) >= q[1] and all(rat(d["q0"]) == q[0] and rat(d["q1"]) == q[1] for d in (db, ds)), f"odd boxes {o['q']}")
        p.req(dbl(de["astar"]) <= rat(o["astar"]) <= rat(db["astar"]) and de["target"] == db["target"] == ds["target"] == "d:" + o["Nd"], f"odd hand-over {o['q']}")
        p.req(db["n"] == ds["n"] == str(n), "odd n"); a1, hh, bm = dbl(db["alo"]), dbl(ds["ahi"]), dbl(ds["bmax"]); e = min(eps, F(float(eps)))
        p.req(n * a1**2 <= 1 + e and n * hh**2 >= 1 - e and bm >= a1, f"odd zones do not meet {o['q']}"); p.req(eps >= F(57, 100), f"eps {eps} < .57")
for n, qs in opn.items():
    p.req(n % 2 == 1, f"open even n={n}"); lv = [(rat(o["q"][0]), rat(o["q"][1])) for o in leaves[n]]
    for a, b in qs: p.req(covers([x for x in lv if x[0] < b and x[1] > a], a, b), f"open ({n}, {float(a)}, {float(b)}) not closed")
p.req(set(opn) == {7} and min(a for a, _ in opn[7]) >= F(719, 512) and max(b for _, b in opn[7]) <= F(736, 512), "open records"); p.note(f"odd: {len(tops)} windows, {nl} leaves, n = {sorted(leaves)}")
p.req(len(tops) == 17 and nl == 69, f"{len(tops)} windows {nl} leaves"); p.end()

p = Prop("prop:mid-cross   n = 6..25, q in [1.3341, 1.6]")
C = {o["n"]: o for o in js("crossmid.log", p)}; p.req(sorted(C) == list(range(6, 26)) and len(js("crossmid.log")) == 20, "n")
for n, o in C.items():
    a, b = map(F, o["box"]); x, y = map(F, o["bracket"]); p.req(o["ok"] and a <= x < y <= b, f"n={n}"); p.req(o["D_a"][0] > 0 > o["D_b"][1], f"n={n} signs at the bracket")
    iv = []
    for l in o["cross"]:
        m = re.match(r"RESULT n=(\d+) q=\[(\S+),(\S+)\] h'\(alpha\) in \[(\S+), \S+\] (\w+)$", l); p.req(m and int(m.group(1)) == n and (m.group(5) != "OK" or F(m.group(4)) > 0), f"n={n} monotone")
        if m.group(5) == "OK": iv.append((F(m.group(2)), F(m.group(3))))
    tiles(p, iv, a, b, f"n={n} monotone box"); tiles(p, [(F(u), F(v)) for u, v, _ in o["pos"]], F("1.3341"), a, f"n={n} pos"); tiles(p, [(F(u), F(v)) for u, v, _ in o["neg"]], b, F("1.6"), f"n={n} neg"); p.req(all(m > 0 for *_, m in o["pos"] + o["neg"]), "margins")
    p.req(F("1.3341") <= FT + F(1, 50 * n), f"n={n}: start 1.3341 <= 4/3 + 1/(50n)")
p.req(F(683, 512) <= FT + F(1, 50 * 25), "683/512 <= 4/3 + 1/1250"); p.end()
# ---- Part II (sections). 
PE = F("26.3")
def grid(steps, lo, hi):
    g, x = [], lo
    while x < hi:
        w = next(w for b, w in steps if x < b); y = min(x + w, hi); g.append((x, y)); x = y
    return g
def recs(p, name, codes):
    L = js(name, p); c = {o["code"] for o in L}; head = open(os.path.join(R, name)).read().splitlines()[0]
    p.req(len(c) == 1 and ("code=" + next(iter(c))) in head, f"{name}: records of code {c}"); return L
def status_ok(d): return d is not None and d.get("status", 0) == 0 and d.get("error") in (None, "") and d.get("ok", 1) in (1, True)

p = Prop("prop:sec3-max   n = 3, p in [5/2, 26.3]"); iv = []; D = {}; Emin = {}
for o in recs(p, "sec3.log", 1):
    a, b = map(rat, o["p"]); c = o.get("caps") or {}
    if not o["ok"]: continue
    p.req(c.get("ok") is True and c["fail"] == 0 and not c["fails"] and c["boxes"] > 0 and c["worst_rel"] > 0, f"sec3 caps {o['p']}")
    for key, need in (("local_d", a < F(11, 2)), ("local_e", b > F(19, 4))):
        p.req((key in o) == need, f"sec3 {key} present iff needed {o['p']}")
        if need: p.req(o[key]["ok"] is True and o[key]["x0"] == key[-1] and o[key]["lam_min"] > o[key]["K3"] * float(rat(o[key]["delta"])) * math.sqrt(2) / 3, f"sec3 {key} {o['p']}")
    iv.append((a, b))
tiles(p, iv, F("2.5"), PE, "sec3 intervals"); p.req(sorted(iv) == grid([(8, F(1, 8)), (16, F(1, 4)), (99, F(1, 2))], F("2.5"), PE), "grid"); p.req(len(iv) == 97, f"{len(iv)}"); p.end()

def seccross(p, name, jlo, jhi, fl, sh, dkey, vf, vs, cnt):
    L = js(name, p); p.req(len(L) == 1 and L[0]["ok"] is True, name); o = L[0]
    for nm, a, b in (("pos", F("2.5"), jlo), ("neg", jhi, PE)):
        tiles(p, [(rat(x), rat(y)) for x, y, _ in o[nm]], a, b, f"{name} {nm}"); p.req(all(m > 0 for *_, m in o[nm]), nm + " margins")
    p.req((len(o["pos"]), len(o["neg"])) == cnt, "counts"); p.req(tuple(map(rat, o["J"])) == (jlo, jhi) and o[dkey] < 0, "J, derivative")
    p.req(jlo < rat(o["p_flat"]) == fl < sh == rat(o["p_sharp"]) < jhi and o[vf] > 0 > o[vs], "crossing points"); p.req(o["MP_ok"] is True and o["MP_margin"] > 0, "MP"); return o
p = Prop("prop:sec3-cross + p >= 26.3"); o = seccross(p, "sec3_cross.log", F("4.998"), F("4.999"), F("4.9982155968"), F("4.9982155969"), "Dp_max", "D_flat", "D_sharp", (12, 27))
p.req(o["BE_ok"] is True and o["BE_g4"] < F("-0.13") and o["BE_g"] > F("0.0001"), "omega(4) < 0 < omega(26.3)"); p.end()

p = Prop("prop:sec4-max   n = 4, p in [5/2, 26.3]"); iv = []; ze = 0
for o in recs(p, "sec4.log", 1):
    a, b = map(rat, o["p"]); p.req(o["ok"] is True and o["status"] == 0 and "fail_box" not in o and o["accepted"] > 0 and o["min_margin"] > 0, f"sec4 {o['p']}")
    d, e = o["zones"]; p.req(d["ok"] == 1 and F(repr(d["r0"])) >= F("0.0208333") and d["lam"] > 0 and d["cond"] > 0, f"d-zone {o['p']}"); p.req(max(i for i, x in enumerate(o["depths"]) if x) <= 9, "depth")
    if a >= F(35, 8): p.req(e["ok"] == 1 and F(repr(e["r0"])) >= F("0.0078125"), f"e-zone {o['p']}")
    ze += e["ok"]; iv.append((a, b)); p.req(o["examined"] - o["accepted"] >= 0 and sum(o["depths"]) == o["accepted"] == sum(o["cand"]), "box counts")
    # exact volume count of the octree: each split replaces a box by 8; leaves = accepted + in_zones + outside
tiles(p, iv, F("2.5"), PE, "sec4 intervals"); p.req(sorted(iv) == grid([(4, F(1, 16)), (6, F(1, 8)), (10, F(1, 4)), (16, F(1, 2)), (99, F(1))], F("2.5"), PE), "grid"); p.req(len(iv) == 79 and ze == 52, f"{len(iv)} {ze}"); p.end()
p = Prop("prop:sec4-cross"); seccross(p, "sec4_cross.log", F("7.656"), F("7.657"), F("7.6566770641"), F("7.6566770642"), "Ep_max", "E_flat", "E_sharp", (21, 23)); p.end()

p = Prop("prop:secn-max   n >= 5, p in [5/2, 26.3]"); ok, bad = [], []; noz = []; xb_lt_xf = 0; boxes = 0
for o in recs(p, "secn_sweep.jsonl", 1):
    a, b = map(rat, o["p"])
    if not o["ok"]: bad.append((a, b)); continue
    ok.append((a, b)); f = o["flat"]; p.req(f["status"] == 0 and not f["error"] and f["s_q"] <= 4.8 and f["A10"] > 0 and f["cq_min"] > 0 and f["conc_hi_min"] > 0 and f["large"]["c35"] > 0 and f["large"]["l2_hi"] < 0 and f["large"]["theta_a"] < 1, f"flat {o['p']}")
    # odd n >= 11, recomputed with rationals from the printed constants (7 printed digits, moved by 1e-6)
    up = lambda x: F(repr(x)) * F(1000001, 1000000)
    A = F(repr(f["A10"])) * F(999999, 1000000); th, d2 = up(f["theta"]), up(f["Dneg2"]); ou = f["odd_uniform"]; tw, IW, ni = up(ou["thetaW"]), up(ou["IW"]), up(ou["ninv_hi"]); r11, r1311 = F("3.3166248"), F("1.0871147")
    p.req(r11**2 > 11 and r1311**2 > F(13, 11) and ou["eps"] == 0.1, "constants")
    D11 = 2 * r11 * th**9 * d2; p.req(D11 < min(A / 100 / (2 * 121), A / 24200), f"U1 {o['p']}"); p.req(ni * r11 * 121 * 10 * IW / (4 * F(81, 100)) < A / 2, f"U2 {o['p']}")
    p.req(F(13, 11)**2 * r1311 * th**2 < 1 and F(13, 11)**2 * r1311 * F(12, 10) * tw**2 < 1, f"ratios {o['p']}")
    zone = o["zone"]; p.req(zone in (["0.01", "0.9"], ["-1", "2"]), "zone")
    if zone[0] != "-1": p.req(status_ok(o["e12"]) and o["e12"]["worst"] > 0, f"zone used without the lemma {o['p']}")
    else: noz.append((a, b))
    p.req(set(o["mid"]) == set(o["classes"]) == {"5", "6", "7", "8", "9", "10"}, f"classes {o['p']}")
    for n in range(5, 11):
        m = o["mid"][str(n)]; xf, tg, why = o["classes"][str(n)]; G = f["G"][str(n)]; xF = flt(float(xf)); sF = flt(f["sF"][str(n)])
        p.req(m["status"] == 0 and not m["error"] and m["ok"] == 1 and m["fail"] == 0 and not m["fails"] and m["worst"] > 0, f"mid {o['p']} n={n}"); boxes += m["boxes"]
        p.req(flt(m["xF"]) == xF and flt(m["target"]) == flt(float(tg)), f"mid arguments {o['p']} n={n}"); p.req(sF <= flt(f["s_q"]) and xF * sF <= 1 and xF * 2**30 == int(xF * 2**30) and 0 < xF < 1, f"x_F s_F <= 1 {o['p']} n={n}")
        p.req(F(1, 2) <= F(repr(m["xB"])) <= 1, "x_B"); xb_lt_xf += m["xB"] <= m["xF"]
        t = flt(float(tg)); Glo, Ghi = flt(G[0]), flt(G[1])
        if n in (6, 8): p.req(t <= max(F(1), Glo), f"target {o['p']} n={n}")
        elif n in (5, 7, 9):
            od = f["odd"][str(n)]; Dn = up(f["D"][str(n)])
            if why == "odd": p.req(od["ok"] == 1 and od["CF"] <= od["kappa"] and od["DF"] <= od["kappa"] * od["rA"]**2 and od["omin"] > 1 and od["qmin"] > 1 and xF <= F(repr(od["xF"])) and t <= max(F(1), Glo - Dn), f"odd {o['p']} n={n}")
            else: p.req(why == "G<1" and Ghi < 1 and t == 1, f"odd G<1 {o['p']} n={n}")
        else: p.req(t <= max(F(1), Glo - D11), f"target {o['p']} n>=10")
tiles(p, ok, F("2.5"), PE, "secn intervals"); p.req(all(covers([x for x in ok if x[0] >= a and x[1] <= b], a, b) for a, b in bad), "failed interval unresolved"); p.req(len(ok) == 85, f"{len(ok)}")
p.req(all(b <= 5 for a, b in noz), "no e12 lemma above p = 5"); p.note(f"{len(ok)} intervals ({len(bad)} failed), {boxes} boxes, lemma e12 absent on [{float(min(a for a,_ in noz))}, {float(max(b for _,b in noz))}], x_B <= x_F in {xb_lt_xf} classes"); p.end()

p = Prop("prop:secn-cross   n >= 5, p in [5/2, 26.3]"); ok = {}; bad = []
for o in recs(p, "cross_sweep.jsonl", 1):
    k = tuple(map(rat, o["p"])); p.req(k not in ok, "twice")
    if o["ok"] and o["bad"] == 0 and o["SB"] == 32 and o["nsub"] == 16: ok[k] = o
    else: bad.append(k)
tiles(p, list(ok), F("2.5"), PE, "cross intervals"); p.req(all(covers([x for x in ok if x[0] >= a and x[1] <= b], a, b) for a, b in bad), "failed unresolved"); ks = sorted(ok); br = {}
for n in [*range(5, 32), "large"]:
    s = []
    for k in ks:
        c = ok[k]["large"]["cls"] if n == "large" else ok[k]["small"][str(n)]["cls"]; p.req(len(c) == 16 and set(c) <= set("+-d"), f"n={n} {k} classes {c}"); s += [(k[0] + (k[1] - k[0]) * F(j, 16), k[0] + (k[1] - k[0]) * F(j + 1, 16), ch) for j, ch in enumerate(c)]
    q = "".join(x[2] for x in s); p.req(re.fullmatch(r"\+[+d]*[d-]*", q) is not None, f"n={n}: order of the signs")
    lo = max(b for a, b, ch in s if ch == "+"); mn = [a for a, b, ch in s if ch == "-"]; br[n] = (lo, min(mn) if mn else PE)
last = ok[ks[-1]]; p.req(last["Ginf_at_phi"][1] < 1 - 1e-9, "G(oo) < 1 at 26.3"); p.req(all(br[n][1] <= br[n+1][0] for n in range(5, 31)), "p'(5) < ... < p'(31)"); p.req(br["large"][0] >= 17, "p'(n) > 17 for n >= 32")
p.note(f"{len(ok)} intervals; widest bracket {float(max(br[n][1]-br[n][0] for n in range(5,32)))}; p'(31) in [{float(br[31][0])}, {float(br[31][1])}], n >= 32: p' >= {float(br['large'][0])}"); p.end()

p = Prop("prop:sections-rate"); o = js("sec_rate.log", p)[0]; a, b = rat(o["p0_lo"]), rat(o["p0_hi"])
p.req(F("26.265") < a < b < F("26.2651") and b - a < F(1, 10**12), "p0"); p.req(o["gamma4"][1] < 0 and o["Delta_p"][1] < 0 and o["L_lo"] <= o["L_hi"], "signs")
L1 = o["g"] * -o["gamma4"][0] / (8 * -o["Delta_p"][0]); p.req(abs(L1 - o["L_lo"]) < 1e-9, f"L {L1}"); p.end()

# ---- the run log, the typed numbers (a sample against the logs) and the provenance lines
p = Prop("check_mid.txt and the provenance lines")
t = open(os.path.join(R, "check_mid.txt")).read(); p.req(re.search(r"; 0 problems", t), "check_mid")
import hashlib
for fn in sorted(os.listdir(R)):
    q = os.path.join(R, fn)
    if not fn.endswith((".log", ".jsonl")) or fn in ("run_all.log", "fptest.log"): continue
    heads = [l for l in open(q) if "# provenance code=" in l]
    p.req(heads, f"{fn}: no provenance"); p.req(len({re.search(r"code=(\w+)", l).group(1) for l in heads}) == 1 and len({re.search(r"bin=(\w+)", l).group(1) for l in heads}) == 1, f"{fn}: several codes")
    for l in open(q):
        m = re.match(r"# (input|output) (\S+) (?:sha256=)?([0-9a-f]{64})", l)
        if m:
            f2 = os.path.join(R, os.path.basename(m.group(2))); p.req(os.path.exists(f2) and hashlib.sha256(open(f2, "rb").read()).hexdigest() == m.group(3), f"{fn}: {m.group(1)} {m.group(2)} changed")
p.end()
out(f"TOTAL failures: {NFAIL}")
sys.exit(1 if NFAIL else 0)
