"""Numbers quoted in the paper, recomputed from the logs in results/rig.

Writes paper/numbers.tex (macros used in the text) and checks that the numbers typed in the
text agree with the logs. Usage: python code/paper_numbers.py [--sources-only]
With --sources-only the logs are compared with the source files and with their recorded inputs and outputs, but not
with the binaries (see code/rig/check_all.py), so that the numbers can be checked without the binaries that ran.
"""
import json
import math
import os
import re
import sys
from collections import defaultdict
from fractions import Fraction

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results", "rig")
PAPER = os.path.join(ROOT, "paper")

# Every file of results/rig must have been written by the present code from the present inputs: the provenance line of
# each log, and every input and output hash it records, are compared with the files (code/rig/check_all.py, the last
# stage of run_all.sh). A log of other code is refused here, whatever it contains.
sys.path.insert(0, os.path.join(ROOT, "code", "rig"))
import check_all  # noqa: E402
_binaries = "--sources-only" not in sys.argv[1:]
_stale = [f"{n}: {'; '.join(b)}" for n in sorted(os.listdir(RES)) if os.path.isfile(os.path.join(RES, n))
          for b in [check_all.check_file(os.path.join(RES, n), _binaries)] if b]
assert not _stale, "results/rig holds files that do not match the present code and inputs:\n" + "\n".join(_stale)

# Every file of results/ read here must carry a provenance line, or be recorded by hash as an output of a log that
# carries one (check_all.check_file has just compared that hash); a file written without provenance is refused.
# Named exceptions: the wall-clock times *_time.txt (one line of zsh's `time`, written by run_all.sh; only the table
# of run times uses them) and EXPLORE, the floating-point explorations in results/ (numerical remarks of the text,
# outside the proofs).
_recorded = {l.split()[2] for n in os.listdir(RES) if os.path.isfile(os.path.join(RES, n))
             for ls in [check_all.prov_lines(os.path.join(RES, n))] if any(x.startswith(check_all.TAG) for x in ls)
             for l in ls if l.startswith("# output ")}
EXPLORE = ("explore_dlam.txt", "explore_secn.txt")


def admitted(path):
    """path, after checking that the file may be read (see above)"""
    name, where = os.path.basename(path), os.path.dirname(os.path.abspath(path))
    if where == os.path.abspath(RES):
        if re.fullmatch(r"\w+_time(_\w+)?\.txt", name):
            with open(path) as f:
                lines = f.read().splitlines()
            assert len(lines) == 1 and lines[0].endswith(" total"), f"{name}: not a time line"
        else:
            assert (any(l.startswith(check_all.TAG) for l in check_all.prov_lines(path)) or name in _recorded), \
                f"{name}: no provenance line, and no log records it as an output"
    else:
        assert where == os.path.abspath(os.path.join(ROOT, "results")) and name in EXPLORE, f"{path}: not admitted"
    return path


def read(name, records=False):
    """The data lines of a file of results/rig: without the lines that begin with "#" (provenance, input and output
    records, see code/rig/provenance.py) and without the lines of rejected runs, which carry " EXIT=<status>".
    With records=True the marked lines are kept: for the logs of JSON records, where a record that is not ok quotes
    the marked line of the run that failed and is needed to read the halving tree it belongs to."""
    with open(admitted(os.path.join(RES, name))) as f:
        return "".join(l for l in f if not l.startswith("#") and (records or " EXIT=" not in l))


def frac(s):
    return Fraction(4, 3) if s == "4/3" else Fraction(s)


def sci(x, digits=2):
    """x as m \\cdot 10^{e} in LaTeX, rounded down (x is a lower bound for a margin). x may be a printout with 4
    significant digits rounded to nearest: it is first lowered by half a unit in that place."""
    x = x * (1 - 5e-4)
    e = 0
    while x < 1:
        x *= 10
        e -= 1
    m = int(x * 10 ** digits) / 10 ** digits
    return f"{m:.{digits}f}\\cdot10^{{{e}}}"


def sci_up(x, digits=1):
    """x as m \\cdot 10^{e} in LaTeX, rounded up (x is an upper bound)."""
    e = 0
    while x < 1:
        x *= 10
        e -= 1
    m = math.ceil(x * 10 ** digits) / 10 ** digits
    return f"{m:.{digits}f}\\cdot10^{{{e}}}"


def seconds(txt):
    """wall-clock seconds from the output of zsh's time builtin"""
    m = re.search(r"([\d:.]+) total", txt)
    t = 0.0
    for part in m.group(1).split(":"):
        t = 60 * t + float(part)
    return t


def fmt_time(t):
    if t < 1:
        return "$<1$\\,s"
    if t < 90:
        return f"${t:.0f}$\\,s"
    if t < 5400:
        return f"${t / 60:.0f}$\\,min"
    return f"${t / 3600:.1f}$\\,h"


macros = {}
problems = []

# ---------------------------------------------------------------- Region I
ok = []
for line in read("rI_1.03_1.95.log").splitlines():
    m = re.match(r"RESULT q=\[([^,]+),([^\]]+)\] S=([\d.]+) via (\w) worst=([-\d.e+]+) OK", line)
    if m:
        ok.append((frac(m.group(1)), frac(m.group(2)), float(m.group(3)), m.group(4), float(m.group(5))))
ok.sort()
assert ok[0][0] == Fraction("1.03") and ok[-1][1] == Fraction("1.95")
assert all(ok[i][1] == ok[i + 1][0] for i in range(len(ok) - 1)), "Region I windows not contiguous"
macros["numRIwin"] = str(len(ok))
w = min(ok, key=lambda r: r[4])
macros["numRIworst"] = "$" + sci(w[4]) + "$"
fq = lambda x: "4/3" if x == Fraction(4, 3) else str(float(x))
macros["numRIworstwin"] = f"$[{fq(w[0])},{fq(w[1])}]$".replace("4/3", "\\frac43")
widths = sorted(set(float(b - a) for a, b, *_ in ok))
T = [r for r in ok if r[3] == "T"]
L = [r for r in ok if r[3] == "L"]
print(f"Region I: {len(ok)} windows, widths {widths}; T on [{float(T[0][0])}, {float(T[-1][1])}] max S {max(r[2] for r in T)};"
      f" L on [{float(L[0][0])}, {float(L[-1][1])}] max S {max(r[2] for r in L)};"
      f" S = 9/4 from q = {float(min(r[0] for r in L if all(x[2] == 2.25 for x in L if x[0] >= r[0])))}; worst {w}")

# ---------------------------------------------------------------- Region II
ok = []
for line in read("rII_1.03_1.95.log").splitlines():
    m = re.match(r"RESULT q0=(\S+) q1=(\S+) astar=(\S+) target=c\* alo=\S+ tau=\S+ cells=(\d+) fail=0 worst=(\S+) OK$",
                 line)
    if m:
        ok.append((frac(m.group(1)), frac(m.group(2)), float(m.group(3)), int(m.group(4)), float(m.group(5))))
ok.sort()
assert ok[0][0] == Fraction("1.03") and ok[-1][1] == Fraction("1.95")
assert all(ok[i][1] == ok[i + 1][0] for i in range(len(ok) - 1)), "Region II boxes not contiguous"
assert all((r[2] == 0.64) == (r[1] <= Fraction("1.37")) for r in ok)
macros["numRIIbox"] = str(len(ok))
w = min(ok, key=lambda r: r[4])
macros["numRIIworst"] = "$" + sci(w[4]) + "$"
widths = sorted(set(float(b - a) for a, b, *_ in ok))
macros["numRIIwmin"] = f"${min(widths):g}$"
macros["numRIIwmax"] = f"${max(widths):g}$"
macros["numRIIcells"] = str(sum(r[3] for r in ok))
print(f"Region II: {len(ok)} boxes, widths {widths}, cells {sum(r[3] for r in ok)}, worst {w}")

m = re.search(r"^RESULT q0=1 q1=1\.03 astar=0\.64 target=c\* alo=\S+ tau=\S+ cells=(\d+) fail=0 worst=(\S+) OK$",
              read("rII_rademacher_1_1.03.log"), re.M)
macros["numRadCells"] = m.group(1)
# q1_checks.py covers a_1 <= A1 = (1/sqrt2).lower() (128 bits, so A1 > 0.70710678118654752); the rest of a_1 <= 1/sqrt2
# is covered by this run of rII, which covers a_1 > alo: alo (a double printed with 17 significant digits, so within
# 1e-17 of the printed value) must be below A1
alo_rad = re.search(r" alo=(\S+) ", m.group(0)).group(1)
assert Fraction(alo_rad) + Fraction(5, 10 ** 17) < Fraction(70710678118654752, 10 ** 17), alo_rad
macros["numRadWorst"] = "$" + sci(float(m.group(2))) + "$"

# ---------------------------------------------------------------- extremal zone
lines = [l for l in read("ext_1.01_1.37.log").splitlines() if l.endswith("OK nth=16") or " OK nth=" in l]
boxes = []
for l in lines:
    m = re.match(r"RESULT q=\[([^,]+),([^\]]+)\] astar=\S+ target=c\* boxes=(\d+) fail=0 worst=\S+ OK nth=(\d+)$", l)
    # ext prints the box it certified with 17 significant digits, which give back its two doubles exactly
    boxes.append((Fraction(float(m.group(1))), Fraction(float(m.group(2))), int(m.group(3)), int(m.group(4))))
boxes.sort()
assert boxes[0][0] <= Fraction("1.01") and boxes[-1][1] >= Fraction("1.37")
assert all(boxes[i][1] >= boxes[i + 1][0] for i in range(len(boxes) - 1)), "extremal zone not contiguous"
# a failed run keeps its line, marked with its exit status (ext: 2), and the box is run again with nth = 64
with open(admitted(os.path.join(RES, "ext_1.01_1.37.log"))) as f:
    rejected = [l.rstrip("\n") for l in f if " EXIT=" in l or "FAILED" in l]
nfail16 = sum(1 for l in rejected if re.search(r" FAILED EXIT=2 nth=16$", l))
assert nfail16 == len(rejected)
assert all(b[3] in (16, 64) for b in boxes) and nfail16 == sum(1 for b in boxes if b[3] == 64)
macros["numExtRetry"] = str(nfail16)
assert nfail16 == 1, "the text says one box of exponents"
macros["numExtRetryWord"] = "one"
macros["numExtQ"] = str(len(boxes))
macros["numExtBoxes"] = str(sum(b[2] for b in boxes))
print(f"extremal zone: {len(boxes)} q-boxes, theta-box counts {sorted(set(b[3] for b in boxes))}, {sum(b[2] for b in boxes)} boxes")

# ---------------------------------------------------------------- thresholds in fixed dimension
boxes = []
for l in read("thr_ext_c2.log").splitlines():
    m = re.match(r"RESULT q=\[([^,]+),([^\]]+)\] astar=(\S+) target=c2 boxes=(\d+) fail=0 worst=\S+ OK nth=(\d+)", l)
    if m:
        boxes.append((Fraction(float(m.group(1))), Fraction(float(m.group(2))), float(m.group(3)), int(m.group(4))))
boxes.sort()
assert boxes[0][0] <= Fraction(4, 3) and boxes[-1][1] >= Fraction(134, 100), "threshold ext range"
assert all(boxes[i][1] >= boxes[i + 1][0] for i in range(len(boxes) - 1)), "threshold ext not contiguous"
assert all(b[2] <= 0.64 for b in boxes)
macros["numThrExtQ"] = str(len(boxes))
macros["numThrExtBoxes"] = str(sum(b[3] for b in boxes))
m = re.search(r"RESULT q0=4/3 q1=1.34 astar=0.64 target=c2 alo=(\S+) tau=\S+ cells=(\d+) fail=0 worst=(\S+) OK",
              read("thr_rII_c2.log"))
assert float(m.group(1)) <= 0.64
macros["numThrRIIcells"] = m.group(2)
m = re.search(r"RESULT q=4/3 smin=2.44140625 kappa=(\S+) theta>=(\S+) lambda=(\S+) w_inf>=(\S+) S=(\S+) "
              r"\(large-s bound w>=(\S+)\) grid=(\d+) min_w_on_grid>=\S+ at s=\S+ worst=(\S+) OK", read("thr_rIw.log"))
assert Fraction(2.44140625) == Fraction(1) / Fraction("0.64") ** 2
macros["numThrKappa"] = m.group(1)
macros["numThrLambda"] = m.group(3)
macros["numThrS"] = m.group(5)
macros["numThrLargeS"] = str(int((float(m.group(6)) - 5e-7) * 1e5) / 1e5)   # printed with 6 decimals, to nearest
macros["numThrGrid"] = m.group(7)
macros["numThrWorst"] = "$" + sci(float(m.group(8))) + "$"
assert float(macros["numThrLargeS"]) >= float(macros["numThrKappa"])
print(f"thresholds: ext {len(boxes)} q-boxes, rII {macros['numThrRIIcells']} cells, rIw {m.group(0)}")

# the constants of the threshold theorem, in ball arithmetic
from flint import arb
G34 = arb(3) / 4
G34 = G34.gamma()
th = 1 - 2 * G34 ** 4 / arb.pi() ** 2
Lc = 2 * th / (9 * (arb.pi() / 2 + arb(2).log() - 2))
kap = arb(macros["numThrKappa"])
checks = [
    ("theta_* = 0.54305", abs(th - arb("0.54305")) < arb("5e-6")),
    ("L = 0.4572...", (Lc > arb("0.4572")) and (Lc < arb("0.4573"))),
    ("kappa Gamma(3/4) >= 0.011", kap * G34 >= arb("0.011")),
    ("2^0.00375 log 2 <= 0.7", arb(2) ** arb("0.00375") * arb(2).log() <= arb("0.7")),
    ("2^(-1/4) 0.7 (9/800) <= 0.0067", arb(2) ** (arb(-1) / 4) * arb("0.7") * arb(9) / 800 <= arb("0.0067")),
    ("theta in the log", abs(th - arb(m.group(2))) < arb("1e-6")),
]
for name, good in checks:
    if not good:
        problems.append("threshold constant: " + name)
print(f"theta_* = {th.str(10)}, L = {Lc.str(10)}")

# ---------------------------------------------------------------- the diagonal against (e1+e2), q in [1.6, 2)
from decimal import Decimal
nboxes, worst, dtimes = 0, None, 0.0
ranges = [(3, 22), (23, 50), (51, 75), (76, 99)]
for a, b in ranges:
    boxes = []
    for l in read(f"diag_1.6_1.95_{a}_{b}.log").splitlines():
        m = re.match(r"RESULT q=\[([^,]+),([^\]]+)\] n=(\d+)\.\.(\d+) min_margin=(\S+) at n=(\d+) OK", l)
        if m:
            assert (int(m.group(3)), int(m.group(4))) == (a, b)
            boxes.append((Decimal(m.group(1)), Decimal(m.group(2)), float(m.group(5)), int(m.group(6))))
    boxes.sort()
    assert boxes[0][0] == Decimal("1.6") and boxes[-1][1] == Decimal("1.95"), f"diag sweep {a}..{b} range"
    assert all(boxes[i][1] == boxes[i + 1][0] for i in range(len(boxes) - 1)), f"diag sweep {a}..{b} not contiguous"
    assert all(x[2] > 0 for x in boxes)
    assert read(f"diag_sweep_{a}_{b}.txt").strip().endswith("OK")
    nboxes += len(boxes)
    w = min(boxes, key=lambda x: x[2])
    if worst is None or w[2] < worst[2]:
        worst = w
    dtimes += seconds(read(f"diag_time_{a}_{b}.txt"))
macros["numDiagBoxes"] = str(nboxes)
macros["numDiagWorst"] = "$" + sci(worst[2]) + "$"
assert worst[3] == 3 and worst[0] < Decimal("1.61")
# Koenig's condition on [1.6, 1.95] for n >= 100 (convex in q: check the endpoints)
kf = lambda q: Fraction(32, 15) / (q - Fraction(4, 3)) + Fraction(24, 5) / (2 - q)
assert kf(Fraction(8, 5)) == 20 and 99 < kf(Fraction(39, 20)) < 100 and ranges[-1][1] == 99
print(f"diagonal vs (e1+e2): {nboxes} boxes, worst {worst}")


# ---------------------------------------------------------------- the diagonal in every dimension, q in [1.9, 2)
import json
import math


def rdown(x, digits):
    """x rounded down to the given number of significant digits"""
    e = math.floor(math.log10(abs(x))) - digits + 1
    return math.floor(x / 10 ** e) * 10 ** e, max(-e, 0)


def rup(x, digits):
    e = math.floor(math.log10(abs(x))) - digits + 1
    return math.ceil(x / 10 ** e) * 10 ** e, max(-e, 0)


def fdown(x, digits):
    v, d = rdown(x, digits)
    return f"{v:.{d}f}"


def fup(x, digits):
    v, d = rup(x, digits)
    return f"{v:.{d}f}"


def arb_hi(txt):
    """upper end of a printed ball '[m +/- r]'"""
    m = re.match(r"\[([-\d.e+]+) \+/- ([\d.e+-]+)\]", txt)
    return float(m.group(1)) + float(m.group(2))


def arb_lo(txt):
    m = re.match(r"\[([-\d.e+]+) \+/- ([\d.e+-]+)\]", txt)
    return float(m.group(1)) - float(m.group(2))


cv = read("cvx_a.log")
assert "result: all boxes certified" in cv
cvx_box = [float(x) for x in re.findall(r"box \d+: min over s in \[2, 4096\] of s\^2.5 Q/eta >= ([\d.e+-]+)", cv)]
macros["numUnifBoxes"] = str(len(cvx_box))
J = json.load(open(admitted(os.path.join(RES, "cvx_a_cells.json"))))
assert len(J["cells"]) == len(cvx_box)
tol = Fraction(1, 10 ** 6)
I_LOC = (Fraction(12, 5), Fraction(9, 2))
glob, loc, large = [], [], []
for ib, cells in J["cells"].items():
    cl = cells[:-1]
    assert cells[-1][1] == "inf" and Fraction(cl[0][0]) == 2
    assert all(Fraction(cl[i][1]) == Fraction(cl[i + 1][0]) for i in range(len(cl) - 1)), "cvx cells not contiguous"
    assert Fraction(cl[-1][1]) == Fraction(cells[-1][0]), "cvx cells do not reach S0"
    assert all(Fraction(c[2]) > 0 for c in cl)
    glob.append(min(float(Fraction(c[0]) - tol) ** 2.5 * float(Fraction(c[2])) for c in cl))
    loc.append(min(float(Fraction(c[0]) - tol) ** 2.5 * float(Fraction(c[2])) for c in cl
                   if Fraction(c[1]) + tol >= I_LOC[0] and Fraction(c[0]) - tol <= I_LOC[1]))
    large.append(float(Fraction(cells[-1][2])))
mglob = min(min(glob), min(large))
mloc = min(loc)
macros["numCvxMin"] = fdown(mglob * (1 - 1e-12), 4)
macros["numCvxLoc"] = fdown(mloc * (1 - 1e-12), 4)
macros["numCvxLarge"] = fdown(min(large), 3)
macros["numCvxCF"] = fdown(2 / math.pi * float(macros["numCvxMin"]), 4)
macros["numCvxCI"] = fdown(2 / math.pi * float(macros["numCvxLoc"]), 4)
ib24 = [m for m in re.finditer(r"box (\d+): eta in \[([\d.]+), ([\d.]+)\]", cv)]
worst_box = glob.index(min(glob))
eta_a, eta_b = float(ib24[worst_box].group(2)), float(ib24[worst_box].group(3))
assert 0.0206 <= eta_a and eta_b <= 0.0259, (eta_a, eta_b)
print(f"uniform (a): {len(cvx_box)} boxes, min s^2.5 Q/eta {mglob:.6f} (box {worst_box}, eta in [{eta_a}, {eta_b}]),"
      f" local {mloc:.6f}, large s {min(large)}")

tg = read("tangent_b.log")
assert "result: all boxes certified" in tg
tan_box = [float(x) for x in re.findall(r"box [\d.]+: min over s in \[1, 2\] of Q_b/eta >= ([\d.e+-]+)", tg)]
# one minimum for each box of the cells file that the run wrote, and each at least the constant M_B of oddn.py
tan_cells = json.loads(read("tangent_b_cells.json"))
assert len(tan_box) == len(tan_cells["boxes"]) >= 26 and min(tan_box) >= 0.0246, (len(tan_box), min(tan_box))
macros["numTanMin"] = fdown(min(tan_box) - 1e-5, 3)
print(f"uniform (b): min Q_b/eta {min(tan_box)} over {len(tan_box)} boxes")

od = read("oddn.log")
assert "result: every odd n certified" in od and "FAIL" not in od
macros["numOddCells"] = re.search(r"cell data: (\d+) v-cells", od).group(1)
sm = re.search(r"smallest margins 3 lambda_n/\(eta c3 r_n\): (.*)", od).group(1)
marg = {int(m.group(1)): arb_lo(m.group(2)) for m in re.finditer(r"n=(\d+): (\[[^\]]+\])", sm)}
macros["numOddThree"] = fdown(marg[3], 2)
macros["numOddFive"] = fdown(marg[5], 2)
macros["numOddSeven"] = fdown(marg[7], 2)
c3a = arb_hi(re.search(r"c3\(n = 3, eps = 0.05\) <= (\[[^\]]+\])", od).group(1))
c3b = arb_hi(re.search(r"c3\(n = 3, eps = 0.3\) <= (\[[^\]]+\])", od).group(1))
macros["numCthreeA"] = fup(c3a, 4)
macros["numCthreeB"] = fup(c3b, 4)
macros["numOddKu"] = fup(arb_hi(re.search(r"c3\(n, eps = 0.05\) <= (\[[^\]]+\]) n\^5", od).group(1)), 4)
mus = [arb_hi(m.group(1)) for m in re.finditer(r"sup\|psi\| on psi<0 <= (\[[^\]]+\])", od)]
macros["numOddMu"] = fup(max(mus), 3)
r3 = [arb_hi(m.group(1)) for m in re.finditer(r"; n=3: r=(\[[^\]]+\])", od)]
e3 = [arb_hi(m.group(1)) for m in re.finditer(r"; n=3: r=\[[^\]]+\] eps=(\[[^\]]+\])", od)]
macros["numOddRthree"] = fup(max(r3), 3)
macros["numOddEpsThree"] = fup(max(e3), 3)
tails = [arb_lo(m.group(1)) for m in re.finditer(r"n >= 17: ok \(margin (\[[^\]]+\])\)", od)]
assert len(tails) == len(re.findall(r"^box ", od, re.M))
tv, _ = rdown(min(tails), 2)
ex = math.floor(math.log10(tv))
macros["numOddTail"] = f"${tv / 10 ** ex:.1f}\\cdot10^{{{ex}}}$"
print(f"uniform (c): margins {marg}, mu {max(mus)}, r3 {max(r3)}, eps3 {max(e3)}, tail {min(tails)}")

cu = read("consts_unif.log")
rows = []
for m in re.finditer(r"far j=(\d): U0 <= ([\d.]+), U1 <= ([\d.]+), W0 <= ([\d.]+), W1 <= ([\d.]+)", cu):
    rows.append(f"{m.group(1)} & {m.group(2)} & {m.group(3)} & {m.group(4)} & {m.group(5)} \\\\")
assert len(rows) == 4
macros["numFarTable"] = " ".join(rows)
m = re.search(r"theta'\(alpha\) in \[([\d.]+), ([\d.]+)\]", cu)
macros["numThetaLo"], macros["numThetaHi"] = m.group(1), m.group(2)
m = re.search(r"M <= ([\d.]+), C_r <= ([\d.]+)", cu)
macros["numNearM"], macros["numNearCr"] = m.group(1), m.group(2)

# ---------------------------------------------------------------- maximal sections in every dimension, r in (2, 5/2]
def tex_num(x):
    """'1.864E+4' -> '$1.864\\cdot10^{4}$', other decimal strings unchanged"""
    if "E" in x:
        m, e = x.split("E")
        return f"${m}\\cdot10^{{{int(e)}}}$"
    return x


cs = read("cvx_sec.log")
assert "result: all boxes certified" in cs
sec_box = [float(x) for x in re.findall(r"box \d+: min over s in \[2, 4096\] of s\^3.5 Qt/eta >= ([\d.e+-]+)", cs)]
macros["numSecBoxes"] = str(len(sec_box))
J = json.load(open(admitted(os.path.join(RES, "cvx_sec_cells.json"))))
assert len(J["cells"]) == len(sec_box) == 39
glob, loc, large = [], [], []
for ib, cells in J["cells"].items():
    cl = cells[:-1]
    assert cells[-1][1] == "inf" and Fraction(cl[0][0]) == 2
    assert all(Fraction(cl[i][1]) == Fraction(cl[i + 1][0]) for i in range(len(cl) - 1)), "cvx_sec cells not contiguous"
    assert Fraction(cl[-1][1]) == Fraction(cells[-1][0]), "cvx_sec cells do not reach S0"
    assert all(Fraction(c[2]) > 0 for c in cl)
    glob.append(min(float(Fraction(c[0]) - tol) ** 3.5 * float(Fraction(c[2])) for c in cl))
    loc.append(min(float(Fraction(c[0]) - tol) ** 3.5 * float(Fraction(c[2])) for c in cl
                   if Fraction(c[1]) + tol >= I_LOC[0] and Fraction(c[0]) - tol <= I_LOC[1]))
    large.append(float(Fraction(cells[-1][2])))
mglob = min(min(glob), min(large))
macros["numSecCvxMin"] = fdown(mglob * (1 - 1e-12), 3)
macros["numSecCvxLoc"] = fdown(min(loc) * (1 - 1e-12), 3)
macros["numSecCvxLarge"] = fdown(min(large), 3)
worst_box = glob.index(min(glob))
assert worst_box == len(sec_box) - 1, worst_box          # the text: eta close to 1/10
wc = J["cells"][str(worst_box)][:-1]
wcell = min(wc, key=lambda c: float(Fraction(c[0]) - tol) ** 3.5 * float(Fraction(c[2])))
assert 300 <= Fraction(wcell[0]) <= 500, wcell        # the text: for s between 300 and 500
at2 = min(float(Fraction(c[0]) - tol) ** 3.5 * float(Fraction(c[2])) for cells in J["cells"].values()
          for c in cells[:-1] if Fraction(c[0]) == 2)
macros["numSecCvxTwo"] = fdown(at2 * (1 - 1e-12), 3)
print(f"sections (a): {len(sec_box)} boxes, min s^3.5 Qt/eta {mglob:.6f} (box {worst_box}), local {min(loc):.6f}, "
      f"large s {min(large)}")

ts = read("tangent_sec_b.log")
assert "result: all boxes certified" in ts
tsec = [Fraction(x) for x in re.findall(r"box [\d.]+: min over s in \[5/4, 2\] of Qt_b/eta >= ([\d.e+-]+)", ts)]
assert len(tsec) >= 39
macros["numSecTanMin"] = fdown(float(min(tsec)) - 1e-6, 3)
print(f"sections (b): min Qt_b/eta {float(min(tsec))} over {len(tsec)} boxes")

osx = read("oddn_sec.log")
assert "result: every odd n certified" in osx and "FAIL" not in osx
assert arb_hi(re.search(r"l_3 - G >= (\[[^\]]+\])", osx).group(1)) <= float(min(tsec))
macros["numSecPif"] = fdown(arb_lo(re.search(r"Barthe: pi f\(0\) >= (\[[^\]]+\])", osx).group(1)), 3)
sm = re.search(r"smallest margins 3 lambda_n/\(eta c3 r_n\): (.*)", osx).group(1)
marg = {int(m.group(1)): arb_lo(m.group(2)) for m in re.finditer(r"n=(\d+): (\[[^\]]+\])", sm)}
macros["numSecOddThree"] = fdown(marg[3], 2)
macros["numSecOddFive"] = fdown(marg[5], 2)
macros["numSecOddSeven"] = fdown(marg[7], 2)
l3 = re.search(r"lambda_3/eta >= (\[[^\]]+\]|[\d.]+)", osx).group(1)
macros["numSecLamThree"] = fdown(arb_lo(l3) if l3.startswith("[") else float(l3), 3)
macros["numSecCthreeA"] = fup(arb_hi(re.search(r"c3\(n = 3, eps = 0.05\) <= (\[[^\]]+\])", osx).group(1)), 4)
macros["numSecOddKu"] = fup(arb_hi(re.search(r"c3\(n, eps = 0.05\) <= (\[[^\]]+\]) n\^6", osx).group(1)), 4)
mus = [arb_hi(m.group(1)) for m in re.finditer(r"sup\|psi\| on psi<0 <= (\[[^\]]+\])", osx)]
macros["numSecOddMu"] = fup(max(mus), 3)
r3 = [arb_hi(m.group(1)) for m in re.finditer(r"; n=3: r=(\[[^\]]+\])", osx)]
e3 = [arb_hi(m.group(1)) for m in re.finditer(r"; n=3: r=\[[^\]]+\] eps=(\[[^\]]+\])", osx)]
macros["numSecOddRthree"] = fup(max(r3), 3)
macros["numSecOddEpsThree"] = fup(max(e3), 3)
tails = [arb_lo(m.group(1)) for m in re.finditer(r"n >= 17: ok \(margin (\[[^\]]+\])\)", osx)]
assert len(tails) == len(re.findall(r"^box ", osx, re.M))
tv, _ = rdown(min(tails), 2)
ex = math.floor(math.log10(tv))
macros["numSecOddTail"] = f"${tv / 10 ** ex:.1f}\\cdot10^{{{ex}}}$" if ex != 0 else f"{tv:.1f}"
print(f"sections (c): margins {marg}, mu {max(mus)}, r3 {max(r3)}, eps3 {max(e3)}, tail {min(tails)}")

cx = read("consts_sec.log")
dec_c = {int(m.group(1)): m.group(2) for m in re.finditer(r"decay j=(\d): sup_eta \|d psi\^\(j\)/d eta\| <= ([\d.E+]+)", cx)}
rows = []
for m in re.finditer(r"far j=(\d): U0 <= ([\d.E+]+), W0 <= ([\d.E+]+), W1 <= ([\d.E+]+), X0 <= ([\d.E+]+), "
                     r"X1 <= ([\d.E+]+)", cx):
    j = int(m.group(1))
    rows.append(f"{j} & " + " & ".join(tex_num(m.group(i)) for i in range(2, 7)) + f" & {tex_num(dec_c[j])} \\\\")
assert len(rows) == 4
macros["numSecFarTable"] = " ".join(rows)
m = re.search(r"theta/eta in \[([\d.]+), ([\d.]+)\]", cx)
macros["numSecThetaLo"], macros["numSecThetaHi"] = m.group(1), m.group(2)
m = re.search(r"M <= ([\d.]+), C_r <= ([\d.]+)", cx)
macros["numSecNearCr"] = m.group(2)

# ---------------------------------------------------------------- dimension three
# (1) the zone near e12: one line per q-box [k/512, (k+1)/512], k = 686..972
ext3 = []
for l in read("ext3_1.34_1.9.log").splitlines():
    m = re.match(r"BOX (\d+) (\S+) (\S+) Nd=\S+ astar=(\S+) tried=\S+ RESULT q=\[\S+\] astar=\S+ target=d:\S+ "
                 r"kappa=\S+ boxes=(\d+) fail=0 .* OK$", l)
    assert m, "ext3 line not certified: " + l[:80]
    k = int(m.group(1))
    assert Fraction(m.group(2)) == Fraction(k, 512) and Fraction(m.group(3)) == Fraction(k + 1, 512)
    ext3.append((k, Fraction(m.group(4)), int(m.group(5))))
ext3.sort()
assert [e[0] for e in ext3] == list(range(686, 973)), "ext3 boxes not contiguous"
assert Fraction(686, 512) <= Fraction("1.34") and Fraction(973, 512) >= Fraction("1.9")
assert read("ext3_sweep_summary.txt").startswith("287 boxes covering [1.33984375, 1.900390625], 287 certified, 0 failed")
macros["numThreeExtQ"] = str(len(ext3))
macros["numThreeExtBoxes"] = str(sum(e[2] for e in ext3))
macros["numThreeAstarMax"] = str(float(max(e[1] for e in ext3)))
first = min(e[0] for e in ext3 if e[1] != Fraction("0.62"))
macros["numThreeAstarLow"] = f"{math.floor(1000 * first / 512) / 1000:.3f}"
astar3 = {e[0]: e[1] for e in ext3}
print(f"n=3 ext: {len(ext3)} q-boxes, {macros['numThreeExtBoxes']} boxes, astar 0.62 up to {float(Fraction(first, 512))},"
      f" max {macros['numThreeAstarMax']}")

# (2) the neighbourhood of d: alpha-boxes [k2/1024, (k2+2)/1024]
balls = [json.loads(l) for l in read("dball.log").splitlines()]
balls.sort(key=lambda o: o["k2"])
assert [o["k2"] for o in balls] == list(range(538, 662, 2)), "dball boxes"
assert all(o["ball"] and o["ball"]["G"] > 0 for o in balls)
s0s = [o["ball"]["s0"] for o in balls]
macros["numThreeBallQ"] = str(len(balls))
macros["numThreeSzeroMin"] = f"{min(s0s):.2f}"
macros["numThreeSzeroMax"] = f"{max(s0s):.2f}"
a0 = Fraction(10 ** 6, 1599192)   # alpha at q_0(3), approximately
bx = [o for o in balls if Fraction(o["k2"], 1024) <= a0 <= Fraction(o["k2"] + 2, 1024)]
macros["numThreeSzeroCross"] = f"{bx[0]['ball']['s0']:.2f}"
print(f"n=3 ball: {len(balls)} boxes, s0 in [{min(s0s)}, {max(s0s)}], min G {min(o['ball']['G'] for o in balls):.3e},"
      f" lam_lo min {min(o['lam'][0] for o in balls):.4f}; s0 by box: {s0s}")

# (3) caps
caps = []
for name in ("caps_1.34_1.546875.log", "caps_1.546875_1.9.log"):
    caps += [json.loads(l) for l in read(name).splitlines()]
good = [o for o in caps if not o["fails"]]
for k in range(686, 973):
    iv = sorted((Fraction(o["q"][0]), Fraction(o["q"][1])) for o in good if o["k"] == k)
    assert iv and iv[0][0] == Fraction(k, 512) and iv[-1][1] == Fraction(k + 1, 512), f"caps box {k}"
    assert all(iv[i][1] == iv[i + 1][0] for i in range(len(iv) - 1)), f"caps box {k} not contiguous"
    assert all(o["astar"] == float(astar3[k]) for o in good if o["k"] == k)
assert read("caps_sweep_summary_a.txt").startswith("106 boxes covering [1.33984375, 1.546875], 106 covered, 0 not")
assert read("caps_sweep_summary_b.txt").startswith("181 boxes covering [1.546875, 1.900390625], 181 covered, 0 not")
macros["numThreeCaps"] = str(sum(o["caps"] for o in good))
macros["numThreeCapsMax"] = str(max(o["caps"] for o in good))
macros["numThreeCapSplit"] = str(len({o["k"] for o in caps if o["fails"]}))
w = min(good, key=lambda o: o["worst"])
macros["numThreeCapWorst"] = "$" + sci(w["worst"]) + "$"
print(f"n=3 caps: {len(good)} intervals, {macros['numThreeCaps']} caps, max {macros['numThreeCapsMax']},"
      f" split {macros['numThreeCapSplit']}, worst {w['worst']:.3e} on {w['q']}")

# (4) the sign of h and the crossing
def chain(name, kind, a, b):
    bx = []
    for l in read(name).splitlines():
        m = re.match(kind + r" \[([\d.]+), ([\d.]+)\] N=\S+ c2=\S+ margin=(\S+) (OK|retry)$", l)
        assert m, l
        if m.group(4) == "OK":
            assert float(m.group(3)) > 0
            bx.append((Fraction(m.group(1)), Fraction(m.group(2))))
    bx.sort()
    assert bx[0][0] == Fraction(a) and bx[-1][1] == Fraction(b), name
    assert all(bx[i][1] == bx[i + 1][0] for i in range(len(bx) - 1)), name + " not contiguous"
    return len(bx)


macros["numThreeChainPos"] = str(chain("cross3_pos.log", "pos", "1.34", "1.599192"))
macros["numThreeChainNeg"] = str(chain("cross3_neg.log", "neg", "1.599193", "1.6"))
pts = {m.group(1): (Fraction(m.group(2)), Fraction(m.group(3)), m.group(4)) for m in
       re.finditer(r"h\(([\d.]+)\) in \[(\S+), (\S+)\]: (\w+)", read("cross3_points.txt"))}
assert pts["1.599192985"][2] == "positive" and pts["1.59919299"][2] == "negative"


def sig(x, up, d=3):
    """the positive fraction x rounded up or down to d significant digits, LaTeX"""
    x = Fraction(x)
    assert x > 0
    e = math.floor(math.log10(x))
    if x >= Fraction(10) ** (e + 1):
        e += 1
    elif x < Fraction(10) ** e:
        e -= 1
    m = x / Fraction(10) ** (e - d + 1)
    k = math.ceil(m) if up else math.floor(m)
    assert 10 ** (d - 1) <= k < 10 ** d
    return f"{k // 10 ** (d - 1)}.{k % 10 ** (d - 1):0{d - 1}d}\\cdot10^{{{e}}}"


# the printed enclosures are rounded outward to 5 digits; round them outward to 3 (used in math mode)
lo, hi = pts["1.599192985"][:2]
macros["numThreeHposLo"], macros["numThreeHposHi"] = sig(lo, False), sig(hi, True)
lo, hi = pts["1.59919299"][:2]
macros["numThreeHnegLo"], macros["numThreeHnegHi"] = "-" + sig(-lo, True), "-" + sig(-hi, False)
cr = read("crossing.log")
m = re.search(r"I0' in \[(\S+), (\S+)\]", cr)
macros["numThreeIpLo"], macros["numThreeIpHi"] = fdown(float(m.group(1)), 3), fup(float(m.group(2)), 3)
m = re.search(r"h'\(alpha\) in \[(\S+), (\S+)\]  \(> 0\)", cr)
assert float(m.group(1)) > 0
macros["numThreeHpLo"], macros["numThreeHpHi"] = fdown(float(m.group(1)), 3), fup(float(m.group(2)), 3)
print(f"n=3 crossing: chains {macros['numThreeChainPos']} + {macros['numThreeChainNeg']}, points {pts}, {m.group(0)}")

# ---------------------------------------------------------------- dimension four
# (1) the zone near e12: one line per q-box [k/512, (k+1)/512], k = 685..972
ext4 = []
for l in read("ext4_1.338_1.9.log").splitlines():
    m = re.match(r"BOX (\d+) (\S+) (\S+) Nd=\S+ astar=(\S+) tried=\S+ RESULT q=\[\S+\] astar=\S+ target=d:\S+ "
                 r"kappa=\S+ nchi=(\d+) boxes=(\d+) fail=0 .* OK$", l)
    assert m, "ext4 line not certified: " + l[:80]
    k = int(m.group(1))
    assert Fraction(m.group(2)) == Fraction(k, 512) and Fraction(m.group(3)) == Fraction(k + 1, 512)
    ext4.append((k, Fraction(m.group(4)), int(m.group(6)), int(m.group(5))))
ext4.sort()
assert [e[0] for e in ext4] == list(range(685, 973)), "ext4 boxes not contiguous"
assert Fraction(685, 512) <= Fraction("1.338") and Fraction(973, 512) >= Fraction("1.9")
assert read("ext4_summary.txt").startswith("288 boxes covering [1.337890625, 1.900390625], 288 certified, 0 failed")
macros["numFourExtQ"] = str(len(ext4))
macros["numFourExtBoxes"] = str(sum(e[2] for e in ext4))
macros["numFourAstarMax"] = str(float(max(e[1] for e in ext4)))
first = min(e[0] for e in ext4 if e[1] != Fraction("0.62"))
macros["numFourAstarLow"] = f"{math.floor(1000 * first / 512) / 1000:.3f}"
astar4 = {e[0]: e[1] for e in ext4}
print(f"n=4 ext: {len(ext4)} q-boxes, {macros['numFourExtBoxes']} boxes, astar 0.62 up to {float(Fraction(first, 512))},"
      f" max {macros['numFourAstarMax']}, nchi 128 on {sum(e[3] == 128 for e in ext4)} boxes")

# (2) the neighbourhood of d_4: alpha-boxes [k2/1024, (k2+2)/1024], k2 = 538..726
balls4 = [json.loads(l) for l in read("dball4.log").splitlines()]
balls4.sort(key=lambda o: o["k2"])
assert [o["k2"] for o in balls4] == list(range(538, 728, 2)), "dball4 boxes"
assert all(o["ball"] and o["ball"]["G"] > 0 and o["lam"][0] > 0 for o in balls4)
assert all(o["omega"] == ("pi/8" if o["k2"] + 2 <= 664 else "pi/10") for o in balls4)
s0s4 = [o["ball"]["s0"] for o in balls4]
macros["numFourBallQ"] = str(len(balls4))
macros["numFourSzeroMin"] = f"{min(s0s4):.2f}"
macros["numFourSzeroMax"] = f"{max(s0s4):.2f}"
a04 = Fraction(10 ** 7, 14634914)   # alpha at q_0(4), approximately
bx = [o for o in balls4 if Fraction(o["k2"], 1024) <= a04 <= Fraction(o["k2"] + 2, 1024)]
macros["numFourSzeroCross"] = f"{bx[0]['ball']['s0']:.2f}"
ntmax = max(o["ball"]["nt"] for o in balls4)
macros["numFourCfourTerms"] = str(math.ceil(ntmax / 1000) * 1000)
print(f"n=4 ball: {len(balls4)} boxes, s0 in [{min(s0s4)}, {max(s0s4)}], min G {min(o['ball']['G'] for o in balls4):.3e},"
      f" lam_lo min {min(o['lam'][0] for o in balls4):.4f}, C4 sum terms <= {ntmax}; s0 by box: {s0s4}")

# (3) tetrahedra: one line per q-box (subintervals of exponents are handled inside the cover)
# (run in five parts: boxes 685..819, 820..873, 874..899, 900..915, 916..972)
TETPARTS = {"a": "135 boxes covering [1.337890625, 1.6015625], 135 covered, 0 not",
            "b": "54 boxes covering [1.6015625, 1.70703125], 54 covered, 0 not",
            "c": "26 boxes covering [1.70703125, 1.7578125], 26 covered, 0 not",
            "d": "16 boxes covering [1.7578125, 1.7890625], 16 covered, 0 not",
            "e": "57 boxes covering [1.7890625, 1.900390625], 57 covered, 0 not"}
tets = [json.loads(l) for x in TETPARTS for l in read(f"tet4_{x}.log").splitlines()]
assert sorted(o["k"] for o in tets) == list(range(685, 973)), "tet4 boxes"
for o in tets:
    k = o["k"]
    assert not o["fails"] and o["q"] == [f"{float(Fraction(k, 512)):.12f}".rstrip("0"),
                                         f"{float(Fraction(k + 1, 512)):.12f}".rstrip("0")], f"tet box {k}"
    assert o["astar"] == float(astar4[k])
for x, summ in TETPARTS.items():
    assert read(f"tet4_summary_{x}.txt").startswith(summ), "tet4 part " + x
tk = {o["k"]: o["tets"] for o in tets}
avg = lambda ks: sum(tk[k] for k in ks) / len(ks)
# "peaks near q = 1.338 and near q_0(4), and grows towards q = 1.9"
assert max(tk[k] for k in range(685, 690)) > 3 * avg(range(697, 733))
assert max(tk[k] for k in range(745, 755)) > 3 * avg(range(757, 781))
assert avg(range(961, 973)) == max(avg(range(k, k + 12)) for k in range(685, 962))
macros["numFourTets"] = str(sum(o["tets"] for o in tets))
macros["numFourTetsMax"] = str(max(o["tets"] for o in tets))
macros["numFourGrads"] = str(sum(o["grads"] for o in tets))
macros["numFourQsplit"] = str(sum(o["qsplit"] for o in tets))
w = min(tets, key=lambda o: o["worst"])
macros["numFourTetWorst"] = "$" + sci(w["worst"]) + "$"
print(f"n=4 tetrahedra: {macros['numFourTets']} tetrahedra, max {macros['numFourTetsMax']}, {macros['numFourGrads']}"
      f" gradients, {sum(o['tested'] for o in tets)} tested, {macros['numFourQsplit']} q-halvings on"
      f" {sum(o['qsplit'] > 0 for o in tets)} boxes, worst {w['worst']:.3e} on {w['q']},"
      f" depth <= {max(o['depth'] for o in tets)}, q-depth <= {max(o['qdepth'] for o in tets)}")

# (4) the sign of h and the crossing
macros["numFourChainPos"] = str(chain("cross4_pos.log", "pos", "1.09", "1.463491"))
macros["numFourChainNeg"] = str(chain("cross4_neg.log", "neg", "1.463492", "1.6"))
pts4 = {m.group(1): (Fraction(m.group(2)), Fraction(m.group(3)), m.group(4)) for m in
        re.finditer(r"h\(([\d.]+)\) in \[(\S+), (\S+)\]: (\w+)", read("cross4_points.txt"))}
assert pts4["1.463491398"][2] == "positive" and pts4["1.463491399"][2] == "negative"
lo, hi = pts4["1.463491398"][:2]
macros["numFourHposLo"], macros["numFourHposHi"] = sig(lo, False), sig(hi, True)
lo, hi = pts4["1.463491399"][:2]
macros["numFourHnegLo"], macros["numFourHnegHi"] = "-" + sig(-lo, True), "-" + sig(-hi, False)
cr4 = read("crossing4.log")
m = re.search(r"I0' in \[(\S+), (\S+)\]", cr4)
macros["numFourIpLo"], macros["numFourIpHi"] = fdown(float(m.group(1)), 3), fup(float(m.group(2)), 3)
m = re.search(r"h'\(alpha\) in \[(\S+), (\S+)\]  \(> 0\)", cr4)
assert float(m.group(1)) > 0
macros["numFourHpLo"], macros["numFourHpHi"] = fdown(float(m.group(1)), 3), fup(float(m.group(2)), 3)
h1, h2 = pts4["1.463491"], pts4["1.463492"]
slope4 = ((h2[0] + h2[1]) / 2 - (h1[0] + h1[1]) / 2) / 1e-6
macros["numFourSlope"] = f"{-slope4:.3f}"
print(f"n=4 crossing: chains {macros['numFourChainPos']} + {macros['numFourChainNeg']}, points {pts4}, {m.group(0)},"
      f" slope {slope4:.4f}")

# ---------------------------------------------------------------- dimension five
# (1) the zone near e12: one line per q-box [k/512, (k+1)/512], k = 684..972
ext5 = []
for l in read("ext5_1.336_1.9.log").splitlines():
    m = re.match(r"BOX (\d+) (\S+) (\S+) Nd=(\S+) astar=(\S+) tried=(\S+) RESULT q=\[\S+\] astar=\S+ target=d:(\S+) "
                 r"kappa=\S+ boxes=(\d+) fail=0 .* OK$", l)
    assert m, "ext5 line not certified: " + l[:80]
    k = int(m.group(1))
    assert Fraction(m.group(2)) == Fraction(k, 512) and Fraction(m.group(3)) == Fraction(k + 1, 512)
    assert m.group(4) == m.group(7) and m.group(6).split(",")[-1].split("/")[0] == m.group(5)
    ext5.append((k, Fraction(m.group(5)), int(m.group(8)), int(m.group(6).split(",")[-1].split("/")[1]), m.group(4)))
ext5.sort()
assert [e[0] for e in ext5] == list(range(684, 973)), "ext5 boxes not contiguous"
assert Fraction(684, 512) <= Fraction("1.336") and Fraction("1.336") < Fraction(4, 3) + Fraction(1, 250)
assert read("ext5_summary.txt").startswith("289 boxes covering [1.3359375, 1.900390625], 289 certified, 0 failed")
macros["numFiveExtQ"] = str(len(ext5))
macros["numFiveExtBoxes"] = str(sum(e[2] for e in ext5))
macros["numFiveAstarMax"] = str(float(max(e[1] for e in ext5)))
first = min(e[0] for e in ext5 if e[1] != Fraction("0.62"))
macros["numFiveAstarLow"] = f"{math.floor(1000 * first / 512) / 1000:.3f}"
astar5 = {e[0]: e[1] for e in ext5}
nd5 = {e[0]: e[4] for e in ext5}
assert {e[3] for e in ext5} <= {16, 64}
print(f"n=5 ext: {len(ext5)} q-boxes, {macros['numFiveExtBoxes']} boxes, astar 0.62 up to {float(Fraction(first, 512))},"
      f" max {macros['numFiveAstarMax']}, 64 angles on {sum(e[3] == 64 for e in ext5)} boxes")

# (2) the neighbourhood of d_5: alpha-boxes [k2/1024, (k2+2)/1024], k2 = 538..726
balls5 = [json.loads(l) for l in read("dball5.log").splitlines()]
balls5.sort(key=lambda o: o["k2"])
assert [o["k2"] for o in balls5] == list(range(538, 728, 2)), "dball5 boxes"
assert all(o["ball"] and o["ball"]["G"] > 0 and o["lam"][0] > 0 for o in balls5)
assert all(o["omega"] == ("pi/8" if o["k2"] + 2 <= 664 else "pi/10") for o in balls5)
s0s5 = [o["ball"]["s0"] for o in balls5]
macros["numFiveBallQ"] = str(len(balls5))
macros["numFiveSzeroMin"] = f"{min(s0s5):.2f}"
macros["numFiveSzeroMax"] = f"{max(s0s5):.2f}"
a05 = Fraction(10 ** 9, 1455041143)   # alpha at q_0(5), approximately
bx = [o for o in balls5 if Fraction(o["k2"], 1024) <= a05 <= Fraction(o["k2"] + 2, 1024)]
macros["numFiveSzeroCross"] = f"{bx[0]['ball']['s0']:.2f}"
high = [o["ball"]["s0"] for o in balls5 if Fraction(o["k2"], 1024) <= Fraction(512, 820)]
macros["numFiveSzeroHigh"] = f"{min(high):.2f}"
ntmax = max(o["ball"]["nt"] for o in balls5)
macros["numFiveCfourTerms"] = str(math.ceil(ntmax / 1000) * 1000)
print(f"n=5 ball: {len(balls5)} boxes, s0 in [{min(s0s5)}, {max(s0s5)}], >= {min(high)} above q1,"
      f" min G {min(o['ball']['G'] for o in balls5):.3e}, lam_lo min {min(o['lam'][0] for o in balls5):.4f},"
      f" C4 sum terms <= {ntmax}")

# (3) simplices for k = 684..819 (two parts)
SIMPPARTS = {"a": "76 boxes covering [1.3359375, 1.484375], 76 covered, 0 not",
             "b": "60 boxes covering [1.484375, 1.6015625], 60 covered, 0 not"}
simps = [json.loads(l) for x in SIMPPARTS for l in read(f"simp5_{x}.log").splitlines()]
assert sorted(o["k"] for o in simps) == list(range(684, 820)), "simp5 boxes"
for o in simps:
    k = o["k"]
    assert not o["fails"] and o["q"] == [f"{float(Fraction(k, 512)):.12f}".rstrip("0"),
                                         f"{float(Fraction(k + 1, 512)):.12f}".rstrip("0")], f"simp box {k}"
    assert o["astar"] == float(astar5[k])
for x, summ in SIMPPARTS.items():
    assert read(f"simp5_summary_{x}.txt").startswith(summ), "simp5 part " + x
macros["numFiveSimps"] = str(sum(o["simplices"] for o in simps))
macros["numFiveSimpsMax"] = str(max(o["simplices"] for o in simps))
macros["numFiveGrads"] = str(sum(o["grads"] for o in simps))
macros["numFiveQsplit"] = str(sum(o["qsplit"] for o in simps))
w = min(simps, key=lambda o: o["worst"])
macros["numFiveSimpWorst"] = "$" + sci(w["worst"]) + "$"
print(f"n=5 simplices: {macros['numFiveSimps']} simplices, max {macros['numFiveSimpsMax']}, {macros['numFiveGrads']}"
      f" gradients, {sum(o['tested'] for o in simps)} tested, {macros['numFiveQsplit']} q-halvings,"
      f" worst {w['worst']:.3e} on {w['q']}, depth <= {max(o['depth'] for o in simps)}")

# (4) above q1 = 820/512: rII in dimension 5 (one line per q-box, k = 820..972) and the route chains
rii5 = {}
for l in read("rII5.log").splitlines():
    m = re.match(r"BOX (\d+) (\S+) (\S+) Nd=(\S+) astar=(\S+) alo=(\S+) mu=(\S+) tried=\S+ RESULT q0=(\d+)/512 "
                 r"q1=(\d+)/512 astar=\S+ target=d:(\S+) alo=\S+ tau=\S+ n=5 mu=(\S+) cells=\d+ fail=0 worst=\S+ OK$", l)
    assert m, "rII5 line not certified: " + l[:80]
    k = int(m.group(1))
    assert int(m.group(8)) == k and int(m.group(9)) == k + 1 and m.group(4) == m.group(10) == nd5[k]
    assert Fraction(m.group(5)) == astar5[k] and m.group(7) == m.group(11)
    rii5[k] = (Fraction(m.group(6)), m.group(7))
assert sorted(rii5) == list(range(820, 973)), "rII5 boxes"
assert read("rII5_summary.txt").splitlines()[-1].startswith("153 boxes covering [1.6015625, 1.900390625], 153 certified")
alos = [rii5[k][0] for k in range(820, 973)]
macros["numFiveAhatLow"] = str(float(min(alos)))
lowq = min(k for k in range(820, 973) if rii5[k][0] != min(alos))
macros["numFiveAhatLowQ"] = f"{math.floor(1000 * lowq / 512) / 1000:.3f}"
macros["numFiveAhatMax"] = str(float(max(alos)))
print(f"n=5 rII: alo {min(alos)} up to {float(Fraction(lowq, 512))}, max {max(alos)};"
      f" mu used {sorted(set(v[1] for v in rii5.values()))}")

# the route chains: one JSON line per exponent p_i; the chains (one per worker) cover [820/512, 19/10]
balls5a = sorted((Fraction(o["alpha"][0]), Fraction(o["alpha"][1]), o["ball"]["s0"]) for o in balls5)
steps = []
for l in read("route5.log").splitlines():
    o = json.loads(l)
    assert "error" not in o, "route5 step failed: " + l[:120]
    q, q2 = Fraction(o["q"]), Fraction(o["q2"])
    m = re.fullmatch(r"RESULT q=(\S+) A=(\S+) s0=(\d+)/(\d+) c=(\S+) F5=\S+ sig=\[\S+,(\S+)\] .* Nallow=(\S+) OK",
                     o["route"])
    assert m and Fraction(m.group(1)) == q and m.group(2) == o["A"] and float(m.group(6)) < 0, l[:120]
    s0 = Fraction(int(m.group(3)), int(m.group(4)))
    assert float(m.group(7)) == float(o["Nallow"]) and o["margin"] > 0 and q < q2
    assert Fraction(o["Nallow"]) > Fraction(o["Nplus"]), f"route margin at {o['q']}"
    # A is at least the alo of every q-box meeting [q, q2], and the caps of radius >= s0 cover [1/q2, 1/q]
    k = math.floor(q * 512)
    assert q2 <= Fraction(k + 2, 512) and q2 * 2 ** 16 == int(q2 * 2 ** 16)
    for j in (k, k + 1):
        if Fraction(j, 512) < q2:
            assert rii5[j][0] <= Fraction(o["A"]), f"route A at {o['q']}"
    meet = [b for b in balls5a if b[0] <= 1 / q and b[1] >= 1 / q2]
    pos = 1 / q2
    for b in meet:
        if b[0] <= pos:
            pos = max(pos, b[1])
    assert pos >= 1 / q and all(s0 <= Fraction(b[2]) and s0 <= Fraction(repr(b[2])) for b in meet), f"s0 at {o['q']}"
    steps.append((q, q2, float(m.group(5)), o["margin"]))
steps.sort()
# the chains end at their first step that reaches 19/10 (step (d) of route5 needs q <= 19/10)
assert steps[0][0] == Fraction(820, 512) and steps[-1][0] < Fraction(19, 10) <= steps[-1][1], "route range"
assert all(steps[i][1] == steps[i + 1][0] for i in range(len(steps) - 1)), "route chain not contiguous"
# sec-five.tex: the certification is applied only at p_0, ..., p_{m-1} <= 1.9, and 1.9 < p_m <= 973/512
assert all(s[0] <= Fraction(19, 10) for s in steps), "route exponent above 19/10"
assert Fraction(19, 10) < steps[-1][1] <= Fraction(973, 512), "route end"
macros["numFiveRouteEnd"] = f"\\frac{{{steps[-1][1].numerator}}}{{{steps[-1][1].denominator}}}"
m = re.search(r" (\d+) of (\d+) parts covered$", read("route5_summary.txt").splitlines()[-1])
assert m and m.group(1) == m.group(2)      # the parts are the driver's split of the route among its workers
macros["numFiveRouteParts"] = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight"}[int(m.group(2))]
macros["numFiveRouteN"] = str(len(steps))
macros["numFiveRouteWorst"] = "$" + sci(min(s[3] for s in steps)) + "$"
macros["numFiveRouteCmin"] = fdown(min(s[2] for s in steps), 3)
macros["numFiveRouteCmax"] = fup(max(s[2] for s in steps), 3)
w = min(steps, key=lambda s: s[3])
assert w[0] > Fraction("1.89"), "sec-five.tex says that the smallest route margin occurs near q = 1.9"
print(f"n=5 route: {len(steps)} exponents, c in [{min(s[2] for s in steps)}, {max(s[2] for s in steps)}],"
      f" worst margin {w[3]:.3e} at q = {float(w[0])}")

# (5) the sign of D and the crossing
macros["numFiveChainPos"] = str(chain("cross5_pos.log", "pos", "1.32", "1.455041"))
macros["numFiveChainNeg"] = str(chain("cross5_neg.log", "neg", "1.455042", "1.6"))
pts5 = {m.group(1): (Fraction(m.group(2)), Fraction(m.group(3)), m.group(4)) for m in
        re.finditer(r"h\(([\d.]+)\) in \[(\S+), (\S+)\]: (\w+)", read("cross5_points.txt"))}
assert pts5["1.455041143"][2] == "positive" and pts5["1.455041144"][2] == "negative"
lo, hi = pts5["1.455041143"][:2]
macros["numFiveHposLo"], macros["numFiveHposHi"] = sig(lo, False), sig(hi, True)
lo, hi = pts5["1.455041144"][:2]
macros["numFiveHnegLo"], macros["numFiveHnegHi"] = "-" + sig(-lo, True), "-" + sig(-hi, False)
cr5 = read("crossing5.log")
m = re.search(r"I0' in \[(\S+), (\S+)\]", cr5)
macros["numFiveIpLo"], macros["numFiveIpHi"] = fdown(float(m.group(1)), 3), fup(float(m.group(2)), 3)
m = re.search(r"h'\(alpha\) in \[(\S+), (\S+)\]  \(> 0\)", cr5)
assert float(m.group(1)) > 0
macros["numFiveHpLo"], macros["numFiveHpHi"] = fdown(float(m.group(1)), 3), fup(float(m.group(2)), 3)
h1, h2 = pts5["1.455041"], pts5["1.455042"]
slope5 = ((h2[0] + h2[1]) / 2 - (h1[0] + h1[1]) / 2) / 1e-6
macros["numFiveSlope"] = f"{-slope5:.3f}"
print(f"n=5 crossing: chains {macros['numFiveChainPos']} + {macros['numFiveChainNeg']}, points {pts5}, {m.group(0)},"
      f" slope {slope5:.4f}")

# ---------------------------------------------------------------- large n (sec-large.tex)
rS = [l for l in read("rS_26.log").splitlines() if l.startswith("RESULT")]
assert rS and all(l.endswith(" OK") and " N0=26 s1=20 vc=1.3 " in l for l in rS), "rS"
assert re.match(r"\d+ initial windows, (\d+) certified windows, 0 failed, contiguous=True, range \[4/3, 19/10\]",
                read("rS_summary.txt"))
assert int(re.match(r"\d+ initial windows, (\d+)", read("rS_summary.txt")).group(1)) == len(rS)
lnj = [json.loads(l) for l in read("largeN_26.json").splitlines()]
assert len(lnj) == len(rS) and all(o["ok"] and o["D_ok"] for o in lnj), "largeN convexity / odd n"
assert [o["q"] for o in lnj] == [list(re.match(r"RESULT q=\[(\S+),(\S+)\]", l).groups()) for l in rS]
crs = [o for o in lnj if "E_ok" in o]
assert all(o["E_ok"] for o in crs), "largeN crossing"
assert frac(crs[0]["q"][0]) == Fraction(4, 3) and frac(crs[-1]["q"][1]) >= Fraction(4, 3) + Fraction(32, 15 * 26 - 216)
summ = read("largeN_summary.txt")
assert f"{len(rS)} windows covering [4/3, 19/10] (contiguous=True); rS failures 0; convexity failures 0;" \
       f" odd-n failures 0; crossing windows {len(crs)}, failures 0" in summ
macros["numLargeN"] = "26"
macros["numLargeSone"] = "20"
macros["numLargeVc"] = "1.3"
macros["numLargeEps"] = "0.1"
assert 'NODD, EPS = 27, "0.1"' in open(os.path.join(ROOT, "code", "rig", "largeN.py")).read()
macros["numLargeWin"] = str(len(rS))
macros["numLargeKappaMin"] = fdown(min(o["kappa"] for o in lnj), 3)
macros["numLargeCmin"] = fdown(min(o["c"] for o in lnj), 3)
# the constant CL of rT.c (used for n >= 20) is below every c(q); rT also checks this itself at start-up
m = re.search(r"^#define CL (\S+)", open(os.path.join(ROOT, "code", "rig", "rT.c")).read(), re.M)
assert Fraction(m.group(1)) <= min(Fraction(repr(o["c"])) for o in lnj) * (1 - Fraction(1, 10 ** 15)), "CL of rT.c"
macros["numLargeSecMin"] = sci(min(o["msec"] for o in lnj))
msm = min(lnj, key=lambda o: o["msec"])
macros["numLargeSecMinQ"] = f"{float(frac(msm['q'][0])):.2f}"
dmax = max(lnj, key=lambda o: o["delta"])
assert dmax["q"][0] == "4/3"
macros["numLargeDeltaMax"] = "$" + sci_up(dmax["delta"]) + "$"
om = min(lnj, key=lambda o: o["D_margin"])
assert om["q"][0] == "4/3" and abs(om["D_margin"] - om["c"] / om["H"]) < 1e-6 * om["D_margin"]
macros["numLargeOddMargin"] = fdown(om["D_margin"], 2)
# the inequality n (2 delta_n / c)^{1/2} <= eps, at n = N_0 + 1 = 27 (largeN.py checks it in ball arithmetic; the
# file has c rounded down and delta rounded up): its ratio is the smallest of the five, and smallest at q = 4/3
d3 = {o["q"][0]: 0.1 / (27 * math.sqrt(2 * o["delta"] / o["c"])) for o in lnj}
assert min(d3, key=d3.get) == "4/3" and 1 < d3["4/3"] < om["D_margin"]
assert all(o["c"] / (2 * 27 ** 2) / o["delta"] > om["D_margin"] and o["msec"] / 20 / o["delta"] > om["D_margin"] for o in lnj)
macros["numLargeOddEpsMargin"] = fdown(d3["4/3"] * (1 - 1e-9), 2)
macros["numLargeCrossRatio"] = fdown(min(o["ratio"] for o in crs), 2)
macros["numLargeCrossWin"] = str(len(crs))
assert frac(crs[-1]["q"][1]) == Fraction(391, 256)
macros["numLargeGammaMin"] = fdown(min(o["gamma"] for o in crs), 2)
macros["numLargeCrossCmax"] = fup(max(o["C"] for o in crs), 2)
boxes = []
for l in read("large_26.log").splitlines():
    m = re.match(r"BOX (\d+) (\S+) (\S+) Nd=\S+ astar=(\S+) tried=\S+ RESULT .* OK \| RESULT .* OK$", l)
    assert m, "large box not certified: " + l[:80]
    boxes.append((int(m.group(1)), frac(m.group(2)), frac(m.group(3)), Fraction(m.group(4))))
boxes.sort()
assert boxes[0][1] == Fraction(4, 3) and boxes[-1][2] >= Fraction(19, 10)
assert all(boxes[i][2] == boxes[i + 1][1] for i in range(len(boxes) - 1)), "large boxes not contiguous"
assert read("large_summary.txt").startswith(f"{len(boxes)} boxes covering [4/3, {boxes[-1][2]}], {len(boxes)} covered,"
                                            f" 0 not covered")
macros["numLargeBoxes"] = str(len(boxes))
first = min(b[1] for b in boxes if b[3] != Fraction("0.64"))
macros["numLargeAstarLow"] = f"{math.floor(1000 * first) / 1000:.3f}"
macros["numLargeAstarMax"] = str(float(max(b[3] for b in boxes)))
print(f"large n: {len(rS)} windows, min kappa {macros['numLargeKappaMin']}, min c {macros['numLargeCmin']},"
      f" min msec {min(o['msec'] for o in lnj):.3e}, max delta {dmax['delta']:.3e} on {dmax['q']}, odd margin"
      f" {om['D_margin']:.3f} on {om['q']}, crossing {len(crs)} windows ratio >= {macros['numLargeCrossRatio']},"
      f" gamma >= {macros['numLargeGammaMin']}, C <= {macros['numLargeCrossCmax']}; {len(boxes)} far boxes, astar 0.64"
      f" up to {float(first)}, max {macros['numLargeAstarMax']}")

# ---------------------------------------------------------------- times
macros["numTimeRI"] = fmt_time(seconds(read("rI_time.txt")))
macros["numTimeRII"] = fmt_time(seconds(read("rII_time.txt")))
macros["numTimeRad"] = fmt_time(seconds(read("rad_time.txt")))
macros["numTimeExt"] = fmt_time(seconds(read("ext_time.txt")))
macros["numTimeNg"] = fmt_time(seconds(read("ng_time.txt")))
macros["numTimeQone"] = fmt_time(seconds(read("q1_time.txt")))
macros["numTimeThrExt"] = fmt_time(seconds(read("thr_ext_time.txt")))
macros["numTimeThrRII"] = fmt_time(seconds(read("thr_rII_time.txt")))
macros["numTimeThrRIw"] = fmt_time(seconds(read("thr_rIw_time.txt")))
macros["numTimeDiag"] = fmt_time(dtimes)
macros["numTimeSecRate"] = fmt_time(seconds(read("sec_rate_time.txt")))
macros["numTimeCvx"] = fmt_time(seconds(read("cvx_a_time.txt")))
macros["numTimeTan"] = fmt_time(seconds(read("tangent_b_time.txt")))
macros["numTimeOdd"] = fmt_time(seconds(read("oddn_time.txt")))
macros["numTimeCvxSec"] = fmt_time(seconds(read("cvx_sec_time.txt")))
macros["numTimeTanSec"] = fmt_time(seconds(read("tangent_sec_b_time.txt")))
macros["numTimeOddSec"] = fmt_time(seconds(read("oddn_sec_time.txt")))
macros["numTimeConstsSec"] = fmt_time(seconds(read("consts_sec_time.txt")))
macros["numTimeConsts"] = fmt_time(seconds(read("consts_unif_time.txt")))
macros["numTimeThreeExt"] = fmt_time(seconds(read("ext3_time.txt")))
macros["numTimeThreeBall"] = fmt_time(seconds(read("dball_time.txt")))
macros["numTimeThreeCaps"] = fmt_time(seconds(read("caps_time_a.txt")) + seconds(read("caps_time_b.txt")))
macros["numTimeThreeChain"] = fmt_time(seconds(read("cross3_time.txt")))
macros["numTimeThreeCross"] = fmt_time(seconds(read("crossing_time.txt")))
macros["numTimeFourExt"] = fmt_time(seconds(read("ext4_time.txt")))
macros["numTimeFourBall"] = fmt_time(seconds(read("dball4_time.txt")))
macros["numTimeFourTets"] = fmt_time(sum(seconds(read(f"tet4_time_{x}.txt")) for x in TETPARTS))
macros["numTimeFourChain"] = fmt_time(seconds(read("cross4_time.txt")))
macros["numTimeFourCross"] = fmt_time(seconds(read("crossing4_time.txt")))
macros["numTimeFiveExt"] = fmt_time(seconds(read("ext5_time.txt")))
macros["numTimeFiveBall"] = fmt_time(seconds(read("dball5_time.txt")))
macros["numTimeFiveSimp"] = fmt_time(sum(seconds(read(f"simp5_time_{x}.txt")) for x in SIMPPARTS))
macros["numTimeFiveRII"] = fmt_time(seconds(read("rII5_time.txt")))
macros["numTimeFiveRoute"] = fmt_time(seconds(read("route5_time.txt")))
macros["numTimeFiveChain"] = fmt_time(seconds(read("cross5_time.txt")))
macros["numTimeFiveCross"] = fmt_time(seconds(read("crossing5_time.txt")))
macros["numTimeLargeS"] = fmt_time(seconds(read("rS_time.txt")))
macros["numTimeLargeN"] = fmt_time(seconds(read("largeN_time.txt")))
macros["numTimeLargeFar"] = fmt_time(seconds(read("large_time.txt")))

# ---------------------------------------------------------------- numbers typed in the text
ng = read("ng.log")
q1 = read("q1_checks.log")
assert "NEAR-GAUSSIAN LEMMA: OK" in ng and "FAIL" not in ng
assert "ALL OK" in q1 and "FAILED" not in q1
# the constants of lem:far are typed in sec-two.tex: they must be upper bounds of the coefficients that ng.py
# computes (in ball arithmetic) and uses, and Lambda_1(50) with the typed constants must be at most 1.094
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig"))
import ng as ng_mod                                                           # noqa: E402
from flint import arb                                                         # noqa: E402
far_U = ng_mod.far(50, arb(0))[3]
far_typed = [arb("14.62"), arb("3.93"), arb("22.17"), arb("4.88")]
assert all(u < t for u, t in zip(far_U, far_typed)), "lem:far: a typed constant is below the computed coefficient"
lam50 = arb(25)
assert (far_typed[0] + far_typed[1] * lam50.log()) / lam50 + (far_typed[2] + far_typed[3] * lam50.log()) / lam50 ** 3 < arb("1.094")
with open(os.path.join(PAPER, "sec-two.tex")) as f:
    assert "$U_0=14.62$, $U_1=3.93$, $W_0=22.17$, $W_1=4.88$" in f.read() or problems.append("sec-two.tex: constants of lem:far")
print("lem:far: U0, U1, W0, W1 <= " + ", ".join(str(float(u.upper()))[:8] for u in far_U) + " (typed 14.62, 3.93, 22.17, 4.88)")
typed = [
    # (file, string in the paper, value from the logs, relation)
    ("sec-two.tex", "0.0047", float(re.search(r"worst envelope margin ([\d.]+)", ng).group(1)), "le"),
    ("sec-two.tex", "1.622", float(re.search(r"max P <= ([\d.]+)", ng).group(1)), "ge"),
    ("sec-two.tex", "0.33796", float(re.search(r"I_P <= ([\d.]+)", ng).group(1)), "ge"),
    ("sec-two.tex", "0.0208", float(re.search(r"r = eta0 max P <= ([\d.]+)", ng).group(1)), "ge"),
    ("sec-two.tex", "0.0141", float(re.search(r"b <= ([\d.e+-]+)", ng).group(1)), "ge"),
    ("sec-two.tex", "0.01171", float(re.search(r"I_far <= ([\d.e+-]+)", ng).group(1)), "ge"),
    ("sec-two.tex", "0.5798", float(re.search(r"gain >= ([\d.]+)", ng).group(1)), "le"),
    ("sec-two.tex", "0.3497", float(re.search(r"deficit <= ([\d.]+)", ng).group(1)), "ge"),
    ("sec-two.tex", "1.094", float(re.search(r"Lambda1\(V1\) <= ([\d.]+)", ng).group(1)), "ge"),
    ("sec-two.tex", "3.7121", float(re.search(r"theta' in \[([\d.]+),", ng).group(1)), "le"),
    ("sec-two.tex", "4.0001", float(re.search(r"theta' in \[[\d.]+, ([\d.]+)\]", ng).group(1)), "ge"),
    ("sec-two.tex", "0.05129", float(re.search(r"theta <= ([\d.]+)", ng).group(1)), "ge"),
    ("sec-two.tex", "367", float(re.search(r"cells on \[sqrt2, 50\]: (\d+)", ng).group(1)), "eq"),
    ("sec-one.tex", "156", float(re.search(r"cells=(\d+)", q1).group(1)), "eq"),
    ("sec-one.tex", "0.0122", float(re.search(r"worst margin >= ([\d.e+-]+)", q1).group(1)), "le"),
    ("sec-one.tex", "2.339", float(re.search(r"lhs >= ([\d.]+)", q1).group(1)), "le"),
    ("sec-one.tex", "1.0122", float(re.search(r"kappa0 = d/beta <= ([\d.]+)", q1).group(1)), "ge"),
    ("sec-one.tex", "1.4315", float(re.search(r"rho <= ([\d.]+) beta", q1).group(1)), "ge"),
    ("sec-one.tex", "1.4317", float(re.search(r"log\(a1/a2\) <= ([\d.]+) beta", q1).group(1)), "ge"),
    ("sec-one.tex", "0.7019", float(re.search(r"a_2 >= ([\d.]+)", q1).group(1)), "le"),
    ("sec-one.tex", "0.5001", float(re.search(r"rhs <= ([\d.]+)", q1).group(1)), "ge"),
]
# dimension three
G = lambda q: arb(2) ** (arb(1) / 2 - 1 / arb(q))
q0 = arb("1.5991929")
dl = dict(l.split() for l in open(admitted(os.path.join(ROOT, "results", "explore_dlam.txt"))).read().splitlines()[1:])
cr = read("crossing.log")
g1 = [float(x) for x in re.search(r"\(Gamma sqrt m2\)' in \[(\S+), (\S+)\]", cr).groups()]
Md = [float(x) for x in re.search(r"M\(d\) in \[(\S+), (\S+)\]", cr).groups()]
h1, h2 = pts["1.599192"], pts["1.599193"]
slope = ((h2[0] + h2[1]) / 2 - (h1[0] + h1[1]) / 2) / 1e-6
# number of cells of the Riemann sum bounding C4, "fewer than 14000": for the largest s0 tried (smallest abar_1),
# and for the radii used, as logged
s0max = 0.22
nt = math.ceil(40 / (math.cos(s0max) / math.sqrt(3) - math.sqrt(2 / 3) * math.sin(s0max)) * 128)
assert nt < 14000 and "for k in range(22, 7, -1)" in open(os.path.join(ROOT, "code", "rig", "dball.py")).read()
assert max(o["ball"]["nt"] for o in balls) <= nt, "dball: number of cells"
typed += [
    ("sec-three.tex", "0.866", float((arb(3).sqrt() / 2).lower()), "le"),
    ("sec-three.tex", "0.844", float(G("1.34").upper()), "ge"),
    ("sec-three.tex", "0.625", round(-g1[0] * Md[0], 3), "eq"),
    ("sec-three.tex", "0.635", round(float((G(q0) * arb(2).log()).mid()), 3), "eq"),
    ("sec-three.tex", "0.049", round(-slope, 3), "eq"),
    ("sec-four.tex", "0.049", round(-slope, 3), "eq"),
    ("sec-three.tex", "0.25", round(float((G(q0) * arb(2).log() / q0 ** 2).mid()), 2), "eq"),
    ("sec-three.tex", "1.45", 1.45 if float(dl["1.45"]) < 0 < float(dl["1.46"]) else 0, "eq"),
]
# dimension four
src = lambda f: open(os.path.join(ROOT, "code", "rig", f)).read()
assert 'ASTARS = ["0.62", "0.64", "0.66", "0.67", "0.68",' in src("sweep_ext4.py")
assert "S0S = [arb(k) / 100 for k in range(22, 3, -1)]" in src("dball4.py")
assert "if k2 + 2 <= 664 else arb.pi() / 10" in src("dball4.py")
pp = lambda a: 1 / (1 - a)       # the exponent p of lem:contour at alpha
typed += [
    ("sec-four.tex", "0.7488", float(G("1.09").upper()), "ge"),
    ("sec-four.tex", "1.4066", float(Fraction(512, 364)), "ge"),
    ("sec-three.tex", "1.5469", float(Fraction(512, 331)), "ge"),
    ("sec-three.tex", "1.9033", float(Fraction(512, 269)), "le"),
    ("sec-four.tex", "1.9033", float(Fraction(512, 269)), "le"),
    ("sec-four.tex", "3.46", pp(Fraction(364, 512)), "ge"),
    ("sec-four.tex", "2.85", pp(Fraction(664, 1024)), "ge"),
    ("sec-four.tex", "1.12", max(float(pp(Fraction(664, 1024))) * math.pi / 8,
                                 float(pp(Fraction(364, 512))) * math.pi / 10), "ge"),
]
# dimension five
assert 'ASTARS = ["0.62", "0.64", "0.66", "0.67", "0.68",' in src("sweep_ext5.py")
assert "S0S = [arb(k) / 100 for k in range(22, 3, -1)]" in src("dball5.py")
assert 'ALOS = ["0.62", "0.63", "0.64",' in src("sweep_rII5.py") and '"0.75", "0.76", "0.78", "0.80"]' in src("sweep_rII5.py")
assert 'MUS = ["0.001", "0.002", "0.0005"]' in src("sweep_rII5.py")
for c in ("#define V0 0.015625", "#define V1 4.0", "#define DV 0.0009765625", "#define SW 0.0625",
          "#define HSTEP 0.03125", "#define SBIG 24.0", "#define MINSTEP 0.015625"):
    assert c in src("route5.c"), c
typed += [
    ("sec-five.tex", "0.8385", float((arb(15) / (8 * arb(5).sqrt())).lower()), "le"),
    ("sec-five.tex", "0.8366", float(G("1.32").upper()), "ge"),
]
assert min(o["k2"] for o in balls5) == 2 * 269 and max(o["k2"] for o in balls5) + 2 == 2 * 364
assert 1.12 < math.pi / 2 and min(o["k2"] for o in balls4) == 2 * 269 and max(o["k2"] for o in balls4) + 2 == 2 * 364
sl2 = float((G(q0) * arb(2).log() / q0 ** 2).mid())
assert 0.18 < -slope / sl2 < 0.22 and 0.23 < -slope / (sl2 + slope) < 0.27   # "a fifth", "a quarter" in sec-three.tex
for fname, s, v, rel in typed:
    with open(os.path.join(PAPER, fname)) as f:
        txt = f.read()
    x = float(s)
    good = (s in txt) and {"le": x <= v, "ge": x >= v, "eq": x == v}[rel]
    if not good:
        problems.append(f"{fname}: '{s}' vs log value {v} ({rel})")

# ---------------------------------------------------------------- dimensions 6 to 25: crossings
cm = [json.loads(l) for l in read("crossmid.log").splitlines()]
assert [o["n"] for o in cm] == list(range(6, 26)) and all(o["ok"] for o in cm), "crossmid"
rows = []
slopes = []
for o in cm:
    a, b = Fraction(o["bracket"][0]), Fraction(o["bracket"][1])
    assert o["D_a"][0] > 0 and o["D_b"][1] < 0
    qL, qR = Fraction(o["box"][0]), Fraction(o["box"][1])
    assert qR - qL == Fraction(1, 1000) and qL <= a < b <= qR and qL == Fraction(math.floor(1000 * a), 1000)
    for r in o["cross"]:
        m = re.search(r"h'\(alpha\) in \[(\S+), (\S+)\] OK", r)
        assert m, r
        slopes.append((float(m.group(1)), float(m.group(2))))
    if "pos" in o:      # the chains, interval by interval
        for kind, lo, hi in (("pos", Fraction("1.3341"), qL), ("neg", qR, Fraction("1.6"))):
            bx = sorted((Fraction(x), Fraction(y)) for x, y, mg in o[kind])
            assert all(mg > 0 for x, y, mg in o[kind])
            assert bx[0][0] == lo and bx[-1][1] == hi and all(bx[i][1] == bx[i + 1][0] for i in range(len(bx) - 1))
    # the digits common to both ends of the bracket, then the bracket
    sa, sb = o["bracket"]
    k = 0
    while k < len(sa) and sa[k] == sb[k]:
        k += 1
    mid = (a + b) / 2
    rows.append(f"    {o['n']} & ${sa[:k]}\\ldots$ & $[{sa},\\,{sb}]$ & ${o['box'][0][:5]}$ & "
                f"${float(o['n'] * (mid - Fraction(4, 3))):.4f}$ \\\\")
with open(os.path.join(PAPER, "q0table.tex"), "w") as f:
    f.write("% Generated by code/paper_numbers.py from results/rig/crossmid.log; do not edit.\n")
    f.write("\\begin{tabular}{rllll}\n  \\toprule\n")
    f.write("  $n$ & $q_0(n)$ & interval & $q_n^\\flat$ & $n(q_0(n)-\\frac43)$ \\\\\n  \\midrule\n")
    f.write("\n".join(rows) + "\n  \\bottomrule\n\\end{tabular}\n")
macros["numMidChainMin"] = str(min(o["pos_boxes"] + o["neg_boxes"] for o in cm))
macros["numMidChainMax"] = str(max(o["pos_boxes"] + o["neg_boxes"] for o in cm))
macros["numMidSlopeMin"] = fdown(min(x for x, y in slopes), 3)
macros["numMidSlopeMax"] = fup(max(y for x, y in slopes), 3)
macros["numTimeMidCross"] = fmt_time(seconds(read("crossmid_time.txt")))
# the brackets of q_0(n) for 3 <= n <= 25: width <= 1e-8 ("to within 10^{-8}"); n (q_0(n) - 4/3) as in fig:thresholds
q0br = {}
for n in (3, 4, 5):
    pts3 = re.findall(r"h\(([\d.]+)\) in \[\S+, \S+\]: (\w+)", read(f"cross{n}_points.txt"))
    q0br[n] = (max(Fraction(q) for q, sg in pts3 if sg == "positive"), min(Fraction(q) for q, sg in pts3 if sg == "negative"))
for o in cm:
    q0br[o["n"]] = (Fraction(o["bracket"][0]), Fraction(o["bracket"][1]))
assert all(0 < b - a <= Fraction(1, 10 ** 8) for a, b in q0br.values())
yq = {n: float(n * ((a + b) / 2 - Fraction(4, 3))) for n, (a, b) in q0br.items()}
assert all(yq[n] > yq[n - 1] and yq[n] > yq[n + 1] for n in (5, 7, 9, 11)) and yq[3] > yq[4] and yq[13] < yq[12]
# (the abstract has q_0(3) = 1.59919298...: the bracket lies in [1.59919298, 1.59919299], and h < 0 at its upper end)
for fname, ok in [("main.tex", Fraction("1.59919298") <= q0br[3][0] and q0br[3][1] <= Fraction("1.59919299")),
                  ("sec-intro.tex", round(yq[25], 3) == 0.475)]:
    if not ok:
        problems.append(f"{fname}: a typed value of q_0(n) disagrees with the logs")
for fname, strs in [("main.tex", ["$q_0(3)=1.59919298\\ldots$"]), ("sec-intro.tex", ["$0.475$", "10^{-8}"])]:
    txt = open(os.path.join(PAPER, fname)).read()
    problems += [f"{fname}: '{x}' not found" for x in strs if x not in txt]
print(f"n=6..25 crossings: q0(6) in {cm[0]['bracket']}, q0(25) in {cm[-1]['bracket']}, slopes in "
      f"[{macros['numMidSlopeMin']}, {macros['numMidSlopeMax']}]")

# ---------------------------------------------------------------- dimensions 6 to 25: the minimum
# (1) rT: one record per (window, n); for each n the windows tile [683/512, 19/10]
rt = [json.loads(l) for l in read("rT.log").splitlines()]
for n in range(6, 26):
    bx = sorted((Fraction(c["q"][0]), Fraction(c["q"][1])) for c in rt if c["n"] == n)
    assert bx[0][0] == Fraction(683, 512) and bx[-1][1] == Fraction(19, 10), n
    assert all(bx[i][1] == bx[i + 1][0] for i in range(len(bx) - 1)), n
for c in rt:
    if c["mode"] == "A" and c["n"] % 2:
        assert c["A"] == c["oddA"] and c["oddA"] > 0
mid_open = [c for c in rt if c["mode"] is None]
assert all(c["n"] % 2 for c in mid_open)
macros["numMidRecs"] = str(len(rt))
macros["numMidModeA"] = str(sum(c["mode"] == "A" for c in rt))
macros["numMidModeB"] = str(sum(c["mode"] == "B" for c in rt))
macros["numMidAmin"] = f"{min(c['A'] for c in rt if c['mode']):.2f}"
macros["numMidOpen"] = str(len(mid_open))
macros["numMidBoxMax"] = f"{max(c['odd_eps'] for c in rt if c['mode'] == 'A' and c['n'] % 2):.2f}"
mid_open_n = sorted({c["n"] for c in mid_open})
assert mid_open_n == [7], mid_open_n          # "all with n = 7" in sec-mid.tex
# (2) the far zone: for each window, the last certified record covers each of its n with alo <= A(n, W)
mid_wins = defaultdict(dict)
for c in rt:
    if c["mode"]:
        mid_wins[(Fraction(c["q"][0]), Fraction(c["q"][1]))][c["n"]] = Fraction(f"{c['A']:.2f}")
far = {}
for l in read("far.log", records=True).splitlines():
    r = json.loads(l)
    if r["ok"]:
        far[(Fraction(r["q"][0]), Fraction(r["q"][1]))] = r
far_used, far_pern = [], 0
for w, ns in mid_wins.items():
    r = far[w]
    rii = r["rII"]
    alo = ({n: Fraction(rii["all"]["alo"]) for n in r["n"]} if "all" in rii else
           {int(n): Fraction(v["alo"]) for n, v in rii.items()})
    assert all(n in alo and alo[n] <= A for n, A in ns.items()), w
    assert "all" in rii or all(v["ok"] and v["res"].rstrip().endswith("OK") for v in rii.values())
    far_used.append(r)
    if "all" not in rii:
        far_pern += sum(" n=" in v["res"] for v in rii.values())
macros["numMidFarWin"] = str(len(far_used))
macros["numMidAstarMax"] = max(r["astar"] for r in far_used)
macros["numMidFarAll"] = str(sum("all" in r["rII"] for r in far_used))
macros["numMidFarPerN"] = str(far_pern)
# (3) the odd gaps: each open record lies in a window [k/512, (k+1)/512] whose halving tree is covered
odd_items, key = {}, None
for l in read("odd.log", records=True).splitlines():
    r = json.loads(l)
    if r.get("top"):
        key = (Fraction(r["q"][0]), Fraction(r["q"][1]), r["n"])
        odd_items[key] = []
    odd_items[key].append(r)


def odd_leaves(recs):
    """the certified leaves of a halving tree (records in depth-first order), or None if it is not covered"""
    def walk(i):
        r = recs[i]
        if r["ok"]:
            return [r], i + 1
        if i + 1 >= len(recs) or recs[i + 1]["depth"] != r["depth"] + 1:
            return None, i + 1
        a, j = walk(i + 1)
        if j >= len(recs):
            return None, j
        b, k = walk(j)
        return (a + b if a is not None and b is not None else None), k
    return walk(0)[0]


odd_used = set()
for c in mid_open:
    k = math.floor(Fraction(c["q"][0]) * 512)
    assert Fraction(c["q"][1]) <= Fraction(k + 1, 512)
    odd_used.add((Fraction(k, 512), Fraction(k + 1, 512), c["n"]))
mid_leaves = []
for it in sorted(odd_used):
    lv = odd_leaves(odd_items[it])
    assert lv is not None, it
    mid_leaves += lv
for r in mid_leaves:
    assert r["ok"] and r["big"].rstrip().endswith("OK") and r["small"].rstrip().endswith("OK")
    assert Fraction(r["lcc_eps"]) >= Fraction(1, 5)
macros["numMidOddWin"] = str(len(odd_used))
kmin = min(int(w[0] * 512) for w in odd_used)
kmax = max(int(w[1] * 512) for w in odd_used)
macros["numMidOddRange"] = f"$[{kmin}/512,{kmax}/512]$"
q07 = [Fraction(x) for x in cm[1]["bracket"]]
assert cm[1]["n"] == 7 and Fraction(kmin, 512) < q07[0] < q07[1] < Fraction(kmax, 512)   # "contains q_0(7)"
macros["numMidOddLeaves"] = str(len(mid_leaves))
macros["numMidLccMin"] = f"{float(min(Fraction(r['lcc_eps']) for r in mid_leaves)):.2f}"
macros["numMidLccCore"] = str(sum(not r["odd_eps_in"] for r in mid_leaves))
macros["numTimeMidT"] = fmt_time(seconds(read("rT_time.txt")))
macros["numTimeMidFar"] = fmt_time(sum(seconds(t) for t in read("far_time.txt").split("\n") if "total" in t))
macros["numTimeMidOdd"] = fmt_time(sum(seconds(t) for t in read("odd_time.txt").split("\n") if "total" in t))
print(f"n=6..25: {len(rt)} rT records, {len(mid_open)} open (n in {mid_open_n}), {len(far_used)} far windows, "
      f"{len(odd_used)} odd windows, {len(mid_leaves)} odd leaves")

# ---------------------------------------------------------------- sections of B_p^3
def tex_frac(x):
    x = Fraction(x)
    return f"\\frac{{{x.numerator}}}{{{x.denominator}}}" if x.numerator > 9 else f"\\frac{x.numerator}{{{x.denominator}}}"


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig"))
from sec3 import code_hash as sec3_code_hash                                  # noqa: E402

s3 = [json.loads(l) for l in read("sec3.log").splitlines()]
assert all(r["ok"] for r in s3), "sec3.log has records that are not ok"
assert all(r["code"] == sec3_code_hash() for r in s3), "sec3.log was made by other code than code/rig/sec3*.py"
ivs = sorted((Fraction(r["p"][0]), Fraction(r["p"][1])) for r in s3)
assert len(set(ivs)) == len(ivs)
assert ivs[0][0] == Fraction(5, 2) and ivs[-1][1] == Fraction(263, 10)
assert all(ivs[i][1] == ivs[i + 1][0] for i in range(len(ivs) - 1)), "sec3 intervals not contiguous"
for r in s3:
    lo, hi = Fraction(r["p"][0]), Fraction(r["p"][1])
    w = Fraction(1, 8) if lo < 8 else Fraction(1, 4) if lo < 16 else Fraction(1, 2)
    assert hi == min(lo + w, Fraction(263, 10))                     # the lengths stated in sec-secthree.tex
    assert ("local_d" in r) == (lo < Fraction(11, 2)) and ("local_e" in r) == (hi > Fraction(19, 4))
    assert r["caps"]["ok"] and r["caps"]["fail"] == 0
    for k in ("local_d", "local_e"):
        if k in r:
            assert r[k]["ok"] and Fraction(r[k]["delta"]) in {Fraction(1, 2 ** j) for j in (5, 6, 7, 8)}
loc_d = [r["local_d"] for r in s3 if "local_d" in r]
loc_e = [r["local_e"] for r in s3 if "local_e" in r]
macros["numSecThreeNint"] = str(len(s3))
macros["numSecThreeBoxes"] = str(sum(r["caps"]["boxes"] for r in s3))
macros["numSecThreeBoxesMax"] = str(max(r["caps"]["boxes"] for r in s3))
macros["numSecThreePsplit"] = str(sum(r["caps"]["psplits"] for r in s3))
macros["numSecThreeWorst"] = sci(min(r["caps"]["worst_rel"] for r in s3))
macros["numSecThreeDeltaD"] = tex_frac(min(Fraction(o["delta"]) for o in loc_d))
macros["numSecThreeDeltaE"] = tex_frac(min(Fraction(o["delta"]) for o in loc_e))
macros["numSecThreeLamMin"] = fdown(min(o["lam_min"] for o in loc_d + loc_e), 2)
macros["numSecThreeKmax"] = fup(max(o["K3"] for o in loc_d + loc_e), 2)
c3 = json.loads(read("sec3_cross.log"))
assert c3["ok"] and c3["BE_ok"] and c3["MP_ok"] and c3["code"] == sec3_code_hash()
for x in "ab":                                                    # the covers drawn in the figure
    cv = json.loads(read(f"sec3_cover_{x}.json"))
    r = next(r for r in s3 if r["p"] == cv["p"])
    assert cv["code"] == sec3_code_hash() and cv["caps"] == r["caps"]["boxes"]
    assert cv["dd"] == r.get("local_d", {}).get("delta", "0") and cv["de"] == r.get("local_e", {}).get("delta", "0")
J3 = [Fraction(x) for x in c3["J"]]
pf, ps = Fraction(c3["p_flat"]), Fraction(c3["p_sharp"])
assert J3[0] < pf < ps < J3[1] and ps - pf == Fraction(1, 10 ** 10)
assert c3["pos"][0][0] == "5/2" and c3["pos"][-1][1] == c3["J"][0]
assert c3["neg"][0][0] == c3["J"][1] and c3["neg"][-1][1] == "263/10"
for chain3 in (c3["pos"], c3["neg"]):
    assert all(chain3[i][1] == chain3[i + 1][0] for i in range(len(chain3) - 1)), "sec3 chain not contiguous"
macros["numSecThreeJlo"], macros["numSecThreeJhi"] = (f"{float(x):g}" for x in J3)
assert all(Fraction(macros[k]) == x for k, x in zip(("numSecThreeJlo", "numSecThreeJhi"), J3))
macros["numSecThreePflat"], macros["numSecThreePsharp"] = f"{float(pf):.10f}", f"{float(ps):.10f}"
assert Fraction(macros["numSecThreePflat"]) == pf and Fraction(macros["numSecThreePsharp"]) == ps
macros["numSecThreeDpMax"] = fup(c3["Dp_max"], 3)
macros["numSecThreeChainPos"], macros["numSecThreeChainNeg"] = str(len(c3["pos"])), str(len(c3["neg"]))
macros["numSecThreeChainPosMin"], macros["numSecThreeChainNegMin"] = sci(c3["pos_min"]), sci(c3["neg_min"])
macros["numSecThreeEflat"] = sci(c3["D_flat"])
macros["numSecThreeEsharp"] = "-" + sci(-c3["D_sharp"])
macros["numSecThreeMP"] = fdown(c3["MP_margin"], 2)
macros["numSecThreeGfour"] = fup(c3["BE_g4"], 2)
macros["numSecThreeGcut"] = sci(c3["BE_g"], 1)
for fname, digits in (("sec-intro.tex", "4.99821559"), ("main.tex", "4.99821559"), ("sec-secthree.tex", "4.998")):
    with open(os.path.join(PAPER, fname)) as f:
        txt = f.read()
    if not (macros["numSecThreePflat"].startswith(digits) and macros["numSecThreePsharp"].startswith(digits)
            and digits + "\\ldots" in txt):
        problems.append(f"{fname}: typed value {digits} of p'(3)")
xs = {int(m.group(1)): (float(m.group(2)), float(m.group(3))) for m in
      re.finditer(r"n=\s*(\d+)\s+p'\(n\) ~ ([\d.]+)\s+n \(p_0 - p'\(n\)\) ~ ([\d.]+)",
                  open(admitted(os.path.join(ROOT, "results", "explore_secn.txt"))).read())}
with open(os.path.join(PAPER, "sec-secthree.tex")) as f:
    txt = f.read()
for n, typed_p in ((4, "7.657"), (5, "9.049"), (10, "14.35"), (100, "24.43")):
    if not (abs(xs[n][0] - float(typed_p)) <= 0.5 * 10 ** -(len(typed_p.split(".")[1])) + 1e-9 and typed_p in txt):
        problems.append(f"sec-secthree.tex: p'({n}) typed {typed_p}, float value {xs[n][0]}")
for n, typed_c in ((3, "64"), (100, "183")):
    if not (round(xs[n][1]) == int(typed_c) and f"about ${typed_c}$" in txt):
        problems.append(f"sec-secthree.tex: n(p_0 - p'(n)) at n = {n} typed {typed_c}, float value {xs[n][1]}")
assert abs(xs[3][0] - 4.9982) < 1e-4                                        # the float crossing matches the proof


# ---------------------------------------------------------------- sections in dimension four (rig/s4.c, sec4*.py)
from sec4 import code_hash as sec4_code_hash                                  # noqa: E402

s4 = [json.loads(l) for l in read("sec4.log").splitlines()]
assert all(r["ok"] and r["status"] == 0 for r in s4), "sec4.log has records that are not ok"
assert all(r["code"] == sec4_code_hash() for r in s4), "sec4.log was made by other code than code/rig/s4.c etc."
s4.sort(key=lambda r: Fraction(r["p"][0]))
ivs4 = [(Fraction(r["p"][0]), Fraction(r["p"][1])) for r in s4]
assert ivs4[0][0] == Fraction(5, 2) and ivs4[-1][1] == Fraction(263, 10)
assert all(ivs4[i][1] == ivs4[i + 1][0] for i in range(len(ivs4) - 1)), "sec4 intervals not contiguous"
for lo, hi in ivs4:
    w = (Fraction(1, 16) if lo < 4 else Fraction(1, 8) if lo < 6 else Fraction(1, 4) if lo < 10
         else Fraction(1, 2) if lo < 16 else Fraction(1))
    assert hi == min(lo + w, Fraction(263, 10))                     # the lengths stated in sec-secfour.tex
R0 = [Fraction(1, 32), Fraction(1, 48), Fraction(1, 64), Fraction(1, 96), Fraction(1, 128)]


def radius4(z):
    if not z["ok"]:
        assert z["r0"] == 0
        return Fraction(0)
    r = [q for q in R0 if abs(z["r0"] - float(q)) < 1e-6]
    assert len(r) == 1
    return r[0]


rd4 = [radius4(r["zones"][0]) for r in s4]
re4 = [radius4(r["zones"][1]) for r in s4]
assert all(rd4), "a neighborhood of d is missing"
ez = [i for i, r in enumerate(re4) if r]
assert ez == list(range(ez[0], len(s4))), "the neighborhoods of e12 are not certified on a final segment"
zs4 = [r["zones"][0] for r in s4] + [r["zones"][1] for r in s4 if r["zones"][1]["ok"]]
assert all(z["cond"] > 0 and z["lam"] > 0 for z in zs4)
macros["numSecFourNint"] = str(len(s4))
macros["numSecFourBoxes"] = str(sum(r["examined"] for r in s4))
macros["numSecFourBoxesMax"] = str(max(r["examined"] for r in s4))
macros["numSecFourWorst"] = sci(min(r["min_margin"] for r in s4))
macros["numSecFourDepth"] = str(max(max(i for i, c in enumerate(r["depths"]) if c) for r in s4))
macros["numSecFourRd"] = tex_frac(min(rd4))
macros["numSecFourRe"] = tex_frac(min(r for r in re4 if r))
macros["numSecFourZe"] = str(len(ez))
macros["numSecFourEzoneFrom"] = tex_frac(ivs4[ez[0]][0])
macros["numSecFourLamMin"] = fdown(min(z["lam"] for z in zs4) * (1 - 1e-6), 2)
macros["numSecFourTauMax"] = fup(max(z["tau"] for z in zs4) * (1 + 1e-6), 2)
macros["numSecFourKMax"] = fup(max(z["K4"] for z in zs4) * (1 + 1e-6), 2)
c4 = json.loads(read("sec4_cross.log"))
assert c4["ok"] and c4["MP_ok"] and c4["code"] == sec4_code_hash()
J4 = [Fraction(x) for x in c4["J"]]
pf4, ps4 = Fraction(c4["p_flat"]), Fraction(c4["p_sharp"])
assert J4[0] < pf4 < ps4 < J4[1] and ps4 - pf4 == Fraction(1, 10 ** 10)
assert c4["Ep_max"] < 0 and c4["E_flat"] > 0 > c4["E_sharp"]
assert c4["pos"][0][0] == "5/2" and c4["pos"][-1][1] == c4["J"][0]
assert c4["neg"][0][0] == c4["J"][1] and c4["neg"][-1][1] == "263/10"
for chain4 in (c4["pos"], c4["neg"]):
    assert all(chain4[i][1] == chain4[i + 1][0] for i in range(len(chain4) - 1)), "sec4 chain not contiguous"
macros["numSecFourJlo"], macros["numSecFourJhi"] = (f"{float(x):g}" for x in J4)
assert all(Fraction(macros[k]) == x for k, x in zip(("numSecFourJlo", "numSecFourJhi"), J4))
macros["numSecFourPflat"], macros["numSecFourPsharp"] = f"{float(pf4):.10f}", f"{float(ps4):.10f}"
assert Fraction(macros["numSecFourPflat"]) == pf4 and Fraction(macros["numSecFourPsharp"]) == ps4
macros["numSecFourDpMax"] = fup(c4["Ep_max"], 3)
macros["numSecFourDtail"] = sci_up(c4["dtail_J"] * (1 + 1e-3))
macros["numSecFourChainPos"], macros["numSecFourChainNeg"] = str(len(c4["pos"])), str(len(c4["neg"]))
macros["numSecFourChainPosMin"], macros["numSecFourChainNegMin"] = sci(c4["pos_min"]), sci(c4["neg_min"])
macros["numSecFourEflat"] = sci(c4["E_flat"])
macros["numSecFourEsharp"] = "-" + sci(-c4["E_sharp"])
macros["numSecFourMP"] = fdown(c4["MP_margin"], 2)
vals = [float(m.group(1)) for m in re.finditer(r"worst \|model - direct\| / allowed = ([\d.]+)", read("validate_s4.txt"))]
vale = [float(m.group(1)) for m in re.finditer(r"worst \|phi\^\(k\)\| / envelope = ([\d.]+)", read("validate_env.txt"))]
assert vals and vale and max(vals) <= 1 and max(vale) <= 1
macros["numSecFourValS"] = fup(max(vals) + 5e-4, 1)
macros["numSecFourValEnv"] = fup(max(vale) + 5e-4, 2)
for fname, digits in (("sec-intro.tex", "7.656677064"), ("sec-secfour.tex", "7.656")):
    with open(os.path.join(PAPER, fname)) as f:
        txt = f.read()
    if not (macros["numSecFourPflat"].startswith(digits) and macros["numSecFourPsharp"].startswith(digits)
            and digits + "\\ldots" in txt):
        problems.append(f"{fname}: typed value {digits} of p'(4)")
assert abs(xs[4][0] - float(pf4)) < 1e-3                                    # the float crossing matches the proof
macros["numTimeSecFour"] = fmt_time(seconds(read("sec4_time.txt")))
macros["numTimeSecFourCross"] = fmt_time(seconds(read("sec4_cross_time.txt")))
print(f"sections n=4: {len(s4)} intervals, {macros['numSecFourBoxes']} boxes, worst {macros['numSecFourWorst']},"
      f" r_d >= {macros['numSecFourRd']}, r_e >= {macros['numSecFourRe']} from {macros['numSecFourEzoneFrom']},"
      f" lambda >= {macros['numSecFourLamMin']}, tau <= {macros['numSecFourTauMax']}, K <= {macros['numSecFourKMax']};"
      f" p'(4) in [{macros['numSecFourPflat']}, {macros['numSecFourPsharp']}]")

# ---------------------------------------------------------------- the rate of the section thresholds (sec_rate.py)
def trunc_common(lo, hi, places):
    """the decimal truncation (toward zero) to `places` places shared by every number in [lo, hi], for "x\\ldots";
    None if lo and hi do not share it"""
    def tr(x):
        s = Decimal(repr(x)).copy_abs().quantize(Decimal(1).scaleb(-places), rounding="ROUND_DOWN")
        return ("-" if x < 0 else "") + str(s)
    return tr(lo) if tr(lo) == tr(hi) and (lo > 0) == (hi > 0) else None


sr = json.loads(read("sec_rate.log"))
macros["numSecRateL"] = trunc_common(sr["L_lo"], sr["L_hi"], 7)
macros["numSecRateGamma"] = trunc_common(*sr["gamma4"], 7)
macros["numSecRateDp"] = trunc_common(*sr["Delta_p"], 10)
assert all(macros[k] for k in ("numSecRateL", "numSecRateGamma", "numSecRateDp"))
assert sr["gamma4"][1] < 0 and sr["Delta_p"][1] < 0
with open(os.path.join(PAPER, "sec-threshold.tex")) as f:
    txt = f.read()
if not (macros["numSecRateL"].startswith("195.0") and "$L_s=195.0\\ldots$" in txt):
    problems.append("sec-threshold.tex: typed value 195.0 of L_s")
for n, typed_c in ((3, "64"), (100, "183")):
    if not (round(xs[n][1]) == int(typed_c) and f"${typed_c}$" in txt):
        problems.append(f"sec-threshold.tex: n(p_0 - p'(n)) at n = {n} typed {typed_c}, float value {xs[n][1]}")
if not all(xs[a][1] < xs[b][1] < float(macros["numSecRateL"]) for a, b in zip(sorted(xs), sorted(xs)[1:])):
    problems.append("explore_secn.txt: n(p_0 - p'(n)) is not increasing towards L_s")
macros["numTimeSecThree"] = fmt_time(seconds(read("sec3_time.txt")))
macros["numTimeSecThreeCross"] = fmt_time(seconds(read("sec3_cross_time.txt")))
print(f"sections n=3: {len(s3)} intervals, {macros['numSecThreeBoxes']} boxes, worst {macros['numSecThreeWorst']},"
      f" delta_d >= {macros['numSecThreeDeltaD']}, delta_e >= {macros['numSecThreeDeltaE']}, lambda >="
      f" {macros['numSecThreeLamMin']}, K3 <= {macros['numSecThreeKmax']}; p'(3) in [{macros['numSecThreePflat']},"
      f" {macros['numSecThreePsharp']}]")

# ---------------------------------------------------------------- sections in every dimension n >= 5 (rig/bg, rig/cross)
import secn as secn_mod                                                       # noqa: E402
import secn_sweep                                                             # noqa: E402
import cross_sweep                                                            # noqa: E402

sn = [json.loads(l) for l in read("secn_sweep.jsonl", records=True).splitlines()]
sn = [r for r in sn if r["ok"] and r["code"] == secn_mod.code_hash()]
sn_iv = {(Fraction(r["p"][0]), Fraction(r["p"][1])): r for r in sn}
chain_n, p = [], secn_sweep.P_LO
while p < secn_sweep.P_HI:                     # the certified intervals, consecutive from 5/2 to 26.3
    nxt = [iv for iv in sn_iv if iv[0] == p]
    assert nxt, f"secn_sweep.jsonl: no certified interval starts at {p}"
    iv = min(nxt, key=lambda iv: iv[1])
    chain_n.append(sn_iv[iv])
    p = iv[1]
for r in chain_n:                              # what secn.certify required, again
    assert r["flat"]["status"] == 0 and r["odd11"]["ok"]
    assert all(c is not None for c in r["classes"].values())
    assert all(m["status"] == 0 and m["ok"] == 1 and m["fail"] == 0 for m in r["mid"].values())
    assert set(r["mid"]) == {str(n) for n in range(5, 11)}
    if r["zone"][0] == "-1":                   # no local lemma at e12: then no target is 1 (the boxes cover e12)
        assert all(Fraction(c[1]) > 1 for c in r["classes"].values())
macros["numSecNint"] = str(len(chain_n))
macros["numSecNsqMax"] = fup(max(r["flat"]["s_q"] for r in chain_n), 4)
macros["numSecNSbigMin"] = str(int(min(r["flat"]["large"]["S"] for r in chain_n)))
macros["numSecNAten"] = fdown(min(r["flat"]["A10"] for r in chain_n) * (1 - 1e-6), 2)
macros["numSecNUone"] = fdown(min(r["odd11"]["U1"] for r in chain_n), 2)
macros["numSecNUtwo"] = fdown(min(r["odd11"]["U2"] for r in chain_n), 2)
ez_n = [i for i, r in enumerate(chain_n) if r["zone"][0] != "-1"]
assert ez_n == list(range(ez_n[0], len(chain_n))), "the local lemma at e12 does not hold on a final segment"
assert all(r["e12"]["ok"] == 1 and r["e12"]["worst"] > 0 for r in chain_n[ez_n[0]:])
pe = Fraction(chain_n[ez_n[0]]["p"][0])
macros["numSecNEtwelveFrom"] = tex_frac(pe) if pe.denominator > 1 else str(pe)
macros["numSecNBoxes"] = str(sum(m["boxes"] for r in chain_n for m in r["mid"].values()))
macros["numSecNMidWorst"] = "$" + sci(min(m["worst"] for r in chain_n for m in r["mid"].values())) + "$"
# (where the local lemma at e12 is not used, bg e12 may stop early without reporting its time)
t_n = sum(r["flat"]["t"] + (r["e12"]["t"] or 0) + sum(m["t"] for m in r["mid"].values()) for r in chain_n)
macros["numSecNTime"] = fmt_time(t_n)
print(f"sections n>=5: {len(chain_n)} intervals, s_q <= {macros['numSecNsqMax']}, s_big >= {macros['numSecNSbigMin']},"
      f" A10 >= {macros['numSecNAten']}, U1 {macros['numSecNUone']}, U2 {macros['numSecNUtwo']}, e12 from {pe},"
      f" {macros['numSecNBoxes']} boxes, worst {macros['numSecNMidWorst']}, cpu {t_n / 3600:.1f} h")

macros["numTimeSecN"] = fmt_time(seconds(read("secn_time.txt")))
macros["numTimeSecNCross"] = fmt_time(seconds(read("cross_sweep_time.txt")))

SB = 32
cr = [json.loads(l) for l in read("cross_sweep.jsonl", records=True).splitlines()]
cr = [r for r in cr if r["ok"] and r["code"] == cross_sweep.code_hash() and r["SB"] == SB]
cr_chain = cross_sweep.chain({(Fraction(r["p"][0]), Fraction(r["p"][1])): r for r in cr})
assert cr_chain is not None, "cross_sweep.jsonl does not cover [5/2, 26.3]"
cres = cross_sweep.analyse(cr_chain, SB)        # the checks of cross_sweep.py, again
macros["numSecNSB"], macros["numSecNSBm"] = str(SB), str(SB - 1)
assert cres["large"]["d_from"] == cres["large"]["lo"]
lo_l = cres["large"]["lo"]
macros["numSecNLargeLo"] = str(lo_l) if lo_l.denominator == 1 else f"{float(lo_l):g}"
assert Fraction(macros["numSecNLargeLo"]) == lo_l
macros["numSecNLargeRel"] = fdown(-max(r["large"]["worst_rel"] for r in cr_chain), 2)
gi = cr_chain[-1]["Ginf_at_phi"][1]
assert gi < 1
macros["numSecNGinf"] = fup(gi * (1 + 1e-9), 6)
assert float(macros["numSecNGinf"]) < 1
macros["numSecNCrossTime"] = fmt_time(sum(r["t"] for r in cr_chain))
rows, widths = [], []
for n in range(5, SB):
    a, b = cres[n]["lo"], cres[n]["hi"]
    widths.append(b - a)
    rows.append((n, a, b))
    assert xs.get(n) is None or float(a) < xs[n][0] < float(b), f"p'({n}): float crossing outside the enclosure"
# p'(5) < p'(6) < ... (prop:secn-cross): consecutive enclosures p_- < p'(n) < p_+ meet at most in an endpoint
# (cross_sweep.py prints the enclosures and does not compare them)
assert [n for n, a, b in rows] == list(range(5, SB)) and all(a < b for n, a, b in rows)
assert all(rows[i][2] <= rows[i + 1][1] for i in range(len(rows) - 1)), "the enclosures of p'(n) are not ordered"
def dec(x):                                    # the endpoints are dyadic: exact decimal strings
    d = Decimal(x.numerator) / Decimal(x.denominator)
    assert Fraction(str(d)) == x
    return str(d)
half = (len(rows) + 1) // 2
lines = []
for i in range(half):
    cells = [f"{n} & {dec(a)} & {dec(b)}" for n, a, b in [rows[i]] + ([rows[i + half]] if i + half < len(rows) else [])]
    if len(cells) == 1:
        cells.append("& &")
    lines.append(" & ".join(cells) + " \\\\")
macros["numSecNTable"] = ("\\begin{tabular}{rll@{\\qquad}rll}\\toprule $n$ & $p_-$ & $p_+$ & $n$ & $p_-$ & $p_+$ \\\\ \\midrule "
                          + " ".join(lines) + " \\bottomrule\\end{tabular}")
macros["numSecNTabWidth"] = f"{float(max(widths)):g}"
assert Fraction(macros["numSecNTabWidth"]) == max(widths)
for key, n in (("Five", 5), ("Ten", 10)):
    macros[f"numSecN{key}Lo"], macros[f"numSecN{key}Hi"] = dec(cres[n]["lo"]), dec(cres[n]["hi"])
# p'(3) < p'(4) < ... < p'(SB - 1): consecutive enclosures meet at most in an endpoint, which is in a '-' piece of n
# and a '+' piece of n + 1 (the pieces are closed)
assert all(cres[n]["hi"] <= cres[n + 1]["lo"] for n in range(5, SB - 1))
assert Fraction(json.loads(read("sec4_cross.log"))["p_sharp"]) < cres[5]["lo"]
verr = max(o[2] - o[1] for r in cr_chain for v in r["small"].values() for o in v.get("open", []))
macros["numSecNValErr"] = "$" + sci_up(verr) + "$"
with open(os.path.join(PAPER, "main.tex")) as f:
    txt = f.read()
if not ("$L_s\\approx195.0$" in txt and macros["numSecRateL"].startswith("195.0")):
    problems.append("main.tex: typed value 195 of L_s")
if not ("$p_0\\approx26.265$" in txt and round(sr["p0"], 3) == 26.265):
    problems.append("main.tex: typed value of p_0")
if not ("$L\\approx0.457$" in txt and (Lc > arb("0.4565")) and (Lc < arb("0.4575"))):
    problems.append("main.tex: typed value 0.457 of L")
print(f"crossings: SB = {SB}, {len(cr_chain)} intervals, large '+' up to {lo_l}, G(oo) < {macros['numSecNGinf']} at 26.3,"
      f" widths <= {macros['numSecNTabWidth']}, value errors <= {verr:.2e}")

with open(os.path.join(PAPER, "numbers.tex"), "w") as f:
    f.write("% Generated by code/paper_numbers.py from results/rig; do not edit.\n")
    for k, v in macros.items():
        if re.fullmatch(r"\d{5,}", v):          # group the digits of large counts with thin spaces
            v = f"{int(v):,}".replace(",", "\\,")
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
for k, v in macros.items():
    print(f"  \\{k} = {v}")
if problems:
    print("PROBLEMS:\n  " + "\n  ".join(problems))
    sys.exit(1)
print("all typed numbers agree with the logs")
