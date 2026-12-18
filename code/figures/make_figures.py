"""The seven figures of the paper, written to paper/figures/.

proof_map: the ranges of exponents and vectors covered by the six propositions of Section 3.
profile:   the first-order profile -psi_1 (closed form of Lemma 6.3), and the cell bounds K and P
           certified by code/rig/ng.py (results/rig/ng_cells.json).
convexity: the lower bounds for s^(5/2) Q(s) / eta certified by code/rig/cvx.py on its s-cells
           (results/rig/cvx_a_cells.json) for three ranges of eta, and the first-order value sqrt(pi/2) s/(s-1).
three:     the cover of the triangle F of Section 11 for two q-boxes, from code/rig/sweep_caps.py dump
           (results/rig/caps_cover_742.json and caps_cover_818.json), in the gnomonic projection.
thresholds: n (q_0(n) - 4/3) for 3 <= n <= 25 (results/rig/cross{3,4,5}_points.txt and crossmid.log) and its limit L.
secthree:  the cover of the triangle {1 >= b >= c >= 0} in the proof for sections in dimension three, at one exponent
           in each of two intervals, from code/rig/sec3_cover.py (results/rig/sec3_cover_a.json and
           sec3_cover_b.json), in the chart (b, c).
secthresholds: n (p_0 - p'(n)) for the section thresholds: p'(3), p'(4) (results/rig/sec{3,4}_cross.log), the
           enclosures for 5 <= n <= 31 (results/rig/cross_sweep.jsonl, through code/rig/cross_sweep.py), the
           floating-point crossings up to n = 100 (results/explore_secn.txt), and the limit L_s
           (results/rig/sec_rate.log).

Usage: python code/figures/make_figures.py
"""
import json
import math
import os

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from scipy import integrate, special  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
OUT = os.path.join(ROOT, "paper", "figures")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "custom",       # the text and math fonts of the paper (STIX Two)
    "mathtext.rm": "STIX Two Text",
    "mathtext.it": "STIX Two Text:italic",
    "mathtext.bf": "STIX Two Text:bold",
    "mathtext.fallback": "stix",
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})


# ---------------------------------------------------------------- proof map
def qx(q):
    """Horizontal coordinate, piecewise linear: [1, 1.03] and [1.95, 2] are enlarged."""
    knots = [(1, 0), (1.03, 0.22), (1.95, 0.9), (2, 1)]
    for (q0, x0), (q1, x1) in zip(knots, knots[1:]):
        if q <= q1:
            return x0 + (x1 - x0) * (q - q0) / (q1 - q0)
    return 1.0


def proof_map():
    fig, ax = plt.subplots(figsize=(6.1, 2.35))
    rows = {  # (y0, y1)
        "I": (2, 3),     # a_2 < 0.64, a_1 <= 2^{-1/2}
        "II": (1, 2),    # a_2 < 0.64, a_1 > 2^{-1/2}
        "Z": (0, 1),     # a_2 >= 0.64
    }
    boxes = [
        # (q0, q1, y0, y1, label, uses the induction)
        (1, 1.03, 1, 3, "Rademacher\n+ transfer", False),
        (1.03, 1.95, 2, 3, "Region I", False),
        (1.03, 1.95, 1, 2, "Region II", False),
        (1, 100 / 99, 0, 1, "near\n$q=1$", True),
        (1.01, 1.37, 0, 1, "extremal zone", True),
        (1.37, 1.95, 0.5, 1, r"Region I, $a_1\leq2^{-1/2}$", False),
        (1.37, 1.95, 0, 0.5, r"Region II, $a_1>2^{-1/2}$", False),
        (1.95, 2, 0, 3, "near\n$q=2$", False),
    ]
    for q0, q1, y0, y1, lab, ind in boxes:
        x0, x1 = qx(q0), qx(q1)
        col = ORANGE if ind else BLUE
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=col, alpha=0.16, edgecolor="none"))
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor="white", linewidth=1.5))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, lab, ha="center", va="center", color=INK, fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 3)
    ticks = [1, 1.01, 1.03, 1.37, 1.95, 2]
    ax.set_xticks([qx(t) for t in ticks])
    ax.set_xticklabels(["1", "1.01", "1.03", "1.37", "1.95", "2"])
    ax.set_yticks([0.5, 1.5, 2.5])
    ax.set_yticklabels([r"$a_2\geq0.64$", r"$a_2<0.64$, $a_1>2^{-1/2}$", r"$a_2<0.64$, $a_1\leq2^{-1/2}$"])
    ax.tick_params(length=0, pad=4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(r"$q$ (the intervals $[1,1.03]$ and $[1.95,2]$ are enlarged)")
    h1 = Rectangle((0, 0), 1, 1, facecolor=BLUE, alpha=0.3)
    h2 = Rectangle((0, 0), 1, 1, facecolor=ORANGE, alpha=0.3)
    ax.legend([h1, h2], ["direct bounds", "uses the induction hypothesis"], loc="upper center",
              bbox_to_anchor=(0.5, 1.17), ncol=2, frameon=False, fontsize=8, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "proof_map.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------- profile
def Sigma(x):
    """Sigma(x) = int_0^x sqrt(pi/t) e^{t-x} erf(sqrt t) dt."""
    f = lambda t: math.sqrt(math.pi / t) * math.exp(t - x) * special.erf(math.sqrt(t)) if t > 0 else 2.0 * math.exp(-x)
    a = max(0.0, x - 60.0)
    val, _ = integrate.quad(f, a, x, limit=200, epsabs=1e-13, epsrel=1e-12)
    return val


def minus_psi1(v):
    x = v * v / 2
    S = Sigma(x)
    return S + 2 * x * (math.exp(-x) + S - math.sqrt(math.pi / x) * special.erf(math.sqrt(x)))


def profile():
    cells = json.load(open(os.path.join(ROOT, "results", "rig", "ng_cells.json")))
    vs = [math.sqrt(2) * (50 / math.sqrt(2)) ** (i / 600) for i in range(601)]
    mp = [minus_psi1(v) for v in vs]
    imax = max(range(len(vs)), key=lambda i: mp[i])
    print(f"-psi1(sqrt2) = {mp[0]:.4f}, max {mp[imax]:.4f} at v = {vs[imax]:.3f}, "
          f"v (-psi1)(v) at 50: {50 * mp[-1]:.4f}, 2 sqrt(2 pi) = {2 * math.sqrt(2 * math.pi):.4f}")
    fig, ax = plt.subplots(figsize=(6.1, 2.6))

    def steps(key):
        xs, ys = [], []
        for c in cells:
            xs += [c["v0"], c["v1"]]
            ys += [c[key], c[key]]
        return xs, ys

    xK, yK = steps("K")
    xP, yP = steps("P")
    ax.plot(xK, yK, color=AQUA, linewidth=1.2, label=r"$K(v)$, bound for $|\,\partial_\alpha^2\psi\,|$")
    ax.plot(vs, mp, color=BLUE, linewidth=2, label=r"$-\psi_1(v)$")
    ax.plot(xP, yP, color=ORANGE, linewidth=1.2, label=r"$P(v)$, bound for $\psi_{-}/\eta$")
    ax.set_xscale("log")
    ax.set_xlim(math.sqrt(2), 50)
    ax.set_ylim(0, 7.5)
    ax.set_xticks([math.sqrt(2), 2, 3, 5, 10, 20, 50])
    ax.set_xticklabels(["\u221a2", "2", "3", "5", "10", "20", "50"])
    ax.get_xticklabels()[0].set_fontfamily("STIXGeneral")   # the text font has no radical sign
    ax.minorticks_off()
    ax.set_xlabel(r"$v$")
    ax.grid(axis="y", color="#e4e3df", linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "profile.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def convexity():
    from fractions import Fraction
    data = json.load(open(os.path.join(ROOT, "results", "rig", "cvx_a_cells.json")))
    fig, ax = plt.subplots(figsize=(6.1, 2.6))
    for key, color in (("0", BLUE), ("14", AQUA), ("24", ORANGE)):
        e0, e1 = (Fraction(t) for t in data["boxes"][int(key)])
        q0, q1 = 1 / (Fraction(1, 2) + e1), 1 / (Fraction(1, 2) + e0)
        xs, ys = [], []
        for lo, hi, q in data["cells"][key]:
            if hi == "inf":
                continue
            m = lo ** 2.5 * float(q)
            xs += [lo, hi]
            ys += [m, m]
        label = (rf"$q\in[{float(q0):.4f},\,2)$" if e0 == 0
                 else rf"$q\in[{math.floor(float(q0) * 1e4) / 1e4:.4f},\,{math.ceil(float(q1) * 1e4) / 1e4:.4f}]$")
        ax.plot(xs, ys, color=color, linewidth=1.2, label=label)
        print(f"box {key}: q in [{float(q0):.5f}, {float(q1):.5f}], min {min(ys):.4f}")
    ss = [2 * 2048 ** (i / 600) for i in range(601)]
    ax.plot(ss, [math.sqrt(math.pi / 2) * s / (s - 1) for s in ss], color=MUTED, linewidth=1, linestyle="--",
            label=r"first order, $\sqrt{\pi/2}\,s/(s-1)$")
    ax.set_xscale("log")
    ax.set_xlim(2, 4096)
    ax.set_ylim(0, 2.6)
    ax.set_xticks([2, 3, 5, 10, 30, 100, 300, 1000, 4096])
    ax.set_xticklabels(["2", "3", "5", "10", "30", "100", "300", "1000", "4096"])
    ax.minorticks_off()
    ax.set_xlabel(r"$s$")
    ax.grid(axis="y", color="#e4e3df", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "convexity.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------- the cover in dimension 3
def gnomonic(a):
    """a/(a_1 + a_2 + a_3) in coordinates of the plane x_1 + x_2 + x_3 = 1 centred at d"""
    t = sum(a)
    x = [c / t for c in a]
    return (x[0] - x[1]) / math.sqrt(2), (x[0] + x[1] - 2 * x[2]) / math.sqrt(6)


def three():
    from fractions import Fraction
    from matplotlib import cm, colors
    files = ["caps_cover_742.json", "caps_cover_818.json"]
    data = [json.load(open(os.path.join(ROOT, "results", "rig", f))) for f in files]
    margins = [math.log10(t[2]) for o in data for t in o["triangles"] if t[0] == "cap"]
    norm = colors.Normalize(vmin=math.floor(min(margins)), vmax=math.ceil(max(margins)))
    cmap = colors.LinearSegmentedColormap.from_list("m", ["#dbe9f9", BLUE, "#0d2f5c"])
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.2), layout="constrained")
    D = (1 / math.sqrt(3),) * 3
    for ax, o in zip(axes, data):
        for t in o["triangles"]:
            P = [gnomonic(v) for v in t[1]]
            if t[0] == "cap":
                fc = cmap(norm(math.log10(t[2])))
            else:
                fc = "#cdeee0" if t[0] == "zone" else "#fbd9c9"
            ax.add_patch(Polygon(P, closed=True, facecolor=fc, edgecolor="white", linewidth=0.25))
        # the exact boundaries of the two zones
        astar, s0 = o["astar"], o["s0"]
        pts = []
        for i in range(201):                      # a_2 = astar, a_1 >= a_2 >= a_3 >= 0
            a3 = math.sqrt(max(0.0, 1 - 2 * astar ** 2)) * i / 200
            a1 = math.sqrt(max(0.0, 1 - astar ** 2 - a3 ** 2))
            if a1 >= astar and a3 <= astar:
                pts.append(gnomonic((a1, astar, a3)))
        ax.plot(*zip(*pts), color=AQUA, linewidth=1.0)
        if s0 > 0:
            u1 = (1 / math.sqrt(2), -1 / math.sqrt(2), 0)
            u2 = (1 / math.sqrt(6), 1 / math.sqrt(6), -2 / math.sqrt(6))
            pts = []
            for i in range(721):
                th = 2 * math.pi * i / 720
                a = [math.cos(s0) * D[k] + math.sin(s0) * (math.cos(th) * u1[k] + math.sin(th) * u2[k]) for k in range(3)]
                if a[0] >= a[1] - 1e-12 and a[1] >= a[2] - 1e-12:
                    pts.append(gnomonic(a))
            pts.sort(key=lambda p: math.atan2(p[1], p[0]))
            ax.plot(*zip(*pts), color=ORANGE, linewidth=1.0)
        corners = {r"$d$": (D, (-0.012, -0.012), "right", "top"),
                   r"$e_{12}$": ((1 / math.sqrt(2), 1 / math.sqrt(2), 0), (-0.012, 0.012), "right", "bottom"),
                   r"$e_1$": ((1, 0, 0), (0.012, 0.012), "left", "bottom")}
        for lab, (v, off, ha, va) in corners.items():
            x, y = gnomonic(v)
            ax.text(x + off[0], y + off[1], lab, ha=ha, va=va, color=INK)
        ql, qh = (Fraction(x) * 512 for x in o["q"])
        assert ql.denominator == qh.denominator == 1
        ax.set_title(rf"${ql}/512\leq q\leq {qh}/512$", fontsize=9)
        ax.set_xlim(-0.06, 0.77)
        ax.set_ylim(-0.045, 0.455)
        ax.set_aspect("equal")
        ax.axis("off")
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.06, pad=0.02, aspect=50, shrink=0.8)
    cb.set_label(r"$\log_{10}$ of the margin of a cap", fontsize=8)
    cb.outline.set_linewidth(0.4)
    fig.savefig(os.path.join(OUT, "three.pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    for o, f in zip(data, files):
        print(f"{f}: {o['caps']} caps, {o['skipped']} skipped, astar {o['astar']}, s0 {o['s0']}")


# ---------------------------------------------------------------- the thresholds q_0(n)
def thresholds():
    import re
    from fractions import Fraction
    res = os.path.join(ROOT, "results", "rig")
    q0 = {}
    for n in (3, 4, 5):
        pts = re.findall(r"h\(([\d.]+)\) in \[\S+, \S+\]: (\w+)", open(os.path.join(res, f"cross{n}_points.txt")).read())
        pos = max(Fraction(q) for q, sg in pts if sg == "positive")
        neg = min(Fraction(q) for q, sg in pts if sg == "negative")
        q0[n] = (pos + neg) / 2
    for line in (l for l in open(os.path.join(res, "crossmid.log")) if not l.startswith("#")):
        o = json.loads(line)
        q0[o["n"]] = (Fraction(o["bracket"][0]) + Fraction(o["bracket"][1])) / 2
    ns = sorted(q0)
    ys = [float(n * (q0[n] - Fraction(4, 3))) for n in ns]
    theta = 1 - 2 * special.gamma(0.75) ** 4 / math.pi ** 2
    L = 2 * theta / (9 * (math.pi / 2 + math.log(2) - 2))
    fig, ax = plt.subplots(figsize=(6.1, 2.4))
    ax.axhline(L, color=MUTED, linewidth=1, linestyle="--")
    ax.text(27.8, L - 0.008, r"$L=0.4572\ldots$", va="top", ha="right", color=MUTED, fontsize=8)
    ax.plot(ns, ys, color=BLUE, linewidth=0.8, alpha=0.5)
    ax.plot([n for n in ns if n % 2 == 0], [y for n, y in zip(ns, ys) if n % 2 == 0], "o", color=BLUE, markersize=3.5,
            label="even $n$")
    ax.plot([n for n in ns if n % 2 == 1], [y for n, y in zip(ns, ys) if n % 2 == 1], "o", color=ORANGE, markersize=3.5,
            label="odd $n$")
    ax.set_xlim(2.5, 28)
    ax.set_ylim(0.4, 0.85)
    ax.set_xticks([3, 5, 10, 15, 20, 25])
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"$n\,(q_0(n)-\frac{4}{3})$")
    ax.grid(axis="y", color="#e4e3df", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "thresholds.pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    print("thresholds:", ", ".join(f"{n}: {y:.4f}" for n, y in zip(ns, ys)), f"L = {L:.4f}")


# ---------------------------------------------------------------- sections in dimension three
def secthree():
    from fractions import Fraction
    from matplotlib.patches import Polygon as Poly
    files = ["sec3_cover_a.json", "sec3_cover_b.json"]
    data = [json.load(open(os.path.join(ROOT, "results", "rig", f))) for f in files]
    FILL = {"d": "#cfe0f6", "e": "#fbd9c9"}
    ZONE = {"d": BLUE, "e": ORANGE}
    tri = [(0, 0), (1, 0), (1, 1)]

    def draw(ax, o, lw, ps):
        """the accepted boxes whose interval of exponents contains ps (the cover at the exponent ps)"""
        clip = Poly(tri, closed=True, transform=ax.transData, facecolor="none", edgecolor="none")
        ax.add_patch(clip)
        seen = {}
        for b0, b1, c0, c1, ql, qh, lo, ref in o["boxes"]:
            if Fraction(ql) < ps < Fraction(qh):
                seen[(b0, b1, c0, c1)] = ref
        for (b0, b1, c0, c1), ref in seen.items():
            b0, b1, c0, c1 = (float(Fraction(v)) for v in (b0, b1, c0, c1))
            fc = FILL[ref]
            r = Rectangle((b0, c0), b1 - b0, c1 - c0, facecolor=fc, edgecolor="white", linewidth=lw)
            r.set_clip_path(clip)                 # the triangle; the axes box is applied separately
            ax.add_patch(r)
            r.set_clip_box(ax.bbox)
        dd, de = float(Fraction(o["dd"])), float(Fraction(o["de"]))
        if dd > 0:
            ax.add_patch(Poly([(1, 1), (1, 1 - dd), (1 - dd, 1 - dd)], closed=True, facecolor=ZONE["d"],
                              edgecolor="none", clip_on=True))
        if de > 0:
            ax.add_patch(Rectangle((1 - de, 0), de, de, facecolor=ZONE["e"], edgecolor="none", clip_on=True))
        ax.plot([0, 1, 1, 0], [0, 0, 1, 0], color=MUTED, linewidth=0.5, clip_on=True)
        return seen

    slices = [Fraction(2499, 500), Fraction(81, 10)]         # inside the intervals, not at an end of a p-piece
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 3.0), layout="constrained")
    for ax, o, ps in zip(axes, data, slices):
        pl, ph = (Fraction(x) for x in o["p"])
        assert pl < ps < ph
        seen = draw(ax, o, 0.2, ps)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.axis("off")
        for lab, (x, y), off, ha, va in ((r"$d$", (1, 1), (0.02, 0.0), "left", "center"),
                                         (r"$e_{12}$", (1, 0), (0.02, 0.0), "left", "center"),
                                         (r"$e_1$", (0, 0), (-0.02, 0.0), "right", "center")):
            ax.text(x + off[0], y + off[1], lab, ha=ha, va=va, color=INK)
        ax.set_title(rf"$p={float(ps):g}$", fontsize=9)
        # insets: the neighborhoods of d and e12
        for (cx, cy), pos, have in (((1, 1), [0.02, 0.62, 0.36, 0.36], float(Fraction(o["dd"])) > 0),
                                     ((1, 0), [0.02, 0.2, 0.36, 0.36], float(Fraction(o["de"])) > 0)):
            ins = ax.inset_axes(pos)
            draw(ins, o, 0.4, ps)
            w = 0.03
            ins.set_xlim(cx - w, cx + 0.15 * w)
            ins.set_ylim(cy - w if cy == 1 else cy - 0.15 * w, cy + 0.15 * w if cy == 1 else cy + w)
            ins.set_aspect("equal")
            ins.set_xticks([])
            ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_linewidth(0.5)
                sp.set_color(MUTED)
            ax.indicate_inset_zoom(ins, edgecolor=MUTED, linewidth=0.5, alpha=0.8)
        print(f"secthree {o['p']} at p = {ps}: {len(seen)} boxes drawn, {len(o['boxes'])} accepted (box, p) pairs, "
              f"dd {o['dd']}, de {o['de']}, worst {o['worst']:.3g}")
    h = [Rectangle((0, 0), 1, 1, facecolor=FILL["d"]), Rectangle((0, 0), 1, 1, facecolor=FILL["e"]),
         Rectangle((0, 0), 1, 1, facecolor=ZONE["d"]), Rectangle((0, 0), 1, 1, facecolor=ZONE["e"])]
    fig.legend(h, [r"box, bound by $V_p(d)$", r"box, bound by $V_p(e_{12})$", r"$U_d$", r"$U_e$"], loc="outside lower center",
               ncol=4, frameon=False, fontsize=8, handlelength=1.2)
    fig.savefig(os.path.join(OUT, "secthree.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------- the section thresholds in every dimension
def secthresholds():
    import re
    import sys
    from fractions import Fraction
    res = os.path.join(ROOT, "results", "rig")
    sys.path.insert(0, os.path.join(ROOT, "code", "rig"))
    import cross_sweep
    rate = json.load(open(os.path.join(res, "sec_rate.log")))
    p0, Ls = rate["p0"], (rate["L_lo"] + rate["L_hi"]) / 2
    exact = {n: float(Fraction(json.loads(open(os.path.join(res, f"sec{n}_cross.log")).read())["p_flat"])) for n in (3, 4)}
    recs = [json.loads(l) for l in open(os.path.join(res, "cross_sweep.jsonl")) if not l.startswith("#")]
    recs = {(Fraction(r["p"][0]), Fraction(r["p"][1])): r for r in recs
            if r["ok"] and r["SB"] == 32 and r["code"] == cross_sweep.code_hash()}
    cres = cross_sweep.analyse(cross_sweep.chain(recs), 32)
    ns = list(range(5, 32))
    lo = [n * (p0 - float(cres[n]["hi"])) for n in ns]
    hi = [n * (p0 - float(cres[n]["lo"])) for n in ns]
    fl = [(int(m.group(1)), float(m.group(2))) for m in
          re.finditer(r"n=\s*(\d+)\s+p'\(n\) ~ ([\d.]+)", open(os.path.join(ROOT, "results", "explore_secn.txt")).read())]
    fig, ax = plt.subplots(figsize=(6.1, 2.5))
    ax.axhline(Ls, color=MUTED, linewidth=1, linestyle="--")
    ax.text(97, Ls - 3, r"$L_s=195.01\ldots$", va="top", ha="right", color=MUTED, fontsize=8)
    ax.vlines(ns, lo, hi, color=BLUE, linewidth=1.6)
    ax.plot(list(exact) + ns, [n * (p0 - p) for n, p in exact.items()] + [(a + b) / 2 for a, b in zip(lo, hi)], "o",
            color=BLUE, markersize=2.6, label="certified")
    ax.plot([n for n, _ in fl], [n * (p0 - p) for n, p in fl], "o", markerfacecolor="none", markeredgecolor=ORANGE,
            markersize=4.5, markeredgewidth=0.9, label="floating point")
    ax.set_xscale("log")
    ax.set_xlim(2.7, 110)
    ax.set_ylim(50, 205)
    ax.set_xticks([3, 4, 5, 10, 20, 31, 50, 100])
    ax.set_xticklabels(["3", "4", "5", "10", "20", "31", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"$n\,(p_0-p'(n))$")
    ax.grid(axis="y", color="#e4e3df", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "secthresholds.pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    print("secthresholds:", ", ".join(f"{n}: [{a:.1f}, {b:.1f}]" for n, a, b in zip(ns, lo, hi)), f"L_s = {Ls:.3f}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    proof_map()
    profile()
    convexity()
    three()
    thresholds()
    secthree()
    secthresholds()
