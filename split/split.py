#!/usr/bin/env python3
"""Split paper/ into paper-projections/ (Part I) and paper-sections/ (Part II).

Every change to the reviewed text is an explicit, asserted replacement in this file (rep) or a cut by anchors
(cut_between); everything else is copied byte for byte. The new text (the two introductions, the abstracts, the
preliminaries of Part II, the Use of AI sections) is in new_text.py. Run from anywhere:

    python3 split.py            # writes the two folders (existing files are overwritten, nothing is deleted)

paper/ is only read.
"""
import os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository: split/ is one of its folders
SRC = os.path.join(REPO, "paper")
A = os.path.join(REPO, "paper-projections")
B = os.path.join(REPO, "paper-sections")
sys.path.insert(0, HERE)
import new_text as NT

CHANGES = []          # (paper, file, description) for the list of changes


def read(name):
    with open(os.path.join(SRC, name)) as f:
        return f.read()


def write(folder, name, text):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name), "w") as f:
        f.write(text)


def rep(s, old, new, where, count=1):
    """replace exactly `count` occurrences of old by new, and record the change"""
    n = s.count(old)
    if n != count:
        raise SystemExit(f"{where}: expected {count} occurrence(s), found {n}: {old[:90]!r}")
    CHANGES.append((where, old, new))
    return s.replace(old, new)


def cut_between(s, start, end, where, keep_end=True):
    """remove the text from the first occurrence of `start` up to (not including, if keep_end) `end`"""
    i = s.index(start)
    j = s.index(end, i + len(start))
    if not keep_end:
        j += len(end)
    CHANGES.append((where, "CUT: " + s[i:i + 100].replace("\n", " ") + " ... " + s[max(i, j - 80):j].replace("\n", " "),
                    f"({j - i} characters removed)"))
    return s[:i] + s[j:], s[i:j]


def lines(s, a, b):
    """lines a..b (1-based, inclusive) of s, with the trailing newline"""
    L = s.split("\n")
    return "\n".join(L[a - 1:b]) + "\n"


def copy(folder, name):
    shutil.copyfile(os.path.join(SRC, name), os.path.join(folder, name))


# ---------------------------------------------------------------------------------------------- Part I: projections
def part_one():
    W = "I"
    os.makedirs(os.path.join(A, "figures"), exist_ok=True)
    for f in ("preamble.tex", "numbers.tex", "q0table.tex", ".latexmkrc", ".gitignore", "sec-prelim.tex", "sec-proof.tex",
              "sec-one.tex", "sec-middle.tex", "sec-two.tex", "sec-uniform.tex", "sec-three.tex", "sec-four.tex",
              "sec-five.tex", "app-profile.tex"):
        copy(A, f)
    for f in ("thresholds.pdf", "convexity.pdf", "profile.pdf", "proof_map.pdf", "three.pdf"):
        shutil.copyfile(os.path.join(SRC, "figures", f), os.path.join(A, "figures", f))

    # sec-large, sec-mid: the uniqueness lemma has a single statement in Part I
    for f in ("sec-large.tex", "sec-mid.tex"):
        s = read(f)
        s = rep(s, r"\cref{lem:unique}(i)", r"\cref{lem:unique}", f"{W} {f}")
        if f == "sec-mid.tex":
            # Here Q(s) = (pi/2) s^{5/2} F''(s), while Sections 8 and 13 of Part I
            # use the same letter for (pi sqrt(s)/2) F''(s); this one is renamed.
            s = rep(s, r"\mathcal Q", r"\widehat{\mathcal Q}", f"{W} {f}", count=7)
        write(A, f, s)

    # ---- introduction
    s = read("sec-intro.tex")
    intro = lines(s, 1, 46) + "\n" + NT.I_SECTIONS_BACKGROUND + "\n" + lines(s, 65, 105) + "\n"
    intro += NT.I_NEAR2 + "\n"
    l124 = lines(s, 124, 124)
    l124 = rep(l124, r"which \citet[Remarks after Theorems~1.1 and~1.2]{koenig2024hyperplane} computed for sections and for projections.",
               r"which \citet[Remark after Theorem~1.2]{koenig2024hyperplane} computed.", f"{W} intro")
    l124 = rep(l124, r"for projections of $B_q^n$ and for sections of $B_p^n$ alike, the coordinate hyperplanes give the largest volume and the diagonal ones the smallest below $2$, and the other way around above $2$.",
               r"the coordinate hyperplanes give the largest projection and the diagonal ones the smallest below $2$, and the other way around above $2$.", f"{W} intro")
    l124 = rep(l124, r"Of these eight statements (coordinate or diagonal hyperplanes, largest or smallest volume, exponents below or above $2$, for projections and for sections), six are known for all exponents on the relevant side of $2$ and in every dimension: for projections, all but the minimality of the diagonal projections for $q<2$ are due to \citet{barthe2002hyperplane}; for sections, the extremality of the coordinate sections follows from the monotonicity theorem of \citet{meyer1988sections}, and the minimality of the diagonal sections for $p<2$ is due to \citet{koldobsky1998application} (see the survey of \citet{nayar2023extremal}). The remaining two are the parts near $2$ of \cref{conj:ent,conj:sec}. Parts (ii) and (iii) prove both on ranges of exponents independent of the dimension.",
               r"Of these four statements (coordinate or diagonal hyperplanes, exponents below or above $2$), three are known for all exponents on the relevant side of $2$ and in every dimension: all but the minimality of the diagonal projections for $q<2$ are due to \citet{barthe2002hyperplane}. The remaining one is the part near $2$ of \cref{conj:ent}, and part (ii) proves it on a range of exponents independent of the dimension.", f"{W} intro")
    l124 = rep(l124, r" Likewise, with Theorem~1(A) of \citet{brazitikos2026dimension}, a section of $B_p^n$ of maximal volume is known in every dimension $n\ge3$ for every $p\in(2,\frac52]\cup[p_0,\infty)$. To our knowledge, for $2<p<p_0$ and $n\ge3$ the maximal sections had so far been identified only in the asymptotic sense of Theorem~1(B) of \citet{brazitikos2026dimension}; we determine a maximal section for every $p>2$ in every dimension $n\ge3$ (\cref{thm:secthree,thm:secfour,thm:secall} below).",
               r" The same expansion holds for the hyperplane sections of $B_p^n$, and the maximal sections are determined for $2<p\le\frac52$ in every dimension at once, and then for every $p>2$, in the companion paper \citep{hernanz2026sections}.", f"{W} intro")
    intro += l124 + "\n"
    l126 = lines(s, 126, 126)
    l126, _ = cut_between(l126, r" For (iii) we use the bound for sections", "\n", f"{W} intro")
    l126 = rep(l126, r"Parts (ii) and (iii) are proved in the same way. For (ii) we use", r"For (ii) we use", f"{W} intro")
    intro += l126 + "\n" + lines(s, 128, 159) + "\n"
    l156 = r"By \cref{lem:unique}(i) this number is $q_0(n)$"
    intro = rep(intro, l156, r"By \cref{lem:unique} this number is $q_0(n)$", f"{W} intro")
    # the corollary: part (i) of the old one, with its proof
    l206 = lines(s, 206, 206)
    i = l206.index("(i) The first claim"); j = l206.index(" (ii) For $p\\ge p_0$")
    proof_i = l206[i + 4:j]
    l200 = lines(s, 200, 200)
    stmt_i = l200[l200.index("\\item ") + 6:].strip()
    CHANGES.append((f"{W} intro", "COROLLARY: part (i) of the old corollary and its proof, as the whole statement", ""))
    intro += NT.I_COROLLARY.replace("@PROOF@", proof_i).replace("@STATEMENT@", stmt_i) + "\n"
    intro += lines(s, 211, 246) + "\n"
    l248 = lines(s, 248, 248)
    l248 = rep(l248, r"\cref{sec:uniform} part (ii) and \cref{sec:sections} part (iii); \cref{sec:threshold}", r"and \cref{sec:uniform} part (ii); \cref{sec:threshold}", f"{W} intro")
    l248 = rep(l248, r"from which \cref{thm:conj} follows as shown above, \cref{sec:secthree,sec:secfour,sec:secn} prove \cref{thm:secthree,thm:secfour,thm:secall}, and \cref{sec:computation}",
               r"from which \cref{thm:conj} follows as shown above, and \cref{sec:computation}", f"{W} intro")
    intro += l248
    write(A, "sec-intro.tex", intro)

    # ---- Section 7
    s = read("sec-first.tex")
    s = rep(s, r"In this section we prove part (i) of \cref{thm:near2} and collect the facts about sections that \cref{sec:sections} uses; parts (ii) and (iii) are proved in \cref{sec:uniform,sec:sections}.",
            r"In this section we prove part (i) of \cref{thm:near2}; part (ii) is proved in \cref{sec:uniform}.", f"{W} sec-first")
    s, _ = cut_between(s, "For sections we also use, with $\\varepsilon$ and $Y$ as before,", "\\subsection{The derivative at the Gaussian}", f"{W} sec-first")
    s = rep(s, r"Then $\alpha\mapsto\E f(Z)$ and $\alpha\mapsto\E f(\tilde Z)$ are continuously differentiable on $(0,1)$, and",
            r"Then $\alpha\mapsto\E f(Z)$ is continuously differentiable on $(0,1)$, and", f"{W} sec-first")
    s = rep(s, "  \\begin{align*}\n    \\frac{\\dd}{\\dd\\alpha}\\E f(Z)\\Big|_{\\alpha=\\frac12}&=\\E\\big[f(G)\\Lambda(G)\\big]+\\E\\big[f'(G)\\,G\\,\\big(1-\\Lambda(G)\\big)\\big],\\\\\n    \\frac{\\dd}{\\dd\\alpha}\\E f(\\tilde Z)\\Big|_{\\alpha=\\frac12}&=\\E\\big[f(G)\\Lambda(G)\\big]-\\E\\big[f'(G)\\,G\\,\\big(3-\\Lambda(G)\\big)\\big].\n  \\end{align*}\n",
            "  \\[\n    \\frac{\\dd}{\\dd\\alpha}\\E f(Z)\\Big|_{\\alpha=\\frac12}=\\E\\big[f(G)\\Lambda(G)\\big]+\\E\\big[f'(G)\\,G\\,\\big(1-\\Lambda(G)\\big)\\big].\n  \\]\n", f"{W} sec-first")
    s, _ = cut_between(s, r" For $\tilde Z$ the same argument applies with $z=y^\alpha/\sqrt{\tilde m_2(\alpha)}$", "\n\\end{proof}", f"{W} sec-first")
    s, _ = cut_between(s, "\\subsection{Regularity}", "\\subsection{Proof of \\texorpdfstring{\\cref*{thm:near2}}{the theorem near 2}(i)}", f"{W} sec-first")
    s = rep(s, r"Part (i) follows from \cref{prop:first,prop:firstsec}, as explained after each of them.", r"Part (i) follows from \cref{prop:first}, as explained after it.", f"{W} sec-first")
    s = rep(s, r"\Cref{sec:uniform,sec:sections} reach ranges of exponents independent of $n$ through the bounds of Haagerup and of Ball, and the convexity of the corresponding one-variable functions.",
            r"\Cref{sec:uniform} reaches a range of exponents independent of $n$ through the bound of Haagerup and the convexity of the corresponding one-variable function.", f"{W} sec-first")
    write(A, "sec-first.tex", s)

    # ---- Section 10
    s = read("sec-threshold.tex")
    s, _ = cut_between(s, "\\begin{remark}\n  \\label{rem:sections-threshold}", "The thresholds $q_0(n)$ and $p'(n)$ are the only candidates", f"{W} sec-threshold")
    s = rep(s, r"The thresholds $q_0(n)$ and $p'(n)$ are the only candidates for the thresholds of \cref{conj:ent,conj:sec}. The following lemma shows that it suffices to compare the two candidate hyperplanes on $[\frac43,2)$, respectively on $(2,26.3]$, to prove that these thresholds are unique.",
            r"The threshold $q_0(n)$ is the only candidate for the threshold of \cref{conj:ent}. The following lemma shows that it suffices to compare the two candidate hyperplanes on $[\frac43,2)$ to prove that this threshold is unique.", f"{W} sec-threshold")
    s = rep(s, "\\begin{lemma}[Uniqueness of the thresholds]\n  \\label{lem:unique}\n  Let $n\\ge3$.\n  \\begin{enumerate}[label=(\\roman*)]\n    \\item Suppose that for some $q_*",
            "\\begin{lemma}[Uniqueness of the threshold]\n  \\label{lem:unique}\n  Let $n\\ge3$. Suppose that for some $q_*", f"{W} sec-threshold")
    s, _ = cut_between(s, "    \\item Suppose that for some $p_*\\in(2,26.3)$", "\\end{lemma}", f"{W} sec-threshold")
    s = rep(s, r"Two projections that both have minimal volume at the same exponent have the same volume, and so do two sections that both have maximal volume." + "\n\n  (i) Let $t\\ne q_*$",
            r"Two projections that both have minimal volume at the same exponent have the same volume. Let $t\ne q_*$", f"{W} sec-threshold")
    s, _ = cut_between(s, "\n\n  (ii) Let $t\\ne p_*$ be a real number", "\n\\end{proof}", f"{W} sec-threshold")
    s = s[:s.index("\\subsection{The section thresholds for large")].rstrip("\n") + "\n"
    CHANGES.append((f"{W} sec-threshold", "CUT: the subsection `The section thresholds for large n' (to Part II)", ""))
    write(A, "sec-threshold.tex", s)

    # ---- Section 19
    s = read("sec-computation.tex")
    s = rep(s, r"Integrals of analytic functions are computed with Arb's rigorous integrator \citep{johansson2018numerical}, except in \cref{sec:secfour}, where Gauss--Legendre rules with explicit error bounds are applied to the coefficients of Taylor models.",
            r"Integrals of analytic functions are computed with Arb's rigorous integrator \citep{johansson2018numerical}.", f"{W} sec-computation")
    for key in (r"\cref{prop:cvxsec}(a)", r"\cref{prop:cvxsec}(b)", r"\cref{prop:oddsec}", r"\cref{tab:farsec}; constants", r"\cref{prop:sections-rate}",
                r"\cref{prop:secthree-max}", r"\cref{prop:secthree-cross}", r"\cref{prop:secfour-max}", r"\cref{prop:secfour-cross}", r"\cref{prop:secn-max}", r"\cref{prop:secn-cross}"):
        i = s.index("    " + key); j = s.index("\n", i) + 1
        CHANGES.append((f"{W} sec-computation", "TABLE ROW REMOVED: " + s[i:j].strip(), ""))
        s = s[:i] + s[j:]
    s = rep(s, r"the cell bounds of \cref{sec:mid}, the bounds $\tau$ and $K$ and the final inequality of \cref{lem:secfour-local}, and the odd checks, box bounds and cell inequalities of \cref{sec:secn}.",
            r"and the cell bounds of \cref{sec:mid}.", f"{W} sec-computation")
    s = rep(s, r" ($10^{-250}$, or $10^{-60}$ in the program of \cref{sec:mid}, or $10^{-25}$ for each factor of a product in the program of \cref{sec:secn})",
            r" ($10^{-250}$, or $10^{-60}$ in the program of \cref{sec:mid})", f"{W} sec-computation")
    s = rep(s, r"\texttt{largeN.py}, \texttt{cvxL.py}, those of \cref{sec:unifcomp,sec:seccomp}, the programs \texttt{sec3*.py} of \cref{sec:secthree} and \texttt{sec\_rate.py} of \cref{sec:sections-rate} are written in Python",
            r"\texttt{largeN.py}, \texttt{cvxL.py} and those of \cref{sec:unifcomp} are written in Python", f"{W} sec-computation")
    s = rep(s, r"and its integrator for \cref{lem:contour}, its analog for sections, and the planar integrals of \cref{sec:secthree-planar}; the other programs are written in C (\texttt{n4p} and \texttt{n5p} are \texttt{n3p} compiled for dimensions four and five; \texttt{s4}, for \cref{sec:secfour}, uses the Taylor models in the exponent described there, and so do \texttt{bg} and \texttt{cross}, for \cref{sec:secn}), and are run",
            r"and its integrator for \cref{lem:contour}; the other programs are written in C (\texttt{n4p} and \texttt{n5p} are \texttt{n3p} compiled for dimensions four and five), and are run", f"{W} sec-computation")
    s = rep(s, r"the monotonicity in \cref{sec:mid-cross}, and \cref{sec:secthree,sec:secfour,sec:secn}), and perturbation arguments that are uniform by construction (\cref{prop:z,prop:ng,prop:cvx,prop:odd,prop:cvxsec,prop:oddsec}).",
            r"and the monotonicity in \cref{sec:mid-cross}), and perturbation arguments that are uniform by construction (\cref{prop:z,prop:ng,prop:cvx,prop:odd}).", f"{W} sec-computation")
    s = rep(s, "\\text{\\coderepo}\n\\]\nand the programs",
            "\\text{\\coderepo}\n\\]\nwhich is shared with the companion paper \\citep{hernanz2026sections}. The programs", f"{W} sec-computation")
    write(A, "sec-computation.tex", s)

    # ---- main file and bibliography
    m = read("main.tex")
    m = rep(m, lines(m, 37, 38), NT.I_TITLE, f"{W} main")
    i = m.index("\\begin{abstract}"); j = m.index("\\end{abstract}")
    m = m[:i] + "\\begin{abstract}\n" + NT.I_ABSTRACT + m[j:]
    CHANGES.append((f"{W} main", "ABSTRACT: new", ""))
    m = rep(m, r"\textit{Keywords.} Hyperplane projections, hyperplane sections, $\ell_{\!p}$ balls,", r"\textit{Keywords.} Hyperplane projections, $\ell_{\!p}$ balls,", f"{W} main")
    for f in ("sec-sections", "sec-secthree", "sec-secfour", "sec-secn"):
        m = rep(m, "\\input{%s}\n" % f, "", f"{W} main")
    m = rep(m, "\\appendix\n", NT.USE_OF_AI + "\n\\appendix\n", f"{W} main")
    write(A, "main.tex", m)
    b = read("references.bib")
    write(A, "references.bib", b.rstrip("\n") + "\n\n" + NT.BIB_SECTIONS)


# ------------------------------------------------------------------------------------------------ Part II: sections
EXT = {}      # labels of Part I used in Part II (filled by part_two, checked against Part I's aux by check.py)


def part_two():
    import part_two as P2
    P2.build(sys.modules[__name__])


def numbers_for(folder):
    """numbers.tex of a paper: the lines of paper/numbers.tex whose macro that paper uses (the others are left out)"""
    import glob
    import re
    used = set()
    for path in glob.glob(os.path.join(folder, "*.tex")):
        if os.path.basename(path) != "numbers.tex":
            with open(path) as f:
                used |= set(re.findall(r"\\(num[A-Za-z]+)", f.read()))
    out, kept, dropped = [], 0, 0
    for line in read("numbers.tex").split("\n"):
        m = re.match(r"\\newcommand\{\\(num[A-Za-z]+)\}", line)
        if m and m.group(1) not in used:
            dropped += 1
            continue
        kept += bool(m)
        if line.startswith("% Generated by code/paper_numbers.py"):
            line += "\n% Copied by split.py: only the numbers that this paper uses."
        out.append(line)
    write(folder, "numbers.tex", "\n".join(out))
    defined = set(re.findall(r"\\newcommand\{\\(num[A-Za-z]+)\}", "\n".join(out)))
    assert used <= defined, sorted(used - defined)
    print(os.path.basename(folder), "numbers.tex:", kept, "macros kept,", dropped, "left out")


if __name__ == "__main__":
    part_one()
    if os.path.exists(os.path.join(HERE, "part_two.py")):
        part_two()
    numbers_for(A)
    if os.path.exists(B):
        numbers_for(B)
    with open(os.path.join(HERE, "CHANGES.txt"), "w") as f:
        for where, old, new in CHANGES:
            f.write(f"== {where}\n- {old}\n+ {new}\n\n")
    print(len(CHANGES), "recorded changes")
