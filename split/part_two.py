"""Part II (sections): built from the reviewed text of paper/ by cuts and listed replacements."""
import os, re, shutil
import new_text as NT

W = "II"
# labels of Part I that Part II refers to; @Ilabel@ prints "Lemma~I.8.4", @Nlabel@ prints "I.8.4"
EXT_LABELS = set()


def I(label):
    EXT_LABELS.add(label); return "\\Iref{%s}" % label


def Nn(label):
    EXT_LABELS.add(label); return "\\Inum{%s}" % label


def expand(text):
    """@Ilabel@ -> \\Iref{label}, @Nlabel@ -> \\Inum{label}"""
    text = re.sub(r"@I([a-zA-Z:\-0-9]+)@", lambda m: I(m.group(1)), text)
    return re.sub(r"@N([a-zA-Z:\-0-9]+)@", lambda m: Nn(m.group(1)), text)


def build(S):
    rep, cut_between, lines, read, write, B, SRC, CH = S.rep, S.cut_between, S.lines, S.read, S.write, S.B, S.SRC, S.CHANGES
    os.makedirs(os.path.join(B, "figures"), exist_ok=True)
    for f in ("preamble.tex", "numbers.tex", ".latexmkrc", ".gitignore"):
        shutil.copyfile(os.path.join(SRC, f), os.path.join(B, f))
    for f in ("secthresholds.pdf", "secthree.pdf"):
        shutil.copyfile(os.path.join(SRC, "figures", f), os.path.join(B, "figures", f))

    def ext(s, where, table):
        """table: list of (old, new, count); every external reference is rewritten explicitly"""
        for old, new, count in table:
            s = rep(s, old, expand(new), where, count)
        return s

    # ------------------------------------------------------------------ Section 3: near 2 (old Section 9)
    s = read("sec-sections.tex")
    s = ext(s, f"{W} sec-sections", [
        (r"\cref{thm:near2}(iii)", r"\cref{thm:near2}(ii)", 3),
        (r"\cref{sec:uniform}", "@Isec:uniform@", 8),
        (r"\eqref{eq:N12}", "@Ieq:N12@", 1),
        (r"\eqref{eq:key}, \cref{lem:tangent,prop:odd}", "@Ieq:key@, @Ilem:tangent@ and @Iprop:odd@", 1),
        (r"\eqref{eq:key}", "@Ieq:key@", 1),
        (r"\cref{lem:Fder}", "@Ilem:Fder@", 1),
        (r"\cref{lem:tangent}", "@Ilem:tangent@", 1),
        (r"\cref{lem:hess,lem:third}", "Lemmas~@Nlem:hess@ and~@Nlem:third@", 1),
        (r"The programs are \texttt{cvx\_sec.py}, \texttt{tangent\_sec.py} and \texttt{oddn\_sec.py}, which follow those of \cref{sec:unifcomp}; we list the differences.",
         r"The programs \texttt{cvx\_sec.py}, \texttt{tangent\_sec.py} and \texttt{oddn\_sec.py} follow those of @Isec:unifcomp@; we list the differences.", 1),
        (r"\cref{lem:contour}", "@Ilem:contour@", 1),
        (r"\cref{lem:tails}", "@Ilem:tails@", 2),
        (r"\cref{lem:farj}", "@Ilem:farj@", 1),
        (r"\cref{prop:cvx}", "@Iprop:cvx@", 2),
        (r"\cref{prop:odd}", "@Iprop:odd@", 2),
    ])
    write(B, "sec-sections.tex", s)

    # ------------------------------------------------------------------ Sections 5-7
    s = read("sec-secthree.tex")
    s = ext(s, f"{W} sec-secthree", [
        (r"\cref{thm:near2}(iii)", r"\cref{thm:near2}(ii)", 1),
        (r"$d$ and $e_{12}$ are as in \cref{sec:three}, $F=", r"$d=(1,1,1)/\sqrt3$, $e_{12}=(e_1+e_2)/\sqrt2$, $F=", 1),
        (r"As in \cref{sec:three}, we treat", r"As in @Isec:three@, we treat", 1),
    ])
    write(B, "sec-secthree.tex", s)
    s = read("sec-secfour.tex")
    s = ext(s, f"{W} sec-secfour", [(r"\cref{thm:near2}(iii)", r"\cref{thm:near2}(ii)", 1)])
    write(B, "sec-secfour.tex", s)
    s = read("sec-secn.tex")
    s = ext(s, f"{W} sec-secn", [
        (r"\cref{thm:near2}(iii)", r"\cref{thm:near2}(ii)", 1),
        (r"\cref{lem:unique}(ii)", r"\cref{lem:unique}", 1),
        (r"\eqref{eq:N12}", "@Ieq:N12@", 1),
    ])
    write(B, "sec-secn.tex", s)

    # ------------------------------------------------------------------ Section 2: from old Section 7
    s = read("sec-first.tex")
    i = s.index("\\subsection{Regularity}"); j = s.index("\\subsection{Proof of \\texorpdfstring{\\cref*{thm:near2}}")
    body = s[i:j]
    CH.append((f"{W} sec-first", "NEW HEAD: definitions of Z~, m~_2, psi~, Lambda and the lemma on the derivative at the Gaussian for Z~ only, with its proof written out (new_text.II_FIRST_HEAD)", ""))
    body = rep(body, r"For sections we need the following bounds for the characteristic function $\tilde\psi$ of $\tilde Z$.",
               r"We need the following bounds for the characteristic function $\tilde\psi$ of $\tilde Z$.", f"{W} sec-first")
    body = rep(body, r"In this subsection we write $r$ for the exponent of the ball, to avoid a clash with $p=q/(q-1)$.",
               r"In this subsection and in \cref{sec:sections} we write $r$ for the exponent of the ball, as in Part~I, where $p$ denotes the conjugate exponent $q/(q-1)$.", f"{W} sec-first")
    body = rep(body, r"With $\alpha=1/r$, \cref{prop:firstsec} and \eqref{eq:secvol} give the formula for sections in \cref{thm:near2}(i). That the two formulas agree is consistent with polarity:",
               expand(r"With $\alpha=1/r$, for which $\alpha-\frac12=-\frac{r-2}4+o(r-2)$, \cref{prop:firstsec} and \eqref{eq:secvol} give \cref{thm:near2}(i). The same formula holds for projections (@Ithm:near2@(i)). That the two formulas agree is consistent with polarity:"), f"{W} sec-first")
    body = rep(body, r"as it is by (i). Our proofs do not use this.", r"as it is by the two formulas. Our proofs do not use this.", f"{W} sec-first")
    tail = s[j:]
    tail = rep(tail, r"Part (i) follows from \cref{prop:first,prop:firstsec}, as explained after each of them.", r"Part (i) follows from \cref{prop:firstsec}, as explained after it.", f"{W} sec-first")
    tail = rep(tail, r"the gap $H(d_n)-H(a)$ between the diagonal and a nearby unit vector $a$ is of order $\abs{a-d_n}^2/n$.",
               r"the gap $H(d_n)-H(a)$ between the diagonal unit vector $d_n=(e_1+\dots+e_n)/\sqrt n$ and a nearby unit vector $a$ is of order $\abs{a-d_n}^2/n$.", f"{W} sec-first")
    tail = rep(tail, r"\Cref{sec:uniform,sec:sections} reach ranges of exponents independent of $n$ through the bounds of Haagerup and of Ball, and the convexity of the corresponding one-variable functions.",
               r"\Cref{sec:sections} reaches a range of exponents independent of $n$ through the bound of Ball and the concavity of the corresponding one-variable function.", f"{W} sec-first")
    write(B, "sec-first.tex", expand(NT.II_FIRST_HEAD) + body + tail)

    # ------------------------------------------------------------------ Section 4: thresholds, from old Section 10
    s = read("sec-threshold.tex")
    i = s.index("\\begin{remark}\n  \\label{rem:sections-threshold}"); j = s.index("\\end{remark}", i) + len("\\end{remark}\n")
    remark = s[i:j]
    remark = rep(remark, r"The argument for the last claim of (ii) applies to sections as well. For $n\ge3$ let",
                 expand(r"The argument for the last claim of @Ithm:threshold@(ii) applies to sections as well. For $n\ge3$ let"), f"{W} sec-thresholds")
    remark = rep(remark, r"\cref{thm:near2}(iii)", r"\cref{thm:near2}(ii)", f"{W} sec-thresholds")
    bridge = "\nThe threshold $p'(n)$ is the only candidate for the threshold of \\cref{conj:sec}. The following lemma shows that it suffices to compare the two candidate hyperplanes on $(2,26.3]$ to prove that this threshold is unique.\n\n"
    CH.append((f"{W} sec-thresholds", r"The thresholds $q_0(n)$ and $p'(n)$ are the only candidates ... respectively on $(2,26.3]$, to prove that these thresholds are unique.", bridge.strip()))
    i = s.index("\\begin{lemma}[Uniqueness of the thresholds]"); j = s.index("\\subsection{The section thresholds for large")
    lem = s[i:j]
    lem = rep(lem, "\\begin{lemma}[Uniqueness of the thresholds]\n  \\label{lem:unique}\n  Let $n\\ge3$.\n  \\begin{enumerate}[label=(\\roman*)]\n",
              "\\begin{lemma}[Uniqueness of the threshold]\n  \\label{lem:unique}\n  Let $n\\ge3$.", f"{W} sec-thresholds")
    lem, _ = cut_between(lem, "    \\item Suppose that for some $q_*\\in(\\frac43,2)$", "    \\item Suppose that for some $p_*\\in(2,26.3)$", f"{W} sec-thresholds")
    lem = rep(lem, "    \\item Suppose that for some $p_*\\in(2,26.3)$", " Suppose that for some $p_*\\in(2,26.3)$", f"{W} sec-thresholds")
    lem = rep(lem, "\n  \\end{enumerate}\n\\end{lemma}", "\n\\end{lemma}", f"{W} sec-thresholds")
    lem = rep(lem, r"Two projections that both have minimal volume at the same exponent have the same volume, and so do two sections that both have maximal volume.",
              r"Two sections that both have maximal volume at the same exponent have the same volume.", f"{W} sec-thresholds")
    lem, _ = cut_between(lem, "\n\n  (i) Let $t\\ne q_*$", "\n\n  (ii) Let $t\\ne p_*$", f"{W} sec-thresholds")
    lem = rep(lem, "\n\n  (ii) Let $t\\ne p_*$ be a real number", " Let $t\\ne p_*$ be a real number", f"{W} sec-thresholds")
    rate = s[j:]
    rate = rep(rate, r"\subsection{The section thresholds for large \texorpdfstring{$n$}{n}}", r"\subsection{The thresholds for large \texorpdfstring{$n$}{n}}", f"{W} sec-thresholds")
    rate = rep(rate, r"The rate in \cref{thm:threshold}(iii) has a counterpart for sections, with $p_0$ in place of $\frac43$ and Ball's function in place of Haagerup's.",
               expand(r"The rate of the thresholds of the projections (@Ithm:threshold@(iii)) has a counterpart for sections, with $p_0$ in place of $\frac43$ and Ball's function in place of Haagerup's."), f"{W} sec-thresholds")
    rate = rep(rate, r"For projections, the corresponding constant is $L=0.457\ldots$ in the variable $q$ (\cref{thm:threshold}(iii)), where",
               expand(r"For projections, the corresponding constant is $L=0.457\ldots$ in the variable $q$ (@Ithm:threshold@(iii)), where"), f"{W} sec-thresholds")
    write(B, "sec-thresholds.tex", NT.II_THRESHOLDS_HEAD + remark + bridge + lem + rate)

    # ------------------------------------------------------------------ Section 8: computations, from old Section 19
    s = read("sec-computation.tex")
    i = s.index("\\begin{table}[p]"); head = s[:i]
    j = s.index("\\subsection{Double precision}")
    table = s[i:j]
    table = rep(table, r" Here $\bar a<2^{-1/2}$ is the rational number of the proof of \cref{lem:rad1}.", "", f"{W} sec-computation")
    table = rep(table, "\\begin{table}[p]", "\\begin{table}[!ht]", f"{W} sec-computation")
    keep = ("prop:cvxsec", "prop:oddsec", "tab:farsec", "prop:sections-rate", "prop:secthree-", "prop:secfour-", "prop:secn-")
    out = []
    for line in table.split("\n"):
        if line.startswith("    \\cref{") and not any(k in line.split("&")[0] for k in keep):
            continue
        out.append(line)
    table = "\n".join(out)
    CH.append((f"{W} sec-computation", "TABLE: only the rows of the sections part are kept", ""))
    k = s.index("Let $u=2^{-53}$."); l = s.index("The inner loop of Region~II evaluates")
    rules = s[k:l]
    rules = rep(rules, r" ($10^{-250}$, or $10^{-60}$ in the program of \cref{sec:mid}, or $10^{-25}$ for each factor of a product in the program of \cref{sec:secn})",
                r" ($10^{-250}$, or $10^{-25}$ for each factor of a product in the program of \cref{sec:secn})", f"{W} sec-computation")
    rules = rep(rules, r" In Region~II, where one cell can require $10^8$ terms, the terms are added in blocks of $4096$, each block is multiplied by $1-10^{-12}$, and the at most $4\cdot10^5$ blocks are added and multiplied by $1-10^{-10}$. One step is of a different kind: \texttt{largeN.py} and \texttt{cvxL.py} read the tail bound that \texttt{rS} prints with seven significant digits and add to it, in doubles, $10^{-6}$ times its absolute value, which exceeds the rounding of the printout (at most $5\cdot10^{-7}$ relative) together with the four roundings of this step; the other printed values that they read are moved outward by at least one unit of the last printed digit, in ball arithmetic.", "", f"{W} sec-computation")
    CH.append((f"{W} sec-computation", "CUT: Lemma on the exponential (used only by a program of Part I), the subsections on the characteristic function of X and on the integrals of Part I", ""))
    m = s.index("\\subsection{Reproducibility}")
    repro = s[m:]
    repro = rep(repro, "\\text{\\coderepo}\n\\]\nand the programs",
                "\\text{\\coderepo}\n\\]\nwhich is shared with Part~I. The programs", f"{W} sec-computation")
    write(B, "sec-computation.tex", head + table + expand(NT.II_COMP_DOUBLE) + rules + NT.II_COMP_PROGRAMS + repro)

    # ------------------------------------------------------------------ Section 1: introduction
    s = read("sec-intro.tex")
    l48 = lines(s, 48, 48)
    l48 = rep(l48, r"The twin question for sections asks for the maximal hyperplane sections of $B_p^n$, $p>2$ (when we discuss sections, $p$ is the exponent of the ball, not the conjugate exponent of $q$). There, Ball's hyperplane",
              r"Ball's hyperplane", f"{W} intro")
    intro = NT.II_OPENING + l48 + lines(s, 49, 62)
    l62 = lines(s, 63, 63)
    l62 = rep(l62, r"As for projections, for $n\ge3$ we let", r"For $n\ge3$ we let", f"{W} intro")
    intro += l62 + "\n" + NT.II_NEAR2 + "\n"
    l124 = lines(s, 124, 124)
    l124 = rep(l124, r"which \citet[Remarks after Theorems~1.1 and~1.2]{koenig2024hyperplane} computed for sections and for projections.",
               r"which \citet[Remarks after Theorem~1.1]{koenig2024hyperplane} computed.", f"{W} intro")
    l124 = rep(l124, r"for projections of $B_q^n$ and for sections of $B_p^n$ alike, the coordinate hyperplanes give the largest volume and the diagonal ones the smallest below $2$, and the other way around above $2$.",
               r"the coordinate hyperplanes give the largest section and the diagonal ones the smallest below $2$, and the other way around above $2$.", f"{W} intro")
    l124 = rep(l124, r"Of these eight statements (coordinate or diagonal hyperplanes, largest or smallest volume, exponents below or above $2$, for projections and for sections), six are known for all exponents on the relevant side of $2$ and in every dimension: for projections, all but the minimality of the diagonal projections for $q<2$ are due to \citet{barthe2002hyperplane}; for sections, the extremality of the coordinate sections follows from the monotonicity theorem of \citet{meyer1988sections}, and the minimality of the diagonal sections for $p<2$ is due to \citet{koldobsky1998application} (see the survey of \citet{nayar2023extremal}). The remaining two are the parts near $2$ of \cref{conj:ent,conj:sec}. Parts (ii) and (iii) prove both on ranges of exponents independent of the dimension.",
               r"Of these four statements (coordinate or diagonal hyperplanes, exponents below or above $2$), three are known for all exponents on the relevant side of $2$ and in every dimension: the extremality of the coordinate sections follows from the monotonicity theorem of \citet{meyer1988sections}, and the minimality of the diagonal sections for $p<2$ is due to \citet{koldobsky1998application} (see the survey of \citet{nayar2023extremal}). The remaining one is the part near $2$ of \cref{conj:sec}, and part (ii) proves it on a range of exponents independent of the dimension.", f"{W} intro")
    l124, _ = cut_between(l124, r" With \cref{thm:main}(A), the minimal projections of $B_q^n$ are thus determined", r" Likewise, with Theorem~1(A)", f"{W} intro")
    l124 = rep(l124, r" Likewise, with Theorem~1(A) of", r" With Theorem~1(A) of", f"{W} intro")
    l124 = rep(l124, r"a section of $B_p^n$ of maximal volume is known in every dimension", r"a section of $B_p^n$ of maximal volume is thus known in every dimension", f"{W} intro")
    l124, _ = cut_between(l124, r" Since $H((e_1+e_2)/\sqrt2)=\log2$ is smaller than", "\n", f"{W} intro")
    intro += l124 + "\n"
    l126 = lines(s, 126, 126)
    a = l126.index("For (iii) we use the bound for sections")
    m126 = l126[a:]
    m126 = rep(m126, "For (iii) we use the bound for sections", expand("Part (ii) is proved in the same way as its counterpart for projections, @Ithm:near2@(ii), with the bound of Haagerup replaced by the bound for sections"), f"{W} intro")
    intro += m126 + "\n"
    l161 = lines(s, 161, 161)
    l161 = rep(l161, r"By \cref{thm:near2}(iii) and Theorem~1(A)", r"By \cref{thm:near2}(ii) and Theorem~1(A)", f"{W} intro")
    l161 = rep(l161, r"The argument for the last claim of \cref{thm:threshold}(ii), with Theorem~1(A)", expand(r"The argument for the last claim of @Ithm:threshold@(ii), with Theorem~1(A)"), f"{W} intro")
    l161 = rep(l161, r"and the analog of \cref{thm:threshold}(iii) holds as well:", expand(r"and the analog of @Ithm:threshold@(iii) holds as well:"), f"{W} intro")
    intro += l161 + lines(s, 162, 191)
    l191 = lines(s, 192, 192)
    l191 = rep(l191, r"We follow the route of part (iii) of \cref{thm:near2}", r"We follow the route of part (ii) of \cref{thm:near2}", f"{W} intro")
    intro += l191 + "\n"
    l193 = lines(s, 194, 194)
    l193 = rep(l193, r"With \cref{thm:conj} and the results of \citet{barthe2002hyperplane}, \citet{meyer1988sections} and \citet{koldobsky1998application} recalled after \cref{thm:near2}, \cref{thm:secall} completes",
               expand(r"With the minimal projections found in Part~I (@Ithm:conj@), the results of \citet{barthe2002hyperplane} on projections, and those of \citet{meyer1988sections} and \citet{koldobsky1998application} recalled after \cref{thm:near2}, \cref{thm:secall} completes"), f"{W} intro")
    l193 = rep(l193, r"The ranges of exponents in which the diagonal hyperplanes are extremal are the smallest in dimension three ($q_0(n)$ is largest, and $p'(n)$ smallest, at $n=3$), which gives",
               r"The range of exponents in which the diagonal section is maximal is the smallest in dimension three, where $p'(n)$ is smallest, which gives", f"{W} intro")
    intro += l193 + "\n"
    l200 = lines(s, 201, 201)
    stmt = l200[l200.index("\\item ") + 6:].strip()
    l206 = lines(s, 206, 206)
    proof = l206[l206.index(" (ii) For $p\\ge p_0$") + 6:].rstrip("\n")
    CH.append((f"{W} intro", "COROLLARY: part (ii) of the old corollary and its proof, as the whole statement", ""))
    intro += "\\begin{corollary}\n  \\label{cor:dimfree}\n  Let $p>2$. " + stmt + "\n\\end{corollary}\n\n\\begin{proof}\n  " + proof + "\n\\end{proof}\n\n"
    l208 = lines(s, 209, 209)
    l208 = rep(l208, r"Two of the four dimension-free thresholds, $\frac43$ and $p_0$, are attained only as $n\to\infty$; the other two are attained in dimension three.",
               r"Of the two dimension-free thresholds, $p_0$ is attained only as $n\to\infty$, and $p'(3)$ in dimension three.", f"{W} intro")
    intro += l208 + "\n" + expand(NT.II_METHOD)
    write(B, "sec-intro.tex", intro)

    # ------------------------------------------------------------------ main file, bibliography
    m = read("main.tex")
    m = rep(m, lines(m, 37, 38), NT.II_TITLE, f"{W} main")
    i = m.index("\\begin{abstract}"); j = m.index("\\end{abstract}")
    m = m[:i] + "\\begin{abstract}\n" + NT.II_ABSTRACT + m[j:]
    CH.append((f"{W} main", "ABSTRACT: new", ""))
    m = rep(m, r"\textit{Keywords.} Hyperplane projections, hyperplane sections, $\ell_{\!p}$ balls, Khinchin inequality,", r"\textit{Keywords.} Hyperplane sections, $\ell_{\!p}$ balls,", f"{W} main")
    m = rep(m, "52A40 (primary); 52A20, 52A38, 60E15, 65G30 (secondary).", "52A40 (primary); 52A20, 52A38, 65G30 (secondary).", f"{W} main")
    i = m.index("\\input{sec-intro}"); j = m.index("\\bibliography{references}")
    body = "\\input{sec-intro}\n\\input{sec-first}\n\\input{sec-sections}\n\\input{sec-thresholds}\n\\input{sec-secthree}\n\\input{sec-secfour}\n\\input{sec-secn}\n\\input{sec-computation}\n\n"
    m = m[:i] + body + NT.USE_OF_AI + "\n" + m[j:]
    CH.append((f"{W} main", "INPUTS: the eight sections of Part II; Use of AI section before the references", ""))
    m = rep(m, "\\input{numbers}\n", "\\input{numbers}\n\\input{partone-refs}\n", f"{W} main")
    write(B, "main.tex", m)
    b = read("references.bib")
    write(B, "references.bib", b.rstrip("\n") + "\n\n" + NT.BIB_PROJECTIONS)

    # ------------------------------------------------------------------ references to Part I, from its aux file
    aux = open(os.path.join(S.A, "build", "main.aux")).read()
    names = {"section": "Section", "subsection": "Section", "subsubsection": "Section", "appendix": "Appendix", "lemma": "Lemma",
             "proposition": "Proposition", "theorem": "Theorem", "corollary": "Corollary", "remark": "Remark", "table": "Table"}
    out = ["% Generated by split.py from the aux file of Part I: the numbers of the results of Part I that this paper cites.",
           "\\makeatletter",
           "\\newcommand{\\Iref}[1]{\\@ifundefined{partone@#1}{\\PackageError{partone}{unknown label #1 of Part I}{}}{\\@nameuse{partone@#1}}}",
           "\\newcommand{\\Inum}[1]{\\@ifundefined{partonenum@#1}{\\PackageError{partone}{unknown label #1 of Part I}{}}{\\@nameuse{partonenum@#1}}}"]
    for lab in sorted(EXT_LABELS):
        mm = re.search(r"\\newlabel\{%s@cref\}\{\{\[([a-z]+)\]\[[^\]]*\]\[[^\]]*\]([^}]*)\}" % re.escape(lab), aux)
        if not mm:
            raise SystemExit("label of Part I not found in its aux file: " + lab)
        typ, num = mm.group(1), mm.group(2)
        if typ == "equation":
            full = "(I.%s)" % num
        else:
            full = "%s~I.%s" % (names[typ], num)
        out.append("\\@namedef{partone@%s}{%s}\\@namedef{partonenum@%s}{I.%s}" % (lab, full, lab, num))
    out.append("\\makeatother")
    write(B, "partone-refs.tex", "\n".join(out) + "\n")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "PARTONE-USED.txt"), "w") as f:
        f.write("\n".join(sorted(EXT_LABELS)) + "\n")
