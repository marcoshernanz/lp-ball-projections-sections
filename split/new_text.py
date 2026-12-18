"""New text of the two papers (everything that is not cut from the reviewed text)."""

USE_OF_AI = r"""% This heading stays on the page where the last section ends (as in the author's other papers).
\gdef\sectionpage{\gdef\sectionpage{\clearpage}}
\section*{Use of AI}

This work was carried out by the AI systems Claude Opus~5.5 and Claude Fable~5.2 (Anthropic), which produced the mathematical arguments, the programs and the writing under the direction of the author.
"""

BIB_SECTIONS = r"""@misc{hernanz2026sections,
  title  = {Maximal hyperplane sections of {$\ell_p$} balls},
  author = {Hernanz, Marcos},
  year   = {2026},
  note   = {Preprint; paper, code and data: \url{https://github.com/marcoshernanz/lp-ball-projections-sections}}
}
"""

BIB_PROJECTIONS = r"""@misc{hernanz2026projections,
  title  = {Minimal hyperplane projections of {$\ell_p$} balls},
  author = {Hernanz, Marcos},
  year   = {2026},
  note   = {Preprint; paper, code and data: \url{https://github.com/marcoshernanz/lp-ball-projections-sections}}
}
"""

# ------------------------------------------------------------------------------------------------------- Part I
I_TITLE = r"""\title{Minimal hyperplane projections of \texorpdfstring{$\ell_{\!p}$}{l\_p} balls}
\runningtitle{Minimal projections of $\ell_{\!p}$ balls}
"""

I_ABSTRACT = r"""  We determine, in every dimension $n\ge3$, a hyperplane projection of least volume of the unit ball $B_q^n$ of $\ell_{\!q}^n$ for every $1<q<2$. This proves a conjecture of Eskenazis, Nayar and Tkocz: in each dimension there is a unique threshold $q_0(n)$ at which the minimal projection switches from the projection onto $(e_1+e_2)^\perp$ to the projection onto the hyperplane orthogonal to the main diagonal. With earlier results of Barthe and Naor, hyperplane projections of minimal and of maximal volume are now known for every $1<q<\infty$ in every dimension. The thresholds satisfy $q_0(n)=4/3+L/n+o(1/n)$ with an explicit constant $L\approx0.457$, and we locate them in low dimensions, for instance $q_0(3)=1.59919298\ldots$ Hence the diagonal hyperplane gives a minimal projection in every dimension exactly for $q_0(3)\le q<2$. We also prove the sharp $L_1$--$L_2$ Khinchin inequality for the variables $\varepsilon Y^{1-1/q}$, $Y\sim\mathrm{Gamma}(1/q)$, whose dimension-free threshold is exactly $4/3$; it gives the minimal projections for $q\le4/3$ in all dimensions at once, and was obtained independently in recent preprints of Eriksson. We show that for $1.9\le q<2$ the diagonal hyperplanes are the only ones that give a minimal projection, in every dimension. The proofs combine the Fourier-analytic method of Haagerup and Ball with an induction on the dimension and the monotonicity theorem of Barthe and Naor. They are computer-assisted: explicit inequalities are verified on covers of compact parameter sets, mostly in interval arithmetic and partly in floating-point arithmetic with bounds on the rounding errors. A companion paper treats the hyperplane sections of largest volume.
"""

I_SECTIONS_BACKGROUND = r"""The twin question for sections asks for the maximal hyperplane sections of $B_p^n$, $p>2$ (when we discuss sections, $p$ is the exponent of the ball, not the conjugate exponent of $q$). There, Ball's hyperplane $(e_1+e_2)^\perp$ is maximal for $p\ge10^{15}$ \citep{eskenazis2024resilience}, and \citet{brazitikos2026dimension} recently found the sharp dimension-free threshold: for $p\ge p_0\approx26.265$ Ball's hyperplane is maximal in every dimension, while for $2<p<p_0$ the normalized volume of every section is at most the limit of the normalized volumes of the diagonal sections. The maximality of Ball's hyperplane for $p\ge p_0$ in every dimension is also contained in two recent preprints of Eriksson, for $p\ge100$ and for $p_0\le p\le100$ respectively \citep{eriksson2026resilience,eriksson2026threshold}. \Citet[Conjecture~2]{eskenazis2024resilience} conjectured that in each dimension $n\ge3$ the maximal section switches once from the diagonal hyperplane to Ball's, at a threshold that tends to $p_0$ as $n\to\infty$. The companion paper \citep{hernanz2026sections} proves this conjecture; it builds on the present paper.
"""

I_NEAR2 = r"""\paragraph{Near the Euclidean ball.} All hyperplane projections of $B_2^n$ have the same volume, so for exponents close to $2$ their comparison is decided, to first order, by the derivative of the normalized volume at $2$. We find it in closed form (\cref{sec:first}). We then go beyond first order, and determine the minimal projections for all $q\in[1.9,2)$, in every dimension at once.

\begin{theorem}
  \label{thm:near2}
  \leavevmode
  \begin{enumerate}[label=(\roman*)]
    \item For every $n$ and every unit vector $a\in\R^n$, as $r\to2$,
    \[
      \frac{\vol\big(\Proj_{a^\perp}B_r^n\big)}{\vol\big(B_r^{n-1}\big)}=1+\frac{r-2}4\,H(a)+o(r-2),
    \]
    where $H(a)=-\sum_{j=1}^n(1-a_j^2)\log(1-a_j^2)$, with $0\log0=0$.
    \item For every $n\ge3$ and every $q\in[1.9,2)$, the projections of $B_q^n$ of minimal volume are exactly the projections onto the hyperplanes orthogonal to the vectors $(\pm1,\dots,\pm1)$.
  \end{enumerate}
\end{theorem}
"""

I_COROLLARY = r"""\paragraph{A dimension-free statement.} The range of exponents in which the diagonal projection is minimal is the smallest in dimension three, where $q_0(n)$ is largest, which gives the following dimension-free statement.

\begin{corollary}
  \label{cor:dimfree}
  Let $1\le q<2$. @STATEMENT@
\end{corollary}

\begin{proof}
  @PROOF@
\end{proof}

Of the two dimension-free thresholds, $\frac43$ is attained only as $n\to\infty$, and $q_0(3)$ in dimension three.

\paragraph{Sections.} The companion paper \citep{hernanz2026sections} proves Conjecture~2 of \citet{eskenazis2024resilience} in every dimension $n\ge3$: there is a unique threshold $p'(n)$ such that the section of $B_p^n$ by the diagonal hyperplane has maximal volume for $2<p\le p'(n)$ and the section by $(e_1+e_2)^\perp$ for $p\ge p'(n)$, and $p'(n)\to p_0$ as $n\to\infty$. Near the exponent $2$, and for $n\ge5$, it follows the route of \cref{sec:uniform}, with Ball's bound for sections in place of Haagerup's, and it uses several lemmas of the present paper. With \cref{thm:conj} and the results of \citet{barthe2002hyperplane}, \citet{meyer1988sections} and \citet{koldobsky1998application} (see the survey of \citet{nayar2023extremal}), this completes the answer to the question of extremal hyperplanes for $B_p^n$, $1<p<\infty$, $p\ne2$, in every dimension $n\ge3$: in each of the eight cases (projections or sections, minimal or maximal volume, $p<2$ or $p>2$) a hyperplane of extremal volume is now known.
"""

# ------------------------------------------------------------------------------------------------------- Part II
II_TITLE = r"""\title{Maximal hyperplane sections of \texorpdfstring{$\ell_{\!p}$}{l\_p} balls}
\runningtitle{Maximal sections of $\ell_{\!p}$ balls}
"""

II_ABSTRACT = r"""  We determine, in every dimension $n\ge3$, a hyperplane section of largest volume of the unit ball $B_p^n$ of $\ell_{\!p}^n$ for every $2<p<\infty$. This proves a conjecture of Eskenazis, Nayar and Tkocz: in each dimension there is a unique threshold $p'(n)$ at which the maximal section switches from the section by the hyperplane orthogonal to the main diagonal to the section by $(e_1+e_2)^\perp$. With the theorem of Brazitikos and Eskenazis for $p\ge p_0$, where $p_0\approx26.265$ is the dimension-free threshold, and earlier results of Meyer and Pajor and of Koldobsky, hyperplane sections of minimal and of maximal volume are now known for every $1<p<\infty$ in every dimension. The thresholds satisfy $p'(n)=p_0-L_s/n+o(1/n)$, where $L_s\approx195.0$ is explicit, and we locate them in low dimensions, for instance $p'(3)=4.99821559\ldots$ Hence the diagonal hyperplane gives a maximal section in every dimension exactly for $2<p\le p'(3)$. We also show that for $2<p\le5/2$ the diagonal hyperplanes are the only ones that give a maximal section, in every dimension. The proofs combine the Fourier-analytic method of Ball with Busemann's theorem and with Taylor models in the exponent for the characteristic function of the density proportional to $e^{-\abs{t}^p}$. They are computer-assisted: explicit inequalities are verified on covers of compact parameter sets, mostly in interval arithmetic and partly in floating-point arithmetic with bounds on the rounding errors. This is the second of two papers; the first treats the hyperplane projections of least volume of $B_q^n$, $1<q<2$.
"""

II_OPENING = r"""\section{Introduction}
\label{sec:introduction}

For $p\in[1,\infty]$ and $n\in\N$ let $B_p^n=\{x\in\R^n:\norm{x}_p\le1\}$ be the closed unit ball of $\ell_p^n$. This paper is about the hyperplane sections of $B_p^n$ of largest volume for $2<p<\infty$.

\medskip
\noindent\textbf{Question.} For which unit vectors $a\in\R^n$ is the volume of the section $B_p^n\cap a^\perp$ of $B_p^n$ by the hyperplane $a^\perp$ maximal?
\medskip

This is the second of two papers. The first one \citep{hernanz2026projections}, which we call Part~I, answers the dual question for projections: for $1<q<2$ it determines a unit vector $a$ for which the orthogonal projection of $B_q^n$ onto $a^\perp$ has minimal volume, in every dimension. We refer to Part~I with the prefix I: Lemma~I.8.3 is Lemma~8.3 of Part~I, and (I.23) is its equation (23). The theorems of the present paper can be read without Part~I, but the proof of one of them follows a proof of Part~I and is written as a list of changes; the end of this introduction says what is used.

"""

II_NEAR2 = r"""\paragraph{Near the Euclidean ball.} All hyperplane sections of $B_2^n$ have the same volume, so for exponents close to $2$ their comparison is decided, to first order, by the derivative of the normalized volume at $2$. We find it in closed form (\cref{sec:first}); it coincides with the derivative for projections found in Part~I, as polarity suggests. We then go beyond first order, and determine the maximal sections for all $p\in(2,\frac52]$, in every dimension at once.

\begin{theorem}
  \label{thm:near2}
  \leavevmode
  \begin{enumerate}[label=(\roman*)]
    \item For every $n$ and every unit vector $a\in\R^n$, as $r\to2$,
    \[
      \frac{\vol\big(B_r^n\cap a^\perp\big)}{\vol\big(B_r^{n-1}\big)}=1+\frac{r-2}4\,H(a)+o(r-2),
    \]
    where $H(a)=-\sum_{j=1}^n(1-a_j^2)\log(1-a_j^2)$, with $0\log0=0$.
    \item For every $n\ge3$ and every $p\in(2,\frac52]$, the hyperplane sections of $B_p^n$ of maximal volume are exactly the sections by the hyperplanes orthogonal to the vectors $(\pm1,\dots,\pm1)$.
  \end{enumerate}
\end{theorem}
"""

II_METHOD = r"""\paragraph{Computations.} \Cref{thm:near2}(i) is proved by hand; the other theorems rest, wholly or in part, on computations. What remains after the reductions is a finite list of explicit inequalities between integrals of special functions, with parameters in compact sets, which we check on covers of these sets by many small boxes. Most of them are verified in interval (ball) arithmetic with the Arb library \citep{johansson2017arb}, including rigorous numerical integration \citep{johansson2018numerical}; some bounds are evaluated in floating-point arithmetic with explicit control of the rounding errors (\cref{sec:double}). \Cref{tab:runs} lists the computations with the statements they prove, their programs and their running times, and \cref{sec:computation} describes the arithmetic used for each; the code and the logs of the runs are in a public repository (\cref{sec:repro}).

\paragraph{What is used from Part~I.} The proof of \cref{thm:near2}(ii) in \cref{sec:sections} follows that of its counterpart for projections in @Isec:uniform@: it uses the notation of that section, the proofs of Lemmas~@Nlem:Fder@, @Nlem:tangent@, @Nlem:hess@ and~@Nlem:third@, and the argument for odd dimensions at the end of @Isec:uniform@, with the changes that we state. The computations of \cref{sec:seccomp} follow those of @Isec:unifcomp@ and use Lemmas~@Nlem:contour@ and~@Nlem:tails@, on integrals along a rotated ray and their tails, and the argument of @Ilem:farj@. \Cref{sec:secn} takes the expressions $\mathcal N_1$ and $\mathcal N_2$ from @Ieq:N12@. Nothing else in the proofs depends on Part~I: the other references to Part~I compare the two problems, and \cref{sec:computation} repeats the rules for floating-point arithmetic of @Isec:double@.

\paragraph{Organization.} \Cref{sec:first} proves part (i) of \cref{thm:near2} and collects the facts about sections that the later sections use, and \cref{sec:sections} proves part (ii). \Cref{sec:thresholds} shows that the thresholds $p'(n)$ exist, that it suffices to compare the two candidate sections to prove that they are unique, and finds the constant $L_s$. \Cref{sec:secthree,sec:secfour,sec:secn} prove \cref{thm:secthree,thm:secfour,thm:secall}, and \cref{sec:computation} explains how the numerical inequalities are certified.
"""

II_FIRST_HEAD = r"""\section{Near the Euclidean ball}
\label{sec:first}

In this section we prove part (i) of \cref{thm:near2} and collect the facts about sections that \cref{sec:sections} uses; part (ii) is proved in \cref{sec:sections}. Let $\alpha\in(0,1)$, let $\varepsilon$ be a random sign and $Y$ an independent random variable with the $\mathrm{Gamma}(\alpha)$ distribution, whose density is $y^{\alpha-1}e^{-y}/\Gamma(\alpha)$ on $(0,\infty)$, and let
\[
  \tilde Z=\frac{\varepsilon Y^\alpha}{\sqrt{\tilde m_2}},\qquad\tilde m_2(\alpha)=\E Y^{2\alpha}=\frac{\Gamma(3\alpha)}{\Gamma(\alpha)},\qquad\tilde\psi(v;\alpha)=\E\cos(v\tilde Z).
\]
At $\alpha=\frac12$, $\tilde Z$ is a standard Gaussian variable; in this section $G$ denotes such a variable. Let $\Psi=\Gamma'/\Gamma$ be the digamma function, $\gamma$ Euler's constant, and
\[
  \Lambda(g)=2\log\abs g+\log2+\gamma,\qquad\text{so that }\E\Lambda(G)=0\text{ and }\E\big[G^2\Lambda(G)\big]=2,
\]
because $G^2/2$ has the $\mathrm{Gamma}(\frac12)$ distribution, so that $\E\log(G^2/2)=\Psi(\frac12)$ and $\E[G^2\log(G^2/2)]=\Psi(\frac32)$, and because $\Psi(\frac12)=-\gamma-2\log2$ and $\Psi(\frac32)=\Psi(\frac12)+2$. These are the function $\Lambda$ and the identities of Part~I (@Isec:first@), where the variable $Z$ that plays the role of $\tilde Z$ for projections is proportional to $\varepsilon Y^{1-\alpha}$.

\subsection{The derivative at the Gaussian}

The following lemma is the counterpart of @Ilem:dgauss@, with the same proof.

\begin{lemma}
  \label{lem:dgauss}
  Let $f\colon\R\to\R$ be continuously differentiable with $f'$ bounded. Then $\alpha\mapsto\E f(\tilde Z)$ is continuously differentiable on $(0,1)$, and
  \[
    \frac{\dd}{\dd\alpha}\E f(\tilde Z)\Big|_{\alpha=\frac12}=\E\big[f(G)\Lambda(G)\big]-\E\big[f'(G)\,G\,\big(3-\Lambda(G)\big)\big].
  \]
\end{lemma}

\begin{proof}
  Let $\bar f(z)=\frac12(f(z)+f(-z))$. Then
  \[
    \E f(\tilde Z)=\frac1{\Gamma(\alpha)}\int_0^\infty\bar f(z)\,y^{\alpha-1}e^{-y}\dd y,\qquad z=\frac{y^\alpha}{\sqrt{\tilde m_2(\alpha)}},
  \]
  and $\partial_\alpha z=z(\log y-\tilde c(\alpha))$ with $\tilde c(\alpha)=\frac12\partial_\alpha\log\tilde m_2(\alpha)=\frac12(3\Psi(3\alpha)-\Psi(\alpha))$. The $\alpha$-derivative of the integrand is
  \[
    \Big(\bar f(z)\big(\log y-\Psi(\alpha)\big)+\bar f'(z)\,z\,\big(\log y-\tilde c(\alpha)\big)\Big)\frac{y^{\alpha-1}e^{-y}}{\Gamma(\alpha)}.
  \]
  For $\alpha$ in a compact interval $[\alpha',\alpha'']\subset(0,1)$ we have $z\le C(1+y)$ and $\abs{\bar f(z)}\le\abs{f(0)}+z\sup\abs{f'}$, so this is at most $C(1+y)(1+\abs{\log y})(1+y^{\alpha'-1})e^{-y}$, which is integrable. Hence we may differentiate under the integral sign, and the derivative, $\E[f(\tilde Z)\Xi]+\E[f'(\tilde Z)\tilde Z(\log Y-\tilde c(\alpha))]$ with $\Xi={\log Y-\Psi(\alpha)}$, is continuous in $\alpha$. At $\alpha=\frac12$, $\tilde Z$ has the law of $G$ and $\tilde Z^2=2Y$, so that $\Xi=\log(\tilde Z^2/2)-\Psi(\frac12)=\Lambda(\tilde Z)$; and $\tilde c(\frac12)=\Psi(\frac12)+3$, so that $\log Y-\tilde c(\frac12)=\Xi-3=\Lambda(\tilde Z)-3$.
\end{proof}

"""

II_THRESHOLDS_HEAD = r"""\section{The thresholds}
\label{sec:thresholds}

In this section we show that the threshold $p'(n)$ defined after \cref{conj:sec} exists, that it is the only candidate for the threshold of that conjecture, and that the exponent at which the two candidate sections have the same volume approaches $p_0$ at the rate $L_s/n$.

\subsection{Existence and uniqueness}

"""

II_COMP_DOUBLE = r"""\subsection{Double precision}
\label{sec:double}

Double-precision arithmetic is used in two ways. First, where its outcome does not affect validity: the choice of grids, cells, truncation points and expansion points. Second, for bounds evaluated in long loops: the bounds $\tau$ and $K$ and the final inequality of \cref{lem:secfour-local}, and the odd checks, box bounds and cell inequalities of \cref{sec:secn}. These bounds are rigorous, for the following reasons, which are those of @Isec:double@; we repeat them to keep the account of the computations complete.

"""

II_COMP_PROGRAMS = r"""\subsection{Programs}

The programs of \cref{sec:seccomp}, the programs \texttt{sec3*.py} of \cref{sec:secthree} and \texttt{sec\_rate.py} of \cref{sec:sections-rate} are written in Python with python-flint, the Python interface to FLINT, using Arb's power series (Taylor arithmetic) for the expansions in $\alpha$ and its integrator for the contour integrals of \cref{sec:seccomp} and the planar integrals of \cref{sec:secthree-planar}; the other programs are written in C (\texttt{s4}, for \cref{sec:secfour}, uses the Taylor models in the exponent described there, and so do \texttt{bg} and \texttt{cross}, for \cref{sec:secn}), and are run by Python scripts that split the work into boxes and collect the results. The series arithmetic of python-flint cuts every power series at a fixed number of terms without notice; this number is set to $16$, the longest series requested has $10$ terms, and a request for more terms than a series holds stops the program.

\subsection{Uniformity in the exponent}

Every statement is needed for a continuum of exponents. We use two mechanisms: centered forms or Taylor models in the exponent (\cref{sec:secthree,sec:secfour,sec:secn}), and perturbation arguments that are uniform by construction (\cref{prop:cvxsec,prop:oddsec}). A centered form evaluates at the center of each subinterval and adds the half-width times a bound for the next derivative; it avoids most of the overestimation of plain interval arithmetic in the exponent, which is large because Arb's enclosures of the Gamma function and its relatives on wide balls are pessimistic by a large factor.

"""
