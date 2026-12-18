#!/usr/bin/env python3
"""Compare the two papers with the reviewed text of paper/, paragraph by paragraph.

A block is a maximal run of nonblank lines of a .tex file. Reports
  - every block of paper/ that is in neither paper verbatim (it was changed, moved in changed form, or cut),
  - every block of the two papers that is not in paper/ verbatim (new or changed text),
and, for every labeled theorem-like environment of paper/, where it is and whether it is identical.
Writes CHECK-REPORT.txt next to this file.
"""
import os, re, glob, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository: split/ is one of its folders
HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = {"numbers.tex", "preamble.tex", "q0table.tex", "partone-refs.tex"}


def blocks(folder):
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "*.tex"))):
        name = os.path.basename(f)
        if name in SKIP:
            continue
        for b in re.split(r"\n\s*\n", open(f).read()):
            b = b.strip("\n")
            if b.strip():
                out.append((name, b))
    return out


O = blocks(os.path.join(REPO, "paper"))
P1 = blocks(os.path.join(REPO, "paper-projections"))
P2 = blocks(os.path.join(REPO, "paper-sections"))
s1 = {b for _, b in P1}; s2 = {b for _, b in P2}; so = {b for _, b in O}
rep = []
n_both = n1 = n2 = 0
missing = []
for name, b in O:
    in1, in2 = b in s1, b in s2
    if in1 and in2: n_both += 1
    elif in1: n1 += 1
    elif in2: n2 += 1
    else: missing.append((name, b))
rep.append(f"blocks of paper/: {len(O)}; verbatim only in Part I: {n1}; only in Part II: {n2}; in both: {n_both}; in neither: {len(missing)}")
new1 = [(n, b) for n, b in P1 if b not in so]
new2 = [(n, b) for n, b in P2 if b not in so]
rep.append(f"blocks of Part I: {len(P1)}, not verbatim in paper/: {len(new1)}")
rep.append(f"blocks of Part II: {len(P2)}, not verbatim in paper/: {len(new2)}")
# which sections files went where
for title, L in (("BLOCKS OF paper/ IN NEITHER PAPER (changed or cut)", missing), ("NEW OR CHANGED BLOCKS OF PART I", new1), ("NEW OR CHANGED BLOCKS OF PART II", new2)):
    rep.append("\n" + "=" * 110 + "\n" + title + "\n" + "=" * 110)
    for n, b in L:
        rep.append(f"--- [{n}]\n{b}\n")

# labeled environments
ENV = r"\\begin\{(theorem|lemma|proposition|corollary|conjecture|remark|definition)\}(.*?)\\end\{\1\}"


def envs(folder):
    d = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.tex"))):
        s = open(f).read()
        for m in re.finditer(ENV, s, re.S):
            lab = re.search(r"\\label\{([^}]+)\}", m.group(2))
            key = lab.group(1) if lab else f"{os.path.basename(f)}@{m.start()}"
            # the proof that follows directly, if any
            rest = s[m.end():]
            pm = re.match(r"\s*\\begin\{proof\}(.*?)\\end\{proof\}", rest, re.S)
            d[key] = (m.group(0), pm.group(0) if pm else "")
    return d


eo, e1, e2 = (envs(os.path.join(REPO, x)) for x in ("paper", "paper-projections", "paper-sections"))
rows = []
cnt = {"I": 0, "II": 0, "both": 0, "changed": 0, "nowhere": 0}
for k, (st, pr) in eo.items():
    where = []
    for tag, e in (("I", e1), ("II", e2)):
        if k in e:
            a = "statement identical" if e[k][0] == st else "STATEMENT CHANGED"
            b = "proof identical" if e[k][1] == pr else "PROOF CHANGED"
            where.append(f"{tag}: {a}, {b}" if pr or e[k][1] else f"{tag}: {a}")
    if not where:
        cnt["nowhere"] += 1; rows.append(f"{k}: IN NEITHER PAPER")
    else:
        ch = any("CHANGED" in w for w in where)
        if ch: cnt["changed"] += 1
        elif len(where) == 2: cnt["both"] += 1
        else: cnt[where[0].split(":")[0]] += 1
        if ch or len(where) == 2:
            rows.append(f"{k}: " + "; ".join(where))
for tag, e in (("I", e1), ("II", e2)):
    for k in e:
        if k not in eo: rows.append(f"{k}: new environment in Part {tag}")
rep.insert(3, f"labeled statements of paper/: {len(eo)}; identical (with proof) only in Part I: {cnt['I']}; only in Part II: {cnt['II']}; identical in both: {cnt['both']}; changed: {cnt['changed']}; in neither: {cnt['nowhere']}")
rep.insert(4, "statements changed, duplicated or new:\n  " + "\n  ".join(rows))
open(os.path.join(HERE, "CHECK-REPORT.txt"), "w").write("\n".join(rep) + "\n")
print("\n".join(rep[:5]))
