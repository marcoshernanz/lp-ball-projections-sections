#!/usr/bin/env python3
"""The last stage of run_all.sh: every file of results/rig that carries a provenance line was written by the present
source files and binaries, and every input and output hash it records matches the file next to it.

This is `provenance.py check` applied to every log, with two differences: a recorded input or output that is missing
counts as a difference, and the files that are one JSON record (sec3_cross.log, sec4_cross.log, sec_rate.log, the
caps_cover dumps) are read from their field "provenance" (a line or a list of lines). That the logs of rT, far and
odd together cover the middle dimensions is checked by check_mid.py (its own stage).

A log in EXPECTED (the logs that the stages write) that is missing, or has no provenance line, is also a failure.

With --sources-only the hashes of the binaries are not compared (only those of the source files and of the recorded
inputs and outputs): the binaries are not part of the repository, and a build on another machine gives other ones.

Usage: check_all.py [--sources-only] [results_dir]      Exit status 0 only if everything matches.
"""
import hashlib
import json
import os
import sys

from provenance import TAG, fields, digest, _path

# The files with a provenance line that the stages of run_all.sh write; one that is missing is a failure.
EXPECTED = (
    ["q1_checks.log", "rII_rademacher_1_1.03.log", "ext_1.01_1.37.log", "ext_sweep_summary.txt",
     "rI_1.03_1.95.log", "rI_sweep_summary.txt", "rII_1.03_1.95.log", "rII_sweep_summary.txt", "ng.log",
     "cvx_a.log", "tangent_b.log", "oddn.log", "consts_unif.log",
     "cvx_sec.log", "tangent_sec_b.log", "oddn_sec.log", "consts_sec.log",
     "thr_ext_c2.log", "thr_rII_c2.log", "thr_rIw.log", "sec_rate.log", "sec_rate_out.txt"]
    + [f"diag_1.6_1.95_{a}_{b}.log" for a, b in ((3, 22), (23, 50), (51, 75), (76, 99))]
    + [f"diag_sweep_{a}_{b}.txt" for a, b in ((3, 22), (23, 50), (51, 75), (76, 99))]
    + ["rS_26.log", "rS_summary.txt", "largeN_summary.txt", "large_26.log", "large_summary.txt",
       "rT.log", "rT_summary.txt", "far.log", "far_summary.txt", "odd.log", "odd_summary.txt", "check_mid.txt",
       "crossmid.log", "crossmid_summary.txt",
       "ext3_1.34_1.9.log", "ext3_sweep_summary.txt", "dball.log",
       "caps_1.34_1.546875.log", "caps_sweep_summary_a.txt", "caps_1.546875_1.9.log", "caps_sweep_summary_b.txt",
       "caps_cover_742.json", "caps_cover_818.json",
       "cross3_pos.log", "cross3_neg.log", "cross3_summary.txt", "cross3_points.txt", "crossing.log",
       "ext5_1.336_1.9.log", "ext5_summary.txt", "dball5.log", "simp5_a.log", "simp5_summary_a.txt",
       "simp5_b.log", "simp5_summary_b.txt", "rII5.log", "rII5_summary.txt", "route5.log", "route5_summary.txt",
       "cross5_pos.log", "cross5_neg.log", "cross5_summary.txt", "cross5_points.txt", "crossing5.log",
       "ext4_1.338_1.9.log", "ext4_summary.txt", "dball4.log"]
    + [f"tet4_{x}.log" for x in "abcde"] + [f"tet4_summary_{x}.txt" for x in "abcde"]
    + ["cross4_pos.log", "cross4_neg.log", "cross4_summary.txt", "cross4_points.txt", "crossing4.log",
       "sec3.log", "sec3_summary.txt", "sec3_cross.log", "sec3_cross_out.txt",
       "sec3_cover_a.json", "sec3_cover_a.txt", "sec3_cover_b.json", "sec3_cover_b.txt",
       "sec4.log", "sec4_summary.txt", "sec4_cross.log", "sec4_cross_out.txt",
       "secn_sweep.jsonl", "secn_sweep.out", "cross_sweep.jsonl", "cross_sweep.out",
       "validate_s4.txt", "validate_env.txt"])


def prov_lines(path):
    """the provenance, input and output lines of a log (for a one-record JSON log: from its field 'provenance')"""
    with open(path, errors="replace") as f:
        text = f.read()
    lines = [l.rstrip("\n") for l in text.splitlines() if l.startswith("#")]
    if not any(l.startswith(TAG) for l in lines) and text.lstrip().startswith("{"):
        try:
            rec = json.loads(text)
        except ValueError:
            return []
        p = rec.get("provenance") if isinstance(rec, dict) else None
        if isinstance(p, str):
            p = p.splitlines()
        if isinstance(p, list) and all(isinstance(l, str) for l in p):
            lines = [l for x in p for l in x.splitlines() if l.startswith("#")]
    return lines


def check_file(path, binaries=True):
    """list of differences of one log (empty: it matches); binaries=False: the binaries are not compared"""
    bad = []
    lines = prov_lines(path)
    for l in lines:
        if not l.startswith(TAG):
            continue
        fl = fields(l)
        names = fl["files"].split(",")
        progs = [] if fl["programs"] == "none" else fl["programs"].split(",")
        missing = [n for n in names if not os.path.exists(_path(n))]
        if missing:
            bad.append("missing sources " + ",".join(missing))
        elif digest(names) != fl["code"]:
            bad.append("code differs")
        if not binaries:
            pass
        elif progs:
            if not all(os.path.exists(_path(p)) for p in progs):
                bad.append("missing binaries")
            elif digest(progs) != fl["bin"]:
                bad.append("binaries differ")
        elif fl["bin"] != "none":
            bad.append("binaries differ")
    for l in lines:
        if l.startswith("# input ") or l.startswith("# output "):
            kind, name, sha = l.split()[1:4]
            p = os.path.join(os.path.dirname(os.path.abspath(path)), name)
            if not os.path.exists(p):
                bad.append(f"{kind} {name} not found")
                continue
            with open(p, "rb") as f:
                if "sha256=" + hashlib.sha256(f.read()).hexdigest() != sha:
                    bad.append(f"{kind} {name} differs")
    return bad


def main():
    args = sys.argv[1:]
    binaries = "--sources-only" not in args
    args = [a for a in args if a != "--sources-only"]
    rdir = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                              "..", "..", "results", "rig")
    nlogs, nbad, found = 0, 0, set()
    for name in sorted(os.listdir(rdir)):
        path = os.path.join(rdir, name)
        if not os.path.isfile(path):
            continue
        if not any(l.startswith(TAG) for l in prov_lines(path)):
            continue
        nlogs += 1
        found.add(name)
        bad = check_file(path, binaries)
        if bad:
            nbad += 1
            print(f"{name}: " + "; ".join(bad))
    missing = [n for n in EXPECTED if n not in found]
    for n in missing:
        print(f"{n}: missing, or without a provenance line (a stage of run_all.sh writes it)")
    print(f"check_all: {nlogs} logs with a provenance line, {nbad} that do not match the present code and inputs;"
          f" {len(missing)} of the {len(EXPECTED)} expected logs missing" + ("" if binaries else " (binaries not compared)"))
    sys.exit(0 if nbad == 0 and nlogs > 0 and not missing else 1)


if __name__ == "__main__":
    main()
