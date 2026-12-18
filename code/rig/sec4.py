"""Sections of B_p^4: shared helpers of the drivers of rig/s4.c (sec4_sweep.py, sec4_cross.py).

The computations themselves are in s4.c (box cover, zones, crossing) and phis.c (Taylor-model tables of phi_p); this
module builds the program, runs it, and stores the hash of the code in every record."""
import functools
import json
import os
import subprocess

import provenance

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILY = ("sec4_sweep.py", "sec4_cross.py")      # the drivers of the computation
PROGRAMS = ("s4",)


def require(cond, msg=""):
    """a check the certificates rely on (unlike assert, it is not removed by python -O)"""
    if not cond:
        raise RuntimeError(f"check failed: {msg}")


@functools.lru_cache(maxsize=None)
def code_hash():
    """the code hash of the files of the dimension-4 sections computation (first 16 hex digits), stored in every
    record: the code hash of provenance.py over the drivers FAMILY, the local modules they import, the C sources of
    PROGRAMS, fpsafe.h and the Makefile"""
    return provenance.code_hash(drivers=FAMILY, programs=PROGRAMS)[:16]


def header():
    """the provenance line of a log of this computation"""
    return provenance.header(drivers=FAMILY, programs=PROGRAMS)


def build():
    subprocess.run(["make", "-s", "s4"], cwd=HERE, check=True)


def run(*args):
    """run s4 with the given arguments; returns the JSON record (and the exit status)"""
    out = subprocess.run([os.path.join(HERE, "s4")] + [str(a) for a in args], capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
    require(lines, f"s4 {' '.join(map(str, args))}: no output; stderr: {out.stderr[-500:]}")
    rec = json.loads(lines[-1])
    rec["status"] = out.returncode or (86 if provenance.FPFLAG in out.stdout else 0)   # 0 only for an accepted run
    return rec
