"""Provenance of the logs in results/rig, and the exit status of the programs the drivers run.

Provenance. Every driver that writes a log starts the log (and the summary it prints) with one line

    # provenance code=<sha256> bin=<sha256 or none> files=<f1,f2,...> programs=<p1,...> python=<v> flint=<v>
      start=<UTC time> args=<arguments>                                                    (on one line)

code is the SHA-256 of the source files listed in files (sorted by name; for each file its name, a zero byte, its
content, a zero byte): the driver, the local modules it imports (recursively), the Python scripts it runs, and for
each C program it runs the .c and .h files it is built from (the #include "..." of the listed files, recursively),
fpsafe.h and the Makefile. bin is the SHA-256 of the binaries of the programs in the same way, and `make -q` must
report them up to date with their sources before a run starts. A driver that reads the output of an earlier run
adds, right after it, one line per input file

    # input <file name> sha256=<sha256> bytes=<size>

computed from the bytes it parsed, and a driver that writes a further file records it at the end with
`# output <file name> sha256=<sha256> bytes=<size>`. Lines that begin with "#" are not data: every reader of the
logs skips them. A driver that appends to an existing log (resume) refuses to do so when the log has no provenance
line or one with another code or bin hash, unless it is given --allow-other-code; then the new provenance line
marks where the records of the new code begin.

Exit status. A program built with fpsafe.h exits with status 86 and prints a line FPFLAG_FAILURE if a floating-point
exception occurred in the run (it may have printed a verdict before). A run is accepted only if its exit status is
the expected one (0, unless stated) and its output has no FPFLAG_FAILURE; a line of a rejected run that is written
to a log gets " EXIT=<status>" appended (and " FPFLAG_FAILURE" if the status was 0), so that it no longer ends in
the program's verdict.

Usage: provenance.py run log program [args...]   (runs one program of code/rig and writes its output to log, with
                                                  the provenance line; exit status that of the program, 1 if the
                                                  output has FPFLAG_FAILURE)
       provenance.py check log                     (recomputes the hashes of the provenance and input lines of a
                                                  log from the current files)
"""
import ast
import datetime
import hashlib
import os
import platform
import subprocess
import sys

if sys.flags.optimize:
    # the programs of the proof state some of their checks as assert statements, which python -O removes
    raise RuntimeError("the programs must not be run with python -O (or PYTHONOPTIMIZE)")

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = "# provenance "
FPFLAG = "FPFLAG_FAILURE"
FLAG_OTHER = "--allow-other-code"
PHI = ("phi.c", "phi.h", "integ.c", "integ.h")
C_SOURCES = {"ext": ("ext.c",), "ext3": ("ext3.c",), "ext4": ("ext4.c",),
             "n3p": ("n3p.c",) + PHI, "n4p": ("n3p.c",) + PHI, "n5p": ("n3p.c",) + PHI,
             "rI": ("rI.c",) + PHI, "rII": ("rII.c",) + PHI, "rIw": ("rIw.c",) + PHI, "rdiag": ("rdiag.c",) + PHI,
             "rD": ("rD.c",) + PHI, "rS": ("rS.c",) + PHI, "rT": ("rT.c",) + PHI, "route5": ("route5.c",) + PHI,
             "s4": ("s4.c", "phis.c", "phis.h"), "bg": ("bg.c", "phis.c", "phis.h"),
             "cross": ("cross.c", "bg.c", "phis.c", "phis.h")}
COMMON = ("fpsafe.h", "Makefile")


# ---------------------------------------------------------------- source files and hashes

def _path(name):
    return os.path.normpath(os.path.join(HERE, name))


def _name(path):
    return os.path.relpath(os.path.abspath(path), HERE)


def python_files(paths):
    """the given Python files and the local modules they import (modules of code/rig and of the directory of the
    file), recursively; names relative to code/rig"""
    out, todo = set(), [os.path.abspath(p) for p in paths]
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out.add(p)
        with open(p) as f:
            tree = ast.parse(f.read(), p)
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
        for m in mods:
            for d in (os.path.dirname(p), HERE):
                q = os.path.join(d, m + ".py")
                if os.path.exists(q):
                    todo.append(os.path.abspath(q))
                    break
    return sorted(_name(p) for p in out)


def c_files(programs):
    """the C sources of the programs (with the local files they #include, recursively), fpsafe.h and the Makefile"""
    out, todo = set(), list(COMMON)
    for p in programs:
        if p not in C_SOURCES:
            raise RuntimeError(f"provenance: unknown program {p}")
        todo += C_SOURCES[p]
    while todo:
        n = todo.pop()
        if n in out:
            continue
        out.add(n)
        if n.endswith((".c", ".h")):
            with open(_path(n), errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if s.startswith("#include \""):
                        todo.append(s.split("\"")[1])
    return sorted(out)


def digest(names):
    """SHA-256 of the files (names relative to code/rig), in the order of their names"""
    h = hashlib.sha256()
    for n in sorted(set(names)):
        with open(_path(n), "rb") as f:
            h.update(n.encode() + b"\0" + f.read() + b"\0")
    return h.hexdigest()


def driver_file():
    return sys.modules["__main__"].__file__


def sources(drivers=None, programs=(), scripts=()):
    """the source files of a run: the drivers (default: the running script), the Python scripts it runs, the local
    modules of both, this module, and the C sources of the programs"""
    drivers = [driver_file()] if drivers is None else [_path(d) for d in drivers]
    py = python_files(list(drivers) + [_path(s) for s in scripts] + [os.path.abspath(__file__)])
    return sorted(set(py) | (set(c_files(programs)) if programs else set()))


def code_hash(drivers=None, programs=(), scripts=()):
    """the code hash of the provenance line"""
    return digest(sources(drivers, programs, scripts))


def check_built(programs):
    """refuse to run binaries that are older than their sources (make -q)"""
    if not programs:
        return
    r = subprocess.run(["make", "-q"] + sorted(set(programs)), cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"provenance: the binaries {' '.join(sorted(set(programs)))} are not up to date with their "
                         f"sources (make -q exit status {r.returncode}); run make first")


def _short(a):
    """an argument for the provenance line: file paths are reduced to their names"""
    if os.sep in a and (os.path.exists(a) or os.path.isdir(os.path.dirname(a))):
        return os.path.basename(a)
    return a


def header(drivers=None, programs=(), scripts=(), args=None):
    """the provenance line (checks first that the binaries are up to date)"""
    programs = sorted(set(programs))
    check_built(programs)
    names = sources(drivers, programs, scripts)
    try:
        import flint
        fv = flint.__version__
    except ImportError:
        fv = "none"
    binh = digest(programs) if programs else "none"
    args = sys.argv[1:] if args is None else args
    t = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return (f"{TAG}code={digest(names)} bin={binh} files={','.join(names)} programs={','.join(programs) or 'none'} "
            f"python={platform.python_version()} flint={fv} start={t} args={' '.join(_short(a) for a in args)}")


def file_line(kind, path, data=None):
    """'# input ...' or '# output ...' for a file (or for the bytes data read from it)"""
    if data is None:
        with open(path, "rb") as f:
            data = f.read()
    return f"# {kind} {os.path.basename(path)} sha256={hashlib.sha256(data).hexdigest()} bytes={len(data)}"


def check_output(log_text, path, text):
    """raises unless the log log_text of the run that wrote the file path has the '# output' line of exactly this
    text of the file: a file left by an earlier run is not accepted with the log of a later one"""
    line = file_line("output", path, text.encode())
    if line not in log_text.splitlines():
        raise RuntimeError(f"{os.path.basename(path)} is not the file that the log of its run records ({line})")


def read_input(path):
    """(text, '# input' line) of an input file: the hash is that of the bytes that are parsed"""
    with open(path, "rb") as f:
        data = f.read()
    return data.decode(), file_line("input", path, data)


RT_READS = ("../../results/rig/largeN_26.json", "../../results/rig/rS_26.log")


def rt_inputs():
    """the '# input' lines of the files that rT reads at start-up when nhi >= 20 (check_CL; paths relative to the
    directory code/rig, where the drivers run ./rT); a missing file makes rT fail, so it is not listed"""
    return [read_input(p)[1] for p in RT_READS if os.path.exists(p)]


def data_lines(text):
    """the lines of a log that are data (not empty, not beginning with '#')"""
    return [l for l in text.splitlines() if l.strip() and not l.startswith("#")]


def fields(line):
    """the key=value fields of a provenance line (args: the rest of the line)"""
    body = line[len(TAG):].rstrip("\n")
    head, _, args = body.partition(" args=")
    out = dict(x.split("=", 1) for x in head.split() if "=" in x)
    out["args"] = args
    return out


def pop_flag(flag=FLAG_OTHER):
    """remove an optional flag from sys.argv; True if it was there"""
    if flag in sys.argv:
        sys.argv.remove(flag)
        return True
    return False


def open_log(path, lines, append=False, allow_other=False):
    """open a log for writing (or appending) and write the provenance lines; when appending to a non-empty log, its
    provenance lines must have the same code and bin hashes as the first of lines, unless allow_other"""
    if append and os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path) as f:
            old = [fields(l) for l in f if l.startswith(TAG)]
        new = fields(lines[0])
        same = bool(old) and all((o.get("code"), o.get("bin")) == (new["code"], new["bin"]) for o in old)
        if not same and not allow_other:
            raise SystemExit(f"provenance: {path} exists and was not written by this code (no provenance line, or "
                             f"another code or bin hash); remove it, or append with {FLAG_OTHER}")
    f = open(path, "a" if append else "w")
    for l in lines:
        f.write(l + "\n")
    f.flush()
    return f


# ---------------------------------------------------------------- exit status

def failed(r, ok_codes=(0,)):
    """a run (subprocess.CompletedProcess) is rejected: unexpected exit status or FPFLAG_FAILURE in its output"""
    return r.returncode not in ok_codes or FPFLAG in (r.stdout or "")


def status(r):
    """the mark appended to a line of a rejected run"""
    s = f" EXIT={r.returncode}"
    if r.returncode == 0 and FPFLAG in (r.stdout or ""):
        s += " " + FPFLAG
    return s


def mark(line, r, ok_codes=(0,)):
    """the line, marked if the run is rejected"""
    return line + status(r) if failed(r, ok_codes) else line


def check(r, what, ok_codes=(0,)):
    """raise if the run is rejected (for runs whose failure aborts the driver)"""
    if failed(r, ok_codes):
        tail = ((r.stdout or "")[-300:] + (r.stderr or "")[-300:]).strip().replace("\n", " | ")
        raise RuntimeError(f"{what}: rejected run (exit status {r.returncode}): {tail}")
    return r


def printed_value(s):
    """the exact value of a number printed by a program: a double printed with %.17g (the text is the %.17g form of
    the double it reads as; the value is that double), else an exact decimal or a fraction a/b"""
    from fractions import Fraction
    if "/" in s:
        a, b = s.split("/")
        return Fraction(a) / Fraction(b)
    try:
        x = float(s)
        if f"{x:.17g}" == s:
            return Fraction(x)
    except ValueError:
        pass
    return Fraction(s)


def box_contains(line, lo, hi):
    """the box q=[a,b] printed in a RESULT line contains [lo, hi] (exact comparison; False if there is none). ext,
    ext3 and ext4 print the ends of the box they certify, the doubles qlo <= q_lo and qhi >= q_hi, with %.17g, which
    printed_value reads back exactly."""
    try:
        a, b = line.split("q=[", 1)[1].split("]", 1)[0].split(",")
        return printed_value(a) <= lo and printed_value(b) >= hi
    except (IndexError, ValueError, ZeroDivisionError):
        return False


class ServerError(RuntimeError):
    pass


class Server:
    """a long-lived program (n3p, n4p, n5p) answering one line per query on stdin/stdout. A server that exits (it
    exits with status 86 instead of answering after a floating-point exception) or closes its output raises
    ServerError at the next query; close() checks that the exit status is 0."""

    def __init__(self, cmd):
        self.cmd = " ".join(cmd)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        if self._read() != "ready":
            self._fail("no 'ready'")

    def _fail(self, why):
        try:
            self.p.kill()
        except OSError:
            pass
        rc = self.p.wait()
        self._drop_pipes()
        raise ServerError(f"{self.cmd}: {why} (exit status {rc})")

    def _drop_pipes(self):
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass

    def _read(self):
        line = self.p.stdout.readline()
        while line and not line.strip():        # FPFLAG_FAILURE is printed after an empty line
            line = self.p.stdout.readline()
        if not line:
            self._fail("closed its output")
        if FPFLAG in line:
            self._fail(line.strip())
        return line.strip()

    def ask(self, line):
        try:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
        except (OSError, ValueError):           # broken pipe, or pipe already closed by kill()
            self._fail("died")
        return self._read().split()

    def close(self):
        try:
            self.p.stdin.write("end\n")
            self.p.stdin.flush()
            self.p.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            rest = self.p.stdout.read()
        except ValueError:                       # closed by kill()
            rest = ""
        rc = self.p.wait()
        if rc != 0 or FPFLAG in rest:
            raise ServerError(f"{self.cmd}: exit status {rc} at the end {rest.strip()[:200]}")

    def kill(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        self._drop_pipes()


# ---------------------------------------------------------------- command line

def _run(argv):
    log, prog, args = argv[0], os.path.basename(argv[1]), argv[2:]
    head = header(drivers=[__file__], programs=[prog], args=[prog] + args)
    r = subprocess.run([os.path.join(HERE, prog)] + args, capture_output=True, text=True)
    out = [mark(l, r) if l.startswith("RESULT") else l for l in r.stdout.splitlines()]
    with open(log, "w") as f:
        f.write(head + "\n")
        for l in out:
            f.write(l + "\n")
    sys.stderr.write(r.stderr)
    print(head)
    print("\n".join(l for l in out if l.startswith("RESULT")) or "(no RESULT line)")
    if failed(r):
        print(f"REJECTED: exit status {r.returncode}{' with ' + FPFLAG if FPFLAG in r.stdout else ''}")
        return r.returncode or 1
    return 0


def _check(log):
    ok = True
    with open(log) as f:
        lines = [l.rstrip("\n") for l in f if l.startswith("#")]
    heads = [l for l in lines if l.startswith(TAG)]
    if not heads:
        print(f"{log}: no provenance line")
        return 1
    for l in heads:
        fl = fields(l)
        names = fl["files"].split(",")
        progs = [] if fl["programs"] == "none" else fl["programs"].split(",")
        missing = [n for n in names if not os.path.exists(_path(n))]
        code = digest([n for n in names if n not in missing]) if not missing else "missing " + ",".join(missing)
        binh = (digest(progs) if all(os.path.exists(_path(p)) for p in progs) else "missing") if progs else "none"
        c_ok, b_ok = code == fl["code"], binh == fl["bin"]
        ok = ok and c_ok and b_ok
        print(f"start={fl.get('start')}: code {'matches' if c_ok else 'DIFFERS'}, binaries "
              f"{'match' if b_ok else 'DIFFER'} ({len(names)} files, programs {fl['programs']})")
    for l in lines:
        if l.startswith("# input ") or l.startswith("# output "):
            kind, name, sha = l.split()[1:4]
            p = os.path.join(os.path.dirname(os.path.abspath(log)), name)
            if os.path.exists(p):
                with open(p, "rb") as f:
                    same = "sha256=" + hashlib.sha256(f.read()).hexdigest() == sha
                print(f"{kind} {name}: {'matches' if same else 'DIFFERS'}")
                ok = ok and same
            else:
                print(f"{kind} {name}: not found next to the log")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "run":
        sys.exit(_run(sys.argv[2:]))
    if len(sys.argv) == 3 and sys.argv[1] == "check":
        sys.exit(_check(sys.argv[2]))
    sys.exit(__doc__)
