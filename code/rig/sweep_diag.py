"""Run rdiag on consecutive Barthe-Naor boxes covering [q_start, q_end], dimensions nmin..nmax.

Greedy widths: after a certified box the next width doubles (up to w_max), after a failure the width is halved
(down to 1e-7, then the sweep stops). Endpoints are exact decimals (Decimal arithmetic), passed to ./rdiag as
strings, so consecutive boxes share endpoints exactly. A run with an exit status other than 0 (claim proved) or 2
(not proved) or with FPFLAG_FAILURE in its output is a failed attempt, and its line in the log ends with
EXIT=<status>. Writes the provenance line and every RESULT line to the log; prints a summary and exits nonzero unless
the whole range is covered.
Usage: sweep_diag.py q_start q_end nmin nmax log [w0] [w_max]
"""
import subprocess
import sys
from decimal import Decimal

import provenance

q0, q1 = Decimal(sys.argv[1]), Decimal(sys.argv[2])
nmin, nmax = sys.argv[3], sys.argv[4]
log = sys.argv[5]
w = Decimal(sys.argv[6]) if len(sys.argv) > 6 else Decimal("0.0001")
wmax = Decimal(sys.argv[7]) if len(sys.argv) > 7 else Decimal("0.01")

boxes, fails = [], 0
q = q0
head = provenance.header(programs=["rdiag"])
print(head, flush=True)
with provenance.open_log(log, [head]) as f:
    while q < q1:
        qn = min(q + w, q1)
        r = subprocess.run(["./rdiag", str(q), str(qn), nmin, nmax], capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
        line = provenance.mark(line[0] if line else f"RESULT q=[{q},{qn}] ERROR", r, (0, 2))
        f.write(line + "\n")
        f.flush()
        if r.returncode == 0 and not provenance.failed(r):
            boxes.append((q, qn))
            q = qn
            w = min(w * 2, wmax)
        else:
            fails += 1
            w = w / 2
            if w < Decimal("1e-7"):
                break
ok = bool(boxes) and q >= q1 and boxes[0][0] == q0 and all(boxes[i][1] == boxes[i + 1][0]
                                                        for i in range(len(boxes) - 1))
print(f"{len(boxes)} boxes certified, {fails} failed attempts, covered [{q0}, {q}], {'OK' if ok else 'INCOMPLETE'}")
sys.exit(0 if ok else 1)
