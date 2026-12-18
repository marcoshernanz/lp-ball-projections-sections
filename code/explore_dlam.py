"""Dimension 3, floating-point exploration (not part of the proof): where the diagonal d = (1,1,1)/sqrt3 stops being
a local maximum of N_q on the sphere.

The second derivative of s -> N_q(cos(s) d + sin(s) u) at s = 0 is the same for every unit vector u orthogonal to d
(Section 11 of paper/). We estimate it by the symmetric second difference with s = 0.02 and u = (2,-1,-1)/sqrt6,
from the values N_q(c) printed by code/rig/n3p (command "cap c 0"; the cubic term cancels).
Writes results/explore_dlam.txt. Usage: python code/explore_dlam.py
"""
import math
import os
import subprocess

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RIG = os.path.join(ROOT, "code", "rig")

d = [1 / math.sqrt(3)] * 3
u = [2 / math.sqrt(6), -1 / math.sqrt(6), -1 / math.sqrt(6)]
s = 0.02
lines = ["q  second derivative of N_q(cos(s) d + sin(s) u) at s = 0 (difference quotient, s = 0.02)"]
for q in ["1.42", "1.44", "1.45", "1.46", "1.47", "1.48", "1.5"]:
    pts = [[math.cos(t) * d[i] + math.sin(t) * u[i] for i in range(3)] for t in (-s, 0, s)]
    inp = "".join(f"cap {p[0]!r} {p[1]!r} {p[2]!r} 0\n" for p in pts) + "end\n"
    out = subprocess.run(["./n3p", q], input=inp, capture_output=True, text=True, cwd=RIG, check=True).stdout
    v = [float(l.split()[2]) for l in out.splitlines() if l.startswith("cap")]
    lines.append(f"{q}  {(v[0] + v[2] - 2 * v[1]) / s ** 2:+.5f}")
with open(os.path.join(ROOT, "results", "explore_dlam.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
