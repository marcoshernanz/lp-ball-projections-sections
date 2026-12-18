"""Sections of B_p^3: the cover of the triangle {1 >= b >= c >= 0} for one interval of exponents, for the figure.

Runs the same steps as sec3_sweep.task (local certificates, then the boxes of sec3_caps.run) and writes the
accepted boxes with their bounds and references to a JSON file.
Usage: sec3_cover.py p_lo p_hi out.json
"""
import json
import sys
from fractions import Fraction

import provenance
import sec3_caps
import sec3_local
import sec3
from sec3 import code_hash, require
from sec3_sweep import D_MAX, E_MIN


def main():
    plo, phi, out = Fraction(sys.argv[1]), Fraction(sys.argv[2]), sys.argv[3]
    head = sec3.header()
    print(head, flush=True)
    rec = {"p": [str(plo), str(phi)], "dd": "0", "de": "0", "code": code_hash(), "provenance": head}
    if plo < D_MAX:
        r = sec3_local.certify("d", plo, phi)
        require(r["ok"])
        rec["dd"] = r["delta"]
    if phi > E_MIN:
        r = sec3_local.certify("e", plo, phi)
        require(r["ok"])
        rec["de"] = r["delta"]
    boxes = []
    c = sec3_caps.run(plo, phi, Fraction(rec["dd"]), Fraction(rec["de"]), record=boxes)
    require(c["ok"])
    rec.update(caps=c["boxes"], psplits=c["psplits"], worst=c["worst_rel"], boxes=boxes)
    with open(out, "w") as f:
        json.dump(rec, f)
    print(f"p=[{plo},{phi}] dd={rec['dd']} de={rec['de']} boxes={c['boxes']} accepted={len(boxes)} "
          f"worst={c['worst_rel']:.3g}")
    print(provenance.file_line("output", out))


if __name__ == "__main__":
    main()
