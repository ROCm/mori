# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Front breakdown of the small MegaMoE kernel from case p chain-stamp dumps (test only).

python mm_front.py <dir> <prefix> <T> <world>   e.g. <dir> pchain4_base_f0 128 4

Per rank and replay, us after the rank's first CTA entry; producer CTAs 1..ndisp:
  pent   producer entry           prow  first token's rows issued      pslot  its fetch-adds back, slot stores issued
  pdrn   every store drained      pflag the last producer's flag stored (or a direct producer's)
  src    all source flags seen (every CTA)                              plan   plan built
Prints the median over replays of each rank's quantiles, then the slowest rank.
"""

import sys

import numpy as np

ST = dict(entry=0, prod=3, src=5, plan=6, prow=16, pslot=17, pflag=18, pent=19, pdrn=20)


def rel(x, ref):
    x = np.asarray(x, dtype=np.int64)
    d = ((x - ref + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
    return np.where(x == 0, np.nan, d.astype(np.float64) / 100.0)


def q(v, p):
    v = v[np.isfinite(v)]
    return float(np.percentile(v, p)) if v.size else float("nan")


def main():
    D, pfx, T, world = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    rows = {}
    for r in range(world):
        d = np.load(f"{D}/{pfx}_T{T}_r{r}.npz")
        nd = int(d["meta"][2])
        per = []
        for j in range(d["cta"].shape[0]):
            cta = d["cta"][j].astype(np.int64)
            e = cta[:, ST["entry"]]
            ref = int(np.min(e[e != 0]))
            w = {k: rel(cta[:, c], ref) for k, c in ST.items()}
            P = slice(1, 1 + nd)
            pr = {k: w[k][P] for k in ("pent", "prow", "pslot", "pdrn", "prod")}
            m = {
                "pent.med": q(pr["pent"], 50),
                "pent.max": q(pr["pent"], 100),
                "prow.med": q(pr["prow"], 50),
                "prow.max": q(pr["prow"], 100),
                "add.p10": q(pr["pslot"] - pr["prow"], 10),
                "add.med": q(pr["pslot"] - pr["prow"], 50),
                "add.p90": q(pr["pslot"] - pr["prow"], 90),
                "add.max": q(pr["pslot"] - pr["prow"], 100),
                "pslot.med": q(pr["pslot"], 50),
                "pslot.max": q(pr["pslot"], 100),
                "drn.med": q(pr["pdrn"] - np.fmax(pr["pslot"], pr["prow"]), 50),
                "pdrn.med": q(pr["pdrn"], 50),
                "pdrn.max": q(pr["pdrn"], 100),
                "pflag": q(w["pflag"], 100),
                "src.min": q(w["src"], 0),
                "src.med": q(w["src"], 50),
                "src.max": q(w["src"], 100),
                "plan.med": q(w["plan"], 50),
            }
            per.append(m)
        rows[r] = {k: float(np.nanmedian([m[k] for m in per])) for k in per[0]}
    keys = list(rows[0])
    print(
        f"FRONT {pfx} T={T} world={world} (us after the rank's first entry; median over replays)"
    )
    print("  rank " + " ".join(f"{k:>9s}" for k in keys))
    for r in range(world):
        print(f"  {r:4d} " + " ".join(f"{rows[r][k]:9.2f}" for k in keys))
    print(
        "   max "
        + " ".join(f"{max(rows[r][k] for r in range(world)):9.2f}" for k in keys)
    )


if __name__ == "__main__":
    main()
