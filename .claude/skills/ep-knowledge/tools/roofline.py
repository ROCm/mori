#!/usr/bin/env python3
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
"""Roofline for the EPv2 internode v2_ll dispatch/combine: bytes per phase, the floor they
imply, a fixed-cost model, and how measured numbers compare.

    roofline.py [shape options] [--log OUT/r1-base.log ...] [--tokens 4,32,128,...]

Bytes per GPU and phase (v2_ll sends every token to every remote node, and combine
returns one partial per token from each of them):
  dispatch NIC  = T * (nodes-1) * align16(hidden*db + 8*topk + scale_dim*sb + 4)
  combine  NIC  = T * (nodes-1) * (hidden*cb + 4*topk)
  dispatch XGMI = forwarded rows written to same-node PEs (remote peers' share)
  combine  XGMI = expert-output rows read from same-node PEs (remote peers' share)
Floor = L0 + bytes / bandwidth for the binding resource, where L0 is the serial latency a
phase cannot avoid (--d-l0 / --c-l0; on MI355X + AINIC: dispatch ~18 us = first post 3.5 +
RDMA one-way 5 + the last token's forward 4.5 + intra-node sync 5; combine ~23 us = barrier
1.5 + first piece 3.5 + first post 3.5 + one-way 5 + completion marks 5 + final reduction
4.5). Without it a small-T "% of floor" means nothing. Model = fixed + NIC bytes / effective
bandwidth: the calibrated constants (--d-fixed/--d-bw/--c-fixed/--c-bw) come from the slope and
intercept of measured phase times over token counts; re-fit them after every change and
compare the residuals to see which term moved.
"""

import argparse
import collections
import json
import re
import statistics


def shape_bytes(a, T):
    nodes = a.world // a.gpus_per_node
    experts = a.world * a.experts_per_rank
    # probability a token routes at least one of its top-k experts to a given PE
    p_pe = 1 - (1 - a.experts_per_rank / experts) ** a.topk
    pes_per_node = a.gpus_per_node * p_pe
    d_tok = a.hidden * a.db + 8 * a.topk + a.scale_dim * a.sb + 4
    d_tok = (d_tok + 15) // 16 * 16
    c_tok = a.hidden * a.cb + 4 * a.topk
    remote = (a.gpus_per_node - 1) / a.gpus_per_node
    d_nic = T * (nodes - 1) * d_tok
    c_nic = T * (nodes - 1) * c_tok
    d_xgmi = T * nodes * pes_per_node * d_tok * remote
    c_xgmi = a.world * T * p_pe * a.hidden * a.cb * remote
    return d_nic, c_nic, d_xgmi, c_xgmi


def read_logs(paths):
    line = re.compile(r"\]\s+(\S+) T=(\d+) r=\d+ D ([\d.]+) C ([\d.]+)")
    runs = collections.defaultdict(list)
    for p in paths:
        for text in open(p):
            if text.startswith("RESULT_JSON "):
                row = json.loads(text.removeprefix("RESULT_JSON "))
                if (
                    row.get("validated") is not False
                    and row.get("m") is not None
                    and "dispatch_us" in row
                    and "combine_us" in row
                ):
                    runs[(row["tree"], int(row["m"]))].append(
                        (row["dispatch_us"], row["combine_us"])
                    )
                continue
            m = line.search(text)
            if m:
                runs[(m.group(1), int(m.group(2)))].append(
                    (float(m.group(3)), float(m.group(4)))
                )
    return {
        k: (statistics.median(d for d, _ in v), statistics.median(c for _, c in v))
        for k, v in runs.items()
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--gpus-per-node", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=3584)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--experts-per-rank", type=int, default=28)
    ap.add_argument(
        "--db", type=int, default=1, help="dispatch bytes per element (fp8 = 1)"
    )
    ap.add_argument(
        "--cb", type=int, default=2, help="combine bytes per element (bf16 = 2)"
    )
    ap.add_argument("--scale-dim", type=int, default=28)
    ap.add_argument("--sb", type=int, default=4, help="bytes per scale")
    ap.add_argument(
        "--net-gbps", type=float, default=48.0, help="achievable NIC GB/s per GPU"
    )
    ap.add_argument("--xgmi-gbps", type=float, default=400.0, help="peer GB/s per GPU")
    ap.add_argument(
        "--d-l0", type=float, default=18.0, help="dispatch latency floor, us"
    )
    ap.add_argument(
        "--c-l0", type=float, default=23.0, help="combine latency floor, us"
    )
    ap.add_argument("--d-fixed", type=float, default=40.0)
    ap.add_argument("--d-bw", type=float, default=38.0)
    ap.add_argument("--c-fixed", type=float, default=45.0)
    ap.add_argument("--c-bw", type=float, default=44.0)
    ap.add_argument("--tokens", default="4,16,32,64,128,256,512,1024,2048,4096")
    ap.add_argument(
        "--log",
        nargs="*",
        default=[],
        help="ep.py or A/B logs with RESULT_JSON; tree name via --variant",
    )
    ap.add_argument("--variant")
    a = ap.parse_args()

    meas = read_logs(a.log) if a.log else {}
    names = sorted({k[0] for k in meas})
    var = a.variant or (names[0] if names else None)
    print(
        f"floor = L0 (D {a.d_l0:g}, C {a.c_l0:g}) + max(NIC / {a.net_gbps:g}, XGMI / {a.xgmi_gbps:g} GB/s); model D = {a.d_fixed:g} + NIC/{a.d_bw:g}, C = {a.c_fixed:g} + NIC/{a.c_bw:g}"
    )
    print(
        f"{'T':>5} | {'D NIC MB':>8} {'D xgmi':>7} {'D floor':>8} {'D model':>8} {'D meas':>7} {'D %':>5} | "
        f"{'C NIC MB':>8} {'C xgmi':>7} {'C floor':>8} {'C model':>8} {'C meas':>7} {'C %':>5} | {'tot %':>5}"
    )
    for T in [int(t) for t in a.tokens.split(",")]:
        dn, cn, dx, cx = shape_bytes(a, T)
        dfl = a.d_l0 + max(dn / a.net_gbps, dx / a.xgmi_gbps) / 1e3
        cfl = a.c_l0 + max(cn / a.net_gbps, cx / a.xgmi_gbps) / 1e3
        dmo = a.d_fixed + dn / a.d_bw / 1e3
        cmo = a.c_fixed + cn / a.c_bw / 1e3
        m = meas.get((var, T))
        dm, cm = m if m else (None, None)

        def fmt(v):
            return f"{v:7.1f}" if v is not None else f"{'-':>7}"

        def pct(fl, v):
            return f"{fl / v * 100:4.0f}%" if v else f"{'-':>5}"

        tot = pct(dfl + cfl, (dm + cm) if m else None)
        print(
            f"{T:5d} | {dn / 1e6:8.2f} {dx / 1e6:7.2f} {dfl:8.1f} {dmo:8.1f} {fmt(dm)} {pct(dfl, dm)} | "
            f"{cn / 1e6:8.2f} {cx / 1e6:7.2f} {cfl:8.1f} {cmo:8.1f} {fmt(cm)} {pct(cfl, cm)} | {tot}"
        )


if __name__ == "__main__":
    main()
