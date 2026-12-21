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
"""Example: model one op with this skill. gemm_ar (Pro TP8 wo_b), fused-sdma, fp8 scatter, fp8 gather over LSA,
arms 'c1r1' (C1 LDS-staged epilogue + R1 wide reduce) and 'fp8' (unchanged).

  1. shape -> loop nest: nodes, their work, loops and dependency edges     work(), tree()
  2. calibrate each stage ONCE from one same-config trace (v3-088, 16k)    TR, eta(), K sweep
  3. schedule it; bound, breakdown, directions on the same structure      op(), bound(), breakdown(), headroom()
  4. ONE size-independent share PHI, fitted on a second size (8k)          PHI
  5. check sizes and shapes that were not fitted                           __main__ (4k, K=1024)
Data: traces of 2026-11-19 on two MI355X hosts (16k / 8k / 4k, K sweep).
"""

import math
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)  # the skill's model.py

from model import (
    Edge,
    Loop,
    Node,
    op,
    bound,
    breakdown,
    headroom,
    linear_fit,
    schedule,
)  # noqa: E402
from model import tile_cost, delta_tau  # noqa: E402
from arch.gfx950 import R, ALPHA_PUT, ALPHA_PIPE  # noqa: E402

# ---- one trace at M=16384 N=7168 K=2048 TP8 (per-call kernel medians, us) and its graph time ----
TR = {
    "c1r1": dict(gemm=475.4, red=46.6, quant=9.8, graph=851.7),
    "fp8": dict(gemm=553.8, red=62.9, quant=10.3, graph=952.5),
}
PULL, BARRIER, TAIL_US = (
    279.6,
    6.6,
    50.0 - 36.1,
)  # tail after the last chunk's put (exposed drain - T_comm/8)
A_K, B_K = linear_fit(
    *zip(
        *[
            (1024, 300.8),
            (1536, 394.8),
            (2048, 476.2),
            (2560, 571.4),
            (3072, 654.7),
            (4096, 825.0),
        ]
    )
)
PHI = 0.0854  # share of each stage's 16k time that does not scale with size (fitted on 8k: U5)
CAL = (16384, 7168, 8)


def work(M, N, w):
    """Work per stage from the shape only."""
    return dict(
        scatter=(w - 1)
        * M
        * N
        / w,  # fp8 scatter bytes out of this GPU (= bytes peers pull)
        reduce=M * N * (1 + 1 / 32),  # w sources x M*N/w fp8 + e8m0 scales through HBM
        quant=3 * M * N / w,  # read bf16, write fp8
        rounds=M / 128 * N / 256 / 256,
    )  # tile rounds on 256 CUs (14 at 16k)


def eta(stage, arm):
    """Efficiency of a bandwidth stage, set once so the scaling part of the 16k trace is reproduced."""
    W = work(*CAL)
    res, wb, t = {
        "red": ("hbm", W["reduce"], TR[arm]["red"]),
        "quant": ("hbm", W["quant"], TR[arm]["quant"]),
        "pull": ("lsa_pull", W["scatter"], PULL),
    }[stage]
    return wb / R[res].rate(7 if res == "lsa_pull" else None) * 1e6 / ((1 - PHI) * t)


def tree(M, N=7168, K=2048, w=8, arm="c1r1", tail=True):
    """The op as a loop nest: GEMM tiles in waves of 256, the scatter in c chunks (one queue per peer, in order)
    fed by the tiles that finish each chunk (chunk-major order), then reduce -> quant -> pull, each waiting for
    all ranks, then the per-call fixed part. `tail`: the drain after the last put (tail kernel), as a handoff.
    """
    W, tiles = work(M, N, w), M / 128 * N / 256
    bands = M // w // 128
    c = max(
        d for d in range(1, min(8, bands) + 1) if bands % d == 0
    )  # chunk rule (op.py:156)
    t_gemm = (
        ((A_K + B_K * K) + TR[arm]["gemm"] - TR["c1r1"]["gemm"]) * tiles / 3584
    )  # K sweep x tiles (+ fp8 tax)
    kids = [
        Node(
            "gemm",
            {"mfma_fp8": 2 * M * N * K},
            t=(1 - PHI) * t_gemm + PHI * TR[arm]["gemm"],
            loop=Loop(tiles),
            unknown="U4",
        ),  # tiles complete continuously (U10: synchronous waves of 256 fit worse)
        Node(
            "scatter",
            {"sdma": W["scatter"], "xgmi": W["scatter"]},
            {"sdma": w - 1, "xgmi": w - 1},
            alpha=ALPHA_PUT,
            loop=Loop(c),
            cu=False,
        ),
        Node("reduce", {"hbm": W["reduce"]}, eta=eta("red", arm)),
        Node("quant", {"hbm": W["quant"]}, eta=eta("quant", arm)),
        Node(
            "pull",
            {"lsa_pull": W["scatter"], "xgmi": W["scatter"]},
            {"lsa_pull": w - 1, "xgmi": w - 1},
            eta=eta("pull", arm),
        ),
        Node(
            "fixed + barrier",
            t=PHI * (TR[arm]["red"] + TR[arm]["quant"] + PULL) + BARRIER,
            split=False,
        ),
    ]
    t_tail = (
        TAIL_US * W["scatter"] / work(*CAL)["scatter"] if tail else 0.0
    )  # fitted, scales with bytes per link
    edges = [
        Edge(
            "gemm", "scatter", map=lambda j: math.ceil((j + 1) * tiles / c) - 1
        ),  # last tile of chunk j
        Edge("scatter", "reduce", t=t_tail),
        Edge("reduce", "quant"),
        Edge("quant", "pull"),
        Edge("pull", "fixed + barrier"),
    ]
    return Node("gemm_ar", children=kids, edges=edges)


def total(M, N=7168, K=2048, w=8, arm="c1r1"):
    """Graph time: schedule + T_fix, T_fix = graph - schedule at the calibration point (overlap, launches; U6)."""
    t_fix = TR[arm]["graph"] - op(tree(*CAL[:2], w=CAL[2], arm=arm), R)
    return op(tree(M, N, K, w, arm), R, T_fix=t_fix)


if __name__ == "__main__":
    meas = {
        16384: (851.7, 952.5),
        8192: (457.0, 492.3),
        4096: (267.7, 282.2),
    }  # v3-088 graph medians
    for M, (c, f) in meas.items():
        tag = {16384: "calibration", 8192: "fits PHI", 4096: "held out"}[M]
        print(
            f"M={M:5d} [{tag:11s}]  c1r1 {total(M):6.1f} vs {c}   fp8 {total(M, arm='fp8'):6.1f} vs {f}"
        )
    for name, kw in (
        ("K=1024", dict(M=16384, K=1024)),
        ("K=4096", dict(M=16384, K=4096)),
        ("TP4 N=5120", dict(M=16384, N=5120, w=4)),
    ):
        a, b = total(**kw), total(**kw, arm="fp8")
        print(
            f"{name:11s} c1r1 {a:6.1f}  fp8 {b:6.1f}  gain {a - b:+6.1f} ({100 * (a / b - 1):+.1f}%)"
        )
    S, t_fix = tree(16384), TR["c1r1"]["graph"] - op(tree(16384), R)
    b = bound(S, R)
    print(
        f"\nM=16384 c1r1: model {op(S, R, t_fix):.1f} us, bound {b['T']:.0f} us ({b['by']}; unmeasured: {b['unmeasured']})"
    )
    for r in breakdown(S, R, t_fix):
        print(
            f"  {'  ' * r['depth']}{r['name']:18s} T {r['T']:6.1f}  exposed {r['exposed']:6.1f}  hidden {r['hidden']:6.1f}"
        )
    print("directions (up to):")
    for d in headroom(S, R):
        g = "     ?" if d["gain"] is None else f"{d['gain']:+6.1f}"
        print(f"  {g}  sens {d['weight']:.3g}  {d['lever']:40s} {d['cond']}")
    T0 = tree(16384, tail=False)
    s0 = schedule(T0, R)
    drain = max(t["end"] for t in s0["tasks"] if t["node"] == "scatter") - max(
        t["end"] for t in s0["tasks"] if t["node"] == "gemm"
    )
    print(
        f"T1: drain beyond T_comm/c from the chunk map + tile order alone: {drain - s0['T_node']['scatter'] / 8:.1f} us "
        f"(measured 13.9)"
    )

    # ---- evidence: this op's model vs its measurements (2026-11-19); exit 1 if a non-documented check fails ----
    fails = []

    def ev(tag, got, want, tol, src, known=False):
        """known=True: a documented open miss, printed but not failing."""
        ok = abs(got / want - 1) <= tol if want else abs(got) <= tol
        fails.extend([] if ok or known else [tag])
        print(
            f"  {'OK  ' if ok else ('MISS' if known else 'FAIL')} {tag:44s} model {got:9.2f}  measured {want:9.2f}  [{src}]"
        )

    print("\nevidence (model vs measured):")
    pts = [  # back-to-back puts, one link, mori from #1131 on
        (32, 35),
        (64, 50),
        (128, 53),
        (256, 54),
        (512, 55),
        (1024, 56),
        (2048, 57),
        (4096, 59),
    ]
    Vs = [kb * 1024 for kb, _ in pts]
    a, b = linear_fit(Vs, [V / (g * 1e9) * 1e6 for V, (_, g) in zip(Vs, pts)])
    ev(
        "SDMA queue rate from t = alpha + V/beta",
        1e6 / b / 1e9,
        R["sdma"].p_unit / 1e9,
        0.05,
        "cco-sdma-api/SKILL.md:334-345",
    )
    ev("pipelined put interval", a, ALPHA_PIPE, 0.05, "cco-sdma-api/SKILL.md:334-345")
    for name, (Tg, drain, c, MN_, w_) in {
        "Pro c=1": (257.5, 493.8, 1, 16384 * 7168, 8),
        "Pro c=8": (265.0, 303.7, 8, 16384 * 7168, 8),
        "Flash TP4 c=8": (202.2, 587.3, 8, 16384 * 5120, 4),
    }.items():
        V = (w_ - 1) * MN_ / w_ * 2
        t = Node(
            "op",
            children=[
                Node("gemm", t=Tg),
                Node(
                    "sc", {"sdma": V}, {"sdma": w_ - 1}, alpha=ALPHA_PUT, loop=Loop(c)
                ),
            ],
            edges=[Edge("gemm", "sc", map="same")],
        )
        ev(
            f"scatter drain after the GEMM, {name}",
            op(t, R) - Tg,
            drain,
            0.08,
            "gemm_ar/README.md",
        )
    ks = [
        (300.8, 285.9),
        (394.8, 203.4),
        (476.2, 137.5),
        (571.4, 86.3),
        (654.7, 84.6),
        (825.0, 86.2),
    ]
    ev(
        "K sweep: exposed drain slope = -(1 - 1/c)",
        (ks[1][1] - ks[0][1]) / (ks[1][0] - ks[0][0]),
        -(1 - 1 / 8),
        0.04,
        "K sweep",
    )
    rq, pl = Node("rq", t=62.0), Node("pull", t=264.0, loop=Loop(8))
    piped = Node("op", children=[rq, pl], edges=[Edge("rq", "pull", map="same")])
    piped.couple = {("rq", "pull"): (96 / 62, 319 / 264)}
    ev(
        "reduce+quant || pull with measured slowdowns",
        62 + 264 - op(piped, R),
        6.2,
        0.25,
        "probe: 5.1-7.3",
    )
    ev("M=4096 total, held out", total(4096), 267.7, 0.02, "quick A/B")
    ev(
        "M=16384 gain c1r1 - fp8",
        total(16384) - total(16384, arm="fp8"),
        -100.8,
        0.05,
        "A/B",
    )
    ev(
        "TP4 N=5120 fp8 total (other w, N)",
        total(16384, N=5120, w=4, arm="fp8"),
        908.3,
        0.03,
        "A/B",
    )
    ev(
        "K=1024 gain",
        total(16384, K=1024) - total(16384, K=1024, arm="fp8"),
        -88.3,
        0.05,
        "A/B",
        known=True,
    )
    ev(
        "M=8192 gain",
        total(8192) - total(8192, arm="fp8"),
        -34.0,
        0.10,
        "3 machines",
        known=True,
    )
    ev(
        "TP4 gain",
        total(16384, N=5120, w=4) - total(16384, N=5120, w=4, arm="fp8"),
        8.4,
        1.0,
        "A/B",
        known=True,
    )
    # TILE: the fp8-scatter epilogue per tile round (ISA counts); C3 batches the re-read, C1 stages in LDS
    KiB, ROUNDS, cost = 1024, 14, dict(n_conc=256, P_hbm=R["hbm"].P_sat)
    fp8, c1 = dict(n_rt=4, bytes_hbm=96 * KiB), dict(n_rt=0, bytes_hbm=-32 * KiB)
    L_rt = (75.8 - 68.3) / ROUNDS / 3  # fitted: fp8 and C3 differ only in round trips
    q = 75.8 / ROUNDS - tile_cost(**fp8, L_rt=L_rt, **cost)
    ev(
        "TILE: C1 - fp8 (held out)",
        delta_tau(dict(fp8, q=q), dict(c1, q=q), ROUNDS, L_rt=L_rt, **cost),
        -82.0,
        0.10,
        "epilogue traces",
    )
    print("FAILED:", fails or "none")
    sys.exit(1 if fails else 0)
