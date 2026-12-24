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
"""Measured ceilings and costs of gfx950 (AMD Instinct MI355X) for model.py: `from arch.gfx950 import R`."""

from model import Resource

# ---- gfx950 / MI355X ceilings ----
# Each value names its source: a file:line in this repo (paths under python/mori/ops/ shortened to the op), or a
# bench script and its date. None = not measured: the framework reports bounds that need it as unknown instead of
# guessing. Match the condition a source gives (ranks, size, concurrent load) before reusing a number.
#
# Bytes/s, FLOP/s. One GPU's view: 'xgmi' and 'sdma' carry the bytes leaving this GPU to all peers.
CLK = 2.03e9  # Hz: the clock the per-clk ceilings are converted at; set it to the op's measured clock
R = {
    r.name: r
    for r in [
        # xGMI: 7 links (one per peer, ag_gemm/README.md:79), line rate 76.8 GB/s each (gemm_a2a/README.md:504), but
        # the GPU tops out at 470 GB/s out with all seven busy (gemm_ar/README.md:1174) -> 67 GB/s per link when all are
        # used. Single link alone ~55 GB/s achieved (known-issues/SKILL.md:86, gemm_ar/kernels_lsa.py:300).
        Resource(
            "xgmi",
            P_sat=470e9,
            p_unit=76.8e9,
            units=7,
            src="gemm_ar/README.md:1174; gemm_a2a/README.md:504",
        ),
        # SDMA transport: one queue per peer as mori builds it; 60.9 GB/s per queue at large puts (sdmabw.py); the repo
        # records 59 GB/s at 4 MB, one queue, 2 ranks, and a fit of that table gives 59.0 (cco-sdma-api/SKILL.md:334-345,
        # benchmark/cco/README.md:176).
        # Engines per GPU: not recorded in this repo, so units = queues used, not engines owned.
        Resource(
            "sdma",
            p_unit=60.9e9,
            units=7,
            src="sdmabw.py (example 11); cco-sdma-api/SKILL.md:345",
            kind="transport",
        ),
        # CU peer stores (LSA push): ~44 GB/s per link (gemm_ar/README.md:2165), 46.1 (gemm_a2a/README.md:510). Pull
        # rate is not given as a bandwidth.
        Resource(
            "lsa_push",
            p_unit=46e9,
            units=7,
            src="gemm_ar/README.md:2165; gemm_a2a/README.md:510",
            kind="transport",
        ),
        # LSA pull (CU reads of peers' windows, 7 peers at once): ~412-415 GB/s per GPU, reached at 16-48 blocks by a
        # loads-only probe (2026-11-19).
        Resource(
            "lsa_pull",
            p_unit=413e9 / 7,
            units=7,
            src="loads-only probe 2026-11-19: 413 GB/s with 7 peers = 59 GB/s per link read",
            kind="transport",
        ),
        # HBM: 7 TB/s was a local gather cco-sdma-api quoted until #1131 removed it; no record in this repo now, and
        # G950-XGMI-03 measures less (DISPUTED below). The part is ~8 TB/s. Per-block rate is
        # kernel-specific (bytes in flight: 24 blocks of a reduce 1.11 TB/s, gemm_ar/kernels_sdma.py:67) so p_unit is
        # left to the stage.
        Resource(
            "hbm",
            P_sat=7.0e12,
            src="unsourced since #1131 (cco-sdma-api quoted a ~7 TB/s local gather)",
        ),
        # LLC (MALL, 256 MB): hot loop 4308 GB/s, one cold pass 2561 (benchmark/cco/flydsl/gemm_ar/timing.py:35-37).
        Resource(
            "llc", P_sat=4.308e12, src="benchmark/cco/flydsl/gemm_ar/timing.py:36"
        ),
        # Per-CU levels of a GEMM K loop (bw microbench, 1 WG/CU, 8 waves; per-clk rates are what was measured, x CLK).
        # L2 -> CU: the ~64 B/clk return path to VGPRs binds, not L2 (L2 hit = L1 hit within 6%).
        Resource(
            "l2_cu",
            p_unit=58.9 * CLK,
            units=256,
            src="bw microbench 2026-11-22: 58.9 B/clk/CU",
        ),
        # ds_read_b128 with contiguous lanes; a lane stride of 32 / 64 / 128 B gives 126 / 64 / 32 B/clk.
        Resource(
            "lds_read",
            p_unit=248 * CLK,
            units=256,
            src="bw microbench 2026-11-22: 248 B/clk/CU",
        ),
        Resource(
            "lds_write",
            p_unit=78.5 * CLK,
            units=256,
            src="bw microbench 2026-11-22: ds_write_b128 78.5 B/clk/CU",
        ),
        # v_mfma_scale_f32_16x16x128_f8f6f4 (fp8 x fp4): 32 clk at 2 waves/SIMD, 2*16*16*128 flop, 4 SIMDs per CU.
        Resource(
            "mfma_f8f6f4",
            p_unit=2 * 16 * 16 * 128 / 32 * 4 * CLK,
            units=256,
            src="MFMA microbench 2026-11-21",
        ),
        # MFMA fp8 dense: NOT MEASURED (an assumed peak is not allowed here).
        Resource(
            "mfma_fp8",
            P_sat=None,
            units=256,
            src="unmeasured: needs a same-shape MFMA microbench",
        ),
    ]
}

# Measured 2026-11-19, no record in this repo yet:
#   per-chunk publish: write-through sc0|sc1 <= 0.3 us; system release fence 0.4-0.6; threadfence_system 1.1-1.4
#   consumer flag check (set) 0.21 us/chunk; one-way flag flip 0.68 idle / 1.0 under pull / 1.7 under producer load
#   LDS-DMA pull (buffer_load ... lds) from a peer works; alone 293-329 us vs 264 register-staged

# ---- costs per event (us): name -> (value or (lo, hi), condition, source) ----
# Handoffs, alphas and probe prices for the tree. Not a rate: never in the roofline.
COST = {
    # SDMA engine. mori from #1131 (0a93187c3) on: before it cco padded every COPY with a NOP that the engine drained
    # (~2 us per packet); arch/corrections.md C-009 has the old values.
    "sdma_packet": (
        0.1,
        "engine time per packet beyond its data time, 64 B to 7 KB",
        "cco-sdma-api/SKILL.md:355",
    ),
    "sdma_issue_64": (
        (1.9, 3.22),
        "one wave issuing 64 packets as one SameQueue group (~30 ns/packet in the text, 50 in the table)",
        "cco-sdma-api/SKILL.md:204, 361-362",
    ),
    # A node's alpha for an SDMA put: fits of t = alpha + V / beta.
    "sdma_put": (
        5.8,
        "put + completion, serial per message; measured before #1131, not re-measured since",
        "sdmabw.py (example 11); benchmark/cco/README.md:177 (~6 us round trip at 1 KB)",
    ),
    "sdma_put_pipelined": (
        0.52,
        "pipelined put interval: fit of back-to-back puts, 32 KB to 4 MB, one link",
        "fit of cco-sdma-api/SKILL.md:334-345",
    ),
    "sdma_signal": (
        0.1,
        "a trailing signal is one 32 B ATOMIC packet, retired like any other packet",
        "cco-sdma-api/SKILL.md:233-235, 355",
    ),
    "waitsignal_vs_quiet": (
        (0.24, 0.62),
        "waitSignal faster than quiet, 8 B / 64 KB",
        "cco-sdma-api/SKILL.md:263-264",
    ),
    "cu_poll_then_put": (
        (7.1, 8.5),
        "CU polls a set flag then puts, 4 KB / 64 KB",
        "cco-sdma-api/SKILL.md:433",
    ),
    "prebuilt_ring": (
        (5.9, 7.3),
        "packets pre-placed, CU only rings, 4 KB / 64 KB",
        "cco-sdma-api/SKILL.md:434",
    ),
    "post_wait_mem": (
        (4.4, 5.8),
        "engine-side wait then put, 4 KB / 64 KB",
        "cco-sdma-api/SKILL.md:435",
    ),
    "post_wait_mem_held": (
        1.6,
        "over a plain put when the wait already holds",
        "cco-sdma-api/SKILL.md:460",
    ),
    # xGMI and polls
    "xgmi_round_trip": (
        0.6,
        "one thread, 16 serial round trips ~10 us",
        "examples/cco/python/13_flydsl_mega_moe_stage1_sdma/sdma_dispatch.py:1043",
    ),
    "signal_poll": (0.12, "one poll of a peer's signal", "sdma_allgather/op.py:46"),
    # launch and graph
    "kernel_launch": ((2.0, 5.0), "one launch, eager", "gemm_ar/README.md:1752"),
    "graph_floor_1call": (
        13.40,
        "single-call graph replay of a tiny kernel",
        "benchmark/cco/flydsl/gemm_ar/timing.py:29",
    ),
    "graph_floor_200": (
        1.51,
        "the same, amortised over 200 calls in one graph",
        "benchmark/cco/flydsl/gemm_ar/timing.py:30",
    ),
}
#: Values a fact in gfx950.md contradicts. arch/open-conflicts.md holds both readings and
#: the measurement that would settle each; a bound that rests on one of these gives both.
#: Do not quietly pick a side here: close the conflict with a run first.
DISPUTED = {
    "R.xgmi": "G950-SDMA-06, G950-XGMI-03: about 61.5 GB/s per link and 334-388 GB/s out "
    "per GPU with every link busy, against 76.8 per link and 470 out here",
    "R.lsa_pull": "G950-XGMI-04: about 55 GB/s per link (388 GB/s in) when every GPU pulls; "
    "the 413 GB/s here is GPU 0 pulling alone",
    "R.hbm": "G950-XGMI-03: own memory reads 5.2-5.3 TB/s and writes 4.6, against 7.0 here",
    "R.mfma_fp8": "U-07: not measured on gfx950; bound_latency.py falls back to the "
    "vendor's 5000 TFLOPS, which no run in this repository shows",
    "COST.sdma_put": "G950-SDMA-01: 4.4-8.5 us by how the put is issued, against a flat 5.8 us "
    "here; both measured before #1131",
}

ALPHA_PUT = COST["sdma_put"][0]  # us; names examples/gemm_ar.py imports
ALPHA_PIPE = COST["sdma_put_pipelined"][0]

# ---- factors (dimensionless) ----
# couple k: GEMM tiles while an SDMA transfer runs (47.5 -> 56 us); the engines are not slowed by the GEMM.
K_GEMM_BESIDE_SDMA = (
    1.18  # a2a_gemm/README.md:249 (m_local=4096); a2a_gemm/README.md:182
)
QUEUE_SHARED_8 = 3.2  # 8 warps on one queue against the same 8 on 8 queues (cco-sdma-api/SKILL.md:321)

# ---- capacity (space, not rate) ----
CAPS = {
    "cus": 256,  # dispatch_combine_v2/tuning_configs/README.md:165
    "lds_bytes_per_cu": 160 * 1024,  # gemm_ag/README.md:803
}
