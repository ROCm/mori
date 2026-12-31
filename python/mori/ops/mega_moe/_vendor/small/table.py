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
#
# This file is vendored from aiter, where it carries the notice below. It is
# reproduced here unchanged as the upstream attribution; the MIT grant above is
# mori's, and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (c) 2025 FlyDSL Project Contributors
#
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py (its arrive, w_reuse and tile16 parts
# from b5d9d1bac9), the dispatch table.
"""The small-path kernel's dispatch table (the int64 table a launch reads) and the layout of its rank-local words."""

from enum import IntEnum


class DispatchSlot(IntEnum):
    """Words of the dispatch table: addresses, unless said otherwise."""

    RUNNING = 9  # expert counters, two launch-parity halves
    COUNT_DONE = 10  # source flags, two halves
    LAUNCH_EPOCH = 12  # the last launch's epoch, at word EPOCH_WORD
    WORK_HEAD = 13  # 16 words an XCD: claim counters
    GROUP_DONE = 14  # producers done
    G2_AQ = 16  # GEMM1's output and scales
    G2_ASCALE = 17
    G2_STIDS = 21  # srcmap and weights by slot
    G2_SWEIGHTS = 22
    G2_P2P_COMB_INP = 24  # every rank's combine input
    G2_CNT = 25  # GEMM1 tiles done a m-tile, and its ready epoch
    G2_READY = 26
    G1_SK = 27  # split_k's scratch
    FC_CNT = 28  # the combine's tickets
    FC_XDB = 29  # combine flags, and every rank's
    FC_P2P_XDB = 30
    FC_INP = 31  # combine input
    FC_XDB_OFF = 35  # byte offset of this rank's word in every rank's combine flags
    TOK_DONE_OFF = 38  # byte offset of the per-token GEMM2 counts from FC_INP
    SH_SYNC = 39  # the shared expert's words (SH_*) or the second output's (SIDE_*); plan records
    SH_ACT = 40  # the shared expert's activation and scales
    SH_ACT_SCALE = 41
    CALL_RECORD = 42  # the block of the call records, 0: none


#: word p of these: rank p's window base
PEER_BASE_SLOTS = tuple(range(44, 52))
TABLE_WORDS = PEER_BASE_SLOTS[-1] + 1
#: index of the last launch's epoch in LAUNCH_EPOCH
EPOCH_WORD = 10

# A plan record an XCD: one i64 per expert, launch epoch << 32 | count. With the shared expert they are behind its
# words.
PLAN_REC_STRIDE = 4096
PLAN_REC_BYTES = 8 * PLAN_REC_STRIDE
PLAN_REC_SHARED_OFF = 4096
SH_SYNC_BYTES = PLAN_REC_SHARED_OFF + PLAN_REC_BYTES

# SH_SYNC with the shared expert: claim heads of the GEMM1 and GEMM2 units and of x's rows (4 a claim), x's rows
# written; then a GEMM1 unit count and a ready epoch per m-tile (at most 16 of them).
SH_HEAD, SH_HEAD2, SH_XQ, SH_XQ_DONE = 0, 1, 2, 3
SH_CNT, SH_READY = 16, 32

# SH_SYNC with a second output (shared_bf16.SideSpec): the GEMM1 and GEMM2 claims, the GEMM1 units done, the
# workgroups through.
SIDE_HEAD1, SIDE_DONE1, SIDE_HEAD2, SIDE_OUT = 0, 16, 32, 48
SIDE_WORDS = 64

# split_k: arrival counters (one i32 per XCD and split unit, at most G1_SK_MAXO an XCD), then the pieces' fp32
# partials.
G1_SK_MAXO = 16
G1_SK_CNT_BYTES = 4096
G1_SK_PIECE_BYTES = 32 * 256 * 4


def g1_sk_scratch_bytes(split: int) -> int:
    """Bytes of split_k's scratch for ``split`` pieces a unit."""
    return G1_SK_CNT_BYTES + 8 * G1_SK_MAXO * split * G1_SK_PIECE_BYTES
