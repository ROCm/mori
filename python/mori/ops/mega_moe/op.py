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
"""``MegaMoeOp``: an expert-parallel MoE layer (dispatch, GEMM1 + SiLU, GEMM2, combine) in one
persistent kernel launch over cco SDMA, gfx950.

Every rank owns ``experts / world_size`` experts. A call takes this rank's tokens, sends each
one (quantised once to 1x32 MX fp8) to the ranks of its top-k experts with the copy engines,
runs GEMM1 (+SiLU, fp8 quant) and GEMM2 on the rows that land here, sends each row back to its
token's rank, and returns the top-k weighted sum. The phases overlap inside the one launch:
GEMM1 tiles start as their rows land, GEMM2 starts on the row tiles GEMM1 has finished, and the
return puts leave while GEMM2 still computes. See ``README.md``.
"""

from __future__ import annotations

import functools
import warnings
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.cco import cco as _cco
from mori.tensor_utils import from_gpu_ptr

from . import fused as _fused
from . import gemm1 as _gemm1
from . import gemm2 as _gemm2
from . import lever2 as _lever2
from . import shared_bf16 as _bf16
from . import shared_big as _shb
from ._vendor.small import config as _scfg
from ._vendor.tensor_shim import _run_compiled
from .dispatch import (
    MRG_J_MAX,
    MRG_TOK_MAX,
    Arena,
    Stage1SdmaPrepare,
    prepare_lds_bytes,
    sched_lds_words,
)
from .small import (
    SmallPath,
    exchange_words,
    peer_ptrs,
    small_cap_rule,
    small_selected,
    small_window_bytes,
    small_window_cap,
)
from .stage2 import (
    CDONE_STRIDE,
    COMB_LDS,
    MIN_SBM,
    WAVE,
    ArenaLayout,
    _align,
    build_combine,
)
from .weights import MegaMoeWeights

#: GEMM1 tile loop changes of example 13's ``--tile-opt``, per sort block (rows per M tile)
_TILE_OPT = dict(
    hoist_prologue=True, kpipe=1, a_dbuf=1, xcd_order=True, xcd_steal=2, fin_off=True
)
#: at 128 rows an expert's tail tile runs 32 or 64 rows of MFMAs when the rest is padding (aiter's short and
#: mid tails; other rows in ``_TAIL_ROWS_CALL``'s calls)
_TILE_OPT_SBM = {
    128: dict(sa_pack=True, epi_remat=1, short_rows=32, mid_rows=64),
    64: dict(kunroll=2),
}

#: rows of one stage1 put past the head chunks
_CHUNK_ROWS = 256
#: (workgroups of 256, from tokens) that start GEMM2 at once at 4 ranks (bit-identical output)
_G1_EARLY_EP4 = (96, 2048)
#: the same at 8 ranks with bf16 rows (twice the return bytes), from 4096 tokens
_G1_EARLY_B16_EP8 = (96, 4096)
#: early GEMM2 spans by (bf16 rows, ranks, experts a rank, hidden, inter, topk): (from, to tokens, workgroups of 256,
#: sixteenths of GEMM1 they run first), on 128-row GEMM1 tiles; a listed layout keys its early builds on max_tokens
_G1_EARLY_SPANS: dict[tuple, tuple] = {
    (False, 4, 96, 5120, 2304, 6): (
        (1024, 2624, 128, 8),
        (2625, 3327, 128, 10),
        (3328, 3839, 128, 8),
    ),  # V4.1 Flash EP4
    (True, 4, 96, 5120, 2304, 6): (
        (1280, 1663, 128, 10),
        (1664, 3583, 128, 8),
    ),  # V4.1 Flash EP4
    (False, 4, 96, 7168, 3072, 6): (
        (1408, 1823, 128, 10),
        (1824, 2495, 128, 8),
        (2496, 3583, 160, 12),
        (3584, 1 << 15, 128, 8),
    ),  # V4 Pro EP4
    (True, 4, 96, 7168, 3072, 6): (
        (1600, 3712, 128, 8),
        (3713, 1 << 15, 160, 10),
    ),  # V4 Pro EP4
    (False, 4, 32, 6144, 3072, 4): (
        (1057, 3583, 128, 10),
        (3584, 1 << 15, 128, 8),
    ),  # MiniMax M3 EP4
    (True, 4, 32, 6144, 3072, 4): ((1184, 5119, 128, 8),),  # MiniMax M3 EP4
    (True, 8, 48, 5120, 2304, 6): ((3584, 6143, 128, 8),),  # V4.1 Flash EP8
    (True, 8, 48, 7168, 3072, 6): ((4096, 1 << 15, 128, 8),),  # V4 Pro EP8
    (True, 8, 16, 6144, 3072, 4): (
        (2560, 3583, 96, 8),
        (3584, 1 << 15, 128, 8),
    ),  # MiniMax M3 EP8
    (True, 8, 112, 3584, 3072, 16): (
        (512, 1023, 144, 13),
        (1024, 4096, 144, 11),
    ),  # Kimi K3 EP8
    # EP16 node layers: V4 Pro, k3, V4.1 Flash, MiniMax M3
    (True, 8, 24, 7168, 3072, 6): ((2048, 4096, 96, 8), (4097, 1 << 30, 128, 8)),
    (True, 8, 56, 3584, 3072, 16): ((2048, 4096, 96, 8), (4097, 1 << 30, 128, 8)),
    (True, 8, 24, 5120, 2304, 6): ((3072, 1 << 30, 128, 8),),
    (True, 8, 8, 6144, 3072, 4): ((4096, 1 << 30, 128, 8),),
}
#: rows of each run, at most, that quant pass 1 covers and the prepare puts itself (whole chunks)
_EARLY_ROWS = 512
#: the head chunks of each run: small, so the first experts' rows land early (a chunk's ready word is free)
_HEAD_ROWS = (32,) * 16
#: fixed-cost bit 256: the largest call whose prepare runs in the comm block alone (one token a thread)
_SOLO_MAX = 64
#: return: sort tiles a completion counter covers; rows of every packet (fp8, bf16 rows: about 20 KB, where a copy
#: engine reaches the link's rate)
_RET_CHUNK = 2
_RET_PKT = (4, 2)
#: calls of at least these many tokens a rank send the return over both SDMA engines of a peer link, by (bf16 rows, ranks,
#: experts a rank, hidden, inter, topk); elsewhere the even one alone (on 8 ranks a second engine slows GEMM2 down)
_RET_DUAL_FROM: dict[tuple, int] = {
    (False, 4, 96, 5120, 2304, 6): 8192,  # V4.1 Flash EP4
    (True, 4, 96, 5120, 2304, 6): 4096,  # V4.1 Flash EP4
    (True, 4, 32, 6144, 3072, 4): 4096,  # MiniMax M3 EP4
}
#: merged return rows: a token's rows to one other rank leave it as fewer rows (its final row adds the J rows below it) in
#: calls whose ``max_tokens`` (else ``m_max``) is at least ``from`` tokens a rank, by (bf16 rows, ranks, experts a rank,
#: hidden, inter, topk): (from,), or (from, share, all[, pro]) with fp8 rows: there the merge costs GEMM2 time that even calls
#: do not win back, so each rank decides per call on the device: it merges if its busiest link carries share / 64 of the
#: rows it passes (``dispatch.layout_phase``; even calls: 25 with topk 6 and 27 with topk 4 on 4 ranks, 16 on 8), or if it
#: passes as many rows as in an even call of ``all`` tokens a rank (0: not by that). ``from`` is above the calls of GEMM2's
#: ``tail`` (``_G2_TAIL``), which a merging build does not have. ``pro``: a rank that merges nothing in a call claims GEMM2's
#: tickets at the prologue, as without merging (even calls 0.3% faster; elsewhere the epilogue's claims are as fast)
_RET_MERGE_FROM: dict[tuple, tuple] = {
    (True, 4, 96, 5120, 2304, 6): (513,),  # V4.1 Flash EP4
    (True, 4, 96, 7168, 3072, 6): (513,),  # V4 Pro EP4
    (True, 4, 32, 6144, 3072, 4): (513,),  # MiniMax M3 EP4
    (True, 8, 48, 5120, 2304, 6): (513,),  # V4.1 Flash EP8
    (True, 8, 48, 7168, 3072, 6): (704,),  # V4 Pro EP8
    (True, 8, 16, 6144, 3072, 4): (640,),  # MiniMax M3 EP8
    (True, 8, 112, 3584, 3072, 16): (513,),  # Kimi K3 EP8
    (False, 4, 96, 5120, 2304, 6): (1025, 28, 11500),  # V4.1 Flash EP4
    (False, 4, 96, 7168, 3072, 6): (1025, 36, 0),  # V4 Pro EP4
    (False, 4, 32, 6144, 3072, 4): (1025, 30, 0),  # MiniMax M3 EP4
    (False, 8, 48, 5120, 2304, 6): (2049, 18, 0),  # V4.1 Flash EP8
    (False, 8, 16, 6144, 3072, 4): (1152, 22, 0, 1),  # MiniMax M3 EP8
    (False, 8, 112, 3584, 3072, 16): (513, 18, 0),  # Kimi K3 EP8
}
#: merged return rows: deferred rows a final row takes at most (J)
_RET_MERGE_J = 2
#: the compact receive capacity's padding unit (aiter's ``capacity_tile_m``)
_UNIT = 128
#: GEMM1's columns per tile (``_G1_TN``: narrower in the smallest calls)
_TILE_N = 512
_FP8_ROW_GROUP = 32
#: calls of more tokens (``max_tokens``) take the big path, faster there than the small one, by (bf16 rows, ranks, experts
#: a rank, hidden, inter, topk); routed-only op
_SMALL_TO: dict[tuple, int] = {
    (True, 8, 48, 7168, 3072, 6): 480,  # V4 Pro EP8
    (False, 8, 48, 7168, 3072, 6): 416,
    (False, 8, 48, 5120, 2304, 6): 496,  # V4.1 Flash EP8
    (False, 8, 16, 6144, 3072, 4): 384,  # MiniMax M3 EP8
    (True, 4, 96, 7168, 3072, 6): 416,  # V4 Pro EP4
    (False, 4, 96, 7168, 3072, 6): 384,
    (False, 4, 96, 5120, 2304, 6): 400,  # V4.1 Flash EP4
    (False, 4, 32, 6144, 3072, 4): 288,  # MiniMax M3 EP4
    (False, 8, 112, 3584, 3072, 16): 448,  # Kimi K3 EP8
}
#: 128-row GEMM1 tiles published at once (fixed-cost bit 128, with ``epi_t0``) in calls of these tokens (inclusive
#: ranges), by (bf16 rows, ranks, experts a rank, hidden, inter, topk)
_PUB_CALL: dict[tuple, tuple] = {
    (False, 8, 48, 5120, 2304, 6): ((257, 1184),),  # V4.1 Flash EP8
    (True, 8, 48, 5120, 2304, 6): ((513, 1248), (3584, 1 << 15)),  # V4.1 Flash EP8
    (True, 8, 48, 7168, 3072, 6): ((4096, 1 << 15),),  # V4 Pro EP8
    (False, 8, 16, 6144, 3072, 4): ((465, 1408),),  # MiniMax M3 EP8
    (True, 8, 16, 6144, 3072, 4): ((465, 1408), (3584, 1 << 15)),  # MiniMax M3 EP8
    (False, 4, 96, 5120, 2304, 6): ((1025, 1 << 15),),  # V4.1 Flash EP4
    (True, 4, 96, 5120, 2304, 6): ((832, 1 << 15),),  # V4.1 Flash EP4
    (False, 4, 96, 7168, 3072, 6): ((1408, 1 << 15),),  # V4 Pro EP4
    (True, 4, 96, 7168, 3072, 6): ((832, 1 << 15),),  # V4 Pro EP4
    (False, 4, 32, 6144, 3072, 4): ((257, 1 << 15),),  # MiniMax M3 EP4
    (True, 4, 32, 6144, 3072, 4): ((257, 512), (928, 1 << 15)),  # MiniMax M3 EP4
    (True, 8, 24, 5120, 2304, 6): ((1024, 1791),),  # V4.1 Flash EP16 node layer
    (True, 8, 8, 6144, 3072, 4): ((1025, 2303),),  # MiniMax M3 EP16 node layer
    (True, 8, 24, 7168, 3072, 6): ((1025, 1791),),  # V4 Pro EP16 node layer
}
#: the same with 64-row GEMM1 tiles (small capacities): in calls of ``_CHUNK_ROWS`` + 1 to these many tokens
_PUB64_TO: dict[tuple, int] = {
    (b16, *shape): top
    for b16 in (True, False)
    for shape, top in (
        ((8, 48, 7168, 3072, 6), 384),  # V4 Pro EP8
        ((8, 16, 6144, 3072, 4), 480),  # MiniMax M3 EP8
        ((4, 32, 6144, 3072, 4), 416),  # MiniMax M3 EP4
    )
}
#: rows a 128-row GEMM1 tail tile runs (short, mid; elsewhere 32, 64, and 128 for a fuller one) in calls of these tokens
#: (inclusive), by the same key: (from, to, short, mid) spans, where many experts get 65 to 96 rows past a multiple of 128
_TAIL_ROWS_CALL: dict[tuple, tuple] = {
    (False, 8, 48, 5120, 2304, 6): ((570, 740, 64, 96),),  # V4.1 Flash EP8
    (False, 8, 48, 7168, 3072, 6): ((513, 800, 64, 96),),  # V4 Pro EP8
    (True, 8, 16, 6144, 3072, 4): ((257, 352, 64, 96),),  # MiniMax M3 EP8
    (False, 4, 96, 5120, 2304, 6): (
        (1040, 1664, 64, 96),
        (3136, 3520, 64, 96),
    ),  # V4.1 Flash EP4
    (False, 4, 96, 7168, 3072, 6): (
        (1040, 1620, 32, 96),
        (3072, 3584, 32, 96),
    ),  # V4 Pro EP4
    (False, 4, 32, 6144, 3072, 4): (
        (577, 800, 64, 96),
        (1560, 1830, 64, 96),
    ),  # MiniMax M3 EP4
    (True, 4, 32, 6144, 3072, 4): ((513, 720, 64, 96),),
    (False, 8, 112, 3584, 3072, 16): ((480, 767, 32, 96),),  # Kimi K3 EP8
    (True, 8, 112, 3584, 3072, 16): ((480, 767, 32, 96),),
}
#: GEMM1 fold tiles (an expert's last m-tile of at most 16 rows runs in the m-tile before it) in calls of these tokens
#: (inclusive ranges), by the same key: where many experts get a few rows more than a multiple of 128
_FOLD_CALL: dict[tuple, tuple] = {
    (False, 8, 48, 5120, 2304, 6): (
        (897, 1248),
        (1889, 2304),
        (2945, 3328),
        (3969, 4352),
    ),  # V4.1 Flash EP8
    (True, 8, 48, 5120, 2304, 6): (
        (897, 1248),
        (1953, 2239),
        (3009, 3263),
    ),  # V4.1 Flash EP8
    (False, 8, 48, 7168, 3072, 6): (
        (929, 1280),
        (1905, 2303),
        (2945, 3200),
    ),  # V4 Pro EP8
    (True, 8, 48, 7168, 3072, 6): (
        (929, 1280),
        (1889, 2303),
        (2945, 3264),
    ),  # V4 Pro EP8
    (True, 8, 16, 6144, 3072, 4): ((961, 1072),),  # MiniMax M3 EP8
    (False, 4, 96, 5120, 2304, 6): ((2081, 2624), (3905, 4672)),  # V4.1 Flash EP4
    (True, 4, 96, 5120, 2304, 6): (
        (1793, 1951),
        (2145, 2495),
        (4033, 4480),
    ),  # V4.1 Flash EP4
    (False, 4, 96, 7168, 3072, 6): (
        (1824, 2624),
        (3713, 4672),
        (5889, 6656),
    ),  # V4 Pro EP4
    (True, 4, 96, 7168, 3072, 6): ((1729, 2559),),  # V4 Pro EP4
    (False, 4, 32, 6144, 3072, 4): ((945, 1056),),  # MiniMax M3 EP4
    (True, 4, 32, 6144, 3072, 4): ((945, 1183),),  # MiniMax M3 EP4
    (True, 8, 112, 3584, 3072, 16): ((896, 1024),),  # Kimi K3 EP8
    (False, 8, 112, 3584, 3072, 16): ((896, 1024),),
}
#: the work items of an expert's only GEMM1 m-tile on one XCD (its rows are read once there) in calls of up to these many
#: tokens, by (ranks, experts a rank, hidden, inter, topk); else, and for experts of more m-tiles, a weight slice's items
_XCD_TILE_TO: dict[tuple, int] = {
    (8, 48, 5120, 2304, 6): 896,  # V4.1 Flash EP8
    (8, 48, 7168, 3072, 6): 896,  # V4 Pro EP8
    (4, 96, 5120, 2304, 6): 2304,  # V4.1 Flash EP4
    (4, 96, 7168, 3072, 6): 2048,  # V4 Pro EP4
    (4, 32, 6144, 3072, 4): 896,  # MiniMax M3 EP4
    (8, 112, 3584, 3072, 16): 1024,  # Kimi K3 EP8
}
#: the combine of the blocks that own a token, for calls with fewer tokens than combine blocks
_COMB_ACT = 2
#: early combine: rows of a return run between two progress words
_RET_PROG = 32
#: bf16 rows: the early combine on these layouts
_E_B16 = {
    (8, 48, 5120, 2304, 6),  # V4.1 Flash EP8
    (8, 48, 7168, 3072, 6),  # V4 Pro EP8
    (8, 16, 6144, 3072, 4),  # MiniMax M3 EP8
    (4, 96, 5120, 2304, 6),  # V4.1 Flash EP4
    (4, 96, 7168, 3072, 6),  # V4 Pro EP4
    (4, 32, 6144, 3072, 4),  # MiniMax M3 EP4
}
#: fp8 rows: the loads-first combine in calls of up to these many tokens where the instance's own combine is not one
_LDF_CALL = {
    (4, 96, 5120, 2304, 6): 8192,  # V4.1 Flash EP4
    (4, 96, 7168, 3072, 6): 4096,  # V4 Pro EP4
    (8, 48, 5120, 2304, 6): 8192,  # V4.1 Flash EP8
}
#: (fp8 rows, bf16 rows): 128-row GEMM1 tiles from these many tokens a rank, 64-row below (unlisted: 1025)
_SBM128_FROM = {
    (8, 48, 7168, 3072, 6): (512, 512),  # V4 Pro EP8
    (8, 48, 5120, 2304, 6): (512, 512),  # V4.1 Flash EP8
    (8, 16, 6144, 3072, 4): (1024, 1024),  # M3 EP8
    (4, 96, 7168, 3072, 6): (1024, 832),  # V4 Pro EP4
    (4, 96, 5120, 2304, 6): (1024, 832),  # V4.1 Flash EP4
    (4, 32, 6144, 3072, 4): (1024, 928),  # M3 EP4
    (8, 112, 3584, 3072, 16): (379, 379),  # Kimi K3 EP8
}
#: calls of at most this many tokens on a rank build the layout in one workgroup (above it every worker does)
_LAY1_MAX = 256
#: W1 / W2 load cache modifiers (3 = nt | sc0) and the token range of the calls that stream them
_NT, _NT_TOKENS = (3, 3), (4, 128)
#: (GEMM1 tile_n, up to tokens) and (short rows of a 64-row tile, up to tokens)
_G1_TN, _G1_SH = (256, 2), (32, 2)
#: per-rank VMM besides the windows: the device communicators (two) and VMM rounding
_VMM_EXTRA = 512 << 20
#: shared expert weight-scale grids (MegaMoeSharedWeights.scale_block) by the dense format's key (config SH_FORMAT)
_SH_GRID = {1: "1x32", 32: "32x32", 128: "128x128"}
#: big path, shared expert: from this T a rank a call given shared_dense writes it first (the dense GEMMs beat the tiles)
_SH_DENSE_FROM = {
    (8, 48, 5120, 2304, 6): 6144,  # V4.1 Flash EP8
    (8, 48, 7168, 3072, 6): 8192,  # V4 Pro EP8
    (8, 16, 6144, 3072, 4): 8192,  # M3 EP8 (MXFP8 and MXFP4)
}
#: shared experts on the full hidden states: (shared_hidden, shared_inter) by (ranks, experts a rank, hidden, inter, topk)
_SH2: dict[tuple, tuple] = {(8, 112, 3584, 3072, 16): (7168, 6144)}  # Kimi K3 EP8
#: ``shared_hidden``, big path: a pass of up to this many tokens a rank (its max_tokens) computes the shared expert in its
#: own kernel (``shared_bf16.make_phase``), a larger one in launches of their own before it; and the phase's tile by
#: the pass's max_tokens
_SH2_FUSE_TO = 3072
_SH2_TILES = ((512, ((256, 256), (128, 128))), (1 << 30, ((256, 256), (256, 256))))
#: the phase's front budget by the pass's max_tokens: GEMM1 units an XCD that the first workers to reach their first
#: routed tile take before it
_SH2_FRONT = ((1024, 32), (1 << 30, 24))
#: the phase's middle (a GEMM2 unit between a worker's GEMM1 and GEMM2 phases) by the pass's max_tokens
_SH2_MIDDLE = ((512, 0), (1024, 1), (1 << 30, 0))
#: shared expert formats, as config SH_FORMAT, of the 2-node op's node layouts (``_sh_plane``)
_SH_NODE_FORMAT = {
    (8, 24, 5120, 2304, 6): ("32x32", 32),  # V4.1 Flash
    (8, 24, 7168, 3072, 6): ("128x128", 128),  # V4 Pro
    (8, 8, 6144, 3072, 4): ("1x32", 32),  # MiniMax M3
}
#: the layouts with a fused shared expert (config SH_FORMAT), for the error message
_SH_LAYOUT_NAMES = ", ".join(
    f"{name} {lay}"
    for name, lay in (
        ("MiniMax M3 EP8", _scfg.LAYOUT),
        ("MiniMax M3 EP4", _scfg.LAYOUT_EP4),
        ("DeepSeek V4.1 Flash EP8", _scfg.LAYOUT_V41F8),
        ("DeepSeek V4.1 Flash EP4", _scfg.LAYOUT_V41F4),
        ("DeepSeek V4 Pro EP8", _scfg.LAYOUT_V4P8),
        ("DeepSeek V4 Pro EP4", _scfg.LAYOUT_V4P4),
    )
)
#: the fixed per-call cost bits every build takes: all of the constructor's list but 256 and 512
_FX = 7423
#: token ranges of the calls whose GEMM2 claims its next ticket in ``publish`` by (ranks, experts a rank, hidden,
#: inter, topk)
_G2_CLAIM_BY: dict[tuple, tuple] = {
    (8, 24, 7168, 3072, 6): ((513, 3072),),  # V4 Pro EP16 node layer
    (8, 24, 5120, 2304, 6): ((384, 3072),),  # V4.1 Flash EP16 node layer
    (8, 8, 6144, 3072, 4): ((1024, 3072),),  # MiniMax M3 EP16 node layer
    (8, 56, 3584, 3072, 16): ((1024, 3072),),  # k3 EP16 node layer
}


def _small_arg(small) -> int | None:
    """The ``small`` kwarg as a capacity: ``None`` / ``""`` / ``"auto"`` auto, else the number."""
    if small is None or small in ("", "auto"):
        return None
    return int(small)


def _comb_rows_arg(comb_rows) -> str:
    """The ``comb_rows`` kwarg: ``None`` / ``""`` the default ``"bf16"``, else ``"bf16"`` or ``"fp8"``."""
    if comb_rows is None or comb_rows == "":
        return "bf16"
    if comb_rows not in ("fp8", "bf16"):
        raise ValueError(f"comb_rows must be 'fp8' or 'bf16', got {comb_rows!r}")
    return comb_rows


def _sh_fp4(w) -> bool:
    """Whether weights ``w`` carry an MXFP4 shared expert."""
    return w.shared is not None and getattr(w.shared, "fmt", "mxfp8") == "mxfp4"


def _pad_skip_for(tokens: int) -> bool:
    """Whether GEMM2 skips the MFMAs of a tile's padding rows (``pad_skip``): it slows a full tile, so
    only up to 2048 tokens per rank, where many 256-row tiles are mostly padding.
    """
    return tokens <= 2048


#: GEMM2's default item: (block_m, block_n, epi_lr, half_k)
_G2_DEFAULT = (256, 256, 0, 0)
#: 128 x 512 GEMM2 items by default from this K (12 k-steps)
_G2_WIDE_MIN_INTER = 3072
#: rule bit 1: from 65 experts a rank no single-workgroup layout; below inter 3072, 128 x 512 GEMM2 items (+ half
#: items) and the grid layout for the calls in _RULE_G2_SPANS. Bit 2: W1 / W2 streamed (_NT) while an expert's rows
#: average at most 27/32 of a GEMM1 M tile
#: bit 1's 128 x 512 calls by (bf16 rows, > 64 experts a rank): token ranges a rank (inclusive); with bf16 rows, calls that
#: merge their return rows (_RET_MERGE_FROM) are faster with these items
_RULE_G2_SPANS = {
    (True, True): ((0, 1 << 15),),
    (False, True): ((0, 1024), (2048, 4096)),
    (True, False): ((0, 8192),),
    (False, False): ((0, 8192),),
}
#: the rule bits by (bf16 rows, ranks, experts a rank, hidden, inter, topk); 0 elsewhere
_RULE_DEFAULT: dict[tuple, int] = {
    (b16, *shape): bits
    for b16 in (True, False)
    for shape, bits in (
        ((4, 96, 5120, 2304, 6), 3),  # V4.1 Flash EP4
        ((4, 96, 7168, 3072, 6), 3),  # V4 Pro EP4
        ((8, 48, 5120, 2304, 6), 3),  # V4.1 Flash EP8
        ((8, 16, 6144, 3072, 4), 2),  # MiniMax M3 EP8
        ((4, 32, 6144, 3072, 4), 2),  # MiniMax M3 EP4
        ((8, 48, 7168, 3072, 6), 2),  # V4 Pro EP8 (bit 1 changes nothing there)
        ((8, 112, 3584, 3072, 16), 3),  # Kimi K3 EP8
        ((8, 24, 5120, 2304, 6), 1),  # V4.1 Flash EP16 node layer
    )
}


#: GEMM2's ``tail`` in calls of these tokens (inclusive) with 128 x 512 items, by (bf16 rows, ranks, experts a rank,
#: hidden, inter, topk), in big-path calls without the shared expert
_G2_TAIL: dict[tuple, tuple] = {
    (False, 8, 48, 5120, 2304, 6): (0, 2048),  # V4.1 Flash EP8
    (True, 8, 48, 5120, 2304, 6): (0, 512),  # V4.1 Flash EP8
    (False, 8, 48, 7168, 3072, 6): (257, 1280),  # V4 Pro EP8
    (True, 8, 48, 7168, 3072, 6): (257, 512),  # V4 Pro EP8
    (False, 8, 16, 6144, 3072, 4): (8, 1151),  # MiniMax M3 EP8
    (True, 8, 16, 6144, 3072, 4): (8, 639),  # MiniMax M3 EP8
    (False, 4, 32, 6144, 3072, 4): (257, 1024),  # MiniMax M3 EP4
    (True, 4, 32, 6144, 3072, 4): (257, 512),  # MiniMax M3 EP4
    (False, 8, 112, 3584, 3072, 16): (0, 512),  # Kimi K3 EP8
    (True, 8, 112, 3584, 3072, 16): (0, 256),  # Kimi K3 EP8
}


def _g2_default(inter: int, hidden: int) -> tuple:
    """``()`` (256 x 256 items) below ``_G2_WIDE_MIN_INTER`` or where ``hidden`` is not a multiple of 512, else (block_m, block_n, epi_lr, half_k, tmin, tmax) of the
    128 x 512 items with one-pass row scales and half items, in every call."""
    return (
        (128, 512, 1, 3, 0, 1 << 30)
        if inter >= _G2_WIDE_MIN_INTER and hidden % 512 == 0
        else ()
    )


class _Stage1Tables(NamedTuple):
    """The receiver's expert-major tables the layout writes, GEMM1 reads and GEMM2 reads back."""

    nvm: int
    sorted_expert_ids: torch.Tensor
    tile_row_base: torch.Tensor
    tile_input_base: torch.Tensor
    num_valid: torch.Tensor
    srcmap: torch.Tensor
    wts: torch.Tensor
    expert_tile_end: torch.Tensor
    max_expert_tiles: torch.Tensor
    out: torch.Tensor
    out_scale: torch.Tensor


def _row_bytes(hidden: int, b16: bool) -> int:
    """Bytes of one return row: bf16, or fp8 with one e8m0 scale per 32 values."""
    return 2 * hidden if b16 else hidden + hidden // _FP8_ROW_GROUP


def _send_room(max_tok: int, topk: int, hidden: int, b16: bool) -> int:
    """Rows of ``S`` that fit beside ``R`` under 2 GiB (the combine's 32-bit offsets)."""
    rb = _row_bytes(hidden, b16)
    return ((1 << 31) - 1 - _align(max_tok * topk) * rb) // rb // 128 * 128


def _receive_rows(world_size: int, max_tok: int, topk: int, epr: int) -> int:
    """Expert-major rows a rank can receive in one call: every (source token, k) plus the padding
    that rounds each expert's section up to a sort block."""
    return world_size * max_tok * topk + (epr + 2) * _UNIT


def _stage1_tables(world_size, max_tok, topk, epr, inter, device) -> _Stage1Tables:
    nvm = _receive_rows(world_size, max_tok, topk, epr)
    blocks = -(-nvm // 32)
    i32 = dict(dtype=torch.int32, device=device)
    prows = -(-nvm // 256) * 256
    pcols = -(-(inter // 32) // 8) * 8
    return _Stage1Tables(
        nvm=nvm,
        sorted_expert_ids=torch.zeros(blocks, **i32),
        tile_row_base=torch.zeros(blocks, **i32),
        tile_input_base=torch.zeros(blocks, **i32),
        num_valid=torch.zeros(2, **i32),
        srcmap=torch.zeros(nvm, **i32),
        wts=torch.zeros(nvm, dtype=torch.float32, device=device),
        expert_tile_end=torch.zeros(epr, **i32),
        max_expert_tiles=torch.zeros(1, **i32),
        out=torch.zeros((nvm, inter), dtype=torch.float8_e4m3fn, device=device),
        out_scale=torch.zeros(prows * pcols + inter, dtype=torch.uint8, device=device),
    )


def _stage2_layout(
    world_size, max_tok, topk, hidden, send_slack, b16=False
) -> tuple[ArenaLayout, int]:
    """The return window ``[ S | R | inv | flags | done | counter ... ]`` and the byte offset of
    ``comb_inp`` behind it (the rows past the end of ``S``). ``b16``: bf16 rows."""
    row_bytes = _row_bytes(hidden, b16)
    slot_cap = max_tok * topk
    recv_rows = _align(slot_cap)
    fit = _send_room(max_tok, topk, hidden, b16)
    send_rows = min(_align(int(slot_cap * send_slack)), fit)
    if send_rows < 128:
        raise ValueError(f"max_tok={max_tok} leaves no room for the send buffer")
    lay = ArenaLayout(world_size, send_rows, recv_rows, row_bytes, slot_cap)
    lay.check()
    return lay, -(-lay.total_bytes // 256) * 256


def _stage1_arena(world_size, max_tok, hidden, topk, epr, head_rows) -> Arena:
    """``head_rows``: ``None`` (``_HEAD_ROWS``), an int, a tuple or ``"32x64"``."""
    h = _HEAD_ROWS if head_rows is None else head_rows
    if isinstance(h, str):
        h = tuple(int(x) for x in h.split("x"))
    h = tuple(int(x) for x in h) if isinstance(h, (tuple, list)) else int(h)
    a = Arena(world_size, max_tok, hidden, _CHUNK_ROWS, topk, epr, 1, head_rows=h)
    early = 1  # whole chunks within _EARLY_ROWS, at least one
    while a.bound(early + 1) <= _EARLY_ROWS:
        early += 1
    return Arena(
        world_size, max_tok, hidden, _CHUNK_ROWS, topk, epr, early, head_rows=h
    )


def _sbm_fits(arena: Arena, sbm: int) -> bool:
    """Whether GEMM1's ready-first scheduler fits at ``sbm``: it keeps one word per M tile of the
    receive capacity in the comm workgroup's LDS pool (``gemm1.pool_bytes``; ``_G1_TN``'s narrower
    tiles have the smaller pool)."""
    tiles = -(-arena.max_routes // sbm)
    return 4 * sched_lds_words(tiles, _TILE_OPT["xcd_order"]) <= _gemm1.pool_bytes(
        sbm, min(_TILE_N, _G1_TN[0])
    )


def _sbm64_small(arena: Arena, hidden: int) -> bool:
    """Whether small calls (``_SBM128_FROM``) use 64-row tiles: while the capacity's 64-row table
    takes at most ``2 * hidden`` bytes, else 128-row tiles (large ``m_max``)."""
    tiles = -(-arena.max_routes // 64)
    return (
        _sbm_fits(arena, 64)
        and 4 * sched_lds_words(tiles, _TILE_OPT["xcd_order"]) <= 2 * hidden
    )


#: bf16 rows: a pass is halved until the return send buffer holds this many times its rows
_B16_SEND = 1.5


def _pass_tok(
    world_size: int,
    max_tok: int,
    hidden: int,
    topk: int,
    epr: int,
    inter: int = 0,
    b16: bool = False,
) -> int:
    """Tokens per rank one pass of the kernel serves: ``max_tok``, halved until GEMM1's tile table fits
    at 128-row tiles and the dispatch window and GEMM1's output (``inter``; 0: not checked, an upper
    bound) each stay under 2 GiB (32-bit buffer offsets), and with bf16 rows (``b16``) until the return
    send buffer has room beside R under 2 GiB for ``_B16_SEND`` times the pass's rows
    (``max_tok * topk``; bf16 rows are 1.94x the bytes of fp8 1x32 rows). A call of more tokens runs as
    several passes (MiniMax M3 on 8 ranks: 16384)."""
    while max_tok > 16:
        a = _stage1_arena(world_size, max_tok, hidden, topk, epr, 0)
        nvm = _receive_rows(world_size, max_tok, topk, epr)
        if (
            _sbm_fits(a, 128)
            and a.total_bytes < 1 << 31
            and nvm * inter < 1 << 31
            and (
                not b16
                or _send_room(max_tok, topk, hidden, True) >= _B16_SEND * max_tok * topk
            )
        ):
            break
        max_tok //= 2
    return max_tok


@functools.cache
def _build_probe(rank: int, world_size: int):
    """Self-test kernel: wave ``p`` puts 64 bytes from this rank's window to peer ``p``'s, at
    ``dst + 64 * rank``, and waits for the copy (no signal)."""
    import mori.cco.device.flydsl as cco

    @flyc.kernel(
        name=f"mega_moe_probe_p{world_size}_r{rank}", known_block_size=[512, 1, 1]
    )
    def probe(dev_comm: fx.Int64, win: fx.Int64, src: fx.Int64, dst: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        if (
            (wave < fx.Int32(world_size))
            & (wave != fx.Int32(rank))
            & (lane == fx.Int32(0))
        ):
            sdma = cco.DevComm(dev_comm).sdma()
            sdma.put(
                wave,
                win,
                dst + fx.Int64(64 * rank),
                win,
                src,
                fx.Int64(64),
                0,
                coop=cco.CoopScope.THREAD,
                local_signal=False,
                remote_signal=False,
            )
            sdma.quiet(wave)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        src: fx.Int64,
        dst: fx.Int64,
        stream: fx.Stream,
    ):
        probe(dev_comm, win, src, dst).launch(
            grid=(1, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch


class _Build(NamedTuple):
    fused: object
    g1_kwargs: dict


class MegaMoeOp:
    """An EP MoE layer in one launch: SDMA dispatch, GEMM1 (+SiLU), GEMM2 and SDMA combine.

    Weights are MX fp4 (1x32 e8m0 scales), activations are quantised to 1x32 MX fp8 inside
    the layer (a8w4); the output is bf16. The expert rows travel back as bf16 or, with
    ``comb_rows="fp8"``, as fp8 1x32. One instance serves any token count from 0 to ``m_max``
    per rank, and every MoE layer of a shape: the weights can be bound at construction or passed per
    call. It owns two cco windows, three with the small path, which cannot grow.

    Small path (gfx950; MiniMax M3 and DeepSeek V4 Pro / V4.1 Flash, EP8 and EP4; Kimi K3, EP8): a call
    whose EP-wide token bound (``max_tokens=``, else ``m_max``) fits the instance's small capacity (``_SMALL_TO``'s
    limit when ``m_max`` is above it) runs aiter's small-input kernel (``_vendor/small``) in one launch instead; its
    expert rows travel as bf16
    (``comb_rows="fp8"``, DeepSeek V4: fp8 from a rank that receives many rows).

    Collective: every rank constructs it with the same shape and calls it the same number of
    times, in the same order, with the same layer's ``expert_weights`` in a given call (a
    mismatch gives wrong output, silently). Every rank needs its own token count only (it may
    differ per rank, and may be 0). Without ``out=`` the result aliases the operator's buffer and
    the next call overwrites it.

    Experts: ids are physical expert slots. Rank ``r`` owns ``[r * experts / world, (r + 1) *
    experts / world)``, and its weights hold exactly those, in order. With EPLB or redundant
    experts, the caller maps logical ids to physical slots before the call, and ``experts`` is
    the physical count: at most 128 a rank, whose W1 (``experts / world * inter * hidden`` bytes) stays
    under 2 GiB.

    Concurrency: calls on one instance must not overlap, and neither may calls of two instances
    on different streams (each call is a persistent grid that waits for the peers' grids), so
    two-batch overlap of two layer calls is not possible. A kernel that waits on this one must
    not run at the same time either.

    Failure: the kernel waits for its peers without a time limit. If a rank raises before its
    launch (a refused input, an OOM) or dies, the other ranks wait in the kernel for good, and
    nothing recovers the communicator: treat an exception from a call as fatal for the
    communicator. There is no peer-wait timeout.

    SDMA queues: the op creates two device communicators that ask for two SDMA queues per peer, one on each
    engine of the peer's link. Large calls on some layouts (``_RET_DUAL_FROM``) return rows over both; with one
    queue, or both on one engine (a driver that needs ``MORI_SDMA_ALIGN_DEVICE_DOORBELL=1``), they use one. A
    communicator's queue count is fixed by the first device communicator that asks for queues.
    """

    # fmt: off
    def __init__(self, comm, *, experts: int, topk: int, hidden: int, inter: int, m_max: int,
                 expert_weights: MegaMoeWeights | None = None, swiglu_limit: float | None = None,
                 send_slack: float = 4.0, _head_rows: int | tuple | None = None, act: str = "silu",
                 swiglu_alpha: float = 1.702, situ_beta: float | None = None, situ_linear_beta: float | None = None,
                 small: int | None = None, shared_inter: int | None = None, comb_rows: str | None = None,
                 shared_hidden: int | None = None, _sh_plane: bool = False):
        # fmt: on
        """``m_max``: the most tokens a rank passes in one call, a power of two up to 32768 (the
        windows are sized for it; token indices are packed with ``log2(m_max)`` bits). Past what one pass of
        the kernel holds (MiniMax M3 on 8 ranks: 16384), a call runs as passes of at most that many tokens, by
        ``max_tokens`` (else ``m_max``). ``expert_weights``: this
        rank's experts (global ids ``rank * epr ...``) as :func:`mori.ops.mega_moe.preshuffle_weights`
        returns them, bound to the instance; ``None`` binds none and every call passes its layer's
        ``expert_weights=``. ``swiglu_limit``: ``None`` for plain SwiGLU, ``L > 0`` clamps the
        SwiGLU inputs (DeepSeek V4); it is compiled into the kernels, so one instance serves the
        layers of one limit. ``send_slack``: the return send buffer holds this many times
        ``m_max * topk`` rows; rows past it take a slower path (CU stores into the token rank's
        window). ``_head_rows`` (tuning, not API): rows of the first dispatch puts of each run (int or tuple).
        ``act``: GEMM1's gated activation, ``"silu"`` (``silu(gate) * up``) or ``"swigluoai"``
        (``gate * sigmoid(swiglu_alpha * gate) * (up + 1)``, MiniMax M3; needs a ``swiglu_limit``), with the
        gate clamped above and up to +-``swiglu_limit``, or ``"situv2"`` (``situ_beta * tanh(gate / situ_beta) *
        sigmoid(gate) * situ_linear_beta * tanh(up / situ_linear_beta)``; Kimi K3: 4 and 25, its config's
        ``activation_situ_beta`` / ``activation_situ_linear_beta``; needs both, takes no ``swiglu_limit``).
        ``small``: the small path's token capacity per rank. ``None`` (auto): 256 / 512 when ``m_max`` <=
        256 / 512 on a supported instance (gfx950 with 256 CUs, (world, experts per rank, hidden, inter,
        topk) in ``small.LAYOUTS``, uncached cco windows, the layout's ``act``: ``"swigluoai"`` for MiniMax M3,
        ``"silu"`` for DeepSeek V4), else off; ``0``: off
        (the op without it); ``256`` / ``512``: on, ``ValueError`` when unsupported. It adds a third window
        (:meth:`vmm_bytes_for` counts it).
        ``shared_inter``: ``None`` / ``0`` (default): routed experts only. ``inter``: the call also computes the
        layer's shared expert (weight 1.0, ``act`` / ``swiglu_alpha`` / ``swiglu_limit`` as the routed ones, MXFP8
        weights in ``expert_weights.shared``: :func:`mori.ops.mega_moe.preshuffle_shared_weights`) and returns
        ``bf16(f32(routed) + f32(shared))``, routed and shared each rounded to bf16 first (the framework's
        ``routed.add_(shared)``). The shared expert gives the bits of AITER's dense path for the layout (MiniMax M3:
        1x32 scales, swigluoai; DeepSeek V4.1 Flash: 32x32 blocks, V4 Pro: 128x128 blocks and group-128 quants, the
        clamped SiLU-mul). Needs ``swiglu_limit`` > 0; with the layout's activation the big path runs it too (its
        tiles after GEMM2, ``shared_big``), with another every call takes the small path; otherwise ``ValueError``.
        ``shared_hidden`` (Kimi K3: 7168, with ``shared_inter=6144``): the shared expert reads and writes the full hidden
        states, not the routed experts' latent ones. A call takes ``shared_x=`` and returns ``(routed, shared)``
        (BF16 weights, :mod:`.shared_bf16`).
        ``comb_rows``: the format of the expert rows on their way back to the token's rank, ``"bf16"`` (default;
        each row ``bf16(f32(row) * f32(weight))``, summed in f32 in top-k slot order and rounded once: aiter's
        ``combine_wire="bf16"``; the small path sends bf16 rows on every rank) or ``"fp8"`` (1x32 MX fp8 with e8m0
        scales on the big path; on the small path a rank with many routed rows sends them as fp8, as aiter's small
        route). bf16 rows are twice the bytes: a pass holds fewer tokens where the return window would pass 2 GiB.
        Every rank must pass ``small``, ``comb_rows`` and ``shared_inter`` alike; ranks that differ get a
        ``ValueError`` here."""
        self._closed = True  # a failed constructor leaves close() a no-op
        small = _small_arg(small)
        self.comb_rows = _comb_rows_arg(comb_rows)
        self._b16 = self.comb_rows == "bf16"
        self.prep = None
        self._small = None
        self.mem = self.win = self.dev_comm = None
        self._builds: dict[tuple, _Build] = {}
        self._load16 = 12  # sixteenths of max_tokens a lighter rank's build is chosen for
        # fixed per-call cost bits (_FX): 1 = the layout's acquire by one wave a block, 2 = its final release only by
        # the blocks that wrote, 4 = no_plan prepare for T <= 256, 8 = one layout-done atomic, 16 = two-level combine
        # done count, 32 = one combine acquire a workgroup, 64 = the scheduler starts at the layout's first
        # rendezvous, 128 = GEMM1 tiles published at once (T <= 256), 256 = single-block prepare (T <= 64; off), 512 =
        # no_plan publish in one remote-store round (off), 1024 = the prepare's peer addresses by arithmetic and its
        # publish's reads before its remote stores, 2048 = the prepare's reservation from its hist atomic, per-pass
        # LDS token lists and sorted 16-byte route staging (not with 256; off where the lists do not fit the GEMM1 LDS
        # pool), 4096 = the layout's flag poll and acquire by wave 0 (one barrier), no acquire at its count rendezvous
        self._fx = _FX
        self._nt, self._nt_t = _NT, _NT_TOKENS
        (self._g1_tn, self._g1_tn_t), (self._g1_sh, self._g1_sh_t) = _G1_TN, _G1_SH
        # the last K workgroups run no GEMM1 tile and start GEMM2 at once (lever 2 waits for each row tile), so the
        # combine's puts start while GEMM1 runs: 96 of 256 CUs from 2048 tokens at 4 ranks (_G1_EARLY_EP4) and, with
        # bf16 rows, from 4096 at 8 (_G1_EARLY_B16_EP8); off otherwise
        e_k, e_min = (
            _G1_EARLY_EP4
            if comm.nranks == 4
            else (_G1_EARLY_B16_EP8 if comm.nranks == 8 and self._b16 else (0, 0))
        )
        self._g1_early, self._g1_early_min = -e_k, e_min
        self._comb_ldf = 0  # set where the combine is built
        self._g2 = _g2_default(inter, hidden)

        world, rank = comm.nranks, comm.rank
        if not 2 <= world <= 8:
            raise ValueError(f"MegaMoeOp needs 2-8 ranks in one node, got {world}")
        if experts % world:
            raise ValueError(f"experts={experts} must divide evenly over {world} ranks")
        epr = experts // world
        if epr > 128:
            raise ValueError(f"at most 128 experts per rank, got {epr} ({experts} on {world} ranks)")
        # the B loaders' byte offsets are signed 32-bit
        if epr * inter * hidden >= 1 << 31:
            raise ValueError(f"{epr} experts per rank: their W1 ({epr * inter * hidden} B) is 2 GiB or more")
        # early GEMM2 spans of this layout (_G1_EARLY_SPANS); a listed layout keys its early builds on max_tokens
        lk = (self._b16, world, epr, hidden, inter, topk)
        self._g1_mt, self._g1_spans = lk in _G1_EARLY_SPANS, _G1_EARLY_SPANS.get(lk, ())
        self._rule = _RULE_DEFAULT.get((self._b16, world, epr, hidden, inter, topk), 0)
        self._g2_tail = _G2_TAIL.get((self._b16, world, epr, hidden, inter, topk), (1, 0))
        self._lay1_max = _LAY1_MAX
        self._ret_dual_from = _RET_DUAL_FROM.get((self._b16, world, epr, hidden, inter, topk), 1 << 30)
        # merged return rows: (J, from[, share, all[, pro]]) or None, read by every call
        mf = _RET_MERGE_FROM.get((self._b16, world, epr, hidden, inter, topk))
        self._mg = None if mf is None or not _cco.window_uncached() else (_RET_MERGE_J, *mf)
        if self._mg is not None and not (1 <= self._mg[0] <= MRG_J_MAX and self._mg[1] > max(self._lay1_max, _CHUNK_ROWS, _SOLO_MAX)):
            raise ValueError(f"_RET_MERGE_FROM: {mf} with J {_RET_MERGE_J}")
        self._claim = _G2_CLAIM_BY.get((world, epr, hidden, inter, topk), ())
        self._g2_lay1 = True  # whether a call with the rule's 128 x 512 items may build its layout in one workgroup
        self._g2_spans = ((0, 1 << 30),)  # the token ranges of the calls with self._g2's items
        # GEMM1 tiles published at once (128-row and 64-row builds), GEMM1 fold tiles: in calls of these tokens
        self._pub, self._pub64, self._fold = _PUB_CALL.get(lk, ()), _PUB64_TO.get(lk, 0), _FOLD_CALL.get(lk, ())
        self._xt_to = _XCD_TILE_TO.get(lk[1:], 0)
        self._tails = _TAIL_ROWS_CALL.get(lk, ())
        if self._rule & 1:
            if epr > 64:
                self._lay1_max = 0
            if inter < _G2_WIDE_MIN_INTER:
                spans = _RULE_G2_SPANS[(self._b16, epr > 64)]
                self._g2 = (128, 512, 0, 3, spans[0][0], spans[-1][1])
                self._g2_spans = spans
                self._g2_lay1 = False
        if not 1 <= topk <= 16:
            raise ValueError(f"topk must be in [1, 16], got {topk}")
        if hidden % 256 or inter % 256:
            raise ValueError(f"hidden={hidden} and inter={inter} must be multiples of 256")
        if m_max < 1 or m_max & (m_max - 1):
            raise ValueError(f"m_max must be a power of two, got {m_max}")
        if m_max > 1 << 15:
            raise ValueError(f"m_max must be at most {1 << 15}, got {m_max}")
        if swiglu_limit is not None and not swiglu_limit > 0:
            raise ValueError(f"swiglu_limit must be None (no clamp) or > 0, got {swiglu_limit}")
        self.comm, self.rank, self.world_size = comm, rank, world
        self.experts, self.epr, self.topk = experts, epr, topk
        self.hidden, self.inter = hidden, inter
        # GEMM1's tile_n of _G1_TN only where its n-tiles divide 2 * inter and fit the XCD lists (at most 32)
        if self._g1_tn and ((2 * inter) % self._g1_tn or (2 * inter) // self._g1_tn > 32):
            self._g1_tn = 0
        self.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
        if act not in ("silu", "swigluoai", "situv2"):
            raise ValueError(f"act must be 'silu', 'swigluoai' or 'situv2', got {act!r}")
        if act == "swigluoai" and self.swiglu_limit is None:
            raise ValueError("swigluoai requires a swiglu_limit")
        betas = (situ_beta, situ_linear_beta)
        if act == "situv2" and (self.swiglu_limit is not None or not all(b is not None and b > 0 for b in betas)):
            raise ValueError(
                f"situv2 needs situ_beta > 0 and situ_linear_beta > 0 and takes no swiglu_limit, got {betas} and "
                f"{swiglu_limit}"
            )
        if act != "situv2" and betas != (None, None):
            raise ValueError(f"situ_beta / situ_linear_beta are for act='situv2', got act={act!r}")
        self.act, self.swiglu_alpha = act, float(swiglu_alpha)
        self.situ_betas = tuple(float(b) for b in betas) if act == "situv2" else None
        self.shared_inter, self._sh2 = int(shared_inter or 0), None
        # Kimi K3: a second output on the full hidden states (shared_bf16), not a term of the routed sum
        self.shared_hidden = int(shared_hidden or 0)
        if self.shared_hidden:
            want = _SH2.get((world, epr, hidden, inter, topk))
            if want != (self.shared_hidden, self.shared_inter) or act != "situv2":
                raise ValueError(
                    f"shared_hidden={shared_hidden}, shared_inter={shared_inter}: a shared expert on the full hidden "
                    f"states is for {', '.join(f'{k} {v}' for k, v in _SH2.items())} (world, experts per rank, hidden, "
                    f"inter, topk) (shared_hidden, shared_inter), got {(world, epr, hidden, inter, topk)}"
                )
            self.shared_inter = 0
        if self.shared_inter and act == "situv2":
            raise ValueError(
                f"shared_inter={shared_inter}: Kimi K3's shared expert takes the full hidden states and is added after the "
                "routed sum's norm and up-projection: pass shared_hidden=7168 too, for a second output"
            )
        # the 2-node op's node layer: a call computes the shared expert of rows of the caller's choice (``_shared``)
        # into a buffer of the caller, and the routed sum alone goes to ``out``
        self._sh_plane = bool(_sh_plane and self.shared_inter)
        sh_fmt = _SH_NODE_FORMAT if self._sh_plane else _scfg.SH_FORMAT
        if self.shared_inter and (world, epr, hidden, inter, topk) not in sh_fmt:
            raise ValueError(
                f"shared_inter={shared_inter}: the fused shared expert supports (world, experts per rank, hidden, "
                f"inter, topk) {_SH_LAYOUT_NAMES} only, got {(world, epr, hidden, inter, topk)}"
            )
        if self.shared_inter and (self.shared_inter != inter or not (self.swiglu_limit or 0) > 0):
            raise ValueError(
                f"shared_inter={shared_inter}: the shared expert needs shared_inter == inter ({inter}) and a "
                f"swiglu_limit > 0, got {self.swiglu_limit}"
            )
        self._sh_block, self._sh_key, self._sh_group = 1, "1x32", 32
        # the shared expert on the big path too, with the layout's activation
        self._sh_big, self._sh_off, self._sh_warned = False, None, False
        self._sh_dense_from = _SH_DENSE_FROM.get((world, epr, hidden, inter, topk), 0)
        # inside the passes of a call without max_tokens: the passes' own bound says nothing about the ranks' tokens
        self._loose = False
        if self.shared_inter:
            # the weight-scale grid and x / activation quant group of the layout's dense shared expert
            self._sh_key, self._sh_group = sh_fmt[(world, epr, hidden, inter, topk)]
            self._sh_block = {v: k for k, v in _SH_GRID.items()}[self._sh_key]
            self._sh_big = self._sh_plane or _scfg.LAYOUT_ACT.get((world, epr, hidden, inter, topk)) == act
            if self._sh_big:
                # the shared tiles fill GEMM2's tail: its late claims only cost there
                self._g2_tail = (1, 0)
        # Token indices are packed with ``log2(max_tok)`` bits; the windows hold at least 16 rows, and one
        # pass's tokens (a call of more runs as several passes, _call_passes)
        self.m_max = m_max
        self.max_tok = _pass_tok(world, max(16, m_max), hidden, topk, epr, inter, self._b16)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_cu = torch.cuda.get_device_properties(self.device).multi_processor_count
        if self._g1_early < 0:  # the default: scaled to this device's CUs
            self._g1_early = -self._g1_early * self.num_cu // 256
        if self.num_cu > 256:
            raise ValueError(f"at most 256 CUs, got {self.num_cu}")
        if self.shared_hidden:
            self._sh2 = _bf16.SharedBf16(
                hidden=self.shared_hidden, inter=int(shared_inter), rows=self.max_tok, m_max=m_max, device=self.device
            )
            # the big path's phase in the op's kernel: its counters (zero between calls), per-workgroup call words
            self._sh2_fuse_to, self._sh2_front, self._sh2_middle, self._ph2 = _SH2_FUSE_TO, _SH2_FRONT, _SH2_MIDDLE, {}
            self.sh2_state = torch.zeros(_bf16.phase_words(self.max_tok, 128), dtype=torch.int32, device=self.device)
            self.sh2_ctx = torch.zeros(self.num_cu * _bf16.PH_CTX_W, dtype=torch.int64, device=self.device)
        self._weights = None if expert_weights is None else self._bind(expert_weights)
        arena = _stage1_arena(world, self.max_tok, hidden, topk, epr, _head_rows)
        if not _sbm_fits(arena, 128):
            raise ValueError(
                f"m_max={m_max} is too large for topk={topk}, hidden={hidden} on {world} ranks: "
                "GEMM1's tile table does not fit in LDS"
            )
        # 128-row tiles from this many tokens (64 below), from 0 when the capacity has too many 64-row tiles
        sbm_from = _SBM128_FROM.get((world, epr, hidden, inter, topk), (1025, 1025))[int(self._b16)]
        self._sbm_from = sbm_from if _sbm64_small(arena, hidden) else 0
        # the narrow tile only where its LDS pool holds the prepare (896 experts: not at 64 rows)
        if self._g1_tn and prepare_lds_bytes(experts)[1] > _gemm1.pool_bytes(self._sort_block_m(1), self._g1_tn):
            self._g1_tn = 0
        # the small path's capacity (0 = off) and its cache-scope level (1 = window stores written through)
        arch = torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0]
        self._small_cap = small_cap_rule(
            small, m_max=m_max, world=world, epr=epr, hidden=hidden, inter=inter, topk=topk,
            act=act, swiglu_limit=self.swiglu_limit or 0.0, arch=arch, num_cu=self.num_cu, uncached=_cco.window_uncached(),
        )
        coh = 0
        if self._small_cap:
            coh = _scfg.default_coh(self._small_cap, (world, epr, hidden, inter, topk))
        self._small_coh = coh
        # the largest max_tokens the small path serves; a decode-only instance (m_max within the capacity): every call
        self._small_top = self._small_cap
        if not self.shared_inter and m_max > self._small_cap:
            self._small_top = min(self._small_cap, _SMALL_TO.get(lk, self._small_cap))
        if self.shared_inter and not self._sh_big and not 0 < m_max <= self._small_cap:
            raise ValueError(
                f"shared_inter: the shared expert runs on the small path only; m_max={m_max} needs a small "
                f"capacity >= m_max (small={self._small_cap})"
            )

        try:
            # the return's device communicator, its signals apart from the dispatch's
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_signal_count = 0
            reqs.gda_counter_count = 0
            reqs.sdma_queue_count = 2
            self.dev_comm = comm.create_dev_comm(reqs)
            # ranks that differ in small / comb_rows / m_max / shared_inter raise here, before anything these size
            self._agree()
            # Stage1: dispatch window, counters and the receiver's tables.
            self.prep = Stage1SdmaPrepare(
                comm, experts=experts, topk=topk, hidden=hidden, max_tok=self.max_tok,
                chunk_rows=_CHUNK_ROWS, early_chunks=arena.early_chunks, head_rows=arena.head_rows,
                num_cu=self.num_cu,
            )
            a = self.prep.arena
            # a non-default dispatch geometry in the fused kernel's name (its JIT key does not see GEMM1's arena)
            self._disp_tag = "" if a.heads == _HEAD_ROWS else f"_dg{'x'.join(map(str, a.heads)) or 0}"
            self.window = from_gpu_ptr(self.prep.mem.ptr, (2 * a.n_rows, a.row_bytes), torch.uint8)
            self.tables = _stage1_tables(world, self.max_tok, topk, epr, inter, self.device)

            # Stage2: the return window (with comb_inp behind it) and its own device communicator,
            # so its SDMA signal counters are not the dispatch's.
            self.layout, self.off_comb = _stage2_layout(world, self.max_tok, topk, hidden, send_slack, self._b16)
            self.comb_bytes = self.layout.slot_cap * self.layout.row_bytes
            self.mem = comm.alloc_mem(self.off_comb + self.comb_bytes)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            from_gpu_ptr(self.mem.ptr, (self.mem.size,), torch.uint8).zero_()
            # a second queue helps only on the link's other engine
            if self.dev_comm.sdma_num_queue < 2 or not self.dev_comm.sdma_paired_engines:
                self._ret_dual_from = 1 << 30
            for dc in (self.prep.dev_comm, self.dev_comm):
                if dc.sdma_num_queue < 1:
                    raise RuntimeError(
                        "MegaMoeOp needs an SDMA queue per peer but the communicator has none: "
                        "build mori with BUILD_CCO_SDMA=ON and set MORI_ENABLE_SDMA=1"
                    )
                if dc.lsa_size != world:
                    raise RuntimeError(
                        f"MegaMoeOp needs every rank in one LSA domain (one node); "
                        f"lsa_size={dc.lsa_size}, world_size={world}"
                    )
            i32 = dict(dtype=torch.int32, device=self.device)
            lay = self.layout
            # -1: no row for this slot; the combine puts it back after reading.
            self.inv = from_gpu_ptr(self.mem.ptr + lay.off_inv, (lay.slot_cap,), torch.int32)
            self.inv.fill_(-1)
            # Each peer's comb_inp, by LSA rank (GEMM2 stores rows past the end of S there).
            p2p = peer_ptrs(self.dev_comm, self.mem.ptr + self.off_comb, world)
            self.p2p_comb = torch.tensor(p2p, dtype=torch.int64, device=self.device)
            max_tiles = self.tables.nvm // MIN_SBM + 2
            self.cdone = torch.zeros((max_tiles + 1) * CDONE_STRIDE, **i32)
            # [rows past the end of S, rows outside their closed-form run], read by stats()
            self.pf_counters = torch.zeros(4, **i32)
            self.comb_blocks = 2 * self.num_cu
            fin_group = 32 if (self._fx & 16) and self.comb_blocks % 32 == 0 else 0
            self.combine_fin = torch.zeros((1 + self.comb_blocks // 32) * 32 if fin_group else 1, **i32)
            # No fanout pairs: GEMM2's pair config and the stage1 parity that selects an entry.
            self.pair_cfg = torch.zeros(2 * world, **i32)
            self.parity = torch.zeros(1, **i32)
            self.out = torch.empty(max(self.max_tok, m_max) * hidden, dtype=torch.bfloat16, device=self.device)
            self.total_segments = world * epr + world
            opt = -(-self.max_tok // self.comb_blocks) * topk <= 2 * WAVE
            ldf = self._comb_ldf = int(opt)  # the combine's loads-first token loop
            # the loads-first combine sums a token once its rows landed (no acquire: uncached windows; bf16: _E_B16)
            e_b16 = (world, epr, hidden, inter, topk) in _E_B16
            e_comb = topk >= 4 and _cco.window_uncached() and (not self._b16 or e_b16)
            cq = "none" if self._b16 else "fp8_blockwise_1x32"  # the return rows: bf16 or fp8 1x32
            self._comb_lds = {}  # the early combines' LDS struct by launcher
            self._combine = self._comb_of(
                layout=lay, rank=rank, hidden=hidden, topk=topk, quant=cq,
                signal_mode="remote", p2p_fallback=True, opt=opt, fin_group=fin_group,
                acq_pair=bool(self._fx & 32), ld_first=ldf, shared_out=self._sh_big and not self._sh_plane,
                early=e_comb and bool(ldf),
            )
            # a second combine for the calls with fewer tokens than combine blocks (the only ones where some block
            # owns no token), with its own counters (it zeroes them; the plain one counts modulo)
            self._combine_act = self._comb_of(
                layout=lay, rank=rank, hidden=hidden, topk=topk, quant=cq,
                signal_mode="remote", p2p_fallback=True, opt=opt, fin_group=fin_group,
                acq_pair=bool(self._fx & 32), act_only=_COMB_ACT, shared_out=self._sh_big and not self._sh_plane,
            )
            self.combine_fin_act = torch.zeros_like(self.combine_fin)
            self._combine_ldf = None  # _LDF_CALL's combine (the plain one's counters)
            self._ldf_top = 0 if self._b16 or ldf else _LDF_CALL.get((world, epr, hidden, inter, topk), 0)
            if self._ldf_top:
                self._combine_ldf = self._comb_of(
                    layout=lay, rank=rank, hidden=hidden, topk=topk, quant=cq,
                    signal_mode="remote", p2p_fallback=True, opt=True, fin_group=fin_group,
                    acq_pair=bool(self._fx & 32), ld_first=1, shared_out=self._sh_big and not self._sh_plane, early=e_comb,
                )
            # GEMM2 in GEMM1's tail: per-row-tile ready counters, zeroed by every call.
            # GEMM2's row tiles are over the rows this rank RECEIVES (a token with several experts here is
            # several rows): sized like the stage1 tables, not by the source tokens
            self.l2_bmx = _lever2.l2_bmx(self.tables.nvm, epr, bm=self._g2[0] if self._g2 else 256)
            self.l2_state = torch.zeros(_lever2.l2_words(self.l2_bmx), **i32)
            self.hbar = torch.zeros(_fused.hbar_words(self.num_cu), **i32)
            self.stamps = torch.zeros(self.num_cu * _fused.STAMP_W, dtype=torch.int64, device=self.device)
            # the big path's shared phase by weight format (True: MXFP4), built on first use
            self._shp, self._shp_kw, self._shl = {}, None, {}
            if self._sh_big:
                # the big path's shared expert: x's and the activation's MXFP8 rows, counters, per-WG call scalars
                rows, u8 = _shb.sh_rows(self.max_tok), dict(dtype=torch.uint8, device=self.device)
                self.sh_xq = torch.empty(rows * hidden, **u8)
                self.sh_xs = torch.empty(rows * hidden // 32, **u8)
                self.sh_aq = torch.empty(rows * inter, **u8)
                self.sh_as = torch.empty(rows * inter // 32, **u8)
                self.sh_state = torch.zeros(_shb.sh_state_words(self.max_tok), **i32)
                self.sh_ctx = torch.zeros(self.num_cu * _shb.CTX_W, dtype=torch.int64, device=self.device)
                self._shp_kw = dict(
                    hidden=hidden, inter=inter, swiglu_limit=self.swiglu_limit, swiglu_alpha=self.swiglu_alpha,
                    max_tok=self.max_tok, state=self.sh_state.data_ptr(), ctx=self.sh_ctx.data_ptr(),
                    xq=self.sh_xq.data_ptr(), xs=self.sh_xs.data_ptr(), aq=self.sh_aq.data_ptr(),
                    a_s=self.sh_as.data_ptr(), act=act, qgroup=self._sh_group, plane=self._sh_plane,
                )
            # the small path: its own window; GEMM1's output reuses self.tables.out
            if self._small_cap:
                try:
                    self._small = SmallPath(self, self._small_cap, self._small_coh)
                except RuntimeError as e:
                    mib = small_window_bytes(self._small_cap, world=world, epr=epr, topk=topk, hidden=hidden) >> 20
                    raise RuntimeError(
                        f"the small path (a {mib} MiB window) failed: {e}. "
                        "Size the VMM with vmm_bytes_for(..., small=), or pass small=0"
                    ) from e
            # GEMM2's and the combine's scalars, by the combine's done counter
            self._tabs = {c: self._make_table(c) for c in (False, True)}
            torch.cuda.synchronize()
            comm.barrier()
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    def _agree(self) -> None:
        """Every rank's small capacity, return rows, ``m_max`` and shared-expert mode, exchanged in a window of one
        size on every rank; raises on every rank, naming the ones that differ."""
        pairs = (
            ("small=", self._small_cap),
            ("comb_rows=", int(self._b16)),
            ("m_max=", self.m_max),  # not only max_tok: a call without max_tokens takes its path and passes from it
            ("the pass size", self.max_tok),
            ("shared_inter=", int(bool(self.shared_inter))),
            ("shared_hidden=", self.shared_hidden),
        )
        mem = self.comm.alloc_mem(256)
        win = self.comm.register_window(mem.ptr, mem.size)
        try:
            got = exchange_words(self.comm, self.dev_comm, mem.ptr, [w for _, w in pairs])
        finally:
            win.close()
            mem.close()
        bad = [i for i, (name, _) in enumerate(pairs) if len({g[i] for g in got}) != 1]
        if bad:
            diff = "; ".join(f"{pairs[i][0]}: {[g[i] for g in got]}" for i in bad)
            raise ValueError(f"ranks disagree on {diff} (per rank): set them alike on every rank")

    # --- sizing -------------------------------------------------------------------------------

    @staticmethod
    def window_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, m_max: int,
                         send_slack: float = 4.0, _head_rows: int | tuple | None = None, small: int | None = None,
                         shared_inter: int | None = None, comb_rows: str | None = None, inter: int | None = None) -> int:
        """Bytes of the windows the constructor allocates. To size the communicator, use
        :meth:`vmm_bytes_for`, which adds the device communicators' resources. ``small`` as the constructor's; auto
        counts the small window for every ``m_max`` <= 512 of a ``small.LAYOUTS`` shape (at least what the
        constructor allocates). ``shared_inter`` as the constructor's: the small path keeps the shared expert's
        buffers outside the windows (0 bytes here). ``comb_rows`` and ``inter`` as the constructor's; without ``inter``
        an upper bound (it can halve a pass)."""
        if m_max < 1 or m_max & (m_max - 1):
            raise ValueError(f"m_max must be a power of two, got {m_max}")
        epr = experts // world_size
        b16 = _comb_rows_arg(comb_rows) == "bf16"
        max_tok = _pass_tok(world_size, max(16, m_max), hidden, topk, epr, inter or 0, b16)
        a = _stage1_arena(world_size, max_tok, hidden, topk, epr, _head_rows)
        lay, off_comb = _stage2_layout(world_size, max_tok, topk, hidden, send_slack, b16)
        cap = small_window_cap(_small_arg(small), m_max=m_max, world=world_size, epr=epr, hidden=hidden, topk=topk)
        sw = small_window_bytes(cap, world=world_size, epr=epr, topk=topk, hidden=hidden)
        return a.total_bytes + off_comb + lay.slot_cap * lay.row_bytes + sw

    @staticmethod
    def vmm_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, m_max: int,
                      send_slack: float = 4.0, _head_rows: int | tuple | None = None, small: int | None = None,
                      shared_inter: int | None = None, comb_rows: str | None = None, inter: int | None = None) -> int:
        """The ``per_rank_vmm`` for ``Communicator.init`` that one instance needs: its windows
        (:meth:`window_bytes_for`) plus its device communicators' resource windows (two) and the rounding
        of each allocation to the VMM granularity. Add the needs of every other operator alive on the
        same communicator."""
        return MegaMoeOp.window_bytes_for(
            world_size, experts=experts, topk=topk, hidden=hidden, m_max=m_max,
            send_slack=send_slack, _head_rows=_head_rows, small=small, shared_inter=shared_inter,
            comb_rows=comb_rows, inter=inter,
        ) + _VMM_EXTRA

    # --- builds -------------------------------------------------------------------------------

    def _g2_for(self, tokens: int) -> tuple:
        """This call's GEMM2 item (block_m, block_n, epi_lr, half_k) by its token count."""
        g = self._g2
        if not g or not g[4] <= tokens <= g[5] or not any(a <= tokens <= b for a, b in self._g2_spans):
            return _G2_DEFAULT
        return g[:4]

    def _small_for(self, tokens: int) -> tuple:
        """This call's g1small choices (w1_cm, w2_cm, tile_n, short_rows; 0 = off) by its token count."""
        nt = self._nt if self._nt_t[0] <= tokens <= self._nt_t[1] else (0, 0)
        if self._rule & 2 and tokens >= self._nt_t[0] and not any(nt):
            # rule bit 2: weights streamed while an expert averages at most 27/32 of a GEMM1 M tile (read once)
            rows = 32 * tokens * self.topk * self.world_size
            nt = self._nt if rows <= 27 * self._sort_block_m(tokens) * self.experts else nt
        tn = self._g1_tn if tokens <= self._g1_tn_t else 0
        sh = self._g1_sh if tokens <= self._g1_sh_t and self._sort_block_m(tokens) == 64 else 0
        return (*nt, tn, sh)

    def _g1_kwargs(self, sbm: int, small: tuple = (0, 0, 0, 0)) -> dict:
        kw = dict(
            model_dim=self.hidden, inter_dim=self.inter, expert_offset=self.rank * self.epr,
            sort_block_m=sbm, tile_n=_TILE_N, tile_k=256, num_waves=8, pipe_weights=True,
            mfma_amajor=True, swizzle_a=True, async_a_copy=True, use_tile_resource=True,
            waves_per_eu_hint=2, b_cache_modifier=0, swiglu_limit=self.swiglu_limit or 0.0,
            num_cu=self.num_cu, ready_first=True, device_arm=True,
            l2_state=self.l2_state.data_ptr(), l2_bmx=self.l2_bmx,
        )
        if self.act != "silu":
            kw.update(act=self.act, swiglu_alpha=self.swiglu_alpha)
        if self.situ_betas:
            kw.update(zip(("situ_beta", "situ_linear_beta"), self.situ_betas))
        kw.update(_TILE_OPT)
        kw.update(_TILE_OPT_SBM[sbm])
        if sbm == 128:
            # K-half-major k-steps, the next A k-step by LDS DMA, the scheduler round trips before the epilogue
            kw.update(khm=3, kpipe=2, epi_t0=1)
        if kw.get("epi_remat"):
            kw["epi_lean"] = 1
        if self._fx & 7755:  # the GEMM1 phase's bits (1, 2, 8, 64, 512, 1024, 2048, 4096; 4, 128, 256 per call)
            kw["fx_bits"] = self._fx & 7755
        if small[0]:
            kw["b_cache_modifier"] = small[0]
        if small[2]:
            kw["tile_n"] = small[2]
        if small[3]:
            kw["short_rows"] = small[3]
        return kw

    def _comb_act_for(self, tokens: int) -> bool:
        """Per call: the combine of the active blocks when some block owns no token."""
        return tokens < self.comb_blocks

    def _no_plan_for(self, tokens: int) -> bool:
        """Fixed-cost bit 4 (and 128, GEMM1 tiles published at once, by the same rule): the prepare without its counting sort (no B1, no ``need``) for a call whose runs
        are short (``tokens <= _CHUNK_ROWS``): the scheduler then waits for a source's whole run."""
        return bool(self._fx & 4) and tokens <= _CHUNK_ROWS

    def _gemm1_args(self, x, ids, wts, w: MegaMoeWeights, kw):
        t, prep = self.tables, self.prep
        fuse = prep.fused_layout_args(t)
        fuse["prepare"] = prep.fused_prepare_args(x, ids, wts)
        return _gemm1.run_gemm1_sdma(
            t.out, self.window.view(torch.float8_e4m3fn), w.w1, w.w1_scale, t.tile_row_base,
            t.tile_input_base, t.sorted_expert_ids, t.num_valid, t.out_scale, prep.rowmap, t.nvm,
            None, prep=prep, fuse=fuse, collect=True, **kw,
        )

    def _comb_of(self, **kw):
        """``build_combine``'s launcher, its LDS struct (early combine; else None) kept in ``_comb_lds``."""
        f = build_combine(**kw)
        self._comb_lds[id(f)] = COMB_LDS.pop(id(f), None)
        return f

    def _merge_for(self, mt: int | None) -> int:
        """Per call: J if the call merges its return rows (with a share in ``_mg``: each rank that has reason to, by its
        own rows), else 0. By ``max_tokens`` (else one pass's most), so every rank decides alike."""
        if self._mg is None:
            return 0
        mt = min(self.m_max, self.max_tok) if mt is None else mt
        return self._mg[0] if self._mg[1] <= mt <= MRG_TOK_MAX else 0

    def _key(self, tokens: int, mt: int | None = None) -> tuple:
        """The build a big-path call of ``tokens`` (``mt``: ``max_tokens`` as passed) uses: (rows per GEMM1 M tile,
        ``pad_skip``, ``no_plan``, ``eager``, ``solo``, ``lay1``, ``cact``, the g1small choices, the
        GEMM2 item, the early workgroups, the sixteenths of GEMM1 they run first, the return over both engines, the
        loads-first combine, GEMM1 tiles published at once with ``epi_t0``, GEMM1 fold tiles, an m-tile's work items on
        one XCD, the rows GEMM1's tail tiles run, GEMM2's ``tail``, GEMM2's
        ticket claim in ``publish``, merged return rows' J).
        A rank with less than 3/4 of the call's largest token count takes the build of that
        many: its experts get rows from every rank. A merging call takes the build of at least the threshold's tokens,
        without ``tail`` and the claim."""
        mg = self._merge_for(mt)
        load = tokens if mt is None else max(tokens, mt * self._load16 // 16)
        if mg:
            return self._key_of(max(load, self._mg[1]), mt)[:-2] + (False, False, mg)
        return self._key_of(load, mt) + (0,)

    def _key_of(self, tokens: int, mt: int | None) -> tuple:
        """``_key`` without merging."""
        solo = bool(self._fx & 256) and tokens <= _SOLO_MAX
        eager = bool(self._fx & 128) and tokens <= _CHUNK_ROWS
        te = max(tokens, mt or 0) if self._g1_mt else tokens
        early, efrac = self._early_for(tokens, te, self._sort_block_m(tokens) == 128 and not eager)
        return (
            self._sort_block_m(tokens), _pad_skip_for(tokens),
            self._no_plan_for(tokens) or solo, eager, solo,
            0 < self._lay1_max and tokens <= self._lay1_max  # per call
            and (self._g2_lay1 or self._g2_for(tokens) == _G2_DEFAULT),
            self._comb_act_for(tokens), self._small_for(tokens), self._g2_for(tokens),
            early, efrac, tokens >= self._ret_dual_from, self._ldf_for(tokens),
            not eager and self._pub_for(tokens),
            not eager and self._sort_block_m(tokens) == 128 and not self._small_for(tokens)[2]
            and any(a <= tokens <= b for a, b in self._fold),
            not eager and tokens <= self._xt_to,
            next((s[2:] for s in self._tails if s[0] <= tokens <= s[1] and self._sort_block_m(tokens) == 128), ()),
            tail := self._g2_for(tokens)[3] == 3 and self._g2_tail[0] <= tokens <= self._g2_tail[1],
            not tail and any(a <= tokens <= b for a, b in self._claim),
        )

    def _pub_for(self, tokens: int) -> bool:
        """Per call (not an eager one): GEMM1 tiles published at once, by ``_PUB_CALL``, 64-row ones by ``_PUB64_TO``."""
        if self._sort_block_m(tokens) == 64:
            return tokens <= self._pub64
        return any(a <= tokens <= b for a, b in self._pub)

    def _early_for(self, tokens: int, te: int, frac_ok: bool) -> tuple:
        """(early workgroups, sixteenths of GEMM1 they run first) of a call of ``tokens`` whose early key is ``te``.
        A span needs the 128-row GEMM1 build with ``epi_t0`` (``frac_ok``); without it the rule by ``tokens``.
        On 4 ranks a rank below ``te`` takes the rule by ``te`` instead (from ``_g1_early_min``): less GEMM1 work."""
        for a, b, k, f in self._g1_spans:
            if a <= te <= b:
                if self.world_size == 4 and tokens < te and te >= self._g1_early_min:
                    break
                if frac_ok:
                    return k * self.num_cu // 256, f
                te = tokens
                break
        return (self._g1_early if te >= self._g1_early_min else 0), 0

    def _ldf_for(self, tokens: int) -> bool:
        """Per call: ``_LDF_CALL``'s combine up to its tokens, where every block's inv slots fit its registers."""
        return (
            self._combine_ldf is not None
            and not self._comb_act_for(tokens)
            and tokens <= self._ldf_top
            and -(-tokens // self.comb_blocks) * self.topk <= 2 * WAVE
        )

    def _phase(self, fp4: bool):
        """The big path's shared phase for MXFP8 / MXFP4 (``fp4``) weights, or None without one."""
        if not self._sh_big:
            return None
        if fp4 not in self._shp:
            self._shp[fp4] = _shb.make_shared_phase(**self._shp_kw, fp4=fp4)
        return self._shp[fp4]

    def _ph2_tile(self, hint: int):
        """``shared_hidden``, big path: the phase's tile for a pass of ``hint`` tokens a rank, or None (launches of their
        own)."""
        if self._sh2 is None or hint > self._sh2_fuse_to:
            return None
        return next(t for top, t in _SH2_TILES if hint <= top), 1

    def _phase2(self, ph2):
        """The ``shared_hidden`` phase of the op's kernel, ``ph2`` = ((GEMM1 tile, GEMM2 tile), front workers an XCD),
        built on first use."""
        if ph2 not in self._ph2:
            self._ph2[ph2] = _bf16.make_phase(
                hidden=self.shared_hidden, inter=self._sh2.inter, max_tok=self.max_tok, state=self.sh2_state.data_ptr(),
                ctx=self.sh2_ctx.data_ptr(), q=self._sh2.q.data_ptr(), tile=_bf16.QuadTile(*ph2[0][0]),
                tile2=_bf16.QuadTile(*ph2[0][1]), front=ph2[1],
            )
        return self._ph2[ph2]

    def _build(self, key: tuple, x, ids, wts, w, ph2=None, sh: bool = True) -> _Build:
        """The build of ``key``; ``ph2``: with the shared_hidden phase; ``sh``: with the other shared phase, on an op that has one."""
        sbm, pad_skip, no_plan, eager, solo, lay1, cact, small, g2, early, efrac, dual, ldc, pub, fold, xt, tails, tail, claim, mg = key
        g2bm, g2bn, g2lr, g2hk = g2
        if g2 != _G2_DEFAULT and (g2bm == sbm or g2hk):
            # a row tile of one sort tile has no padding half to skip; with half_k the half item skips it
            pad_skip = False
        # the shared weights' format: its own phase
        sh = sh and self._sh_big
        fp4 = sh and _sh_fp4(w)
        key = (sbm, pad_skip, no_plan, eager, solo, lay1, cact, small, g2, early, efrac, dual, ldc, pub, fold, xt, tails, tail, claim, mg, fp4, sh, ph2)
        b = self._builds.get(key)
        if b is not None:
            return b
        kw = self._g1_kwargs(sbm, small)
        if early:
            kw["early_wgs"] = early
        if efrac:
            kw["early_frac"] = efrac
        if g2bm != 256:
            kw["l2_g2bm"] = g2bm
        if no_plan:
            kw["fx_bits"] = kw.get("fx_bits", 0) | 4  # in the kernel name: the no_plan path
        if eager:
            kw["fx_bits"] = kw.get("fx_bits", 0) | 128
            kw.pop("epi_t0", None)
        if solo:
            kw["fx_bits"] = kw.get("fx_bits", 0) | 256
        if pub:
            kw["fx_bits"] = kw.get("fx_bits", 0) | 128
        if fold:
            kw["fold_rows"] = 16
        if tails:
            kw.update(short_rows=tails[0], mid_rows=tails[1])
        if lay1:
            kw["lay1"] = True
        if xt:
            kw["xcd_tile"] = True
        if mg:
            # a deferred row leaves as bf16: with fp8 rows it takes two places of S
            share, t_all, _ = (*self._mg[2:], 0, 0, 0)[:3]
            kw["mrg"] = (mg, self.layout.send_rows, self.prep.pf_defb, self.prep.pf_link, 1 if self._b16 else 2,
                         share, t_all * self.topk, round(64 * (1 - (1 - 1 / self.world_size) ** self.topk)))
        if ph2 is not None and ph2[1]:
            kw["front_hook"] = 1  # the phase's front units (shared_bf16.make_phase)
        info1, _ = self._gemm1_args(x, ids, wts, w, kw)
        comb = self._combine_act if cact else (self._combine_ldf if ldc else self._combine)
        cb = self._comb_lds[id(comb)]  # the early combine's LDS: it alone reads the progress words
        g2k = _gemm2.compile_gemm2_8wave_sdma(
            K=self.inter, N=self.hidden, experts=self.epr, topk=self.topk, npes=self.world_size,
            max_tok=self.max_tok, recv_cap=self.world_size * self.max_tok, SBM=sbm, rank=self.rank,
            layout=self.layout, chunk_tiles=_RET_CHUNK, ret_pkt_rows=_RET_PKT[int(self._b16)],
            ret_prog_rows=_RET_PROG if cb else 0,
            ret_dual=dual, grid_ctas=self.num_cu,
            comb_bytes=self.comb_bytes, plan_free=True, total_segments=self.total_segments,
            pad_skip=pad_skip, a_skip=True, l2_state=self.l2_state.data_ptr(),
            l2_bmx=self.l2_bmx, w2_cm=small[1],
            **({} if g2 == _G2_DEFAULT else dict(block_m=g2bm, block_n=g2bn, epi_lr=g2lr, half_k=g2hk)),
            **(dict(tail=True) if tail else {}), **(dict(claim=True) if claim else {}),
            **(dict(b16_rows=True) if self._b16 else {}),
            **(dict(mrg=(mg, self.prep.pf_defb, self.prep.pf_link), mrg_pro=bool(self._mg[4:] and self._mg[4])) if mg else {}),
        )
        info2 = _gemm2.BUILT[id(g2k)]
        launch = _fused.compile_fused(
            info1, info2, _fused.kernel_of(comb), num_cu=self.num_cu,
            l2=dict(state=self.l2_state.data_ptr(), words=self.l2_state.numel()), rank=self.rank,
            fx_tag=(f"_fx{kw.get('fx_bits', 0) | (self._fx & 48)}" if (self._fx or no_plan) else "")
            + (f"_ca{_COMB_ACT}" if cact else "") + ("_ly2" if lay1 else "")
            + (f"_ws{small[0]}{small[1]}n{small[2]}" if any(small) else "") + (f"s{small[3]}" if small[3] else "")
            + (f"_khm{kw['khm']}" if kw.get("khm") else "") + ("_et0" if kw.get("epi_t0") else "") + ("_el" if kw.get("epi_lean") else "")
            + ("_dma" if kw.get("kpipe") == 2 else "") + ("_fd16" if fold else "") + ("_xt" if xt else "") + (f"_ts{tails[0]}m{tails[1]}" if tails else "")
            + (f"_ldf{self._comb_ldf}" if self._comb_ldf else "")
            + ("" if g2 == _G2_DEFAULT else f"_g2m{g2bm}e{g2lr}h{g2hk}{'p' if pad_skip else ''}{'t' if tail else ''}")
            + (f"_ew{early}" if early else "") + (f"f{efrac}" if efrac else "") + ("_rcp" if self.act == "silu" else "")
            + ("_situ" + "_".join(str(round(b * 1000)) for b in self.situ_betas) if self.situ_betas else "")
            + ("_cb16" if self._b16 else "")
            + ("_r2" if dual else "") + ("_cl" if ldc else "") + (f"_mg{mg}s{self.layout.send_rows}" if mg else "")
            + (f"q{share}a{t_all}" if mg and share else "")
            + ("_gc" if claim else "") + self._disp_tag + (f"_ce{_RET_PROG}" if cb else ""),
            shared=self._phase2(ph2) if ph2 is not None else self._phase(fp4) if sh else None, comb_lds=cb,
        )
        b = self._builds[key] = _Build(launch, kw)
        return b

    def _make_table(self, cact: bool) -> torch.Tensor:
        """GEMM2's and the combine's scalars, the int64 table the kernel reads after its stage1
        phase (``fused.G2_TAB`` order), one per combine done counter (``cact``). Built once: the
        kernel writes the two per-call entries (``c_out``, ``c_tokens``) from its arguments."""
        t, lay = self.tables, self.layout
        vals = dict(
            c_m=(t.nvm + 255) // 256 * 256, tile_end=t.expert_tile_end.data_ptr(),
            stids=t.srcmap.data_ptr(), sweights=t.wts.data_ptr(), trb=t.tile_row_base.data_ptr(),
            num_valid=t.num_valid.data_ptr(), out_row=self.prep.pf.data_ptr(),
            send_base=self.mem.ptr + lay.off_s, dev_comm=self.dev_comm.ptr, win=self.win.handle,
            cdone=self.cdone.data_ptr(), tile_base=self.pair_cfg.data_ptr(),
            cursor=self.parity.data_ptr(), idx_send=self.pf_counters.data_ptr(),
            c_win=self.win.handle, c_inv=self.inv.data_ptr(), c_out=0,
            c_comb_inp=self.mem.ptr + self.off_comb,
            c_fin=(self.combine_fin_act if cact else self.combine_fin).data_ptr(),
            c_dev_comm=self.dev_comm.ptr, c_nblocks=self.comb_blocks, c_tokens=0,
            stamp=self.stamps.data_ptr(),
        )
        return torch.tensor([int(vals[k]) for k in _fused.G2_TAB], dtype=torch.int64, device=self.device)

    # --- the call -----------------------------------------------------------------------------

    def __call__(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, *,
                 expert_weights: MegaMoeWeights | None = None, out: torch.Tensor | None = None,
                 stream: torch.cuda.Stream | None = None, max_tokens: int | None = None,
                 shared_dense=None, shared_x: torch.Tensor | None = None, shared_out: torch.Tensor | None = None,
                 _shared=None) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """One layer call. Collective: every rank calls, in the same order, with the same layer.

        ``x`` bf16 ``[T, hidden]``, ``topk_weights`` fp32 ``[T, topk]`` and ``topk_ids`` int32
        ``[T, topk]`` (global expert ids; ``-1`` = no expert: the slot adds nothing, a token of only
        ``-1`` gets zeros; ids >= ``experts`` are undefined), ``0 <= T <= m_max``, all contiguous and on the
        instance's device, which must be the current device. ``T`` may differ per rank (0 included). Returns bf16
        ``[T, hidden]``: the top-k weighted sum of the experts' outputs (a ``routed_scaling_factor`` must be folded
        into ``topk_weights``), plus the shared expert (shared-expert mode, or ``shared_dense``).

        ``expert_weights``: this call's layer (:func:`preshuffle_weights`), instead of the bound
        one; every rank passes the same layer. ``out``: a caller-owned contiguous bf16
        ``[T, hidden]`` to write; without it the result is a view of the instance's buffer,
        overwritten by the next call. ``stream``: where to issue (default: the device's current
        stream). The first call in a range of T compiles a kernel variant: call :meth:`warmup`
        first, at load time and before capturing a CUDA graph. Then any T and ``out`` can be
        captured.

        ``max_tokens``: the largest T any rank passes in this call, the same on every rank
        (``T <= max_tokens <= m_max``; a rank passing another value hangs the call). ``None`` stands for
        ``m_max``. It picks the path: the small path iff the instance has one and ``max_tokens`` <= its
        capacity (or ``_SMALL_TO``'s limit); above one pass (``max_tok``), the number of passes.

        ``shared_x`` (an op with ``shared_hidden``): the shared expert's input, bf16 ``[T, shared_hidden]``; the call
        returns ``(routed, shared)``, ``shared`` bf16 ``[T, shared_hidden]`` in ``shared_out`` if given, else a view of
        the op's buffer, overwritten by the next call.

        ``shared_dense``: the layer's dense shared expert as the framework runs it, a callable ``x`` -> bf16
        ``[T, hidden]``, called on ``stream`` (not at ``T = 0``); the op adds its rows to the output (as
        ``routed.add_(shared)``). Pass it on every rank or on none.

        - Routed op: the output is the routed sum plus ``shared_dense(x)`` on every path (small, big, several
          passes: called once on all of ``x``), bit for bit what the caller gets adding it after the call.
        - Shared-expert op (``shared_inter``), small path: a rank whose ``T`` rows take dense kernels the fused
          tiles do not reproduce, or whose ``T`` is in config SH_DENSE_TOKENS, runs the
          routed-only kernel and adds ``shared_dense(x)`` (bit for bit the dense path); without it that rank fuses
          (at K split 1 where the rows are not reproduced, with a warning).
        - Shared-expert op, big path: a rank whose ``T`` rows take a split-K dense GEMM1, or whose ``T`` is at least
          its layout's ``_SH_DENSE_FROM`` (8 ranks, where the dense GEMMs are faster), writes ``shared_dense(x)``
          to the output first and launches without its shared rows (the combine adds the routed sum to them);
          without it that rank fuses (split-K rows at K split 1, with a warning)."""
        if self.prep is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError(
                f"the current device is cuda:{torch.cuda.current_device()}, this MegaMoeOp is on {self.device}"
            )
        w = self._weights if expert_weights is None else self._bind(expert_weights)
        if w is None:
            raise ValueError("no weights: pass expert_weights= here or bind them at construction")
        tokens = self._check_inputs(x, topk_ids, topk_weights)
        if max_tokens is not None:
            max_tokens = int(max_tokens)
            if not tokens <= max_tokens <= self.m_max:
                raise ValueError(f"max_tokens={max_tokens} must be in [T={tokens}, m_max={self.m_max}]")
        if out is None:
            out_view = self.out[: tokens * self.hidden].view(tokens, self.hidden)
        else:
            if out.dtype != torch.bfloat16 or tuple(out.shape) != (tokens, self.hidden) or not out.is_contiguous():
                raise ValueError(f"out must be a contiguous bf16 [{tokens}, {self.hidden}]")
            if out.device != self.device:
                raise ValueError(f"out must be on {self.device}, got {out.device}")
            out_view = out
        hint = self.m_max if max_tokens is None else max_tokens
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        s2 = self._shared2_args(shared_x, shared_out, tokens)
        # a routed op adds shared_dense on every path; a shared-expert op only where it runs routed-only
        add = None if self.shared_inter else shared_dense
        # a pass of a call: the call decided (True: its rows hold shared_dense already)
        sh_off = bool(self._sh_off)
        big = not (self._small is not None and small_selected(self._small_top, self.m_max, max_tokens))
        if self._sh_big and not self._sh_plane and tokens and self._sh_off is None and big:
            sh_off = self._sh_dense_first(out_view, x, tokens, shared_dense, st, w)
        if hint > self.max_tok:
            self._sh_off, self._loose = sh_off, max_tokens is None
            try:
                self._call_passes(x, topk_weights, topk_ids, w, out_view, st, hint, s2)
            finally:
                self._sh_off, self._loose = None, False
            return self._result(self._add_dense(out_view, x, add, st), s2)
        # shared_hidden: the small path's launch computes the rows where it hides them, the big path's kernel up to
        # _sh2_fuse_to; else launches of their own first
        ph2 = self._ph2_tile(hint) if s2 is not None and big else None
        side = None
        if s2 is not None and not big and self._small.has_side(tokens):
            side = s2[0], w.shared.w1, self._sh2.q, w.shared.w2, s2[1]
        if s2 is not None and ph2 is None and side is None:
            with torch.cuda.stream(st):
                self._sh2.rows(*s2, w.shared, tokens).run(32)
        if not big:
            # shared-expert op: a rank whose rows run routed-only (dense_rows) adds shared_dense
            ro = shared_dense is not None and self._small.dense_rows(tokens, _sh_fp4(w))
            self._small(x, topk_weights, topk_ids, tokens, w, out_view.data_ptr(), st, routed_only=ro, side=side)
            return self._result(self._add_dense(out_view, x, shared_dense if ro else add, st), s2)
        if self.shared_inter and not self._sh_big:
            raise ValueError("shared_inter: the shared expert runs on the small path only (max_tokens > m_max?)")
        key = self._key(tokens, None if self._loose else max_tokens)
        self.prep.no_plan = key[2]  # read by the GEMM1 build / arguments below
        # _sh_plane: ``_shared`` = (x, out) of the rows whose shared expert this call computes, or None
        # (0 rows too: every rank of a call then runs the same build)
        own = _shared if self._sh_plane else None
        b = self._build(key, x, topk_ids, topk_weights, w, ph2, own is not None or not self._sh_plane)
        _, args1 = self._gemm1_args(x, topk_ids, topk_weights, w, b.g1_kwargs)
        out_ptr = self.out.data_ptr() if out is None else out.data_ptr()
        args2 = [
            self.tables.out.view(torch.uint8).view(-1), w.w2.view(-1), self.tables.out_scale,
            w.w2_scale.view(-1), fx.Int64(self.p2p_comb.data_ptr()), fx.Int64(self._tabs[key[6]].data_ptr()),
        ]
        # the shared expert's weights (0: a routed-only op, or this rank's rows hold shared_dense)
        sw = w.shared if self._sh_big and not sh_off and (own is not None or not self._sh_plane) else None
        shw = [fx.Int64(t.data_ptr() if sw is not None else 0) for t in (sw[:4] if sw is not None else range(4))]
        # the plane phase's rows (shared_hidden, or the 2-node op's): x | rows << 48, out; BF16 weights (no scales)
        plane = self._plane_args(*own) if own is not None else (0, 0)
        if ph2 is not None:
            shw = [fx.Int64(w.shared.w1.data_ptr()), fx.Int64(0), fx.Int64(w.shared.w2.data_ptr()), fx.Int64(0)]
            fb = next(b for top, b in self._sh2_front if hint <= top)
            mid = next(b for top, b in self._sh2_middle if hint <= top)
            plane = (s2[0].data_ptr() | tokens << 48, s2[1].data_ptr() | fb << 48 | mid << 56)
        _run_compiled(
            b.fused, *args1, *args2, fx.Int64(self.hbar.data_ptr()), fx.Int64(out_ptr | tokens << 48), *shw,
            *(fx.Int64(v) for v in plane), fx.Stream(st.cuda_stream),
        )
        return self._result(self._add_dense(out_view, x, add, st), s2)

    @staticmethod
    def _result(out, s2):
        """The call's result: the routed rows, and the shared ones of an op with ``shared_hidden``."""
        return out if s2 is None else (out, s2[1])

    def _shared2_args(self, sx, so, tokens: int):
        """``shared_hidden``: the call's shared rows ``(x, out)``, or None."""
        if self._sh2 is None:
            if sx is not None or so is not None:
                raise ValueError("shared_x / shared_out: the op was built without shared_hidden=")
            return None
        if sx is None:
            raise ValueError("an op built with shared_hidden= needs shared_x=")
        so = self._sh2.output(tokens) if so is None else so
        for name, t in (("shared_x", sx), ("shared_out", so)):
            ok = t.dtype == torch.bfloat16 and t.is_contiguous() and t.device == self.device
            if not ok or tuple(t.shape) != (tokens, self.shared_hidden):
                raise ValueError(f"{name} must be a contiguous bf16 [{tokens}, {self.shared_hidden}] on {self.device}, got "
                                 f"{t.dtype} {tuple(t.shape)} on {t.device}")
        return sx, so

    def _plane_args(self, x, out) -> tuple:
        """(x | rows << 48, out) of rows ``x`` bf16 [n, hidden] -> ``out`` bf16 [n, hidden]."""
        n = int(x.shape[0])
        if n > self.max_tok or out.shape != x.shape or out.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
            raise ValueError(f"_shared: up to {self.max_tok} bf16 rows, got {tuple(x.shape)} -> {tuple(out.shape)}")
        return x.data_ptr() | n << 48, out.data_ptr()

    def run_shared(self, x, out, w, stream=None) -> None:
        """``_sh_plane``: the shared expert of rows ``x`` -> ``out`` in a launch of its own (no rank waits for another)."""
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        fp4 = _sh_fp4(w)
        if fp4 not in self._shl:
            self._shl[fp4] = _shb.build_shared_launch(self._phase(fp4), self.num_cu)
        for a in range(0, int(x.shape[0]), self.max_tok):
            args = self._plane_args(x[a : a + self.max_tok], out[a : a + self.max_tok])
            _run_compiled(self._shl[fp4], *(fx.Int64(v) for v in args),
                          *(fx.Int64(t.data_ptr()) for t in w.shared[:4]), fx.Stream(st.cuda_stream))
            with torch.cuda.stream(st):
                self.sh_state.zero_()  # every user of the phase starts from zeros

    def _sh_dense_first(self, out_view, x, tokens, shared_dense, st, w) -> bool:
        """Big path, shared expert: whether ``shared_dense(x)`` goes to ``out_view`` before the launch (the dense
        kernels for ``tokens`` rows are split-K or another order: their bits are not the tiles'; or ``tokens`` is
        from ``_sh_dense_from``: they are faster); without it, warns once (split-K rows) and fuses."""
        from ._vendor.small.shared_expert import shared_split

        # MXFP4: K ascending at every T (not the persistent dense kernel's order)
        ks = 1 if _sh_fp4(w) else shared_split(tokens, self.hidden, self.shared_inter, self._sh_key)
        if ks in (None, 1) and not (shared_dense is not None and 0 < self._sh_dense_from <= tokens):
            return False
        if shared_dense is None:
            if not self._sh_warned:
                self._sh_warned = True
                warnings.warn(
                    f"MegaMoeOp: the dense shared expert's kernels for {tokens} rows are not the big path's order "
                    f"(GEMM1 K split {ks}); it fuses them at split 1 (pass shared_dense= for their bits)"
                )
            return False
        with torch.cuda.stream(st):
            out_view.copy_(shared_dense(x))
        return True

    def _add_dense(self, out_view, x, shared_dense, st) -> torch.Tensor:
        """``out_view.add_(shared_dense(x))`` on stream ``st`` when given (not at ``T = 0``)."""
        if shared_dense is not None and x.shape[0]:
            with torch.cuda.stream(st):
                out_view.add_(shared_dense(x))
        return out_view

    def _call_passes(self, x, wts, ids, w, out, stream, hint: int, s2=None) -> torch.Tensor:
        """A call of more tokens than one pass holds (``max_tok``): ``n = ceil(hint / max_tok)`` passes of
        ``ceil(hint / n)`` rows, ``hint`` = ``max_tokens`` (else ``m_max``), so every rank runs the same ``n``."""
        n = -(-hint // self.max_tok)
        step, tokens = -(-hint // n), int(x.shape[0])
        for i in range(n):
            a, b = min(tokens, i * step), min(tokens, (i + 1) * step)
            self(
                x[a:b], wts[a:b], ids[a:b], expert_weights=w, out=out[a:b], stream=stream,
                max_tokens=max(0, min(step, hint - i * step)),
                **({} if s2 is None else dict(shared_x=s2[0][a:b], shared_out=s2[1][a:b])),
            )
        return out

    def _sort_block_m(self, tokens: int) -> int:
        """Rows per GEMM1 M tile (and GEMM2's sort tile) for a call of ``tokens`` per rank: 64 below the layout's
        ``_SBM128_FROM``, 128 from it, and 128 when 64-row tiles of this instance's capacity do not fit GEMM1's LDS
        table (a large ``m_max``)."""
        return 128 if tokens >= self._sbm_from else 64

    def warmup(self, *, expert_weights: MegaMoeWeights | None = None) -> None:
        """Compile every kernel variant a call of this instance can use (by token count, and the
        small path's buckets), so that no call compiles while serving or inside a CUDA graph capture. Collective:
        it makes one call per variant, with every id ``-1`` (nothing routed), so every rank calls it
        at the same point. Uses ``expert_weights`` or the bound weights."""
        if self.prep is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        w = self._weights if expert_weights is None else self._bind(expert_weights)
        if w is None:
            raise ValueError("no weights: pass expert_weights= here or bind them at construction")
        calls: list[tuple[int, int | None]] = []  # (tokens, max_tokens)
        dense_calls: list[tuple[int, int]] = []
        if self._small is not None:
            hint = min(self._small_top, self.m_max)
            calls += [(t, hint) for t in self._small.warm_tokens(hint, fp4=_sh_fp4(w))]
            dense_calls += [(t, hint) for t in self._small.warm_tokens(hint, routed_only=True, fp4=_sh_fp4(w))]
        if self._small is None or self.m_max > self._small_top:
            calls += self._big_warm_calls(1 if self._small is None else self._small_top + 1)
        for tokens, hint in calls:
            x = torch.zeros((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            ids = torch.full((tokens, self.topk), -1, dtype=torch.int32, device=self.device)
            wts = torch.zeros((tokens, self.topk), dtype=torch.float32, device=self.device)
            self(x, wts, ids, expert_weights=w, max_tokens=hint, **self._zero2(tokens))
        for tokens, h in dense_calls:  # the variants of calls with shared_dense
            x = torch.zeros((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            ids = torch.full((tokens, self.topk), -1, dtype=torch.int32, device=self.device)
            wts = torch.zeros((tokens, self.topk), dtype=torch.float32, device=self.device)
            self(x, wts, ids, expert_weights=w, max_tokens=h, shared_dense=torch.zeros_like)
        if self._sh2 is not None:
            self._sh2.warmup(self.max_tok, w.shared)
        torch.cuda.synchronize(self.device)

    def _zero2(self, tokens: int) -> dict:
        """``shared_x=`` of a warm-up call."""
        if self._sh2 is None:
            return {}
        return dict(shared_x=torch.zeros((tokens, self.shared_hidden), dtype=torch.bfloat16, device=self.device))

    def _big_warm_calls(self, lo: int) -> list[tuple[int, int | None]]:
        """One ``(tokens, max_tokens)`` call for each big-path build a call whose ``max_tokens`` is at least ``lo``
        can reach."""
        first: dict[tuple, tuple[int, int | None]] = {}
        top = min(self.m_max, self.max_tok)

        def key(tokens, mt=None):
            # shared_hidden: the phase of the op's kernel keys the build too (by the pass's max_tokens)
            k = self._key(tokens) if mt is None else self._key(tokens, mt)
            return k if self._sh2 is None else (k, self._ph2_tile(self.m_max if mt is None else mt))

        # merged return rows key on max_tokens too: calls below the threshold do not merge
        mg = self._mg[1] if self._mg is not None else None
        if self._g1_mt:  # early workgroups key on max_tokens: one call per piece between breakpoints
            bps = {a for a, *_ in self._g1_spans} | {b + 1 for _, b, *_ in self._g1_spans} | {self._g1_early_min}
            bps |= {mg, MRG_TOK_MAX + 1} if mg else set()
            if self._sh2 is not None:  # the phase's tile and fuse limits
                bps |= {t + 1 for t, _ in _SH2_TILES if t < top} | {self._sh2_fuse_to + 1}
            for tokens in range(1, top + 1):
                s = max(tokens, lo)
                for mt in sorted({e for e in bps | {tokens + 1} if s < e <= top} | ({s} if s <= top else set())):
                    first.setdefault(key(tokens, mt), (tokens, mt))
                first.setdefault(key(tokens), (tokens, None))
            return list(first.values())
        for tokens in range(1, top + 1):
            first.setdefault(key(tokens), (tokens, None))
            mts = (max(tokens, lo), max(tokens, lo, mg)) if mg else ((max(tokens, lo),) if self._sh2 is not None else ())
            for mt in mts:  # not merging, merging; shared_hidden: the phase by max_tokens
                if mt <= top:
                    first.setdefault(key(tokens, mt), (tokens, mt))
        return list(first.values())

    def stats(self, reset: bool = True) -> dict[str, int]:
        """Counters over the calls since the last reset (every layer this instance served). Waits
        for the device.

        ``p2p_rows``: expert rows that went past the end of the return send buffer and took the
        CU-store path. Nothing is dropped; a large count means ``send_slack`` is small for the
        routing. ``misplaced_rows``: rows outside the run their closed form placed them in. It is
        0 unless the layout has a bug (the tests check it)."""
        torch.cuda.synchronize(self.device)
        rows, bad = (int(v) for v in self.pf_counters[:2].tolist())
        if reset:
            self.pf_counters.zero_()
        return {"p2p_rows": rows, "misplaced_rows": bad}

    # --- checks and lifetime --------------------------------------------------------------------

    def _bind(self, weights) -> MegaMoeWeights:
        """``weights`` checked and viewed as the kernel's bytes."""
        if not isinstance(weights, MegaMoeWeights):
            raise TypeError(
                "expert_weights must be a MegaMoeWeights (preshuffle_weights, or MegaMoeWeights.from_aiter), "
                f"got {type(weights).__name__}"
            )
        e, h, i = self.epr, self.hidden, self.inter
        want = {
            "w1": e * 2 * i * h // 2,
            "w2": e * h * i // 2,
            "w1_scale": e * 2 * i * h // 32,
            "w2_scale": e * h * i // 32,
        }
        for name, numel in want.items():
            t = getattr(weights, name)
            nbytes = t.numel() * t.element_size()
            if nbytes != numel:
                raise ValueError(f"{name} must hold {numel} bytes, got {nbytes}")
            if t.device != self.device:
                raise ValueError(f"{name} must be on {self.device}, got {t.device}")
        shared = None
        if self.shared_inter:
            if weights.shared is None:
                raise ValueError(
                    "this MegaMoeOp computes the shared expert (shared_inter): expert_weights needs shared= "
                    "(preshuffle_weights(..., shared=preshuffle_shared_weights(...)))"
                )
            sw = weights.shared
            fmt = getattr(sw, "fmt", "mxfp8")
            if fmt not in ("mxfp8", "mxfp4") or (fmt == "mxfp4" and self._sh_key != "1x32"):
                raise ValueError(f"shared: weights {fmt!r}; this layout's shared expert takes mxfp8"
                                 + (" or mxfp4" if self._sh_key == "1x32" else ""))
            # values a byte
            vb = 2 if fmt == "mxfp4" else 1
            n, h = 2 * self.shared_inter, self.hidden
            for name, t, shape in (("w1", sw.w1, (n, h // vb)), ("w1_scale", sw.w1_scale, (n, h // 32)),
                                   ("w2", sw.w2, (h, n // 2 // vb)), ("w2_scale", sw.w2_scale, (h, n // 64))):
                if tuple(t.shape) != shape or t.element_size() != 1 or t.device != self.device:
                    raise ValueError(f"shared.{name} must be a one-byte {shape} on {self.device}, got "
                                     f"{tuple(t.shape)} {t.dtype} on {t.device}")
            want = self._sh_block
            if sw.scale_block != want:
                raise ValueError(f"shared: this layout's dense shared expert takes {_SH_GRID[want]} weight scales, "
                                 f"got {_SH_GRID.get(sw.scale_block, sw.scale_block)} (pass the checkpoint's scales "
                                 "to preshuffle_shared_weights / from_preshuffled)")
            shared = type(sw)(*(t.contiguous().view(torch.uint8) for t in sw[:4]), sw.scale_block, fmt)
        if self._sh2 is not None:
            shared = weights.shared
            _bf16.check(shared, self._sh2.hidden, self._sh2.inter, self.device)
        return MegaMoeWeights(*(t.contiguous().view(torch.uint8) for t in weights[:4]), shared)

    def _check_inputs(self, x, ids, wts) -> int:
        tokens = int(x.shape[0])
        if not 0 <= tokens <= self.m_max:
            raise ValueError(f"tokens={tokens} must be in [0, {self.m_max}]")
        for name, t in (("x", x), ("topk_ids", ids), ("topk_weights", wts)):
            if t.device != self.device:
                raise ValueError(f"{name} must be on {self.device}, got {t.device}")
        if x.dtype != torch.bfloat16 or tuple(x.shape) != (tokens, self.hidden) or not x.is_contiguous():
            raise ValueError(f"x must be a contiguous bf16 [{tokens}, {self.hidden}], got {x.dtype} {tuple(x.shape)}")
        if ids.dtype != torch.int32 or tuple(ids.shape) != (tokens, self.topk) or not ids.is_contiguous():
            raise ValueError(f"topk_ids must be a contiguous int32 [{tokens}, {self.topk}]")
        if wts.dtype != torch.float32 or tuple(wts.shape) != (tokens, self.topk) or not wts.is_contiguous():
            raise ValueError(f"topk_weights must be a contiguous float32 [{tokens}, {self.topk}]")
        return tokens

    def self_test(self) -> None:
        """Verify that the copy engines move bytes between every pair of ranks; raise if they do
        not. Collective. A mori built with ``BUILD_CCO_SDMA=OFF``, or run without
        ``MORI_ENABLE_SDMA=1``, has no queues and the constructor refuses it; this also catches a
        queue that exists but moves nothing."""
        if self.prep is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        a, ws = self.prep.arena, self.world_size
        src = from_gpu_ptr(self.prep.mem.ptr, (64,), torch.uint8)
        dst = from_gpu_ptr(self.prep.mem.ptr + a.off_r, (ws, 64), torch.uint8)
        src.fill_(self.rank + 1)
        dst.zero_()
        torch.cuda.synchronize()
        self.comm.barrier()
        _run_compiled(
            _build_probe(self.rank, ws), fx.Int64(self.prep.dev_comm.ptr), fx.Int64(self.prep.win.handle),
            fx.Int64(0), fx.Int64(a.off_r), fx.Stream(torch.cuda.current_stream().cuda_stream),
        )
        torch.cuda.synchronize()
        self.comm.barrier()
        for p in range(ws):
            if p != self.rank and not bool((dst[p] == p + 1).all()):
                raise RuntimeError(
                    f"mega_moe self-test failed: the bytes from rank {p} did not arrive. Check that "
                    "mori was built with BUILD_CCO_SDMA=ON and that MORI_ENABLE_SDMA=1 is set."
                )
        src.zero_()
        dst.zero_()
        torch.cuda.synchronize()
        self.comm.barrier()

    def close(self) -> None:
        """Release the windows and their memory. Idempotent; synchronise first if a call may still
        be in flight. The device communicators are left to the communicator."""
        if self._closed:
            return
        self._closed = True
        self._builds.clear()
        if self._small is not None:
            self._small.close()
            self._small = None
        if self.prep is not None:
            self.prep.close()
            self.prep = None
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = None

    def __enter__(self) -> MegaMoeOp:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["MegaMoeOp"]
