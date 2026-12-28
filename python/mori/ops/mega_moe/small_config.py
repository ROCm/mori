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
"""Settings of the small-path kernel (``_vendor/small/kernel.py``) by layout and token bucket.

A rank runs the kernel of the token bucket nearest to its token count; the launch protocol is the same in every
bucket. :data:`ROUTED` holds the kernels of the routed experts alone, :data:`SHARED` those that compute the shared
expert too: a row a bucket that every layout starts from, and the layouts' differences.
"""

from bisect import bisect_left

from .tuning import (
    ACT,
    KIMI_K3_EP8,
    MINIMAX_M3_EP4,
    MINIMAX_M3_EP4_E34,
    MINIMAX_M3_EP4_E36,
    MINIMAX_M3_EP4_E40,
    MINIMAX_M3_EP8,
    MINIMAX_M3_EP8_E18,
    MINIMAX_M3_EP8_E20,
    SHARED_MX,
    V4_PRO_EP4,
    V4_PRO_EP8,
    V41_FLASH_EP4,
    V41_FLASH_EP8,
    V41_FLASH_EP8_E52,
)

#: token capacities a rank
CAPACITIES = (256, 512, 1024)

#: the plan can come from per-source count headers, and a GEMM1 unit wait for its own rows only, up to this many
#: experts a rank
ARRIVE_MAX_EPR = 64
#: with ``comb_rows="fp8"``, a rank that receives many rows returns them as FP8 on these layouts; the others send
#: BF16 rows
FP8_ROWS = (V4_PRO_EP8, V4_PRO_EP4, V41_FLASH_EP8, V41_FLASH_EP8_E52, V41_FLASH_EP4)

#: token buckets
BUCKETS = (1, 4, 8, 16, 32, 64, 128, 256, 512)

#: A bucket's settings. A GEMM1 unit is an m-tile (``tile_m`` rows of one expert) x 128 intermediate columns, a
#: GEMM2 unit an m-tile x ``g2_cols`` hidden columns; each XCD claims from its own slice of the units. Only
#: ``split_k`` changes the order of a sum.
_DEFAULTS = dict(
    # the grid
    tile_m=64,  # 32 or 64; an m-tile of 64 with at most 32 rows runs half-height
    grid_mult=2,  # workgroups a CU
    producers=224,  # workgroups that send the rank's rows
    prod_early=2,  # producers: 0 after the entry state, 1 before it, 2 before it and a token's row over the four waves
    head_uniform=False,  # the dispatch table's pointers in SGPRs
    own_rows=True,  # a GEMM1 unit waits for its own rows, not for every source (up to ARRIVE_MAX_EPR experts a rank)
    # GEMM1
    w_reuse=False,  # weights through the cache where the unit's expert has another m-tile, else streamed
    tile16=False,  # an m-tile of at most 16 rows runs one row tile
    split_k=0,  # the units past one a workgroup run as this many K pieces
    pairs=False,  # an expert's m-tiles in pairs that read W1 once, on a rank without a hot expert
    expert_major=False,  # an expert's m-tiles column by column (GEMM1's not on a rank with pairs)
    # GEMM2 and the combine
    g2_cols=256,
    g2_pf=2,  # 128-K steps of W2 in flight
    g2_early=0,  # with pairs: every second workgroup leaves GEMM1 past this many sixteenths of the slice
    g2_steal=False,  # a workgroup out of units takes other XCDs'
    w2s_touch=0,  # W2's scales loaded ahead by the producers (1) or by all (2)
    g2_lean=False,  # one row a store, its route read once (small tiles)
    tok_done=False,  # a token is summed once its own rows are in
    fp8_wide=False,  # FP8 rows stored by every lane, and loaded with the BF16 ones
    reducers=256,  # workgroups that sum
    # the shared expert
    sh_stream_w=False,  # its weights streamed
    sh_touch=False,  # its gate_up loaded ahead
)


def _rows(base: dict, own: dict) -> dict:
    """``{bucket: settings}``: ``base``'s row with the differences ``own`` ``{bucket or buckets: settings}``."""
    diff = {
        b: d for bs, d in own.items() for b in (bs if isinstance(bs, tuple) else (bs,))
    }
    return {
        b: {**_DEFAULTS, **base[max(x for x in base if x <= b)], **diff.get(b, {})}
        for b in BUCKETS
    }


# fmt: off
#: the row of a bucket every layout starts from (a bucket takes the last one at or below it)
_ROUTED = {
    1: dict(tile_m=32, grid_mult=1, producers=128, head_uniform=True, own_rows=False, g2_pf=3, g2_lean=True,
            tok_done=True),
    4: dict(tile_m=32, producers=128, head_uniform=True, own_rows=False, g2_pf=3, g2_lean=True, tok_done=True),
    8: dict(tile_m=32, producers=128, w_reuse=True, w2s_touch=1),
    64: dict(w_reuse=True, expert_major=True),
    256: dict(prod_early=1, w_reuse=True, expert_major=True, fp8_wide=True, reducers=512),
    512: dict(prod_early=1, w_reuse=True, pairs=True, expert_major=True, g2_early=12, fp8_wide=True, reducers=512),
}
_SHARED = {
    1: dict(tile_m=32, grid_mult=1, producers=192, head_uniform=True, own_rows=False, g2_pf=3, g2_lean=True,
            sh_stream_w=True),
    8: dict(tile_m=32, producers=128, w_reuse=True, sh_stream_w=True, sh_touch=True),
    32: dict(producers=128, w_reuse=True, sh_stream_w=True, sh_touch=True),
    64: dict(w_reuse=True, expert_major=True, sh_touch=True),
    128: dict(producers=160, prod_early=1, w_reuse=True, expert_major=True, fp8_wide=True, reducers=512,
              sh_touch=True),
    512: dict(producers=64, prod_early=1, w_reuse=True, pairs=True, expert_major=True, g2_early=12, fp8_wide=True,
              reducers=512, sh_touch=True),
}
#: each layout's differences by bucket
ROUTED = {
    MINIMAX_M3_EP8: _rows(
        _ROUTED,
        {
            1: dict(split_k=4),
            4: dict(grid_mult=1, split_k=4),
            (8, 16, 32): dict(producers=64, tile16=True, g2_pf=1),
            64: dict(producers=64, prod_early=1, g2_pf=1),
            128: dict(producers=64, prod_early=1),
            256: dict(producers=64, pairs=True, g2_cols=128, g2_early=12),
            512: dict(producers=64),
        },
    ),
    MINIMAX_M3_EP4: _rows(
        _ROUTED,
        {
            1: dict(split_k=4),
            4: dict(grid_mult=1, split_k=4),
            8: dict(tile16=True),
            (16, 32): dict(grid_mult=1, tile16=True),
            64: dict(producers=96, g2_pf=1),
            256: dict(pairs=True, g2_cols=128, g2_early=12),
            512: dict(g2_cols=128),
        },
    ),
    V4_PRO_EP8: _rows(
        _ROUTED,
        {
            1: dict(g2_steal=True),
            8: dict(w2s_touch=0),
            (16, 32): dict(grid_mult=1, g2_steal=True),
            (64, 128, 256): dict(g2_pf=1, g2_steal=True),
        },
    ),
    V4_PRO_EP4: _rows(
        _ROUTED,
        {
            (8, 16): dict(g2_pf=1, g2_steal=True, w2s_touch=0),
            32: dict(g2_pf=1, g2_steal=True),
            (64, 128, 256): dict(g2_pf=1, g2_steal=True, w2s_touch=1),
        },
    ),
    V41_FLASH_EP8: _rows(
        _ROUTED,
        {
            512: dict(g2_cols=128),
        },
    ),
    V41_FLASH_EP4: _rows(
        _ROUTED,
        {
            (8, 16): dict(w2s_touch=0),
            512: dict(g2_early=8),
        },
    ),
    KIMI_K3_EP8: _rows(
        _ROUTED,
        {
            1: dict(grid_mult=2, g2_lean=False, tok_done=False),
            4: dict(g2_lean=False, tok_done=False),
            8: dict(g2_steal=True),
            (16, 32, 64): dict(g2_pf=1, g2_steal=True),
            256: dict(pairs=True, g2_early=12),
        },
    ),
}
SHARED = {
    MINIMAX_M3_EP8: _rows(
        _SHARED,
        {
            (1, 4): dict(producers=128),
            (8, 16): dict(w_reuse=False, tile16=True, g2_pf=1),
            32: dict(expert_major=True),
            64: dict(producers=128, prod_early=1),
            128: dict(producers=96),
            256: dict(producers=96, pairs=True, g2_early=12),
        },
    ),
    MINIMAX_M3_EP4: _rows(
        _SHARED,
        {
            (1, 4): dict(producers=128),
            (128, 256): dict(producers=64),
        },
    ),
    V4_PRO_EP8: _rows(
        _SHARED,
        {
            1: dict(sh_touch=True),
            4: dict(producers=128, g2_steal=True, sh_touch=True),
            (32, 64): dict(g2_pf=1),
        },
    ),
    V4_PRO_EP4: _rows(
        _SHARED,
        {
            (1, 4): dict(sh_touch=True),
            (16, 32, 64): dict(g2_pf=1, g2_steal=True),
            512: dict(g2_early=8),
        },
    ),
    V41_FLASH_EP8: _rows(
        _SHARED,
        {
            4: dict(grid_mult=2, sh_touch=True),
        },
    ),
    V41_FLASH_EP4: _rows(
        _SHARED,
        {
            4: dict(grid_mult=2, sh_touch=True),
            512: dict(g2_early=8),
        },
    ),
}
# fmt: on

#: up to this many tokens a rank given ``shared_dense`` runs the routed kernel and the dense shared expert (MXFP8
#: weights)
ROUTED[V41_FLASH_EP8_E52] = ROUTED[V41_FLASH_EP8]
SHARED[V41_FLASH_EP8_E52] = SHARED[V41_FLASH_EP8]
for _lay in (MINIMAX_M3_EP4_E34, MINIMAX_M3_EP4_E36, MINIMAX_M3_EP4_E40):
    ROUTED[_lay] = ROUTED[MINIMAX_M3_EP4]
    SHARED[_lay] = SHARED[MINIMAX_M3_EP4]
for _lay in (MINIMAX_M3_EP8_E18, MINIMAX_M3_EP8_E20):
    ROUTED[_lay] = ROUTED[MINIMAX_M3_EP8]
    SHARED[_lay] = SHARED[MINIMAX_M3_EP8]

DENSE_TOKENS = {
    MINIMAX_M3_EP8: 2,
    MINIMAX_M3_EP4: 2,
    MINIMAX_M3_EP4_E34: 2,
    MINIMAX_M3_EP4_E36: 2,
    MINIMAX_M3_EP4_E40: 2,
    MINIMAX_M3_EP8_E18: 2,
    MINIMAX_M3_EP8_E20: 2,
    V4_PRO_EP8: 1,
    V4_PRO_EP4: 1,
    V41_FLASH_EP8: 1,
    V41_FLASH_EP8_E52: 1,
    V41_FLASH_EP4: 2,
}

#: Kimi K3's BF16 shared expert inside the launch, by bucket: (up to these tokens, GEMM1 tile, GEMM2 tile, the
#: kernel's ``side_take``), tiles as shared_bf16.RingTile's fields. No GEMM1 tile: GEMM1 is a launch of its own
#: before.
_K3_8 = (8, 32, 64, 3, 1, 1, 4)
_K3_8_LONG = (8, 16, 128, 3, 1, 1, 4)
_K3_16 = (16, (16, 64, 64, 3, 1, 2, 2), (16, 16, 128, 2, 1, 1, 4), (0, 1))
_K3_32 = (32, (32, 64, 128, 3, 2, 2, 1), (32, 32, 128, 4, 2, 2, 1), (0, 1))
_K3_64 = (64, 128, 64, 3, 2, 2, 1)
_K3_128 = (128, 128, 64, 2, 2, 2, 1)
_K3_160 = (160, 128, 64, 2, 2, 2, 1)
K3_SHARED = {
    1: ((8, _K3_8, _K3_8, (2, 0)),),
    4: ((8, _K3_8, _K3_8, (2, 0)),),
    8: ((8, _K3_8_LONG, _K3_8_LONG, (0, 1)), _K3_16),
    16: (_K3_16, _K3_32),
    32: (_K3_32, (64, _K3_64, _K3_64, None)),
    64: ((128, _K3_64, _K3_64, None),),
    128: (
        (128, _K3_64, _K3_64, None),
        (160, (*_K3_160, 2), (*_K3_160, 2), None),
        (192, _K3_64, _K3_128, None),
    ),
    256: (
        (256, None, _K3_128, None),
        (320, _K3_160, _K3_128, None),
        (384, None, _K3_128, None),
    ),
    512: ((512, None, _K3_128, None),),
}


def most_tokens(layout: tuple, shared: bool) -> int:
    """The largest capacity of a layout. Past 512 tokens Kimi K3's shared expert has more GEMM2 units than workgroups
    send no token."""
    return 512 if shared and layout == KIMI_K3_EP8 else CAPACITIES[-1]


def buckets(cap: int) -> tuple:
    """The token buckets of capacity ``cap``, ascending."""
    return tuple(b for b in BUCKETS if b <= cap)


def nearest_bucket(tokens: int, choices: tuple) -> int:
    """The bucket of ``choices`` (ascending) nearest to ``tokens``, the upper one of two as near."""
    i = bisect_left(choices, tokens)
    if i in (0, len(choices)):
        return choices[min(i, len(choices) - 1)]
    lower, upper = choices[i - 1 : i + 1]
    return upper if upper - tokens <= tokens - lower else lower


def bucket_tokens(cap: int, bucket: int) -> int:
    """The most tokens :func:`nearest_bucket` gives ``bucket`` at capacity ``cap``."""
    above = [b for b in buckets(cap) if b > bucket]
    return (bucket + above[0] - 1) // 2 if above else cap


def _shared_tile(layout: tuple, bucket: int, ksplit: int, fp4: bool) -> dict:
    """The shared expert's units: m-tile rows, GEMM1 and GEMM2 columns; its rings: 128-K steps of weights in flight
    and activation stages, of GEMM1, then of GEMM2; its quant group; ``sh_turns``: the GEMM1 units stay on the CUs
    without a producer while those take them all in this many turns."""
    group, m3 = SHARED_MX[layout][1], ACT[layout] == "swigluoai"
    # 128 rows need units of 64 columns (quant group 32) and, on MiniMax M3, MXFP8 weights and one K piece
    tall = bucket >= 256 and group == 32 and not (m3 and (fp4 or ksplit > 1))
    rows = 128 if tall else 64 if bucket >= 32 else 32
    if rows == 32:
        ring = (2, 4, 2, 4)
    elif rows == 128:
        ring = (1, 3, 2, 4)
    elif group == 128:  # a unit twice as wide: more steps in flight would spill
        ring = (1, 4, 4, 6)
    else:
        ring = (6, 8, 4, 6) if ksplit == 1 else (4, 8, 4, 6)
    return dict(
        sh_tile=(rows, 128 if group == 128 else 64, 128),
        sh_ring=ring,
        sh_group=group,
        sh_turns=1 if m3 else 2,
    )


def kernel_kwargs(
    layout: tuple, cap: int, bucket: int, *, ksplit: int = 0, fp4: bool = False
) -> dict:
    """The layer and bucket arguments of ``compile_small_kernel``. ``ksplit`` 0: the routed experts alone; 1, 2 or
    4: with the shared expert at that GEMM1 K split, ``fp4``: from MXFP4 weights."""
    shared = ksplit > 0
    kw = dict((SHARED if shared else ROUTED)[layout][bucket])
    tile = dict(sh_tile=(32, 64, 128), sh_ring=(), sh_group=32, sh_turns=0)
    if shared:
        tile = _shared_tile(layout, bucket, ksplit, fp4)
    world, epr, hidden, inter, topk = layout
    return dict(
        npes=world,
        epr=epr,
        topk=topk,
        model_dim=hidden,
        inter_dim=inter,
        max_tok=cap,
        most_tok=bucket_tokens(cap, bucket),
        sh_ksplit=ksplit,
        sh_fp4=fp4,
        **tile,
        **kw,
    )
