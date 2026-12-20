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
from ._vendor.small import config as _scfg
from ._vendor.tensor_shim import _run_compiled
from .dispatch import Arena, Stage1SdmaPrepare, sched_lds_words
from .options import Options, disagreement
from .small import (
    SmallPath,
    exchange_words,
    peer_ptrs,
    release_parked,
    small_cap_rule,
    small_selected,
    small_window_bytes,
    small_window_cap,
)
from .stage2 import CDONE_STRIDE, MIN_SBM, WAVE, ArenaLayout, _align, build_combine
from .weights import MegaMoeWeights

#: GEMM1 tile loop changes of example 13's ``--tile-opt``, per sort block (rows per M tile)
_TILE_OPT = dict(
    hoist_prologue=True, kpipe=1, a_dbuf=1, xcd_order=True, xcd_steal=2, fin_off=True
)
#: at 128 rows an expert's tail tile runs 32 or 64 rows of MFMAs when the rest is padding (aiter's short and
#: mid tails): -40 to -60 us at 4096 tokens per rank, -40 us of GEMM1 at 8192
_TILE_OPT_SBM = {
    128: dict(sa_pack=True, epi_remat=1, short_rows=32, mid_rows=64),
    64: dict(kunroll=2),
}

#: rows of one stage1 put, and how many of each run the prepare puts before GEMM1 starts
_CHUNK_ROWS = 256
#: (workgroups of 256, from tokens) that start GEMM2 at once at 4 ranks. M3 EP4 against 0: -3 % at 2048, -9 % at 4096, -12..-14 % at
#: 8192-32768, +1..+2 % below 1536 (both orders, outputs bit for bit equal); 80 and 112 lose to 96, 128 and 160 more.
#: M3 EP8: K 32 / 64 cost +0.4..+3 %, so other sizes keep 0
_G1_EARLY_EP4 = (96, 2048)
#: the same at 8 ranks with bf16 rows (twice the return bytes), from 4096 tokens. Against 0 (both orders), Flash / V4 Pro /
#: M3 EP8: -1.6 / +0.1 / +3.9 % at 2048 (hence the floor), -9 / -6 / -3 % at 4096, -15 / -8 / -7 % at 8192, -15 / -8 / -9 %
#: at 16384; at Flash 64 and 128 lose to 96
_G1_EARLY_B16_EP8 = (96, 4096)
#: early GEMM2 spans by (bf16 rows, ranks, experts a rank, hidden, inter, topk): (from, to tokens, workgroups of 256,
#: sixteenths of GEMM1 they run first), on 128-row GEMM1 tiles; a listed layout keys its early builds on max_tokens
_G1_EARLY_SPANS: dict[tuple, tuple] = {
    (False, 4, 96, 5120, 2304, 6): ((1024, 3072, 128, 8),),  # V4.1 Flash EP4
    (True, 4, 96, 5120, 2304, 6): ((768, 2047, 128, 8),),
    (False, 4, 96, 7168, 3072, 6): ((1792, 4096, 128, 8),),  # V4 Pro EP4
    (True, 4, 96, 7168, 3072, 6): ((1152, 2047, 128, 8),),
    (True, 8, 48, 5120, 2304, 6): (),  # V4.1 Flash EP8: _G1_EARLY_B16_EP8 by max_tokens
    (True, 8, 48, 7168, 3072, 6): (),  # V4 Pro EP8
}
#: layouts whose spans serve only the call's largest rank: a lighter rank above the value takes the rule by max_tokens
_G1_SPAN_TOP = {
    (False, 4, 96, 7168, 3072, 6): -1,  # V4 Pro EP4: every lighter rank
    (False, 4, 96, 5120, 2304, 6): _CHUNK_ROWS,  # V4.1 Flash EP4: not an eager rank
}
_EARLY_CHUNKS = 2
#: MM_FX bit 256: the largest call whose prepare runs in the comm block alone (one token a thread)
_SOLO_MAX = 64
#: sort tiles per stage2 return put
_CHUNK_TILES = 16
#: with fp8 rows by (ranks, experts a rank, hidden, inter, topk): (sort tiles, up to tokens)
_CHUNK_TILES_FP8 = {
    (4, 96, 5120, 2304, 6): (4, 2048),  # V4.1 Flash EP4
    (4, 96, 7168, 3072, 6): (4, 2048),  # V4 Pro EP4
    (8, 48, 5120, 2304, 6): (8, 4096),  # V4.1 Flash EP8
}
#: with bf16 rows (twice the bytes a tile). Against 16, both orders: Flash EP8 -2.7 / -1.5 / -1.4 / -0.3 % at T 1024 / 2048 /
#: 4096 / 8192; Flash / M3 EP4 -3.5 / -4.5 % at 1024, -2.3 / -6 % at 2048, +-0.2 % from 4096; 8 and 2 lose to 4 (Flash EP8)
_CHUNK_TILES_B16 = 4
#: the compact receive capacity's padding unit (aiter's ``capacity_tile_m``)
_UNIT = 128
_FP8_ROW_GROUP = 32
#: the combine of the blocks that own a token, for calls with fewer tokens than combine blocks
_COMB_ACT = 2
#: fp8 rows: the loads-first combine in calls of up to these many tokens where the instance's own combine is not one
_LDF_CALL = {
    (4, 96, 5120, 2304, 6): 8192,  # V4.1 Flash EP4
    (4, 96, 7168, 3072, 6): 4096,  # V4 Pro EP4
}
#: calls of at most this many tokens on a rank build the layout in one workgroup
_LAY1_MAX = 1024
#: the same on V4 Pro / V4.1 Flash EP8
_LAY1_MAX_BY = {(8, 48, 7168, 3072, 6): 768, (8, 48, 5120, 2304, 6): 640}
#: W1 / W2 load cache modifiers (3 = nt | sc0) and the token range of the calls that stream them
_NT, _NT_TOKENS = (3, 3), (4, 128)
#: (GEMM1 tile_n, up to tokens) and (short rows of a 64-row tile, up to tokens)
_G1_TN, _G1_SH = (256, 2), (32, 2)
#: per-rank VMM besides the windows: the device communicators (two; three with the decode communication or split
#: calls), the decode and split windows and VMM rounding
_VMM_EXTRA = 512 << 20
#: shared expert weight-scale grids (MegaMoeSharedWeights.scale_block) by the dense format's key (config SH_FORMAT)
_SH_GRID = {1: "1x32", 32: "32x32", 128: "128x128"}


def _sort_block_m_for(tokens: int) -> int:
    """GEMM1's rows per M tile (and GEMM2's sort tile) for a call of ``tokens`` per rank: 64 up to
    1024, 128 above. With the short tail tiles (``_TILE_OPT_SBM``) 128 pays from 2048 (-20 us
    there); at 1024 it is 30 us slower."""
    return 64 if tokens <= 1024 else 128


def _pad_skip_for(tokens: int) -> bool:
    """Whether GEMM2 skips the MFMAs of a tile's padding rows (``pad_skip``): it slows a full tile by
    ~5%, so it pays where many 256-row tiles are mostly padding (up to 2048 tokens per rank).
    """
    return tokens <= 2048


def _inv_pipe_for(tokens: int) -> bool:
    """Whether GEMM2's comm waves push the peers' inv entries between the return puts (pays where
    the return transfer bounds the call: measured at 8192 tokens per rank)."""
    return tokens > 4096


#: GEMM2's default item: (block_m, block_n, epi_lr, half_k)
_G2_DEFAULT = (256, 256, 0, 0)
#: 128 x 512 GEMM2 items by default from this K (12 k-steps); flash (inter 2304) ran 5-12 % slower with them at
#: up to 1024 tokens
_G2_WIDE_MIN_INTER = 3072
#: MM_RULE bit 1: from 65 experts a rank no single-workgroup layout; below inter 3072, 128 x 512 GEMM2 items (+ half
#: items) and the grid layout for the calls in _RULE_G2_SPANS. Bit 2: W1 / W2 streamed (_NT) while an expert's rows
#: average at most 3/4 of a GEMM1 M tile
#: bit 1's 128 x 512 calls by (bf16 rows, > 64 experts a rank): token ranges a rank (inclusive) where they ran faster
_RULE_G2_SPANS = {
    (True, True): ((513, 1024),),
    (False, True): ((513, 1024), (2048, 4096)),
    (True, False): ((1024, 2048),),
    (False, False): ((1024, 2048),),
}
#: MM_RULE's default by (bf16 rows, ranks, experts a rank, hidden, inter, topk); 0 elsewhere
_RULE_DEFAULT: dict[tuple, int] = {
    (b16, *shape): bits
    for b16 in (True, False)
    for shape, bits in (
        ((4, 96, 5120, 2304, 6), 3),  # V4.1 Flash EP4
        ((4, 96, 7168, 3072, 6), 3),  # V4 Pro EP4
        ((8, 48, 5120, 2304, 6), 3),  # V4.1 Flash EP8
        ((8, 48, 7168, 3072, 6), 2),  # V4 Pro EP8 (bit 1 changes nothing there)
    )
}


def _g2_default(inter: int) -> tuple:
    """``()`` (256 x 256 items) below ``_G2_WIDE_MIN_INTER``, else (block_m, block_n, epi_lr, half_k, tmin, tmax) of the
    128 x 512 items with one-pass row scales and half items, in every call."""
    return (128, 512, 1, 3, 0, 1 << 30) if inter >= _G2_WIDE_MIN_INTER else ()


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
    """The return window ``[ S | R | inv | sig | flags | done | counter ]`` and the byte offset of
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
    return Arena(
        world_size,
        max_tok,
        hidden,
        _CHUNK_ROWS,
        topk,
        epr,
        _EARLY_CHUNKS,
        head_rows=head_rows,
    )


def _sbm_fits(arena: Arena, hidden: int, sbm: int) -> bool:
    """Whether GEMM1's ready-first scheduler fits at ``sbm``: it keeps one word per M tile of the
    receive capacity in the A-scale LDS (``sbm * hidden / 32`` bytes)."""
    tiles = -(-arena.max_routes // sbm)
    return 4 * sched_lds_words(tiles, _TILE_OPT["xcd_order"]) <= sbm * (
        hidden // _FP8_ROW_GROUP
    )


def _pass_tok(
    world_size: int,
    max_tok: int,
    hidden: int,
    topk: int,
    epr: int,
    inter: int = 0,
    b16: bool = False,
    merge_rows: int = 0,
    b16_send: float = 1.5,
) -> int:
    """Tokens per rank one pass of the kernel serves: ``max_tok``, halved until GEMM1's tile table fits
    at 128-row tiles and the dispatch window and GEMM1's output (``inter``; 0: not checked, an upper
    bound) each stay under 2 GiB (32-bit buffer offsets), and with bf16 rows (``b16``) until the return
    send buffer has room beside R under 2 GiB for ``b16_send`` (MM_B16_SEND) times the pass's rows
    (``max_tok * topk``; bf16 rows are 1.94x the bytes of fp8 1x32 rows). ``merge_rows``: the bf16 rows a
    (peer, token) holds in the MM_RET_MERGE arena, kept under 2 GiB too. A call of more tokens runs as
    several passes (M3 on 8 ranks: 16384)."""
    while max_tok > 16:
        a = _stage1_arena(world_size, max_tok, hidden, topk, epr, 0)
        nvm = _receive_rows(world_size, max_tok, topk, epr)
        mrg = (world_size - 1) * max_tok * merge_rows * 2 * hidden
        if (
            _sbm_fits(a, hidden, 128)
            and a.total_bytes < 1 << 31
            and nvm * inter < 1 << 31
            and mrg + 2 * hidden < 1 << 31
            and (
                not b16
                or _send_room(max_tok, topk, hidden, True) >= b16_send * max_tok * topk
            )
        ):
            break
        max_tok //= 2
    return max_tok


def _default_head_rows(max_tok: int) -> int:
    """Rows of the first put of each run: 128 pays at 2048 tokens per rank (the first GEMM1 tiles
    start sooner); at 1024 the later tiles wait on data, at 4096 and up the data lands before the
    layout ends."""
    return 128 if max_tok == 2048 else 0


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
    call. It owns two cco windows, three with the small path (and one more each for its decode
    communication and split calls), which cannot grow.

    Small path (gfx950; MiniMax M3 / M3.1 Flash and DeepSeek V4 Pro / V4.1 Flash, EP8 and EP4): a call
    whose EP-wide token bound (``max_tokens=``, else ``m_max``) fits the instance's small capacity runs
    aiter's small-input kernel (``_vendor/small``) in one launch instead; its expert rows travel as bf16
    (DeepSeek V4: fp8 from a rank that receives many rows).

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

    SDMA queues: the op creates two device communicators that ask for one SDMA queue per peer
    (the first asks four with ``MORI_MM_DECODE_COMM=engine`` or split calls; an op with the decode
    tail or split calls creates a third that asks four). A communicator's queue count is fixed by the first device
    communicator that asks for queues, so an op that needs more queues on the same communicator
    must be created first.

    Switches: :mod:`.options` lists every environment variable the op reads, with its kwarg (if any), default,
    kind and whether it must be alike on every rank; the constructor reads them once and checks the alike ones
    across the ranks (``ValueError`` on every rank, naming the switches that differ).

    Decode communication (``MORI_MM_DECODE_COMM=engine``, alike on every rank): in the small
    path's buckets of ``config.DC_TAIL`` a copy engine sends the dispatch rows' tail. If a tail
    does not land within 1 s (a stuck copy engine), that call's output rows are NaN on every
    rank, and so are every later small-path call's (no call hangs, with or without a reset)
    until ``reset_decode_comm()`` returns True; calls are correct again after it. Ops with a
    tail on one device share its engine queues, so a parked post there fails the other ops'
    tail calls too; each such op stays NaN until its own ``reset_decode_comm()``. Releases take
    every parked post of the device at once: ``reset_decode_comm()`` (False on every rank if one
    stays, with a warning only on the ranks whose device holds it), a new op's constructor,
    ``self_test()`` (raises if one stays) and normal interpreter exit; ``close()`` (keeps the
    small window and the decode memory if a rank's own posts stay) when this op's tail has an error
    bit or a post not done, and ``Communicator.destroy()`` (keeps the communicator and its
    memory if one stays) when an op's tail on it has a post not done. So nothing may be in
    flight on the device (any op, any stream) when ``reset_decode_comm()``, ``close()``,
    ``Communicator.destroy()``, a new op's constructor or ``self_test()`` runs.
    """

    # fmt: off
    def __init__(self, comm, *, experts: int, topk: int, hidden: int, inter: int, m_max: int,
                 expert_weights: MegaMoeWeights | None = None, swiglu_limit: float | None = None,
                 send_slack: float = 4.0, _head_rows: int | None = None, act: str = "silu",
                 swiglu_alpha: float = 1.702, small: int | None = None, shared_inter: int | None = None,
                 comb_rows: str | None = None, front_rows: int | None = None, ret_merge: int | None = None,
                 split_calls: bool | None = None):
        # fmt: on
        """``m_max``: the most tokens a rank passes in one call, a power of two up to 32768 (the
        windows are sized for it; token indices are packed with ``log2(m_max)`` bits). Past what one pass of
        the kernel holds (M3 on 8 ranks: 16384), a call runs as passes of at most that many tokens, by
        ``max_tokens`` (else ``m_max``). ``expert_weights``: this
        rank's experts (global ids ``rank * epr ...``) as :func:`mori.ops.mega_moe.preshuffle_weights`
        returns them, bound to the instance; ``None`` binds none and every call passes its layer's
        ``expert_weights=``. ``swiglu_limit``: ``None`` for plain SwiGLU, ``L > 0`` clamps the
        SwiGLU inputs (DeepSeek V4); it is compiled into the kernels, so one instance serves the
        layers of one limit. ``send_slack``: the return send buffer holds this many times
        ``m_max * topk`` rows; rows past it take a slower path (CU stores into the token rank's
        window). ``_head_rows`` (tuning, not API): rows of the first dispatch put of each run.
        ``act``: GEMM1's gated activation, ``"silu"`` (``silu(gate) * up``) or ``"swigluoai"``
        (``gate * sigmoid(swiglu_alpha * gate) * (up + 1)``, MiniMax M3; needs a ``swiglu_limit``), with the
        gate clamped above and up to +-``swiglu_limit``.
        ``small``: the small path's token capacity per rank. ``None`` (auto): 256 / 512 when ``m_max`` <=
        256 / 512 on a supported instance (gfx950 with 256 CUs, (world, experts per rank, hidden, inter,
        topk) in ``small.LAYOUTS``, uncached cco windows, the layout's ``act``: ``"swigluoai"`` for M3,
        ``"silu"`` for DeepSeek V4), else off; ``0``: off
        (the op without it); ``256`` / ``512``: on, ``ValueError`` when unsupported. Env ``MM_SMALL=auto|0|256|512``
        overrides it (alike on every rank). It adds a third window (:meth:`vmm_bytes_for` counts it).
        ``shared_inter``: ``None`` / ``0`` (default): routed experts only. ``inter``: the call also computes the
        layer's shared expert (weight 1.0, ``act`` / ``swiglu_alpha`` / ``swiglu_limit`` as the routed ones, MXFP8
        weights in ``expert_weights.shared``: :func:`mori.ops.mega_moe.preshuffle_shared_weights`) and returns
        ``bf16(f32(routed) + f32(shared))``, routed and shared each rounded to bf16 first (the framework's
        ``routed.add_(shared)``). The shared expert gives the bits of AITER's dense path for the layout (M3: 1x32
        scales, swigluoai; DeepSeek V4.1 Flash: 32x32 blocks, V4 Pro: 128x128 blocks and group-128 quants, the
        clamped SiLU-mul). Needs ``swiglu_limit`` > 0 and every call on the small path (the small path on, ``m_max``
        at most its capacity); otherwise ``ValueError``.
        ``comb_rows``: the format of the expert rows on their way back to the token's rank, ``"bf16"`` (default;
        each row ``bf16(f32(row) * f32(weight))``, summed in f32 in top-k slot order and rounded once: aiter's
        ``combine_wire="bf16"``; the small path sends bf16 rows on every rank) or ``"fp8"`` (1x32 MX fp8 with e8m0
        scales on the big path; on the small path a rank with many routed rows sends them as fp8, as aiter's small
        route). Env ``MM_COMB_ROWS=bf16|fp8`` overrides it (alike on every rank). bf16 rows are twice the bytes: a
        pass holds fewer tokens where the return window would pass 2 GiB.
        ``front_rows``, ``ret_merge``, ``split_calls``: the small path's decode settings (README, Small calls).
        ``front_rows`` (default 1): bit 0 adds config FRONT_ROWS (shared mode: and SH_FRONT_ROWS) to the bucket
        rows, bit for bit the outputs without it. ``ret_merge=R`` (2..4; default 0, off): a token's first R rows
        bound for one rank return as one row, their bf16 rows summed in f32 in slot order and rounded once (both
        paths; it changes the rounding; topk <= 8); the small path merges in calls whose ``max_tokens`` is at least
        the layout's config SMALL_MERGE_MIN. ``split_calls=True`` (default False): small-path calls whose
        ``max_tokens`` is at least the layout's config SPLIT_MIN run as split calls (``__call__``); it needs the
        decode communication's prerequisites and SDMA queues (:mod:`.options`), else it is off with one log line.
        Precedence, for these and ``small`` / ``comb_rows``: the environment variable (``MM_FRONT``,
        ``MM_RET_MERGE``, ``MM_SPLIT``, ``MM_SMALL``, ``MM_COMB_ROWS``) when set, else the kwarg, else the
        default. Every rank must resolve them alike; ranks that differ get a ``ValueError`` here."""
        self._closed = True  # a failed constructor leaves close() a no-op
        opts = self._opts = Options.read(
            small=small, comb_rows=comb_rows, front_rows=front_rows, ret_merge=ret_merge, split_calls=split_calls
        )
        self.comb_rows = opts.comb_rows
        self._b16 = self.comb_rows == "bf16"
        self.prep = None
        self._small = None
        self.mem = self.win = self.dev_comm = None
        self._builds: dict[tuple, _Build] = {}
        # MM_FX bits (fixed per-call cost): 1 = the layout's acquire by one wave a block, 2 = its final
        # release only by the blocks that wrote, 4 = no_plan prepare for T <= 256, 8 = one layout-done atomic,
        # 16 = two-level combine done count, 32 = one combine acquire a workgroup, 64 = the scheduler starts at
        # the layout's first rendezvous, 128 = GEMM1 tiles published at once (T <= 256), 256 = single-block
        # prepare (T <= 64), 512 = no_plan publish in one remote-store round, 1024 = the prepare's peer addresses by
        # arithmetic and its publish's reads before its remote stores, 2048 = the prepare's reservation from its
        # hist atomic, per-pass LDS token lists and sorted 16-byte route staging (not with 256; off where the
        # lists do not fit the GEMM1 LDS pool), 4096 = the layout's flag poll and acquire by wave 0 (one barrier),
        # no acquire at its count rendezvous
        self._fx = opts.fx  # default: the measured set; 0 = none of these bits
        # MM_SILU_RCP=1: GEMM1's silu as g * v_rcp_f32(1 + exp2(-g log2 e)) (1 ulp; act "silu" only; 2 = passed to
        # every build, a no-op for swigluoai)
        self._silu_rcp = opts.silu_rcp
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
        self._g2 = _g2_default(inter)
        self._g2_ct = _CHUNK_TILES_B16 if self._b16 else _CHUNK_TILES  # sort tiles per return put
        # MM_RET_MERGE=R (2..4; 0 = off): a token's first R rows to the same rank return as one row, their bf16 rows
        # summed in f32 in slot order and rounded once (bf16 rows: to bf16; fp8 rows: fp8 1x32) (alike on every rank)
        self._rm = opts.ret_merge
        if self._rm and not 2 <= self._rm <= 4:
            raise ValueError(f"ret_merge / MM_RET_MERGE={self._rm}: 0 or 2..4")
        # MM_RET_MERGE_MIN=T / MM_RET_MERGE_MAX=T (0 = no bound): the merge only in passes whose max_tokens is in range
        self._rm_min, self._rm_max = opts.ret_merge_min, opts.ret_merge_max

        world, rank = comm.nranks, comm.rank
        if not 2 <= world <= 8:
            raise ValueError(f"MegaMoeOp needs 2-8 ranks in one node, got {world}")
        if experts % world:
            raise ValueError(f"experts={experts} must divide evenly over {world} ranks")
        epr = experts // world
        if epr > 128:
            raise ValueError(f"at most 128 experts per rank, got {epr}")
        # the B loaders' byte offsets are signed 32-bit
        if epr * inter * hidden >= 1 << 31:
            raise ValueError(f"{epr} experts per rank: their W1 ({epr * inter * hidden} B) is 2 GiB or more")
        # early GEMM2 spans of this layout (_G1_EARLY_SPANS); a listed layout keys its early builds on max_tokens
        lk = (self._b16, world, epr, hidden, inter, topk)
        self._g1_mt, self._g1_spans = lk in _G1_EARLY_SPANS, _G1_EARLY_SPANS.get(lk, ())
        self._g1_top = _G1_SPAN_TOP.get(lk)
        # MM_RULE bits (default _RULE_DEFAULT)
        self._rule = opts.rule
        if self._rule is None:
            self._rule = _RULE_DEFAULT.get((self._b16, world, epr, hidden, inter, topk), 0)
        self._lay1_max = _LAY1_MAX_BY.get((world, epr, hidden, inter, topk), _LAY1_MAX)
        self._ct8 = (0, 0) if self._b16 else _CHUNK_TILES_FP8.get((world, epr, hidden, inter, topk), (0, 0))
        self._g2_lay1 = True  # whether a call with the rule's 128 x 512 items may build its layout in one workgroup
        self._g2_spans = ((0, 1 << 30),)  # the token ranges of the calls with self._g2's items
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
        if self._rm and topk > 8:
            raise ValueError(f"MM_RET_MERGE needs topk <= 8 (3 slot bits in the route word), got {topk}")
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
        if act not in ("silu", "swigluoai"):
            raise ValueError(f"act must be 'silu' or 'swigluoai', got {act!r}")
        if act == "swigluoai" and self.swiglu_limit is None:
            raise ValueError("swigluoai requires a swiglu_limit")
        self.act, self.swiglu_alpha = act, float(swiglu_alpha)
        self.shared_inter = int(shared_inter or 0)
        if self.shared_inter and (self.shared_inter != inter or not (self.swiglu_limit or 0) > 0):
            raise ValueError(
                f"shared_inter={shared_inter}: the shared expert needs shared_inter == inter ({inter}) and a "
                f"swiglu_limit > 0, got {self.swiglu_limit}"
            )
        self._sh_block = 1
        if self.shared_inter:
            # the weight-scale grid of the layout's dense shared expert
            key = _scfg.SH_FORMAT.get((world, epr, hidden, inter, topk), ("1x32", 32))[0]
            self._sh_block = {v: k for k, v in _SH_GRID.items()}[key]
        # Token indices are packed with ``log2(max_tok)`` bits; the windows hold at least 16 rows, and one
        # pass's tokens (a call of more runs as several passes, _call_passes)
        self.m_max = m_max
        # MM_PASS_MAX: at most this many tokens a pass (a power of two; alike on every rank). M3 EP4, fp8 rows, 16384
        # vs one 32768 pass, both orders: -0.4..-0.9 % at T 8192, 16384 and 32768, 0..+1.3 % at 24576
        self.max_tok = _pass_tok(
            world, max(16, min(m_max, opts.pass_max)), hidden, topk, epr, inter, self._b16,
            self._rm - int(self._b16) if self._rm else 0,  # the merge arena's rows a (peer, token)
            opts.b16_send,
        )
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_cu = torch.cuda.get_device_properties(self.device).multi_processor_count
        if self._g1_early < 0:  # the default: scaled to this device's CUs
            self._g1_early = -self._g1_early * self.num_cu // 256
        if self.num_cu > 256:
            raise ValueError(f"at most 256 CUs, got {self.num_cu}")
        self._weights = None if expert_weights is None else self._bind(expert_weights)
        head_rows = _default_head_rows(self.max_tok) if _head_rows is None else int(_head_rows)
        arena = _stage1_arena(world, self.max_tok, hidden, topk, epr, head_rows)
        if not _sbm_fits(arena, hidden, 128):
            raise ValueError(
                f"m_max={m_max} is too large for topk={topk}, hidden={hidden} on {world} ranks: "
                "GEMM1's tile table does not fit in LDS"
            )
        # Small calls use 64-row tiles, unless the capacity has too many tiles for them.
        self._sbm64 = _sbm_fits(arena, hidden, 64)
        # the small path's capacity (0 = off) and its cache-scope level (1 = window stores written through)
        arch = torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0]
        self._small_cap = small_cap_rule(
            opts.small, m_max=m_max, world=world, epr=epr, hidden=hidden, inter=inter, topk=topk,
            act=act, swiglu_limit=self.swiglu_limit or 0.0, arch=arch, num_cu=self.num_cu, uncached=_cco.window_uncached(),
        )
        coh = 0
        if self._small_cap:
            coh = _scfg.default_coh(self._small_cap, (world, epr, hidden, inter, topk))
        self._small_coh = coh
        # MM_RET_MERGE on the small path (BF16 rows): calls whose max_tokens is in [MM_RET_MERGE_MIN, else config
        # SMALL_MERGE_MIN of the layout and shared mode, MM_RET_MERGE_MAX] merge
        self._small_rm, self._small_rm_lo = 0, 0
        if self._rm and self._small_cap and self._b16:
            key = ((world, epr, hidden, inter, topk), bool(self.shared_inter))
            lo = self._rm_min or _scfg.SMALL_MERGE_MIN.get(key, {}).get(self._small_cap, 0)
            if 0 < lo <= min(self._small_cap, self._rm_max or 1 << 30):
                self._small_rm, self._small_rm_lo = self._rm, lo
        if self.shared_inter and not 0 < m_max <= self._small_cap:
            raise ValueError(
                f"shared_inter: the shared expert runs on the small path only; m_max={m_max} needs a small "
                f"capacity >= m_max (small={self._small_cap})"
            )

        # MORI_MM_DECODE_COMM=engine: the first device communicator fixes the queues a peer, so it asks for the tail's
        self._decode_comm = opts.decode_comm
        sdma_queues = 1
        if self._decode_comm or opts.split_calls:
            from ._vendor.small.kernel import DC_QUEUES

            sdma_queues = DC_QUEUES
        try:
            # Stage1: dispatch window, counters and the receiver's tables.
            self.prep = Stage1SdmaPrepare(
                comm, experts=experts, topk=topk, hidden=hidden, max_tok=self.max_tok,
                chunk_rows=_CHUNK_ROWS, early_chunks=_EARLY_CHUNKS, head_rows=head_rows,
                num_cu=self.num_cu, ret_merge=self._rm, sdma_queues=sdma_queues,
            )
            a = self.prep.arena
            self.window = from_gpu_ptr(self.prep.mem.ptr, (2 * a.n_rows, a.row_bytes), torch.uint8)
            self.tables = _stage1_tables(world, self.max_tok, topk, epr, inter, self.device)

            # Stage2: the return window (with comb_inp behind it) and its own device communicator,
            # so its SDMA signal counters are not the dispatch's.
            self.layout, self.off_comb = _stage2_layout(world, self.max_tok, topk, hidden, send_slack, self._b16)
            self.comb_bytes = self.layout.slot_cap * self.layout.row_bytes
            self.mem = comm.alloc_mem(self.off_comb + self.comb_bytes)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            from_gpu_ptr(self.mem.ptr, (self.mem.size,), torch.uint8).zero_()
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_signal_count = 0
            reqs.gda_counter_count = 0
            reqs.sdma_queue_count = 1
            self.dev_comm = comm.create_dev_comm(reqs)
            for dc in (self.prep.dev_comm, self.dev_comm):
                if dc.sdma_num_queue < 1:
                    self._no_queues(world)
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
            if self._rm:
                # MM_RET_MERGE: the merge arena ([peer][token][R - 1] bf16 rows; fp8 rows: then the anchors' own,
                # [peer][token]), its unit counters (one per 256 columns) and the items' pending words ([sort
                # tile][256 columns] {pending, rows}), read by GEMM2 behind the comb_inp pointers
                m_bytes = (world - 1) * self.max_tok * (self._rm - int(self._b16)) * 2 * hidden
                if m_bytes >= 1 << 31:
                    raise ValueError(f"MM_RET_MERGE: a {m_bytes}-byte merge arena is over 2 GiB; lower MM_PASS_MAX")
                self.merge_arena = torch.empty(m_bytes, dtype=torch.uint8, device=self.device)
                self.merge_ctr = torch.zeros((world - 1) * self.max_tok * (hidden // 256), dtype=torch.int64, device=self.device)
                self.merge_pend = torch.zeros((self.tables.nvm // MIN_SBM + 2) * (hidden // 256) * 2, **i32)
                p2p += [self.merge_arena.data_ptr(), self.merge_ctr.data_ptr(), self.merge_pend.data_ptr()]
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
            cq = "none" if self._b16 else "fp8_blockwise_1x32"  # the return rows: bf16 or fp8 1x32
            self._combine = build_combine(
                layout=lay, rank=rank, hidden=hidden, topk=topk, quant=cq,
                signal_mode="remote", p2p_fallback=True, opt=opt, fin_group=fin_group,
                acq_pair=bool(self._fx & 32), ld_first=ldf,
            )
            # a second combine for the calls with fewer tokens than combine blocks (the only ones where some block
            # owns no token), with its own counters (it zeroes them; the plain one counts modulo)
            self._combine_act = build_combine(
                layout=lay, rank=rank, hidden=hidden, topk=topk, quant=cq,
                signal_mode="remote", p2p_fallback=True, opt=opt, fin_group=fin_group,
                acq_pair=bool(self._fx & 32), act_only=_COMB_ACT,
            )
            self.combine_fin_act = torch.zeros_like(self.combine_fin)
            self._combine_ldf = None  # _LDF_CALL's combine (the plain one's counters)
            self._ldf_top = 0 if self._b16 or ldf else _LDF_CALL.get((world, epr, hidden, inter, topk), 0)
            if self._ldf_top:
                self._combine_ldf = build_combine(
                    layout=lay, rank=rank, hidden=hidden, topk=topk, quant=cq,
                    signal_mode="remote", p2p_fallback=True, opt=True, fin_group=fin_group,
                    acq_pair=bool(self._fx & 32), ld_first=1,
                )
            # GEMM2 in GEMM1's tail: per-row-tile ready counters, zeroed by every call.
            # GEMM2's row tiles are over the rows this rank RECEIVES (a token with several experts here is
            # several rows): sized like the stage1 tables, not by the source tokens
            self.l2_bmx = _lever2.l2_bmx(self.tables.nvm, epr, bm=self._g2[0] if self._g2 else 256)
            self.l2_state = torch.zeros(_lever2.l2_words(self.l2_bmx), **i32)
            self.hbar = torch.zeros(_fused.hbar_words(self.num_cu), **i32)
            self.stamps = torch.zeros(self.num_cu * _fused.STAMP_W, dtype=torch.int64, device=self.device)
            # every rank must resolve the alike switches the same (env is per process): checked through comb_inp's
            # first words (restored: the FP8 combine's P2P branch loads row 0 for the slots it masks, times 0) so a
            # mismatch raises on every rank instead of hanging
            self._agree()
            # tail posts an aborted call of another op left parked would block this op's tail queue
            if release_parked(self.device):
                warnings.warn(
                    "MegaMoeOp: a parked SDMA dispatch tail post of an aborted call stays on this device; it holds "
                    "every op's tail queue there (their tail calls give up after 2 s, NaN rows)",
                    stacklevel=2,
                )
            # the small path: its own window; GEMM1's output reuses self.tables.out
            if self._small_cap:
                try:
                    self._small = SmallPath(self, self._small_cap, self._small_coh, rm=self._small_rm)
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

    def _peer_words(self, words: list) -> list:
        """Every rank's i32 ``words`` (:func:`.small.exchange_words` through comb_inp's first words)."""
        return exchange_words(self.comm, self.dev_comm, self.mem.ptr + self.off_comb, words)

    def _no_queues(self, world: int) -> None:
        # cco gives every rank none when ranks ask different counts; the queue switches (options) set the first ask
        if self.dev_comm.lsa_size == world:
            pairs = self._opts.queue_words()
            got = self._peer_words([w for _, w in pairs])
            if len(set(got)) != 1:
                raise ValueError(
                    f"ranks disagree on {disagreement([n for n, _ in pairs], got)} (per rank): they set the SDMA "
                    "queues a peer the op's first device communicator asks, so the communicator got none; set them "
                    "alike on every rank"
                )
        raise RuntimeError(
            "MegaMoeOp needs an SDMA queue per peer but the communicator has none: "
            "build mori with BUILD_CCO_SDMA=ON and set MORI_ENABLE_SDMA=1"
        )

    def _agree(self) -> None:
        """Every rank's alike switches (:meth:`Options.agreement`; ``small``: the resolved capacity) and the state
        they resolve to, through :meth:`_peer_words`; raises on every rank, naming the ones that differ."""
        pairs = self._opts.agreement(small=self._small_cap) + [
            ("the small path's cache scope", self._small_coh),
            ("the pass size (m_max / MM_PASS_MAX / MM_B16_SEND)", self.max_tok),
            ("shared_inter=", int(bool(self.shared_inter))),
        ]
        got = self._peer_words([w for _, w in pairs])
        if len(set(got)) != 1:
            raise ValueError(
                f"ranks disagree on {disagreement([n for n, _ in pairs], got)} (per rank): set them alike on every "
                "rank"
            )

    # --- sizing -------------------------------------------------------------------------------

    @staticmethod
    def window_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, m_max: int,
                         send_slack: float = 4.0, _head_rows: int | None = None, small: int | None = None,
                         shared_inter: int | None = None, comb_rows: str | None = None) -> int:
        """Bytes of the windows the constructor allocates. To size the communicator, use
        :meth:`vmm_bytes_for`, which adds the device communicators' resources. ``small`` (and
        ``MM_SMALL``) as the constructor's; auto counts the small window for every ``m_max`` <= 512 of a
        ``small.LAYOUTS`` shape (at least what the constructor allocates). ``shared_inter`` as the constructor's: the
        small path keeps the shared expert's buffers outside the windows (0 bytes here). ``comb_rows`` (and
        ``MM_COMB_ROWS``) as the constructor's."""
        if m_max < 1 or m_max & (m_max - 1):
            raise ValueError(f"m_max must be a power of two, got {m_max}")
        epr = experts // world_size
        opts = Options.read(small=small, comb_rows=comb_rows)
        b16 = opts.comb_rows == "bf16"
        max_tok = _pass_tok(world_size, max(16, m_max), hidden, topk, epr, b16=b16, b16_send=opts.b16_send)
        head = _default_head_rows(max_tok) if _head_rows is None else int(_head_rows)
        a = _stage1_arena(world_size, max_tok, hidden, topk, epr, head)
        lay, off_comb = _stage2_layout(world_size, max_tok, topk, hidden, send_slack, b16)
        cap = small_window_cap(opts.small, m_max=m_max, world=world_size, epr=epr, hidden=hidden, topk=topk)
        sw = small_window_bytes(cap, world=world_size, epr=epr, topk=topk, hidden=hidden)
        return a.total_bytes + off_comb + lay.slot_cap * lay.row_bytes + sw

    @staticmethod
    def vmm_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, m_max: int,
                      send_slack: float = 4.0, _head_rows: int | None = None, small: int | None = None,
                      shared_inter: int | None = None, comb_rows: str | None = None) -> int:
        """The ``per_rank_vmm`` for ``Communicator.init`` that one instance needs: its windows
        (:meth:`window_bytes_for`) plus its device communicators' resource windows (two; three with
        the decode communication or split calls), the decode and split windows and the rounding of
        each allocation to the VMM granularity. Add the needs of every other operator alive on the
        same communicator."""
        return MegaMoeOp.window_bytes_for(
            world_size, experts=experts, topk=topk, hidden=hidden, m_max=m_max,
            send_slack=send_slack, _head_rows=_head_rows, small=small, shared_inter=shared_inter,
            comb_rows=comb_rows,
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
            # MM_RULE bit 2: weights streamed while an expert averages at most 3/4 of a GEMM1 M tile (read once)
            rows4 = 4 * tokens * self.topk * self.world_size
            nt = self._nt if rows4 <= 3 * self._sort_block_m(tokens) * self.experts else nt
        tn = self._g1_tn if tokens <= self._g1_tn_t else 0
        sh = self._g1_sh if tokens <= self._g1_sh_t and self._sort_block_m(tokens) == 64 else 0
        return (*nt, tn, sh)

    def _g1_kwargs(self, sbm: int, small: tuple = (0, 0, 0, 0)) -> dict:
        kw = dict(
            model_dim=self.hidden, inter_dim=self.inter, expert_offset=self.rank * self.epr,
            sort_block_m=sbm, tile_n=512, tile_k=256, num_waves=8, pipe_weights=True,
            mfma_amajor=True, swizzle_a=True, async_a_copy=True, use_tile_resource=True,
            waves_per_eu_hint=2, b_cache_modifier=0, swiglu_limit=self.swiglu_limit or 0.0,
            num_cu=self.num_cu, ready_first=True, device_arm=True,
            l2_state=self.l2_state.data_ptr(), l2_bmx=self.l2_bmx,
        )
        if self.act != "silu":
            kw.update(act=self.act, swiglu_alpha=self.swiglu_alpha)
        kw.update(_TILE_OPT)
        kw.update(_TILE_OPT_SBM[sbm])
        if sbm == 128:
            # K-half-major k-steps, the next A k-step by LDS DMA, the scheduler round trips before the epilogue
            kw.update(khm=3, kpipe=2, epi_t0=1)
        if kw.get("epi_remat"):
            kw["epi_lean"] = 1
        if self._fx & 7755:  # the GEMM1 phase's bits (1, 2, 8, 64, 512, 1024, 2048, 4096; 4, 128, 256 per call)
            kw["fx_bits"] = self._fx & 7755
        if self._silu_rcp == 2 or (self._silu_rcp and self.act == "silu"):
            kw["silu_rcp"] = 1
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
        """MM_FX bit 4 (and 128, GEMM1 tiles published at once, by the same rule): the prepare without its counting sort (no B1, no ``need``) for a call whose runs
        are one put (``tokens <= _CHUNK_ROWS``): the scheduler then waits for a source's whole run."""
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

    def _key(self, tokens: int, hint: int | None = None, mt: int | None = None) -> tuple:
        """The build a big-path call of ``tokens`` (``max_tokens`` ``hint``; ``mt``: as passed) uses: (rows per GEMM1 M
        tile, ``inv_pipe``, ``pad_skip``, ``no_plan``, ``eager``, ``solo``, ``lay1``, ``cact``, the g1small choices, the
        GEMM2 item, the early workgroups, the sixteenths of GEMM1 they run first, the return merge, the sort tiles a
        return put, the loads-first combine)."""
        solo = bool(self._fx & 256) and tokens <= _SOLO_MAX
        eager = bool(self._fx & 128) and tokens <= _CHUNK_ROWS
        te = max(tokens, mt or 0) if self._g1_mt else tokens
        early, efrac = self._early_for(tokens, te, self._sort_block_m(tokens) == 128 and not eager)
        return (
            self._sort_block_m(tokens), _inv_pipe_for(tokens), _pad_skip_for(tokens),
            self._no_plan_for(tokens) or solo, eager, solo,
            0 < self._lay1_max and tokens <= self._lay1_max  # per call, by this rank's T
            and (self._g2_lay1 or self._g2_for(tokens) == _G2_DEFAULT),
            self._comb_act_for(tokens), self._small_for(tokens), self._g2_for(tokens),
            early, efrac,
            self._rm_for(self.m_max if hint is None else hint),
            self._ct_for(tokens), self._ldf_for(tokens),
        )

    def _early_for(self, tokens: int, te: int, frac_ok: bool) -> tuple:
        """(early workgroups, sixteenths of GEMM1 they run first) of a call of ``tokens`` whose early key is ``te``.
        A span needs the 128-row GEMM1 build with ``epi_t0`` (``frac_ok``); without it the rule by ``tokens``.
        With ``_G1_SPAN_TOP`` a rank below ``te`` and above the layout's value takes the rule by ``te``."""
        for a, b, k, f in self._g1_spans:
            if a <= te <= b:
                if self._g1_top is not None and self._g1_top < tokens < te:
                    break
                if frac_ok:
                    return k * self.num_cu // 256, f
                te = tokens
                break
        return (self._g1_early if te >= self._g1_early_min else 0), 0

    def _small_rm_for(self, hint: int) -> int:
        """MM_RET_MERGE R of a small-path call whose ``max_tokens`` is ``hint`` (0: no merge)."""
        hi = self._rm_max or 1 << 30
        return self._small_rm if self._small_rm_lo <= hint <= hi else 0

    def _rm_for(self, hint: int) -> int:
        """MM_RET_MERGE R of a big-path pass whose ``max_tokens`` is ``hint`` (0: no merge)."""
        lo, hi = self._rm_min, self._rm_max or 1 << 30
        return self._rm if lo <= hint <= hi else 0

    def _ct_for(self, tokens: int) -> int:
        """Sort tiles a return put for a call of ``tokens`` (fp8 rows: ``_CHUNK_TILES_FP8``)."""
        ct, top = self._ct8
        return ct if ct and tokens <= top else self._g2_ct

    def _ldf_for(self, tokens: int) -> bool:
        """Per call: ``_LDF_CALL``'s combine up to its tokens, where every block's inv slots fit its registers."""
        return (
            self._combine_ldf is not None
            and not self._comb_act_for(tokens)
            and tokens <= self._ldf_top
            and -(-tokens // self.comb_blocks) * self.topk <= 2 * WAVE
        )

    def _build(self, key: tuple, x, ids, wts, w) -> _Build:
        sbm, inv_pipe, pad_skip, no_plan, eager, solo, lay1, cact, small, g2, early, efrac, rm, ct, ldc = key
        g2bm, g2bn, g2lr, g2hk = g2
        if g2 != _G2_DEFAULT and (g2bm == sbm or g2hk):
            # a row tile of one sort tile has no padding half to skip; with half_k the half item skips it
            pad_skip = False
        key = (sbm, inv_pipe, pad_skip, no_plan, eager, solo, lay1, cact, small, g2, early, efrac, rm, ct, ldc)
        b = self._builds.get(key)
        if b is not None:
            return b
        kw = self._g1_kwargs(sbm, small)
        if rm:
            kw["ret_merge"] = rm
        if early:
            kw["early_wgs"] = early
        if efrac:
            kw["early_frac"] = efrac
        if g2bm != 256:
            kw["l2_g2bm"] = g2bm
        if no_plan:
            kw["fx_bits"] = kw.get("fx_bits", 0) | 4  # in the kernel name: the no_plan path changed
        if eager:
            kw["fx_bits"] = kw.get("fx_bits", 0) | 128
            kw.pop("epi_t0", None)
        if solo:
            kw["fx_bits"] = kw.get("fx_bits", 0) | 256
        if lay1:
            kw["lay1"] = True
        info1, _ = self._gemm1_args(x, ids, wts, w, kw)
        g2k = _gemm2.compile_gemm2_8wave_sdma(
            K=self.inter, N=self.hidden, experts=self.epr, topk=self.topk, npes=self.world_size,
            max_tok=self.max_tok, recv_cap=self.world_size * self.max_tok, SBM=sbm, rank=self.rank,
            layout=self.layout, chunk_tiles=ct, grid_ctas=self.num_cu,
            comb_bytes=self.comb_bytes, plan_free=True, total_segments=self.total_segments,
            inv_pipe=inv_pipe, pad_skip=pad_skip, a_skip=True, l2_state=self.l2_state.data_ptr(),
            l2_bmx=self.l2_bmx, w2_cm=small[1],
            **({} if g2 == _G2_DEFAULT else dict(block_m=g2bm, block_n=g2bn, epi_lr=g2lr, half_k=g2hk)),
            **(dict(b16_rows=True) if self._b16 else {}),
            **(dict(ret_merge=rm) if rm else {}),
        )
        info2 = _gemm2.BUILT[id(g2k)]
        comb = self._combine_act if cact else (self._combine_ldf if ldc else self._combine)
        launch = _fused.compile_fused(
            info1, info2, _fused.kernel_of(comb), num_cu=self.num_cu,
            l2=dict(state=self.l2_state.data_ptr(), words=self.l2_state.numel()), rank=self.rank,
            fx_tag=(f"_fx{kw.get('fx_bits', 0) | (self._fx & 48)}" if (self._fx or no_plan) else "")
            + (f"_ca{_COMB_ACT}" if cact else "") + ("_ly2" if lay1 else "")
            + (f"_ws{small[0]}{small[1]}n{small[2]}" if any(small) else "") + (f"s{small[3]}" if small[3] else "")
            + (f"_khm{kw['khm']}" if kw.get("khm") else "") + ("_et0" if kw.get("epi_t0") else "") + ("_el" if kw.get("epi_lean") else "")
            + ("_dma" if kw.get("kpipe") == 2 else "")
            + (f"_ldf{self._comb_ldf}" if self._comb_ldf else "")
            + ("" if g2 == _G2_DEFAULT else f"_g2m{g2bm}e{g2lr}h{g2hk}{'p' if pad_skip else ''}")
            + (f"_ew{early}" if early else "") + (f"f{efrac}" if efrac else "") + ("_rcp" if kw.get("silu_rcp") else "")
            + ("_cb16" if self._b16 else "") + (f"_rm{rm}" if rm else "")
            + (f"_ct{ct}" if ct != _CHUNK_TILES else "") + ("_cl" if ldc else ""),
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
                 shared_dense=None) -> torch.Tensor:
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
        capacity; above one pass (``max_tok``), the number of passes. It also picks the return merge
        (``ret_merge``: by ``MM_RET_MERGE_MIN`` / ``_MAX``, on the small path from config SMALL_MERGE_MIN) and
        split calls (from config SPLIT_MIN).

        ``shared_dense``: the layer's dense shared expert as the framework runs it, a callable ``x`` -> bf16
        ``[T, hidden]``, called on ``stream`` (not at ``T = 0``); the op adds its rows to the output (as
        ``routed.add_(shared)``). Pass it on every rank or on none.

        - Routed op: the output is the routed sum plus ``shared_dense(x)`` on every path (small, split, big, several
          passes: called once on all of ``x``), bit for bit what the caller gets adding it after the call. Split calls
          (``split_calls`` / ``MM_SPLIT=1``) take ``max_tokens`` at least the layout's SPLIT_MIN, with or without it.
        - Shared-expert op (``shared_inter``), small path only: a rank whose ``T`` rows take dense kernels the fused
          tiles do not reproduce, or whose ``T`` runs faster as routed + dense (config SH_DENSE_TOKENS), runs the
          routed-only kernel and adds ``shared_dense(x)`` (bit for bit the dense path); without it that rank fuses
          (at K split 1 where the rows are not reproduced, with a warning). With split calls on, a call with
          ``shared_dense`` and ``max_tokens`` at least the layout's shared-mode SPLIT_MIN splits; one without it
          fuses. The choice must be the same on every rank: ranks that differ hang.

        Split calls run as three launches on ``stream``: the dispatch kernel (this rank's rows to the peers on the
        copy engines), ``shared_dense(x)`` while they move, then the bucket's compute kernel, which adds
        ``shared_dense``'s rows to the routed sum (``MM_SPLIT_ADD=0``: the op adds them after it). The outputs are
        bit for bit those of routed + ``shared_dense``."""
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
        # a routed op adds shared_dense on every path; a shared-expert op only where it runs routed-only
        add = None if self.shared_inter else shared_dense
        if hint > self.max_tok:
            self._call_passes(x, topk_weights, topk_ids, w, out_view, st, hint)
            return self._add_dense(out_view, x, add, st)
        if self._small is not None and small_selected(self._small_cap, self.m_max, max_tokens):
            rm = self._small_rm_for(hint) if self._small_rm else 0
            if (
                self._small.split
                and hint >= self._small.split_min
                and (shared_dense is not None or not self.shared_inter)
            ):
                # MM_SPLIT: the rows go out on the copy engines while the shared expert runs
                pk = self._small.split_pack_for(hint)
                self._small.split_launch(x, topk_weights, topk_ids, tokens, st, merge=rm, pack=pk)
                z = None
                if shared_dense is not None and tokens:
                    with torch.cuda.stream(st):
                        z = shared_dense(x)
                # MM_SPLIT_ADD: the compute kernel adds the shared expert's rows (bf16 [tokens, hidden]; none at T 0)
                za = None
                if shared_dense is not None and self._opts.split_add:
                    if z is None:
                        za = out_view
                    elif z.dtype == torch.bfloat16 and z.is_contiguous() and tuple(z.shape) == tuple(out_view.shape):
                        za = z
                self._small(
                    x, topk_weights, topk_ids, tokens, w, out_view.data_ptr(), st, routed_only=True, merge=rm,
                    split=True, pack=pk, add=za,
                )
                if z is not None and za is None:
                    with torch.cuda.stream(st):
                        out_view.add_(z)
                return out_view
            # shared-expert op: a rank whose rows run routed-only (dense_rows) adds shared_dense
            ro = shared_dense is not None and self._small.dense_rows(tokens)
            self._small(
                x, topk_weights, topk_ids, tokens, w, out_view.data_ptr(), st, routed_only=ro, merge=rm,
            )
            return self._add_dense(out_view, x, shared_dense if ro else add, st)
        if self.shared_inter:
            raise ValueError("shared_inter: the shared expert runs on the small path only (max_tokens > m_max?)")
        key = self._key(tokens, hint, max_tokens)
        self.prep.no_plan = key[3]  # read by the GEMM1 build / arguments below
        b = self._build(key, x, topk_ids, topk_weights, w)
        _, args1 = self._gemm1_args(x, topk_ids, topk_weights, w, b.g1_kwargs)
        out_ptr = self.out.data_ptr() if out is None else out.data_ptr()
        args2 = [
            self.tables.out.view(torch.uint8).view(-1), w.w2.view(-1), self.tables.out_scale,
            w.w2_scale.view(-1), fx.Int64(self.p2p_comb.data_ptr()), fx.Int64(self._tabs[key[7]].data_ptr()),
        ]
        _run_compiled(
            b.fused, *args1, *args2, fx.Int64(self.hbar.data_ptr()), fx.Int64(out_ptr | tokens << 48),
            fx.Stream(st.cuda_stream),
        )
        return self._add_dense(out_view, x, add, st)

    def _add_dense(self, out_view, x, shared_dense, st) -> torch.Tensor:
        """``out_view.add_(shared_dense(x))`` on stream ``st`` when given (not at ``T = 0``)."""
        if shared_dense is not None and x.shape[0]:
            with torch.cuda.stream(st):
                out_view.add_(shared_dense(x))
        return out_view

    def _call_passes(self, x, wts, ids, w, out, stream, hint: int) -> torch.Tensor:
        """A call of more tokens than one pass holds (``max_tok``): ``n = ceil(hint / max_tok)`` passes of
        ``ceil(hint / n)`` rows, ``hint`` = ``max_tokens`` (else ``m_max``), so every rank runs the same ``n``."""
        n = -(-hint // self.max_tok)
        step, tokens = -(-hint // n), int(x.shape[0])
        for i in range(n):
            a, b = min(tokens, i * step), min(tokens, (i + 1) * step)
            self(
                x[a:b], wts[a:b], ids[a:b], expert_weights=w, out=out[a:b], stream=stream,
                max_tokens=max(0, min(step, hint - i * step)),
            )
        return out

    def _sort_block_m(self, tokens: int) -> int:
        """Rows per GEMM1 M tile for a call of ``tokens``: :func:`_sort_block_m_for`, but 128 when
        64-row tiles of this instance's capacity do not fit GEMM1's LDS table (a large
        ``m_max``)."""
        sbm = _sort_block_m_for(tokens)
        return 128 if sbm == 64 and not self._sbm64 else sbm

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
            hint = min(self._small_cap, self.m_max)
            hints = [hint]
            if self._small_rm:  # the merging and the other calls' variants
                hints += [self._small_rm_lo - 1, self._rm_max]
            sp = self._small.split
            if sp:  # the split and the other calls' variants, the split calls' with and without packing
                hints.append(self._small.split_min - 1)
                if self._small.split_pack_for(hint):
                    hints.append(self._small.split_pack_min - 1)
            for h in sorted({h for h in hints if h and 1 <= h <= hint}):
                rm = self._small_rm_for(h) if self._small_rm else 0
                calls += [(t, h) for t in self._small.warm_tokens(h, merge=rm)]
                dense_calls += [(t, h) for t in self._small.warm_tokens(h, routed_only=True, merge=rm)]
                if sp and h >= self._small.split_min:
                    # split calls with shared_dense (a fused op's only ones): every bucket's adding variant
                    dense_calls += [(t, h) for t in self._small.warm_tokens(h, merge=rm)]
        if self._small is None or self.m_max > self._small_cap:
            calls += self._big_warm_calls(1 if self._small is None else self._small_cap + 1)
        for tokens, hint in calls:
            x = torch.zeros((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            ids = torch.full((tokens, self.topk), -1, dtype=torch.int32, device=self.device)
            wts = torch.zeros((tokens, self.topk), dtype=torch.float32, device=self.device)
            self(x, wts, ids, expert_weights=w, max_tokens=hint)
        for tokens, h in dense_calls:  # the variants of calls with shared_dense
            x = torch.zeros((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            ids = torch.full((tokens, self.topk), -1, dtype=torch.int32, device=self.device)
            wts = torch.zeros((tokens, self.topk), dtype=torch.float32, device=self.device)
            self(x, wts, ids, expert_weights=w, max_tokens=h, shared_dense=torch.zeros_like)
        torch.cuda.synchronize(self.device)

    def _big_warm_calls(self, lo: int) -> list[tuple[int, int | None]]:
        """One ``(tokens, max_tokens)`` call for each big-path build a call whose ``max_tokens`` is at least ``lo``
        can reach."""
        first: dict[tuple, tuple[int, int | None]] = {}
        top = min(self.m_max, self.max_tok)
        if self._g1_mt:  # early workgroups and the merge key on max_tokens: one call per piece between breakpoints
            bps = {a for a, *_ in self._g1_spans} | {b + 1 for _, b, *_ in self._g1_spans} | {self._g1_early_min}
            if self._rm:
                bps |= {self._rm_min, self._rm_max + 1}
            for tokens in range(1, top + 1):
                s = max(tokens, lo)
                for mt in sorted({e for e in bps | {tokens + 1} if s < e <= top} | ({s} if s <= top else set())):
                    first.setdefault(self._key(tokens, mt, mt), (tokens, mt))
                if self.m_max <= self.max_tok:
                    first.setdefault(self._key(tokens, None, None), (tokens, None))
            return list(first.values())
        hints: list[int | None] = [None]
        if self._rm:  # MM_RET_MERGE_MIN / _MAX: a pass's max_tokens picks the merge; the largest of each range
            hints = sorted({h for h in (top, self._rm_min - 1, self._rm_max) if lo <= h <= top}, reverse=True)
        for h in hints:
            for tokens in range(1, (top if h is None else h) + 1):
                first.setdefault(self._key(tokens, h, h), (tokens, h))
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
            n, h = 2 * self.shared_inter, self.hidden
            for name, t, shape in (("w1", sw.w1, (n, h)), ("w1_scale", sw.w1_scale, (n, h // 32)),
                                   ("w2", sw.w2, (h, n // 2)), ("w2_scale", sw.w2_scale, (h, n // 64))):
                if tuple(t.shape) != shape or t.element_size() != 1 or t.device != self.device:
                    raise ValueError(f"shared.{name} must be a one-byte {shape} on {self.device}, got "
                                     f"{tuple(t.shape)} {t.dtype} on {t.device}")
            want = self._sh_block
            if sw.scale_block != want:
                raise ValueError(f"shared: this layout's dense shared expert takes {_SH_GRID[want]} weight scales, "
                                 f"got {_SH_GRID.get(sw.scale_block, sw.scale_block)} (pass the checkpoint's scales "
                                 "to preshuffle_shared_weights / from_preshuffled)")
            shared = type(sw)(*(t.contiguous().view(torch.uint8) for t in sw[:4]), sw.scale_block)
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
        queue that exists but moves nothing. With ``MORI_MM_DECODE_COMM=engine`` it first releases the
        parked tail posts of every op on the device, so nothing may be in flight there (any op, any stream)."""
        if self.prep is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        a, ws = self.prep.arena, self.world_size
        src = from_gpu_ptr(self.prep.mem.ptr, (64,), torch.uint8)
        dst = from_gpu_ptr(self.prep.mem.ptr + a.off_r, (ws, 64), torch.uint8)
        src.fill_(self.rank + 1)
        dst.zero_()
        torch.cuda.synchronize()
        # a decode tail post an aborted call left parked would hang the probe's quiet: released, else no probe
        parked = release_parked(self.device)
        self.comm.barrier()
        if not parked:
            _run_compiled(
                _build_probe(self.rank, ws), fx.Int64(self.prep.dev_comm.ptr), fx.Int64(self.prep.win.handle),
                fx.Int64(0), fx.Int64(a.off_r), fx.Stream(torch.cuda.current_stream().cuda_stream),
            )
        torch.cuda.synchronize()
        self.comm.barrier()
        if parked:
            raise RuntimeError(
                "mega_moe self-test skipped: a decode tail post of an aborted call stays parked on this rank's "
                "copy-engine queue (see the warning); keep the process alive"
            )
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

    def reset_decode_comm(self) -> bool:
        """After a decode-communication failure (NaN rows): release the device's parked engine posts (every op's
        there) and re-base the small path's SDMA dispatch tail (collective, nothing in flight on the device;
        ``SmallPath.reset_tail``). True: later calls are correct again. False (on every rank; a warning only on
        the ranks whose device holds the post): a post did not finish; calls stay NaN."""
        return self._small.reset_tail() if self._small is not None else True

    def close(self) -> None:
        """Release the windows and their memory. Idempotent; synchronise first if a call may still
        be in flight. With ``MORI_MM_DECODE_COMM=engine`` nothing may be in flight on the device (any op,
        any stream): when this op's tail has an error bit or a post not done, it also releases the parked
        tail posts of every op on the device. The device communicators are left to the communicator."""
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
