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
# SPDX-License-Identifier: Apache-2.0
"""MegaMoE stage1 dispatch on cco SDMA (gfx950): the new prepare.

Stage1 dispatch used to copy every routed row into the destination rank with P2P
stores from producer CUs. Here the sender writes the rows into a local send buffer
``S`` grouped by destination rank and ships each rank's run with SDMA ``put``.

A token goes to a destination rank once, whatever the number of its experts there.
Its row in the run of rank ``d`` sits at the position given by its FIRST expert on
``d`` (the smallest local expert id among the token's top-k)::

    run(d) = [ rows with first expert 0 | rows with first expert 1 | ... ]

So the rows an expert ``e`` needs on ``d`` all lie in the prefix of the run that ends
with the bucket of ``e``: a prefix of the run that has landed is a prefix of experts
that can start. The order inside a bucket is not defined (atomics); the receiver
reads rows through an index table, so it does not matter.

The whole prepare is the front of the fused GEMM1 (``make_prepare_phase``); the receiver
builds its own expert-major layout from the routes the senders staged (``layout_phase``;
there is no other route path).

Phase 1c: the options that measured dead were deleted (stream, big_rest, the route push from
aiter's plan, quant_skip, plan_blocks, layout_blocks, local_first, arrival_order,
sched_layout, sched_cache_need, S1_PRE_AGG) and the proven ones are the only path: own
tokens, routes staged before the quant (stage_first), LDS-swizzled quant stores, split 3, no
acquire at the prepare's barriers B1 / B3. Left as switches: ``no_plan``, ``head_rows``,
``chunk_rows`` / ``early_chunks``, and in the GEMM1 ``ready_first`` / ``fuse_prepare``.
"""

import types
from dataclasses import dataclass

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr
import functools
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import ReductionOp, T

from ._vendor import comm_ops
from ._vendor.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from ._vendor.tensor_shim import ptr_buf_tensor
from ._vendor.dispatch import _wave_inclusive_scan_i32
from ._vendor.quant import (
    _FP8_E4M3_INV_MAX_POS_BITS,
    GROUP,
)

PREP_BLOCK = 512
PREP_WAVES = PREP_BLOCK // 64
#: Row stores go through to memory (sc0|sc1), so retiring them is the release the copy
#: engine needs; see ``gemm2_8wave.SEND_CM`` in example 11.
SEND_CM = 1 | 16
BAR_STRIDE = 32  # ints per tree_barrier counter: one 128 B cache line
BAR_GROUP = 32  # blocks per tree_barrier group
#: ``trace`` stamps per prepare block: [0] start, [1] counts done (B1 passed), [2] plan done,
#: [3] end, [4] staging start, [5] staging end, [6] quant pass 1 done (B3 reached), [7] need
#: stores done, [8] B3 passed, [9] spare.
PREP_SLOTS = 10

#: Bump when ``layout_phase`` / ``prepare_phase`` (or anything else a kernel calls through a
#: module-level helper) changes: FlyDSL's cache key sees the kernel's own source and closure
#: scalars, not the source of the helpers it calls, so this goes into the kernel names.
PHASES_VER = 11


def memrealtime():
    """The 100 MHz wall clock (``s_memrealtime``), read through inline asm with a side effect:
    as an intrinsic two reads are one expression and get merged. For ``trace``."""
    return fx.Int64(
        _llvm.InlineAsmOp(
            T.i64,
            [],
            "s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
            "=s",
            has_side_effects=True,
        ).res
    )


def memtime():
    """The shader-clock counter (``s_memtime``): with ``memrealtime`` over the same span it gives
    the average core clock. For ``trace``."""
    return fx.Int64(
        _llvm.InlineAsmOp(
            T.i64,
            [],
            "s_memtime $0\ns_waitcnt lgkmcnt(0)",
            "=s",
            has_side_effects=True,
        ).res
    )


def _align16(n):
    return (n + 15) // 16 * 16


def _align128(n):
    return (n + 127) // 128 * 128


@dataclass(frozen=True)
class Arena:
    """Byte offsets inside the cco window ``[ S | R ]``; identical on every rank.

    A row is ``K`` fp8 bytes then ``K / 32`` e8m0 scales, so one contiguous put carries
    whole rows. ``S`` holds the rows I send, run ``d`` at ``S[d * cap]``; ``R`` the rows I
    receive, run ``s`` at ``R[s * cap]``, where ``cap`` rows are reserved for each pair:
    a token goes to a rank once, so ``cap = max_tok_per_rank`` is the worst case and a
    sender can write at a static offset with no handshake.
    """

    npes: int
    cap: int
    hidden: int
    chunk_rows: int
    topk: int
    experts_per_rank: int
    #: chunks of each run that ``prepare`` puts itself; the GEMM1 comm workgroup puts the rest
    early_chunks: int = 1
    #: rows of the FIRST chunk of every run (0 = off: every chunk is ``chunk_rows``). A small
    #: head lets ``prepare`` post chunk 0 sooner -- quant pass 1 only has to cover ``head_rows``
    #: + ``(early_chunks - 1) * chunk_rows`` rows -- without making every later chunk small
    #: (which would cost more puts, signals and per-tile gate checks in GEMM1).
    head_rows: int = 0

    @property
    def early_rows(self):
        """Rows ``prepare`` itself puts, i.e. the rows quant pass 1 must have quantised."""
        if self.head_rows > 0:
            return self.head_rows + (self.early_chunks - 1) * self.chunk_rows
        return self.early_chunks * self.chunk_rows

    def host_chunks(self, rows):
        """Puts a run of ``rows`` rows is cut into (host side; mirrors ``chunks_for_rows``)."""
        rows = int(rows)
        H, CR = self.head_rows, self.chunk_rows
        if H <= 0:
            return -(-rows // CR)
        if rows <= 0:
            return 0
        return 1 + max(0, -(-(rows - H) // CR))

    @property
    def max_chunks(self):
        return self.host_chunks(self.cap)

    @property
    def row_bytes(self):
        return _align16(self.hidden + self.hidden // GROUP)

    @property
    def n_rows(self):
        return self.npes * self.cap

    @property
    def off_s(self):
        return 0

    @property
    def off_r(self):
        return self.n_rows * self.row_bytes

    @property
    def max_routes(self):
        """Expert-major rows a rank can receive, at most: one per (source token, k), plus the
        padding that rounds each expert's section up to a multiple of the sort block (<= 128).
        """
        return self.n_rows * self.topk + self.experts_per_rank * 128

    @property
    def stage_routes(self):
        """Routes one source can send me in one call, at most (every k of every token)."""
        return self.cap * self.topk

    @property
    def off_rowmap(self):
        """``rowmap[r]``: the row that expert-major row ``r`` reads, counted from the start of
        ``S``: ``S`` rows are ``[0, n_rows)`` and ``R`` rows ``[n_rows, 2 * n_rows)``. My own
        run is read from ``S`` in place. Filled by the receiver's layout (``layout_phase``).
        """
        return self.off_r + self.n_rows * self.row_bytes

    @property
    def off_wts(self):
        """``wts[r]``: the routing weight of row ``r`` (f32 bits). Unused since the route push
        went (the layout writes aiter's ``wts_em``); kept so the window layout is phase 1b's.
        """
        return self.off_rowmap + _align128(self.max_routes * 4)

    @property
    def off_srcmap(self):
        """``srcmap[r]``: ``(source rank * max_tok + token) | k << 24`` of row ``r``. Unused, like
        ``off_wts`` (the layout writes aiter's ``srcmap_em``)."""
        return self.off_wts + _align128(self.max_routes * 4)

    @property
    def off_need(self):
        """``need[s * epr + e]``: chunks of source ``s``'s run for me that have to have landed
        before my expert ``e`` can start (its prefix ``cum`` in chunks). Filled by the sender.
        """
        return self.off_srcmap + _align128(self.max_routes * 4)

    @property
    def off_flags(self):
        """``flags[s]``: source ``s``'s running total of ``epr`` per call, bumped once its routes
        are staged here."""
        return self.off_need + _align128(self.npes * self.experts_per_rank * 4)

    @property
    def off_stage(self):
        """``stage[s * stage_routes + j]``, 4 i32 per route j that source ``s`` sent me, in its
        own order: (local expert, rowmap value, weight bits, srcmap). The receiver builds the
        expert-major layout from these itself (``layout_phase``)."""
        return self.off_flags + _align128(self.npes * 4)

    @property
    def off_scount(self):
        """``scount[s]``: routes source ``s`` sent me this call."""
        return self.off_stage + self.npes * self.stage_routes * 16

    @property
    def off_landoff(self):
        """F2: ``landoff[p]``: where my GEMM2 rows for token owner ``p`` land in ``p``'s stage2 ``R``, i.e. the
        routes ``p`` sends the ranks below me other than ``p``. Written by ``p`` with ``scount``, before the flag.
        """
        return self.off_scount + _align128(self.npes * 4)

    @property
    def off_nchunks(self):
        """F2-A2: ``nchunks[s]``: the chunks source ``s`` puts here this call (its run's puts), published with
        ``scount``; the layout adds them to ``expected`` (the device-side ``arm``)."""
        return self.off_landoff + _align128(self.npes * 4)

    @property
    def phys_cnt_stride(self):
        """Byte stride of one ring slot in ``off_phys_cnt`` (128 B aligned)."""
        return _align128(self.experts_per_rank * 4)

    @property
    def off_phys_cnt(self):
        """4-slot symmetric ring buffer of exact global received rows per local physical expert.
        Written in ``layout_phase`` before ``combine``'s global barrier; read across peers via xGMI
        by ``compile_route_state_update`` with zero extra barrier and zero NCCL all_reduce."""
        return self.off_nchunks + _align128(self.npes * 4)

    @property
    def total_bytes(self):
        return self.off_phys_cnt + 4 * self.phys_cnt_stride

    def check(self):
        # The quant kernel addresses S through one 32-bit buffer-resource offset.
        if self.n_rows * self.row_bytes >= 1 << 32:
            raise ValueError("S exceeds the 4 GiB buffer-resource range")
        if self.hidden % 256 or self.chunk_rows <= 0 or self.early_chunks < 1:
            raise ValueError(
                "hidden must be a multiple of 256, chunk_rows and early_chunks positive"
            )
        # A chunk has to start on a 128 B cache line (rows are a multiple of 16 B apart): then
        # the line at its first row holds no byte of the chunk before it, so a row that has
        # landed can be read while the next chunk has not -- no stale line of that one is
        # pulled into L2 on the way.
        if self.chunk_rows * self.row_bytes % 128:
            raise ValueError(f"chunk_rows={self.chunk_rows} must be a multiple of 8")
        if self.head_rows:
            if self.head_rows < 0 or self.head_rows * self.row_bytes % 128:
                raise ValueError(
                    f"head_rows={self.head_rows} must be positive and a multiple of 8"
                )


@comm_ops.traced
def tree_barrier(bar_addr, nblocks, tid, bid, *, release=True, acquire=True):
    """All blocks of a resident grid rendezvous with two levels of small atomics.

    Blocks are grouped ``BAR_GROUP`` to a counter; the last block of a group bumps a top
    counter; everyone polls only the top one. Counters are never reset: a group's counter
    advances by its size per launch, so the launch number is ``old // size``. The counters are
    64-bit (an i32 one would wrap after ~2^26 launches and break the launch number). Each counter
    sits on its own cache line. (``tree_barrier`` of example 11's plan kernel.)
    """
    group = bid // fx.Int32(BAR_GROUP)
    n_groups = (nblocks + fx.Int32(BAR_GROUP - 1)) // fx.Int32(BAR_GROUP)
    size = nblocks - group * fx.Int32(BAR_GROUP)
    size = (size < fx.Int32(BAR_GROUP)).select(size, fx.Int32(BAR_GROUP))
    rocdl.s_waitcnt(0)
    fx.barrier()
    if tid == fx.Int32(0):
        # ``release``: a whole-L2 writeback (``buffer_wbl2 sc1`` on gfx950), needed only when
        # what this barrier publishes was written with PLAIN stores -- each XCD has its own L2.
        # Atomics are already at the coherence point and write-through stores are already in
        # memory, so those barriers pass ``release=False``.
        if const_expr(release):
            comm_ops.fence_agent_release()
        size64 = fx.Int64(size)
        old = fx.Int64(
            comm_ops.atomic_add_agent(
                bar_addr + fx.Int64(group) * fx.Int64(BAR_STRIDE * 4), fx.Int64(1)
            )
        )
        launch = old // size64
        if old - launch * size64 == size64 - fx.Int64(1):
            comm_ops.atomic_add_agent(
                bar_addr + fx.Int64(n_groups) * fx.Int64(BAR_STRIDE * 4), fx.Int64(1)
            )
        comm_ops.spin_until_ge_i64_agent(
            bar_addr + fx.Int64(n_groups) * fx.Int64(BAR_STRIDE * 4),
            (launch + fx.Int64(1)) * fx.Int64(n_groups),
        )
        if const_expr(acquire):
            comm_ops.fence_agent_acquire()
    fx.barrier()


def _uniform_i64(v):
    """A wave-uniform i64 into SGPRs (``readfirstlane`` of both halves), for a buffer resource."""
    v = fx.Int64(v)
    lo = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v & fx.Int64(0xFFFFFFFF))))
    hi = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v >> fx.Int64(32))))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _load_group(x_rsrc, in_dword):
    """The bf16 of one 32-value group: 4 loads of 16 bytes (issued, not waited for)."""
    return [
        buffer_load(x_rsrc, in_dword + fx.Int32(chunk * 4), vec_width=4, dtype=T.i32)
        for chunk in range_constexpr(GROUP // 8)
    ]


def _quantize_group(x_rsrc, in_dword, raws=None):
    """One 32-value group of a bf16 row -> its e8m0 scale and its 32 fp8 values (8 i32 words).

    The numbers of ``quant.emit_per_1x32_mx_fp8_group``. The row is quantised ONCE and then
    stored to every rank that gets it (``_store_round``). ``raws``: the group's loads, issued
    earlier (``_load_group``), so several groups' loads can be in flight together.
    """
    if raws is None:
        raws = _load_group(x_rsrc, in_dword)
    act = []
    local_max = fx.Float32(1e-10)
    for chunk in range_constexpr(GROUP // 8):
        values = fx.Vector(raws[chunk]).bitcast(fx.BFloat16).to(fx.Float32)
        local_max = local_max.maximumf(fmath.absf(values).reduce(ReductionOp.MAX))
        for elem in range_constexpr(8):
            act.append(values[elem])
    working = (
        local_max * fx.Int32(_FP8_E4M3_INV_MAX_POS_BITS).bitcast(fx.Float32)
    ).bitcast(fx.Int32)
    mantissa = working & fx.Int32(0x7FFFFF)
    biased_exp = (working >> fx.Int32(23)) & fx.Int32(0xFF)
    e8m0 = (mantissa != fx.Int32(0)).select(biased_exp + fx.Int32(1), biased_exp)
    e8m0 = (e8m0 > fx.Int32(255)).select(fx.Int32(255), e8m0)
    quant_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
    scaled = [act[k] * quant_scale for k in range_constexpr(GROUP)]
    words = []
    for word in range_constexpr(8):
        base = word * 4
        packed = rocdl.cvt_pk_fp8_f32(
            T.i32, scaled[base], scaled[base + 1], fx.Int32(0), 0
        )
        packed = rocdl.cvt_pk_fp8_f32(
            T.i32, scaled[base + 2], scaled[base + 3], packed, 1
        )
        words.append(packed)
    return e8m0, words


#: The quant's LDS staging for ONE round of 64 consecutive groups of one wave --
#: 64 lanes x 32 payload bytes, then 64 lanes x one dword holding the lane's e8m0 scale.
QLS_PAY = 64 * GROUP  # 2048 B
QLS_STRIDE = QLS_PAY + 64 * 4  # + 256 B of scale dwords = 2304 B per wave


def _stage_round_lds(lds_pay, lds_sc, lane, e8m0, words):
    """First half of the quant store swizzle: lane ``L`` writes the 32 quantised bytes
    of ITS group at ``lds_pay + L * 32`` and its e8m0 scale (zero-extended to a dword) at
    ``lds_sc + L * 4``. The wave then holds, in destination order, the 2048 payload bytes and
    the 64 scale bytes of one round of 64 consecutive groups.

    Only ``store_i32_lds`` / ``load_i32_lds`` are used (the only LDS primitives aiter's
    ``communication_ops_utils`` exposes): 8 ``ds_write_b32`` here and 8 ``ds_read_b32`` in
    ``_read_round_lds`` per group. LLVM merges the consecutive ones where it can prove the
    alignment; even unmerged this is LDS traffic traded for whole-line window writes.
    """
    at = lds_pay + fx.Int64(lane) * fx.Int64(GROUP)
    for i in range_constexpr(8):
        comm_ops.store_i32_lds(at + fx.Int64(i * 4), words[i])
    comm_ops.store_i32_lds(lds_sc + fx.Int64(lane) * fx.Int64(4), e8m0)


def _read_round_lds(lds_pay, lds_sc, lane):
    """Second half of the swizzle: lane ``L`` takes bytes ``[L*16, L*16+16)`` of each
    1024-byte half of the staged round, so ONE store instruction of the wave covers 1024
    CONTIGUOUS destination bytes instead of 64 half-line pieces 32 bytes apart. Lanes ``L < 16``
    also take the 4 scale bytes ``[4L, 4L+4)`` packed into one dword (lanes >= 16 read lane 0's
    slot: the 16-byte read of lane 16 would be past this wave's scale region)."""
    pieces = []
    for half in range_constexpr(2):
        at = lds_pay + fx.Int64(half * 1024) + fx.Int64(lane) * fx.Int64(16)
        pieces.append(
            fx.Vector.from_elements(
                [
                    fx.Int32(comm_ops.load_i32_lds(at + fx.Int64(i * 4)))
                    for i in range_constexpr(4)
                ],
                fx.Int32,
            )
        )
    sc_lane = (lane < fx.Int32(16)).select(lane, fx.Int32(0))
    at = lds_sc + fx.Int64(sc_lane) * fx.Int64(16)
    sc = fx.Int32(0)
    for i in range_constexpr(4):
        b = fx.Int32(comm_ops.load_i32_lds(at + fx.Int64(i * 4))) & fx.Int32(0xFF)
        sc = sc | (b << fx.Int32(8 * i))
    return pieces, sc


@comm_ops.traced
def _store_round(s_rsrc, pieces, sc, lane, out_byte, scale_byte, avail):
    """Store one swizzled round into ``S``, written through (``SEND_CM``).

    Traced (``comm_ops.traced``) like ``tree_barrier``: it is a module-level helper with device
    ``if`` statements, which only work through FlyDSL's AST rewriter.

    Two 16-byte stores per lane, each wave-instruction covering 1024 contiguous bytes, plus one
    dword of 4 e8m0 scales from lanes ``< 16`` (64 contiguous scale bytes in one instruction
    instead of 64 single-byte stores).

    ALIGNMENT: the bytes are identical to the old register store's (lane ``L`` wrote its own
    group as two 16-byte pieces 32 bytes apart), only the lane -> address mapping changes. The destination base is ``s_row = (d * cap + pos) * row_bytes`` and
    ``row_bytes = hidden + hidden / 32`` (5280 for flash) is NOT a multiple of 128, so a row --
    and hence this round -- may start anywhere inside a 128 B line. The win is that the stores
    are CONTIGUOUS: a wave now writes 1024 bytes per instruction, i.e. 7 whole lines plus the
    two partial end lines, instead of covering only half of each of 16 lines. Do NOT read this
    as full-line alignment; only a ``row_bytes`` that is a multiple of 128 would give that.

    ``avail`` = groups of this round that are inside the row. ``groups = hidden / 32`` and the
    round base are both multiples of 8, so ``avail`` is too: a 16-byte piece (half a group) and
    a 4-scale dword are each wholly in or wholly out, never split.
    """
    for half in range_constexpr(2):
        if (fx.Int32(half * 64) + lane) < avail * fx.Int32(2):
            buffer_store(
                pieces[half],
                s_rsrc,
                out_byte + fx.Int32(half * 1024) + lane * fx.Int32(16),
                cache_modifier=SEND_CM,
                offset_is_bytes=True,
            )
    if (lane < fx.Int32(16)) & (lane * fx.Int32(4) < avail):
        buffer_store(
            sc,
            s_rsrc,
            scale_byte + lane * fx.Int32(4),
            cache_modifier=SEND_CM,
            offset_is_bytes=True,
        )


def chunks_for_rows(n, arena):
    """Device expression: the puts a run of ``n`` rows is cut into.

    Uniform chunking is ``ceil(n / CR)``; with a ``head_rows`` head it is 1 put for the head
    plus ``ceil((n - H) / CR)`` for the rest (and 0 for an empty run)."""
    CR, H = arena.chunk_rows, arena.head_rows
    if const_expr(H <= 0):
        return (n + fx.Int32(CR - 1)) // fx.Int32(CR)
    rest = n - fx.Int32(H)
    more = (rest > fx.Int32(0)).select(
        (rest + fx.Int32(CR - 1)) // fx.Int32(CR), fx.Int32(0)
    )
    return (n > fx.Int32(0)).select(fx.Int32(1) + more, fx.Int32(0))


def put_chunk(sdma, win, peer, c, n, *, rank, arena, cco):
    """Put chunk ``c`` of my run for ``peer`` (``n`` rows in all) into the same place of its
    ``R``, with a remote signal: the peer's copy engine bumps a counter on the peer when the
    bytes are there.

    Chunk ``c`` covers ``[c * CR, (c + 1) * CR)`` clipped to ``n``, or, with a ``head_rows``
    head H, ``[0, H)`` for ``c == 0`` and ``[H + (c - 1) * CR, H + c * CR)`` after it.
    """
    rb, cap, CR = arena.row_bytes, arena.cap, arena.chunk_rows
    if const_expr(arena.head_rows > 0):
        H = arena.head_rows
        head = c == fx.Int32(0)
        lo = head.select(fx.Int32(0), fx.Int32(H) + (c - fx.Int32(1)) * fx.Int32(CR))
        end = head.select(fx.Int32(H), fx.Int32(H) + c * fx.Int32(CR))
    else:
        lo = c * fx.Int32(CR)
        end = lo + fx.Int32(CR)
    hi = (end < n).select(end, n)
    sdma.put(
        peer,
        win,
        fx.Int64(arena.off_r + rank * cap * rb) + fx.Int64(lo) * fx.Int64(rb),
        win,
        fx.Int64(arena.off_s)
        + (fx.Int64(peer) * fx.Int64(cap) + fx.Int64(lo)) * fx.Int64(rb),
        fx.Int64(hi - lo) * fx.Int64(rb),
        0,
        coop=cco.CoopScope.THREAD,
        local_signal=False,
        remote_signal=True,
    )


@comm_ops.traced
def post_rest_chunks(sdma, win, wave, lane, cnt, *, rank, arena, cco):
    """Comm wave ``wave``, which serves peer ``wave``: put the chunks of my run for it that
    ``prepare`` did not (every one but the first ``early_chunks``). All rows are in ``S`` already, because
    ``prepare`` has finished, so nothing is waited for: the puts are posted back to back and
    the copy engine moves them while the GEMM computes. Used by the comm workgroup of ``gemm1``.
    """
    if (wave < fx.Int32(arena.npes)) & (wave != fx.Int32(rank)):
        n = cnt[wave]
        n_chunks = chunks_for_rows(n, arena)
        for c in range(fx.Int32(arena.early_chunks), n_chunks, fx.Int32(1)):
            if lane == fx.Int32(0):
                put_chunk(
                    sdma, win, wave, fx.Int32(c), n, rank=rank, arena=arena, cco=cco
                )


def make_prepare_phase(
    *,
    rank,
    arena,
    epr,
    quant_blocks,
    trace=False,
    split=3,
    unroll=1,
    prep_block=PREP_BLOCK,
    fused=False,
    no_plan=False,
    route_lut_slots=0,
):
    """The prepare as code a resident kernel can run: returns ``(prepare_phase, cfg)``.
    The fused GEMM1 (``gemm1``, ``fuse_prepare``) calls it at its front.

    Workgroup 0 is the comm workgroup, the other ``quant_blocks`` quantise; every workgroup
    first takes part in the plan, and the grid is resident (one block per CU), so the phases
    are separated by grid barriers (``tree_barrier``).

    **Own tokens.** The workers deal the tokens out ROUND ROBIN (worker ``w`` takes tokens ``w,
    w + NW, w + 2 NW, ...``, ``NW = quant_blocks``; block 0 takes none), and a block counts,
    places, quantises and stages exactly the tokens it placed, so it reads ``rowpos`` only from
    its own stores and the plan needs no grid barrier after the placement. (Not in runs of
    ``PB``: a batch of a few thousand tokens would then land on the first few blocks and leave
    the rest idle.)

    **Plan.** A token's position in the run of destination ``d`` is set by its first expert
    there, so the run is a counting sort by ``(d, first expert)`` = by one of the ``E`` global
    experts ``g``:

    1. each block counts its tokens per ``g`` in LDS and adds them to ``hist[g]``; the atomic's
       old value is the block's share of ``g`` (the rows the blocks before it in the atomics'
       order took);  grid barrier B1
    2. every block turns ``hist`` into per-``g`` bases and keeps ``cum`` (the rows with first
       expert ``<= e``) in its own LDS (block 0 also stores ``cum`` and ``cnt[d]``);
    3. each token takes a slot of its block's share with an LDS atomic and stores
       ``rowpos[t, d]`` and ``row_tok[d, pos]``, and goes into the LDS list of quant pass 1
       (a row in an early chunk of another rank's run) or pass 2 with its rows;  block barrier.

    The order inside a ``g`` is the atomics' (not defined). ``hist`` / ``cursor`` are zeroed
    by block 0 after the rendezvous B3 that follows the first quant pass, the first point at
    which every block is known to be done with them.

    ``no_plan``: no counting sort. A block reserves its rows of run ``d`` with ONE agent atomic
    on ``cursor[d * epr]`` and places its tokens there in any order; there is no global
    histogram, no prefix sum and no grid rendezvous B1. The price: an expert's rows are no
    longer a landed PREFIX of the run, so no ``need`` is written and the GEMM1 gate (or
    scheduler) has to wait for ALL of a source's chunks (``expected``) -- which is free when a
    run is one put anyway (small batch: ``0.55 * bs <= early_chunks * chunk_rows`` at EP8/top-6).

    **Route staging** (before the quant, so the destination's layout runs while I still
    quantise): every route ``(token, k)`` of mine goes, in no particular order, to a staging
    area of its destination, partitioned by source: ``stage[rank * stage_routes + j]`` =
    (local expert, rowmap value, weight bits, srcmap). A destination's slots are reserved per
    block (LDS counts, one atomic per block on ``cursor[E + dst]``); the block sorts its routes
    by destination in LDS and writes each destination's slots with one 16-byte write-through
    store per route (a wave covers up to 1 KB of consecutive bytes). Then ``need[rank * epr +
    e]`` on every destination: the chunks of my run for it that its expert ``e`` has to wait
    for (``cum``, in chunks). The last block to finish writes ``scount[rank]`` on every
    destination and bumps its ``flags[rank]`` by ``epr`` (the running total
    ``Stage1SdmaPrepare.arm`` expects). The receiver turns the staged routes into the
    expert-major layout itself (``layout_phase``), so no rank needs another rank's counts.

    **Quantise and put.** A quant WAVE takes one TOKEN at a time (``SPLIT`` waves share it, each
    a slice of its groups): the bf16 row is read and quantised once and the result stored to
    its row in every run it is in (a token goes to ~4.6 ranks on average, so the bf16 is read
    once instead of ~4.6 times). A first pass takes the tokens that have a row in an early chunk
    of another rank's run, so those chunks are complete first; a second pass takes the rest.
    Each pass walks only its own tokens, from the list the plan dealt them into.

    The quantised bytes go to ``S`` through an LDS swizzle: a wave stages its round of 64 groups
    in LDS (``_stage_round_lds``) and reads it back so that lane ``L`` takes 16 CONTIGUOUS bytes
    (``_read_round_lds``): one store instruction of the wave covers 1024 contiguous bytes of
    the uncached (``SEND_CM`` write-through) window (``_store_round``), and the 64 e8m0 scale
    bytes are one instruction too, 4 packed into a dword (ROCm/mori#904 measured the old
    half-line pattern at 0.26 ms and 0.083 ms after the same fix). Cost: ``QLS_STRIDE`` = 2304
    LDS bytes per wave (one round, reused round after round; the reuse is why there is a
    ``wait_lds_wave`` after the reads as well as after the writes).

    The grid rendezvous B3 after the first pass makes every early row visible, and comm wave
    ``p`` (one per peer, ``npes <= 8``) then posts the puts of run ``p``'s early chunks with a
    remote signal (``put_chunk``), with nothing to check. The second quant pass runs after
    that rendezvous, so it does not delay the first puts. **Those are the only puts prepare
    posts**: the other chunks are put by the GEMM1 kernel's comm workgroup
    (``post_rest_chunks``), off prepare's critical path. The put names a fixed place in the
    peer's ``R``; nothing is waited for on the receiver.

    ``fused``: the kernel goes on to the layout and the GEMM, so the comm workgroup must not
    put the REST chunks until every worker has quantised its rows. Each worker ends by adding 1
    to ``qdone`` (one-way: it does not wait for the others); ``prepare_phase`` returns the
    value of ``qdone`` that comm read BEFORE the first grid barrier -- no worker can have
    arrived by then, since they all need comm at that barrier -- and comm waits for
    ``q0 + quant_blocks``.

    Counters ``hist`` and ``cursor`` start at zero and are left at zero; the barrier counters
    ``bar`` are never reset.
    """
    import mori.cco.device.flydsl as cco

    npes, cap, hidden, topk = arena.npes, arena.cap, arena.hidden, arena.topk
    arena.check()
    # FlyDSL's cache key holds a closure's scalars only, not ``arena``: its repr has to be one,
    # or a kernel compiled for another arena (chunk_rows, early_chunks, ...) is reused.
    ARENA_KEY = repr(arena)
    rb = arena.row_bytes
    groups = hidden // GROUP
    # Quant work item = (token, slice): ``SPLIT`` waves share a token, each ``RPS`` rounds of 64
    # groups of it; a wave takes ``UNROLL`` items at a time (all their loads before any store).
    group_rounds = (groups + 63) // 64
    SPLIT = max(1, min(int(split), group_rounds))
    RPS = (group_rounds + SPLIT - 1) // SPLIT
    UNROLL = max(1, int(unroll))
    # Threads per block of this build: the grid is resident (one block per CU), so this is also
    # how many waves a CU gets for the quant. ``PREP_BLOCK`` = 8 waves leaves a SIMD 2 waves.
    PB = int(prep_block)
    PW = PB // 64
    if npes > PW:
        raise ValueError(f"one comm wave per peer needs npes <= {PW} waves")
    NOPLAN = int(no_plan)
    RLUT_SLOTS = int(route_lut_slots)
    if RLUT_SLOTS < 0 or (RLUT_SLOTS and (RLUT_SLOTS & (RLUT_SLOTS - 1))):
        raise ValueError(f"route_lut_slots must be 0 or a power of two, got {RLUT_SLOTS}")
    if RLUT_SLOTS and trace:
        raise ValueError("cannot enable prepare trace and route_lut_slots simultaneously")
    E = npes * epr
    NW = quant_blocks  # the blocks that own tokens (every worker)
    nblocks = quant_blocks + 1
    n_bar_groups = (nblocks + BAR_GROUP - 1) // BAR_GROUP
    # the barrier counters, in bytes: B1 at 0, B3 at ``bar3_off`` (the middle slot belonged to a
    # grid barrier B2 after the placement, which owning the tokens removed)
    bar2_off = (n_bar_groups + 1) * BAR_STRIDE * 4
    bar3_off = 2 * bar2_off
    # per-block counts | per-expert bases | per-block cursors | ``cum``
    lds_bytes = 4 * E * 4
    # the quant store swizzle: one round of 64 groups per WAVE (2048 payload + 256 scale bytes),
    # reused round after round. Sizing it from the groups a wave owns in one go (RPS * 64 * 32 B)
    # would cost RPS times as much for nothing: a round is swizzled, read back into registers,
    # and stored to every destination before the next round reuses the LDS.
    LDS_QLS = _align16(lds_bytes)
    lds_bytes = LDS_QLS + PW * QLS_STRIDE
    if lds_bytes > 64 * 1024:
        raise ValueError(
            f"quant store swizzle: {PW} waves x {QLS_STRIDE} B of staging plus {LDS_QLS} B of "
            f"plan LDS is {lds_bytes} bytes, over the 64 KiB workgroup limit; use a smaller "
            f"prep_block"
        )
    # LDS behind the swizzle (bytes from ``L``): the pass lists [n_early, n_late] | the block's tokens, the early
    # list from the front and the late one from the back | rows[q * npes + d]; then the route staging's
    # per-destination offsets | the block's route entries, destination-major (16 B each)
    # with a plan, its reservation is the return value of its ``hist`` atomic (no ``cursor`` round)
    PL = not NOPLAN
    NQMAX = (cap + NW - 1) // NW  # the most tokens a worker owns
    LQ_CNT = _align16(lds_bytes)
    LQ_LIST = LQ_CNT + 16
    LQ_ROWS = LQ_LIST + _align16(NQMAX * 4)
    LS_OFF = LQ_ROWS + _align16(NQMAX * npes * 4)
    LS_ENT = LS_OFF + _align16(npes * 4)
    lds_bytes = LS_ENT + NQMAX * topk * 16
    if lds_bytes > 64 * 1024:
        raise ValueError(
            f"prepare LDS is {lds_bytes} bytes (pass lists and route staging included), over the 64 KiB "
            f"workgroup limit; use more quant blocks"
        )
    STAGE_CUR = E  # the route staging's per-destination route cursors: cursor[E + d]
    n_done_groups = (NW + BAR_GROUP - 1) // BAR_GROUP
    DONE_TOP = n_done_groups  # the top counter sits past the per-group ones

    # the LDS bytes ``prepare_phase`` uses, at the address ``L`` it is given
    cfg = types.SimpleNamespace(
        SPLIT=SPLIT,
        UNROLL=UNROLL,
        PB=PB,
        nblocks=nblocks,
        lds_bytes=lds_bytes,
        ARENA_KEY=ARENA_KEY,
        NW=NW,
        NOPLAN=NOPLAN,
    )

    # fmt: off
    @comm_ops.traced
    def prepare_phase(*, tid, bid, tokens, arg_ids, arg_x, arg_row_tok, arg_rowpos, arg_cnt,
                      arg_cum, arg_hist, arg_cursor, arg_bar, arg_s, arg_dev_comm, arg_win,
                      arg_wts, arg_trace, arg_done, arg_qdone, L, arm=None):
    # fmt: on
        _ = ARENA_KEY
        wave = tid // fx.Int32(64)
        lane = tid % fx.Int32(64)
        if const_expr(arm is not None):
            # F2-A2: ``Stage1SdmaPrepare.arm`` on the device (block 0, before the first rendezvous, whose
            # release publishes it): sig_base = the totals so far, the route flags' totals + epr, the
            # scheduler's counters zeroed. The chunk totals are added by the layout, from the counts the
            # sources publish (``off_nchunks``). ``arm`` = (sig_base, expected, sched, xcd zero base or -1).
            # Write-through stores: other XCDs' workers take tickets with atomics at the coherence point and
            # the layout reads the route totals from memory; a plain store would sit in this XCD's L2.
            a_sig, a_exp, a_sch, a_xb = arm
            if bid == fx.Int32(0):
                if tid < fx.Int32(npes):
                    ex_t = ptr_buf_tensor(a_exp, fx.Int32)
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(a_sig) + fx.Int64(tid) * fx.Int64(4), fx.Int32(ex_t[tid]))
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(a_exp) + fx.Int64(fx.Int32(npes) + tid) * fx.Int64(4),
                        fx.Int32(ex_t[fx.Int32(npes) + tid]) + fx.Int32(epr))
                if tid < fx.Int32(SCH_ZERO):
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(a_sch) + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
                if const_expr(a_xb >= 0):
                    if tid < fx.Int32(SCH_XZERO):
                        comm_ops.store_i32_global_system_monotonic(
                            fx.Int64(a_sch) + fx.Int64(fx.Int32(a_xb) + tid) * fx.Int64(4), fx.Int32(0))

        trace_buf = ptr_buf_tensor(arg_trace, fx.Int64)
        lut_buf = ptr_buf_tensor(arg_trace, fx.Int32)

        def resolve_id(lid, tok):
            if const_expr(RLUT_SLOTS > 0):
                safe_lid = (lid >= fx.Int32(0)).select(lid, fx.Int32(0))
                # Deterministic per-(token, rank) hash into [0, RLUT_SLOTS - 1];
                # identical across plan (firsts), count, and write passes.
                h = (
                    (tok + fx.Int32(rank * 5)) * fx.Int32(1664525)
                    + fx.Int32(1013904223)
                ) >> fx.Int32(16)
                slot = h & fx.Int32(RLUT_SLOTS - 1)
                phys = lut_buf[fx.Int32(8) + safe_lid * fx.Int32(RLUT_SLOTS) + slot]
                return (lid >= fx.Int32(0)).select(phys, lid)
            return lid

        # fused: the value of ``qdone`` before anyone can have arrived (see ``make_prepare_phase``)
        q0 = fx.Int32(0)
        if const_expr(fused):
            if bid == fx.Int32(0):
                q0 = fx.Int32(comm_ops.load_i32_global_agent(fx.Int64(arg_qdone)))

        def stamp(buf, slot):
            """``buf[slot]`` = the clock, written by thread 0 of the block."""
            if const_expr(trace):
                if tid == fx.Int32(0):
                    buf[slot] = memrealtime()

        stamp(trace_buf, bid * fx.Int32(PREP_SLOTS))
        ids = ptr_buf_tensor(arg_ids, fx.Int32)
        row_tok = ptr_buf_tensor(arg_row_tok, fx.Int32)
        rowpos = ptr_buf_tensor(arg_rowpos, fx.Int32)
        cnt = ptr_buf_tensor(arg_cnt, fx.Int32)
        cum = ptr_buf_tensor(arg_cum, fx.Int32)
        hist = ptr_buf_tensor(arg_hist, fx.Int32)
        cursor = ptr_buf_tensor(arg_cursor, fx.Int32)
        hist_addr = fx.Int64(arg_hist)
        cursor_addr = fx.Int64(arg_cursor)
        lds_hist = fx.Int64(L)
        lds_base = lds_hist + fx.Int64(E * 4)
        lds_cursor = lds_base + fx.Int64(E * 4)
        lds_cum = lds_cursor + fx.Int64(E * 4)   # ``cum[g]``, every block its own copy
        # the quant store swizzle: this WAVE's staging round (payload | scale dwords)
        lds_pay = lds_hist + fx.Int64(LDS_QLS) + fx.Int64(wave) * fx.Int64(QLS_STRIDE)
        lds_sc = lds_pay + fx.Int64(QLS_PAY)
        early_rows = arena.early_rows

        # The tokens a block owns. Worker ``w = bid - 1`` owns tokens ``w + q * NW``
        # (``q = 0 .. n_own - 1``; ``tok_of(q)``): round robin, so the work spreads over every
        # block whatever the batch. Block 0 owns none.
        w_ = bid - fx.Int32(1)
        is_quant = (bid != fx.Int32(0))
        n_own = is_quant.select(
            (tokens - w_ + fx.Int32(NW - 1)) // fx.Int32(NW), fx.Int32(0)
        )

        def tok_of(q):
            return w_ + q * fx.Int32(NW)

        # the plan's loops: thread ``tid`` of a worker over its q = tid, tid + PB, ... i.e.
        # tokens w + tid * NW + j * PB * NW (block 0: none)
        t_first = is_quant.select(w_ + tid * fx.Int32(NW), tokens)
        t_step = fx.Int32(PB * NW)

        def firsts(t):
            """``f[d]``: the smallest local expert of ``d`` among the top-k of token ``t``,
            ``epr`` if it has none there (an id of -1 counts for no rank)."""
            f = [fx.Int32(epr) for _ in range_constexpr(npes)]
            for j in range_constexpr(topk):
                g = resolve_id(ids[t * fx.Int32(topk) + fx.Int32(j)], t)
                d = g // fx.Int32(epr)
                local = g - d * fx.Int32(epr)
                for dd in range_constexpr(npes):
                    hit = (g >= fx.Int32(0)) & (d == fx.Int32(dd)) & (local < f[dd])
                    f[dd] = hit.select(local, f[dd])
            return f

        # ---- plan 1: count
        for g in range(tid, fx.Int32(E), fx.Int32(PB)):
            comm_ops.store_i32_lds(lds_hist + fx.Int64(g) * fx.Int64(4), fx.Int32(0))
            comm_ops.store_i32_lds(lds_cursor + fx.Int64(g) * fx.Int64(4), fx.Int32(0))
        if tid < fx.Int32(2):
            comm_ops.store_i32_lds(lds_hist + fx.Int64(LQ_CNT) + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
        fx.barrier()
        for t in range(t_first, tokens, t_step):
            f = firsts(t)
            for dd in range_constexpr(npes):
                if f[dd] < fx.Int32(epr):
                    # no_plan: one counter per destination (cell ``d * epr``), not per first expert
                    comm_ops.atomic_add_lds(
                        lds_hist + fx.Int64(fx.Int32(dd * epr) + (fx.Int32(0) if NOPLAN else f[dd]))
                        * fx.Int64(4), fx.Int32(1)
                    )
        fx.barrier()
        if const_expr(not NOPLAN):
            for g in range(tid, fx.Int32(E), fx.Int32(PB)):
                v = fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(g) * fx.Int64(4)))
                # the atomic's old value is this block's offset inside ``g`` (the blocks before it in the
                # atomics' order took ``[0, taken)``): it is the reservation, no second round of atomics
                taken = fx.Int32(0)
                if v > fx.Int32(0):
                    taken = fx.Int32(comm_ops.atomic_add_agent(hist_addr + fx.Int64(g) * fx.Int64(4), v))
                comm_ops.store_i32_lds(lds_base + fx.Int64(g) * fx.Int64(4), taken)
            # B1: what it publishes is atomics (no release), and nothing read after it can be in
            # this XCD's L2 from earlier in the kernel (no acquire)
            tree_barrier(fx.Int64(arg_bar), fx.Int32(nblocks), tid, bid, release=False, acquire=False)
        stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(1))

        # ---- plan 2: bases (and, in block 0, cum and cnt)
        if const_expr(NOPLAN):
            # no expert sections: a block's rows of run ``d`` start where its reservation says
            for g in range(tid, fx.Int32(E), fx.Int32(PB)):
                comm_ops.store_i32_lds(lds_base + fx.Int64(g) * fx.Int64(4), fx.Int32(0))
        # (no_plan: no thread takes this branch; ``cum`` / ``cnt`` / ``lds_cum`` are not built)
        if tid < fx.Int32(0 if NOPLAN else npes):
            run = fx.Int32(0)
            for e in range_constexpr(epr):
                h = hist[tid * fx.Int32(epr) + fx.Int32(e)]
                at_b = lds_base + fx.Int64(tid * fx.Int32(epr) + fx.Int32(e)) * fx.Int64(4)
                comm_ops.store_i32_lds(at_b, run + fx.Int32(comm_ops.load_i32_lds(at_b)))
                run = run + h
                comm_ops.store_i32_lds(
                    lds_cum + fx.Int64(tid * fx.Int32(epr) + fx.Int32(e)) * fx.Int64(4), run
                )
                if bid == fx.Int32(0):
                    cum[tid * fx.Int32(epr) + fx.Int32(e)] = run
            if bid == fx.Int32(0):
                cnt[tid] = run
        fx.barrier()
        if const_expr(not PL):
            # no_plan: this block's tokens for run ``d`` take the rows ``(what earlier blocks took) ...``:
            # one atomic per (block, d) reserves them, instead of one per token.
            for g in range(tid, fx.Int32(E), fx.Int32(PB)):
                v = fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(g) * fx.Int64(4)))
                if v > fx.Int32(0):
                    taken = fx.Int32(comm_ops.atomic_add_agent(cursor_addr + fx.Int64(g) * fx.Int64(4), v))
                    comm_ops.store_i32_lds(
                        lds_base + fx.Int64(g) * fx.Int64(4),
                        fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(g) * fx.Int64(4))) + taken,
                    )
            fx.barrier()

        # ---- plan 3: place every token
        for t in range(t_first, tokens, t_step):
            f = firsts(t)
            q_t = (fx.Int32(t) - w_) // fx.Int32(NW)
            n_rows_t = fx.Int32(0)
            n_early_t = fx.Int32(0)
            for dd in range_constexpr(npes):
                pos = fx.Int32(-1)
                if f[dd] < fx.Int32(epr):
                    g = fx.Int32(dd * epr) + (fx.Int32(0) if NOPLAN else f[dd])
                    slot = fx.Int32(comm_ops.atomic_add_lds(lds_cursor + fx.Int64(g) * fx.Int64(4), fx.Int32(1)))
                    pos = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(g) * fx.Int64(4))) + slot
                    row_tok[fx.Int32(dd * cap) + pos] = t
                rowpos[t * fx.Int32(npes) + fx.Int32(dd)] = pos
                comm_ops.store_i32_lds(
                    lds_hist + fx.Int64(LQ_ROWS) + fx.Int64(q_t * fx.Int32(npes) + fx.Int32(dd)) * fx.Int64(4), pos)
                n_rows_t = n_rows_t + (pos >= fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                if const_expr(dd != rank):
                    n_early_t = n_early_t + ((pos >= fx.Int32(0)) & (pos < fx.Int32(early_rows))).select(
                        fx.Int32(1), fx.Int32(0))
            # deal the token into pass 1's list (a row in an early chunk of another rank's run) or pass 2's
            # (the rest); a token with no row is in neither
            if n_rows_t > fx.Int32(0):
                is_e = n_early_t > fx.Int32(0)
                li = fx.Int32(comm_ops.atomic_add_lds(
                    lds_hist + fx.Int64(LQ_CNT) + fx.Int64(is_e.select(fx.Int32(0), fx.Int32(4))), fx.Int32(1)))
                li = is_e.select(li, fx.Int32(NQMAX - 1) - li)
                comm_ops.store_i32_lds(lds_hist + fx.Int64(LQ_LIST) + fx.Int64(li) * fx.Int64(4), q_t)
        # no grid barrier: a block reads ``rowpos`` only from its own stores, so the stores of
        # every wave must be done and the block must meet (they are plain stores, read by other
        # waves of the same CU).
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(2))

        x_rsrc = create_buffer_resource_from_addr(fx.Int64(arg_x))
        s_rsrc = create_buffer_resource_from_addr(
            fx.Int64(arg_s), num_records_bytes=arena.n_rows * rb
        )

        def quant_items(items):
            """``items``: up to ``UNROLL`` work items ``(t, sl, ps, ok)`` of this wave, slice
            ``sl`` (``RPS`` rounds of 64 groups) of token ``t``, whose rows are ``ps[d]`` (-1 =
            none); ``ok`` false = load (token 0, harmless) but store nothing. Every item's loads
            are issued before any item's quantise and stores: the vector-memory counter is
            in order, so a load issued after a store waits for that store, and the stores are
            written through. The row is read and quantised once and stored to every run it is
            in.

            Each round is swizzled through LDS before the stores (see ``_stage_round_lds``).
            Every lane of the wave must take part, so the swizzle sits OUTSIDE the ``ok``
            predicate; the callers only ever enter ``quant_items`` with the whole wave
            converged (the item predicates come from wave-uniform values)."""
            raws = []
            for j in range_constexpr(len(items)):
                t, sl, _, ok = items[j]
                x_dword = ok.select(t, fx.Int32(0)) * fx.Int32(hidden // 2)
                r = []
                for k in range_constexpr(RPS):
                    g = lane + fx.Int32(64) * (sl * fx.Int32(RPS) + fx.Int32(k))
                    # past the last group a lane reads group 0 and stores nothing
                    gc = (g < fx.Int32(groups)).select(g, fx.Int32(0))
                    r.append(_load_group(x_rsrc, x_dword + gc * fx.Int32(GROUP // 2)))
                raws.append(r)
            qs = [[_quantize_group(x_rsrc, None, raws[j][k]) for k in range_constexpr(RPS)]
                  for j in range_constexpr(len(items))]
            for j in range_constexpr(len(items)):
                t, sl, ps, ok = items[j]
                # Swizzle each round through LDS ONCE (outside ``if ok``: every lane of the
                # wave must take part, whatever this item's store predicate is), then store
                # the registers it leaves to every destination. The staging bytes are reused
                # round after round and item after item, so the reads are waited for before
                # the next round overwrites them.
                rounds = []
                for k in range_constexpr(RPS):
                    g0 = fx.Int32(64) * (sl * fx.Int32(RPS) + fx.Int32(k))
                    _stage_round_lds(lds_pay, lds_sc, lane, qs[j][k][0], qs[j][k][1])
                    comm_ops.wait_lds_wave()
                    pieces, sc = _read_round_lds(lds_pay, lds_sc, lane)
                    comm_ops.wait_lds_wave()
                    rounds.append((g0, fx.Int32(groups) - g0, pieces, sc))
                if ok:
                    for dd in range_constexpr(npes):
                        if ps[dd] >= fx.Int32(0):
                            s_row = (fx.Int32(dd * cap) + ps[dd]) * fx.Int32(rb)
                            for k in range_constexpr(RPS):
                                g0, avail, pieces, sc = rounds[k]
                                _store_round(
                                    s_rsrc, pieces, sc, lane,
                                    s_row + g0 * fx.Int32(GROUP),
                                    s_row + fx.Int32(hidden) + g0, avail,
                                )

        def quant_pass(early_pass):
            """A wave takes one TOKEN at a time of this pass's list (the plan dealt the block's tokens into
            pass 1's, those with a row in an early chunk of another rank's run, and pass 2's, the rest): its
            bf16 row is read and quantised once and stored to its row in every run it is in, the rows read from
            the plan's LDS copy. Nothing is waited for per token: the rendezvous B3 drains the early rows, and
            the later ones are read by the GEMM1 kernel's puts."""
            n_list = fx.Int32(comm_ops.load_i32_lds(
                lds_hist + fx.Int64(LQ_CNT) + fx.Int64(0 if early_pass else 4)))
            l0 = fx.Int32(0) if early_pass else fx.Int32(NQMAX) - n_list
            n_items_l = n_list * fx.Int32(SPLIT)
            for i0 in range(wave, n_items_l, fx.Int32(PW * UNROLL)):
                i0 = fx.Int32(i0)
                items = []
                for j in range_constexpr(UNROLL):
                    i = i0 + fx.Int32(PW * j)
                    inb = i < n_items_l
                    i = inb.select(i, fx.Int32(0))
                    li = i // fx.Int32(SPLIT)
                    q = fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(LQ_LIST) + fx.Int64(l0 + li) * fx.Int64(4)))
                    ps = [fx.Int32(comm_ops.load_i32_lds(
                        lds_hist + fx.Int64(LQ_ROWS) + fx.Int64(q * fx.Int32(npes) + fx.Int32(dd)) * fx.Int64(4)))
                        for dd in range_constexpr(npes)]
                    items.append((tok_of(q), i - li * fx.Int32(SPLIT), ps, inb))
                quant_items(items)

        def stage_routes():
            """Push my routes to every destination's staging area, then ``need``, then (last
            block out) the counts and flags. Only ``rowpos`` and ``cum`` are needed, both ready
            once the plan is done, so this runs BEFORE the quant: the destination then runs its
            layout while I am still quantising."""
            stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(4))
            weights = ptr_buf_tensor(arg_wts, fx.Float32)
            w = cco.Window(arg_win)
            # this block's routes are those of ITS tokens, counted ``r = q * topk + k`` and
            # mapped back to the route number ``tok_of(q) * topk + k``
            r0 = tid
            r_end = n_own * fx.Int32(topk)
            r_step = fx.Int32(PB)
            # LDS (the plan's, free now): per destination this block's count | base | slot
            l_cnt = lds_hist
            l_base = lds_hist + fx.Int64(npes * 4)
            l_slot = lds_hist + fx.Int64(2 * npes * 4)
            l_last = lds_hist + fx.Int64(3 * npes * 4)   # "I am the last block" flag
            if tid < fx.Int32(npes):
                comm_ops.store_i32_lds(l_cnt + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
                comm_ops.store_i32_lds(l_slot + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
            if tid == fx.Int32(0):
                comm_ops.store_i32_lds(l_last, fx.Int32(0))
            fx.barrier()
            for r in range(r0, r_end, r_step):
                r = fx.Int32(r)
                tok_ = tok_of(r // fx.Int32(topk))
                i = tok_ * fx.Int32(topk) + r % fx.Int32(topk)
                g = resolve_id(ids[i], tok_)
                if g >= fx.Int32(0):
                    comm_ops.atomic_add_lds(
                        l_cnt + fx.Int64(g // fx.Int32(epr)) * fx.Int64(4), fx.Int32(1)
                    )
            fx.barrier()
            # cursor[E + d] (past the plan's, left at zero by the last call) numbers my routes
            # per destination for this call.
            if tid < fx.Int32(npes):
                v = fx.Int32(comm_ops.load_i32_lds(l_cnt + fx.Int64(tid) * fx.Int64(4)))
                # skip the atomic when this block has no route for that destination: with many
                # blocks and few routes most (block, destination) pairs are empty, and these
                # atomics all land on the same ``npes`` cache lines
                if v > fx.Int32(0):
                    taken = fx.Int32(comm_ops.atomic_add_agent(
                        cursor_addr + fx.Int64(STAGE_CUR + tid) * fx.Int64(4), v))
                    comm_ops.store_i32_lds(l_base + fx.Int64(tid) * fx.Int64(4), taken)
                # where destination ``tid``'s entries start in this block's LDS list
                off_d = fx.Int32(0)
                for dp in range_constexpr(npes - 1):
                    off_d = off_d + (fx.Int32(dp) < tid).select(
                        fx.Int32(comm_ops.load_i32_lds(l_cnt + fx.Int64(dp * 4))), fx.Int32(0))
                comm_ops.store_i32_lds(lds_hist + fx.Int64(LS_OFF) + fx.Int64(tid) * fx.Int64(4), off_d)
            fx.barrier()
            for r in range(r0, r_end, r_step):
                r = fx.Int32(r)
                tok_ = tok_of(r // fx.Int32(topk))
                i = tok_ * fx.Int32(topk) + r % fx.Int32(topk)
                g = resolve_id(ids[i], tok_)
                if g >= fx.Int32(0):
                    dst = g // fx.Int32(epr)
                    e_local = g - dst * fx.Int32(epr)
                    token = i // fx.Int32(topk)
                    k = i - token * fx.Int32(topk)
                    slot = fx.Int32(comm_ops.atomic_add_lds(l_slot + fx.Int64(dst) * fx.Int64(4), fx.Int32(1)))
                    # A row for myself is read from my own S, one for another rank from its R.
                    landing = (dst == fx.Int32(rank)).select(
                        fx.Int32(rank * cap), fx.Int32(arena.n_rows + rank * cap)
                    )
                    weight_bits = fx.Vector.from_elements([weights[i]], fx.Float32).bitcast(fx.Int32)[0]
                    # the entry goes to this block's LDS list, destination-major
                    at_l = lds_hist + fx.Int64(LS_ENT) + fx.Int64(
                        fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(LS_OFF) + fx.Int64(dst) * fx.Int64(4)))
                        + slot) * fx.Int64(16)
                    comm_ops.store_i32_lds(at_l, e_local)
                    comm_ops.store_i32_lds(at_l + fx.Int64(4), landing + rowpos[token * fx.Int32(npes) + dst])
                    comm_ops.store_i32_lds(at_l + fx.Int64(8), weight_bits)
                    comm_ops.store_i32_lds(at_l + fx.Int64(12), (fx.Int32(rank * cap) + token) | (k << fx.Int32(24)))
            # per destination, the block's entries are one contiguous run of its staging area (``[l_base,
            # l_base + l_cnt)``): one 16-byte write-through store per entry, so a wave instruction covers up to
            # 1 KB of consecutive bytes instead of 64 scattered dwords. The window base and the peer stride are
            # read once before the first store (per-peer ``lsa_ptr`` reads after a peer's stores are not hoisted
            # above them: 8 serial reads).
            fx.barrier()
            cw = cco.CachedWindow(arg_win)
            for dd in range_constexpr(npes):
                n_dd = fx.Int32(comm_ops.load_i32_lds(l_cnt + fx.Int64(dd * 4)))
                o_dd = fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(LS_OFF + dd * 4)))
                b_dd = fx.Int32(comm_ops.load_i32_lds(l_base + fx.Int64(dd * 4)))
                st_addr = _uniform_i64(cw.lsa_ptr(dd, arena.off_stage + rank * arena.stage_routes * 16))
                st_rsrc = create_buffer_resource_from_addr(st_addr, num_records_bytes=arena.stage_routes * 16)
                for j in range(tid, n_dd, r_step):
                    j = fx.Int32(j)
                    at_l = lds_hist + fx.Int64(LS_ENT) + fx.Int64(o_dd + j) * fx.Int64(16)
                    ent = fx.Vector.from_elements(
                        [fx.Int32(comm_ops.load_i32_lds(at_l + fx.Int64(c4 * 4))) for c4 in range_constexpr(4)],
                        fx.Int32,
                    )
                    buffer_store(ent, st_rsrc, (b_dd + j) * fx.Int32(16), cache_modifier=SEND_CM,
                                 offset_is_bytes=True)
            # need[rank, e] on every destination: one store per expert, spread over the workers.
            # no_plan: none -- the gate waits for all of a source's chunks (``expected``)
            for ge in range(bid - fx.Int32(1), fx.Int32(0 if NOPLAN else E), fx.Int32(NW)):
                ge = fx.Int32(ge)
                dst = ge // fx.Int32(epr)
                if tid == fx.Int32(0):
                    # ``cum`` is every block's own LDS copy
                    cum_ge = fx.Int32(comm_ops.load_i32_lds(lds_cum + fx.Int64(ge) * fx.Int64(4)))
                    chunks = chunks_for_rows(cum_ge, arena)
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(w.lsa_ptr(dst, arena.off_need))
                        + fx.Int64(rank * epr + (ge - dst * fx.Int32(epr))) * fx.Int64(4),
                        chunks,
                    )
            stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(7))
            # The last block out publishes the counts and the flags. The route and ``need`` stores
            # above are system-scope write-through (``SEND_CM`` = sc0 sc1 on the route's
            # ``buffer_store_dwordx4``, ``global_store_dword ... sc0 sc1`` for ``need``), so
            # waiting for them to retire IS the release: they are in memory, not in this XCD's
            # L2. A ``fence_system_release`` here would add a whole-L2 writeback
            # (``buffer_wbl2 sc0 sc1``) per block -- 255 of them per call.
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                # Two levels, like ``tree_barrier``: ``quant_blocks`` atomics on ONE line cost
                # ~10 us of the staging phase, so the blocks of a group share a counter and
                # only the last of each group touches the top one. Counters never reset (64-bit, so
                # they do not wrap).
                g = (bid - fx.Int32(1)) // fx.Int32(BAR_GROUP)
                gsize = fx.Int32(NW) - g * fx.Int32(BAR_GROUP)
                gsize = (gsize < fx.Int32(BAR_GROUP)).select(gsize, fx.Int32(BAR_GROUP))
                old = fx.Int64(comm_ops.atomic_add_agent(
                    fx.Int64(arg_done) + fx.Int64(g) * fx.Int64(BAR_STRIDE * 4), fx.Int64(1)))
                last = fx.Int32(0)
                if (old + fx.Int64(1)) % fx.Int64(gsize) == fx.Int64(0):
                    top = fx.Int64(comm_ops.atomic_add_agent(
                        fx.Int64(arg_done) + fx.Int64(DONE_TOP) * fx.Int64(BAR_STRIDE * 4),
                        fx.Int64(1)))
                    last = ((top + fx.Int64(1)) % fx.Int64(n_done_groups) == fx.Int64(0)).select(
                        fx.Int32(1), fx.Int32(0))
                comm_ops.store_i32_lds(l_last, last)
            fx.barrier()
            # Publish with ONE lane per destination: every op here crosses the link, and a
            # single thread walking the 8 destinations serialises 16 round trips (~10 us of
            # this phase). Lane ``d`` does its own destination's scount store and flag bump.
            if fx.Int32(comm_ops.load_i32_lds(l_last)) > fx.Int32(0):
                if tid == fx.Int32(0):
                    comm_ops.fence_agent_acquire()
                if tid < fx.Int32(npes):
                    d = tid
                    routes_d = fx.Int32(
                        comm_ops.atomic_add_agent(cursor_addr + fx.Int64(STAGE_CUR) * fx.Int64(4)
                                                  + fx.Int64(d) * fx.Int64(4), fx.Int32(0))
                    )
                    # F2 (unified layout): lane d also publishes land_off for destination d = the routes I
                    # send the ranks below d other than me (the lanes < d, read across the wave), so d's
                    # GEMM2 places its rows for me in my R without a gathered bigcnt.
                    rv = (d != fx.Int32(rank)).select(routes_d, fx.Int32(0))
                    land_d = fx.Int32(0)
                    for dp in range_constexpr(npes - 1):
                        vdp = fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(dp * 4), rv))
                        land_d = land_d + (fx.Int32(dp) < d).select(vdp, fx.Int32(0))
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(w.lsa_ptr(d, arena.off_scount)) + fx.Int64(rank * 4), routes_d
                    )
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(w.lsa_ptr(d, arena.off_landoff)) + fx.Int64(rank * 4), land_d
                    )
                    # F2-A2: the puts of my run for d this call (0 for my own run: it never travels).
                    # F11: the run's length comes from this block's own LDS copy of ``cum`` (its last expert),
                    # not from ``cnt``: that is block 0's plain store, and this block (on another XCD, after
                    # only an agent acquire) can read the previous call's value from memory. A stale length
                    # is harmless while both calls cut their run into the same number of chunks, but when the
                    # run crosses a chunk boundary between calls, ``expected`` counts a chunk that is never put
                    # (the next call's gates then wait forever) or misses one (its gates pass early).
                    n_d = (fx.Int32(ptr_buf_tensor(arg_cnt, fx.Int32)[d]) if NOPLAN else fx.Int32(
                        comm_ops.load_i32_lds(lds_cum + fx.Int64(d * fx.Int32(epr) + fx.Int32(epr - 1)) * fx.Int64(4))))
                    nch_d = (d != fx.Int32(rank)).select(chunks_for_rows(n_d, arena), fx.Int32(0))
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(w.lsa_ptr(d, arena.off_nchunks)) + fx.Int64(rank * 4), nch_d
                    )
                    # zero for the next call (a subscript store on a closure name would
                    # make FlyDSL treat ``cursor`` as this function's local)
                    comm_ops.store_i32_global_system_monotonic(
                        cursor_addr + fx.Int64(STAGE_CUR) * fx.Int64(4) + fx.Int64(d) * fx.Int64(4),
                        fx.Int32(0),
                    )
                    # the scount store is write-through, so retiring it is enough of a release
                    rocdl.s_waitcnt(vmcnt=0)
                    comm_ops.atomic_add_system(
                        fx.Int64(w.lsa_ptr(d, arena.off_flags)) + fx.Int64(rank * 4),
                        fx.Int32(epr),
                    )
            stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(5))

        def front():
            """What a quant block does before the rendezvous B3: the route staging and quant
            pass 1."""
            stage_routes()
            quant_pass(True)

        def back():
            """What a quant block does after B3: quant pass 2 and (fused) its one-way arrival
            at ``qdone``."""
            quant_pass(False)
            if const_expr(fused):
                # my rows are written through, so retired = in memory (where the copy engine
                # reads). Every wave waits for its own stores, then ONE thread adds 1: the
                # arrival does not wait for the other blocks.
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()
                if tid == fx.Int32(0):
                    comm_ops.atomic_add_agent(fx.Int64(arg_qdone), fx.Int32(1))

        if bid != fx.Int32(0):
            front()
        # Every early row is written through and retired from here on (the rendezvous waits on
        # the store counters), so the comm workgroup can put the early chunks with nothing else
        # to check. The rest of the quant follows it, off that critical path. B3, like B1,
        # publishes only atomics and write-through stores (no release) and needs no acquire.
        stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(6))
        tree_barrier(fx.Int64(arg_bar) + fx.Int64(bar3_off), fx.Int32(nblocks), tid, bid,
                     release=False, acquire=False)
        stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(8))   # trace: B3 passed

        if bid == fx.Int32(0):
            if const_expr(NOPLAN):
                # no_plan: run ``d`` holds what the blocks reserved on ``cursor[d * epr]``, every
                # reservation an agent atomic made before B3. Read the totals with an atomic (no
                # stale line), publish them as ``cnt`` (GEMM1's rest puts and the host read it)
                # and keep them in this block's LDS for the early puts just below.
                if tid < fx.Int32(npes):
                    n_d = fx.Int32(comm_ops.atomic_add_agent(
                        cursor_addr + fx.Int64(tid * fx.Int32(epr)) * fx.Int64(4), fx.Int32(0)))
                    cnt[tid] = n_d
                    comm_ops.store_i32_lds(lds_hist + fx.Int64(tid) * fx.Int64(4), n_d)
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()
            peer = wave
            if (peer < fx.Int32(npes)) & (peer != fx.Int32(rank)):
                n = (fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(peer) * fx.Int64(4)))
                     if NOPLAN else cnt[peer])
                n_chunks = chunks_for_rows(n, arena)
                early = (n_chunks < fx.Int32(arena.early_chunks)).select(n_chunks, fx.Int32(arena.early_chunks))
                if lane == fx.Int32(0):
                    for c in range(fx.Int32(0), early, fx.Int32(1)):
                        put_chunk(
                            cco.DevComm(arg_dev_comm).sdma(), arg_win, peer, fx.Int32(c), n,
                            rank=rank, arena=arena, cco=cco,
                        )
                    if const_expr(trace):
                        trace_buf[fx.Int32(PREP_SLOTS * nblocks) + peer] = memrealtime()
            # with no grid barrier after the placement, the rendezvous above is the first point
            # at which every block is known to be done with ``hist`` and ``cursor`` (a block
            # passes it only after its plan and its first quant pass): leave them zero for the
            # next call
            for g in range(tid, fx.Int32(E), fx.Int32(PB)):
                hist[g] = fx.Int32(0)
                cursor[g] = fx.Int32(0)
        else:
            back()

        if const_expr(trace):
            fx.barrier()
            stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(3))
        return q0

    return prepare_phase, cfg


@functools.cache
def compile_route_state_update(npes: int, epr: int, phys_cnt_stride: int, num_slots: int = 16):
    """Compile the 1-CTA global-view fast-loop route-state update kernel.

    Runs right after ``b.fused`` on the same stream (100% CUDA Graph safe, ZERO NCCL all_reduce,
    ZERO extra barriers):
      1. Reads exact global received counts ``phys_cnt[0..npes*epr-1]`` directly from every peer's
         4-slot symmetric ring buffer (``off_phys_cnt``) via xGMI.
      2. Reconstructs 100% exact, LUT-invariant (oscillation-free) global logical expert demand:
         ``global_logical_cnt[e] = sum_{j < rc[e]} phys_cnt[log2phy[e, j]]``.
      3. Accumulates exact global counts across the 8-step window; on step 0 and every 8 steps,
         updates EMA and runs 2-round coupled coordinate-descent water-filling in LDS to produce
         an identical globally-optimal LUT on every rank.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    PB = 256
    RLUT_SLOTS = int(num_slots)
    PHYS_STRIDE = int(phys_cnt_stride)
    TOTAL_PHY = int(npes * epr)
    MAX_LDS_INTS = 8192  # 32 KB LDS: fits npes + 2 + TOTAL_PHY + 3*E_log + E_log*max_rep

    @fx.struct
    class RouteUpdateLds:
        mem: fx.Array[fx.Int32, MAX_LDS_INTS, 16]

    @flyc.kernel(
        name=f"mega_moe_route_update_g_w{npes}_e{epr}_ps{PHYS_STRIDE}_s{RLUT_SLOTS}_v6",
        known_block_size=[PB, 1, 1],
    )
    def _route_update(arg_state: fx.Int64, arg_p2p_phys: fx.Int64, arg_expected: fx.Int64):
        tid = fx.thread_idx.x
        lds_ = fx.SharedAllocator().allocate(RouteUpdateLds).peek()
        lds_base = fx.Int64(fx.ptrtoint(lds_.mem.ptr))

        buf = ptr_buf_tensor(arg_state, fx.Int32)
        rs_e_log = buf[fx.Int32(0)]
        rs_max_rep = buf[fx.Int32(1)]
        rs_lut_off = buf[fx.Int32(2)]
        rs_l2p_off = buf[fx.Int32(3)]
        rs_rcnt_off = buf[fx.Int32(4)]
        rs_ema_off = buf[fx.Int32(5)]
        rs_step_off = buf[fx.Int32(6)]

        # LDS layout:
        #   [0 .. npes)                    : rank_load
        #   [npes]                         : step_sum (global tokens routed this call)
        #   [npes + 1]                     : ema_sum
        #   [o_phys .. o_phys + TOTAL_PHY) : global phys_cnt[0..npes*epr-1]
        #   [o_ema  .. o_ema  + e_log)     : step_acc -> ema[e]
        #   [o_rc   .. o_rc   + e_log)     : rcnt[e]
        #   [o_l2p  .. o_l2p  + e*mrep)    : log2phy[e, r]
        #   [o_k0   .. o_k0   + e_log)     : k0[e] (for 2-rep coordinate descent & parallel flush)
        o_phys = fx.Int32(npes + 2)
        o_ema = o_phys + fx.Int32(TOTAL_PHY)
        o_rc = o_ema + rs_e_log
        o_l2p = o_rc + rs_e_log
        o_k0 = o_l2p + rs_e_log * rs_max_rep

        step_cnt = buf[fx.Int32(7)]
        do_update = (step_cnt & fx.Int32(7)) == fx.Int32(0)
        if not do_update:
            # Fast exit on 7 out of 8 steps: ZERO xGMI traffic, ZERO LDS work, ~1.5 us!
            if tid == fx.Int32(0):
                buf[fx.Int32(7)] = step_cnt + fx.Int32(1)
        step_sum = fx.Int32(0)
        if do_update:
            if tid < fx.Int32(npes + 2):
                comm_ops.store_i32_lds(lds_base + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))

            # 1. Read exact global received counts for all W*epr physical experts across xGMI (~1 KB).
            exp_t = ptr_buf_tensor(arg_expected, fx.Int32)
            call_slot = (exp_t[fx.Int32(npes)] // fx.Int32(epr)) & fx.Int32(3)
            slot_byte_off = fx.Int64(call_slot * fx.Int32(PHYS_STRIDE))
            p2p = ptr_buf_tensor(arg_p2p_phys, fx.Int64)
            for p in range(tid, fx.Int32(TOTAL_PHY), fx.Int32(PB)):
                p = fx.Int32(p)
                peer = p // fx.Int32(epr)
                loc = p - peer * fx.Int32(epr)
                peer_ptr = p2p[peer]
                c_p = fx.Int32(
                    comm_ops.load_i32_global_system(
                        peer_ptr + slot_byte_off + fx.Int64(loc) * fx.Int64(4)
                    )
                )
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_phys + p) * fx.Int64(4), c_p)
            fx.barrier()

            # 2. Reconstruct 100% exact, LUT-invariant global logical demand per expert.
            for e in range(tid, rs_e_log, fx.Int32(PB)):
                e = fx.Int32(e)
                rc = buf[rs_rcnt_off + e]
                cnt_e = fx.Int32(0)
                b_l2p = rs_l2p_off + e * rs_max_rep
                for r in range(fx.Int32(0), rc, fx.Int32(1)):
                    pid = buf[b_l2p + r]
                    if (pid >= fx.Int32(0)) & (pid < fx.Int32(TOTAL_PHY)):
                        cnt_e = cnt_e + fx.Int32(
                            comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + pid) * fx.Int64(4))
                        )
                if cnt_e > fx.Int32(0):
                    comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), cnt_e)
            fx.barrier()

            step_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes) * fx.Int64(4)))
            if tid == fx.Int32(0):
                # Advance step counter only after real tokens (warmup ids=-1 keeps step_cnt=0).
                if step_sum > fx.Int32(0):
                    buf[fx.Int32(7)] = step_cnt + fx.Int32(1)


        if do_update & (step_sum > fx.Int32(0)):
            # 3. Parallel EMA update, single-replica baseline load, and LDS preload.
            for e in range(tid, rs_e_log, fx.Int32(PB)):
                e = fx.Int32(e)
                acc_e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
                old_ema = buf[rs_ema_off + e]
                cur_s = acc_e * fx.Int32(16)
                new_ema = (old_ema == fx.Int32(0)).select(
                    cur_s,
                    (old_ema * fx.Int32(3) + cur_s + fx.Int32(2)) >> fx.Int32(2),
                )
                buf[rs_ema_off + e] = new_ema
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), new_ema)
                comm_ops.atomic_add_lds(lds_base + fx.Int64(npes + 1) * fx.Int64(4), new_ema)
                rc = buf[rs_rcnt_off + e]
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4), rc)
                if rc == fx.Int32(1):
                    pid = buf[rs_l2p_off + e * rs_max_rep]
                    if pid >= fx.Int32(0):
                        own = pid // fx.Int32(epr)
                        comm_ops.atomic_add_lds(lds_base + fx.Int64(own) * fx.Int64(4), new_ema)
            total_l2p = rs_e_log * rs_max_rep
            for idx in range(tid, total_l2p, fx.Int32(PB)):
                comm_ops.store_i32_lds(
                    lds_base + fx.Int64(o_l2p + idx) * fx.Int64(4), buf[rs_l2p_off + idx]
                )
            fx.barrier()

            # 4. LDS-resident two-tier water-fill + 2-round coupled coordinate-descent refinement.
            if tid == fx.Int32(0):
                ema_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes + 1) * fx.Int64(4)))
                mean_ema = ema_sum // rs_e_log
                # Round 0: hot-first greedy water-fill initialization.
                for tier in range(fx.Int32(0), fx.Int32(2), fx.Int32(1)):
                    for e in range(fx.Int32(0), rs_e_log, fx.Int32(1)):
                        rc = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4)))
                        em = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
                        in_tier = ((tier == fx.Int32(0)) & (em >= mean_ema)) | ((tier != fx.Int32(0)) & (em < mean_ema))
                        if (rc > fx.Int32(1)) & in_tier:
                            chunk = (em + fx.Int32(RLUT_SLOTS - 1)) // fx.Int32(RLUT_SLOTS)
                            chunk = (chunk > fx.Int32(0)).select(chunk, fx.Int32(1))
                            base_l2p = o_l2p + e * rs_max_rep
                            base_lut = rs_lut_off + e * fx.Int32(RLUT_SLOTS)
                            if rc == fx.Int32(2):
                                p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                                p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + fx.Int32(1)) * fx.Int64(4)))
                                o0 = p0 // fx.Int32(epr)
                                o1 = p1 // fx.Int32(epr)
                                l0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4)))
                                l1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4)))
                                num = l1 - l0 + fx.Int32(RLUT_SLOTS) * chunk + chunk
                                k0 = num // (fx.Int32(2) * chunk)
                                k0 = (k0 < fx.Int32(0)).select(fx.Int32(0), k0)
                                k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(fx.Int32(RLUT_SLOTS), k0)
                                comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4), k0)
                                comm_ops.store_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4), l0 + k0 * chunk)
                                comm_ops.store_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4), l1 + (fx.Int32(RLUT_SLOTS) - k0) * chunk)
                            else:
                                for s in range(fx.Int32(0), fx.Int32(RLUT_SLOTS), fx.Int32(1)):
                                    best_pid = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                                    best_own = best_pid // fx.Int32(epr)
                                    best_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4)))
                                    for r in range(fx.Int32(1), rc, fx.Int32(1)):
                                        pid_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                                        own_r = pid_r // fx.Int32(epr)
                                        ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                        better = (pid_r >= fx.Int32(0)) & (ld_r < best_ld)
                                        best_pid = better.select(pid_r, best_pid)
                                        best_own = better.select(own_r, best_own)
                                        best_ld = better.select(ld_r, best_ld)
                                    buf[base_lut + s] = best_pid
                                    comm_ops.store_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4), best_ld + chunk)

                # Rounds 1-2: coupled coordinate-descent refinement across all multi-replica experts.
                for _cd in range(fx.Int32(0), fx.Int32(2), fx.Int32(1)):
                    for e in range(fx.Int32(0), rs_e_log, fx.Int32(1)):
                        rc = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4)))
                        if rc > fx.Int32(1):
                            em = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
                            chunk = (em + fx.Int32(RLUT_SLOTS - 1)) // fx.Int32(RLUT_SLOTS)
                            chunk = (chunk > fx.Int32(0)).select(chunk, fx.Int32(1))
                            base_l2p = o_l2p + e * rs_max_rep
                            base_lut = rs_lut_off + e * fx.Int32(RLUT_SLOTS)
                            if rc == fx.Int32(2):
                                p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                                p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + fx.Int32(1)) * fx.Int64(4)))
                                o0 = p0 // fx.Int32(epr)
                                o1 = p1 // fx.Int32(epr)
                                old_k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4)))
                                l0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4))) - old_k0 * chunk
                                l1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4))) - (fx.Int32(RLUT_SLOTS) - old_k0) * chunk
                                num = l1 - l0 + fx.Int32(RLUT_SLOTS) * chunk + chunk
                                k0 = num // (fx.Int32(2) * chunk)
                                k0 = (k0 < fx.Int32(0)).select(fx.Int32(0), k0)
                                k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(fx.Int32(RLUT_SLOTS), k0)
                                comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4), k0)
                                comm_ops.store_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4), l0 + k0 * chunk)
                                comm_ops.store_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4), l1 + (fx.Int32(RLUT_SLOTS) - k0) * chunk)
                            else:
                                for s in range(fx.Int32(0), fx.Int32(RLUT_SLOTS), fx.Int32(1)):
                                    old_own = buf[base_lut + s] // fx.Int32(epr)
                                    old_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(old_own) * fx.Int64(4)))
                                    comm_ops.store_i32_lds(lds_base + fx.Int64(old_own) * fx.Int64(4), old_ld - chunk)
                                for s in range(fx.Int32(0), fx.Int32(RLUT_SLOTS), fx.Int32(1)):
                                    best_pid = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                                    best_own = best_pid // fx.Int32(epr)
                                    best_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4)))
                                    for r in range(fx.Int32(1), rc, fx.Int32(1)):
                                        pid_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                                        own_r = pid_r // fx.Int32(epr)
                                        ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                        better = (pid_r >= fx.Int32(0)) & (ld_r < best_ld)
                                        best_pid = better.select(pid_r, best_pid)
                                        best_own = better.select(own_r, best_own)
                                        best_ld = better.select(ld_r, best_ld)
                                    buf[base_lut + s] = best_pid
                                    comm_ops.store_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4), best_ld + chunk)
            fx.barrier()
            # 5. Parallel coalesced LUT flush for all 2-replica experts across all 256 threads.
            total_lut = rs_e_log * fx.Int32(RLUT_SLOTS)
            for idx in range(tid, total_lut, fx.Int32(PB)):
                e = idx >> fx.Int32(4)
                s = idx & fx.Int32(RLUT_SLOTS - 1)
                rc = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4)))
                if rc == fx.Int32(2):
                    k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4)))
                    b_l2p = o_l2p + e * rs_max_rep
                    p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p) * fx.Int64(4)))
                    p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p + fx.Int32(1)) * fx.Int64(4)))
                    buf[rs_lut_off + idx] = (s < k0).select(p0, p1)

    @flyc.jit
    def launch(arg_state: fx.Int64, arg_p2p_phys: fx.Int64, arg_expected: fx.Int64, stream: fx.Stream):
        _route_update(arg_state, arg_p2p_phys, arg_expected).launch(
            grid=(1, 1, 1), block=(PB, 1, 1), stream=stream
        )

    return launch

LAYOUT_BLOCKS = 64


def layout_lds_words(arena):
    """LDS words ``layout_phase`` needs (the same count for the standalone kernel and for the
    fused GEMM1, which lends it the front of its LDS pool)."""
    npes, epr = arena.npes, arena.experts_per_rank
    # per source n | prefix (npes + 1) | per (expert, source) cell: count, slot, base, source prefix |
    # per expert: section base, routes | total rows | max tiles   (F2: the unified layout)
    return npes + (npes + 1) + 4 * epr * npes + 2 * epr + 2


@comm_ops.traced
def layout_phase(
    *,
    rank,
    arena,
    sbm,
    max_tok,
    nb,
    tid,
    lbid,
    tpb,
    L,
    win,
    arg_expected,
    arg_hist,
    arg_cursor,
    arg_bar,
    arg_srcmap,
    arg_wts,
    arg_eids,
    arg_trb,
    arg_tib,
    arg_nv,
    arg_met,
    arg_ete,
    final_release,
    signal_done,
    arg_ldone,
    device_arm=False,
    ph=None,
    tel_ring_mask=0,
    arg_tel=None,
):
    """The receiver's layout, as code any resident kernel can run: ``nb`` blocks (this one is
    ``lbid``) of ``tpb`` threads, with ``L`` the LDS address of ``layout_lds_words`` words.

    1. every block waits for every source's flag of this call, so ``scount`` and the staged
       routes are visible (wave 0 waits and runs the block's one acquire, then a block barrier);
    2. count the staged routes per local expert (LDS, then one atomic per block on
       ``hist[e]``);  rendezvous (no acquire: ``hist`` is read with system-scope loads)
    3. every block computes the same section bases -- expert ``e``'s rows start at the sum of
       the earlier experts' counts, each rounded up to ``sbm`` -- and reserves its share of
       each expert with one atomic on ``cursor[e]``;
    4. each route takes a slot of its block's share and writes ``rowmap`` (in the window, what
       GEMM1 reads), ``srcmap`` and ``wts`` (aiter's tables, what stage2 reads);
    5. block ``e % nb`` pads expert ``e``'s section (``srcmap = npes * max_tok``: past every
       valid token, so stage2 drops the row) and writes its tiles (``sorted_expert_ids``,
       ``tile_row_base`` = ``tile_input_base`` = ``tile * sbm``, ``expert_tile_end``); block 0
       writes ``num_valid`` and ``max_expert_tiles``;  rendezvous, then block 0 zeroes ``hist``
       and ``cursor`` for the next call.

    ``final_release``: the last rendezvous publishes the tables written with PLAIN stores. A
    separate layout kernel needs no release there (the kernel boundary is one); a kernel that
    goes on to READ the tables from other blocks (the fused GEMM1) does.

    The order of the rows inside an expert is the atomics' (not defined), as in aiter's own
    plan: GEMM1 and GEMM2 are row-wise and stage2 scatters each row to its (token, k) slot, so
    the final output does not depend on it. Runtime fanout pairs are not built: stage2 must
    run with ``fanout_pair_config`` zero.

    ``signal_done``: after the final rendezvous thread 0 bumps ``ldone`` (the tile scheduler
    spins on it reaching ``nb``, then knows every table is written and released).
    """
    # (``cap == max_tok`` is checked by the callers: a plain Python ``if`` in here would be
    # rewritten as a traced branch)
    npes, epr, SR = arena.npes, arena.experts_per_rank, arena.stage_routes
    OFF_FLAGS, OFF_STAGE = arena.off_flags, arena.off_stage
    OFF_SCOUNT, OFF_ROWMAP = arena.off_scount, arena.off_rowmap
    OFF_LANDOFF = arena.off_landoff
    OFF_PHYS_CNT, PHYS_STRIDE = arena.off_phys_cnt, arena.phys_cnt_stride
    nthreads = nb * tpb
    n_bar_groups = (nb + BAR_GROUP - 1) // BAR_GROUP
    bar2_off = (n_bar_groups + 1) * BAR_STRIDE * 4
    pad_src = npes * max_tok
    EP = epr * npes  # F2: one cell per (local expert e, source s), index e * npes + s
    L_N, L_PREF = 0, npes
    L_H = L_PREF + npes + 1
    L_SLOT, L_BASE, L_SB = L_H + EP, L_H + 2 * EP, L_H + 3 * EP
    L_EB, L_T = L_H + 4 * EP, L_H + 4 * EP + epr
    L_TOT = L_T + epr
    L_MET = L_TOT + 1
    gtid = lbid * fx.Int32(tpb) + tid

    def lw(i):
        return L + fx.Int64(i) * fx.Int64(4)

    def lld(i):
        return fx.Int32(comm_ops.load_i32_lds(lw(i)))

    def lst(i, v):
        comm_ops.store_i32_lds(lw(i), v)

    expected = ptr_buf_tensor(arg_expected, fx.Int32)
    # 1. every source's routes of this call are here
    # Wave 0 polls the flags (relaxed: the load is system-scope anyway) and runs the block's ONE acquire
    # (``buffer_inv sc0 sc1``, a whole-L2 invalidate), waits for it, then the block barrier: the CU's L1 and the
    # XCD's L2 serve every wave of the block, so an acquire per wave only multiplied the invalidates.
    if const_expr(tel_ring_mask > 0):
        from .telemetry import TEL_HDR, TEL_T_FLAG0, TEL_T_LAYOUT_WAIT, TEL_WORDS
        if lbid == fx.Int32(0):
            tel_ = ptr_buf_tensor(arg_tel, fx.Int64)
            tb_ = fx.Int32(TEL_HDR) + fx.Int32(tel_[fx.Int32(0)] & fx.Int64(tel_ring_mask)) * fx.Int32(TEL_WORDS)
            if tid == fx.Int32(0):
                tel_[tb_ + fx.Int32(TEL_T_LAYOUT_WAIT)] = memrealtime()
            # One independent wavefront per peer (tpb == 512 -> 8 waves) so a slow peer
            # does not hold fast peers' lanes in SIMT lockstep before they stamp.
            p_wave = tid // fx.Int32(64)
            p_lane = tid % fx.Int32(64)
            if (p_wave < fx.Int32(npes)) & (p_lane == fx.Int32(0)):
                comm_ops.spin_until_ge_i32_system(
                    win + fx.Int64(OFF_FLAGS) + fx.Int64(p_wave) * fx.Int64(4),
                    expected[fx.Int32(npes) + p_wave],
                )
                tel_[tb_ + fx.Int32(TEL_T_FLAG0) + p_wave] = memrealtime()
            fx.barrier()
            if tid < fx.Int32(64):
                comm_ops.fence_system_acquire()
                rocdl.s_waitcnt(vmcnt=0)
        else:
            if tid < fx.Int32(64):
                if tid < fx.Int32(npes):
                    comm_ops.spin_until_ge_i32_system(
                        win + fx.Int64(OFF_FLAGS) + fx.Int64(tid) * fx.Int64(4),
                        expected[fx.Int32(npes) + tid],
                    )
                comm_ops.fence_system_acquire()
                rocdl.s_waitcnt(vmcnt=0)
    else:
        if tid < fx.Int32(64):
            if tid < fx.Int32(npes):
                comm_ops.spin_until_ge_i32_system(
                    win + fx.Int64(OFF_FLAGS) + fx.Int64(tid) * fx.Int64(4),
                    expected[fx.Int32(npes) + tid],
                )
            comm_ops.fence_system_acquire()
            rocdl.s_waitcnt(vmcnt=0)
    fx.barrier()
    if const_expr(ph is not None):  # F5 (trace): the caller's phase stamp, routes seen
        ph(6)
    if const_expr(device_arm):
        # F2-A2: every source has published its chunk count with its flag: add it to its running total
        # (read by the NEXT call's arm, as sig_base; this call's gates use sig_base + need)
        if (lbid == fx.Int32(0)) & (tid < fx.Int32(npes)):
            ex_t = ptr_buf_tensor(arg_expected, fx.Int32)
            ex_t[tid] = (
                ex_t[tid]
                + ptr_buf_tensor(win + fx.Int64(arena.off_nchunks), fx.Int32)[tid]
            )
    stage = ptr_buf_tensor(win + fx.Int64(OFF_STAGE), fx.Int32)
    scount = ptr_buf_tensor(win + fx.Int64(OFF_SCOUNT), fx.Int32)
    rowmap = ptr_buf_tensor(win + fx.Int64(OFF_ROWMAP), fx.Int32)
    srcmap = ptr_buf_tensor(arg_srcmap, fx.Int32)
    wts = ptr_buf_tensor(arg_wts, fx.Int32)
    hist = ptr_buf_tensor(arg_hist, fx.Int32)
    cursor_addr = fx.Int64(arg_cursor)
    if tid == fx.Int32(0):
        run = fx.Int32(0)
        for s_ in range_constexpr(npes):
            n_s = scount[fx.Int32(s_)]
            lst(L_N + s_, n_s)
            lst(L_PREF + s_, run)
            run = run + n_s
        lst(L_PREF + npes, run)
    for c in range(tid, fx.Int32(EP), fx.Int32(tpb)):
        c = fx.Int32(c)
        lst(fx.Int32(L_H) + c, fx.Int32(0))
        lst(fx.Int32(L_SLOT) + c, fx.Int32(0))
    fx.barrier()
    total = lld(L_PREF + npes)

    def route_of(i):
        """Staged route ``i`` (counted over the sources in turn) -> (its first i32 index, its
        source rank)."""
        src = fx.Int32(0)
        for s_ in range_constexpr(1, npes):
            src = (i >= lld(L_PREF + s_)).select(fx.Int32(s_), src)
        j = i - lld(fx.Int32(L_PREF) + src)
        return (src * fx.Int32(SR) + j) * fx.Int32(4), src

    # 2. count per (expert, source)
    for i in range(gtid, total, fx.Int32(nthreads)):
        w0, src = route_of(fx.Int32(i))
        e = stage[w0]
        comm_ops.atomic_add_lds(
            lw(fx.Int32(L_H) + e * fx.Int32(npes) + src), fx.Int32(1)
        )
    fx.barrier()
    for c in range(tid, fx.Int32(EP), fx.Int32(tpb)):
        c = fx.Int32(c)
        v = lld(fx.Int32(L_H) + c)
        if v > fx.Int32(0):
            comm_ops.atomic_add_agent(fx.Int64(arg_hist) + fx.Int64(c) * fx.Int64(4), v)
    # No acquire here (one whole-L2 invalidate per block, after which every block re-read the same hist lines from
    # memory): the cells below are read with system-scope loads. hist is the only data after this rendezvous that
    # other blocks wrote (the routes and land_off are covered by step 1's acquire).
    tree_barrier(
        fx.Int64(arg_bar), fx.Int32(nb), tid, lbid, release=False, acquire=False
    )
    if const_expr(ph is not None):  # F5 (trace): counted
        ph(7)

    # 3. (F2) per expert: its rows ordered by source -- the exclusive source prefix of every (e, s) cell
    #    and the expert's total (threads e < epr); block 0 also writes the counts GEMM2's closed form
    #    reads (``pf`` behind ``hist``: [s][e] counts, then the land_off words the owners published)
    pf = ptr_buf_tensor(fx.Int64(arg_hist) + fx.Int64(2 * EP * 4), fx.Int32)
    if tid < fx.Int32(epr):
        run_s = fx.Int32(0)
        for s_ in range_constexpr(npes):
            c_es = fx.Int32(
                comm_ops.load_i32_global_system(
                    fx.Int64(arg_hist)
                    + fx.Int64(tid * fx.Int32(npes) + fx.Int32(s_)) * fx.Int64(4)
                )
            )
            lst(fx.Int32(L_SB) + tid * fx.Int32(npes) + fx.Int32(s_), run_s)
            if lbid == fx.Int32(0):
                pf[fx.Int32(s_ * epr) + tid] = c_es
            run_s = run_s + c_es
        lst(fx.Int32(L_T) + tid, run_s)
        if lbid == fx.Int32(0):
            # Publish exact global received rows for local physical expert ``tid`` into the 4-slot
            # symmetric ring buffer (slot indexed by local monotonic ``expected[npes] // epr & 3``).
            call_slot = (expected[fx.Int32(npes)] // fx.Int32(epr)) & fx.Int32(3)
            comm_ops.store_i32_global_system_monotonic(
                win + fx.Int64(OFF_PHYS_CNT) + fx.Int64(call_slot * fx.Int32(PHYS_STRIDE) + tid * fx.Int32(4)),
                run_s,
            )
    if (lbid == fx.Int32(0)) & (tid < fx.Int32(npes)):
        pf[fx.Int32(EP) + tid] = ptr_buf_tensor(win + fx.Int64(OFF_LANDOFF), fx.Int32)[
            tid
        ]
    fx.barrier()
    #    section bases (every block the same)
    if tid == fx.Int32(0):
        run = fx.Int32(0)
        met = fx.Int32(0)
        for e_ in range_constexpr(epr):
            t_e = lld(L_T + e_)
            lst(L_EB + e_, run)
            tiles = (t_e + fx.Int32(sbm - 1)) // fx.Int32(sbm)
            met = (tiles > met).select(tiles, met)
            run = run + tiles * fx.Int32(sbm)
        lst(L_TOT, run)
        lst(L_MET, met)
    fx.barrier()
    #    this block's share of every (e, s) cell: base = section(e) + source prefix + one atomic
    for c in range(tid, fx.Int32(EP), fx.Int32(tpb)):
        c = fx.Int32(c)
        v = lld(fx.Int32(L_H) + c)
        taken = fx.Int32(0)
        if v > fx.Int32(0):
            taken = fx.Int32(
                comm_ops.atomic_add_agent(cursor_addr + fx.Int64(c) * fx.Int64(4), v)
            )
        lst(
            fx.Int32(L_BASE) + c,
            lld(fx.Int32(L_EB) + c // fx.Int32(npes)) + lld(fx.Int32(L_SB) + c) + taken,
        )
    fx.barrier()

    # 4. place every route
    for i in range(gtid, total, fx.Int32(nthreads)):
        w0, src = route_of(fx.Int32(i))
        e = stage[w0]
        cell = e * fx.Int32(npes) + src
        slot = fx.Int32(
            comm_ops.atomic_add_lds(lw(fx.Int32(L_SLOT) + cell), fx.Int32(1))
        )
        r = lld(fx.Int32(L_BASE) + cell) + slot
        rowmap[r] = stage[w0 + fx.Int32(1)]
        wts[r] = stage[w0 + fx.Int32(2)]
        srcmap[r] = stage[w0 + fx.Int32(3)]

    # 5. padding rows and the tile tables, one expert per block in turn
    eids = ptr_buf_tensor(arg_eids, fx.Int32)
    trb = ptr_buf_tensor(arg_trb, fx.Int32)
    tib = ptr_buf_tensor(arg_tib, fx.Int32)
    ete = ptr_buf_tensor(arg_ete, fx.Int32)
    for e in range(lbid, fx.Int32(epr), fx.Int32(nb)):
        e = fx.Int32(e)
        eb = lld(fx.Int32(L_EB) + e)
        t_e = lld(fx.Int32(L_T) + e)
        padded = (t_e + fx.Int32(sbm - 1)) // fx.Int32(sbm) * fx.Int32(sbm)
        for r in range(eb + t_e + tid, eb + padded, fx.Int32(tpb)):
            r = fx.Int32(r)
            srcmap[r] = fx.Int32(pad_src)
            wts[r] = fx.Int32(0)
            rowmap[r] = fx.Int32(0)
        t0 = eb // fx.Int32(sbm)
        t1 = (eb + padded) // fx.Int32(sbm)
        for tile in range(t0 + tid, t1, fx.Int32(tpb)):
            tile = fx.Int32(tile)
            eids[tile] = fx.Int32(rank * epr) + e
            trb[tile] = tile * fx.Int32(sbm)
            tib[tile] = tile * fx.Int32(sbm)
        if tid == fx.Int32(0):
            ete[e] = t1
    if (lbid == fx.Int32(0)) & (tid == fx.Int32(0)):
        ptr_buf_tensor(arg_nv, fx.Int32)[fx.Int32(0)] = lld(L_TOT)
        ptr_buf_tensor(arg_met, fx.Int32)[fx.Int32(0)] = lld(L_MET)
    tree_barrier(
        fx.Int64(arg_bar) + fx.Int64(bar2_off),
        fx.Int32(nb),
        tid,
        lbid,
        release=final_release,
    )
    if const_expr(signal_done):
        # every block's tables are released (the rendezvous above): tell the scheduler
        if tid == fx.Int32(0):
            comm_ops.atomic_add_agent(fx.Int64(arg_ldone), fx.Int32(1))
    if lbid == fx.Int32(0):
        for e in range(tid, fx.Int32(EP), fx.Int32(tpb)):
            hist[fx.Int32(e)] = fx.Int32(0)
            ptr_buf_tensor(arg_cursor, fx.Int32)[fx.Int32(e)] = fx.Int32(0)


#: ``Stage1SdmaPrepare.sched`` (i32 words): the ticket counter, the ready queue's tail and the
#: layout-done counter, each on a line of their own (``arm`` zeroes the first ``SCH_ZERO``
#: words), then the ready queue itself (never zeroed: the tail says how much of it is valid).
SCH_HEAD, SCH_TAIL, SCH_LDONE, SCH_RQ, SCH_ZERO = 0, 32, 64, 96, 96
SCHED_WAVE_LANES = 64
#: ``trace`` slots of the scheduler wave, in its block's row of the GEMM1 trace buffer
#: (``bid * TRACE_STRIDE + slot``; the block runs no tiles, so the item slots are free):
#: layout seen done / first tile published / last tile published / m-tile count (not a time) /
#: tile table loaded. Comm's per-wave "rest chunks posted" stamps are at 16 + wave.
SCH_TR_LDONE, SCH_TR_FIRST, SCH_TR_LAST, SCH_TR_NT, SCH_TR_INIT = 8, 9, 10, 11, 12
#: first round started / finished; ``SCH_TR_SRC0 + s``: first round that saw chunk 0 of source s landed
SCH_TR_R0, SCH_TR_R1, SCH_TR_SRC0 = 13, 14, 24
#: publication curve: slot ``SCH_TR_CUR0 + i`` = time ``SCH_CURVE[i]`` m-tiles had been published
SCH_TR_CUR0, SCH_CURVE = 40, (28, 56, 112)


def sched_lds_words(max_tiles, xcd=False, need_words=0):
    """LDS words ``scheduler_phase`` needs: one per m-tile (expert | published << 30), the
    published count, a counter, and one flag word per lane (``xcd``: + one count per XCD list);
    ``need_words`` (``fast``): + the 8 XCD words and ``npes * epr`` need words behind them.
    """
    if need_words:
        return max_tiles + 2 + SCHED_WAVE_LANES + 8 + need_words
    return max_tiles + 2 + SCHED_WAVE_LANES + (8 if xcd else 0)


#: ``xcd_order``: after the ready queue, ``sched`` holds 8 per-XCD work lists. At word
#: ``sched_xcd_base(arena)``: 8 heads (worker claim counters), 8 tails (published entries), one
#: 128 B line each (``arm`` zeroes these ``SCH_XZERO`` words), then list y at ``SCH_XLISTS + y *
#: cap`` (``cap = sched_xcd_cap(arena)`` words). An entry is a flat work item ``m_tile * N + n``.
SCH_XHEAD, SCH_XTAIL, SCH_XLISTS, SCH_XZERO = 0, 256, 512, 512


def sched_tiles_max(arena):
    """Ready-queue words of ``Stage1SdmaPrepare.sched``: an upper bound on the m-tiles."""
    return (arena.max_routes + 15) // 16 + arena.experts_per_rank


def sched_xcd_base(arena):
    return (SCH_RQ + sched_tiles_max(arena) + 31) // 32 * 32


def sched_xcd_cap(arena):
    """words of one XCD list: up to 4 n-tiles of one m-tile per list (N <= 32)"""
    return 4 * sched_tiles_max(arena)


@comm_ops.traced
def scheduler_phase(
    *,
    rank,
    arena,
    sbm,
    nb,
    max_tiles,
    lane,
    L,
    win,
    sdma,
    arg_sched,
    nv_rsrc,
    expert_of,
    sig_base,
    trace,
    trace_buf,
    trace_base,
    full_wait,
    expected,
    xcd_n=0,
    xcd_base=0,
    xcd_cap=0,
    fast=False,
):
    """The tile scheduler: ONE wave (``lane`` 0..63) of the comm workgroup. The GEMM workers do
    not look at SDMA signals at all: they take tickets and read the READY QUEUE this wave
    writes: ``rq[pos] = m-tile`` in the order the tiles became ready, then ``rq_tail`` = pos
    count (both write-through system stores, a ``s_waitcnt vmcnt(0)`` in between).

    1. the layout runs in the workers' front: spin until all ``nb`` layout blocks bumped
       ``ldone`` (they do so after the rendezvous that RELEASES the tables), then one system
       acquire; so ``num_valid`` and ``eids`` are visible. Read them once into LDS: tile t =
       its expert (word ``t`` of ``L``; lane owns t = lane mod 64).
    2. rounds: read every source's SDMA signal level ONCE (non-blocking, monotonic); then for
       every unpublished tile, lane-parallel, ``ready = AND over sources s != rank of level[s]
       >= sig_base[s] + need[s][expert]`` (``need`` is read from the window, published by the
       source before its flag, which the layout already waited for). Newly ready tiles of a
       64-tile slice are appended in tile order (a prefix count over the lanes through LDS),
       slices in order. Readiness is monotone (the counters only grow), so a published tile
       stays ready; every tile is published exactly once (the LDS word).
    ``full_wait`` (``no_plan``): no ``need``; a tile waits for ALL of every source's chunks,
    ``level[s] >= expected[s]``.
    ``xcd_n`` (``xcd_order``, N = GEMM1 n-tiles per m-tile; 0 = off): a published m-tile t of
    expert e also appends its work items t * N + n to XCD list (e * N + n) mod 8 (an LDS count per
    list), so slice (e, n) always runs on one XCD. Per round: entries, then the 8 list tails, then
    the ready-queue tail (a worker that sees the whole queue published knows the lists are final).
    ``fast`` (when its table fits the LDS, ``sched_lds_words(need_words=...)``): the same tiles in the same order,
    sooner: ``need`` is read once into LDS (after ``ldone`` it does not change), a slice's prefix count is a wave
    scan, and the tail is published after every slice that added tiles, not once per round (the first tiles do
    not wait for a pass over every slice). -7 / -40 / -18 us at 2048 / 4096 / 8192 tokens per rank (uniform).
    """
    npes, epr = arena.npes, arena.experts_per_rank
    OFF_NEED = arena.off_need
    PUB = 1 << 30
    W_CNT = max_tiles + 1
    W_F = max_tiles + 2
    W_X = max_tiles + 2 + SCHED_WAVE_LANES
    W_NEED = W_X + 8  # ``fast``: need[s * epr + e]

    def lw(i):
        return L + fx.Int64(i) * fx.Int64(4)

    def lld(i):
        return fx.Int32(comm_ops.load_i32_lds(lw(i)))

    def lst(i, v):
        comm_ops.store_i32_lds(lw(i), v)

    def stamp(buf, slot):
        """``trace``: the 100 MHz clock into ``buf[trace_base + slot]``, by lane 0 only (after the
        wave's own sync point, so it never changes what the wave does)."""
        if const_expr(trace):
            if lane == fx.Int32(0):
                buf[trace_base + fx.Int32(slot)] = memrealtime()

    def stamp_nt(buf, v):
        if const_expr(trace):
            if lane == fx.Int32(0):
                buf[trace_base + fx.Int32(SCH_TR_NT)] = fx.Int64(v)

    sched = fx.Int64(arg_sched)
    comm_ops.spin_until_ge_i32_agent(sched + fx.Int64(SCH_LDONE * 4), fx.Int32(nb))
    stamp(trace_buf, SCH_TR_LDONE)
    comm_ops.fence_system_acquire()
    total_q = nv_rsrc[fx.Int32(0)] // fx.Int32(sbm)
    for t in range(lane, total_q, fx.Int32(SCHED_WAVE_LANES)):
        t = fx.Int32(t)
        lst(t, expert_of(t))
    if const_expr(xcd_n):
        if lane < fx.Int32(8):
            lst(fx.Int32(W_X) + lane, fx.Int32(0))
    if const_expr(fast and not full_wait):
        for i_ in range(lane, fx.Int32(npes * epr), fx.Int32(SCHED_WAVE_LANES)):
            i_ = fx.Int32(i_)
            lst(
                fx.Int32(W_NEED) + i_,
                fx.Int32(
                    comm_ops.load_i32_global_system(
                        win + fx.Int64(OFF_NEED) + fx.Int64(i_) * fx.Int64(4)
                    )
                ),
            )
    rocdl.s_waitcnt(0)
    stamp(trace_buf, SCH_TR_INIT)
    stamp_nt(trace_buf, total_q)
    n_slices = (total_q + fx.Int32(SCHED_WAVE_LANES - 1)) // fx.Int32(SCHED_WAVE_LANES)
    tail = fx.Int32(0)
    seen = fx.Int32(0)  # trace: bit s = chunk 0 of source s already stamped
    rnd = fx.Int32(0)  # trace: rounds done
    stamp(trace_buf, SCH_TR_R0)
    while tail < total_q:
        lvl = [None] * npes
        for s_ in range_constexpr(npes):
            if const_expr(s_ != rank):
                lvl[s_] = fx.Int64(
                    comm_ops.load_i64_acquire(
                        fx.Int64(sdma.signal_slot(fx.Int32(s_), 0))
                    )
                )
        if const_expr(trace):
            for s_ in range_constexpr(npes):
                if const_expr(s_ != rank):
                    hit = (
                        fx.Int32(lvl[s_]) - (sig_base[fx.Int32(s_)] + fx.Int32(1))
                    ) >= fx.Int32(0)
                    fresh = hit & (
                        ((seen // fx.Int32(1 << s_)) % fx.Int32(2)) == fx.Int32(0)
                    )
                    if fresh:
                        stamp(trace_buf, SCH_TR_SRC0 + s_)
                    seen = seen + fresh.select(fx.Int32(1 << s_), fx.Int32(0))
        pos = tail
        for j in range(fx.Int32(0), n_slices, fx.Int32(1)):
            t = fx.Int32(j) * fx.Int32(SCHED_WAVE_LANES) + lane
            w = fx.Int32(0)
            if t < total_q:
                w = lld(t)
            pending = (t < total_q) & (w < fx.Int32(PUB))
            e = w % fx.Int32(65536)
            ok = fx.Int32(1)
            for s_ in range_constexpr(npes):
                if const_expr(s_ != rank):
                    if pending:
                        if const_expr(full_wait):
                            # no_plan: an expert's rows can be anywhere in the run: all of it
                            need = fx.Int32(0)
                        elif const_expr(fast):
                            need = lld(fx.Int32(W_NEED + s_ * epr) + e)
                        else:
                            need = fx.Int32(
                                comm_ops.load_i32_global_system(
                                    win
                                    + fx.Int64(OFF_NEED)
                                    + fx.Int64(fx.Int32(s_ * epr) + e) * fx.Int64(4)
                                )
                            )
                        good = (
                            (
                                (fx.Int32(lvl[s_]) - expected[fx.Int32(s_)])
                                >= fx.Int32(0)
                            )
                            if full_wait
                            else (
                                (fx.Int32(lvl[s_]) - (sig_base[fx.Int32(s_)] + need))
                                >= fx.Int32(0)
                            )
                        )
                        ok = good.select(ok, fx.Int32(0))
            nf = (pending & (ok != fx.Int32(0))).select(fx.Int32(1), fx.Int32(0))
            if const_expr(fast):
                incl = _wave_inclusive_scan_i32(nf, lane)
                cnt = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), incl)),
                    )
                )
                if nf > fx.Int32(0):
                    comm_ops.store_i32_global_system_monotonic(
                        sched
                        + fx.Int64(SCH_RQ * 4)
                        + fx.Int64(pos + incl - nf) * fx.Int64(4),
                        t,
                    )
                    lst(t, w + fx.Int32(PUB))
                    if const_expr(xcd_n):
                        for n_ in range_constexpr(xcd_n):
                            xy = (e * fx.Int32(xcd_n) + fx.Int32(n_)) % fx.Int32(8)
                            xp = fx.Int32(
                                comm_ops.atomic_add_lds(
                                    lw(fx.Int32(W_X) + xy), fx.Int32(1)
                                )
                            )
                            comm_ops.store_i32_global_system_monotonic(
                                sched
                                + fx.Int64(xcd_base + SCH_XLISTS) * fx.Int64(4)
                                + fx.Int64(xy * fx.Int32(xcd_cap) + xp) * fx.Int64(4),
                                t * fx.Int32(xcd_n) + fx.Int32(n_),
                            )
                if cnt > fx.Int32(0):
                    # this slice's entries (and list entries) are in memory before the tails say so
                    rocdl.s_waitcnt(0)
                    if const_expr(xcd_n):
                        if lane < fx.Int32(8):
                            comm_ops.store_i32_global_system_monotonic(
                                sched
                                + fx.Int64(xcd_base + SCH_XTAIL) * fx.Int64(4)
                                + fx.Int64(lane) * fx.Int64(128),
                                lld(fx.Int32(W_X) + lane),
                            )
                        rocdl.s_waitcnt(vmcnt=0)
                    if lane == fx.Int32(0):
                        comm_ops.store_i32_global_system_monotonic(
                            sched + fx.Int64(SCH_TAIL * 4), pos + cnt
                        )
            else:
                # a prefix count over the lanes, through LDS (the wave runs in lockstep)
                lst(fx.Int32(W_F) + lane, nf)
                if lane == fx.Int32(0):
                    lst(W_CNT, fx.Int32(0))
                rocdl.s_waitcnt(0)
                if nf > fx.Int32(0):
                    comm_ops.atomic_add_lds(lw(W_CNT), fx.Int32(1))
                rocdl.s_waitcnt(0)
                cnt = lld(W_CNT)
                if cnt > fx.Int32(0):
                    pre = fx.Int32(0)
                    for i in range(fx.Int32(0), lane, fx.Int32(1)):
                        pre = pre + lld(fx.Int32(W_F) + fx.Int32(i))
                    if nf > fx.Int32(0):
                        comm_ops.store_i32_global_system_monotonic(
                            sched
                            + fx.Int64(SCH_RQ * 4)
                            + fx.Int64(pos + pre) * fx.Int64(4),
                            t,
                        )
                        lst(t, w + fx.Int32(PUB))
                        if const_expr(xcd_n):
                            for n_ in range_constexpr(xcd_n):
                                xy = (e * fx.Int32(xcd_n) + fx.Int32(n_)) % fx.Int32(8)
                                xp = fx.Int32(
                                    comm_ops.atomic_add_lds(
                                        lw(fx.Int32(W_X) + xy), fx.Int32(1)
                                    )
                                )
                                comm_ops.store_i32_global_system_monotonic(
                                    sched
                                    + fx.Int64(xcd_base + SCH_XLISTS) * fx.Int64(4)
                                    + fx.Int64(xy * fx.Int32(xcd_cap) + xp)
                                    * fx.Int64(4),
                                    t * fx.Int32(xcd_n) + fx.Int32(n_),
                                )
            pos = pos + cnt
        if pos > tail:
            # the queue entries are in memory before the tail says so
            rocdl.s_waitcnt(vmcnt=0)
            if const_expr(xcd_n):
                # the 8 list tails, in memory before the ready-queue tail
                rocdl.s_waitcnt(0)
                if lane < fx.Int32(8):
                    comm_ops.store_i32_global_system_monotonic(
                        sched
                        + fx.Int64(xcd_base + SCH_XTAIL) * fx.Int64(4)
                        + fx.Int64(lane) * fx.Int64(128),
                        lld(fx.Int32(W_X) + lane),
                    )
                rocdl.s_waitcnt(vmcnt=0)
            if lane == fx.Int32(0):
                comm_ops.store_i32_global_system_monotonic(
                    sched + fx.Int64(SCH_TAIL * 4), pos
                )
            if tail == fx.Int32(0):
                stamp(trace_buf, SCH_TR_FIRST)  # first tile(s) published
            if pos == total_q:
                stamp(trace_buf, SCH_TR_LAST)  # the last one
            for ci in range_constexpr(len(SCH_CURVE)):
                if (tail < fx.Int32(SCH_CURVE[ci])) & (pos >= fx.Int32(SCH_CURVE[ci])):
                    stamp(trace_buf, SCH_TR_CUR0 + ci)
        else:
            rocdl.s_sleep(2)
        if const_expr(trace):
            if rnd == fx.Int32(0):
                stamp(trace_buf, SCH_TR_R1)
            rnd = rnd + fx.Int32(1)
        tail = pos


class Stage1SdmaPrepare:
    """The stage1 state of one rank for the one-launch layer: the cco window ``[ S | R | ... ]``
    (``Arena``), its device communicator, and the counters, barriers and scheduler words the
    fused prepare, the receiver's layout and the ready-first GEMM1 use.

    Collective constructor (it creates the cco window). ``max_tok`` is the most tokens a rank
    sends per call; ``chunk_rows`` the rows of one put. Every counter starts at zero; each
    call leaves the per-call ones at zero and advances the never-reset ones (barriers, the
    running signal totals) on the device.
    """

    def __init__(
        self,
        comm,
        *,
        experts,
        topk,
        hidden,
        max_tok,
        chunk_rows,
        early_chunks,
        head_rows,
        num_cu,
    ):
        import torch
        from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
        from mori.tensor_utils import from_gpu_ptr

        self.rank, self.npes = comm.rank, comm.nranks
        if experts % self.npes:
            raise ValueError("experts must divide evenly over the ranks")
        self.epr, self.topk, self.hidden, self.max_tok = (
            experts // self.npes,
            topk,
            hidden,
            max_tok,
        )
        self.arena = a = Arena(
            self.npes,
            max_tok,
            hidden,
            chunk_rows,
            topk,
            self.epr,
            early_chunks,
            head_rows=int(head_rows),
        )
        a.check()
        self.mem = self.win = self.dev_comm = None
        dev = torch.device("cuda", torch.cuda.current_device())
        self.mem = comm.alloc_mem(a.total_bytes)
        self.win = comm.register_window(self.mem.ptr, self.mem.size)
        # Zero the flags, counts and staging the peers bump or fill before this rank first runs.
        from_gpu_ptr(self.mem.ptr, (a.total_bytes,), torch.uint8).zero_()
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        reqs.sdma_queue_count = 1
        self.dev_comm = comm.create_dev_comm(reqs)

        i32 = dict(dtype=torch.int32, device=dev)
        self.rowpos = torch.empty(max_tok * self.npes, **i32)
        self.row_tok = torch.empty(self.npes * max_tok, **i32)
        self.cnt = torch.empty(self.npes, **i32)
        self.cum = torch.empty(self.npes * self.epr, **i32)
        # Left at zero by every call, so zero from the start: the plan's counters; and the grid
        # barriers', which are never reset.
        self.hist = torch.zeros(experts, **i32)
        self.cursor = torch.zeros(
            experts + self.npes, **i32
        )  # plan's | route staging's per dst
        # One block per CU for the quant waves, less the comm workgroup.
        self.quant_blocks = num_cu - 1
        n_groups = (self.quant_blocks + 1 + BAR_GROUP - 1) // BAR_GROUP
        self.bar = torch.zeros(3 * (n_groups + 1) * BAR_STRIDE, **i32)
        # The prepare's blocks-done counter (never reset).
        n_dg = (self.quant_blocks + BAR_GROUP - 1) // BAR_GROUP
        self.done = torch.zeros((n_dg + 1) * BAR_STRIDE, **i32)
        # Per (expert, source) cells of the layout (left at zero by every call); GEMM2's
        # plan-free inputs live behind them (``pf``): the [source][expert] counts, then
        # land_off[p].
        EP = self.epr * self.npes
        self.lhist = torch.zeros(3 * EP + self.npes, **i32)
        self.lcursor = torch.zeros(EP, **i32)
        self.pf = self.lhist[2 * EP :]
        # The ready-first tile scheduler's words (``SCH_*``), with the 8 per-XCD lists behind
        # the ready queue (``sched_xcd_base``).
        self.sched_on = self.xcd_on = True
        assert sched_tiles_max(a) == (a.max_routes + 15) // 16 + self.epr
        n_sched = sched_xcd_base(a) + SCH_XZERO + 8 * sched_xcd_cap(a)
        self.sched = torch.zeros(n_sched, **i32)
        # The fused GEMM1 runs the layout in its ``num_cu - 1`` compute workgroups; its grid
        # barrier's counters (never reset: a counter's launch number is ``old // size``).
        self.fused_nb = num_cu - 1
        n_fgroups = (self.fused_nb + BAR_GROUP - 1) // BAR_GROUP
        self.fbar = torch.zeros(2 * (n_fgroups + 1) * BAR_STRIDE, **i32)
        # The workers' one-way arrivals at the end of their quant (never reset: comm reads the
        # value before the first grid barrier and waits for ``+ quant_blocks``).
        self.qdone = torch.zeros(BAR_STRIDE, **i32)
        # Running totals the GEMM1 gate waits for: signals per source, then route flags; and the
        # signal totals as they were before this call. The fused GEMM1 arms them on the device.
        self.expected = torch.zeros(2 * self.npes, **i32)
        self.sig_base = torch.zeros(self.npes, **i32)
        self.rowmap = from_gpu_ptr(
            self.mem.ptr + a.off_rowmap, (a.max_routes,), torch.int32
        )
        # Not built in: the stage1 trace stamps and the plan-less prepare.
        self.trace, self.trace_buf, self.no_plan = False, None, False
        self.split, self.unroll = 3, 1
        torch.cuda.synchronize()
        comm.barrier()

    def fused_layout_args(self, tables):
        """What the fused GEMM1 needs besides its own arguments (``run_gemm1_sdma(fuse=...)``):
        the layout's counters and barrier, and the tables it writes (``tables``: the operator's
        ``_Stage1Tables``)."""
        t = tables
        return dict(
            hist=self.lhist.data_ptr(),
            cursor=self.lcursor.data_ptr(),
            lbar=self.fbar.data_ptr(),
            srcmap=t.srcmap.data_ptr(),
            wts=t.wts.data_ptr(),
            eids=t.sorted_expert_ids.data_ptr(),
            trb=t.tile_row_base.data_ptr(),
            tib=t.tile_input_base.data_ptr(),
            nv=t.num_valid.data_ptr(),
            met=t.max_expert_tiles.data_ptr(),
            ete=t.expert_tile_end.data_ptr(),
        )

    def fused_prepare_args(self, x, ids, wts, *, route_state=None):
        """What the fused GEMM1 needs to run the prepare itself (``run_gemm1_sdma(fuse=...)``,
        under the key ``"prepare"``): the inputs and the prepare's state, as pointers.
        """
        tokens = int(x.shape[0])
        if tokens > self.max_tok:
            raise ValueError(f"tokens={tokens} > max_tok={self.max_tok}")
        if route_state is not None and self.trace:
            raise ValueError("cannot pass route_state when prepare trace is enabled")
        return dict(
            ids=ids.data_ptr(),
            x=x.data_ptr(),
            row_tok=self.row_tok.data_ptr(),
            rowpos=self.rowpos.data_ptr(),
            cum=self.cum.data_ptr(),
            hist=self.hist.data_ptr(),
            cursor=self.cursor.data_ptr(),
            bar=self.bar.data_ptr(),
            wts=wts.data_ptr(),
            trace=0 if route_state is None else route_state.data_ptr(),
            done=self.done.data_ptr(),
            qdone=self.qdone.data_ptr(),
            tokens=tokens,
        )

    def close(self):
        """Release the window and its memory. The dev comm is left to the communicator."""
        for h in (self.win, self.mem):
            if h is not None:
                h.close()
        self.win = self.mem = None
