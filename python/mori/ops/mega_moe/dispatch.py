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
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import ReductionOp, T

from ._vendor import comm_ops
from ._vendor.dispatch import _wave_inclusive_scan_i32, _wave_reduce_max_i32
from ._vendor.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from ._vendor.tensor_shim import buf_copy_store, ptr_buf_tensor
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
PHASES_VER = 30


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
    def total_bytes(self):
        return self.off_nchunks + _align128(self.npes * 4)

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
    advances by its size per launch, so the launch number is ``old // size``. Each counter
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
        old = fx.Int32(
            comm_ops.atomic_add_agent(
                bar_addr + fx.Int64(group) * fx.Int64(BAR_STRIDE * 4), fx.Int32(1)
            )
        )
        launch = old // size
        if old - launch * size == size - fx.Int32(1):
            comm_ops.atomic_add_agent(
                bar_addr + fx.Int64(n_groups) * fx.Int64(BAR_STRIDE * 4), fx.Int32(1)
            )
        comm_ops.spin_until_ge_i32_agent(
            bar_addr + fx.Int64(n_groups) * fx.Int64(BAR_STRIDE * 4),
            (launch + fx.Int32(1)) * n_groups,
        )
        if const_expr(acquire):
            comm_ops.fence_agent_acquire()
    fx.barrier()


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


@comm_ops.traced
def quant_token_rows(*, tid, w, nw, tokens, arg_x, arg_s, L, arena, split=3):
    """Workgroup ``w`` of ``nw`` quantises its tokens (``w``, ``w + nw``, ...) of ``x``, each once, into row
    ``token`` of the token-major ``S`` (written through), whatever the token's routes: the copy engine puts those
    rows (``put_rows``) and the shared expert's units read them. ``L``: ``PREP_WAVES * QLS_STRIDE`` LDS bytes of
    this workgroup. The quant of ``make_prepare_phase``'s ``quant_items`` (the same numbers and store pattern),
    for one row per token and for workgroups that take no part in the plan. Every wave waits for nothing here: the
    caller waits for the stores (``s_waitcnt vmcnt(0)``) before it tells anyone."""
    hidden, rb = arena.hidden, arena.row_bytes
    groups = hidden // GROUP
    group_rounds = (groups + 63) // 64
    SPLIT = max(1, min(int(split), group_rounds))
    RPS = (group_rounds + SPLIT - 1) // SPLIT
    wave = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)
    lds_pay = fx.Int64(L) + fx.Int64(wave) * fx.Int64(QLS_STRIDE)
    lds_sc = lds_pay + fx.Int64(QLS_PAY)
    x_rsrc = create_buffer_resource_from_addr(fx.Int64(arg_x))
    s_rsrc = create_buffer_resource_from_addr(fx.Int64(arg_s), num_records_bytes=arena.n_rows * rb)
    n_items = ((tokens - w + fx.Int32(nw - 1)) // fx.Int32(nw)) * fx.Int32(SPLIT)
    # an item = (token, slice of its groups); ``SPLIT`` waves share a token
    for i0 in range(wave, n_items, fx.Int32(PREP_WAVES)):
        i = fx.Int32(i0)
        q = i // fx.Int32(SPLIT)
        sl = i - q * fx.Int32(SPLIT)
        t = w + q * fx.Int32(nw)
        x_dword = t * fx.Int32(hidden // 2)
        raws = []
        for k in range_constexpr(RPS):
            g = lane + fx.Int32(64) * (sl * fx.Int32(RPS) + fx.Int32(k))
            # past the last group a lane reads group 0 and stores nothing
            gc = (g < fx.Int32(groups)).select(g, fx.Int32(0))
            raws.append(_load_group(x_rsrc, x_dword + gc * fx.Int32(GROUP // 2)))
        quants = [_quantize_group(x_rsrc, None, raws[k]) for k in range_constexpr(RPS)]
        for k in range_constexpr(RPS):
            g0 = fx.Int32(64) * (sl * fx.Int32(RPS) + fx.Int32(k))
            _stage_round_lds(lds_pay, lds_sc, lane, quants[k][0], quants[k][1])
            comm_ops.wait_lds_wave()
            pieces, sc = _read_round_lds(lds_pay, lds_sc, lane)
            comm_ops.wait_lds_wave()
            _store_round(
                s_rsrc, pieces, sc, lane,
                t * fx.Int32(rb) + g0 * fx.Int32(GROUP),
                t * fx.Int32(rb) + fx.Int32(hidden) + g0, fx.Int32(groups) - g0,
            )

def direct_lds_bytes(arena):
    """LDS bytes ``make_direct_sort``'s phase uses in a workgroup."""
    return _align16((4 * arena.experts_per_rank + 2) * 4)


def direct_order_lds_bytes(arena):
    """LDS bytes ``direct_put_ordered`` uses in its workgroup: per wave (a destination rank), the tokens per
    key and the slots taken."""
    return _align16(PREP_WAVES * 2 * arena.experts_per_rank * 4)


def _direct_hits(ids, t0, lane, tokens, d, epr, topk, rank=-1, tok=None):
    """Lane's token of the 64-token pass at ``t0`` (or ``tok``, the lane's token itself): (token, per k: (the
    route is for rank ``d``, global expert), the token's routes for the ranks below ``d`` other than ``rank``
    -- 0 when ``rank`` is not given).
    (Plain Python, run while its caller is traced: the loops and the ``if`` are the host's.)"""
    t = fx.Int32(t0) + lane if tok is None else fx.Int32(tok)
    ok = t < tokens
    tc = ok.select(t, fx.Int32(0))
    hits = []
    low = fx.Int32(0)
    for j in range(topk):
        g = ids[tc * fx.Int32(topk) + fx.Int32(j)]
        valid = ok & (g >= fx.Int32(0))
        dst = g // fx.Int32(epr)
        hits.append((valid & (dst == d), g))
        if rank >= 0:
            low = low + (valid & (dst < d) & (dst != fx.Int32(rank))).select(fx.Int32(1), fx.Int32(0))
    return tc, hits, low


def _direct_any(hits, topk):
    """The token has an expert on the destination."""
    has = hits[0][0]
    for j in range(1, topk):
        has = has | hits[j][0]
    return has


def _direct_key(hits, d, epr, topk):
    """The token's key for rank ``d`` (``hits`` of ``_direct_hits``): its lowest local expert there (``epr``
    when it has none). (Plain Python, as ``_direct_hits``.)"""
    key = fx.Int32(epr)
    for j in range(topk):
        e_j = hits[j][1] - d * fx.Int32(epr)
        key = (hits[j][0] & (e_j < key)).select(e_j, key)
    return key


@comm_ops.traced
def direct_put_rows(*, tid, tokens, arg_ids, arg_dev_comm, arg_win, rank, arena, epr, ready_addr, ready_count,
                    np_total=1, np_idx=0, putd_addr=0, routed_addr=0, routed_count=0, nq=1, dev=None):
    """The direct dispatch's puts, by the waves of workgroups that do nothing else meanwhile: wave ``d``
    sends rank ``d`` the rows of the tokens that have an expert there, straight from the token-major ``S``
    (row ``token``) to the SAME row of its run in ``d``'s ``R`` (a run has ``cap`` rows: no row is placed, so
    nothing is counted first), a row per SDMA packet, one put call per 64 tokens. It needs the routing ids
    only. It starts when every token row is quantised (``ready_addr`` has reached ``ready_count``). A last
    16-byte put carries the ONE remote signal of the run (the same queue, so after every row): the receiver's
    GEMM1 waits for that signal only (``scheduler_phase(full_wait=True)``).

    ``np_total`` workgroups share the puts: workgroup ``np_idx`` takes the 64-token passes ``np_idx``,
    ``np_idx + np_total``, ... Workgroup 0 posts the signal, after the others have posted their rows (each
    adds 1 to the i32 at ``putd_addr + 4 d``). ``routed_count``: the ids come from the in-kernel router, ready
    when the i32 at ``routed_addr`` has reached it.

    ``nq`` SDMA queues per peer (a queue of its own copy engine where the driver gives one): workgroup
    ``np_idx`` posts on queue ``np_idx % nq``. The one signal stays on queue 0: a workgroup on another queue
    waits until that queue has run its copies (``quiet_queue``) before it reports its rows posted.

    ``dev`` (DEV, ``gemm1``'s ``dev_sig``): ``dev(k, d)`` stamps the clock of wave ``d``: 0 the rows are
    quantised (before the first put), 1 the last row put call has returned, 2 the signal put has."""
    import mori.cco.device.flydsl as cco

    npes, topk = arena.npes, arena.topk
    ids = ptr_buf_tensor(arg_ids, fx.Int32)
    sdma = cco.DevComm(arg_dev_comm).sdma()
    d = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)
    if (d < fx.Int32(npes)) & (d != fx.Int32(rank)):
        if lane == fx.Int32(0):
            comm_ops.spin_until_ge_i32_system(fx.Int64(ready_addr), fx.Int32(ready_count))
            if const_expr(routed_addr):
                comm_ops.spin_until_ge_i32_system(fx.Int64(routed_addr), fx.Int32(routed_count))
        qid = np_idx % fx.Int32(nq)
        if const_expr(dev is not None):
            dev(0, d)
        for t0 in range(np_idx * fx.Int32(64), tokens, fx.Int32(np_total * 64)):
            tc, hits, _low = _direct_hits(ids, t0, lane, tokens, d, epr, topk)
            if _direct_any(hits, topk):
                _put_row(sdma, arg_win, d, tc, tc, rank=rank, arena=arena, cco=cco, signal=False, qid=qid)
        if const_expr(dev is not None):
            dev(1, d)
        if lane == fx.Int32(0):
            if np_idx == fx.Int32(0):
                if const_expr(np_total > 1):
                    # every other put workgroup has posted its rows for d
                    comm_ops.spin_until_ge_i32_system(
                        fx.Int64(putd_addr) + fx.Int64(d) * fx.Int64(4), fx.Int32(np_total - 1))
                # 16 bytes of the unused ``wts`` words: the copy only carries the signal
                sdma.put(
                    d, arg_win, fx.Int64(arena.off_wts + rank * 64), arg_win, fx.Int64(arena.off_wts),
                    fx.Int64(16), 0, coop=cco.CoopScope.THREAD, local_signal=False, remote_signal=True,
                )
            else:
                if const_expr(nq > 1):
                    if qid != fx.Int32(0):
                        # the signal's queue does not order these copies: they are done before it is posted
                        sdma.quiet_queue(d, qid)
                comm_ops.atomic_add_agent(fx.Int64(putd_addr) + fx.Int64(d) * fx.Int64(4), fx.Int32(1))
        if const_expr(dev is not None):
            dev(2, d)


@comm_ops.traced
def direct_put_ordered(*, tid, tokens, arg_ids, arg_dev_comm, arg_win, arg_order, L, rank, arena, epr, ready_addr,
                       ready_count, dev=None):
    """The direct dispatch's puts in the order the receiver's GEMM1 uses the rows ("ordered landing"), by the
    waves of ONE workgroup: wave ``d`` sends rank ``d`` its rows in ascending KEY order -- the key of a token
    is its lowest local expert on ``d`` -- 64 rows a put call, a remote signal with EVERY call (a chunk). A
    row keeps its place (row ``token`` of the run, as ``direct_put_rows``): only the order of the posts
    changes. So every row that expert ``e`` of ``d`` needs from this rank is among the first ``P(e)`` rows
    posted (``P(e)`` = this rank's tokens with a key <= ``e``) and has landed once ``d`` has seen
    ``ceil(P(e) / 64)`` signals of this call: ``make_direct_sort(ordered=True)`` publishes that count per
    expert and ``scheduler_phase(full_wait=False)`` gates the expert's tiles on it.

    The wave sorts its tokens itself, while the token rows are quantised (a counting sort: tokens per key by
    LDS atomics, a scan, then token ``t`` into ``order[d * cap + place]``; ``arg_order``: ``npes * cap`` int32
    that only this workgroup uses, written and read back by the same wave). Then it waits for the rows
    (``ready_addr`` has reached ``ready_count``) and posts. One wave per destination: several workgroups on
    one queue would break "signal n = the first n chunks". ``L``: ``direct_order_lds_bytes`` LDS bytes of this
    workgroup. The window must be uncached: a landed row shares a 128 B line with rows still in flight.

    ``dev`` (DEV): as ``direct_put_rows``, and ``dev(3, d)`` when the wave's sort is done."""
    import mori.cco.device.flydsl as cco

    npes, topk, cap = arena.npes, arena.topk, arena.cap
    ids = ptr_buf_tensor(arg_ids, fx.Int32)
    order = ptr_buf_tensor(arg_order, fx.Int32)
    sdma = cco.DevComm(arg_dev_comm).sdma()
    d = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)
    l_cnt = fx.Int64(L) + fx.Int64(d) * fx.Int64(2 * epr * 4)   # this wave's: tokens per key, then a key's start
    l_cur = l_cnt + fx.Int64(epr * 4)                           # slots taken per key
    if (d < fx.Int32(npes)) & (d != fx.Int32(rank)):
        if lane < fx.Int32(epr):
            comm_ops.store_i32_lds(l_cnt + fx.Int64(lane) * fx.Int64(4), fx.Int32(0))
            comm_ops.store_i32_lds(l_cur + fx.Int64(lane) * fx.Int64(4), fx.Int32(0))
        comm_ops.wait_lds_wave()
        # 1. tokens per key
        for t0 in range(fx.Int32(0), tokens, fx.Int32(64)):
            tc, hits, _low = _direct_hits(ids, t0, lane, tokens, d, epr, topk)
            if _direct_any(hits, topk):
                comm_ops.atomic_add_lds(
                    l_cnt + fx.Int64(_direct_key(hits, d, epr, topk)) * fx.Int64(4), fx.Int32(1))
        comm_ops.wait_lds_wave()
        kl = (lane < fx.Int32(epr)).select(lane, fx.Int32(0))
        hk = (lane < fx.Int32(epr)).select(
            fx.Int32(comm_ops.load_i32_lds(l_cnt + fx.Int64(kl) * fx.Int64(4))), fx.Int32(0))
        cumk = _wave_inclusive_scan_i32(hk, lane)
        n_d = fx.Int32(rocdl.readlane(T.i32, cumk, fx.Int32(63)))   # this rank's rows for d
        if lane < fx.Int32(epr):
            comm_ops.store_i32_lds(l_cnt + fx.Int64(lane) * fx.Int64(4), cumk - hk)
        comm_ops.wait_lds_wave()
        # 2. the tokens in key order (inside a key: the atomics' order)
        for u0 in range(fx.Int32(0), tokens, fx.Int32(64)):
            tc2, hits2, _low2 = _direct_hits(ids, u0, lane, tokens, d, epr, topk)
            if _direct_any(hits2, topk):
                key2 = _direct_key(hits2, d, epr, topk)
                slot2 = fx.Int32(comm_ops.atomic_add_lds(l_cur + fx.Int64(key2) * fx.Int64(4), fx.Int32(1)))
                place2 = fx.Int32(comm_ops.load_i32_lds(l_cnt + fx.Int64(key2) * fx.Int64(4))) + slot2
                order[d * fx.Int32(cap) + place2] = tc2
        # (this wave's own stores, which it reads back below)
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        if const_expr(dev is not None):
            dev(3, d)
        if lane == fx.Int32(0):
            comm_ops.spin_until_ge_i32_system(fx.Int64(ready_addr), fx.Int32(ready_count))
        if const_expr(dev is not None):
            dev(0, d)
        # 3. a chunk (64 rows) a put call, each with its remote signal
        for p0 in range(fx.Int32(0), n_d, fx.Int32(64)):
            if fx.Int32(p0) + lane < n_d:
                tok3 = fx.Int32(order[d * fx.Int32(cap) + fx.Int32(p0) + lane])
                _put_row(sdma, arg_win, d, tok3, tok3, rank=rank, arena=arena, cco=cco, signal=True)
        if const_expr(dev is not None):
            dev(1, d)
            dev(2, d)


@comm_ops.traced
def direct_arm(*, tid, arm, npes, epr, armed_addr):
    """The comm workgroup arms the call (as ``make_prepare_phase``'s ``arm``), then sets ``armed_addr`` (an
    i32) to 1: the workgroups that run the layout wait for it. The kernel puts it back to 0 at its end."""
    a_sig, a_exp, a_sch, a_xb = arm
    if tid < fx.Int32(npes):
        ex_t = ptr_buf_tensor(a_exp, fx.Int32)
        comm_ops.store_i32_global_system_monotonic(
            fx.Int64(a_sig) + fx.Int64(tid) * fx.Int64(4), fx.Int32(ex_t[tid]))
        comm_ops.store_i32_global_system_monotonic(
            fx.Int64(a_exp) + fx.Int64(fx.Int32(npes) + tid) * fx.Int64(4),
            fx.Int32(ex_t[fx.Int32(npes) + tid]) + fx.Int32(epr))
    if tid < fx.Int32(SCH_ZERO):
        comm_ops.store_i32_global_system_monotonic(fx.Int64(a_sch) + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
    if const_expr(a_xb >= 0):
        if tid < fx.Int32(SCH_XZERO):
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(a_sch) + fx.Int64(fx.Int32(a_xb) + tid) * fx.Int64(4), fx.Int32(0))
    # the arm is in memory (written through): the layout's workgroups may read it
    rocdl.s_waitcnt(vmcnt=0)
    fx.barrier()
    if tid == fx.Int32(0):
        comm_ops.store_i32_global_system_monotonic(fx.Int64(armed_addr), fx.Int32(1))


@comm_ops.traced
def direct_token_stage(*, lane, row, oid, wbits, cur_addr, arg_win, rank, arena, epr):
    """Lane ``k < topk`` of the wave of token ``row`` (its route: global expert ``oid``, weight bits ``wbits``):
    the route goes straight into its destination's staging segment, at the next slot of this rank's cursor for
    that destination (``cur_addr``: one i32 per rank, system-scope atomics: a publisher reads them from another
    compute unit). Unsorted: ``layout_small`` sorts. A token's 6 routes are 6 stores from its own compute
    unit: a compute unit stores ~13 M routes a second to a peer, so tokens stage side by side."""
    import mori.cco.device.flydsl as cco

    w = cco.Window(arg_win)
    if (lane < fx.Int32(arena.topk)) & (oid >= fx.Int32(0)):
        d = oid // fx.Int32(epr)
        slot = fx.Int32(comm_ops.atomic_add_system(fx.Int64(cur_addr) + fx.Int64(d) * fx.Int64(4), fx.Int32(1)))
        at = fx.Int64(w.lsa_ptr(d, arena.off_stage)) + fx.Int64(
            fx.Int32(rank * arena.stage_routes) + slot) * fx.Int64(16)
        comm_ops.store_i32_global_system_monotonic(at, oid - d * fx.Int32(epr))
        # a row for myself is read in place (row ``token`` of S), one for another rank from its R
        comm_ops.store_i32_global_system_monotonic(
            at + fx.Int64(4), (d == fx.Int32(rank)).select(row, fx.Int32(arena.n_rows + rank * arena.cap) + row))
        comm_ops.store_i32_global_system_monotonic(at + fx.Int64(8), wbits)
        comm_ops.store_i32_global_system_monotonic(
            at + fx.Int64(12), (fx.Int32(rank * arena.cap) + row) | (lane << fx.Int32(24)))


@comm_ops.traced
def direct_token_rows(*, lane, row, oid, arg_dev_comm, arg_win, rank, arena, epr):
    """Lane ``k < topk`` of the wave of token ``row`` (route ``k``: global expert ``oid``): the token's row to the
    rank of the route, once per rank (the lowest lane of a rank), as an SDMA packet PLACED WITHOUT A DOORBELL
    (``aggregate``): the packets of a destination collect in its queue while the tokens are routed, and
    ``direct_publish`` rings the queue once. The row need not be quantised yet: the engine reads it after the
    doorbell. Row ``token`` of ``S`` goes to row ``token`` of this rank's run in the destination's ``R``."""
    import mori.cco.device.flydsl as cco

    topk, rb, cap = arena.topk, arena.row_bytes, arena.cap
    sdma = cco.DevComm(arg_dev_comm).sdma()
    dst = oid // fx.Int32(epr)
    valid = (lane < fx.Int32(topk)) & (oid >= fx.Int32(0)) & (dst != fx.Int32(rank))
    vi = valid.select(fx.Int32(1), fx.Int32(0))
    dup = fx.Int32(0)
    for j in range_constexpr(topk - 1):
        # a lower lane already sends the row to this rank
        dj = fx.Int32(rocdl.readlane(T.i32, dst, fx.Int32(j)))
        vj = fx.Int32(rocdl.readlane(T.i32, vi, fx.Int32(j)))
        dup = dup | ((fx.Int32(j) < lane) & (dj == dst) & (vj != fx.Int32(0))).select(fx.Int32(1), fx.Int32(0))
    if valid & (dup == fx.Int32(0)):
        sdma.put(
            dst, arg_win, fx.Int64(arena.off_r + rank * cap * rb) + fx.Int64(row) * fx.Int64(rb),
            arg_win, fx.Int64(arena.off_s) + fx.Int64(row) * fx.Int64(rb), fx.Int64(rb), 0,
            coop=cco.CoopScope.THREAD, local_signal=False, remote_signal=False, aggregate=True,
        )


@comm_ops.traced
def direct_publish(*, tid, d, cur_addr, done_addr, done_count, arg_win, rank, arena, epr, arg_dev_comm=None,
                   ready_addr=0, ready_count=0, placed_addr=0):
    """The workgroup of destination ``d`` (token-level staging): when every token's routes are staged (the
    i32 at ``done_addr`` has reached ``done_count``), thread 0 publishes this rank's route count for ``d`` (its
    cursor), ``land_off`` (the routes for the ranks below ``d`` other than me) and the one signal to come, and
    bumps ``d``'s flag.

    ``arg_dev_comm`` (the tokens placed their rows with ``direct_token_rows``): beside the publication, the
    first lane of wave 1 rings ``d``'s queue ONCE for the whole run, after the run's signal packet: when every
    token has placed its packets (the i32 at ``placed_addr`` has reached ``done_count``: no packet is half
    written) and every token row is quantised (``ready_addr`` has reached ``ready_count``)."""
    import mori.cco.device.flydsl as cco

    w = cco.Window(arg_win)
    if const_expr(arg_dev_comm is not None):
        if (tid == fx.Int32(64)) & (d != fx.Int32(rank)):
            sdma = cco.DevComm(arg_dev_comm).sdma()
            comm_ops.spin_until_ge_i32_system(fx.Int64(placed_addr), done_count)
            comm_ops.spin_until_ge_i32_system(fx.Int64(ready_addr), ready_count)
            # 16 bytes of the unused ``wts`` words: the copy only carries the signal, after every row
            sdma.put(
                d, arg_win, fx.Int64(arena.off_wts + rank * 64), arg_win, fx.Int64(arena.off_wts),
                fx.Int64(16), 0, coop=cco.CoopScope.THREAD, local_signal=False, remote_signal=True,
                aggregate=True,
            )
            sdma.commit(d, 0)
    if tid == fx.Int32(0):
        comm_ops.spin_until_ge_i32_system(fx.Int64(done_addr), done_count)
        tot = fx.Int32(0)
        land = fx.Int32(0)
        for dd in range_constexpr(arena.npes):
            c = fx.Int32(comm_ops.load_i32_global_system(fx.Int64(cur_addr) + fx.Int64(dd * 4)))
            tot = (d == fx.Int32(dd)).select(c, tot)
            if const_expr(dd != rank):
                land = land + (fx.Int32(dd) < d).select(c, fx.Int32(0))
        comm_ops.store_i32_global_system_monotonic(
            fx.Int64(w.lsa_ptr(d, arena.off_scount)) + fx.Int64(rank * 4), tot)
        comm_ops.store_i32_global_system_monotonic(
            fx.Int64(w.lsa_ptr(d, arena.off_landoff)) + fx.Int64(rank * 4), land)
        comm_ops.store_i32_global_system_monotonic(
            fx.Int64(w.lsa_ptr(d, arena.off_nchunks)) + fx.Int64(rank * 4),
            (d != fx.Int32(rank)).select(fx.Int32(1), fx.Int32(0)))
        rocdl.s_waitcnt(vmcnt=0)
        comm_ops.atomic_add_system(fx.Int64(w.lsa_ptr(d, arena.off_flags)) + fx.Int64(rank * 4), fx.Int32(epr))


def make_direct_sort(*, rank, arena, epr, sort=True, ordered=False):
    """The direct dispatch's routes as code ONE workgroup runs for ONE destination rank ``d``: returns
    ``direct_sort``. No plan over the grid and no grid barrier: the workgroup's waves share its LDS and its
    barrier. The rows go out on their own (``direct_put_rows``, another workgroup). Wave ``w`` takes the
    tokens ``w, w + 8, ...``, 64 a pass (a few tokens are then spread over the waves, whose stores to the
    peer are what a pass costs):

    1. count this rank's routes for ``d`` per local expert (LDS atomics), and the routes for the ranks below
       ``d`` other than me (``land_off``);
    2. write the routes for ``d`` SORTED BY EXPERT into ``d``'s staging segment (``Arena.off_stage``; inside
       an expert in no defined order), and the per-expert counts into ``d``'s ``need`` words (the receiver's
       layout then needs no count of its own and no sort: ``layout_phase(sorted_routes=True)``). A route's row
       is its token's: row ``token`` of my run in ``d``'s ``R`` (my own: row ``token`` of ``S``, in place);
    3. publish the route count, ``land_off`` and one signal to come, and bump ``d``'s flag.

    ``sort`` False: ONE pass, no count: the routes go to the segment in the order the lanes take its slots
    (the receiver's ``layout_small`` counts and sorts them itself).

    ``ordered`` (with ``sort``; the rows go out with ``direct_put_ordered``): pass 1 also counts this rank's
    tokens per KEY (a token's lowest local expert on ``d``). The ``need`` word of expert ``e`` then holds its
    route count in the low 16 bits and, in the high 16, the chunks (signals) of this call that carry every
    row the expert needs from this rank: ``ceil(P(e) / 64)``, ``P(e)`` = the tokens with a key <= ``e``. The
    signals to come are ``ceil(tokens with a route on d / 64)``, one per put call.
    """
    import mori.cco.device.flydsl as cco

    npes, cap, topk = arena.npes, arena.cap, arena.topk
    arena.check()
    ARENA_KEY = repr(arena)
    SR = arena.stage_routes
    if npes > PREP_WAVES or epr > 64:
        raise ValueError("the direct dispatch has one put wave per rank and one lane per local expert")
    ORDERED = bool(ordered) and bool(sort)
    if ORDERED and cap >= 1 << 16:
        raise ValueError("ordered landing packs a route count and a chunk count into 16 bits each")

    # fmt: off
    @comm_ops.traced
    def direct_sort(*, tid, d, tokens, arg_ids, arg_wts, arg_win, L):
    # fmt: on
        _ = ARENA_KEY
        wave = tid // fx.Int32(64)
        lane = tid % fx.Int32(64)
        ids = ptr_buf_tensor(arg_ids, fx.Int32)
        weights = ptr_buf_tensor(arg_wts, fx.Float32)
        w = cco.Window(arg_win)
        l_cnt = fx.Int64(L)                       # routes per local expert of d
        l_base = l_cnt + fx.Int64(epr * 4)        # where an expert's routes start
        l_cur = l_base + fx.Int64(epr * 4)        # slots taken
        l_land = l_cur + fx.Int64(epr * 4)        # routes for the ranks below d other than me
        l_key = l_land + fx.Int64(8)              # ``ordered``: tokens per key

        if tid < fx.Int32(epr):
            comm_ops.store_i32_lds(l_cnt + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
            comm_ops.store_i32_lds(l_cur + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
            if const_expr(ORDERED):
                comm_ops.store_i32_lds(l_key + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
        if tid == fx.Int32(0):
            comm_ops.store_i32_lds(l_land, fx.Int32(0))
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.barrier()

        routes_d = fx.Int32(0)
        chunks_d = fx.Int32(1)   # signals to come: the one after every row, or (``ordered``) one per put call
        if const_expr(sort):
            # 1. count per expert
            for t0 in range(fx.Int32(0), (tokens + fx.Int32(PREP_WAVES - 1)) // fx.Int32(PREP_WAVES), fx.Int32(64)):
                tc, hits, low = _direct_hits(ids, None, lane, tokens, d, epr, topk, rank,
                                             tok=(fx.Int32(t0) + lane) * fx.Int32(PREP_WAVES) + wave)
                for j in range_constexpr(topk):
                    if hits[j][0]:
                        comm_ops.atomic_add_lds(
                            l_cnt + fx.Int64(hits[j][1] - d * fx.Int32(epr)) * fx.Int64(4), fx.Int32(1))
                if low > fx.Int32(0):
                    comm_ops.atomic_add_lds(l_land, low)
                if const_expr(ORDERED):
                    if _direct_any(hits, topk):
                        comm_ops.atomic_add_lds(
                            l_key + fx.Int64(_direct_key(hits, d, epr, topk)) * fx.Int64(4), fx.Int32(1))
            rocdl.s_waitcnt(lgkmcnt=0)
            fx.barrier()
            h = fx.Int32(0)
            if lane < fx.Int32(epr):
                h = fx.Int32(comm_ops.load_i32_lds(l_cnt + fx.Int64(lane) * fx.Int64(4)))
            cum = _wave_inclusive_scan_i32(h, lane)
            routes_d = fx.Int32(rocdl.readlane(T.i32, cum, fx.Int32(63)))
            need_w = h
            if const_expr(ORDERED):
                # P(e) = my tokens with a key <= e: expert e's rows are in the first ceil(P(e) / 64) chunks
                kl = (lane < fx.Int32(epr)).select(lane, fx.Int32(0))
                hk = (lane < fx.Int32(epr)).select(
                    fx.Int32(comm_ops.load_i32_lds(l_key + fx.Int64(kl) * fx.Int64(4))), fx.Int32(0))
                cumk = _wave_inclusive_scan_i32(hk, lane)
                chunks_d = (fx.Int32(rocdl.readlane(T.i32, cumk, fx.Int32(63))) + fx.Int32(63)) // fx.Int32(64)
                need_w = h | (((cumk + fx.Int32(63)) // fx.Int32(64)) << fx.Int32(16))
            if tid < fx.Int32(epr):
                comm_ops.store_i32_lds(l_base + fx.Int64(tid) * fx.Int64(4), cum - h)
                # the receiver's count of my routes for its expert ``tid`` (``ordered``: | chunks << 16)
                comm_ops.store_i32_global_system_monotonic(
                    fx.Int64(w.lsa_ptr(d, arena.off_need)) + fx.Int64(fx.Int32(rank * epr) + tid) * fx.Int64(4),
                    need_w)
            rocdl.s_waitcnt(lgkmcnt=0)
            fx.barrier()

        # 2. the routes into the destination's staging segment (``sort``: by expert)
        seg_at = fx.Int64(w.lsa_ptr(d, arena.off_stage)) + fx.Int64(rank * SR * 16)
        seg = ptr_buf_tensor(
            (fx.Int64(fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(seg_at >> fx.Int64(32))))) << fx.Int64(32))
            | (fx.Int64(fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(seg_at & fx.Int64(0xFFFFFFFF)))))
               & fx.Int64(0xFFFFFFFF)),
            fx.Int32, unit_elems=4, unit_stride=1)
        # (pass 2 has its own names: FlyDSL carries a name assigned in two dynamic regions between them)
        for u0 in range(fx.Int32(0), (tokens + fx.Int32(PREP_WAVES - 1)) // fx.Int32(PREP_WAVES), fx.Int32(64)):
            tc2, hits2, low2 = _direct_hits(ids, None, lane, tokens, d, epr, topk, -1 if sort else rank,
                                            tok=(fx.Int32(u0) + lane) * fx.Int32(PREP_WAVES) + wave)
            if const_expr(not sort):
                if low2 > fx.Int32(0):
                    comm_ops.atomic_add_lds(l_land, low2)
            # a row for myself is read in place (row ``token`` of S), one for another rank from its R
            row_at = (d == fx.Int32(rank)).select(tc2, fx.Int32(arena.n_rows + rank * cap) + tc2)
            for j in range_constexpr(topk):
                if hits2[j][0]:
                    e_local = hits2[j][1] - d * fx.Int32(epr)
                    if const_expr(sort):
                        slot = fx.Int32(
                            comm_ops.atomic_add_lds(l_cur + fx.Int64(e_local) * fx.Int64(4), fx.Int32(1)))
                        at_j = fx.Int32(comm_ops.load_i32_lds(l_base + fx.Int64(e_local) * fx.Int64(4))) + slot
                    else:
                        # (word 0 of the slot counters is the segment's)
                        at_j = fx.Int32(comm_ops.atomic_add_lds(l_cur, fx.Int32(1)))
                    wbits = fx.Vector.from_elements(
                        [weights[tc2 * fx.Int32(topk) + fx.Int32(j)]], fx.Float32).bitcast(fx.Int32)[0]
                    # the route's four words as ONE 16-byte store to the peer (a store a word costs ~4x)
                    buf_copy_store(
                        seg, at_j * fx.Int32(4),
                        fx.Vector.from_elements(
                            [e_local, row_at, wbits, (fx.Int32(rank * cap) + tc2) | fx.Int32(j << 24)], fx.Int32),
                        fx.Int32, 4, cache_modifier=SEND_CM)
        # the routes and counts are written through: retired = in memory
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        fx.barrier()

        # 3. publish: route count, land_off, the one signal to come; then the flag
        if tid == fx.Int32(0):
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(w.lsa_ptr(d, arena.off_scount)) + fx.Int64(rank * 4),
                routes_d if sort else fx.Int32(comm_ops.load_i32_lds(l_cur)))
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(w.lsa_ptr(d, arena.off_landoff)) + fx.Int64(rank * 4),
                fx.Int32(comm_ops.load_i32_lds(l_land)))
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(w.lsa_ptr(d, arena.off_nchunks)) + fx.Int64(rank * 4),
                (d != fx.Int32(rank)).select(chunks_d, fx.Int32(0)))
            rocdl.s_waitcnt(vmcnt=0)
            comm_ops.atomic_add_system(
                fx.Int64(w.lsa_ptr(d, arena.off_flags)) + fx.Int64(rank * 4), fx.Int32(epr))

    return direct_sort


def _chunk_rows(c, n, arena):
    """Device expressions: the rows ``[lo, hi)`` of chunk ``c`` of a run of ``n`` rows (``put_chunk``'s cut)."""
    CR, H = arena.chunk_rows, arena.head_rows
    if H > 0:
        head = c == fx.Int32(0)
        lo = head.select(fx.Int32(0), fx.Int32(H) + (c - fx.Int32(1)) * fx.Int32(CR))
        end = head.select(fx.Int32(H), fx.Int32(H) + c * fx.Int32(CR))
    else:
        lo = c * fx.Int32(CR)
        end = lo + fx.Int32(CR)
    return lo, (end < n).select(end, n)


def _put_row(sdma, win, peer, p, t, *, rank, arena, cco, signal, qid=0):
    """Lane: row ``t`` of ``S`` to place ``p`` of my run in ``peer``'s ``R``. Every active lane of the
    wave has the same peer, so the wave's rows are one reservation and one doorbell; ``signal``: one
    remote signal after the wave's copies."""
    rb, cap = arena.row_bytes, arena.cap
    sdma.put(
        peer,
        win,
        fx.Int64(arena.off_r + rank * cap * rb) + fx.Int64(p) * fx.Int64(rb),
        win,
        fx.Int64(arena.off_s) + fx.Int64(t) * fx.Int64(rb),
        fx.Int64(rb),
        qid,
        coop=cco.CoopScope.THREAD,
        local_signal=False,
        remote_signal=signal,
        same_queue=True,
    )


@comm_ops.traced
def put_rows(sdma, win, peer, lane, n, n_chunks, row_tok, *, rank, arena, cco):
    """Comm wave of ``peer``, every lane: put my run for it (``n`` rows, ``n_chunks`` chunks, cut as
    ``put_chunk`` cuts them) a row per packet. Place ``p`` of the run is row ``row_tok[peer][p]`` of
    ``S``. A chunk goes in put calls of 64 rows; its last put call carries the remote signal, which the
    engine runs after that call's copies, and so after the whole chunk (one queue, in order)."""
    cap = arena.cap
    for c in range(fx.Int32(0), n_chunks, fx.Int32(1)):
        lo, hi = _chunk_rows(fx.Int32(c), n, arena)
        last0 = lo + ((hi - lo - fx.Int32(1)) // fx.Int32(64)) * fx.Int32(64)
        # (no name is assigned both in the loop and in the if: FlyDSL would carry it between the regions)
        for p0 in range(lo, last0, fx.Int32(64)):
            _put_row(sdma, win, peer, fx.Int32(p0) + lane, row_tok[peer * fx.Int32(cap) + fx.Int32(p0) + lane],
                     rank=rank, arena=arena, cco=cco, signal=False)
        if last0 + lane < hi:
            _put_row(sdma, win, peer, last0 + lane, row_tok[peer * fx.Int32(cap) + last0 + lane],
                     rank=rank, arena=arena, cco=cco, signal=True)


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
    row_puts=False,
    ready_addr=0,
    ready_count=0,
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

    1. each block counts its tokens per ``g`` in LDS and adds them to ``hist[g]``;  grid
       barrier B1
    2. every block turns ``hist`` into per-``g`` bases and keeps ``cum`` (the rows with first
       expert ``<= e``) in its own LDS (block 0 also stores ``cum`` and ``cnt[d]``), and
       reserves its share of each ``g`` with one atomic on ``cursor[g]``;
    3. each token takes a slot of its block's share with an LDS atomic and stores
       ``rowpos[t, d]`` and ``row_tok[d, pos]``;  block barrier.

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
    block (LDS counts, one atomic per block on ``cursor[E + dst]``). Then ``need[rank * epr +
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

    ``row_puts`` (with ``fused``, not with ``no_plan``): one put per ROW instead of one per chunk. A
    token is quantised once, into row ``token`` of ``S`` (token-major: no copy per destination), and
    comm wave ``p`` puts row ``row_tok[p][pos]`` of ``S`` to place ``pos`` of its run in ``p``'s ``R``,
    64 rows of a run per put call (one reservation and one doorbell for the wave's lanes); the last
    put call of a chunk carries the chunk's remote signal, so the receiver's protocol is the chunked
    one (``need``, ``nchunks``). The copy engine takes row-sized packets back to back at the link
    rate (ROCm/mori#1131). There is one quant pass, and every put follows the rendezvous B3, so comm
    puts no "rest" chunks. A row for this rank itself is read in place: its ``rowmap`` value is the
    token. ``row_tok`` is written through: comm reads it from another XCD.

    ``ready_addr`` / ``ready_count`` (with ``row_puts``): the token rows are quantised by OTHER
    workgroups (``quant_token_rows``: ``ready_count`` of them, each adds 1 to the i32 at ``ready_addr``
    when its rows are in memory; the kernel puts the word back to 0 at its end). The workers here then
    run no quant pass, and a comm wave waits for the word to reach ``ready_count`` before its puts.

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
    ROWS = int(bool(row_puts))
    if ROWS and (NOPLAN or not fused):
        raise ValueError("row_puts needs the fused prepare with its plan")
    READY_ADDR, READY_COUNT = int(ready_addr), int(ready_count)
    if bool(READY_ADDR) != bool(READY_COUNT) or (READY_ADDR and not ROWS):
        raise ValueError("ready_addr goes with ready_count and needs row_puts (the token-major send buffer)")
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
        ROWS=ROWS,
    )

    # fmt: off
    @comm_ops.traced
    def prepare_phase(*, tid, bid, tokens, arg_ids, arg_x, arg_row_tok, arg_rowpos, arg_cnt,
                      arg_cum, arg_hist, arg_cursor, arg_bar, arg_s, arg_dev_comm, arg_win,
                      arg_wts, arg_trace, arg_done, arg_qdone, L, arm=None):
    # fmt: on
        _ = ARENA_KEY
        _ = ROWS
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
                g = ids[t * fx.Int32(topk) + fx.Int32(j)]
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
                if v > fx.Int32(0):
                    comm_ops.atomic_add_agent(hist_addr + fx.Int64(g) * fx.Int64(4), v)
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
                comm_ops.store_i32_lds(lds_base + fx.Int64(tid * fx.Int32(epr) + fx.Int32(e)) * fx.Int64(4), run)
                run = run + h
                comm_ops.store_i32_lds(
                    lds_cum + fx.Int64(tid * fx.Int32(epr) + fx.Int32(e)) * fx.Int64(4), run
                )
                if bid == fx.Int32(0):
                    cum[tid * fx.Int32(epr) + fx.Int32(e)] = run
            if bid == fx.Int32(0):
                cnt[tid] = run
        fx.barrier()
        # This block's tokens for ``g`` take the rows ``base[g] + (what earlier blocks took) ...``:
        # one atomic per (block, g) reserves them, instead of one per token.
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
            for dd in range_constexpr(npes):
                pos = fx.Int32(-1)
                if f[dd] < fx.Int32(epr):
                    g = fx.Int32(dd * epr) + (fx.Int32(0) if NOPLAN else f[dd])
                    slot = fx.Int32(comm_ops.atomic_add_lds(lds_cursor + fx.Int64(g) * fx.Int64(4), fx.Int32(1)))
                    pos = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(g) * fx.Int64(4))) + slot
                    if const_expr(ROWS):
                        # read by the comm workgroup (another XCD) after B3
                        comm_ops.store_i32_global_system_monotonic(
                            fx.Int64(arg_row_tok) + fx.Int64(fx.Int32(dd * cap) + pos) * fx.Int64(4), t)
                    else:
                        row_tok[fx.Int32(dd * cap) + pos] = t
                rowpos[t * fx.Int32(npes) + fx.Int32(dd)] = pos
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
                    if const_expr(ROWS):
                        # token-major: the one copy of the token, row ``t`` of ``S`` (not named ``s_row``: the
                        # other branch assigns that inside a dynamic if, and FlyDSL would then carry it here)
                        for k in range_constexpr(RPS):
                            g0, avail, pieces, sc = rounds[k]
                            _store_round(
                                s_rsrc, pieces, sc, lane,
                                t * fx.Int32(rb) + g0 * fx.Int32(GROUP),
                                t * fx.Int32(rb) + fx.Int32(hidden) + g0, avail,
                            )
                    else:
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

        def token_rows(t):
            return [rowpos[t * fx.Int32(npes) + fx.Int32(dd)] for dd in range_constexpr(npes)]

        def quant_pass(early_pass):
            """A wave takes one TOKEN at a time (the waves of this block share ITS tokens,
            ``n_own`` / ``tok_of``): its bf16 row is read and quantised once and stored to its
            row in every run it is in. ``early_pass`` takes only the tokens with a row in an
            early chunk of another rank's run, so those chunks are complete as early as
            possible; the pass after it takes the rest. Nothing is waited for per token: the
            rendezvous B3 drains the early rows, and the later ones are read by the GEMM1
            kernel's puts."""
            n_items = n_own * fx.Int32(SPLIT)
            i_step = fx.Int32(PW)
            for i0 in range(wave, n_items, i_step * fx.Int32(UNROLL)):
                i0 = fx.Int32(i0)
                items = []
                for j in range_constexpr(UNROLL):
                    i = i0 + i_step * fx.Int32(j)
                    inb = i < n_items
                    i = inb.select(i, fx.Int32(0))
                    q = i // fx.Int32(SPLIT)
                    t = tok_of(q)
                    ps = token_rows(t)
                    n_rows = fx.Int32(0)
                    n_early = fx.Int32(0)
                    for dd in range_constexpr(npes):
                        n_rows = n_rows + (ps[dd] >= fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                        if dd != rank:
                            n_early = n_early + (
                                (ps[dd] >= fx.Int32(0)) & (ps[dd] < fx.Int32(early_rows))
                            ).select(fx.Int32(1), fx.Int32(0))
                    want = (n_early > fx.Int32(0)) if early_pass else (n_early == fx.Int32(0))
                    # row_puts: the one pass takes every token that goes anywhere
                    want = (n_rows > fx.Int32(0)) if ROWS else want
                    items.append((t, i - q * fx.Int32(SPLIT), ps, inb & (n_rows > fx.Int32(0)) & want))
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
                i = tok_of(r // fx.Int32(topk)) * fx.Int32(topk) + r % fx.Int32(topk)
                g = ids[i]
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
            fx.barrier()
            for r in range(r0, r_end, r_step):
                r = fx.Int32(r)
                i = tok_of(r // fx.Int32(topk)) * fx.Int32(topk) + r % fx.Int32(topk)
                g = ids[i]
                if g >= fx.Int32(0):
                    dst = g // fx.Int32(epr)
                    e_local = g - dst * fx.Int32(epr)
                    token = i // fx.Int32(topk)
                    k = i - token * fx.Int32(topk)
                    slot = fx.Int32(comm_ops.atomic_add_lds(l_slot + fx.Int64(dst) * fx.Int64(4), fx.Int32(1)))
                    pos = fx.Int32(comm_ops.load_i32_lds(l_base + fx.Int64(dst) * fx.Int64(4))) + slot
                    # A row for myself is read from my own S, one for another rank from its R.
                    landing = (dst == fx.Int32(rank)).select(
                        fx.Int32(rank * cap), fx.Int32(arena.n_rows + rank * cap)
                    )
                    row_at = landing + rowpos[token * fx.Int32(npes) + dst]
                    # row_puts: my own row is read in place, row ``token`` of ``S``
                    row_at = (dst == fx.Int32(rank)).select(token, row_at) if ROWS else row_at
                    at = fx.Int64(w.lsa_ptr(dst, arena.off_stage)) + fx.Int64(
                        fx.Int32(rank * arena.stage_routes) + pos
                    ) * fx.Int64(16)
                    weight_bits = fx.Vector.from_elements([weights[i]], fx.Float32).bitcast(fx.Int32)[0]
                    comm_ops.store_i32_global_system_monotonic(at, e_local)
                    comm_ops.store_i32_global_system_monotonic(at + fx.Int64(4), row_at)
                    comm_ops.store_i32_global_system_monotonic(at + fx.Int64(8), weight_bits)
                    comm_ops.store_i32_global_system_monotonic(
                        at + fx.Int64(12), (fx.Int32(rank * cap) + token) | (k << fx.Int32(24))
                    )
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
            # The last block out publishes the counts and the flags. The route stores above are
            # system-scope write-through (``global_store_dword ... sc0 sc1`` in the ISA), so
            # waiting for them to retire IS the release: they are in memory, not in this XCD's
            # L2. A ``fence_system_release`` here would add a whole-L2 writeback
            # (``buffer_wbl2 sc0 sc1``) per block -- 255 of them per call.
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                # Two levels, like ``tree_barrier``: ``quant_blocks`` atomics on ONE line cost
                # ~10 us of the staging phase, so the blocks of a group share a counter and
                # only the last of each group touches the top one. Counters never reset.
                g = (bid - fx.Int32(1)) // fx.Int32(BAR_GROUP)
                gsize = fx.Int32(NW) - g * fx.Int32(BAR_GROUP)
                gsize = (gsize < fx.Int32(BAR_GROUP)).select(gsize, fx.Int32(BAR_GROUP))
                old = fx.Int32(comm_ops.atomic_add_agent(
                    fx.Int64(arg_done) + fx.Int64(g) * fx.Int64(BAR_STRIDE * 4), fx.Int32(1)))
                last = fx.Int32(0)
                if (old + fx.Int32(1)) % gsize == fx.Int32(0):
                    top = fx.Int32(comm_ops.atomic_add_agent(
                        fx.Int64(arg_done) + fx.Int64(DONE_TOP) * fx.Int64(BAR_STRIDE * 4),
                        fx.Int32(1)))
                    last = ((top + fx.Int32(1)) % fx.Int32(n_done_groups) == fx.Int32(0)).select(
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
            if const_expr(not READY_COUNT):
                quant_pass(True)

        def back():
            """What a quant block does after B3: quant pass 2 and (fused) its one-way arrival
            at ``qdone``."""
            if const_expr(not ROWS):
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
                if const_expr(ROWS):
                    if const_expr(READY_COUNT):
                        # the rows are quantised by other workgroups: lane 0 holds its wave until all are in
                        if lane == fx.Int32(0):
                            comm_ops.spin_until_ge_i32_system(fx.Int64(READY_ADDR), fx.Int32(READY_COUNT))
                    # every row is quantised and in memory (the one pass ran before B3): put the whole
                    # run, a row per lane, in place order; the last put call of a chunk signals
                    put_rows(
                        cco.DevComm(arg_dev_comm).sdma(), arg_win, peer, lane, n, n_chunks, row_tok,
                        rank=rank, arena=arena, cco=cco,
                    )
                    if const_expr(trace):
                        if lane == fx.Int32(0):
                            trace_buf[fx.Int32(PREP_SLOTS * nblocks) + peer] = memrealtime()
                else:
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


LAYOUT_BLOCKS = 64


def layout_lds_words(arena):
    """LDS words ``layout_phase`` needs (the same count for the standalone kernel and for the
    fused GEMM1, which lends it the front of its LDS pool)."""
    npes, epr = arena.npes, arena.experts_per_rank
    # per source n | prefix (npes + 1) | per (expert, source) cell: count, slot, base, source prefix |
    # per expert: section base, routes | total rows | max tiles   (F2: the unified layout)
    # (+ per cell: where the source's routes of the expert start in its segment -- ``sorted_routes``)
    return npes + (npes + 1) + 5 * epr * npes + 2 * epr + 2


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
    sorted_routes=False,
    need_mask=0,
):
    """The receiver's layout, as code any resident kernel can run: ``nb`` blocks (this one is
    ``lbid``) of ``tpb`` threads, with ``L`` the LDS address of ``layout_lds_words`` words.

    1. every block waits for every source's flag of this call, so ``scount`` and the staged
       routes are visible (one acquire after the wait);
    2. count the staged routes per local expert (LDS, then one atomic per block on
       ``hist[e]``);  rendezvous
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

    ``sorted_routes`` (the direct dispatch, ``make_direct_sort``): every source staged its routes sorted
    by expert and wrote its per-expert counts into the ``need`` words. Steps 2 and 3 then need no count, no
    atomic and no rendezvous: every block reads the counts, and route ``j`` of source ``s`` for expert ``e``
    goes to row ``section(e) + (rows of earlier sources) + (j - where s's routes of e start)``. One grid
    rendezvous is left, the last. ``need_mask`` (not 0; ``make_direct_sort(ordered=True)``): the count is
    these bits of the ``need`` word.
    """
    # (``cap == max_tok`` is checked by the callers: a plain Python ``if`` in here would be
    # rewritten as a traced branch)
    npes, epr, SR = arena.npes, arena.experts_per_rank, arena.stage_routes
    OFF_FLAGS, OFF_STAGE = arena.off_flags, arena.off_stage
    OFF_SCOUNT, OFF_ROWMAP = arena.off_scount, arena.off_rowmap
    OFF_LANDOFF = arena.off_landoff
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
    L_SO = L_MET + 1
    SORTED = bool(sorted_routes)
    gtid = lbid * fx.Int32(tpb) + tid

    def lw(i):
        return L + fx.Int64(i) * fx.Int64(4)

    def lld(i):
        return fx.Int32(comm_ops.load_i32_lds(lw(i)))

    def lst(i, v):
        comm_ops.store_i32_lds(lw(i), v)

    expected = ptr_buf_tensor(arg_expected, fx.Int32)
    # 1. every source's routes of this call are here
    if tid < fx.Int32(npes):
        # relaxed poll: the load is system-scope anyway, and ``acquire=True`` made every
        # poll iteration invalidate the whole L2 (``buffer_inv sc0 sc1``). One acquire
        # after the barrier is what the staged routes need.
        comm_ops.spin_until_ge_i32_system(
            win + fx.Int64(OFF_FLAGS) + fx.Int64(tid) * fx.Int64(4),
            expected[fx.Int32(npes) + tid],
        )
    fx.barrier()
    comm_ops.fence_system_acquire()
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
    if const_expr(SORTED):
        # the sources counted: cell (e, s) = source s's ``need`` word of expert e
        cnt_w = ptr_buf_tensor(win + fx.Int64(arena.off_need), fx.Int32)
        for c in range(tid, fx.Int32(EP), fx.Int32(tpb)):
            c = fx.Int32(c)
            c_e = c // fx.Int32(npes)
            if const_expr(need_mask):
                lst(fx.Int32(L_H) + c,
                    cnt_w[(c - c_e * fx.Int32(npes)) * fx.Int32(epr) + c_e] & fx.Int32(need_mask))
            else:
                lst(fx.Int32(L_H) + c, cnt_w[(c - c_e * fx.Int32(npes)) * fx.Int32(epr) + c_e])
        rocdl.s_waitcnt(0)
        fx.barrier()
    else:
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
        tree_barrier(fx.Int64(arg_bar), fx.Int32(nb), tid, lbid, release=False)
    if const_expr(ph is not None):  # F5 (trace): counted
        ph(7)

    # 3. (F2) per expert: its rows ordered by source -- the exclusive source prefix of every (e, s) cell
    #    and the expert's total (threads e < epr); block 0 also writes the counts GEMM2's closed form
    #    reads (``pf`` behind ``hist``: [s][e] counts, then the land_off words the owners published)
    pf = ptr_buf_tensor(fx.Int64(arg_hist) + fx.Int64(2 * EP * 4), fx.Int32)
    if tid < fx.Int32(epr):
        run_s = fx.Int32(0)
        for s_ in range_constexpr(npes):
            c_es = (lld(fx.Int32(L_H) + tid * fx.Int32(npes) + fx.Int32(s_)) if SORTED
                    else hist[tid * fx.Int32(npes) + fx.Int32(s_)])
            lst(fx.Int32(L_SB) + tid * fx.Int32(npes) + fx.Int32(s_), run_s)
            if lbid == fx.Int32(0):
                pf[fx.Int32(s_ * epr) + tid] = c_es
            run_s = run_s + c_es
        lst(fx.Int32(L_T) + tid, run_s)
    if (lbid == fx.Int32(0)) & (tid < fx.Int32(npes)):
        pf[fx.Int32(EP) + tid] = ptr_buf_tensor(win + fx.Int64(OFF_LANDOFF), fx.Int32)[
            tid
        ]
    if const_expr(SORTED):
        # where source ``tid``'s routes of each expert start in its (expert-sorted) segment
        if tid < fx.Int32(npes):
            run_e = fx.Int32(0)
            for e_ in range_constexpr(epr):
                lst(fx.Int32(L_SO + e_ * npes) + tid, run_e)
                run_e = run_e + lld(fx.Int32(L_H + e_ * npes) + tid)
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
        if const_expr(not SORTED):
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
        if const_expr(SORTED):
            # the route's place among the source's routes of the expert
            slot = w0 // fx.Int32(4) - src * fx.Int32(SR) - lld(fx.Int32(L_SO) + cell)
        else:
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
    if const_expr(not SORTED):
        if lbid == fx.Int32(0):
            for e in range(tid, fx.Int32(EP), fx.Int32(tpb)):
                hist[fx.Int32(e)] = fx.Int32(0)
                ptr_buf_tensor(arg_cursor, fx.Int32)[fx.Int32(e)] = fx.Int32(0)


def layout_small_lds_words(arena):
    """LDS words ``layout_small`` needs."""
    npes, epr = arena.npes, arena.experts_per_rank
    return npes + (npes + 1) + 3 * epr * npes + 2 * epr + 2


@comm_ops.traced
def layout_small(*, rank, arena, sbm, max_tok, tid, tpb, L, win, arg_expected, arg_hist, arg_srcmap, arg_wts,
                 arg_eids, arg_trb, arg_tib, arg_nv, arg_met, arg_ete, arg_ldone, device_arm=False, ph=None):
    """The receiver's layout by ONE workgroup (``tpb`` threads), for calls of a few tokens: what ``layout_phase``
    writes, with no grid rendezvous. The sources' routes may be in any order: they are counted per (expert,
    source) and placed through LDS, and every table is written through, so the workgroup's ``ldone`` (1) says
    the tables are in memory. ``sbm`` <= 64 (an expert's padding is one pass of a wave)."""
    npes, epr, SR = arena.npes, arena.experts_per_rank, arena.stage_routes
    EP = epr * npes
    pad_src = npes * max_tok
    L_N, L_PREF = 0, npes
    L_C = L_PREF + npes + 1                     # routes of cell (e, s) = e * npes + s
    L_B, L_CUR = L_C + EP, L_C + 2 * EP         # the cell's first row inside its expert / its slots taken
    L_T, L_EB = L_C + 3 * EP, L_C + 3 * EP + epr  # per expert: routes, first row
    wave = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)

    def lw(i):
        return L + fx.Int64(i) * fx.Int64(4)

    def lld(i):
        return fx.Int32(comm_ops.load_i32_lds(lw(i)))

    def lst(i, v):
        comm_ops.store_i32_lds(lw(i), v)

    def wt(addr, i, v):
        """i32 ``v`` at word ``i`` of the table at ``addr``, written through"""
        comm_ops.store_i32_global_system_monotonic(fx.Int64(addr) + fx.Int64(i) * fx.Int64(4), v)

    expected = ptr_buf_tensor(arg_expected, fx.Int32)
    # 1. every source's routes of this call are here
    if tid < fx.Int32(npes):
        comm_ops.spin_until_ge_i32_system(
            win + fx.Int64(arena.off_flags) + fx.Int64(tid) * fx.Int64(4), expected[fx.Int32(npes) + tid])
    fx.barrier()
    comm_ops.fence_system_acquire()
    if const_expr(ph is not None):
        ph(6)
    stage = ptr_buf_tensor(win + fx.Int64(arena.off_stage), fx.Int32)
    scount = ptr_buf_tensor(win + fx.Int64(arena.off_scount), fx.Int32)
    if const_expr(device_arm):
        # every source published its signal count with its flag: its running total (the scheduler's gate)
        if tid < fx.Int32(npes):
            wt(arg_expected, tid,
               expected[tid] + ptr_buf_tensor(win + fx.Int64(arena.off_nchunks), fx.Int32)[tid])
    if tid == fx.Int32(0):
        run = fx.Int32(0)
        for s_ in range_constexpr(npes):
            n_s = scount[fx.Int32(s_)]
            lst(L_N + s_, n_s)
            lst(L_PREF + s_, run)
            run = run + n_s
        lst(L_PREF + npes, run)
    if tid < fx.Int32(EP):
        lst(fx.Int32(L_C) + tid, fx.Int32(0))
        lst(fx.Int32(L_CUR) + tid, fx.Int32(0))
    rocdl.s_waitcnt(lgkmcnt=0)
    fx.barrier()
    total = lld(L_PREF + npes)

    def route_of(i):
        """Staged route ``i`` (counted over the sources in turn) -> (its first i32 index, its source rank)."""
        src = fx.Int32(0)
        for s_ in range_constexpr(1, npes):
            src = (i >= lld(L_PREF + s_)).select(fx.Int32(s_), src)
        j = i - lld(fx.Int32(L_PREF) + src)
        return (src * fx.Int32(SR) + j) * fx.Int32(4), src

    # 2. count per (expert, source)
    for i in range(tid, total, fx.Int32(tpb)):
        w0, src = route_of(fx.Int32(i))
        comm_ops.atomic_add_lds(lw(fx.Int32(L_C) + stage[w0] * fx.Int32(npes) + src), fx.Int32(1))
    rocdl.s_waitcnt(lgkmcnt=0)
    fx.barrier()
    if const_expr(ph is not None):
        ph(7)

    # 3. an expert's rows are ordered by source: each cell's first row inside the expert, the expert's
    #    total; and what GEMM2's closed form reads (``pf`` behind ``hist``: [s][e] counts, then land_off)
    pf = fx.Int64(arg_hist) + fx.Int64(2 * EP * 4)
    if tid < fx.Int32(epr):
        run_s = fx.Int32(0)
        for s_ in range_constexpr(npes):
            c_es = lld(fx.Int32(L_C) + tid * fx.Int32(npes) + fx.Int32(s_))
            lst(fx.Int32(L_B) + tid * fx.Int32(npes) + fx.Int32(s_), run_s)
            wt(pf, fx.Int32(s_ * epr) + tid, c_es)
            run_s = run_s + c_es
        lst(fx.Int32(L_T) + tid, run_s)
    if tid < fx.Int32(npes):
        wt(pf, fx.Int32(EP) + tid, ptr_buf_tensor(win + fx.Int64(arena.off_landoff), fx.Int32)[tid])
    rocdl.s_waitcnt(lgkmcnt=0)
    fx.barrier()
    #    the experts' sections (each a whole number of ``sbm``-row tiles) and their tiles: wave 0, lane = expert
    if tid < fx.Int32(64):
        t_e = fx.Int32(0)
        if lane < fx.Int32(epr):
            t_e = lld(fx.Int32(L_T) + lane)
        tiles = (t_e + fx.Int32(sbm - 1)) // fx.Int32(sbm)
        incl = _wave_inclusive_scan_i32(tiles, lane)
        met = _wave_reduce_max_i32(tiles, lane)
        if lane < fx.Int32(epr):
            lst(fx.Int32(L_EB) + lane, (incl - tiles) * fx.Int32(sbm))
            wt(arg_ete, lane, incl)
            for tile in range(incl - tiles, incl, fx.Int32(1)):
                wt(arg_eids, fx.Int32(tile), fx.Int32(rank * epr) + lane)
                wt(arg_trb, fx.Int32(tile), fx.Int32(tile) * fx.Int32(sbm))
                wt(arg_tib, fx.Int32(tile), fx.Int32(tile) * fx.Int32(sbm))
        if lane == fx.Int32(63):
            wt(arg_nv, fx.Int32(0), incl * fx.Int32(sbm))
            wt(arg_met, fx.Int32(0), met)
    rocdl.s_waitcnt(lgkmcnt=0)
    fx.barrier()

    # 4. place every route
    for i2 in range(tid, total, fx.Int32(tpb)):
        w2, src2 = route_of(fx.Int32(i2))
        e2 = stage[w2]
        cell = e2 * fx.Int32(npes) + src2
        slot = fx.Int32(comm_ops.atomic_add_lds(lw(fx.Int32(L_CUR) + cell), fx.Int32(1)))
        r = lld(fx.Int32(L_EB) + e2) + lld(fx.Int32(L_B) + cell) + slot
        wt(win + fx.Int64(arena.off_rowmap), r, stage[w2 + fx.Int32(1)])
        wt(arg_wts, r, stage[w2 + fx.Int32(2)])
        wt(arg_srcmap, r, stage[w2 + fx.Int32(3)])
    # 5. padding rows: wave w has experts w, w + 8, ...; lane j the j-th row past the expert's routes
    for e3 in range(wave, fx.Int32(epr), fx.Int32(8)):
        t3 = lld(fx.Int32(L_T) + fx.Int32(e3))
        rp = lld(fx.Int32(L_EB) + fx.Int32(e3)) + t3 + lane
        if t3 + lane < (t3 + fx.Int32(sbm - 1)) // fx.Int32(sbm) * fx.Int32(sbm):
            wt(arg_srcmap, rp, fx.Int32(pad_src))
            wt(arg_wts, rp, fx.Int32(0))
            wt(win + fx.Int64(arena.off_rowmap), rp, fx.Int32(0))
    # every table is written through: retired = in memory
    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
    fx.barrier()
    if tid == fx.Int32(0):
        comm_ops.atomic_add_agent(fx.Int64(arg_ldone), fx.Int32(1))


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


def sched_lds_words(max_tiles, xcd=False):
    """LDS words ``scheduler_phase`` needs: one per m-tile (expert | published << 30), the
    published count, a counter, and one flag word per lane (``xcd``: + one count per XCD list).
    """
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
    need_shift=0,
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
    ``need_shift`` (not 0; ``make_direct_sort(ordered=True)``): the chunks are the ``need`` word shifted right
    by it (the low bits hold the layout's route count).
    """
    npes, epr = arena.npes, arena.experts_per_rank
    OFF_NEED = arena.off_need
    PUB = 1 << 30
    W_CNT = max_tiles + 1
    W_F = max_tiles + 2
    W_X = max_tiles + 2 + SCHED_WAVE_LANES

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
                    hit = lvl[s_] >= fx.Int64(sig_base[fx.Int32(s_)] + fx.Int32(1))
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
                        else:
                            need = fx.Int32(
                                comm_ops.load_i32_global_system(
                                    win
                                    + fx.Int64(OFF_NEED)
                                    + fx.Int64(fx.Int32(s_ * epr) + e) * fx.Int64(4)
                                )
                            )
                        good = (
                            (lvl[s_] >= fx.Int64(expected[fx.Int32(s_)]))
                            if full_wait
                            else (lvl[s_] >= fx.Int64(
                                sig_base[fx.Int32(s_)] + ((need >> fx.Int32(need_shift)) if need_shift else need)))
                        )
                        ok = good.select(ok, fx.Int32(0))
            nf = (pending & (ok != fx.Int32(0))).select(fx.Int32(1), fx.Int32(0))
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
                                + fx.Int64(xy * fx.Int32(xcd_cap) + xp) * fx.Int64(4),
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


def sched_fast_lds_words(max_tiles, arena):
    """LDS words ``scheduler_fast`` needs: ``scheduler_phase``'s (with the XCD counts) and the ``need`` table."""
    return sched_lds_words(max_tiles, True) + arena.npes * arena.experts_per_rank


@comm_ops.traced
def scheduler_fast(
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
    need_shift=0,
):
    """``scheduler_phase`` with a short round (``sched_fast``): the same ready queue, XCD lists and tails for
    the workers, the same arguments. What differs:

    * the signal levels: lane s reads the level of source s, ONE load instruction for the wave, not one
      waited load per source;
    * ``full_wait`` (every tile waits for all of every source's signals): every tile is ready at once, so the
      ready queue is the identity. The wave writes the entries (and the XCD lists') while the rows are still in
      flight; lane s then spins on source s's level alone; then the tails. No tile table, no rounds;
    * need-gated: the ``need`` table is read ONCE into LDS (word s * epr + e, shifted by ``need_shift``), and a
      slice's newly ready tiles are numbered by a wave scan, not by a per-lane loop over the lanes below.
    ``L``: ``sched_fast_lds_words`` words.
    """
    npes, epr = arena.npes, arena.experts_per_rank
    OFF_NEED = arena.off_need
    PUB = 1 << 30
    W_X = max_tiles + 2 + SCHED_WAVE_LANES   # the XCD lists' counts (``scheduler_phase``'s word)
    W_N = W_X + 8                            # need[s * epr + e], in chunks

    def lw(i):
        return L + fx.Int64(i) * fx.Int64(4)

    def lld(i):
        return fx.Int32(comm_ops.load_i32_lds(lw(i)))

    def lst(i, v):
        comm_ops.store_i32_lds(lw(i), v)

    def stamp(buf, slot):
        if const_expr(trace):
            if lane == fx.Int32(0):
                buf[trace_base + fx.Int32(slot)] = memrealtime()

    def xcd_entries(t, e):
        """tile ``t`` (expert ``e``): its work items into the XCD lists (as ``scheduler_phase``)"""
        for n_ in range_constexpr(xcd_n):
            xy = (e * fx.Int32(xcd_n) + fx.Int32(n_)) % fx.Int32(8)
            xp = fx.Int32(comm_ops.atomic_add_lds(lw(fx.Int32(W_X) + xy), fx.Int32(1)))
            comm_ops.store_i32_global_system_monotonic(
                sched + fx.Int64(xcd_base + SCH_XLISTS) * fx.Int64(4)
                + fx.Int64(xy * fx.Int32(xcd_cap) + xp) * fx.Int64(4),
                t * fx.Int32(xcd_n) + fx.Int32(n_),
            )

    def tails(pos):
        """the XCD lists' tails, in memory before the ready queue's (as ``scheduler_phase``)"""
        rocdl.s_waitcnt(vmcnt=0)
        if const_expr(xcd_n):
            rocdl.s_waitcnt(0)
            if lane < fx.Int32(8):
                comm_ops.store_i32_global_system_monotonic(
                    sched + fx.Int64(xcd_base + SCH_XTAIL) * fx.Int64(4) + fx.Int64(lane) * fx.Int64(128),
                    lld(fx.Int32(W_X) + lane),
                )
            rocdl.s_waitcnt(vmcnt=0)
        if lane == fx.Int32(0):
            comm_ops.store_i32_global_system_monotonic(sched + fx.Int64(SCH_TAIL * 4), pos)

    sched = fx.Int64(arg_sched)
    comm_ops.spin_until_ge_i32_agent(sched + fx.Int64(SCH_LDONE * 4), fx.Int32(nb))
    stamp(trace_buf, SCH_TR_LDONE)
    comm_ops.fence_system_acquire()
    total_q = nv_rsrc[fx.Int32(0)] // fx.Int32(sbm)
    if const_expr(xcd_n):
        if lane < fx.Int32(8):
            lst(fx.Int32(W_X) + lane, fx.Int32(0))
        rocdl.s_waitcnt(0)
    # lane s reads source s's signal level (every lane reads a valid slot)
    l_src = lane % fx.Int32(npes)
    slot = fx.Int64(sdma.signal_slot(l_src, 0))
    if const_expr(full_wait):
        # the entries first: the queue is the identity
        for t in range(lane, total_q, fx.Int32(SCHED_WAVE_LANES)):
            t = fx.Int32(t)
            comm_ops.store_i32_global_system_monotonic(sched + fx.Int64(SCH_RQ * 4) + fx.Int64(t) * fx.Int64(4), t)
            if const_expr(xcd_n):
                xcd_entries(t, expert_of(t) % fx.Int32(65536))
        rocdl.s_waitcnt(0)
        stamp(trace_buf, SCH_TR_INIT)
        stamp(trace_buf, SCH_TR_R0)
        # every source's signals of this call (lane s: source s)
        if (lane < fx.Int32(npes)) & (lane != fx.Int32(rank)):
            f_tgt = fx.Int32(expected[lane])
            f_cur = fx.Int32(fx.Int64(comm_ops.load_i64_acquire(slot)))
            while (f_cur - f_tgt) < fx.Int32(0):
                f_cur = fx.Int32(fx.Int64(comm_ops.load_i64_acquire(slot)))
            if const_expr(trace):
                trace_buf[trace_base + fx.Int32(SCH_TR_SRC0) + lane] = memrealtime()
        tails(total_q)
        stamp(trace_buf, SCH_TR_FIRST)
        stamp(trace_buf, SCH_TR_LAST)
    else:
        for t in range(lane, total_q, fx.Int32(SCHED_WAVE_LANES)):
            t = fx.Int32(t)
            lst(t, expert_of(t))
        # the need table, once
        for i in range(lane, fx.Int32(npes * epr), fx.Int32(SCHED_WAVE_LANES)):
            i = fx.Int32(i)
            n_w = fx.Int32(comm_ops.load_i32_global_system(win + fx.Int64(OFF_NEED) + fx.Int64(i) * fx.Int64(4)))
            lst(fx.Int32(W_N) + i, (n_w >> fx.Int32(need_shift)) if need_shift else n_w)
        rocdl.s_waitcnt(0)
        stamp(trace_buf, SCH_TR_INIT)
        base0 = [fx.Int32(sig_base[fx.Int32(s_)]) for s_ in range_constexpr(npes)]
        n_slices = (total_q + fx.Int32(SCHED_WAVE_LANES - 1)) // fx.Int32(SCHED_WAVE_LANES)
        tail = fx.Int32(0)
        seen = fx.Int32(0)  # trace: bit s = chunk 0 of source s already stamped
        rnd = fx.Int32(0)  # trace: rounds done
        stamp(trace_buf, SCH_TR_R0)
        while tail < total_q:
            l32 = fx.Int32(fx.Int64(comm_ops.load_i64_acquire(slot)))
            c0 = [None] * npes
            for s_ in range_constexpr(npes):
                if const_expr(s_ != rank):
                    c0[s_] = fx.Int32(rocdl.readlane(T.i32, l32, fx.Int32(s_))) - base0[s_]
            if const_expr(trace):
                for s_ in range_constexpr(npes):
                    if const_expr(s_ != rank):
                        fresh = (c0[s_] >= fx.Int32(1)) & (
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
                        good = c0[s_] >= lld(fx.Int32(W_N + s_ * epr) + e)
                        ok = good.select(ok, fx.Int32(0))
                nf = (pending & (ok != fx.Int32(0))).select(fx.Int32(1), fx.Int32(0))
                # the newly ready tiles of the slice, numbered in tile order by a scan over the lanes
                incl = _wave_inclusive_scan_i32(nf, lane)
                cnt = fx.Int32(rocdl.readlane(T.i32, incl, fx.Int32(63)))
                if nf > fx.Int32(0):
                    comm_ops.store_i32_global_system_monotonic(
                        sched + fx.Int64(SCH_RQ * 4) + fx.Int64(pos + incl - fx.Int32(1)) * fx.Int64(4), t)
                    lst(t, w + fx.Int32(PUB))
                    if const_expr(xcd_n):
                        xcd_entries(t, e)
                pos = pos + cnt
            if pos > tail:
                tails(pos)
                if tail == fx.Int32(0):
                    stamp(trace_buf, SCH_TR_FIRST)  # first tile(s) published
                if pos == total_q:
                    stamp(trace_buf, SCH_TR_LAST)  # the last one
            else:
                rocdl.s_sleep(1)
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
        sdma_queues=1,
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
        # (queue q of a peer is on copy engine q % 2 of its link where a kernel can ring the odd engine)
        reqs.sdma_queue_count = int(sdma_queues)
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

    def fused_prepare_args(self, x, ids, wts):
        """What the fused GEMM1 needs to run the prepare itself (``run_gemm1_sdma(fuse=...)``,
        under the key ``"prepare"``): the inputs and the prepare's state, as pointers.
        """
        tokens = int(x.shape[0])
        if tokens > self.max_tok:
            raise ValueError(f"tokens={tokens} > max_tok={self.max_tok}")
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
            trace=0,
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
