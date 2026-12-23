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
"""MegaMoE stage1 dispatch on cco SDMA (gfx950): the prepare.

The sender writes the routed rows into a local send buffer ``S`` grouped by destination
rank and ships each rank's run with SDMA ``put``.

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

The prepare's blocks own their tokens, stage the routes before the quant, store the quant
through an LDS swizzle, split a token over 3 waves by default and take no acquire at the barriers
B1 / B3. Options: ``no_plan``, ``head_rows``, ``chunk_rows`` / ``early_chunks``, and in the GEMM1
``ready_first`` / ``fuse_prepare``.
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
PHASES_VER = 28
#: a ready word vouches only for bytes with at least this many bytes of its queue's copies behind them: part of a copy can
#: land after copies posted behind it (README, Numerics)
READY_MARGIN = 160 << 10
#: merged return rows: deferred rows a token's final row takes at most (the link table's rows a token)
MRG_J_MAX = 3
#: merged return rows: a layout cell's count holds its returned rows in the low bits, its deferred rows from this bit on: up
#: to 1 << 17 - 1 and 1 << 14 rows, so a merging call has at most ``MRG_TOK_MAX`` tokens a rank, and topk times a pass's
#: tokens fits the low bits
MRG_SH = 17
MRG_LOW, MRG_TOK_MAX = (1 << MRG_SH) - 1, 1 << 14


#: a ``need`` word: chunks in the low bits, from ``NEED_ROWS`` on the run's rows through the expert's group (``in_order``; else 0)
NEED_ROWS = 10
NEED_CHUNKS = (1 << NEED_ROWS) - 1


def _row_scan_i32(value):
    """Inclusive sum over a wave's 64 lanes from DPP row moves alone (no lane masks for LLVM to keep)."""
    zero = fx.Int32(0).ir_value()
    # row_shr 1, 2, 4, 8, then lane 15 into rows 1 and 3, then lane 31 into rows 2 and 3
    steps = [(0x110 + s, 0xF) for s in (1, 2, 4, 8)] + [(0x142, 0xA), (0x143, 0xC)]
    for ctrl, rows in steps:
        dpp = rocdl.update_dpp(T.i32, zero, value.ir_value(), ctrl, rows, 0xF, False)
        value = value + fx.Int32(dpp)
    return value


def lds_only_barrier():
    """Workgroup barrier for LDS only (``fx.barrier`` also waits for vmcnt: a remote store round trip)."""
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="s_waitcnt lgkmcnt(0)\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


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
    #: rows of the head chunks of every run, before the ``chunk_rows`` ones: an int (one head; 0 =
    #: none) or a tuple. Small heads land the first experts' rows sooner.
    head_rows: object = 0

    @property
    def heads(self):
        h = self.head_rows
        return (
            tuple(int(x) for x in h)
            if isinstance(h, (tuple, list))
            else ((int(h),) if h else ())
        )

    def bound(self, k):
        """First row of chunk ``k`` (host)."""
        hs = self.heads
        if k <= len(hs):
            return sum(hs[:k])
        return sum(hs) + (k - len(hs)) * self.chunk_rows

    @property
    def early_rows(self):
        """Rows ``prepare`` itself puts, i.e. the rows quant pass 1 must have quantised."""
        return self.bound(self.early_chunks)

    def host_chunks(self, rows):
        """Puts a run of ``rows`` rows is cut into (host side; mirrors ``chunks_for_rows``)."""
        rows = int(rows)
        hs, CR = self.heads, self.chunk_rows
        if rows <= 0:
            return 0
        n = sum(1 for k in range(len(hs)) if rows > self.bound(k))
        return n + max(0, -(-(rows - sum(hs)) // CR))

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
        """``wts[r]``: the routing weight of row ``r`` (f32 bits). Unused (the layout writes
        aiter's ``wts_em``); kept in the window layout.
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
        """``landoff[p]``: where my GEMM2 rows for token owner ``p`` land in ``p``'s stage2 ``R``, i.e. the
        routes ``p`` sends the ranks below me other than ``p``. Written by ``p`` with ``scount``, before the flag.
        """
        return self.off_scount + _align128(self.npes * 4)

    @property
    def off_nchunks(self):
        """``nchunks[s]``: the chunks source ``s`` puts here this call (its run's puts), published with
        ``scount``; the layout adds them to ``expected`` (the device-side ``arm``)."""
        return self.off_landoff + _align128(self.npes * 4)

    @property
    def off_landed(self):
        """``landed[s]``: source ``s``'s running total of chunks landed here, its ready word (its copy engine
        writes it ``READY_MARGIN`` bytes of copies behind the chunk, ``put_chunks``)."""
        return self.off_nchunks + _align128(self.npes * 4)

    @property
    def off_sent(self):
        """``sent[d]``: my running total of chunks put to ``d`` (comm wave ``d`` only)."""
        return self.off_landed + _align128(self.npes * 4)

    @property
    def off_vals(self):
        """``vals[d * max_chunks + c]``: the ready word chunk ``c`` of my run for ``d`` writes on ``d``."""
        return self.off_sent + _align128(self.npes * 4)

    @property
    def off_vbase(self):
        """``vbase[d]``: the ready word's value before this call's first chunk for ``d`` (the word a copy is followed by
        while no chunk word is due yet)."""
        return self.off_vals + _align128(self.npes * self.max_chunks * 4)

    @property
    def off_pad(self):
        """``pad``: ``READY_MARGIN`` bytes every source's copy behind its run writes before the run's last ready
        words; never read."""
        return self.off_vbase + _align128(self.npes * 4)

    @property
    def total_bytes(self):
        return self.off_pad + READY_MARGIN

    @property
    def margin_rows(self):
        """Rows a ready word's margin takes: the fewest whole rows of ``READY_MARGIN`` bytes or more."""
        return -(-READY_MARGIN // self.row_bytes)

    @property
    def margin_cuts(self):
        """Earlier chunks whose ready word can go inside one chunk: the margin spans this many chunks at most."""
        return -(-self.margin_rows // min(self.heads + (self.chunk_rows,)))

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
        for h in self.heads:
            if h <= 0 or h * self.row_bytes % 128:
                raise ValueError(
                    f"head_rows={self.head_rows}: every head must be positive and a multiple of 8"
                )


@comm_ops.traced
def tree_barrier(
    bar_addr,
    nblocks,
    tid,
    bid,
    *,
    release=True,
    acquire=True,
    release_pred=None,
    wait=True,
):
    """All blocks of a resident grid rendezvous with two levels of small atomics.

    Blocks are grouped ``BAR_GROUP`` to a counter; the last block of a group bumps a top
    counter; everyone polls only the top one. Counters are never reset: a group's counter
    advances by its size per launch, so the launch number is ``old // size``. The counters are
    64-bit (an i32 one would wrap after ~2^26 launches and break the launch number). Each counter
    sits on its own cache line. (``tree_barrier`` of example 11's plan kernel.) ``wait`` False: arrive only.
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
        if const_expr(release and release_pred is None):
            comm_ops.fence_agent_release()
        if const_expr(release and release_pred is not None):
            # fx_bits bit 2: only a block that wrote plain stores writes its L2 back
            if release_pred:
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
        if const_expr(wait):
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


def prepare_lds_bytes(experts, prep_block=PREP_BLOCK):
    """(start of the quant's staging, LDS bytes) of the prepare for ``experts`` global experts, without ``lists``."""
    # per-block counts | per-expert bases | per-block cursors | ``cum`` | stage_routes' last-block flag, own word (at
    # epr 1, 3*npes words IS cum[0])
    qls = _align16(4 * experts * 4 + 4)
    # the quant store swizzle: one round of 64 groups per WAVE (2048 payload + 256 scale bytes), reused round after
    # round (a round is swizzled, read back into registers and stored to every destination before the next one)
    return qls, qls + prep_block // 64 * QLS_STRIDE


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

    ALIGNMENT: the destination base is ``s_row = (d * cap + pos) * row_bytes`` and
    ``row_bytes = hidden + hidden / 32`` (5280 at hidden 5120) is NOT a multiple of 128, so a row --
    and hence this round -- may start anywhere inside a 128 B line. The stores are CONTIGUOUS: a
    wave writes 1024 bytes per instruction, i.e. 7 whole lines plus the two partial end lines. Do
    NOT read this as full-line alignment; only a ``row_bytes`` that is a multiple of 128 would give
    that.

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
    """Device expression: the puts a run of ``n`` rows is cut into (``Arena.host_chunks``)."""
    CR, hs = arena.chunk_rows, arena.heads
    if const_expr(not hs):
        return (n + fx.Int32(CR - 1)) // fx.Int32(CR)
    rest = n - fx.Int32(sum(hs))
    cnt = (rest > fx.Int32(0)).select(
        (rest + fx.Int32(CR - 1)) // fx.Int32(CR), fx.Int32(0)
    )
    for k in range_constexpr(len(hs)):
        cnt = cnt + (n > fx.Int32(arena.bound(k))).select(fx.Int32(1), fx.Int32(0))
    return cnt


def chunk_rows_of(c, n, arena):
    """Device: rows ``[lo, hi)`` of chunk ``c`` of a run of ``n`` rows."""
    CR, hs = arena.chunk_rows, arena.heads
    lo = fx.Int32(sum(hs)) + (c - fx.Int32(len(hs))) * fx.Int32(CR)
    end = lo + fx.Int32(CR)
    for k in range_constexpr(len(hs)):
        lo = (c == fx.Int32(k)).select(fx.Int32(arena.bound(k)), lo)
        end = (c == fx.Int32(k)).select(fx.Int32(arena.bound(k + 1)), end)
    return lo, (end < n).select(end, n)


def landed_addr(win, s, arena):
    """Address of ``landed[s]`` in my window (``win``: its address): the chunks of source ``s`` landed
    here, a running total."""
    return fx.Int64(win) + fx.Int64(arena.off_landed) + fx.Int64(s) * fx.Int64(4)


def window_geometry(win, hoist):
    """fx_bits bit 1024: the window's base and stride, read once (global loads) before any remote store;
    ``(0, 0)`` otherwise (unused)."""
    if hoist:
        import mori.cco.device.flydsl as cco

        cw = cco.CachedWindow(win)
        return cw.base, cw.stride
    return fx.Int64(0), fx.Int64(0)


def peer_addr(w, wb, ws, hoist, p, off):
    """``w.lsa_ptr(p, off)``. ``lsa_ptr`` reloads the window's base and stride with flat loads, and a load
    waits behind every store before it (vmcnt is in order): behind a remote store, a link round trip. With
    ``hoist`` (bit 1024) it is arithmetic on ``window_geometry``."""
    if hoist:
        return wb + fx.Int64(p) * ws + fx.Int64(off)
    return fx.Int64(w.lsa_ptr(p, off))


@comm_ops.traced
def put_chunks(sdma, win, peer, c0, c1, n, lane, *, rank, arena, cco, ring=True):
    """Wave: put chunks ``[c0, c1)`` of my run for ``peer`` (``n`` rows in all) into the same place of its ``R``, and
    the ready words due among them. Chunk ``k``'s ready word (a 4 B copy of ``vals[peer][k]`` into the peer's
    ``landed[rank]``) vouches only for rows with ``READY_MARGIN`` bytes of the queue's copies behind them (part of a
    copy can land after copies posted behind it): it goes right behind the first ``margin_rows`` rows past chunk ``k``,
    so the chunk that holds that row is put as two copies with the word between them (behind the whole chunk where
    fewer than ``margin_rows`` of its rows would follow the word); where the run ends sooner, behind a ``READY_MARGIN``
    copy into the peer's ``pad`` that follows the run, as the run's last word (a running total, it covers every chunk;
    earlier words due there are left out). Exactly one 4 B copy goes between two copies and none follows another (behind
    a pad, two words in a row let the receiver read rows the second one counted before they had landed): a chunk whose
    last piece is a copy ends with a copy of the latest word posted (``vbase[peer]`` while none is), which also ends
    every doorbell with a 4 B copy. A chunk is ``L = 2 margin_cuts + 2`` lanes (its pieces, the words that go inside it, that
    copy), ``G`` chunks a ``same_queue`` group; behind the run's last chunk, the pad and the last word. Words a later
    call of this function puts (the rest behind the early chunks) go inside its chunks. ``ring`` False: the packets
    only, ``commit`` rings the doorbell.
    """
    rb, cap = arena.row_bytes, arena.cap
    H, KC = arena.margin_rows, arena.margin_cuts
    L = 2 * KC + 2
    G = (64 - 2) // L
    n_ch = chunks_for_rows(n, arena)

    def word_at(k):
        """(the row behind which chunk ``k``'s word is due, the word's source offset) for ``k >= 0``."""
        hi_k = chunk_rows_of(k, n, arena)[1]
        return hi_k + fx.Int32(H), fx.Int64(arena.off_vals) + (
            fx.Int64(peer) * fx.Int64(arena.max_chunks) + fx.Int64(k)
        ) * fx.Int64(4)

    for g in range(c0, c1, fx.Int32(G)):
        g = fx.Int32(g)
        g_end = (g + fx.Int32(G) < c1).select(g + fx.Int32(G), c1)
        c = g + lane // fx.Int32(L)
        sl = lane % fx.Int32(L)
        cc = (c < g_end).select(c, g)
        lo, hi = chunk_rows_of(cc, n, arena)
        # the pieces' bounds and the words that go inside chunk cc, earlier chunks first
        b = lo
        p_lo, p_hi, w_src = lo, hi, fx.Int64(0)
        act = (lane < fx.Int32(G * L)) & (c < g_end)
        oks, es = [], []
        for j in range_constexpr(KC):
            k = cc - fx.Int32(KC - j)
            q, ws = word_at((k >= fx.Int32(0)).select(k, fx.Int32(0)))
            ok = (k >= fx.Int32(0)) & (q > lo) & (q <= hi)
            # a cut that would leave fewer than ``H`` rows of the chunk behind it goes to the chunk's end
            q = (hi - q < fx.Int32(H)).select(hi, q)
            e = ok.select((q > b).select(q, b), b)
            oks.append(ok)
            es.append(e)
            # piece j (lane 2 j) ends at the cut; word j (lane 2 j + 1) behind it
            mine_p = sl == fx.Int32(2 * j)
            p_lo = mine_p.select(b, p_lo)
            p_hi = mine_p.select(e, p_hi)
            w_src = (sl == fx.Int32(2 * j + 1)).select(ws, w_src)
            b = e
        for j in range_constexpr(KC):
            # one 4 B copy at a place: a word whose next cut is at the same row is left to that one (a running total)
            keep = oks[j]
            if const_expr(j + 1 < KC):
                keep = keep & ~(oks[j + 1] & (es[j + 1] == es[j]))
            act = act & ((sl != fx.Int32(2 * j + 1)) | keep)
        last_p = sl == fx.Int32(2 * KC)
        p_lo = last_p.select(b, p_lo)
        # the chunk's last lane: the latest word posted by its end (vbase while none is)
        d_src = fx.Int64(arena.off_vbase) + fx.Int64(peer) * fx.Int64(4)
        for j in range_constexpr(KC + 1):
            k = cc - fx.Int32(KC + 1 - j)
            q, ws = word_at((k >= fx.Int32(0)).select(k, fx.Int32(0)))
            d_src = ((k >= fx.Int32(0)) & (q <= hi)).select(ws, d_src)
        is_dup = sl == fx.Int32(2 * KC + 1)
        w_src = is_dup.select(d_src, w_src)
        is_word = (sl % fx.Int32(2)) == fx.Int32(1)
        # the closing copy only where the chunk's last piece is a copy (else its last word ends it)
        act = act & (is_dup.select(b < hi, is_word | (p_hi > p_lo)))
        # behind the run's last chunk: the pad, then its last word (a running total: it covers every chunk)
        t = lane - fx.Int32(G * L)
        tail = (g_end == n_ch) & (lane >= fx.Int32(G * L))
        is_pad = tail & (t == fx.Int32(0))
        _, wst = word_at(n_ch - fx.Int32(1))
        t_word = tail & (t == fx.Int32(1))
        word = (act & is_word) | t_word
        dst = word.select(
            fx.Int64(arena.off_landed + rank * 4),
            is_pad.select(
                fx.Int64(arena.off_pad),
                fx.Int64(arena.off_r + rank * cap * rb) + fx.Int64(p_lo) * fx.Int64(rb),
            ),
        )
        src = word.select(
            t_word.select(wst, w_src),
            is_pad.select(
                fx.Int64(arena.off_s),
                fx.Int64(arena.off_s)
                + (fx.Int64(peer) * fx.Int64(cap) + fx.Int64(p_lo)) * fx.Int64(rb),
            ),
        )
        nby = word.select(
            fx.Int64(4),
            is_pad.select(fx.Int64(READY_MARGIN), fx.Int64(p_hi - p_lo) * fx.Int64(rb)),
        )
        if act | t_word | is_pad:
            sdma.put(
                peer,
                win,
                dst,
                win,
                src,
                nby,
                0,
                coop=cco.CoopScope.THREAD,
                local_signal=False,
                remote_signal=False,
                same_queue=True,
                aggregate=not ring,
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
        put_chunks(
            sdma,
            win,
            wave,
            fx.Int32(arena.early_chunks),
            n_chunks,
            n,
            lane,
            rank=rank,
            arena=arena,
            cco=cco,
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
    solo=False,
    pub1=False,
    hoist=False,
    lists=False,
    lds_limit=None,
    mrg_j=0,
    in_order=False,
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
    scheduler) has to wait for ALL of a source's chunks (``expected``) -- no loss when a run
    is one put anyway (a small batch).

    ``lists`` (fx_bits bit 2048; not with ``solo``; off when its LDS does not fit ``lds_limit``): a block's share
    of ``g`` is the return of its ``hist`` atomic (no ``cursor`` round); the placement deals each token, with
    its rows, into an LDS list of quant pass 1 or 2, so a pass walks only its own tokens; the route staging is
    sorted by destination in LDS and stored with one 16-byte write-through store per route.

    **Route staging** (behind quant pass 1 and its arrival at B3, so that the first puts leave early; with
    ``no_plan`` before the quant): every route ``(token, k)`` of mine goes, in no particular order, to a staging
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
    its row in every run it is in (a token goes to several ranks, so the bf16 is read once
    instead of once per rank). A first pass takes the tokens that have a row in an early chunk
    of another rank's run, so those chunks are complete first; a second pass takes the rest.

    The quantised bytes go to ``S`` through an LDS swizzle: a wave stages its round of 64 groups
    in LDS (``_stage_round_lds``) and reads it back so that lane ``L`` takes 16 CONTIGUOUS bytes
    (``_read_round_lds``): one store instruction of the wave covers 1024 contiguous bytes of
    the uncached (``SEND_CM`` write-through) window (``_store_round``), and the 64 e8m0 scale
    bytes are one instruction too, 4 packed into a dword. Cost: ``QLS_STRIDE`` = 2304
    LDS bytes per wave (one round, reused round after round; the reuse is why there is a
    ``wait_lds_wave`` after the reads as well as after the writes).

    The grid rendezvous B3 after the first pass makes every early row visible (the workers only arrive), and comm
    wave ``p`` (one per peer, ``npes <= 8``) then rings the doorbell of run ``p``'s early chunks and their
    ready words (``put_chunks``, the packets written before B3), with nothing to check. The second quant pass runs after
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

    ``mrg_j`` (merged return rows, J > 0; with the plan and not ``solo``): each staged route's srcmap word carries
    its mark in bits 28-31 (``route_mark``), so the receiver only follows the marks.

    ``in_order`` (with the plan): a staged route's first word also holds its row's place + 1 in its expert's group of the
    run (from bit 8), and ``need`` the run's rows through each group, so the receiver can lay an expert's rows out in the
    order they land. 0: a row of an earlier group, or its token names the expert twice.

    Counters ``hist`` and ``cursor`` start at zero and are left at zero; the barrier counters
    ``bar`` are never reset.
    """
    import mori.cco.device.flydsl as cco

    npes, cap, hidden, topk = arena.npes, arena.cap, arena.hidden, arena.topk
    arena.check()
    MRG_J = int(mrg_j)
    if MRG_J and (no_plan or solo or not 1 <= MRG_J <= 7 or topk > 16):
        raise ValueError(
            "mrg_j: 1..7, with the plan (no no_plan / solo) and topk <= 16"
        )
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
    IN_ORDER = int(bool(in_order))
    if IN_ORDER and (NOPLAN or arena.max_chunks > NEED_CHUNKS or epr > 256):
        raise ValueError(
            "in_order: with the plan, at most 1023 chunks a run and 256 experts a rank"
        )
    # fx_bits bit 256 (calls of at most PB tokens; with no_plan): the comm block alone places every token, stages
    # every route and publishes the counts and flags (no done counter, no global atomics), before B1; the workers
    # only quantise, reading the placement after B1
    SOLO = int(solo)
    if SOLO and not NOPLAN:
        raise ValueError("solo needs no_plan")
    # fx_bits bit 512 (no_plan): the last block's / comm block's publish in ONE remote-store round (no vmcnt
    # barrier between the routes / need and the counts)
    PUB1 = int(pub1)
    # fx_bits bit 1024: peer addresses by arithmetic and the publish's loads / atomic reads before its remote stores
    # (each load or returning atomic issued after a remote store waits for it)
    HOIST = int(hoist)
    E = npes * epr
    if NOPLAN and not (SOLO or PUB1 or HOIST) and E > PB:
        raise ValueError(
            f"no_plan without fx_bits bit 512 or 1024: at most {PB} experts, got {E}"
        )
    NW = quant_blocks  # the blocks that own tokens (every worker)
    nblocks = quant_blocks + 1
    n_bar_groups = (nblocks + BAR_GROUP - 1) // BAR_GROUP
    # the barrier counters, in bytes: B1 at 0, B3 at ``bar3_off`` (the middle slot is unused: no
    # grid barrier follows the placement)
    bar2_off = (n_bar_groups + 1) * BAR_STRIDE * 4
    bar3_off = 2 * bar2_off
    LDS_QLS, lds_bytes = prepare_lds_bytes(E, PB)
    if lds_bytes > 64 * 1024:
        raise ValueError(
            f"quant store swizzle: {PW} waves x {QLS_STRIDE} B of staging plus {LDS_QLS} B of "
            f"plan LDS is {lds_bytes} bytes, over the 64 KiB workgroup limit; use a smaller "
            f"prep_block"
        )
    # bit 2048, LDS past the swizzle: pass counts | pass lists (pass 1 from the front, pass 2 from the back) |
    # rows[q * npes + d] | staging offset per destination | the block's route entries, destination-major (16 B)
    LISTS = int(bool(lists) and not SOLO)
    NQMAX = (cap + NW - 1) // NW  # the most tokens a worker owns
    LQ_CNT = _align16(lds_bytes)
    LQ_LIST = LQ_CNT + 16
    LQ_ROWS = LQ_LIST + _align16(NQMAX * 4)
    LS_OFF = LQ_ROWS + _align16(NQMAX * npes * 4)
    LS_ENT = LS_OFF + _align16(npes * 4)
    if LISTS and LS_ENT + NQMAX * topk * 16 > min(64 * 1024, lds_limit or 64 * 1024):
        LISTS = 0
    if LISTS:
        lds_bytes = LS_ENT + NQMAX * topk * 16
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
        LISTS=LISTS,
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
            # ``Stage1SdmaPrepare.arm`` on the device (block 0, before the first rendezvous, whose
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

        def route_mark(t, g):
            """``mrg_j``: bits 28-31 of the srcmap word of token ``t``'s route to expert ``g``: 0 alone, n in 1..J the
            final row of n deferred rows, 8 + j deferred row j. Over a token's routes to one other rank, by expert: the
            highest is final, the J just below it are deferred (j from 0 in expert order), the rest go alone. A token
            with a repeated expert id merges nothing (a member always sits in a lower expert's section)."""
            gs = [ids[t * fx.Int32(topk) + fx.Int32(a)] for a in range_constexpr(topk)]
            dst = g // fx.Int32(epr)
            lower = fx.Int32(0)
            higher = fx.Int32(0)
            dup = fx.Int32(0)
            for a in range_constexpr(topk):
                same = (gs[a] >= fx.Int32(0)) & (gs[a] // fx.Int32(epr) == dst)
                lower = lower + (same & (gs[a] < g)).select(fx.Int32(1), fx.Int32(0))
                higher = higher + (same & (gs[a] > g)).select(fx.Int32(1), fx.Int32(0))
                for b in range_constexpr(a + 1, topk):
                    dup = dup | ((gs[a] >= fx.Int32(0)) & (gs[a] == gs[b])).select(fx.Int32(1), fx.Int32(0))
            n = lower + higher
            n = (n < fx.Int32(MRG_J)).select(n, fx.Int32(MRG_J))
            ok = (dst != fx.Int32(rank)) & (dup == fx.Int32(0))
            fin = ok & (higher == fx.Int32(0)) & (lower > fx.Int32(0))
            dfr = ok & (higher > fx.Int32(0)) & (higher <= fx.Int32(MRG_J))
            return fin.select(n << fx.Int32(28), dfr.select((fx.Int32(8) + n - higher) << fx.Int32(28), fx.Int32(0)))

        def place_mark(t, k, g):
            """``in_order``: token ``t``'s route ``k`` to expert ``g``: its row's place + 1 in ``g``'s group, << 8, or 0."""
            d = g // fx.Int32(epr)
            lo = fx.Int32(comm_ops.load_i32_lds(lds_cum + fx.Int64((g > fx.Int32(0)).select(g - fx.Int32(1), g)) * fx.Int64(4)))
            lo = (g == d * fx.Int32(epr)).select(fx.Int32(0), lo)
            at = rowpos[t * fx.Int32(npes) + d]
            twice = fx.Int32(0)
            for j in range_constexpr(topk):
                same = ids[t * fx.Int32(topk) + fx.Int32(j)] == g
                twice = twice | (same & (fx.Int32(j) < k)).select(fx.Int32(1), fx.Int32(0))
            own = (at >= lo) & (twice == fx.Int32(0))
            return own.select((at - lo + fx.Int32(1)) << fx.Int32(8), fx.Int32(0))

        def solo_plan():
            """bit 256: block 0 (512 threads, ``tokens <= PB``) places, stages and publishes alone. Thread t
            owns token t. The run lengths stay in this block's LDS (``lds_hist[d]``) for the early puts."""
            w = cco.Window(arg_win)
            wb, ws = window_geometry(arg_win, HOIST)
            weights = ptr_buf_tensor(arg_wts, fx.Float32)
            l_rows = lds_hist
            l_routes = lds_hist + fx.Int64(npes * 4)
            if tid < fx.Int32(2 * npes):
                comm_ops.store_i32_lds(lds_hist + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
            if const_expr(PUB1):
                lds_only_barrier()
            else:
                fx.barrier()
            if tid < tokens:
                t = fx.Int32(tid)
                # every global load before the first store (a load waits behind the stores issued before it)
                gs = [ids[t * fx.Int32(topk) + fx.Int32(k)] for k in range_constexpr(topk)]
                wbits = [fx.Vector.from_elements([weights[t * fx.Int32(topk) + fx.Int32(k)]], fx.Float32)
                         .bitcast(fx.Int32)[0] for k in range_constexpr(topk)]
                f = firsts(t)
                pos = []
                for dd in range_constexpr(npes):
                    p_ = fx.Int32(-1)
                    if f[dd] < fx.Int32(epr):
                        p_ = fx.Int32(comm_ops.atomic_add_lds(l_rows + fx.Int64(dd * 4), fx.Int32(1)))
                        comm_ops.store_i32_global_system_monotonic(
                            fx.Int64(arg_row_tok) + fx.Int64(fx.Int32(dd * cap) + p_) * fx.Int64(4), t)
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(arg_rowpos) + fx.Int64(t * fx.Int32(npes) + fx.Int32(dd)) * fx.Int64(4), p_)
                    pos.append(p_)
                for k in range_constexpr(topk):
                    g = gs[k]
                    weight_bits = wbits[k]
                    if g >= fx.Int32(0):
                        dst = g // fx.Int32(epr)
                        e_local = g - dst * fx.Int32(epr)
                        slot = fx.Int32(comm_ops.atomic_add_lds(l_routes + fx.Int64(dst) * fx.Int64(4), fx.Int32(1)))
                        pd = pos[0]
                        for dd in range_constexpr(1, npes):
                            pd = (dst == fx.Int32(dd)).select(pos[dd], pd)
                        landing = (dst == fx.Int32(rank)).select(
                            fx.Int32(rank * cap), fx.Int32(arena.n_rows + rank * cap))
                        at = peer_addr(w, wb, ws, HOIST, dst, arena.off_stage) + fx.Int64(
                            fx.Int32(rank * arena.stage_routes) + slot) * fx.Int64(16)
                        comm_ops.store_i32_global_system_monotonic(at, e_local)
                        comm_ops.store_i32_global_system_monotonic(at + fx.Int64(4), landing + pd)
                        comm_ops.store_i32_global_system_monotonic(at + fx.Int64(8), weight_bits)
                        comm_ops.store_i32_global_system_monotonic(
                            at + fx.Int64(12), (fx.Int32(rank * cap) + t) | (fx.Int32(k) << fx.Int32(24)))
            # bit 512: the LDS totals only; the stores above retire with the ones below (one round trip)
            if const_expr(PUB1):
                lds_only_barrier()
            else:
                fx.barrier()
            # need (a receiver running the plan build waits for my whole run) and the counts, then the flags
            for j in range_constexpr((E + PB - 1) // PB):  # a thread an expert, PB experts a pass
                ge = tid if j == 0 else tid + fx.Int32(j * PB)
                if ge < fx.Int32(E):
                    dn = ge // fx.Int32(epr)
                    n_dn = fx.Int32(comm_ops.load_i32_lds(l_rows + fx.Int64(dn) * fx.Int64(4)))
                    comm_ops.store_i32_global_system_monotonic(
                        peer_addr(w, wb, ws, HOIST, dn, arena.off_need)
                        + fx.Int64(fx.Int32(rank * epr) + ge - dn * fx.Int32(epr)) * fx.Int64(4),
                        chunks_for_rows(n_dn, arena),
                    )
            if tid < fx.Int32(npes):
                d = tid
                routes_d = fx.Int32(comm_ops.load_i32_lds(l_routes + fx.Int64(d) * fx.Int64(4)))
                n_d = fx.Int32(comm_ops.load_i32_lds(l_rows + fx.Int64(d) * fx.Int64(4)))
                # (no subscript store on a closure name: FlyDSL would make it this function's local)
                comm_ops.store_i32_global_system_monotonic(fx.Int64(arg_cnt) + fx.Int64(d) * fx.Int64(4), n_d)
                rv = (d != fx.Int32(rank)).select(routes_d, fx.Int32(0))
                land_d = fx.Int32(0)
                for dp in range_constexpr(npes - 1):
                    vdp = fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(dp * 4), rv))
                    land_d = land_d + (fx.Int32(dp) < d).select(vdp, fx.Int32(0))
                comm_ops.store_i32_global_system_monotonic(
                    peer_addr(w, wb, ws, HOIST, d, arena.off_scount) + fx.Int64(rank * 4), routes_d)
                comm_ops.store_i32_global_system_monotonic(
                    peer_addr(w, wb, ws, HOIST, d, arena.off_landoff) + fx.Int64(rank * 4), land_d)
                nch_d = (d != fx.Int32(rank)).select(chunks_for_rows(n_d, arena), fx.Int32(0))
                comm_ops.store_i32_global_system_monotonic(
                    peer_addr(w, wb, ws, HOIST, d, arena.off_nchunks) + fx.Int64(rank * 4), nch_d)
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            if tid < fx.Int32(npes):
                comm_ops.atomic_add_system(
                    peer_addr(w, wb, ws, HOIST, tid, arena.off_flags) + fx.Int64(rank * 4), fx.Int32(epr))
            stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(5))

        _ = SOLO
        if const_expr(SOLO):
            if bid == fx.Int32(0):
                solo_plan()
            # the workers read the placement after this (write-through stores, read with system loads)
            tree_barrier(fx.Int64(arg_bar), fx.Int32(nblocks), tid, bid, release=False, acquire=False)
        # ---- plan 1: count
        for g in range(tid, fx.Int32(0 if SOLO else E), fx.Int32(PB)):
            comm_ops.store_i32_lds(lds_hist + fx.Int64(g) * fx.Int64(4), fx.Int32(0))
            comm_ops.store_i32_lds(lds_cursor + fx.Int64(g) * fx.Int64(4), fx.Int32(0))
        if const_expr(LISTS):
            if tid < fx.Int32(2):
                comm_ops.store_i32_lds(lds_hist + fx.Int64(LQ_CNT) + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
        fx.barrier()
        for t in range(t_first, fx.Int32(0) if SOLO else tokens, t_step):
            f = firsts(t)
            for dd in range_constexpr(npes):
                if f[dd] < fx.Int32(epr):
                    # no_plan: one counter per destination (cell ``d * epr``), not per first expert
                    comm_ops.atomic_add_lds(
                        lds_hist + fx.Int64(fx.Int32(dd * epr) + (fx.Int32(0) if NOPLAN else f[dd]))
                        * fx.Int64(4), fx.Int32(1)
                    )
        fx.barrier()
        if const_expr(not NOPLAN and LISTS):
            for g in range(tid, fx.Int32(E), fx.Int32(PB)):
                v = fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(g) * fx.Int64(4)))
                # the atomic's old value is this block's offset inside ``g``: the reservation (no cursor round)
                taken = fx.Int32(0)
                if v > fx.Int32(0):
                    taken = fx.Int32(comm_ops.atomic_add_agent(hist_addr + fx.Int64(g) * fx.Int64(4), v))
                comm_ops.store_i32_lds(lds_base + fx.Int64(g) * fx.Int64(4), taken)
        if const_expr(not NOPLAN and not LISTS):
            for g in range(tid, fx.Int32(E), fx.Int32(PB)):
                v = fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(g) * fx.Int64(4)))
                if v > fx.Int32(0):
                    comm_ops.atomic_add_agent(hist_addr + fx.Int64(g) * fx.Int64(4), v)
        if const_expr(not NOPLAN):
            # B1: what it publishes is atomics (no release), and nothing read after it can be in
            # this XCD's L2 from earlier in the kernel (no acquire)
            tree_barrier(fx.Int64(arg_bar), fx.Int32(nblocks), tid, bid, release=False, acquire=False)
        stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(1))

        # ---- plan 2: bases (and, in block 0, cum and cnt)
        if const_expr(NOPLAN and not SOLO):
            # no expert sections: a block's rows of run ``d`` start where its reservation says
            for g in range(tid, fx.Int32(E), fx.Int32(PB)):
                comm_ops.store_i32_lds(lds_base + fx.Int64(g) * fx.Int64(4), fx.Int32(0))
        # (no_plan: no wave takes this branch; ``cum`` / ``cnt`` / ``lds_cum`` are not built)
        # wave ``d`` scans destination ``d``'s experts, a lane each: one load a lane, not a chain of ``epr``
        if wave < fx.Int32(0 if NOPLAN else npes):
            run = fx.Int32(0)
            for c_ in range_constexpr((epr + 63) // 64):
                e = lane + fx.Int32(64 * c_)
                g = wave * fx.Int32(epr) + e
                h = fx.Int32(0)
                if e < fx.Int32(epr):
                    h = hist[g]
                incl = _row_scan_i32(h) + run
                if e < fx.Int32(epr):
                    at_b = lds_base + fx.Int64(g) * fx.Int64(4)
                    if const_expr(LISTS):
                        comm_ops.store_i32_lds(at_b, incl - h + fx.Int32(comm_ops.load_i32_lds(at_b)))
                    else:
                        comm_ops.store_i32_lds(at_b, incl - h)
                    comm_ops.store_i32_lds(lds_cum + fx.Int64(g) * fx.Int64(4), incl)
                    if bid == fx.Int32(0):
                        cum[g] = incl
                run = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), incl))))
            if (bid == fx.Int32(0)) & (lane == fx.Int32(0)):
                cnt[wave] = run
        fx.barrier()
        # This block's tokens for ``g`` take the rows ``base[g] + (what earlier blocks took) ...``:
        # one atomic per (block, g) reserves them, instead of one per token (bit 2048 with a plan: taken above).
        if const_expr(not (LISTS and not NOPLAN)):
            for g in range(tid, fx.Int32(0 if SOLO else E), fx.Int32(PB)):
                v = fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(g) * fx.Int64(4)))
                if v > fx.Int32(0):
                    taken = fx.Int32(comm_ops.atomic_add_agent(cursor_addr + fx.Int64(g) * fx.Int64(4), v))
                    comm_ops.store_i32_lds(
                        lds_base + fx.Int64(g) * fx.Int64(4),
                        fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(g) * fx.Int64(4))) + taken,
                    )
            fx.barrier()

        # ---- plan 3: place every token
        for t in range(t_first, fx.Int32(0) if (SOLO or LISTS) else tokens, t_step):
            f = firsts(t)
            for dd in range_constexpr(npes):
                pos = fx.Int32(-1)
                if f[dd] < fx.Int32(epr):
                    g = fx.Int32(dd * epr) + (fx.Int32(0) if NOPLAN else f[dd])
                    slot = fx.Int32(comm_ops.atomic_add_lds(lds_cursor + fx.Int64(g) * fx.Int64(4), fx.Int32(1)))
                    pos = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(g) * fx.Int64(4))) + slot
                    row_tok[fx.Int32(dd * cap) + pos] = t
                rowpos[t * fx.Int32(npes) + fx.Int32(dd)] = pos
        if const_expr(LISTS):
            # bit 2048: also keep the token's rows in LDS and deal it into pass 1's list (a row in an early chunk
            # of another rank's run) or pass 2's; a token with no row is in neither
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

        def token_rows(t):
            if const_expr(SOLO):
                # the comm block's write-through stores, after B1: system loads (no stale line of the last call)
                return [fx.Int32(comm_ops.load_i32_global_system(
                    fx.Int64(arg_rowpos) + fx.Int64(t * fx.Int32(npes) + fx.Int32(dd)) * fx.Int64(4)))
                    for dd in range_constexpr(npes)]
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
                    items.append((t, i - q * fx.Int32(SPLIT), ps, inb & (n_rows > fx.Int32(0)) & want))
                quant_items(items)

        def quant_pass_lists(early_pass):
            """Bit 2048: ``quant_pass`` over this pass's list (the plan dealt the tokens), the rows from the
            plan's LDS copy."""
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
                    q = fx.Int32(comm_ops.load_i32_lds(
                        lds_hist + fx.Int64(LQ_LIST) + fx.Int64(l0 + li) * fx.Int64(4)))
                    ps = [fx.Int32(comm_ops.load_i32_lds(
                        lds_hist + fx.Int64(LQ_ROWS) + fx.Int64(q * fx.Int32(npes) + fx.Int32(dd)) * fx.Int64(4)))
                        for dd in range_constexpr(npes)]
                    items.append((tok_of(q), i - li * fx.Int32(SPLIT), ps, inb))
                quant_items(items)

        def stage_routes():
            """Push my routes to every destination's staging area, then ``need``, then (last
            block out) the counts and flags. Only ``rowpos`` and ``cum`` are needed, both ready
            once the plan is done, so this runs before the quant (its second pass, where the plan has a first
            one): the destination then runs its layout while I am still quantising."""
            stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(4))
            weights = ptr_buf_tensor(arg_wts, fx.Float32)
            w = cco.Window(arg_win)
            wb, ws = window_geometry(arg_win, HOIST)
            # this block's routes are those of ITS tokens, counted ``r = q * topk + k`` and
            # mapped back to the route number ``tok_of(q) * topk + k``
            r0 = tid
            r_end = n_own * fx.Int32(topk)
            r_step = fx.Int32(PB)
            # LDS (the plan's, free now): per destination this block's count | base | slot
            l_cnt = lds_hist
            l_base = lds_hist + fx.Int64(npes * 4)
            l_slot = lds_hist + fx.Int64(2 * npes * 4)
            l_last = lds_hist + fx.Int64(4 * E * 4)   # "I am the last block" flag, past ``cum``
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
                if const_expr(LISTS):
                    # bit 2048: where destination ``tid``'s entries start in this block's LDS list
                    off_d = fx.Int32(0)
                    for dp in range_constexpr(npes - 1):
                        off_d = off_d + (fx.Int32(dp) < tid).select(
                            fx.Int32(comm_ops.load_i32_lds(l_cnt + fx.Int64(dp * 4))), fx.Int32(0))
                    comm_ops.store_i32_lds(lds_hist + fx.Int64(LS_OFF) + fx.Int64(tid) * fx.Int64(4), off_d)
            fx.barrier()
            for r in range(r0, fx.Int32(0) if LISTS else r_end, r_step):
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
                    at = peer_addr(w, wb, ws, HOIST, dst, arena.off_stage) + fx.Int64(
                        fx.Int32(rank * arena.stage_routes) + pos
                    ) * fx.Int64(16)
                    weight_bits = fx.Vector.from_elements([weights[i]], fx.Float32).bitcast(fx.Int32)[0]
                    word = (fx.Int32(rank * cap) + token) | (k << fx.Int32(24))
                    if const_expr(MRG_J):
                        word = word | route_mark(token, g)
                    if const_expr(IN_ORDER):
                        e_local = e_local | place_mark(token, k, g)
                    comm_ops.store_i32_global_system_monotonic(at, e_local)
                    comm_ops.store_i32_global_system_monotonic(
                        at + fx.Int64(4), landing + rowpos[token * fx.Int32(npes) + dst]
                    )
                    comm_ops.store_i32_global_system_monotonic(at + fx.Int64(8), weight_bits)
                    comm_ops.store_i32_global_system_monotonic(at + fx.Int64(12), word)
            if const_expr(LISTS):
                # bit 2048: the entries go to this block's LDS list, destination-major; then per destination one
                # contiguous run of its staging area, one 16-byte write-through store per entry (a wave covers up
                # to 1 KB of consecutive bytes instead of 64 scattered dwords)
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
                        landing = (dst == fx.Int32(rank)).select(
                            fx.Int32(rank * cap), fx.Int32(arena.n_rows + rank * cap)
                        )
                        weight_bits = fx.Vector.from_elements([weights[i]], fx.Float32).bitcast(fx.Int32)[0]
                        word = (fx.Int32(rank * cap) + token) | (k << fx.Int32(24))
                        if const_expr(MRG_J):
                            word = word | route_mark(token, g)
                        if const_expr(IN_ORDER):
                            e_local = e_local | place_mark(token, k, g)
                        at_l = lds_hist + fx.Int64(LS_ENT) + fx.Int64(
                            fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(LS_OFF) + fx.Int64(dst) * fx.Int64(4)))
                            + slot) * fx.Int64(16)
                        comm_ops.store_i32_lds(at_l, e_local)
                        comm_ops.store_i32_lds(at_l + fx.Int64(4), landing + rowpos[token * fx.Int32(npes) + dst])
                        comm_ops.store_i32_lds(at_l + fx.Int64(8), weight_bits)
                        comm_ops.store_i32_lds(at_l + fx.Int64(12), word)
                fx.barrier()
                # the window's base and stride are read before the first store (a load after a remote store
                # waits for it)
                sb, ss = (wb, ws) if HOIST else window_geometry(arg_win, True)
                for dd in range_constexpr(npes):
                    n_dd = fx.Int32(comm_ops.load_i32_lds(l_cnt + fx.Int64(dd * 4)))
                    o_dd = fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(LS_OFF + dd * 4)))
                    b_dd = fx.Int32(comm_ops.load_i32_lds(l_base + fx.Int64(dd * 4)))
                    st_addr = _uniform_i64(sb + fx.Int64(dd) * ss + fx.Int64(arena.off_stage + rank * arena.stage_routes * 16))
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
                    if const_expr(IN_ORDER):
                        chunks = chunks | (cum_ge << fx.Int32(NEED_ROWS))
                    comm_ops.store_i32_global_system_monotonic(
                        peer_addr(w, wb, ws, HOIST, dst, arena.off_need)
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
                # Two levels, like ``tree_barrier``: ``quant_blocks`` atomics on ONE line
                # serialise, so the blocks of a group share a counter and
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
            # single thread walking the 8 destinations serialises 16 round trips. Lane ``d``
            # does its own destination's scount store and flag bump.
            if fx.Int32(comm_ops.load_i32_lds(l_last)) > fx.Int32(0):
                if tid == fx.Int32(0):
                    comm_ops.fence_agent_acquire()
                # bit 1024: lane d's two reads (my routes to d, my run for d) issued together, before any store
                rd = fx.Int32(0)
                nd = fx.Int32(0)
                if const_expr(HOIST):
                    if tid < fx.Int32(npes):
                        rd = fx.Int32(comm_ops.atomic_add_agent(
                            cursor_addr + fx.Int64(STAGE_CUR) * fx.Int64(4) + fx.Int64(tid) * fx.Int64(4), fx.Int32(0)))
                        nd = (fx.Int32(comm_ops.atomic_add_agent(
                            cursor_addr + fx.Int64(tid * fx.Int32(epr)) * fx.Int64(4), fx.Int32(0))) if NOPLAN
                            else fx.Int32(comm_ops.load_i32_lds(
                                lds_cum + fx.Int64(tid * fx.Int32(epr) + fx.Int32(epr - 1)) * fx.Int64(4))))
                if const_expr(NOPLAN and HOIST):
                    # ``need`` by wave 0: my run for expert e's rank from lane e // epr (no atomic per expert)
                    if tid < fx.Int32(64):
                        for j in range_constexpr((E + 63) // 64):
                            e_ = tid + fx.Int32(64 * j)
                            dn = e_ // fx.Int32(epr)
                            dn = (dn < fx.Int32(npes)).select(dn, fx.Int32(0))
                            n_dn = fx.Int32(rocdl.ds_bpermute(T.i32, dn * fx.Int32(4), nd))
                            if e_ < fx.Int32(E):
                                comm_ops.store_i32_global_system_monotonic(
                                    peer_addr(w, wb, ws, HOIST, dn, arena.off_need)
                                    + fx.Int64(fx.Int32(rank * epr) + e_ - dn * fx.Int32(epr)) * fx.Int64(4),
                                    chunks_for_rows(n_dn, arena),
                                )
                if const_expr(NOPLAN and PUB1 and not HOIST):
                    # bit 512: ``need`` by wave 0 alone, retired by the counts' s_waitcnt below (one round trip)
                    if tid < fx.Int32(64):
                        for j in range_constexpr((E + 63) // 64):
                            e_ = tid + fx.Int32(64 * j)
                            if e_ < fx.Int32(E):
                                dn = e_ // fx.Int32(epr)
                                n_dn = fx.Int32(comm_ops.atomic_add_agent(
                                    cursor_addr + fx.Int64(dn * fx.Int32(epr)) * fx.Int64(4), fx.Int32(0)))
                                comm_ops.store_i32_global_system_monotonic(
                                    peer_addr(w, wb, ws, HOIST, dn, arena.off_need)
                                    + fx.Int64(fx.Int32(rank * epr) + e_ - dn * fx.Int32(epr)) * fx.Int64(4),
                                    chunks_for_rows(n_dn, arena),
                                )
                if const_expr(NOPLAN and not PUB1 and not HOIST):
                    # no counting sort, but a receiver may run the plan build (its own call is larger): every
                    # expert of mine there needs my WHOLE run, so ``need`` = the run's chunks, before the flag
                    fx.barrier()
                    if tid < fx.Int32(E):
                        dn = tid // fx.Int32(epr)
                        n_dn = fx.Int32(comm_ops.atomic_add_agent(
                            cursor_addr + fx.Int64(dn * fx.Int32(epr)) * fx.Int64(4), fx.Int32(0)))
                        comm_ops.store_i32_global_system_monotonic(
                            peer_addr(w, wb, ws, HOIST, dn, arena.off_need)
                            + fx.Int64(fx.Int32(rank * epr) + tid - dn * fx.Int32(epr)) * fx.Int64(4),
                            chunks_for_rows(n_dn, arena),
                        )
                    rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                if tid < fx.Int32(npes):
                    d = tid
                    routes_d = rd if HOIST else fx.Int32(
                        comm_ops.atomic_add_agent(cursor_addr + fx.Int64(STAGE_CUR) * fx.Int64(4)
                                                  + fx.Int64(d) * fx.Int64(4), fx.Int32(0))
                    )
                    # lane d also publishes land_off for destination d = the routes I
                    # send the ranks below d other than me (the lanes < d, read across the wave), so d's
                    # GEMM2 places its rows for me in my R without a gathered bigcnt.
                    rv = (d != fx.Int32(rank)).select(routes_d, fx.Int32(0))
                    land_d = fx.Int32(0)
                    for dp in range_constexpr(npes - 1):
                        vdp = fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(dp * 4), rv))
                        land_d = land_d + (fx.Int32(dp) < d).select(vdp, fx.Int32(0))
                    comm_ops.store_i32_global_system_monotonic(
                        peer_addr(w, wb, ws, HOIST, d, arena.off_scount) + fx.Int64(rank * 4), routes_d
                    )
                    comm_ops.store_i32_global_system_monotonic(
                        peer_addr(w, wb, ws, HOIST, d, arena.off_landoff) + fx.Int64(rank * 4), land_d
                    )
                    # the puts of my run for d this call (0 for my own run: it never travels).
                    # The run's length comes from this block's own LDS copy of ``cum`` (its last expert),
                    # not from ``cnt``: that is block 0's plain store, and this block (on another XCD, after
                    # only an agent acquire) can read the previous call's value from memory. A stale length
                    # is harmless while both calls cut their run into the same number of chunks, but when the
                    # run crosses a chunk boundary between calls, ``expected`` counts a chunk that is never put
                    # (the next call's gates then wait forever) or misses one (its gates pass early).
                    # no_plan: the run's length is every block's reservation on ``cursor[d * epr]`` (all made
                    # before their done arrivals); ``cnt`` is block 0's store after B3 (the previous call's here)
                    n_d = nd if HOIST else (fx.Int32(comm_ops.atomic_add_agent(
                        cursor_addr + fx.Int64(d * fx.Int32(epr)) * fx.Int64(4), fx.Int32(0))) if NOPLAN else fx.Int32(
                        comm_ops.load_i32_lds(lds_cum + fx.Int64(d * fx.Int32(epr) + fx.Int32(epr - 1)) * fx.Int64(4))))
                    nch_d = (d != fx.Int32(rank)).select(chunks_for_rows(n_d, arena), fx.Int32(0))
                    comm_ops.store_i32_global_system_monotonic(
                        peer_addr(w, wb, ws, HOIST, d, arena.off_nchunks) + fx.Int64(rank * 4), nch_d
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
                        peer_addr(w, wb, ws, HOIST, d, arena.off_flags) + fx.Int64(rank * 4),
                        fx.Int32(epr),
                    )
            stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(5))

        def front():
            """What a quant block does up to the rendezvous B3, and the route staging: with the plan behind its
            arrival there, else before quant pass 1."""
            if const_expr(NOPLAN and not SOLO):
                stage_routes()
            if const_expr(LISTS):
                quant_pass_lists(True)
            else:
                quant_pass(True)
            if const_expr(not NOPLAN):
                # the early rows are in memory: arrive at B3, then stage the routes
                stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(6))
                tree_barrier(fx.Int64(arg_bar) + fx.Int64(bar3_off), fx.Int32(nblocks), tid, bid,
                             release=False, acquire=False, wait=False)
                stage_routes()

        def back():
            """What a quant block does after B3: quant pass 2 and (fused) its one-way arrival
            at ``qdone``."""
            if const_expr(LISTS):
                quant_pass_lists(False)
            else:
                quant_pass(False)
            if const_expr(fused):
                # my rows are written through, so retired = in memory (where the copy engine
                # reads). Every wave waits for its own stores, then ONE thread adds 1: the
                # arrival does not wait for the other blocks.
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()
                if tid == fx.Int32(0):
                    comm_ops.atomic_add_agent(fx.Int64(arg_qdone), fx.Int32(1))

        def stamp_i(buf, i):
            buf[i] = memrealtime()

        def post_early(ring):
            """Comm wave p: this call's ready words for peer p, then the puts of its early chunks (``ring`` False:
            the packets only)."""
            peer = wave
            if (peer < fx.Int32(npes)) & (peer != fx.Int32(rank)):
                n = (fx.Int32(comm_ops.load_i32_lds(lds_hist + fx.Int64(peer) * fx.Int64(4)))
                     if NOPLAN else cnt[peer])
                n_chunks = chunks_for_rows(n, arena)
                early = (n_chunks < fx.Int32(arena.early_chunks)).select(n_chunks, fx.Int32(arena.early_chunks))
                # this call's ready words for peer: my running total after each chunk (written through and
                # retired before the first put reads them)
                my_ = fx.Int64(cco.Window(arg_win).lsa_ptr(rank, 0))
                sent_a = my_ + fx.Int64(arena.off_sent) + fx.Int64(peer) * fx.Int64(4)
                base = fx.Int32(comm_ops.load_i32_global_system(sent_a))
                for c in range(lane, n_chunks, fx.Int32(64)):
                    c = fx.Int32(c)
                    comm_ops.store_i32_global_system_monotonic(
                        my_ + fx.Int64(arena.off_vals)
                        + (fx.Int64(peer) * fx.Int64(arena.max_chunks) + fx.Int64(c)) * fx.Int64(4),
                        base + c + fx.Int32(1))
                if lane == fx.Int32(0):
                    comm_ops.store_i32_global_system_monotonic(sent_a, base + n_chunks)
                    comm_ops.store_i32_global_system_monotonic(
                        my_ + fx.Int64(arena.off_vbase) + fx.Int64(peer) * fx.Int64(4), base)
                rocdl.s_waitcnt(vmcnt=0)
                put_chunks(cco.DevComm(arg_dev_comm).sdma(), arg_win, peer, fx.Int32(0), early, n, lane,
                           rank=rank, arena=arena, cco=cco, ring=ring)
                if const_expr(trace and ring):
                    if lane == fx.Int32(0):
                        stamp_i(trace_buf, fx.Int32(PREP_SLOTS * nblocks) + peer)

        if bid != fx.Int32(0):
            front()
        elif const_expr(not NOPLAN):
            post_early(False)
        # Every early row is written through and retired from here on (the rendezvous waits on
        # the store counters), so the comm workgroup can put the early chunks with nothing else
        # to check. The rest of the quant follows it, off that critical path. B3, like B1,
        # publishes only atomics and write-through stores (no release) and needs no acquire.
        if const_expr(NOPLAN):
            stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(6))
            tree_barrier(fx.Int64(arg_bar) + fx.Int64(bar3_off), fx.Int32(nblocks), tid, bid,
                         release=False, acquire=False)
        elif bid == fx.Int32(0):
            tree_barrier(fx.Int64(arg_bar) + fx.Int64(bar3_off), fx.Int32(nblocks), tid, bid,
                         release=False, acquire=False)
        stamp(trace_buf, bid * fx.Int32(PREP_SLOTS) + fx.Int32(8))   # trace: B3 passed

        if bid == fx.Int32(0):
            if const_expr(NOPLAN and not SOLO):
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
            if const_expr(NOPLAN):
                post_early(True)
            else:
                # the packets are in the rings: the doorbells
                if (wave < fx.Int32(npes)) & (wave != fx.Int32(rank)) & (lane == fx.Int32(0)):
                    if cnt[wave] > fx.Int32(0):
                        cco.DevComm(arg_dev_comm).sdma().commit(wave, 0, coop=cco.CoopScope.THREAD)
                    if const_expr(trace):
                        stamp_i(trace_buf, fx.Int32(PREP_SLOTS * nblocks) + wave)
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


#: merged return rows by share: the link's idle time before a call's first return rows, in 1/64 of the rank's rows
MRG_IDLE = 8


def layout_lds_words(arena, mrg=False, in_order=False):
    """LDS words ``layout_phase`` needs (the same count for the standalone kernel and for the
    fused GEMM1, which lends it the front of its LDS pool)."""
    npes, epr = arena.npes, arena.experts_per_rank
    # per source n | prefix (npes + 1) | per (expert, source) cell: count, slot, base, source prefix |
    # per expert: section base, routes | total rows | max tiles | ``mrg``: per cell deferred base, its S base,
    # the rank's S base of the cell | rows per source
    return (
        npes
        + (npes + 1)
        + 4 * epr * npes
        + 2 * epr
        + 2
        + (3 * epr * npes + npes if mrg else 0)
        + (
            epr * npes if in_order else 0
        )  # per cell: the rows without a place of their own
    )


def merges(by_source, rank, tokens, mrg):
    """``mrg`` with a share: 1 if this rank merges its return rows in this call (``layout_phase``), from the rows it has of
    each source."""
    most, rows = fx.Int32(0), fx.Int32(0)
    for s_ in range_constexpr(len(by_source)):
        rows = rows + by_source[s_]
        most = ((fx.Int32(s_) != fx.Int32(rank)) & (by_source[s_] > most)).select(
            by_source[s_], most
        )
    before = fx.Int32(tokens) * fx.Int32(mrg[7])
    idle = rows * fx.Int32(MRG_IDLE)
    before = (before > idle).select(before, idle)
    return (
        (most * fx.Int32(64) + before >= rows * fx.Int32(mrg[5]))
        | (rows >= fx.Int32(mrg[6] or 1 << 30))
    ).select(fx.Int32(1), fx.Int32(0))


def pf_words(epr, npes, max_tok, mrg_j_max):
    """(words of GEMM2's ``pf`` table, word of its deferred S bases, word of its link table): ``[s][e]`` counts,
    ``land_off[p]``, ``[s][e]`` deferred S bases, then ``link[(s * max_tok + t) * J + j]`` = (S row, sort tile) of
    a token's deferred row j (``mrg_j_max`` rows a token at most), 8-byte aligned."""
    EP = epr * npes
    defb = EP + npes
    link = (defb + EP + 1) // 2 * 2
    return link + npes * max_tok * mrg_j_max * 2, defb, link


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
    fx_bits=0,
    lay1=0,
    mrg=(),
    tokens=0,
    in_order=False,
):
    """The receiver's layout, as code any resident kernel can run: ``nb`` blocks (this one is
    ``lbid``) of ``tpb`` threads, with ``L`` the LDS address of ``layout_lds_words`` words.

    ``lay1`` (= the caller's worker count, ``nb`` must be 1): ONE block builds the whole
    layout from its own LDS counts (no ``hist`` / ``cursor`` atomics, no grid rendezvous), every table
    written through; the pads and tile tables first, then ``ldone`` += 1 (the scheduler may start),
    then the routes, then ``ldone`` += ``lay1 - 1`` (the workers wait for ``lay1``, then acquire).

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

    ``mrg`` = (J, send rows, ``pf_words``' deferred word, its link word, the S places a deferred row takes, a share in
    1/64, rows, 1/64 rows a token dispatches to one rank; not with ``lay1``): merged return rows. With a share > 0 this
    rank merges only where its busiest link carries at least that share of its rows (the most rows it returns to one
    other rank, behind its own dispatch to it or the time until the first rows are ready, MRG_IDLE / 64 of its rows),
    or from that many rows on (0: no such bound); else it drops the marks and every row goes alone. A
    route whose srcmap word has bit 31 set (mark 8 + j) is a deferred row. A cell holds its returned rows first, its
    deferred rows behind them; its counters hold both (returned | deferred << MRG_SH). The deferred rows of all cells sit
    in S behind every returned row, cells in (expert, source) order; a cell is staged only if it fits whole
    (``pf`` deferred base -1 otherwise: its rows go alone). Each deferred row writes its link entry.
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
    EP = epr * npes  # one cell per (local expert e, source s), index e * npes + s
    L_N, L_PREF = 0, npes
    L_H = L_PREF + npes + 1
    L_SLOT, L_BASE, L_SB = L_H + EP, L_H + 2 * EP, L_H + 3 * EP
    L_EB, L_T = L_H + 4 * EP, L_H + 4 * EP + epr
    L_TOT = L_T + epr
    L_MET = L_TOT + 1
    # ``mrg``: per cell this block's deferred sorted base, its deferred S base (-1: not staged), the rank's S base
    MRG_J, MRG_SEND, PF_DEFB, PF_LINK, MRG_W, MRG_SHARE = (
        tuple(mrg[:6]) if len(mrg) > 0 else (0, 0, 0, 0, 1, 0)
    )
    L_DB, L_DS, L_DEF = L_MET + 1, L_MET + 1 + EP, L_MET + 1 + 2 * EP
    L_RT = L_DEF + EP
    # ``in_order``: per cell this block's rows without a place of their own
    IN_ORDER = int(bool(in_order))
    L_OT = L_RT + npes if MRG_J else L_MET + 1
    if IN_ORDER and lay1:
        raise ValueError("in_order: not with lay1")
    gtid = lbid * fx.Int32(tpb) + tid

    def lw(i):
        return L + fx.Int64(i) * fx.Int64(4)

    def lld(i):
        return fx.Int32(comm_ops.load_i32_lds(lw(i)))

    def lst(i, v):
        comm_ops.store_i32_lds(lw(i), v)

    SOLO = int(lay1)

    def wst(t, base, i, v):
        """``t[i] = v``; ``lay1``: written through (in memory once retired, no release)."""
        if const_expr(SOLO):
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(base) + fx.Int64(i) * fx.Int64(4), fx.Int32(v)
            )
        else:
            t[i] = v

    expected = ptr_buf_tensor(arg_expected, fx.Int32)
    # 1. every source's routes of this call are here
    if const_expr(fx_bits & 4096):
        # fx_bits bit 4096: wave 0 polls and runs the block's one acquire, then the one block barrier
        if tid < fx.Int32(64):
            if tid < fx.Int32(npes):
                comm_ops.spin_until_ge_i32_system(
                    win + fx.Int64(OFF_FLAGS) + fx.Int64(tid) * fx.Int64(4),
                    expected[fx.Int32(npes) + tid],
                )
            comm_ops.fence_system_acquire()
            rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
    else:
        if tid < fx.Int32(npes):
            # relaxed poll: the load is system-scope anyway, and ``acquire=True`` would make every
            # poll iteration invalidate the whole L2 (``buffer_inv sc0 sc1``). One acquire
            # after the barrier is what the staged routes need.
            comm_ops.spin_until_ge_i32_system(
                win + fx.Int64(OFF_FLAGS) + fx.Int64(tid) * fx.Int64(4),
                expected[fx.Int32(npes) + tid],
            )
        fx.barrier()
        if const_expr((fx_bits & 1) or SOLO):
            # fx_bits bit 1: one wave per block invalidates (the caches are the CU's and the XCD's, not the
            # wave's): 255 L2 invalidates a call instead of 8 per block
            if tid == fx.Int32(0):
                comm_ops.fence_system_acquire()
                rocdl.s_waitcnt(0)
            fx.barrier()
        else:
            comm_ops.fence_system_acquire()
    if const_expr(ph is not None):  # trace: the caller's phase stamp, routes seen
        ph(6)
    if const_expr(device_arm):
        # every source has published its chunk count with its flag: add it to its running total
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
        if const_expr(IN_ORDER):
            lst(fx.Int32(L_OT) + c, fx.Int32(0))
    if const_expr(MRG_SHARE):
        if tid < fx.Int32(npes):
            lst(fx.Int32(L_RT) + tid, fx.Int32(0))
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
        if const_expr(IN_ORDER):
            if e < fx.Int32(256):
                comm_ops.atomic_add_lds(
                    lw(fx.Int32(L_OT) + e * fx.Int32(npes) + src), fx.Int32(1)
                )
        e = e & fx.Int32(255)
        inc = fx.Int32(1)
        if const_expr(MRG_J):
            # a deferred row (srcmap bit 31) counts in the cell's high bits
            inc = (stage[w0 + fx.Int32(3)] < fx.Int32(0)).select(
                fx.Int32(1 << MRG_SH), fx.Int32(1)
            )
        comm_ops.atomic_add_lds(lw(fx.Int32(L_H) + e * fx.Int32(npes) + src), inc)
    fx.barrier()
    if const_expr(not SOLO):
        for c in range(tid, fx.Int32(EP), fx.Int32(tpb)):
            c = fx.Int32(c)
            v = lld(fx.Int32(L_H) + c)
            # mrg: a packed count may have bit 31 set
            if (v != fx.Int32(0)) if MRG_J else (v > fx.Int32(0)):
                comm_ops.atomic_add_agent(
                    fx.Int64(arg_hist) + fx.Int64(c) * fx.Int64(4), v
                )
        # bit 4096: no acquire (one L2 invalidate a block); ``hist`` is read with system-scope loads
        tree_barrier(
            fx.Int64(arg_bar),
            fx.Int32(nb),
            tid,
            lbid,
            release=False,
            acquire=not (fx_bits & 4096),
        )
    if const_expr(ph is not None):  # trace: counted
        ph(7)

    # 3. per expert: its rows ordered by source -- the exclusive source prefix of every (e, s) cell
    #    and the expert's total (threads e < epr); block 0 also writes the counts GEMM2's closed form
    #    reads (``pf`` behind ``hist``: [s][e] counts, then the land_off words the owners published)
    pf_base = fx.Int64(arg_hist) + fx.Int64(2 * EP * 4)
    pf = ptr_buf_tensor(pf_base, fx.Int32)
    if const_expr(not SOLO):
        # the counts once a block, on consecutive words, into ``L_BASE`` (free until the shares below)
        for c in range(tid, fx.Int32(EP), fx.Int32(tpb)):
            c = fx.Int32(c)
            if const_expr(fx_bits & 4096):
                lst(
                    fx.Int32(L_BASE) + c,
                    fx.Int32(
                        comm_ops.load_i32_global_system(
                            fx.Int64(arg_hist) + fx.Int64(c) * fx.Int64(4)
                        )
                    ),
                )
            else:
                lst(fx.Int32(L_BASE) + c, hist[c])
        fx.barrier()
    merge = fx.Int32(1)
    if const_expr(MRG_SHARE):
        # mrg: every block takes the same decision from the call's counts; without merging the counts are unpacked
        for c in range(tid, fx.Int32(EP), fx.Int32(tpb)):
            c = fx.Int32(c)
            v = lld(fx.Int32(L_BASE) + c)
            comm_ops.atomic_add_lds(
                lw(fx.Int32(L_RT) + c % fx.Int32(npes)),
                (v & fx.Int32(MRG_LOW)) + v.shrui(fx.Int32(MRG_SH)),
            )
        fx.barrier()
        merge = merges(
            [lld(L_RT + s_) for s_ in range_constexpr(npes)], rank, tokens, mrg
        )
        for c in range(tid, fx.Int32(EP), fx.Int32(tpb)):
            c = fx.Int32(c)
            for at in range_constexpr(2):
                i_c = fx.Int32((L_BASE, L_H)[at]) + c
                v = lld(i_c)
                lst(
                    i_c,
                    (merge != fx.Int32(0)).select(
                        v, (v & fx.Int32(MRG_LOW)) + v.shrui(fx.Int32(MRG_SH))
                    ),
                )
        fx.barrier()
    if tid < fx.Int32(epr):
        run_s = fx.Int32(0)
        for s_ in range_constexpr(npes):
            c_es = lld(
                fx.Int32(L_H if SOLO else L_BASE) + tid * fx.Int32(npes) + fx.Int32(s_)
            )
            lst(fx.Int32(L_SB) + tid * fx.Int32(npes) + fx.Int32(s_), run_s)
            if lbid == fx.Int32(0):
                wst(pf, pf_base, fx.Int32(s_ * epr) + tid, c_es)
            if const_expr(MRG_J):
                c_es = (c_es & fx.Int32(MRG_LOW)) + c_es.shrui(fx.Int32(MRG_SH))
            run_s = run_s + c_es
        lst(fx.Int32(L_T) + tid, run_s)
    if (lbid == fx.Int32(0)) & (tid < fx.Int32(npes)):
        wst(
            pf,
            pf_base,
            fx.Int32(EP) + tid,
            ptr_buf_tensor(win + fx.Int64(OFF_LANDOFF), fx.Int32)[tid],
        )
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
    if const_expr(MRG_J):
        # wave 1: the S place of each cell's first deferred row, behind every returned row, cells in (expert,
        # source) order; -1 when the cell does not fit whole (block 0 also hands them to GEMM2 in ``pf``)
        if (tid >= fx.Int32(64)) & (tid < fx.Int32(128)):
            ln = tid - fx.Int32(64)
            CPL = (EP + 63) // 64
            n_r = fx.Int32(0)
            n_d = fx.Int32(0)
            for q in range_constexpr(CPL):
                c = ln * fx.Int32(CPL) + fx.Int32(q)
                v = (c < fx.Int32(EP)).select(
                    lld(fx.Int32(L_BASE) + (c < fx.Int32(EP)).select(c, fx.Int32(0))),
                    fx.Int32(0),
                )
                n_r = n_r + (v & fx.Int32(MRG_LOW))
                n_d = n_d + v.shrui(fx.Int32(MRG_SH)) * fx.Int32(MRG_W)
            inc_r = _row_scan_i32(n_r)
            inc_d = _row_scan_i32(n_d)
            r_tot = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), inc_r))
                )
            )
            run_d = r_tot + inc_d - n_d
            for q in range_constexpr(CPL):
                c = ln * fx.Int32(CPL) + fx.Int32(q)
                ok = c < fx.Int32(EP)
                cc = ok.select(c, fx.Int32(0))
                d_c = ok.select(
                    lld(fx.Int32(L_BASE) + cc).shrui(fx.Int32(MRG_SH))
                    * fx.Int32(MRG_W),
                    fx.Int32(0),
                )
                db = (run_d + d_c <= fx.Int32(MRG_SEND)).select(run_d, fx.Int32(-1))
                if ok:
                    lst(fx.Int32(L_DEF) + cc, db)
                    if lbid == fx.Int32(0):
                        wst(
                            pf,
                            pf_base,
                            fx.Int32(PF_DEFB)
                            + (cc % fx.Int32(npes)) * fx.Int32(epr)
                            + cc // fx.Int32(npes),
                            db,
                        )
                run_d = run_d + d_c
    fx.barrier()
    #    this block's share of every (e, s) cell: base = section(e) + source prefix + one atomic
    #    ``in_order``, not merging: a row with a place takes it, the others go from the cell's end down
    placed = merge == fx.Int32(0) if MRG_J else fx.Int32(1) == fx.Int32(1)
    for c in range(tid, fx.Int32(EP), fx.Int32(tpb)):
        c = fx.Int32(c)
        v = lld(fx.Int32(L_H) + c)
        by_place = placed & (
            c >= fx.Int32(0)
        )  # the tracer needs a name of the loop's own
        if const_expr(IN_ORDER):
            v = by_place.select(lld(fx.Int32(L_OT) + c), v)
        taken = fx.Int32(0)
        if const_expr(not SOLO):
            if (v != fx.Int32(0)) if MRG_J else (v > fx.Int32(0)):
                taken = fx.Int32(
                    comm_ops.atomic_add_agent(
                        cursor_addr + fx.Int64(c) * fx.Int64(4), v
                    )
                )
        if const_expr(MRG_J):
            # returned rows from the cell's start, deferred rows behind all of the cell's returned rows
            start = lld(fx.Int32(L_EB) + c // fx.Int32(npes)) + lld(fx.Int32(L_SB) + c)
            t_d = taken.shrui(fx.Int32(MRG_SH))
            lst(
                fx.Int32(L_DB) + c,
                start + (lld(fx.Int32(L_BASE) + c) & fx.Int32(MRG_LOW)) + t_d,
            )
            db = lld(fx.Int32(L_DEF) + c)
            lst(
                fx.Int32(L_DS) + c,
                (db >= fx.Int32(0)).select(db + t_d * fx.Int32(MRG_W), fx.Int32(-1)),
            )
            up = start + (taken & fx.Int32(MRG_LOW))
            if const_expr(IN_ORDER):
                up = by_place.select(
                    start + lld(fx.Int32(L_BASE) + c) - fx.Int32(1) - taken, up
                )
            lst(fx.Int32(L_BASE) + c, up)
        elif const_expr(IN_ORDER):
            start = lld(fx.Int32(L_EB) + c // fx.Int32(npes)) + lld(fx.Int32(L_SB) + c)
            lst(
                fx.Int32(L_BASE) + c,
                start + lld(fx.Int32(L_BASE) + c) - fx.Int32(1) - taken,
            )
        else:
            lst(
                fx.Int32(L_BASE) + c,
                lld(fx.Int32(L_EB) + c // fx.Int32(npes))
                + lld(fx.Int32(L_SB) + c)
                + taken,
            )
    fx.barrier()

    rowmap_base = win + fx.Int64(OFF_ROWMAP)
    link_base = pf_base + fx.Int64(PF_LINK * 4)
    link = ptr_buf_tensor(link_base, fx.Int32) if MRG_J else None

    def place_routes():
        # 4. place every route
        for i in range(gtid, total, fx.Int32(nthreads)):
            w0, src = route_of(fx.Int32(i))
            e = stage[w0]
            place = e.shrui(fx.Int32(8))  # + 1; 0: none
            e = e & fx.Int32(255)
            cell = e * fx.Int32(npes) + src
            if const_expr(MRG_J):
                w3 = stage[w0 + fx.Int32(3)]
                if const_expr(MRG_SHARE):
                    w3 = (merge != fx.Int32(0)).select(w3, w3 & fx.Int32(0x0FFFFFFF))
                dfr = w3 < fx.Int32(0)
                by_place = placed & (w0 >= fx.Int32(0))
                own = by_place & (place > fx.Int32(0))
                slot = fx.Int32(
                    comm_ops.atomic_add_lds(
                        lw(fx.Int32(L_SLOT) + cell),
                        (
                            dfr.select(fx.Int32(1 << MRG_SH), fx.Int32(1))
                            if not IN_ORDER
                            else own.select(
                                fx.Int32(0),
                                dfr.select(fx.Int32(1 << MRG_SH), fx.Int32(1)),
                            )
                        ),
                    )
                )
                s_d = slot.shrui(fx.Int32(MRG_SH))
                r = dfr.select(
                    lld(fx.Int32(L_DB) + cell) + s_d,
                    lld(fx.Int32(L_BASE) + cell) + (slot & fx.Int32(MRG_LOW)),
                )
                if const_expr(IN_ORDER):
                    r = by_place.select(lld(fx.Int32(L_BASE) + cell) - slot, r)
                    r = own.select(
                        lld(fx.Int32(L_EB) + e)
                        + lld(fx.Int32(L_SB) + cell)
                        + place
                        - fx.Int32(1),
                        r,
                    )
                wst(rowmap, rowmap_base, r, stage[w0 + fx.Int32(1)])
                wst(wts, arg_wts, r, stage[w0 + fx.Int32(2)])
                wst(srcmap, arg_srcmap, r, w3)
                if dfr:
                    # link[(token) * J + j] = (S row or -1, sort tile)
                    ds = lld(fx.Int32(L_DS) + cell)
                    li = (
                        (w3 & fx.Int32(0x00FFFFFF)) * fx.Int32(MRG_J)
                        + (w3.shrui(fx.Int32(28)) & fx.Int32(7))
                    ) * fx.Int32(2)
                    wst(
                        link,
                        link_base,
                        li,
                        (ds >= fx.Int32(0)).select(
                            ds + s_d * fx.Int32(MRG_W), fx.Int32(-1)
                        ),
                    )
                    wst(link, link_base, li + fx.Int32(1), r // fx.Int32(sbm))
            else:
                if const_expr(IN_ORDER):
                    own = place > fx.Int32(0)
                    slot = fx.Int32(
                        comm_ops.atomic_add_lds(
                            lw(fx.Int32(L_SLOT) + cell),
                            own.select(fx.Int32(0), fx.Int32(1)),
                        )
                    )
                    r = own.select(
                        lld(fx.Int32(L_EB) + e)
                        + lld(fx.Int32(L_SB) + cell)
                        + place
                        - fx.Int32(1),
                        lld(fx.Int32(L_BASE) + cell) - slot,
                    )
                else:
                    slot = fx.Int32(
                        comm_ops.atomic_add_lds(
                            lw(fx.Int32(L_SLOT) + cell), fx.Int32(1)
                        )
                    )
                    r = lld(fx.Int32(L_BASE) + cell) + slot
                wst(rowmap, rowmap_base, r, stage[w0 + fx.Int32(1)])
                wst(wts, arg_wts, r, stage[w0 + fx.Int32(2)])
                wst(srcmap, arg_srcmap, r, stage[w0 + fx.Int32(3)])

    # 5. padding rows and the tile tables, one expert per block in turn
    eids = ptr_buf_tensor(arg_eids, fx.Int32)
    trb = ptr_buf_tensor(arg_trb, fx.Int32)
    tib = ptr_buf_tensor(arg_tib, fx.Int32)
    ete = ptr_buf_tensor(arg_ete, fx.Int32)

    def pad_tables():
        for e in range(lbid, fx.Int32(epr), fx.Int32(nb)):
            e = fx.Int32(e)
            eb = lld(fx.Int32(L_EB) + e)
            t_e = lld(fx.Int32(L_T) + e)
            padded = (t_e + fx.Int32(sbm - 1)) // fx.Int32(sbm) * fx.Int32(sbm)
            for r in range(eb + t_e + tid, eb + padded, fx.Int32(tpb)):
                r = fx.Int32(r)
                wst(srcmap, arg_srcmap, r, fx.Int32(pad_src))
                wst(wts, arg_wts, r, fx.Int32(0))
                wst(rowmap, rowmap_base, r, fx.Int32(0))
            t0 = eb // fx.Int32(sbm)
            t1 = (eb + padded) // fx.Int32(sbm)
            for tile in range(t0 + tid, t1, fx.Int32(tpb)):
                tile = fx.Int32(tile)
                wst(eids, arg_eids, tile, fx.Int32(rank * epr) + e)
                wst(trb, arg_trb, tile, tile * fx.Int32(sbm))
                wst(tib, arg_tib, tile, tile * fx.Int32(sbm))
            if tid == fx.Int32(0):
                wst(ete, arg_ete, e, t1)
        if (lbid == fx.Int32(0)) & (tid == fx.Int32(0)):
            wst(ptr_buf_tensor(arg_nv, fx.Int32), arg_nv, fx.Int32(0), lld(L_TOT))
            wst(ptr_buf_tensor(arg_met, fx.Int32), arg_met, fx.Int32(0), lld(L_MET))

    if const_expr(SOLO):
        # the tile tables (all the scheduler reads), retired, then the scheduler's go; then the routes
        # (the workers' rows), retired, then the workers' go. No release: every store was written through.
        pad_tables()
        rocdl.s_waitcnt(0)
        fx.barrier()
        if tid == fx.Int32(0):
            comm_ops.atomic_add_agent(fx.Int64(arg_ldone), fx.Int32(1))
        place_routes()
        rocdl.s_waitcnt(0)
        fx.barrier()
        if tid == fx.Int32(0):
            comm_ops.atomic_add_agent(fx.Int64(arg_ldone), fx.Int32(SOLO - 1))
    else:
        place_routes()
        pad_tables()
        if const_expr(fx_bits & 2):
            # plain stores above: the routes it placed, the pads / tiles of its experts, block 0's words
            wrote = (
                (lbid == fx.Int32(0))
                | (lbid < fx.Int32(epr))
                | (lbid * fx.Int32(tpb) < total)
            )
            tree_barrier(
                fx.Int64(arg_bar) + fx.Int64(bar2_off),
                fx.Int32(nb),
                tid,
                lbid,
                release=final_release,
                release_pred=wrote,
            )
        else:
            tree_barrier(
                fx.Int64(arg_bar) + fx.Int64(bar2_off),
                fx.Int32(nb),
                tid,
                lbid,
                release=final_release,
            )
        if const_expr(signal_done):
            # every block's tables are released (the rendezvous above): tell the scheduler
            if const_expr(fx_bits & 8):
                # fx_bits bit 8: past the rendezvous every block has arrived, so ONE block says so for all
                # (not 255 atomics on one line)
                if (lbid == fx.Int32(0)) & (tid == fx.Int32(0)):
                    comm_ops.atomic_add_agent(fx.Int64(arg_ldone), fx.Int32(nb))
            else:
                if tid == fx.Int32(0):
                    comm_ops.atomic_add_agent(fx.Int64(arg_ldone), fx.Int32(1))
        if lbid == fx.Int32(0):
            for e in range(tid, fx.Int32(EP), fx.Int32(tpb)):
                if const_expr(
                    not (fx_bits & 64)
                ):  # bit 64: the scheduler zeroes ``hist`` after its early read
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


def sched_lds_words(max_tiles, xcd=False, need_words=0, spread=0):
    """LDS words ``scheduler_phase`` needs: one per m-tile (expert | published << 30), the
    published count, a counter, and one flag word per lane (``xcd``: + one count per XCD list);
    ``need_words`` (``fast``): + the 8 XCD words and ``npes * epr`` need words behind them; ``spread``: + the m-tile
    at each place.
    """
    if need_words:
        return (
            max_tiles
            + 2
            + SCHED_WAVE_LANES
            + 8
            + need_words
            + (max_tiles + 1 if spread else 0)
        )
    return max_tiles + 2 + SCHED_WAVE_LANES + (8 if xcd else 0)


#: ``xcd_order``: after the ready queue, ``sched`` holds 8 per-XCD work lists. At word
#: ``sched_xcd_base(arena)``: 8 heads (worker claim counters), 8 tails (published entries), one
#: 128 B line each (``arm`` zeroes these ``SCH_XZERO`` words), then list y at ``SCH_XLISTS + y *
#: cap`` (``cap = sched_xcd_cap(arena)`` words). An entry is a flat work item ``m_tile * N + n``.
SCH_XHEAD, SCH_XTAIL, SCH_XLISTS, SCH_XZERO = 0, 256, 512, 512
#: ``kinds``: an entry also holds the m-tile's expert (7 bits from LIST_EXP) and kind (2 bits from LIST_KIND, GEMM1's
#: ``HA_SH``), so a worker reads no table; KIND_SHIFT: the kind's place in the scheduler's own table word
LIST_EXP, LIST_KIND, KIND_SHIFT = 18, 25, 22


#: ``spread``: a hot expert has at least these many m-tiles, and three times an average expert's
HOT_TILES = 8


def hot_expert(tiles, total, experts):
    """Whether an expert with ``tiles`` of its rank's ``total`` m-tiles is hot (``scheduler_phase``'s ``spread``)."""
    return (tiles >= fx.Int32(HOT_TILES)) & (
        tiles * fx.Int32(experts) >= total * fx.Int32(3)
    )


def sched_tiles_max(arena):
    """Ready-queue words of ``Stage1SdmaPrepare.sched``: an upper bound on the m-tiles."""
    return (arena.max_routes + 15) // 16 + arena.experts_per_rank


def sched_xcd_base(arena):
    return (SCH_RQ + sched_tiles_max(arena) + 31) // 32 * 32


def sched_xcd_cap(arena):
    """words of one XCD list: an m-tile's n-tiles over the lists, or all in one (``by_tile``)"""
    return 4 * sched_tiles_max(arena)


def sched_at_base(arena):
    """``spread``: behind the XCD lists, the m-tile at each place (``scheduler_phase``): GEMM2's order"""
    return sched_xcd_base(arena) + SCH_XLISTS + 8 * sched_xcd_cap(arena)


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
    early=None,
    lay1=False,
    fold=0,
    mrg=False,
    kinds=(),
    by_tile=False,
    spread=0,
    tokens=0,
):
    """The tile scheduler: ONE wave (``lane`` 0..63) of the comm workgroup. The GEMM workers do
    not look at the ready words at all: they take tickets and read the READY QUEUE this wave
    writes: ``rq[pos] = m-tile`` in the order the tiles became ready, then ``rq_tail`` = pos
    count (both write-through system stores, a ``s_waitcnt vmcnt(0)`` in between).

    1. the layout runs in the workers' front: spin until all ``nb`` layout blocks bumped
       ``ldone`` (they do so after the rendezvous that RELEASES the tables), then one system
       acquire; so ``num_valid`` and ``eids`` are visible. Read them once into LDS: tile t =
       its expert (word ``t`` of ``L``; lane owns t = lane mod 64).
    2. rounds: read every source's ready word (``landed``) ONCE (non-blocking, monotonic); then for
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
    ``fold`` (rows, with ``early``): an expert's last m-tile of at most ``fold`` rows after another m-tile of its own
    runs inside that one's tiles (GEMM1's ``fold_rows``): it is queued as ready, its work items go to no list.
    ``fast`` (when its table fits the LDS, ``sched_lds_words(need_words=...)``): the same tiles in the same order,
    sooner: ``need`` is read once into LDS (after ``ldone`` it does not change), a slice's prefix count is a wave
    scan, and the tail is published after every slice that added tiles, not once per round (the first tiles do
    not wait for a pass over every slice). A slice's list entries go m-tile by m-tile, so row tiles complete one
    after the other.
    ``kinds`` (with ``early``): GEMM1's (short rows, mid rows); an entry also holds the m-tile's expert and kind.
    ``by_tile`` (with ``early``): the work items of an expert's only m-tile all go to list m-tile mod 8, so one XCD
    reads its rows (no weight slice of it is read twice).
    ``spread`` (a return chunk's m-tiles; with ``early`` and ``fast``, at most 64 experts): a hot expert's m-tiles
    (``hot_expert``) take the places of their expert one of each source in turn (its rows are ordered by source), and GEMM2
    takes its row tiles by place (the table at ``sched_at_base``): the rows for every token owner come at the same pace, not
    one owner's after the other's. An m-tile with rows of one source waits only for the chunks that hold them
    (``layout_phase``'s ``in_order``).
    """
    npes, epr = arena.npes, arena.experts_per_rank
    OFF_NEED = arena.off_need
    PUB, FOLDED, ONLY = 1 << 30, 1 << 20, 1 << 21
    if fold and (early is None or not xcd_n):
        raise ValueError("fold: with early and the XCD lists (xcd_n)")
    if (len(kinds) > 0 or by_tile) and (early is None or not xcd_n):
        raise ValueError("kinds, by_tile: with early and the XCD lists (xcd_n)")
    W_CNT = max_tiles + 1
    W_F = max_tiles + 2
    W_X = max_tiles + 2 + SCHED_WAVE_LANES
    W_NEED = W_X + 8  # ``fast``: need[s * epr + e]
    # bit 64, ``fast``, epr <= 64: the counts are read with the need table
    NEED_EARLY = early is not None and fast and not full_wait and epr <= 64
    HW = npes * epr
    NK = (HW + 63) // 64
    if spread and not NEED_EARLY:
        raise ValueError("spread: with early and fast, at most 64 experts")
    W_AT = W_NEED + HW  # ``spread``: the m-tile at each place of the table

    def lw(i):
        return L + fx.Int64(i) * fx.Int64(4)

    def lld(i):
        return fx.Int32(comm_ops.load_i32_lds(lw(i)))

    def lst(i, v):
        comm_ops.store_i32_lds(lw(i), v)

    def folded(rows, tiles):
        """``FOLDED`` if the last of an expert's ``tiles`` m-tiles (``rows`` rows in all) is a folded tail."""
        if const_expr(not fold):
            return fx.Int32(0)
        tail = rows - (tiles - fx.Int32(1)) * fx.Int32(sbm)
        return ((tiles > fx.Int32(1)) & (tail <= fx.Int32(fold))).select(
            fx.Int32(FOLDED), fx.Int32(0)
        )

    def tile_word(e, t, end, flag, rows, tiles):
        """m-tile ``t``'s table word: its expert, + ``flag`` on the expert's last m-tile (``end`` - 1), + (``kinds``)
        its kind: 1 short, 2 mid (an expert's last), 3 the m-tile before a folded tail, 0 full; + (``by_tile``)
        ``ONLY`` on an expert's only m-tile with work items."""
        w = e
        if const_expr(fold):
            w = w + (t == end - fx.Int32(1)).select(flag, fx.Int32(0))
        if const_expr(kinds):
            tail = rows - (tiles - fx.Int32(1)) * fx.Int32(sbm)
            k_last = (tail <= fx.Int32(kinds[0])).select(
                fx.Int32(1),
                (tail <= fx.Int32(kinds[1])).select(fx.Int32(2), fx.Int32(0)),
            )
            k_prev = ((t == end - fx.Int32(2)) & (flag != fx.Int32(0))).select(
                fx.Int32(3), fx.Int32(0)
            )
            w = w + (t == end - fx.Int32(1)).select(k_last, k_prev) * fx.Int32(
                1 << KIND_SHIFT
            )
        if const_expr(by_tile):
            # one m-tile with work items: a folded tail has none
            alone = (tiles == fx.Int32(1)) | (
                (tiles == fx.Int32(2)) & (flag != fx.Int32(0))
            )
            w = w + alone.select(fx.Int32(ONLY), fx.Int32(0))
        return w

    def entry(t, w, n):
        """The list entry of n-tile ``n`` of m-tile ``t`` (table word ``w``)."""
        it = t * fx.Int32(xcd_n) + fx.Int32(n)
        if const_expr(kinds):
            it = (
                it
                | ((w & fx.Int32(127)) << fx.Int32(LIST_EXP))
                | (((w >> fx.Int32(KIND_SHIFT)) & fx.Int32(3)) << fx.Int32(LIST_KIND))
            )
        return it

    def list_of(t, w, e, n):
        """The XCD list of n-tile ``n`` of m-tile ``t`` (table word ``w``, expert ``e``)."""
        y = (e * fx.Int32(xcd_n) + fx.Int32(n)) % fx.Int32(8)
        if const_expr(by_tile):
            y = ((w & fx.Int32(ONLY)) != fx.Int32(0)).select(t % fx.Int32(8), y)
        return y

    def listed(w):
        """Whether the m-tile of table word ``w`` puts work items into the XCD lists."""
        return (w & fx.Int32(FOLDED)) == fx.Int32(0) if fold else True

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

    MRG = int(bool(mrg))

    def of_lane(v, h):
        """Lane ``h``'s ``v`` (``h`` wave-uniform)."""
        return fx.Int32(
            rocdl.readfirstlane(
                T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, h * fx.Int32(4), v))
            )
        )

    def spread_tiles(left, cells, incl_e, tiles_e, t_e, f_e):
        """``spread``: the table's places of the hot experts' m-tiles (lanes ``left``; lane e: expert e's values). An
        expert's rows are ordered by source, so source s's segment starts at the m-tile of its first row (rounded down to
        a return chunk); the places take m-tile i of every segment in turn. ``W_AT``: m-tile | the only source it waits
        for + 1 (0: all) << 14 | that source's chunks << 18."""
        in_order = fx.Int32(1) == fx.Int32(1)
        if const_expr(MRG):
            # a merging rank orders a cell's rows by kind, not by landing
            if const_expr(mrg[5]):
                rows_s = [
                    of_lane(_wave_inclusive_scan_i32(cells[s_], lane), fx.Int32(63))
                    for s_ in range_constexpr(npes)
                ]
                in_order = merges(rows_s, rank, tokens, mrg) == fx.Int32(0)
            else:
                in_order = fx.Int32(1) == fx.Int32(0)
        while left != fx.Int64(0):
            h = fx.Int32(fx.math.ctpop((left & (fx.Int64(0) - left)) - fx.Int64(1)))
            left = left & (left - fx.Int64(1))
            end, n_h = of_lane(incl_e, h), of_lane(tiles_e, h)
            rows_h, flag_h = of_lane(t_e, h), of_lane(f_e, h)
            first = end - n_h
            c_h = [of_lane(cells[s_], h) for s_ in range_constexpr(npes)]
            lo_h, n_run, need_h, b_h, at_h = [], [], [], [], []
            run = fx.Int32(0)
            for s_ in range_constexpr(npes):
                # the run's rows before the expert's group, the rows in it
                w1 = lld(fx.Int32(W_NEED + s_ * epr) + h)
                w0 = lld(
                    fx.Int32(W_NEED + s_ * epr)
                    + (h > fx.Int32(0)).select(h - fx.Int32(1), h)
                )
                lo = (h > fx.Int32(0)).select(
                    w0.shrui(fx.Int32(NEED_ROWS)), fx.Int32(0)
                )
                lo_h.append(lo)
                n_run.append(w1.shrui(fx.Int32(NEED_ROWS)) - lo)
                need_h.append(w1 & fx.Int32(NEED_CHUNKS))
                b_h.append(run)
                b_s = (first + run // fx.Int32(sbm)) & fx.Int32(-int(spread))
                at_h.append((b_s > first).select(b_s, first))
                run = run + c_h[s_]
            at_h.append(end)
            for j in range(first + lane, end, fx.Int32(SCHED_WAVE_LANES)):
                t = fx.Int32(j)
                i_, seg = fx.Int32(0), fx.Int32(0)  # m-tile ``i_`` of segment ``seg``
                for s_ in range_constexpr(npes):
                    in_s = t >= at_h[s_]
                    i_ = in_s.select(t - at_h[s_], i_)
                    seg = in_s.select(fx.Int32(s_), seg)
                p_ = first
                for s_ in range_constexpr(npes):
                    n_s = at_h[s_ + 1] - at_h[s_]
                    more = (n_s > i_) & (fx.Int32(s_) < seg)
                    p_ = p_ + (n_s < i_).select(n_s, i_)
                    p_ = p_ + more.select(fx.Int32(1), fx.Int32(0))
                # the m-tile before a folded tail runs the tail's rows too: it waits for all
                lone = in_order & ((flag_h == fx.Int32(0)) | (t < end - fx.Int32(2)))
                a = (t - first) * fx.Int32(sbm)
                b = a + fx.Int32(sbm)
                at_w = t
                for s_ in range_constexpr(npes):
                    one = lone & (a >= b_h[s_]) & (b <= b_h[s_] + c_h[s_])
                    b_in = b - b_h[s_]
                    ch = (b_in <= n_run[s_]).select(
                        chunks_for_rows(lo_h[s_] + b_in, arena), need_h[s_]
                    )
                    at_w = one.select(
                        t | fx.Int32((s_ + 1) << 14) | (ch << fx.Int32(18)), at_w
                    )
                lst(p_, tile_word(h, t, end, flag_h, rows_h, n_h))
                lst(fx.Int32(W_AT) + p_, at_w)

    def cell_rows(v):
        """A layout cell's rows from its count (``mrg``: returned | deferred << MRG_SH)."""
        return (v & fx.Int32(MRG_LOW)) + v.shrui(fx.Int32(MRG_SH)) if MRG else v

    sched = fx.Int64(arg_sched)
    exp_v = None
    hot_any = fx.Int32(0)  # ``spread``: whether this rank has a hot expert
    if const_expr(early is not None):
        # fx_bits bit 64: start at the layout's FIRST rendezvous (every block has added its (expert, source) counts
        # to ``hist``; every source's flag was seen), not after the layout: the tile -> expert table from the
        # counts (the layout's own section rule), so the queue fills while the layout places the routes. The
        # workers claim only after the layout's last rendezvous, so nothing they read changes. ``early`` =
        # (top counter address, target, hist address).
        e_top, e_target, e_hist = early
        comm_ops.spin_until_ge_i64_agent(fx.Int64(e_top), fx.Int64(e_target))
        stamp(trace_buf, SCH_TR_LDONE)
        if const_expr(epr > 64):
            # lane l: experts l and 64 + l, the scan carried from the first to the second
            total_q = fx.Int32(0)
            for c_ in range_constexpr(2):
                ec = lane + fx.Int32(64 * c_)
                t_c = fx.Int32(0)
                if ec < fx.Int32(epr):
                    for s_ in range_constexpr(npes):
                        t_c = t_c + cell_rows(
                            fx.Int32(
                                comm_ops.atomic_add_agent(
                                    fx.Int64(e_hist)
                                    + fx.Int64(ec * fx.Int32(npes) + fx.Int32(s_))
                                    * fx.Int64(4),
                                    fx.Int32(0),
                                )
                            )
                        )
                tiles_c = (t_c + fx.Int32(sbm - 1)) // fx.Int32(sbm)
                incl_c = _wave_inclusive_scan_i32(tiles_c, lane) + total_q
                total_q = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), incl_c)),
                    )
                )
                f_c = folded(t_c, tiles_c)
                for t in range(incl_c - tiles_c, incl_c, fx.Int32(1)):
                    lst(
                        fx.Int32(t),
                        tile_word(ec, fx.Int32(t), incl_c, f_c, t_c, tiles_c),
                    )
        else:
            t_e = fx.Int32(0)
            if const_expr(NEED_EARLY):
                # counts and need in one round of consecutive loads; the counts pass through the need words of LDS
                hv, nv = [], []
                for k in range_constexpr(NK):
                    i_ = lane + fx.Int32(64 * k)
                    i_ = (i_ < fx.Int32(HW)).select(i_, fx.Int32(0))
                    hv.append(
                        fx.Int32(
                            comm_ops.load_i32_global_system(
                                fx.Int64(e_hist) + fx.Int64(i_) * fx.Int64(4)
                            )
                        )
                    )
                    nv.append(
                        fx.Int32(
                            comm_ops.load_i32_global_system(
                                win + fx.Int64(OFF_NEED) + fx.Int64(i_) * fx.Int64(4)
                            )
                        )
                    )
                for k in range_constexpr(NK):
                    if lane + fx.Int32(64 * k) < fx.Int32(HW):
                        lst(fx.Int32(W_NEED + 64 * k) + lane, hv[k])
                comm_ops.wait_lds_wave()
                cells = []  # ``spread``: the expert's rows of each source
                if const_expr(spread):
                    e_ok = lane < fx.Int32(epr)
                    for s_ in range_constexpr(npes):
                        c_s = lld(
                            fx.Int32(W_NEED)
                            + e_ok.select(lane, fx.Int32(0)) * fx.Int32(npes)
                            + fx.Int32(s_)
                        )
                        cells.append(e_ok.select(cell_rows(c_s), fx.Int32(0)))
                        t_e = t_e + cells[s_]
                else:
                    if lane < fx.Int32(epr):
                        for s_ in range_constexpr(npes):
                            t_e = t_e + cell_rows(
                                lld(
                                    fx.Int32(W_NEED)
                                    + lane * fx.Int32(npes)
                                    + fx.Int32(s_)
                                )
                            )
                comm_ops.wait_lds_wave()
                for k in range_constexpr(NK):
                    # a peer's build can send the rows though this one has no ``spread``
                    if lane + fx.Int32(64 * k) < fx.Int32(HW):
                        lst(
                            fx.Int32(W_NEED + 64 * k) + lane,
                            nv[k] if spread else nv[k] & fx.Int32(NEED_CHUNKS),
                        )
            else:
                if lane < fx.Int32(epr):
                    for s_ in range_constexpr(npes):
                        t_e = t_e + cell_rows(
                            fx.Int32(
                                comm_ops.atomic_add_agent(
                                    fx.Int64(e_hist)
                                    + fx.Int64(lane * fx.Int32(npes) + fx.Int32(s_))
                                    * fx.Int64(4),
                                    fx.Int32(0),
                                )
                            )
                        )
            tiles_e = (t_e + fx.Int32(sbm - 1)) // fx.Int32(sbm)
            incl_e = _wave_inclusive_scan_i32(tiles_e, lane)
            total_q = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), incl_e))
                )
            )
            f_e = folded(t_e, tiles_e)
            if const_expr(spread):
                hot = hot_expert(tiles_e, total_q, epr)
                for t in range(
                    incl_e - hot.select(fx.Int32(0), tiles_e), incl_e, fx.Int32(1)
                ):
                    t = fx.Int32(t)
                    lst(t, tile_word(lane, t, incl_e, f_e, t_e, tiles_e))
                    lst(fx.Int32(W_AT) + t, t)
                left = fx.Int64(rocdl.ballot(T.i64, hot))
                hot_any = (left != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                comm_ops.wait_lds_wave()
                if left != fx.Int64(0):
                    spread_tiles(left, cells, incl_e, tiles_e, t_e, f_e)
                    comm_ops.wait_lds_wave()
                    # in memory before the first tile is published
                    for t in range(lane, total_q, fx.Int32(SCHED_WAVE_LANES)):
                        comm_ops.store_i32_global_system_monotonic(
                            sched
                            + fx.Int64(sched_at_base(arena) * 4)
                            + fx.Int64(fx.Int32(t)) * fx.Int64(4),
                            lld(fx.Int32(W_AT) + fx.Int32(t)) & fx.Int32((1 << 14) - 1),
                        )
                    rocdl.s_waitcnt(vmcnt=0)
                # the need words' chunks alone from here on
                comm_ops.wait_lds_wave()
                for k in range_constexpr(NK):
                    if lane + fx.Int32(64 * k) < fx.Int32(HW):
                        lst(
                            fx.Int32(W_NEED + 64 * k) + lane,
                            nv[k] & fx.Int32(NEED_CHUNKS),
                        )
            else:
                for t in range(incl_e - tiles_e, incl_e, fx.Int32(1)):
                    lst(
                        fx.Int32(t),
                        tile_word(lane, fx.Int32(t), incl_e, f_e, t_e, tiles_e),
                    )
        if const_expr(full_wait):
            # this call's chunk totals: the sources published them with their flags (the layout adds them to
            # ``expected`` with a plain store, not visible here yet)
            exp_v = [None] * npes
            for s_ in range_constexpr(npes):
                if const_expr(s_ != rank):
                    exp_v[s_] = sig_base[fx.Int32(s_)] + fx.Int32(
                        comm_ops.load_i32_global_system(
                            win + fx.Int64(arena.off_nchunks) + fx.Int64(s_ * 4)
                        )
                    )
    else:
        # ``lay1``: the one-block layout's first ``ldone`` step (its tile tables are in memory)
        comm_ops.spin_until_ge_i32_agent(
            sched + fx.Int64(SCH_LDONE * 4), fx.Int32(1 if lay1 else nb)
        )
        stamp(trace_buf, SCH_TR_LDONE)
        comm_ops.fence_system_acquire()
        total_q = nv_rsrc[fx.Int32(0)] // fx.Int32(sbm)
        for t in range(lane, total_q, fx.Int32(SCHED_WAVE_LANES)):
            t = fx.Int32(t)
            lst(t, expert_of(t))
        if const_expr(lay1 and full_wait):
            # the layout's ``expected`` update is a plain store: take the chunk totals as bit 64 does
            exp_v = [None] * npes
            for s_ in range_constexpr(npes):
                if const_expr(s_ != rank):
                    exp_v[s_] = sig_base[fx.Int32(s_)] + fx.Int32(
                        comm_ops.load_i32_global_system(
                            win + fx.Int64(arena.off_nchunks) + fx.Int64(s_ * 4)
                        )
                    )
    if const_expr(xcd_n):
        if lane < fx.Int32(8):
            lst(fx.Int32(W_X) + lane, fx.Int32(0))
    if const_expr(fast and not full_wait and not NEED_EARLY):
        for i_ in range(lane, fx.Int32(npes * epr), fx.Int32(SCHED_WAVE_LANES)):
            i_ = fx.Int32(i_)
            lst(
                fx.Int32(W_NEED) + i_,
                fx.Int32(
                    comm_ops.load_i32_global_system(
                        win + fx.Int64(OFF_NEED) + fx.Int64(i_) * fx.Int64(4)
                    )
                )
                & fx.Int32(NEED_CHUNKS),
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
                    fx.Int32(
                        comm_ops.load_i32_global_system(landed_addr(win, s_, arena))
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
            at_t, of_1 = t, fx.Int32(0)
            if const_expr(spread):
                if hot_any != fx.Int32(0):
                    # a hot expert's m-tile of one source waits for that one alone
                    at_w = lld(fx.Int32(W_AT) + pending.select(t, fx.Int32(0)))
                    at_t = at_w & fx.Int32((1 << 14) - 1)
                    of_1 = (at_w >> fx.Int32(14)) & fx.Int32(15)
                    for s_ in range_constexpr(npes):
                        if const_expr(s_ != rank):
                            level = fx.Int32(lvl[s_]) - sig_base[fx.Int32(s_)]
                            short = level < (at_w >> fx.Int32(18))
                            ok = (short & (of_1 == fx.Int32(s_ + 1))).select(
                                fx.Int32(0), ok
                            )
            waits_all = pending & (of_1 == fx.Int32(0))
            for s_ in range_constexpr(npes):
                if const_expr(s_ != rank):
                    if waits_all:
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
                            ) & fx.Int32(NEED_CHUNKS)
                        good = (
                            (
                                (
                                    fx.Int32(lvl[s_])
                                    - (
                                        expected[fx.Int32(s_)]
                                        if exp_v is None
                                        else exp_v[s_]
                                    )
                                )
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
                if cnt > fx.Int32(0):
                    if const_expr(xcd_n):
                        # this lane's first place in each list: the list's count + the lanes before it
                        add = nf
                        if const_expr(fold):
                            add = listed(w).select(nf, fx.Int32(0))
                        at = []
                        for y_ in range_constexpr(8):
                            # its n-tiles r, r + 8, ... go to list y
                            r_y = (fx.Int32(y_) - e * fx.Int32(xcd_n)) & fx.Int32(7)
                            c_y = add * ((fx.Int32(xcd_n + 7) - r_y) // fx.Int32(8))
                            if const_expr(by_tile):
                                all_n = (t % fx.Int32(8) == fx.Int32(y_)).select(
                                    add * fx.Int32(xcd_n), fx.Int32(0)
                                )
                                c_y = ((w & fx.Int32(ONLY)) != fx.Int32(0)).select(
                                    all_n, c_y
                                )
                            in_y = _row_scan_i32(c_y)
                            b_y = lld(fx.Int32(W_X + y_))
                            at.append(b_y + in_y - c_y)
                            all_y = fx.Int32(
                                rocdl.readfirstlane(
                                    T.i32,
                                    fx.Int32(
                                        rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), in_y)
                                    ),
                                )
                            )
                            if lane == fx.Int32(0):
                                lst(fx.Int32(W_X + y_), b_y + all_y)
                    if nf > fx.Int32(0):
                        comm_ops.store_i32_global_system_monotonic(
                            sched
                            + fx.Int64(SCH_RQ * 4)
                            + fx.Int64(pos + incl - nf) * fx.Int64(4),
                            at_t,
                        )
                        lst(t, w + fx.Int32(PUB))
                        if const_expr(xcd_n) and listed(w):
                            for n_ in range_constexpr(xcd_n):
                                xy = list_of(at_t, w, e, n_)
                                xp = fx.Int32(n_ // 8)
                                if const_expr(by_tile):
                                    xp = ((w & fx.Int32(ONLY)) != fx.Int32(0)).select(
                                        fx.Int32(n_), xp
                                    )
                                for y_ in range_constexpr(8):
                                    xp = xp + (xy == fx.Int32(y_)).select(
                                        at[y_], fx.Int32(0)
                                    )
                                comm_ops.store_i32_global_system_monotonic(
                                    sched
                                    + fx.Int64(xcd_base + SCH_XLISTS) * fx.Int64(4)
                                    + fx.Int64(xy * fx.Int32(xcd_cap) + xp)
                                    * fx.Int64(4),
                                    entry(at_t, w, n_),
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
                        if const_expr(xcd_n) and listed(w):
                            for n_ in range_constexpr(xcd_n):
                                xy = list_of(t, w, e, n_)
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
                                    entry(t, w, n_),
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
    if const_expr(early is not None):
        # every layout block has read ``hist`` (it passed the last rendezvous): zero it for the next call
        # (with bit 64 here, not in the layout's block 0, which could zero it before the read above)
        comm_ops.spin_until_ge_i32_agent(sched + fx.Int64(SCH_LDONE * 4), fx.Int32(nb))
        # WG 0's one acquire after the layout's release: GEMM2's comm role reads the tables with plain loads
        comm_ops.fence_agent_acquire()
        _, _, e_hist = early
        for i_ in range(lane, fx.Int32(npes * epr), fx.Int32(SCHED_WAVE_LANES)):
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(e_hist) + fx.Int64(i_) * fx.Int64(4), fx.Int32(0)
            )
        rocdl.s_waitcnt(vmcnt=0)
    if const_expr(lay1):
        # this workgroup's GEMM2 comm role reads ``srcmap`` (the inv push): not before the one-block layout has
        # placed the routes (its last ``ldone`` step)
        comm_ops.spin_until_ge_i32_agent(sched + fx.Int64(SCH_LDONE * 4), fx.Int32(nb))
        comm_ops.fence_system_acquire()


class Stage1SdmaPrepare:
    """The stage1 state of one rank for the one-launch layer: the cco window ``[ S | R | ... ]``
    (``Arena``), its device communicator, and the counters, barriers and scheduler words the
    fused prepare, the receiver's layout and the ready-first GEMM1 use.

    Collective constructor (it creates the cco window). ``max_tok`` is the most tokens a rank
    sends per call; ``chunk_rows`` the rows of one put. Every counter starts at zero; each
    call leaves the per-call ones at zero and advances the never-reset ones (barriers, the
    running chunk totals) on the device.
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
            head_rows=head_rows,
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
        reqs.sdma_queue_count = 2  # the return's (op._RET_DUAL_FROM); this communicator's first request fixes it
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
        # plan-free inputs live behind them (``pf``, ``pf_words``): the [source][expert] counts,
        # land_off[p], the deferred S bases and the link table of merged return rows.
        EP = self.epr * self.npes
        pfw, self.pf_defb, self.pf_link = pf_words(
            self.epr, self.npes, max_tok, MRG_J_MAX
        )
        self.lhist = torch.zeros(2 * EP + pfw, **i32)
        self.lcursor = torch.zeros(EP, **i32)
        self.pf = self.lhist[2 * EP :]
        # The ready-first tile scheduler's words (``SCH_*``), with the 8 per-XCD lists behind
        # the ready queue (``sched_xcd_base``).
        self.sched_on = self.xcd_on = True
        assert sched_tiles_max(a) == (a.max_routes + 15) // 16 + self.epr
        n_sched = sched_at_base(a) + sched_tiles_max(a)
        self.sched = torch.zeros(n_sched, **i32)
        # The fused GEMM1 runs the layout in its ``num_cu - 1`` compute workgroups; its grid
        # barrier's counters (never reset: a counter's launch number is ``old // size``).
        self.fused_nb = num_cu - 1
        n_fgroups = (self.fused_nb + BAR_GROUP - 1) // BAR_GROUP
        self.fbar = torch.zeros(2 * (n_fgroups + 1) * BAR_STRIDE, **i32)
        # The workers' one-way arrivals at the end of their quant (never reset: comm reads the
        # value before the first grid barrier and waits for ``+ quant_blocks``).
        self.qdone = torch.zeros(BAR_STRIDE, **i32)
        # Running totals the GEMM1 gate waits for: chunks per source, then route flags; and the
        # chunk totals as they were before this call. The fused GEMM1 arms them on the device.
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

    def spread_at(self, early):
        """GEMM2's ``spread``: the addresses of the places' table and, with ``early`` workgroups, of the queue's tail."""
        at = self.sched.data_ptr()
        return at + 4 * sched_at_base(self.arena), at + 4 * SCH_TAIL if early else 0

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
            trace=0 if self.trace_buf is None else self.trace_buf.data_ptr(),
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
