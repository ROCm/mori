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
# reproduced here as the upstream attribution; the MIT grant above is mori's,
# and does not restate or replace it.
#
#     SPDX-License-Identifier: MIT
#     Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gfx1250 mxfp8 GEMM of the decode GEMM + all-reduce: every tile is exchanged
with the peers in the GEMM's own epilogue.

Vendored from aiter ``aiter/ops/flydsl/kernels/gemm_a8w8_gfx1250.py`` (the
synchronous WMMA kernel aiter runs for small M), its mxfp8 path with 1x32 scales
only: a row-major A and A scale, a 16x16-preshuffled B, a 32x4-shuffled B scale.
mori does not depend on aiter, so the file is copied rather than imported. The
mainloop is upstream's. What differs, and nothing else:

* **The epilogue.** Upstream stages the C tile in LDS and writes it to ``arg_c``
  with a TDM store. Here the tile is staged the same way; then every thread takes
  4-value pieces of the tile's valid rows and stores each, as one 16-byte line
  ``(v0v1, flag, v2v3, flag)``, into this rank's slot of every peer's inbox (a
  system-scope store, so it is not held in this GPU's caches). It then polls its
  own inbox for the same pieces from every peer (volatile 16-byte loads, until both
  flags carry this call's), sums the four partials in fp32 and stores the bf16 sum
  into this rank's ``out``. The flag in each 8-byte half of a line is the data's
  own completion signal: there is no barrier and no second kernel.
* **The flags.** Workgroup ``g`` of a call owns a fixed inbox region per sender and
  bank, and a counter in the window that only it touches: the call's flag is the
  counter plus one (never 0, which is a cleared line), the bank the flag's parity.
  All ranks make the same calls, so workgroup ``g`` counts the same on every rank;
  a line left from an earlier call in the same bank carries a flag at least two
  smaller. A rank can reuse a bank only after every peer's workgroup ``g`` has sent
  it the call in between, which that workgroup does after it read the bank.
* **The barriers** are the LDS-only ones from ``_gfx1250_common`` (``gpu.barrier()``
  waits for outstanding stores on gfx1250), and there is none between the
  exchange's stores and its polls.
* **The signature.** ``arg_c`` and ``i32_ldc`` are gone; the kernel takes the cco
  window handle, the inbox, counter and output offsets, the region size, the
  inbox's workgroup capacity and this rank, all at run time, so one build serves
  every rank and every M.
* **Not carried over:** split-K, clusters, the batched and per-token-scale paths,
  scale preloading, the A preshuffle and the 32x32 B scale.

Every workgroup waits for its peers' copies of its own tile, so the grid must be
resident all at once (the op checks it against the device).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Constexpr, Int64, T
from flydsl.expr.typing import Vector as Vec

import mori.cco.device.flydsl as cco
from mori.ops.gemm_ar import _compat
from mori.ops.gemm_ar._compat import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
    i32_type,
    local_load_u32,
    local_store_u32,
    signal_ptr,
    signal_store_u32,
    wave_uniform_i64,
)

from ._gfx1250_common import (
    KERNARG_PRELOAD,
    KERNARG_PRELOAD_COUNT,
    LDS_CAPACITY_BYTES,
    format_kernel_name,
    make_lds_copy_ops,
    pipeline_fence,
    workgroup_barrier,
)

#: Largest TDM pad interval the gfx1250 descriptor encodes for 1-byte elements.
_TDM_MAX_PAD_INTERVAL_BYTES = 1024
#: bf16 values in one exchange line (8 payload bytes of a 16-byte line).
LINE_VALUES = 4
#: Bytes of one exchange line.
LINE_BYTES = 16
#: Cache policy of the exchange's remote stores: system scope (gfx12 CPol: the
#: scope field above the three temporal-hint bits).
_SCOPE_SYS = 3 << 3
#: Exchange formats. LL: 16-byte lines of 4 values and the flag twice, polled.
#: FLAG: the tile's rows as plain 16-byte packs, then, once they are stored, one
#: flag per sender in a separate array.
TRANSPORT_LL = 0
TRANSPORT_FLAG = 1
#: TWO_STAGE: LL lines in two rounds. Each tile's columns split into one part per
#: rank; part p goes to rank p, which sums the parts it receives and sends the sum
#: to every rank.
TRANSPORT_TWO_STAGE = 2
#: GEMM_ONLY: no exchange; each rank's own product goes to its ``out`` (the GEMM
#: alone, for measuring it, e.g. against aiter's in a split).
TRANSPORT_GEMM_ONLY = 3
#: Bytes between two flags of the FLAG format (one cache line each).
FLAG_STRIDE = 128


def _poll_line(addr, flag):
    """Load the 16-byte line at ``addr`` until both its flags equal ``flag``.

    Volatile loads: they are neither hoisted out of the loop nor served from a
    cache that a peer's store cannot reach.
    """
    i32 = ir.IntegerType.get_signless(32)
    v4 = ir.VectorType.get([4], i32)
    ptr = signal_ptr(addr)

    def load():
        v = _compat._llvm_d.load(v4, ptr, alignment=16, volatile_=True)
        return v.ir_value() if hasattr(v, "ir_value") else v

    first = load()
    loop = scf.WhileOp([v4], [first])
    before = ir.Block.create_at_start(loop.before, [v4])
    after = ir.Block.create_at_start(loop.after, [v4])
    with ir.InsertionPoint(before):
        line = Vec(before.arguments[0])
        behind = (fx.Int32(line[1]) != fx.Int32(flag)) | (
            fx.Int32(line[3]) != fx.Int32(flag)
        )
        scf.ConditionOp(behind.ir_value(), [before.arguments[0]])
    with ir.InsertionPoint(after):
        scf.YieldOp([load()])
    return Vec(loop.results[0])


def _load_u32_plain(ptr):
    """A plain u32 load: no volatile, no scope, no wait until its first use."""
    v = _compat._llvm_d.load(ir.IntegerType.get_signless(32), ptr, alignment=4)
    return v.ir_value() if hasattr(v, "ir_value") else v


def _store_u32_plain(ptr, value):
    """A plain u32 store: nothing waits for it."""
    _compat._llvm_d.store(fx.Int32(value).ir_value(), ptr, alignment=4)


def _poll_word(ptr, flag):
    """Load the u32 at ``ptr`` (monotonic, system scope) until it equals ``flag``.

    Equality, not "at least": a flag word only ever holds an older call's flag of
    its bank or this call's, and a poisoned word must not pass.
    """
    i32 = ir.IntegerType.get_signless(32)

    def load():
        v = _compat._llvm_d.load(
            i32,
            ptr,
            alignment=4,
            ordering=_compat._llvm_d.AtomicOrdering.monotonic,
            syncscope="",
        )
        return v.ir_value() if hasattr(v, "ir_value") else v

    loop = scf.WhileOp([i32], [load()])
    before = ir.Block.create_at_start(loop.before, [i32])
    after = ir.Block.create_at_start(loop.after, [i32])
    with ir.InsertionPoint(before):
        behind = fx.Int32(before.arguments[0]) != fx.Int32(flag)
        scf.ConditionOp(behind.ir_value(), [before.arguments[0]])
    with ir.InsertionPoint(after):
        scf.YieldOp([load()])


def _poll_lines16(pairs, flag):
    """Load the 16-byte lines ``(rsrc, word offset)`` until every line's last word
    equals ``flag``; return them (``vector<4xi32>`` each).

    System-scope buffer loads, all in flight together (the compiler waits for each
    only where its value is used). An empty inline-asm statement that clobbers
    memory starts every round, so no load can be hoisted out of the loop or reuse
    an earlier round's value.
    """
    i32 = ir.IntegerType.get_signless(32)
    v4 = ir.VectorType.get([4], i32)

    def load_all():
        out = []
        for rs, off in pairs:
            v = buffer_load(rs, off, vec_width=4, dtype=i32, cache_modifier=_SCOPE_SYS)
            out.append(v.ir_value() if hasattr(v, "ir_value") else v)
        return out

    first = load_all()
    types = [v4] * len(first)
    loop = scf.WhileOp(types, first)
    before = ir.Block.create_at_start(loop.before, types)
    after = ir.Block.create_at_start(loop.after, types)
    with ir.InsertionPoint(before):
        behind = None
        for v in before.arguments:
            b = fx.Int32(Vec(v)[3]) != fx.Int32(flag)
            behind = b if behind is None else behind | b
        scf.ConditionOp(behind.ir_value(), list(before.arguments))
    with ir.InsertionPoint(after):
        _compat._llvm_d.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
        scf.YieldOp(load_all())
    return [Vec(v) for v in loop.results]


def _poll_halves(addrs, flag, sleep=0):
    """Load the 8-byte halves at ``addrs`` until every half's flag (its high word)
    equals ``flag``; return the halves.

    Monotonic system-scope atomic loads: never hoisted out of the loop, never served
    from a cache a peer's store cannot reach, and, unlike volatile loads, not each
    followed by a full wait, so all of them are in flight together. Every round
    reloads every half.
    """
    i64 = ir.IntegerType.get_signless(64)
    ptrs = [signal_ptr(a) for a in addrs]

    def load_all():
        out = []
        for p in ptrs:
            v = _compat._llvm_d.load(
                i64,
                p,
                alignment=8,
                ordering=_compat._llvm_d.AtomicOrdering.monotonic,
                syncscope="",
            )
            out.append(v.ir_value() if hasattr(v, "ir_value") else v)
        return out

    first = load_all()
    types = [i64] * len(first)
    loop = scf.WhileOp(types, first)
    before = ir.Block.create_at_start(loop.before, types)
    after = ir.Block.create_at_start(loop.after, types)
    with ir.InsertionPoint(before):
        behind = None
        for v in before.arguments:
            hi = fx.Int32(fx.Int64(v) >> 32) != fx.Int32(flag)
            behind = hi if behind is None else behind | hi
        scf.ConditionOp(behind.ir_value(), list(before.arguments))
    with ir.InsertionPoint(after):
        if sleep:
            rocdl.s_sleep(sleep)  # a back-off between rounds (clocks, not time)
        scf.YieldOp(load_all())
    return [fx.Int64(v) for v in loop.results]


@flyc.jit
def launch_gemm_ar_decode_gfx1250(
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    i32_m: fx.Int32,
    stream: fx.Stream,
    N: fx.Int32,
    K: fx.Int32,
    i32_lda: fx.Int32,
    win: Int64,
    inbox_off: Int64,
    region_bytes: Int64,
    max_wg: fx.Int32,
    counter_off: Int64,
    out_off: Int64,
    rank: fx.Int32,
    dflags_off: Int64,
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    num_buffers: Constexpr[int],
    world_size: Constexpr[int],
    poll_group: Constexpr[int] = 0,
    transport: Constexpr[int] = TRANSPORT_LL,
    plain_counter: Constexpr[bool] = False,
    line_words: Constexpr[int] = 2,
    poll_sleep: Constexpr[int] = 0,
):
    """One mxfp8 GEMM whose tiles are all-reduced over the ranks in its epilogue.

    ``poll_group`` 0 polls a line's peers one after another (a volatile load and a
    full wait each); ``U > 0`` polls up to ``U`` lines of a thread and all their
    peers together (``_poll_halves``). ``line_words`` is the one-shot format's
    payload per 16-byte line: 2 words with the flag twice (8-byte atomic polls), or
    3 words and the flag once (12 bytes, polled as whole lines, the way aiter's
    Gluon all-reduce sends). ``poll_sleep`` > 0 sleeps that many s_sleep units
    between the 8-byte polls' rounds. ``plain_counter`` reads and writes the
    workgroup's flag counter with plain accesses (the kernel boundary orders them;
    otherwise volatile, each waited for). ``transport`` picks the exchange's format:
    ``TRANSPORT_LL`` or ``TRANSPORT_FLAG`` (the tile's packs at system scope, every
    thread waits for its stores, the workgroup meets, then one thread per peer
    stores the flag into ``dflags_off`` of that peer and waits for the peer's; the
    packs are then read with system-scope loads).

    ``out`` (``out_off`` in this rank's window, ``[M, N]`` bf16 row major) receives
    the sum of every rank's ``A @ B.T``. M is any run-time value; N must be a
    multiple of ``tile_n`` and K of ``tile_k`` with at least ``num_buffers`` K tiles.
    """
    assert world_size in (2, 4, 8), f"world_size must be 2, 4 or 8, got {world_size}"
    assert num_buffers in (
        2,
        3,
        4,
        5,
    ), f"num_buffers must be 2..5, got {num_buffers}"
    assert tile_n % 32 == 0, "tile_n must be a multiple of 32 (one scale group)"
    WMMA_M = WMMA_N = 16
    WMMA_K = 128
    WAVE = 32
    K_WS = tile_k // WMMA_K
    warp_tile_m = tile_m // m_warp
    warp_tile_n = tile_n // n_warp
    wmma_m_rep = warp_tile_m // WMMA_M
    wmma_n_rep = warp_tile_n // WMMA_N
    assert wmma_m_rep >= 1 and wmma_n_rep >= 1, "a wave tile below one WMMA tile"
    sa_opsel = wmma_m_rep % 2 == 0
    sa_loads = wmma_m_rep // 2 if sa_opsel else wmma_m_rep
    sb_loads = wmma_n_rep
    n_acc = wmma_m_rep * wmma_n_rep
    num_waves = m_warp * n_warp
    block = num_waves * WAVE

    LDS_PAD_A = 16
    A_LDS_ROWS = tile_m
    A_TDM_ROW = tile_k
    A_PAD_SPLIT = max(1, -(-A_TDM_ROW // _TDM_MAX_PAD_INTERVAL_BYTES))
    A_PAD_INTERVAL = A_TDM_ROW // A_PAD_SPLIT
    A_LDS_ROW = A_TDM_ROW + A_PAD_SPLIT * LDS_PAD_A
    B_LDS_ROW = tile_k * 16
    STAGE_A = ((A_LDS_ROWS * A_LDS_ROW + 15) // 16) * 16
    STAGE_B = (((tile_n // 16) * B_LDS_ROW + 15) // 16) * 16
    SC_WORDS = tile_k // 4  # shuffled 32x4 scale words per 32-row K tile
    SA_SHAPE = (tile_m, tile_k // 32)
    SB_SHAPE = (tile_n // 32, tile_k)
    STAGE_SA = ((SA_SHAPE[0] * SA_SHAPE[1] + 15) // 16) * 16
    STAGE_SB = ((SB_SHAPE[0] * SB_SHAPE[1] + 15) // 16) * 16
    SA_OFF = STAGE_A + STAGE_B
    SB_OFF = SA_OFF + STAGE_SA
    PITCH = ((SB_OFF + STAGE_SB + 1023) // 1024) * 1024
    out_cls = fx.BFloat16
    c_bytes = 2
    C_PAD = 8 if tile_n >= 128 else 0
    C_LDS_ROW = tile_n + C_PAD
    C_STORE_B = (tile_m * C_LDS_ROW * c_bytes + 127) // 128 * 128
    ARENA_B = max(num_buffers * PITCH, C_STORE_B)
    if ARENA_B > LDS_CAPACITY_BYTES:
        raise RuntimeError(
            f"Shared Memory Overflow: requested {ARENA_B} bytes on gfx1250, "
            f"limit is {LDS_CAPACITY_BYTES} bytes"
        )
    use_quadrant = (wmma_m_rep % 2 == 0) and (wmma_n_rep % 2 == 0) and (n_acc >= 8)
    LPR = tile_n // LINE_VALUES  # exchange lines per tile row
    ws = world_size
    # lines a thread polls together: at most poll_group, and no more than it can have
    U = min(poll_group, -(-(tile_m * LPR) // block)) if poll_group > 0 else 0
    # the two-stage format: a part is QN columns of a tile, LPQ lines per row
    QN = tile_n // world_size
    LPQ = max(1, QN // LINE_VALUES)
    U2 = max(1, min(max(poll_group, 1), -(-(tile_m * LPQ) // block)))
    assert line_words in (2, 3), f"line_words must be 2 or 3, got {line_words}"
    LW3 = line_words == 3 and transport == TRANSPORT_LL
    # the 12-byte format: a tile's valid values as bf16 pairs (words), 3 to a line
    L3_MAX = -(-(tile_m * tile_n // 2) // 3)  # lines of a full tile
    U3 = max(1, min(max(poll_group, 1), -(-L3_MAX // block)))
    S2 = tile_m * LPQ * LINE_BYTES  # the second round's area in a region
    kernel_name = format_kernel_name(
        f"gemm_ar_decode_gfx1250_mx32_t{tile_m}x{tile_n}x{tile_k}"
        f"_mw{m_warp}_nw{n_warp}_nb{num_buffers}_w{world_size}"
        + (f"_pg{U}" if U and transport == TRANSPORT_LL and not LW3 else "")
        + ("_tf" if transport == TRANSPORT_FLAG else "")
        + (f"_t2u{U2}" if transport == TRANSPORT_TWO_STAGE else "")
        + (f"_lw3u{U3}" if LW3 else "")
        + (f"_ps{poll_sleep}" if poll_sleep else "")
        + ("_pc" if plain_counter and transport != TRANSPORT_GEMM_ONLY else "")
        + ("_gemm" if transport == TRANSPORT_GEMM_ONLY else "")
    )
    assert transport in (
        TRANSPORT_LL,
        TRANSPORT_FLAG,
        TRANSPORT_TWO_STAGE,
        TRANSPORT_GEMM_ONLY,
    ), f"unknown transport {transport}"
    EXCHANGE = transport != TRANSPORT_GEMM_ONLY
    assert (
        transport != TRANSPORT_TWO_STAGE or tile_n % (LINE_VALUES * world_size) == 0
    ), f"the two-stage format needs tile_n a multiple of {LINE_VALUES * world_size}"
    PPR = tile_n // 8  # 16-byte packs per tile row

    def rsrc(addr):
        return create_buffer_resource_from_addr(wave_uniform_i64(addr))

    @flyc.kernel(name=kernel_name, known_block_size=[block, 1, 1])
    def kernel_gemm_ar_decode(
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        i32_k: fx.Int32,
        i32_lda: fx.Int32,
        win: Int64,
        inbox_off: Int64,
        region_bytes: Int64,
        max_wg: fx.Int32,
        counter_off: Int64,
        out_off: Int64,
        rank: fx.Int32,
        dflags_off: Int64,
    ):
        # The window's geometry, read once up front (as the prefill GEMM does).
        w = cco.CachedWindow(win)
        peer_base, peer_stride = w.base, w.stride
        K_TILES = i32_k // tile_k
        k64 = fx.Int64(i32_k)
        lda64 = fx.Int64(i32_lda)

        tid = fx.Int32(fx.thread_idx.x)
        bid_x, bid_y, _ = fx.block_idx
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        wave_m = wave // n_warp
        wave_n = wave % n_warp
        a_mask, b_mask = 0, 0
        blk_m = bid_x * tile_m
        blk_n = bid_y * tile_n
        blk_m64 = fx.Int64(blk_m)
        blk_n64 = fx.Int64(blk_n)
        mn_oob = i32_m - blk_m  # valid M rows of this tile (A, its scale, C)
        stride_ask64 = k64 // 32

        # This workgroup's call flag: its counter plus one, never 0.
        own_base = peer_base + fx.Int64(rank) * peer_stride
        gx = (i32_m + (tile_m - 1)) // tile_m
        wg = fx.Int32(bid_y) * gx + fx.Int32(bid_x)
        cnt_ptr = signal_ptr(own_base + counter_off + fx.Int64(wg) * 4)
        if const_expr(not EXCHANGE):
            flag = fx.Int32(0)  # no exchange: the counter is not touched
        elif const_expr(plain_counter):
            flag = fx.Int32(_load_u32_plain(cnt_ptr)) + fx.Int32(1)
        else:
            flag = fx.Int32(local_load_u32(cnt_ptr)) + fx.Int32(1)
        flag = (flag == fx.Int32(0)).select(fx.Int32(2), flag)

        arena = fx.SharedAllocator(static=False)
        arena.allocate(ARENA_B)
        base_ptr = arena.base_ptr

        def _bidx(p):
            return fx.Int64(fx.ptrtoint(p))

        def _buf_ptr(s):
            return fx.add_offset(base_ptr, s * PITCH)

        def _gv(base, off, shape, stride):
            return fx.Tensor(
                fx.make_view(fx.add_offset(base, off), fx.make_layout(shape, stride))
            )

        def _lv(ptr, shape, stride):
            return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

        lds_load_b128, _ = make_lds_copy_ops(128)
        lds_load_b64, _ = make_lds_copy_ops(64)
        lds_load_b32, _ = make_lds_copy_ops(32)

        gA_base = fx.recast_iter(fx.Int8, arg_a)
        gB_base = fx.recast_iter(fx.Int8, arg_b)
        a_off0 = blk_m64 * lda64
        b_off0 = blk_n64 // 16 * (k64 * 16)

        W_A, W_B = 0, 1
        gA = _gv(gA_base, a_off0, (A_LDS_ROWS, A_TDM_ROW), (A_TDM_ROW, 1))
        atomA = fx.atom_set_value(
            fx.rocdl.make_tdm_atom(
                gA,
                [mn_oob, None],
                strides=[lda64, None],
                num_warps=1,
                pad_interval=A_PAD_INTERVAL,
                pad_amount=LDS_PAD_A,
                early_timeout=True,
            ),
            "workgroup_mask",
            a_mask,
        )
        B_TILE = (tile_n // 16, tile_k * 16)
        gB = _gv(gB_base, b_off0, (tile_n // 16, i32_k * 16), (k64 * 16, 1))
        atomB, coordB = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorLoad(),
            gB,
            fx.make_layout(B_TILE, (B_LDS_ROW, 1)),
            B_TILE,
            num_warps=1,
        )
        atomB = fx.atom_set_value(atomB, "workgroup_mask", b_mask)
        blkB = fx.zipped_divide(coordB, B_TILE)[None, (0, None)]

        def _tdm1(gt, outer, inner, o_stride, mask=0):
            atom = fx.rocdl.make_tdm_atom(
                gt,
                [outer, inner],
                strides=[o_stride, None],
                num_warps=1,
                early_timeout=True,
            )
            return fx.atom_set_value(atom, "workgroup_mask", mask)

        W_SA, W_SB = 2 % num_waves, 3 % num_waves
        sa_off0 = blk_m64 * stride_ask64
        gSA = _gv(arg_scale_a, sa_off0, SA_SHAPE, (tile_k // 32, 1))
        atomSA = _tdm1(gSA, mn_oob, None, stride_ask64, a_mask)

        def sa_imm(kt):
            return fx.Int64(kt) * (tile_k // 32)

        sb_row = k64
        sb_off0 = blk_n64 // 32 * sb_row
        gSB = _gv(arg_scale_b, sb_off0, SB_SHAPE, (SB_SHAPE[1], 1))
        atomSB = _tdm1(gSB, None, None, sb_row, b_mask)

        def sb_imm(kt):
            return fx.Int64(kt) * SB_SHAPE[1]

        def _wcopy(wv, atom, gt, lv, imm_offset):
            if wave == wv:
                fx.copy(atom, gt, lv, imm_offset=imm_offset)

        def issue(s, kt):
            pa = _buf_ptr(s)
            ktg = fx.Int64(kt)
            _wcopy(
                W_A,
                atomA,
                gA,
                _lv(pa, (A_LDS_ROWS, A_TDM_ROW), (A_LDS_ROW, 1)),
                ktg * A_TDM_ROW,
            )
            ktb = fx.Int32(kt)
            bBs, bBg = fx.rocdl.cdna5.tdm_partition(
                atomB,
                0,
                fx.make_layout(1, 1),
                _lv(
                    fx.add_offset(pa, STAGE_A),
                    (B_TILE, 1),
                    ((B_LDS_ROW, 1), (tile_n // 16) * B_LDS_ROW),
                ),
                blkB,
            )
            if wave == W_B:
                fx.copy(atomB, bBg[None, ktb], bBs[None, 0])
            _wcopy(
                W_SA,
                atomSA,
                gSA,
                _lv(fx.add_offset(pa, SA_OFF), SA_SHAPE, (SA_SHAPE[1], 1)),
                sa_imm(ktg),
            )
            _wcopy(
                W_SB,
                atomSB,
                gSB,
                _lv(fx.add_offset(pa, SB_OFF), SB_SHAPE, (SB_SHAPE[1], 1)),
                sb_imm(ktg),
            )

        wmb = wave_m * warp_tile_m
        wnb = wave_n * warp_tile_n

        def load_a(buf, wm, ks):
            row = wmb + wm * 16 + lane16
            b0 = fx.Int64(row * A_LDS_ROW + ks * WMMA_K + kgrp * 16)
            v = [Vec(lds_load_b128(buf, b0 + 32 * j)) for j in range_constexpr(4)]
            v01 = v[0].shuffle(v[1], list(range(8)))
            v23 = v[2].shuffle(v[3], list(range(8)))
            return v01.shuffle(v23, list(range(16)))

        def load_b(buf, wn, ks):
            nbl = wnb // 16 + wn
            b0 = fx.Int64(
                STAGE_A + nbl * B_LDS_ROW + ks * 2048 + kgrp * 256 + lane16 * 16
            )
            v = [Vec(lds_load_b128(buf, b0 + 512 * j)) for j in range_constexpr(4)]
            v01 = v[0].shuffle(v[1], list(range(8)))
            v23 = v[2].shuffle(v[3], list(range(8)))
            return v01.shuffle(v23, list(range(16)))

        def load_sa(buf, wm, ks):
            row = wmb + wm * 16 + lane16
            if const_expr(sa_opsel):
                # One i32 per lane holds four K scales. The two 16-row WMMA
                # blocks occupy the low/high lane halves of the same VGPR.
                row = wmb + wm * 32 + lane
            word = row * (tile_k // 128) + ks
            return lds_load_b32(buf, SA_OFF + word * 4)[0]

        def load_sb(buf, wn, ks):
            col = wnb + wn * 16 + lane16
            word = (col // 32) * SC_WORDS + ks * 32 + (col % 32)
            return lds_load_b32(buf, SB_OFF + word * 4)[0]

        wmma_atoms = [
            fx.make_mma_atom(
                fx.rocdl.WMMAScale(
                    WMMA_M,
                    WMMA_N,
                    WMMA_K,
                    fx.Float8E4M3FN,
                    fx.Float8E4M3FN,
                    fx.Float32,
                    opsel_a=0,
                    opsel_b=sa_sel,
                )
            )
            for sa_sel in range_constexpr(2 if sa_opsel else 1)
        ]
        c_frags = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(n_acc)]
        for cf in c_frags:
            cf.store(fx.full(8, 0.0, fx.Float32))

        def _rmem(n, v):
            t = fx.make_rmem_tensor(n, fx.Int32)
            t.store(v)
            return t

        def _mma(idx, wm, wt, act, sa_k, sb_k):
            fx.gemm(
                wmma_atoms[wm % 2 if sa_opsel else 0],
                c_frags[idx],
                wt,
                act,
                c_frags[idx],
                scale_a=sb_k,
                scale_b=sa_k,
            )

        DS_A = DS_B = 4
        front_wm = (wmma_m_rep + 1) // 2
        _FRONT = list(range(front_wm))
        _BACK = list(range(front_wm, wmma_m_rep))

        def _mma_rows(wm_list, act, wt, sa_k, sb_k):
            for i in range_constexpr(len(wm_list)):
                wm = wm_list[i]
                for wn_raw in range_constexpr(wmma_n_rep):
                    wn = (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw
                    _mma(
                        wm * wmma_n_rep + wn,
                        wm,
                        wt[wn],
                        act[i],
                        sa_k[wm // 2 if sa_opsel else wm],
                        sb_k[wn],
                    )

        _BS_DS = wmma_n_rep * 4 + sb_loads + sa_loads

        def _load_state(buf, ks):
            wt = [_rmem(16, load_b(buf, wn, ks)) for wn in range_constexpr(wmma_n_rep)]
            sb_k = [load_sb(buf, wn, ks) for wn in range_constexpr(sb_loads)]
            sa_k = [load_sa(buf, wm, ks) for wm in range_constexpr(sa_loads)]
            return wt, sb_k, sa_k

        def _kstep(buf, ks, state, nxt_ks, prefetch_kt=None):
            wt, sb_k, sa_k = state
            act_f = [_rmem(16, load_a(buf, wm, ks)) for wm in _FRONT]
            if const_expr(len(_BACK) > 0):
                act_b = [_rmem(16, load_a(buf, wm, ks)) for wm in _BACK]
                rocdl.s_wait_dscnt(len(_BACK) * DS_A)
            else:
                rocdl.s_wait_dscnt(0)
            _mma_rows(_FRONT, act_f, wt, sa_k, sb_k)
            if const_expr(prefetch_kt is not None):
                rocdl.sched_barrier(0)
                issue(prefetch_kt % num_buffers, prefetch_kt)
                rocdl.sched_barrier(0)
            if const_expr(len(_BACK) > 0):
                rocdl.s_wait_dscnt(0)
                _mma_rows(_BACK, act_b, wt, sa_k, sb_k)
            return _load_state(buf, nxt_ks) if const_expr(nxt_ks is not None) else None

        def compute_ktile_row(buf, prefetch_kt):
            state = _load_state(buf, 0)
            for ks in range_constexpr(K_WS):
                nxt_ks = ks + 1 if const_expr(ks + 1 < K_WS) else None
                pk = prefetch_kt if const_expr(ks == 0) else None
                state = _kstep(buf, ks, state, nxt_ks, prefetch_kt=pk)
            _fr, _bk = front_wm * wmma_n_rep, len(_BACK) * wmma_n_rep
            for _ks in range_constexpr(K_WS):
                rocdl.sched_dsrd((_BS_DS if _ks == 0 else 0) + front_wm * DS_A)
                rocdl.sched_mfma(_fr)
                rocdl.sched_dsrd(len(_BACK) * DS_A)
                rocdl.sched_mfma(_bk)
                if const_expr(_ks < K_WS - 1):
                    rocdl.sched_dsrd(_BS_DS)
            rocdl.sched_barrier(0)

        HALF_M, HALF_N = wmma_m_rep // 2, wmma_n_rep // 2
        _NXT_DS = HALF_N * DS_B + sb_loads + sa_loads

        def _emit_block(wm0, wn0, a_frags, b_frags, sa_k, sb_k):
            for i in range_constexpr(len(a_frags)):
                wm = wm0 + i
                for j in range_constexpr(len(b_frags)):
                    wn = wn0 + j
                    _mma(
                        wm * wmma_n_rep + wn,
                        wm,
                        b_frags[j],
                        a_frags[i],
                        sa_k[wm // 2 if sa_opsel else wm],
                        sb_k[wn],
                    )

        def _load_b_half(buf, wn0, ks):
            return [
                _rmem(16, load_b(buf, wn0 + wn, ks)) for wn in range_constexpr(HALF_N)
            ]

        def _load_scales(buf, ks):
            return (
                [load_sb(buf, wn, ks) for wn in range_constexpr(sb_loads)],
                [load_sa(buf, wm, ks) for wm in range_constexpr(sa_loads)],
            )

        def compute_ktile_quad(buf, prefetch_kt):
            b_left = _load_b_half(buf, 0, 0)
            sb_k, sa_k = _load_scales(buf, 0)
            for ks in range_constexpr(K_WS):
                nxt_ks = ks + 1 if const_expr(ks + 1 < K_WS) else None
                pf = ks == 0 and prefetch_kt is not None
                a_top = [
                    _rmem(16, load_a(buf, wm, ks)) for wm in range_constexpr(HALF_M)
                ]
                rocdl.s_wait_dscnt(DS_A * HALF_M + 2 * DS_B * HALF_N)
                rocdl.sched_barrier(0)
                _emit_block(0, 0, a_top, b_left, sa_k, sb_k)
                a_bot = [
                    _rmem(16, load_a(buf, HALF_M + wm, ks))
                    for wm in range_constexpr(HALF_M)
                ]
                b_right = _load_b_half(buf, HALF_N, ks)
                rocdl.s_wait_dscnt(DS_A * HALF_M + DS_B * HALF_N)
                _emit_block(HALF_M, 0, a_bot, b_left, sa_k, sb_k)
                if const_expr(pf):
                    rocdl.sched_barrier(0)
                    issue(prefetch_kt % num_buffers, prefetch_kt)
                    rocdl.sched_barrier(0)
                if const_expr(nxt_ks is not None):
                    nxt_b_left = _load_b_half(buf, 0, nxt_ks)
                    nxt_sb_k, nxt_sa_k = _load_scales(buf, nxt_ks)
                rocdl.s_wait_dscnt(
                    DS_B * HALF_N if const_expr(nxt_ks is None) else _BS_DS
                )
                _emit_block(0, HALF_N, a_top, b_right, sa_k, sb_k)
                rocdl.s_wait_dscnt(0 if const_expr(nxt_ks is None) else _NXT_DS)
                _emit_block(HALF_M, HALF_N, a_bot, b_right, sa_k, sb_k)
                rocdl.sched_barrier(0)
                if const_expr(nxt_ks is not None):
                    b_left, sb_k, sa_k = nxt_b_left, nxt_sb_k, nxt_sa_k

        def compute_ktile(buf, prefetch_kt):
            if const_expr(use_quadrant):
                compute_ktile_quad(buf, prefetch_kt)
            else:
                compute_ktile_row(buf, prefetch_kt)

        # --- the exchange: straight-line pieces; the kernel body holds the loops ---
        c_lds = fx.index_cast(T.index, fx.ptrtoint(base_ptr))

        def lds_piece(line):
            """Two i32 words: the 4 bf16 values of exchange line ``line``."""
            r = line // LPR
            c = line - r * LPR
            return Vec(lds_load_b64(c_lds, (r * C_LDS_ROW + c * LINE_VALUES) * c_bytes))

        def send_line(dsts, line, flag_v):
            line = fx.Int32(line)
            v = lds_piece(line)
            pkt = Vec.from_elements([v[0], flag_v, v[1], flag_v])
            for d in dsts:
                buffer_store(
                    pkt, d, line * (LINE_BYTES // 4), cache_modifier=_SCOPE_SYS
                )

        def recv_line(srcs, out_rs, line, flag_v, row0, col0, n_cols):
            line = fx.Int32(line)
            acc = lds_piece(line).bitcast(fx.BFloat16).to(fx.Float32)
            for s in srcs:
                pkt = _poll_line(s + fx.Int64(line) * LINE_BYTES, flag_v)
                part = Vec.from_elements([pkt[0], pkt[2]])
                acc = acc + part.bitcast(fx.BFloat16).to(fx.Float32)
            r = line // LPR
            c = line - r * LPR
            word = ((row0 + r) * n_cols + col0 + c * LINE_VALUES) // 2
            buffer_store(acc.to(fx.BFloat16).bitcast(fx.Int32), out_rs, word)

        def word_at(g):
            """Word g of the tile's valid values: the bf16 pair at (2g // tile_n,
            2g % tile_n); a pair never straddles rows (tile_n is even)."""
            row = (g * 2) // tile_n
            col = g * 2 - row * tile_n
            return row, col, lds_load_b32(c_lds, (row * C_LDS_ROW + col) * c_bytes)[0]

        def words_of_line(ln, n_words):
            """The 3 words of line ln; past the last word they repeat it."""
            last = n_words - 1
            out = []
            for w in range_constexpr(3):
                g = fx.Int32(ln) * 3 + w
                out.append((g < last).select(g, last))
            return out

        def send_line3(dsts, ln, n_words, flag_v):
            ln = fx.Int32(ln)
            ws_ = [word_at(g)[2] for g in words_of_line(ln, n_words)]
            pkt = Vec.from_elements([ws_[0], ws_[1], ws_[2], flag_v])
            for d in dsts:
                buffer_store(pkt, d, ln * 4, cache_modifier=_SCOPE_SYS)

        def recv_group3(
            src_rs, out_rs, first, n_l3, n_words, flag_v, row0, col0, n_cols
        ):
            first = fx.Int32(first)
            last = n_l3 - 1
            lines = []
            for u in range_constexpr(U3):
                ln = first + u * block
                lines.append((ln < last).select(ln, last))
            pkts = _poll_lines16(
                [(rs, ln * 4) for ln in lines for rs in src_rs], flag_v
            )
            for u in range_constexpr(U3):
                for w, g in enumerate(words_of_line(lines[u], n_words)):
                    row, col, own = word_at(g)
                    acc = Vec.from_elements([own]).bitcast(fx.BFloat16).to(fx.Float32)
                    for i in range_constexpr(ws - 1):
                        part = Vec.from_elements([pkts[u * (ws - 1) + i][w]])
                        acc = acc + part.bitcast(fx.BFloat16).to(fx.Float32)
                    res = acc.to(fx.BFloat16).bitcast(fx.Int32)[0]
                    buffer_store(res, out_rs, ((row0 + row) * n_cols + col0 + col) // 2)

        def recv_group(srcs, out_rs, first, n_lines, flag_v, row0, col0, n_cols):
            """Lines first, first + block, ... (U of them; past the last line they
            repeat it, storing the same values) polled together."""
            first = fx.Int32(first)
            last = n_lines - 1
            lines = []
            for j in range_constexpr(U):
                ln = first + j * block
                lines.append((ln < last).select(ln, last))
            addrs = []
            for ln in lines:
                for s in srcs:
                    a = s + fx.Int64(ln) * LINE_BYTES
                    addrs += [a, a + 8]
            owns = [lds_piece(ln).bitcast(fx.BFloat16).to(fx.Float32) for ln in lines]
            halves = _poll_halves(addrs, flag_v, poll_sleep)
            for j in range_constexpr(U):
                acc = owns[j]
                for q in range_constexpr(ws - 1):
                    lo, hi = halves[(j * (ws - 1) + q) * 2 : (j * (ws - 1) + q) * 2 + 2]
                    part = Vec.from_elements([fx.Int32(lo), fx.Int32(hi)])
                    acc = acc + part.bitcast(fx.BFloat16).to(fx.Float32)
                r = lines[j] // LPR
                c = lines[j] - r * LPR
                word = ((row0 + r) * n_cols + col0 + c * LINE_VALUES) // 2
                buffer_store(acc.to(fx.BFloat16).bitcast(fx.Int32), out_rs, word)

        def piece_at(row, col):
            """Two i32 words: the 4 bf16 values at (row, col) of the staged tile."""
            return Vec(lds_load_b64(c_lds, (row * C_LDS_ROW + col) * c_bytes))

        def send_part(dst, q, colb, flag_v):
            """Line q of a part (row q // LPQ, columns colb + 4 * (q % LPQ))."""
            q = fx.Int32(q)
            row = q // LPQ
            j = q - row * LPQ
            v = piece_at(row, colb + j * LINE_VALUES)
            pkt = Vec.from_elements([v[0], flag_v, v[1], flag_v])
            buffer_store(pkt, dst, q * (LINE_BYTES // 4), cache_modifier=_SCOPE_SYS)

        def _group_lines(first, n_q):
            first = fx.Int32(first)
            last = n_q - 1
            out = []
            for u in range_constexpr(U2):
                ln = first + u * block
                out.append((ln < last).select(ln, last))
            return out

        def _halves_of(srcs_, lines):
            addrs = []
            for ln in lines:
                for sa in srcs_:
                    a = sa + fx.Int64(ln) * LINE_BYTES
                    addrs += [a, a + 8]
            return addrs

        def _part_value(halves, u, i):
            lo, hi = halves[(u * (ws - 1) + i) * 2 : (u * (ws - 1) + i) * 2 + 2]
            return Vec.from_elements([fx.Int32(lo), fx.Int32(hi)])

        def reduce_parts(
            srcs1, dsts2, out_rs, first, n_q, own_col, flag_v, row0, col0, n_cols
        ):
            """Round 1's lines of this rank's part from every peer, summed with this
            rank's own; the sum goes to this rank's out and, as round 2's lines, to
            every peer."""
            lines = _group_lines(first, n_q)
            owns = []
            for ln in lines:
                row = ln // LPQ
                owns.append(
                    piece_at(row, own_col + (ln - row * LPQ) * LINE_VALUES)
                    .bitcast(fx.BFloat16)
                    .to(fx.Float32)
                )
            halves = _poll_halves(_halves_of(srcs1, lines), flag_v, poll_sleep)
            for u in range_constexpr(U2):
                acc = owns[u]
                for i in range_constexpr(ws - 1):
                    part = _part_value(halves, u, i)
                    acc = acc + part.bitcast(fx.BFloat16).to(fx.Float32)
                v = acc.to(fx.BFloat16).bitcast(fx.Int32)
                row = lines[u] // LPQ
                col = own_col + (lines[u] - row * LPQ) * LINE_VALUES
                buffer_store(v, out_rs, ((row0 + row) * n_cols + col0 + col) // 2)
                pkt = Vec.from_elements([v[0], flag_v, v[1], flag_v])
                for d in dsts2:
                    buffer_store(
                        pkt, d, lines[u] * (LINE_BYTES // 4), cache_modifier=_SCOPE_SYS
                    )

        def gather_parts(srcs2, cols2, out_rs, first, n_q, flag_v, row0, col0, n_cols):
            """Round 2's lines: every peer's sum of its part, into this rank's out."""
            lines = _group_lines(first, n_q)
            halves = _poll_halves(_halves_of(srcs2, lines), flag_v, poll_sleep)
            for u in range_constexpr(U2):
                row = lines[u] // LPQ
                j = lines[u] - row * LPQ
                for i in range_constexpr(ws - 1):
                    v = _part_value(halves, u, i)
                    col = cols2[i] + j * LINE_VALUES
                    buffer_store(v, out_rs, ((row0 + row) * n_cols + col0 + col) // 2)

        def store_pack(out_rs, pk, row0, col0, n_cols):
            """Pack pk (16 bytes) of the staged tile into this rank's out."""
            pk = fx.Int32(pk)
            r = pk // PPR
            c = pk - r * PPR
            v = lds_load_b128(c_lds, (r * C_LDS_ROW + c * 8) * c_bytes)
            buffer_store(v, out_rs, ((row0 + r) * n_cols + col0 + c * 8) // 2)

        def send_pack(dsts, pk):
            pk = fx.Int32(pk)
            r = pk // PPR
            c = pk - r * PPR
            v = lds_load_b128(c_lds, (r * C_LDS_ROW + c * 8) * c_bytes)
            for d in dsts:
                buffer_store(v, d, pk * 4, cache_modifier=_SCOPE_SYS)

        def recv_pack(src_rs, out_rs, pk, row0, col0, n_cols):
            pk = fx.Int32(pk)
            r = pk // PPR
            c = pk - r * PPR
            own = Vec(lds_load_b128(c_lds, (r * C_LDS_ROW + c * 8) * c_bytes))
            parts = [
                Vec(
                    buffer_load(
                        rs,
                        pk * 4,
                        vec_width=4,
                        dtype=i32_type(),
                        cache_modifier=_SCOPE_SYS,
                    )
                )
                for rs in src_rs
            ]
            acc = own.bitcast(fx.BFloat16).to(fx.Float32)
            for v in parts:
                acc = acc + v.bitcast(fx.BFloat16).to(fx.Float32)
            word = ((row0 + r) * n_cols + col0 + c * 8) // 2
            buffer_store(acc.to(fx.BFloat16).bitcast(fx.Int32), out_rs, word)

        for i in range_constexpr(num_buffers - 1):
            issue(i, i)
        n_steady = K_TILES - (num_buffers - 1)
        for kt in range(n_steady):
            s = kt % num_buffers
            pbuf = _buf_ptr(s)
            buf = _bidx(pbuf)
            pipeline_fence(outstanding=(num_buffers - 2), use_cluster=False)
            compute_ktile(buf, kt + (num_buffers - 1))
        for j in range_constexpr(num_buffers - 1):
            kt = n_steady + j
            s = kt % num_buffers
            pbuf = _buf_ptr(s)
            buf = _bidx(pbuf)
            pipeline_fence(outstanding=(num_buffers - 2 - j), use_cluster=False)
            compute_ktile(buf, None)

        accs = [c_frags[idx].load() for idx in range_constexpr(n_acc)]
        pipeline_fence(outstanding=0, use_cluster=False)
        for wm in range_constexpr(wmma_m_rep):
            row_rel = wmb + wm * 16 + lane16
            for wn in range_constexpr(wmma_n_rep):
                col_rel = wnb + wn * 16 + kgrp * 8
                h = accs[wm * wmma_n_rep + wn].to(out_cls)
                fx.ptr_store(
                    h.bitcast(fx.Int8),
                    base_ptr + (row_rel * C_LDS_ROW + col_rel) * c_bytes,
                )
        workgroup_barrier(use_cluster=False)

        # This tile's valid rows, as exchange lines; this rank's slot in every
        # peer's inbox and every peer's slot in this rank's, this call's bank.
        valid = (mn_oob < fx.Int32(tile_m)).select(mn_oob, fx.Int32(tile_m))
        n_lines = valid * LPR
        bank_bytes = fx.Int64(max_wg) * region_bytes
        slot_bytes = bank_bytes * 2
        region = fx.Int64(flag & fx.Int32(1)) * bank_bytes + fx.Int64(wg) * region_bytes
        dsts = [
            rsrc(
                peer_base
                + fx.Int64((rank + fx.Int32(i + 1)) % fx.Int32(ws)) * peer_stride
                + inbox_off
                + fx.Int64(rank) * slot_bytes
                + region
            )
            for i in range_constexpr(ws - 1)
        ]
        srcs = [
            own_base
            + inbox_off
            + fx.Int64((rank + fx.Int32(i + 1)) % fx.Int32(ws)) * slot_bytes
            + region
            for i in range_constexpr(ws - 1)
        ]
        out_rs = rsrc(own_base + out_off)
        if const_expr(transport == TRANSPORT_GEMM_ONLY):
            for pk0 in range(tid, valid * PPR, block):
                store_pack(out_rs, pk0, blk_m, blk_n, i32_n)
        elif const_expr(transport == TRANSPORT_TWO_STAGE):
            n_q = valid * LPQ
            peers = [
                (rank + fx.Int32(i + 1)) % fx.Int32(ws) for i in range_constexpr(ws - 1)
            ]
            dsts2 = [
                rsrc(
                    peer_base
                    + fx.Int64(peers[i]) * peer_stride
                    + inbox_off
                    + fx.Int64(rank) * slot_bytes
                    + region
                    + S2
                )
                for i in range_constexpr(ws - 1)
            ]
            srcs2 = [sa + S2 for sa in srcs]
            cols2 = [peers[i] * QN for i in range_constexpr(ws - 1)]
            # round 1: part p of this tile to rank p
            for i in range_constexpr(ws - 1):
                for q in range(tid, n_q, block):
                    send_part(dsts[i], q, cols2[i], flag)
            for first in range(tid, n_q, block * U2):
                reduce_parts(
                    srcs,
                    dsts2,
                    out_rs,
                    first,
                    n_q,
                    rank * QN,
                    flag,
                    blk_m,
                    blk_n,
                    i32_n,
                )
            for first2 in range(tid, n_q, block * U2):
                gather_parts(
                    srcs2, cols2, out_rs, first2, n_q, flag, blk_m, blk_n, i32_n
                )
        elif const_expr(transport == TRANSPORT_FLAG):
            n_packs = valid * PPR
            for pk in range(tid, n_packs, block):
                send_pack(dsts, pk)
            # every pack is stored before any flag: each thread waits for its own
            # system-scope stores, then the workgroup meets
            rocdl.s_wait_storecnt(0)
            workgroup_barrier(use_cluster=False)
            # thread q (< ws - 1) flags peer (rank + q + 1) and waits for its flag
            fq = tid % fx.Int32(ws - 1)
            fpeer = (rank + fq + fx.Int32(1)) % fx.Int32(ws)
            bank_i = fx.Int64(flag & fx.Int32(1))
            far_flag = signal_ptr(
                peer_base
                + fx.Int64(fpeer) * peer_stride
                + dflags_off
                + ((fx.Int64(rank) * 2 + bank_i) * fx.Int64(max_wg) + fx.Int64(wg))
                * FLAG_STRIDE
            )
            my_flag = signal_ptr(
                own_base
                + dflags_off
                + ((fx.Int64(fpeer) * 2 + bank_i) * fx.Int64(max_wg) + fx.Int64(wg))
                * FLAG_STRIDE
            )
            if tid < fx.Int32(ws - 1):
                signal_store_u32(far_flag, flag)
                _poll_word(my_flag, flag)
            workgroup_barrier(use_cluster=False)
            src_rs = [rsrc(sa) for sa in srcs]
            for pk2 in range(tid, n_packs, block):
                recv_pack(src_rs, out_rs, pk2, blk_m, blk_n, i32_n)
        else:
            if const_expr(LW3):
                n_words = valid * (tile_n // 2)
                n_l3 = (n_words + 2) // 3
                for l3 in range(tid, n_l3, block):
                    send_line3(dsts, l3, n_words, flag)
                src_rs3 = [rsrc(sa) for sa in srcs]
                for f3 in range(tid, n_l3, block * U3):
                    recv_group3(
                        src_rs3, out_rs, f3, n_l3, n_words, flag, blk_m, blk_n, i32_n
                    )
            else:
                for line in range(tid, n_lines, block):
                    send_line(dsts, line, flag)
                if const_expr(U == 0):
                    for line2 in range(tid, n_lines, block):
                        recv_line(srcs, out_rs, line2, flag, blk_m, blk_n, i32_n)
                else:
                    for first in range(tid, n_lines, block * U):
                        recv_group(
                            srcs, out_rs, first, n_lines, flag, blk_m, blk_n, i32_n
                        )
        if const_expr(EXCHANGE):
            if tid == fx.Int32(0):
                if const_expr(plain_counter):
                    _store_u32_plain(cnt_ptr, flag)
                else:
                    local_store_u32(cnt_ptr, flag)

    gx = (i32_m + (tile_m - 1)) // tile_m
    gy = (N + (tile_n - 1)) // tile_n
    kernel_gemm_ar_decode(
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        i32_m,
        N,
        K,
        i32_lda,
        win,
        inbox_off,
        region_bytes,
        max_wg,
        counter_off,
        out_off,
        rank,
        dflags_off,
    ).launch(grid=(gx, gy, 1), block=(block, 1, 1), stream=stream)


launch_gemm_ar_decode_gfx1250.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
    "amdgpu-kernarg-preload": KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": KERNARG_PRELOAD_COUNT,
}
