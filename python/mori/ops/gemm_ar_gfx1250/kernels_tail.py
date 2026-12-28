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
"""The tail of the gfx1250 GEMM + all-reduce: barrier, reduce + all-gather, barrier.

The GEMM (``_gemm.py``) has already stored every C tile into its owner's staging
slot. One kernel then

1. waits until every rank's GEMM has finished (barrier 0) -- the GEMM kernel's
   completion orders its stores, and the barrier carries that across ranks;
2. sums each tile this rank owns over the ``W`` slots and stores the bf16 result
   into every rank's ``out`` (``layout.column_tile`` maps a slot tile back to its
   column);
3. waits until every rank has done the same (barrier 1), after which ``out`` is
   complete on every rank.

**The barrier.** One arrival counter per GPU and barrier: each block drains its
stores, then increments it. The value it gets back says which arrival it is (its
low ``log2(blocks)`` bits; the grid size is a power of two) and which round (the
bits above). The block that completes a round writes back L2 once and publishes
the round to every rank; every block waits for the ``W`` published rounds, and
wave 0 acquires. Rounds are compared by their distance modulo
``2**32 / blocks``, the period of the bits they come from, so nothing breaks when
the counter wraps. The grid must be resident all at once: no block passes a
barrier before every block of the grid reaches it.

Barrier 0 certifies only that this GPU's GEMM is done, which it was before the
kernel began, and no block has stored anything yet: the first block to arrive
publishes, without draining first. The increments are relaxed: a block's own
stores are complete before it arrives (it waited for them), and the publisher's
system-scope release writes back every block's lines in L2 before any rank is
told.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import gpu as fgpu
from flydsl.expr import rocdl
from flydsl.expr.typing import Int32, Int64

import mori.cco.device.flydsl as cco
from mori.ops.gemm_ar import _compat
from mori.ops.gemm_ar._compat import (
    atomic_add_u32,
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
    i32_type,
    signal_ptr,
    signal_store_u32,
    wave_uniform_i64,
)

from .layout import MAX_WORLD, WORLD_SIZES

WAVE = 32
#: Bytes one lane moves per step: eight bf16.
PACK_BYTES = 16
#: i32 words in a pack (the buffer ops' offset unit).
PACK_WORDS = PACK_BYTES // 4


def _fence(ordering: str) -> None:
    """A system-scope fence (``ordering`` is ``release`` or ``acquire``)."""
    _compat._llvm_d.fence(
        getattr(_compat._llvm_d.AtomicOrdering, ordering), syncscope=""
    )


def _load_u32_sys(ptr):
    return _compat._llvm_d.load(
        i32_type(),
        ptr,
        alignment=4,
        ordering=_compat._llvm_d.AtomicOrdering.monotonic,
        syncscope="",
    )


def _spin_until_sys(ptr, target, period_bits: int) -> None:
    """Poll a round written by another GPU until it reaches ``target``.

    System scope, so the load is not served from this GPU's L2. Rounds live in the
    low ``period_bits`` bits; "reaches" is by signed distance in those bits, so it
    stays right when they wrap.
    """
    i32 = i32_type()
    spare = 32 - period_bits
    first = _load_u32_sys(ptr)
    first_v = first.ir_value() if hasattr(first, "ir_value") else first
    loop = scf.WhileOp([i32], [first_v])
    cond = ir.Block.create_at_start(loop.before, [i32])
    body = ir.Block.create_at_start(loop.after, [i32])
    with ir.InsertionPoint(cond):
        gap = (fx.Int32(cond.arguments[0]) - fx.Int32(target)) << spare
        scf.ConditionOp((gap < fx.Int32(0)).ir_value(), [cond.arguments[0]])
    with ir.InsertionPoint(body):
        nxt = _load_u32_sys(ptr)
        scf.YieldOp([nxt.ir_value() if hasattr(nxt, "ir_value") else nxt])


def build_tail(
    world_size: int, n: int, tile_m: int, tile_n: int, blocks: int, threads: int
):
    """The tail kernel for one ``(world_size, n, tile)`` and grid.

    Returns ``run(win, rank, m, stage_off, slot_bytes, out_off, counter_off,
    signal_off, stream=)``; every argument is a run-time value, so one build
    serves every rank and every ``m``. ``blocks`` must be a power of two, and all
    of them resident at once (the caller checks that against the device).
    """
    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}, got {world_size}")
    if blocks < 1 or blocks & (blocks - 1):
        raise ValueError(f"blocks must be a power of two, got {blocks}")
    if threads % WAVE or threads < WAVE or threads > 1024:
        raise ValueError(
            f"threads must be a multiple of {WAVE} up to 1024, got {threads}"
        )
    if n % (tile_n * world_size):
        raise ValueError(f"n={n} must be a multiple of tile_n * world_size")
    ws = world_size
    tiles_per_owner = n // tile_n // ws
    pk_tile = tile_m * tile_n * 2 // PACK_BYTES  # packs in a C tile
    pk_row = tile_n * 2 // PACK_BYTES  # packs in one row of a C tile
    stride = blocks * threads

    def rsrc(addr):
        return create_buffer_resource_from_addr(wave_uniform_i64(addr))

    # --- the barrier: straight-line pieces; the kernel body holds the branches ---
    def local_addr(w, rank, off):
        return fx.Int64(w.lsa_ptr(rank, 0)) + off

    arrival_bits = blocks.bit_length() - 1  # the counter's low bits: which arrival
    round_bits = 32 - arrival_bits  # the bits above: which round

    def arrive(w, rank, counter_off, barrier):
        """This block's arrival: the counter's value before it.

        Relaxed: the block's stores are complete before it arrives, and the
        publisher's release covers them (see the module docstring).
        """
        ptr = signal_ptr(local_addr(w, rank, counter_off) + fx.Int64(barrier * 4))
        return fx.Int32(atomic_add_u32(ptr, 1, ordering="monotonic"))

    def lane0(v):
        """Lane 0's ``v`` across the wave: thread 0's, in wave 0."""
        return fx.Int32(rocdl.readfirstlane(i32_type(), fx.Uint32(v)))

    def round_of(old):
        """The round an arrival completes; only its low ``round_bits`` count."""
        return (old >> arrival_bits) + fx.Int32(1)

    def publish(w, rank, signal_off, barrier, rnd):
        """The round's last block: write back, then tell every rank."""
        _fence("release")
        for p in range(ws):
            peer = fx.Int64(w.lsa_ptr(p, 0)) + signal_off
            signal_store_u32(
                signal_ptr(
                    peer
                    + fx.Int64(barrier * MAX_WORLD * 4)
                    + fx.Int64(rank) * fx.Int64(4)
                ),
                rnd,
            )

    def await_peer(w, rank, signal_off, barrier, rnd, tid):
        ptr = signal_ptr(
            local_addr(w, rank, signal_off)
            + fx.Int64(barrier * MAX_WORLD * 4)
            + fx.Int64(tid) * fx.Int64(4)
        )
        _spin_until_sys(ptr, rnd, round_bits)

    def acquire():
        _fence("acquire")

    def drain():
        rocdl.s_wait_storecnt(0)

    # --- stage 2: one pack of one owned tile, summed over the slots, stored everywhere ---
    def slot_rsrcs(w, rank, stage_off, slot_bytes):
        return [
            rsrc(local_addr(w, rank, stage_off + fx.Int64(s) * slot_bytes))
            for s in range(ws)
        ]

    def out_rsrcs(w, rank, out_off):
        # this rank first, then the others in turn, so the ranks' stores spread out
        return [
            rsrc(fx.Int64(w.lsa_ptr((rank + i) % ws, 0)) + out_off) for i in range(ws)
        ]

    def unpack(rs, off):
        raw = fx.Vector(buffer_load(rs, off, vec_width=4, dtype=i32_type()))
        return raw.bitcast(fx.BFloat16).to(fx.Float32)

    def reduce_pack(slots, outs, rank, pk):
        pk = fx.Int32(pk)
        tile = pk // pk_tile
        q = pk - tile * pk_tile
        row = q // pk_row
        c8 = q - row * pk_row
        tm = tile // tiles_per_owner
        group = tile - tm * tiles_per_owner
        y = group * ws + ((rank - tm - group) % ws + ws) % ws  # layout.column_tile
        out_word = ((tm * tile_m + row) * n + y * tile_n + c8 * 8) // 2
        acc = unpack(slots[0], pk * PACK_WORDS)
        for s in range(1, ws):
            acc = acc + unpack(slots[s], pk * PACK_WORDS)
        v = acc.to(fx.BFloat16).bitcast(fx.Int32)
        for o in outs:
            buffer_store(v, o, out_word)

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def k_tail(
        win: Int64,
        rank: Int32,
        m: Int32,
        stage_off: Int64,
        slot_bytes: Int64,
        out_off: Int64,
        counter_off: Int64,
        signal_off: Int64,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        gtid = bid * threads + tid

        # barrier 0: every rank's GEMM stores have landed. This GPU's GEMM ended
        # before the kernel began, so the first block to arrive publishes.
        old0 = fx.Int32(0)
        if tid == 0:
            old0 = arrive(w, rank, counter_off, 0)
        old0 = lane0(old0)
        rnd0 = round_of(old0)
        if ((old0 & (blocks - 1)) == 0) & (tid == 0):
            publish(w, rank, signal_off, 0, rnd0)
        if tid < ws:
            await_peer(w, rank, signal_off, 0, rnd0, tid)
        if tid < WAVE:
            acquire()
        fgpu.barrier()

        # stage 2
        slots = slot_rsrcs(w, rank, stage_off, slot_bytes)
        outs = out_rsrcs(w, rank, out_off)
        total = m * (n // ws // 8)
        for pk in range(gtid, total, stride):
            reduce_pack(slots, outs, rank, pk)

        # barrier 1: every rank's stage-2 stores have landed
        drain()
        fgpu.barrier()
        old1 = fx.Int32(0)
        if tid == 0:
            old1 = arrive(w, rank, counter_off, 1)
        old1 = lane0(old1)
        rnd1 = round_of(old1)
        if ((old1 & (blocks - 1)) == (blocks - 1)) & (tid == 0):
            publish(w, rank, signal_off, 1, rnd1)
        if tid < ws:
            await_peer(w, rank, signal_off, 1, rnd1, tid)
        if tid < WAVE:
            acquire()
        fgpu.barrier()

    @flyc.jit
    def run(
        win: Int64,
        rank: Int32,
        m: Int32,
        stage_off: Int64,
        slot_bytes: Int64,
        out_off: Int64,
        counter_off: Int64,
        signal_off: Int64,
        stream=fx.Stream(None),
    ):
        k_tail(
            win,
            rank,
            m,
            stage_off,
            slot_bytes,
            out_off,
            counter_off,
            signal_off,
        ).launch(grid=(blocks, 1, 1), block=[threads, 1, 1], stream=stream)

    return run
