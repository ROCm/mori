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
"""Device-code helpers the phases of the kernel share, and the row tiles' ready counters.

**Row tiles.** GEMM2 starts on the row tiles GEMM1 has finished, with no grid barrier between the two. A row tile is ``row_tile_m`` rows of one local expert, numbered as in ``gemm2_tables.RowTiles``. It is ready when every
GEMM1 tile over its rows is done: its counter counts them, and the one that completes it sets its ``done`` word.

* GEMM1 writes its rows and scales through to memory, so a retired store is visible to every XCD. After its stores have
  retired a workgroup adds the tile to its row tile's counter (agent atomic).
* GEMM2 takes tickets in row-tile order and spins on the row tile's ``done`` word with system-scope loads. Its rows are
  first read after that, so no stale line of them can be in this XCD's L2 and no acquire is needed.

State (int32 words at a fixed address, zeroed by ``fused`` at the end of a call), ``n`` row tiles at most:
``[counters: n][head | 63 pad][done: n]``; ``head``: GEMM2's ticket counter.
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith as fxa
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import T

from ._vendor import comm_ops
from ._vendor.waveops import _wave_inclusive_scan_i32

#: threads and waves of a workgroup
THREADS, WAVES = 512, 8
#: buffer cache modifier sc0 | sc1. On a store: written through to memory, so a retired store is visible to a copy engine
#: and to the other XCDs; on a load: from memory, past L1 and L2
WRITE_THROUGH = FROM_MEMORY = 1 | 16

BAR_STRIDE = 32  # ints a tree_barrier counter takes: one 128 B cache line
BAR_GROUP = 32  # blocks per tree_barrier group


def align(n: int, to: int) -> int:
    return (n + to - 1) // to * to


def bar_groups(nblocks: int) -> int:
    """``tree_barrier``'s groups for ``nblocks`` blocks; its counters take ``bar_groups + 1`` lines."""
    return (nblocks + BAR_GROUP - 1) // BAR_GROUP


@comm_ops.traced
def tree_barrier(
    bar_addr, nblocks, tid, bid, *, release=False, acquire=False, wait=True
):
    """All blocks of the grid meet, over two levels of agent atomics.

    The last block of a group bumps the top counter, which everyone polls. The counters are 64-bit and never reset: a
    group's counter advances by its size a launch, so the launch number is ``old // size``. ``release``: write this XCD's
    L2 back first (True, or an i1: whether this block stored plainly); only plain stores need it, not atomics or
    written-through ones. ``acquire``: invalidate it after. ``wait`` False: arrive only.
    """
    group = bid // fx.Int32(BAR_GROUP)
    n_groups = (nblocks + fx.Int32(BAR_GROUP - 1)) // fx.Int32(BAR_GROUP)
    size = nblocks - group * fx.Int32(BAR_GROUP)
    size = (size < fx.Int32(BAR_GROUP)).select(size, fx.Int32(BAR_GROUP))
    rocdl.s_waitcnt(0)
    fx.barrier()
    if tid == fx.Int32(0):
        if const_expr(release is True):
            comm_ops.fence_agent_release()
        elif const_expr(release is not False):
            if release:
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


def uniform_i32(v):
    """``v``, the same in every lane, in an SGPR."""
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))


def uniform_i64(v):
    """``v``, the same in every lane, in SGPRs."""
    v = fx.Int64(v)
    lo = uniform_i32(fx.Int32(v & fx.Int64(0xFFFFFFFF)))
    hi = uniform_i32(fx.Int32(v >> fx.Int64(32)))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def lane_value(v, lane):
    """Lane ``lane``'s ``v`` in every lane; ``lane`` the same in every lane."""
    return uniform_i32(rocdl.ds_bpermute(T.i32, fx.Int32(lane) * fx.Int32(4), v))


def row_scan_i32(value):
    """Inclusive sum over a wave's 64 lanes from DPP moves alone (no lane masks for LLVM to keep in SGPRs)."""
    zero = fx.Int32(0).ir_value()
    # row_shr 1, 2, 4, 8, then lane 15 into rows 1 and 3, then lane 31 into rows 2 and 3
    steps = [(0x110 + s, 0xF) for s in (1, 2, 4, 8)] + [(0x142, 0xA), (0x143, 0xC)]
    for ctrl, rows in steps:
        dpp = rocdl.update_dpp(T.i32, zero, value.ir_value(), ctrl, rows, 0xF, False)
        value = value + fx.Int32(dpp)
    return value


def dpp_mov(v_i32, ctrl):
    """The i32 of the lane DPP ``ctrl`` picks in the 16-lane row (every source lane exists: ``old`` undef, all masks set,
    which lets LLVM fold it into its user)."""
    return fx.Int32(
        rocdl.update_dpp(
            T.i32,
            llvm.mlir_undef(T.i32),
            fx.Int32(v_i32).ir_value(),
            ctrl,
            0xF,
            0xF,
            True,
        )
    )


def maxnum(a, b):
    """The larger of two absolute values; a NaN is dropped, so it does not enter its group's scale."""
    return fx.Float32(
        fxa.maxnumf(a, b, fastmath=ir.Attribute.parse("#arith.fastmath<nnan>"))
    )


def quad_max(v):
    """The :func:`maxnum` of ``v`` over the lane's group of four."""
    for ctrl in (0xB1, 0x4E):  # quad_perm [1,0,3,2], [2,3,0,1]
        v = maxnum(v, dpp_mov(v.bitcast(fx.Int32), ctrl).bitcast(fx.Float32))
    return v


def _opaque(v, ty, kind):
    """``v`` through an identity LLVM cannot see through, in a register of ``kind``: "v" or "s" (uniform)."""
    return llvm.inline_asm(
        ty, [v.ir_value()], "; $0", f"={kind},0", has_side_effects=True
    )


def opaque_i32(v):
    """``v`` as a value of its own at this place. What is built on a plain lane id is hoisted out of the tile loops, spilled
    and reloaded, and a reload waits for every load and store in flight."""
    return fx.Int32(_opaque(fx.Int32(v), T.i32, "v"))


def opaque_uniform(v):
    """:func:`opaque_i32` for a wave-uniform i32 or i64."""
    is_i64 = isinstance(v, fx.Int64)
    return type(v)(_opaque(v, T.i64 if is_i64 else T.i32, "s"))


def lane_ids():
    """(thread, lane, wave, row group, column group) of a workgroup of 2 x 4 waves, opaque."""
    tid = opaque_i32(fx.thread_idx.x)
    wave = tid // fx.Int32(64)
    return tid, tid % fx.Int32(64), wave, wave // fx.Int32(4), wave % fx.Int32(4)


@comm_ops.traced
def put_end_signal(sdma, win, peer, pad, q, lane, *, ring=True):
    """Lane 0: an ATOMIC behind every packet on queue ``q`` to ``peer``; once they have all landed it adds 1 to the peer's
    ``signal_slot(my rank, q)``. It rides on a 4-byte copy into the window's ``pad``, which nobody reads. ``ring`` False:
    ``commit`` rings the doorbell."""
    import mori.cco.device.flydsl as cco

    if lane == fx.Int32(0):
        sdma.put(
            peer,
            win,
            fx.Int64(pad),
            win,
            fx.Int64(pad),
            fx.Int64(4),
            q,
            coop=cco.CoopScope.THREAD,
            local_signal=False,
            remote_signal=True,
            aggregate=not ring,
        )


def memrealtime():
    """The 100 MHz clock. (Inline asm: two reads of the intrinsic are merged.)"""
    return fx.Int64(
        llvm.InlineAsmOp(
            T.i64,
            [],
            "s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
            "=s",
            has_side_effects=True,
        ).res
    )


# --- row tiles --------------------------------------------------------------------------------------


#: LDS words of :func:`store_table`
TABLE_WORDS = 192


def max_row_tiles(rows: int, experts: int, row_tile_m: int) -> int:
    """The most row tiles of ``rows`` rows: every expert's rows are padded to a row tile."""
    return (rows + row_tile_m - 1) // row_tile_m + experts + 1


def state_words(n: int) -> int:
    return 2 * n + 64


def off_head(n: int) -> int:
    return n


def off_done(n: int) -> int:
    return n + 64


def word_addr(base, word):
    """Address of int32 word ``word`` past ``base``."""
    return fx.Int64(base) + fx.Int64(word) * fx.Int64(4)


def state_add(state, word, v):
    """Agent-scope fetch-and-add on a state word."""
    return fx.Int32(comm_ops.atomic_add_agent(word_addr(state, word), fx.Int32(v)))


def state_load(state, word):
    """System-scope load of a state word (a spin's read)."""
    return fx.Int32(comm_ops.load_i32_global_system(word_addr(state, word)))


# --- GEMM1's side: from an m-tile to its row tile -----------------------------------------------------------------


def _expert_tiles(ends, e, ok, *, tile_m, row_tile_m):
    """(first m-tile, m-tiles, row tiles) of local expert ``e`` (nothing unless ``ok``); ``ends``: the address of the
    layout's ``expert_tile_end``."""
    li = ok.select(e, fx.Int32(0))
    lp = (li > fx.Int32(0)).select(li - fx.Int32(1), fx.Int32(0))
    end = fx.Int32(comm_ops.load_i32_global_system(word_addr(ends, li)))
    first = (ok & (e > fx.Int32(0))).select(
        fx.Int32(comm_ops.load_i32_global_system(word_addr(ends, lp))), fx.Int32(0)
    )
    tiles = ok.select(end - first, fx.Int32(0))
    row_tiles = (tiles * fx.Int32(tile_m) + fx.Int32(row_tile_m - 1)) >> fx.Int32(
        row_tile_m.bit_length() - 1
    )
    return first, tiles, row_tiles


def store_table(ends, lane, lds, *, experts, tile_m, row_tile_m):
    """One wave, after the layout: every local expert's first m-tile, m-tiles and first row tile, into ``TABLE_WORDS``
    words at LDS address ``lds``: words e, 64 + e, 128 + e; from 65 experts on in 16 bits each, word e = first m-tile |
    m-tiles << 16 and word 128 + l = first row tiles of experts l | 64 + l << 16."""
    kw = dict(tile_m=tile_m, row_tile_m=row_tile_m)
    if experts <= 64:
        first, tiles, row_tiles = _expert_tiles(
            ends, lane, lane < fx.Int32(experts), **kw
        )
        cum = _wave_inclusive_scan_i32(row_tiles, lane)
        comm_ops.store_i32_lds(word_addr(lds, lane), first)
        comm_ops.store_i32_lds(word_addr(lds, fx.Int32(64) + lane), tiles)
        comm_ops.store_i32_lds(word_addr(lds, fx.Int32(128) + lane), cum - row_tiles)
        return
    # lane l: experts l and 64 + l, the scan carried from the first to the second
    carry, first_row_tile = fx.Int32(0), []
    for c in range(2):
        e = lane + fx.Int32(64 * c)
        first, tiles, row_tiles = _expert_tiles(ends, e, e < fx.Int32(experts), **kw)
        cum = _wave_inclusive_scan_i32(row_tiles, lane) + carry
        comm_ops.store_i32_lds(word_addr(lds, e), first | (tiles << fx.Int32(16)))
        first_row_tile.append(cum - row_tiles)
        carry = lane_value(cum, 63)
    comm_ops.store_i32_lds(
        word_addr(lds, fx.Int32(128) + lane),
        first_row_tile[0] | (first_row_tile[1] << fx.Int32(16)),
    )


def row_tile_of(m_tile, expert, lds, *, experts, tile_m, row_tile_m, n_tiles):
    """(the row tile of local expert ``expert``'s m-tile ``m_tile``, the GEMM1 tiles that complete it), from
    :func:`store_table`'s words; ``n_tiles``: GEMM1 tiles an m-tile."""

    def word(i):
        return fx.Int32(comm_ops.load_i32_lds(word_addr(lds, i)))

    if experts <= 64:
        first = word(expert)
        tiles = word(fx.Int32(64) + expert)
        first_row_tile = word(fx.Int32(128) + expert)
    else:
        w = word(expert)
        first, tiles = w & fx.Int32(0xFFFF), w.shrui(fx.Int32(16))
        w = word(fx.Int32(128) + (expert & fx.Int32(63)))
        first_row_tile = (expert < fx.Int32(64)).select(
            w & fx.Int32(0xFFFF), w.shrui(fx.Int32(16))
        )
    g = row_tile_m // tile_m
    at = (m_tile - first) // fx.Int32(g)
    left = tiles - at * fx.Int32(g)
    n_m = (left < fx.Int32(g)).select(left, fx.Int32(g))
    return first_row_tile + at, n_m * fx.Int32(n_tiles)
