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
"""Device-code helpers the phases of the kernel share."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith as fxa
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import T

from ._vendor import comm_ops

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
