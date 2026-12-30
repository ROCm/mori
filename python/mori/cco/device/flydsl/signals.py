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
"""u32 signal slots for FlyDSL kernels, access and wait, on FlyDSL 0.2.x through 0.5.x.

Peer-visible flags (a slot a peer writes and we spin on, or one we publish) and
rank-private counters, addressed by a raw i64 device address. Shared by
``mori.ops`` and the cco examples, so none of them depends on another.

These are **atomic**, not plain buffer accesses with a cache modifier, for two
independent reasons -- both found by reading the emitted ISA:

1. A ``rocdl.raw.ptr.buffer.load`` is side-effect-free, so the spin loop that
   reloads it was dead-code-eliminated outright: the barrier compiled down to
   a signal store and nothing else. An atomic is never removed.
2. The syncscope tells the AMDGPU backend which cache levels to bypass, so we
   stop hand-encoding ``aux`` bits whose meaning changes between CDNA3 and
   CDNA4 (see the CM_* note in :mod:`mori.cco.device.flydsl.buffer`).

Scopes mirror aiter's start_sync/end_sync: publish at **system** scope (the
store must cross xGMI), poll at **agent** scope (we only read our own HBM).
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm_d
from flydsl._mlir.dialects import scf

from .buffer import _dtype

_SYSTEM_SCOPE = ""  # LLVM AMDGPU: the empty syncscope is system-wide
_AGENT_SCOPE = "agent"

#: AMDGPU's LLVM address space for global memory. `fx.to_llvm_ptr` would
#: resolve this from the active backend, but it does not exist before flydsl
#: 0.3, and 0.2.x is still supported (nightly.yml's flydsl-compat job).
#: `llvm.inttoptr` is identical in both -- same signature, same dialect module
#: -- so going straight to an `!llvm.ptr` keeps one code path instead of a
#: version probe.
_GLOBAL_LLVM_AS = 1
_LLVM_GLOBAL_PTR = f"!llvm.ptr<{_GLOBAL_LLVM_AS}>"


def signal_ptr(addr_i64):
    """Raw i64 device address -> ``!llvm.ptr`` over one u32 signal slot.

    The llvm dialect ops below (atomic store/load/cmpxchg) need a lowered
    ``!llvm.ptr``, not the ``!fly.ptr`` that ``fly``'s own ``inttoptr`` yields.
    """
    return _llvm_d.inttoptr(
        ir.Type.parse(_LLVM_GLOBAL_PTR), fx.Int64(addr_i64).ir_value()
    )


def signal_store_u32(ptr, value):
    _llvm_d.store(
        fx.Int32(value).ir_value(),
        ptr,
        alignment=4,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope=_SYSTEM_SCOPE,
    )


def signal_load_u32(ptr):
    return _llvm_d.load(
        _dtype("i32"),
        ptr,
        alignment=4,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope=_AGENT_SCOPE,
    )


# For a slot only this rank reads and writes (a per-block flag, an epoch): no
# atomic and no scope needed, and making it atomic serialises every lane on one
# address. ``volatile`` is still required so the load is not hoisted above the
# barrier that publishes the previous value.
def local_load_u32(ptr):
    return _llvm_d.load(_dtype("i32"), ptr, alignment=4, volatile_=True)


def local_store_u32(ptr, value):
    _llvm_d.store(fx.Int32(value).ir_value(), ptr, alignment=4, volatile_=True)


def i32_type():
    return _dtype("i32")


#: How long a wait sees its signals stand still before it kicks a queue, and then
#: between kicks: CCO_SDMA_KICK_TICKS, 1 ms of the 100 MHz steady counter, the
#: drain's threshold (``ccoSdmaDrainQueue``).
KICK_TICKS = 100_000


def _steady_clock():
    """The 100 MHz steady counter (``s_memrealtime`` on gfx9), as the drain reads it."""
    i64 = ir.IntegerType.get_signless(64)
    return fx.Int64(_llvm_d.call_intrinsic(i64, "llvm.readsteadycounter", [], [], []))


def spin_reach(
    rsrcs, flags, *, kick, rank, world_size, kicker=True, kick_ticks=KICK_TICKS
):
    """Block until the u32 at every ``rsrcs[i]`` has reached ``flags[i]``.

    For signal totals, which run on: compared as
    ``(int32)(cur - flag) < 0``, so it holds across the wrap at 2^32, where a
    plain unsigned ``cur < flag`` passes at once while ``flag`` has wrapped and
    ``cur`` has not, or waits for good once ``cur`` has wrapped past it.
    ``>=`` rather than ``==`` so an increment can never be missed. One loop polls
    them all, so it has one place to kick from.

    Where ``kicker`` holds, once none of the values has moved for
    ``kick_ticks``, and every ``kick_ticks`` after that, ``kick(dest)`` emits the
    kick of this rank's queue to ``dest``, each of its peers in turn, as
    ``ccoSdmaDrainQueue`` re-rings a queue that stops draining. Values already
    there read no clock; each poll after that reads it once.
    """
    if not rsrcs:
        return
    i32, i64 = i32_type(), ir.IntegerType.get_signless(64)
    # Carried: the values' sum at the last poll, when it last moved (0 before
    # the first poll, which starts the clock) and the kicks so far.
    loop = scf.WhileOp(
        [i32, i32, i64, i32],
        [fx.Int32(0).ir_value(), fx.Int64(0).ir_value(), fx.Int32(0).ir_value()],
    )
    cond = ir.Block.create_at_start(loop.before, [i32, i64, i32])
    body = ir.Block.create_at_start(loop.after, [i32, i32, i64, i32])
    with ir.InsertionPoint(cond):
        behind, total = None, None
        for rsrc, flag in zip(rsrcs, flags):
            cur = fx.Int32(signal_load_u32(rsrc))
            late = (cur - fx.Int32(flag)) < fx.Int32(0)
            behind = late if behind is None else behind | late
            total = cur if total is None else total + cur
        scf.ConditionOp(behind.ir_value(), [total.ir_value(), *list(cond.arguments)])
    with ir.InsertionPoint(body):
        total, seen = fx.Int32(body.arguments[0]), fx.Int32(body.arguments[1])
        since, nth = fx.Int64(body.arguments[2]), fx.Int32(body.arguments[3])
        now = _steady_clock()
        moved = (total != seen) | (since == fx.Int64(0))
        since = moved.select(now, since)
        stalled = ((now - since) > fx.Int64(kick_ticks)) & kicker
        kick_if = scf.IfOp(stalled.ir_value())
        with ir.InsertionPoint(kick_if.then_block):
            step = (nth & fx.Int32(0x7FFFFFFF)) % fx.Int32(world_size - 1)
            kick((fx.Int32(rank + 1) + step) % fx.Int32(world_size))
            scf.YieldOp([])
        since = stalled.select(now, since)
        nth = stalled.select(nth + fx.Int32(1), nth)
        scf.YieldOp([total.ir_value(), since.ir_value(), nth.ir_value()])


__all__ = [
    "signal_ptr",
    "signal_store_u32",
    "signal_load_u32",
    "local_load_u32",
    "local_store_u32",
    "i32_type",
    "KICK_TICKS",
    "spin_reach",
]
