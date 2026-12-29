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
# reproduced here unchanged as the upstream attribution; the MIT grant above is
# mori's, and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (c) 2025 FlyDSL Project Contributors

"""Vendored from aiter ``aiter/ops/flydsl/kernels/communication_ops_utils.py`` at bc55ab2cc and, for the small-path
kernel, 66f3ad1ee5: only the definitions the MegaMoE operator uses. mori does not depend on aiter, so they are copied
rather than imported.

mori's: ``traced``, ``load_i64_global``, ``load_i64_global_agent``, ``spin_until_ge_i64_agent``,
``spin_until_ge_i64_system``, ``store_i64_global``, ``store_i64_global_system_monotonic``, and the signed differences of
``spin_until_ge_i32_system`` / ``_agent``.
"""

from __future__ import annotations
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import rocdl
from flydsl.expr.rocdl import readfirstlane
from flydsl.expr.typing import T


def _to_ptr_global(v, dtype=fx.Int32, alignment=4):
    """Cast an integer address to an aligned global FlyDSL pointer."""
    ptr_type = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_type, fx.Int64(v))


def _to_ptr_shared(v):
    """Cast an integer address to an aligned shared i32 pointer."""
    ptr_type = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 4)
    return fx.inttoptr(ptr_type, fx.Int64(v))


_to_ptr_lds = _to_ptr_shared


def atomic_add_lds(addr_i64, val):
    """Workgroup-scope LDS fetch-and-add at ``addr_i64``; returns the old value.

    ``addr_i64`` is a raw LDS byte address (``ptrtoint`` of a SharedAllocator
    pointer), not a global one: the block-local counters this serves are hit by
    every lane of every warp in the block, which in global memory would cost a
    device-scope atomic per route.
    """
    return fx.atomic_add(_to_ptr_lds(addr_i64), fx.Int32(val), syncscope="workgroup")


def load_i32_lds(addr_i64):
    """Plain i32 load from a raw LDS byte address."""
    return fx.ptr_load(_to_ptr_lds(addr_i64))


def store_i32_lds(addr_i64, val):
    """Plain i32 store to a raw LDS byte address."""
    fx.ptr_store(fx.Int32(val), _to_ptr_lds(addr_i64))


def load_i32_acquire(addr_i64):
    """Volatile monotonic i32 load suitable for a spin-wait."""
    return fx.generic_load(
        _to_ptr_global(addr_i64),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="one-as",
    )


def load_i32_global_system(addr_i64, *, acquire=False):
    """Volatile i32 load with system visibility for a spin-wait."""
    return fx.generic_load(
        _to_ptr_global(addr_i64),
        volatile=True,
        memory_order=(
            fx.AtomicOrdering.Acquire if acquire else fx.AtomicOrdering.Monotonic
        ),
        syncscope=fx.rocdl.SyncScope.OneAs,
    )


def load_i32_global_agent(addr_i64):
    """Volatile monotonic i32 load with agent-one-as visibility."""
    return fx.generic_load(
        _to_ptr_global(addr_i64),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


def load_i64_acquire(addr_i64):
    """Volatile monotonic i64 load suitable for a spin-wait."""
    return fx.generic_load(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="one-as",
    )


@flyc.jit
def spin_until_ge_i32_system(addr_i64, val, *, acquire=False, sleep=True):
    """Spin on a system-visible i32 flag until it reaches ``val``. Compared as a signed difference, so a running
    total keeps working across the i32 wrap."""
    cur = fx.Int32(load_i32_global_system(addr_i64, acquire=acquire))
    while (cur - fx.Int32(val)) < fx.Int32(0):
        if fx.const_expr(sleep):
            fx.rocdl.s_sleep(1)
        cur = fx.Int32(load_i32_global_system(addr_i64, acquire=acquire))
    return cur


@flyc.jit
def spin_until_ge_i32_agent(addr_i64, val, *, sleep=True):
    """Spin on an agent-visible i32 flag until it reaches ``val``. Compared as a signed difference, so a running
    total keeps working across the i32 wrap."""
    cur = fx.Int32(load_i32_global_agent(addr_i64))
    while (cur - fx.Int32(val)) < fx.Int32(0):
        if fx.const_expr(sleep):
            fx.rocdl.s_sleep(1)
        cur = fx.Int32(load_i32_global_agent(addr_i64))
    return cur


def store_i32_global_system_monotonic(addr_i64, val):
    """System-visible monotonic store to a global i32 address."""
    fx.generic_store(
        _to_ptr_global(addr_i64),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.OneAs,
    )


def store_i64_global_system_monotonic(addr_i64, val):
    """System-visible monotonic store to a global i64 address (written through)."""
    fx.generic_store(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        fx.Int64(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.OneAs,
    )


def store_i32_global_system_release(addr_i64, val):
    """System-visible release store to a global i32 address."""
    fx.generic_store(
        _to_ptr_global(addr_i64),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Release,
        syncscope=fx.rocdl.SyncScope.OneAs,
    )


def fence_acquire(syncscope):
    """Emit an acquire fence for the selected AMDGPU memory scope."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope=syncscope)


def fence_release(syncscope):
    """Emit a release fence for the selected AMDGPU memory scope."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope=syncscope)


def fence_system_acquire():
    """System-scope acquire fence."""
    fence_acquire(fx.rocdl.SyncScope.OneAs)


def fence_system_release():
    """System-scope release fence."""
    fence_release(fx.rocdl.SyncScope.OneAs)


def fence_agent_acquire():
    """Agent-scope acquire fence."""
    fence_acquire(fx.rocdl.SyncScope.AgentOneAs)


def fence_agent_release():
    """Agent-scope release fence."""
    fence_release(fx.rocdl.SyncScope.AgentOneAs)


def atomic_add_global_at(addr_i64, val, syncscope="one-as"):
    """Monotonic global fetch-add with configurable agent/system visibility."""
    dtype = (
        fx.Int32
        if isinstance(val, int)
        else fx.Int64 if fx.as_ir_value(val).type == T.i64 else fx.Int32
    )
    ptr = _to_ptr_global(addr_i64, dtype, dtype.width // 8)
    return fx.atomic_add(ptr, dtype(val), syncscope=syncscope)


def atomic_add_agent(addr_i64, val):
    """Agent-scope monotonic global fetch-and-add."""
    return atomic_add_global_at(addr_i64, val, syncscope=fx.rocdl.SyncScope.Agent)


def atomic_add_system(addr_i64, val):
    """System-scope monotonic global fetch-and-add."""
    return atomic_add_global_at(addr_i64, val)


def traced(fn):
    """Run FlyDSL's AST rewriting over a helper that kernel bodies call.

    ``@flyc.kernel`` and ``@flyc.jit`` apply this same transform to their own
    source but do not recurse into callees, so a helper that wants ``if`` /
    ``while`` over traced values (rather than a host-side truthiness test) has
    to opt in.
    """
    return ASTRewriter.transform(fn)


def load_i64_global_agent(addr_i64):
    """Volatile monotonic i64 load with agent-one-as visibility: misses L1, the XCD's L2 may serve it."""
    return fx.Int64(
        fx.generic_load(
            _to_ptr_global(addr_i64, fx.Int64, 8),
            volatile=True,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=fx.rocdl.SyncScope.AgentOneAs,
        )
    )


@flyc.jit
def spin_until_ge_i64_agent(addr_i64, val, *, sleep=True):
    """Spin on an agent-visible i64 counter until it reaches ``val`` (64-bit: never wraps in practice)."""
    cur = fx.Int64(load_i64_global_agent(addr_i64))
    while cur < fx.Int64(val):
        if fx.const_expr(sleep):
            fx.rocdl.s_sleep(1)
        cur = fx.Int64(load_i64_global_agent(addr_i64))
    return cur


def load_i64_global(addr_i64):
    """Plain i64 load."""
    return fx.Int64(fx.ptr_load(_to_ptr_global(addr_i64, fx.Int64, 8)))


def store_i64_global(addr_i64, val):
    """Plain i64 store."""
    fx.ptr_store(fx.Int64(val), _to_ptr_global(addr_i64, fx.Int64, 8))


@flyc.jit
def spin_until_ge_i64_system(addr_i64, val):
    """Spin on a system-visible i64 word until it reaches ``val``; returns it. The polls are monotonic (so is
    ``load_i64_acquire``, for all its name): what the word announces must be loaded past the caches.
    """
    cur = fx.Int64(load_i64_acquire(addr_i64))
    while cur < fx.Int64(val):
        fx.rocdl.s_sleep(1)
        cur = fx.Int64(load_i64_acquire(addr_i64))
    return cur


def wait_lds_wave():
    """``s_waitcnt lgkmcnt(0)``: this wave's LDS accesses are done. A workgroup barrier would be
    wrong where the waves of a block work on their own tokens."""
    rocdl.s_waitcnt(lgkmcnt=0)


def memrealtime():
    """Read the AMD 100 MHz device timer for bounded diagnostics."""
    # FlyDSL has no timer API; this intrinsic emits s_memrealtime in the ISA.
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def wave_uniform_i64(addr):
    v = fx.Uint64(addr)
    # FlyDSL has no typed broadcast API; prior ISA uses v_readfirstlane_b32.
    lo = readfirstlane(T.i32, fx.Uint32(v))  # low 32 bits
    # FlyDSL has no typed broadcast API; prior ISA uses v_readfirstlane_b32.
    hi = readfirstlane(T.i32, fx.Uint32(v >> 32))  # high 32 bits (unsigned shift)
    return (fx.Uint64(hi) << 32) | fx.Uint64(lo)


def _device_trap():
    # s_trap 2 is what llvm.trap lowers to on AMDGPU; it aborts the dispatch.
    llvm.InlineAsmOp(None, [], "s_trap 2", "", has_side_effects=True)


@flyc.jit
def spin_until_shifted_eq_i64(addr_i64, val, *, shift):
    """Spin until an i64 flag shifted right by ``shift`` equals ``val``; returns the flag.

    Unlike a ``>=`` wait it stays correct when the generation in the high bits wraps.
    """
    cur = fx.Int64(load_i64_acquire(addr_i64))
    while (cur >> fx.Int64(shift)) != fx.Int64(val):
        cur = fx.Int64(load_i64_acquire(addr_i64))
    return cur


@flyc.jit
def spin_until_eq_i32(addr_i64, val):
    """Spin until an i32 flag equals ``val``."""
    cur = fx.Int32(load_i32_acquire(addr_i64))
    while cur != fx.Int32(val):
        cur = fx.Int32(load_i32_acquire(addr_i64))
    return cur


@flyc.jit
def spin_from_until_eq_i32(addr_i64, val, cur):
    """spin_until_eq_i32 from a first read ``cur`` of the flag issued earlier."""
    while cur != fx.Int32(val):
        cur = fx.Int32(load_i32_acquire(addr_i64))
    return cur


def wait_i32_until_equals(addr_i64, expected):
    """Compatibility wrapper for the historical MegaMoE wait helper."""
    spin_until_eq_i32(addr_i64, expected)


# FlyDSL has no wrapper for the two instructions below.
def hw_xcc_id():
    """Wave-uniform XCC (die) index of the executing wave."""
    return fx.Int32(
        llvm.InlineAsmOp(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)",
            "=s",
            has_side_effects=True,
        ).result
    )


def invalidate_l1():
    """Invalidate this CU's vector L1 only (the XCD's L2 is untouched)."""
    llvm.InlineAsmOp(
        None, [], "buffer_inv sc0\ns_waitcnt vmcnt(0)", "", has_side_effects=True
    )


def store_i32_global_agent_release(addr_i64, val):
    """Agent-one-as release store to a global i32 address."""
    fx.generic_store(
        _to_ptr_global(addr_i64),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Release,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )
