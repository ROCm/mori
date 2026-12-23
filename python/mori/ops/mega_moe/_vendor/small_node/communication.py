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
# reproduced here as the upstream attribution; the MIT grant above is
# mori's, and does not restate or replace it.
#
#     SPDX-License-Identifier: MIT
#
# Modified from aiter 095b681f9 aiter/ops/flydsl/kernels/mega_moe_internode/communication.py:
# the helpers the internode legs use, device code unchanged (66f3ad1ee's copy is the same).
"""System- and agent-scope loads, stores and spins of the internode legs."""

from __future__ import annotations

import flydsl.compiler as flyc
from flydsl import expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm_d
from flydsl._mlir.dialects import rocdl as _mlir_rocdl

from ..small.comm_ops import fence_system_release

__all__ = [
    "fence_system_release",
    "load_i64_global_agent_relaxed",
    "load_i64_global_system",
    "load_i64_global_system_relaxed",
    "spin_until_ge_i64_sleep_relaxed",
    "spin_until_ge_i64_system_rx",
    "store_i64_global_relaxed",
    "store_i64_global_system_relaxed",
]


def ccqe_tag() -> str:
    """``_ccqe`` when MORI makes this host's ionic CQs collapsed: a kernel that inlines a CQ poll is cached by name."""
    from mori.jit.core import is_ccqe_enabled

    return "_ccqe" if is_ccqe_enabled() else ""


def _to_ptr_global(value):
    ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int64(value)))


def load_i64_global_system(addr_i64):
    """System-scope acquire i64 load (a peer- or NIC-written word and the data it publishes)."""
    return _llvm_d.LoadOp(
        ir.IntegerType.get_signless(64),
        _to_ptr_global(addr_i64),
        alignment=8,
        ordering=_llvm_d.AtomicOrdering.acquire,
        syncscope="one-as",
    ).result


def load_i64_global_system_relaxed(addr_i64):
    """System-scope monotonic i64 load: a poll without an L2 invalidate; the caller acquires once."""
    return _llvm_d.LoadOp(
        ir.IntegerType.get_signless(64),
        _to_ptr_global(addr_i64),
        alignment=8,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope="one-as",
    ).result


def load_i64_global_agent_relaxed(addr_i64):
    """Agent-scope monotonic i64 load (a local word, no extra RMW)."""
    return _llvm_d.LoadOp(
        ir.IntegerType.get_signless(64),
        _to_ptr_global(addr_i64),
        alignment=8,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    ).result


def store_i64_global_relaxed(addr_i64, value):
    """Plain i64 store, published by a later release of the same thread."""
    _llvm_d.StoreOp(
        value.ir_value(),
        _to_ptr_global(addr_i64),
        alignment=8,
    )


def store_i64_global_system_relaxed(addr_i64, value):
    """System-scope monotonic i64 store (no L2 writeback); the caller owns the ordering."""
    _llvm_d.StoreOp(
        value.ir_value(),
        _to_ptr_global(addr_i64),
        alignment=8,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope="one-as",
    )


@flyc.jit
def spin_until_ge_i64_system_rx(addr_i64, expected):
    """Relaxed system polls until the word reaches ``expected``, then one acquire load."""
    cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    while cur < fx.Int64(expected):
        cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    return fx.Int64(load_i64_global_system(addr_i64))


@flyc.jit
def spin_until_ge_i64_sleep_relaxed(addr_i64, expected, sleep):
    """Relaxed system polls with s_sleep until the word reaches ``expected``; no acquire on exit."""
    cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    while cur < fx.Int64(expected):
        _mlir_rocdl.s_sleep(sleep)
        cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    return cur
