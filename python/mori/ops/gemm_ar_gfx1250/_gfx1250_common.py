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
# Parts of this file are vendored from aiter, where they carry the notice below.
# It is reproduced here as the upstream attribution; the MIT grant above is
# mori's, and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (c) 2026 FlyDSL Project Contributors
#     Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""The pieces of aiter's gfx1250 GEMM support that ``_gemm.py`` uses.

From ``aiter/ops/flydsl/kernels/gemm_common_gfx1250.py``: ``make_lds_copy_ops``,
``pipeline_fence_signal`` and ``pipeline_fence_wait``, unchanged. From
``gfx1250_cluster.py``: ``compute_mcast_masks``, unchanged. From
``kernels_common.py``: ``format_kernel_name``, unchanged.

``workgroup_barrier`` and ``pipeline_fence`` are **not** upstream's. Upstream's
are ``gpu.barrier()``, which lowers with a workgroup-scope release fence, and on
gfx1250 that fence waits for every outstanding store of the wave. The fused
GEMM's epilogue leaves remote stores in flight on purpose, so every barrier would
wait for them. Its workgroups only meet over LDS -- A and B arrive by TDM, with
explicit tensor-counter waits before each barrier -- so the barriers here order
LDS and nothing else: ``s_wait_dscnt 0`` and the split ``s_barrier``.
"""

from __future__ import annotations

import os

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.meta import dsl_loc_tracing
from flydsl.expr.rocdl import cluster, tdm_ops

#: LDS one gfx1250 workgroup may allocate.
LDS_CAPACITY_BYTES = 327680

#: Kernel-argument preloading hints of the compute-bound GEMM (upstream's
#: defaults). ``MORI_FLYDSL_KERNARG_PRELOAD=0`` turns preloading off.
KERNARG_PRELOAD = bool(int(os.environ.get("MORI_FLYDSL_KERNARG_PRELOAD", "1")))
KERNARG_PRELOAD_COUNT = int(os.environ.get("MORI_FLYDSL_KERNARG_PRELOAD_COUNT", "32"))

WGP_BARRIER_ID = -1


def format_kernel_name(name: str) -> str:
    """Sanitize a kernel symbol name for the amdhsa assembler (no hyphens)."""
    return name.replace("-", "_")


def make_lds_copy_ops(bits):
    """Create one reusable layout/copy atom and return its load/store callables."""
    assert bits in (32, 64, 128), f"bits must be 32/64/128, got {bits}"
    elem_count = bits // fx.Int32.width
    layout = fx.make_layout(elem_count, 1)
    atom = fx.make_copy_atom(fx.UniversalCopy(bits), fx.Int32)
    ptr_ty = fx.PointerType.get(
        elem_ty=fx.Int32.ir_type,
        address_space=fx.AddressSpace.Shared,
        alignment=bits // 8,
    )

    def _view(lds_base_idx, byte_offset):
        addr_i32 = fx.Int32(lds_base_idx) + fx.Int32(byte_offset)
        ptr = fx.inttoptr(ptr_ty, addr_i32)
        return fx.Tensor(fx.make_view(ptr, layout))

    def load(lds_base_idx, byte_offset):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        fx.copy(atom, _view(lds_base_idx, byte_offset), rmem)
        return rmem.load()

    def store(lds_base_idx, byte_offset, data):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        rmem.store(data)
        fx.copy(atom, rmem, _view(lds_base_idx, byte_offset))

    return load, store


def workgroup_barrier(use_cluster=False):
    """Barrier for LDS visibility only: this wave's LDS operations are complete,
    then the workgroup (and, with ``use_cluster``, the cluster) meets.

    No memory fence on global memory, so stores still in flight do not hold it.
    """
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(WGP_BARRIER_ID)
    rocdl.s_barrier_wait(WGP_BARRIER_ID)
    if use_cluster:
        cluster.cluster_signal_once_per_wg()
        cluster.cluster_wait()


def pipeline_fence(outstanding=0, use_cluster=False):
    """Fused READY+REUSE fence of the multi-buffer pipeline: wait until at most
    ``outstanding`` TDM transfers of this wave are in flight, then the LDS-only
    barrier."""
    tdm_ops.tensor_wait(outstanding)
    workgroup_barrier(use_cluster=use_cluster)


def pipeline_fence_signal(outstanding=0, use_cluster=False):
    """Signal the first half of a split pipeline fence."""
    tdm_ops.tensor_wait(outstanding)
    rocdl.s_barrier_signal(WGP_BARRIER_ID)
    if use_cluster:
        cluster.cluster_signal_once_per_wg()


def pipeline_fence_wait(use_cluster=False):
    """Wait for the second half of a split pipeline fence."""
    rocdl.s_barrier_wait(WGP_BARRIER_ID)
    if use_cluster:
        cluster.cluster_wait()


@dsl_loc_tracing
def compute_mcast_masks(local_x, local_y, cluster_m: int, cluster_n: int):
    """Compute MCAST workgroup_mask values for A and B matrices.

    Hardware flat WG index within a cluster uses X-inner ordering:

        flat_wg_id = wg_x + wg_y * nwg_x = local_x + local_y * cluster_m

    where cluster_dims = (cluster_m, cluster_n, 1), so nwg_x = cluster_m.

    A mask: WGs sharing the same M-tile row (same local_x, varying local_y).
        Bits: {local_x + ly * cluster_m : ly in 0..cluster_n-1}
    B mask: WGs sharing the same N-tile column (same local_y, varying local_x).
        Bits: {lx + local_y * cluster_m : lx in 0..cluster_m-1}

    Returns (a_mask, b_mask) as MLIR i32 values for the TDM workgroup_mask.
    """
    local_x_i32 = fx.Int32(local_x)
    local_y_i32 = fx.Int32(local_y)

    # A mask: pattern has bits at strides of cluster_m, shifted by local_x.
    a_pattern_val = 0
    for ly in range(cluster_n):
        a_pattern_val |= 1 << (ly * cluster_m)
    a_mask = fx.Int32(a_pattern_val) << local_x_i32

    # B mask: cluster_m contiguous low bits, shifted by local_y * cluster_m.
    b_mask = fx.Int32((1 << cluster_m) - 1) << (local_y_i32 * cluster_m)

    # Descriptor builders consume bare i32 SSA values.
    return a_mask.ir_value(), b_mask.ir_value()


#: The all-to-all epilogue's control region (``gemm_a2a_gfx1250``): byte offsets of the
#: completion barrier's flags (one u32 per source rank), the call counter and the
#: receive-buffer credits, relative to the region's start. The credits fill
#: ``A2A_CREDIT_LINES`` cache lines (``A2A_LINE`` bytes), each holding one u32 per source
#: rank: a rank posts its credit into every line, and a tile polls one line, so the polls
#: of many workgroups spread over the lines (coherent loads of one line can queue behind
#: each other).
A2A_CTRL_SIG, A2A_CTRL_FLAG, A2A_CTRL_CREDIT = 0, 128, 4096
A2A_CREDIT_LINES, A2A_LINE = 16, 128
#: The all-gather epilogues' additions to that region (``gemm_ag_gfx1250``): the device
#: communicator's address (8 bytes), which the copy-engine epilogue loads, so the kernel
#: takes no argument for it; and a cache line of counters per chunk of rows (a u32 per
#: peer lane), for at most ``AG_MAX_CHUNKS`` chunks.
AG_CTRL_DEVCOMM, AG_CTRL_CHUNK, AG_MAX_CHUNKS = 64, 512, 16
#: The all-to-all + GEMM's additions (``a2a_gemm_gfx1250``): per source rank the count its
#: copy-engine signal counter stood at before this call (u32, ``A2AG_MAX_WORLD`` of them)
#: and that counter's address (u64), and the device communicator's address. The GEMM's
#: waits read the first two with plain loads (earlier kernels write them).
A2AG_CTRL_SIGBASE, A2AG_CTRL_SIGADDR, A2AG_CTRL_DEVCOMM, A2AG_MAX_WORLD = (
    256,
    512,
    1024,
    8,
)


def load_u64_plain(ptr):
    """A plain u64 load (an address an earlier kernel stored)."""
    from flydsl._mlir import ir

    from mori.ops.gemm_ar import _compat

    return _compat._llvm_d.load(ir.IntegerType.get_signless(64), ptr, alignment=8)


def load_u32_plain(ptr):
    """A plain (non-volatile, non-atomic) u32 load: for a value only earlier kernels
    store, which a kernel boundary makes visible."""
    from mori.ops.gemm_ar import _compat

    return _compat._llvm_d.load(_compat.i32_type(), ptr, alignment=4)


def poll_u32_ge(ptr, target):
    """Spin until the u32 at ``ptr`` (``signals.signal_ptr``) reaches ``target``.

    The distance is signed, so a counter that wraps still compares right; the polls are
    system-scope monotonic loads, so a value another GPU stored is seen.
    """
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import scf

    from mori.ops.gemm_ar import _compat

    i32 = _compat.i32_type()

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
    cond = ir.Block.create_at_start(loop.before, [i32])
    body = ir.Block.create_at_start(loop.after, [i32])
    with ir.InsertionPoint(cond):
        behind = (fx.Int32(cond.arguments[0]) - fx.Int32(target)) < fx.Int32(0)
        scf.ConditionOp(behind.ir_value(), [cond.arguments[0]])
    with ir.InsertionPoint(body):
        scf.YieldOp([load()])
