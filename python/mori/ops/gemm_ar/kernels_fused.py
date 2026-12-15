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
"""The 8-wave fp8 GEMM with the all-reduce's scatter fused into its epilogue.

Built for DeepSeek-V4-Pro's ``wo_b``: a RowParallelLinear whose per-rank GEMM is
``[M,K] x [N,K]`` fp8 -> ``[M,N]`` bf16, immediately all-reduced. Split, that is
``gemm(); all_reduce()``. Fused, the GEMM's C lands directly in a registered cco
window and each destination's slice is pushed by the copy engine as soon as its
last tile is written, so the reduce-scatter transfer overlaps the rest of the
GEMM instead of following it.

Only the *scatter* half of the all-reduce is absorbed. The reduce and all-gather
phases still run as their own kernels, reused verbatim from ``kernels_sdma``
(``build_sdma_phases``), with ``scatter`` swapped for its drain-only twin.

``README.md`` carries the design narrative and the measurements: why SDMA needs
no epilogue change, the completion protocol, the three C-store stages, and what
was tried and rejected. This docstring covers only what a caller must know.

## Completion protocol

One monotonic counter per (destination, chunk) in the window
(``cfg.counter_off``). Every block, after its four ``store_c.store`` calls::

    s_waitcnt vmcnt(0) ; s_barrier       -- this block's C tile has retired
    thread 0: prev = atomic_add_acq_rel(counter[dest][chunk], 1)
    if (prev + 1) % tiles_per_chunk == 0 -- I am the last tile of that chunk
        sdma.put(dest, ...)              -- fire and forget, no quiet

Counters are never reset, so the modulo test works on every launch and the
kernel stays CUDA-graph-safe, exactly like the barrier flags in
``kernels_lsa``.

## Relationship to the vendored pipeline

``_fused_kernel_body`` is a copy of ``compile_fp8_gemm_8w``'s ``kernel_gemm``
from ``_gemm_a8w8_8wave.py`` with the epilogue tail added. It is a copy rather
than a hook because the original's main loop contains a runtime
``if wave_m == 1``, and FlyDSL only rewrites ``if`` inside the
``@flyc.kernel`` function's own AST -- factoring the body into a shared helper
makes that line raise at trace time. Every reusable piece (``G2SLoader``,
``S2RLoader``, ``StoreC``, ``Mfma16x16x128``, the swizzles) is imported rather
than copied, so the duplication is the ~90-line pipeline only.

The copy carries **one deliberate divergence**, marked at its site in the main
loop: the final ``wait_barrier`` count. The upstream count is too permissive and
corrupts the output non-deterministically on large grids. Do not "restore" it --
see the comment at that line. The bug is still live in aiter.
"""

# NOTE: no `from __future__ import annotations` here, deliberately, and
# _gemm_a8w8_8wave.py omits it for the same reason: `fx.struct` reads the
# `SharedStorage` field annotations as live objects, and PEP 563 would hand it
# the string "fx.Array[fx.Float8E4M3FN, a_lds_size, 16]" -- whose size operands
# are locals of this factory and so cannot be resolved from the module globals.


import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm_d
from flydsl._mlir.dialects import scf
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr import gpu as fgpu
from flydsl.expr.typing import Int64
from flydsl.expr.typing import Vector as Vec

import mori.cco.device.flydsl as cco
from mori.cco.device.flydsl import _bindings as raw_cco

from ._compat import (
    CM_CACHED,
    CM_SC0_SC1,
    atomic_add_u32,
    atomic_store_u32,
    atomic_xchg_u32,
    buffer_store,
    buffer_load,
    create_buffer_resource_from_addr,
    i32_type,
    signal_ptr,
    wave_uniform_i64,
)
from ._gemm_a8w8_8wave import (
    G2SLoader,
    Mfma16x16x128,
    S2RLoader,
    StoreC,
    _xcd_swizzle_any,
    ceildiv,
    compute_global_swizzle,
    make_fp8_buffer_tensor,
    split_row_major_2d,
    read_done_barrier,
    wait_barrier,
)
from ._mxfp8_scale_lds import Mxfp8ScaleLds


def _wait_posted_turn(posted_ptr, chunk, chunks):
    """Spin until ``posted % chunks == chunk``: with ``pipe_groups`` a destination's
    chunks are posted to its queue in chunk order, so the remote signal on a group's
    last chunk also means that every earlier chunk of the destination has landed (the
    queue is FIFO).

    Termination: chunk c's tiles are dispatched before chunk c+1's, so the block
    elected for an earlier chunk is already running when a later one spins, and the
    spin comes before the submit lock is taken. The polls are relaxed, with one acquire
    after the loop rather than a cache operation on every trip.
    """
    i32 = i32_type()
    first = atomic_add_u32(posted_ptr, 0)
    loop = scf.WhileOp([i32], [first])
    cond = ir.Block.create_at_start(loop.before, [i32])
    body = ir.Block.create_at_start(loop.after, [i32])
    with ir.InsertionPoint(cond):
        cur = fx.Int32(cond.arguments[0])
        turn = fx.Uint32(cur) % fx.Uint32(fx.Int32(chunks))
        wait = turn != fx.Uint32(chunk)
        scf.ConditionOp(wait.ir_value(), [cond.arguments[0]])
    with ir.InsertionPoint(body):
        fx.rocdl.s_sleep(1)
        nxt = atomic_add_u32(posted_ptr, 0)
        scf.YieldOp([nxt])
    atomic_add_u32(posted_ptr, 0, ordering="acquire")


def _acquire_peer_lock(lock_ptr):
    """Test-and-set spin on one destination's submit lock.

    Transferred from gcnasm ``opus_chunk_sdma_submit``: with more than one chunk
    per destination the tile counter elects one block per *chunk*, so two of them
    can reach the SDMA submit for the same queue at once. Serialising only the
    submit -- not the GEMM work -- is the point.

    Termination: the contending blocks are elected in chunk order, and chunk c's
    tiles are dispatched before chunk c+1's, so a spinning block is always
    waiting on one that has already run.
    """
    i32 = i32_type()
    first = atomic_xchg_u32(lock_ptr, 1)
    loop = scf.WhileOp([i32], [first])
    cond = ir.Block.create_at_start(loop.before, [i32])
    body = ir.Block.create_at_start(loop.after, [i32])
    with ir.InsertionPoint(cond):
        held = fx.Uint32(fx.Int32(cond.arguments[0])) > fx.Uint32(fx.Int32(0))
        scf.ConditionOp(held.ir_value(), [cond.arguments[0]])
    with ir.InsertionPoint(body):
        fx.rocdl.s_sleep(1)
        nxt = atomic_xchg_u32(lock_ptr, 1)
        scf.YieldOp([nxt])


class _SwappedMfma:
    """``Mfma16x16x128`` with the A/B operands exchanged at every call.

    Thin on purpose: the accumulator registers, the atom and ``zero_value`` are
    the wrapped object's, only the operand order and the ``idx`` argument order
    change. ``idx(ti, tj)`` here forwards to the wrapped ``idx(tj, ti)`` so the
    store can keep indexing in (M-tile, N-tile) order.
    """

    def __init__(self, inner):
        self._inner = inner
        self.zero_value = inner.zero_value

    def idx(self, i, j):
        return self._inner.idx(j, i)

    def call(self, a, b, c, *, set_prio=True, scale_a=None, scale_b=None):
        # The scales follow their operands: with the exchange the instruction's
        # A is our B, so its scale_a must be our B scale. The lane mapping is
        # unaffected -- row is still ``lane % 16`` and the 32-block still
        # ``lane // 16`` -- only which matrix that row indexes changes.
        return self._inner.call(
            b, a, c, set_prio=set_prio, scale_a=scale_b, scale_b=scale_a
        )


class _BlockScaleK:
    """The model's 1x128 / 128x128 fp8 block scales, applied per K-block.

    ``sum_k s_a[m,k] * s_b[nb,k] * d_k`` does not factor, so unlike the
    per-token/per-channel form these scales cannot wait for the epilogue.
    ``BLOCK_K`` is already 128, so a mainloop iteration *is* a scale block and
    there is no sub-block bookkeeping.

    The obvious form -- promote each K-block into a second fp32 accumulator and
    zero the MFMA one -- does not work here, and the reason is worth recording.
    Zeroing removes the only dependency between consecutive K-blocks, and the K
    loop is ``range_constexpr`` (fully unrolled), so the scheduler hoists every
    block's MFMAs above every promotion: measured at K=512, all 64 MFMAs land in
    the first 400 instructions and all the promotion arithmetic after, keeping
    ``K_ITERS`` accumulator sets live at once -- 256 VGPR with **81 spilled**,
    and the GEMM 10x slower (4052us against a 374us target).
    ``rocdl.sched_barrier(0)`` between them does not stop it.

    So instead the accumulator carries the running sum *rescaled*, which keeps a
    real data dependency the scheduler cannot break and needs no second
    accumulator at all::

        t_0   = d_0
        t_k   = t_{k-1} * (s_{k-1} / s_k) + d_k
        out   = t_{K-1} * s_{K-1}

    with the invariant ``t_k = (sum_{j<=k} s_j d_j) / s_k``. The divisions cost
    ~1e-7 relative each and there are ``K/128`` of them, three orders of
    magnitude under the fp8 floor of 1.7e-3. It does assume no scale is exactly
    zero, which a real quantiser never emits.

    Two properties of the tile geometry make the loads cheap, both checked
    against ``_PermlaneStoreC._emit``'s indexing:

    * every accumulator set lies inside a single 128-column block
      (``wave_n*32 + tj*16 + 15 <= 127``), so the B scale is **one scalar for
      the whole set**, uniform across the wave;
    * ``sa`` is column-major -- the layout
      ``gemm_a8w8_blockscale_bpreshuffle`` consumes, via sglang's
      ``materialize_bpreshuffle_fp8_scale`` -- so element ``(row, kb)`` sits at
      ``kb * M + row`` and a lane's rows are contiguous. With ``swap_ab`` a lane
      owns one row per M-tile (a scalar load); without it, four consecutive rows
      (one vec4).
    """

    def __init__(self, A_scale, B_scale, m, n, k, *, swap_ab, n_tiles_a):
        self.kb_count = k // 128
        self.m = m
        self.swap_ab = swap_ab
        self.n_tiles_a = n_tiles_a
        self.lane = fx.thread_idx.x % 64
        gSA = fx.rocdl.make_buffer_tensor(
            A_scale, max_size=False, num_records_bytes=m * self.kb_count * 4
        )
        gSB = fx.rocdl.make_buffer_tensor(
            B_scale, max_size=False, num_records_bytes=(n // 128) * self.kb_count * 4
        )
        self.sa_div = fx.logical_divide(gSA, fx.make_layout(1, 1))
        self.sb_div = fx.logical_divide(gSB, fx.make_layout(1, 1))
        self.atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        self.atom_4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        self.reg_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        self.reg_4 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)

    def _load1(self, div, index):
        fx.copy(self.atom_1, fx.slice(div, (None, fx.Int32(index))), self.reg_1)
        return Vec(fx.memref_load_vec(self.reg_1))[0]

    def _load4(self, div, index):
        fx.copy(self.atom_4, fx.slice(div, (None, fx.Int32(index))), self.reg_4)
        return Vec(fx.memref_load_vec(self.reg_4))

    def a_scales(self, base_row, kb):
        """Per M-tile A scale for this lane's rows at K-block ``kb``."""
        col = fx.Int32(kb) * fx.Int32(self.m)
        lane = self.lane
        if const_expr(self.swap_ab):
            return [
                self._load1(self.sa_div, col + base_row + ti * 16 + lane % 16)
                for ti in range_constexpr(self.n_tiles_a)
            ]
        return [
            self._load4(self.sa_div, col + base_row + ti * 16 + (lane // 16) * 4)
            for ti in range_constexpr(self.n_tiles_a)
        ]

    def b_scale(self, n_block, kb):
        """The single B scale of a 128-column block at K-block ``kb``."""
        return self._load1(
            self.sb_div, n_block * fx.Int32(self.kb_count) + fx.Int32(kb)
        )

    def scale_acc(self, acc, a_sc, b_sc, idx_fn, n_tiles_b):
        """``acc *= s_a * s_b`` elementwise; returns the new accumulator.

        Used both for the running rescale between K-blocks and for the final
        multiply, which are the same operation with different scale pairs.
        """
        res = list(acc)
        for ti in range_constexpr(self.n_tiles_a):
            for tj in range_constexpr(n_tiles_b):
                i = idx_fn(ti, tj)
                v = Vec(res[i])
                if const_expr(self.swap_ab):
                    s = a_sc[ti] * b_sc
                    vals = [v[e] * s for e in range_constexpr(4)]
                else:
                    vals = [v[e] * (a_sc[ti][e] * b_sc) for e in range_constexpr(4)]
                res[i] = Vec.from_elements(vals, fx.Float32)
        return res

    @staticmethod
    def ratio(prev, cur):
        """``prev / cur`` for a scale pair, elementwise over the M-tile list."""
        if isinstance(prev, list):
            return [p / c for p, c in zip(prev, cur)]
        return prev / cur

    def rescale_for(
        self, kb, accs, prev, *, base_row, nb0, idx_fn, n_tiles_b, lds_block_m
    ):
        """Rebase the four accumulators from K-block ``kb-1``'s scales to kb's.

        A method rather than a closure inside the kernel: FlyDSL rewrites the
        AST of every ``def`` nested in a ``@flyc.kernel`` function, and the
        rewrite of an ``if`` inside such a nested def turned the captured
        ``_BlockScaleK`` instance into a local, so reading it raised
        UnboundLocalError. Module-level methods are ordinary Python at trace
        time and are left alone.
        """
        c00, c01, c10, c11 = accs
        cur = (
            self.a_scales(base_row + 0 * lds_block_m, kb),
            self.a_scales(base_row + 1 * lds_block_m, kb),
            self.b_scale(nb0 + fx.Int32(0), kb),
            self.b_scale(nb0 + fx.Int32(1), kb),
        )
        if prev is not None:
            pa0, pa1, pb0, pb1 = prev
            ca0, ca1, cb0, cb1 = cur
            ra0, ra1 = self.ratio(pa0, ca0), self.ratio(pa1, ca1)
            rb0, rb1 = self.ratio(pb0, cb0), self.ratio(pb1, cb1)
            c00 = self.scale_acc(c00, ra0, rb0, idx_fn, n_tiles_b)
            c01 = self.scale_acc(c01, ra0, rb1, idx_fn, n_tiles_b)
            c10 = self.scale_acc(c10, ra1, rb0, idx_fn, n_tiles_b)
            c11 = self.scale_acc(c11, ra1, rb1, idx_fn, n_tiles_b)
        return (c00, c01, c10, c11), cur

    def final_scale(self, accs, prev, *, idx_fn, n_tiles_b):
        """Undo the invariant: multiply by the last K-block's scales."""
        fa0, fa1, fb0, fb1 = prev
        c00, c01, c10, c11 = accs
        return (
            self.scale_acc(c00, fa0, fb0, idx_fn, n_tiles_b),
            self.scale_acc(c01, fa0, fb1, idx_fn, n_tiles_b),
            self.scale_acc(c10, fa1, fb0, idx_fn, n_tiles_b),
            self.scale_acc(c11, fa1, fb1, idx_fn, n_tiles_b),
        )


class _Mxfp8ScaleK:
    """DeepSeek-V4.1-Flash's 32-wide ue8m0 scales, fed to the MFMA as operands.

    The checkpoint quantises A per 32 K and B per 32x32 with ue8m0 -- exponent
    only, so every scale is exactly a power of two and applying it is lossless.
    That is precisely the operand format of
    ``v_mfma_scale_f32_16x16x128_f8f6f4``, so unlike ``_BlockScaleK`` there is
    **no arithmetic here at all**: no second accumulator, no running rescale, no
    division. One MFMA consumes a whole K=128 step with its four 32-blocks
    already dequantised in hardware. ``_BlockScaleK`` exists only because a
    128-wide block cannot be expressed this way.

    Lane mapping (from sglang's ``mxfp8_gemv_gfx95.cuh``, whose header notes it
    was measured with a lane probe and is not documented): lane ``16*s + r``
    supplies the ue8m0 scale of 32-block ``s`` of row ``r``, at op_sel 0. So for
    a K step ``ks`` this lane wants block ``4*ks + lane//16`` of row
    ``lane % 16`` -- one scalar per tile, and the same shape of index
    ``_BlockScaleK.a_scales`` already uses under ``swap_ab``.

    Scales arrive as int32 with the exponent byte in the low 8 bits rather than
    as packed uint8. The MFMA's scale operand is a 32-bit register read at
    op_sel 0, so the widening is free at the instruction; doing it on the host
    costs 4x on an array that is 1 MB against the weight's hundreds, and buys a
    plain dword load here instead of sub-dword addressing.
    """

    #: ue8m0 block size along K (and along N for B). Fixed by the checkpoint
    #: and by the instruction.
    BLOCK = 32

    def __init__(
        self,
        A_scale,
        B_scale,
        m,
        n,
        k,
        *,
        n_tiles_a,
        n_tiles_b,
        row_major=False,
        packed_a=False,
    ):
        self.kb_count = k // self.BLOCK
        self.m = m
        self.n_groups = n // self.BLOCK
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.row_major = row_major
        self.packed_a = packed_a
        self.lane = fx.thread_idx.x % 64
        # Row major packs four 32-blocks of one row into a dword, so a K step is
        # one dword wide and the arrays are a quarter the size.
        self.k_dwords = k // 128
        if packed_a:
            # Four bytes to a dword, so exactly four M tiles. M % 4 == 0 is also
            # required for the dword index to be exact, but M is dynamic here;
            # BLOCK_M >= 128 already forces it at the call site.
            if n_tiles_a != 4:
                raise ValueError(
                    f"packed A scales need exactly 4 M tiles (BLOCK_M=256), got "
                    f"n_tiles_a={n_tiles_a}"
                )
            # one byte per scale, [K/32, M/64, 16, 4]
            a_bytes = m * self.kb_count
        else:
            a_bytes = m * (self.k_dwords if row_major else self.kb_count) * 4
        b_bytes = (
            (n // self.BLOCK) * (self.k_dwords if row_major else self.kb_count) * 4
        )
        gSA = fx.rocdl.make_buffer_tensor(
            A_scale, max_size=False, num_records_bytes=a_bytes
        )
        gSB = fx.rocdl.make_buffer_tensor(
            B_scale, max_size=False, num_records_bytes=b_bytes
        )
        # Byte select for row major: lane 16*s+r wants byte s of the dword.
        # Loop invariant, so it is hoisted out of the mainloop by the compiler.
        self.byte_shift = (self.lane // 16) * fx.Int32(8)
        self.sa_div = fx.logical_divide(gSA, fx.make_layout(1, 1))
        self.sb_div = fx.logical_divide(gSB, fx.make_layout(1, 1))
        self.atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        self.reg_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)

    def _load1(self, div, index):
        fx.copy(self.atom_1, fx.slice(div, (None, fx.Int32(index))), self.reg_1)
        return Vec(fx.memref_load_vec(self.reg_1))[0]

    def _load_byte(self, div, dword_index):
        """One scale out of a row-major dword: load, shift down, mask.

        The four 32-blocks a single MFMA consumes are four consecutive bytes of
        one row, so the dword address does not depend on ``s`` at all -- the
        four block groups read the same sixteen addresses and only the shift
        differs. Two VALU ops per scale, both cheap; what row major costs is in
        the addresses, not here.

        FlyDSL's own operators rather than ``arith.shrui``/``andi``: the raw MLIR
        builders read ``.type`` off the operand, which an ``fx.Int32`` wrapper
        does not carry. See the same note in ``kernels_gemv._byte``.
        """
        v = self._load1(div, dword_index)
        return (v >> self.byte_shift) & fx.Int32(0xFF)

    def _kb(self, ks):
        """This lane's 32-block for K step ``ks``: block ``4*ks + lane//16``."""
        return fx.Int32(ks * 4) + self.lane // 16

    def a_scales(self, base_row, ks):
        """Per M-tile A scale operand. ``A_scale`` is **K-block major**, ``[K/32, M]``.

        The layout is the point. A lane wants row ``lane % 16`` of block
        ``4*ks + lane//16``, so the sixteen lanes of one block group differ only
        in the row. K-block major puts those sixteen at consecutive addresses --
        one coalesced load. Row major ``[M, K/32]`` puts them ``K/32`` dwords
        apart instead, which is sixteen separate transactions per group and
        measured 19% off the pace at M=4096 even after matching BLOCK_M.
        ``_BlockScaleK`` takes the same column-major A scale for the same
        reason.
        """
        if const_expr(self.packed_a):
            # ``[K/32, M/64, 16, 4]`` bytes: the four M tiles of one lane sit in
            # one dword, because they differ only by 16 rows and share the K
            # block. One load feeds all four MFMAs and ``opsel_b`` picks the
            # byte, so the four returned entries are deliberately the same
            # register. Sixteen lanes of a block group still read sixteen
            # consecutive dwords, so this keeps the coalescing and divides the
            # A-scale load count by four. base_row is a multiple of 64 and M a
            # multiple of 4, so both shifts are exact.
            kb = self._kb(ks)
            v = self._load1(
                self.sa_div,
                kb * fx.Int32(self.m // 4) + base_row // fx.Int32(4) + self.lane % 16,
            )
            return [v for _ in range_constexpr(self.n_tiles_a)]
        row = base_row + self.lane % 16
        if const_expr(self.row_major):
            # [M, K/32] uint8 read as [M, K/128] dwords: the sixteen lanes of a
            # group land K/128 dwords apart, sixteen addresses instead of one
            # coalesced run.
            return [
                self._load_byte(
                    self.sa_div, (row + ti * 16) * fx.Int32(self.k_dwords) + ks
                )
                for ti in range_constexpr(self.n_tiles_a)
            ]
        kb = self._kb(ks)
        return [
            self._load1(self.sa_div, kb * fx.Int32(self.m) + row + ti * 16)
            for ti in range_constexpr(self.n_tiles_a)
        ]

    def b_scales(self, base_col, ks):
        """Per N-tile B scale operand. ``B_scale`` is K-block major, ``[K/32, N/32]``.

        A 16-column tile never straddles a 32-column group (``base_col`` is a
        multiple of 16), so the group index is constant across the tile's rows:
        all sixteen lanes of a block group read the same address and the load is
        a broadcast.
        """
        col = base_col + self.lane % 16
        if const_expr(self.row_major):
            # [N/32, K/32] uint8 as [N/32, K/128] dwords; still a broadcast
            # within the group, so B is the cheap side either way.
            return [
                self._load_byte(
                    self.sb_div,
                    ((col + tj * 16) // fx.Int32(self.BLOCK)) * fx.Int32(self.k_dwords)
                    + ks,
                )
                for tj in range_constexpr(self.n_tiles_b)
            ]
        kb = self._kb(ks)
        return [
            self._load1(
                self.sb_div,
                kb * fx.Int32(self.n_groups) + (col + tj * 16) // fx.Int32(self.BLOCK),
            )
            for tj in range_constexpr(self.n_tiles_b)
        ]

    def step(self, base_row, base_col, ks, lds_block_m, lds_block_n):
        """The A/B scale operands of K step ``ks`` for the four LDS halves.

        Returned in the order the mainloop consumes them: ``(a0, a1, b0, b1)``,
        pairing as c00=(a0,b0), c01=(a0,b1), c10=(a1,b0), c11=(a1,b1). A method
        rather than a closure for the reason ``_BlockScaleK.rescale_for``
        documents: FlyDSL rewrites the AST of every ``def`` nested in a kernel
        and that turns captured instances into locals.
        """
        return (
            self.a_scales(base_row + 0 * lds_block_m, ks),
            self.a_scales(base_row + 1 * lds_block_m, ks),
            self.b_scales(base_col + 0 * lds_block_n, ks),
            self.b_scales(base_col + 1 * lds_block_n, ks),
        )


class _SwapABStoreC(StoreC):
    """C store for an A/B-swapped MFMA: 4 consecutive N per lane -> 64-bit store.

    ``fx.gemm(atom, c, b, a, c)`` computes ``B^T A^T = (A B)^T`` in the
    accumulator's native layout, so lane ``l`` value ``k`` moves from
    ``D[4*(l/16)+k][l%16]`` (4 consecutive *rows*, stride c_cols) to
    ``D[l%16][4*(l/16)+k]`` (4 consecutive *columns*). In a row-major C that is
    8 contiguous bytes, which is the whole point -- the unswapped layout can only
    ever emit ``buffer_store_short``. This is gcnasm's ``mfma_adaptor_swap_ab``,
    which does literally ``base::operator()(b, a, c)`` and redefines ``dim_c()``
    to match (opus.hpp:2064).

    The scale loads swap with it, and stay equally well vectorized: A's scale is
    indexed by row, which is now ``lane % 16`` -- one row, so a scalar load --
    while B's is indexed by column, now 4 consecutive, so a vec4.
    """

    def __init__(
        self, *args, peer_rsrc=None, elem_base=None, scales_preapplied=False, **kwargs
    ):
        super().__init__(*args, **kwargs)
        # blockscale applies the scales per K-block in the mainloop, so by the
        # time C reaches here it is already scaled and the epilogue is a plain
        # fp32 -> bf16 convert. Skipping the loads rather than multiplying by a
        # constant 1.0 keeps them out of the IR instead of trusting a fold.
        self._preapplied = scales_preapplied
        self.out_atom_4 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)
        self.reg_bf16_4 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.BFloat16)
        self.out_atom_8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        self.reg_bf16_8 = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.BFloat16)
        self._peer_rsrc = peer_rsrc
        self._elem_base = elem_base

    def _scaled(self, v, a, b):
        """``v * a * b``, or ``v`` when the mainloop already applied them."""
        if const_expr(self._preapplied):
            return v
        return v * (a * b)

    def _load_a_scale_scalar(self, row):
        if const_expr(self._preapplied):
            return None
        fx.copy(
            self.scale_atom_1,
            fx.slice(self.sa_div, (None, fx.Int32(row))),
            self.reg_f32_1,
        )
        return Vec(fx.memref_load_vec(self.reg_f32_1))[0]

    def _load_b_scale_vec4(self, col):
        if const_expr(self._preapplied):
            return [None] * 4
        fx.copy(
            self.scale_atom_4,
            fx.slice(self.sb_div, (None, fx.Int32(col))),
            self.reg_f32_4,
        )
        return Vec(fx.memref_load_vec(self.reg_f32_4))

    def _store_bf16x4(self, values, c_index):
        fx.memref_store_vec(Vec.from_elements(values, fx.BFloat16), self.reg_bf16_4)
        fx.copy(
            self.out_atom_4,
            self.reg_bf16_4,
            fx.slice(self.c_div, (None, fx.Int32(c_index))),
        )

    def store(self, c_frag, base_row, base_col):
        lane = self.lane_id
        a_scales = [
            self._load_a_scale_scalar(base_row + ti * 16 + lane % 16)
            for ti in range_constexpr(self.n_tiles_a)
        ]
        b_scales = [
            self._load_b_scale_vec4(base_col + tj * 16 + (lane // 16) * 4)
            for tj in range_constexpr(self.n_tiles_b)
        ]
        for ti in range_constexpr(self.n_tiles_a):
            row = base_row + ti * 16 + lane % 16
            for tj in range_constexpr(self.n_tiles_b):
                col = base_col + tj * 16 + (lane // 16) * 4
                # BLOCK_N divides N in every shape this builds for, so the four
                # columns are either all in range or all out; one predicate.
                col_valid = col + 3 < self.c_cols
                oob = fx.Int32(self.c_rows * self.c_cols)
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                vals = [
                    self._scaled(vec_f32[k], a_scales[ti], b_scales[tj][k]).to(
                        fx.BFloat16
                    )
                    for k in range_constexpr(4)
                ]
                c_index = row * self.c_cols + col
                self._store_bf16x4(vals, arith.select(col_valid, c_index, oob))


def _raw(v):
    """Unwrap a DSL value to its raw ``ir.Value``, for ops that take one."""
    return v.ir_value() if hasattr(v, "ir_value") else v


def _permlane16_swap(x, y):
    """gfx950 ``v_permlane16_swap_b32``: exchange 16-lane rows between two VGPRs.

    Verified on hardware rather than assumed::

        vdst_new = [X.r0, Y.r0, X.r2, Y.r2]
        vsrc_new = [X.r1, Y.r1, X.r3, Y.r3]

    Position *within* a row is preserved, so a lane keeps its ``lane % 16`` and
    therefore its C row -- which is what lets the A-scale stay correct across the
    shuffle.
    """
    st = ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = fx.rocdl.permlane16_swap(st, _raw(x), _raw(y), False, True)
    i32 = ir.IntegerType.get_signless(32)
    return (
        fx.Int32(
            _llvm_d.ExtractValueOp(i32, res, ir.DenseI64ArrayAttr.get([0])).result
        ),
        fx.Int32(
            _llvm_d.ExtractValueOp(i32, res, ir.DenseI64ArrayAttr.get([1])).result
        ),
    )


def _ds_bpermute(value, src_lane):
    """Pull ``value`` from ``src_lane``. Byte-addressed, hence the <<2."""
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        fx.rocdl.ds_bpermute(i32, _raw(fx.Int32(src_lane) * fx.Int32(4)), _raw(value))
    )


class _PermlaneStoreC(_SwapABStoreC):
    """A/B-swapped MFMA + one cross-lane step, giving 16B per lane and 64B rows.

    After the swap a lane owns 4 consecutive columns of one N-tile, i.e. 8 bytes,
    and the two N-tiles it holds are 16 columns apart -- so a row still only gets
    32 bytes per instruction. Two ``permlane16_swap`` fix that exactly, with no
    ``ds_bpermute`` and no LDS:

        (A, B) = permlane16_swap(tile0.d0, tile1.d0)
        (C, D) = permlane16_swap(tile0.d1, tile1.d1)
        lane group g stores (A, C, B, D)

    which lands g = 0,1,2,3 on columns 0-7, 16-23, 8-15, 24-31. The four groups
    together cover columns 0..31 contiguously: 64 bytes per row, from 16 bytes per
    lane. The column permutation is absorbed into the address, so it is free.

    Scaling happens before the shuffle, in the lane that owns the value; the
    shuffle only moves whole 16-lane rows, so every lane keeps its own C row.
    """

    _adjacent_probe = False
    _lane_transpose = False
    _peer_uncached = False

    def store(self, c_frag, base_row, base_col):
        self._emit(
            c_frag,
            base_row,
            base_col,
            self._a_scales(base_row),
            self._b_scales(base_col),
        )

    def store_all(self, frags, base_row, base_col, row_step, col_step):
        """All four half-tiles, loading each scale once instead of twice.

        The four ``store`` calls the epilogue makes share base rows pairwise and
        base columns pairwise, so calling them individually issues every scale
        load twice -- 16 ``buffer_load_dwordx4`` for A where 8 addresses are
        distinct, 8 ``buffer_load_dword`` for B where 4 are. The compiler cannot
        merge them because they all write the same ``reg_f32_*`` register buffer,
        which turns them into a chain of overwrites rather than pure loads.
        """
        a = [self._a_scales(base_row + r * row_step) for r in range_constexpr(2)]
        b = [self._b_scales(base_col + c * col_step) for c in range_constexpr(2)]
        for frag, r, c in frags:
            self._emit(
                frag, base_row + r * row_step, base_col + c * col_step, a[r], b[c]
            )

    def _a_scales(self, base_row):
        lane = self.lane_id
        return [
            self._load_a_scale_scalar(base_row + ti * 16 + lane % 16)
            for ti in range_constexpr(self.n_tiles_a)
        ]

    def _b_scales(self, base_col):
        grp = self.lane_id // 16
        return [
            self._load_b_scale_vec4(base_col + tj * 16 + grp * 4)
            for tj in range_constexpr(self.n_tiles_b)
        ]

    def _emit(self, c_frag, base_row, base_col, a_scales, b_scales):
        assert self.n_tiles_b == 2, (
            "the permlane mapping pairs exactly two N-tiles (BLOCK_N == 256); "
            f"got n_tiles_b={self.n_tiles_b}"
        )
        lane = self.lane_id
        grp = lane // 16
        for ti in range_constexpr(self.n_tiles_a):
            row = base_row + ti * 16 + lane % 16
            dwords = []
            for tj in range_constexpr(self.n_tiles_b):
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                packed = Vec.from_elements(
                    [
                        self._scaled(vec_f32[k], a_scales[ti], b_scales[tj][k]).to(
                            fx.BFloat16
                        )
                        for k in range_constexpr(4)
                    ],
                    fx.BFloat16,
                ).bitcast(fx.Int32)
                dwords.append((packed[0], packed[1]))
            a, b = _permlane16_swap(dwords[0][0], dwords[1][0])
            c, d = _permlane16_swap(dwords[0][1], dwords[1][1])
            out8 = Vec.from_elements([a, c, b, d], fx.Int32).bitcast(fx.BFloat16)
            if const_expr(self._lane_transpose):
                # gcnasm's second stage (kernel_template.hpp:491-510), as one
                # ds_bpermute per dword. The permlane stage leaves a row's four
                # 8-column chunks in lanes 16 apart, so a 16-lane group touches
                # 16 rows at 16 bytes each. Transposing the lane index -- lane
                # l' = 4r'+q' pulls from the lane holding (row r', chunk q') --
                # puts adjacent lanes on one row, so lanes 0-3 write 64
                # contiguous bytes and a group covers 4 rows instead of 16.
                #
                # chunk q' lives at column q'*8, and the permlane stage put
                # column (g%2)*16 + (g//2)*8 in group g, so g = swap of q's two
                # bits: 0,1,2,3 -> 0,2,1,3.
                q = lane % 4
                src_lane = ((q % 2) * 2 + q // 2) * 16 + lane // 4
                a, c, b, d = (_ds_bpermute(v, src_lane) for v in (a, c, b, d))
                out8 = Vec.from_elements([a, c, b, d], fx.Int32).bitcast(fx.BFloat16)
                row = base_row + ti * 16 + lane // 4
                col = base_col + q * 8
            elif const_expr(self._adjacent_probe):
                # PERF PROBE, output wrong by construction. Same 64 addresses,
                # reassigned so *adjacent* lanes cover one row (lanes 0-3 -> row 0,
                # 64 contiguous bytes) instead of lanes 16 apart. Prices gcnasm's
                # ds_bpermute lane transpose before writing it: if the address
                # coalescer works per 16-lane group rather than per wave, this
                # takes a group from 16 sectors to 4.
                row = base_row + ti * 16 + lane // 4
                col = base_col + (lane % 4) * 8
            else:
                col = base_col + (grp % 2) * 16 + (grp // 2) * 8
            oob = fx.Int32(self.c_rows * self.c_cols)
            idx = arith.select(col + 7 < self.c_cols, row * self.c_cols + col, oob)
            if self._peer_rsrc is not None:
                # The store goes to a *peer*, so a cached one leaves the line
                # dirty in whichever XCD's L2 this block ran on, where nothing
                # downstream can reach it -- the barrier kernel is one block and
                # buffer_wbl2 writes back only its own XCD's L2, one of eight.
                # sc0|sc1 skips both. That was not usable while the store was one
                # bf16 (a 2-byte partial-line write over the fabric loses
                # updates), but the permlane stage makes it 16 bytes per lane and
                # 64 contiguous per row, which is what makes it viable now.
                buffer_store(
                    out8,
                    self._peer_rsrc,
                    fx.Int32(idx) - self._elem_base,
                    cache_modifier=CM_SC0_SC1 if self._peer_uncached else CM_CACHED,
                )
            else:
                fx.memref_store_vec(out8, self.reg_bf16_8)
                fx.copy(
                    self.out_atom_8,
                    self.reg_bf16_8,
                    fx.slice(self.c_div, (None, fx.Int32(idx))),
                )


class _LaneTransposeStoreC(_PermlaneStoreC):
    """``_PermlaneStoreC`` plus gcnasm's ds_bpermute lane transpose."""

    _lane_transpose = True


class _LaneTransposeUncachedPeerStoreC(_LaneTransposeStoreC):
    """Same, but the peer store bypasses L1 and L2 (Direct LSA only)."""

    _peer_uncached = True


class _AdjacentLaneProbeC(_PermlaneStoreC):
    """PERF PROBE ONLY -- see the note in ``_PermlaneStoreC.store``."""

    _adjacent_probe = True


class _WideStoreProbeC(_SwapABStoreC):
    """PERF PROBE ONLY -- the output is wrong on purpose.

    Answers "is 16B per lane / 64B per row actually faster?" before anyone builds
    the cross-lane shuffle that would make it correct. It emits exactly the access
    pattern the shuffled version would have -- one 128-bit store per lane at
    ``col = (lane//16)*8``, so 4 lanes cover a row's 32 columns as 64 contiguous
    bytes -- but feeds it the two N-tiles' values concatenated, which is not what
    belongs at those addresses.

    Correct would need lane ``(a, r)`` to gather cols ``8a..8a+7``, which live in
    two *other* lanes' registers (``a'=2a`` and ``2a+1`` of one tile). That is the
    ``permlane16_swap`` step; this probe skips it and keeps only its cost profile.
    """

    def store(self, c_frag, base_row, base_col):
        lane = self.lane_id
        a_scales = [
            self._load_a_scale_scalar(base_row + ti * 16 + lane % 16)
            for ti in range_constexpr(self.n_tiles_a)
        ]
        b_scales = [
            self._load_b_scale_vec4(base_col + tj * 16 + (lane // 16) * 4)
            for tj in range_constexpr(self.n_tiles_b)
        ]
        for ti in range_constexpr(self.n_tiles_a):
            row = base_row + ti * 16 + lane % 16
            vals = []
            for tj in range_constexpr(self.n_tiles_b):
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                vals += [
                    self._scaled(vec_f32[k], a_scales[ti], b_scales[tj][k]).to(
                        fx.BFloat16
                    )
                    for k in range_constexpr(4)
                ]
            col = base_col + (lane // 16) * 8
            oob = fx.Int32(self.c_rows * self.c_cols)
            c_index = row * self.c_cols + col
            idx = arith.select(col + 7 < self.c_cols, c_index, oob)
            if self._peer_rsrc is not None:
                buffer_store(
                    Vec.from_elements(vals, fx.BFloat16),
                    self._peer_rsrc,
                    fx.Int32(idx) - self._elem_base,
                )
            else:
                fx.memref_store_vec(
                    Vec.from_elements(vals, fx.BFloat16), self.reg_bf16_8
                )
                fx.copy(
                    self.out_atom_8,
                    self.reg_bf16_8,
                    fx.slice(self.c_div, (None, fx.Int32(idx))),
                )


class _PeerDirectStoreC(StoreC):
    """``StoreC`` that writes its tile straight into the owning peer's window.

    This is gcnasm's "Direct LSA" shape (``opus_gemm_a2a_lsa``), and its whole
    point is that there is no producer/consumer handoff inside the kernel: the
    bytes go to the destination as they are produced, so nothing has to be
    published mid-kernel, there is no completion counter, no submit lock and no
    release fence. The only synchronisation left is the cross-rank barrier after
    the kernel, where a kernel-end release has already happened for free.

    A block's rows all belong to one destination (``block_m // m_tiles_per_peer``),
    so the peer descriptor is uniform per block and is built once.

    ``elem_base`` rebases the global row index onto the destination's slice.
    ``StoreC.store`` masks out-of-range columns by redirecting them to
    ``c_rows * c_cols``, and that stays out of range after rebasing: the largest
    ``elem_base`` is ``(world-1) * slice_rows * c_cols``, which leaves exactly
    ``slice_rows * c_cols`` elements -- one past the end of the descriptor.
    """

    def __init__(self, *args, peer_rsrc=None, elem_base=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._peer_rsrc = peer_rsrc
        self._elem_base = elem_base

    def _store_bf16(self, value_bf16, c_index):
        # Cached, and that is the unresolved half of this variant. See the
        # "Direct LSA" note in the module docstring: uncached (sc0|sc1) is
        # *consistently* wrong here because a 2-byte store bypassing L2 is a
        # partial-line write, and cached is only intermittently right because the
        # dirty peer-homed lines cannot be flushed out of eight XCDs' L2s
        # afterwards. Coalescing the store first resolves both.
        buffer_store(value_bf16, self._peer_rsrc, c_index - self._elem_base)


BLOCK_K = 128

#: K at and above which ``quant="mxfp8"`` loads its scales one K step ahead by
#: default (``scale_prefetch``). Below it the extra live registers cost more
#: than the unblocked wait saves on most measured shapes.
SCALE_PREFETCH_MIN_K = 4096


def compile_fused_gemm_scatter(
    cfg,
    rank: int,
    *,
    K: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    b_preshuffled: bool = True,
    waves_per_eu: int = 2,
    xcd_swizzle: int = 0,
    fuse: bool = True,
    rotated: bool | None = None,
    n_stripe: int | None = None,
    quant: str = "ptpc",
    sdma_queues: int = 8,
    swap_ab: bool = False,
    store_probe: bool = False,
    permlane: bool = False,
    lane_transpose: bool = False,
    hoist_scales: bool = False,
    peer_uncached: bool = False,
    direct_fence: str = "leader",
    transport: str = "sdma",
    emit_put: bool = True,
    atomic_order: str = "acq_rel",
    chunk_bands: int = 0,
    relaxed_rows: bool = False,
    scale_prefetch: bool | None = None,
    pipe_groups: int = 0,
):
    """Compile the GEMM, with (``fuse=True``) or without the scatter epilogue.

    ``fuse=False`` emits the identical kernel minus the epilogue tail, so the
    split baseline and the fused kernel differ in exactly one thing. That is why
    the baseline is built here rather than called through a separate wrapper, which
    would also change the launch path and the C tensor.

    ``rotated`` selects the destination-rotated chunk-major tile order; it
    defaults to ``fuse``, since it only matters when something is watching tiles
    complete. It is separately settable so the benchmark can charge the split
    baseline the same tile order and show that the ordering itself is neutral.

    ``n_stripe`` is how many N-tiles a block walks before the destination
    rotates -- gcnasm's ``opus_direct_stripe_tile``, transposed (its
    destination is on N and ours is on M, so its ``m_stripe`` is our
    ``n_stripe``). It spans the whole range: 1 rotates on every block, and
    ``N // BLOCK_N`` is chunk-major, where a destination's whole chunk is
    finished before moving on. ``None`` picks 2 for ``fused-lsa`` and
    chunk-major elsewhere.

    Swept at [16384, 7168] K=2048 on 8 ranks (28 N-tiles, so the divisors are
    1, 2, 4, 7, 14, 28):

        n_stripe     1      2      4      7     14     28
        fused-lsa  1370.9 1362.5 1404.9 1402.9 1437.0 1569.0
        fused-sdma 1117.9 1117.1 1114.8 1124.0 1117.5 1115.7

    ``fused-lsa`` is monotone from 28 down to 2 and then flat -- 1 and 2 are the
    same within noise -- for 13% end to end. ``fused-sdma`` is flat across the
    whole range: its bytes leave from a staging buffer on the copy engines, so
    only the moment a chunk *completes* matters, and with 256 resident blocks
    out of 1792 the first chunk completes inside the first wave of blocks
    whatever the order.

    Two hypotheses this sweep kills. It is not XCD locality: with
    ``dest = (block / n_stripe) % 8`` and blocks going round-robin over the 8
    XCDs, a destination is fed by exactly ``min(n_stripe, 8)`` XCDs, so 14 and
    28 spread over all eight and 2 over only two -- and 2 is the fast one. And
    it is not chunk-completion timing, or ``fused-sdma`` would prefer
    chunk-major, which it does not.

    ``scale_prefetch`` loads the mxfp8 scales of K step ``k+1`` at the top of
    step ``k`` instead of step ``k+1``. Loaded where they are consumed, the
    scale ``buffer_load``s sit behind the step's tile prefetches, and the
    ``s_waitcnt vmcnt`` the first MFMA needs for them retires those prefetches
    too: the pipeline loses about half a step of latency hiding every step.
    One step earlier the wait becomes ``vmcnt(17..20)`` and no longer blocks,
    but six more VGPRs stay live, and at short K the kernel spills more. So it
    is on by default only for ``quant="mxfp8"`` at ``K >= 4096``, where it
    measured faster or level on every shape tried (README); ``None`` picks that.

    Returns ``launch(A, B_T, C, A_scale, B_scale, c_m, c_n, dev_comm, win,
    stream=...)``.
    """
    from ._quant_experiment import _pack8_fp8, _bpermute_f32

    cfg.validate()
    ws = cfg.world_size
    M, N = cfg.m, cfg.n
    if transport not in ("sdma", "lsa"):
        raise ValueError(f"transport must be sdma or lsa, got {transport!r}")
    # The C-store variant is picked by a chain of const_expr branches, so an
    # unimplemented combination does not fail -- it quietly falls through to a
    # weaker one. That already cost a wrong conclusion once: --lane-transpose had
    # no direct-LSA branch, so `--mode fused-lsa --lane-transpose` silently ran
    # stages 1+2 and was measured as "no benefit from stage 3".
    if permlane and not swap_ab:
        raise ValueError(
            "--permlane requires --swap-ab. Both are on by default in "
            "bench_gemm_ar.py, so pass --no-permlane alongside --no-swap-ab"
        )
    if lane_transpose and not permlane:
        raise ValueError(
            "--lane-transpose requires --permlane. Both are on by default in "
            "bench_gemm_ar.py, so pass --no-lane-transpose alongside "
            "--no-permlane"
        )
    if store_probe and not swap_ab:
        raise ValueError("--store-probe requires --swap-ab (on by default)")
    if store_probe and lane_transpose:
        raise ValueError(
            "--store-probe and --lane-transpose are alternatives: the probe emits "
            "the adjacent-lane access pattern without the shuffle that makes it "
            "correct, which is what --lane-transpose then implements"
        )
    if transport == "lsa" and store_probe and permlane:
        raise ValueError(
            "no peer-direct variant of the adjacent-lane probe; use "
            "--lane-transpose for the real thing on --mode fused-lsa"
        )
    direct_lsa = fuse and transport == "lsa"
    if quant not in (
        "ptpc",
        "blockscale",
        "mxfp8",
        "mxfp8_raw",
        "mxfp8_unpacked",
        "mxfp8_row",
    ):
        raise ValueError(
            f"quant must be ptpc, blockscale, mxfp8, mxfp8_raw, mxfp8_unpacked "
            f"or mxfp8_row, got {quant!r}"
        )
    blockscale = quant == "blockscale"
    # ``mxfp8`` takes ``preshuffle_a_scale``'s layout: K-block major with a
    # lane's four M tiles packed into one dword, the byte picked by the MFMA's
    # opsel. ``mxfp8_raw`` takes the quantiser's own row-major bytes and stages
    # them through LDS (see _mxfp8_scale_lds.py). The other two are layouts
    # ``mxfp8`` was chosen over, read from global like it, kept so the choice
    # stays measurable rather than asserted:
    #   mxfp8_unpacked  K-block major, one int32 per scale   (+5 to +7.5%)
    #   mxfp8_row       the quantiser's own [M, K/32] bytes  (+50 to +67%)
    mxfp8_row = quant == "mxfp8_row"
    mxfp8_pack = quant == "mxfp8"
    mxfp8_raw = quant == "mxfp8_raw"
    mxfp8 = quant in ("mxfp8", "mxfp8_unpacked", "mxfp8_raw") or mxfp8_row
    if scale_prefetch is None:
        scale_prefetch = mxfp8_pack and K >= SCALE_PREFETCH_MIN_K
    if scale_prefetch and mxfp8_raw:
        # mxfp8_raw reads its scales from LDS slots refilled every CHUNK steps;
        # reading a step ahead would cross a chunk before its copy has landed.
        raise ValueError("scale_prefetch is for global scale loads, not mxfp8_raw")
    if scale_prefetch and not mxfp8:
        raise ValueError(
            f"scale_prefetch prefetches mxfp8 scale loads; quant={quant!r} "
            f"has none, and the flag used to be dropped silently"
        )
    if (blockscale or mxfp8) and not swap_ab:
        raise ValueError(
            f"--quant {quant} needs --swap-ab: the unswapped epilogue "
            "applies its scales inside the stock StoreC, which this copy does "
            "not override"
        )
    if blockscale:
        if K % 128:
            raise ValueError(f"blockscale needs K % 128 == 0, got K={K}")
        if N % 128:
            raise ValueError(f"blockscale needs N % 128 == 0, got N={N}")
    if mxfp8:
        # K by the MFMA's own step, N by the 32-column scale group. Both hold
        # for DeepSeek-V4.1-Flash's wo_b: N=5120, K=8192/tp.
        if K % 128:
            raise ValueError(f"mxfp8 needs K % 128 == 0, got K={K}")
        if N % _Mxfp8ScaleK.BLOCK:
            raise ValueError(f"mxfp8 needs N % {_Mxfp8ScaleK.BLOCK} == 0, got N={N}")
    if mxfp8_raw and max(BLOCK_M, BLOCK_N) > Mxfp8ScaleLds.ROWS:
        raise ValueError(
            f"mxfp8_raw stages {Mxfp8ScaleLds.ROWS} scale rows per operand, "
            f"got BLOCK_M={BLOCK_M} BLOCK_N={BLOCK_N}"
        )
    rotated = fuse if rotated is None else rotated
    # n_stripe spans 1..N//BLOCK_N; the top of the range *is* chunk-major, so
    # 0 ("per-mode default") resolves to it rather than to a separate branch.
    if n_stripe is None:
        n_stripe = 2 if direct_lsa else 0
    if n_stripe == 0:
        n_stripe = N // BLOCK_N
    if n_stripe < 1 or n_stripe > N // BLOCK_N:
        raise ValueError(f"n_stripe must be in [1, {N // BLOCK_N}], got {n_stripe}")
    if (N // BLOCK_N) % n_stripe:
        raise ValueError(f"n_stripe={n_stripe} must divide the {N // BLOCK_N} N-tiles")
    # Only a *real* stripe needs the rotated order. Chunk-major is the
    # unstriped case and is what the linear order already does per destination,
    # so leaving it on a non-rotated build is not an error -- the split
    # baseline compiles that way.
    if n_stripe < N // BLOCK_N and not rotated:
        raise ValueError("a striped tile order needs --tile-order rotated")

    # BLOCK_N's constraint belongs to the *store*, not the mainloop: the mainloop
    # builds N_TILES_B = BLOCK_N//128 accumulators and is happy with any count,
    # while `_PermlaneStoreC._emit` pairs *exactly* two N-tiles and asserts
    # `n_tiles_b == 2`. So permlane needs BLOCK_N == 256 -- an equality, not a
    # floor.
    #
    # It was written as `>= 256`, which let BLOCK_N=512 through here and into an
    # assert several frames deeper. That is the worst shape for the failure to
    # take: the wide tile is only chosen once the grid is large enough, so such
    # an instance serves small batches correctly for as long as they stay small
    # and dies when one grows. `supports_gemm` asks this same question and was
    # wrong in the same way; checking it here fixes that caller too, rather than
    # restating the rule at every entry point.
    assert BLOCK_M >= 128 and BLOCK_M % 128 == 0, f"BLOCK_M={BLOCK_M}"
    if permlane:
        assert BLOCK_N == 256, (
            f"BLOCK_N={BLOCK_N}: permlane's store pairs exactly two N-tiles, "
            "so it needs BLOCK_N == 256 (pass permlane=False for other widths)"
        )
    else:
        assert BLOCK_N >= 128, f"BLOCK_N={BLOCK_N} is below 128"
    assert BLOCK_N % 128 == 0, f"BLOCK_N={BLOCK_N}"
    assert K % BLOCK_K == 0
    if N % BLOCK_N:
        raise ValueError(
            f"N={N} must be a multiple of BLOCK_N={BLOCK_N}: the tile count per "
            "destination has to be a compile-time constant for the modulo test"
        )
    slice_rows = M // ws
    if rotated and not relaxed_rows and slice_rows % BLOCK_M:
        raise ValueError(
            f"each peer's row slice ({slice_rows}) must be a whole number of "
            f"BLOCK_M={BLOCK_M} tiles, so M must be a multiple of "
            f"world_size*BLOCK_M={ws * BLOCK_M} (got M={M}). Decode shapes are "
            "out of scope for this host anyway -- it pads M below 128."
        )

    K_ITERS = K // BLOCK_K
    n_scale_chunks = ceildiv(K_ITERS, Mxfp8ScaleLds.CHUNK)
    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K

    # Compile-time tile accounting for the completion counters.
    n_blocks_const = N // BLOCK_N
    m_tiles_per_peer = slice_rows // BLOCK_M if slice_rows % BLOCK_M == 0 else 0
    if relaxed_rows:
        if not fuse or direct_lsa or slice_rows < BLOCK_M or not chunk_bands:
            raise ValueError(
                "relaxed rows requires fused SDMA, a full tile per peer, and chunk_bands"
            )
        m_tiles_per_peer = ceildiv(slice_rows, BLOCK_M)
    relaxed_order = (
        sorted(
            range(ceildiv(M, BLOCK_M)),
            key=lambda t: (
                ((t * BLOCK_M) % slice_rows) // BLOCK_M,
                ((t * BLOCK_M) // slice_rows - rank) % ws,
            ),
        )
        if relaxed_rows
        else []
    )

    # Push granularity. A destination's slice is `m_tiles_per_peer` row-bands of
    # BLOCK_M rows; pushing each band as it completes is what lets every link
    # start streaming early instead of waiting for its whole slice.
    chunks = cfg.counter_chunks if fuse else 1
    if chunk_bands and (not fuse or direct_lsa):
        raise ValueError("chunk_bands requires fused SDMA")
    if chunk_bands and chunks != ceildiv(m_tiles_per_peer, chunk_bands):
        raise ValueError("counter_chunks must cover the short-tail chunks")
    if fuse and not chunk_bands and m_tiles_per_peer % chunks:
        raise ValueError(
            f"counter_chunks={chunks} must divide the {m_tiles_per_peer} "
            f"BLOCK_M={BLOCK_M} row-bands in each peer's slice"
        )
    m_tiles_per_chunk = chunk_bands or max(1, m_tiles_per_peer // chunks)
    tiles_per_chunk = m_tiles_per_chunk * n_blocks_const
    chunk_bytes = m_tiles_per_chunk * BLOCK_M * N * cfg.scatter_elem_bytes

    _kname_tag = f"{'B' if blockscale else ''}{'S' if swap_ab else ''}{'P' if permlane else ''}{'T' if lane_transpose else ''}{'H' if hoist_scales else ''}{'R' if mxfp8_raw else ''}{'U' if peer_uncached else ''}{direct_fence[0]}{'W' if store_probe else ''}c{chunks}{'r' if rotated else 'l'}q{sdma_queues}{'' if n_stripe == 1 else f's{n_stripe}'}"
    counter_off = cfg.counter_off
    lock_off = cfg.lock_off
    in_off = cfg.input_off
    my_recv_slot = cfg.recv_slot_off(rank) if cfg.recv_slots else 0
    slice_bytes = cfg.scatter_slice_bytes
    compact_recv = getattr(cfg, "compact_recv", False)
    recv_base_off = cfg.recv_off
    recv_slot_stride = cfg._cap.scatter_slice_bytes
    fp8_scatter = cfg.fp8_scatter
    if fp8_scatter and (not fuse or direct_lsa or compact_recv):
        raise ValueError("FP8 scatter requires non-compact fused SDMA")
    if fp8_scatter and BLOCK_N != cfg.scatter_scale_n:
        raise ValueError("scatter scale tile must match BLOCK_N")

    # The kernel body reads these as compile-time constants. They are bound to
    # scalars here, not read off ``cfg`` inside it, because FlyDSL keys its
    # compile cache on scalar closure values only: a value read through ``cfg``
    # would not be part of the key, and two configs differing only in it could
    # share a cached kernel.
    output_off = cfg.output_off
    input_scale_off = cfg.input_scale_off
    scatter_elem_bytes = cfg.scatter_elem_bytes
    scatter_scale_slice_bytes = cfg.scatter_scale_slice_bytes
    # Only the FP8 scatter has scale slots; the call raises without recv slots.
    recv_scale_slot = cfg.recv_scale_slot_off(rank) if fp8_scatter else 0
    slice_bytes_rec = cfg.slice_bytes
    # Options off by default add to the name only when on, so the default
    # kernels keep the names profiles and traces filter on.
    if chunk_bands:
        _kname_tag += f"b{chunk_bands}"
    if relaxed_rows:
        _kname_tag += "R"
    if fp8_scatter:
        _kname_tag += "F"
    # ``pipe_groups`` (``build_sdma_phases``' pipelined reduce and gather): every
    # destination's chunks are posted in chunk order and each group's last one carries
    # a remote signal, which replaces the drain and the barrier between the legs.
    if pipe_groups:
        if relaxed_rows or direct_lsa or not fuse or fp8_scatter:
            raise ValueError(
                "pipe_groups is for the plain fused SDMA scatter with BF16 on the wire"
            )
        if pipe_groups > 4 or ws > 4 or chunks % pipe_groups:
            raise ValueError(
                f"pipe_groups={pipe_groups} must be <= 4 and divide chunks={chunks}, "
                f"at world_size <= 4 (got {ws})"
            )
        if cfg.gather_bands < 8:
            raise ValueError(
                "pipe_groups keeps its counters in the gather's band counters: "
                f"gather_bands must be >= 8, got {cfg.gather_bands}"
            )
        _kname_tag += f"g{pipe_groups}"
    # The pipe's counters, in this shape's gather band counters (unused without
    # fuse_reduce_push, which the pipe excludes): 4 group tickets for the reduce, then
    # one posted-chunk count per destination.
    pipe_posted_off = cfg.gather_counter_off + 4 * 4
    pipe_group_chunks = chunks // pipe_groups if pipe_groups else 0

    _kname = (
        f"mori_fused_{(transport if fuse else 'split')}_8w_"
        f"{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_k{K}_{_kname_tag}{'f' if scale_prefetch else ''}"
        f"{'p' if emit_put else 'x'}{atomic_order[0]}_r{rank}"
    )

    @fx.struct
    class SharedStorage:
        # First, so its reads' constant offsets fit the ds_read offset field.
        if mxfp8_raw:
            S_lds: fx.Array[fx.Float8E4M3FN, 2 * Mxfp8ScaleLds.BYTES, 16]
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(name=_kname, known_block_size=[512, 1, 1])
    def kernel_gemm_scatter(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        dev_comm: Int64,
        win: Int64,
    ):
        # ---- begin pinned copy of _gemm_a8w8_8wave kernel_gemm ----
        F8_IR_t = fx.Float8E4M3FN.ir_type

        n_blocks = ceildiv(c_n, BLOCK_N)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_cur0 = lds.A_lds_cur_0
        a_cur1 = lds.A_lds_cur_1
        a_next0 = lds.A_lds_next_0
        a_next1 = lds.A_lds_next_1
        b_cur0 = lds.B_lds_cur_0
        b_cur1 = lds.B_lds_cur_1
        b_next0 = lds.B_lds_next_0
        b_next1 = lds.B_lds_next_1

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4
        if const_expr(relaxed_rows and rotated):
            raw_m, block_n = split_row_major_2d(fx.block_idx.x, n_blocks)
            block_m = fx.Int32(relaxed_order[-1])
            for ii in range_constexpr(len(relaxed_order) - 1):
                block_m = (raw_m == fx.Int32(ii)).select(
                    fx.Int32(relaxed_order[ii]), block_m
                )
        elif const_expr(rotated):
            # Destination-rotated, chunk-major tile order. Linear order finishes
            # destination 0's whole slice, then 1's, ...  -- so the last
            # destination's link only starts at the end of the GEMM and the
            # transfer cannot overlap anything. Walking (chunk, dest, n) instead
            # gets every link streaming within the first 1/(chunks*world) of the
            # GEMM. The `+ rank` rotation keeps all 8 ranks from pushing at the
            # same destination simultaneously (gcnasm's opus_direct_stripe_tile).
            # split_row_major_2d(i, n) -> (i // n, i % n)
            if const_expr(n_stripe >= n_blocks_const):
                rest, bn = split_row_major_2d(fx.block_idx.x, n_blocks)
                tile_i, dest_seq = split_row_major_2d(rest, ws)
            else:
                # gcnasm's opus_direct_stripe_tile: rotate the destination
                # every `n_stripe` tiles of the other axis rather than after a
                # whole chunk, so the peer stores of the resident blocks are
                # spread over all links instead of arriving in same-destination
                # bursts. It delays chunk completion by n_groups, which is why
                # gcnasm keeps it out of its chunked path and so do we by
                # leaving the default at 1.
                rest, n_in = split_row_major_2d(fx.block_idx.x, n_stripe)
                rest, dest_seq = split_row_major_2d(rest, ws)
                tile_i, n_grp = split_row_major_2d(rest, n_blocks // n_stripe)
                bn = n_grp * fx.Int32(n_stripe) + n_in
            dest_i = (dest_seq + fx.Int32(rank)) % fx.Int32(ws)
            block_m = dest_i * m_tiles_per_peer + tile_i
            block_n = bn
        elif const_expr(xcd_swizzle > 0):
            block_m, block_n = _xcd_swizzle_any(
                ceildiv(c_m, BLOCK_M), n_blocks, wgm=xcd_swizzle
            )
        else:
            block_m, block_n = split_row_major_2d(fx.block_idx.x, n_blocks)

        A0_gl_offset = (block_m * BLOCK_M) * K
        A1_gl_offset = (block_m * BLOCK_M + LDS_BLOCK_M) * K
        B_K_STEP = (2 * 1024) if b_preshuffled else BLOCK_K
        B0_gl_offset = (block_n * BLOCK_N) * K
        B1_gl_offset = (block_n * BLOCK_N + LDS_BLOCK_N) * K

        gA = make_fp8_buffer_tensor(A, F8_IR_t)
        gB = make_fp8_buffer_tensor(B_T, F8_IR_t)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

        gl_off_a = compute_global_swizzle(
            lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False
        )
        gl_off_b = compute_global_swizzle(
            lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=b_preshuffled
        )

        if const_expr(swap_ab):
            # Tile counts swap with the operands so Mfma's own asserts and its
            # idx() line up; the store then addresses the accumulator as
            # idx(tj, ti).
            # With the swap the instruction's B is our A, so the per-tile
            # opsel that selects a packed A byte is opsel_b on the raw atom.
            mfma_raw = Mfma16x16x128(N_TILES_B, N_TILES_A, opsel_b_per_tile=mxfp8_pack)
            mfma = _SwappedMfma(mfma_raw)
        else:
            mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
        w_pre = cco.CachedWindow(win)

        a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
        b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
        a_s2r = S2RLoader(wave_m, N_TILES_A)
        b_s2r = S2RLoader(wave_n, N_TILES_B)
        if const_expr(swap_ab and permlane and lane_transpose and not direct_lsa):
            store_c = _LaneTransposeStoreC(
                A_scale, B_scale, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B
            )
        elif const_expr(swap_ab and permlane and store_probe and not direct_lsa):
            store_c = _AdjacentLaneProbeC(
                A_scale, B_scale, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B
            )
        elif const_expr(swap_ab and permlane and not direct_lsa):
            store_c = _PermlaneStoreC(
                A_scale, B_scale, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B
            )
        elif const_expr(swap_ab and store_probe and not direct_lsa):
            store_c = _WideStoreProbeC(
                A_scale, B_scale, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B
            )
        elif const_expr(swap_ab and not direct_lsa):
            store_c = _SwapABStoreC(
                A_scale, B_scale, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B
            )
        elif const_expr(direct_lsa and swap_ab and permlane and lane_transpose):
            dest_blk = block_m // fx.Int32(m_tiles_per_peer)
            _cls = (
                _LaneTransposeUncachedPeerStoreC
                if const_expr(peer_uncached)
                else _LaneTransposeStoreC
            )
            store_c = _cls(
                A_scale,
                B_scale,
                C,
                c_m,
                c_n,
                mfma.idx,
                N_TILES_A,
                N_TILES_B,
                peer_rsrc=create_buffer_resource_from_addr(
                    wave_uniform_i64(w_pre.lsa_ptr(dest_blk, my_recv_slot)),
                    num_records_bytes=slice_bytes_rec,
                ),
                elem_base=dest_blk * fx.Int32(slice_rows) * c_n,
            )
        elif const_expr(direct_lsa and swap_ab and permlane):
            dest_blk = block_m // fx.Int32(m_tiles_per_peer)
            store_c = _PermlaneStoreC(
                A_scale,
                B_scale,
                C,
                c_m,
                c_n,
                mfma.idx,
                N_TILES_A,
                N_TILES_B,
                peer_rsrc=create_buffer_resource_from_addr(
                    wave_uniform_i64(w_pre.lsa_ptr(dest_blk, my_recv_slot)),
                    num_records_bytes=slice_bytes_rec,
                ),
                elem_base=dest_blk * fx.Int32(slice_rows) * c_n,
            )
        elif const_expr(direct_lsa and swap_ab and store_probe):
            dest_blk = block_m // fx.Int32(m_tiles_per_peer)
            store_c = _WideStoreProbeC(
                A_scale,
                B_scale,
                C,
                c_m,
                c_n,
                mfma.idx,
                N_TILES_A,
                N_TILES_B,
                peer_rsrc=create_buffer_resource_from_addr(
                    wave_uniform_i64(w_pre.lsa_ptr(dest_blk, my_recv_slot)),
                    num_records_bytes=slice_bytes_rec,
                ),
                elem_base=dest_blk * fx.Int32(slice_rows) * c_n,
            )
        elif const_expr(direct_lsa):
            # dest is uniform across the block; readfirstlane keeps the peer
            # descriptor scalar and avoids a waterfall around every store.
            dest_blk = block_m // fx.Int32(m_tiles_per_peer)
            store_c = _PeerDirectStoreC(
                A_scale,
                B_scale,
                C,
                c_m,
                c_n,
                mfma.idx,
                N_TILES_A,
                N_TILES_B,
                peer_rsrc=create_buffer_resource_from_addr(
                    wave_uniform_i64(w_pre.lsa_ptr(dest_blk, my_recv_slot)),
                    num_records_bytes=slice_bytes_rec,
                ),
                elem_base=dest_blk * fx.Int32(slice_rows) * c_n,
            )
        else:
            store_c = StoreC(
                A_scale, B_scale, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B
            )
        # Bound unconditionally: the kernel body is re-parsed by FlyDSL's AST
        # rewriter, and names that only exist inside a branch are not reliably
        # visible to a nested def afterwards (a `nonlocal` on one raised "no
        # binding" and reading one raised UnboundLocalError).
        bsk = nb0 = base_row_pre = None
        msk = base_col_pre = None
        if mxfp8:
            # Same deal as blockscale: the scales land in the accumulator during
            # the mainloop, so the epilogue must not apply them again.
            store_c._preapplied = True
            if const_expr(mxfp8_raw):
                msk = Mxfp8ScaleLds(
                    A_scale,
                    B_scale,
                    K,
                    block_m * BLOCK_M,
                    block_n * BLOCK_N,
                    wave_id,
                    wave_m * (N_TILES_A * 16),
                    wave_n * (N_TILES_B * 16),
                    lds.S_lds,
                    F8_IR_t,
                    n_tiles_a=N_TILES_A,
                    n_tiles_b=N_TILES_B,
                )
            else:
                msk = _Mxfp8ScaleK(
                    A_scale,
                    B_scale,
                    c_m,
                    N,
                    K,
                    n_tiles_a=N_TILES_A,
                    n_tiles_b=N_TILES_B,
                    row_major=mxfp8_row,
                    packed_a=mxfp8_pack,
                )
            base_row_pre = block_m * BLOCK_M + wave_m * (N_TILES_A * 16)
            base_col_pre = block_n * BLOCK_N + wave_n * (N_TILES_B * 16)
        if blockscale:
            # Set after construction rather than threading a kwarg through
            # thirteen call sites: it is a trace-time Python bool read by
            # ``const_expr`` and nothing looks at it before the first store.
            store_c._preapplied = True
            bsk = _BlockScaleK(
                A_scale, B_scale, c_m, N, K, swap_ab=swap_ab, n_tiles_a=N_TILES_A
            )
            # The B scale is one scalar per 128-column block, and each
            # accumulator set sits inside exactly one: c*0 is block
            # ``block_n * (BLOCK_N // 128)``, c*1 the next.
            nb0 = block_n * fx.Int32(BLOCK_N // 128)
            # Same expression the epilogue rebuilds at ``base_row`` below; the
            # rescale needs it one loop earlier.
            base_row_pre = block_m * BLOCK_M + wave_m * (N_TILES_A * 16)
        # No second accumulator: the running sum lives in the MFMA registers,
        # rescaled between K-blocks (see _BlockScaleK).
        prev_scales = None

        c00_frag = [mfma.zero_value] * N_ACCUMS
        c01_frag = [mfma.zero_value] * N_ACCUMS
        c10_frag = [mfma.zero_value] * N_ACCUMS
        c11_frag = [mfma.zero_value] * N_ACCUMS

        if const_expr(mxfp8_raw):
            # Ahead of the prologue's tile loads, so its waits cover these too.
            for chunk in range_constexpr(min(2, n_scale_chunks)):
                msk.dma(chunk)
        b_g2s.load(b_cur0, B0_gl_offset + 0 * B_K_STEP)
        a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
        b_g2s.load(b_cur1, B1_gl_offset + 0 * B_K_STEP)
        a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)

        if wave_m == 1:
            rocdl.s_barrier()

        wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)

        b_g2s.load(b_next0, B0_gl_offset + 1 * B_K_STEP)
        a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
        b_g2s.load(b_next1, B1_gl_offset + 1 * B_K_STEP)

        wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

        sc_next = None
        if const_expr(scale_prefetch):
            sc_next = msk.step(base_row_pre, base_col_pre, 0, LDS_BLOCK_M, LDS_BLOCK_N)
        for k in range_constexpr(K_ITERS - 2):
            if blockscale:
                (c00_frag, c01_frag, c10_frag, c11_frag), prev_scales = bsk.rescale_for(
                    k,
                    (c00_frag, c01_frag, c10_frag, c11_frag),
                    prev_scales,
                    base_row=base_row_pre,
                    nb0=nb0,
                    idx_fn=mfma.idx,
                    n_tiles_b=N_TILES_B,
                    lds_block_m=LDS_BLOCK_M,
                )
            msa0 = msa1 = msb0 = msb1 = None
            if const_expr(scale_prefetch):
                msa0, msa1, msb0, msb1 = sc_next
                sc_next = msk.step(
                    base_row_pre, base_col_pre, k + 1, LDS_BLOCK_M, LDS_BLOCK_N
                )
            elif mxfp8:
                msa0, msa1, msb0, msb1 = msk.step(
                    base_row_pre, base_col_pre, k, LDS_BLOCK_M, LDS_BLOCK_N
                )
            b0_frag = b_s2r.load(b_cur0, preshuffled=b_preshuffled)
            a0_frag = a_s2r.load(a_cur0)
            a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
            # The leading wave group refills the B0 slot just read one stage
            # after the barrier the lagging group's S0 pairs with; make the
            # reads complete before advertising it.
            read_done_barrier()
            if const_expr(
                mxfp8_raw
                and k > 0
                and k % Mxfp8ScaleLds.CHUNK == 0
                and k // Mxfp8ScaleLds.CHUNK + 1 < n_scale_chunks
            ):
                # The slot last held chunk k // CHUNK - 1, whose final reads
                # both wave groups drained before this barrier.
                msk.dma(k // Mxfp8ScaleLds.CHUNK + 1)

            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag, scale_a=msa0, scale_b=msb0)

            b1_frag = b_s2r.load(b_cur1, preshuffled=b_preshuffled)
            b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * B_K_STEP)
            rocdl.s_barrier()

            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, scale_a=msa0, scale_b=msb1)

            a1_frag = a_s2r.load(a_cur1)
            a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
            rocdl.s_barrier()

            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, scale_a=msa1, scale_b=msb0)

            b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * B_K_STEP)
            # Covers a_next1: only B + A + B loads are issued after it, so the
            # count may be at most A + 2B. The original 2A + B is that exactly
            # at 256x256 (A = B = 2) and one too many at 256x128 (A=2, B=1),
            # where a_next1's second load -- rows 64..127 of A1, read by the
            # wave_m == 1 waves next step -- went uncovered. It used to be
            # retired anyway by the wait for step k+1's own scales, issued
            # after it; scale_prefetch issues those a step earlier, before
            # a_next1, and that cover went with them. min() leaves 256x256's
            # code as it was. (Lowering it to A+B-1 was once the fix for the
            # large-grid corruption, but that only made the peeled tail's
            # tiles land sooner; the tail now drains them itself, below.)
            wait_barrier(
                min(
                    2 * N_LDS_STEPS_A + N_LDS_STEPS_B, N_LDS_STEPS_A + 2 * N_LDS_STEPS_B
                )
            )

            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, scale_a=msa1, scale_b=msb1)

            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

        # Step k = K_ITERS - 2
        if blockscale:
            (c00_frag, c01_frag, c10_frag, c11_frag), prev_scales = bsk.rescale_for(
                K_ITERS - 2,
                (c00_frag, c01_frag, c10_frag, c11_frag),
                prev_scales,
                base_row=base_row_pre,
                nb0=nb0,
                idx_fn=mfma.idx,
                n_tiles_b=N_TILES_B,
                lds_block_m=LDS_BLOCK_M,
            )
        msa0 = msa1 = msb0 = msb1 = None
        if const_expr(scale_prefetch):
            msa0, msa1, msb0, msb1 = sc_next
            sc_next = msk.step(
                base_row_pre, base_col_pre, K_ITERS - 1, LDS_BLOCK_M, LDS_BLOCK_N
            )
        elif mxfp8:
            msa0, msa1, msb0, msb1 = msk.step(
                base_row_pre, base_col_pre, K_ITERS - 2, LDS_BLOCK_M, LDS_BLOCK_N
            )
        b0_frag = b_s2r.load(b_cur0, preshuffled=b_preshuffled)
        a0_frag = a_s2r.load(a_cur0)
        # The peeled steps pre-read step K_ITERS - 1's B0 (end of this step)
        # and A0 (top of the next), both before the last step's
        # wait_barrier(0). Drain their producers here. At K=256 the main loop
        # runs zero times, so no count inside it can cover this. The last
        # step's wait stays: it still covers the final A1, issued below.
        wait_barrier(0)

        c00_frag = mfma.call(a0_frag, b0_frag, c00_frag, scale_a=msa0, scale_b=msb0)

        b1_frag = b_s2r.load(b_cur1, preshuffled=b_preshuffled)
        rocdl.s_barrier()

        c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, scale_a=msa0, scale_b=msb1)

        a1_frag = a_s2r.load(a_cur1)
        a_g2s.load(a_next1, A1_gl_offset + (K_ITERS - 1) * BLOCK_K)
        rocdl.s_barrier()

        c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, scale_a=msa1, scale_b=msb0)

        b0_frag = b_s2r.load(b_next0, preshuffled=b_preshuffled)
        rocdl.s_barrier()

        c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, scale_a=msa1, scale_b=msb1)

        a_cur0, a_next0 = a_next0, a_cur0
        a_cur1, a_next1 = a_next1, a_cur1
        b_cur0, b_next0 = b_next0, b_cur0
        b_cur1, b_next1 = b_next1, b_cur1

        # Step k = K_ITERS - 1
        if blockscale:
            (c00_frag, c01_frag, c10_frag, c11_frag), prev_scales = bsk.rescale_for(
                K_ITERS - 1,
                (c00_frag, c01_frag, c10_frag, c11_frag),
                prev_scales,
                base_row=base_row_pre,
                nb0=nb0,
                idx_fn=mfma.idx,
                n_tiles_b=N_TILES_B,
                lds_block_m=LDS_BLOCK_M,
            )
        msa0 = msa1 = msb0 = msb1 = None
        if const_expr(scale_prefetch):
            msa0, msa1, msb0, msb1 = sc_next
        elif mxfp8:
            msa0, msa1, msb0, msb1 = msk.step(
                base_row_pre, base_col_pre, K_ITERS - 1, LDS_BLOCK_M, LDS_BLOCK_N
            )
        a0_frag = a_s2r.load(a_cur0)
        wait_barrier(0)

        c00_frag = mfma.call(a0_frag, b0_frag, c00_frag, scale_a=msa0, scale_b=msb0)

        b1_frag = b_s2r.load(b_cur1, preshuffled=b_preshuffled)
        rocdl.s_barrier()

        c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, scale_a=msa0, scale_b=msb1)

        a1_frag = a_s2r.load(a_cur1)
        rocdl.s_barrier()

        rocdl.s_setprio(1)
        c10_frag = mfma.call(
            a1_frag, b0_frag, c10_frag, set_prio=False, scale_a=msa1, scale_b=msb0
        )
        c11_frag = mfma.call(
            a1_frag, b1_frag, c11_frag, set_prio=False, scale_a=msa1, scale_b=msb1
        )
        rocdl.s_setprio(0)
        rocdl.s_barrier()

        if blockscale:
            # Undo the rescaling invariant: the accumulator holds the true sum
            # divided by the last K-block's scale. store_c._preapplied makes the
            # epilogue skip its own scale loads.
            c00_frag, c01_frag, c10_frag, c11_frag = bsk.final_scale(
                (c00_frag, c01_frag, c10_frag, c11_frag),
                prev_scales,
                idx_fn=mfma.idx,
                n_tiles_b=N_TILES_B,
            )

        wave_n_offset = wave_n * (N_TILES_B * 16)
        wave_m_offset = wave_m * (N_TILES_A * 16)
        base_row = block_m * BLOCK_M + wave_m_offset
        base_col = block_n * BLOCK_N + wave_n_offset

        # Close the half-wave barrier pairing the prologue opened. Its
        # `if wave_m == 1: s_barrier()` gives waves 4-7 one extra barrier, and
        # s_barrier is a counting rendezvous, so from then on waves 0-3 run one
        # phase ahead -- which is the intended stagger for the double-buffered
        # main loop, and wrong for anything that comes after it. gcnasm closes
        # the pair here too and does it unconditionally
        # (opus_gemm_a2a_lsa/gemm_a16w16_quad_subtile_kernel_template.hpp:693,
        # outside its `if constexpr (ChunkFused)`); aiter's 8-wave kernel opens
        # the stagger at gemm_a8w8_8wave.py:449 and never closes it.
        #
        # Not gated on `fuse`: with the offset live, `wait_barrier(0)` after
        # store_c does not mean "every wave's C tile has retired" -- it
        # rendezvouses waves 0-3, which hold thread 0 and therefore the counter
        # and the transfer, with waves 4-7 still sitting at the previous barrier,
        # before their stores. That is what made --chunks 2 fail one run in
        # three. The split path has nothing after store_c so it cannot observe
        # the imbalance today, but leaving the counts unbalanced makes the next
        # thing added after the epilogue silently wrong, which is exactly how
        # this bug got here.
        if wave_m == 0:
            rocdl.s_barrier()

        if const_expr(hoist_scales) and hasattr(store_c, "store_all"):
            store_c.store_all(
                [
                    (c00_frag, 0, 0),
                    (c01_frag, 0, 1),
                    (c10_frag, 1, 0),
                    (c11_frag, 1, 1),
                ],
                base_row,
                base_col,
                LDS_BLOCK_M,
                LDS_BLOCK_N,
            )
        else:
            store_c.store(c00_frag, base_row + 0, base_col + 0)
            store_c.store(c01_frag, base_row + 0, base_col + LDS_BLOCK_N)
            store_c.store(c10_frag, base_row + LDS_BLOCK_M, base_col + 0)
            store_c.store(c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)
        # ---- end pinned copy ----

        if const_expr(fp8_scatter):
            # Reuse the BF16 output region as GEMM staging, then
            # compress each completed tile before electing its SDMA producer.
            # Sixteen lanes own a 256-column row segment; no inter-CTA amax.
            wait_barrier(0)
            qsrc = create_buffer_resource_from_addr(
                wave_uniform_i64(w_pre.lsa_ptr(rank, output_off))
            )
            qdst = create_buffer_resource_from_addr(
                wave_uniform_i64(w_pre.lsa_ptr(rank, in_off))
            )
            qscale = create_buffer_resource_from_addr(
                wave_uniform_i64(w_pre.lsa_ptr(rank, input_scale_off))
            )
            qlane = fx.thread_idx.x % 16
            qrow = fx.thread_idx.x // 16
            for rr in range_constexpr(BLOCK_M // 32):
                row = block_m * BLOCK_M + qrow + rr * 32
                if row < M:
                    col = block_n * BLOCK_N + qlane * 16
                    pos = row * N + col
                    halves = [
                        Vec(
                            buffer_load(
                                qsrc, pos // 2 + hh * 4, vec_width=4, dtype=i32_type()
                            )
                        )
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                        for hh in range_constexpr(2)
                    ]
                    amax = fx.Float32(0.0)
                    for hh in range_constexpr(2):
                        for ee in range_constexpr(8):
                            v = halves[hh][ee]
                            amax = amax.maximumf(v.maximumf(-v))
                    for delta in (1, 2, 4, 8):
                        amax = amax.maximumf(
                            _bpermute_f32(amax, (fx.thread_idx.x % 64) ^ delta)
                        )
                    scale = (amax == fx.Float32(0.0)).select(
                        fx.Float32(1.0), amax / fx.Float32(448.0)
                    )
                    inv = fx.Float32(1.0) / scale
                    words = []
                    for hh in range_constexpr(2):
                        q = _pack8_fp8(
                            [halves[hh][ee] * inv for ee in range_constexpr(8)]
                        )
                        words += [q[0], q[1]]
                    buffer_store(
                        fx.Vector.from_elements(words, fx.Int32), qdst, pos // 4
                    )
                    if qlane == 0:
                        buffer_store(scale, qscale, row * (N // BLOCK_N) + block_n)

        if const_expr(direct_lsa):
            # Publish the peer stores from the blocks that made them. This is the
            # one thing Direct LSA cannot inherit from the split path: in the LSA
            # 2-stage all-reduce the producing kernel fences (ar/kernels_lsa.py,
            # every lane of every block, right after the tmp stores), whereas
            # here the producer is the GEMM and the only fence was in the
            # separate barrier kernel -- one block, hence one XCD's L2 out of
            # eight. The other seven XCDs kept the peer-homed lines dirty and the
            # LSA flag, being a system-scope atomic, overtook them.
            wait_barrier(0)
            # leaderOnly is legal here only because the barrier pair above is
            # now closed: wait_barrier(0) really does mean every wave's stores
            # have retired into this CU's L2, so one wave writing it back covers
            # all eight. It was measured as incorrect before that fix, which is
            # what made it look like a per-wave release was mandatory.
            raw_cco.cco_system_fence(fx.Int32(1 if direct_fence == "leader" else 0))

        if const_expr(fuse and not direct_lsa and relaxed_rows):
            # A tile can contribute to two owners and to two chunk boundaries.
            # Count tile/segment intersections instead of requiring row slices
            # to be multiples of BLOCK_M. Only boundary tiles publish twice.
            wait_barrier(0)
            ctr_base = fx.Int64(w_pre.lsa_ptr(rank, counter_off))
            lock_base = fx.Int64(w_pre.lsa_ptr(rank, lock_off))
            sdma = cco.DevComm(dev_comm).sdma()
            if fx.thread_idx.x == 0:
                row_lo = block_m * fx.Int32(BLOCK_M)
                row_end = row_lo + fx.Int32(BLOCK_M)
                row_hi = (row_end < fx.Int32(M)).select(row_end, fx.Int32(M))
                dest_begin = row_lo // fx.Int32(slice_rows)
                dest_end = (row_hi - 1) // fx.Int32(slice_rows)
                for dest in range(dest_begin, dest_end + 1):
                    local_lo = row_lo - dest * fx.Int32(slice_rows)
                    local_lo = (local_lo > 0).select(local_lo, fx.Int32(0))
                    local_hi = row_hi - dest * fx.Int32(slice_rows)
                    local_hi = (local_hi < fx.Int32(slice_rows)).select(
                        local_hi, fx.Int32(slice_rows)
                    )
                    first_chunk = local_lo // fx.Int32(m_tiles_per_chunk * BLOCK_M)
                    last_chunk = (local_hi - 1) // fx.Int32(m_tiles_per_chunk * BLOCK_M)
                    for chunk in range(first_chunk, last_chunk + 1):
                        seg_lo = chunk * fx.Int32(m_tiles_per_chunk * BLOCK_M)
                        seg_end = seg_lo + fx.Int32(m_tiles_per_chunk * BLOCK_M)
                        seg_hi = (seg_end < fx.Int32(slice_rows)).select(
                            seg_end, fx.Int32(slice_rows)
                        )
                        global_lo = dest * fx.Int32(slice_rows) + seg_lo
                        global_hi = dest * fx.Int32(slice_rows) + seg_hi
                        expected = (
                            (global_hi + BLOCK_M - 1) // BLOCK_M - global_lo // BLOCK_M
                        ) * fx.Int32(n_blocks_const)
                        slot = dest * fx.Int32(chunks) + chunk
                        ctr = signal_ptr(ctr_base + fx.Int64(slot) * 4)
                        seq = (
                            fx.Int32(atomic_add_u32(ctr, 1, ordering=atomic_order)) + 1
                        )
                        if seq % expected == 0:
                            if dest != fx.Int32(rank):
                                lock = signal_ptr(lock_base + fx.Int64(dest) * 4)
                                _acquire_peer_lock(lock)
                                byte_off = fx.Int64(seg_lo) * fx.Int64(
                                    N * scatter_elem_bytes
                                )
                                sdma.put(
                                    dest,
                                    win,
                                    fx.Int64(my_recv_slot) + byte_off,
                                    win,
                                    fx.Int64(in_off)
                                    + fx.Int64(global_lo)
                                    * fx.Int64(N * scatter_elem_bytes),
                                    fx.Int64(seg_hi - seg_lo)
                                    * fx.Int64(N * scatter_elem_bytes),
                                    dest % fx.Int32(sdma_queues),
                                    coop=cco.CoopScope.THREAD,
                                    signal=False,
                                )
                                if const_expr(fp8_scatter):
                                    sdma.put(
                                        dest,
                                        win,
                                        fx.Int64(recv_scale_slot)
                                        + fx.Int64(seg_lo)
                                        * fx.Int64((N // BLOCK_N) * 4),
                                        win,
                                        fx.Int64(input_scale_off)
                                        + fx.Int64(global_lo)
                                        * fx.Int64((N // BLOCK_N) * 4),
                                        fx.Int64(seg_hi - seg_lo)
                                        * fx.Int64((N // BLOCK_N) * 4),
                                        dest % fx.Int32(sdma_queues),
                                        coop=cco.CoopScope.THREAD,
                                        signal=False,
                                    )
                                atomic_store_u32(lock, 0)
            fgpu.barrier()

        if const_expr(fuse and not direct_lsa and not relaxed_rows):
            # Retire every lane's C stores, then agree block-wide that they are
            # retired. `wait_barrier` is aiter's own `s_waitcnt vmcnt(0);
            # s_barrier` pair, reused so the tail matches the main loop's idiom.
            wait_barrier(0)
            # No explicit release here, because the counter below already is one.
            # The `acq_rel` atomic_add emits its own `buffer_wbl2`/`buffer_inv`
            # pair -- on thread 0 only -- so an added `__threadfence_system` does
            # the same work again, per lane. gcnasm's `opus_chunk_sdma_submit`
            # has the same shape and no fence, which is what pointed at this.
            #
            # Measured at m=16384 blockscale on 8 ranks, twice each: no fence
            # 1143.5/1144.8us, agent 1797.0/1798.5, system 1936.1/1937.5 -- all
            # three at relL2 2.350e-3. The fences cost 650-790us and moved
            # accuracy by nothing.

            # Both bases are rank-local and constant-offset, so they are the same
            # for every thread; taking them here rather than inside the `if` also
            # keeps the window out of the if's captured state, which has to be
            # single MLIR values (see cco.CachedWindow).
            ctr_base = fx.Int64(w_pre.lsa_ptr(rank, counter_off))
            lock_base = fx.Int64(w_pre.lsa_ptr(rank, lock_off))
            posted_base = fx.Int64(w_pre.lsa_ptr(rank, pipe_posted_off))
            sdma = cco.DevComm(dev_comm).sdma()
            if fx.thread_idx.x == 0:
                dest = block_m // fx.Int32(m_tiles_per_peer)
                chunk = (block_m % fx.Int32(m_tiles_per_peer)) // fx.Int32(
                    m_tiles_per_chunk
                )
                slot = dest * fx.Int32(chunks) + chunk
                ctr = signal_ptr(ctr_base + fx.Int64(slot) * fx.Int64(4))
                seq = fx.Int32(
                    atomic_add_u32(ctr, 1, ordering=atomic_order)
                ) + fx.Int32(1)
                # Monotonic: the counters are never reset, so "last tile of this
                # chunk, this epoch" is a modulo test rather than a compare. Same
                # reason the barrier flags in ar/kernels_lsa are never reset -- it
                # is what makes graph replay behave like a fresh launch.
                ready_tiles = fx.Int32(tiles_per_chunk)
                put_bytes = fx.Int64(chunk_bytes)
                if const_expr(chunk_bands > 0):
                    remaining_bands = fx.Int32(m_tiles_per_peer) - chunk * fx.Int32(
                        m_tiles_per_chunk
                    )
                    live_bands = (remaining_bands < fx.Int32(m_tiles_per_chunk)).select(
                        remaining_bands, fx.Int32(m_tiles_per_chunk)
                    )
                    ready_tiles = live_bands * fx.Int32(n_blocks_const)
                    put_bytes = fx.Int64(live_bands) * fx.Int64(
                        BLOCK_M * N * scatter_elem_bytes
                    )
                if seq % ready_tiles == fx.Int32(0):
                    if const_expr(emit_put) and dest != fx.Int32(rank):
                        # One queue per destination. Two chunks of the same
                        # destination can be elected at nearly the same moment and
                        # will then post to the same queue; that serialises the
                        # short issue only, and they share one xGMI link either
                        # way, so a queue each would buy nothing.
                        off = fx.Int64(chunk) * fx.Int64(chunk_bytes)
                        remote_recv_slot = fx.Int64(my_recv_slot)
                        if const_expr(compact_recv):
                            remote_index = (fx.Int32(rank) < dest).select(
                                fx.Int32(rank), fx.Int32(rank - 1)
                            )
                            remote_recv_slot = fx.Int64(recv_base_off) + fx.Int64(
                                remote_index
                            ) * fx.Int64(recv_slot_stride)
                        lock = signal_ptr(lock_base + fx.Int64(dest) * fx.Int64(4))
                        if const_expr(pipe_groups > 0):
                            posted = signal_ptr(
                                posted_base + fx.Int64(dest) * fx.Int64(4)
                            )
                            _wait_posted_turn(posted, chunk, chunks)
                        if const_expr(chunks > 1):
                            _acquire_peer_lock(lock)
                        if const_expr(pipe_groups > 0):
                            # A group's last chunk carries a remote signal: one
                            # ATOMIC into the peer's signal_slot(rank, queue), which
                            # the pipelined reduce waits on.
                            if (chunk + fx.Int32(1)) % fx.Int32(
                                pipe_group_chunks
                            ) == fx.Int32(0):
                                sdma.put(
                                    dest,
                                    win,
                                    remote_recv_slot + off,
                                    win,
                                    fx.Int64(in_off)
                                    + fx.Int64(dest) * fx.Int64(slice_bytes)
                                    + off,
                                    put_bytes,
                                    dest % fx.Int32(sdma_queues),
                                    coop=cco.CoopScope.THREAD,
                                    local_signal=False,
                                    remote_signal=True,
                                )
                            else:
                                sdma.put(
                                    dest,
                                    win,
                                    remote_recv_slot + off,
                                    win,
                                    fx.Int64(in_off)
                                    + fx.Int64(dest) * fx.Int64(slice_bytes)
                                    + off,
                                    put_bytes,
                                    dest % fx.Int32(sdma_queues),
                                    coop=cco.CoopScope.THREAD,
                                    signal=False,
                                )
                            atomic_add_u32(posted, 1, ordering="release")
                        else:
                            sdma.put(
                                dest,
                                win,
                                remote_recv_slot + off,
                                win,
                                fx.Int64(in_off)
                                + fx.Int64(dest) * fx.Int64(slice_bytes)
                                + off,
                                put_bytes,
                                # Queues are per (source, destination) pair, so
                                # every peer gets its own even at sdma_queues=1;
                                # allocating one per peer *per pair* only wastes
                                # hardware queues. See build_sdma_phases.
                                dest % fx.Int32(sdma_queues),
                                coop=cco.CoopScope.THREAD,
                                signal=False,
                            )
                        if const_expr(fp8_scatter):
                            scale_off = fx.Int64(
                                chunk * m_tiles_per_chunk * BLOCK_M
                            ) * fx.Int64((N // BLOCK_N) * 4)
                            sdma.put(
                                dest,
                                win,
                                fx.Int64(recv_scale_slot) + scale_off,
                                win,
                                fx.Int64(input_scale_off)
                                + fx.Int64(dest) * fx.Int64(scatter_scale_slice_bytes)
                                + scale_off,
                                put_bytes * fx.Int64(4) // fx.Int64(BLOCK_N),
                                dest % fx.Int32(sdma_queues),
                                coop=cco.CoopScope.THREAD,
                                signal=False,
                            )
                        if const_expr(chunks > 1):
                            atomic_store_u32(lock, 0)
            # gcnasm closes its ChunkFused epilogue with a barrier here; its
            # README lists removing it as a rejected experiment that deadlocked.
            fgpu.barrier()

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        dev_comm: Int64,
        win: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        kernel_gemm_scatter(
            A,
            B_T,
            C,
            A_scale,
            B_scale,
            c_m,
            c_n,
            dev_comm,
            win,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


__all__ = ["compile_fused_gemm_scatter", "BLOCK_K"]
