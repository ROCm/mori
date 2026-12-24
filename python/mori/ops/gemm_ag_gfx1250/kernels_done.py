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
"""A call's second launch: the completion barrier of the GEMM + all-gather.

One block, as the all-to-all op's (``gemm_a2a_gfx1250/kernels_done.py``) with one addition
for the copy-engine transport. With ``sdma``, the thread of each peer first waits until
every put this rank posted to that peer has landed (``quiet``: the GEMM's epilogue posted
them, on any of the queues). Then a system-scope release (a kernel's end fences at agent
scope only), this call's number into this rank's slot of every rank's flags, a poll of its
own flags until every rank's has arrived (system scope), an acquire, and the call recorded
as finished (the next call's number derives from it). After this kernel every peer's rows
are in this rank's receive buffer. All state starts at zero and only grows, so calls
capture in graphs.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr
from flydsl.expr import gpu as fgpu
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.ops.gemm_ar import _compat
from mori.ops.gemm_ar._compat import (
    local_store_u32,
    signal_ptr,
    signal_store_u32,
)
from mori.ops.gemm_ar_gfx1250._gfx1250_common import (
    A2A_CTRL_FLAG,
    A2A_CTRL_SIG,
    load_u32_plain,
    poll_u32_ge,
)

THREADS = 64
WAVE = 32


def _fence(ordering: str) -> None:
    """A system-scope fence (``global_wb`` / ``global_inv`` at system scope)."""
    _compat._llvm_d.fence(
        getattr(_compat._llvm_d.AtomicOrdering, ordering), syncscope=""
    )


def build_done(world_size: int, sdma: bool):
    """``run(win, rank, ctrl, dev_comm, stream)``: the completion barrier; ``ctrl`` is the
    control region's byte offset in the window, ``dev_comm`` the device communicator's
    address (read only with ``sdma``)."""

    # Helpers take the window's base and stride, not the CachedWindow: an scf.if cannot
    # carry a CachedWindow as state.
    def signal_and_wait(base, stride, ctrl, rank, tid, flag):
        signal_store_u32(
            signal_ptr(
                base
                + fx.Int64(tid) * stride
                + ctrl
                + fx.Int64(A2A_CTRL_SIG)
                + fx.Int64(rank) * fx.Int64(4)
            ),
            flag,
        )
        poll_u32_ge(
            signal_ptr(
                base
                + fx.Int64(rank) * stride
                + ctrl
                + fx.Int64(A2A_CTRL_SIG)
                + fx.Int64(tid) * fx.Int64(4)
            ),
            flag,
        )

    def drain(dev_comm, tid):
        cco.DevComm(dev_comm).sdma().quiet(fx.Int32(tid), coop=cco.CoopScope.THREAD)

    @flyc.kernel(
        name=f"gemm_ag_gfx1250_done_w{world_size}{'_sdma' if sdma else ''}",
        known_block_size=[THREADS, 1, 1],
    )
    def k_done(win: Int64, rank: fx.Int32, ctrl: Int64, dev_comm: Int64):
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        base, stride = w.base, w.stride
        fptr = signal_ptr(
            base + fx.Int64(rank) * stride + ctrl + fx.Int64(A2A_CTRL_FLAG)
        )
        flag = fx.Int32(load_u32_plain(fptr)) + fx.Int32(1)
        if const_expr(sdma):
            if tid < world_size:
                if fx.Int32(tid) != rank:
                    drain(dev_comm, tid)
        if tid < WAVE:
            _fence("release")
        if tid < world_size:
            signal_and_wait(base, stride, ctrl, rank, tid, flag)
        if tid < WAVE:
            _fence("acquire")
        fgpu.barrier()
        if tid == 0:
            local_store_u32(fptr, flag)

    @flyc.jit
    def run(
        win: Int64,
        rank: fx.Int32,
        ctrl: Int64,
        dev_comm: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        k_done(win, rank, ctrl, dev_comm).launch(
            grid=(1, 1, 1), block=[THREADS, 1, 1], stream=stream
        )

    return run
