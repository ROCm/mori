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
"""The split path's second launch: the all-gather of this rank's rows by the copy engines.

One block, after the GEMM has stored this rank's tiles into its own rows of the receive
buffer (``epilogue=4``). A system-scope release first (the GEMM's rows written back for the
copy engines, which read memory, not the GEMM's caches). Then the thread of each peer: this
rank's credit into that peer's first credit line (this rank has started the call, i.e.
finished reading the previous result), that peer's credit awaited in this rank's own line,
one put of this rank's rows to that peer on queue 0, and that queue drained. Then the
completion barrier of ``kernels_done.py``: a system-scope release, this call's number into
this rank's slot of every rank's flags, a poll of its own flags until every rank's has
arrived, an acquire, and the call recorded as finished. After this kernel every peer's rows
are in this rank's receive buffer. All state starts at zero and only grows, so calls capture
in graphs.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr
from flydsl.expr import gpu as fgpu
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.ops.gemm_ar._compat import (
    local_store_u32,
    signal_ptr,
    signal_store_u32,
)
from mori.ops.gemm_ar_gfx1250._gfx1250_common import (
    A2A_CTRL_CREDIT,
    A2A_CTRL_FLAG,
    A2A_CTRL_SIG,
    load_u32_plain,
    poll_u32_ge,
)

from .kernels_done import THREADS, WAVE, _fence


def build_gather(world_size: int, credit: bool = True):
    """``run(win, rank, slot_off, slot_bytes, ctrl, dev_comm, stream)``: the gather of this
    rank's rows (``slot_bytes`` at byte ``slot_off`` of the window, the same offset in every
    rank's window) to every peer; ``ctrl`` is the control region's byte offset, ``dev_comm``
    the device communicator's address. ``credit=False`` drops the receive-buffer credit (only
    for the test that shows the credit is what keeps the race away)."""

    def lsa(base, stride, rank, off):
        return base + fx.Int64(rank) * stride + off

    @flyc.kernel(
        name=f"gemm_ag_gfx1250_gather_w{world_size}{'' if credit else '_nc'}",
        known_block_size=[THREADS, 1, 1],
    )
    def k_gather(
        win: Int64,
        rank: fx.Int32,
        slot_off: Int64,
        slot_bytes: Int64,
        ctrl: Int64,
        dev_comm: Int64,
    ):
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        base, stride = w.base, w.stride
        sdma = cco.DevComm(dev_comm).sdma()
        fptr = signal_ptr(lsa(base, stride, rank, ctrl + fx.Int64(A2A_CTRL_FLAG)))
        flag = fx.Int32(load_u32_plain(fptr)) + fx.Int32(1)
        if tid < WAVE:
            _fence("release")
        if tid < world_size:
            if fx.Int32(tid) != rank:
                if const_expr(credit):
                    # this rank's credit in the peer's first line, the peer's in ours
                    signal_store_u32(
                        signal_ptr(
                            lsa(base, stride, tid, ctrl + fx.Int64(A2A_CTRL_CREDIT))
                            + fx.Int64(rank) * fx.Int64(4)
                        ),
                        flag,
                    )
                    poll_u32_ge(
                        signal_ptr(
                            lsa(base, stride, rank, ctrl + fx.Int64(A2A_CTRL_CREDIT))
                            + fx.Int64(tid) * fx.Int64(4)
                        ),
                        flag,
                    )
                sdma.put(
                    fx.Int32(tid),
                    win,
                    slot_off,
                    win,
                    slot_off,
                    slot_bytes,
                    fx.Int32(0),
                    coop=cco.CoopScope.THREAD,
                    local_signal=False,
                )
                sdma.quiet_queue(fx.Int32(tid), fx.Int32(0))
        if tid < WAVE:
            _fence("release")
        if tid < world_size:
            signal_store_u32(
                signal_ptr(
                    lsa(base, stride, tid, ctrl + fx.Int64(A2A_CTRL_SIG))
                    + fx.Int64(rank) * fx.Int64(4)
                ),
                flag,
            )
            poll_u32_ge(
                signal_ptr(
                    lsa(base, stride, rank, ctrl + fx.Int64(A2A_CTRL_SIG))
                    + fx.Int64(tid) * fx.Int64(4)
                ),
                flag,
            )
        if tid < WAVE:
            _fence("acquire")
        fgpu.barrier()
        if tid == 0:
            local_store_u32(fptr, flag)

    @flyc.jit
    def run(
        win: Int64,
        rank: fx.Int32,
        slot_off: Int64,
        slot_bytes: Int64,
        ctrl: Int64,
        dev_comm: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        k_gather(win, rank, slot_off, slot_bytes, ctrl, dev_comm).launch(
            grid=(1, 1, 1), block=[THREADS, 1, 1], stream=stream
        )

    return run
