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
"""The one-block kernels around the all-to-all + GEMM's GEMM.

``build_post`` (a call's first launch): a system-scope release (the caller wrote the send
slabs with an ordinary kernel, and the copy engines read memory, not this GPU's caches),
then thread ``t < W``, ``t != rank``, puts this rank's scale slab for rank ``t`` into
``t``'s receive scales for this rank, then its data slab for ``t`` in bands, each put
with the copy engine's trailing signal on ``t``'s counter for this rank. Everything goes
on one queue, in order, so a band's signal means the scales and every earlier band have
landed too. The kernel ends without waiting for the copies.

``build_arm`` (once, in the constructor, with nothing in flight): the address of every
source's signal counter on this rank, and the count it stands at, into the control region.

``build_done`` (a call's last launch): the closing barrier. Thread ``t`` drains this rank's
puts to rank ``t`` (its send slabs may be refilled after the call), then records where
source ``t``'s counter stands: every band of this call has landed (every tile waited for
its rows' band from every source), and no band of the next call can have (a source posts
the next call only after this barrier). Then a system-scope release, this call's number
into this rank's slot of every rank's flags, a poll of its own flags until every rank's
has arrived, an acquire (no line of a receive slab read before survives into the next
call's reads), and the call recorded as finished. No rank starts a call before every rank
has finished the previous one, so a send slab or a receive slab is never written while a
peer still reads it: the epoch, no credit.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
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
    A2AG_CTRL_SIGADDR,
    A2AG_CTRL_SIGBASE,
    load_u32_plain,
    load_u64_plain,
    poll_u32_ge,
)

from .layout import SDMA_QUEUE

THREADS = 64
WAVE = 32


def _fence(ordering: str) -> None:
    """A system-scope fence (``global_wb`` / ``global_inv`` at system scope)."""
    _compat._llvm_d.fence(
        getattr(_compat._llvm_d.AtomicOrdering, ordering), syncscope=""
    )


def _store_u64(ptr, value) -> None:
    _compat._llvm_d.store(fx.Int64(value).ir_value(), ptr, alignment=8)


def _load_counter(ptr):
    """A copy-engine signal counter's low word, at system scope (as cco's ``waitSignal``
    and the GEMM's waits read it: the engines write it, no cache of this GPU does)."""
    return _compat._llvm_d.load(
        _compat.i32_type(),
        ptr,
        alignment=4,
        ordering=_compat._llvm_d.AtomicOrdering.monotonic,
        syncscope="",
    )


def build_post(world_size: int, ks: int, m: int, bands: tuple):
    """``run(win, rank, oper, dev_comm, stream)``: the puts of a call of ``m`` rows (a
    shard of ``ks`` columns, ``bands`` ``((first row, rows), ...)``); ``oper`` is the
    operand region's byte offset in the window (the same on every rank)."""
    ws = world_size
    ss = ks // 32
    slab, slab_s = m * ks, m * ss
    recv = ws * slab  # the receive slabs, after the send slabs
    send_s = 2 * ws * slab  # then the scales
    recv_s = send_s + ws * slab_s

    def post_peer(sdma, win, rank, oper, t):
        """Thread ``t``'s puts (a helper: plain Python, not rewritten)."""
        t = fx.Int32(t)
        q = fx.Int32(SDMA_QUEUE)
        sdma.put(
            t,
            win,
            oper + fx.Int64(recv_s) + fx.Int64(rank) * fx.Int64(slab_s),
            win,
            oper + fx.Int64(send_s) + fx.Int64(t) * fx.Int64(slab_s),
            fx.Int64(slab_s),
            q,
            coop=cco.CoopScope.THREAD,
            local_signal=False,
        )
        for r0, rows in bands:
            sdma.put(
                t,
                win,
                oper + fx.Int64(recv + r0 * ks) + fx.Int64(rank) * fx.Int64(slab),
                win,
                oper + fx.Int64(r0 * ks) + fx.Int64(t) * fx.Int64(slab),
                fx.Int64(rows * ks),
                q,
                coop=cco.CoopScope.THREAD,
                local_signal=False,
                remote_signal=True,
            )

    # every constant baked into the body is in the name (FlyDSL's disk cache goes by it):
    # band 0's rows and the later bands' rows fix the bands for a given m
    later = bands[1][1] if len(bands) > 1 else 0

    @flyc.kernel(
        name=f"a2a_gemm_gfx1250_post_w{ws}_k{ks}_m{m}_b{bands[0][1]}x{later}",
        known_block_size=[THREADS, 1, 1],
    )
    def k_post(win: Int64, rank: fx.Int32, oper: Int64, dev_comm: Int64):
        tid = fx.thread_idx.x
        sdma = cco.DevComm(dev_comm).sdma()
        if tid < WAVE:
            _fence("release")
        if tid < ws:
            if fx.Int32(tid) != rank:
                post_peer(sdma, win, rank, fx.Int64(oper), tid)

    @flyc.jit
    def run(
        win: Int64,
        rank: fx.Int32,
        oper: Int64,
        dev_comm: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        k_post(win, rank, oper, dev_comm).launch(
            grid=(1, 1, 1), block=[THREADS, 1, 1], stream=stream
        )

    return run


def _ctrl(base, stride, rank, ctrl, off, tid, size):
    return signal_ptr(
        base
        + fx.Int64(rank) * stride
        + ctrl
        + fx.Int64(off)
        + fx.Int64(tid) * fx.Int64(size)
    )


def build_arm(world_size: int):
    """``run(win, rank, ctrl, dev_comm, stream)``: every source's signal counter's
    address and current count into the control region at ``ctrl``. A communicator
    without the queue (SDMA off or not built) has no counter: ``signal_slot`` is 0, the
    address stored is 0 and nothing is read; the host refuses it (``check_armed``)."""
    ws = world_size

    @flyc.kernel(name=f"a2a_gemm_gfx1250_arm_w{ws}", known_block_size=[THREADS, 1, 1])
    def k_arm(win: Int64, rank: fx.Int32, ctrl: Int64, dev_comm: Int64):
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        base, stride = w.base, w.stride
        if tid < ws:
            if fx.Int32(tid) != rank:
                slot = fx.Int64(
                    cco.DevComm(dev_comm).sdma().signal_slot(fx.Int32(tid), SDMA_QUEUE)
                )
                _store_u64(
                    _ctrl(base, stride, rank, ctrl, A2AG_CTRL_SIGADDR, tid, 8), slot
                )
                # in the kernel's body: FlyDSL makes a dynamic ``if`` here a branch
                if slot != fx.Int64(0):
                    local_store_u32(
                        _ctrl(base, stride, rank, ctrl, A2AG_CTRL_SIGBASE, tid, 4),
                        fx.Int32(_load_counter(signal_ptr(slot))),
                    )

    @flyc.jit
    def run(
        win: Int64,
        rank: fx.Int32,
        ctrl: Int64,
        dev_comm: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        k_arm(win, rank, ctrl, dev_comm).launch(
            grid=(1, 1, 1), block=[THREADS, 1, 1], stream=stream
        )

    return run


def check_armed(ctrl_ptr: int, world_size: int, rank: int) -> None:
    """After ``build_arm``'s kernel has finished: raise if any peer's signal counter
    address it stored is 0 (a communicator without the copy-engine queue: every put on
    it would move nothing). ``ctrl_ptr``: this rank's control region."""
    import torch

    from mori.tensor_utils import from_gpu_ptr

    addrs = from_gpu_ptr(ctrl_ptr + A2AG_CTRL_SIGADDR, (world_size,), torch.int64)
    missing = [p for p, a in enumerate(addrs.tolist()) if p != rank and a == 0]
    if missing:
        raise RuntimeError(
            f"the op needs an SDMA queue to every peer; the communicator has none to "
            f"ranks {missing}: build mori with BUILD_CCO_SDMA=ON and set "
            "MORI_ENABLE_SDMA=1"
        )


def build_done(world_size: int):
    """``run(win, rank, ctrl, dev_comm, stream)``: the closing barrier (module doc)."""
    ws = world_size

    def drain_and_snapshot(base, stride, rank, ctrl, dev_comm, tid):
        cco.DevComm(dev_comm).sdma().quiet_queue(fx.Int32(tid), fx.Int32(SDMA_QUEUE))
        addr = fx.Int64(
            load_u64_plain(_ctrl(base, stride, rank, ctrl, A2AG_CTRL_SIGADDR, tid, 8))
        )
        local_store_u32(
            _ctrl(base, stride, rank, ctrl, A2AG_CTRL_SIGBASE, tid, 4),
            fx.Int32(_load_counter(signal_ptr(addr))),
        )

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
        poll_u32_ge(_ctrl(base, stride, rank, ctrl, A2A_CTRL_SIG, tid, 4), flag)

    @flyc.kernel(name=f"a2a_gemm_gfx1250_done_w{ws}", known_block_size=[THREADS, 1, 1])
    def k_done(win: Int64, rank: fx.Int32, ctrl: Int64, dev_comm: Int64):
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        base, stride = w.base, w.stride
        fptr = signal_ptr(
            base + fx.Int64(rank) * stride + ctrl + fx.Int64(A2A_CTRL_FLAG)
        )
        flag = fx.Int32(load_u32_plain(fptr)) + fx.Int32(1)
        if tid < ws:
            if fx.Int32(tid) != rank:
                drain_and_snapshot(base, stride, rank, ctrl, dev_comm, tid)
        if tid < WAVE:
            _fence("release")
        if tid < ws:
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


__all__ = ["build_arm", "build_done", "build_post", "check_armed"]
