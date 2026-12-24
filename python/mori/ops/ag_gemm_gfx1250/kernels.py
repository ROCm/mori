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
"""The one-block kernels around the all-gather + GEMM's GEMM.

``build_post`` (a call's first launch on the fused path): a system-scope release (the
caller wrote its rows with an ordinary kernel, and the copy engines read memory, not this
GPU's caches), then thread ``t < W``, ``t != rank``, puts this rank's scale rows into the
same rows of ``t``'s gathered scales, then its data rows into the same rows of ``t``'s
gathered ``A`` in bands, each put with the copy engine's trailing signal on ``t``'s
counter for this rank. Everything goes on one queue, in order, so a band's signal means
the scales and every earlier band have landed too. The kernel ends without waiting for
the copies.

``build_arm`` and ``build_done`` are the all-to-all + GEMM's (``a2a_gemm_gfx1250.kernels``),
on the same control region: the counters' addresses and counts once in the constructor,
and the closing barrier (drain, the counters' snapshot, the flag round, the epoch) as a
call's last launch. The closing barrier takes the snapshot as the counters stand, which
counts a call's every band only after every tile has waited for its rows.

``build_wait`` (``self_test`` only, in place of the GEMM): thread ``t``, ``t != rank``,
waits until source ``t``'s counter has passed a call's bands, as the GEMM's tiles do
between them.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.ops.a2a_gemm_gfx1250.kernels import (
    _ctrl,
    _fence,
    build_arm,
    build_done,
    check_armed,
)
from mori.ops.gemm_ar_gfx1250._gfx1250_common import (
    load_u32_plain,
    load_u64_plain,
    poll_u32_ge,
)
from mori.ops.gemm_ar._compat import signal_ptr

from .layout import CTRL_SIGADDR, CTRL_SIGBASE, SCALE_BLOCK_K, SDMA_QUEUE

THREADS = 64
WAVE = 32


def build_post(world_size: int, k: int, m: int, bands: tuple):
    """``run(win, rank, oper, dev_comm, stream)``: the puts of a call of ``m`` rows a rank
    (``k`` columns, ``bands`` ``((first row, rows), ...)``); ``oper`` is the gathered
    operand's byte offset in the window (the same on every rank)."""
    ws = world_size
    ks = k // SCALE_BLOCK_K
    slab, slab_s = m * k, m * ks  # this rank's rows and scale rows
    a_s = ws * slab  # the scales, after A

    def post_peer(sdma, win, rank, oper, t):
        """Thread ``t``'s puts (a helper: plain Python, not rewritten)."""
        t = fx.Int32(t)
        q = fx.Int32(SDMA_QUEUE)
        at_s = oper + fx.Int64(a_s) + fx.Int64(rank) * fx.Int64(slab_s)
        sdma.put(
            t,
            win,
            at_s,
            win,
            at_s,
            fx.Int64(slab_s),
            q,
            coop=cco.CoopScope.THREAD,
            local_signal=False,
        )
        for r0, rows in bands:
            at = oper + fx.Int64(rank) * fx.Int64(slab) + fx.Int64(r0 * k)
            sdma.put(
                t,
                win,
                at,
                win,
                at,
                fx.Int64(rows * k),
                q,
                coop=cco.CoopScope.THREAD,
                local_signal=False,
                remote_signal=True,
            )

    # every constant baked into the body is in the name (FlyDSL's disk cache goes by it):
    # band 0's rows and the later bands' rows fix the bands for a given m
    later = bands[1][1] if len(bands) > 1 else 0

    @flyc.kernel(
        name=f"ag_gemm_gfx1250_post_w{ws}_k{k}_m{m}_b{bands[0][1]}x{later}",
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


def build_wait(world_size: int):
    """``run(win, rank, ctrl, bands, stream)``: every source's counter on this rank past
    ``bands`` signals from the count the control region holds for it (at ``ctrl``)."""
    ws = world_size

    def wait_source(base, stride, rank, ctrl, nbands, tid):
        addr = fx.Int64(
            load_u64_plain(_ctrl(base, stride, rank, ctrl, CTRL_SIGADDR, tid, 8))
        )
        start = fx.Int32(
            load_u32_plain(_ctrl(base, stride, rank, ctrl, CTRL_SIGBASE, tid, 4))
        )
        poll_u32_ge(signal_ptr(addr), start + fx.Int32(nbands))

    @flyc.kernel(name=f"ag_gemm_gfx1250_wait_w{ws}", known_block_size=[THREADS, 1, 1])
    def k_wait(win: Int64, rank: fx.Int32, ctrl: Int64, nbands: fx.Int32):
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        base, stride = w.base, w.stride
        if tid < ws:
            if fx.Int32(tid) != rank:
                wait_source(base, stride, rank, ctrl, nbands, tid)

    @flyc.jit
    def run(
        win: Int64,
        rank: fx.Int32,
        ctrl: Int64,
        nbands: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        k_wait(win, rank, ctrl, nbands).launch(
            grid=(1, 1, 1), block=[THREADS, 1, 1], stream=stream
        )

    return run


__all__ = ["build_arm", "build_done", "build_post", "build_wait", "check_armed"]
