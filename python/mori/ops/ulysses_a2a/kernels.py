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
"""The copies of :class:`UlyssesA2AOp` and the wait for them. Wave ``p`` serves peer
``p``, because one wave posts 2D copies to different peers one after the other. Every
copy is one group's heads, ``rows`` rows of ``width`` bytes."""

# No `from __future__ import annotations`: FlyDSL needs the types at trace time.
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import Int32, Int64

import mori.cco.device.flydsl as cco
from mori.cco.device.flydsl import _bindings as raw_cco
from mori.cco.device.flydsl.signals import signal_ptr

from ..gemm_ar.kernels_sdma import PIPE_KICK_TICKS, _spin_reach

QUEUE = 0


def build_kernels(world_size: int, rank: int):
    """The ``(push_inputs, push_output, wait)`` launchers; shapes are runtime arguments.

    ``wait`` ends once every peer has sent ``count`` signals here and, with ``drain``,
    this rank's own copies are done.
    """
    block = [64 * world_size, 1, 1]

    def kernel(name):
        return flyc.kernel(
            name=f"mori_ulysses_a2a_{name}_w{world_size}_r{rank}",
            known_block_size=block,
        )

    @kernel("push_inputs")
    def push_inputs_kernel(
        dev_comm: Int64,
        win: Int64,
        q: Int64,
        k: Int64,
        v: Int64,
        q_pitch: Int64,
        k_pitch: Int64,
        v_pitch: Int64,
        rows: Int64,
        width: Int64,
        groups: Int32,
    ):
        lane, peer = fx.thread_idx.x % 64, fx.thread_idx.x // 64
        sdma = cco.DevComm(dev_comm).sdma()
        recv = cco.CachedWindow(win).lsa_ptr(peer)
        operands = (q, q_pitch), (k, k_pitch), (v, v_pitch)
        if (lane == 0) & (peer != rank):
            # The engine reads memory, not this GPU's caches.
            raw_cco.cco_system_fence(fx.Int32(0))
            for g in range(groups):
                head = fx.Int64(peer * groups + g) * width
                for i, (src, pitch) in enumerate(operands):
                    slot = fx.Int64((g * 3 + i) * world_size + rank)
                    sdma.put2d_ptr(
                        peer,
                        dst_ptr=recv + slot * rows * width,
                        dst_pitch=width,
                        src_ptr=src + head,
                        src_pitch=pitch,
                        width_bytes=width,
                        height=rows,
                        qid=QUEUE,
                        remote_signal=i == 2,
                    )

    @kernel("push_output")
    def push_output_kernel(
        dev_comm: Int64,
        win: Int64,
        out: Int64,
        dst_off: Int64,
        rows: Int64,
        width: Int64,
        groups: Int32,
    ):
        lane, peer = fx.thread_idx.x % 64, fx.thread_idx.x // 64
        sdma = cco.DevComm(dev_comm).sdma()
        result = cco.CachedWindow(win).lsa_ptr(peer, dst_off)
        if (lane == 0) & (peer != rank):
            raw_cco.cco_system_fence(fx.Int32(0))
            sdma.put2d_ptr(
                peer,
                dst_ptr=result,
                dst_pitch=fx.Int64(world_size * groups) * width,
                src_ptr=out + fx.Int64(peer) * rows * width,
                src_pitch=width,
                width_bytes=width,
                height=rows,
                qid=QUEUE,
                remote_signal=True,
            )

    @kernel("wait")
    def wait_kernel(dev_comm: Int64, count: Int32, drain: Int32):
        lane, peer = fx.thread_idx.x % 64, fx.thread_idx.x // 64
        sdma = cco.DevComm(dev_comm).sdma()
        if (lane == 0) & (peer != rank):
            # A doorbell can be lost (cco.hpp, ccoSdmaKickQueue) and only its sender can
            # ring it again, so a stalled wait rings this rank's own queues in turn.
            _spin_reach(
                [signal_ptr(sdma.signal_slot(peer, QUEUE))],
                [count],
                kick=lambda nth: sdma.kick_queue(
                    (rank + 1 + nth % (world_size - 1)) % world_size, QUEUE
                ),
                kicker=True,
                kick_ticks=PIPE_KICK_TICKS,
            )
            if drain != 0:
                sdma.quiet_queue(peer, QUEUE)

    @flyc.jit
    def push_inputs(
        dev_comm: Int64,
        win: Int64,
        q: Int64,
        k: Int64,
        v: Int64,
        q_pitch: Int64,
        k_pitch: Int64,
        v_pitch: Int64,
        rows: Int64,
        width: Int64,
        groups: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        push_inputs_kernel(
            dev_comm, win, q, k, v, q_pitch, k_pitch, v_pitch, rows, width, groups
        ).launch(grid=(1, 1, 1), block=block, stream=stream)

    @flyc.jit
    def push_output(
        dev_comm: Int64,
        win: Int64,
        out: Int64,
        dst_off: Int64,
        rows: Int64,
        width: Int64,
        groups: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        push_output_kernel(dev_comm, win, out, dst_off, rows, width, groups).launch(
            grid=(1, 1, 1), block=block, stream=stream
        )

    @flyc.jit
    def wait(
        dev_comm: Int64,
        count: Int32,
        drain: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        wait_kernel(dev_comm, count, drain).launch(
            grid=(1, 1, 1), block=block, stream=stream
        )

    return push_inputs, push_output, wait
