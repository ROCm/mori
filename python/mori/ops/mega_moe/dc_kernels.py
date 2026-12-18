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
"""Decode-communication helper kernels of the small path (setup and reset only)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import rocdl
from flydsl.expr.typing import T


def build_probe(world: int, qid: int):
    """Queue self-test: wave ``p`` puts 64 bytes from ``src`` to peer ``p``'s ``dst + 64 * rank`` on queue ``qid``."""

    @flyc.kernel(
        name=f"mega_moe_dc_probe_p{world}_q{qid}", known_block_size=[512, 1, 1]
    )
    def probe(
        dev_comm: fx.Int64,
        src: fx.Int64,
        dst: fx.Int64,
        stride: fx.Int64,
        rank: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        if (wave < fx.Int32(world)) & (wave != rank) & (lane == fx.Int32(0)):
            to = (
                dst
                + (fx.Int64(wave) - fx.Int64(rank)) * stride
                + fx.Int64(rank) * fx.Int64(64)
            )
            cco.DevComm(dev_comm).sdma().put_ptr(wave, to, src, fx.Int64(64), qid)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        src: fx.Int64,
        dst: fx.Int64,
        stride: fx.Int64,
        rank: fx.Int32,
        stream: fx.Stream,
    ):
        probe(dev_comm, src, dst, stride, rank).launch(
            grid=(1, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch


def build_rering(world: int, qid: int):
    """Wave ``p`` with bit ``p`` of ``mask``: a 4-byte put from ``src`` to ``sink + 4 * p`` on queue (``p``, ``qid``),
    which rings its doorbell behind what it holds."""

    @flyc.kernel(
        name=f"mega_moe_dc_rering_p{world}_q{qid}", known_block_size=[512, 1, 1]
    )
    def rering(dev_comm: fx.Int64, sink: fx.Int64, src: fx.Int64, mask: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        on = ((mask >> wave) & fx.Int32(1)) != fx.Int32(0)
        if (wave < fx.Int32(world)) & on & (lane == fx.Int32(0)):
            cco.DevComm(dev_comm).sdma().put_ptr(
                wave, sink + fx.Int64(wave) * fx.Int64(4), src, fx.Int64(4), qid
            )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        sink: fx.Int64,
        src: fx.Int64,
        mask: fx.Int32,
        stream: fx.Stream,
    ):
        rering(dev_comm, sink, src, mask).launch(
            grid=(1, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch
