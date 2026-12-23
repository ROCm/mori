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
"""What the shared expert's phases of the big-path kernel (``shared_mx``, ``shared_bf16``) have in common: the counters and
tickets in the phase's state, and the call's values, kept a workgroup so that no kernel argument lives through GEMM1 and
GEMM2."""

from types import SimpleNamespace

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from ._vendor import comm_ops
from ._vendor.mxfp4_gemm_common import global_typed_ptr, lds_typed_ptr
from .device import opaque_i32, uniform_i32, uniform_i64

#: workgroup ``bid`` runs on XCD ``bid % XCDS``; the GEMM units have a ticket queue an XCD
XCDS = 8


def columns_of(n: int, x):
    """The column units of ``n`` in XCD queue ``x``: x, x + 8, .."""
    return (fx.Int32(n + XCDS - 1) - x) // fx.Int32(XCDS)


def lds_word(wl):
    """The i32 at LDS address ``wl``, uniform."""
    return uniform_i32(fx.ptr_load(lds_typed_ptr(wl, T.i32), result_type=T.i32))


def phase_ops(state: int, ctx: int, width: int) -> SimpleNamespace:
    """Helpers over ``state`` (int32 counters, zero between calls) and ``ctx`` (``width`` int64 a workgroup)."""

    def put(bid, k, v):
        """Call value ``k`` of workgroup ``bid``."""
        at = fx.Int32(bid) * fx.Int32(width) + fx.Int32(k)
        global_typed_ptr(fx.Int64(ctx), T.i64, align=8)[at] = fx.Int64(v)

    def get(bid, k):
        at = fx.Int32(bid) * fx.Int32(width) + fx.Int32(k)
        return uniform_i64(global_typed_ptr(fx.Int64(ctx), T.i64, align=8)[at])

    def at(word):
        """Address of counter ``word``."""
        return fx.Int64(state) + fx.Int64(word) * fx.Int64(4)

    @comm_ops.traced
    def publish(word):
        """Counter ``word`` += 1 once every wave's stores (written through) have retired."""
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            comm_ops.atomic_add_agent(at(word), fx.Int32(1))

    @comm_ops.traced
    def wait(word, need):
        """Until counter ``word`` reaches ``need``. The lines it guards are read for the first time after it: no acquire."""
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            comm_ops.spin_until_ge_i32_system(at(word), need)
        fx.barrier()

    def ticket(word):
        """The next ticket of queue ``word`` (one lane; an opaque address keeps LLVM's atomic optimizer out)."""
        w = fx.Int64(opaque_i32(fx.Int32(word) * fx.Int32(4)))
        return fx.Int32(comm_ops.atomic_add_agent(fx.Int64(state) + w, fx.Int32(1)))

    @comm_ops.traced
    def take(wl, word):
        """The workgroup's next ticket of queue ``word``, through LDS word ``wl``."""
        fx.barrier()  # every wave has read the last one
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            fx.ptr_store(ticket(word), lds_typed_ptr(wl, T.i32))
        fx.barrier()
        return lds_word(wl)

    return SimpleNamespace(
        put=put, get=get, at=at, publish=publish, wait=wait, ticket=ticket, take=take
    )
