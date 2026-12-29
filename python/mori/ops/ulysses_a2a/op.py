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
"""``UlyssesA2AOp``: Ulysses attention with its two all-to-alls on the SDMA engines."""

from __future__ import annotations

import flydsl.expr as fx
import torch

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.cco.device.flydsl.launch import PinnedLaunch
from mori.tensor_utils import from_gpu_ptr

from .kernels import build_kernels


class UlyssesA2AOp:
    """Attention between the two all-to-alls of Ulysses sequence parallelism::

        op = UlyssesA2AOp(comm, operand_bytes=q.nbytes)  # the largest q of one rank
        x = op(q, k, v, attend, groups=4)

    The heads are split into groups: one group's output travels while the next one
    attends, and the SDMA engines take no compute units from it.

    One node, up to 16 ranks. All make the same calls, in stream order, and a wait has
    no time limit. A rank whose call fails halfway is out of step: its later calls
    raise, and its peers wait for good. Forward only: no gradient comes back from the
    other ranks.

    The whole process shares SDMA queue 0. Other ops' puts on it only slow a call down,
    but those of MegaMoeOp, SdmaAllGatherOp, EP v1, mori.ccl and mori.shmem can hang it.
    """

    def __init__(self, comm, *, operand_bytes: int):
        self.rank, self.world_size = comm.rank, comm.nranks
        if self.world_size > 16:  # one work-group holds a 64-lane wave per rank
            raise RuntimeError("UlyssesA2AOp runs on up to 16 ranks")
        self.operand_bytes = operand_bytes
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.sdma_queue_count = 1
        self.dev_comm = comm.create_dev_comm(reqs)
        # Without a queue a put moves nothing and the wait for it never ends.
        if not self.dev_comm.sdma_num_queue or self.dev_comm.lsa_size != comm.nranks:
            raise RuntimeError(
                "UlyssesA2AOp needs every rank on one node and an SDMA queue per peer: "
                "build mori with BUILD_CCO_SDMA=ON and set MORI_ENABLE_SDMA=1"
            )
        self._side = torch.cuda.Stream()
        self._landed = 0  # each peer's signals so far: two per group, inputs and output
        self._inflight = False  # stays set if a call raises
        self.mem = self.win = None
        try:
            self.mem = comm.alloc_mem(self.window_bytes_for(operand_bytes))
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            self._push_inputs, self._push_output, self._wait = map(
                PinnedLaunch, build_kernels(self.world_size, self.rank)
            )
            # Launches that post nothing: a compile or load failure surfaces here.
            self._launch(self._push_inputs, self.win.handle, *[0] * 9)
            self._launch(self._push_output, self.win.handle, *[0] * 5)
            self._launch(self._wait, 0, 0)
        except Exception:
            self.close()
            raise

    @staticmethod
    def window_bytes_for(operand_bytes: int) -> int:
        """Window bytes the constructor allocates; give ``per_rank_vmm`` twice that."""
        return 4 * operand_bytes  # q, k, v and the result

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attend, groups: int
    ) -> torch.Tensor:
        """q, k, v and the result: ``[rows, heads, head_dim]``, one shape on all ranks.
        ``attend(q, k, v)`` gets a group of this rank's heads over every rank's tokens,
        ``[world * rows, heads / world / groups, head_dim]``, and returns that shape in
        new memory. Do not keep its arguments, they are views of the window. It runs for
        two groups at once on two streams: scratch it keeps must be per stream.
        """
        if self._inflight:
            raise RuntimeError("an earlier call failed: every rank needs a new op")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("UlyssesA2AOp does not support graph capture")
        world, rank = self.world_size, self.rank
        rows, heads, head_dim = q.shape
        if heads % (world * groups):
            raise ValueError(f"{heads} heads do not split {world} x {groups} ways")
        if not all(
            t.is_cuda and t.shape == q.shape and t.dtype == q.dtype for t in (q, k, v)
        ):
            raise ValueError("q, k and v must be GPU tensors of one shape and dtype")
        if q.element_size() == 1:
            raise ValueError(f"{q.dtype} q, k and v would need a scale for the result")
        if q.nbytes > self.operand_bytes:
            raise ValueError(f"q has {q.nbytes} bytes, more than {self.operand_bytes}")
        self._inflight = True
        # Rows may be apart, as in slices of a fused projection.
        qkv = [t if t[0].is_contiguous() else t.contiguous() for t in (q, k, v)]
        addrs = [t.data_ptr() for t in qkv]
        pitches = [t.stride(0) * t.element_size() for t in qkv]
        group_heads = heads // (world * groups)
        rect = (rows, group_heads * head_dim * q.element_size(), groups)
        win = self.win.handle
        recv = from_gpu_ptr(
            self.mem.ptr, (groups, 3, world, rows, group_heads, head_dim), q.dtype
        )
        # At a fixed offset: whatever the next call's shape, its inputs may land while
        # this rank still reads its result.
        result = from_gpu_ptr(
            self.mem.ptr + 3 * self.operand_bytes,
            (rows, world, groups, group_heads, head_dim),
            q.dtype,
        )

        main = torch.cuda.current_stream()
        self._launch(self._push_inputs, win, *addrs, *pitches, *rect)
        for i, t in enumerate(qkv):  # this rank's own rows
            recv[:, i, rank].copy_(t.view(result.shape)[:, rank].transpose(0, 1))
        self._side.wait_stream(main)
        outs = []  # the engines read them until the last wait
        for g in range(groups):
            # On the other stream, the next group fills the compute units that the end
            # of this one leaves idle.
            with torch.cuda.stream(self._side if g % 2 else main):
                self._launch(self._wait, self._landed + g + 1, 0)
                out = attend(*recv[g].flatten(1, 2)).to(q.dtype).contiguous()
                if out.shape != (world * rows, group_heads, head_dim):
                    raise ValueError(f"attend returned {tuple(out.shape)}")
                outs.append(out.unflatten(0, (world, rows)))
                dst_off = result[:, rank, g].data_ptr() - self.mem.ptr
                self._launch(self._push_output, win, out.data_ptr(), dst_off, *rect)
        main.wait_stream(self._side)
        for g, out in enumerate(outs):  # its own rows, while the last group travels
            result[:, rank, g].copy_(out[rank])
        self._landed += 2 * groups
        self._launch(self._wait, self._landed, 1)  # and drains this rank's queues
        self._side.wait_stream(main)  # before the odd groups' outs are reused there
        x = result.flatten(1, 3).clone()
        self._inflight = False
        return x

    def _launch(self, kernel, *args) -> None:
        stream = fx.Stream(torch.cuda.current_stream())
        kernel(self.dev_comm.ptr, *args, stream=stream)

    def close(self) -> None:
        torch.cuda.synchronize()
        if self._inflight and self.win.is_valid:  # a failed call's copies may still run
            self._launch(self._wait, self._landed, 1)
            torch.cuda.synchronize()
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()

    def __enter__(self) -> UlyssesA2AOp:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
