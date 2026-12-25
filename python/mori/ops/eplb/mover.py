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
"""Expert weights from GPU to GPU with ``mori.io``, while the model runs.

A rank pushes the experts it gives away from their live slots into the receive buffer of the ranks that take them; the live
weights are only read. Once every rank has all it needs for a layer, each one copies its buffer into the layer's slots on the
model's stream, between two forwards (:meth:`ExpertMover.commit`). The weights keep their addresses.
"""

from __future__ import annotations

import ctypes
import itertools

import torch
import torch.distributed as dist

from mori import io as mori_io

from .placement import Move

_serial = itertools.count()


def _uncached(nbytes: int, device: torch.device) -> torch.Tensor:
    """Device memory the GPU does not cache, since other GPUs' copy engines write it. Never freed: a stale cache line of a
    freed uncached range can still be written back into its next owner."""
    from mori.jit.hip_driver import _get_hip_lib

    ptr = ctypes.c_void_p()
    with torch.cuda.device(device):
        err = _get_hip_lib().hipExtMallocWithFlags(
            ctypes.byref(ptr), ctypes.c_size_t(nbytes), 0x3
        )
    if err or not ptr.value:
        raise MemoryError(
            f"the receive buffer ({nbytes >> 20} MiB) could not be allocated: HIP error {err}"
        )
    storage = torch._C._construct_storage_from_data_pointer(ptr.value, device, nbytes)
    return torch.empty(0, dtype=torch.uint8, device=device).set_(storage)


class ExpertMover:
    """Moves the experts of ``layers`` between the ranks of ``group`` (a CPU group of ranks on one node).

    ``layers``: by layer, the rank's weight tensors, each contiguous with its ``per_rank`` experts one behind the other, the
    same sizes in every layer. ``room``: slots of a rank that can change in one layer; the receive buffer holds as many experts. Collective.
    """

    def __init__(
        self,
        layers: list[list[torch.Tensor]],
        group: dist.ProcessGroup,
        *,
        per_rank: int,
        room: int,
        device: torch.device,
    ):
        self.rank, self.ranks = dist.get_rank(group), dist.get_world_size(group)
        self.group, self.device, self.room = group, device, room
        self.per_rank = per_rank
        self.layers = [[self._rows(t) for t in ts] for ts in layers]
        self.sizes = [t.shape[1] for t in self.layers[0]]
        for i, ts in enumerate(self.layers):
            if [tuple(t.shape) for t in ts] != [(self.per_rank, n) for n in self.sizes]:
                raise ValueError(
                    f"layer {i}: its experts' weights differ in shape from layer 0's"
                )
        #: where each tensor's rows start in the buffer
        self.offsets = [room * sum(self.sizes[:k]) for k in range(len(self.sizes))]
        self.buffer = _uncached(room * sum(self.sizes), device)
        self._connect()

    def _rows(self, t: torch.Tensor) -> torch.Tensor:
        """``[per_rank, bytes of an expert]``, the same memory."""
        if not t.is_contiguous() or t.nbytes % self.per_rank:
            raise ValueError(
                f"expert weights must be contiguous, one expert behind the other: {tuple(t.shape)}"
            )
        return t.view(torch.uint8).view(self.per_rank, -1)

    def _connect(self) -> None:
        self.engine = mori_io.IOEngine(
            key=f"eplb_{next(_serial)}_{self.rank}",
            config=mori_io.IOEngineConfig(host="", port=0),
        )
        self.engine.create_backend(mori_io.BackendType.XGMI, self._backend())
        slab = self.engine.register_torch_tensor(self.buffer)
        self._live = [
            [self.engine.register_torch_tensor(t) for t in ts] for ts in self.layers
        ]
        peers = [None] * self.ranks
        dist.all_gather_object(
            peers, (self.engine.get_engine_desc().pack(), slab.pack()), group=self.group
        )
        self._slabs = [None] * self.ranks
        for r, (engine, mem) in enumerate(peers):
            if r != self.rank:
                self.engine.register_remote_engine(mori_io.EngineDesc.unpack(engine))
                self._slabs[r] = mori_io.MemoryDesc.unpack(mem)
                # the first session to a peer maps its buffer, which takes about 100 ms: not in the middle of a move
                if self.engine.create_session(self._live[0][0], self._slabs[r]) is None:
                    raise RuntimeError(
                        f"no xGMI session from rank {self.rank} to rank {r}"
                    )

    @staticmethod
    def _backend():
        """Copies by the SDMA engines, posted by the CPU, where this mori.io has them: a kernel would wait behind the model's."""
        config = mori_io.XgmiBackendConfig()
        if hasattr(mori_io, "XgmiSdmaCopy"):
            config.sdma_copy = mori_io.XgmiSdmaCopy.PREFER
        return config

    def _incoming(self, plan: list[Move]) -> list[list[Move]]:
        """By rank, the moves into its slots; the n-th lands in row n of its buffer."""
        to = [[] for _ in range(self.ranks)]
        for m in plan:
            to[m.dst // self.per_rank].append(m)
        if max(map(len, to)) > self.room:
            raise ValueError(
                f"{max(map(len, to))} slots of a rank change in one layer, room for {self.room}"
            )
        return to

    def push(self, layer: int, plan: list[Move]) -> None:
        """Sends the experts of ``plan`` that this rank gives to others, and waits until they have landed."""
        columns = [[] for _ in range(6)]
        for r, coming in enumerate(self._incoming(plan)):
            mine = [
                (row, m)
                for row, m in enumerate(coming)
                if m.src // self.per_rank == self.rank
            ]
            if r == self.rank or not mine:
                continue
            for k, size in enumerate(self.sizes):
                here = [m.src % self.per_rank * size for _, m in mine]
                there = [self.offsets[k] + row * size for row, _ in mine]
                values = (
                    self._live[layer][k],
                    here,
                    self._slabs[r],
                    there,
                    [size] * len(mine),
                )
                for column, value in zip(
                    columns, (*values, self.engine.allocate_transfer_uid())
                ):
                    column.append(value)
        if not columns[0]:
            return
        for status in self.engine.batch_write(*columns):
            status.Wait()
            if not status.Succeeded():
                raise RuntimeError(
                    f"moving experts of layer {layer}: {status.Message()}"
                )

    def commit(self, layer: int, plan: list[Move]) -> None:
        """Puts what the buffer holds for ``layer`` into its slots, on the current stream."""
        coming = self._incoming(plan)[self.rank]
        for k, size in enumerate(self.sizes):
            live, rows = self.layers[layer][k], self.buffer[self.offsets[k] :]
            for row, m in enumerate(coming):
                if m.src // self.per_rank == self.rank:
                    rows[row * size : (row + 1) * size].copy_(
                        live[m.src % self.per_rank], non_blocking=True
                    )
            for row, m in enumerate(coming):
                live[m.dst % self.per_rank].copy_(
                    rows[row * size : (row + 1) * size], non_blocking=True
                )


__all__ = ["ExpertMover"]
