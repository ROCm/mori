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
"""Expert ids to slots, and a sample of the tokens that ask for them, on the device.

Both live at fixed addresses and change in place, so a captured CUDA graph follows a new placement.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import torch
from flydsl.expr.typing import T

from ..mega_moe._vendor import comm_ops
from ..mega_moe._vendor.mxfp4_gemm_common import global_typed_ptr
from ..mega_moe._vendor.tensor_shim import _run_compiled

_BLOCK = 256
#: one token in so many goes to the sample
_ONE_IN = 32


@functools.cache
def _build(experts: int, topk: int, keep: int):
    """``slots[i] = table[ids[i]]`` for ``n`` ids (an id outside ``[0, experts)`` stays). A token in ``_ONE_IN``, drawn by the
    clock, is counted in ``seen[0]`` and its ids go to ``sample[keep, topk]``, which holds each token counted so far with the same
    chance (a reservoir)."""

    @flyc.kernel(name=f"eplb_route_e{experts}_k{topk}", known_block_size=[_BLOCK, 1, 1])
    def route(
        ids: fx.Int64,
        slots: fx.Int64,
        n: fx.Int32,
        table: fx.Int64,
        sample: fx.Int64,
        seen: fx.Int64,
    ):
        first = fx.Int32(fx.block_idx.x) * fx.Int32(_BLOCK) + fx.Int32(fx.thread_idx.x)
        ids_p, slots_p = global_typed_ptr(ids, T.i32), global_typed_ptr(slots, T.i32)
        table_p, sample_p = global_typed_ptr(table, T.i32), global_typed_ptr(
            sample, T.i32
        )
        clock = fx.Int32(comm_ops.memrealtime())
        for i in range(first, n, fx.Int32(fx.grid_dim.x) * fx.Int32(_BLOCK)):
            i = fx.Int32(i)
            e = fx.Int32(ids_p[i])
            slot = e
            if (e >= fx.Int32(0)) & (e < fx.Int32(experts)):
                slot = fx.Int32(table_p[e])
            slots_p[i] = slot
            if i % fx.Int32(topk) == fx.Int32(0):
                h = (clock ^ (i * fx.Int32(-1640531527))) * fx.Int32(-2048144789)
                h = (h ^ ((h >> fx.Int32(13)) & fx.Int32(0x7FFFF))) * fx.Int32(
                    -1028477387
                )
                h = (h ^ ((h >> fx.Int32(16)) & fx.Int32(0xFFFF))) & fx.Int32(
                    0x7FFFFFFF
                )
                if h % fx.Int32(_ONE_IN) == fx.Int32(0):
                    row = fx.Int32(comm_ops.atomic_add_agent(seen, fx.Int32(1)))
                    if row >= fx.Int32(keep):
                        row = (h // fx.Int32(_ONE_IN)) % (row + fx.Int32(1))
                    if row < fx.Int32(keep):
                        for k in range(topk):
                            k = fx.Int32(k)
                            sample_p[row * fx.Int32(topk) + k] = fx.Int32(ids_p[i + k])

    @flyc.jit
    def launch(
        ids: fx.Int64,
        slots: fx.Int64,
        n: fx.Int32,
        table: fx.Int64,
        sample: fx.Int64,
        seen: fx.Int64,
        blocks: fx.Int32,
        stream: fx.Stream,
    ):
        route(ids, slots, n, table, sample, seen).launch(
            grid=(blocks, 1, 1), block=(_BLOCK, 1, 1), stream=stream
        )

    return launch


class ExpertRouter:
    """The slot of every expert by layer, and a sample of the tokens each layer routed since the last :meth:`take`.

    ``slot_of``: ``[layers, experts]``; ``topk``: experts a token; ``keep``: tokens a layer in the sample.
    """

    def __init__(
        self, slot_of: np.ndarray, topk: int, device: torch.device, *, keep: int = 1024
    ):
        self.layers, self.experts = slot_of.shape
        self.topk, self.keep, self.device = topk, keep, device
        i32 = dict(dtype=torch.int32, device=device)
        #: ``[layers, experts]``
        self.table = torch.as_tensor(slot_of).to(**i32)
        self.sample = torch.zeros((self.layers, keep, topk), **i32)
        self.seen = torch.zeros(self.layers, **i32)
        self._host = [
            torch.empty(t.shape, dtype=torch.int32, pin_memory=True)
            for t in (self.sample, self.seen)
        ]

    def __call__(
        self, layer: int, ids: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The slots of ``ids`` (int32 ``[tokens, topk]``, contiguous), in one launch on the current stream. ``-1`` stays ``-1``."""
        if (
            ids.dtype != torch.int32
            or not ids.is_contiguous()
            or ids.device != self.device
            or ids.dim() != 2
            or ids.shape[1] != self.topk
        ):
            raise ValueError(
                f"ids must be a contiguous int32 [tokens, {self.topk}] on {self.device}, got {ids.dtype} {tuple(ids.shape)} on {ids.device}"
            )
        out = torch.empty_like(ids) if out is None else out
        n = ids.numel()
        if n:
            _run_compiled(
                _build(self.experts, self.topk, self.keep), fx.Int64(ids.data_ptr()), fx.Int64(out.data_ptr()), fx.Int32(n),
                fx.Int64(self.table[layer].data_ptr()), fx.Int64(self.sample[layer].data_ptr()), fx.Int64(self.seen[layer].data_ptr()),
                fx.Int32(min(256, -(-n // _BLOCK))), fx.Stream(torch.cuda.current_stream(self.device).cuda_stream),
            )  # fmt: skip
        return out

    def place(self, layer: int, slot_of: np.ndarray) -> None:
        """A layer's new slots, on the current stream."""
        self.table[layer].copy_(
            torch.as_tensor(slot_of).pin_memory(), non_blocking=True
        )

    def take(self):
        """Ends the window on the current stream, without waiting: ``(sample, seen, done)``. The two pinned tensors, the same
        ones every time, hold the ids of the sampled tokens (``[layers, keep, topk]``) and how many each layer drew (the first
        ``min(seen, keep)`` rows count) once the event ``done`` has passed."""
        for host, live in zip(self._host, (self.sample, self.seen)):
            host.copy_(live, non_blocking=True)
        done = torch.cuda.current_stream(self.device).record_event()
        self.seen.zero_()
        return *self._host, done


__all__ = ["ExpertRouter"]
