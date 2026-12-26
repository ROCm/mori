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
# SPDX-License-Identifier: MIT
"""Producer-side complete generation deltas. Never called inside a graph."""

import ctypes as ct
from dataclasses import dataclass


@dataclass(frozen=True)
class DeltaBatch:
    """One complete writer epoch. Duplicate records must agree on the net bump.

    records is a CPU, contiguous signed int32 [n,2] numpy array. Each row is
    (physical page, positive generation increment). Reserve page zero for
    optional group metadata. Keep the array immutable until commit returns.
    """

    owner: object
    group: object
    serial: int
    records: object
    complete: bool
    metadata: int = 0


def valid(batch, runtime, capacity):
    import numpy as np

    if (
        type(batch) is not DeltaBatch
        or batch.owner is not runtime.owner
        or type(batch.serial) is not int
        or batch.serial != runtime.serial
        or batch.group != runtime.group
        or batch.complete is not True
        or type(batch.metadata) is not int
        or not 0 <= batch.metadata < 2**31
    ):
        return False
    x = batch.records
    return (
        type(x) is np.ndarray
        and x.dtype == np.int32
        and x.flags.c_contiguous
        and x.flags.aligned
        and x.ndim == 2
        and x.shape[1] == 2
        and len(x) <= capacity
    )


def reference(records, pages):
    result = {}
    for p, d in records.tolist():
        if p <= 0 or p >= pages or d <= 0 or result.setdefault(p, d) != d:
            return None
    return sorted(result.items())


class VersionPublisher:
    """Serialize commit and graph launch on one fixed producer stream.

    Reuse a pinned buffer only after the previous H2D has read it. The
    device buffer and version updates are ordered by the producer stream.
    A caller on another stream must explicitly wait for the published event.
    """

    def __init__(self, runtime, *, library=None):
        import torch

        self.runtime = runtime
        cache = runtime.arena.hot_cache
        self.pages = runtime.pages
        self.capacity = self.pages * 2
        self.versions = cache.versions
        self.epoch = cache.epoch
        self.fault = runtime.arena.fault
        if any(
            t.dtype != torch.int32
            or not t.is_contiguous()
            or t.numel() != n
            or not t.is_cuda
            or t.device != self.versions.device
            for t, n in ((self.versions, self.pages), (self.epoch, 1), (self.fault, 1))
        ):
            raise ValueError("invalid version storage")
        self.stream = torch.cuda.current_stream(self.versions.device).cuda_stream
        self.lib = None
        if library is not None:
            self.lib = ct.CDLL(str(library))
            ptr, num = ct.c_void_p, ct.c_int
            self.lib.mori_compact_deltas.argtypes = [ptr, num, num, ptr, num]
            self.lib.mori_compact_deltas.restype = num
            self.lib.mori_apply_deltas.argtypes = [
                ptr,
                ptr,
                num,
                num,
                ptr,
                ptr,
                ptr,
                num,
            ]
            self.lib.mori_apply_deltas.restype = num
            self.host = torch.empty(
                (self.capacity, 2), dtype=torch.int32, pin_memory=True
            )
            self.device = torch.empty(
                (self.pages, 2), dtype=torch.int32, device=self.versions.device
            )
            self.copied = torch.cuda.Event()
            self.recorded = False

    def publish(self, runtime, batch):
        import torch

        if (
            runtime is not self.runtime
            or torch.cuda.current_stream(self.versions.device).cuda_stream
            != self.stream
        ):
            raise RuntimeError("foreign publisher or unordered version stream")
        if not valid(batch, runtime, self.capacity):
            return False
        x = batch.records
        if self.lib is None:
            data = reference(x, self.pages)
            if data is None:
                return False
            if data:
                ids, values = zip(*data)
                indices = runtime.streams.indices(ids)
                delta = torch.tensor(values, dtype=torch.int32, pin_memory=True).to(
                    self.versions.device, non_blocking=True
                )
                self.versions.index_add_(0, indices, delta)
            if batch.metadata:
                self.versions[0].add_(batch.metadata)
            self.epoch.add_(1)
            return True
        if self.recorded and not self.copied.query():
            self.copied.synchronize()
        n = self.lib.mori_compact_deltas(
            x.ctypes.data, len(x), self.pages, self.host.data_ptr(), self.capacity
        )
        if n < 0:
            return False
        if n:
            self.device[:n].copy_(self.host[:n], non_blocking=True)
            self.copied.record(torch.cuda.current_stream(self.versions.device))
            self.recorded = True
        rc = self.lib.mori_apply_deltas(
            self.stream,
            self.device.data_ptr(),
            n,
            self.pages,
            self.versions.data_ptr(),
            self.epoch.data_ptr(),
            self.fault.data_ptr(),
            batch.metadata,
        )
        if rc:
            raise RuntimeError(f"version update failed {rc}")
        return True


class SlotWriter:
    """Claim model destinations on the submitting stream before the first fork.

    Use the final slot mapping, including corrections after speculation. A CPU
    length estimate must never serve as proof of which pages the model writes.
    """

    def __init__(self, runtime, library, *, page_tokens):
        if type(page_tokens) is not int or not 0 < page_tokens < 2**31:
            raise ValueError("invalid physical page width")
        self.runtime = runtime
        self.page_tokens = page_tokens
        self.launch = library.mori_claim_slots
        p, i = ct.c_void_p, ct.c_int
        self.launch.argtypes = [p, p, i, i, i, i, p, p]
        self.launch.restype = i

    def publish(self, runtime, slots):
        import torch

        v = runtime.arena.hot_cache.versions
        error = runtime.arena.fault
        if (
            runtime is not self.runtime
            or not slots.is_cuda
            or slots.ndim != 1
            or not slots.is_contiguous()
            or slots.dtype not in (torch.int32, torch.int64)
            or slots.numel() >= 2**31 - 255
            or not 1 < runtime.pages < 2**31
            or any(
                t.device != slots.device
                or t.numel() != n
                or t.dtype != torch.int32
                or not t.is_contiguous()
                for t, n in ((v, runtime.pages), (error, 1))
            )
        ):
            raise ValueError("invalid writer mapping or owner")
        if slots.numel():
            stream = torch.cuda.current_stream(v.device)
            slots.record_stream(stream)
            status = self.launch(
                stream.cuda_stream,
                slots.data_ptr(),
                slots.element_size(),
                slots.numel(),
                self.page_tokens,
                runtime.pages,
                v.data_ptr(),
                error.data_ptr(),
            )
            if status:
                raise RuntimeError(f"slot invalidation failed {status}")
