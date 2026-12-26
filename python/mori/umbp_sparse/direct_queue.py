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
"""Single-flight Graph transport over a worker-granted MFlashKV Direct link.

The owner grants an exclusive, writable, range-relative namespace per binding.
No device discovery, driver changes or file-to-LBA conversion happen here.
"""

import os
import struct
import threading
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .grants import _lease
from .grants import _validate as validate_grant


@triton.jit
def _stage(
    ids,
    count,
    requests,
    status,
    data,
    source,
    pitch,
    group,
    error,
    slots,
    capacity,
    block_offset,
    WRITE: tl.constexpr,
):
    i = tl.program_id(0)
    n = tl.load(count)
    if n < 0 or n > capacity:
        tl.atomic_or(error, 2)
        return
    if i >= n:
        return
    page = tl.load(ids + i).to(tl.int64)
    if page < 0 or page >= slots:
        tl.atomic_or(error, 1)
        return
    # Only patch block_id. The bridge has already encoded address and lkey.
    tl.store(requests + i * 3, page + block_offset)
    tl.store(status + i * 16, -1)
    if WRITE:
        x = tl.arange(0, 1024)
        offset = (page // group) * pitch + (page % group) * 1024
        value = tl.load(source.to(tl.pointer_type(tl.int32)) + offset + x)
        tl.store(data.to(tl.pointer_type(tl.int32)) + i.to(tl.int64) * 1024 + x, value)


@triton.jit
def _gate(count, issued, error, traffic, WRITE: tl.constexpr):
    n = tl.where(tl.load(error) == 0, tl.load(count), 0)
    tl.store(issued, n)
    if WRITE:
        tl.store(traffic + 1, tl.load(traffic + 1) + n)
    else:
        tl.store(traffic, tl.load(traffic) + n)


@triton.jit
def _validate(count, status, error, success):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    code = tl.load(status + i * 16, mask=i < tl.load(count), other=success)
    if tl.max((code != success).to(tl.int32), 0) != 0:
        tl.atomic_or(error, 4)


@triton.jit
def _scatter(ids, count, data, out, error, width, stride):
    # A separate launch makes validation a batch-wide barrier. Do not
    # scatter even successful pages if any completion in the batch failed.
    i = tl.program_id(0)
    if (i >= tl.load(count)) | (tl.load(error) != 0):
        return
    page = tl.load(ids + i).to(tl.int64)
    dst = page // width * stride + page % width
    x = tl.arange(0, 1024)
    value = tl.load(data.to(tl.pointer_type(tl.int32)) + i.to(tl.int64) * 1024 + x)
    tl.store(out.to(tl.pointer_type(tl.int32)) + dst * 1024 + x, value)


@dataclass(frozen=True)
class DirectGrant:
    """Private, disposable 4 KiB range already granted to one worker and layer.

    Neither a filesystem path nor a device name constitutes a grant. The
    controller owner must validate identity, exclusivity and lifetime first.
    """

    target: str
    target_index: int
    queue_id: int
    first_block: int
    block_count: int

    def options(self, pages):
        if (
            not isinstance(self.target, str)
            or not self.target
            or any(
                type(i) is not int
                for i in (
                    self.target_index,
                    self.queue_id,
                    self.first_block,
                    self.block_count,
                )
            )
            or not 0 <= self.target_index < 2**32
            or not 0 < self.queue_id < 2**16
            or not 0 < self.first_block <= 2**64 - self.block_count
            or self.block_count < pages
        ):
            raise ValueError("invalid or insufficient dedicated grant")
        return {
            "target": self.target,
            "target_index": self.target_index,
            "queue_id": self.queue_id,
            "first_block": self.first_block,
        }

    def check_disjoint(self, other):
        if (self.target, self.target_index) != (other.target, other.target_index):
            return
        if self.queue_id == other.queue_id or max(
            self.first_block, other.first_block
        ) < min(
            self.first_block + self.block_count, other.first_block + other.block_count
        ):
            raise ValueError("overlapping queue or writable grant")


# Registrations are released only after the transport has drained. Keeping a
# strong reference also quarantines descriptors if close fails.
_live = set()
_guard = threading.Lock()


class DirectQueue:
    """One pre-provisioned, rank-private MFlashKV HIP DirectLink."""

    def __init__(self, device, pages, rank, layers, limit):
        from .mflash import MFlashTier

        fd, doc = _lease(rank)
        self.fd = fd
        self.device, self.limit = device, limit
        self.capacity = 4 * pages * len(layers)
        self.inflight = self.poison = self.closed = False
        try:
            self.grant = validate_grant(
                doc, rank, device, {0: layers}, pages, DirectGrant
            )[0]
            if limit >= 2**27:
                raise ValueError("descriptor capacity exceeds int32 indexing")
            with _guard:
                for q in _live:
                    self.grant.check_disjoint(q.grant)
                _live.add(self)
            self.tier = MFlashTier(
                "xio",
                device,
                **self.grant.options(self.capacity),
                block_count=self.capacity,
                capacity_pages=limit,
            )
            self._init_buffers()
        except BaseException:
            if hasattr(self, "tier"):
                self.tier.close()
            with _guard:
                _live.discard(self)
            os.close(fd)
            raise

    def _init_buffers(self):
        t = self.tier
        self.bridge = b = t.bridge
        n = self.limit

        def ints(*shape):
            return torch.zeros(shape, dtype=torch.int32, device=self.device)

        self.reads, self.writes = ints(n), ints(n)
        self.counts, self.issued, self.errors = ints(2), ints(1), ints(1)
        self.traffic = torch.zeros(2, dtype=torch.int64, device=self.device)
        self.status = ints(n, 16)
        base = t.scratch.data_ptr()
        raw = b.requests([0] * n, base, t.link.lkey)
        if (
            len(raw) != n * 24
            or b.status_bytes != 64
            or struct.unpack_from("=QQI", raw) != (0, base, t.link.lkey)
            or struct.unpack_from("=QQI", raw, (n - 1) * 24)
            != (0, base + (n - 1) * 4096, t.link.lkey)
        ):
            raise RuntimeError("incompatible MFlashKV descriptor ABI")
        self.items = torch.frombuffer(bytearray(raw), dtype=torch.int64).to(self.device)
        batch = b.batch(
            t.link.device_link,
            self.items.data_ptr(),
            self.issued.data_ptr(),
            n,
            self.status.data_ptr(),
        )
        self.batch = torch.frombuffer(bytearray(batch), dtype=torch.uint8).to(
            self.device
        )
        if self.status.data_ptr() % 64:
            raise ValueError("unaligned status buffer")

    def _submit(
        self,
        ids,
        count,
        source,
        pitch,
        group,
        write,
        *,
        block_offset=0,
        block_span=None,
    ):
        # Translate only the namespace block number. The source pitch and
        # scratch offsets are local to this layer and this request.
        span = self.capacity if block_span is None else block_span
        if (
            type(block_offset) is not int
            or type(span) is not int
            or not 0 < span <= self.capacity
            or not 0 <= block_offset <= self.capacity - span
        ):
            raise ValueError("request outside assigned grant")
        _stage[(self.limit,)](
            ids,
            count,
            self.items,
            self.status,
            self.tier.scratch,
            source,
            pitch,
            group,
            self.errors,
            span,
            self.limit,
            block_offset,
            write,
        )
        _gate[(1,)](count, self.issued, self.errors, self.traffic, write)
        if self.bridge.submit(
            True, self.batch.data_ptr(), torch.cuda.current_stream().cuda_stream, write
        ):
            self.poison = True
            raise OSError("MFlashKV submit failed")
        self.inflight = True

    def _finish(self, ids, out, width, stride, write):
        if self.bridge.finish(
            True, self.batch.data_ptr(), torch.cuda.current_stream().cuda_stream
        ):
            self.poison = True
            raise OSError("MFlashKV finish failed")
        self.inflight = False
        _validate[(triton.cdiv(self.limit, 128),)](
            self.issued,
            self.status,
            self.errors,
            self.bridge.success,
        )
        if not write:
            _scatter[(self.limit,)](
                ids,
                self.issued,
                self.tier.scratch,
                out,
                self.errors,
                width,
                stride,
            )

    def transfer(self, start, source, dest, out, error):
        if self.closed or self.poison or self.inflight:
            raise RuntimeError("unavailable or outstanding direct queue")
        # Both I/O lists are layer-local source blocks. The destination list
        # separately maps each returned block to its HBM slot and tile.
        span = {"block_offset": start, "block_span": len(source) * 4}
        # A device fault poisons every subsequent replay until worker teardown.
        self.errors.bitwise_or_(error)
        self._submit(
            self.writes, self.counts[1:], source, source.stride(0) // 4, 4, True, **span
        )
        self._finish(self.writes, self.tier.scratch, 1, 1, True)
        self._submit(self.reads, self.counts, self.tier.scratch, 1, 1, False, **span)
        self._finish(dest, out, 1, 1, False)
        error.bitwise_or_(self.errors)

    def close(self):
        if self.closed:
            return
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            if self.inflight:
                if self.bridge.finish(
                    True, self.batch.data_ptr(), torch.cuda.current_stream().cuda_stream
                ):
                    self.poison = True
                    raise OSError("cannot drain outstanding direct queue")
                torch.cuda.synchronize(self.device)
            self.tier.close()
        self.closed = True
        with _guard:
            _live.remove(self)
        os.close(self.fd)
