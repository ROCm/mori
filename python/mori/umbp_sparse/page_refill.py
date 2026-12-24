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
"""Graph-safe scatter into a bounded engine arena. No native queue addresses."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy(src, dst, pairs, size, fault, stride):
    count = tl.where(tl.load(fault) == 0, tl.load(size), 0)
    for i in range(tl.program_id(0), count, tl.num_programs(0)):
        page = tl.load(pairs + i * 2).to(tl.int64)
        slot = tl.load(pairs + i * 2 + 1).to(tl.int64)
        offset = page * stride
        x = tl.arange(0, 4096)
        a = (src + offset).to(tl.pointer_type(tl.int32))
        b = (dst + slot * 16384).to(tl.pointer_type(tl.int32))
        tl.store(b + x, tl.load(a + x))


@triton.jit
def _copy_tiles(
    src,
    dst,
    pairs,
    size,
    fault,
    stride,
    capacity,
    pages,
    slots,
    masks,
    FIRST: tl.constexpr,
    SUBPAGE: tl.constexpr,
    MASKED: tl.constexpr,
    CHECK: tl.constexpr,
):
    # One wave per workgroup. Split the transfer, not the logical page.
    count = tl.where(tl.load(fault) == 0, tl.load(size), 0)
    if CHECK:
        invalid = (count < 0) | (count > capacity)
        if invalid:
            tl.atomic_or(fault, 8)
        count = tl.where(invalid, 0, count)
    jobs: tl.constexpr = 1 if SUBPAGE else 4
    for job in range(tl.program_id(0), count * jobs, tl.num_programs(0)):
        i = job // jobs
        page = tl.load(pairs + i * 2).to(tl.int64)
        slot = tl.load(pairs + i * 2 + 1).to(tl.int64)
        page -= FIRST * (4 // jobs)
        x = tl.arange(0, 1024) + (job % jobs) * 1024
        if SUBPAGE:
            a = (src + (page // 4) * stride + (page % 4) * 4096).to(
                tl.pointer_type(tl.int32)
            )
            b = (dst + slot * 4096).to(tl.pointer_type(tl.int32))
        else:
            a = (src + page * stride).to(tl.pointer_type(tl.int32))
            b = (dst + slot * 16384).to(tl.pointer_type(tl.int32))
        part = 15
        if MASKED:
            part = tl.load(masks + i)
        if CHECK:
            if (
                (page >= (0 if FIRST else 4 // jobs))
                & (page < pages * (4 // jobs))
                & (slot >= 4 // jobs)
                & (slot < slots * (4 // jobs))
                & (part > 0)
                & (part <= 15)
            ):
                if MASKED:
                    if (part & (1 << (job % jobs))) != 0:
                        tl.store(b + x, tl.load(a + x))
                else:
                    tl.store(b + x, tl.load(a + x))
            else:
                tl.atomic_or(fault, 8)
        else:
            tl.store(b + x, tl.load(a + x))


@triton.jit
def _check(pairs, count, error, pages, slots, capacity):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    n = tl.load(count)
    mask = (i < n) & (i < capacity)
    p = tl.load(pairs + i * 2, mask, other=1)
    s = tl.load(pairs + i * 2 + 1, mask, other=1)
    bad = (p <= 0) | (p >= pages) | (s <= 0) | (s >= slots)
    if (n < 0) | (n > capacity) | (tl.max(bad.to(tl.int32), 0) != 0):
        tl.atomic_or(error, 8)


class MappedPages:
    """Graph enqueue interface over the caller's registered 16 KiB pages.

    The producer must order the history writes and give each copy a unique
    nonzero destination. Keep buffers disjoint and alive through graph teardown.
    finish() pairs host submissions. It never waits on the CPU. Record a GPU
    event after issue and join before consuming on a different stream.
    A device fault invalidates the entire step, even after a partial write.
    """

    def __init__(
        self,
        source,
        *,
        max_ctas=None,
        tile_kib=16,
        max_requests=None,
        fused_check=False,
    ):
        if max_ctas is not None and (type(max_ctas) is not int or max_ctas < 1):
            raise ValueError("invalid copy grid")
        if max_requests is not None and (
            type(max_requests) is not int
            or not 0 < max_requests <= ((1 << 31) - 1) // 4
        ):
            raise ValueError("invalid request capacity")
        self.max_requests = max_requests
        self.max_ctas = max_ctas
        if type(fused_check) is not bool or (fused_check and tile_kib != 4):
            raise ValueError("fused validation requires 4 KiB tiles")
        self.fused_check = fused_check
        if tile_kib not in (4, 16) or (tile_kib == 4 and max_ctas is None):
            raise ValueError("4 KiB DRAM transfers require a bounded copy grid")
        self.tile_kib = tile_kib
        if (
            source.ndim != 3
            or len(source) < 2
            or tuple(source.shape[1:]) != (64, 256)
            or source.element_size() != 1
            or not source.is_cuda
            or source.stride()[1:] != (256, 1)
            or source.stride(0) < 16384
            or source.stride(0) % 4
            or source.data_ptr() % 4
        ):
            raise ValueError("expected aligned mapped pages")
        self.source = source.view(torch.uint8)
        self.first_page = 0
        self.subpage = False
        self.mask4 = None
        self.pending = None

    def bind_span(self, first, logical_pages):
        if (
            self.pending is not None
            or self.source is None
            or self.first_page
            or type(first) is not int
            or type(logical_pages) is not int
            or not 1 < first < logical_pages
            or first + len(self.source) != logical_pages
            or not self.fused_check
            or self.tile_kib != 4
        ):
            raise ValueError("invalid compact page range")
        self.first_page = first

    def bind_mask4(self, masks):
        if (
            self.mask4 is not None
            or self.pending is not None
            or self.source is None
            or self.tile_kib != 4
            or not self.fused_check
            or not masks.is_contiguous()
            or masks.device != self.source.device
            or masks.dtype != torch.int32
        ):
            raise RuntimeError("invalid mask or ticket lifetime")
        self.mask4 = masks

    def observe_tail(self, tail):
        # Live views of DRAM need no publication bookkeeping.
        pass

    def _validate(self, out, pairs, size, error):
        if (
            self.pending is not None
            or self.source is None
            or any(
                t.device != self.source.device or not t.is_contiguous()
                for t in (pairs, size, error, out)
            )
            or any(t.dtype != torch.int32 for t in (pairs, size, error))
            or size.numel() != 1
            or error.numel() != 1
            or pairs.ndim != 2
            or pairs.shape[1] != 2
            or not len(pairs)
            or (self.max_requests is not None and len(pairs) > self.max_requests)
            or len(pairs) > ((1 << 31) - 1) // 4
            or out.ndim != 3
            or len(out) < 2
            or out.dtype != torch.uint8
            or out.data_ptr() % 4
            or tuple(out.shape[1:]) != (64, 256)
        ):
            raise ValueError("invalid or overlapping refill")

    def issue(self, out, pairs, size, error, versions):
        self._validate(out, pairs, size, error)
        masks = self.mask4
        if self.subpage or self.first_page or masks is not None:
            if self.tile_kib != 4 or not self.fused_check:
                raise RuntimeError("compact refill requires fused validation")
            if masks is not None and (self.subpage or masks.shape != (len(pairs),)):
                raise RuntimeError("invalid page mask or subpage mode")
        self.mask4 = None
        # Worker threads can enter with a different current device. Both the
        # validation and copy must run on the source device's current stream.
        with torch.cuda.device(self.source.device):
            if not (self.tile_kib == 4 and self.fused_check):
                _check[(triton.cdiv(len(pairs), 128),)](
                    pairs, size, error, len(self.source), len(out), len(pairs)
                )

            if self.tile_kib == 4:
                _copy_tiles[(min(4 * len(pairs), self.max_ctas),)](
                    self.source,
                    out,
                    pairs,
                    size,
                    error,
                    self.source.stride(0),
                    len(pairs),
                    len(self.source),
                    len(out),
                    pairs if masks is None else masks,
                    self.first_page,
                    self.subpage,
                    masks is not None,
                    self.fused_check,
                    num_warps=1,
                )
            else:
                _copy[(min(len(pairs), self.max_ctas or len(pairs)),)](
                    self.source, out, pairs, size, error, self.source.stride(0)
                )
        self.pending = object()
        return self.pending

    def finish(self, ticket):
        if ticket is None or ticket is not self.pending:
            raise RuntimeError("foreign or stale ticket")
        self.pending = None

    def close(self):
        """Call after draining submissions and destroying all referencing graphs."""
        if self.pending is not None:
            raise RuntimeError("finish before releasing pages")
        self.source = None


def open_refill(
    source, *, backend, rank, layer, max_requests, options=None, ssd_backend=None
):
    """Open a standalone layer. Multi-layer workers should use refill_factories."""
    opts = dict(options or {})
    if type(max_requests) is not int or max_requests < 1:
        raise ValueError("invalid request capacity")
    if "max_requests" in opts:
        raise ValueError("pass max_requests once, outside options")
    if backend == "dram" and ssd_backend is None:
        return MappedPages(source, max_requests=max_requests, **opts)
    from .refill_config import select_backend

    if "ssd_backend" in opts:
        if ssd_backend is not None:
            raise ValueError("specify the SSD driver only once")
        ssd_backend = opts.pop("ssd_backend")
    kind = select_backend(backend, ssd_backend)
    if opts:
        raise ValueError("SSD resources are configured per worker")
    from .ssd_pages import WorkerStorage

    return WorkerStorage(kind, rank, [layer], max_requests).bind(layer, source)
