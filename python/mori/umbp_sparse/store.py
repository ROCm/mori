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
"""Rank-local immutable sparse KV blocks. One serialized caller per worker."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from operator import index

import torch

from .backends import make_tier
from .refill import PAGE


@dataclass
class _Allocation:
    segment: object
    count: int
    width: int

    def read(self, rows):
        """Read distinct physical pages once, preserving order and multiplicity."""
        pages = {}
        fragments = []
        for i, row in enumerate(rows):
            start = row * self.width
            end = start + self.width
            offset = 0
            while start < end:
                page, within = divmod(start, PAGE)
                n = min(PAGE - within, end - start)
                fragments.append(
                    (i, offset, pages.setdefault(page, len(pages)), within, n)
                )
                start += n
                offset += n
        read = self.segment.submit(tuple(pages))

        def join():
            data = read()
            if data.dtype != torch.uint8 or data.shape != (len(pages), PAGE):
                raise OSError("invalid sparse KV read")
            if data.is_cuda:
                data.record_stream(torch.cuda.current_stream(data.device))
            if self.width % PAGE == 0 and len(pages) * PAGE == len(rows) * self.width:
                return data.view(len(rows), self.width)
            values = torch.empty(
                (len(rows), self.width),
                dtype=data.dtype,
                device=data.device,
                pin_memory=not data.is_cuda and data.is_pinned(),
            )
            for i, offset, page, within, n in fragments:
                values[i, offset : offset + n].copy_(data[page, within : within + n])
            return values

        return join


@dataclass
class _Ticket:
    handle: object
    join: object
    destination: torch.Tensor | None = None
    slots: tuple = ()


class SparseKV:
    """An opaque handle names one publication, including its layer and generation.

    Source and destination are [block, ...] tensors with equal bytes per block.
    The caller owns slot reservations through finish and orders consumers on
    the calling stream. No engine-side storage replica is required.
    """

    def __init__(self, device, *, config=None):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self._device = device
        self._tier = make_tier(
            {"backend": "dram"} if config is None else config, device
        )
        self._allocations = {}
        self._pending = {}
        self._closing = False

    def _require_open(self):
        if self._closing:
            raise RuntimeError("store closed")

    def publish(self, blocks):
        """Seal a snapshot in logical block order. Source may be reused on return."""
        self._require_open()
        if blocks.ndim < 2 or not blocks.numel():
            raise ValueError("expected nonempty blocks")
        count = len(blocks)
        width = blocks[0].numel() * blocks.element_size()
        data = blocks.contiguous().view(torch.uint8).flatten()
        direct = getattr(self._tier, "seal_blocks", None)
        if direct is not None:
            segment = direct(data)
        else:
            data = data.cpu()
            if data.numel() % PAGE:
                data = torch.nn.functional.pad(data, (0, -data.numel() % PAGE))
            segment = self._tier.seal(data)
        handle = object()
        self._allocations[handle] = _Allocation(segment, count, width)
        return handle

    def submit(self, handle, rows, destination, slots):
        """Queue a gather. Indices are host integers. Slots must be distinct."""
        self._require_open()
        entry = self._allocations[handle]
        src = tuple(map(index, rows))
        dst = tuple(map(index, slots))
        if len(src) != len(dst) or len(set(dst)) != len(dst):
            raise ValueError("one distinct slot per source is required")
        if (
            destination.device != self._device
            or not destination.is_contiguous()
            or destination.ndim < 2
            or not destination.numel()
            or destination[0].numel() * destination.element_size() != entry.width
        ):
            raise ValueError("invalid destination device, layout or width")
        if any(i < 0 or i >= entry.count for i in src) or any(
            i < 0 or i >= len(destination) for i in dst
        ):
            raise IndexError("block or slot out of bounds")
        out = destination.view(torch.uint8).view(len(destination), entry.width)
        ticket = object()
        join = entry.read(src) if src else None
        self._pending[ticket] = _Ticket(handle, join, out, dst)
        return ticket

    def submit_gather(self, handle, rows):
        """Gather an immutable integer tensor of indices in selection order.

        finish() returns private uint8 storage [*rows.shape, block_bytes].
        Out-of-range rows are padding (zero). Keep indices immutable until
        completion. Calls on different streams require producer ordering.
        A backend without device indexing stages the plan on the host.
        """
        self._require_open()
        entry = self._allocations[handle]
        if (
            rows.device != self._device
            or rows.dtype not in (torch.int32, torch.int64)
            or not rows.numel()
        ):
            raise ValueError("expected nonempty integer indices on the store device")
        rows = rows.contiguous()
        ticket = object()
        gather = getattr(entry.segment, "gather", None)
        if gather is not None and rows.is_cuda and torch.version.hip:
            with torch.cuda.device(rows.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("device gather requires eager execution")
                join = gather(rows, entry.count, entry.width)
        else:
            indices = rows.cpu().reshape(-1)
            valid = (indices >= 0) & (indices < entry.count)
            selected = indices[valid].tolist()
            read = entry.read(selected) if selected else None

            def join():
                out = torch.zeros(
                    (rows.numel(), entry.width), device=rows.device, dtype=torch.uint8
                )
                if read is not None:
                    out[valid.to(rows.device)] = read().to(rows.device)
                return out.view(*rows.shape, entry.width)

        self._pending[ticket] = _Ticket(handle, join)
        return ticket

    def finish(self, ticket):
        """Consume once. Validate the full read before publishing any slot."""
        read = self._pending.pop(ticket)
        if read.join is None:
            return
        if read.destination is None:
            return read.join()
        values = read.join()
        n = len(read.slots)
        out = read.destination
        if out.is_cuda:
            out.record_stream(torch.cuda.current_stream(out.device))
        async_copy = out.is_cuda and (values.is_cuda or values.is_pinned())
        first = read.slots[0]
        if read.slots == tuple(range(first, first + n)):
            out.narrow(0, first, n).copy_(values, non_blocking=async_copy)
        else:
            slots = torch.tensor(read.slots, device=out.device)
            out.index_copy_(0, slots, values.to(out.device, non_blocking=async_copy))

    def bind_window(self, destination, history, *, provider=None):
        """Bind a fixed [request, block, byte] window owned by the caller.

        Each immutable source row maps to the same logical destination slot.
        The caller orders requests and retains the returned binding until all
        uses finish. The binding owns its storage independently of this store.
        """
        self._require_open()
        bind = (
            provider
            if provider is not None
            else getattr(self._tier, "bind_window", None)
        )
        if bind is None or self._device.type != "cuda" or not torch.version.hip:
            raise NotImplementedError("device windows unavailable on this backend")
        if (
            destination.device != self._device
            or destination.ndim != 3
            or destination.dtype != torch.uint8
            or not destination.is_contiguous()
            or not destination.numel()
            or not 0 < index(history) <= destination.size(1)
            or destination.size(2) != PAGE
        ):
            raise ValueError("expected contiguous windows of 4096-byte blocks")
        with torch.cuda.device(self._device):
            return bind(destination, index(history))

    def step(self, consumers):
        """Bind consumer IDs to ordered source IDs for one decode generation."""
        self._require_open()
        return SparseStep(self, consumers)

    def discard(self, ticket):
        """Join a cancelled read without publishing any engine slots."""
        read = self._pending.pop(ticket)
        if read.join is not None:
            read.join()

    def release(self, handle):
        """Free a sealed publication only after all its reads have been joined."""
        if any(read.handle is handle for read in self._pending.values()):
            raise RuntimeError("unfinished sparse KV reads")
        self._allocations[handle].segment.close()
        del self._allocations[handle]

    def _close_tier(self):
        # A failed segment release still needs its backend on the next close.
        if not self._allocations:
            self._tier.close()
            self._tier = None

    def close(self):
        """Drain reads and release storage. Retry close after a cleanup failure."""
        if self._tier is None:
            return
        self._closing = True
        # Unwind every read before closing any of its segments, including
        # when a backend reports a failed read during cancellation.
        with ExitStack() as cleanup:
            cleanup.callback(self._close_tier)
            for handle in self._allocations:
                cleanup.callback(self.release, handle)
            while self._pending:
                _, read = self._pending.popitem()
                if read.join is not None:
                    cleanup.callback(read.join)


class SparseStep:
    """A one-shot dependency graph. Caller defines IDs, selection and deadlines.

    submit maps one selection to any number of distinct KV publications.
    acquire waits only for the named consumer's sources, in declaration order.
    Returned tensors are read-only. Repeated consumers share a fetched tensor.
    Use as a context manager or close before releasing the store.
    """

    def __init__(self, store, consumers):
        self._store = store
        self._uses = {key: tuple(sources) for key, sources in consumers.items()}
        if not self._uses or not all(self._uses.values()):
            raise ValueError("each consumer needs at least one source")
        self._left = Counter(s for sources in self._uses.values() for s in sources)
        self._tickets = {}
        self._ready = {}
        self._submitted = set()

    def submit(self, rows, sources):
        """Call on the producer stream once its selection is ready."""
        if not sources or any(
            s not in self._left or s in self._submitted for s in sources
        ):
            raise ValueError("unknown or repeated source")
        try:
            for source, handle in sources.items():
                self._tickets[source] = self._store.submit_gather(handle, rows)
                self._submitted.add(source)
        except Exception:
            self.close()
            raise

    def acquire(self, consumer):
        sources = self._uses[consumer]
        if not self._submitted.issuperset(sources):
            raise RuntimeError("consumer has an unsubmitted source")
        result = []
        try:
            for source in sources:
                if source in self._ready:
                    data, event = self._ready[source]
                    if event is not None:
                        stream = torch.cuda.current_stream(data.device)
                        stream.wait_event(event)
                        data.record_stream(stream)
                else:
                    data = self._store.finish(self._tickets.pop(source))
                    if self._left[source] > 1:
                        event = None
                        if data.is_cuda:
                            event = torch.cuda.current_stream(
                                data.device
                            ).record_event()
                        self._ready[source] = (data, event)
                result.append(data)
                self._left[source] -= 1
                if not self._left[source]:
                    self._ready.pop(source, None)
            del self._uses[consumer]
            return tuple(result)
        except Exception:
            self.close()
            raise

    def close(self):
        self._uses.clear()
        self._ready.clear()
        self._left.clear()
        self._submitted.clear()
        with ExitStack() as cleanup:
            while self._tickets:
                _, ticket = self._tickets.popitem()
                cleanup.callback(self._store.discard, ticket)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
