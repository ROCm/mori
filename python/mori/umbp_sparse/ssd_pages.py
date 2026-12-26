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
"""Live sealed pages. One ordered queue per worker, one generation table per layer."""

import torch
import triton
import triton.language as tl

from .page_refill import MappedPages


@triton.jit
def _invalidate(flags, sealed, first, pages):
    p = tl.program_id(0) * 256 + tl.arange(0, 256)
    # RC6-B packs the selected subblocks in the high bits of the tail word.
    mutable = tl.load(flags + first + p, p < pages, 0) & 1
    tl.store(sealed + p, 0, (p < pages) & (mutable != 0))


@triton.jit
def _plan(
    pairs,
    size,
    masks,
    flags,
    versions,
    sealed,
    counts,
    reads,
    writes,
    dest,
    fault,
    first,
    pages,
    slots,
    limit,
    MASKED: tl.constexpr,
    planned=None,
):
    i = tl.program_id(0)
    n = tl.load(size)
    if (n < 0) | (n > limit):
        tl.atomic_or(fault, 8)
        return
    if i >= n:
        return
    p = tl.load(pairs + 2 * i)
    slot = tl.load(pairs + 2 * i + 1)
    bits = 15
    if MASKED:
        bits = tl.load(masks + i)
    if (
        (p <= 0)
        | (p < first)
        | (p >= first + pages)
        | (slot <= 0)
        | (slot >= slots)
        | (bits < 1)
        | (bits > 15)
    ):
        tl.atomic_or(fault, 8)
        return
    generation = tl.load(versions + p)
    local = p - first
    old = tl.load(sealed + local)
    if (generation <= 0) | (old > generation) | ((tl.load(flags + p) & 1) != 0):
        tl.atomic_or(fault, 8)
        return
    if planned is not None:
        tl.store(planned + i, generation)
    # The planner deduplicates physical pages. Publish the full sealed page
    # once per generation, even if today's selection only needs a single tile.
    if generation != old:
        j = tl.atomic_add(counts + 1, 4)
        k = tl.arange(0, 4)
        tl.store(writes + j + k, local * 4 + k)
    for bit in tl.static_range(4):
        if (bits & (1 << bit)) != 0:
            j = tl.atomic_add(counts, 1)
            tl.store(reads + j, local * 4 + bit)
            tl.store(dest + j, slot * 4 + bit)


@triton.jit
def _commit(pairs, size, versions, sealed, first, fault, planned=None):
    i = tl.program_id(0)
    if (i < tl.load(size)) & (tl.load(fault) == 0):
        page = tl.load(pairs + 2 * i)
        generation = tl.load(versions + page)
        if planned is not None:  # noqa: SIM102 - Triton constexpr pointer guard
            # A recycled page cannot adopt bytes from an earlier transfer.
            if tl.load(planned + i) != generation:
                tl.atomic_or(fault, 8)
                return
        tl.store(sealed + page - first, generation)


class WorkerStorage:
    """Rank-private SSD storage with bounded scratch and explicit retirement."""

    def __init__(self, name, rank, layers, limit):
        if (
            type(rank) is not int
            or rank < 0
            or type(limit) is not int
            or not 0 < limit < 2**25
            or not layers
            or any(type(layer) is not int or layer < 0 for layer in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError("invalid SSD worker geometry")
        self.name, self.rank, self.layers, self.limit = name, rank, layers, limit
        self.bound = set()
        self.retiring = False
        self.queue = self.pipeline = self.dest = self.planned = self.stream = None

    def _open(self, source):
        self.device, self.pages = source.device, len(source)
        span = 4 * self.pages * len(self.layers)
        if span >= 2**31:
            raise ValueError("SSD range exceeds signed tile addressing")
        args = self.device, self.pages, self.rank, self.layers, 4 * self.limit
        if self.name == "io_uring":
            from .uring_queue import FileQueue, async_enabled

            if async_enabled():
                from .history_pipe import HistoryPipeline
                from .uring_queue import PrefetchQueue

                self.pipeline = HistoryPipeline(torch.cuda, self.device)
                self.queue = PrefetchQueue(*args)
                return
        self.stream = torch.cuda.Stream(device=self.device)
        self.dest = torch.empty(4 * self.limit, device=self.device, dtype=torch.int32)
        self.planned = torch.empty(self.limit, device=self.device, dtype=torch.int32)
        if self.name == "io_uring":
            self.queue = FileQueue(*args)
        elif self.name == "mflashkv":
            from .direct_queue import DirectQueue

            self.queue = DirectQueue(*args)
        else:
            raise ValueError("unknown SSD backend")

    def bind(self, layer, source):
        if self.retiring or layer not in self.layers or layer in self.bound:
            raise ValueError("duplicate, closed or foreign SSD binding")
        with torch.cuda.device(source.device):
            op = SSDPages(source, self, self.layers.index(layer))
            if self.queue is None:
                self._open(source)
            if self.device != source.device or self.pages != len(source):
                raise ValueError("inconsistent worker device or extent")
        self.bound.add(layer)
        return op

    @property
    def closed(self):
        return self.retiring and self.queue is None

    def release(self, row):
        # Arena shutdown and partial construction rollback retire all layers.
        # Stop new graph submissions at the first release. Keep the last
        # binding and its scratch reachable if queue drain needs a retry.
        layer = self.layers[row]
        if layer not in self.bound:
            raise RuntimeError("unbound SSD layer")
        self.retiring = True
        if len(self.bound) == 1:
            self.queue.close()
            self.queue = self.dest = self.planned = self.stream = self.pipeline = None
        self.bound.remove(layer)


class SSDPages(MappedPages):
    """Same graph ticket and output ABI as mapped pages. Never read a live tail."""

    def __init__(self, source, worker, row):
        super().__init__(source, tile_kib=4, max_ctas=32, max_requests=worker.limit)
        self.worker, self.row = worker, row
        self.first_page, self.subpage, self.mask4 = 0, False, None
        self.fused_check = True
        self.sealed = torch.zeros(len(source), device=source.device, dtype=torch.int32)
        self.bindings = {}
        self.flags = None

    def bind_span(self, first, logical_pages):
        if (
            self.first_page
            or self.pending is not None
            or type(first) is not int
            or first < 1
            or first + len(self.source) != logical_pages
        ):
            raise ValueError("invalid compact extent")
        self.first_page = first

    def bind_mask4(self, masks):
        if self.mask4 is not None or self.pending is not None:
            raise RuntimeError("unconsumed tile mask")
        self.mask4 = masks

    def bind_workspaces(self, bindings):
        if self.bindings or not bindings:
            raise ValueError("missing or duplicate planner scratch")
        self.bindings = bindings

    def observe_tail(self, tail):
        if self.flags is not None or self.pending is not None or self.bindings:
            raise RuntimeError("duplicate tail state")
        self.flags = tail

    def issue(self, out, pairs, size, error, versions):
        self._validate(out, pairs, size, error)
        w = self.worker
        flags = self.bindings.get(pairs.data_ptr(), self.flags)
        masks = self.mask4
        first, pages = self.first_page, len(self.source)
        if (
            w.retiring
            or len(w.bound) != len(w.layers)
            or self.subpage
            or not self.fused_check
            or len(out) >= 2**29
            or (first and masks is None)
            or flags is None
            or flags.shape != (first + pages,)
            or versions.shape != (first + pages,)
            or (masks is not None and masks.shape != (len(pairs),))
            or any(
                x.device != out.device
                or x.dtype != torch.int32
                or not x.is_contiguous()
                for x in (versions, flags, masks)
                if x is not None
            )
        ):
            raise ValueError("invalid SSD plan or missing page lifetime information")
        self.flags = self.mask4 = None

        def plan(q, dest, planned=None):
            _invalidate[(triton.cdiv(pages, 256),)](flags, self.sealed, first, pages)
            q.counts.zero_()
            _plan[(len(pairs),)](
                pairs,
                size,
                pairs if masks is None else masks,
                flags,
                versions,
                self.sealed,
                q.counts,
                q.reads,
                q.writes,
                dest,
                error,
                first,
                pages,
                len(out),
                len(pairs),
                masks is not None,
                planned,
            )

        def commit(planned=None):
            _commit[(len(pairs),)](
                pairs, size, versions, self.sealed, first, error, planned
            )

        def publish(slot):
            flight = w.queue.flights[slot]
            plan(flight, flight.dest, flight.planned)
            flight.submit(self.row, self.source, error)

            def resolve():
                flight.acquire(self.row, out, error)
                commit(flight.planned)

            return resolve

        with torch.cuda.device(w.device):
            if w.pipeline is not None:
                self.pending = w.pipeline.post(self.row, publish)
                return self.pending
            producer = torch.cuda.current_stream(w.device)
            distinct = w.stream.cuda_stream != producer.cuda_stream
            if distinct:
                w.stream.wait_stream(producer)
            with torch.cuda.stream(w.stream):
                plan(w.queue, w.dest, w.planned)
                w.queue.transfer(self.row * pages * 4, self.source, w.dest, out, error)
                commit(w.planned)
            if distinct:
                producer.wait_stream(w.stream)
        self.pending = object()
        return self.pending

    def finish(self, ticket):
        if ticket is None or ticket is not self.pending:
            raise RuntimeError("foreign or stale ticket")
        if self.worker.pipeline is not None:
            with torch.cuda.device(self.worker.device):
                self.worker.pipeline.before_consume(self.row, ticket)
        super().finish(ticket)

    def discard_after_drain(self):
        """Failed teardown only, after graph destruction and device drain."""
        self.worker.retiring = True
        pipe = self.worker.pipeline
        if pipe is not None:
            pipe.failed = True
            pipe.pending.pop(self.row, None)
        self.pending = None

    def close(self):
        if self.source is not None:
            if self.pending is not None:
                pipeline = self.worker.pipeline
                if pipeline is None or not pipeline.failed:
                    raise RuntimeError("finish before releasing pages")
                # An aborted capture cannot join a partially recorded ticket.
                # The arena is already drained. Never publish its generation.
                pipeline.pending.pop(self.row, None)
                self.pending = None
            self.worker.release(self.row)
            super().close()
            self.bindings = self.sealed = self.flags = self.mask4 = None
