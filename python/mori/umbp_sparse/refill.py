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
"""Shared-index refill for compact, fixed-width KV rows. Calls are serialized by the engine."""

import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from operator import index as integer_index

import torch

PAGE = 4096
logger = logging.getLogger(__name__)


@cache
def _fragment_copier():
    # A torch-only install can still use the reference copy on every backend.
    try:
        from .fragments import copy_fragments
    except (ImportError, OSError, RuntimeError):
        return None
    return copy_fragments


def snapshot_plan(src, dst, counts, real):
    """Return active (host row, device slot) pairs, omitting graph padding."""
    if src.ndim != 2 or dst.shape != src.shape or counts.shape != src.shape[:1]:
        raise ValueError("invalid miss plan shape")
    if not 0 <= real <= src.size(0):
        raise ValueError("invalid real batch size")
    lengths = counts[:real].tolist()
    if any(n < 0 or n > src.size(1) for n in lengths):
        raise ValueError("invalid miss count")
    if not any(lengths):
        return (), ()
    mask = torch.arange(src.size(1), device=src.device) < counts[:real, None]
    return tuple(src[:real][mask].tolist()), tuple(dst[:real][mask].tolist())


def _rows(tensor, width):
    if (
        width <= 0
        or not tensor.is_contiguous()
        or tensor[0].numel() * tensor.element_size() != width
    ):
        raise ValueError("refill requires contiguous fixed-width rows")
    return tensor.view(torch.uint8).view(tensor.size(0), width)


@dataclass
class _Read:
    finish: Callable[[], torch.Tensor]
    count: int
    # None means these pages already form the complete batch in request order.
    fragments: list | None


class SparseRefill:
    """Publish immutable segments and own all outstanding reads for one engine worker.

    A backend seals a padded CPU byte tensor and returns a segment. Its
    submit(pages) returns a callable joining that read into a private uint8
    tensor of shape [len(pages), PAGE]. close() releases the segment.
    """

    def __init__(self, backend, width):
        if width <= 0:
            raise ValueError("row width must be positive")
        self.backend = backend
        self.width = width
        self.directory = {}
        self.owners = {}
        # Failed mirrors still own prompt rows until release. Keep them out
        # of the storage directory so a retry can publish the same binding.
        self._host_only = {}
        self._retired = {}
        self.pending = {}
        self.cancelled_layers = set()

    def _close_unpublished(self, owner, segments):
        # A cleanup failure must not mask the admission error or strand
        # sibling segments. These segments were never visible to readers.
        for segment in segments:
            try:
                segment.close()
            except Exception:
                self._retired.setdefault(owner, []).append(segment)
                logger.warning("Deferring KV segment cleanup", exc_info=True)

    def publish(self, owner, host_rows, layers):
        rows = tuple(map(integer_index, host_rows))
        row_set = frozenset(rows)
        layer_set = frozenset(layers)
        if owner in self.owners or len(row_set) != len(rows):
            raise ValueError("request or host rows already published")
        for other, (reserved_layers, reserved_rows) in self._host_only.items():
            if other == owner:
                if (layer_set, row_set) != (reserved_layers, reserved_rows):
                    raise ValueError(
                        "release the previous admission before replacing it"
                    )
            elif not layer_set.isdisjoint(reserved_layers) and not row_set.isdisjoint(
                reserved_rows
            ):
                raise ValueError("overlapping host-only rows")
        # Validate all bindings before any backend can fail partway through.
        for layer, host in layers.items():
            if any(
                (layer, row) in self.directory or not 0 <= row < host.size(0)
                for row in rows
            ):
                raise ValueError("invalid or overlapping host rows")
        entries = {}
        segments = []
        try:
            for layer, host in layers.items():
                if not rows:
                    continue
                values = _rows(host, self.width)[list(rows)].reshape(-1)
                padded = torch.zeros(
                    (values.numel() + PAGE - 1) // PAGE * PAGE,
                    dtype=torch.uint8,
                    device="cpu",
                )
                padded[: values.numel()].copy_(values)
                segment = self.backend.seal(padded)
                segments.append(segment)
                entries.update(
                    {
                        (layer, row): (segment, i * self.width)
                        for i, row in enumerate(rows)
                    }
                )
        except (OSError, MemoryError, torch.OutOfMemoryError):
            self._host_only[owner] = (layer_set, row_set)
            self._close_unpublished(owner, segments)
            logger.warning(
                "Could not mirror prefill; retaining host KV for this admission",
                exc_info=True,
            )
            return
        except BaseException:
            self._close_unpublished(owner, segments)
            raise
        self.directory.update(entries)
        self.owners[owner] = (tuple(entries), segments)
        self._host_only.pop(owner, None)

    def submit(self, layer, plan, host, destination):
        if layer in self.pending:
            raise RuntimeError("previous refill for layer is still pending")
        src, dst = (tuple(map(integer_index, values)) for values in plan)
        host = _rows(host, self.width)
        destination = _rows(destination, self.width)
        if len(src) != len(dst) or len(set(dst)) != len(dst):
            raise ValueError("each refill needs a distinct destination slot")
        host_rows, slots = host.size(0), destination.size(0)
        if any(not 0 <= i < host_rows for i in src) or any(
            not 0 <= i < slots for i in dst
        ):
            raise IndexError("refill row outside its pool")

        groups = defaultdict(list)
        for index, row in enumerate(src):
            entry = self.directory.get((layer, row))
            if entry:
                segment, offset = entry
                groups[segment].append((index, offset))

        reads = []
        # The eager reference keeps the live host replica for mixed plans and
        # whole-layer recovery. No backend writes to an engine slot.
        ticket = (src, dst, host, destination, reads)
        self.cancelled_layers.discard(layer)
        self.pending[layer] = ticket
        try:
            for segment, ranges in groups.items():
                if self.width == PAGE and len(ranges) == len(src):
                    ordered = tuple(offset // PAGE for _, offset in ranges)
                    if len(set(ordered)) == len(ordered):
                        reads.append(_Read(segment.submit(ordered), len(ordered), None))
                        continue
                pages = {}
                fragments = []
                for index, offset in ranges:
                    end = offset + self.width
                    start = offset
                    while start < end:
                        page, within = divmod(start, PAGE)
                        size = min(end - start, PAGE - within)
                        page_index = pages.setdefault(page, len(pages))
                        fragments.append(
                            (index, start - offset, page_index, within, size)
                        )
                        start += size
                reads.append(_Read(segment.submit(tuple(pages)), len(pages), fragments))
        except Exception:
            # Prior submissions are live. Join them before using host recovery.
            self._join(reads)
            reads.clear()
            logger.warning(
                "KV submit failed; recovering layer %s from its host replica",
                layer,
                exc_info=True,
            )

    @staticmethod
    def _join(reads):
        results = []
        failed = False
        for read in reads:
            try:
                values = read.finish()
                if values.shape != (read.count, PAGE) or values.dtype != torch.uint8:
                    raise ValueError("backend returned invalid page data")
                results.append(values)
            except Exception:
                failed = True
                logger.warning(
                    "KV page read failed; using host recovery", exc_info=True
                )
        return None if failed else results

    def finish(self, layer):
        if layer in self.cancelled_layers:
            self.cancelled_layers.remove(layer)
            return
        src, dst, host, destination, reads = self.pending.pop(layer)
        results = self._join(reads)
        if not src:
            return
        if results is not None and len(reads) == 1 and reads[0].fragments is None:
            pages = results[0]
            if pages.is_cuda:
                pages.record_stream(torch.cuda.current_stream(pages.device))
            if all(slot == dst[0] + i for i, slot in enumerate(dst)):
                destination.narrow(0, dst[0], len(dst)).copy_(
                    pages, non_blocking=destination.is_cuda
                )
            else:
                indices = torch.tensor(dst, device=destination.device)
                destination.index_copy_(
                    0,
                    indices,
                    pages.to(destination.device, non_blocking=destination.is_cuda),
                )
            return
        # Assemble privately. Publish all slots together after validating the
        # backend's active statuses; failed batches use the live host replica.
        out = torch.empty(
            (len(src), self.width), dtype=torch.uint8, device=destination.device
        )
        covered = set()
        if results is not None:
            for read, data in zip(reads, results):
                if not data.is_cuda and destination.is_cuda:
                    # One transfer per completed batch, including crossing-page rows.
                    data = data.to(destination.device, non_blocking=True)
                if data.is_cuda:
                    # The backend allocated this tensor on its I/O stream. The
                    # allocator must also observe the last read on this stream.
                    data.record_stream(torch.cuda.current_stream(data.device))
                if (
                    out.is_cuda
                    and data.device == out.device
                    and data.is_contiguous()
                    and len(read.fragments) >= 16
                ):
                    copier = _fragment_copier()
                    if copier is not None and copier(data, out, read.fragments):
                        covered.update(fragment[0] for fragment in read.fragments)
                        continue
                for row, out_offset, page, offset, size in read.fragments:
                    out[row, out_offset : out_offset + size].copy_(
                        data[page, offset : offset + size]
                    )
                    covered.add(row)
        missing = [i for i in range(len(src)) if i not in covered]
        if missing:
            fallback = host[[src[i] for i in missing]].to(destination.device)
            out.index_copy_(
                0, torch.tensor(missing, device=destination.device), fallback
            )
        destination.index_copy_(0, torch.tensor(dst, device=destination.device), out)

    def drain(self):
        for _, _, _, _, reads in self.pending.values():
            self._join(reads)
        self.pending.clear()
        self.cancelled_layers.clear()

    def release(self, owner, host_rows=()):
        # The engine also supplies its live decode-tail rows before recycling.
        entries, segments = self.owners.get(owner, ((), ()))
        fallback = self._host_only.get(owner)
        if self.pending:
            live = set(
                host_rows.tolist() if isinstance(host_rows, torch.Tensor) else host_rows
            )
            by_layer = defaultdict(set)
            for layer, row in entries:
                by_layer[layer].add(row)
            for layer, (src, dst, host, destination, reads) in tuple(
                self.pending.items()
            ):
                recycled = live | by_layer[layer]
                if fallback is not None and layer in fallback[0]:
                    recycled.update(fallback[1])
                if recycled.isdisjoint(src):
                    continue
                self._join(reads)
                del self.pending[layer]
                keep = [i for i, row in enumerate(src) if row not in recycled]
                if keep:
                    # Cancellation is uncommon. Reissue the surviving rows using
                    # their original slots and preserve the layer's finish ticket.
                    self.submit(
                        layer,
                        (tuple(src[i] for i in keep), tuple(dst[i] for i in keep)),
                        host,
                        destination,
                    )
                else:
                    self.cancelled_layers.add(layer)
        for key in entries:
            self.directory.pop(key, None)
        for i, segment in enumerate(segments):
            try:
                segment.close()
            except BaseException:
                self.owners[owner] = ((), segments[i:])
                raise
        self.owners.pop(owner, None)
        self._host_only.pop(owner, None)
        self._close_unpublished(owner, self._retired.pop(owner, ()))

    def close(self):
        self.drain()
        self._host_only.clear()
        for owner in tuple(self.owners):
            self.release(owner)
        for owner in tuple(self._retired):
            self._close_unpublished(owner, self._retired.pop(owner))
        if self._retired:
            raise OSError("unpublished KV segments still live, retry close")
        self.backend.close()
