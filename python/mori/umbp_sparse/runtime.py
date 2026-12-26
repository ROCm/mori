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
"""Framework-independent ownership and lifetime of a rank-local sparse KV group.

One producer stream, one ordered sequence of non-overlapping decode steps.
The arena supplies the device layout and kernels. No model or engine imports.
"""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Protocol

from .history_pipe import WorkerHistory


@dataclass(frozen=True)
class Selection:
    """Borrowed device views, valid through the last use of the returned KV."""

    ids: object
    table: object
    lengths: object
    query_length: int

    def signature(self):
        return (
            self.query_length,
            *(
                (x.data_ptr(), tuple(x.shape), tuple(x.stride()), x.dtype, x.device)
                for x in (self.ids, self.table, self.lengths)
            ),
        )


@dataclass(frozen=True, eq=False)
class _Ticket:
    """Hold device views until the last consumer leaves its context."""

    layer: int
    serial: int
    selection: Selection
    signature: tuple


@dataclass(frozen=True)
class WriteReceipt:
    """Complete physical changes, including retired pages, for one producer epoch."""

    owner: object
    group: int
    serial: int
    changed: tuple[int, ...]
    complete: bool


class PageArena(Protocol):
    """Device implementation. Layer indices are dense, local to this binding.

    issue orders against the commit event and previous slot releases.
    finish joins outstanding IO and mutable tails before returning the two views.
    release records a stream edge after the last consumer. close drains devices.
    """

    def invalidate(self, ids, *, full=False): ...
    def prepare_capture(self): ...
    def issue(self, layer, ids, table, lens, q, ready): ...
    def finish(self, layer): ...
    def release(self, layer): ...
    def check(self): ...
    def close(self): ...


class TorchStreams:
    """Optional HIP/CUDA bridge. Tests and non-Torch engines can inject their own."""

    def __init__(self, device):
        import torch

        self.torch = torch
        self.device = device
        self.ready = torch.cuda.Event()

    def capturing(self):
        return self.torch.cuda.is_current_stream_capturing()

    def wait(self, event):
        self.torch.cuda.current_stream(self.device).wait_event(event)

    def publish(self):
        self.ready.record(self.torch.cuda.current_stream(self.device))
        return self.ready

    def indices(self, pages):
        t = self.torch
        return t.tensor(pages, dtype=t.long, pin_memory=True).to(
            self.device, non_blocking=True
        )


class SparseKVRuntime:
    """Own one group's page versions, capture obligations and consumer leases.

    A layer key belongs to the caller (e.g. a model layer ID). Physical page
    zero is reserved. Enter consume on the consuming stream, after its usual
    producer dependency. An issue or device failure poisons the binding.
    """

    def __init__(
        self,
        arena: PageArena,
        *,
        layers,
        group,
        pages,
        streams,
        mode="dag",
        providers=(),
    ):
        keys = tuple(layers)
        self.layers = {key: i for i, key in enumerate(keys)}
        if not keys or len(self.layers) != len(keys) or mode not in ("dag", "serial"):
            raise ValueError("missing or aliased layers or invalid mode")
        if type(pages) is not int or pages < 2:
            raise ValueError("expected physical page count including zero")
        providers = tuple(providers)
        if providers and len(providers) != len(keys):
            raise ValueError("expected one provider per bound layer")
        self.arena, self.group, self.pages = arena, group, pages
        self.mode, self.streams = mode, streams
        self.history = WorkerHistory(providers) if mode == "dag" else None
        self.owner, self.serial = object(), 0
        self._staged = set()
        self._rows = {}
        self._full = False
        self._ready = None
        self._capture = None
        self._prepared = False
        self._issued = {}
        self._leased = set()
        self._failed = self._closed = False

    @property
    def staged(self):
        return frozenset(self._staged)

    @property
    def dirty(self):
        return self._full or bool(self._staged)

    @property
    def capturing(self):
        return self._capture is not None

    def _live(self):
        if self._closed or self._failed:
            raise RuntimeError("discard failed or closed sparse KV runtime")

    def drained(self):
        self._live()
        if self._issued or self._leased:
            raise RuntimeError("unconsumed sparse KV lease")

    def _boundary(self):
        self.drained()
        if self.capturing or self.streams.capturing():
            raise RuntimeError("ownership update during capture")

    def valid_pages(self, ids):
        return type(ids) in (tuple, list) and all(
            type(p) is int and 0 < p < self.pages for p in ids
        )

    def stage(self, group, pages):
        """Explicit producer changes. None denotes unknown coverage."""
        if group != self.group:
            return
        self._boundary()
        if pages is None:
            self._full = True
            return
        changed = tuple(pages)
        if any(type(p) is not int or not 0 <= p < self.pages for p in changed):
            raise ValueError("invalid physical page")
        self._staged.update(p for p in changed if p)

    def retire_row(self, row):
        """Forget an unbound row. Its retired extents remain dirty until commit."""
        self._boundary()
        if type(row) is not int or row < 0:
            raise ValueError("invalid retired row")
        self.stage(self.group, self._rows.pop(row, ()))

    def abandon_row(self, *, group, row):
        """Fail closed when a writer aborts without a known row postcondition."""
        if group == self.group:
            self.stage(group, None)
            if type(row) is int and row >= 0:
                self._rows.pop(row, None)
            else:
                self._rows.clear()

    def update_row(self, ids, overwrite, *, group, row, start, prior, receipt=None):
        """Record an authoritative row edit before its publication fence.

        A complete write receipt covers ALL changed physical pages in this
        epoch (append/COW, alias changes, tail and generation reuse included).
        Without one, invalidate the union of both extents on replacement.
        Unknown extents poison this epoch, even if a later notice is complete.
        """
        if group != self.group:
            return "unrelated"
        self._boundary()
        if type(row) is not int or row < 0:
            self._rows.clear()
            self.stage(group, None)
            return "unknown_row"
        valid = (
            type(overwrite) is bool
            and self.valid_pages(ids)
            and type(prior) is int
            and prior >= 0
            and type(start) is int
            and start == (0 if overwrite else prior)
        )
        old = self._rows.get(row, ())
        if not valid or (prior and prior != len(old)):
            self._rows.pop(row, None)
            if valid and overwrite:
                self._rows[row] = tuple(ids)
            self.stage(group, None)
            return "unknown_extent"
        patch = tuple(ids)
        if not overwrite:
            # Empty authoritative extent means a recycled row. Retire any
            # previously tracked pages, even on a zero-length append. A
            # complete receipt cannot waive these retirements.
            self._rows[row] = old + patch if prior else patch
            required = patch if prior else old + patch
            return self.notify(required, False, group=group, receipt=receipt)
        self._rows[row] = patch
        if receipt is None:
            self.stage(group, old + patch)
            return "conservative_overwrite"
        # A receipt may omit unchanged sealed pages, but never a retired,
        # moved or newly assigned page. A row reset has no stable positions.
        if prior:
            before = tuple(
                p for i, p in enumerate(old) if i >= len(patch) or p != patch[i]
            )
            after = tuple(
                p for i, p in enumerate(patch) if i >= len(old) or p != old[i]
            )
            required = before + after
        else:
            required = old + patch
        return self.notify(required, True, group=group, receipt=receipt)

    def notify(self, ids, overwrite, *, group=None, receipt=None):
        """Never infer write coverage from table equality."""
        if group is not None and group != self.group:
            return "unrelated"
        if not self.valid_pages(ids) or type(overwrite) is not bool:
            why = "invalid_notice"
        elif receipt is not None:
            if (
                type(receipt) is WriteReceipt
                and receipt.owner is self.owner
                and receipt.complete is True
                and type(receipt.serial) is int
                and receipt.serial == self.serial
                and group is not None
                and receipt.group == self.group
                and type(receipt.changed) is tuple
                and self.valid_pages(receipt.changed)
            ):
                self.stage(self.group, (*ids, *receipt.changed))
                return "certified_overwrite" if overwrite else "append"
            why = "unproven_coverage"
        elif overwrite:
            why = "overwrite_no_receipt"
        else:
            self.stage(self.group, ids)
            return "append"
        self.stage(self.group, None)
        return why

    def commit(self, pd_ready=None, *, full=False, batch=None, publisher=None):
        """Order producer writes before generation bumps, once before a step."""
        self._boundary()
        self._failed = True
        if pd_ready is not None:
            self.streams.wait(pd_ready)
        if (publisher is None) != (batch is None):
            raise ValueError("expected a publisher and complete batch together")
        exact = not full and not self._full
        if exact and publisher is not None:
            # The journal represents a complete epoch. A separate dirty
            # notification must never be silently dropped or counted twice.
            exact = not self._staged and publisher.publish(self, batch)
        if not exact:
            self.arena.invalidate(None, full=True)
        elif self._staged:
            self.arena.invalidate(self.streams.indices(sorted(self._staged)))
        self._ready = self.streams.publish()
        self._staged.clear()
        self._full = self._prepared = False
        self.serial += 1
        self._failed = False
        if publisher is not None:
            # An epoch batch carries physical changes, not new row extents.
            # Do not later reuse pre-batch evidence for a row-wise edit.
            self._rows.clear()
            return exact

    def claim_writes(self, writer, slots):
        """Order exact device destinations after all host-side notifications.

        The producer retains its normal stream dependency on the last consumer.
        A separate publication edge precedes the next model graph. Never allow
        a failed launch to leave the last committed epoch usable.
        """
        self.wait_for_publication()
        self._failed = True
        writer.publish(self, slots)
        self._ready = self.streams.publish()
        self._failed = False

    def wait_for_publication(self):
        """Join the latest PD + generation edge before an external graph replay.

        The producer must order this commit after the previous graph's final
        consumer. A read-side wait cannot make concurrent writes safe.
        """
        self._boundary()
        if self.dirty or self._ready is None:
            raise RuntimeError("commit the current writer epoch before replay")
        self.streams.wait(self._ready)

    def prepare_capture(self):
        self._boundary()
        if self.dirty:
            raise RuntimeError("commit writes before capture")
        self._prepared = False
        self._failed = True
        self.arena.prepare_capture()
        self._failed = False
        self._ready = None
        self._prepared = True

    @contextmanager
    def capture_guard(self):
        self.drained()
        if (
            self.capturing
            or not self.streams.capturing()
            or not self._prepared
            or self.dirty
        ):
            raise RuntimeError("prepare a fresh capture")
        self._prepared = False
        self._capture = set()
        try:
            guard = self.history.capture(nullcontext) if self.history else nullcontext
            with guard():
                yield
                self.drained()
                if len(self._capture) != len(self.layers):
                    raise RuntimeError("missing layer in capture")
        except BaseException:
            self._failed = True
            raise
        finally:
            self._capture = None

    def _issue(self, i, selection):
        if self.dirty or i in self._issued or i in self._leased:
            raise RuntimeError("dirty pages or duplicate prefetch")
        if self.streams.capturing() != self.capturing:
            raise RuntimeError("capture outside runtime guard")
        if self.capturing:
            if i in self._capture:
                raise RuntimeError("duplicate layer in capture")
            self._capture.add(i)
        else:
            self._prepared = False
        signature = selection.signature()
        self._failed = True
        self.arena.issue(
            i,
            selection.ids,
            selection.table,
            selection.lengths,
            selection.query_length,
            self._ready,
        )
        ticket = _Ticket(i, self.serial, selection, signature)
        self._issued[i] = ticket
        self._failed = False
        return ticket

    def prefetch(self, key, selection: Selection):
        self._live()
        i = self.layers[key]
        if self.mode == "dag":
            return self._issue(i, selection)
        return None

    def after_ep(self, key, stream):
        self._live()
        if self.history:
            i = self.layers[key]
            self._failed = True
            self.history.after_ep(i, stream)
            self._failed = False

    @contextmanager
    def consume(self, key, selection: Selection):
        """Return page and remapped table views, both borrowed until scope exit."""
        self._live()
        i = self.layers[key]
        if self.mode == "serial":
            self._issue(i, selection)
        ticket = self._issued.get(i)
        if ticket is None or ticket.signature != selection.signature():
            raise RuntimeError("missing issue or wrong consumer")
        with self.acquire(ticket) as views:
            yield views

    @contextmanager
    def acquire(self, ticket, *, tail_ready=None):
        """Explicit ticket API. Queue a separate mutable-tail dependency if provided."""
        self._live()
        if (
            type(ticket) is not _Ticket
            or self._issued.get(ticket.layer) is not ticket
            or ticket.serial != self.serial
        ):
            raise RuntimeError("foreign, stale or already consumed ticket")
        i = ticket.layer
        self._failed = True
        if tail_ready is not None:
            self.streams.wait(tail_ready)
        views = self.arena.finish(i)
        del self._issued[i]
        self._leased.add(i)
        self._failed = False
        try:
            yield views
        finally:
            try:
                self.arena.release(i)
            except BaseException:
                self._failed = True
                raise
            finally:
                self._leased.remove(i)

    def check(self):
        self.drained()
        self._failed = True
        self.arena.check()
        self._failed = False

    def close(self):
        if self._closed:
            return
        if self.capturing or self._leased or self.streams.capturing():
            raise RuntimeError("close during capture or consumption")
        if not self._failed:
            self.drained()
        # A backend may fail its first drain. Keep the binding reachable for
        # another close(), but never allow a new step after teardown began.
        failed = self._failed
        self._failed = True
        if failed and hasattr(type(self.arena), "close_failed"):
            self.arena.close_failed()
        else:
            self.arena.close()
        self._closed = True
