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
"""Two-flight history scheduling for the 1218 worker (RC6-B v9 ordering).

The caller serializes graph construction and does not overlap replays.
G32 keeps all plans on the producer. Only post-plan transfers fork.
"""

from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(eq=False)
class PendingHistory:
    index: int
    slot: int
    lane: object
    ids_ready: object
    resolve: object = None
    ready: object = None


class HistoryPipeline:
    def __init__(self, runtime, device):
        self.runtime, self.device = runtime, device
        # Allow for torch's pool wrapping onto the Indexer or capture stream.
        self.candidates = []
        busy = {0}
        for _ in range(32):
            stream = runtime.Stream(device=device)
            if int(stream.cuda_stream) not in busy:
                busy.add(int(stream.cuda_stream))
                self.candidates.append(stream)
                if len(self.candidates) == 4:
                    break
        if len(self.candidates) < 4:
            raise RuntimeError("not enough distinct history streams")
        self.pending = {}
        self.posting = None
        self.failed = False
        self.main = None

    def reserve_main(self):
        self.drain_edges()
        self.main = self.runtime.current_stream(self.device).cuda_stream

    @contextmanager
    def fork(self, index):
        if (
            self.failed
            or self.posting is not None
            or index in self.pending
            or len(self.pending) >= 2
        ):
            raise RuntimeError("duplicate, failed or excessive history flight")
        runtime = self.runtime
        producer = runtime.current_stream(self.device)
        busy = {self.main, producer.cuda_stream}
        busy.update(p.lane.cuda_stream for p in self.pending.values())
        lane = next(s for s in self.candidates if s.cuda_stream not in busy)
        used = {p.slot for p in self.pending.values()}
        slot = next(i for i in (0, 1) if i not in used)
        event = runtime.Event()
        event.record(producer)
        ticket = PendingHistory(index, slot, lane, event)
        self.posting = self.pending[index] = ticket
        try:
            with runtime.stream(lane):
                lane.wait_event(event)
                yield ticket
                if ticket.resolve is None:
                    raise RuntimeError("missing SSD publication")
        except BaseException:
            self.failed = True
            raise
        finally:
            self.posting = None

    def post(self, index, publish):
        # Standalone page API and serial eager decode have no outer planner fork.
        if self.posting is None:
            with self.fork(index):
                return self.post(index, publish)
        p = self.posting
        if p.index != index or p.resolve is not None or self.failed:
            raise RuntimeError("wrong history owner or duplicate submission")
        p.resolve = publish(p.slot)
        return p

    def after_ep(self, index, main):
        p = self.pending.get(index)
        if (
            self.failed
            or p is None
            or p.ready is not None
            or self.posting is not None
            or p.lane.cuda_stream == main.cuda_stream
            or (self.main is not None and self.main != main.cuda_stream)
        ):
            raise RuntimeError("invalid post-EP history join")
        self.failed = True
        anchor = self.runtime.Event()
        anchor.record(main)
        with self.runtime.stream(p.lane):
            p.lane.wait_event(anchor)
            p.resolve()
            p.resolve = None
            p.ready = self.runtime.Event()
            p.ready.record(p.lane)
        self.failed = False

    def before_consume(self, index, ticket):
        p = self.pending.get(index)
        if self.failed or p is None or p is not ticket:
            raise RuntimeError("stale or foreign history ticket")
        main = self.runtime.current_stream(self.device)
        if self.main is not None and self.main != main.cuda_stream:
            raise RuntimeError("wrong history consumer stream")
        if p.ready is None:
            # Eager callers without a front hook join here, never on Indexer.
            self.after_ep(index, main)
        main.wait_event(p.ready)
        del self.pending[index]

    def drain_edges(self):
        if self.failed or self.pending or self.posting is not None:
            raise RuntimeError("unretired history flight")


class WorkerHistory:
    """Bind only asynchronous page providers; native layers keep the original call."""

    def __init__(self, pages):
        self.routes = {
            i: (p.worker.pipeline, p.row)
            for i, p in enumerate(pages)
            if getattr(getattr(p, "worker", None), "pipeline", None) is not None
        }

    def __bool__(self):
        return bool(self.routes)

    def wrap(self, issue):
        """Legacy non-G32 callers only. G32 must enter through post()."""

        def prefetch(index, *args):
            route = self.routes.get(index)
            if route is None:
                return issue(index, *args)
            pipeline, row = route
            with pipeline.fork(row):
                return issue(index, *args)

        return prefetch

    def after_ep(self, index, main):
        if index in self.routes:
            pipeline, row = self.routes[index]
            pipeline.after_ep(row, main)

    def capture(self, capture_guard):
        @contextmanager
        def guard():
            pipelines = {p for p, _ in self.routes.values()}
            with capture_guard():
                for pipeline in pipelines:
                    pipeline.reserve_main()
                try:
                    yield
                    for pipeline in pipelines:
                        pipeline.drain_edges()
                except BaseException:
                    for pipeline in pipelines:
                        pipeline.failed = True
                    raise
                finally:
                    for pipeline in pipelines:
                        pipeline.main = None

        return guard
