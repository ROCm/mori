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
"""CPU replay of the actual event wiring; no GPU, model, files or SSD needed."""

from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = spec_from_file_location(
    "history_pipe",
    Path(__file__).parents[3] / "python/mori/umbp_sparse/history_pipe.py",
)
history = module_from_spec(spec)
spec.loader.exec_module(history)


class Stream:
    def __init__(self, handle):
        self.cuda_stream = handle
        self.waits = []

    def wait_event(self, event):
        assert event.stream is not self
        self.waits.append(event)


class Event:
    def record(self, stream):
        self.stream = stream


class Runtime:
    Event = Event

    def __init__(self, handles):
        self.main, self.side = Stream(1), Stream(2)
        self.current = self.main
        self.handles = iter(handles)

    def Stream(self, device):
        return Stream(next(self.handles))

    @contextmanager
    def stream(self, lane):
        before, self.current = self.current, lane
        try:
            yield
        finally:
            self.current = before

    def current_stream(self, device):
        return self.current


@pytest.mark.parametrize("layers", [list(range(66)), [0, 1, 4, 5, 6, 13, 65]])
def test_two_in_flight_ep_unchanged_and_wait_only_for_own_ready(layers):
    rt = Runtime([0, 1, 2, 2, 3, 4])
    p = history.HistoryPipeline(rt, 0)
    pending, calls = {}, []
    pages = [object() for _ in range(66)]
    for row, i in enumerate(layers):
        pages[i] = SimpleNamespace(worker=SimpleNamespace(pipeline=p), row=row)
    bridge = history.WorkerHistory(pages)

    def native(i):
        if i not in layers:
            assert rt.current is rt.side
            return
        assert rt.current.cuda_stream in (3, 4)

        def publish(slot):
            assert slot not in {old.slot for old in pending.values()}
            calls.append(("submit", i))
            return lambda: calls.append(("join", i))

        pending[i] = p.post(pages[i].row, publish)
        assert pending[i].ids_ready.stream is rt.side
        assert pending[i].lane.waits[-1] is pending[i].ids_ready

    issue = bridge.wrap(native)

    @contextmanager
    def capture():
        yield

    def push(i):
        with rt.stream(rt.side):
            issue(i)
            done = Event()
            done.record(rt.side)
        assert not rt.side.waits
        rt.main.wait_event(done)  # original exact ID guard

    with bridge.capture(capture)():
        push(0)
        for i in range(66):
            if i < 65:
                push(i + 1)
            n = len(rt.main.waits)
            bridge.after_ep(i, rt.main)
            assert len(rt.main.waits) == n
            if i in layers:
                ticket = pending.pop(i)
                assert ticket.lane.waits[-1].stream is rt.main
                assert ticket.ready.stream is ticket.lane
                assert calls[-1] == ("join", i)
                with pytest.raises(RuntimeError):
                    p.before_consume(ticket.index, object())
                p.before_consume(ticket.index, ticket)
                assert rt.main.waits[-1] is ticket.ready
    assert calls[:3] == [("submit", 0), ("submit", 1), ("join", 0)]
    assert len(calls) == 2 * len(layers)
    assert len(rt.main.waits) == 66 + len(layers)
    p.drain_edges()


def test_eager_join_and_replay_guards():
    rt = Runtime([1, 2, 3, 4])
    p = history.HistoryPipeline(rt, 0)
    p.reserve_main()
    calls = []

    def publish(slot):
        return lambda: calls.append(slot)

    a, b = p.post(1, publish), p.post(3, publish)
    assert a.slot != b.slot
    with pytest.raises(RuntimeError):
        p.post(4, publish)
    with pytest.raises(RuntimeError):
        p.drain_edges()
    p.before_consume(1, a)
    c = p.post(1, publish)
    with pytest.raises(RuntimeError):
        p.before_consume(1, a)
    p.before_consume(3, b)
    p.before_consume(1, c)
    assert calls == [0, 1, 0]
    p.drain_edges()


def test_aborted_capture_cannot_reuse_pending_slot():
    rt = Runtime([1, 2, 3, 4])
    pipeline = history.HistoryPipeline(rt, 0)
    page = SimpleNamespace(worker=SimpleNamespace(pipeline=pipeline), row=0)
    bridge = history.WorkerHistory([page])

    @contextmanager
    def capture():
        yield

    with (
        pytest.raises(RuntimeError, match="wrong history consumer stream"),
        bridge.capture(capture)(),
    ):
        with rt.stream(rt.side):
            ticket = pipeline.post(0, lambda slot: lambda: None)
        bridge.after_ep(0, rt.main)
        with rt.stream(rt.side):
            pipeline.before_consume(0, ticket)
    assert pipeline.failed and pipeline.main is None
    with pytest.raises(RuntimeError):
        pipeline.post(1, lambda slot: lambda: None)


def test_refuse_pool_wrap_and_failed_enqueue():
    with pytest.raises(RuntimeError):
        history.HistoryPipeline(Runtime([1, 2] * 16), 0)
    rt = Runtime([3, 4, 5, 6])
    p = history.HistoryPipeline(rt, 0)
    with pytest.raises(RuntimeError), p.fork(0):
        pass
    with pytest.raises(RuntimeError):
        p.post(1, lambda slot: lambda: None)
    assert not history.WorkerHistory([object(), object()])
