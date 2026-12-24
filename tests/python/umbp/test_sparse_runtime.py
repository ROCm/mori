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
"""Exercise the public runtime contract without torch, vLLM or an accelerator."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def api(monkeypatch):
    import sys

    pkg = ModuleType("_sparse_contract")
    pkg.__path__ = [str(Path(__file__).parents[3] / "python/mori/umbp_sparse")]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    for name in ("history_pipe", "runtime"):
        monkeypatch.delitem(sys.modules, pkg.__name__ + "." + name, raising=False)
    return import_module(pkg.__name__ + ".runtime")


def setup(api, mode="dag", keys=("x", "y"), providers=()):
    log = Mock()
    log.streams.capturing.return_value = False
    log.streams.indices.side_effect = tuple
    log.streams.publish.return_value = "visible"
    log.arena.finish.return_value = ("kv", "map")
    rt = api.SparseKVRuntime(
        log.arena,
        layers=keys,
        group=7,
        pages=1024,
        streams=log.streams,
        mode=mode,
        providers=providers,
    )

    def view(p):
        return SimpleNamespace(
            data_ptr=lambda: p,
            shape=(3, 4),
            stride=lambda: (4, 1),
            device="device",
            dtype="i32",
        )

    return rt, log, api.Selection(view(1), view(2), view(3), 8)


def test_producer_and_order(api):
    rt, log, sel = setup(api)
    receipt = api.WriteReceipt(rt.owner, 7, rt.serial, (8, 5, 8), True)
    assert rt.notify([9], True, group=7, receipt=receipt) == "certified_overwrite"
    rt.stage(7, [0, 3, 5])
    rt.stage(8, [9999])
    with pytest.raises(RuntimeError):
        rt.prefetch("x", sel)
    log.reset_mock()
    rt.commit("pd")
    assert log.mock_calls == [
        call.streams.capturing(),
        call.streams.wait("pd"),
        call.streams.indices([3, 5, 8, 9]),
        call.arena.invalidate((3, 5, 8, 9)),
        call.streams.publish(),
    ]
    rt.prefetch("x", sel)
    log.arena.issue.assert_called_once_with(
        0, sel.ids, sel.table, sel.lengths, 8, "visible"
    )
    rt.prefetch("y", sel)
    with pytest.raises(RuntimeError):
        rt.commit()
    with pytest.raises(RuntimeError):
        rt.prefetch("y", sel)
    with pytest.raises(RuntimeError), rt.consume("x", replace(sel, ids=sel.table)):
        pass
    with rt.consume("x", sel) as data:
        assert data == ("kv", "map")
        with pytest.raises(RuntimeError):
            rt.close()
    with rt.consume("y", sel), pytest.raises(RuntimeError):
        rt.stage(7, [1])
    assert log.arena.release.call_args_list == [call(0), call(1)]
    rt.check()
    rt.close()
    rt.close()
    log.arena.close.assert_called_once()
    with pytest.raises(RuntimeError):
        rt.commit()


@pytest.mark.parametrize(
    "override",
    [
        {"owner": object()},
        {"group": 8},
        {"complete": False},
        {"serial": 1},
        {"changed": (0,)},
        {"changed": (1024,)},
    ],
)
def test_unproven_overwrite_is_sticky(api, override):
    rt, log, _ = setup(api)
    bad = replace(api.WriteReceipt(rt.owner, 7, rt.serial, (7,), True), **override)
    rt.notify([7], True, group=7, receipt=bad)
    rt.notify([8], False, group=7)
    rt.commit()
    log.arena.invalidate.assert_called_once_with(None, full=True)
    assert rt.serial == 1 and not rt.dirty


def test_same_page_reassigned_after_commit(api):
    rt, log, _ = setup(api)
    r = api.WriteReceipt(rt.owner, 7, rt.serial, (1,), True)
    for _ in range(2):
        rt.notify([1], True, group=7, receipt=r)
        rt.commit()
    assert log.arena.invalidate.call_args_list == [call((1,)), call(None, full=True)]


@pytest.mark.parametrize("mode", ["serial", "dag"])
def test_capture_layer_completeness_and_replay_boundary(api, mode):
    rt, log, sel = setup(api, mode, keys=(12, 16))
    rt.notify(list(range(1, 100)), False)
    rt.commit()
    rt.prepare_capture()
    log.streams.capturing.return_value = True
    with rt.capture_guard():
        with pytest.raises(RuntimeError):
            rt.stage(7, [5])
        for layer in (12, 16):
            rt.prefetch(layer, sel)
            with rt.consume(layer, sel):
                pass
    assert [c.args[-1] for c in log.arena.issue.call_args_list] == [None, None]
    log.streams.capturing.return_value = False
    rt.commit()
    assert rt.serial == 2
    rt.prepare_capture()
    log.streams.capturing.return_value = True
    with pytest.raises(RuntimeError, match="missing layer"), rt.capture_guard():
        pass
    log.streams.capturing.return_value = False
    with pytest.raises(RuntimeError):
        rt.commit()
    rt.close()


def test_capture_deferred_provider(api):
    pipeline = Mock()
    provider = SimpleNamespace(worker=SimpleNamespace(pipeline=pipeline), row=5)
    rt, log, sel = setup(api, providers=(object(), provider))
    rt.prepare_capture()
    log.streams.capturing.return_value = True
    with rt.capture_guard():
        for k in ("x", "y"):
            rt.prefetch(k, sel)
            rt.after_ep(k, "main")
            with rt.consume(k, sel):
                pass
    assert pipeline.mock_calls == [
        call.reserve_main(),
        call.after_ep(5, "main"),
        call.drain_edges(),
    ]
    assert pipeline.main is None


def test_release_on_consumer_exception(api):
    rt, log, sel = setup(api)
    rt.prefetch("x", sel)
    with pytest.raises(ValueError), rt.consume("x", sel):
        raise ValueError("abort")
    log.arena.release.assert_called_once_with(0)
    rt.drained()


@pytest.mark.parametrize(
    "during", ["issue", "finish", "release", "check", "invalidate"]
)
def test_poison_partial_enqueue(api, during):
    rt, log, sel = setup(api)
    getattr(log.arena, during).side_effect = OSError("device")
    rt.stage(7, [23])
    with pytest.raises(OSError):
        rt.commit()
        rt.prefetch("x", sel)
        with rt.consume("x", sel):
            pass
        rt.check()
    with pytest.raises(RuntimeError, match="failed"):
        rt.commit()
    rt.close()


def test_failed_drain_is_retryable_but_decode_is_not(api):
    rt, log, sel = setup(api)
    log.arena.close.side_effect = [OSError("drain"), None]
    with pytest.raises(OSError):
        rt.close()
    with pytest.raises(RuntimeError):
        rt.prefetch("x", sel)
    rt.close()
    rt.close()
    assert log.arena.close.call_count == 2


def test_stale_prepare_cannot_survive_a_device_fault(api):
    rt, log, _ = setup(api)
    rt.prepare_capture()
    log.arena.prepare_capture.side_effect = OSError("sync")
    with pytest.raises(OSError):
        rt.prepare_capture()
    with pytest.raises(RuntimeError):
        rt.commit()
    rt.close()
    log.arena.close.assert_called_once()


def test_failed_async_completion_can_drain(api):
    pipe = Mock()
    provider = SimpleNamespace(worker=SimpleNamespace(pipeline=pipe), row=0)
    rt, log, sel = setup(api, keys=(12,), providers=(provider,))
    rt.prefetch(12, sel)
    pipe.after_ep.side_effect = OSError("resolve")
    with pytest.raises(OSError):
        rt.after_ep(12, None)
    with pytest.raises(RuntimeError):
        rt.check()
    rt.close()
    log.arena.close.assert_called_once()


def test_layout_capacity_and_bounds(api):
    import numpy as np

    layout = import_module(api.__package__ + ".placement").PageLayout
    data = layout(3, 5, 2, 4096)
    assert data.capacity == 8
    data.check_binding(pages=9, primary_bytes=24576, extension_bytes=40960)
    with pytest.raises(ValueError):
        data.check_binding(pages=10, primary_bytes=24576, extension_bytes=40960)

    def targets(p, layer, backing=80000):
        return data.targets(
            np.asarray(p, dtype=np.uint64),
            np.asarray(layer, dtype=np.uint64),
            primary_base=4096,
            extension_base=backing,
        )

    home, t = targets([1, 3, 4, 8], [0, 1, 0, 1])
    assert list(home) == [True, True, False, False]
    assert list(t) == [4096, 4096 + 5 * 4096, 80000, 80000 + 9 * 4096]
    for p, layer in (([0], [1]), ([9], [0]), ([2], [2]), ([1, 1], [0, 0])):
        with pytest.raises(ValueError):
            targets(p, layer)
    with pytest.raises(ValueError):
        targets([1], [0], 8192)


def test_live_workspace_is_not_recycled(api):
    ring = import_module(api.__package__ + ".refill_ring").RefillRing
    work = SimpleNamespace(
        used=False,
        recorded=False,
        released=Mock(),
        pairs=(0, 1),
        count=[1, 2],
        table=[1, 2],
    )
    provider = Mock()
    r = ring(
        [work],
        [provider, provider],
        [Mock(), Mock()],
        destination=None,
        versions=None,
        fault=None,
    )
    stream = Mock()
    r.issue(0, 1, stream, None, Mock())
    with pytest.raises(RuntimeError):
        r.release(0, stream)
    with pytest.raises(RuntimeError):
        r.reset()
    with pytest.raises(RuntimeError):
        r.issue(1, 1, stream, None, Mock())
    assert r.finish(0) == [1]
    with pytest.raises(RuntimeError):
        r.issue(1, 1, stream, None, Mock())
    r.release(0, stream)
    r.issue(1, 1, stream, None, Mock())
    stream.wait_event.assert_called_once_with(work.released)
    r.finish(1)
    r.release(1, stream)
    r.reset()
    assert not work.recorded


def test_explicit_ticket_joins_tail_and_cannot_cross_workers(api):
    rt, log, selection = setup(api)
    other, _, _ = setup(api)
    ticket = rt.prefetch("x", selection)
    foreign = other.prefetch("x", selection)
    with pytest.raises(RuntimeError), rt.acquire(foreign):
        pass
    with rt.acquire(ticket, tail_ready="written") as views:
        assert views == ("kv", "map")
        log.arena.release.assert_not_called()
    events = log.mock_calls
    assert events.index(call.streams.wait("written")) < events.index(
        call.arena.finish(0)
    )
    assert events.index(call.arena.finish(0)) < events.index(call.arena.release(0))
    rt.commit()
    rt.prefetch("x", selection)
    with pytest.raises(RuntimeError), rt.acquire(ticket):
        pass
    with rt.consume("x", selection), other.acquire(foreign):
        pass


@pytest.mark.parametrize("parts", [1, 4])
def test_set32_group_versions_and_layer_state(api, monkeypatch, parts):
    import sys

    import numpy as np

    hot = import_module(api.__package__ + ".hot_cache")

    class Tensor(np.ndarray):
        device = "mock"

        def fill_(self, value):
            self.fill(value)
            return self

        def index_add_(self, axis, ids, values):
            assert axis == 0
            np.add.at(self, ids, values)

        def add_(self, value):
            self += value

    torch = SimpleNamespace(
        int32=np.int32,
        long=np.int64,
        zeros=lambda shape, device, dtype: np.zeros(shape, dtype=dtype).view(Tensor),
        ones_like=np.ones_like,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    cache = hot.Set32Cache(
        pages=11,
        layers=2,
        slots=32 * parts,
        parts=parts,
        policy=hot.Set32Policy(),
        device="mock",
    )
    assert cache.tags.shape == (2, 3, 32 * parts)
    assert cache.directory.shape == (2, 11 * parts)
    assert cache.valid.shape == (2, 32 * parts)
    cache.valid[0, 1] = 5
    cache.step[0] = 83
    cache.invalidate(np.array([1, 5], dtype=np.int64).view(Tensor))
    assert cache.versions.tolist() == [1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 1]
    with pytest.raises(ValueError):
        cache.invalidate(np.array([2], dtype=np.int32).view(Tensor))
    assert cache.epoch.item() == 1
    cache.invalidate(None, full=True)
    assert cache.versions.tolist() == [2, 3, 2, 2, 2, 3, 2, 2, 2, 2, 2]
    assert cache.step.tolist() == [83, 0] and cache.epoch.item() == 2
    assert cache.valid[:, 1].tolist() == [5, 0]  # Invalidated by generation only.


def test_set32_window_and_layout_contract(api):
    hot = import_module(api.__package__ + ".hot_cache")
    for invalid in [True, -1, 2**31, 0.1]:
        with pytest.raises(ValueError):
            hot.Set32Policy(invalid)
    assert hot.Set32Policy().age_limit == 128
    assert hot.Set32Policy(0).age_limit == 0
    assert hot.Set32Policy(None).age_limit == 2**31 - 1
    for name, value in (("pages", 1), ("layers", 0), ("slots", 33), ("parts", 2)):
        config = {"pages": 11, "layers": 2, "slots": 32, "parts": 1}
        config[name] = value
        with pytest.raises(ValueError):
            hot.Set32Cache(**config, policy=hot.Set32Policy(), device="mock")
