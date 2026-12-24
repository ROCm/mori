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
"""Startup, lifecycle and scalar execution of the planner kernel."""

import importlib
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    # Load only the worker subpackage. Do not require ROCm or import native extensions.
    name = "_worker_test"
    pkg = ModuleType(name)
    pkg.__path__ = [
        str(Path(__file__).resolve().parents[3] / "python/mori/umbp_sparse")
    ]
    lang = ModuleType("triton.language")
    lang.constexpr = int
    triton = ModuleType("triton")
    triton.jit = lambda f: f
    triton.language = lang
    for key, mod in (
        (name, pkg),
        ("triton", triton),
        ("triton.language", lang),
        ("torch", ModuleType("torch")),
    ):
        monkeypatch.setitem(sys.modules, key, mod)
    yield importlib.import_module(name + ".refill_config")
    for key in list(sys.modules):
        if key.startswith(name + "."):
            sys.modules.pop(key)


def factories(api, backends=None):
    return api.refill_factories(
        range(46, 62),
        rank=3,
        max_requests=512,
        max_ctas=32,
        tile_kib=4,
        backends=backends,
    )


@pytest.mark.parametrize("medium", [None, "dram"])
def test_native_worker_skips_ssd_imports_and_factories(api, monkeypatch, medium):
    monkeypatch.delenv("MORI_UMBP_BACKEND", raising=False)
    monkeypatch.delenv("MORI_UMBP_SSD_BACKEND", raising=False)
    if medium:
        monkeypatch.setenv("MORI_UMBP_BACKEND", medium)
    assert factories(api) == {}
    assert api.__package__ + ".ssd_pages" not in sys.modules
    native = sys.modules[api.__package__ + ".page_refill"].MappedPages
    op = object.__new__(native)
    op.tile_kib = 4
    api.prepare_planner([op], [op], None)
    assert api.__package__ + ".ssd_pages" not in sys.modules


@pytest.mark.parametrize("driver", ["io_uring", "mflashkv"])
def test_config_only_selection_and_rank_sharing(api, monkeypatch, driver):
    monkeypatch.setenv("MORI_UMBP_BACKEND", "ssd")
    monkeypatch.setenv("MORI_UMBP_SSD_BACKEND", driver)
    bound = factories(api)
    worker = bound[0].func.__self__
    assert worker.name == driver and worker.rank == 3
    assert worker.layers == list(range(46, 62))
    assert bound[15].func.__self__ is worker and bound[15].args == (61,)
    assert factories(api, {}) == {}  # explicit native override
    mixed = factories(api, {48: ("ssd", {}), 61: ("dram", {})})
    assert set(mixed) == {2, 15}
    assert mixed[2].func.__self__.name == "io_uring"
    assert mixed[15].keywords["options"] == {"tile_kib": 4, "max_ctas": 32}


@pytest.mark.parametrize(
    "backend,driver",
    [
        ("auto", None),
        ("dram", "io_uring"),
        ("ssd", ""),
        ("ssd", "linux_aio"),
    ],
)
def test_config_rejects_ambiguous_selection(api, backend, driver):
    with pytest.raises(ValueError):
        api.select_backend(backend, driver)


def test_invalid_overrides_fail_before_open(api):
    for bad in [{45: ("dram", {})}, {50: ("ssd", {"path": "/dev/sda"})}]:
        with pytest.raises(ValueError):
            factories(api, bad)


def test_native_grant_validation(api):
    grant = importlib.import_module(api.__package__ + ".grants")
    direct = importlib.import_module(api.__package__ + ".direct_queue")
    lane = {
        "target": "test",
        "target_index": 0,
        "queue_id": 1,
        "first_block": 32,
        "block_count": 80,
        "layers": [46, 47],
    }
    doc = {
        "schema": 1,
        "rank": 2,
        "device": "cuda:0",
        "writable": True,
        "lanes": {"0": lane},
    }

    def check():
        return grant._validate(doc, 2, "cuda:0", {0: [46, 47]}, 10, direct.DirectGrant)

    assert check()[0].options(80)["first_block"] == 32
    for key, invalid in (("block_count", 79), ("layers", [47, 46]), ("first_block", 0)):
        old, lane[key] = lane[key], invalid
        with pytest.raises((ValueError, PermissionError)):
            check()
        lane[key] = old
    doc["writable"] = False
    with pytest.raises(PermissionError):
        check()


@pytest.mark.parametrize("flag", [None, "1", "0", "bogus"])
def test_io_uring_prefetch_only_at_worker_setup(api, monkeypatch, flag):
    monkeypatch.setitem(sys.modules, "fcntl", ModuleType("fcntl"))
    queue = importlib.import_module(api.__package__ + ".uring_queue")
    pipe = importlib.import_module(api.__package__ + ".history_pipe")
    ssd = importlib.import_module(api.__package__ + ".ssd_pages")
    monkeypatch.setattr(ssd, "torch", Mock())
    monkeypatch.setattr(pipe, "HistoryPipeline", Mock())
    monkeypatch.setattr(queue, "FileQueue", Mock())
    monkeypatch.setattr(queue, "PrefetchQueue", Mock())
    if flag is None:
        monkeypatch.delenv("MORI_UMBP_SSD_PREFETCH", raising=False)
    else:
        monkeypatch.setenv("MORI_UMBP_SSD_PREFETCH", flag)

    storage = ssd.WorkerStorage("io_uring", 3, [48, 49], 64)

    class Source(list):
        device = "gpu"

    source = Source(range(8))
    if flag == "bogus":
        with pytest.raises(ValueError):
            storage._open(source)
        queue.PrefetchQueue.assert_not_called()
        queue.FileQueue.assert_not_called()
    else:
        storage._open(source)
        args = ("gpu", 8, 3, [48, 49], 256)
        if flag == "0":
            queue.FileQueue.assert_called_once_with(*args)
            queue.PrefetchQueue.assert_not_called()
            assert storage.pipeline is None
        else:
            queue.PrefetchQueue.assert_called_once_with(*args)
            queue.FileQueue.assert_not_called()
            assert storage.pipeline is pipe.HistoryPipeline.return_value
            assert storage.dest is storage.stream is None


def test_ssd_ticket_only_scatters_and_commits_after_join(api, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    ssd = importlib.import_module(api.__package__ + ".ssd_pages")
    torch = MagicMock()
    torch.cuda.device.return_value = nullcontext()
    monkeypatch.setattr(ssd, "torch", torch)
    monkeypatch.setattr(ssd.triton, "cdiv", lambda *args: 1, raising=False)
    events = []
    for name in ("_invalidate", "_plan", "_commit"):
        kernel = MagicMock()
        kernel.__getitem__.return_value.side_effect = lambda *args, n=name: (
            events.append(n)
        )
        monkeypatch.setattr(ssd, name, kernel)
    owner = ssd.WorkerStorage("io_uring", 0, [48], 8)
    owner.bound.add(48)
    owner.device = "gpu"
    owner.pipeline = Mock()
    owner.queue = Mock()
    flight = Mock()
    owner.queue.flights = [None, flight]
    flight.submit.side_effect = lambda *args: events.append("submit")
    flight.acquire.side_effect = lambda *args: events.append("acquire")
    owner.pipeline.post.side_effect = lambda row, publish: publish(1)
    owner.pipeline.before_consume.side_effect = lambda row, resolve: resolve()

    def tensor(size):
        t = MagicMock(shape=(size,), device="gpu", dtype=torch.int32)
        t.__len__.return_value = size
        return t

    layer = object.__new__(ssd.SSDPages)
    layer.worker, layer.row, layer.source = owner, 0, tensor(16)
    layer.first_page, layer.fused_check, layer.subpage = 1, True, False
    layer.pending, layer.bindings, layer.sealed = None, {}, tensor(16)
    layer.mask4, layer.flags, layer._validate = tensor(8), tensor(17), Mock()
    output, error = tensor(64), tensor(1)
    ticket = layer.issue(output, tensor(8), tensor(1), error, tensor(17))
    assert events == ["_invalidate", "_plan", "submit"]
    flight.submit.assert_called_once_with(0, layer.source, error)
    layer.finish(ticket)
    assert events == ["_invalidate", "_plan", "submit", "acquire", "_commit"]
    flight.acquire.assert_called_once_with(0, output, error)
    with pytest.raises(RuntimeError):
        layer.finish(ticket)


def test_worker_closes_only_after_last_layer(api):
    ssd = importlib.import_module(api.__package__ + ".ssd_pages")
    owner = ssd.WorkerStorage("io_uring", 0, [2, 3], 32)
    owner.queue = q = Mock()
    owner.bound.update([2, 3])
    owner.release(1)
    assert owner.retiring and not owner.closed
    q.close.assert_not_called()
    with pytest.raises(ValueError):
        owner.bind(3, None)
    owner.release(0)
    q.close.assert_called_once()
    assert owner.closed


def test_aborted_prefetch_drains_without_publication(api):
    ssd = importlib.import_module(api.__package__ + ".ssd_pages")
    owner = ssd.WorkerStorage("io_uring", 0, [2], 32)
    owner.bound.add(2)
    owner.queue = queue = Mock()
    owner.pipeline = pipeline = Mock(failed=False, pending={0: object()})
    page = object.__new__(ssd.SSDPages)
    page.source, page.pending = object(), pipeline.pending[0]
    page.worker, page.row = owner, 0
    with pytest.raises(RuntimeError):
        page.close()
    queue.close.assert_not_called()
    pipeline.failed = True
    page.close()
    assert not pipeline.pending and owner.closed and page.source is None
    queue.close.assert_called_once()


def test_failed_drain_retains_last_owner_until_retry(api):
    ssd = importlib.import_module(api.__package__ + ".ssd_pages")
    owner = ssd.WorkerStorage("mflashkv", 0, [2], 32)
    owner.queue = q = Mock()
    owner.bound.add(2)
    q.close.side_effect = [OSError("drain"), None]
    with pytest.raises(OSError):
        owner.release(0)
    assert owner.retiring and not owner.closed
    assert owner.bound == {2} and owner.queue is q
    owner.release(0)
    assert owner.closed and not owner.bound
    assert q.close.call_count == 2


def test_standalone_dispatch_and_ambiguous_options(api, monkeypatch):
    pages = importlib.import_module(api.__package__ + ".page_refill")
    ssd = importlib.import_module(api.__package__ + ".ssd_pages")
    storage = Mock()
    monkeypatch.setattr(ssd, "WorkerStorage", storage)
    source = object()
    opts = {"rank": 0, "layer": 6, "max_requests": 32}
    pages.open_refill(source, backend="ssd", **opts)
    storage.assert_called_once_with("io_uring", 0, [6], 32)
    storage.return_value.bind.assert_called_once_with(6, source)
    pages.open_refill(source, backend="ssd", ssd_backend="mflashkv", **opts)
    storage.assert_called_with("mflashkv", 0, [6], 32)
    with pytest.raises(ValueError):
        pages.open_refill(source, backend="dram", ssd_backend="mflashkv", **opts)
    with pytest.raises(ValueError):
        pages.open_refill(
            source,
            backend="ssd",
            ssd_backend="io_uring",
            options={"ssd_backend": "io_uring"},
            **opts,
        )
    assert storage.call_count == 2


def test_prepare_planner_preserves_native_tail_and_rejects_ssd_tail(api):
    ssd = importlib.import_module(api.__package__ + ".ssd_pages")
    page = object.__new__(ssd.SSDPages)
    page.bindings = {}
    native = object.__new__(ssd.MappedPages)
    native.tile_kib = 4
    pairs = Mock()
    pairs.data_ptr.return_value = 4096
    flags = object()
    with pytest.raises(ValueError):
        api.prepare_planner([native], [page], [(pairs, flags)])
    api.prepare_planner([page], [native], [(pairs, flags)])
    assert page.bindings == {4096: flags}
    with pytest.raises(ValueError):
        api.prepare_planner([page], [native], [(pairs, flags)])


def test_direct_transfer_orders_publication_and_completion(api):
    from unittest.mock import MagicMock

    direct = importlib.import_module(api.__package__ + ".direct_queue")
    queue = object.__new__(direct.DirectQueue)
    queue.inflight = queue.closed = queue.poison = False
    queue.errors = Mock()
    queue.counts = [2, 4]
    queue.reads, queue.writes = object(), object()
    queue.tier = Mock()
    ops = Mock()
    queue._submit, queue._finish = ops.submit, ops.finish
    src, out, dest, fault = MagicMock(), object(), object(), Mock()
    src.__len__.return_value = 10
    src.stride.return_value = 65536
    queue.transfer(80, src, dest, out, fault)
    assert [op[0] for op in ops.mock_calls] == ["submit", "finish", "submit", "finish"]
    assert [op.args[-1] for op in ops.mock_calls] == [True, True, False, False]
    assert ops.submit.call_args_list[0].args == (queue.writes, [4], src, 16384, 4, True)
    assert ops.submit.call_args_list[1].kwargs == {"block_offset": 80, "block_span": 40}
    assert ops.finish.call_args.args == (dest, out, 1, 1, False)
    fault.bitwise_or_.assert_called_once_with(queue.errors)
    queue.poison = True
    with pytest.raises(RuntimeError):
        queue.transfer(80, src, dest, out, fault)


class Pointer:
    def __init__(self, values, index=0):
        self.data, self.index = values, index

    def __add__(self, offset):
        return Pointer(self.data, self.index + offset)

    def __sub__(self, offset):
        return self + (-offset)


def test_plan_publish_mask_reuse_generation_and_fault(api):
    ssd = importlib.import_module(api.__package__ + ".ssd_pages")
    tl = ssd.tl
    tl.program_id = lambda _: 0
    tl.load = lambda ptr: ptr.data[ptr.index]
    tl.static_range = range
    tl.arange = np.arange

    def store(ptr, value):
        ptr.data[ptr.index] = value

    def add(ptr, value):
        old = tl.load(ptr)
        store(ptr, old + value)
        return old

    tl.store, tl.atomic_add = store, add
    tl.atomic_or = lambda ptr, v: store(ptr, tl.load(ptr) | v)
    pairs, size, fault = Pointer([6, 2]), Pointer([1]), Pointer([0])
    flags = Pointer([0] * 8)
    versions, sealed = Pointer([1] * 8), Pointer([0] * 3)
    reads, writes, dest = (Pointer(np.zeros(4, dtype=int)) for _ in range(3))

    planned = Pointer([0])

    def run(bits, snapshot=None):
        counts = Pointer([0, 0])
        ssd._plan(
            pairs,
            size,
            Pointer([bits]),
            flags,
            versions,
            sealed,
            counts,
            reads,
            writes,
            dest,
            fault,
            5,
            3,
            4,
            1,
            True,
            snapshot,
        )
        return counts.data

    assert run(5) == [2, 4]
    assert list(writes.data) == [4, 5, 6, 7]
    assert list(reads.data[:2]) == [4, 6] and list(dest.data[:2]) == [8, 10]
    ssd._commit(pairs, size, versions, sealed, 5, fault)
    assert run(2, planned) == [1, 0]
    assert planned.data == [1]
    versions.data[6] = 2
    ssd._commit(pairs, size, versions, sealed, 5, fault, planned)
    assert sealed.data[1] == 1 and fault.data[0] == 8
    fault.data[0] = 0
    assert run(15) == [4, 4]
    fault.data[0] = 16  # failed completion must leave publication unchanged
    ssd._commit(pairs, size, versions, sealed, 5, fault)
    assert sealed.data[1] == 1
    flags.data[6] = 1
    fault.data[0] = 0
    assert run(1) == [0, 0] and fault.data[0] == 8
    flags.data[6] = 0
    for p, slot, bits in [
        (4, 2, 1),
        (8, 2, 1),
        (6, 4, 1),
        (6, 0, 1),
        (6, 1, 0),
        (6, 1, 16),
    ]:
        pairs.data[:] = [p, slot]
        fault.data[0] = 0
        assert run(bits) == [0, 0] and fault.data[0] == 8


def load_plan(api, env):
    cls = importlib.import_module(api.__package__ + ".worker_plan").WorkerPlan
    return cls.read(
        rank=1,
        layers=range(2, 68),
        max_pairs=160 * 128,
        grid=32,
        tile_kib=4,
        pages=49343,
        env=env,
    )


@pytest.mark.parametrize(
    ("name", "flag", "expected"),
    [
        ("dram", "0", 0),
        ("io_uring", "1", 671096830),
        ("io_uring", "0", 336203795),
        ("mflashkv", "0", 0),
    ],
)
def test_s20_transport_receipt(api, name, flag, expected):
    from types import SimpleNamespace

    env = {}
    if name != "dram":
        env = {
            "MORI_UMBP_BACKEND": "ssd",
            "MORI_UMBP_SSD_BACKEND": name,
            "MORI_UMBP_SSD_PREFETCH": flag,
        }
    plan = load_plan(api, env)
    assert plan.name == name and plan.ordered_gate == (name != "dram")
    assert plan.cost()["file_staging_min_B"] == expected
    plan.require_workspace(expected)
    if expected:
        with pytest.raises(ValueError, match="workspace"):
            plan.require_workspace(expected - 1)
    assert list(plan.backends()) == ([] if name == "dram" else list(range(2, 68)))
    pages = importlib.import_module(api.__package__ + ".page_refill").MappedPages
    ssd = importlib.import_module(api.__package__ + ".ssd_pages").SSDPages
    owner = SimpleNamespace(
        bound=set(plan.layers),
        layers=plan.layers,
        limit=plan.max_pairs,
        rank=1,
        name=name,
        closed=False,
        queue=SimpleNamespace(flights=[1, 2] if plan.prefetch else []),
        pipeline=True if plan.prefetch else None,
    )

    def make(cls, i):
        op = object.__new__(cls)
        op.source = range(plan.pages)
        op.max_ctas, op.tile_kib = 32, 4
        op.pending = None
        if cls is ssd:
            op.worker, op.row = owner, i
        return op

    main = [make(pages if name == "dram" else ssd, i) for i in range(66)]
    tail = [make(pages, i) for i in range(66)]
    owner.queue.routed = False
    rec = plan.receipt(main, tail)
    assert rec["tail"] == "dram" and rec["driver"] == name and rec["layers"] == 66
    if name != "dram":
        assert rec["ssd_extent_B"] == 49343 * 66 * 16384
        with pytest.raises(RuntimeError, match="not honored"):
            plan.receipt(tail, tail)
        with pytest.raises(RuntimeError, match="owner"):
            plan.receipt(main[::-1], tail)
    else:
        report, gate = plan.activate(
            main,
            tail,
            fault=None,
            workspace=0,
            is_tensor=lambda _: False,
            mode="original",
            width=2,
        )
        assert report["host_B"] == report["device_B"] == 0
        assert not report["checked_before_output"] and gate is None
    main[0].pending = object()
    with pytest.raises(RuntimeError, match="ticket"):
        plan.receipt(main, tail)


@pytest.mark.parametrize(
    "env",
    [
        {"MORI_UMBP_SSD_PREFETCH": "1"},
        {"MORI_UMBP_BACKEND": "ssd", "MORI_UMBP_SSD_PREFETCH": "true"},
        {"MORI_UMBP_BACKEND": "ssd", "MORI_UMBP_URING_ROUTE": "guess"},
        {
            "MORI_UMBP_BACKEND": "ssd",
            "MORI_UMBP_SSD_BACKEND": "mflashkv",
            "MORI_UMBP_SSD_PREFETCH": "1",
        },
    ],
)
def test_s20_policy_rejection(api, env):
    with pytest.raises(ValueError):
        load_plan(api, env)


def test_charge_two_flights_aliased_scratch_and_native(api):
    from types import SimpleNamespace as Obj

    c = importlib.import_module(api.__package__ + ".completion")

    def tensor(ptr, n, gpu=True):
        st = Obj(data_ptr=lambda: ptr, nbytes=lambda: n)
        return Obj(
            untyped_storage=lambda: st, is_cuda=gpu, device="cuda" if gpu else "cpu"
        )

    flights = [
        Obj(data=tensor(i, 23, False), dest=tensor(i, 42), reads=tensor(i, 42))
        for i in (11, 12)
    ]
    q = Obj(flights=flights, native_storage=lambda: (33, 8))
    owner = Obj(dest=None, planned=None, queue=q, closed=False)
    ops = [Obj(worker=owner, sealed=tensor(i, 7)) for i in (13, 14)]
    charge = c.storage_charge(ops, lambda x: hasattr(x, "untyped_storage"))
    assert charge == {
        "device_B": 106,
        "host_B": 79,
        "native_device_B": 8,
        "native_host_B": 33,
    }


def test_gate_collective_failure_poison_and_capture(api, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace as Obj

    c = importlib.import_module(api.__package__ + ".completion")
    plan = load_plan(api, {"MORI_UMBP_BACKEND": "ssd"})
    torch = sys.modules["torch"]
    dist = ModuleType("torch.distributed")
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    torch.distributed = dist
    torch.int32 = "int32"
    torch.cuda = Obj(is_current_stream_capturing=lambda: False)
    calls = []
    state = Obj(inference=True, remote=0)

    @contextmanager
    def mode(flag):
        state.inference = flag
        try:
            yield
        finally:
            state.inference = True

    torch.inference_mode = mode
    dist.get_world_size = lambda group: 8

    def gather(rows, spec, group):
        assert not state.inference
        rows[:] = [(rank, spec[1]) for rank in range(8)]
        calls.append("gather")

    dist.all_gather_object = gather
    dist.ReduceOp = Obj(MAX=1)

    def reduce(status, op, group):
        assert not state.inference
        status.value = max(status.value, state.remote)
        calls.append("check")

    dist.all_reduce = reduce
    fault = Obj()

    def copy(**kwargs):
        assert not state.inference and kwargs == {
            "device": "cpu",
            "copy": True,
            "non_blocking": False,
        }
        buf = Obj(value=0, dtype="int32", numel=lambda: 1, ne_=lambda x: None)
        buf.item = lambda: buf.value
        return buf

    fault.detach = lambda: Obj(to=copy)
    group = object()
    gate = c.StepGate(plan, "g32", fault)
    gate(group)
    state.remote = 1
    with pytest.raises(RuntimeError, match="discard"):
        gate(group)
    state.remote = 0
    with pytest.raises(RuntimeError, match="failed"):
        gate(group)
    assert state.inference and calls == ["gather", "check", "check"]
    torch.cuda.is_current_stream_capturing = lambda: True
    with pytest.raises(RuntimeError, match="gate"):
        c.StepGate(plan, "g32", fault)(group)
    assert calls == ["gather", "check", "check"]


def test_bad_alias_in_s20_hot_workspaces(api):
    page = importlib.import_module(api.__package__ + ".ssd_pages").SSDPages
    pairs = Mock()
    pairs.data_ptr.return_value = 14
    with pytest.raises(ValueError, match="aliased"):
        api.prepare_planner([object.__new__(page)], [], [(pairs, 1), (pairs, 2)])


def test_route_mismatch_and_rank_drift(api, monkeypatch):
    c = importlib.import_module(api.__package__ + ".completion")
    dist = ModuleType("torch.distributed")
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    sys.modules["torch"].distributed = dist
    dist.get_world_size = lambda group: 8

    def gather(rows, spec, group):
        rows[:] = [(rank, spec[1]) for rank in range(8)]
        rows[-1] = (7, (*spec[1][:-1], "raid0"))

    dist.all_gather_object = gather
    plan = load_plan(api, {"MORI_UMBP_BACKEND": "ssd"})
    with pytest.raises(RuntimeError, match="inconsistent"):
        c.validate_workers(plan, "g32", object(), 8)


def test_native_accounting_or_missing_symbol(api, monkeypatch):
    import ctypes
    from types import SimpleNamespace as Obj

    monkeypatch.setitem(sys.modules, "fcntl", ModuleType("fcntl"))
    q = importlib.import_module(api.__package__ + ".uring_queue").PrefetchQueue
    ctx = Obj(lib=Obj(), ctx=123)
    with pytest.raises(RuntimeError, match="rebuild"):
        q.native_storage(ctx)

    @ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    )
    def report(addr, host, device):
        if addr != 123:
            return -1
        host[0] = 2**32 + 777
        device[0] = 8
        return 0

    ctx.lib.mori_prefetch_storage = report
    assert q.native_storage(ctx) == (2**32 + 777, 8)
    ctx.ctx = 124
    with pytest.raises(RuntimeError, match="receipt"):
        q.native_storage(ctx)


@pytest.mark.parametrize("name", ["io_uring", "mflashkv"])
def test_teardown_with_unconsumed_sync_ticket(api, name):
    from types import SimpleNamespace

    ssd = importlib.import_module(api.__package__ + ".ssd_pages")
    ring = importlib.import_module(api.__package__ + ".refill_ring")
    owner = ssd.WorkerStorage(name, 0, [2], 32)
    owner.queue = q = Mock()
    owner.bound.add(2)
    owner.pipeline = None
    op = object.__new__(ssd.SSDPages)
    op.worker, op.row, op.pending, op.source = owner, 0, object(), object()
    tail = SimpleNamespace(pending=None, close=Mock())
    work = ring.RefillRing(
        [object()], [op], [tail], destination=None, versions=None, fault=None
    )
    with pytest.raises(RuntimeError, match="finish"):
        op.close()
    drain = Mock(side_effect=[OSError("sync"), None])
    with pytest.raises(OSError):
        work.abort(drain)
    assert op.pending is not None and not owner.closed
    q.close.assert_not_called()
    work.abort(drain)
    assert owner.closed and not owner.bound and op.pending is None
    q.close.assert_called_once()
    tail.close.assert_called_once()


@pytest.mark.parametrize(
    "first,page,slot,mask,subpage,ok",
    [
        (0, 2, 1, 15, False, True),
        (0, 0, 1, 15, False, False),
        (7, 7, 1, 5, False, True),
        (7, 6, 1, 5, False, False),
        (7, 8, 2, 8, False, True),
        (7, 9, 1, 3, False, False),
        (7, 8, 1, 0, False, False),
        (7, 8, 1, 16, False, False),
        (7, 7, 0, 1, False, False),
        (7, 7 * 4 + 2, 7, 15, True, True),
        (7, 7 * 4 + 2, 3, 15, True, False),
    ],
)
def test_mapped_copy_address_mask_and_padding(
    api, first, page, slot, mask, subpage, ok
):
    # Run the kernel body with one simulated CTA. Address arithmetic is in
    # bytes until the cast to int32, then vector offsets count 32-bit words.
    pages = importlib.import_module(api.__package__ + ".page_refill")
    tl = pages.tl
    tl.program_id = lambda _: 0
    tl.num_programs = lambda _: 1
    tl.where = lambda c, x, y: x if c else y
    tl.arange = np.arange
    tl.int64, tl.int32 = int, int
    tl.pointer_type = lambda x: x

    class Scalar(int):
        def to(self, dtype):
            return dtype(self)

    class BytePointer(Pointer):
        def __add__(self, offset):
            return BytePointer(self.data, self.index + offset)

        def to(self, dtype):
            return Pointer(self.data, self.index // 4)

    def load(ptr):
        result = ptr.data[ptr.index]
        return Scalar(result) if np.isscalar(result) else result

    def store(ptr, value):
        ptr.data[ptr.index] = value

    tl.load, tl.store = load, store
    tl.atomic_or = lambda ptr, v: store(ptr, tl.load(ptr) | v)
    stride = 3 * 16384
    source = np.arange(4 * stride // 4, dtype=np.int32) + 1
    dst = np.zeros(3 * 4096, dtype=np.int32)
    expected = dst.copy()
    fault = Pointer([0])
    pages._copy_tiles(
        BytePointer(source),
        BytePointer(dst),
        Pointer([page, slot]),
        Pointer([1]),
        fault,
        stride,
        1,
        2 if first else 4,
        3,
        Pointer([mask]),
        first,
        subpage,
        not subpage,
        True,
    )
    assert bool(fault.data[0]) != ok
    if ok:
        for i in range(4):
            if subpage and i != page % 4 or not mask & (1 << i):
                continue
            base = (page // 4 if subpage else page) - first
            a = base * (stride // 4) + i * 1024
            b = (slot if subpage else 4 * slot + i) * 1024
            expected[b : b + 1024] = source[a : a + 1024]
    np.testing.assert_array_equal(dst, expected)


@pytest.mark.parametrize(
    "driver,flag",
    [("dram", "0"), ("mflashkv", "0"), ("io_uring", "1"), ("io_uring", "0")],
)
def test_shared_backend_receipt(api, driver, flag):
    from importlib import import_module

    m = import_module(api.__package__ + ".backend_policy")
    env = {
        "MORI_UMBP_BACKEND": "dram" if driver == "dram" else "ssd",
        "MORI_UMBP_SSD_PREFETCH": flag,
    }
    if driver != "dram":
        env["MORI_UMBP_SSD_BACKEND"] = driver
    expected = {"pages": 49343, "layers": 66, "max_pairs": 32768}
    cost = m.storage_cost(driver, flag == "1", **expected)
    host = cost["file_staging_min_B"] + int(flag)
    device = cost["sealed_index_B"] + cost["direct_scratch_min_B"] + int(flag)
    env["MORI_UMBP_HOST_WORKSPACE_BYTES"] = str(host)
    receipt = dict(
        rank=3,
        driver=driver,
        prefetch=flag == "1",
        route="auto",
        actual_route="raid0" if flag == "1" else None,
        checked_before_output=driver != "dram",
        tail="dram",
        host_B=host,
        device_B=device,
        native_host_B=int(flag),
        native_device_B=int(flag),
        **cost,
        **expected,
    )
    m.verify_storage_receipt(receipt, env, rank=3, **expected)
    for k, val in (
        ("rank", 4),
        ("pages", 0),
        ("max_pairs", 16384),
        ("host_B", host + 1),
        ("tail", "ssd"),
        ("ssd_extent_B", 1),
        ("sealed_index_B", 1),
        ("checked_before_output", driver == "dram"),
        ("prefetch", int(flag)),
        ("actual_route", "other"),
        ("native_device_B", device + 1),
        ("native_device_B", int(flag) + 1),
        ("native_host_B", int(flag) + 1),
        ("host_B", host - 1),
    ):
        with pytest.raises(ValueError):
            m.verify_storage_receipt({**receipt, k: val}, env, rank=3, **expected)
