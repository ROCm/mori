# SPDX-License-Identifier: MIT
"""Offline startup, lifecycle and scalar execution of the planner's actual kernel body."""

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
    lane = dict(
        target="test",
        target_index=0,
        queue_id=1,
        first_block=32,
        block_count=80,
        layers=[46, 47],
    )
    doc = dict(schema=1, rank=2, device="cuda:0", writable=True, lanes={"0": lane})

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
    opts = dict(rank=0, layer=6, max_requests=32)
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

    def run(bits):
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
        )
        return counts.data

    assert run(5) == [2, 4]
    assert list(writes.data) == [4, 5, 6, 7]
    assert list(reads.data[:2]) == [4, 6] and list(dest.data[:2]) == [8, 10]
    ssd._commit(pairs, size, versions, sealed, 5, fault)
    assert run(2) == [1, 0]
    versions.data[6] = 2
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
