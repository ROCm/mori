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
import os
import sys
import threading
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from mori.umbp_sparse import SparseRefill, snapshot_plan
from mori.umbp_sparse.backends import FileTier, UmbpTier
from mori.umbp_sparse.refill import PAGE


def plan(src, dst):
    return tuple(src), tuple(dst)


def test_linux_aio_drains_short_reads_and_reuses_context(tmp_path):
    cpp = pytest.importorskip("mori.cpp")
    if not hasattr(cpp, "SparseFileReader"):
        pytest.skip("requires the UMBP native reader")
    reader = cpp.SparseFileReader(False, "linux_aio")
    rows = torch.arange(150).byte().view(-1, 1).expand(-1, PAGE).contiguous()
    dst = torch.empty_like(rows)
    pages = tuple(reversed(range(len(rows))))
    with (tmp_path / "kv").open("w+b", buffering=0) as f:
        f.write(memoryview(rows.numpy()))
        reader.read(f.fileno(), rows.numel(), pages, dst.numpy())
        assert torch.equal(dst, rows.flip(0))
        f.truncate(PAGE)
        with pytest.raises(RuntimeError, match="short"):
            reader.read(f.fileno(), rows.numel(), pages, dst.numpy())
        reader.read(f.fileno(), PAGE, (0,), dst[:1].numpy())
        assert torch.equal(dst[0], rows[0])


def test_hipfile_orders_scratch_on_a_private_stream(tmp_path, monkeypatch):
    calls = []
    io = SimpleNamespace(synchronize=lambda: calls.append("sync-io"))
    compute = SimpleNamespace(synchronize=lambda: calls.append("sync-compute"))
    current = compute

    @contextmanager
    def use(stream):
        nonlocal current
        current = stream
        try:
            yield
        finally:
            current = compute

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: io)
    monkeypatch.setattr(torch.cuda, "stream", use)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setitem(
        sys.modules,
        "mori.cpp",
        SimpleNamespace(
            umbp_hipfile_available=lambda: True,
            umbp_read_hipfile_pages=lambda *args: calls.append("read"),
        ),
    )
    tier = FileTier(tmp_path, device=torch.device("cpu"))
    tier.direct = False  # skip O_DIRECT for this portable stream test
    try:
        segment = tier.seal(torch.zeros(PAGE, dtype=torch.uint8))
        try:
            for _ in range(2):
                assert segment.submit((0,))().shape == (1, PAGE)
                assert current is compute
            assert calls == ["sync-io", "read"] * 2
        finally:
            segment.close()
    finally:
        tier.close()


@pytest.mark.parametrize("slots", [(1, 2), (4, 1)])
@pytest.mark.parametrize("short_read", [False, True])
def test_complete_pages_publish_after_validation(
    tmp_path, monkeypatch, slots, short_read
):
    host = torch.arange(6).byte().view(-1, 1).expand(-1, PAGE).contiguous()
    original = host.clone()
    dest = torch.full_like(host, 42)
    store = SparseRefill(FileTier(tmp_path), PAGE)
    try:
        store.publish(0, [5, 2, 3], {0: host})
        host.fill_(91)
        if short_read:
            segment = store.owners[0][1][0]
            monkeypatch.setattr(segment, "_read", lambda pages: original[:1])
        store.submit(0, plan([3, 5], slots), host, dest)
        assert (dest == 42).all()
        store.finish(0)
        expected = torch.full_like(host, 42)
        expected[list(slots)] = (host if short_read else original)[[3, 5]]
        assert torch.equal(dest, expected)
        # A repeated source needs only one backend page and two published rows.
        if not short_read:
            store.submit(0, plan([2, 2], slots), host, dest)
            store.finish(0)
            expected[list(slots)] = original[[2, 2]]
            assert torch.equal(dest, expected)
    finally:
        store.close()


def test_active_misses_only():
    src = torch.tensor([[70, -1], [20, 21], [99, 99]])
    dst = torch.tensor([[10, -1], [40, 41], [10, 10]])
    counts = torch.tensor([1, 2, 17])
    assert snapshot_plan(src, dst, counts, 2) == ((70, 20, 21), (10, 40, 41))
    assert snapshot_plan(src, dst, counts, 0) == ((), ())
    with pytest.raises(ValueError):
        snapshot_plan(src, dst, counts, 3)


def test_file_refill_attention_input_and_reuse(tmp_path):
    width = 576
    host = (
        torch.arange(20 * width, dtype=torch.int32)
        .reshape(20, width)
        .remainder(197)
        .byte()
    )
    original = host.clone()
    dst = torch.full_like(host, 42)
    store = SparseRefill(FileTier(tmp_path), width)
    try:
        store.publish(3, range(12), {1: host, 2: host + 1})
        # Cold rows must be read from their sealed file. Row 14 uses host.
        host[:12].zero_()
        for layer in (1, 2):
            store.submit(layer, plan([7, 8, 14], [4, 2, 17]), host, dst)
        store.finish(1)
        expected = torch.full_like(dst, 42)
        expected[[4, 2, 17]] = original[[7, 8, 14]]
        assert torch.equal(dst, expected)
        store.finish(2)
        assert torch.equal(dst[[4, 2]], original[[7, 8]] + 1)
        store.release(3)
        host.fill_(51)
        store.publish(3, range(12), {1: host})
        host.zero_()
        store.submit(1, plan([7], [2]), host, dst)
        store.finish(1)
        assert (dst[2] == 51).all()
        store.submit(1, plan([], []), host, dst)
        store.finish(1)
    finally:
        store.close()


@pytest.mark.parametrize("failure", ["read", "short", "submit"])
def test_failure_recovers_all_rows(tmp_path, monkeypatch, failure):
    host = torch.arange(12).byte().reshape(-1, 1)
    dst = torch.full_like(host, 77)
    store = SparseRefill(FileTier(tmp_path), 1)
    try:
        store.publish(0, [0, 1], {2: host})
        store.publish(1, [2, 3], {2: host})
        segment, _ = store.directory[2, 2]
        if failure == "submit":

            def bad_submit(pages):
                raise OSError("submit failed")

            monkeypatch.setattr(segment, "submit", bad_submit)
        elif failure == "short":
            monkeypatch.setattr(
                segment, "_read", lambda _: torch.empty((0, PAGE), dtype=torch.uint8)
            )
        else:
            segment.file.truncate(1)
        host[:4] += 20
        store.submit(2, plan([1, 2], [4, 3]), host, dst)
        assert (dst == 77).all()
        store.finish(2)
        assert dst[:, 0].tolist() == [77, 77, 77, 22, 21, 77, 77, 77, 77, 77, 77, 77]
    finally:
        store.close()


def test_cross_page_dedup_and_drain(tmp_path, monkeypatch):
    host = torch.zeros((10, 576), dtype=torch.uint8)
    dst = torch.full_like(host, 42)
    store = SparseRefill(FileTier(tmp_path), 576)
    entered, proceed = threading.Event(), threading.Event()
    calls = []
    try:
        store.publish(0, range(10), {0: host})
        segment, _ = store.directory[0, 0]
        read = segment._read

        def delayed(pages):
            calls.append(pages)
            entered.set()
            assert proceed.wait(10)
            return read(pages)

        monkeypatch.setattr(segment, "_read", delayed)
        store.submit(0, plan([7, 8, 7], [1, 2, 3]), host, dst)
        assert entered.wait(10)
        assert calls == [(0, 1)]
        assert (dst == 42).all()
        proceed.set()
        store.release(0)
        assert not store.pending and not store.directory
        assert (dst == 42).all()
    finally:
        proceed.set()
        store.close()


def test_publication_rollback_and_slot_bounds(tmp_path):
    host = torch.ones((8, 3), dtype=torch.uint8)
    store = SparseRefill(FileTier(tmp_path), 3)
    try:
        with pytest.raises(ValueError):
            store.publish(0, [0], {1: host, 2: host[:, :1]})
        assert not store.directory and not store.owners
        store.publish(0, [0], {1: host})
        with pytest.raises(ValueError):
            store.publish(1, [0], {1: host})
        with pytest.raises(ValueError):
            store.submit(0, plan([0, 1], [2, 2]), host, host)
        with pytest.raises(IndexError):
            store.submit(0, plan([-1], [1]), host, host)
    finally:
        store.close()


def test_full_tier_keeps_host_admission(tmp_path, monkeypatch):
    host = torch.tensor([[4], [8]], dtype=torch.uint8)
    store = SparseRefill(FileTier(tmp_path), 1)
    seal = store.backend.seal
    created = []

    def limited(data):
        if created:
            raise OSError("no space left")
        created.append(seal(data))
        return created[-1]

    monkeypatch.setattr(store.backend, "seal", limited)
    try:
        store.publish(7, [0, 1], {1: host, 2: host})
        assert created[0].file.closed
        assert not store.directory and not store.owners
        dest = torch.zeros_like(host)
        store.submit(1, plan([1], [0]), host, dest)
        store.finish(1)
        assert dest[:, 0].tolist() == [8, 0]
        # A failed mirror still owns prompt rows on every requested layer.
        # Release supplies only the new decode tail (none in this case).
        store.submit(2, plan([1], [1]), host, dest)
        store.release(7)
        host.fill_(99)
        store.finish(2)
        assert dest[:, 0].tolist() == [8, 0]
    finally:
        store.close()


def test_host_only_release_preserves_other_layers_and_owners(tmp_path, monkeypatch):
    host = torch.arange(6, dtype=torch.uint8).reshape(-1, 1)
    dest = torch.full_like(host, 77)
    store = SparseRefill(FileTier(tmp_path), 1)
    try:
        store.publish("other", [2], {1: host})
        store.publish("different layer", [1], {2: host})

        def full(data):
            raise OSError("full")

        with monkeypatch.context() as patch:
            patch.setattr(store.backend, "seal", full)
            store.publish("old", [1], {1: host})
        with pytest.raises(ValueError):
            store.publish("overlap", [1], {1: host})
        store.submit(1, plan([1, 2, 3], [0, 1, 2]), host, dest)
        store.submit(2, plan([1], [3]), host, dest)
        store.release("old", [3])
        host.fill_(99)
        store.publish("new", [1], {1: host})
        store.finish(1)
        store.finish(2)
        assert dest[:, 0].tolist() == [77, 2, 77, 1, 77, 77]
    finally:
        store.close()


def test_publish_rollback_retries_only_failed_segments():
    calls = [0, 0]
    closed = []
    fail = True

    def cleanup(i):
        calls[i] += 1
        if i == 0 and fail:
            raise OSError("busy")

    segments = [SimpleNamespace(close=lambda i=i: cleanup(i)) for i in range(2)]

    def seal(data):
        if not segments:
            raise OSError("full")
        return segments.pop(0)

    store = SparseRefill(SimpleNamespace(seal=seal, close=lambda: closed.append(1)), 1)
    host = torch.tensor([[3]], dtype=torch.uint8)
    store.publish(7, [0], {1: host, 2: host, 3: host})
    assert calls == [1, 1]
    out = torch.zeros_like(host)
    store.submit(1, plan([0], [0]), host, out)
    store.finish(1)
    assert out.item() == 3
    store.release(7)
    assert calls == [2, 1]
    with pytest.raises(OSError, match="retry"):
        store.close()
    assert not closed
    fail = False
    store.close()
    assert calls == [4, 1] and closed == [1]


def test_umbp_range_client_contract():
    import ctypes

    class MemoryClient:
        def __init__(self):
            self.values = {}

        def supports_ranged_io(self):
            return True

        def put_from_ptr(self, key, ptr, size):
            self.values[key] = ctypes.string_at(ptr, size)
            return True

        def batch_get_ranges_into_ptr(self, keys, ptrs, sizes, offsets):
            data = self.values[keys[0]]
            for ptr, size, offset in zip(ptrs[0], sizes[0], offsets[0]):
                ctypes.memmove(ptr, data[offset : offset + size], size)
            return [True]

        def batch_remove(self, keys):
            for key in keys:
                del self.values[key]

    client = MemoryClient()
    store = SparseRefill(UmbpTier(client), 1)
    host = torch.tensor([[2], [4]], dtype=torch.uint8)
    try:
        store.publish(5, [0, 1], {2: host})
        host.zero_()
        store.submit(2, plan([1, 0], [0, 1]), host, host)
        store.finish(2)
        assert host[:, 0].tolist() == [4, 2]
    finally:
        store.close()
    assert not client.values


def test_cancel_preserves_unrelated_and_mixed_tickets(tmp_path):
    store = SparseRefill(FileTier(tmp_path), 1)
    host = torch.arange(8).byte().view(-1, 1)
    dst = torch.full_like(host, 77)
    try:
        store.publish("old", [0], {1: host, 2: host})
        store.publish("live", [1], {1: host, 2: host})
        store.submit(1, plan([1], [4]), host, dst)
        store.submit(2, plan([0, 1, 2], [3, 4, 5]), host, dst)
        store.release("absent")
        store.release("old", torch.tensor([0, 2]))
        host.zero_()
        store.finish(1)
        store.finish(2)
        assert dst[:, 0].tolist() == [77, 77, 77, 77, 1, 77, 77, 77]
        store.submit(1, plan([1], [3]), host, dst)
        store.release("live")
        store.finish(1)
        assert dst[3].item() == 77
    finally:
        store.close()


def test_spdk_partial_publication_read_failure_and_release_retry():
    from mori.umbp_sparse.spdk import SpdkTier

    class Proxy:
        def __init__(self):
            self.values = {}
            self.short_write = False
            self.short_read = False
            self.remove_error = False

        def transfer(self, keys, data, write):
            status = []
            for i, key in enumerate(keys):
                if write and not (self.short_write and i == 1):
                    self.values[key] = data[i].copy()
                if not write and key in self.values:
                    data[i] = self.values[key]
                status.append(key in self.values and (write or not self.short_read))
            return status

        def remove(self, keys):
            for key in keys:
                self.values.pop(key, None)
            if self.remove_error:
                self.remove_error = False
                return [False] * len(keys)
            return [True] * len(keys)

    proxy = Proxy()
    tier = SpdkTier(proxy, "cpu")
    host = torch.arange(3).byte().view(3, 1).expand(3, PAGE).contiguous()
    dst = torch.zeros_like(host)
    store = SparseRefill(tier, PAGE)
    try:
        proxy.short_write = True
        store.publish(0, range(3), {1: host})
        assert not proxy.values and not store.owners
        proxy.short_write = False
        store.publish(0, range(3), {1: host})
        host.fill_(8)
        store.submit(1, plan([2, 1], [0, 1]), host, dst)
        store.finish(1)
        assert dst[:, 0].tolist() == [2, 1, 0]
        proxy.short_read = True
        store.submit(1, plan([2, 1], [0, 1]), host, dst)
        store.finish(1)
        assert dst[:, 0].tolist() == [8, 8, 0]
        store.publish(1, range(3), {2: host})
        proxy.remove_error = True
        store.release(0)
        store.release(1)
        assert len(tier.cleanup) == 1 and not store.owners
        proxy.remove_error = True
        with pytest.raises(OSError, match="retry backend close"):
            store.close()
        store.close()
        assert not tier.cleanup
    finally:
        store.close()


@pytest.mark.parametrize("native", [True, False])
def test_storage_timeout_owns_fd_until_native_return(tmp_path, monkeypatch, native):
    tier = FileTier(tmp_path, timeout=0.01)
    segment = tier.seal(torch.arange(PAGE).byte())
    segment.direct_fd = os.dup(segment.file.fileno())
    reader = object()
    if native:
        tier.reader = reader
    else:
        tier.read_gpu = reader
    entered, resume, completed = threading.Event(), threading.Event(), threading.Event()
    observed = []

    def delayed(pages, fd, *args):
        entered.set()
        try:
            assert resume.wait(10)
            assert args == ((reader,) if native else ())
            os.lseek(fd, 0, os.SEEK_SET)
            observed.append(os.read(fd, 1))
        finally:
            completed.set()

    monkeypatch.setattr(segment, "_read_native" if native else "_read_gpu", delayed)
    try:
        finish = segment.submit((0,))
        assert entered.wait(10)
        with pytest.raises(FutureTimeoutError):
            finish()
        with pytest.raises(OSError, match="timed out"):
            segment.submit((0,))
        segment.close()
        tier.close()
        resume.set()
        assert completed.wait(10) and observed == [bytes(1)]
    finally:
        resume.set()
        segment.close()
        tier.close()
