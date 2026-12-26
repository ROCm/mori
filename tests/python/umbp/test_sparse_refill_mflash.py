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
"""Exercise MORI's actual batch and extent lifecycle using a CPU transport double."""

import ctypes
import struct
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from mori.umbp_sparse import SparseRefill
from mori.umbp_sparse.mflash import MFlashTier
from mori.umbp_sparse.refill import PAGE


class Bridge:
    status_bytes = 64
    success = 1

    def __init__(self):
        self.pages = {}
        self.trace = []
        self.active = None
        self.fail = False
        self.closed = False
        self.batches = []

    def provide(self, scratch, count, name):
        self.scratch = scratch
        return SimpleNamespace(device_link=42, lkey=7, close=self.close)

    def close(self):
        self.closed = True

    def requests(self, pages, ptr, lkey):
        assert lkey == 7 and ptr == self.scratch.data_ptr()
        return struct.pack(f"={len(pages)}Q", *pages)

    def batch(self, link, items, count, capacity, status):
        assert link == 42
        self.batches.append((items, count, capacity, status))
        return struct.pack("=QQQQ", items, count, capacity, status)

    def submit(self, direct, batch, stream, write):
        assert self.active is None
        self.active = batch, write
        self.trace.append(("submit", direct))
        return 0

    def finish(self, direct, batch, stream):
        assert self.active[0] == batch
        items, count, capacity, status = struct.unpack(
            "=QQQQ", ctypes.string_at(batch, 32)
        )
        active = ctypes.c_int32.from_address(count).value
        assert 0 < active <= capacity
        for i, page in enumerate(
            struct.unpack(f"={active}Q", ctypes.string_at(items, active * 8))
        ):
            code = ctypes.c_int32.from_address(status + i * self.status_bytes)
            assert code.value == -1
            if self.active[1]:
                self.pages[page] = self.scratch[i].clone()
            else:
                self.scratch[i].copy_(self.pages[page])
            code.value = 3 if self.fail else 1
        self.active = None
        self.trace.append(("finish", direct))
        return 0


@pytest.fixture
def bridge(monkeypatch):
    bridge = Bridge()
    stream = SimpleNamespace(
        cuda_stream=4,
        synchronize=lambda: None,
        wait_stream=lambda _: None,
        query=lambda: True,
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setitem(sys.modules, "mori_mflashkv_hip", bridge)
    monkeypatch.setitem(sys.modules, "test_refill_owner", bridge)
    return bridge


@pytest.mark.parametrize("options,expected", [({}, 1), ({"rd_atomic": 8}, 8)])
def test_native_rdma_read_credits(bridge, monkeypatch, tmp_path, options, expected):
    (tmp_path / "target.bin").write_bytes(b"endpoint")

    def prepare(hca, endpoint, first, count, gpu, scratch, size, credits):
        assert credits == expected
        (tmp_path / "connected").touch()
        return b"peer"

    link = SimpleNamespace(prepare=prepare, activate=lambda: None, close=lambda: None)
    monkeypatch.setattr(bridge, "RemoteLink", lambda: link, raising=False)
    tier = MFlashTier(
        "mflashkv",
        "cpu",
        block_count=4,
        hca="test",
        exchange_directory=tmp_path,
        first_block=0,
        **options,
    )
    try:
        assert (tmp_path / "peer.bin").read_bytes() == b"peer"
    finally:
        tier.close()


@pytest.mark.parametrize("credits", [0, 17, True, 2.5])
def test_invalid_rdma_read_credits(bridge, credits):
    with pytest.raises(ValueError, match="rd_atomic"):
        MFlashTier("mflashkv", "cpu", block_count=4, rd_atomic=credits)


@pytest.mark.parametrize("name", ["xio", "mflashkv"])
def test_single_link_serialization_and_failure(bridge, name, monkeypatch):
    def numpy_unavailable(*args, **kwargs):
        raise RuntimeError("NumPy is unavailable")

    monkeypatch.setattr(torch.Tensor, "numpy", numpy_unavailable)
    tier = MFlashTier(
        name,
        "cpu",
        block_count=8,
        capacity_pages=2,
        provider="test_refill_owner:provide",
    )
    store = SparseRefill(tier, PAGE)
    host = torch.arange(3).byte().view(3, 1).expand(3, PAGE).contiguous()
    dst = torch.zeros_like(host)
    try:
        store.publish(9, range(3), {1: host, 2: host + 8})
        host.fill_(5)
        plan = (tuple(range(3)), (2, 1, 0))
        store.submit(1, plan, host, dst)
        store.submit(2, plan, host, dst)
        store.finish(1)
        assert dst[:, 0].tolist() == [2, 1, 0]
        store.finish(2)
        assert dst[:, 0].tolist() == [10, 9, 8]
        assert all(direct == (name == "xio") for _, direct in bridge.trace)
        assert [op for op, _ in bridge.trace] == ["submit", "finish"] * 8
        assert len(bridge.batches) == 1 and bridge.batches[0][2] == 2
        bridge.fail = True
        store.submit(1, plan, host, dst)
        store.finish(1)
        assert (dst == 5).all() and tier.fault and tier.descriptors is not None
        store.release(9)
        assert tier.free == [(6, 2)]
    finally:
        store.close()
    assert bridge.closed and tier.descriptors is None


def test_failed_teardown_quarantines_once_and_retries(bridge):
    from mori.umbp_sparse.mflash import _quarantined

    tier = MFlashTier("xio", "cpu", block_count=2, provider="test_refill_owner:provide")

    def unavailable():
        raise OSError("still active")

    tier.link.close = unavailable
    for _ in range(2):
        with pytest.raises(OSError, match="still active"):
            tier.close()
    assert _quarantined.count(tier) == 1
    tier.link.close = bridge.close
    tier.close()
    assert bridge.closed and tier not in _quarantined


def test_stalled_completion_retains_live_dma_until_stream_settles(bridge):
    from mori.umbp_sparse.mflash import _quarantined

    tier = MFlashTier(
        "mflashkv",
        "cpu",
        block_count=2,
        provider="test_refill_owner:provide",
        timeout=0.001,
    )
    store = SparseRefill(tier, PAGE)
    host = torch.ones((1, PAGE), dtype=torch.uint8)
    dst = torch.zeros_like(host)
    store.publish(0, [0], {1: host})
    host.fill_(7)
    store.submit(1, ((0,), (0,)), host, dst)
    tier.stream.query = lambda: False
    store.finish(1)
    assert (dst == 7).all() and tier.descriptors is not None
    with pytest.raises(TimeoutError):
        store.close()
    assert tier in _quarantined and not bridge.closed
    tier.stream.query = lambda: True
    store.close()
    assert tier not in _quarantined and bridge.closed
