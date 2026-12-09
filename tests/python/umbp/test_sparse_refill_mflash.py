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
        assert ctypes.c_int32.from_address(count).value == capacity
        for i, page in enumerate(
            struct.unpack(f"={capacity}Q", ctypes.string_at(items, capacity * 8))
        ):
            if self.active[1]:
                self.pages[page] = self.scratch[i].clone()
            else:
                self.scratch[i].copy_(self.pages[page])
            ctypes.c_int32.from_address(status + i * self.status_bytes).value = (
                3 if self.fail else 1
            )
        self.active = None
        self.trace.append(("finish", direct))
        return 0


@pytest.fixture
def bridge(monkeypatch):
    bridge = Bridge()
    stream = SimpleNamespace(
        cuda_stream=4, synchronize=lambda: None, wait_stream=lambda _: None
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setitem(sys.modules, "mori_mflashkv_hip", bridge)
    monkeypatch.setitem(sys.modules, "test_refill_owner", bridge)
    return bridge


@pytest.mark.parametrize("name", ["xio", "mflashkv"])
def test_single_link_serialization_and_failure(bridge, name):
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
        bridge.fail = True
        store.submit(1, plan, host, dst)
        store.finish(1)
        assert (dst == 5).all() and tier.fault and tier.descriptors is not None
        store.release(9)
        assert tier.free == [(6, 2)]
    finally:
        store.close()
    assert bridge.closed and tier.descriptors is None
