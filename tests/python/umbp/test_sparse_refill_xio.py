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
import ctypes
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from mori.umbp_sparse import SparseRefill, xio
from mori.umbp_sparse.refill import PAGE


@pytest.mark.parametrize(
    "error", ["none", "stale", "transport", "timeout", "submit", "copy"]
)
def test_native_xio_checked_read_and_retirement(monkeypatch, error):
    state = SimpleNamespace(page=None, disk=None, closed=False, released=False)
    lbas = []

    def publish(data):
        state.disk = data.clone().view(-1, PAGE)
        return SimpleNamespace(
            first_lba=24,
            byte_length=data.numel(),
            release=lambda: setattr(state, "released", True),
        )

    def submit(ctx, lba, count, write, slot, ops):
        assert (ctx, count, write, slot, ops) == (7, 8, 0, 0, 1)
        lbas.append(lba)
        state.page = state.disk[(lba - 24) // 8]
        return -1 if error == "submit" else 0

    def copy(ctx, ptr, size, slot):
        src = torch.zeros(PAGE, dtype=torch.uint8) if error == "stale" else state.page
        ctypes.memmove(ptr, src.data_ptr(), size)
        return -1 if error == "copy" else 0

    owner = SimpleNamespace(
        queue=7,
        publish=publish,
        close=lambda: setattr(state, "closed", True),
        try_quiesce=lambda: error != "timeout",
    )
    api = SimpleNamespace(
        rxio_lba_size=lambda _: 512,
        rxio_ns_capacity_lbas=lambda _: 100,
        rxio_submit=submit,
        rxio_poll=lambda _: (
            {"transport": -1, "timeout": 0}.get(error, 1) if lbas else 1
        ),
        rxio_copy_from_gpu=copy,
    )
    monkeypatch.setattr(xio, "_bind", lambda _: api)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setitem(
        sys.modules, "rxio_owner", SimpleNamespace(open=lambda _: owner)
    )
    tier = xio.NativeXioTier(
        "cpu", library="rxio", provider="rxio_owner:open", timeout=0.01
    )
    store = SparseRefill(tier, PAGE)
    host = torch.arange(1, 4).byte().view(-1, 1).expand(3, PAGE).contiguous()
    dst = torch.zeros_like(host)
    try:
        store.publish(0, range(3), {2: host})
        host.fill_(12)
        store.submit(2, ((2, 0), (1, 2)), host, dst)
        store.finish(2)
        assert dst[0, 0] == 0
        assert dst[1:, 0].tolist() == ([3, 1] if error == "none" else [12, 12])
        if error == "none":
            assert lbas == [40, 24]
        store.release(0)
        assert state.released == (error in ("none", "stale"))
    finally:
        store.close()
    if error == "timeout":
        assert not state.closed and not state.released and tier in xio._quarantined
        owner.try_quiesce = lambda: True
        tier.close()
    assert state.closed and state.released and tier not in xio._quarantined


def test_quiescent_xio_retries_failed_extent_release():
    tier = xio.NativeXioTier.__new__(xio.NativeXioTier)
    calls = []

    def release():
        calls.append("release")
        if calls.count("release") == 1:
            raise OSError("transient release error")

    tier.fault = True
    tier.owner = SimpleNamespace(
        try_quiesce=lambda: True, close=lambda: calls.append("close")
    )
    tier.deferred = [SimpleNamespace(release=release)]
    with pytest.raises(OSError, match="transient release"):
        tier._close_queue()
    assert tier in xio._quarantined and len(tier.deferred) == 1
    tier._close_queue()
    assert tier not in xio._quarantined and not tier.deferred
    assert calls == ["close", "release", "release"]


def test_healthy_xio_release_error_keeps_lease_and_retires_sibling():
    tier = xio.NativeXioTier.__new__(xio.NativeXioTier)
    calls = []

    def release():
        calls.append("first")
        if len(calls) == 1:
            raise OSError("retry later")

    tier.fault = False
    tier.owner = SimpleNamespace(close=lambda: calls.append("close"))
    tier.deferred = []
    first = xio._XioExtent(tier, SimpleNamespace(release=release), ())
    sibling = xio._XioExtent(
        tier, SimpleNamespace(release=lambda: calls.append("sibling")), ()
    )
    store = SparseRefill(tier, PAGE)
    store.owners[0] = ((), [first, sibling])
    store.release(0)
    assert calls == ["first", "sibling"] and tier.deferred == [first.lease]
    tier._close_queue()
    assert calls == ["first", "sibling", "close", "first"] and not tier.deferred
