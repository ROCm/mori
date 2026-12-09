# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
import ctypes
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from mori.umbp_sparse import SparseRefill, xio
from mori.umbp_sparse.refill import PAGE


@pytest.mark.parametrize("error", ["none", "stale", "transport"])
def test_native_xio_checked_read_and_retirement(monkeypatch, error):
    state = SimpleNamespace(page=None, disk=None, closed=False, released=False)
    lbas = []

    def publish(data):
        state.disk = data.clone().view(-1, PAGE)
        return SimpleNamespace(
            first_lba=24, release=lambda: setattr(state, "released", True)
        )

    def submit(ctx, lba, count, write, slot, ops):
        assert (ctx, count, write, slot, ops) == (7, 8, 0, 0, 1)
        lbas.append(lba)
        state.page = state.disk[(lba - 24) // 8]
        return 0

    def copy(ctx, ptr, size, slot):
        src = torch.zeros(PAGE, dtype=torch.uint8) if error == "stale" else state.page
        ctypes.memmove(ptr, src.data_ptr(), size)
        return 0

    owner = SimpleNamespace(
        queue=7, publish=publish, close=lambda: setattr(state, "closed", True)
    )
    api = SimpleNamespace(
        rxio_lba_size=lambda _: 512,
        rxio_ns_capacity_lbas=lambda _: 100,
        rxio_submit=submit,
        rxio_sync=lambda _: int(error == "transport"),
        rxio_copy_from_gpu=copy,
    )
    monkeypatch.setattr(xio, "_bind", lambda _: api)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setitem(
        sys.modules, "rxio_owner", SimpleNamespace(open=lambda _: owner)
    )
    tier = xio.NativeXioTier("cpu", library="rxio", provider="rxio_owner:open")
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
        assert state.released == (error != "transport")
    finally:
        store.close()
    assert state.closed and state.released
