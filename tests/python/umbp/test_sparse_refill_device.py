# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Opt-in real-device test. Raw tiers require a dedicated QID and writable extent."""

import json
import os

import pytest
import torch
from mori.umbp_sparse import SparseRefill
from mori.umbp_sparse.backends import make_tier


@pytest.mark.skipif(
    "MORI_TEST_SPARSE_TIER" not in os.environ, reason="no provisioned tier"
)
def test_registered_backend_on_consumer_stream():
    config = json.loads(os.environ["MORI_TEST_SPARSE_TIER"])
    device = torch.device("cuda", torch.cuda.current_device())
    width = 576
    host = (
        torch.arange(width * 32, dtype=torch.int32)
        .reshape(32, width)
        .remainder(199)
        .byte()
    )
    expected = host.clone()
    dst = torch.full_like(host, 79, device=device)
    io = torch.cuda.Stream(device=device)
    consumer = torch.cuda.Stream(device=device)
    store = SparseRefill(make_tier(config, device), width)
    try:
        store.publish(0, range(32), {1: host})
        assert 0 in store.owners, "device test requires a successfully sealed copy"
        host.zero_()
        io.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(io):
            store.submit(1, ((7, 8, 30), (3, 4, 5)), host, dst)
        consumer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(consumer):
            store.finish(1)
            observed = dst[3:6].clone()
        with torch.cuda.stream(io):
            # Exercise allocator reuse on the producer before synchronizing the consumer.
            torch.empty((4, 4096), dtype=torch.uint8, device=device).fill_(255)
        consumer.synchronize()
        assert torch.equal(observed.cpu(), expected[[7, 8, 30]])
        assert (dst[2].cpu() == 79).all() and (dst[6].cpu() == 79).all()
    finally:
        store.close()
