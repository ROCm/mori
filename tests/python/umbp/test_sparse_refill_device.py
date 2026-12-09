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


@pytest.mark.skipif(
    "MORI_TEST_SPARSE_TIER" not in os.environ, reason="no provisioned tier"
)
def test_native_storage_multiwave_and_short_read():
    config = json.loads(os.environ["MORI_TEST_SPARSE_TIER"])
    if config["backend"] not in ("cco-proxy", "io_uring", "posix"):
        pytest.skip("requires the native file reader")
    device = torch.device("cuda", torch.cuda.current_device())
    tier = make_tier(config, device)
    pages = torch.arange(143).byte().view(-1, 1).expand(-1, 4096).contiguous()
    segment = tier.seal(pages.reshape(-1))
    try:
        # Two full queue laps, a partial wave and a second ticket on the same queue.
        order = tuple(reversed(range(len(pages)))) + (3, 7)
        for _ in range(2):
            assert torch.equal(segment.submit(order)(), pages[list(order)])
        segment.file.truncate(4096)
        with pytest.raises(RuntimeError):
            segment.submit((0, 142))()
        with pytest.raises((IndexError, ValueError)):
            segment.submit((143,))()
    finally:
        segment.close()
        tier.close()
