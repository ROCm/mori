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
"""Optional ROCm graph checks for the mapped DRAM transport."""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize(("tile", "fused"), [(4, True), (4, False), (16, False)])
def test_view_replay(tile, fused):
    from mori.umbp_sparse.page_refill import MappedPages, open_refill

    # Model the engine's block-major interleaved layer views.
    src = torch.randint(256, (8, 3, 64, 256), device="cuda", dtype=torch.uint8)
    src = src[:, 1]
    out = torch.zeros(5, 64, 256, dtype=torch.uint8, device="cuda")
    pairs = torch.tensor([[2, 1], [7, 4]], dtype=torch.int32, device="cuda")
    count = torch.tensor([2], device="cuda", dtype=torch.int32)
    error = torch.zeros_like(count)
    limited = MappedPages(src, max_requests=1)
    with pytest.raises(ValueError):
        limited.issue(out, pairs, count, error, None)
    limited.close()
    t = open_refill(
        src,
        backend="dram",
        rank=0,
        layer=1,
        max_requests=2,
        options={"tile_kib": tile, "max_ctas": 2, "fused_check": fused},
    )

    def enqueue():
        ticket = t.issue(out, pairs, count, error, None)
        t.finish(ticket)
        return ticket

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        old = enqueue()
        with pytest.raises(RuntimeError):
            t.finish(old)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        enqueue()
    out.zero_()
    graph.replay()
    assert error.item() == 0
    assert torch.equal(out[1], src[2]) and torch.equal(out[4], src[7])
    count.zero_()
    out.zero_()
    graph.replay()
    assert not out.any().item()
    for n, page, slot in (
        (3, 2, 1),
        (-1, 2, 1),
        (1, 8, 1),
        (1, 0, 1),
        (1, 2, 0),
        (1, 2, 5),
    ):
        count.fill_(n)
        pairs[0, 0].fill_(page)
        pairs[0, 1].fill_(slot)
        error.zero_()
        graph.replay()
        assert error.item() != 0 and not out.any().item()

    # A fused copy may write some valid tiles before a later fault. The
    # caller must discard the entire step and never consume such a result.
    count.fill_(2)
    error.zero_()
    graph.replay()
    assert error.item() != 0
    if not fused:
        assert not out.any().item()
    del graph
    t.close()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_source_device_and_ticket_lifetime():
    from mori.umbp_sparse.page_refill import MappedPages

    src = torch.ones(3, 64, 256, device="cuda:1", dtype=torch.uint8)
    out = torch.zeros_like(src)
    pairs = torch.tensor([[1, 2]], dtype=torch.int32, device=src.device)
    count = torch.ones(1, device=src.device, dtype=torch.int32)
    error = torch.zeros_like(count)
    pages = MappedPages(src)
    with torch.cuda.device(0):
        ticket = pages.issue(out, pairs, count, error, None)
        with pytest.raises(RuntimeError, match="finish"):
            pages.close()
        pages.finish(ticket)
        assert torch.cuda.current_device() == 0
    assert error.item() == 0
    assert torch.equal(out[2], src[1])
    pages.close()
    with pytest.raises(ValueError):
        pages.issue(out, pairs, count, error, None)


@pytest.mark.skipif(
    not os.environ.get("MORI_UMBP_URING_LIBRARY"),
    reason="requires the io_uring host node and a private direct-I/O directory",
)
def test_uring_graph_mask_generation_and_mutable_tail():
    """Check sealed 16 KiB publications and selected 4 KiB reads on replay."""
    from mori.umbp_sparse.page_refill import open_refill

    device = "cuda"
    source = torch.full((8, 2, 64, 256), 7, device=device, dtype=torch.uint8)[:, 1]
    out = torch.zeros(3, 64, 256, device=device, dtype=torch.uint8)
    op = open_refill(source, backend="ssd", rank=0, layer=3, max_requests=1)
    op.bind_span(2, 10)
    versions = torch.ones(10, device=device, dtype=torch.int32)
    flags = torch.zeros_like(versions)
    # Logical page 3 maps to local page 1.
    pairs = torch.tensor([[3, 1]], device=device, dtype=torch.int32)
    size = torch.ones(1, device=device, dtype=torch.int32)
    masks = torch.full_like(size, 5)
    fault = torch.zeros_like(size)

    def enqueue():
        op.observe_tail(flags)
        op.bind_mask4(masks)
        ticket = op.issue(out, pairs, size, fault, versions)
        op.finish(ticket)

    graph = None
    try:
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            enqueue()
        torch.cuda.synchronize()
        assert fault.item() == 0 and op.sealed[1].item() == 1
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warm):
            enqueue()
        # Deliberately poison the landing view to prove the sealed read uses SSD.
        source.fill_(9)
        out.zero_()
        graph.replay()
        assert fault.item() == 0
        assert out[1, ::16, 0].tolist() == [7, 0, 7, 0]
        versions[3].add_(1)
        masks.fill_(10)
        graph.replay()
        assert fault.item() == 0
        assert out[1, ::16, 0].tolist() == [7, 9, 7, 9]
        flags[3].fill_(1)
        size.zero_()
        graph.replay()
        assert fault.item() == 0 and op.sealed[1].item() == 0
        source.fill_(11)
        flags.zero_()
        size.fill_(1)
        graph.replay()
        assert fault.item() == 0
        assert out[1, ::16, 0].tolist() == [7, 11, 7, 11]
    finally:
        torch.cuda.synchronize()
        del graph
        op.close()
