# SPDX-License-Identifier: MIT
"""Optional ROCm graph checks for the mapped DRAM transport."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize(("tile", "fused"), [(4, True), (4, False), (16, False)])
def test_view_replay(tile, fused):
    from mori.umbp_sparse.page_refill import MappedPages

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
    t = MappedPages(src, tile_kib=tile, max_ctas=2, max_requests=2)
    t.fused_check = fused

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
    count.fill_(3)
    graph.replay()
    assert error.item() != 0 and not out.any().item()
    count.fill_(1)
    pairs[0, 0].fill_(8)
    error.zero_()
    graph.replay()
    assert error.item() != 0 and not out.any().item()
    t.close()
