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
from contextlib import nullcontext

import pytest
import torch
from mori.umbp_sparse import SparseKV, SparseRefill
from mori.umbp_sparse.backends import DramTier
from mori.umbp_sparse.refill import PAGE

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("file", [False, True])
@pytest.mark.parametrize("width", [576, PAGE, PAGE + 1])
def test_index_share_revisit_and_local_window(tmp_path, device, file, width):
    """Same positions, distinct layers, repeated visits and a second KV source."""
    config = {"backend": "file", "directory": tmp_path} if file else None
    store = SparseKV(device, config=config)
    data = torch.arange(24 * width, dtype=torch.int32).reshape(24, width).byte()
    data[:, 0] = torch.arange(24)
    a, b, window = [store.publish(data + i) for i in (0, 31, 61)]
    ids = torch.tensor([[7, 16, 7, -1, 24], [4, 9, 10, -1, -1]], device=device)
    local = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32, device=device)
    deps = {(35, 1): ("a",), (36, 1): ("b",), (35, 2): ("a", "local")}
    with store.step(deps) as step:
        side = nullcontext()
        if device == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            side = torch.cuda.stream(stream)
        with side:
            step.submit(ids, {"a": a, "b": b})
        with pytest.raises(RuntimeError, match="unsubmitted"):
            step.acquire((35, 2))
        with pytest.raises(ValueError):
            step.submit(ids, {"a": b})
        with pytest.raises(RuntimeError, match="unfinished"):
            store.release(b)
        (first,) = step.acquire((35, 1))
        store.release(a)
        (next_layer,) = step.acquire((36, 1))
        store.release(b)
        step.submit(local, {"local": window})
        with torch.cuda.stream(stream) if device == "cuda" else nullcontext():
            revisit, recent = step.acquire((35, 2))
            assert revisit is first
            # Deliberately release the source before consuming the private result.
            store.release(window)
            assert torch.equal(recent.cpu(), (data + 61)[local.cpu().long()])
            assert torch.equal(revisit[0, 0].cpu(), data[7])
        for x, offset in [(revisit, 0), (next_layer, 31)]:
            want = (data + offset)[ids.cpu().clamp(0, 23)]
            want[(ids.cpu() < 0) | (ids.cpu() >= 24)] = 0
            assert torch.equal(x.cpu(), want)
        with pytest.raises(KeyError):
            step.acquire((35, 1))
    store.close()


@pytest.mark.parametrize("device", DEVICES)
def test_out_of_order_selections_and_abort(device):
    store = SparseKV(device)
    data = torch.arange(20).byte().view(-1, 1).expand(-1, PAGE)
    a = store.publish(data)
    ids = torch.tensor([5, 12, 2], device=device)
    with store.step({3: (3,), 4: (4,)}) as step:
        step.submit(ids, {4: a})
        step.submit(ids.flip(0), {3: a})
        (x,) = step.acquire(3)
        assert torch.equal(x.cpu(), data[[2, 12, 5]])
        # Consumer 4 never runs. Exiting the step drains its read.
    with pytest.raises(KeyError):
        step.acquire(4)
    with pytest.raises(KeyError), store.step({1: ("a", "missing")}) as step:
        step.submit(ids, {"a": a, "missing": object()})
    store.release(a)
    store.close()


def test_packed_mla_rows_deduplicate_pages(monkeypatch):
    store = SparseKV("cpu")
    src = torch.randint(0, 256, (12, 576), dtype=torch.uint8)
    handle = store.publish(src)
    segment = store._allocations[handle].segment
    assert segment.data.numel() == 2 * PAGE
    captured = []
    submit = segment.submit

    def track(pages):
        captured.append(pages)
        return submit(pages)

    monkeypatch.setattr(segment, "submit", track)
    rows = [7, 2, 7, 8]
    dst = torch.empty(4, 576, dtype=torch.uint8)
    store.finish(store.submit(handle, rows, dst, range(4)))
    assert captured == [(0, 1)]
    assert torch.equal(dst, src[rows])
    store.close()


def test_legacy_refill_snapshots_plan_and_scopes_cancellation():
    refill = SparseRefill(DramTier(False), 1)
    host = torch.arange(8).byte().view(-1, 1)
    dst = torch.full_like(host, 77)
    refill.publish("a", [1], {0: host})
    refill.publish("b", [1], {1: host})
    src, slots = [1], [4]
    refill.submit(0, (src, slots), host, dst)
    refill.submit(1, (src, slots), host, dst)
    src[0] = 7
    slots[0] = 5
    refill.release("a")
    with pytest.raises(IndexError):
        refill.submit(0, ([8], [0]), host, dst)
    refill.finish(0)
    assert dst.eq(77).all()
    host.zero_()
    refill.finish(1)
    assert dst[:, 0].tolist() == [77, 77, 77, 77, 1, 77, 77, 77]
    refill.close()
