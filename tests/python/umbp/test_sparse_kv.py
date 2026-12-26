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

import pytest
import torch
from mori.umbp_sparse import SparseKV
from mori.umbp_sparse.refill import PAGE

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.skipif(not torch.version.hip, reason="requires the ROCm Python stack")
def test_mapped_pointer_uses_loaded_hip_runtime(monkeypatch):
    from mori.jit import hip_driver
    from mori.umbp_sparse import mapped

    # Wheel installations can map a versioned runtime without a linker alias.
    path = "/wheel/lib/libamdhip64.so.7"
    source = torch.empty(1, dtype=torch.uint8, device="cpu")

    class Runtime:
        def hipHostGetDevicePointer(self, dst, src, flags):
            assert src.value == source.data_ptr() and flags == 0
            ctypes.cast(dst, ctypes.POINTER(ctypes.c_void_p))[0] = 0x100001000
            return 0

    def load(name):
        if name != path:
            raise OSError("unversioned HIP runtime unavailable")
        return Runtime()

    monkeypatch.setattr(hip_driver, "_hip", None)
    monkeypatch.setattr(hip_driver, "_already_loaded_libamdhip64", lambda: path)
    monkeypatch.setattr(ctypes, "CDLL", load)
    assert mapped.device_pointer(source) == 0x100001000


def test_no_implicit_device_window_fallback():
    store = SparseKV("cpu")
    with pytest.raises(NotImplementedError):
        store.bind_window(torch.zeros(1, 2, PAGE, dtype=torch.uint8), 1)
    store.close()


@pytest.mark.skipif(
    not torch.version.hip or torch.cuda.device_count() < 2, reason="needs two HIP GPUs"
)
def test_window_uses_destination_gpu_and_restores_current_device(monkeypatch):
    from mori.umbp_sparse import mapped

    launches = []
    kernel = mapped._refill

    class ObservedKernel:
        def __getitem__(self, grid):
            launches.append(torch.cuda.current_device())
            assert launches[-1] == 1
            return kernel[grid]

    monkeypatch.setattr(mapped, "_refill", ObservedKernel())
    with torch.cuda.device(0):
        out = torch.zeros(1, 2, PAGE, device="cuda:1", dtype=torch.uint8)
        store = SparseKV(out.device)
        window = store.bind_window(out, 2)
        store.close()
        try:
            window.reset()
            window.publish(torch.full_like(out, 17, device="cpu"))
            ids = torch.tensor([[1]], device=out.device)
            step = torch.zeros(1, dtype=torch.int32, device=out.device)
            window.refill(ids, step)
            assert torch.cuda.current_device() == 0
            assert launches == [1]
            assert out[0, :, 0].tolist() == [0, 17]
        finally:
            window.close()


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="HIP"
)
def test_window_graph_previous_visit_and_republication():
    # Fixed addresses, row-local dedup, strided ordinals, one disappearing
    # block, and a changed cohort reusing precisely the same graph.
    store = SparseKV("cuda")
    out = torch.full((2, 6, PAGE), 99, device="cuda", dtype=torch.uint8)
    window = store.bind_window(out, 4)
    store.close()
    data = torch.arange(8, dtype=torch.uint8).view(2, 4, 1).expand(-1, -1, PAGE)
    step = torch.zeros((2, 4), dtype=torch.int32, device="cuda")[:, 0]
    ids = torch.tensor([[1, 1, 3, -1, 4], [3, 0, 7, -1, 3]], device="cuda")
    window.reset(building=True)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        window.refill(ids, step)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            window.refill(ids, step)
            step.add_(1)
    window.reset(reuse=True)
    window.publish(data)
    graph.replay()
    assert window.stats.tolist() == [[2, 0], [2, 0]]
    assert out[:, :, 0].tolist() == [[99, 1, 99, 3, 99, 99], [4, 99, 99, 7, 99, 99]]
    ids[0, 2] = 2
    out[0, 3].fill_(99)
    graph.replay()
    assert window.stats.tolist() == [[3, 1], [2, 2]]
    ids[0, 2] = 3
    graph.replay()
    assert window.stats.tolist() == [[4, 2], [2, 4]]
    assert torch.equal(out[0, 3].cpu(), data[0, 3])
    with pytest.raises(RuntimeError):
        window.publish(data)
    for reuse in (False, True):
        window.reset(reuse=reuse)
        step.zero_()
        window.publish(data + 10)
        graph.replay()
        assert torch.equal(out[1, 3].cpu(), data[1, 3] + 10)
        assert window.stats.tolist() == [[2, 0], [2, 0]]
        graph.replay()
        assert window.stats.tolist() == [[2, 2] if reuse else [4, 0]] * 2
    graph.reset()
    window.close()
    with pytest.raises(ValueError):
        window.refill(ids, step)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("width", [256, PAGE, PAGE + 1])
@pytest.mark.parametrize("file", [False, True])
def test_opaque_snapshot_and_slot_order(tmp_path, file, width, device):
    config = {"backend": "file", "directory": tmp_path} if file else None
    store = SparseKV(device, config=config)
    # A layer on a strided cache, then the same logical rows in another layer.
    source = torch.arange(6, device=device).byte().view(6, 1).expand(-1, width)
    first = store.publish(source)
    source[:, 0].add_(10)
    second = store.publish(source)
    dst = torch.full((7, width), 99, dtype=torch.uint8, device=device)
    t1 = store.submit(first, [4, 1, 4], dst, [5, 2, 3])
    t2 = store.submit(second, [0, 2], dst, [0, 1])
    with pytest.raises(RuntimeError, match="unfinished"):
        store.release(first)
    store.finish(t2)
    store.release(second)
    assert dst[2:].eq(99).all()
    store.finish(t1)
    want = torch.tensor([10, 12, 1, 4, 99, 4, 99], dtype=torch.uint8)
    assert torch.equal(dst.cpu(), want[:, None].expand_as(dst))
    with pytest.raises(KeyError):
        store.finish(t1)
    store.release(first)
    with pytest.raises(KeyError):
        store.submit(first, [1], dst, [1])
    store.close()
    store.close()


def test_close_retries_deferred_spdk_cleanup(monkeypatch):
    from mori.umbp_sparse import store
    from mori.umbp_sparse.spdk import SpdkTier

    class Proxy:
        def __init__(self):
            self.keys = set()
            self.online = False

        def transfer(self, keys, data, write):
            assert write
            self.keys.update(keys)
            return [True] * len(keys)

        def remove(self, keys):
            if self.online:
                self.keys.difference_update(keys)
            return [self.online] * len(keys)

    proxy = Proxy()
    tier = SpdkTier(proxy, "cpu")
    monkeypatch.setattr(store, "make_tier", lambda config, device: tier)
    kv = SparseKV("cpu")
    data = torch.zeros(2, PAGE, dtype=torch.uint8)
    kv.publish(data)
    with pytest.raises(OSError, match="retry backend close"):
        kv.close()
    assert len(proxy.keys) == 2
    with pytest.raises(RuntimeError, match="closed"):
        kv.publish(data)
    proxy.online = True
    kv.close()
    kv.close()
    assert not proxy.keys and not tier.cleanup


def test_no_mixed_generation_or_partial_write():
    store = SparseKV("cpu")
    values = torch.arange(24).reshape(4, 6)
    handle = store.publish(values)
    dst = torch.full_like(values, -1)
    with pytest.raises(ValueError):
        store.submit(handle, [0, 1], dst, [0, 0])
    with pytest.raises(ValueError):
        store.submit(handle, [0], dst[:, :4], [3])
    with pytest.raises(IndexError):
        store.submit(handle, [-1], dst, [1])
    with pytest.raises(IndexError):
        store.submit(handle, [1], dst, [4])
    store.finish(store.submit(handle, [], dst, []))
    store.submit(handle, [0], dst, [1])
    store.close()
    assert dst.eq(-1).all()
    with pytest.raises(RuntimeError):
        store.publish(values)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("failure", ["short", "error", "cancel"])
def test_read_failure_prevents_scatter_and_consumes_ticket(
    monkeypatch, failure, device
):
    from mori.umbp_sparse import backends

    def bad_read(self, pages):
        def finish():
            if failure != "short":
                raise OSError("device failed")
            return torch.ones(len(pages) - 1, PAGE, dtype=torch.uint8)

        return finish

    monkeypatch.setattr(backends._DramSegment, "submit", bad_read)
    store = SparseKV(device)
    handle = store.publish(torch.ones(3, PAGE, dtype=torch.uint8))
    dst = torch.zeros(3, PAGE, dtype=torch.uint8, device=device)
    t = store.submit(handle, [1, 0], dst, [0, 2])
    with pytest.raises(OSError):
        if failure == "cancel":
            store.close()
        else:
            store.finish(t)
    with pytest.raises(KeyError):
        store.finish(t)
    assert not dst.any()
    if failure == "cancel":
        with pytest.raises(KeyError):
            store.release(handle)
    else:
        store.release(handle)
    store.close()
