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
"""ReduceScatterSdma on gfx125x without SDMA (the TDM All2all kernel).

Every rank holds npes chunks; rank r must end with the sum over the ranks of
their chunk r. Checked for 32-bit integers, float32, uint32, an element type
that takes the separate sum (int16), and an output that overlaps the input.

  python tests/python/ccl/test_reducescatter_tdm.py --bench

also times every power of two from 16 B to 1 GiB of input a rank: one graph of
--iters calls a size, the slowest rank, the median over the timed replays.
"""
import os
import statistics

import pytest
import torch
import torch.distributed as dist

import mori.shmem as shmem
from tests.python.utils import get_free_port

# Elements of the chunk a rank keeps.
_CHECK_COUNTS = (
    1,
    5,
    64,
    1000,
    4096,
    (1 << 15) - 4,
    1 << 15,  # 512 KiB of int32 input on 4 ranks: the largest call as LL128 lines
    (1 << 15) + 4,
    (1 << 18) + 7,
    1 << 20,
    3 * (1 << 20) + 12,
    1 << 22,  # 64 MiB of input on 4 ranks
    1 << 24,  # 256 MiB of input on 4 ranks: the smallest ring reduce
    (1 << 24) + 1001,
)
_CHECK_CALLS = 3
_BENCH_BYTES_PER_GPU = tuple(1 << k for k in range(4, 31))
# Sizes above this are checked once instead of _CHECK_CALLS times.
_CHECK_ONCE_BYTES = 32 << 20


def _data(pe, npes, call, count, dtype, device):
    i = torch.arange(count, device=device, dtype=torch.int64)
    j = torch.arange(npes, device=device, dtype=torch.int64)
    v = (pe + 1) * (call * 13 + 1) + (j[:, None] * 7 + i[None, :]) % 251
    return v.reshape(-1).to(dtype)


def _want(pe, npes, call, count, dtype, device):
    i = torch.arange(count, device=device, dtype=torch.int64)
    total = npes * (npes + 1) // 2 * (call * 13 + 1) + npes * ((pe * 7 + i) % 251)
    return total.to(dtype)


def _fmt_bytes(n):
    if n >= (1 << 20):
        return f"{n >> 20} MiB"
    return f"{n >> 10} KiB" if n >= (1 << 10) else f"{n} B"


def _worker(rank, world_size, port, bench, rounds, iters, warmup):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    # gloo only: the test needs a CPU barrier and the shmem bootstrap, not a GPU collective.
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    shmem.shmem_torch_process_group_init("default")

    from mori.ccl import ReduceScatterSdma

    my_pe, npes = shmem.shmem_mype(), shmem.shmem_npes()
    assert (my_pe, npes) == (rank, world_size)
    dev = torch.device("cuda", rank)

    bench_counts = (
        [max(b // 4 // npes, 1) for b in _BENCH_BYTES_PER_GPU] if bench else []
    )
    max_count = max(list(_CHECK_COUNTS) + bench_counts)
    nbytes = max_count * 4 * npes
    dtypes = {
        "int32": torch.int32,
        "float32": torch.float32,
        "uint32": torch.int32,
        "int16": torch.int16,
        "overlapping": torch.int32,
    }
    handles = {
        "int32": ReduceScatterSdma(
            my_pe, npes, input_buffer_size=nbytes, dtype=torch.int32
        ),
        "float32": ReduceScatterSdma(
            my_pe, npes, input_buffer_size=nbytes, dtype=torch.float32
        ),
        "uint32": ReduceScatterSdma(
            my_pe, npes, input_buffer_size=nbytes, dtype=torch.uint32
        ),
        "int16": ReduceScatterSdma(
            my_pe, npes, input_buffer_size=64 << 20, dtype=torch.int16
        ),
    }
    stream = torch.cuda.Stream(device=dev)
    calls = {m: 0 for m in dtypes}
    failed = 0

    def check(mode, count):
        nonlocal failed
        h = handles["int32" if mode == "overlapping" else mode]
        calls[mode] += 1
        call = calls[mode]
        dtype = dtypes[mode]
        # int16 sums stay below 2^15.
        scale = call % 7 if mode == "int16" else call
        inp = _data(my_pe, npes, scale, count, dtype, dev)
        if mode == "uint32":
            inp = inp.view(torch.uint32)
        if mode == "overlapping":
            out = inp[my_pe * count : (my_pe + 1) * count]
        else:
            out = torch.full((count,), 0, dtype=inp.dtype, device=dev)
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            h(inp, out, count, stream)
        torch.cuda.synchronize()
        got = out.view(torch.int32) if out.dtype == torch.uint32 else out
        want = _want(my_pe, npes, scale, count, dtype, dev)
        wrong = got != want
        n = int(wrong.sum().item())
        if n:
            k = int(wrong.nonzero()[0].item())
            print(
                f"[check] PE {my_pe} {mode} count {count} call {call}: {n} of {count} "
                f"wrong, first at {k}: got {got[k].item()} want {want[k].item()}",
                flush=True,
            )
        failed += int(n != 0)

    for mode in dtypes:
        for count in _CHECK_COUNTS:
            if mode == "int16" and count * 2 * npes > (64 << 20):
                continue
            once = count * 4 * npes > _CHECK_ONCE_BYTES
            for _ in range(1 if once else _CHECK_CALLS):
                check(mode, count)

    if bench:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times = {b: [] for b in _BENCH_BYTES_PER_GPU}
        h = handles["int32"]
        for b, count in zip(_BENCH_BYTES_PER_GPU, bench_counts):
            inp = torch.zeros(count * npes, dtype=torch.int32, device=dev)
            out = torch.empty(count, dtype=torch.int32, device=dev)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(iters):
                    h(inp, out, count, stream)
            torch.cuda.synchronize()
            for r in range(warmup + rounds):
                dist.barrier()
                with torch.cuda.stream(stream):
                    start.record(stream)
                    graph.replay()
                    end.record(stream)
                end.synchronize()
                if r < warmup:
                    continue
                t = torch.tensor(
                    [start.elapsed_time(end) * 1000.0 / iters], dtype=torch.float64
                )
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                times[b].append(t.item())
            del graph
        del h
        # The handles must still agree after thousands of back-to-back calls.
        for mode in ("int32", "float32", "uint32"):
            check(mode, _CHECK_COUNTS[-1])
        if rank == 0:
            print(
                f"[bench] npes {npes}, one graph of {iters} calls per size, {warmup} warmup "
                f"replays, {rounds} timed; us per call = slowest rank, median over the "
                "timed replays; the size is the input of a rank",
                flush=True,
            )
            for b in _BENCH_BYTES_PER_GPU:
                us = statistics.median(times[b])
                alg = b / us / 1000.0
                print(
                    f"[rs-tdm] {'into output':<21} {_fmt_bytes(b):>7} per GPU  {us:8.2f} us "
                    f"({'/'.join(f'{x:.2f}' for x in times[b])})  "
                    f"algBw {alg:7.1f} GB/s  "
                    f"busBw {alg * (npes - 1) / npes:7.1f} GB/s",
                    flush=True,
                )

    f = torch.tensor([failed], dtype=torch.int64)
    dist.all_reduce(f, op=dist.ReduceOp.SUM)
    if rank == 0:
        print(
            f"[check] {'PASS' if f.item() == 0 else 'FAIL'}: "
            + ", ".join(f"{calls[m]} calls {m}" for m in calls)
            + f" on {npes} ranks, {f.item()} rank-calls wrong",
            flush=True,
        )

    torch.cuda.synchronize()
    dist.barrier()
    del handles
    dist.barrier()
    shmem.shmem_finalize()
    dist.destroy_process_group()
    if failed:
        raise AssertionError(
            f"PE {rank}: TDM reduce-scatter output mismatch in {failed} call(s)"
        )


def _gfx125x():
    try:
        from mori.jit.config import detect_gpu_arch

        return detect_gpu_arch().startswith("gfx125")
    except Exception:
        return False


def _run(world_size, bench=False, rounds=5, iters=100, warmup=2):
    os.environ["MORI_ENABLE_SDMA"] = "0"
    os.environ["HSA_ENABLE_SDMA"] = "0"
    os.environ.pop("MORI_CCL_ALL2ALL_BACKEND", None)
    # Three handles of the largest size: an input buffer and two halves each, plus words
    # and LL128 areas; the fourth is small.
    largest = max(_BENCH_BYTES_PER_GPU) if bench else max(_CHECK_COUNTS) * 16
    os.environ.setdefault(
        "MORI_SHMEM_HEAP_SIZE", str(max(4 << 30, 10 * largest + (1 << 30)))
    )
    torch.multiprocessing.spawn(
        _worker,
        args=(world_size, get_free_port(), bench, rounds, iters, warmup),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 4 or not _gfx125x(),
    reason="needs 4 gfx125x GPUs",
)
def test_reducescatter_tdm_4():
    _run(4)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 3 or not _gfx125x(),
    reason="needs 3 gfx125x GPUs",
)
def test_reducescatter_tdm_3():
    _run(3)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--world-size", type=int, default=4)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=2)
    a = ap.parse_args()
    _run(a.world_size, a.bench, a.rounds, a.iters, a.warmup)
