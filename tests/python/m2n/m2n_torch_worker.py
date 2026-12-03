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
"""M2N torch front end on one node: run under torchrun with 8 processes.

    python -m torch.distributed.run --standalone --nproc_per_node=8 m2n_torch_worker.py

Every case builds the same global tensor on every rank from one seed, hands each rank
its source tile, reshards, and compares every destination tile with the slice of the
global tensor its layout names. Exits non-zero if any rank fails a case.
"""

import contextlib
import os
import sys
import time

import torch
import torch.distributed as dist

import mori.m2n as m2n
from mori.cco import Communicator, UniqueId
from mori.m2n import Mesh, Replicate, Shard

FAILED = []


def init():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group(backend="cpu:gloo")
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    comm = Communicator.init(world, rank, UniqueId.from_bytes(payload[0]))
    return rank, world, comm


def tile(g, mesh, placements, rank):
    """Rank `rank`'s tile of the global tensor g: mesh coordinates are row-major, and
    several axes sharding one dimension multiply in axis order, the first outermost."""
    coords, r = [], rank - mesh.start_rank
    for d in reversed(mesh.dims):
        coords.append(r % d)
        r //= d
    coords.reverse()
    index, count = [0] * g.dim(), [1] * g.dim()
    for a, p in enumerate(placements):
        if isinstance(p, Shard):
            index[p.dim] = index[p.dim] * mesh.dims[a] + coords[a]
            count[p.dim] *= mesh.dims[a]
    t = g
    for d in range(g.dim()):
        n = g.shape[d] // count[d]
        t = t.narrow(d, index[d] * n, n)
    return t.contiguous()


def make_global(shape, dtype, gen):
    if dtype in (torch.int8, torch.uint8):
        return torch.randint(
            -128 if dtype == torch.int8 else 0,
            128 if dtype == torch.int8 else 256,
            shape,
            generator=gen,
            dtype=dtype,
        )
    if dtype.is_floating_point and torch.finfo(dtype).bits == 8:  # fp8: random bytes
        return torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8).view(
            dtype
        )
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)


def same(a, b):
    # Bytes, not values: fp8 has no equality, and NaN payloads must survive as they are.
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def run_case(
    m,
    rank,
    name,
    entries,
    *,
    grouped=False,
    stream=None,
    repeats=1,
    timed=False,
    seed=0,
):
    """entries: (global_shape, dtype, src_mesh, src_placements, dst_mesh, dst_placements)."""
    ok = True
    for rep in range(repeats):
        gen = torch.Generator().manual_seed(1000 * seed + rep)
        calls, checks = [], []
        for shape, dtype, sm, sp, dm, dpl in entries:
            g = make_global(shape, dtype, gen)
            src = tile(g, sm, sp, rank).cuda() if rank in sm else None
            want = tile(g, dm, dpl, rank) if rank in dm else None
            dst = (
                torch.empty(want.shape, dtype=dtype, device="cuda")
                if want is not None
                else None
            )
            if dst is not None:
                dst.view(torch.uint8).fill_(0xCD)
            calls.append(
                dict(
                    src=src,
                    dst=dst,
                    src_mesh=sm,
                    src_placements=sp,
                    dst_mesh=dm,
                    dst_placements=dpl,
                    src_local_shape=m2n.local_shape(shape, sm, sp),
                    dst_local_shape=m2n.local_shape(shape, dm, dpl),
                    dtype=dtype,
                )
            )
            checks.append((dst, want))
        s = stream or torch.cuda.current_stream()
        torch.cuda.synchronize()
        ctx = m2n.group() if grouped else contextlib.nullcontext()
        with ctx:
            for c in calls:
                m.reshard(c.pop("src"), c.pop("dst"), stream, **c)
        s.synchronize()
        m.check()
        for i, (dst, want) in enumerate(checks):
            if dst is not None and not same(dst.cpu(), want):
                bad = (
                    (dst.cpu().view(torch.uint8) != want.view(torch.uint8)).sum().item()
                )
                print(
                    f"[rank {rank}] {name} (repeat {rep}) entry {i}: {bad} bytes differ",
                    flush=True,
                )
                ok = False
        if timed and ok:
            # The same calls again, 20 times, from a barrier to a barrier, so every rank
            # starts together and the time covers the slowest one (and the barriers'
            # own cost spreads thin).
            srcs = [
                (
                    tile(
                        make_global(e[0], e[1], torch.Generator().manual_seed(7)),
                        e[2],
                        e[3],
                        rank,
                    ).cuda()
                    if rank in e[2]
                    else None
                )
                for e in entries
            ]
            dsts = [d for d, _ in checks]
            iters = 20
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters):
                with m2n.group() if grouped else contextlib.nullcontext():
                    for srct, dstt, c in zip(srcs, dsts, calls):
                        m.reshard(srct, dstt, stream, **c)
            torch.cuda.synchronize()
            dist.barrier()
            dt = (time.perf_counter() - t0) / iters
            moved = sum(d.numel() * d.element_size() for d in dsts if d is not None)
            if moved:
                print(
                    f"[rank {rank}] {name}: {dt * 1e3:.3f} ms per call (barrier to barrier), "
                    f"{moved / dt / 1e9:.1f} GB/s into this rank",
                    flush=True,
                )
            m.check()
    return ok


def expect(rank, name, exc, fn):
    try:
        fn()
    except exc as e:
        if rank == 0:
            print(
                f"[rank 0] {name}: {type(e).__name__} as expected: {str(e)[:100]}",
                flush=True,
            )
        return True
    except Exception as e:  # noqa: BLE001
        print(
            f"[rank {rank}] {name}: expected {exc.__name__}, got {type(e).__name__}: {e}",
            flush=True,
        )
        return False
    print(f"[rank {rank}] {name}: expected {exc.__name__}, nothing raised", flush=True)
    return False


def main():
    rank, world, comm = init()
    if world != 8:
        print(f"[rank {rank}] the cases are written for 8 ranks, not {world}: SKIP")
        return 0
    bf, f16, f32 = torch.bfloat16, torch.float16, torch.float32
    lo, hi = Mesh([4], 0), Mesh([4], 4)
    cases = [
        (
            "S0/4 -> S1/4 [256,256] bf16",
            [((256, 256), bf, lo, [Shard(0)], hi, [Shard(1)])],
            {},
        ),
        (
            "reverse: S1/4 on 4-7 -> S0/4 on 0-3",
            [((256, 256), bf, hi, [Shard(1)], lo, [Shard(0)])],
            {},
        ),
        (
            "[DP2,TP2] S0 -> [DP2,TP2] S1",
            [
                (
                    (1024, 1024),
                    bf,
                    Mesh([2, 2], 0),
                    [Replicate(), Shard(0)],
                    Mesh([2, 2], 4),
                    [Replicate(), Shard(1)],
                )
            ],
            {},
        ),
        (
            "replicated x4 -> S0/4 fp32",
            [((256, 64), f32, lo, [Replicate()], hi, [Shard(0)])],
            {},
        ),
        (
            "2 -> 6 fp16",
            [((128, 96), f16, Mesh([2], 0), [Shard(0)], Mesh([6], 2), [Shard(1)])],
            {},
        ),
        (
            "uint8, 3-byte runs",
            [
                (
                    (10, 6),
                    torch.uint8,
                    Mesh([2], 0),
                    [Shard(1)],
                    Mesh([2], 4),
                    [Shard(0)],
                )
            ],
            {},
        ),
        (
            "3-D two outer levels",
            [
                (
                    (8, 6, 16),
                    bf,
                    Mesh([2, 2], 0),
                    [Shard(0), Shard(2)],
                    Mesh([2], 4),
                    [Shard(1)],
                )
            ],
            {},
        ),
        (
            "S0/4 -> S0/2, ranks 6-7 idle",
            [((1024, 512), bf, lo, [Shard(0)], Mesh([2], 4), [Shard(0)])],
            {},
        ),
        (
            "side stream",
            [((256, 256), bf, lo, [Shard(0)], hi, [Shard(1)])],
            {"stream": "side"},
        ),
        (
            "repeated x5",
            [((256, 256), bf, lo, [Shard(0)], hi, [Shard(1)])],
            {"repeats": 5},
        ),
    ]
    mixed = []
    fp8 = getattr(torch, "float8_e4m3fn", None)
    for i, rows in enumerate((4096, 1024, 512, 3072, 256, 2048, 8, 24)):
        for dt in (bf, f16, f32, torch.int8) + ((fp8,) if fp8 is not None else ()):
            mixed.append(
                (
                    (rows, 64),
                    dt,
                    Mesh([2, 2], 0),
                    [Replicate(), Shard(0)],
                    hi,
                    [Shard(1)],
                )
            )
    cases.append(
        (f"group of {len(mixed)} tensors, mixed dtypes", mixed, {"grouped": True})
    )
    cases.append(
        (
            "large [8192,8192] bf16 S0/4 -> S1/4",
            [((8192, 8192), bf, lo, [Shard(0)], hi, [Shard(1)])],
            {"timed": True},
        )
    )
    # Many small tensors in one group: the front end's and the host's cost per tensor.
    cases.append(
        (
            "group of 256 [512,128] bf16 S0/4 -> S1/4",
            [((512, 128), bf, lo, [Shard(0)], hi, [Shard(1)])] * 256,
            {"grouped": True, "timed": True},
        )
    )
    cases.append(
        (
            "large [16384,4096] bf16 S0/4 -> S0/4",
            [((16384, 4096), bf, lo, [Shard(0)], hi, [Shard(0)])],
            {"timed": True},
        )
    )

    passed = failed = 0
    configs = [
        m2n.Config(),
        m2n.Config(chunk_bytes=4096, slots=2, channels=2),
        m2n.Config(chunk_bytes=2 << 20, channels=2, transport="sdma"),
    ]
    # M2N_TORCH_GDA=1: also with every peer through the NIC, on a node whose NICs GDA can drive.
    if os.environ.get("M2N_TORCH_GDA") == "1":
        configs.append(m2n.Config(channels=4, transport="gda"))
    for config in configs:
        with m2n.attach(comm, config) as m:
            if rank == 0:
                print(
                    f"=== chunk {config.chunk_bytes} B, {config.slots} slots, {config.channels} channels, "
                    f"{config.transport}: "
                    f"window {m.window_bytes / 2**20:.1f} MiB ===",
                    flush=True,
                )
            # Layout errors every rank detects alike, before any traffic.
            check = m2n.check_layout(
                m2n.layout((64, 256), 2, lo, [Shard(0)]),
                m2n.layout((256, 64), 2, hi, [Shard(1)]),
                world,
            )
            ok = check["bytes"] == 256 * 256 * 2 and check["fragments"] == 16
            ok &= expect(
                rank,
                "check_layout: global shapes differ",
                ValueError,
                lambda: m2n.check_layout(
                    m2n.layout((64, 256), 2, lo, [Shard(0)]),
                    m2n.layout((128, 64), 2, hi, [Shard(1)]),
                    world,
                ),
            )
            ok &= expect(
                rank,
                "check_layout: meshes overlap",
                NotImplementedError,
                lambda: m2n.check_layout(
                    m2n.layout((64, 256), 2, lo, [Shard(0)]),
                    m2n.layout((256, 64), 2, Mesh([4], 2), [Shard(1)]),
                    world,
                ),
            )
            # Every rank is in lo or hi here, so every rank passes one tile and the planner
            # rejects the pair on all of them alike, before any traffic.
            ok &= expect(
                rank,
                "reshard: global shapes differ",
                ValueError,
                lambda: m.reshard(
                    (
                        torch.empty((64, 256), dtype=bf, device="cuda")
                        if rank in lo
                        else None
                    ),
                    (
                        torch.empty((128, 64), dtype=bf, device="cuda")
                        if rank in hi
                        else None
                    ),
                    src_mesh=lo,
                    src_placements=[Shard(0)],
                    dst_mesh=hi,
                    dst_placements=[Shard(1)],
                    src_local_shape=(64, 256),
                    dst_local_shape=(128, 64),
                ),
            )
            passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)
            for name, entries, opts in cases:
                if config.chunk_bytes < (1 << 20) and opts.get("timed"):
                    continue
                kw = dict(opts)
                if kw.get("stream") == "side":
                    kw["stream"] = torch.cuda.Stream()
                ok = run_case(m, rank, name, entries, seed=passed + failed, **kw)
                passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)
                if rank == 0 or not ok:
                    print(
                        f"[rank {rank}] {name}: {'ok' if ok else 'FAILED'}", flush=True
                    )
    comm.destroy()
    print(
        f"[rank {rank}] {passed} cases passed, {failed} failed -> {'FAILED' if failed else 'PASSED'}",
        flush=True,
    )
    dist.destroy_process_group()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
