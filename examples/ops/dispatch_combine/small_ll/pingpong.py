# One-hop latency floors for the small-token EP design, measured with GPU-initiated ping-pong.
# RDMA: rank g <-> rank g + gpu_per_node (same rail, other node). XGMI: rank 0 <-> rank 1.
# Run with torchrun on 2 nodes x 8 GPUs; ranks outside a pair only join the barriers.
import argparse
import ctypes
import os
import statistics

import mori
import torch
import torch.distributed as dist
from mori.jit.hip_driver import _get_hip_lib
from mori.ops._jit_loader import ensure_compiled, load_hip_module

WALL_CLOCK_MHZ = 100.0  # gfx942 wall_clock64 runs at 100 MHz


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--sizes", default="8,7168,14336")
    p.add_argument("--quiet-every", type=int, default=64)
    p.add_argument("--gpu-per-node", type=int, default=8)
    p.add_argument("--variants", action="store_true", help="compare post variants on rail 0")
    p.add_argument("--check", action="store_true", help="verify every payload word (slower)")
    args = p.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    mori.shmem.shmem_torch_process_group_init("default")

    ensure_compiled("ep_small_ll")
    mod = load_hip_module("ep_small_ll", init_shmem=True)
    rdma = mod.get_function("SmallLLRdmaPingPong")
    xgmi = mod.get_function("SmallLLXgmiPingPong")

    half = 1 << 16
    buf = mori.shmem.shmem_malloc(2 * half)
    flags = mori.shmem.shmem_malloc(256)
    times = torch.zeros(args.iters, dtype=torch.int64, device="cuda")
    hip = _get_hip_lib()
    stream = torch.cuda.current_stream().cuda_stream

    def run(kind, fn, peer, initiator, nbytes, last, extra=()):
        hip.hipMemset(ctypes.c_void_p(flags), ctypes.c_int(0), ctypes.c_size_t(256))
        torch.cuda.synchronize()
        dist.barrier()
        if peer >= 0:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn.launch((1,), (64,), 0, stream, buf, flags, times.data_ptr(), peer, args.iters,
                      nbytes, initiator, half, last, *extra)
            end.record()
        torch.cuda.synchronize()
        dist.barrier()
        if peer >= 0 and initiator:
            t = times.cpu().tolist()
            skip = set()
            if kind == "rdma" and args.quiet_every > 0:
                skip = {i for i in range(len(t)) if i % args.quiet_every in (0, 1)}
            rtt = [
                (t[i] - t[i - 1]) / WALL_CLOCK_MHZ
                for i in range(max(1, args.warmup), len(t))
                if i not in skip
            ]
            rtt.sort()
            q = lambda f: rtt[min(len(rtt) - 1, int(f * len(rtt)))]
            ev_rtt = start.elapsed_time(end) * 1000.0 / args.iters
            return (q(0.5) / 2, q(0.1) / 2, q(0.9) / 2, q(0.99) / 2, ev_rtt / 2)
        return None

    gpn = args.gpu_per_node
    sizes = [int(s) for s in args.sizes.split(",")]
    results = []
    if args.variants:
        rdma_v = mod.get_function("SmallLLRdmaPingPongV")
        prebuild = mod.get_function("SmallLLPrebuildRing")
        round_word = mori.shmem.shmem_malloc(256)
        names = ["MORI post", "lean+fence", "lean+waitcnt", "prebuilt+fence", "prebuilt+waitcnt"]
        peer = (rank + gpn) % world if rank % gpn == 0 else -1
        initiator = int(rank < gpn)
        errors = torch.zeros(2, dtype=torch.int32, device="cuda")
        for nbytes in sizes:
            for v, name in enumerate(names):
                errors.copy_(torch.tensor([0, 2**31 - 1], dtype=torch.int32))
                torch.cuda.synchronize()
                dist.barrier()
                if v >= 3 and peer >= 0:
                    prebuild.launch((1,), (256,), 0, stream, buf, flags, round_word, peer, nbytes,
                                    initiator, half)
                r = run("rdma", rdma_v, peer, initiator, nbytes, args.quiet_every,
                        extra=(v, round_word, errors.data_ptr() if args.check else 0))
                errs = [None] * world
                dist.all_gather_object(errs, errors.cpu().tolist() if peer >= 0 else None)
                if rank == 0:
                    bad = [(i, e) for i, e in enumerate(errs) if e and e[0]]
                    tag = "" if not args.check else (" CHECK_OK" if not bad else f" CHECK_FAIL {bad}")
                    if r:
                        results.append((name, nbytes, r))
                    print(f"done {name} {nbytes}{tag}", flush=True)
        sizes = []
    for nbytes in sizes:
        # RDMA on rail 0 only, then on all rails at once.
        for label, active in (("rail0", rank % gpn == 0), ("all-rails", True)):
            peer = (rank + gpn) % world if active else -1
            r = run("rdma", rdma, peer, int(rank < gpn), nbytes, args.quiet_every)
            if r and rank == 0:
                results.append((f"RDMA {label}", nbytes, r))
        for mode, name in ((0, "push"), (1, "pull")):
            peer = {0: 1, 1: 0}.get(rank, -1)
            r = run("xgmi", xgmi, peer, int(rank == 0), nbytes, mode)
            if r and rank == 0:
                results.append((f"XGMI {name}", nbytes, r))

    if rank == 0:
        print(f"{'path':<16}{'bytes':>7}{'p50':>8}{'p10':>8}{'p90':>8}{'p99':>8}{'evt':>8}"
              "   one-way us = RTT/2 (evt: kernel time / iters / 2)")
        for name, nbytes, (p50, p10, p90, p99, ev) in results:
            print(f"{name:<16}{nbytes:>7}{p50:>8.2f}{p10:>8.2f}{p90:>8.2f}{p99:>8.2f}{ev:>8.2f}")
    dist.barrier()


if __name__ == "__main__":
    main()
