# Per-round latency of an EP backend, timed two ways:
#   chained: N dispatch+combine pairs captured in one CUDA graph (no host launch between rounds),
#            as small_ll_flat_bench.py does;
#   KIWI-style: dispatch and combine captured as separate graphs, replayed back to back every
#            iteration, per-rank medians (bench_kiwi_dispatch_combine.py).
# Backends:
#   v1ll      MORI InterNodeV1LL            kiwi   EpDispatchCombineKiwiOp (mori PR 860)
#   intranode MORI IntraNode                intranode_ll  MORI IntraNodeLL
#   asyncll   MORI AsyncLL (dispatch + dispatch_recv, combine + combine_recv)
# torchrun, one process per GPU. Combine gets weights=None and an identity expert.
import argparse
import os

import mori
import torch
import torch.distributed as dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True,
                   choices=("v1ll", "kiwi", "intranode", "intranode_ll", "asyncll"))
    p.add_argument("--num-tokens", default="1,2,4,16")
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--experts-per-rank", type=int, default=32)
    p.add_argument("--gpu-per-node", type=int, default=8)
    p.add_argument("--graph-rounds", type=int, default=50)
    p.add_argument("--graph-reps", type=int, default=10)
    p.add_argument("--kiwi-iters", type=int, default=50)
    p.add_argument("--no-chain", action="store_true")
    args = p.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    T, H, K, LE = args.max_tokens, args.hidden, args.topk, args.experts_per_rank
    two_phase = args.backend == "asyncll"

    if args.backend == "kiwi":
        from mori.ops import dispatch_combine_kiwi as kiwi
        op = kiwi.EpDispatchCombineKiwiOp(kiwi.EpDispatchCombineKiwiConfig(
            data_type=torch.bfloat16, rank=rank, world_size=world, hidden_dim=H, scale_dim=0,
            scale_type_size=0, max_token_type_size=2, max_num_inp_token_per_rank=T,
            num_experts_per_rank=LE, num_experts_per_token=K))
        comb_buf = op.get_registered_combine_input_buffer(op._combine_dtype)
    else:
        torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
        mori.shmem.shmem_torch_process_group_init("default")
        kt = mori.ops.EpDispatchCombineKernelType
        # Geometry as aiter's all2all picks it (LL kernels: 8 warps x 96 blocks).
        kernel_type, wpb, blocks, rdma_blocks, qps = {
            "v1ll": (kt.InterNodeV1LL, 8, 96, 64, 1),
            "intranode": (kt.IntraNode, 16, 80, 0, 1),
            "intranode_ll": (kt.IntraNodeLL, 8, 96, 0, 1),
            "asyncll": (kt.AsyncLL, 8, 96, 0, 2),
        }[args.backend]
        op = mori.ops.EpDispatchCombineOp(mori.ops.EpDispatchCombineConfig(
            data_type=torch.bfloat16, rank=rank, world_size=world, hidden_dim=H, scale_dim=0,
            scale_type_size=0, max_token_type_size=2, max_num_inp_token_per_rank=T,
            num_experts_per_rank=LE, num_experts_per_token=K, warp_num_per_block=wpb,
            block_num=blocks, kernel_type=kernel_type, gpu_per_node=args.gpu_per_node,
            rdma_block_num=rdma_blocks, num_qp_per_pe=qps))
        comb_buf = torch.zeros((op.max_num_tokens_to_recv(), H), dtype=torch.bfloat16,
                               device="cuda")

    def dispatch(x, w, ids):
        res = op.dispatch(x, w, None, ids)
        if two_phase:
            op.dispatch_recv()
        return res

    def combine(ids):
        op.combine(comb_buf, None, ids)
        if two_phase:
            op.combine_recv()

    for n in [int(c) for c in args.num_tokens.split(",")]:
        g = torch.Generator().manual_seed(4321 + rank)
        x = torch.randn((n, H), generator=g).to(torch.bfloat16).cuda()
        ids = torch.stack([torch.randperm(LE * world, generator=g)[:K] for _ in range(n)]).int().cuda()
        w = torch.rand((n, K), generator=g).cuda()

        out, _, _, _, total = dispatch(x, w, ids)
        torch.cuda.synchronize()
        r = int(total[0])
        comb_buf[:r].copy_(out[:r].to(comb_buf.dtype))
        combine(ids)
        torch.cuda.synchronize()
        dist.barrier()

        chained = float("nan")
        if not args.no_chain:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(args.graph_rounds):
                    dispatch(x, w, ids)
                    combine(ids)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(args.graph_reps):
                dist.barrier()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                torch.cuda.synchronize()
                ts.append(start.elapsed_time(end) * 1000.0 / args.graph_rounds)
            ts.sort()
            chained = ts[len(ts) // 2]
            del graph
            dist.barrier()

        dg, cg = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(dg):
            dispatch(x, w, ids)
        with torch.cuda.graph(cg):
            combine(ids)
        torch.cuda.synchronize()
        for _ in range(10):
            dg.replay()
            cg.replay()
        torch.cuda.synchronize()
        iters = args.kiwi_iters
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        mids = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        dist.barrier()
        for i in range(iters):
            starts[i].record()
            dg.replay()
            mids[i].record()
            cg.replay()
            ends[i].record()
        torch.cuda.synchronize()
        dk = sorted(s.elapsed_time(m) * 1000.0 for s, m in zip(starts, mids))[iters // 2]
        ck = sorted(m.elapsed_time(e) * 1000.0 for m, e in zip(mids, ends))[iters // 2]
        del dg, cg

        got = [None] * world
        dist.all_gather_object(got, (chained, dk, ck))
        if rank == 0:
            ch = sum(gg[0] for gg in got) / world
            d = sum(gg[1] for gg in got) / world
            c = sum(gg[2] for gg in got) / world
            print(f"chain {args.backend} tokens={n:<3} chained {ch:7.2f} us | KIWI-style dispatch "
                  f"{d:7.2f} combine {c:7.2f} total {d + c:7.2f} us", flush=True)
        dist.barrier()
    dist.barrier()


if __name__ == "__main__":
    main()
