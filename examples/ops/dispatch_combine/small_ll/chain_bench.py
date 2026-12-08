# Per-round latency of an EP backend measured like small_ll_flat_bench.py: N dispatch+combine pairs
# captured in one CUDA graph and replayed, so no host launch gap sits between rounds.
#   --backend v1ll : MORI EpDispatchCombineOp(InterNodeV1LL)
#   --backend kiwi : EpDispatchCombineKiwiOp (mori PR 860, BUILD_OPS_KIWI build)
# torchrun, 2 nodes x 8 GPUs. Combine gets weights=None and an identity expert, as both benches do.
import argparse
import os

import mori
import torch
import torch.distributed as dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("v1ll", "kiwi"), required=True)
    p.add_argument("--num-tokens", default="1,2,4,16")
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--experts-per-rank", type=int, default=32)
    p.add_argument("--gpu-per-node", type=int, default=8)
    p.add_argument("--graph-rounds", type=int, default=50)
    p.add_argument("--graph-reps", type=int, default=10)
    args = p.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    T, H, K, LE = args.max_tokens, args.hidden, args.topk, args.experts_per_rank

    if args.backend == "v1ll":
        torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
        mori.shmem.shmem_torch_process_group_init("default")
        op = mori.ops.EpDispatchCombineOp(mori.ops.EpDispatchCombineConfig(
            data_type=torch.bfloat16, rank=rank, world_size=world, hidden_dim=H, scale_dim=0,
            scale_type_size=0, max_token_type_size=2, max_num_inp_token_per_rank=T,
            num_experts_per_rank=LE, num_experts_per_token=K, warp_num_per_block=8, block_num=96,
            kernel_type=mori.ops.EpDispatchCombineKernelType.InterNodeV1LL,
            gpu_per_node=args.gpu_per_node, rdma_block_num=64, num_qp_per_pe=1))
        comb_buf = torch.zeros((op.max_num_tokens_to_recv(), H), dtype=torch.bfloat16,
                               device="cuda")
    else:
        from mori.ops import dispatch_combine_kiwi as kiwi
        op = kiwi.EpDispatchCombineKiwiOp(kiwi.EpDispatchCombineKiwiConfig(
            data_type=torch.bfloat16, rank=rank, world_size=world, hidden_dim=H, scale_dim=0,
            scale_type_size=0, max_token_type_size=2, max_num_inp_token_per_rank=T,
            num_experts_per_rank=LE, num_experts_per_token=K))
        comb_buf = op.get_registered_combine_input_buffer(op._combine_dtype)

    for n in [int(c) for c in args.num_tokens.split(",")]:
        g = torch.Generator().manual_seed(4321 + rank)
        x = torch.randn((n, H), generator=g).to(torch.bfloat16).cuda()
        ids = torch.stack([torch.randperm(LE * world, generator=g)[:K] for _ in range(n)]).int().cuda()
        w = torch.rand((n, K), generator=g).cuda()

        out, _, _, _, total = op.dispatch(x, w, None, ids)
        torch.cuda.synchronize()
        r = int(total[0])
        comb_buf[:r].copy_(out[:r].to(comb_buf.dtype))
        op.combine(comb_buf, None, ids)
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.graph_rounds):
                op.dispatch(x, w, None, ids)
                op.combine(comb_buf, None, ids)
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
        med = ts[len(ts) // 2]
        got = [None] * world
        dist.all_gather_object(got, med)
        if rank == 0:
            print(f"chain {args.backend} tokens={n:<3} dispatch+combine per round (graph): "
                  f"avg {sum(got) / world:6.2f} us  min {min(got):6.2f}  max {max(got):6.2f}",
                  flush=True)
        del graph
        dist.barrier()
    dist.barrier()


if __name__ == "__main__":
    main()
