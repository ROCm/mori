# SmallLLEpOp (python/mori/ops/small_ll.py) against a MORI EpDispatchCombineOp on identical inputs:
# dispatch rows (matched by content), weights, scales, total_recv, and the combine output for the
# same per-row expert output; then per-round latency of both (dispatch+combine pairs in one graph).
# Single node by default (IntraNode, as vLLM picks it); torchrun --nproc_per_node=8.
import argparse
import os

import mori
import torch
import torch.distributed as dist
from mori.ops.small_ll import SmallLLEpOp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-tokens", default="1,4,16,32")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--experts-per-rank", type=int, default=16)
    p.add_argument("--dtype", choices=("bf16", "fp8"), default="fp8")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--graph-rounds", type=int, default=50)
    args = p.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    mori.shmem.shmem_torch_process_group_init("default")
    T, H, K, LE = args.max_tokens, args.hidden, args.topk, args.experts_per_rank
    gpn = min(8, world)
    fp8 = args.dtype == "fp8"
    arch = torch.cuda.get_device_properties(0).gcnArchName
    dt = (torch.float8_e4m3fnuz if arch.startswith("gfx942") else torch.float8_e4m3fn) if fp8 \
        else torch.bfloat16
    scale_dim = H // 128 if fp8 else 0
    cfg = dict(rank=rank, world_size=world, hidden_dim=H, data_type=dt, scale_dim=scale_dim,
               scale_type_size=4 if fp8 else 0, num_experts_per_rank=LE,
               num_experts_per_token=K)
    kt = mori.ops.EpDispatchCombineKernelType
    ref = mori.ops.EpDispatchCombineOp(mori.ops.EpDispatchCombineConfig(
        **cfg, max_token_type_size=2, max_num_inp_token_per_rank=256, warp_num_per_block=16,
        block_num=80, kernel_type=kt.IntraNode if world <= 8 else kt.InterNodeV1LL,
        gpu_per_node=gpn, rdma_block_num=0 if world <= 8 else 16))
    # Every rank sends the same token count here.
    small = SmallLLEpOp(ref, **cfg, gpu_per_node=gpn, max_tokens=T, uniform_tokens=True)
    n_experts = LE * world

    def inputs(n, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn((n, H), generator=g)
        ids = torch.stack([torch.randperm(n_experts, generator=g)[:K] for _ in range(n)]).int()
        w = torch.rand((n, K), generator=g)
        if fp8:
            s = torch.rand((n, scale_dim), generator=g) + 0.5
            return x.to(dt).cuda(), s.cuda(), ids.cuda(), w.cuda()
        return x.to(dt).cuda(), None, ids.cuda(), w.cuda()

    def fake_moe(xs, ids, w):
        local = (ids // LE == rank).float()
        rows = (xs.float().unsqueeze(1) * (1.0 + 0.01 * ids.float()).unsqueeze(2)).to(torch.bfloat16)
        return (rows.float() * (w * local).unsqueeze(2)).sum(dim=1).to(torch.bfloat16)

    def run(op, x, s, ids, w):
        out, ow, osc, oid, tot = op.dispatch(x, w, s, ids)
        torch.cuda.synchronize()
        r = int(tot[0])
        rows = (out[:r].view(torch.uint8).cpu(), oid[:r].cpu(), ow[:r].cpu(),
                osc[:r].cpu() if osc is not None else None)
        comb_in = torch.zeros((out.shape[0], H), dtype=torch.bfloat16, device="cuda")
        comb_in[:r] = fake_moe(out[:r], oid[:r], ow[:r])
        dist.barrier()
        res = op.combine(comb_in, None, ids)[0]
        torch.cuda.synchronize()
        return r, rows, res[: x.shape[0]].cpu().clone()

    def keyed(rows):
        return {rows[0][i].numpy().tobytes() + rows[1][i].numpy().tobytes(): i
                for i in range(rows[0].shape[0])}

    for n in [int(c) for c in args.num_tokens.split(",")]:
        bad, comb_eq, comb_rows, comb_max = 0, 0, 0, 0.0
        for it in range(args.rounds):
            x, s, ids, w = inputs(n, (n * 100 + it) * 1000 + rank)
            dist.barrier()
            r1, rows1, out1 = run(ref, x, s, ids, w)
            dist.barrier()
            r2, rows2, out2 = run(small, x, s, ids, w)
            k1, k2 = keyed(rows1), keyed(rows2)
            if r1 != r2 or set(k1) != set(k2):
                bad += 1
            else:
                for key, i1 in k1.items():
                    i2 = k2[key]
                    if not torch.equal(rows1[2][i1], rows2[2][i2]) or (
                            fp8 and not torch.equal(rows1[3][i1], rows2[3][i2])):
                        bad += 1
                        break
            comb_max = max(comb_max, (out1.float() - out2.float()).abs().max().item())
            comb_rows += n
            comb_eq += int((out1.view(torch.int16) == out2.view(torch.int16)).all(dim=1).sum())

        x, s, ids, w = inputs(n, 7)
        times = {}
        for name, op in (("mori", ref), ("small", small)):
            op.dispatch(x, w, s, ids)
            op.combine(torch.zeros((small.max_recv if name == "small" else
                                    ref.max_num_tokens_to_recv(), H), dtype=torch.bfloat16,
                                   device="cuda"), None, ids)
            torch.cuda.synchronize()
            dist.barrier()
            cbuf = torch.zeros((max(small.max_recv, ref.max_num_tokens_to_recv()), H),
                               dtype=torch.bfloat16, device="cuda")
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(args.graph_rounds):
                    op.dispatch(x, w, s, ids)
                    op.combine(cbuf, None, ids)
            torch.cuda.synchronize()
            dist.barrier()
            g.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(7):
                dist.barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                torch.cuda.synchronize()
                ts.append(a.elapsed_time(b) * 1000.0 / args.graph_rounds)
            times[name] = sorted(ts)[3]
            del g
        got = [None] * world
        dist.all_gather_object(got, (bad, comb_eq, comb_rows, comb_max, times))
        if rank == 0:
            tb = sum(g[0] for g in got)
            ce, cr = sum(g[1] for g in got), sum(g[2] for g in got)
            cm = max(g[3] for g in got)
            tm = sum(g[4]["mori"] for g in got) / world
            tsm = sum(g[4]["small"] for g in got) / world
            print(f"vs mori {args.dtype} tokens={n:<3} dispatch mismatches={tb} combine bit-equal "
                  f"{ce}/{cr} max|diff|={cm:.6f} | per round: mori {tm:7.2f} us  small "
                  f"{tsm:7.2f} us", flush=True)
        dist.barrier()
    dist.barrier()


if __name__ == "__main__":
    main()
