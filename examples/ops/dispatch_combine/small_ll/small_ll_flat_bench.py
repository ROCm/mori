# Correctness + latency harness for the flat-layout small-token kernels (SmallLLDispatchFlat /
# SmallLLCombineFlat in src/ops/kernels/ep_small_ll.hip): the MORI InterNodeV1LL contract that
# aiter fused_moe consumes. torchrun, 2 nodes x 8 GPUs, one process per GPU.
import argparse
import os

import mori
import torch
import torch.distributed as dist
from mori.ops._jit_loader import ensure_compiled, load_hip_module
from mori.shmem.tensor_utils import mori_shmem_create_tensor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-tokens", default="1,2,4,16")
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--experts-per-rank", type=int, default=32)
    p.add_argument("--gpu-per-node", type=int, default=8)
    p.add_argument("--check-rounds", type=int, default=6)
    p.add_argument("--graph-rounds", type=int, default=50)
    p.add_argument("--graph-reps", type=int, default=10)
    args = p.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    mori.shmem.shmem_torch_process_group_init("default")
    ensure_compiled("ep_small_ll")
    module = load_hip_module("ep_small_ll", init_shmem=True)
    disp_kernel = module.get_function("SmallLLDispatchFlat")
    comb_kernel = module.get_function("SmallLLCombineFlat")
    desc_init = module.get_function("SmallLLPostDescInit")

    T, H, K, LE, gpn = args.max_tokens, args.hidden, args.topk, args.experts_per_rank, args.gpu_per_node
    n_nodes = world // gpn
    hb, row = H * 2, H * 2 + K * 8
    max_recv = world * T
    send_tab = mori_shmem_create_tensor((2, T, row), torch.uint8)
    rail_recv = mori_shmem_create_tensor((2, n_nodes, T, row), torch.uint8)
    send_flag = mori_shmem_create_tensor((2,), torch.int64)
    rail_flag = mori_shmem_create_tensor((2 * n_nodes,), torch.int64)
    pos_map = mori_shmem_create_tensor((gpn * world * T,), torch.int32)
    comb_in = mori_shmem_create_tensor((max_recv, H), torch.bfloat16)
    ready_flag = mori_shmem_create_tensor((2,), torch.int64)
    ll_row, ll_comb = (row // 8 + 14) // 15 * 128, (H * 2 // 8 + 14) // 15 * 128
    comb_send = mori_shmem_create_tensor((2, n_nodes, T, ll_comb), torch.uint8)
    comb_recv = mori_shmem_create_tensor((2, n_nodes, T, ll_comb), torch.uint8)
    comb_flag = mori_shmem_create_tensor((2 * n_nodes * T,), torch.int64)
    rail_send_ll = mori_shmem_create_tensor((2, T, ll_row), torch.uint8)
    rail_recv_ll = mori_shmem_create_tensor((2, n_nodes, T, ll_row), torch.uint8)
    rail_sig = mori_shmem_create_tensor((2 * n_nodes * T,), torch.int64)
    for t in (send_tab, rail_recv, send_flag, rail_flag, pos_map, comb_in, ready_flag, comb_send,
              comb_recv, comb_flag, rail_send_ll, rail_recv_ll, rail_sig):
        t.zero_()
    out_x = torch.zeros((max_recv, H), dtype=torch.bfloat16, device="cuda")
    out_scales = torch.zeros(max_recv * 4, dtype=torch.uint8, device="cuda")  # bf16 rows carry no scales
    out_ids = torch.zeros((max_recv, K), dtype=torch.int32, device="cuda")
    out_w = torch.zeros((max_recv, K), dtype=torch.float32, device="cuda")
    out_src = torch.zeros(max_recv, dtype=torch.int32, device="cuda")
    row_cnt = torch.zeros(2, dtype=torch.int32, device="cuda")
    total = torch.zeros(1, dtype=torch.int32, device="cuda")
    disp_round = torch.zeros(2, dtype=torch.int32, device="cuda")
    out = torch.zeros((T, H), dtype=torch.bfloat16, device="cuda")
    send_cnt = torch.zeros(2 * n_nodes * T, dtype=torch.int32, device="cuda")
    pack_cnt = torch.zeros(2, dtype=torch.int32, device="cuda")
    unpack_cnt = torch.zeros(2 * n_nodes, dtype=torch.int32, device="cuda")
    comb_round = torch.zeros(2, dtype=torch.int32, device="cuda")
    post_descs = torch.zeros(world * 128, dtype=torch.uint8, device="cuda")
    row_list = torch.zeros(world * T, dtype=torch.int32, device="cuda")
    row_ready = torch.zeros(world, dtype=torch.int64, device="cuda")

    def blocks_per_src(n):
        # One block pulls up to 16 rows' worth well; larger batches spread a source over blocks.
        return 1 if n <= 16 else min(8, n // 16)
    desc_init.launch((1,), (64,), 0, torch.cuda.current_stream().cuda_stream, post_descs.data_ptr(),
                     rank, world, gpn)
    torch.cuda.synchronize()
    dist.barrier()
    n_experts = LE * world

    def launch_dispatch(n):
        disp_kernel.launch((world * blocks_per_src(n),), (1024,), 0, torch.cuda.current_stream().cuda_stream,
                           send_tab.data_ptr(), rail_recv.data_ptr(), send_flag.data_ptr(),
                           rail_flag.data_ptr(), out_x.data_ptr(), out_scales.data_ptr(), out_ids.data_ptr(),
                           out_w.data_ptr(), out_src.data_ptr(), pos_map.data_ptr(),
                           row_cnt.data_ptr(), total.data_ptr(), disp_round.data_ptr(), n, rank,
                           world, gpn, T, H * 2, 0, K, LE, 0, post_descs.data_ptr(),
                           blocks_per_src(n),
                           row_list.data_ptr(), row_ready.data_ptr(), 0, 0, 0, 0, T, 1,
                           pack_cnt.data_ptr(), rail_send_ll.data_ptr(), rail_recv_ll.data_ptr(),
                           rail_sig.data_ptr(), unpack_cnt.data_ptr())

    def launch_combine():
        comb_kernel.launch((n_nodes * T,), (1024,), 0, torch.cuda.current_stream().cuda_stream,
                           send_tab.data_ptr(), rail_recv.data_ptr(), send_flag.data_ptr(),
                           rail_flag.data_ptr(), pos_map.data_ptr(), comb_in.data_ptr(),
                           ready_flag.data_ptr(), comb_send.data_ptr(), comb_recv.data_ptr(),
                           comb_flag.data_ptr(), out.data_ptr(), send_cnt.data_ptr(),
                           comb_round.data_ptr(), rank, world, gpn, T, H, K, LE, 0,
                           post_descs.data_ptr(), H * 2, 0, 0, 0, 0, T, 1)

    def make_inputs(n, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn((n, H), generator=g).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(n_experts, generator=g)[:K] for _ in range(n)]).int()
        w = torch.rand((n, K), generator=g)
        return x, ids, w

    def write_inputs(par, x, ids, w):
        n = x.shape[0]
        rows = torch.cat([x.view(torch.uint8).view(n, hb), ids.view(torch.uint8).view(n, K * 4),
                          w.view(torch.uint8).view(n, K * 4)], dim=1)
        send_tab[par, :n].copy_(rows.cuda())

    def fake_moe():
        """What fused_moe returns per received row: the weighted sum over this rank's experts of
        bf16(x * scale(expert)), with scale(e) = 1 + 0.01 e."""
        r = int(total[0])
        if r == 0:
            return
        x, ids, w = out_x[:r].float(), out_ids[:r], out_w[:r]
        local = (ids // LE == rank).float()
        rows = (x.unsqueeze(1) * (1.0 + 0.01 * ids.float()).unsqueeze(2)).to(torch.bfloat16).float()
        comb_in[:r].copy_((rows * (w * local).unsqueeze(2)).sum(dim=1).to(torch.bfloat16))

    def check_dispatch(n, seed):
        all_in = [make_inputs(n, seed * 1000 + s) for s in range(world)]
        r = int(total[0])
        src = out_src[:r].cpu().tolist()
        xs, ids, ws = out_x[:r].cpu(), out_ids[:r].cpu(), out_w[:r].cpu()
        expected = {s * T + t for s, (_, i, _) in enumerate(all_in) for t in range(n)
                    if bool((i[t] // LE == rank).any())}
        errors = []
        if sorted(src) != sorted(expected):
            errors.append(f"rows {r} vs expected {len(expected)}")
        for row_i, key in enumerate(src):
            s, t = divmod(key, T)
            if s >= world or t >= n:
                errors.append(f"bad src {key}")
                continue
            x, i, w = all_in[s]
            if not (torch.equal(xs[row_i], x[t]) and torch.equal(ids[row_i], i[t])
                    and torch.equal(ws[row_i], w[t])):
                errors.append(f"row {row_i} (s={s} t={t}) mismatch")
        return errors

    def check_combine(n, x, ids, w):
        scale = 1.0 + 0.01 * ids.float()
        rows = (x.float().unsqueeze(1) * scale.unsqueeze(2)).to(torch.bfloat16).float()
        ref = (rows * w.unsqueeze(2)).sum(dim=1)
        got = out[:n].float().cpu()
        err = (got - ref).abs().max().item()
        tol = 0.02 * ref.abs().max().item() + 0.05
        return [] if err <= tol else [f"combine max err {err:.4f} > {tol:.4f}"]

    def graph_time(n, with_combine):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.graph_rounds):
                launch_dispatch(n)
                if with_combine:
                    launch_combine()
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
        return ts[len(ts) // 2]

    def kiwi_style_time(n, iters=50, warmup=10):
        """bench_kiwi_dispatch_combine.py's method: dispatch and combine captured as separate
        graphs, replayed back to back every iteration; per-rank medians."""
        dg, cg = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(dg):
            launch_dispatch(n)
        with torch.cuda.graph(cg):
            launch_combine()
        torch.cuda.synchronize()
        for _ in range(warmup):
            dg.replay()
            cg.replay()
        torch.cuda.synchronize()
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
        d = sorted(s.elapsed_time(m) * 1000.0 for s, m in zip(starts, mids))
        c = sorted(m.elapsed_time(e) * 1000.0 for m, e in zip(mids, ends))
        return d[len(d) // 2], c[len(c) // 2]

    for n in [int(c) for c in args.num_tokens.split(",")]:
        comb_round.copy_(disp_round)
        torch.cuda.synchronize()
        dist.barrier()
        bad = 0
        for it in range(args.check_rounds):
            seed = n * 100 + it
            par = (int(disp_round[0]) + 1) & 1
            mine = make_inputs(n, seed * 1000 + rank)
            write_inputs(par, *mine)
            torch.cuda.synchronize()
            dist.barrier()
            launch_dispatch(n)
            torch.cuda.synchronize()
            errs = check_dispatch(n, seed)
            fake_moe()
            torch.cuda.synchronize()
            launch_combine()
            torch.cuda.synchronize()
            errs += check_combine(n, *mine)
            bad += len(errs)
            if errs and bad == len(errs):
                print(f"rank {rank} n={n} round {it}: {errs[:4]}", flush=True)
            dist.barrier()
        total_bad = [None] * world
        dist.all_gather_object(total_bad, bad)

        for par in (0, 1):
            write_inputs(par, *make_inputs(n, 7 + par))
        torch.cuda.synchronize()
        dist.barrier()
        t_disp = graph_time(n, False)
        comb_round.copy_(disp_round)
        torch.cuda.synchronize()
        dist.barrier()
        t_pair = graph_time(n, True)
        comb_round.copy_(disp_round)
        torch.cuda.synchronize()
        dist.barrier()
        kd, kc = kiwi_style_time(n)
        kiwi = [None] * world
        dist.all_gather_object(kiwi, (kd, kc))
        if rank == 0:
            kd_avg = sum(k[0] for k in kiwi) / world
            kc_avg = sum(k[1] for k in kiwi) / world
            print(f"flat tokens={n:<3} KIWI-style timing: dispatch {kd_avg:6.2f} us  combine "
                  f"{kc_avg:6.2f} us  total {kd_avg + kc_avg:6.2f} us", flush=True)
        got = [None] * world
        dist.all_gather_object(got, (t_disp, t_pair))
        if rank == 0:
            status = "PASS" if sum(total_bad) == 0 else f"FAIL ({sum(total_bad)} mismatches)"
            d = sum(g[0] for g in got) / world
            pr = sum(g[1] for g in got) / world
            print(f"flat tokens={n:<3} check {status:<8} dispatch {d:6.2f} us  "
                  f"dispatch+combine {pr:6.2f} us  (combine ~{pr - d:5.2f})  per round, graph",
                  flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
