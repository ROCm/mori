# Correctness + latency harness for the SmallLLDispatch prototype (src/ops/kernels/ep_small_ll.hip).
# torchrun, 2 nodes x 8 GPUs, one process per GPU.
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
    p.add_argument("--timeline", action="store_true", help="per-round in-kernel breakdown")
    args = p.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    mori.shmem.shmem_torch_process_group_init("default")
    ensure_compiled("ep_small_ll")
    module = load_hip_module("ep_small_ll", init_shmem=True)
    kernel = module.get_function("SmallLLDispatch")
    comb_kernel = module.get_function("SmallLLCombine")
    desc_init = module.get_function("SmallLLPostDescInit")

    T, H, K, LE, gpn = args.max_tokens, args.hidden, args.topk, args.experts_per_rank, args.gpu_per_node
    n_nodes = world // gpn
    hb, row = H * 2, H * 2 + K * 8
    send_tab = mori_shmem_create_tensor((2, T, row), torch.uint8)
    rail_recv = mori_shmem_create_tensor((2, n_nodes, T, row), torch.uint8)
    send_flag = mori_shmem_create_tensor((2,), torch.int64)
    rail_flag = mori_shmem_create_tensor((2 * n_nodes,), torch.int64)
    comb_in = mori_shmem_create_tensor((LE, world, T, H), torch.bfloat16)
    ready_flag = mori_shmem_create_tensor((2,), torch.int64)
    comb_send = mori_shmem_create_tensor((2, n_nodes, T, H), torch.float32)
    comb_recv = mori_shmem_create_tensor((2, n_nodes, T, H), torch.float32)
    comb_flag = mori_shmem_create_tensor((2 * n_nodes,), torch.int64)
    for t in (send_tab, rail_recv, send_flag, rail_flag, comb_in, ready_flag, comb_send, comb_recv,
              comb_flag):
        t.zero_()
    out = torch.zeros((T, H), dtype=torch.bfloat16, device="cuda")
    send_cnt = torch.zeros(2 * n_nodes, dtype=torch.int32, device="cuda")
    comb_round = torch.zeros(2, dtype=torch.int32, device="cuda")
    expert_scale = (1.0 + 0.01 * torch.arange(rank * LE, (rank + 1) * LE, dtype=torch.float32))
    expert_scale = expert_scale.view(LE, 1, 1, 1).cuda()
    recv_x = torch.zeros((LE, world, T, H), dtype=torch.bfloat16, device="cuda")
    recv_count = torch.zeros((LE, world), dtype=torch.int32, device="cuda")
    recv_src = torch.zeros((LE, world, T), dtype=torch.int32, device="cuda")
    recv_w = torch.zeros((LE, world, T), dtype=torch.float32, device="cuda")
    round_ctr = torch.zeros(2, dtype=torch.int32, device="cuda")
    disp_ts = torch.zeros(64 * 64 * 8, dtype=torch.int64, device="cuda")
    # Per-peer post descriptors (SmallPostDesc, 72 bytes; 128 reserved per peer).
    post_descs = torch.zeros(world * 128, dtype=torch.uint8, device="cuda")
    desc_init.launch((1,), (64,), 0, torch.cuda.current_stream().cuda_stream, post_descs.data_ptr(),
                     rank, world, gpn)
    comb_ts = torch.zeros(64 * 64 * 8, dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()
    dist.barrier()
    n_experts = LE * world

    def launch(n):
        kernel.launch((world,), (1024,), 0, torch.cuda.current_stream().cuda_stream,
                      send_tab.data_ptr(),
                      rail_recv.data_ptr(), send_flag.data_ptr(), rail_flag.data_ptr(),
                      recv_x.data_ptr(), recv_count.data_ptr(), recv_src.data_ptr(),
                      recv_w.data_ptr(), round_ctr.data_ptr(), n, rank, world, gpn, T, H, K, LE,
                      disp_ts.data_ptr() if args.timeline else 0, post_descs.data_ptr())

    def launch_combine():
        comb_kernel.launch((n_nodes * T,), (1024,), 0, torch.cuda.current_stream().cuda_stream,
                           send_tab.data_ptr(), rail_recv.data_ptr(), send_flag.data_ptr(),
                           rail_flag.data_ptr(), comb_in.data_ptr(), ready_flag.data_ptr(),
                           comb_send.data_ptr(), comb_recv.data_ptr(), comb_flag.data_ptr(),
                           out.data_ptr(), send_cnt.data_ptr(), comb_round.data_ptr(), rank, world,
                           gpn, T, H, K, LE, comb_ts.data_ptr() if args.timeline else 0,
                           post_descs.data_ptr())

    def fake_experts():
        comb_in.copy_((recv_x.float() * expert_scale).to(torch.bfloat16))

    def check_combine(n, x, ids, w):
        scale = 1.0 + 0.01 * ids.float()
        rows = (x.float().unsqueeze(1) * scale.unsqueeze(2)).to(torch.bfloat16).float()
        ref = (rows * w.unsqueeze(2)).sum(dim=1)
        got = out[:n].float().cpu()
        err = (got - ref).abs().max().item()
        tol = 0.02 * ref.abs().max().item() + 0.05
        return [] if err <= tol else [f"combine max err {err:.4f} > {tol:.4f}"]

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

    def check(n, seed):
        all_in = [make_inputs(n, seed * 1000 + s) for s in range(world)]
        cnt = recv_count.cpu()
        xs, src, ws = recv_x.cpu(), recv_src.cpu(), recv_w.cpu()
        errors = []
        exp_cnt = torch.zeros((LE, world), dtype=torch.int32)
        for s, (x, ids, w) in enumerate(all_in):
            for t in range(n):
                for k in range(K):
                    e = int(ids[t, k])
                    if e // LE != rank:
                        continue
                    le = e % LE
                    j = int(exp_cnt[le, s])
                    exp_cnt[le, s] += 1
                    if not torch.equal(xs[le, s, j], x[t]):
                        errors.append(f"row le={le} s={s} j={j}")
                    if int(src[le, s, j]) != (t | (k << 16)):
                        errors.append(f"src le={le} s={s} j={j} got {int(src[le, s, j]):#x}")
                    if float(ws[le, s, j]) != float(w[t, k]):
                        errors.append(f"weight le={le} s={s} j={j}")
        if not torch.equal(cnt, exp_cnt):
            errors.append(f"counts differ at {(cnt != exp_cnt).nonzero()[:4].tolist()}")
        return errors

    def timeline(n):
        """Per-round phase offsets (us) from the kernels' wall clocks (100 MHz), per GPU, for the
        rounds of one graph replay; medians over rounds and ranks."""
        last = int(round_ctr[0])
        d = disp_ts.view(64, 64, 8).cpu().double() / 100.0
        c = comb_ts.view(64, 64, 8).cpu().double() / 100.0
        my_node = rank // gpn
        local_src = [b for b in range(world) if b // gpn == my_node]
        remote_src = [b for b in range(world) if b // gpn != my_node]
        remote_cb = [m * T + t for m in range(n_nodes) if m != my_node for t in range(n)]
        local_cb = [my_node * T + t for t in range(n)]
        rows = {}

        def add(key, v):
            rows.setdefault(key, []).append(v)

        for r in range(last - args.graph_rounds + 2, last):
            D, C, Dn = d[r % 64], c[r % 64], d[(r + 1) % 64]
            t0 = D[:world, 0].min()
            d_end = D[:world, 5].max()
            c0 = C[:n_nodes * T, 0].min()
            c_end = C[:n_nodes * T, 5].max()
            add("dispatch: last block started", D[:world, 0].max() - t0)
            add("dispatch: own flag set (local peers can pull)", D[0, 1] - t0)
            add("dispatch: RDMA put + flag posted", D[0, 2] - t0)
            add("dispatch: all local sources' flags seen", D[local_src, 3].max() - t0)
            add("dispatch: all remote sources' flags seen", D[remote_src, 3].max() - t0)
            add("dispatch: routing parsed (after block sync)", D[:world, 4].max() - t0)
            add("dispatch: end (rows pulled)", d_end - t0)
            add("gap: dispatch end -> combine start", c0 - d_end)
            add("combine: ready flags seen + block sync", C[local_cb + remote_cb, 1].max() - c0)
            add("combine: rows pulled + summed", C[local_cb + remote_cb, 2].max() - c0)
            if remote_cb:
                add("combine: partials staged (remote-source blocks)", C[remote_cb, 3].max() - c0)
                posted = C[remote_cb, 4]
                add("combine: partials RDMA posted", posted[posted > 0].max() - c0)
            add("combine: remote partials seen (own tokens)", C[local_cb, 3].max() - c0)
            add("combine: end", c_end - c0)
            add("gap: combine end -> next dispatch start", Dn[:world, 0].min() - c_end)
            add("round total", Dn[:world, 0].min() - t0)
        # Raw rounds for one GPU per node, all offsets from that GPU's own dispatch start.
        raw = []
        if rank % gpn == 0:
            for r in range(last - 8, last - 2):
                D, C, Dn = d[r % 64], c[r % 64], d[(r + 1) % 64]
                t0 = D[:world, 0].min()
                act = remote_cb + local_cb
                posted = C[remote_cb, 4] if remote_cb else torch.zeros(1)
                raw.append([D[0, 2] - t0, D[remote_src, 3].max() - t0, D[:world, 5].max() - t0,
                            C[:n_nodes * T, 0].min() - t0, C[act, 2].max() - t0,
                            (posted[posted > 0].max() if (posted > 0).any() else 0) - t0,
                            C[local_cb, 3].max() - t0, C[:n_nodes * T, 5].max() - t0,
                            Dn[:world, 0].min() - t0])
        all_raw = [None] * world
        dist.all_gather_object(all_raw, raw)
        if rank == 0:
            print("raw rounds (us from that GPU's dispatch start): d_post d_remote_seen d_end | "
                  "c_start c_summed c_post c_remote_seen c_end | next_round")
            for g in range(0, world, gpn):
                for row in all_raw[g]:
                    v = [f"{float(x):6.1f}" for x in row]
                    print(f"  rank {g:<3} " + " ".join(v[:3]) + " | " + " ".join(v[3:8]) + " | " + v[8])
        med = {k: sorted(v)[len(v) // 2] for k, v in rows.items()}
        gathered = [None] * world
        dist.all_gather_object(gathered, med)
        if rank == 0:
            print(f"timeline tokens={n} (us; median over rounds, then median/max over ranks)")
            for k in med:
                vals = sorted(float(g[k]) for g in gathered)
                print(f"  {k:<50}{vals[len(vals) // 2]:8.2f}{vals[-1]:8.2f}")

    counts = [int(c) for c in args.num_tokens.split(",")]
    for n in counts:
        comb_round.copy_(round_ctr)
        torch.cuda.synchronize()
        dist.barrier()
        bad = 0
        for it in range(args.check_rounds):
            seed = n * 100 + it
            par = (int(round_ctr[0]) + 1) & 1
            mine = make_inputs(n, seed * 1000 + rank)
            write_inputs(par, *mine)
            torch.cuda.synchronize()
            dist.barrier()
            launch(n)
            torch.cuda.synchronize()
            errs = check(n, seed)
            fake_experts()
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
        if rank == 0:
            print(f"tokens={n:<3} check rounds done, mismatches {sum(total_bad)}", flush=True)

        # Timing: back-to-back dispatches in one graph; the inputs of both parities are filled.
        for par in (0, 1):
            write_inputs(par, *make_inputs(n, 7 + par))
        torch.cuda.synchronize()
        dist.barrier()
        def graph_time(with_combine):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(args.graph_rounds):
                    launch(n)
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
            if with_combine and args.timeline:
                disp_ts.zero_()
                comb_ts.zero_()
                torch.cuda.synchronize()
                dist.barrier()
                graph.replay()
                torch.cuda.synchronize()
                timeline(n)
            return ts[len(ts) // 2]

        # Dispatch-only rounds leave the combine round counter behind; resync it before pairing.
        med = graph_time(False)
        comb_round.copy_(round_ctr)
        torch.cuda.synchronize()
        dist.barrier()
        pair = graph_time(True)
        all_p = [None] * world
        dist.all_gather_object(all_p, pair)
        if rank == 0:
            avg_p = sum(all_p) / world
            print(f"tokens={n:<3} dispatch+combine per round (graph): avg {avg_p:6.2f} us  "
                  f"min {min(all_p):6.2f}  max {max(all_p):6.2f}", flush=True)
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.graph_rounds):
            launch(n)
        end.record()
        torch.cuda.synchronize()
        eager = start.elapsed_time(end) * 1000.0 / args.graph_rounds
        all_t = [None] * world
        dist.all_gather_object(all_t, med)
        all_e = [None] * world
        dist.all_gather_object(all_e, eager)
        if rank == 0:
            print(f"tokens={n:<3} eager back-to-back per round: avg {sum(all_e) / world:6.2f} us",
                  flush=True)
        if rank == 0:
            status = "PASS" if sum(total_bad) == 0 else f"FAIL ({sum(total_bad)} mismatches)"
            print(f"tokens={n:<3} check {status:<8} dispatch per round (graph, back-to-back): "
                  f"avg {sum(all_t) / world:6.2f} us  min {min(all_t):6.2f}  max {max(all_t):6.2f}",
                  flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
