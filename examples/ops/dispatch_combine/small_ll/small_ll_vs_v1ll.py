# Compares the flat small-token kernels (SmallLLDispatchFlat / SmallLLCombineFlat) with MORI
# EpDispatchCombineOp(InterNodeV1LL) on identical inputs: dispatch rows (matched by content, since
# both assign rows in arrival order), total_recv, weights, indices, and the combine output for the
# same per-row expert output. torchrun, 2 nodes x 8 GPUs.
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
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    mori.shmem.shmem_torch_process_group_init("default")

    T, H, K, LE, gpn = args.max_tokens, args.hidden, args.topk, args.experts_per_rank, args.gpu_per_node
    n_nodes = world // gpn
    hb, row = H * 2, H * 2 + K * 8
    max_recv = world * T
    n_experts = LE * world

    # The reference: MORI InterNodeV1LL as aiter configures it for low latency.
    op = mori.ops.EpDispatchCombineOp(mori.ops.EpDispatchCombineConfig(
        data_type=torch.bfloat16, rank=rank, world_size=world, hidden_dim=H, scale_dim=0,
        scale_type_size=0, max_token_type_size=2, max_num_inp_token_per_rank=T,
        num_experts_per_rank=LE, num_experts_per_token=K, warp_num_per_block=8, block_num=96,
        kernel_type=mori.ops.EpDispatchCombineKernelType.InterNodeV1LL, gpu_per_node=gpn,
        rdma_block_num=64, num_qp_per_pe=1))

    ensure_compiled("ep_small_ll")
    module = load_hip_module("ep_small_ll", init_shmem=True)
    disp_kernel = module.get_function("SmallLLDispatchFlat")
    comb_kernel = module.get_function("SmallLLCombineFlat")
    desc_init = module.get_function("SmallLLPostDescInit")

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
    torch.cuda.synchronize()
    dist.barrier()

    def stream():
        return torch.cuda.current_stream().cuda_stream

    def refresh_descs():
        # MORI's op posts on the same QPs; re-read their ring state before our posts.
        torch.cuda.synchronize()
        desc_init.launch((1,), (64,), 0, stream(), post_descs.data_ptr(), rank, world, gpn)
        torch.cuda.synchronize()

    def make_inputs(n, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn((n, H), generator=g).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(n_experts, generator=g)[:K] for _ in range(n)]).int()
        w = torch.rand((n, K), generator=g)
        return x, ids, w

    def fake_moe(x, ids, w):
        """fused_moe's per-row output: weighted sum over this rank's experts of
        bf16(x * (1 + 0.01 * expert))."""
        local = (ids // LE == rank).float()
        rows = (x.float().unsqueeze(1) * (1.0 + 0.01 * ids.float()).unsqueeze(2)).to(torch.bfloat16)
        return (rows.float() * (w * local).unsqueeze(2)).sum(dim=1).to(torch.bfloat16)

    def keyed(x, ids):
        return {x[i].view(torch.int16).numpy().tobytes() + ids[i].numpy().tobytes(): i
                for i in range(x.shape[0])}

    results = []
    for n in [int(c) for c in args.num_tokens.split(",")]:
        comb_round.copy_(disp_round)
        stats = {"rounds": 0, "dispatch_mismatch": 0, "combine_bit_equal_rows": 0,
                 "combine_rows": 0, "combine_max_abs": 0.0, "total_mismatch": 0}
        for it in range(args.rounds):
            x, ids, w = make_inputs(n, (n * 100 + it) * 1000 + rank)
            # --- MORI InterNodeV1LL
            torch.cuda.synchronize()
            dist.barrier()
            m_out, m_w, _, m_idx, m_total = op.dispatch(x.cuda(), w.cuda(), None, ids.cuda())
            torch.cuda.synchronize()
            mt = int(m_total[0])
            m_rows = (m_out[:mt].cpu(), m_idx[:mt].cpu(), m_w[:mt].cpu())
            m_comb_in = torch.zeros((op.max_num_tokens_to_recv(), H), dtype=torch.bfloat16,
                                    device="cuda")
            m_comb_in[:mt] = fake_moe(*m_rows).cuda()
            dist.barrier()
            m_comb, _ = op.combine(m_comb_in, None, ids.cuda())
            torch.cuda.synchronize()
            m_final = m_comb[:n].cpu().clone()

            # --- small-token flat kernels on the same inputs
            refresh_descs()
            dist.barrier()
            par = (int(disp_round[0]) + 1) & 1
            rows = torch.cat([x.view(torch.uint8).view(n, hb), ids.view(torch.uint8).view(n, K * 4),
                              w.view(torch.uint8).view(n, K * 4)], dim=1)
            send_tab[par, :n].copy_(rows.cuda())
            torch.cuda.synchronize()
            dist.barrier()
            disp_kernel.launch((world * blocks_per_src(n),), (1024,), 0, stream(), send_tab.data_ptr(),
                               rail_recv.data_ptr(), send_flag.data_ptr(), rail_flag.data_ptr(),
                               out_x.data_ptr(), out_scales.data_ptr(), out_ids.data_ptr(), out_w.data_ptr(),
                               out_src.data_ptr(), pos_map.data_ptr(), row_cnt.data_ptr(),
                               total.data_ptr(), disp_round.data_ptr(), n, rank, world, gpn, T, H * 2,
                               0, K, LE, 0, post_descs.data_ptr(), blocks_per_src(n),
                               row_list.data_ptr(), row_ready.data_ptr(), 0, 0, 0, 0, T, 1,
                               pack_cnt.data_ptr(), rail_send_ll.data_ptr(), rail_recv_ll.data_ptr(),
                               rail_sig.data_ptr(), unpack_cnt.data_ptr())
            torch.cuda.synchronize()
            st = int(total[0])
            s_rows = (out_x[:st].cpu(), out_ids[:st].cpu(), out_w[:st].cpu())
            comb_in[:st] = fake_moe(*s_rows).cuda()
            torch.cuda.synchronize()
            dist.barrier()
            comb_kernel.launch((n_nodes * T,), (1024,), 0, stream(), send_tab.data_ptr(),
                               rail_recv.data_ptr(), send_flag.data_ptr(), rail_flag.data_ptr(),
                               pos_map.data_ptr(), comb_in.data_ptr(), ready_flag.data_ptr(),
                               comb_send.data_ptr(), comb_recv.data_ptr(), comb_flag.data_ptr(),
                               out.data_ptr(), send_cnt.data_ptr(), comb_round.data_ptr(), rank,
                               world, gpn, T, H, K, LE, 0, post_descs.data_ptr(), H * 2, 0, 0, 0, 0,
                               T, 1)
            torch.cuda.synchronize()
            s_final = out[:n].cpu().clone()
            refresh_descs()

            # --- compare
            stats["rounds"] += 1
            if mt != st:
                stats["total_mismatch"] += 1
            mk, sk = keyed(m_rows[0], m_rows[1]), keyed(s_rows[0], s_rows[1])
            if set(mk) != set(sk):
                stats["dispatch_mismatch"] += 1
            else:
                for key, mi in mk.items():
                    if not torch.equal(m_rows[2][mi], s_rows[2][sk[key]]):
                        stats["dispatch_mismatch"] += 1
                        break
            diff = (m_final.float() - s_final.float()).abs()
            stats["combine_max_abs"] = max(stats["combine_max_abs"], diff.max().item())
            stats["combine_rows"] += n
            stats["combine_bit_equal_rows"] += int(
                (m_final.view(torch.int16) == s_final.view(torch.int16)).all(dim=1).sum())
        allst = [None] * world
        dist.all_gather_object(allst, stats)
        if rank == 0:
            agg = {k: (max(s[k] for s in allst) if k == "combine_max_abs" else sum(s[k] for s in allst))
                   for k in stats}
            print(f"vs v1ll tokens={n:<3} rounds={agg['rounds'] // world} "
                  f"total_recv mismatches={agg['total_mismatch']} "
                  f"dispatch row/weight/index mismatches={agg['dispatch_mismatch']} "
                  f"combine bit-equal rows={agg['combine_bit_equal_rows']}/{agg['combine_rows']} "
                  f"combine max |diff|={agg['combine_max_abs']:.6f}", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
