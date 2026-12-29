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
"""GPU-free EP dispatch/combine (MORI_EP_SIM_ENABLE=1) on a simulated HIP runtime with 4 devices:
MORI_EP_SIM_RUNTIME_LIB=<runtime.so> pytest -k test_runtime, or
LD_PRELOAD=<runtime.so> python3 test_dispatch_combine_sim.py --runtime [--graph] [--v2]
"""
import json
import os
import socket
import subprocess
import sys
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mori.ops.dispatch_combine import EpDispatchCombineConfig, EpDispatchCombineOp

TOPK = 4
# Layer 0 uniform, layer 1 skewed with expert 0 (on rank 0) the hottest.
ROUTING = "- alpha: 0\n- alpha: 2\n"


def test_needs_a_simulated_runtime(monkeypatch):
    from mori import cpp
    from mori.ops.dispatch_combine import ep_sim_active

    if cpp.ep_sim_runtime_available():
        pytest.skip("a simulated runtime is loaded")
    monkeypatch.setenv("MORI_EP_SIM_ENABLE", "1")
    with pytest.raises(RuntimeError, match="simulated HIP runtime"):
        ep_sim_active()  # the first step of building an op


def test_stats_without_a_runtime():
    from mori import cpp

    if cpp.ep_sim_runtime_available():
        pytest.skip("a simulated runtime is loaded")
    assert '"ops":[]' in cpp.ep_sim_stats()


@pytest.mark.parametrize(
    "quant_type, tokens, scales",
    [
        ("fp8_blockwise_1x32", 4096, 4096 // 32),  # an E8M0 byte per group
        ("fp8_blockwise_1x128", 4096, 4096 // 128 * 4),  # an f32 per block
        ("none", 2 * 4096, 0),
    ],
)
def test_row_bytes_are_those_of_the_wire(quant_type, tokens, scales):
    from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig as Config

    cfg = Config(
        rank=0,
        world_size=2,
        hidden_dim=4096,
        max_num_inp_token_per_rank=64,
        num_experts_per_rank=8,
        num_experts_per_token=TOPK,
        data_type=torch.bfloat16,
        combine_mode="scatter",
        quant_type=quant_type,
        kernel_backend="flydsl",
    )
    assert cfg.combine_wire_nbytes == tokens + scales + TOPK * 4
    assert cfg.dispatch_wire_nbytes == 2 * 4096 + TOPK * 8 + 4


def test_runtime():
    lib = os.environ.get("MORI_EP_SIM_RUNTIME_LIB")
    if not lib:
        pytest.skip("MORI_EP_SIM_RUNTIME_LIB not set")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MORI_EP_SIM")}
    for extra in ([], ["--graph"], ["--v2"], ["--v2", "--graph"]):
        r = subprocess.run(
            [sys.executable, __file__, "--runtime"] + extra,
            env=dict(env, LD_PRELOAD=lib),
            capture_output=True,
            text=True,
            timeout=1200,
        )
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


RT_WORLD, RT_EPR, RT_MAX_TOK, RT_HIDDEN = 4, 8, 64, 512


def _rt_op(rank, version, cap=0):
    if version == 1:
        import mori

        mori.shmem.shmem_torch_process_group_init("default")
        return EpDispatchCombineOp(
            EpDispatchCombineConfig(
                data_type=torch.bfloat16,
                rank=rank,
                world_size=RT_WORLD,
                hidden_dim=RT_HIDDEN,
                scale_dim=0,
                scale_type_size=4,
                max_token_type_size=2,
                max_num_inp_token_per_rank=RT_MAX_TOK,
                num_experts_per_rank=RT_EPR,
                num_experts_per_token=TOPK,
                gpu_per_node=RT_WORLD,
                max_total_recv_tokens=cap,
            )
        )
    from mori.cco import Communicator
    from mori.ops import dispatch_combine_v2 as v2

    uid = [Communicator.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    comm = Communicator.init(RT_WORLD, rank, uid[0], per_rank_vmm=1 << 30)
    op = v2.EpDispatchCombineOp(
        v2.EpDispatchCombineConfig(
            rank=rank,
            world_size=RT_WORLD,
            hidden_dim=RT_HIDDEN,
            max_num_inp_token_per_rank=RT_MAX_TOK,
            num_experts_per_rank=RT_EPR,
            num_experts_per_token=TOPK,
            data_type=torch.bfloat16,
            combine_mode="gather",
            max_total_recv_tokens=cap,
        ),
        comm,
    )
    comm.barrier()
    return op


def _rt_handles(op, version, inputs, expect):
    """Dispatch A, dispatch B, then the combines by their routing handles: no launch fails,
    and A's handle keeps its count."""

    def errors():
        ops = json.loads(op_stats())["ops"]
        return [o["dispatch"]["error"] + o["combine"]["error"] for o in ops]

    from mori.cpp import ep_sim_stats as op_stats

    before = errors()
    kept = []
    for n in (RT_MAX_TOK, 5):
        x, w, idx = inputs(n)
        if version == 1:
            out = op.dispatch(
                x, w, None, idx, call_local_expert_count=True, return_routing=True
            )
            lec = op.local_expert_count.cpu().tolist()
            hits = out[3][: int(out[4].item())].cpu() - op.config.rank * RT_EPR
            want = [int((hits == e).sum()) for e in range(RT_EPR)]
            expect("handle lec", lec == want)
        else:
            out = op.dispatch(x, w, None, idx, return_routing=True, snapshot=True)
        kept.append((out, idx, int(out[4].item())))
    for out, idx, count in kept:
        if version == 1:
            op.combine(out[0], None, idx, routing=out[5])
        else:
            y = op.combine_in_view()[: out[0].shape[0]]
            op.combine(y, None, out[3], routing=out[5])
        torch.cuda.synchronize()
        expect("handle count", int(out[5].total_recv_token_num.item()) == count)
    expect("handles launch", errors() == before)


def _rt_rank(rank, port, graph, version):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        MORI_EP_SIM_ENABLE="1",
    )
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=RT_WORLD)
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    import mori
    from mori.tensor_utils import from_gpu_ptr

    op = _rt_op(rank, version)
    dev = torch.device("cuda", rank)
    gen = torch.Generator().manual_seed(rank)
    fails = []

    def expect(name, ok):
        if not ok:
            fails.append(name)

    def check(tag, out, idx, eager):
        """Every output against the routing all ranks drew (into their top-k buffers)."""
        mine = idx.cpu().tolist()
        expect(
            f"{tag} drawn routing",
            all(
                len(set(r)) == TOPK and 0 <= min(r) <= max(r) < RT_WORLD * RT_EPR
                for r in mine
            ),
        )
        routing = [None] * RT_WORLD
        dist.all_gather_object(routing, mine)
        rows = [
            r for ids in routing for r in ids if any(e // RT_EPR == rank for e in r)
        ]
        src = [
            (j, t)
            for j, ids in enumerate(routing)
            for t, r in enumerate(ids)
            if any(e // RT_EPR == rank for e in r)
        ]
        expect(f"{tag} out_indices", out[3][: len(rows)].cpu().tolist() == rows)
        if version == 1:
            lec = [sum(r.count(rank * RT_EPR + i) for r in rows) for i in range(RT_EPR)]
            expect(f"{tag} lec", op.local_expert_count.cpu().tolist() == lec)
        if eager:  # (a v1 graph's combine has reset total_recv)
            expect(f"{tag} total_recv", int(out[4].item()) == len(rows))
            if version == 1:
                ptr, n = mori.cpp.get_dispatch_src_token_pos(op._handle)
                stride = op.max_num_tokens_to_send()
            else:
                ptr, n = op.arena.local_ptr(op._region("recv_to_src_token")), len(rows)
                stride = RT_MAX_TOK
            flat = from_gpu_ptr(ptr, (max(n, 1),), torch.int32)[:n].cpu().tolist()
            expect(f"{tag} src map", [(f // stride, f % stride) for f in flat] == src)
        return mine

    def dispatch(x, w, idx):
        if version == 1:
            return op.dispatch(x, w, None, idx, call_local_expert_count=True)
        return op.dispatch(x, w, None, idx, return_routing=True)

    def combine(out, idx):
        if version == 1:
            return op.combine(out[0], None, idx)
        x = op.combine_in_view()[: out[0].shape[0]]
        return op.combine(x, None, out[3], routing=out[5])

    def inputs(n):
        return (
            torch.empty(n, RT_HIDDEN, dtype=torch.bfloat16, device=dev),
            torch.ones(n, TOPK, dtype=torch.float32, device=dev),
            torch.zeros(n, TOPK, dtype=torch.int32, device=dev),
        )

    for it in range(3):
        n = (
            0
            if (rank == 1 and it == 1)
            else int(torch.randint(1, RT_MAX_TOK + 1, (1,), generator=gen))
        )
        x, w, idx = inputs(n)
        if rank == 0 and it == 2:
            time.sleep(1.0)
        t0 = time.perf_counter()
        out = dispatch(x, w, idx)
        if rank != 0 and it == 2:  # rank 0 is late: launches do not wait for it
            expect("no wait at launch", time.perf_counter() - t0 < 0.2)
        check(f"eager{it}", out, idx, eager=True)
        combine(out, idx)
        torch.cuda.synchronize()
        if version == 1:
            expect(f"eager{it} combine resets total_recv", int(out[4].item()) == 0)

    # MORI_EP_SIM_ROUTING = ROUTING: dispatch calls cycle through its layers
    for layer in (1, 0):
        x, w, idx = inputs(RT_MAX_TOK)
        out = dispatch(x, w, idx)
        recv = [None] * RT_WORLD
        dist.all_gather_object(recv, int(out[4].item()))
        if layer:  # expert 0's rank is hot
            expect("skewed layer", recv[0] > 1.5 * max(recv[1:]))
        else:
            expect("uniform layer", max(recv) < 1.3 * min(recv))
        combine(out, idx)

    if not graph:
        _rt_handles(op, version, inputs, expect)
    if graph:
        x, w, idx = inputs(16)
        g, s = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        with torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                out = dispatch(x, w, idx)
                combine(out, idx)
        drawn = []
        for r in range(3):
            g.replay()
            torch.cuda.synchronize()
            drawn.append(check(f"replay{r}", out, idx, eager=False))
        expect("each replay draws new routing", drawn[0] != drawn[1] != drawn[2])
    elif version == 2:
        # a receive cap below what every rank is asked to take
        op, cap = _rt_op(rank, version, RT_MAX_TOK), RT_MAX_TOK
        x, w, idx = inputs(RT_MAX_TOK)
        out = dispatch(x, w, idx)
        routing = [None] * RT_WORLD
        dist.all_gather_object(routing, idx.cpu().tolist())
        rows = [
            r for ids in routing for r in ids if any(e // RT_EPR == rank for e in r)
        ]
        expect("capped total_recv", int(out[4].item()) == min(len(rows), cap))
        expect("capped rows", out[3][:cap].cpu().tolist() == rows[:cap])
        combine(out, idx)
        torch.cuda.synchronize()

        # an op of the ranks 0 and 2 only
        if rank in (0, 2):
            from mori.cco import Communicator
            from mori.ops import dispatch_combine_v2 as v2

            uid = [Communicator.get_unique_id() if rank == 0 else None]
        group = dist.new_group([0, 2])
        if rank in (0, 2):
            dist.broadcast_object_list(uid, src=0, group=group)
            comm = Communicator.init(2, rank // 2, uid[0], per_rank_vmm=1 << 30)
            cfg = v2.EpDispatchCombineConfig(
                rank=rank // 2,
                world_size=2,
                hidden_dim=RT_HIDDEN,
                max_num_inp_token_per_rank=RT_MAX_TOK,
                num_experts_per_rank=RT_EPR,
                num_experts_per_token=TOPK,
                data_type=torch.bfloat16,
            )
            pair = v2.EpDispatchCombineOp(cfg, comm)
            out = pair.dispatch(x, w, None, idx, return_routing=True)
            expect("two ranks", 0 < int(out[4].item()) <= 2 * RT_MAX_TOK)
    dist.barrier()
    dist.destroy_process_group()
    assert not fails, fails


if __name__ == "__main__" and "--runtime" in sys.argv:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with open(f"/tmp/ep_sim_routing.{os.getpid()}.yaml", "w") as f:
        f.write(ROUTING)
    os.environ["MORI_EP_SIM_ROUTING"] = f.name
    args = (port, "--graph" in sys.argv, 2 if "--v2" in sys.argv else 1)
    mp.spawn(_rt_rank, args=args, nprocs=RT_WORLD)
    print("runtime mode OK")
