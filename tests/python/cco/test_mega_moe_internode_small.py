#!/usr/bin/env python3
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
"""Regime D of the internode MegaMoE op (``mori.ops.mega_moe.internode.small.SmallNode``) on 2 nodes x 8 MI355X
(gfx950, ionic rails).

Run on both nodes (16 ranks):

    torchrun --nnodes 2 --nproc-per-node 8 --node-rank <0|1> --master-addr <host> --master-port <port> \\
        tests/python/cco/test_mega_moe_internode_small.py --network flash --t 1,4,16,32,64,128,256,512

Per T (the same on every rank): two eager calls (the first sets the rows up) must agree bit for bit, a CUDA graph
of the call must reproduce them on its first replay and after the timed replays; prints one ``RESULT`` line (rank
0) with every rank's verdicts, the output digests and the graph-replay mean (us). ``--dump DIR``: each rank's
output of the first eager call. Weights are random MX fp4 bytes (scales 2^-7 .. 2^-2), inputs random: both from
seeded generators, so another implementation run with the same helpers sees the same bytes.

Under pytest (one process) the test skips: it needs the 16 ranks.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

# hidden, inter, experts, topk
SHAPES = {
    "flash": (5120, 2304, 384, 6),
    "v4_pro": (7168, 3072, 384, 6),
    "m3": (6144, 3072, 128, 4),
    "k3": (3584, 3072, 896, 16),
}
M_MAX = {"flash": 1536, "v4_pro": 1024, "m3": 1024, "k3": 512}
T_LIST = (1, 4, 16, 32, 64, 128, 256, 512)
WORLD = 16


def make_weights(network: str, rank: int, seed: int, device) -> tuple:
    """Rank ``rank``'s experts as uint8 bytes: (w1 [e, 2 I, H / 2], w1 scales [e 2 I, H / 32], w2 [e, H, I / 2], w2
    scales [e H, I / 32])."""
    H, inter, E, _ = SHAPES[network]
    e = E // WORLD
    g = torch.Generator(device=device).manual_seed(seed * 7919 + 1000 + rank)

    def rnd(shape, lo, hi):
        return torch.randint(
            lo, hi, shape, generator=g, dtype=torch.uint8, device=device
        )

    return (
        rnd((e, 2 * inter, H // 2), 0, 256),
        rnd((e * 2 * inter, H // 32), 120, 126),
        rnd((e, H, inter // 2), 0, 256),
        rnd((e * H, inter // 32), 120, 126),
    )


def make_inputs(network: str, T: int, rank: int, seed: int, device) -> tuple:
    """Rank ``rank``'s T rows: x bf16 [T, H], softmax weights fp32 [T, K], distinct random global expert ids int32."""
    H, _, E, K = SHAPES[network]
    g = torch.Generator(device=device).manual_seed(
        seed * 7919 + 17 * T + 101 * rank + 5
    )
    x = torch.randn((T, H), generator=g, device=device).bfloat16()
    ids = (
        torch.rand((T, E), generator=g, device=device)
        .argsort(dim=1)[:, :K]
        .to(torch.int32)
        .contiguous()
    )
    wts = torch.softmax(torch.randn((T, K), generator=g, device=device), dim=1)
    return x.contiguous(), wts.contiguous(), ids


def bits_eq(a, b) -> bool:
    return a.shape == b.shape and bool(
        torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
    )


def digest(y) -> int:
    """A position-weighted sum of the output's bits."""
    w = torch.arange(y.numel(), device=y.device) % 65521 + 1
    return int((y.contiguous().view(torch.int16).flatten().to(torch.int64) * w).sum())


def run_point(call, T: int, barrier, gather, iters: int = 200) -> tuple:
    """Eager twice, then a CUDA graph of ``call`` (replayed once, ``iters`` timed, checked again). ``gather(list)``
    returns every rank's list. Returns (first eager output, record)."""
    y1 = call().clone()
    torch.cuda.synchronize()
    y2 = call().clone()
    torch.cuda.synchronize()
    eager_eq = bits_eq(y1, y2)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            call()
    s.synchronize()
    barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        out = call()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    graph_eq = bits_eq(out, y1)
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    barrier()
    b, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    v = []
    for _ in range(iters):
        b.record()
        g.replay()
        e.record()
        e.synchronize()
        v.append(b.elapsed_time(e) * 1000.0)
    barrier()
    stable = bits_eq(out, y1)
    del g
    tail = v[20:]
    mine = [float(eager_eq), float(graph_eq), float(stable), sum(tail) / len(tail)]
    allr = gather(mine + [float(digest(y1))])
    rec = dict(
        T=T,
        eager_eq=int(sum(r[0] for r in allr)),
        graph_eq=int(sum(r[1] for r in allr)),
        stable=int(sum(r[2] for r in allr)),
        mean_us=round(sum(r[3] for r in allr) / len(allr), 1),
        rank_max_us=round(max(r[3] for r in allr), 1),
        digests=[int(r[4]) for r in allr],
    )
    return y1, rec


def _bcast(obj, src, group=None):
    import torch.distributed as dist

    box = [obj]
    dist.broadcast_object_list(box, src=src, group=group)
    return box[0]


def main(argv=None) -> int:
    import torch.distributed as dist

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--network", choices=sorted(SHAPES), default="flash")
    ap.add_argument("--t", default=",".join(map(str, T_LIST)))
    ap.add_argument(
        "--m-max", type=int, default=0, help="0: 512 for flash / m3, 256 else"
    )
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--dump", default="")
    ap.add_argument("--arm", default="B")
    a = ap.parse_args(argv)
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("gloo")
    grank, world = dist.get_rank(), dist.get_world_size()
    if world != WORLD or int(os.environ.get("LOCAL_WORLD_SIZE", 8)) != 8:
        raise SystemExit("needs 2 nodes x 8 ranks")
    node = grank // 8
    groups = [dist.new_group(list(range(8 * i, 8 * i + 8))) for i in range(2)]

    from mori.cco import Communicator, UniqueId
    from mori.ops.mega_moe.internode import small as S
    from mori.ops.mega_moe.weights import MegaMoeWeights

    net, m_max = a.network, a.m_max or M_MAX[a.network]
    ts = [t for t in (int(v) for v in a.t.split(",") if v) if t <= m_max]

    def gather(vals):
        t = torch.tensor(vals, dtype=torch.float64)
        out = [torch.empty_like(t) for _ in range(world)]
        dist.all_gather(out, t)
        return [u.tolist() for u in out]

    uid_r = _bcast(bytes(Communicator.get_unique_id()) if grank == 0 else None, 0)
    uid_n = _bcast(
        bytes(Communicator.get_unique_id()) if local == 0 else None,
        8 * node,
        groups[node],
    )
    node_comm = Communicator.init(
        8, local, UniqueId.from_bytes(uid_n), per_rank_vmm=S.node_vmm_bytes(net, m_max)
    )
    rail_comm = Communicator.init(
        WORLD,
        grank,
        UniqueId.from_bytes(uid_r),
        per_rank_vmm=S.rail_vmm_bytes(net, m_max),
    )
    W = MegaMoeWeights.from_aiter(*make_weights(net, grank, a.seed, dev))
    d = S.SmallNode(node_comm, rail_comm, network=net, m_max=m_max, weights=W)
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
    bad = 0
    for T in ts:
        x, wts, ids = make_inputs(net, T, grank, a.seed, dev)
        y, rec = run_point(lambda: d(x, wts, ids), T, dist.barrier, gather, a.iters)
        if a.dump:
            torch.save(y.cpu(), f"{a.dump}/{a.arm}_{net}_T{T}_r{grank}.pt")
        rec = dict(arm=a.arm, net=net, m_max=m_max, **rec)
        ok = rec["eager_eq"] == rec["graph_eq"] == rec["stable"] == WORLD
        bad += not ok
        if grank == 0:
            print("RESULT " + json.dumps(rec), flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    d.close()
    rail_comm.destroy()
    node_comm.destroy()
    dist.barrier()
    dist.destroy_process_group()
    if grank == 0:
        print(f"CHECK {net} {'PASS' if not bad else f'FAIL {bad}'}", flush=True)
    return 1 if bad else 0


def test_internode_small():
    import pytest

    if int(os.environ.get("WORLD_SIZE", 1)) != WORLD:
        pytest.skip("2 nodes x 8 ranks under torchrun")
    assert main([]) == 0


if __name__ == "__main__":
    raise SystemExit(main())
