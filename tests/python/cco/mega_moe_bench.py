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
"""Times ``MegaMoeOp`` on one node (torchrun, one process a GPU).

``--arms "name:kw=value,...;name2:..."``: one ``MegaMoeOp`` an arm, built with those constructor keywords (Python literals)
on top of the ``--net``'s shape and activation; all arms share the weights and the inputs. With ``--shared`` every arm
fuses the net's shared expert.

A result is one layer's time: a CUDA graph of ``--chain`` calls, each on its own copy of the weights, so the launch skew
between ranks lands on the first call only. A replay copies the next of N_SETS input sets in, synchronizes, writes
``--flush-mb`` MiB and runs the graph. A round takes each rank's median of ``--replays`` and keeps the slowest rank's; the
arms alternate in order over ``--rounds``, and the result is the median round (``RESULT {json}``, then a table).
"""

from __future__ import annotations

import argparse
import ast
import json

import torch
import torch.distributed as dist

import mega_moe_op_worker as worker
from mori.cco import Communicator
from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights

#: input sets the timed replays rotate through
N_SETS = 8


def log(*a):
    if dist.get_rank() == 0:
        print(*a, flush=True)


def expert_weights(net, rank, world, shared):
    """This rank's random MX fp4 experts, with the packed shared expert ``shared``."""
    H, inter = net["hidden"], net["inter"]
    g = torch.Generator(device="cuda").manual_seed(1000 + rank)
    parts = []
    for _ in range(net["experts"] // world):
        w1 = torch.randn((2 * inter, H), device="cuda", generator=g) * H**-0.25
        w2 = torch.randn((H, inter), device="cuda", generator=g) * inter**-0.25
        parts.append((*worker.mx_fp4(w1)[:2], *worker.mx_fp4(w2)[:2]))
    q1, s1, q2, s2 = zip(*parts)
    return preshuffle_weights(torch.stack(q1), torch.cat(s1), torch.stack(q2), torch.cat(s2), shared=shared)  # fmt: skip


def clone(w):
    """A device copy of a weights tuple."""
    if isinstance(w, tuple):
        return type(w)(*(clone(t) for t in w))
    return w.clone() if torch.is_tensor(w) else w


def inputs(net, T, routing, rank, salt, shared_hidden=0):
    """``[x, topk_weights, topk_ids]`` of ``T`` tokens, and ``shared_x`` with ``shared_hidden``. ``uniform``: distinct random
    experts; ``zipf``: zipf(1.0) over the experts, the hot order the same on every rank and another one for each ``salt``.
    """
    E, K = net["experts"], net["topk"]
    g = torch.Generator(device="cuda").manual_seed(7919 * salt + rank)
    x = torch.randn((T, net["hidden"]), device="cuda", generator=g).bfloat16()
    scores = torch.rand((T, E), device="cuda", generator=g).clamp_min(1e-20)
    if routing == "zipf":
        order = torch.randperm(E, generator=torch.Generator().manual_seed(salt))
        # Gumbel top-k: K draws without replacement, p(e) ~ 1 / (1 + order[e])
        scores = -torch.log1p(order.cuda().float()) - torch.log(-torch.log(scores))
    ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :K]
    w = torch.randn((T, K), device="cuda", generator=g).softmax(-1)
    out = [x, w.contiguous(), ids.to(torch.int32).contiguous()]
    if shared_hidden:
        shape = (T, shared_hidden)
        out.append(torch.randn(shape, device="cuda", generator=g).bfloat16())
    return out


def parse_arms(spec):
    """``name:k=v,...;...`` -> {name: {k: literal}}."""
    arms = {}
    for part in filter(None, spec.split(";")):
        name, _, rest = part.partition(":")
        kw = arms[name.strip()] = {}
        for item in filter(None, rest.split(",")):
            k, _, v = item.partition("=")
            try:
                kw[k.strip()] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                kw[k.strip()] = v.strip()
    return arms


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--net", choices=("m3", "flash", "v4_pro", "k3"), default="m3")
    p.add_argument("--m-max", type=int, default=16384)
    p.add_argument("--tokens", default="1,16,64,256,512,1024,4096,16384")
    p.add_argument("--uneven", default="", help="';'-separated token counts, one a rank each")  # fmt: skip
    p.add_argument("--routing", choices=("uniform", "zipf"), default="uniform")
    p.add_argument("--arms", default="op:")
    p.add_argument("--shared", action="store_true", help="fuse the shared expert")
    p.add_argument("--shared-fmt", choices=("mxfp4",), help="MiniMax M3's MXFP4 checkpoint")  # fmt: skip
    p.add_argument("--chain", type=int, default=8, help="layer calls a graph")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--replays", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3, help="untimed replays an arm")
    p.add_argument("--flush-mb", type=int, default=0, help="MiB written before a replay")  # fmt: skip
    args = p.parse_args()
    rank, world, uid = worker.setup()
    net = worker.use(args.net)
    base, shared = worker.op_args(net), None
    if args.shared:
        two = args.net == "k3"
        base.update(worker.K3_SH2 if two else dict(shared_inter=net["shared_inter"]))
        fmt = args.shared_fmt or worker.SH_NET_FMT.get(args.net)
        shared = (worker.SharedExpert2() if two else worker.SharedExpert(fmt=fmt)).packed  # fmt: skip
    arms = {n: {**base, "m_max": args.m_max, **kw} for n, kw in parse_arms(args.arms).items()}  # fmt: skip
    # what vmm_bytes_for does not take
    act = {"act", "swiglu_limit", "swiglu_alpha", "situ_beta", "situ_linear_beta"}
    vmm = sum(
        MegaMoeOp.vmm_bytes_for(world, **{k: v for k, v in kw.items() if k not in act})
        for kw in arms.values()
    )
    w = expert_weights(net, rank, world, shared)
    layers = [w] + [clone(w) for _ in range(args.chain - 1)]
    cases = [[int(t)] * world for t in filter(None, args.tokens.split(","))]
    cases += [[int(t) for t in u.split(",")] for u in filter(None, args.uneven.split(";"))]  # fmt: skip
    flush = torch.empty(args.flush_mb << 20, dtype=torch.uint8, device="cuda")
    e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    table, wide = {}, base.get("shared_hidden", 0)
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        ops = {n: MegaMoeOp(comm, **kw) for n, kw in arms.items()}
        for ci, ts in enumerate(cases):
            assert len(ts) == world, f"{ts}: one token count a rank"
            sets = [
                inputs(net, ts[rank], args.routing, rank, 100 * ci + i, wide)
                for i in range(N_SETS)
            ]
            live = [t.clone() for t in sets[0]]
            sx = dict(shared_x=live[3]) if wide else {}
            graphs = {}
            for name, op in ops.items():
                # compiles this case's kernel: a capture cannot
                op(*live[:3], expert_weights=w, max_tokens=max(ts), **sx)
                graphs[name] = torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                dist.barrier()
                with torch.cuda.graph(graphs[name]):
                    for layer in layers:
                        op(*live[:3], expert_weights=layer, max_tokens=max(ts), **sx)

            def replay(name, n):
                out = []
                for k in range(n):
                    for t, v in zip(live, sets[k % N_SETS]):
                        t.copy_(v)
                    flush.fill_(k & 255)
                    torch.cuda.synchronize()
                    dist.barrier()
                    e0.record()
                    graphs[name].replay()
                    e1.record()
                    torch.cuda.synchronize()
                    out.append(e0.elapsed_time(e1) * 1000 / args.chain)
                return sorted(out)[n // 2] if n else 0.0

            for name in ops:
                replay(name, args.warmup)
            rounds = {n: [] for n in ops}
            for r in range(args.rounds):
                mine = {n: replay(n, args.replays) for n in (list(ops)[::-1] if r % 2 else ops)}  # fmt: skip
                every = [None] * world
                dist.all_gather_object(every, mine)
                for n in ops:
                    rounds[n].append(max(m[n] for m in every))
            label = str(ts[0]) if len(set(ts)) == 1 else "/".join(map(str, ts))
            for n, v in rounds.items():
                v.sort()
                us = table.setdefault(label, {})[n] = round(v[len(v) // 2], 1)
                rec = dict(arm=n, net=args.net, T=label, routing=args.routing, us=us)
                log("RESULT " + json.dumps(dict(rec, min=v[0], max=v[-1])))
                if rank == 0 and len(ops) == 1 and len(set(ts)) == 1:
                    fmt = args.shared and (
                        args.shared_fmt or ("bf16" if wide else "fp8")
                    )
                    worker.record_layer(args.net, fmt, str(world), label, us)
        torch.cuda.synchronize()
        dist.barrier()
        for op in ops.values():
            op.close()
    log(f"\n{'T':>12} " + " ".join(f"{n:>12}" for n in arms) + "   us a layer")
    for label, row in table.items():
        log(f"{label:>12} " + " ".join(f"{row[n]:>12}" for n in arms))


if __name__ == "__main__":
    main()
