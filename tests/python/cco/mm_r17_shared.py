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
"""Round 17 S (test only): MegaMoeOp(shared_inter=) on the small path against ATOM's dense shared expert.

torchrun --nproc_per_node=8 tests/python/cco/mm_r17_shared.py --part check|ab [--tokens 1,88,...]

check: a routed-only op R and a shared op S (same routed weights, m_max 512 -> small cap 512, --hint). Per case,
expected = bf16(f32(R's output) + f32(ATOM's dense shared expert)) (mm_atom_ref: ATOM's Triton quant / swigluoai,
AITER's 1x32 MXFP8 GEMMs; the framework's routed.add_(shared)); S's output is compared bit for bit (and by relL2,
worst element in BF16 ulps). Cases: eager per T; T lists that differ per rank (T = 0 ranks); a late rank (sleep
before its call); back-to-back graph replays with fresh inputs per replay.
ab: arm "d" = R + the ATOM dense chain + add, arm "s" = S, one CUDA graph each, rounds interleaved in both orders
(d s / s d); a round = the slowest rank's median of the replays.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mega_moe_bench as mb  # noqa: E402
import mm_atom_ref as ar  # noqa: E402

from mori.cco import Communicator, UniqueId  # noqa: E402
from mori.ops.mega_moe import MegaMoeOp, preshuffle_shared_weights  # noqa: E402


def log(rank, *a):
    if rank == 0:
        print(*a, flush=True)


def ulps(a, b):
    """Max distance in BF16 ulps (ordered int16) between two BF16 tensors."""
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return int((ia - ib).abs().max().item()) if a.numel() else 0


def compare(out, exp):
    """(mismatching elements, rows with one, max ulps, relL2)."""
    if out.numel() == 0:
        return 0, 0, 0, 0.0
    ne = out.view(torch.int16) != exp.view(torch.int16)
    rel = float(
        (out.float() - exp.float()).norm() / exp.float().norm().clamp_min(1e-30)
    )
    return int(ne.sum()), int(ne.any(-1).sum()), ulps(out, exp), rel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("check", "ab"), required=True)
    p.add_argument("--tokens", default="1,4,16,33,64,88,96,128,160,180,192,216,256,512")
    p.add_argument("--m-max", type=int, default=512)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--replays", type=int, default=30)
    p.add_argument(
        "--env",
        default="",
        help="k=v;... set while S is built (MM_SH_TILE, MM_SH_KSPLIT)",
    )
    p.add_argument(
        "--env2",
        default="",
        help="ab: a second shared op S2 built with these k=v;... (arm t, timed with r d s)",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="1: op.warmup() both ops first (compiles every variant)",
    )
    p.add_argument("--cases", default="eager,uneven,late,graph")
    args = p.parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    uid = UniqueId.from_bytes(payload[0])
    net = dict(mb.NETS["m3"], shared_inter=3072)
    model = mb.Model(net, rank, world, seed=0)
    sh = model.shared
    sw = preshuffle_shared_weights(
        sh["ws1"], sh["ws1_scale"], sh["ws2"], sh["ws2_scale"]
    )
    kw = dict(
        experts=net["experts"],
        topk=net["topk"],
        hidden=net["hidden"],
        inter=net["inter"],
        m_max=args.m_max,
        swiglu_limit=net["swiglu_limit"],
        act=net["act"],
        swiglu_alpha=net["swiglu_alpha"],
    )
    vmm = (3 if args.env2 else 2) * MegaMoeOp.vmm_bytes_for(
        world,
        experts=net["experts"],
        topk=net["topk"],
        hidden=net["hidden"],
        m_max=args.m_max,
        shared_inter=3072,
    ) + (256 << 20)
    env = dict(kv.split("=", 1) for kv in args.env.split(";") if kv.strip())
    hint = min(args.m_max, 512)

    def dense(x):
        return ar.shared_expert(
            x,
            sw.w1,
            sw.w1_scale,
            sw.w2,
            sw.w2_scale,
            alpha=net["swiglu_alpha"],
            beta=1.0,
            limit=net["swiglu_limit"],
        )

    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        t0 = time.time()
        op_r = MegaMoeOp(comm, expert_weights=model.packed, **kw)
        with mb.env_set(env):
            op_s = MegaMoeOp(
                comm, expert_weights=model.packed_shared, shared_inter=3072, **kw
            )
            if args.warmup:
                op_s.warmup()
        op_t = None
        if args.env2:
            env2 = dict(kv.split("=", 1) for kv in args.env2.split(";") if kv.strip())
            with mb.env_set(env2):
                op_t = MegaMoeOp(
                    comm, expert_weights=model.packed_shared, shared_inter=3072, **kw
                )
        if args.warmup:
            op_r.warmup()
        log(
            rank,
            f"ops built + warm in {time.time() - t0:.1f}s; S small cap {op_s._small_cap}",
        )
        tokens = [int(v) for v in args.tokens.split(",")]
        if args.part == "check":
            run_check(args, rank, world, net, model, op_r, op_s, dense, tokens, hint)
        else:
            run_ab(args, rank, world, net, op_r, op_s, model, dense, tokens, hint, op_t)
        torch.cuda.synchronize()
        comm.barrier()
        if op_t is not None:
            op_t.close()
        op_s.close()
        op_r.close()
    dist.barrier()


def run_check(args, rank, world, net, model, op_r, op_s, dense, tokens, hint):
    bad = 0

    def report(label, T, res):
        nonlocal bad
        gat = [None] * world
        dist.all_gather_object(gat, (T, res))
        worst = max(gat, key=lambda g: (g[1][0], g[1][3]))
        ok = all(g[1][0] == 0 for g in gat)
        bad += not ok
        tot = sum(g[1][0] for g in gat)
        log(
            rank,
            f"CHECK {label} T={T}: {'EXACT' if ok else 'DIFF'} mismatches(all ranks)={tot} "
            f"worst rank T={worst[0]} rows={worst[1][1]} max_ulps={worst[1][2]} relL2={worst[1][3]:.2e}",
        )

    cases = set(args.cases.split(","))
    # 1. eager, every rank the same T, fresh inputs per call
    for i, T in enumerate(tokens if "eager" in cases else ()):
        ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 100 + i)
        r = op_r(x, wts, ids, max_tokens=hint).clone()
        s = op_s(x, wts, ids, max_tokens=hint).clone()
        exp = (r.float() + dense(x).float()).bfloat16() if T else r
        torch.cuda.synchronize()
        report("eager", T, compare(s, exp))
    # 2. per-rank T (some ranks T = 0)
    for j, base in enumerate((0, 37, 200) if "uneven" in cases else ()):
        T = [
            base * ((rank + j) % 3 != 0) + (rank * 7) % 23 * (base > 0)
            for rank in range(world)
        ][rank]
        ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 300 + j)
        r = op_r(x, wts, ids, max_tokens=hint).clone()
        s = op_s(x, wts, ids, max_tokens=hint).clone()
        exp = (r.float() + dense(x).float()).bfloat16() if T else r
        torch.cuda.synchronize()
        report(f"uneven{j}", T, compare(s, exp))
    # 3. a late rank
    for T in (16, 128) if "late" in cases else ():
        ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 400 + T)
        r = op_r(x, wts, ids, max_tokens=hint).clone()
        torch.cuda.synchronize()
        dist.barrier()
        if rank == world - 1:
            time.sleep(0.2)
        s = op_s(x, wts, ids, max_tokens=hint).clone()
        exp = (r.float() + dense(x).float()).bfloat16()
        torch.cuda.synchronize()
        report("late_rank", T, compare(s, exp))
    # 4. graph: back-to-back replays, fresh inputs copied in before each replay, no host sync between replays
    for T in (8, 96, 192, 256) if "graph" in cases else ():
        sets = mb.make_inputs(net, T, "uniform", rank, 500 + T, n=4)
        xb, wb, ib = (t.clone() for t in sets[0])
        out = torch.empty((T, net["hidden"]), dtype=torch.bfloat16, device="cuda")
        op_s(xb, wb, ib, out=out, max_tokens=hint)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            op_s(xb, wb, ib, out=out, max_tokens=hint)
        outs = []
        for x, wts, ids in sets:
            xb.copy_(x), wb.copy_(wts), ib.copy_(ids)
            g.replay()
            outs.append(out.clone())
        torch.cuda.synchronize()
        res = [0, 0, 0, 0.0]
        for (x, wts, ids), s in zip(sets, outs):
            r = op_r(x, wts, ids, max_tokens=hint).clone()
            exp = (r.float() + dense(x).float()).bfloat16()
            c = compare(s, exp)
            res = [res[0] + c[0], res[1] + c[1], max(res[2], c[2]), max(res[3], c[3])]
        torch.cuda.synchronize()
        report("graph4", T, tuple(res))
        del g
    # 5. what the API refuses (before any window is allocated)
    if "reject" in cases:

        def outcome(fn):
            try:
                fn()
                return "accepted"
            except (ValueError, TypeError) as e:
                return f"rejected: {type(e).__name__}"

        kw = dict(
            experts=net["experts"],
            topk=net["topk"],
            hidden=net["hidden"],
            inter=net["inter"],
            m_max=512,
            swiglu_limit=net["swiglu_limit"],
            act=net["act"],
            swiglu_alpha=net["swiglu_alpha"],
        )
        comm = op_s.comm
        rej = {
            "shared_inter_ne_inter": outcome(
                lambda: MegaMoeOp(comm, shared_inter=1536, **kw)
            ),
            "shared_silu": outcome(
                lambda: MegaMoeOp(comm, shared_inter=3072, **{**kw, "act": "silu"})
            ),
            "shared_m_max_4096": outcome(
                lambda: MegaMoeOp(comm, shared_inter=3072, **{**kw, "m_max": 4096})
            ),
            "shared_m_max_4096_small_512": outcome(
                lambda: MegaMoeOp(
                    comm, shared_inter=3072, small=512, **{**kw, "m_max": 4096}
                )
            ),
            "weights_without_shared": outcome(
                lambda: op_s(
                    *mb.make_inputs(net, 4, "uniform", rank, 9)[0],
                    expert_weights=model.packed,
                    max_tokens=hint,
                )
            ),
        }
        ok = all(v.startswith("rejected") for v in rej.values())
        bad += not ok
        log(rank, f"CHECK reject: {'OK' if ok else 'BAD'} {rej}")
    log(rank, f"CHECK_DONE bad_cases={bad}")


def run_ab(args, rank, world, net, op_r, op_s, model, dense, tokens, hint, op_t=None):
    import numpy as np

    rows = []
    for T in tokens:
        ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 700 + T)
        out_d = torch.empty((T, net["hidden"]), dtype=torch.bfloat16, device="cuda")
        out_s = torch.empty_like(out_d)
        out_r = torch.empty_like(out_d)
        out_t = torch.empty_like(out_d)

        def arm_r():
            op_r(x, wts, ids, out=out_r, max_tokens=hint)

        def arm_d():
            y = op_r(x, wts, ids, out=out_d, max_tokens=hint)
            if T:
                y.add_(dense(x))

        def arm_s():
            op_s(x, wts, ids, out=out_s, max_tokens=hint)

        def arm_t():
            op_t(x, wts, ids, out=out_t, max_tokens=hint)

        arms = [("r", arm_r), ("d", arm_d), ("s", arm_s)]
        if op_t is not None:
            arms.append(("t", arm_t))
        names = tuple(n for n, _ in arms)
        graphs = {}
        for name, fn in arms:
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            graphs[name] = g
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        for g in graphs.values():
            for _ in range(5):
                g.replay()
        torch.cuda.synchronize()
        res = {n: [] for n in names}
        for rd in range(args.rounds):
            order = names if rd % 2 == 0 else names[::-1]
            for name in order:
                ts = []
                for _ in range(args.replays):
                    torch.cuda.synchronize()
                    dist.barrier()
                    ev0.record()
                    graphs[name].replay()
                    ev1.record()
                    torch.cuda.synchronize()
                    ts.append(ev0.elapsed_time(ev1) * 1000.0)
                gat = [None] * world
                dist.all_gather_object(gat, float(np.median(ts)))
                res[name].append(max(gat))
        same = bool(torch.equal(out_d, out_s))
        d, s, r = res["d"], res["s"], res["r"]
        rows.append(
            (
                T,
                float(np.median(r)),
                float(np.median(d)),
                min(d),
                max(d),
                float(np.median(s)),
                min(s),
                max(s),
                same,
            )
        )
        log(
            rank,
            f"AB T={T} r={np.median(r):.1f} d={np.median(d):.1f} [{min(d):.1f}-{max(d):.1f}] "
            f"s={np.median(s):.1f} [{min(s):.1f}-{max(s):.1f}] d-s={np.median(d) - np.median(s):.1f} "
            f"s-r={np.median(s) - np.median(r):.1f} outputs_equal={same} per_round_r={[round(v, 1) for v in r]} "
            f"per_round_d={[round(v, 1) for v in d]} per_round_s={[round(v, 1) for v in s]}",
        )
        if op_t is not None:
            t = res["t"]
            dts = [round(b - a, 1) for a, b in zip(s, t)]
            log(
                rank,
                f"AB2 T={T} s={np.median(s):.1f} [{min(s):.1f}-{max(s):.1f}] t={np.median(t):.1f} "
                f"[{min(t):.1f}-{max(t):.1f}] t-s={np.median(t) - np.median(s):.1f} per_round_t-s={dts} "
                f"t_equal={bool(torch.equal(out_d, out_t))}",
            )
        del graphs
    log(
        rank,
        "\nAB_TABLE T r(routed only) d(routed+dense) [min-max] s(shared op) [min-max] d-s s-r equal",
    )
    for T, rm, dm, dlo, dhi, sm, slo, shi, same in rows:
        log(
            rank,
            f"{T} {rm:.1f} {dm:.1f} [{dlo:.1f}-{dhi:.1f}] {sm:.1f} [{slo:.1f}-{shi:.1f}] {dm - sm:+.1f} "
            f"{sm - rm:+.1f} {same}",
        )


if __name__ == "__main__":
    main()
