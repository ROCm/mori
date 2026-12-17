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
"""MM_TRACE=1 timeline of MegaMoeOp's big path: per-phase stamps per workgroup, per call.

MM_TRACE=1 torchrun --nproc_per_node=4 mm_trace.py --net flash --m-max 16384 --tokens 513,2048 --chain 4
Prints per (m_max, T) one line per stamp: us from the rank's first workgroup entry, min / median / max over
workgroups (median over replays, median over ranks) and the max over ranks; then GEMM1 tiles per workgroup and the
K-loop-done gaps between a workgroup's tiles.
"""

import argparse
import os

import torch
import torch.distributed as dist

from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import MegaMoeOp, MegaMoeWeights

NETS = dict(
    m3=dict(
        hidden=6144, inter=3072, experts=128, topk=4, swiglu_limit=7.0, act="swigluoai"
    ),
    flash=dict(
        hidden=5120, inter=2304, experts=384, topk=6, swiglu_limit=10.0, act="silu"
    ),
    v4_pro=dict(
        hidden=7168, inter=3072, experts=384, topk=6, swiglu_limit=10.0, act="silu"
    ),
)

# (name, source, column); source: ph / prep / st
STAMPS = [
    ("entry", "ph", 0),
    ("B1", "prep", 1),
    ("plan", "prep", 2),
    ("stage0", "prep", 4),
    ("need", "prep", 7),
    ("flags", "prep", 5),
    ("preB3", "prep", 6),
    ("B3", "prep", 8),
    ("prepEnd", "prep", 3),
    ("ph_prep", "ph", 4),
    ("routes", "ph", 6),
    ("counted", "ph", 7),
    ("layout", "ph", 1),
    ("tile0", "ph", 5),
    ("k1done", "tiles", 0),
    ("g1end", "ph", 2),
    ("s1end", "st", 0),
    ("g2start", "st", 1),
    ("g2end", "st", 2),
    ("hbB", "st", 3),
    ("land", "st", 4),
    ("combEnd", "st", 5),
]


def setup():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


def rand_weights(epr, H, inter, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    u8 = dict(dtype=torch.uint8, device="cuda")

    def rb(*shape):
        return torch.randint(0, 256, shape, generator=g, device="cuda").to(torch.uint8)

    w1, w2 = rb(epr, 2 * inter, H // 2), rb(epr, H, inter // 2)
    s1 = torch.full((epr * 2 * inter * H // 32,), 0x77, **u8)
    s2 = torch.full((epr * H * inter // 32,), 0x77, **u8)
    return MegaMoeWeights(w1, s1, w2, s2)


def inputs(T, E, K, H, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((T, H), device="cuda", generator=g).to(torch.bfloat16)
    ids = torch.rand((T, E), device="cuda", generator=g).topk(K, dim=-1).indices
    w = torch.rand((T, K), device="cuda", generator=g)
    return x, w.float().contiguous(), ids.to(torch.int32).contiguous()


def q3(v):
    v = v.sort().values
    return tuple(
        float(v[min(v.numel() - 1, int(f * v.numel()))]) for f in (0.1, 0.5, 0.9)
    )


def summarize(snap):
    """per stamp: (min, med, max) us over workgroups from the first entry; tile counts and gaps."""
    ph = snap["ph"]
    ent = ph[:, 0]
    ent = ent[ent > 0]
    if ent.numel() == 0:
        return None
    t0 = int(ent.min())
    out = {}
    for name, src, col in STAMPS:
        a = snap[src][:, col] if snap[src].shape[1] > col else snap[src][:, :0]
        a = a[a >= t0] if src != "ph" or col != 3 else a
        if a.numel() == 0:
            out[name] = None
            continue
        v = (a - t0).double() / 100.0
        out[name] = (float(v.min()), float(v.median()), float(v.max()))
    n = ph[1:, 3].double()  # GEMM1 tiles per worker
    out["ntiles"] = (float(n.min()), float(n.median()), float(n.max()))
    out["ntiles_sum"] = float(n.sum())
    tl = snap["tiles"][1:]
    gaps, firsts = [], []
    for b in range(tl.shape[0]):
        row = tl[b]
        row = row[row >= t0]
        if row.numel():
            firsts.append(float(row[0] - t0) / 100.0)
        if row.numel() > 1:
            gaps += ((row[1:] - row[:-1]).double() / 100.0).tolist()
    if gaps:
        gs = torch.tensor(gaps)
        out["tgap"] = (float(gs.min()), float(gs.median()), float(gs.max()))
    else:
        out["tgap"] = None
    # GEMM1 tile ends over time: when 25 / 50 / 75 / 100 % of the K loops were done
    allk = tl[tl >= t0]
    if allk.numel():
        ks = ((allk - t0).double() / 100.0).sort().values
        q = [
            float(ks[min(ks.numel() - 1, int(f * ks.numel()))])
            for f in (0.25, 0.5, 0.75)
        ]
        out["kq"] = (q[0], q[1], q[2])
        out["klast"] = (float(ks[-1]),) * 3
    else:
        out["kq"] = out["klast"] = None
    g2 = snap.get("g2")
    if g2 is not None:
        from mori.ops.mega_moe import gemm2 as _g2

        tk = g2[_g2.G2_TR_TK0 : _g2.G2_TR_TK0 + _g2.G2_TR_TK_MAX * _g2.G2_TR_TK_F]
        tk = tk.view(-1, _g2.G2_TR_TK_F)
        tk = tk[(tk[:, 2] > 0) & (tk[:, 0] >= t0)]
        if tk.shape[0]:
            us = lambda v: (v.double() - t0) / 100.0  # noqa: E731
            wait = (tk[:, 1] - tk[:, 0]).double() / 100.0
            dur = (tk[:, 2] - tk[:, 1]).double() / 100.0
            st = us(tk[:, 1]).sort().values

            out["g2items"] = (float(tk.shape[0]),) * 3
            out["g2wait"] = q3(wait)
            out["g2dur"] = q3(dur)
            out["g2rows"] = q3(tk[:, 5].double())
            out["g2st"] = q3(st)
            out["g2end1"] = (float(us(tk[:, 2]).max()),) * 3
            out["g2busy"] = (float(dur.sum()), float(wait.sum()), 0.0)
        # epilogue steps of each workgroup's first items: descriptors + waits (step 1), the whole epilogue
        ep = g2[: 256 * _g2.G2_TR_W].view(256, _g2.G2_TR_W)
        ep = ep[:, _g2.G2_TR_EPI : _g2.G2_TR_EPI + 8 * _g2.G2_TR_ITEMS]
        ep = ep.reshape(256, _g2.G2_TR_ITEMS, 8)
        ok = (ep[..., 0] >= t0) & (ep[..., 1] >= ep[..., 0])
        if bool(ok.any()):
            out["epi1"] = q3((ep[..., 1] - ep[..., 0])[ok].double() / 100.0)
            out["epiT"] = q3((ep.max(-1).values - ep[..., 0])[ok].double() / 100.0)
            for j in range(2, 8):
                okj = ok & (ep[..., j] >= ep[..., j - 1])
                if bool(okj.any()):
                    out[f"eD{j}"] = q3(
                        (ep[..., j] - ep[..., j - 1])[okj].double() / 100.0
                    )
    return out


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="flash", choices=sorted(NETS))
    ap.add_argument("--m-max", default="16384")
    ap.add_argument("--tokens", default="513,1024,2048,4096")
    ap.add_argument("--replays", type=int, default=12)
    ap.add_argument("--flush-mb", type=int, default=0)
    # the stamps are the last call's: earlier calls of the graph absorb the ranks' launch skew
    ap.add_argument("--chain", type=int, default=4)
    args = ap.parse_args()
    rank, world, uid = setup()
    net = NETS[args.net]
    H, inter, E, K = net["hidden"], net["inter"], net["experts"], net["topk"]
    epr = E // world
    w = rand_weights(epr, H, inter, 1234 + rank)
    m_list = [int(v) for v in args.m_max.split(",")]
    t_list = [int(v) for v in args.tokens.split(",")]
    vmm = sum(
        MegaMoeOp.vmm_bytes_for(world, experts=E, topk=K, hidden=H, m_max=m, small=0)
        for m in m_list
    ) + (512 << 20)
    names = [s[0] for s in STAMPS] + ["kq", "klast", "ntiles", "tgap"]
    names += ["g2items", "g2wait", "g2dur", "g2rows", "g2st", "g2end1", "g2busy"]
    names += ["epi1", "epiT"] + [f"eD{j}" for j in range(2, 8)]
    fl = (
        torch.zeros(args.flush_mb << 18, dtype=torch.int32, device="cuda")
        if args.flush_mb
        else None
    )
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        for m in m_list:
            op = MegaMoeOp(
                comm,
                experts=E,
                topk=K,
                hidden=H,
                inter=inter,
                m_max=m,
                expert_weights=w,
                swiglu_limit=net["swiglu_limit"],
                act=net["act"],
                small=0,
            )
            for T in t_list:
                if T > m:
                    continue
                x, wts, ids = inputs(T, E, K, H, 77 + rank * 1000 + T)
                for _ in range(2):
                    op(x, wts, ids, max_tokens=T)
                torch.cuda.synchronize()
                dist.barrier()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(args.chain):
                        op(x, wts, ids, max_tokens=T)
                torch.cuda.synchronize()
                dist.barrier()
                per, ev = [], []
                for r in range(args.replays):
                    op.trace_zero()
                    if fl is not None:
                        fl.add_(1)
                    torch.cuda.synchronize()
                    dist.barrier()
                    a = torch.cuda.Event(enable_timing=True)
                    b = torch.cuda.Event(enable_timing=True)
                    a.record()
                    g.replay()
                    b.record()
                    torch.cuda.synchronize()
                    ev.append(a.elapsed_time(b) * 1000.0 / args.chain)
                    s = summarize(op.trace_snapshot())
                    if s is not None and r >= 2:
                        per.append(s)
                mine = {}
                for n in names:
                    vals = [p[n] for p in per if p.get(n) is not None]
                    mine[n] = (
                        None
                        if not vals
                        else tuple(med([v[i] for v in vals]) for i in range(3))
                    )
                mine["ntiles_sum"] = med([p["ntiles_sum"] for p in per]) if per else 0
                mine["_ev"] = med(ev[2:])
                allr = [None] * world
                dist.all_gather_object(allr, mine)
                if rank == 0:
                    ev_all = [r_["_ev"] for r_ in allr]
                    print(
                        f"== {args.net} world={world} m_max={m} T={T} flush={args.flush_mb} chain={args.chain} event_us/call "
                        f"med/max over ranks {med(ev_all):.1f}/{max(ev_all):.1f} g1 tiles/rank "
                        f"{med([r_['ntiles_sum'] for r_ in allr]):.0f}",
                        flush=True,
                    )
                    print(
                        f"{'stamp':>9} {'min':>7} {'med':>7} {'max':>7} | {'maxrank':>7}  (us, med over ranks)"
                    )
                    for n in names:
                        vs = [r_[n] for r_ in allr if r_[n] is not None]
                        if not vs:
                            continue
                        mn, md, mx = (med([v[i] for v in vs]) for i in range(3))
                        print(
                            f"{n:>9} {mn:7.1f} {md:7.1f} {mx:7.1f} | {max(v[2] for v in vs):7.1f}"
                        )
                    print(
                        "RESULT_TL " + repr(dict(m=m, T=T, ev=med(ev_all), ranks=allr)),
                        flush=True,
                    )
                del g
                torch.cuda.synchronize()
                dist.barrier()
            op.close()
            torch.cuda.synchronize()
            dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
