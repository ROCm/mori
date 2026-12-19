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
"""MM_RET_MERGE exactness: the merged op's output against its contract, bit for bit.

torchrun --nproc_per_node=4 mm_merge_check.py --net flash --m-max 4096 --tokens 1,64,1024,4096 --merge 3 [--uneven 0]
  [--rows fp8] [--max-tokens 4096] [--send-slack 0.25] [--rep-experts 1] [--small 512 --m-max 512]
Each route's bf16 row r_k comes from the bf16-row merge-off op with only slot k weighted (its output is r_k exactly);
with --rows fp8 each route's dequantised fp8 row d_k likewise from the fp8-row merge-off op.
Contract: out = bf16(f32 sum from 0 over the slots k in order: a unit's anchor adds the unit, its other members
nothing, any other slot its row: r_k, fp8 rows d_k); unit = the f32 sum of its members' r in slot order, rounded
once: to bf16, fp8 rows the kernel's 1x32 quant (``fp8q``). A unit: a token's first R slots to one other rank, at
least 2; its anchor: the member of the largest expert (no unit on a tie). The merge-off op is checked against the
same sum with no unit. fp8 rows under the P2P fallback (``--send-slack``): the combine adds a token's rows from
``comb_inp`` after its S / R rows, so a row equal to the sum in that order for some set of slots counts apart
(``p2p_ord``). ``--uneven 2`` adds a call with rank 1 at 0 tokens; ``--rep-experts 1`` repeats experts within a
token (ties at a unit's largest expert, which form no unit, and repeated members). ``--small 512 --m-max 512``: the
small path (with MM_RET_MERGE_MIN=1 every call merges).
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


def units_of(ids, epr, rank, R):
    """[(token, anchor slot, member slots in slot order)] of the contract."""
    out = []
    for t, row in enumerate(ids.tolist()):
        by = {}
        for k, g in enumerate(row):
            d = g // epr
            if g >= 0 and d != rank:
                by.setdefault(d, []).append(k)
        for ks in by.values():
            m = ks[:R]
            if len(m) < 2:
                continue
            ex = [row[k] for k in m]
            if ex.count(max(ex)) > 1:
                continue
            out.append((t, m[ex.index(max(ex))], m))
    return out


def ties_of(ids, epr, rank, R):
    """(groups skipped on a tie at their largest expert, units with a repeated non-largest expert)."""
    nt = nr = 0
    for row in ids.tolist():
        by = {}
        for g in row:
            if g >= 0 and g // epr != rank:
                by.setdefault(g // epr, []).append(g)
        for ex in by.values():
            m = ex[:R]
            if len(m) < 2:
                continue
            if m.count(max(m)) > 1:
                nt += 1
            elif len(set(m)) < len(m):
                nr += 1
    return nt, nr


def fp8q(x):
    """The kernel's fp8 1x32 quant of f32 rows, dequantised: e8m0 = the biased exponent of amax * f32(0x3B124925)
    (+1 if its mantissa is not 0), values / 2^(e8m0 - 127) rounded to e4m3."""
    n, H = x.shape
    g = x.view(n, H // 32, 32)
    amax = g.abs().amax(-1, keepdim=True)
    c = torch.tensor([0x3B124925], dtype=torch.int32).view(torch.float32).item()
    wb = (amax * c).view(torch.int32)
    s = (((wb + 0x7FFFFF) >> 23).clamp(max=255) << 23).view(torch.float32)
    q = torch.where(amax > 0, g / s, torch.zeros_like(g))
    return (q.to(torch.float8_e4m3fn).float() * s).view(n, H)


def expected(r, units, T, K, R, d=None):
    """The contract's output from the per-slot rows ``r`` [K, T, H] (bf16; fp8 rows: ``d``, the dequantised rows)."""
    terms = [(r if d is None else d)[k].float().clone() for k in range(K)]
    if units:
        dev = r.device
        ut = torch.tensor([u[0] for u in units], device=dev)
        uk = torch.tensor([u[1] for u in units], device=dev)
        um = torch.tensor([u[2] + [-1] * (R - len(u[2])) for u in units], device=dev)
        acc = r[um[:, 0], ut].float()
        for i in range(1, R):
            ok = um[:, i] >= 0
            v = r[um[:, i].clamp(min=0), ut].float()
            acc = torch.where(ok[:, None], acc + v, acc)
        unit = acc.bfloat16().float() if d is None else fp8q(acc)
        for t, ka, m in units:
            for k in m:
                if k != ka:
                    terms[k][t] = 0.0
        for k in range(K):
            sel = uk == k
            if bool(sel.any()):
                terms[k][ut[sel]] = unit[sel]
    acc = torch.zeros_like(terms[0])
    for k in range(K):
        acc = acc + terms[k]
    return acc.bfloat16(), torch.stack(terms)


def nbad(a, b, terms=None):
    """(Rows of ``a`` not equal to ``b``, 0); with ``terms`` (fp8 rows), (rows equal to no order of the combine's
    P2P fallback, rows equal to one only): it adds a token's rows from ``comb_inp`` after its S / R rows, so a row may
    match the contract's sum with some slots' terms moved to the end (slot order within each part).
    """
    bad = (a.view(torch.int16) != b.view(torch.int16)).any(-1).nonzero().flatten()
    if terms is None or bad.numel() > 64:  # many: not an order effect
        return int(bad.numel()), 0
    K = terms.shape[0]
    n_ord = 0
    for t in bad.tolist():
        for m in range(1, 1 << K):
            order = [k for k in range(K) if not m >> k & 1] + [
                k for k in range(K) if m >> k & 1
            ]
            acc = torch.zeros_like(terms[0, t])
            for k in order:
                acc = acc + terms[k, t]
            if bool((acc.bfloat16().view(torch.int16) == a[t].view(torch.int16)).all()):
                n_ord += 1
                break
    return int(bad.numel()) - n_ord, n_ord


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="flash", choices=sorted(NETS))
    ap.add_argument("--m-max", type=int, default=4096)
    ap.add_argument("--tokens", default="1,64,1024,4096")
    ap.add_argument("--merge", type=int, default=3)
    ap.add_argument("--rows", choices=("bf16", "fp8"), default="bf16")
    ap.add_argument(
        "--uneven",
        type=int,
        default=1,
        help="0: every T alike on every rank; 1: also rank r at T * (r + 1) // world (at least 1); 2: also that with "
        "rank 1 at 0 tokens",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="every call's max_tokens (one build per op); 0: each T its own",
    )
    ap.add_argument(
        "--send-slack",
        type=float,
        default=4.0,
        help="every op's send_slack (0.25: most rows past S, stored at their origin rank)",
    )
    ap.add_argument(
        "--rep-experts",
        type=int,
        default=0,
        help="1: token t %% 3 == 0 repeats slot 0's expert in slot 1, t %% 3 == 1 slot 2's in slot 3",
    )
    ap.add_argument("--small", type=int, default=0, help="every op's small= (0: none)")
    args = ap.parse_args()
    rank, world, uid = setup()
    net = NETS[args.net]
    H, inter, E, K = net["hidden"], net["inter"], net["experts"], net["topk"]
    epr = E // world
    w = rand_weights(epr, H, inter, 1234 + rank)
    f8 = args.rows == "fp8"
    vmm = sum(
        MegaMoeOp.vmm_bytes_for(
            world,
            experts=E,
            topk=K,
            hidden=H,
            m_max=args.m_max,
            small=args.small,
            comb_rows=cr,
            send_slack=args.send_slack,
        )
        for cr in (["bf16", "fp8", "fp8"] if f8 else ["bf16", "bf16"])
    ) + (512 << 20)
    kw = dict(
        experts=E,
        topk=K,
        hidden=H,
        inter=inter,
        m_max=args.m_max,
        expert_weights=w,
        swiglu_limit=net["swiglu_limit"],
        act=net["act"],
        small=args.small,
        send_slack=args.send_slack,
    )
    fails = 0
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        os.environ["MM_RET_MERGE"] = "0"
        b_off = MegaMoeOp(comm, comb_rows="bf16", **kw)
        off = MegaMoeOp(comm, comb_rows="fp8", **kw) if f8 else b_off
        os.environ["MM_RET_MERGE"] = str(args.merge)
        on = MegaMoeOp(comm, comb_rows=args.rows, **kw)
        os.environ.pop("MM_RET_MERGE")
        cases = [
            (int(v), u) for v in args.tokens.split(",") for u in range(1 + args.uneven)
        ]
        for T, uneven in cases:
            t_me = max(1, T * (rank + 1) // world) if uneven else T
            if uneven == 2 and rank == 1:
                t_me = 0
            x, wts, ids = inputs(t_me, E, K, H, 77 + rank * 1000 + T)
            if args.rep_experts:
                ids[0::3, 1] = ids[0::3, 0]
                ids[1::3, 3] = ids[1::3, 2]
            mt = args.max_tokens or T
            y_on = on(x, wts, ids, max_tokens=mt).clone()
            y_off = off(x, wts, ids, max_tokens=mt).clone()
            r, d = [], []
            for k in range(K):
                wk = torch.zeros_like(wts)
                wk[:, k] = wts[:, k]
                r.append(b_off(x, wk, ids, max_tokens=mt).clone())
                if f8:
                    d.append(off(x, wk, ids, max_tokens=mt).clone())
            # the merged op again, after the off calls (the counters were left at zero)
            y_on2 = on(x, wts, ids, max_tokens=mt).clone()
            torch.cuda.synchronize()
            r = torch.stack(r)
            d = torch.stack(d) if f8 else None
            units = units_of(ids.cpu(), epr, rank, args.merge)
            e_off, g_off = expected(r, [], t_me, K, args.merge, d)
            e_on, g_on = expected(r, units, t_me, K, args.merge, d)
            ck = [
                nbad(y, e, g if f8 else None)
                for y, e, g in (
                    (y_off, e_off, g_off),
                    (y_on, e_on, g_on),
                    (y_on2, e_on, g_on),
                )
            ]
            res = dict(
                T=t_me,
                units=len(units),
                ties=ties_of(ids.cpu(), epr, rank, args.merge),
                off_bad=ck[0][0],
                on_bad=ck[1][0],
                on2_bad=ck[2][0],
                p2p_ord=[c[1] for c in ck],
                on_vs_off_rows=nbad(y_on, y_off)[0],
                maxd=float((y_on.float() - e_on.float()).abs().max()) if t_me else 0.0,
                st_on=[int(v) for v in on.pf_counters.tolist()[:2]],
            )
            allr = [None] * world
            dist.all_gather_object(allr, res)
            if rank == 0:
                ok = all(
                    v["off_bad"] == 0 and v["on_bad"] == 0 and v["on2_bad"] == 0
                    for v in allr
                )
                fails += not ok
                print(
                    f"MERGE_CHECK {args.net} {args.rows} world={world} R={args.merge} T={T}"
                    f"{['', ' uneven', ' zero'][uneven]}{' rep' if args.rep_experts else ''} "
                    f"{'PASS' if ok else 'FAIL'} {allr}",
                    flush=True,
                )
            dist.barrier()
        on.close()
        if f8:
            off.close()
        b_off.close()
        torch.cuda.synchronize()
        dist.barrier()
    if rank == 0:
        print(f"MERGE_CHECK_DONE fails={fails}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
