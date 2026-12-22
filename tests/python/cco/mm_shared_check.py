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
"""Shared expert check (test only): MegaMoeOp(shared_inter=) on the small path against ATOM's dense shared expert.

torchrun --nproc_per_node=8 tests/python/cco/mm_shared_check.py --part check|ab [--net m3|flash|v4_pro] [--tokens ...]

check: a routed-only op R and a shared op S (same routed weights, m_max 512 -> small cap 512 = max_tokens). Per case,
expected = bf16(f32(R's output) + f32(ATOM's dense shared expert)) (M3, mm_atom_ref: ATOM's Triton quant / swigluoai,
AITER's 1x32 MXFP8 GEMMs; DeepSeek V4.1 Flash / V4 Pro, mega_moe_bench.Model.dense_shared: ATOM's Expert on 32x32 /
128x128 block-scaled weights; the framework's routed.add_(shared)); S's output is compared bit for bit (and by relL2,
worst element in BF16 ulps). Cases: eager per T; T lists that differ per rank (T = 0 ranks, mixed GEMM1 K splits); a
late rank (sleep before its call); back-to-back graph replays with fresh inputs per replay; back-to-back calls with
per-rank T and a late rank, no host sync (skew); odd ranks on the routed-only variant + ``shared_dense`` (fallback);
``shared_dense`` on every call, the layout's dense buckets on routed + dense (rule); R with ``shared_dense``
against R's output plus it (routed); opt-in: constructor refusals (reject); the big path where the layout has it (big,
with ``--m-max`` above the small capacity: eager T up to m_max, per-rank T with T = 0 ranks, graph replays,
back-to-back calls with a late rank, the dense-first row counts).
ab: arm "r" = R, "d" = R + the ATOM dense chain + add, "s" = S ("t" = S2 with --kw2), one CUDA graph each, rounds
interleaved in both orders; a round = the slowest rank's median of the replays.
"""

from __future__ import annotations

import argparse
import ast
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


#: the shared expert's format per net (mega_moe_bench --shared-fmt)
_FMT = {"m3": "1x32", "flash": "v41", "v4_pro": "pro"}
#: MXFP4 (--fp4): T where AITER 0832c584ee's two dense FP4 GEMMs are non-persistent kernels (K ascending, one
#: accumulator: the fused tiles' order); elsewhere at most this fraction of BF16 values may differ, each by at most
#: this share of its row's largest |value|
_FP4_EXACT = ((1, 640), (1000, 1024))
_FP4_FRAC, _FP4_REL = 1e-3, 2.0**-5
#: decode token counts per rank, the GEMM1 K-split rows and the bucket edges (M3: split 2 at 33-64, 177-192; V4.1
#: Flash: split 2 at 33-64, split 4 at 193-240 / 449-480; V4 Pro: split 2 at 33-96, 129-160, 177-256)
_TOKENS = {
    "m3": "1,4,16,33,64,88,96,128,160,180,192,216,256,512",
    "flash": "1,4,6,16,33,48,64,96,128,192,200,224,240,256,288,384,449,480,512",
    "v4_pro": "1,4,16,32,33,48,64,96,112,128,160,176,192,256,320,384,448,512",
}
#: per-rank T lists mixing the K splits (rotated per rank)
_SPLIT_PATS = {
    "flash": ((1, 48, 200, 480, 0, 96, 240, 449), (64, 7, 224, 0)),
    "v4_pro": ((1, 48, 128, 160, 0, 200, 32, 512), (96, 7, 256, 0)),
}


def log(rank, *a):
    if rank == 0:
        print(*a, flush=True)


def op_kwargs(spec):
    """``k=v;...`` as MegaMoeOp keywords (values parsed as python literals, else strings)."""
    out = {}
    for item in (i for i in spec.split(";") if i.strip()):
        k, _, v = item.strip().partition("=")
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def ulps(a, b):
    """Max distance in BF16 ulps (ordered int16) between two BF16 tensors."""
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return int((ia - ib).abs().max().item()) if a.numel() else 0


def compare(out, exp, mode="exact", plain=None):
    """(mismatching elements, rows with one, max ulps, relL2, mode, elements, worst |out - exp| / its row's max |exp|,
    elements off ``plain``, ok). ``mode`` "exact": ok iff bit for bit; "tol" (or "skip": an exact case whose dense
    path is not the plain chain): iff within _FP4_FRAC / _FP4_REL and bit for bit with ``plain`` (the same chain on
    the K-ascending GEMM kernel)."""
    if out.numel() == 0:
        return 0, 0, 0, 0.0, mode, 0, 0.0, 0, True
    ne = out.view(torch.int16) != exp.view(torch.int16)
    d = (out.float() - exp.float()).abs()
    rel = float(d.norm() / exp.float().norm().clamp_min(1e-30))
    worst = float((d / exp.float().abs().amax(-1, keepdim=True).clamp_min(1e-30)).max())
    n = int(ne.sum())
    npl = (
        int((out.view(torch.int16) != plain.view(torch.int16)).sum())
        if plain is not None
        else 0
    )
    ok = (
        n == 0
        if mode == "exact"
        else n <= _FP4_FRAC * out.numel() and worst <= _FP4_REL and npl == 0
    )
    return (
        n,
        int(ne.any(-1).sum()),
        ulps(out, exp),
        rel,
        mode,
        out.numel(),
        worst,
        npl,
        ok,
    )


def merge(a, c):
    """Two calls' ``compare`` results as one (ok: both; mode: the set of modes)."""
    if a is None:
        return c
    modes = "+".join(sorted(set(a[4].split("+")) | set(c[4].split("+"))))
    return (a[0] + c[0], a[1] + c[1], max(a[2], c[2]), max(a[3], c[3]), modes, a[5] + c[5], max(a[6], c[6]),
            a[7] + c[7], a[8] and c[8])  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("check", "ab"), required=True)
    p.add_argument("--net", choices=sorted(_FMT), default="m3")
    p.add_argument("--tokens", default="")
    p.add_argument("--m-max", type=int, default=512)
    p.add_argument(
        "--small", type=int, default=None, help="small= of both ops (default: the op's)"
    )
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--replays", type=int, default=30)
    p.add_argument(
        "--kw",
        default="",
        help="k=v;... MegaMoeOp keywords of S (e.g. comb_rows='fp8')",
    )
    p.add_argument(
        "--kw2",
        default="",
        help="ab: a second shared op S2 built with these k=v;... keywords (arm t, timed with r d s)",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="1: op.warmup() both ops first (compiles every variant)",
    )
    p.add_argument(
        "--cases", default="eager,uneven,late,graph,skew,fallback,rule,routed"
    )
    p.add_argument(
        "--fp4",
        action="store_true",
        help="m3: the MXFP4 checkpoint (ATOM's dense FP4 chain; exact at _FP4_EXACT, else within _FP4_FRAC / _FP4_REL)",
    )
    args = p.parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    uid = UniqueId.from_bytes(payload[0])
    inter = mb.NETS[args.net]["inter"]
    fmt = "mxfp4" if args.fp4 else _FMT[args.net]
    net = dict(mb.NETS[args.net], shared_inter=inter, shared_fmt=fmt)
    if args.fp4:
        net["x_exp"] = (-8, 0)  # rows whose GEMM sums round by K order
    model = mb.Model(net, rank, world, seed=0)
    sh = model.shared
    if model.sh_obj is None:
        sw = preshuffle_shared_weights(
            sh["ws1"], sh["ws1_scale"], sh["ws2"], sh["ws2_scale"]
        )
    kw = dict(
        experts=net["experts"],
        topk=net["topk"],
        hidden=net["hidden"],
        inter=net["inter"],
        m_max=args.m_max,
        small=args.small,
        swiglu_limit=net["swiglu_limit"],
        act=net["act"],
        swiglu_alpha=net["swiglu_alpha"],
    )
    vmm = (3 if args.kw2 else 2) * MegaMoeOp.vmm_bytes_for(
        world,
        experts=net["experts"],
        topk=net["topk"],
        hidden=net["hidden"],
        m_max=args.m_max,
        small=args.small,
        shared_inter=inter,
    ) + (256 << 20)
    skw = op_kwargs(args.kw)
    hint = min(args.m_max, 512)

    atom4 = None
    if args.fp4:
        atom4 = ar.atom_fp4_weights(
            sh["ws1"], sh["ws1_scale"], sh["ws2"], sh["ws2_scale"]
        )

    def kind(x):
        """A call's check on this rank's rows ``x``: "exact"; MXFP4: "tol" outside _FP4_EXACT, "skip" in it where the
        dense path is not the plain K-ascending chain (another AITER)."""
        T = x.shape[0]
        if not args.fp4 or not T:
            return "exact"
        if not any(a <= T <= b for a, b in _FP4_EXACT):
            return "tol"
        try:
            same = torch.equal(dense(x), dense(x, ar.F4_PLAIN))
        except Exception:  # noqa: BLE001  (an AITER without that kernel)
            same = False
        return "exact" if same else "skip"

    def ref(r, x):
        """(expected out, check mode, the same on the K-ascending GEMM kernel or None): the routed sum ``r`` plus the
        dense shared expert of ``x``."""
        if not x.shape[0]:
            return r, "exact", None
        mode = kind(x)
        plain = (
            None
            if mode == "exact"
            else (r.float() + dense(x, ar.F4_PLAIN).float()).bfloat16()
        )
        if mode == "tol":
            order_diag(x)
        return (r.float() + dense(x).float()).bfloat16(), mode, plain

    def order_diag(x):
        """Rank 0, MXFP4: where AITER's pick and the K-ascending kernel differ on these rows: each GEMM on the same
        input (values off, max ulps), the activation's E2M1 codes (bytes off, rows), the chain (values off, rows).
        """
        if rank or atom4 is None:
            return
        from aiter import QuantType, dtypes
        from aiter.ops.quant import get_hip_quant

        w1, w1s, w2, w2s = atom4
        lim, al = net["swiglu_limit"], net["swiglu_alpha"]
        g1 = [ar.mxfp4_linear(x, w1, w1s, k) for k in ("", ar.F4_PLAIN)]
        a = [ar.swiglu_oai_split(g, al, 1.0, lim) for g in g1]
        q = [get_hip_quant(QuantType.per_1x32)(t, quant_dtype=dtypes.fp4x2, shuffle=False)[0].view(torch.uint8)
             for t in a]  # fmt: skip
        g2 = [ar.mxfp4_linear(a[1], w2, w2s, k) for k in ("", ar.F4_PLAIN)]
        y = [dense(x, k) for k in ("", ar.F4_PLAIN)]

        def off(u, v):
            ne = u.view(torch.int16) != v.view(torch.int16)
            return f"{int(ne.sum())}/{ulps(u, v)}u/{int(ne.any(-1).sum())}r"

        qd = q[0] != q[1]
        log(
            rank,
            f"FP4DIAG T={x.shape[0]} gemm1={off(g1[0], g1[1])} act_codes={int(qd.sum())}/"
            f"{int(qd.any(-1).sum())}r gemm2={off(g2[0], g2[1])} chain={off(y[0], y[1])} (values/max ulps/rows)",
        )

    def dense(x, kernel=""):
        if atom4 is not None:
            return ar.shared_expert_fp4(x, *atom4, kernel=kernel)
        if model.sh_obj is not None:
            return model.dense_shared(x)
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
        op_s = MegaMoeOp(
            comm, expert_weights=model.packed_shared, shared_inter=inter, **kw, **skw
        )
        if args.warmup:
            op_s.warmup()
        op_t = None
        if args.kw2:
            op_t = MegaMoeOp(
                comm,
                expert_weights=model.packed_shared,
                shared_inter=inter,
                **kw,
                **op_kwargs(args.kw2),
            )
        if args.warmup:
            op_r.warmup()
        log(
            rank,
            f"ops built + warm in {time.time() - t0:.1f}s; S small cap {op_s._small_cap}",
        )
        tokens = [int(v) for v in (args.tokens or _TOKENS[args.net]).split(",")]
        log(rank, f"SPLITS {split_ranges(op_s, hint, args.fp4)}")
        if args.part == "check":
            run_check(
                args, rank, world, net, model, op_r, op_s, dense, tokens, hint, ref
            )
        else:
            run_ab(args, rank, world, net, op_r, op_s, model, dense, tokens, hint, op_t)
        torch.cuda.synchronize()
        comm.barrier()
        if op_t is not None:
            op_t.close()
        op_s.close()
        op_r.close()
    dist.barrier()


def _ranges(vals):
    """Run-length ranges of a per-T list ("1-32:1 33-64:2 ...")."""
    out, start = [], 1
    for t in range(2, len(vals) + 2):
        if t > len(vals) or vals[t - 1] != vals[start - 1]:
            out.append(f"{start}-{t - 1}:{vals[start - 1]}")
            start = t
    return " ".join(out)


def split_ranges(op, hint, fp4=False):
    """The shared GEMM1 K split per T 1..hint as ranges ("1-32:1 33-64:2 ..."; 0: routed-only + dense)."""
    sp = op._small
    if sp is None:
        return "no small path"
    out, start, cur = [], 1, None
    for t in range(1, hint + 2):
        v = (0 if sp.dense_rows(t, fp4) else sp.ksplit(t, fp4)) if t <= hint else None
        if v != cur:
            if cur is not None:
                out.append(f"{start}-{t - 1}:{cur}")
            start, cur = t, v
    return " ".join(out)


def run_check(args, rank, world, net, model, op_r, op_s, dense, tokens, hint, ref):
    bad = 0

    def report(label, T, res):
        nonlocal bad
        gat = [None] * world
        dist.all_gather_object(gat, (T, res))
        worst = max(gat, key=lambda g: (g[1][0], g[1][3]))
        ok = all(g[1][8] for g in gat)
        bad += not ok
        tot = sum(g[1][0] for g in gat)
        modes = sorted({m for g in gat for m in g[1][4].split("+")})
        tol = ""
        if modes != ["exact"]:
            n = sum(g[1][5] for g in gat)
            tol = (f" modes={'+'.join(modes)} frac={tot / max(n, 1):.2e} worst_rel={max(g[1][6] for g in gat):.2e}"
                   f" plain_mismatches={sum(g[1][7] for g in gat)}"
                   + (" SKIP_EXACT (AITER's dense FP4 GEMMs at these T are not the plain chain)" if "skip" in modes
                      else ""))  # fmt: skip
        verdict = "DIFF" if not ok else ("EXACT" if tot == 0 else "TOL")
        log(
            rank,
            f"CHECK {label} T={T}: {verdict} mismatches(all ranks)={tot} "
            f"worst rank T={worst[0]} rows={worst[1][1]} max_ulps={worst[1][2]} relL2={worst[1][3]:.2e}{tol}",
        )

    cases = set(args.cases.split(","))
    # 1. eager, every rank the same T, fresh inputs per call
    for i, T in enumerate(tokens if "eager" in cases else ()):
        ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 100 + i)
        r = op_r(x, wts, ids, max_tokens=hint).clone()
        s = op_s(x, wts, ids, max_tokens=hint).clone()
        exp = ref(r, x)
        torch.cuda.synchronize()
        report("eager", T, compare(s, *exp))
    # 2. per-rank T (some ranks T = 0)
    for j, base in enumerate((0, 37, 200) if "uneven" in cases else ()):
        T = [
            base * ((rank + j) % 3 != 0) + (rank * 7) % 23 * (base > 0)
            for rank in range(world)
        ][rank]
        ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 300 + j)
        r = op_r(x, wts, ids, max_tokens=hint).clone()
        s = op_s(x, wts, ids, max_tokens=hint).clone()
        exp = ref(r, x)
        torch.cuda.synchronize()
        report(f"uneven{j}", T, compare(s, *exp))
    # 2b. per-rank T on different GEMM1 K splits (and the idle rank)
    for j, pat in enumerate(_SPLIT_PATS.get(args.net, ()) if "uneven" in cases else ()):
        T = pat[(rank + j) % len(pat)]
        ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 350 + j)
        r = op_r(x, wts, ids, max_tokens=hint).clone()
        s = op_s(x, wts, ids, max_tokens=hint).clone()
        exp = ref(r, x)
        torch.cuda.synchronize()
        report(f"splits{j}", T, compare(s, *exp))
    # 3. a late rank
    for T in (16, 128) if "late" in cases else ():
        ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 400 + T)
        r = op_r(x, wts, ids, max_tokens=hint).clone()
        torch.cuda.synchronize()
        dist.barrier()
        if rank == world - 1:
            time.sleep(0.2)
        s = op_s(x, wts, ids, max_tokens=hint).clone()
        exp = ref(r, x)
        torch.cuda.synchronize()
        report("late_rank", T, compare(s, *exp))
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
        res = None
        for (x, wts, ids), s in zip(sets, outs):
            r = op_r(x, wts, ids, max_tokens=hint).clone()
            exp = ref(r, x)
            c = compare(s, *exp)
            res = merge(res, c)
        torch.cuda.synchronize()
        report("graph4", T, res)
        del g
    # 4b. back-to-back calls, per-rank T rotated per call, rank (call % world) late, no host sync in between
    if "skew" in cases:
        pat = list(_SPLIT_PATS.get(args.net, ((1, 37, 200, 0),))[0])
        tss = [
            [pat[(r + j) % len(pat)] for r in range(world)] for j in range(2 * world)
        ]
        ins = [
            mb.make_inputs(net, ts[rank], "uniform", rank, 800 + j)[0]
            for j, ts in enumerate(tss)
        ]
        torch.cuda.synchronize()
        dist.barrier()
        outs = []
        for j, (x, wts, ids) in enumerate(ins):
            if j % world == rank:
                torch.cuda._sleep(40_000_000)
            outs.append(op_s(x, wts, ids, max_tokens=hint).clone())
        torch.cuda.synchronize()
        res = None
        for (x, wts, ids), s in zip(ins, outs):
            r = op_r(x, wts, ids, max_tokens=hint).clone()
            exp = ref(r, x)
            c = compare(s, *exp)
            res = merge(res, c)
        torch.cuda.synchronize()
        report(f"skew{len(tss)}", tss[0][rank], res)
    # 4c. the routed-only variant + shared_dense on odd ranks (the fallback of rows the tiles do not reproduce)
    if "fallback" in cases:
        sp = op_s._small
        real = sp.dense_rows
        try:
            for mode in ("all", "odd"):
                sp.dense_rows = lambda t, fp4=False, m=mode: bool(t) and (
                    m == "all" or rank % 2 == 1
                )
                for j, T in enumerate((5, 64, 200)):
                    Tr = T + rank
                    ((x, wts, ids),) = mb.make_inputs(net, Tr, "uniform", rank, 900 + j)
                    r = op_r(x, wts, ids, max_tokens=hint).clone()
                    s = op_s(x, wts, ids, max_tokens=hint, shared_dense=dense).clone()
                    exp = ref(r, x)
                    torch.cuda.synchronize()
                    report(f"fallback_{mode}{j}", Tr, compare(s, *exp))
        finally:
            sp.dense_rows = real
    # 4d. shared_dense on every call: the layout's dense token counts (SH_DENSE_TOKENS) run routed + dense, others fuse
    if "rule" in cases:
        for j, T in enumerate((1, 2, 3, 5, 8, 12, 48)):
            Tr = T + rank % 2
            ((x, wts, ids),) = mb.make_inputs(net, Tr, "uniform", rank, 950 + j)
            r = op_r(x, wts, ids, max_tokens=hint).clone()
            s = op_s(x, wts, ids, max_tokens=hint, shared_dense=dense).clone()
            exp = ref(r, x)
            torch.cuda.synchronize()
            report(
                f"rule{int(op_s._small.dense_rows(Tr, args.fp4))}", Tr, compare(s, *exp)
            )
    # 4e. a routed op with shared_dense: its routed sum plus shared_dense(x), as a caller adding it
    for j, T in enumerate((0, 1, 7, 64, 200) if "routed" in cases else ()):
        Tr = T + rank if T else 0
        ((x, wts, ids),) = mb.make_inputs(net, Tr, "uniform", rank, 980 + j)
        r = op_r(x, wts, ids, max_tokens=hint).clone()
        s = op_r(x, wts, ids, max_tokens=hint, shared_dense=dense).clone()
        exp = ref(r, x)
        torch.cuda.synchronize()
        report(f"routed{j}", Tr, compare(s, *exp))
    # 4f. the big path (op_s._sh_big, m_max above the small capacity): every call at max_tokens = m_max
    if "big" in cases:
        mm = op_s.m_max
        for j, T in enumerate(sorted({1, 300, 513, 1024, 2048, mm})):
            ((x, wts, ids),) = mb.make_inputs(
                net, min(T, mm), "uniform", rank, 1000 + j
            )
            r = op_r(x, wts, ids).clone()
            s = op_s(x, wts, ids).clone()
            exp = ref(r, x)
            torch.cuda.synchronize()
            report("big_eager", x.shape[0], compare(s, *exp))
        pat = [0, 513, mm, 77, 1024, 2048, mm // 2 + 3, 1]
        for j in range(2):
            T = min(pat[(rank + j) % len(pat)], mm)
            ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 1100 + j)
            r = op_r(x, wts, ids).clone()
            s = op_s(x, wts, ids).clone()
            exp = ref(r, x)
            torch.cuda.synchronize()
            report(f"big_uneven{j}", T, compare(s, *exp))
        T = min(1024, mm)
        sets = mb.make_inputs(net, T, "uniform", rank, 1200, n=4)
        xb, wb, ib = (t.clone() for t in sets[0])
        out = torch.empty((T, net["hidden"]), dtype=torch.bfloat16, device="cuda")
        op_s(xb, wb, ib, out=out)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            op_s(xb, wb, ib, out=out)
        outs = []
        for x, wts, ids in sets:
            xb.copy_(x), wb.copy_(wts), ib.copy_(ids)
            g.replay()
            outs.append(out.clone())
        torch.cuda.synchronize()
        res = None
        for (x, wts, ids), s in zip(sets, outs):
            r = op_r(x, wts, ids).clone()
            c = compare(s, *ref(r, x))
            res = merge(res, c)
        torch.cuda.synchronize()
        report("big_graph4", T, res)
        del g
        tss = [[pat[(r + j) % len(pat)] for r in range(world)] for j in range(world)]
        ins = [
            mb.make_inputs(net, min(ts[rank], mm), "uniform", rank, 1300 + j)[0]
            for j, ts in enumerate(tss)
        ]
        torch.cuda.synchronize()
        dist.barrier()
        outs = []
        for j, (x, wts, ids) in enumerate(ins):
            if j % world == rank:
                torch.cuda._sleep(40_000_000)
            outs.append(op_s(x, wts, ids).clone())
        torch.cuda.synchronize()
        res = None
        for (x, wts, ids), s in zip(ins, outs):
            r = op_r(x, wts, ids).clone()
            exp = ref(r, x)
            c = compare(s, *exp)
            res = merge(res, c)
        torch.cuda.synchronize()
        report(f"big_skew{len(tss)}", tss[0][rank], res)
        # rows the dense GEMM1 runs split-K: shared_dense goes to the output first, the combine adds routed (MXFP4:
        # no such rows)
        from mori.ops.mega_moe._vendor.small.shared_expert import shared_split

        sp = [
            (
                1
                if args.fp4
                else shared_split(t, net["hidden"], net["shared_inter"], op_s._sh_key)
            )
            for t in range(1, mm + 1)
        ]
        runs = [t for t in range(1, mm + 1) if sp[t - 1] not in (None, 1)]
        if rank == 0:
            log(rank, f"BIG_SPLITS {_ranges(sp)}")
        for j, T in enumerate(
            sorted({runs[0], runs[len(runs) // 2], runs[-1]}) if runs else []
        ):
            ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 1400 + j)
            r = op_r(x, wts, ids).clone()
            s = op_s(x, wts, ids, shared_dense=dense).clone()
            exp = ref(r, x)
            torch.cuda.synchronize()
            report(f"big_dense_first_ks{sp[T - 1]}", T, compare(s, *exp))
    # 4g. big path from the layout's _SH_DENSE_FROM T: shared_dense goes to the output first, on the fused call's build
    T = op_s._sh_dense_from
    if "dense_from" in cases and 0 < T <= op_s.m_max:
        ((x, wts, ids),) = mb.make_inputs(net, T, "uniform", rank, 1500)
        r = op_r(x, wts, ids).clone()
        op_s(x, wts, ids)
        nb = len(op_s._builds)
        s = op_s(x, wts, ids, shared_dense=dense).clone()
        exp = ref(r, x)
        torch.cuda.synchronize()
        res = compare(s, exp[0])
        report(
            f"big_dense_from_builds{len(op_s._builds) - nb}",
            T,
            res[:8] + (res[8] and len(op_s._builds) == nb,),
        )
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
        other = "silu" if net["act"] == "swigluoai" else "swigluoai"
        si = net["inter"]
        rej = {
            "shared_inter_ne_inter": outcome(
                lambda: MegaMoeOp(comm, shared_inter=si // 2, **kw)
            ),
            "shared_other_act": outcome(
                lambda: MegaMoeOp(comm, shared_inter=si, **{**kw, "act": other})
            ),
            # a layout that takes the shared expert on the big path too ("big")
            "shared_m_max_4096": (
                "rejected: skipped"
                if op_s._sh_big
                else outcome(
                    lambda: MegaMoeOp(comm, shared_inter=si, **{**kw, "m_max": 4096})
                )
            ),
            "shared_other_layout": outcome(
                lambda: MegaMoeOp(
                    comm, shared_inter=si, **{**kw, "experts": kw["experts"] // 2}
                )
            ),
            "shared_m_max_4096_small_512": (
                "rejected: skipped"
                if op_s._sh_big
                else outcome(
                    lambda: MegaMoeOp(
                        comm, shared_inter=si, small=512, **{**kw, "m_max": 4096}
                    )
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
