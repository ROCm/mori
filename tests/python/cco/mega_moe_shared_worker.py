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
"""Ranks for ``test_mega_moe_shared.py``: ``MegaMoeOp(shared_inter=)`` against the routed-only op plus ATOM's dense
shared expert, bit for bit.

A routed-only op R and a shared-expert op S on the same routed weights; a call's expected output is bf16(f32(R's) +
f32(ATOM's dense shared expert)), the framework's ``routed.add_(shared)`` (``mega_moe_atom_ref``; DeepSeek V4: ATOM's
Expert on block-scaled weights). ``--cases``: eager calls at the decode T of ``_TOKENS``; per-rank T with empty ranks and mixed GEMM1
K splits (uneven); a late rank (late); graph replays with new inputs (graph); back-to-back calls with a late rank
(skew); the routed-only kernel plus ``shared_dense`` on all or odd ranks (fallback) and by the layout's rule (rule); R
with ``shared_dense`` against R's output plus it (routed); what the constructor and a call refuse (reject); with
``--m-max`` above 512 the big path (big): eager calls up to m_max, per-rank T, graph replays, a late rank, and
``shared_dense`` at the split-K row counts.

Bit for bit with ``shared_dense``, and without it wherever the op says its tiles have the dense kernels' K order
(``same_bits``). At a rank's other T the op fuses in another K
order (and warns), so its rows are held to ``_SPLIT_FRAC`` / ``_SPLIT_REL`` (split). ``CHECK rules`` counts the outputs
and rows held to each rule; most outputs must be exact.

``--fp4``: MiniMax M3's MXFP4 checkpoint, inputs with a power of two per 1x32 group: bit for bit where AITER's dense FP4
GEMMs accumulate K ascending (``_FP4_EXACT``, checked first against the K-ascending kernel, else ``SKIP_EXACT``);
elsewhere bit for bit with that chain on the K-ascending kernel and within ``_FP4_FRAC`` / ``_FP4_REL`` of ATOM's.
Prints a ``CHECK`` line a case and ``CHECK_DONE bad_cases=N``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mega_moe_atom_ref as atom  # noqa: E402
from mega_moe_bench import Model, make_inputs  # noqa: E402
from mega_moe_op_worker import NETS, op_args, setup  # noqa: E402

from mori.cco import Communicator  # noqa: E402
from mori.ops.mega_moe import MegaMoeOp, preshuffle_shared_weights  # noqa: E402

#: the shared expert's format by net
_FMT = {"m3": "1x32", "flash": "v41", "v4_pro": "pro"}
#: MXFP4: T where AITER's two dense FP4 GEMMs accumulate K ascending in one accumulator (the fused tiles' order);
#: elsewhere at most this fraction of BF16 values may differ, each by at most this share of its row's largest |value|
_FP4_EXACT = ((1, 640), (1000, 1024))
_FP4_FRAC, _FP4_REL = 1e-3, 2.0**-5
#: a rank's rows the op fuses in another K order than AITER's dense GEMM1 (no shared_dense): at most this fraction of
#: values may differ, and relL2 stays below this
_SPLIT_FRAC, _SPLIT_REL = 1e-4, 1e-6
#: decode token counts a rank: the GEMM1 K-split rows and the bucket edges
_TOKENS = {
    "m3": (1, 4, 16, 33, 64, 88, 96, 128, 160, 180, 192, 216, 256, 512),
    "flash": (
        1,
        4,
        6,
        16,
        33,
        48,
        64,
        96,
        128,
        192,
        200,
        224,
        240,
        256,
        288,
        384,
        449,
        480,
        512,
    ),
    "v4_pro": (
        1,
        4,
        16,
        32,
        33,
        48,
        64,
        96,
        112,
        128,
        160,
        176,
        192,
        256,
        320,
        384,
        448,
        512,
    ),
}
#: per-rank T lists mixing the K splits (rotated per rank)
_SPLIT_PATS = {
    "flash": ((1, 48, 200, 480, 0, 96, 240, 449), (64, 7, 224, 0)),
    "v4_pro": ((1, 48, 128, 160, 0, 200, 32, 512), (96, 7, 256, 0)),
}


def log(*a):
    if dist.get_rank() == 0:
        print(*a, flush=True)


def ulps(a, b):
    """Max distance in BF16 ulps (ordered int16) between two BF16 tensors."""
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return int((ia - ib).abs().max().item()) if a.numel() else 0


def compare(out, exp, mode="exact", plain=None):
    """(mismatching elements, rows with one, max ulps, relL2, mode, elements, worst |out - exp| / its row's max |exp|,
    elements off ``plain``, ok). ``mode`` "exact": ok iff bit for bit; "split": iff within _SPLIT_FRAC / _SPLIT_REL;
    "tol" (or "skip": an exact case whose dense chain is not the K-ascending one): iff within _FP4_FRAC / _FP4_REL and
    bit for bit with ``plain`` (the same chain on the K-ascending GEMM kernel)."""
    if out.numel() == 0:
        return 0, 0, 0, 0.0, mode, 0, 0.0, 0, True
    ne = out.view(torch.int16) != exp.view(torch.int16)
    d = (out.float() - exp.float()).abs()
    rel = float(d.norm() / exp.float().norm().clamp_min(1e-30))
    worst = float((d / exp.float().abs().amax(-1, keepdim=True).clamp_min(1e-30)).max())
    n = int(ne.sum())
    npl = (
        0
        if plain is None
        else int((out.view(torch.int16) != plain.view(torch.int16)).sum())
    )
    if mode == "exact":
        ok = n == 0
    elif mode == "split":
        ok = n <= _SPLIT_FRAC * out.numel() and rel < _SPLIT_REL
    else:
        ok = n <= _FP4_FRAC * out.numel() and worst <= _FP4_REL and npl == 0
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
    p.add_argument("--net", choices=sorted(_FMT), default="m3")
    p.add_argument(
        "--m-max", type=int, default=512, help="above 512: also the big path (case big)"
    )
    p.add_argument(
        "--cases", default="eager,uneven,late,graph,skew,fallback,rule,routed"
    )
    p.add_argument("--fp4", action="store_true", help="m3: the MXFP4 checkpoint")
    args = p.parse_args()
    rank, world, uid = setup()
    net = dict(NETS[args.net], shared_fmt="mxfp4" if args.fp4 else _FMT[args.net])
    if args.fp4:
        net["x_exp"] = (-8, 0)  # rows whose GEMM sums round by K order
    model = Model(net, rank, world)
    kw = dict(op_args(net), m_max=args.m_max)
    si = dict(shared_inter=net["shared_inter"])
    vmm = 2 * MegaMoeOp.vmm_bytes_for(
        world, experts=net["experts"], topk=net["topk"], hidden=net["hidden"], inter=net["inter"], m_max=args.m_max, **si
    ) + (256 << 20)  # fmt: skip
    hint = min(args.m_max, 512)

    sh = model.shared
    if args.fp4:
        atom4 = atom.atom_fp4_weights(*sh["ws"])

        def dense(x, kernel=""):
            return atom.shared_expert_fp4(x, *atom4, kernel=kernel)

    elif model.sh_obj is not None:

        def dense(x):
            return (
                model.sh_obj(x)
                if sh["fmt"] == "pro"
                else model.sh_obj(x, act="fused").dense()
            )

    else:
        sw = preshuffle_shared_weights(*sh["ws"])

        def dense(x):
            return atom.shared_expert(x, sw.w1, sw.w1_scale, sw.w2, sw.w2_scale)

    def ref(r, x, mt, d=None, given=False):
        """(expected output, check mode, the same on the K-ascending GEMM kernel or None): the routed sum ``r`` plus
        the dense shared expert's rows ``d`` of ``x`` (None: run it), for S's call at ``max_tokens`` ``mt`` (``given``:
        with ``shared_dense``). "split" where the op fuses in another K order than the dense kernels. MXFP4: "tol"
        outside _FP4_EXACT, "skip" in it where AITER's dense chain is not the K-ascending one.
        """
        T = x.shape[0]
        if not T:
            return r, "exact", None
        d = dense(x) if d is None else d
        mode = "exact"
        if not (given or args.fp4):
            small = (op_s.m_max if mt is None else mt) <= op_s._small_top
            same = (op_s._small if small else op_s._mx).same_bits(T, False)
            mode = "exact" if same else "split"
        if args.fp4:
            if not any(a <= T <= b for a, b in _FP4_EXACT):
                mode = "tol"
            elif not torch.equal(d, dense(x, atom.F4_PLAIN)):
                mode = "skip"
        plain = (
            None
            if mode in ("exact", "split")
            else (r.float() + dense(x, atom.F4_PLAIN).float()).bfloat16()
        )
        n = ref.held.setdefault(mode, [0, 0])
        n[0], n[1] = n[0] + 1, n[1] + T
        return (r.float() + d.float()).bfloat16(), mode, plain

    ref.held = {}  # check mode -> [outputs, rows] on this rank

    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        t0 = time.time()
        op_s = MegaMoeOp(comm, expert_weights=model.packed_shared, **kw, **si)
        op_r = MegaMoeOp(comm, expert_weights=model.packed, small=op_s._small_cap, **kw)
        op_r._small_top = op_s._small_top  # the same path at every count
        log(f"ops built in {time.time() - t0:.1f}s; S small cap {op_s._small_cap}")
        run_check(args, net, model, op_r, op_s, dense, hint, ref)
        torch.cuda.synchronize()
        comm.barrier()
        op_s.close()
        op_r.close()
    dist.barrier()


def run_check(args, net, model, op_r, op_s, dense, hint, ref):
    rank, world = dist.get_rank(), dist.get_world_size()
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
                   + (" SKIP_EXACT (AITER's dense FP4 GEMMs at these T do not accumulate K ascending)"
                      if "skip" in modes else ""))  # fmt: skip
        verdict = "DIFF" if not ok else ("EXACT" if tot == 0 else "TOL")
        log(f"CHECK {label} T={T}: {verdict} mismatches(all ranks)={tot} worst rank T={worst[0]} rows={worst[1][1]} "
            f"max_ulps={worst[1][2]} relL2={worst[1][3]:.2e}{tol}")  # fmt: skip

    def inputs(T, salt, n=1):
        return make_inputs(net, T, "uniform", rank, salt, n)

    def against_r(label, T, ins, outs, mt):
        """Each output in ``outs`` against R's output of its inputs plus the dense shared expert, one report."""
        res = None
        for (x, wts, ids), s in zip(ins, outs):
            r = op_r(x, wts, ids, max_tokens=mt).clone()
            res = merge(res, compare(s, *ref(r, x, mt)))
        torch.cuda.synchronize()
        report(label, T, res)

    def call(label, T, salt, mt, late=False, given=False):
        """R, then one call of S on the same fresh inputs (``given``: with ``shared_dense``), against R + dense. The
        dense rows run once: the expected output and ``shared_dense`` have the same."""
        ((x, wts, ids),) = inputs(T, salt)
        r = op_r(x, wts, ids, max_tokens=mt).clone()
        d = dense(x) if T else None
        skw = dict(shared_dense=lambda xx: d) if given else {}
        if late:
            torch.cuda.synchronize()
            dist.barrier()
            if rank == world - 1:
                time.sleep(0.2)
        s = op_s(x, wts, ids, max_tokens=mt, **skw).clone()
        exp = ref(r, x, mt, d, given)
        torch.cuda.synchronize()
        report(label, T, compare(s, *exp))

    def graph(label, T, salt, mt):
        """Four back-to-back replays of one captured call of S, new inputs copied in before each."""
        sets = inputs(T, salt, 4)
        xb, wb, ib = (t.clone() for t in sets[0])
        out = torch.empty((T, net["hidden"]), dtype=torch.bfloat16, device="cuda")
        op_s(xb, wb, ib, out=out, max_tokens=mt)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            op_s(xb, wb, ib, out=out, max_tokens=mt)
        outs = []
        for x, wts, ids in sets:
            xb.copy_(x), wb.copy_(wts), ib.copy_(ids)
            g.replay()
            outs.append(out.clone())
        against_r(label, T, sets, outs, mt)

    def skew(label, pat, salt, mt, calls, cap):
        """``calls`` back-to-back calls of S, per-rank T ``pat`` rotated a call, rank (call % world) late."""
        tss = [
            [min(pat[(r + j) % len(pat)], cap) for r in range(world)]
            for j in range(calls)
        ]
        ins = [inputs(ts[rank], salt + j)[0] for j, ts in enumerate(tss)]
        torch.cuda.synchronize()
        dist.barrier()
        outs = []
        for j, (x, wts, ids) in enumerate(ins):
            if j % world == rank:
                torch.cuda._sleep(40_000_000)
            outs.append(op_s(x, wts, ids, max_tokens=mt).clone())
        torch.cuda.synchronize()
        against_r(f"{label}{calls}", tss[0][rank], ins, outs, mt)

    cases = set(args.cases.split(","))
    tokens = _TOKENS[args.net]
    pats = _SPLIT_PATS.get(args.net, ())
    for i, T in enumerate(tokens if "eager" in cases else ()):
        call("eager", T, 100 + i, hint)
    if "uneven" in cases:
        for j, base in enumerate((0, 37, 200)):
            T = base * ((rank + j) % 3 != 0) + (rank * 7) % 23 * (base > 0)
            call(f"uneven{j}", T, 300 + j, hint)
        # different GEMM1 K splits on the ranks (and an idle rank)
        for j, pat in enumerate(pats):
            call(f"splits{j}", pat[(rank + j) % len(pat)], 350 + j, hint)
    for T in (16, 128) if "late" in cases else ():
        call("late_rank", T, 400 + T, hint, late=True)
    for T in (8, 96, 192, 256) if "graph" in cases else ():
        graph("graph4", T, 500 + T, hint)
    if "skew" in cases:
        skew("skew", (pats or ((1, 37, 200, 0),))[0], 800, hint, 2 * world, hint)
    if "fallback" in cases:
        # the routed-only kernel + shared_dense on every rank, then on odd ranks
        sp = op_s._small
        real = sp.dense_rows
        try:
            for mode in ("all", "odd"):
                sp.dense_rows = lambda t, fp4=False, m=mode: bool(t) and (
                    m == "all" or rank % 2 == 1
                )
                for j, T in enumerate((5, 64, 200)):
                    call(
                        f"fallback_{mode}{j}",
                        T + rank,
                        900 + j,
                        hint,
                        given=True,
                    )
        finally:
            sp.dense_rows = real
    if "rule" in cases:
        # shared_dense on every call: the layout's dense token counts run routed + dense, the others fuse
        for j, T in enumerate((1, 2, 3, 5, 8, 12, 48)):
            Tr = T + rank % 2
            call(
                f"rule{int(op_s._small.dense_rows(Tr, args.fp4))}",
                Tr,
                950 + j,
                hint,
                given=True,
            )
    for j, T in enumerate((0, 1, 7, 64, 200) if "routed" in cases else ()):
        # a routed op with shared_dense: its routed sum plus shared_dense(x), as a caller adding it
        Tr = T + rank if T else 0
        ((x, wts, ids),) = inputs(Tr, 980 + j)
        r = op_r(x, wts, ids, max_tokens=hint).clone()
        d = dense(x) if Tr else None
        s = op_r(x, wts, ids, max_tokens=hint, shared_dense=lambda xx: d).clone()
        exp = ref(r, x, hint, d, True)
        torch.cuda.synchronize()
        report(f"routed{j}", Tr, compare(s, *exp))
    if "big" in cases:
        run_big(args, op_s, call, graph, skew)
    if "reject" in cases:
        bad += not run_reject(net, model, op_s, hint, inputs)
    # a run that tolerates most outputs is not a bit-for-bit test
    gat = [None] * world
    dist.all_gather_object(gat, ref.held)
    held = {
        m: [sum(g.get(m, (0, 0))[i] for g in gat) for i in (0, 1)]
        for m in sorted({m for g in gat for m in g})
    }
    ok = held.get("exact", [0])[0] > sum(v[0] for v in held.values()) / 2
    bad += not ok
    log(f"CHECK rules: {'OK' if ok else 'BAD'} (outputs, rows) {held}")
    log(f"CHECK_DONE bad_cases={bad}")


def run_big(args, op_s, call, graph, skew):
    """The big path, every call at max_tokens = m_max; then the small path above 512 tokens, where it takes such calls."""
    mm, top = op_s.m_max, op_s._small_top
    for j, T in enumerate((513, (512 + top) // 2, top) if top > 512 else ()):
        call("small_eager", T, 1500 + j, top)
        call("small_uneven", (T, 0, 300, 17)[(dist.get_rank() + j) % 4], 1510 + j, top)
    for j, T in enumerate(sorted({1, 300, 513, 1024, 2048, mm})):
        call("big_eager", min(T, mm), 1000 + j, None)
    pat = [0, 513, mm, 77, 1024, 2048, mm // 2 + 3, 1]
    rank = dist.get_rank()
    for j in range(2):
        call(f"big_uneven{j}", min(pat[(rank + j) % len(pat)], mm), 1100 + j, None)
    graph("big_graph4", min(1024, mm), 1200, None)
    skew("big_skew", pat, 1300, None, dist.get_world_size(), mm)
    # rows that take shared_dense: it goes to the output first, the combine adds the routed sum (MXFP4: from 8192 on)
    runs = [t for t in range(1, mm + 1) if op_s._mx.dense_rows(t, args.fp4)]
    for j, T in enumerate(
        sorted({runs[0], runs[len(runs) // 2], runs[-1]}) if runs else ()
    ):
        call("big_dense_first", T, 1400 + j, None, given=True)


def run_reject(net, model, op_s, hint, inputs):
    """What the constructor and a call refuse."""

    def outcome(fn):
        try:
            fn()
            return "accepted"
        except (ValueError, TypeError) as e:
            return f"rejected: {type(e).__name__}"

    kw = dict(op_args(net), m_max=512)
    comm, si = op_s.comm, net["inter"]
    other = "silu" if net["act"] == "swigluoai" else "swigluoai"
    rej = {
        "shared_inter_ne_inter": outcome(
            lambda: MegaMoeOp(comm, shared_inter=si // 2, **kw)
        ),
        "shared_other_act": outcome(
            lambda: MegaMoeOp(comm, shared_inter=si, **{**kw, "act": other})
        ),
        "shared_other_layout": outcome(
            lambda: MegaMoeOp(
                comm, shared_inter=si, **{**kw, "experts": kw["experts"] // 2}
            )
        ),
        "weights_without_shared": outcome(
            lambda: op_s(*inputs(4, 9)[0], expert_weights=model.packed, max_tokens=hint)
        ),
    }
    ok = all(v.startswith("rejected") for v in rej.values())
    log(f"CHECK reject: {'OK' if ok else 'BAD'} {rej}")
    return ok


if __name__ == "__main__":
    main()
