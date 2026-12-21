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
"""Ranks for ``test_mega_moe_op.py``: exercises ``MegaMoeOp`` against a torch reference.

The weights are random bf16 quantised to MX fp4 here. The reference dequantises the
same weights and runs the layer in fp32, with the kernel's three MX fp8 quantisation
points emulated (the input, the SwiGLU output, each expert's weighted output, which
the combine carries). Every rank rebuilds every rank's inputs from their seeds,
computes what its own experts add to every token, and one all-reduce gives each rank
its tokens' sums. A row is wrong if its relative error is above ``ROW_TOL``: a lost
or stale expert row moves its token by about ``1 / sqrt(topk)``.

Prints one ``RESULT_JSON`` line per case from rank 0 with every rank's verdict.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import MegaMoeOp, MegaMoeWeights, preshuffle_weights

#: DeepSeek-V4-Flash's MoE layer, with fewer experts to keep the reference small.
NET = dict(hidden=5120, inter=2304, experts=64, topk=6, swiglu_limit=10.0)
#: Per-row relative error against the emulated reference; fp8 noise is ~1e-2.
ROW_TOL = 0.08
#: Spans both GEMM1 tile heights (64 rows up to 2048 tokens, 128 above), one token,
#: a count that is not a multiple of anything, and a return to a count seen before.
M_PLAN = (1024, 1, 4096, 777, 128, 1024)
#: ``--case max_tokens``: a shape whose GEMM1 tile table fits at the largest ``m_max`` (1 << 15) on 4 ranks
MAX_TOKENS_NET = dict(hidden=2048, inter=256, experts=16, topk=1)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _setup():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


# --- MX formats ------------------------------------------------------------------------


def mx_fp4(w: torch.Tensor):
    """``[R, K]`` -> (packed e2m1 ``[R, K // 2]``, e8m0 ``[R, K // 32]``, dequantised fp32)."""
    R, K = w.shape
    g = w.float().view(R, K // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    e = (torch.floor(torch.log2(amax)) - 2).clamp(
        -127, 127
    )  # e2m1's largest exponent is 2
    v = g / torch.exp2(e)
    vals = torch.tensor(_E2M1, device=w.device)
    mid = (vals[1:] + vals[:-1]) / 2
    idx = torch.bucketize(v.abs().clamp(max=6.0), mid)
    code = (idx | ((v < 0).to(idx.dtype) << 3)).to(torch.uint8).view(R, K)
    deq = (vals[idx] * torch.sign(v) * torch.exp2(e)).view(R, K)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed, (e + 127).to(torch.uint8).view(R, K // 32), deq


def mx_fp8(x: torch.Tensor) -> torch.Tensor:
    """fp32 ``[..., K]`` through 1x32 MX fp8 (e4m3, e8m0 scale = 2^ceil(log2(amax / 448)))."""
    shape = x.shape
    g = x.reshape(-1, shape[-1] // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    return ((g / s).to(torch.float8_e4m3fn).float() * s).reshape(shape)


# --- operands and reference ------------------------------------------------------------


class Model:
    """This rank's experts (quantised, and dequantised for the reference)."""

    def __init__(self, rank, world, seed=0):
        H, inter, E = NET["hidden"], NET["inter"], NET["experts"]
        self.rank, self.world, self.epr = rank, world, E // world
        g = torch.Generator(device="cuda").manual_seed(seed + 1000 + rank)
        q1, s1, q2, s2 = [], [], [], []
        self.w1, self.w2 = [], []
        for _ in range(self.epr):
            w1 = torch.randn((2 * inter, H), device="cuda", generator=g) * H**-0.25
            w2 = torch.randn((H, inter), device="cuda", generator=g) * inter**-0.25
            a, b, c = mx_fp4(w1)
            q1.append(a), s1.append(b), self.w1.append(c.to(torch.bfloat16))
            a, b, c = mx_fp4(w2)
            q2.append(a), s2.append(b), self.w2.append(c.to(torch.bfloat16))
        # MX fp4 values times a power of two are exact in bf16.
        self.packed = preshuffle_weights(
            torch.stack(q1), torch.cat(s1), torch.stack(q2), torch.cat(s2)
        )

    def inputs(self, src, tokens, salt, kind="uniform"):
        """Rank ``src``'s ``(x, topk_ids, topk_weights)`` for ``salt``; any rank can rebuild them.
        ``kind``: ``uniform``; ``hot``: every route on rank 0's experts; ``minus1``: 30 % of the
        slots and every 7th token's whole row are ``-1`` (no expert)."""
        H, E, K = NET["hidden"], NET["experts"], NET["topk"]
        g = torch.Generator(device="cuda").manual_seed(7919 * salt + src)
        x = torch.randn((tokens, H), device="cuda", generator=g).to(torch.bfloat16)
        scores = torch.randn(
            (tokens, self.epr if kind == "hot" else E), device="cuda", generator=g
        )
        w, ids = torch.topk(scores, K, dim=-1)
        ids = ids.to(torch.int32)
        if kind == "minus1":
            drop = torch.rand((tokens, K), device="cuda", generator=g) < 0.3
            drop[::7] = True
            ids = torch.where(drop, torch.full_like(ids, -1), ids)
        return x, ids, w.softmax(-1)

    def reference(self, tokens, salt, kind="uniform"):
        """This rank's output for every rank's ``tokens[src]`` inputs at ``salt``."""
        inter, lim = NET["inter"], NET["swiglu_limit"]
        tmax = max(max(tokens), 1)
        out = torch.zeros((self.world, tmax, NET["hidden"]), device="cuda")
        for src in range(self.world):
            x, ids, wts = self.inputs(src, tokens[src], salt, kind)
            xq = mx_fp8(x.float())
            for le in range(self.epr):
                t, k = (ids == self.rank * self.epr + le).nonzero(as_tuple=True)
                if t.numel() == 0:
                    continue
                h = xq[t] @ self.w1[le].float().T
                gate, up = h[:, :inter], h[:, inter:]
                if lim > 0:
                    gate, up = gate.clamp(max=lim), up.clamp(-lim, lim)
                act = mx_fp8(F.silu(gate) * up)
                y = mx_fp8((act @ self.w2[le].float().T) * wts[t, k, None])
                out[src].index_add_(0, t, y)
        host = out.cpu()
        dist.all_reduce(host)
        return host[self.rank, : tokens[self.rank]].cuda()


def check(out, ref):
    """(ok, rows over ROW_TOL, worst row rel. error, relL2) of this rank's output. A reference
    row of zeros (a token of only ``-1`` ids) must come back as zeros."""
    out, ref = out.float(), ref.float()
    if out.shape != ref.shape:
        return False, -2, float("nan"), float("nan")
    if out.numel() == 0:
        return True, 0, 0.0, 0.0
    if not torch.isfinite(out).all():
        return False, -1, float("nan"), float("nan")
    zero = ref.norm(dim=1) == 0
    err = (out - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-6)
    err = torch.where(zero, out.abs().amax(dim=1), err)
    bad = int((err > ROW_TOL).sum())
    rel = float((out - ref).norm() / ref.norm().clamp_min(1e-6))
    return bad == 0, bad, round(float(err.max()), 4), round(rel, 5)


# --- cases -----------------------------------------------------------------------------


def case_correct(op, model, world):
    """M_PLAN on one instance, then a graph replayed with fresh inputs. The graph is captured at
    a token count never called before, into an ``out`` allocated inside the capture: after
    ``warmup()`` that needs no earlier call."""
    checks, ok = [], True
    for i, m in enumerate(M_PLAN):
        x, ids, wts = model.inputs(model.rank, m, salt=i)
        out = op(x, wts, ids).clone()
        r = check(out, model.reference([m] * world, salt=i))
        checks.append([m, *r[1:]])
        ok &= r[0]
    m = 1000
    x, ids, wts = model.inputs(model.rank, m, salt=100)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = torch.empty((m, NET["hidden"]), dtype=torch.bfloat16, device="cuda")
        op(x, wts, ids, out=y)
    for salt in (101, 102):
        nx, nids, nwts = model.inputs(model.rank, m, salt=salt)
        x.copy_(nx), ids.copy_(nids), wts.copy_(nwts)
        y.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        g.replay()
        torch.cuda.synchronize()
        r = check(y, model.reference([m] * world, salt=salt))
        checks.append([f"graph/{salt}", *r[1:]])
        ok &= r[0]
    return {"ok": ok, "checks": checks}


def case_skew(op, model, world):
    """Back-to-back calls with no host sync between them, a different token count on
    every rank, and a different rank late by ~10 ms on each call."""
    tokens = [max(1, 2048 - 211 * r) for r in range(world)]
    calls = 4
    ins = [
        model.inputs(model.rank, tokens[model.rank], salt=200 + j) for j in range(calls)
    ]
    torch.cuda.synchronize()
    dist.barrier()
    outs = []
    for j, (x, ids, wts) in enumerate(ins):
        if j % world == model.rank:
            torch.cuda._sleep(20_000_000)
        outs.append(op(x, wts, ids).clone())
    torch.cuda.synchronize()
    res = [check(o, model.reference(tokens, salt=200 + j)) for j, o in enumerate(outs)]
    return {"ok": all(r[0] for r in res), "checks": [r[1:] for r in res]}


def case_routes(op, model, world):
    """Every route on rank 0's experts (rank 0 receives every row: P2P fallback rows), ``-1`` ids,
    and the last rank with no tokens."""
    checks, ok = [], True
    for kind, tokens in (
        ("hot", [2048] * world),
        ("minus1", [1024] * world),
        ("uniform", [1024] * (world - 1) + [0]),
    ):
        salt = 300 + len(checks)
        x, ids, wts = model.inputs(model.rank, tokens[model.rank], salt, kind)
        out = op(x, wts, ids).clone()
        r = check(out, model.reference(tokens, salt, kind))
        checks.append([kind, tokens[model.rank], *r[1:]])
        ok &= r[0]
    return {"ok": ok, "checks": checks}


def case_layers(comm, model, model_b, world, m_max):
    """One instance with no bound weights serving two layers (``expert_weights=`` per call), the
    second into a caller-owned ``out=``, then layer A again."""
    checks, ok = [], True
    with MegaMoeOp(
        comm, experts=NET["experts"], topk=NET["topk"], hidden=NET["hidden"], inter=NET["inter"],
        m_max=m_max, swiglu_limit=NET["swiglu_limit"],
    ) as op:  # fmt: skip
        m = 1024
        buf = torch.empty((m, NET["hidden"]), dtype=torch.bfloat16, device="cuda")
        for name, mdl, use_out in (
            ("A", model, False),
            ("B", model_b, True),
            ("A2", model, False),
        ):
            x, ids, wts = mdl.inputs(mdl.rank, m, salt=400)
            out = op(
                x, wts, ids, expert_weights=mdl.packed, out=buf if use_out else None
            ).clone()
            r = check(out, mdl.reference([m] * world, salt=400))
            checks.append([name, *r[1:]])
            ok &= r[0]
        ok &= (
            op(x, wts, ids, expert_weights=model.packed, out=buf).data_ptr()
            == buf.data_ptr()
        )
        torch.cuda.synchronize()
        comm.barrier()
    return {"ok": ok, "checks": checks}


def case_p2p(comm, model, world, m_max):
    """A return send buffer too small for every row (``send_slack=0.25``): the rows past it take
    the P2P fallback (CU stores into the token owner's ``comb_inp``)."""
    with MegaMoeOp(
        comm, experts=NET["experts"], topk=NET["topk"], hidden=NET["hidden"], inter=NET["inter"],
        m_max=m_max, expert_weights=model.packed, swiglu_limit=NET["swiglu_limit"], send_slack=0.25,
    ) as op:  # fmt: skip
        m = m_max
        x, ids, wts = model.inputs(model.rank, m, salt=500)
        out = op(x, wts, ids).clone()
        r = check(out, model.reference([m] * world, salt=500))
        st = op.stats()
        torch.cuda.synchronize()
        comm.barrier()
    return {
        "ok": r[0],
        "checks": [m, *r[1:]],
        "rows": st["p2p_rows"],
        "misplaced": st["misplaced_rows"],
    }


def case_big(op, model, world, counts=(8192, 5000)):
    """Above 4096 tokens per rank (``inv_pipe``) and a count that is not a power of two."""
    checks, ok = [], True
    for i, m in enumerate(counts):
        x, ids, wts = model.inputs(model.rank, m, salt=600 + i)
        out = op(x, wts, ids).clone()
        r = check(out, model.reference([m] * world, salt=600 + i))
        checks.append([m, *r[1:]])
        ok &= r[0]
    return {"ok": ok, "checks": checks}


def _outcome(fn):
    try:
        fn()
        return "accepted"
    except (ValueError, RuntimeError, TypeError) as e:
        return f"rejected: {type(e).__name__}: {e}"


def case_max_tokens(op, model, world):
    """``T == m_max == 1 << 15``: the token count is packed into the top 16 bits of a kernel
    argument, so this sets its bit 63. ``out`` starts as NaN, so a call that writes no row fails.
    Then half of it, on the same instance."""
    checks, ok = [], True
    for i, m in enumerate((op.m_max, op.m_max // 2)):
        x, ids, wts = model.inputs(model.rank, m, salt=700 + i)
        out = torch.full(
            (m, NET["hidden"]), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        op(x, wts, ids, out=out)
        r = check(out, model.reference([m] * world, salt=700 + i))
        checks.append([m, *r[1:]])
        ok &= r[0]
    return {"ok": ok, "checks": checks}


def case_reject(comm, world):
    """What the constructor and ``MegaMoeWeights.from_aiter`` refuse. ``ok_args`` has the right
    shapes: with SDMA off it is refused too (every put would be a no-op and every wait would
    hang)."""
    H, inter, E = NET["hidden"], NET["inter"], NET["experts"]
    epr = E // world
    u8 = dict(dtype=torch.uint8, device="cuda")
    shaped = (
        torch.zeros((epr, 2 * inter, H // 2), **u8),
        torch.zeros(epr * 2 * inter * H // 32, **u8),
        torch.zeros((epr, H, inter // 2), **u8),
        torch.zeros(epr * H * inter // 32, **u8),
    )
    weights = MegaMoeWeights(*(t.view(-1) for t in shaped))
    base = dict(
        experts=E, topk=NET["topk"], hidden=H, inter=inter, m_max=128, expert_weights=weights
    )  # fmt: skip
    out = {}
    for name, kw in {
        "ok_args": {},
        "hidden_not_256": dict(hidden=H - 128),
        "experts_not_divisible": dict(experts=E - 1),
        "topk_zero": dict(topk=0),
        "weights_wrong_size": dict(expert_weights=weights._replace(w2=weights.w2[1:])),
        "weights_not_preshuffled_type": dict(expert_weights=tuple(weights)),
        "m_max_not_pow2": dict(m_max=100),
        "m_max_too_large": dict(m_max=1 << 16),
        "swiglu_limit_zero": dict(swiglu_limit=0.0),
    }.items():  # fmt: skip
        out[name] = _outcome(lambda: MegaMoeOp(comm, **{**base, **kw}).close())
    aiter_w = MegaMoeWeights.from_aiter(*shaped)
    out["from_aiter_ok"] = _outcome(
        lambda: MegaMoeOp(comm, **{**base, "expert_weights": aiter_w}).close()
    )
    bad = (shaped[0], shaped[1], shaped[2].view(epr, inter // 2, H), shaped[3])
    out["from_aiter_bad_shape"] = _outcome(lambda: MegaMoeWeights.from_aiter(*bad))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--case", choices=("all", "big", "16k", "max_tokens", "reject"), required=True
    )
    args = p.parse_args()
    rank, world, uid = _setup()
    m_max = {"big": 8192, "16k": 1 << 14, "max_tokens": 1 << 15}.get(
        args.case, max(M_PLAN)
    )
    if args.case == "max_tokens":
        NET.update(MAX_TOKENS_NET)
    vmm = MegaMoeOp.vmm_bytes_for(
        world,
        experts=NET["experts"],
        topk=NET["topk"],
        hidden=NET["hidden"],
        m_max=m_max,
    )
    results = []
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        if args.case == "reject":
            results.append(("reject", case_reject(comm, world)))
        else:
            model = Model(rank, world)
            with MegaMoeOp(
                comm, experts=NET["experts"], topk=NET["topk"], hidden=NET["hidden"],
                inter=NET["inter"], m_max=m_max, expert_weights=model.packed, swiglu_limit=NET["swiglu_limit"],
            ) as op:  # fmt: skip
                if args.case == "big":
                    # warmup() includes the inv_pipe build, with nothing routed
                    op.warmup()
                    results.append(("big", case_big(op, model, world)))
                elif args.case == "16k":
                    # the scheduler's tile table no longer fits the A-scale LDS: it takes the comm
                    # workgroup's LDS pool
                    op.warmup()
                    results.append(
                        ("16k", case_big(op, model, world, counts=(1 << 14, 12000)))
                    )
                elif args.case == "max_tokens":
                    results.append(("max_tokens", case_max_tokens(op, model, world)))
                else:
                    op.self_test()
                    results.append(("self_test", {"ok": True}))
                    op.warmup()
                    built = sorted(op._builds)
                    results.append(("correct", case_correct(op, model, world)))
                    results.append(("skew", case_skew(op, model, world)))
                    st = op.stats()
                    results.append(
                        (
                            "overflow_rows",
                            {"ok": st["misplaced_rows"] == 0, "rows": st["p2p_rows"]},
                        )
                    )
                    results.append(("routes", case_routes(op, model, world)))
                    # every call after warmup() used a variant it compiled
                    results.append(
                        (
                            "warmup",
                            {"ok": sorted(op._builds) == built, "builds": len(built)},
                        )
                    )
                torch.cuda.synchronize()
                comm.barrier()
            if args.case == "all":
                # one instance at a time on a communicator sized for one
                results.append(
                    (
                        "layers",
                        case_layers(
                            comm, model, Model(rank, world, seed=1), world, m_max
                        ),
                    )
                )
                results.append(("p2p", case_p2p(comm, model, world, m_max)))
    for key, res in results:
        gathered = [None] * world
        dist.all_gather_object(gathered, res)
        if rank == 0:
            print(
                "RESULT_JSON " + json.dumps({"case": key, "ranks": gathered}),
                flush=True,
            )
    dist.barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
