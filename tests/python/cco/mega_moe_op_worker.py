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
from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights

#: DeepSeek-V4-Flash's MoE layer, with fewer experts to keep the reference small.
NET = dict(hidden=5120, inter=2304, experts=64, topk=6, swiglu_limit=10.0)
#: Per-row relative error against the emulated reference; fp8 noise is ~1e-2.
ROW_TOL = 0.08
#: Spans both GEMM1 tile heights (64 rows up to 2048 tokens, 128 above), one token,
#: a count that is not a multiple of anything, and a return to a count seen before.
M_PLAN = (1024, 1, 4096, 777, 128, 1024)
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

    def inputs(self, src, tokens, salt):
        """Rank ``src``'s ``(x, topk_ids, topk_weights)`` for ``salt``; any rank can rebuild them."""
        H, E, K = NET["hidden"], NET["experts"], NET["topk"]
        g = torch.Generator(device="cuda").manual_seed(7919 * salt + src)
        x = torch.randn((tokens, H), device="cuda", generator=g).to(torch.bfloat16)
        scores = torch.randn((tokens, E), device="cuda", generator=g)
        w, ids = torch.topk(scores, K, dim=-1)
        return x, ids.to(torch.int32), w.softmax(-1)

    def reference(self, tokens, salt):
        """This rank's output for every rank's ``tokens[src]`` inputs at ``salt``."""
        inter, lim = NET["inter"], NET["swiglu_limit"]
        tmax = max(tokens)
        out = torch.zeros((self.world, tmax, NET["hidden"]), device="cuda")
        for src in range(self.world):
            x, ids, wts = self.inputs(src, tokens[src], salt)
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
    """(ok, rows over ROW_TOL, worst row rel. error, relL2) of this rank's output."""
    out, ref = out.float(), ref.float()
    if not torch.isfinite(out).all():
        return False, -1, float("nan"), float("nan")
    err = (out - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-6)
    bad = int((err > ROW_TOL).sum())
    rel = float((out - ref).norm() / ref.norm().clamp_min(1e-6))
    return bad == 0, bad, round(float(err.max()), 4), round(rel, 5)


# --- cases -----------------------------------------------------------------------------


def case_correct(op, model, world):
    """M_PLAN on one instance, then a graph replayed with fresh inputs."""
    checks, ok = [], True
    for i, m in enumerate(M_PLAN):
        x, ids, wts = model.inputs(model.rank, m, salt=i)
        out = op(x, ids, wts).clone()
        r = check(out, model.reference([m] * world, salt=i))
        checks.append([m, *r[1:]])
        ok &= r[0]
    m = 1024
    x, ids, wts = model.inputs(model.rank, m, salt=100)
    op(x, ids, wts)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = op(x, ids, wts)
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
        outs.append(op(x, ids, wts).clone())
    torch.cuda.synchronize()
    res = [check(o, model.reference(tokens, salt=200 + j)) for j, o in enumerate(outs)]
    return {"ok": all(r[0] for r in res), "checks": [r[1:] for r in res]}


def case_reject(comm, world):
    """What the constructor refuses. ``ok_args`` has the right shapes: with SDMA off it is
    refused too (every put would be a no-op and every wait would hang)."""
    H, inter, E = NET["hidden"], NET["inter"], NET["experts"]
    epr = E // world
    u8 = dict(dtype=torch.uint8, device="cuda")
    weights = dict(
        w1=torch.zeros(epr * 2 * inter * H // 2, **u8),
        w1_scale=torch.zeros(epr * 2 * inter * H // 32, **u8),
        w2=torch.zeros(epr * H * inter // 2, **u8),
        w2_scale=torch.zeros(epr * H * inter // 32, **u8),
    )  # fmt: skip
    base = dict(
        experts=E, topk=NET["topk"], hidden=H, inter=inter, m_max=128, **weights
    )
    out = {}
    for name, kw in {
        "ok_args": {},
        "hidden_not_256": dict(hidden=H - 128),
        "experts_not_divisible": dict(experts=E - 1),
        "topk_zero": dict(topk=0),
        "weights_wrong_size": dict(w2=weights["w2"][1:]),
        "m_max_too_large": dict(m_max=1 << 16),
    }.items():
        try:
            MegaMoeOp(comm, **{**base, **kw}).close()
            out[name] = "accepted"
        except (ValueError, RuntimeError) as e:
            out[name] = f"rejected: {type(e).__name__}: {e}"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=("all", "reject"), required=True)
    args = p.parse_args()
    rank, world, uid = _setup()
    m_max = max(M_PLAN)
    wb = MegaMoeOp.window_bytes_for(
        world,
        experts=NET["experts"],
        topk=NET["topk"],
        hidden=NET["hidden"],
        m_max=m_max,
    )
    results = []
    with Communicator.init(world, rank, uid, per_rank_vmm=wb + (512 << 20)) as comm:
        if args.case == "reject":
            results.append(("reject", case_reject(comm, world)))
        else:
            model = Model(rank, world)
            with MegaMoeOp(
                comm, experts=NET["experts"], topk=NET["topk"], hidden=NET["hidden"],
                inter=NET["inter"], m_max=m_max, w1=model.packed[0], w1_scale=model.packed[1],
                w2=model.packed[2], w2_scale=model.packed[3], swiglu_limit=NET["swiglu_limit"],
            ) as op:  # fmt: skip
                op.self_test()
                results.append(("self_test", {"ok": True}))
                results.append(("correct", case_correct(op, model, world)))
                results.append(("skew", case_skew(op, model, world)))
                results.append(
                    ("overflow_rows", {"ok": True, "rows": op.take_overflow_rows()})
                )
                torch.cuda.synchronize()
                comm.barrier()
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
